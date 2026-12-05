"""Tablero de segmentación de clientes AndesRetail.

Ejecutar: streamlit run app.py
Los archivos .json y .csv deben estar en la misma carpeta que este archivo.
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

CARPETA = Path(__file__).parent


@st.cache_data
def cargar():
    df = pd.read_csv(CARPETA / 'clientes_etiquetados.csv')
    with open(CARPETA / 'perfiles_segmentos.json', encoding='utf-8') as f:
        perfiles = json.load(f)
    return df, perfiles


def tab_tablero(filtro, perfiles):
    if filtro.empty:
        st.warning('Ningún cliente cumple los filtros seleccionados.')
        return
    por_nombre = {p['etiqueta']: p for p in perfiles.values()}
    k1, k2, k3, k4 = st.columns(4)
    k1.metric('Clientes seleccionados', f"{len(filtro):,}")
    k2.metric('Gasto promedio (USD)', f"{filtro['Gasto_Total_USD'].mean():,.0f}")
    k3.metric('Recencia media (días)', f"{filtro['Recencia_Dias'].mean():.0f}")
    sat = filtro['Puntaje_Satisfaccion'].mean()
    k4.metric('Satisfacción promedio', 'Sin dato' if pd.isna(sat) else f"{sat:.2f}")

    st.subheader('Resumen por segmento')
    resumen = (filtro.groupby('Segmento')
               .agg(Clientes=('CustomerID', 'count'),
                    Gasto_promedio_USD=('Gasto_Total_USD', 'mean'),
                    Recencia_media_dias=('Recencia_Dias', 'mean'),
                    Satisfaccion_promedio=('Puntaje_Satisfaccion', 'mean'))
               .reset_index())
    resumen['% de clientes'] = (resumen['Clientes'] / resumen['Clientes'].sum() * 100).round(1)
    resumen['Descripción'] = resumen['Segmento'].map(lambda s: por_nombre[s]['descripcion'])
    resumen['Oferta comercial'] = resumen['Segmento'].map(lambda s: por_nombre[s]['oferta'])
    st.dataframe(resumen.round(2), hide_index=True)

    st.subheader('Composición de segmentos')
    dimension = st.radio('Agrupar por', ['País', 'Categoría favorita'], horizontal=True)
    col = 'Pais' if dimension == 'País' else 'Categoria_Favorita'
    comp = filtro.groupby([col, 'Segmento']).size().reset_index(name='Clientes')
    comp['% dentro del grupo'] = comp.groupby(col)['Clientes'].transform(lambda s: s / s.sum() * 100)
    fig = px.bar(comp, x=col, y='% dentro del grupo', color='Segmento', barmode='stack',
                 hover_data=['Clientes'])
    fig.update_layout(height=450, yaxis_title='% de clientes', legend_title_text='Segmento')
    st.plotly_chart(fig)


def tab_perfiles(filtro, perfiles):
    for _, p in perfiles.items():
        sub = filtro[filtro['Segmento'] == p['etiqueta']]
        with st.expander(f"{p['etiqueta']} · {len(sub):,} clientes con los filtros actuales"):
            st.write(p['descripcion'])
            st.info(f"**Oferta comercial:** {p['oferta']}")
            if sub.empty:
                st.caption('No hay clientes de este segmento con los filtros actuales.')
                continue
            c1, c2 = st.columns(2)
            canal = sub['Canal_Principal'].value_counts().rename_axis('Canal').reset_index(name='Clientes')
            c1.plotly_chart(px.bar(canal, x='Canal', y='Clientes', title='Canal principal'))
            c2.plotly_chart(px.histogram(sub, x='Puntaje_Satisfaccion', nbins=10,
                                         title='Distribución de satisfacción'))


def main():
    st.set_page_config(page_title='Tablero AndesRetail', page_icon='📊', layout='wide')
    st.title('📊 Tablero de segmentación de clientes · AndesRetail')
    df, perfiles = cargar()

    st.sidebar.header('Filtros globales')
    segs = sorted(df['Segmento'].unique())
    paises = sorted(df['Pais'].unique())
    cats = sorted(df['Categoria_Favorita'].unique())
    canales = sorted(df['Canal_Principal'].astype(str).unique())
    seleccion_segs = st.sidebar.multiselect('Segmento', segs, default=segs)
    seleccion_paises = st.sidebar.multiselect('País', paises, default=paises)
    seleccion_cats = st.sidebar.multiselect('Categoría favorita', cats, default=cats)
    seleccion_canales = st.sidebar.multiselect('Canal principal', canales, default=canales)
    g_min, g_max = float(df['Gasto_Total_USD'].min()), float(df['Gasto_Total_USD'].max())
    gasto = st.sidebar.slider('Gasto total (USD)', min_value=g_min, max_value=g_max, value=(g_min, g_max))
    r_min, r_max = int(df['Recencia_Dias'].min()), int(df['Recencia_Dias'].max())
    recencia = st.sidebar.slider('Recencia (días)', min_value=r_min, max_value=r_max, value=(r_min, r_max))

    filtro = df[df['Segmento'].isin(seleccion_segs) & df['Pais'].isin(seleccion_paises)
                & df['Categoria_Favorita'].isin(seleccion_cats)
                & df['Canal_Principal'].astype(str).isin(seleccion_canales)
                & df['Gasto_Total_USD'].between(*gasto) & df['Recencia_Dias'].between(*recencia)]
    st.sidebar.download_button('Descargar base filtrada (CSV)',
                               data=filtro.to_csv(index=False).encode('utf-8'),
                               file_name='clientes_filtrados.csv', mime='text/csv',
                               disabled=filtro.empty)

    t1, t2 = st.tabs(['Tablero', 'Perfiles de segmento'])
    with t1:
        tab_tablero(filtro, perfiles)
    with t2:
        tab_perfiles(filtro, perfiles)


if __name__ == '__main__':
    main()
