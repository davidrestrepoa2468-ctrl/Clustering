"""Aplicación de segmentación de clientes AndesRetail.

Ejecutar: streamlit run app.py
Los archivos .joblib, .json y .csv deben estar en la misma carpeta que este archivo.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

CARPETA = Path(__file__).parent

FEAT = ['Antiguedad_Meses', 'Recencia_Dias', 'Frecuencia_Compras', 'Gasto_Total_USD',
        'Articulos_Por_Orden', 'Descuento_Promedio_Pct', 'Puntaje_Satisfaccion']
LOG = ['Recencia_Dias', 'Frecuencia_Compras', 'Gasto_Total_USD']


@st.cache_resource
def cargar_modelo():
    prep = joblib.load(CARPETA / 'preprocesamiento_clientes.joblib')
    km = joblib.load(CARPETA / 'kmeans_clientes.joblib')
    with open(CARPETA / 'perfiles_segmentos.json', encoding='utf-8') as f:
        perfiles = json.load(f)
    return prep, km, perfiles


@st.cache_data
def cargar_datos():
    return pd.read_csv(CARPETA / 'clientes_etiquetados.csv')


def transformacion_fija(d):
    """Mismo paso que el notebook: logaritmo en las variables con cola larga."""
    x = d[FEAT].copy()
    x[LOG] = np.log1p(x[LOG])
    return x


def clasificar(datos, prep, km, perfiles):
    X = transformacion_fija(pd.DataFrame([datos]))
    cid = int(km.predict(prep.transform(X))[0])
    return cid, perfiles[str(cid)]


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


def tab_exploracion(filtro):
    if filtro.empty:
        st.warning('Ningún cliente cumple los filtros seleccionados.')
        return
    tipo = st.radio('Tipo de gráfico', ['2D', '3D'], horizontal=True)
    c1, c2, c3 = st.columns(3)
    x = c1.selectbox('Eje X', FEAT, index=1)
    y = c2.selectbox('Eje Y', FEAT, index=3)
    z = c3.selectbox('Eje Z (solo 3D)', FEAT, index=2) if tipo == '3D' else None
    hover = ['CustomerID', 'Pais', 'Categoria_Favorita', 'Canal_Principal']
    if tipo == '2D':
        fig = px.scatter(filtro, x=x, y=y, color='Segmento', hover_data=hover, opacity=0.8)
    else:
        fig = px.scatter_3d(filtro, x=x, y=y, z=z, color='Segmento', hover_data=hover, opacity=0.8)
        fig.update_traces(marker=dict(size=3))
    fig.update_layout(height=600, legend_title_text='Segmento')
    st.plotly_chart(fig)


def tab_clasificador(prep, km, perfiles):
    st.write('Ingresa los datos de un cliente nuevo para asignarle un segmento. '
             'El modelo usa las variables de comportamiento de la tabla de datos.')
    with st.form('form_cliente'):
        c1, c2 = st.columns(2)
        with c1:
            antig = st.number_input('Antigüedad (meses)', min_value=1, max_value=120, value=12)
            recencia = st.number_input('Recencia (días desde la última compra)', min_value=0, max_value=365, value=30)
            frec = st.number_input('Frecuencia de compras (pedidos)', min_value=1, max_value=60, value=5)
            gasto = st.number_input('Gasto total (USD)', min_value=0.0, max_value=10000.0, value=500.0, step=10.0)
        with c2:
            arts = st.number_input('Artículos por orden', min_value=1.0, max_value=10.0, value=2.0, step=0.1)
            desc = st.number_input('Descuento promedio (%)', min_value=0.0, max_value=100.0, value=10.0, step=0.5)
            sin_puntaje = st.checkbox('El cliente no tiene puntaje de satisfacción')
            puntaje = st.number_input('Puntaje de satisfacción (1 a 5)', min_value=1.0, max_value=5.0,
                                      value=4.0, step=0.1, disabled=sin_puntaje)
        enviar = st.form_submit_button('Clasificar cliente', type='primary')

    if enviar:
        datos = {
            'Antiguedad_Meses': antig,
            'Recencia_Dias': recencia,
            'Frecuencia_Compras': frec,
            'Gasto_Total_USD': gasto,
            'Articulos_Por_Orden': arts,
            'Descuento_Promedio_Pct': desc,
            'Puntaje_Satisfaccion': np.nan if sin_puntaje else puntaje,
        }
        cid, perfil = clasificar(datos, prep, km, perfiles)
        st.success(f"Segmento asignado: **{perfil['etiqueta']}** (clúster {cid})")
        st.write(perfil['descripcion'])
        st.info(f"**Oferta comercial recomendada:** {perfil['oferta']}")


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
    st.set_page_config(page_title='Segmentación de clientes · AndesRetail', page_icon='🛒', layout='wide')
    st.title('🛒 Segmentación de clientes · AndesRetail')
    prep, km, perfiles = cargar_modelo()
    df = cargar_datos()

    st.sidebar.header('Filtros globales')
    segs = sorted(df['Segmento'].unique())
    paises = sorted(df['Pais'].unique())
    cats = sorted(df['Categoria_Favorita'].unique())
    canales = sorted(df['Canal_Principal'].unique())
    seleccion_segs = st.sidebar.multiselect('Segmento', segs, default=segs)
    seleccion_paises = st.sidebar.multiselect('País', paises, default=paises)
    seleccion_cats = st.sidebar.multiselect('Categoría favorita', cats, default=cats)
    seleccion_canales = st.sidebar.multiselect('Canal principal', canales, default=canales)
    g_min, g_max = float(df['Gasto_Total_USD'].min()), float(df['Gasto_Total_USD'].max())
    gasto = st.sidebar.slider('Gasto total (USD)', min_value=g_min, max_value=g_max, value=(g_min, g_max))
    r_min, r_max = int(df['Recencia_Dias'].min()), int(df['Recencia_Dias'].max())
    recencia = st.sidebar.slider('Recencia (días)', min_value=r_min, max_value=r_max, value=(r_min, r_max))

    filtro = df[df['Segmento'].isin(seleccion_segs) & df['Pais'].isin(seleccion_paises)
                & df['Categoria_Favorita'].isin(seleccion_cats) & df['Canal_Principal'].isin(seleccion_canales)
                & df['Gasto_Total_USD'].between(*gasto) & df['Recencia_Dias'].between(*recencia)]
    st.sidebar.download_button('Descargar base filtrada (CSV)',
                               data=filtro.to_csv(index=False).encode('utf-8'),
                               file_name='clientes_filtrados.csv', mime='text/csv',
                               disabled=filtro.empty)

    t1, t2, t3, t4 = st.tabs(['Tablero', 'Exploración de clústeres', 'Clasificar cliente nuevo', 'Perfiles de segmento'])
    with t1:
        tab_tablero(filtro, perfiles)
    with t2:
        tab_exploracion(filtro)
    with t3:
        tab_clasificador(prep, km, perfiles)
    with t4:
        tab_perfiles(filtro, perfiles)


if __name__ == '__main__':
    main()
