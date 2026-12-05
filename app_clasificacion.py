"""Exploración de clústeres y clasificación de nuevos clientes AndesRetail.

Ejecutar: streamlit run app_clasificacion.py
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


def tab_exploracion(df):
    tipo = st.radio('Tipo de gráfico', ['2D', '3D'], horizontal=True)
    c1, c2, c3 = st.columns(3)
    x = c1.selectbox('Eje X', FEAT, index=1)
    y = c2.selectbox('Eje Y', FEAT, index=3)
    z = c3.selectbox('Eje Z (solo 3D)', FEAT, index=2) if tipo == '3D' else None
    hover = ['CustomerID', 'Pais', 'Categoria_Favorita', 'Canal_Principal']
    if tipo == '2D':
        fig = px.scatter(df, x=x, y=y, color='Segmento', hover_data=hover, opacity=0.8)
    else:
        fig = px.scatter_3d(df, x=x, y=y, z=z, color='Segmento', hover_data=hover, opacity=0.8)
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


def main():
    st.set_page_config(page_title='Exploración y clasificación · AndesRetail', page_icon='🔎', layout='wide')
    st.title('🔎 Exploración de clústeres y clasificación de clientes')
    prep, km, perfiles = cargar_modelo()
    df = cargar_datos()
    t1, t2 = st.tabs(['Exploración de clústeres', 'Clasificar cliente nuevo'])
    with t1:
        tab_exploracion(df)
    with t2:
        tab_clasificador(prep, km, perfiles)


if __name__ == '__main__':
    main()
