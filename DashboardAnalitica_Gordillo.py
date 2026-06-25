# Gordillo Saenz Jonathan Arturo
# Fundamentos de Analitica de Datos - 8NM80
# Centro de Modelos Predictivos: Rendimiento Escolar y Riesgo Clinico COVID-19

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Centro de Modelos Predictivos", layout="wide")

# ============================================================
# ESTILOS
# ============================================================
st.markdown("""
    <style>
    .stApp { background-color: #F5F6FA; }
    h1, h2, h3 { color: #1A1A2E; }
    .tarjeta-resultado {
        background-color: #FFFFFF;
        padding: 22px;
        border-radius: 14px;
        border: 1px solid #E0E0EA;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
        text-align: center;
    }
    .tarjeta-resultado h2 { margin-bottom: 4px; }
    .badge-bajo { color: #1E8E5A; font-weight: 700; }
    .badge-medio { color: #C77B00; font-weight: 700; }
    .badge-alto { color: #C0392B; font-weight: 700; }
    </style>
""", unsafe_allow_html=True)

# ============================================================
# DATOS SIMULADOS - MODELO ALUMNOS
# ============================================================
@st.cache_data
def generar_datos_alumnos(n=300):
    rng = np.random.default_rng(42)
    horas_estudio = rng.uniform(0, 12, n)
    asistencia = rng.uniform(40, 100, n)
    tareas = rng.choice([0, 1], size=n, p=[0.3, 0.7])

    score = (horas_estudio * 4.5) + (asistencia * 0.5) + (tareas * 12) + rng.normal(0, 8, n)
    aprueba = (score > np.percentile(score, 35)).astype(int)

    return pd.DataFrame({
        "horas_estudio": horas_estudio,
        "asistencia": asistencia,
        "tareas_entregadas": tareas,
        "aprueba": aprueba
    })

@st.cache_resource
def entrenar_modelo_alumnos():
    df = generar_datos_alumnos()
    X = df[["horas_estudio", "asistencia", "tareas_entregadas"]]
    y = df["aprueba"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    modelo = RandomForestClassifier(n_estimators=120, max_depth=6, random_state=42)
    modelo.fit(X_train, y_train)
    precision = accuracy_score(y_test, modelo.predict(X_test))
    return modelo, precision, df

# ============================================================
# DATOS SIMULADOS - MODELO COVID-19
# ============================================================
DIAGNOSTICOS = [
    "NEUMONIA DEBIDA A OTROS MICROORGANISMOS",
    "INFECCION DEBIDA A CORONAVIRUS",
    "ENFERMEDAD POR COVID-19",
    "INSUFICIENCIA RESPIRATORIA AGUDA",
    "NEUMONIA NO ESPECIFICADA"
]

@st.cache_data
def generar_datos_covid(n=400):
    rng = np.random.default_rng(7)
    edad = rng.integers(18, 95, n)
    genero = rng.choice(["Hombre", "Mujer"], size=n)
    gravedad = rng.choice([1, 2, 3], size=n, p=[0.5, 0.35, 0.15])
    intervenciones = rng.integers(0, 5, n)
    diagnostico = rng.choice(DIAGNOSTICOS, size=n)

    riesgo_score = (edad * 0.6) + (gravedad * 18) + (intervenciones * 6) + rng.normal(0, 12, n)
    riesgo_alto = (riesgo_score > np.percentile(riesgo_score, 70)).astype(int)

    return pd.DataFrame({
        "edad": edad,
        "genero": genero,
        "gravedad": gravedad,
        "intervenciones": intervenciones,
        "diagnostico": diagnostico,
        "riesgo_alto": riesgo_alto
    })

@st.cache_resource
def entrenar_modelo_covid():
    df = generar_datos_covid()
    X = df[["edad", "gravedad", "intervenciones"]]
    X = pd.concat([X, pd.get_dummies(df["genero"], drop_first=True)], axis=1)
    y = df["riesgo_alto"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=7)
    modelo = RandomForestClassifier(n_estimators=150, max_depth=7, random_state=7)
    modelo.fit(X_train, y_train)
    precision = accuracy_score(y_test, modelo.predict(X_test))
    return modelo, precision, df, X.columns.tolist()

# ============================================================
# SIDEBAR - NAVEGACION
# ============================================================
st.sidebar.title("Centro de Modelos Predictivos")
st.sidebar.markdown("Fundamentos de Analítica de Datos · 8NM80")
seccion = st.sidebar.radio(
    "Selecciona un modelo:",
    ["Modelo Alumnos", "Modelo Clínico COVID-19"]
)
st.sidebar.markdown("---")
st.sidebar.caption("Gordillo Saenz Jonathan Arturo")

# ============================================================
# SECCION 1: MODELO ALUMNOS
# ============================================================
if seccion == "Modelo Alumnos":
    st.title("Predicción de Rendimiento Escolar")
    st.markdown("Modelo de **Random Forest** entrenado con horas de estudio, asistencia y entrega de tareas.")

    modelo, precision, df_alumnos = entrenar_modelo_alumnos()

    col_izq, col_der = st.columns([1, 1.3])

    with col_izq:
        st.subheader("Datos del alumno")
        horas = st.number_input("Horas de estudio semanales", 0.0, 20.0, 5.0, 0.5)
        asistencia = st.slider("Asistencia (%)", 0, 100, 80)
        tareas = st.radio("¿Entregó tareas?", ["Sí (1)", "No (0)"], horizontal=True)
        tareas_val = 1 if tareas.startswith("Sí") else 0

        if st.button("Evaluar Rendimiento del Alumno", type="primary"):
            entrada = pd.DataFrame([[horas, asistencia, tareas_val]],
                                    columns=["horas_estudio", "asistencia", "tareas_entregadas"])
            pred = modelo.predict(entrada)[0]
            proba = modelo.predict_proba(entrada)[0]

            st.session_state["res_alumno"] = (pred, proba)

    with col_der:
        st.subheader("Resultado")
        if "res_alumno" in st.session_state:
            pred, proba = st.session_state["res_alumno"]
            if pred == 1:
                st.markdown(f"""
                <div class="tarjeta-resultado">
                    <h2 class="badge-bajo">APRUEBA</h2>
                    <p>Probabilidad de aprobar: {proba[1]*100:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="tarjeta-resultado">
                    <h2 class="badge-alto">RIESGO DE REPROBAR</h2>
                    <p>Probabilidad de reprobar: {proba[0]*100:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)

            fig = go.Figure(go.Bar(
                x=["Reprueba", "Aprueba"],
                y=[proba[0]*100, proba[1]*100],
                marker_color=["#C0392B", "#1E8E5A"]
            ))
            fig.update_layout(yaxis_title="Probabilidad (%)", height=320, margin=dict(t=20))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Ingresa los datos del alumno y presiona el botón para ver el resultado.")

    st.markdown("---")
    c1, c2 = st.columns(2)
    c1.metric("Precisión del modelo (test)", f"{precision*100:.1f}%")
    c2.metric("Filas de entrenamiento", len(df_alumnos))

    with st.expander("Ver dataset base"):
        st.dataframe(df_alumnos.head(20), use_container_width=True)

# ============================================================
# SECCION 2: MODELO COVID-19
# ============================================================
else:
    st.title("Pronóstico de Riesgo Clínico — COVID-19")
    st.markdown("Modelo de **Random Forest** entrenado con edad, género, nivel de gravedad e intervenciones clínicas.")

    modelo, precision, df_covid, columnas_modelo = entrenar_modelo_covid()

    col_izq, col_der = st.columns([1, 1.3])

    with col_izq:
        st.subheader("Datos del paciente")
        edad = st.number_input("Edad del paciente", 0, 110, 55)
        genero = st.radio("Género", ["Hombre", "Mujer"], horizontal=True)
        gravedad = st.select_slider("Nivel de gravedad", options=[1, 2, 3], value=2)
        diagnostico = st.selectbox("Diagnóstico (DX)", DIAGNOSTICOS)
        intervenciones = st.slider("Cantidad de intervenciones", 0, 6, 1)

        if st.button("Evaluar Paciente Clínico", type="primary"):
            fila = {"edad": edad, "gravedad": gravedad, "intervenciones": intervenciones}
            for col in columnas_modelo:
                if col not in fila:
                    fila[col] = 1 if col == genero else 0
            entrada = pd.DataFrame([fila])[columnas_modelo]

            pred = modelo.predict(entrada)[0]
            proba = modelo.predict_proba(entrada)[0]
            st.session_state["res_covid"] = (pred, proba, diagnostico)

    with col_der:
        st.subheader("Riesgo proyectado")
        if "res_covid" in st.session_state:
            pred, proba, dx = st.session_state["res_covid"]
            riesgo_pct = proba[1] * 100

            if riesgo_pct >= 65:
                clase, texto = "badge-alto", "RIESGO ALTO"
            elif riesgo_pct >= 35:
                clase, texto = "badge-medio", "RIESGO MEDIO"
            else:
                clase, texto = "badge-bajo", "RIESGO BAJO"

            st.markdown(f"""
            <div class="tarjeta-resultado">
                <h2 class="{clase}">{texto}</h2>
                <p>Probabilidad de riesgo elevado: {riesgo_pct:.1f}%</p>
                <p style="font-size:12px;color:#777;">DX: {dx}</p>
            </div>
            """, unsafe_allow_html=True)

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=riesgo_pct,
                number={'suffix': "%"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#1A1A2E"},
                    'steps': [
                        {'range': [0, 35], 'color': "#D7F2E3"},
                        {'range': [35, 65], 'color': "#FCE8C8"},
                        {'range': [65, 100], 'color': "#F8D2CC"},
                    ],
                }
            ))
            fig.update_layout(height=320, margin=dict(t=30, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Ingresa los datos del paciente y presiona el botón para ver el resultado.")

    st.markdown("---")
    c1, c2 = st.columns(2)
    c1.metric("Precisión del modelo (test)", f"{precision*100:.1f}%")
    c2.metric("Filas de entrenamiento", len(df_covid))

    with st.expander("Ver dataset base"):
        st.dataframe(df_covid.head(20), use_container_width=True)
