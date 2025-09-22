import streamlit as st
import pandas as pd
import joblib

# --- Cargar artefactos ---
model = joblib.load("../models/churn_model.pkl")
scaler = joblib.load("../models/scaler.pkl")
feature_names = joblib.load("../models/feature_names.pkl")

# --- Configuración ---
st.set_page_config(page_title="Predicción de Churn", page_icon="📊", layout="centered")

# --- Sidebar ---
st.sidebar.title("ℹ️ Sobre la aplicación")
st.sidebar.write("""
Esta aplicación predice la **probabilidad de que un cliente abandone el servicio (Churn)** 
a partir de sus características contractuales y de uso.  
⚠️ **Nota:** Los resultados son aproximados y no garantizan certeza al 100%.
""")

# --- Título principal ---
st.title("📊 Predicción de Abandono de Clientes (Churn)")
st.write("Por favor, completa la siguiente información sobre el cliente:")

# --- Formulario ---
with st.form("churn_form"):
    gender = st.radio("👤 Género del cliente", ["Male", "Female"])
    senior = st.radio("👴 ¿Es adulto mayor? (65+ años)", ["No", "Sí"])
    partner = st.radio("💍 ¿Tiene pareja?", ["No", "Sí"])
    dependents = st.radio("👶 ¿Tiene dependientes?", ["No", "Sí"])
    tenure = st.number_input("📅 Meses con la compañía", min_value=0, max_value=100, value=12,
                             help="Número de meses que el cliente ha permanecido activo en la compañía.")
    phone = st.radio("📞 ¿Tiene servicio telefónico?", ["No", "Sí"])
    multiple_lines = st.selectbox("📱 Múltiples líneas de teléfono", ["No", "Yes", "No phone service"])
    internet = st.selectbox("🌐 Tipo de servicio de internet", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("🔐 Servicio de seguridad online", ["Yes", "No", "No internet service"])
    online_backup = st.selectbox("💾 Servicio de backup online", ["Yes", "No", "No internet service"])
    device_protection = st.selectbox("🛡️ Protección de dispositivos", ["Yes", "No", "No internet service"])
    tech_support = st.selectbox("🛠️ Soporte técnico", ["Yes", "No", "No internet service"])
    streaming_tv = st.selectbox("📺 Servicio de Streaming TV", ["Yes", "No", "No internet service"])
    streaming_movies = st.selectbox("🎬 Servicio de Streaming de películas", ["Yes", "No", "No internet service"])
    contract = st.selectbox("📑 Tipo de contrato", ["Month-to-month", "One year", "Two year"],
                            help="Contratos de mes a mes suelen tener mayor riesgo de churn.")
    paperless = st.radio("📨 ¿Factura electrónica?", ["No", "Sí"])
    payment = st.selectbox("💳 Método de pago", [
        "Electronic check", "Mailed check", 
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    monthly = st.number_input("💵 Cargo mensual (USD)", min_value=0.0, value=70.0)
    total = st.number_input("💰 Cargo total acumulado (USD)", min_value=0.0, value=1000.0)

    submitted = st.form_submit_button("🔮 Predecir")

# --- Mapeo de valores ---
if submitted:
    senior = 1 if senior == "Sí" else 0
    partner = 1 if partner == "Sí" else 0
    dependents = 1 if dependents == "Sí" else 0
    phone = 1 if phone == "Sí" else 0
    paperless = 1 if paperless == "Sí" else 0

    # Crear DataFrame
    new_data = pd.DataFrame([[
        gender, senior, partner, dependents, tenure, phone, multiple_lines, internet,
        online_security, online_backup, device_protection, tech_support,
        streaming_tv, streaming_movies, contract, paperless, payment,
        monthly, total
    ]], columns=feature_names)

    # Codificar variables categóricas (igual que en entrenamiento)
    for col in new_data.select_dtypes(include=["object"]).columns:
        new_data[col] = pd.factorize(new_data[col])[0]

    # Escalar datos
    new_data_scaled = scaler.transform(new_data)

    # Predicción
    pred = model.predict(new_data_scaled)[0]
    prob = model.predict_proba(new_data_scaled)[0,1]

    # --- Resultado ---
    st.subheader("📌 Resultado de la Predicción")
    if pred == 1:
        st.error(f"⚠️ El cliente tiene **alta probabilidad de churn**.\n\nProbabilidad estimada: **{prob:.2%}**")
    else:
        st.success(f"✅ El cliente probablemente **se mantendrá activo**.\n\nProbabilidad de churn: **{prob:.2%}**")
