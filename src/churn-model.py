import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

# --- 1. Cargar dataset ---
df = pd.read_csv("../data/Telco-Customer-Churn.csv")

# --- 2. Preprocesamiento ---
# Quitar columnas irrelevantes
df = df.drop(columns=["customerID"])

# Codificar variables categóricas
for col in df.select_dtypes(include=["object"]).columns:
    if col != "Churn":
        df[col] = LabelEncoder().fit_transform(df[col])

# Target binario
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Features y target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Escalado
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- 3. Entrenar modelo final ---
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_scaled, y)

# --- 4. Guardar artefactos ---
joblib.dump(model, "../models/churn_model.pkl")
joblib.dump(scaler, "../models/scaler.pkl")
joblib.dump(list(X.columns), "../models/feature_names.pkl")

print("Modelo entrenado y guardado como churn_model.pkl")
