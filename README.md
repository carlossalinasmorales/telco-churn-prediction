# 📊 Telco Customer Churn Prediction

Este proyecto implementa un modelo de **Machine Learning** para predecir la **probabilidad de abandono de clientes (churn)** en una empresa de telecomunicaciones, utilizando el famoso dataset público de *Telco Customer Churn*.

La solución incluye:
✅ Un pipeline de preprocesamiento y entrenamiento en **Python (scikit-learn)**
✅ Un modelo final de **Regresión Logística** (mejor desempeño en pruebas)
✅ Archivos guardados (`.pkl`) para producción
✅ Una aplicación interactiva con **Streamlit** para predicciones en tiempo real

---

## 🚀 Tecnologías utilizadas

- **Python 3.10+**
- **pandas, numpy** (manejo de datos)
- **scikit-learn** (modelado, métricas, escalado)
- **joblib** (persistencia de modelos)
- **Streamlit** (interfaz interactiva)

---

## 📂 Estructura del proyecto

```
telco-churn-prediction/
│
├── data/                          # Dataset original
│   └── Telco-Customer-Churn.csv
├── models/                        # Modelos entrenados
│   ├── churn_model.pkl           # Modelo final entrenado
│   ├── scaler.pkl                # Scaler usado en preprocesamiento
│   └── feature_names.pkl         # Orden y nombres de las variables
├── notebooks/                     # Análisis exploratorio
│   └── analisis.ipynb
├── src/                          # Código fuente
│   └── churn-model.py           # Script de entrenamiento
├── app/                          # Aplicación web
│   └── app.py                   # Aplicación principal en Streamlit
├── requirements.txt              # Dependencias del proyecto
├── run_app.bat                  # Script para ejecutar la app (Windows)
└── README.md                    # Documentación del proyecto
```

---

## 🧪 1. Entrenamiento del modelo

El entrenamiento se realiza con el script `src/churn-model.py`, que:

1. **Carga y limpia** los datos del dataset Telco Customer Churn
2. **Convierte variables categóricas** en valores numéricos usando LabelEncoder
3. **Escala las variables** numéricas con StandardScaler
4. **Entrena un modelo de Regresión Logística** con parámetros optimizados
5. **Guarda el modelo, scaler y nombres de features** en archivos `.pkl`

### Ejecutar entrenamiento:

```bash
python src/churn-model.py
```

---

## 📊 2. Resultados del modelo

El modelo de **Regresión Logística** fue seleccionado como modelo final por su:

- **Simplicidad explicativa** - Fácil de interpretar para stakeholders
- **Buen rendimiento** - Balance entre precisión y recall
- **Estabilidad** - Resultados consistentes en diferentes muestras
- **Eficiencia** - Rápido entrenamiento y predicción

### Métricas de rendimiento:
- **Accuracy**: ~80%
- **ROC-AUC**: ~84%
- **Precision**: ~64%
- **Recall**: ~53%

---

## 🖥️ 3. Aplicación con Streamlit

La aplicación web permite ingresar los datos de un cliente y obtener la probabilidad de churn en tiempo real.

### Ejecutar la aplicación:

**Opción 1 - Script automático (Windows):**
```bash
run_app.bat
```

**Opción 2 - Comando directo:**
```bash
streamlit run app/app.py
```

### Funcionalidades:

- **Formulario interactivo** → Introducir datos de un cliente de forma intuitiva
- **Resultados explicativos** → Probabilidad de churn y recomendación clara
- **Interfaz amigable** → Diseñada para usuarios no técnicos
- **Validación de datos** → Campos con restricciones y ayuda contextual

---

## 📦 4. Instalación

### 1. Clonar el repositorio:

```bash
git clone https://github.com/usuario/telco-churn-prediction.git
cd telco-churn-prediction
```

### 2. Crear entorno virtual:

**Windows:**
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Mac/Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Instalar dependencias:

```bash
pip install -r requirements.txt
```

### 4. Instalar Streamlit (si no está incluido):

```bash
pip install streamlit
```

---

## 🎯 5. Uso de la aplicación

1. **Ejecutar la aplicación** con `streamlit run app/app.py`
2. **Completar el formulario** con los datos del cliente:
   - Información demográfica (género, edad, dependientes)
   - Características del servicio (internet, teléfono, streaming)
   - Información contractual (tipo de contrato, método de pago)
   - Datos financieros (cargos mensuales y totales)
3. **Hacer clic en "Predecir"** para obtener el resultado
4. **Interpretar el resultado**:
   - **Verde**: Cliente probablemente se mantendrá activo
   - **Rojo**: Cliente con alta probabilidad de churn

---

## ⚠️ Notas importantes

- Este modelo se entrenó con el dataset **Telco Customer Churn** de Kaggle
- Los resultados son **aproximados** y no garantizan certeza al 100%
- En un entorno de producción, se recomendaría:
  - Aplicar técnicas de balanceo de clases (SMOTE)
  - Optimizar hiperparámetros
  - Implementar validación cruzada más robusta
  - Añadir explicabilidad del modelo (SHAP/LIME)
  - Retrenar periódicamente con datos actualizados

---

## 📈 Próximas mejoras

- [ ] Implementar más algoritmos de ML (Random Forest, XGBoost)
- [ ] Añadir dashboard de métricas del modelo
- [ ] Implementar explicabilidad con SHAP
- [ ] Crear API REST para integración
- [ ] Añadir base de datos para persistencia de predicciones
- [ ] Implementar sistema de monitoreo del modelo

---

## 📄 Licencia

Este proyecto está bajo la Licencia MIT. Ver el archivo `LICENSE` para más detalles.

---




