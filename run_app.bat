@echo off
title Telco Churn Predict - Streamlit

REM Activar entorno virtual
call venv\Scripts\activate

REM Ejecutar la app de Streamlit
streamlit run app/app.py

REM Mantener consola abierta si ocurre un error
pause