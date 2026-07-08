from fastapi import FastAPI, Request
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor

app = FastAPI(title="API Predictiva Alicorp")

modelo_rf = None

@app.on_event("startup")
def cargar_modelo():
    global modelo_rf
    print("Iniciando entrenamiento del modelo base (Versión Ligera y Blindada)...")
    
    # Mantenemos los 200 registros para proteger la RAM de Render
    np.random.seed(42)
    n_samples = 200 
    
    df = pd.DataFrame({
        'diaSemana': np.random.randint(1, 8, n_samples),
        'horaLlegada': np.random.randint(0, 24, n_samples),
        'toneladasCarga': np.random.uniform(2.0, 15.0, n_samples),
        'tipoCliente': np.random.randint(1, 4, n_samples),
        'indiceCongestion': np.random.uniform(0.1, 1.0, n_samples)
    })
    
    df['deathtime'] = (df['toneladasCarga'] * 2.5) + (df['indiceCongestion'] * 45) + np.where(df['tipoCliente']==1, 30, 10)
    
    X = df[['diaSemana', 'horaLlegada', 'toneladasCarga', 'tipoCliente', 'indiceCongestion']]
    y = df['deathtime']
    
    modelo_rf = RandomForestRegressor(n_estimators=10, max_depth=5, random_state=42)
    modelo_rf.fit(X, y)
    
    print("¡Modelo entrenado y listo para predecir!")

@app.post("/api/predecir")
async def predecir_deathtime(request: Request):
    # 1. Recibimos el JSON crudo para evitar el error 422 de validación estricta
    datos = await request.json()
    print("Datos crudos recibidos desde Java:", datos)
    
    # 2. Extraemos los valores de forma segura (soporta camelCase y snake_case)
    # Si algún dato falla, tiene un valor por defecto para que la app nunca colapse
    dia = float(datos.get('diaSemana', datos.get('dia_semana', 1)))
    hora = float(datos.get('horaLlegada', datos.get('hora_llegada', 12)))
    carga = float(datos.get('toneladasCarga', datos.get('toneladas_carga', 5.0)))
    cliente = float(datos.get('tipoCliente', datos.get('tipo_cliente', 1)))
    congestion = float(datos.get('indiceCongestion', datos.get('indice_congestion', 0.5)))
    
    # 3. Preparamos los datos para el modelo
    data = pd.DataFrame([{
        'diaSemana': dia,
        'horaLlegada': hora,
        'toneladasCarga': carga,
        'tipoCliente': cliente,
        'indiceCongestion': congestion
    }])
    
    # 4. Hacemos la predicción
    prediccion = modelo_rf.predict(data)[0]
    recomendacion = "⚠️ Peligro de Retraso: Sugerencia reprogramar." if prediccion > 60 else "✅ Ruta Óptima"
    
    # 5. Devolvemos la respuesta exacta que Java necesita
    return {
        "resultados": {
            "deathtime_estimado_minutos": round(prediccion),
            "recomendacion_sistema": recomendacion
        }
    }