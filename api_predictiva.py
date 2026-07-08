from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor

app = FastAPI(title="API Predictiva Alicorp")

# 1. Modelo de datos exacto que envía Java
class ViajeData(BaseModel):
    diaSemana: int
    horaLlegada: int
    toneladasCarga: float
    tipoCliente: int
    indiceCongestion: float

modelo_rf = None

@app.on_event("startup")
def cargar_modelo():
    global modelo_rf
    print("Iniciando entrenamiento del modelo base (Versión Ligera para la Nube)...")
    
    # Reducimos a 200 registros para no saturar la memoria RAM de Render
    np.random.seed(42)
    n_samples = 200 
    
    df = pd.DataFrame({
        'diaSemana': np.random.randint(1, 8, n_samples),
        'horaLlegada': np.random.randint(0, 24, n_samples),
        'toneladasCarga': np.random.uniform(2.0, 15.0, n_samples),
        'tipoCliente': np.random.randint(1, 4, n_samples),
        'indiceCongestion': np.random.uniform(0.1, 1.0, n_samples)
    })
    
    # Fórmula simulada (Peso * 2.5 + Congestión * 45 + Penalidad Cliente)
    df['deathtime'] = (df['toneladasCarga'] * 2.5) + (df['indiceCongestion'] * 45) + np.where(df['tipoCliente']==1, 30, 10)
    
    X = df[['diaSemana', 'horaLlegada', 'toneladasCarga', 'tipoCliente', 'indiceCongestion']]
    y = df['deathtime']
    
    # OPTIMIZACIÓN CLAVE: Limitamos el Random Forest a 10 árboles y profundidad de 5
    modelo_rf = RandomForestRegressor(n_estimators=10, max_depth=5, random_state=42)
    modelo_rf.fit(X, y)
    
    print("¡Modelo ligero entrenado y cargado en memoria exitosamente!")

@app.post("/api/predecir")
def predecir_deathtime(viaje: ViajeData):
    # Convertimos los datos que llegan de Java en un DataFrame
    data = pd.DataFrame([{
        'diaSemana': viaje.diaSemana,
        'horaLlegada': viaje.horaLlegada,
        'toneladasCarga': viaje.toneladasCarga,
        'tipoCliente': viaje.tipoCliente,
        'indiceCongestion': viaje.indiceCongestion
    }])
    
    # Hacemos la predicción
    prediccion = modelo_rf.predict(data)[0]
    
    # Clasificamos la alerta
    recomendacion = "⚠️ Peligro de Retraso: Sugerencia reprogramar." if prediccion > 60 else "✅ Ruta Óptima"
    
    # Devolvemos el JSON tal como lo espera Spring Boot
    return {
        "resultados": {
            "deathtime_estimado_minutos": round(prediccion),
            "recomendacion_sistema": recomendacion
        }
    }