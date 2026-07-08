# ==============================================================================
# MICROSERVICIO API: PREDICCIÓN DE TIEMPOS MUERTOS (DEATHTIMES) - ALICORP
# Framework: FastAPI
# ==============================================================================

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor

# 1. Inicializar la aplicación FastAPI
app = FastAPI(
    title="API Predictiva Logística Alicorp",
    description="Microservicio de IA para predecir Tiempos Muertos (Deathtimes) en despachos.",
    version="1.0.0"
)

# Configurar CORS (Para permitir que React o Spring Boot consuman esta API sin bloqueos)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # En producción se cambian los asteriscos por tu dominio real
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Definir el esquema de datos de entrada usando Pydantic
# Esto asegura que los datos que envíe Spring Boot/React sean correctos
class DespachoInput(BaseModel):
    dia_semana: int             # 1=Lunes, 7=Domingo
    hora_llegada: int           # 0 a 23
    toneladas_carga: float      # ej. 12.5
    tipo_cliente: int           # 1=Supermercado, 2=Mayorista, 3=Bodega
    indice_congestion: float    # 0.1 a 1.0 (1.0 es máxima congestión)

    class Config:
        schema_extra = {
            "example": {
                "dia_semana": 5,
                "hora_llegada": 10,
                "toneladas_carga": 12.0,
                "tipo_cliente": 1,
                "indice_congestion": 0.85
            }
        }

# Variable global para guardar nuestro modelo entrenado
modelo_rf = None

# 3. Entrenar el modelo al arrancar el servidor
@app.on_event("startup")
def entrenar_modelo():
    global modelo_rf
    print("Iniciando entrenamiento del modelo base...")
    
    # Generamos los datos simulados (igual que en nuestro prototipo)
    np.random.seed(42)
    n_registros = 1000
    
    data = {
        'dia_semana': np.random.randint(1, 8, n_registros),
        'hora_llegada': np.random.randint(6, 20, n_registros),
        'toneladas_carga': np.random.uniform(1.0, 15.0, n_registros),
        'tipo_cliente': np.random.choice([1, 2, 3], n_registros),
        'indice_congestion': np.random.uniform(0.1, 1.0, n_registros)
    }
    df = pd.DataFrame(data)
    
    # Target simulado
    df['tiempo_muerto_real'] = (
        (df['toneladas_carga'] * 2.5) + 
        (df['indice_congestion'] * 45) + 
        np.where(df['tipo_cliente'] == 1, 30, 10) + 
        np.random.normal(0, 10, n_registros)
    )
    df['tiempo_muerto_real'] = df['tiempo_muerto_real'].clip(lower=0).round(0)
    
    X_train = df.drop('tiempo_muerto_real', axis=1)
    y_train = df['tiempo_muerto_real']
    
    # Entrenar y guardar en memoria
    modelo_rf = RandomForestRegressor(n_estimators=100, random_state=42)
    modelo_rf.fit(X_train, y_train)
    print("¡Modelo entrenado y cargado en memoria exitosamente!")

# 4. Crear el Endpoint (Ruta) para hacer predicciones
@app.post("/api/predecir", summary="Calcula el deathtime estimado")
def predecir_deathtime(despacho: DespachoInput):
    # Verificamos que el modelo exista
    if modelo_rf is None:
        raise HTTPException(status_code=500, detail="El modelo no está cargado.")
    
    # Convertimos los datos recibidos a un DataFrame de Pandas
    datos_entrada = pd.DataFrame([{
        'dia_semana': despacho.dia_semana,
        'hora_llegada': despacho.hora_llegada,
        'toneladas_carga': despacho.toneladas_carga,
        'tipo_cliente': despacho.tipo_cliente,
        'indice_congestion': despacho.indice_congestion
    }])
    
    # Hacemos la predicción
    prediccion = modelo_rf.predict(datos_entrada)[0]
    tiempo_estimado = round(prediccion, 0)
    
    # Lógica de sugerencia comercial
    sugerencia = "✅ Ruta Óptima"
    if tiempo_estimado > 60:
        sugerencia = "⚠️ Peligro de Retraso: Sugerencia reprogramar."
    
    # Devolvemos la respuesta al cliente (Spring Boot o React) en formato JSON
    return {
        "status": "success",
        "datos_recibidos": despacho.dict(),
        "resultados": {
            "deathtime_estimado_minutos": tiempo_estimado,
            "horas_estimadas": round(tiempo_estimado / 60, 1),
            "recomendacion_sistema": sugerencia
        }
    }

# 5. Endpoint de prueba para saber si la API está viva
@app.get("/", summary="Health check")
def health_check():
    return {"mensaje": "API Predictiva de Alicorp funcionando correctamente"}