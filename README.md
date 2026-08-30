# STARWARS_AUTOCALLS

Estimación de duración media real de productos autocallables (avg_duration_months) hasta su cancelación anticipada o vencimiento.

## Estructura del repositorio

- `src/preprocessing.py` — carga y limpieza de los 3 CSVs de origen
- `src/integration.py` — integración de las 3 tablas (explode + joins + agregación)
- `src/train.py` — entrenamiento del modelo y guardado del artefacto
- `src/api.py` — API de inferencia (FastAPI)
- `models/` — artefacto del modelo entrenado (.pkl) y columnas de features
- `data/raw/` — CSVs de origen
- `notebooks/eda.ipynb` — exploración de datos

## Cómo reproducir

### 1. Instalar dependencias
pip install -r requirements.txt

### 2. Entrenar el modelo
Desde la raíz del repositorio, con los 3 CSVs en `data/raw/`:
python -m src.train

Esto ejecuta el pipeline completo desde la carga de los datos hasta la evaluación imprimiendo el MAE/RMSE en el conjunto de test. También guarda el modelo en `models/random_forest_model.pkl` y la lista de columnas esperadas en `models/feature_columns.json`.


### 3. Levantar la API
Se puede levantandar mediante: uvicorn src.api:app --reload
La API queda disponible en `http://127.0.0.1:8000`.
Endpoints:
- `GET /health` — comprobación de que el servicio está activo.
- `POST /predict` — recibe las características de una RFQ y devuelve la
  duración media real estimada (`avg_duration_months`).

## Resultados

## Resultados

| Modelo | MAE (meses) |
|---|---|
| Predicción ingenua (media) | 17.93 |
| Regresión lineal | 9.90 |
| Random Forest | 5.36 |

Los hiperparámetros de Random Forest se ajustaron con `GridSearchCV` usando `TimeSeriesSplit` ; la mejorasobre los valores por defecto fue marginal, lo que sugiere que el modelo es robusto a la elección exacta de hiperparámetros.


## Qué variables importan

Las features con mayor importancia en el modelo final son:

1.  `nominal_maturity_months` (derivado de end_date - start_date): marca el límite máximo posible de duración real. Se comprobó mediante un scatter plot que la relación con el target no era determinista.

2. `product_type` (especialmente "Wretched Hive Digital"): productos diferentes tienen duraciones medias claramente distintas.

3. Volatilidades de la cesta (`vol_max`, `structural_vol_mean`, `vol_min`).

Por otro lado, las menos importantes son `notional_credits` y `basket_type`, con una importancia casi nula, ya que el importe de invertido o el tipo de cesta por sí solos no parecen determinar cuánto tarda en cancelarse el producto.

## Limitaciones

- Se ha entrenado el modelo solo con las RFQs ejecutadas (55% del total), por lo que las no ejecutadas podrían tener características diferentes.
- Se excluyeron `counterparty` y `trader_id` como features: no hay motivo de negocio por el que quién gestionó o pidió la RFQ deba influir en cuánto dura el producto y además contenían muchos valores distintos, por lo que no aportaban información al modelo.
- El modelo depende fuertemente de `nominal_maturity_months`, si en producción llegan RFQs con vencimientos fuera del rango visto en entrenamiento, la fiabilidad de la predicción es incierta.