# Explicación del Proyecto: AI Football Predictor & Monte Carlo Simulator

Este proyecto es una plataforma avanzada de análisis y predicción de fútbol basada en Inteligencia Artificial y simulación física que actualmente está configurada para el evento en curso: la **Copa Mundial de la FIFA 2026**.

---

## 🏗️ Arquitectura del Sistema

La arquitectura está dividida en cuatro capas principales que interactúan de manera fluida:

```
[ Ingesta de Datos: ingestion.py ]
               │
               ▼
[ Base de Datos: SQLite (football_predictions.db) ]
               │
               ▼
[ Procesamiento & Elo: processor.py ]
               │
               ▼
[ Modelos de Machine Learning: ensemble.py ]
               │
               ▼
[ Simulador de Monte Carlo: simulator.py ]
               │
               ▼
[ Dashboard Interactivo: Streamlit ]
```

### 1. Ingestión de Datos ([data/ingestion.py](file:///C:/Users/cesar.morado/Desktop/app-python/data/ingestion.py))
- **Base de Datos**: Se utiliza SQLite ([football_predictions.db](file:///C:/Users/cesar.morado/Desktop/app-python/football_predictions.db)) para almacenar los equipos, partidos y predicciones de manera persistente.
- **Datos de Copa del Mundo**: El script limpia la base de datos e inserta **48 selecciones nacionales** con sus calificaciones de fuerza inicial (ELO) y valores económicos de mercado estimativos (squad value).
- **Historial & Fixtures**: Se generan **800 partidos históricos** de eliminatorias y amistosos recientes para entrenar los algoritmos, además de registrar el resultado inaugural (México 2 - 0 Sudáfrica) y los partidos de hoy en adelante en estatus de "Por empezar" (`NS`).

### 2. Procesamiento de Características ([data/processor.py](file:///C:/Users/cesar.morado/Desktop/app-python/data/processor.py))
Antes de alimentar a los modelos de machine learning, cada partido se enriquece dinámicamente con métricas calculadas secuencialmente:
- **Cálculo de ELO**: Se calcula el rating ELO dinámico de cada selección antes de cada partido usando la fórmula estándar:
  $$dr = (ELO_{local} + 50) - ELO_{visitante}$$
  Actualizando los ratings de ambos equipos al finalizar cada partido.
- **Forma Reciente**: Promedio ponderado de los puntos obtenidos en los últimos 20 encuentros (dando mayor peso a los partidos más recientes).
- **Métricas de Goles y xG**: Promedio de goles y xG (goles esperados) anotados/recibidos en los partidos previos.
- **Días de Descanso y Lesiones**: Días transcurridos desde el último partido y número de bajas actuales.
- **Head-to-Head (H2H)**: Tasas históricas de victoria local, empate y visitante en encuentros directos.

### 3. Modelado Predictivo ([models/ensemble.py](file:///C:/Users/cesar.morado/Desktop/app-python/models/ensemble.py))
El corazón del sistema es un **Ensemble Blend (Mezcla de Modelos)** que mitiga los sesgos de algoritmos individuales. Entrena de forma paralela 4 tipos de arquitecturas para cada objetivo:
- **Random Forest** ([models/random_forest.py](file:///C:/Users/cesar.morado/Desktop/app-python/models/random_forest.py)): Robusto frente a sobreajuste, ideal para capturar interacciones simples.
- **XGBoost** ([models/xgboost_model.py](file:///C:/Users/cesar.morado/Desktop/app-python/models/xgboost_model.py)): Gran capacidad para estructurar árboles con gradiente de error óptimo.
- **LightGBM** ([models/lightgbm_model.py](file:///C:/Users/cesar.morado/Desktop/app-python/models/lightgbm_model.py)): Entrenamiento ultra veloz y manejo eficiente de datos tabulares complejos.
- **Neural Network (MLP)** ([models/deep_learning.py](file:///C:/Users/cesar.morado/Desktop/app-python/models/deep_learning.py)): Red Neuronal multicapa que captura relaciones no lineales complejas entre los coeficientes físicos del partido.

Cada uno predice 5 objetivos independientes:
1. `outcome`: Victoria local, Empate, Victoria visitante (clasificación multiclasificación).
2. `home_goals` y `away_goals`: Goles esperados (regresión).
3. `over_2_5` y `btts`: Probabilidades binarias para mercados secundarios.

### 4. Simulador Monte Carlo ([models/simulator.py](file:///C:/Users/cesar.morado/Desktop/app-python/models/simulator.py))
Para calcular la probabilidad exacta de marcadores exactos (ej. 2-1, 1-0), el sistema toma los goles esperados predichos por el Ensemble y ejecuta **100,000 iteraciones**:
- En cada iteración, simula los goles anotados por el local y el visitante mediante un modelo de muestreo aleatorio basado en la **Distribución de Poisson**:
  $$P(k \text{ goles}) = \frac{\lambda^k e^{-\lambda}}{k!}$$
  Donde $\lambda$ representa los goles esperados del equipo.
- Cuenta la frecuencia de cada resultado exacto simulado para proyectar la probabilidad real del marcador (ej. 12% para un 1-1).

### 5. Backtesting Estratégico ([training/backtest.py](file:///C:/Users/cesar.morado/Desktop/app-python/training/backtest.py))
Evalúa la rentabilidad financiera del modelo simulando apuestas con un capital inicial de $1,000 sobre un conjunto de test del 30% histórico:
- **Flat Betting**: Apuesta fija de $10 en cada partido con valor.
- **Criterio de Kelly Fraccionado**: Calcula la apuesta ideal basada en el "edge" (ventaja) respecto a las cuotas estimadas de las casas de apuestas:
  $$f^* = \frac{p \cdot b - q}{b} \times 0.25$$
  Donde $p$ es nuestra probabilidad, $b$ son las cuotas decimales - 1, y $q = 1-p$.

---

## 📂 Estructura del Código

- [run.py](file:///C:/Users/cesar.morado/Desktop/app-python/run.py): El punto de partida que inicializa la base de datos, ejecuta la ingesta de datos y corre el pipeline de entrenamiento.
- [config.py](file:///C:/Users/cesar.morado/Desktop/app-python/config.py): Archivo centralizado de parámetros de configuración y definición de las variables que entran al modelo.
- [database/connection.py](file:///C:/Users/cesar.morado/Desktop/app-python/database/connection.py): Configuración de esquemas y creación de tablas SQLite.
- [dashboard/app.py](file:///C:/Users/cesar.morado/Desktop/app-python/dashboard/app.py): Interfaz interactiva de Streamlit con gráficos interactivos y control de simulación en tiempo real.

---

## 🚀 Cómo Ejecutar el Proyecto

1. **Activar el Entorno Virtual**:
   En tu terminal de PowerShell, ejecuta:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. **Entrenar y Sembrar (Opcional si ya se corrió)**:
   Para re-generar datos y entrenar de nuevo los modelos:
   ```powershell
   python run.py
   ```
3. **Iniciar el Dashboard**:
   Inicia la aplicación visual de Streamlit:
   ```powershell
   streamlit run dashboard/app.py
   ```
   Una vez iniciado, abre tu navegador en **http://localhost:8501**.
