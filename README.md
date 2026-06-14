# Tarea 6: Análisis y Simulación de Series de Tiempo

Este repositorio contiene la solución algorítmica y el análisis estadístico para la **Tarea 6 de INFO1191 (Simulación)**. Se implementa un modelo de **Suavizado Exponencial de Holt-Winters (Multiplicativo)** para pronosticar el tráfico web diario de un sitio educativo.

## Requisitos

El script requiere de las siguientes librerías científicas de Python:
- `pandas` (Manipulación de series de tiempo y *DataFrames*)
- `numpy` (Cómputo matricial)
- `matplotlib` (Visualización de datos)
- `statsmodels` (Motor de modelado econométrico y series de tiempo)
- `scikit-learn` (Evaluación de métricas de error)

Puedes instalarlas usando:
```bash
pip install pandas numpy matplotlib statsmodels scikit-learn
```

## Estructura del Modelo

El proyecto se basa en el modelado temporal de la métrica de **Visitas Únicas** extraída de un historial de 5 años. Se utilizaron los siguientes enfoques:
1. **Descomposición Estructural:** Separación de la señal en **Tendencia**, **Estacionalidad (7 días)** y **Residuos**.
2. **Suavizado Exponencial:** Modelo iterativo de *Holt-Winters* con estacionalidad multiplicativa, ideal para evitar pronósticos absurdos (como valores negativos) durante las caídas de demanda de los fines de semana.

### Parámetros del Script
Las variables principales están definidas en `simulacion_series.py`:
- **Base de datos:** `daily-website-visitors.csv`.
- **Frecuencia Estacional:** Período de 7 días (`seasonal_periods=7`).
- **Horizonte de Pronóstico:** Días a simular hacia el futuro (15 días por defecto).

## Ejecución

Para iniciar la simulación temporal, el ajuste algorítmico y el cálculo de métricas, ejecuta:

```bash
python simulacion_series.py
```

## Salidas del Script

Al ejecutarse, el programa genera múltiples salidas tanto analíticas como visuales:
1. **Reporte en Consola:** 
   - Proyección diaria del tráfico para los primeros 5 días simulados.
   - **Métricas de Evaluación:** Error Cuadrático Medio (RMSE) y Error Absoluto Medio (MAE).
2. **Gráfico Estadístico (`grafico_series_tiempo.png`):** Curva histórica del último año y proyección en rojo de la demanda futura.
3. **Gráfico de Descomposición (`grafico_descomposicion.png`):** Panel múltiple que desglosa la serie empírica en Tendencia, Estacionalidad pura y Ruido residual.
