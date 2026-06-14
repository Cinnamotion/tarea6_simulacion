import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings

# Ocultar advertencias de frecuencia para una consola limpia
warnings.filterwarnings("ignore")

# 1. Cargar los datos
print("=== INICIANDO MODELAMIENTO DE SERIE DE TIEMPO ===")
df = pd.read_csv('daily-website-visitors.csv')

# 2. Limpieza de datos: quitar comas de los miles y convertir a numérico
columnas_numericas = ['Page.Loads', 'Unique.Visits', 'First.Time.Visits', 'Returning.Visits']
for col in columnas_numericas:
    df[col] = df[col].astype(str).str.replace(',', '').astype(float)

# 3. Preparar el Índice de Fechas
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)
df.sort_index(inplace=True)

# 4. Seleccionamos la métrica 'Unique.Visits' para el pronóstico
serie_tiempo = df['Unique.Visits']
print(f"Total de registros procesados: {len(serie_tiempo)} días.")

# 4.5. Extraer y Graficar Descomposición Estacional
descomposicion = seasonal_decompose(serie_tiempo, model='multiplicative', period=7)
fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
descomposicion.observed.plot(ax=ax1, color='blue')
ax1.set_ylabel('Observado')
ax1.set_title('Descomposición de Series de Tiempo (Multiplicativa) - Visitas Únicas')
descomposicion.trend.plot(ax=ax2, color='orange')
ax2.set_ylabel('Tendencia')
descomposicion.seasonal.plot(ax=ax3, color='green')
ax3.set_ylabel('Estacionalidad')
descomposicion.resid.plot(ax=ax4, color='red')
ax4.set_ylabel('Residuos')
plt.tight_layout()
plt.savefig('grafico_descomposicion.png', bbox_inches='tight')
print("¡Descomposición estructural extraída! Gráfico exportado como 'grafico_descomposicion.png'.")

# 5. Ajustar el modelo de Suavizado Exponencial de Holt-Winters
# ¡CAMBIO CLAVE!: Usamos estacionalidad Multiplicativa ('mul') para evitar valores negativos
modelo = ExponentialSmoothing(
    serie_tiempo, 
    trend='add', 
    seasonal='mul', 
    seasonal_periods=7
)
resultado = modelo.fit()

# 6. Simular/Pronosticar escenarios futuros (Próximos 15 días)
dias_pronostico = 15
predicciones = resultado.forecast(dias_pronostico)

# 7. Graficar resultados
plt.figure(figsize=(12, 6))

plt.plot(serie_tiempo.index[-365:], serie_tiempo.values[-365:], label='Datos Históricos (Último Año)', color='blue')
plt.plot(predicciones.index, predicciones.values, label='Pronóstico (15 días)', color='red', linestyle='--', linewidth=2)

plt.title('Pronóstico de Visitas Únicas Diarias (Modelo Holt-Winters Multiplicativo)')
plt.xlabel('Fecha')
plt.ylabel('Cantidad de Visitas Únicas')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)

# Guardar la imagen
plt.savefig('grafico_series_tiempo.png', bbox_inches='tight')
print("\n¡Simulación completada! Gráfico exportado como 'grafico_series_tiempo.png'.")

# Imprimir resultados del pronóstico para la consola
print("\nPronóstico para los primeros 5 días (Multiplicativo):")
print(predicciones.head().round(0))

# 8. Calcular métricas de evaluación del modelo sobre los datos históricos
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Valores ajustados por el modelo vs reales
valores_ajustados = resultado.fittedvalues
valores_reales = serie_tiempo

rmse = np.sqrt(mean_squared_error(valores_reales, valores_ajustados))
mae = mean_absolute_error(valores_reales, valores_ajustados)

print("\n=== MÉTRICAS DE EVALUACIÓN DEL MODELO (Sobre datos de entrenamiento) ===")
print(f"Error Cuadrático Medio (RMSE): {rmse:.2f} visitas")
print(f"Error Absoluto Medio (MAE): {mae:.2f} visitas")
print("======================================================================")