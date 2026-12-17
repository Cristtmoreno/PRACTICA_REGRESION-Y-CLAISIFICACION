# Predicción del rendimiento académico mediante regresión lineal y logística

**Proyecto de Machine Learning | Datos: dataset_estudiantes.csv**

## 1. Objetivos
Se construyen dos modelos supervisados con nueve variables explicativas: (1) regresión lineal para estimar `nota_final` en escala 0–100 y (2) regresión logística para estimar `aprobado`, definido como nota final ≥ 60. No se utiliza ninguna variable objetivo como predictor de la otra.

## 2. Análisis exploratorio
Se analizan 1.000 registros, 11 columnas, 898 aprobados (89,8 %) y 102 suspensos (10,2 %). La nota media es 71,44 y la mediana 71,40. El conjunto contiene valores ausentes: 100 en horario de estudio preferido y 50 en estilo de aprendizaje; las demás cantidades exactas constan en `resultados_metricas.json`. Los gráficos de distribución, dispersión y correlación están en `graficos_eda.png`. Se observa una asociación positiva entre horas de estudio y nota, que no debe interpretarse como causalidad.

## 3. Preprocesamiento
- Lectura del CSV y conversión de columnas numéricas.
- Normalización de espacios en categorías y tratamiento de valores vacíos.
- Eliminación de duplicados completos, comprobación del rango de notas y consistencia de `aprobado` con el umbral 60.
- Separación 80 % entrenamiento / 20 % prueba con estratificación según aprobado, semilla 42.
- Imputación de mediana para variables numéricas, moda para categóricas; estandarización de numéricas y One-Hot Encoding para categorías.
- Todos los ajustes de imputación, escalado y codificación se hacen **dentro de los pipelines**, utilizando únicamente el entrenamiento en cada partición. Se evita la fuga de información.

## 4. Regresión lineal: entrenamiento y validación
Se utiliza `LinearRegression` de scikit-learn y validación cruzada de cinco pliegues en entrenamiento. El test se reserva hasta la evaluación final. Las predicciones se limitan a 0–100 para respetar la escala académica.

| Métrica en prueba | Valor |
|---|---:|
| MAE | 6,069 |
| RMSE | 7,399 |
| R² | 0,403 |
| MAE referencia (media) | 7,883 |
| MAE validación cruzada, media | 6,061 |
| R² validación cruzada, media | 0,352 |

La regresión mejora el error medio respecto a predecir siempre la nota media, pero su R² muestra capacidad explicativa moderada. Véanse dispersión real/predicha y residuos en `graficos_modelos.png`. `importancia_variables.csv` contiene la importancia por permutación medida como aumento del MAE; no equivale a un efecto causal.

## 5. Regresión logística: entrenamiento y validación
Se utiliza `LogisticRegression` con `class_weight='balanced'` para compensar la desigualdad de clases. Se valida con cinco pliegues estratificados. La clase positiva es aprobar.

| Métrica en prueba | Valor |
|---|---:|
| Accuracy | 0,700 |
| Precision | 0,948 |
| Recall | 0,706 |
| F1 | 0,809 |
| ROC-AUC | 0,812 |
| Accuracy referencia (clase mayoritaria) | 0,900 |
| F1 validación cruzada, media | 0,842 |
| AUC validación cruzada, media | 0,809 |

Matriz de confusión (filas reales, columnas predichas, orden 0/1): TN=13, FP=7, FN=53, TP=127. La exactitud es inferior al clasificador trivial de mayoría porque se ha dado más peso a la clase minoritaria. No sería correcto afirmar que este modelo es superior en accuracy; la utilidad depende de cuánto cueste confundir suspensos y aprobados. La curva ROC y la matriz están en `graficos_modelos.png`.

## 6. Conclusiones y limitaciones
1. La regresión lineal predice la nota con un error medio de aproximadamente 6 puntos y mejora la referencia básica.
2. La logística obtiene un AUC de 0,812, pero sacrifica exactitud general para intentar reconocer la clase minoritaria.
3. Las asociaciones observadas no prueban causalidad ni permiten concluir que modificar un hábito produzca una mejora concreta.
4. El conjunto tiene una marcada desproporción de clases. Para uso real convendría ajustar el umbral de decisión exclusivamente con validación, estudiar sensibilidad/especificidad y evaluar datos de nuevos cursos.
5. La comparación entre modelos no debe hacerse directamente por MAE frente a F1: responden a objetivos distintos.

## 7. Reproducibilidad
Colocar `dataset_estudiantes.csv`, `proyecto_estudiantes.py` y `requirements.txt` en la misma carpeta. Instalar dependencias con `pip install -r requirements.txt` y ejecutar `python proyecto_estudiantes.py`. Se generan gráficos, métricas JSON, predicciones de prueba, importancias y los dos modelos entrenados. Se requiere Python 3.10 o superior. No cargar archivos `.joblib` de origen desconocido.

## 8. Entregables
`proyecto_estudiantes.py`, `dataset_estudiantes.csv`, `requirements.txt`, `resultados_metricas.json`, `predicciones_test.csv`, `importancia_variables.csv`, `graficos_eda.png`, `graficos_modelos.png`, `modelo_regresion.joblib`, `modelo_clasificacion.joblib`.
