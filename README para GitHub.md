# Proyecto de rendimiento académico

Predicción de la nota final con regresión lineal y del aprobado con regresión logística, a partir de `dataset_estudiantes.csv`.

## Uso en VS Code
1. Descarga todos los archivos en una misma carpeta.
2. Abre esa carpeta en Visual Studio Code.
3. Abre Terminal > Nuevo terminal.
4. Ejecuta `python -m pip install -r requirements.txt`.
5. Ejecuta `python proyecto_estudiantes.py`.
6. Consulta `INFORME_PROYECTO.md`, `resultados_metricas.json` y los gráficos.

La ejecución recalcula los resultados y sobrescribe las salidas generadas. El archivo original no se modifica. Semilla fija 42 y prueba del 20 % estratificada.

**Nota:** La clasificación utiliza las nueve variables predictoras y excluye `nota_final` para evitar fuga de información.
