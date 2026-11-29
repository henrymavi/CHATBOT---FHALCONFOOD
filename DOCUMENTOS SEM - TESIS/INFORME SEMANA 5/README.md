# FhalconFood – S5: informe de resultados preliminares

Proyecto de Titulación MIA · TTMZ0055-462 · Grupo 5 · Peter Cañizares, Henry Mantilla

Compara el punto de partida por **reglas** (S4) con un primer modelo **scikit-learn** (TF-IDF + regresión logística).
Positivo = "la consulta requiere asesor humano"; el error caro es no derivar (falso negativo).

## Cómo correrlo (3 pasos)
1. `pip install -r requirements.txt` (probado en Python 3.13; pandas 3.x pide Python >= 3.11)
2. Verificar que `data/` tenga `LISTADO PRODUCTOS SEP26.xlsx` y `consultas_s5.csv`
3. `python eval/evaluar.py`  →  escribe en `results/` con fecha y semilla en el nombre

## Estructura
- `data/` – catálogo (SHA-256 igual al de S4) y 82 consultas (`validado_negocio = pendiente`)
- `eval/evaluar.py` – único script de evaluación (partición 70/30 estratificada, semilla 20261123)
- `results/` – tabla de resultados, barrido de umbral, sensibilidad a la partición, predicciones, registro de ejecución
- `exploracion/` – cuaderno ejecutado de apoyo (comparación de intención, registro de 22 casos, mejoras)
- `requirements.txt` – versiones exactas

## Advertencias
Las consultas son un borrador asistido por IA. Diana Santamaría (gerente ejecutiva de ventas) las revisó de forma global y estima que cerca del 75 % son acertadas; falta la marca consulta por consulta (`validado_negocio` sigue en `pendiente`). La prueba tiene 25 casos (4 que no requieren asesor): las cifras son indicativas.
