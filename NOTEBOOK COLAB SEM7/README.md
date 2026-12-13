# FhalconFood – Pruebas del clasificador (S5, S6 y S7)

Proyecto de Titulación MIA · TTMZ0055-462 · Grupo 5 · Peter Cañizares, Henry Mantilla

Compara el punto de partida por reglas con un primer modelo scikit-learn (TF-IDF + regresión logística).
Positivo = "la consulta requiere asesor humano"; el error caro es no derivar (falso negativo).

## Parámetros únicos
| Parámetro | Valor |
|---|---|
| Partición | estratificada por intención **70/30** (57 entrenamiento / 25 prueba) |
| Semilla | **20261123** |
| Umbral | elegido con validación cruzada (5 pliegues) solo dentro del entrenamiento |
| Variación | 20 particiones aleatorias (semillas 1000 a 1019) |

Hay una sola función de evaluación, `evaluar()` en `eval/evaluar.py`. El cuaderno la importa, la imprime y comprueba que las cifras de la S5 siguen siendo idénticas (`results/s5_entrega/`).

## Cómo correrlo (3 pasos)
0. Clonar el repositorio: todo el código está en la raíz.
1. `pip install -r requirements.txt` (probado en Python 3.13; pandas 3.x pide Python >= 3.11)
2. Verificar que `data/` tenga el Excel del catálogo y los CSV de consultas
3. `python eval/evaluar.py` o abrir `FhalconFood_S7_Pruebas_V3.ipynb` y *Ejecutar todo*; para la S7: `python eval/explicar.py` y `python eval/verificar_anonimizacion.py`


## Validación con ventas (S6)
1. Ventas completa `validacion_ventas_s6.xlsx` (Sí/No por consulta y mensajes reales).
2. `python eval/importar_validacion.py` genera `data/consultas_s6_validadas.csv` y `data/mensajes_reales_s6.csv`.
3. Se vuelve a ejecutar el cuaderno: la sección 7 mide con las consultas validadas y con una prueba limpia sobre los mensajes reales.

## Validación con ventas (Diana Santamaría)
`validacion_ventas_s6.xlsx` es la planilla **completada por ventas**: 82 consultas revisadas una por una y 19 mensajes reales de campañas (transcritos de capturas; ver `evidencia/`, nombres tapados). `python eval/importar_validacion.py` la convierte en `data/consultas_s6_validadas.csv` y `data/mensajes_reales_s6.csv`; `python eval/evaluar.py` mide el sistema sin cambiarlo con esas marcas (`results/*ventas_reglas*`, `results/validacion_mensajes_reales_*`).

Resumen: 20 de las 82 derivaciones cambian (18 de precio, horario y ubicación: ventas dice que el bot puede responderlas solo), 11 intenciones «desconocida» quedan marcadas incorrectas sin etiqueta nueva, y 2 intenciones de mensajes reales (W004, W009) quedan por confirmar. `data/mensajes_reales_capturas_s6.csv` conserva las etiquetas que propuso el equipo antes de la revisión.


## S7 · Interpretabilidad y ética
Explica el mismo modelo de la S6 (TF-IDF + regresión logística) sin cambiarlo, con las etiquetas validadas por Diana y solo sobre mensajes que el modelo no vio (25 de prueba + 19 reales).
| Pregunta | Dónde está |
|---|---|
| ¿Qué palabras pesan? (global, SHAP por intención + oclusión por grupos) | `results/figuras/s7_shap_global_*.png`, `s7_oclusion_grupos.png`, `results/s7_shap_global_*.csv`, `s7_oclusion_grupos.csv` |
| ¿Por qué este caso? (recibo: baseline + aportes = resultado; SHAP frente a LIME) | `results/figuras/s7_recibo_*.png`, `s7_shap_vs_lime_*.png`, `results/s7_recibo_*.csv`, `s7_lime_*.csv`, `s7_cambio_minimo_Q040.csv` |
| ¿Hay un atajo? (se quita y se reentrena) | `results/s7_ablacion.csv`, `s7_brecha_producto.csv` |
Casos: **Q040** «¿Tienen disponible ácido cítrico?» (el bot respondería solo y debía derivar) y **W002**, mensaje real «ayúdeme con información de los palillos» (no reconocido).
Hallazgo: el «responde solo» depende de la fórmula de la pregunta (*tienen*, *manejan*) y del nombre del producto más que de la intención; *disponible* casi no pesa. Con 25 casos y 19 mensajes es evidencia de dirección, no una mejora probada. No se modificaron reglas ni modelo.
**Anonimización:** `python eval/verificar_anonimizacion.py` debe terminar sin hallazgos antes de subir mensajes de clientes. Los originales sin tapar no se suben al repositorio.

