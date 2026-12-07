 - Cómo usar el cuaderno `FhalconFood_S6_Pruebas_V2.ipynb`

Qué hace el cuaderno?
Evalúa si el chatbot debe **responder solo** o **derivar a un asesor humano** (clase positiva = "requiere asesor"). Compara tres cosas con una única función, `evaluar()` (archivo `eval/evaluar.py`):

1. Reglas: de palabras clave (v1 de la S5 y v2 de la S6).
2. Modelo: TF-IDF + regresión logística con umbral 0,60.
3. Línea base: "derivar siempre".

Pasos que ejecuta, en orden:
1. Prepara los archivos (celda 1, ver abajo).
2. Muestra el código de la función de evaluación y comprueba que las cifras de la S5 se reproducen idénticas.
3. Aplica los ajustes de la S6 y muestra la tabla antes y después.
4. Mide la robustez con 38 variantes nuevas.
5. Mide el sistema con las marcas de ventas (Diana Santamaría): 82 consultas revisadas una por una.
6. Prueba limpia con **19 mensajes reales** de campañas de WhatsApp.
7. Imprime el registro de ejecución (semilla 20261123, versiones).

Qué necesitas para correrlo?
- Opción recomendada): solo el archivo 6_repo_GitHub.zip.


- Cosas que conviene saber:
- Cifras ligeramente distintas en Colab: Colab usa otras versiones de scikit-learn y pandas que las de `requirements.txt`. Para cifras idénticas al informe, corre en local con las versiones fijas. El cuaderno compara contra la S5 y avisa si no coinciden.
- Los 19 mensajes reales no se usaron para escribir reglas ni entrenar**; son una prueba limpia. Sus nombres de clientes están tapados.
