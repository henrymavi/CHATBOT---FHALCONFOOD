# Normalización de jergas antes del modelo

Esto es la ayuda que quedé de darles el 7 de diciembre, cuando Peter propuso enseñarle al usuario a
escribir y les dije que no: al cliente no se le ponen pasos. La alternativa es esta —un diccionario
determinista que se aplica antes del modelo—, sin meter otro LLM en el medio.

Está en la carpeta `normalizacion_jergas/` y no toca nada de lo que ya tienen: se puede usar desde el
notebook o desde los scripts, y si no sirve, se borra la carpeta y no pasa nada.

## Cómo se corre

```bash
# 1) comprobar que funciona
python normalizacion_jergas/normalizar_jergas.py --autotest

# 2) ver el efecto en una frase
python normalizacion_jergas/normalizar_jergas.py --texto "ola amigo el paq de azucar xfis"

# 3) correrlo sobre un CSV de consultas
python normalizacion_jergas/normalizar_jergas.py --archivo consultas.csv --columna consulta
```

La tercera opción deja `consultas_normalizadas.csv` con cuatro columnas nuevas: el texto normalizado,
qué cambios se aplicaron, los marcadores de intención encontrados y el original intacto.

## Qué hace, en este orden

1. Minúsculas y espacios colapsados.
2. Abreviaturas de WhatsApp por palabra completa: `xfa`→por favor, `paq`→paquete, `x`→por, `ls`→las,
   `coti`→cotización, `dispo`→disponibilidad.
3. Fórmulas coloquiales: `me regala`→me da, `vamos de`→precio de, `a como`→a qué precio,
   `me ayuda con`→solicito.
4. Erratas conocidas de una lista cerrada: `porfavor`, `nesesito`, `presio`, `dirrecion`, `ola`.
5. Respuestas cortas solo cuando el mensaje es corto: `de una`→sí.
6. Si se pide con `--sin-muletillas`, quita saludos y «por favor».

## Qué NO hace, a propósito

- **No toca nombres de producto.** `aceituna`, `canguil`, `afrecho`, `achiote` están en `no_tocar`:
  si se reescriben, el modelo deja de reconocer el producto.
- **No adivina.** Solo cambia lo que está en las listas. Una palabra desconocida se queda como está,
  aunque parezca un error.
- **No convierte la pregunta en la respuesta.** `me ayuda con información` pasa a `solicito`, no a
  `necesito comprar`: la normalización no debe empujar hacia la etiqueta que quieren predecir.
- **No reordena la frase** ni quita palabras de negocio.

## Cómo se mete en el pipeline

En la etapa de limpieza, antes de vectorizar:

```python
import sys
sys.path.append("normalizacion_jergas")
from normalizar_jergas import normalizar

texto_limpio, cambios = normalizar(consulta)
# texto_limpio va al TF-IDF o al transformer; cambios va a la columna de auditoría
```

Guarden siempre el original al lado. Si un día el modelo cambia una predicción, tienen que poder
mostrar si fue por el texto o por el modelo.

## Cómo saber si sirve

No se fíen de la impresión. Con la misma partición, la misma semilla y el mismo modelo:

1. Corran el baseline sin normalización y anoten F1 macro y recall de la clase Alta.
2. Corran con normalización y comparen las mismas dos métricas.
3. Miren la matriz de confusión: si la normalización solo sube el total pero pierde la clase Alta, no
   sirve para el negocio.
4. Si no hay diferencia, no la metan. Es una ayuda, no un requisito.

Con las 101 consultas que tienen (82 de borrador y 19 reales) la regla que más se activó fue
`me ayuda con`→`solicito`, y 16 de las 101 cambiaron. Eso no dice todavía si mejora el modelo: eso
sale de la comparación del punto anterior.

## Cómo ampliarlo

El léxico está en `jergas_ec.json` y se edita sin tocar el código. La regla para agregar algo:

- Si es una forma de escribir lo mismo (`xfa`, `porfavor`, `nesesito`), va en `abreviaturas` o
  `typos_conocidos`.
- Si es una fórmula de cortesía del negocio (`me regala`, `ayúdeme con`), va en `coloquiales`.
- Si es un producto o una marca, va en `no_tocar` y no se reescribe nunca.

Cada término que agreguen debería salir de un mensaje real que vieron, no de una lista de internet.
Y cuando agreguen uno, corran `--autotest` para no romper los que ya funcionaban.
