"""Normalización de jergas y modismos antes del modelo (ayuda del tutor, S7).

Por qué existe: en la S6 quedó claro que el modelo falla con las formas de escribir de la gente
(«El paq de sobre manila x cuanto ?», «vamos de ls aceitunas»). Meter otro LLM en el medio agrega
complejidad y un punto de falla; un diccionario determinista antes del modelo resuelve la mayor
parte del ruido y es auditable: se puede mostrar qué cambió y por qué.

Qué hace, en este orden:
  1. Minúsculas y espacios colapsados.
  2. Expansión de abreviaturas de WhatsApp (xfa, paq, ls, x, q…) por palabra completa.
  3. Reescritura de fórmulas coloquiales («me regala», «vamos de», «me ayuda con»).
  4. Corrección de erratas conocidas (lista cerrada, no adivina).
  5. Quita muletillas de saludo («buenas tardes», «por favor») SOLO si se pide con --sin-muletillas.
  6. Deja el texto original en una columna aparte, siempre.

Lo que NO hace, a propósito: no toca nombres de producto, no corrige palabras que no estén en las
listas y no reordena la frase. Si una consulta no cambia, es que no hacía falta.

Uso:
    python normalizacion_jergas/normalizar_jergas.py --autotest
    python normalizacion_jergas/normalizar_jergas.py --archivo consultas.csv --columna consulta
    python normalizacion_jergas/normalizar_jergas.py --texto "ola amigo el paq de azucar xfis"
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

BASE = Path(__file__).resolve().parent
LEXICO = BASE / "jergas_ec.json"


def sin_tildes(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", str(texto))
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def cargar_lexico(ruta: Path = LEXICO) -> dict:
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def normalizar(texto: str, lexico: dict | None = None, quitar_muletillas: bool = False) -> tuple[str, list[str]]:
    """Devuelve (texto_normalizado, lista de cambios aplicados)."""
    lex = lexico or cargar_lexico()
    original = str(texto or "")
    plano = re.sub(r"\s+", " ", sin_tildes(original).lower()).strip()
    cambios: list[str] = []

    # 1) erratas conocidas primero, para que luego las reglas de palabra completa las vean ya limpias
    for mal, bien in (lex.get("typos_conocidos") or {}).items():
        patron = r"\b" + re.escape(sin_tildes(mal)) + r"\b"
        if re.search(patron, plano):
            plano = re.sub(patron, sin_tildes(bien), plano)
            cambios.append(f"{mal}→{bien}")

    # 2) fórmulas coloquiales (frases completas, antes que las palabras sueltas)
    for frase, reemplazo in sorted((lex.get("coloquiales") or {}).items(), key=lambda kv: -len(kv[0])):
        f = sin_tildes(frase)
        if not f.strip():
            continue
        patron = r"\b" + re.escape(f) + r"\b"
        destino = sin_tildes(reemplazo).strip()
        if re.search(patron, plano) and destino != f:
            plano = re.sub(patron, destino, plano)
            cambios.append(f"{frase}→{reemplazo or '(se quita)'}")

    # 3) abreviaturas por palabra completa
    for corta, larga in (lex.get("abreviaturas") or {}).items():
        c = sin_tildes(corta).strip()
        if not c:
            continue
        patron = r"\b" + re.escape(c) + r"\b"
        if re.search(patron, plano):
            plano = re.sub(patron, sin_tildes(larga), plano)
            cambios.append(f"{corta}→{larga}")

    # 3b) respuestas cortas: «de una» solo significa «sí» cuando la frase entera es eso
    if len(plano.split()) <= 6:
        for frase, reemplazo in (lex.get("respuesta_corta") or {}).items():
            patron = r"\b" + re.escape(sin_tildes(frase)) + r"\b"
            if re.search(patron, plano):
                plano = re.sub(patron, sin_tildes(reemplazo), plano)
                cambios.append(f"{frase}→{reemplazo} (respuesta corta)")

    # 4) muletillas, solo si se piden
    if quitar_muletillas:
        for m in lex.get("muletillas") or []:
            patron = r"\b" + re.escape(sin_tildes(m)) + r"\b"
            if re.search(patron, plano):
                plano = re.sub(patron, " ", plano)
                cambios.append(f"{m}→(se quita)")

    plano = re.sub(r"\s+", " ", plano).strip()
    plano = re.sub(r"\s+([,.;:!?])", r"\1", plano)
    return plano, cambios


def intenciones(texto_normalizado: str, lexico: dict | None = None) -> list[str]:
    """Marcadores de intención presentes, en orden de aparición. Sirve para explicar, no para decidir."""
    lex = lexico or cargar_lexico()
    texto = sin_tildes(texto_normalizado)
    halladas = []
    for etiqueta, pistas in (lex.get("marcadores_intencion") or {}).items():
        for pista in pistas:
            if sin_tildes(pista) in texto:
                halladas.append(etiqueta)
                break
    return halladas


def autotest() -> int:
    lex = cargar_lexico()
    casos = [
        ("El paq de sobre manila x cuanto ?", "paquete", "cuanto"),
        ("ola amigo el paq de azucar xfis", "por favor", "azucar"),
        ("Buenas tardes porfavor me puede ayudar con informacion sobre el azucar impalpable", "solicito", "informacion"),
        ("vamos de ls aceitunas", "precio de las aceitunas", None),
        ("me regala una cotizacion de aceite en bidon de 20 litros", "me da una cotizacion", None),
        ("nesesito coti de mayonesa", "necesito cotizacion", None),
        ("Cuanto x la caja de fideo", "cuanto por la caja", None),
        ("a como esta el kilo de durazno", "a que precio esta el kilo", None),
        ("dispo de canguil para microondas?", "disponibilidad", "canguil"),
        ("xfa me ayuda con la dirrecion", "por favor solicito la direccion", None),
        ("de una, mandame 2 cajas", "si, mandame 2 cajas", None),
        ("el precio de una libra de tallarin", "precio de una libra de tallarin", None),
    ]
    fallos = 0
    for entrada, esperado_a, esperado_b in casos:
        salida, cambios = normalizar(entrada, lex)
        ok = esperado_a in salida and (esperado_b is None or esperado_b in salida)
        print(("PASA " if ok else "FALLA") + f"  {entrada!r} -> {salida!r}")
        if not ok:
            fallos += 1
            print(f"        esperaba {esperado_a!r}" + (f" y {esperado_b!r}" if esperado_b else ""))
        if cambios:
            print(f"        cambios: {', '.join(cambios[:6])}")
    print(f"\n{len(casos) - fallos}/{len(casos)} casos pasan")
    return 0 if fallos == 0 else 1


def procesar_archivo(ruta: Path, columna: str, salida: Path, quitar_muletillas: bool) -> int:
    import csv

    lex = cargar_lexico()
    with Path(ruta).open(encoding="utf-8-sig", newline="") as fh:
        filas = list(csv.DictReader(fh))
    if filas and columna not in filas[0]:
        print(f"No existe la columna {columna!r}. Columnas: {', '.join(filas[0])}")
        return 2

    conteo: dict[str, int] = {}
    for f in filas:
        norm, cambios = normalizar(f.get(columna, ""), lex, quitar_muletillas)
        f["consulta_normalizada"] = norm
        f["cambios"] = "; ".join(cambios)
        f["intenciones"] = ", ".join(intenciones(norm, lex))
        for c in cambios:
            regla = c.split("→")[0]
            conteo[regla] = conteo.get(regla, 0) + 1

    campos = list(filas[0].keys()) if filas else []
    with Path(salida).open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)

    con_cambios = sum(1 for f in filas if f["cambios"])
    print(f"{len(filas)} filas · {con_cambios} cambiaron ({100 * con_cambios / max(1, len(filas)):.0f} %)")
    if conteo:
        print("Reglas que más se activaron:")
        for regla, n in sorted(conteo.items(), key=lambda kv: -kv[1])[:10]:
            print(f"  {n:>3}  {regla}")
    print(f"Salida: {salida}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Normaliza jergas y modismos de WhatsApp")
    ap.add_argument("--autotest", action="store_true", help="corre los casos de prueba")
    ap.add_argument("--texto", help="normaliza una sola frase y la imprime")
    ap.add_argument("--archivo", help="CSV de consultas")
    ap.add_argument("--columna", default="consulta", help="columna con el texto (por defecto: consulta)")
    ap.add_argument("--salida", default="consultas_normalizadas.csv")
    ap.add_argument("--sin-muletillas", action="store_true", help="quita saludos y 'por favor'")
    args = ap.parse_args()

    if args.autotest:
        return autotest()
    if args.texto:
        norm, cambios = normalizar(args.texto, quitar_muletillas=args.sin_muletillas)
        print("original:   ", args.texto)
        print("normalizado:", norm)
        print("cambios:    ", ", ".join(cambios) or "(ninguno)")
        print("intenciones:", ", ".join(intenciones(norm)) or "(ninguna)")
        return 0
    if args.archivo:
        return procesar_archivo(Path(args.archivo), args.columna, Path(args.salida), args.sin_muletillas)
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
