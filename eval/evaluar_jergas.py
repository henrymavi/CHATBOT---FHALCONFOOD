"""S7 · ¿Sirve el normalizador de jergas del tutor? Misma partición, misma semilla, mismo modelo y mismo umbral (0,60).
Compara: sin normalizar / normalizando / normalizando y quitando saludos (muletillas). No se ajusta el léxico con estos resultados.
Uso:  python eval/evaluar_jergas.py        (escribe results/s7_jergas_*.csv)"""
import sys, tempfile
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'normalizacion_jergas'))
import evaluar as ev
from normalizar_jergas import normalizar, cargar_lexico

RAIZ = ev.RAIZ; VAL = RAIZ/'data'/'consultas_s6_validadas.csv'; REA = RAIZ/'data'/'mensajes_reales_s6.csv'
def variante(ruta, tmp, muletillas):
    d = pd.read_csv(ruta, encoding='utf-8-sig'); lex = cargar_lexico()
    r = [normalizar(q, lex, muletillas) for q in d.consulta]
    d['consulta_original'] = d.consulta; d['consulta'] = [x[0] if x[0].strip() else q for x, q in zip(r, d.consulta)]; d['cambios'] = ['; '.join(x[1]) for x in r]
    p = Path(tmp)/f'{ruta.stem}_{"m" if muletillas else "n"}.csv'; d.to_csv(p, index=False, encoding='utf-8-sig'); return p, d

def main(salida=None):
    salida = Path(salida or RAIZ/'results'); filas = []; cambios_tot = {}; detalle = {}
    with tempfile.TemporaryDirectory() as tmp:
        for nombre, mod in [('Sin normalizar', None), ('Con normalizador', False), ('Normalizador + sin saludos', True)]:
            if mod is None: pv, pr = VAL, REA; dv = pd.read_csv(VAL, encoding='utf-8-sig'); dr = pd.read_csv(REA, encoding='utf-8-sig')
            else: pv, dv = variante(VAL, tmp, mod); pr, dr = variante(REA, tmp, mod)
            res = ev.evaluar('v2', consultas=pv, umbral=0.60)
            t = res['tabla'].iloc[-1]; s = res['sens']; sm = s.loc[[i for i in s.index if i.startswith('Modelo') and i.endswith('0.60')][0]]
            real, det = ev.validar_externo(pr, entrenamiento=pv, detalle=True)
            rm = real[real.modelo.str.startswith('Modelo')].iloc[0]
            filas.append({'variante': nombre, 'prueba25_FN': int(t.FN), 'prueba25_FP': int(t.FP), 'prueba25_F1': round(float(t.F1), 3),
                          'FN_medio_20part': float(sm[('FN', 'mean')]), 'FP_medio_20part': float(sm[('FP', 'mean')]), 'F1_medio_20part': float(sm[('F1', 'mean')]),
                          'reales_FN': int(rm.FN), 'reales_FP': int(rm.FP), 'reales_acierto_intencion': round(float(rm.acierto_intencion), 3)})
            detalle[nombre] = (dv, dr)
    out = pd.DataFrame(filas); out.to_csv(salida/'s7_jergas_comparacion.csv', index=False, encoding='utf-8-sig')
    dv = detalle['Con normalizador'][0]; dr = detalle['Con normalizador'][1]
    tot = pd.concat([dv.assign(origen='82 consultas'), dr.assign(origen='19 reales')])
    ch = tot[tot.cambios.fillna('') != ''][['origen', 'id', 'consulta_original', 'consulta', 'cambios']]
    ch.to_csv(salida/'s7_jergas_cambios.csv', index=False, encoding='utf-8-sig')
    reglas = pd.Series([c.split('→')[0] for x in ch.cambios for c in x.split('; ')]).value_counts()
    reglas.rename('veces').to_csv(salida/'s7_jergas_reglas.csv', encoding='utf-8-sig')
    # ¿cambia el reconocimiento de producto?
    cat = ((tot.consulta.map(ev.n_coincidencias) > 0) != (tot.consulta_original.map(ev.n_coincidencias) > 0)).sum()
    return out, ch, reglas, cat, len(tot)

if __name__ == '__main__':
    out, ch, reglas, cat, n = main()
    print(out.T.to_string()); print(f'\n{len(ch)} de {n} mensajes cambian'); print(reglas.head(12).to_string()); print('mensajes cuyo reconocimiento de producto cambia:', cat)
