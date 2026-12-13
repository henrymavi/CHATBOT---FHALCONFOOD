"""Evaluación FhalconFood (S5 y S6): reglas vs. TF-IDF + regresión logística.

UNA sola función de evaluación (`evaluar`) que usan tanto este script como el cuaderno:
  - partición estratificada por intención 70/30, semilla 20261123 (57 entrenamiento / 25 prueba)
  - umbral elegido SOLO con validación cruzada (5 pliegues) sobre el entrenamiento
  - 20 particiones aleatorias adicionales (semillas 1000..1019) para ver la variación
Positivo = 'la consulta requiere asesor humano'. Falso negativo = el bot responde solo cuando debía derivar.

Uso:  python eval/evaluar.py        (lee data/, escribe results/ con fecha y semilla en el nombre)
"""
import re, json, hashlib, unicodedata, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd, sklearn
from sklearn.pipeline import make_pipeline, make_union
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict

SEED = 20261123            # semilla única del proyecto (partición principal)
TEST_SIZE = 0.30           # partición 70/30
N_PARTICIONES = 20         # particiones adicionales para medir la variación (semillas 1000..1019)
RAIZ = Path(__file__).resolve().parent.parent
EXCEL = RAIZ/'data'/'LISTADO PRODUCTOS SEP26.xlsx'
CONSULTAS = RAIZ/'data'/'consultas_s5.csv'
SHA_EXCEL = '3f887f54409dbb3cb267355a4713707468877bd568924394a2af8de8dbdcf5ac'
GRID_UMBRAL = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
CLASES = ['compra', 'precio', 'disponibilidad', 'catalogo', 'desconocida']

# ---------------------------------------------------------------- utilidades de texto
def ls(s): return re.sub(r'\s+', ' ', str(s)).strip()
def clave(s):
    s = unicodedata.normalize('NFKD', str(s)); s = ''.join(c for c in s if not unicodedata.combining(c)); return ls(s).casefold()

# ---------------------------------------------------------------- catálogo (Excel externo)
def cargar_catalogo(ruta=EXCEL):
    assert hashlib.sha256(Path(ruta).read_bytes()).hexdigest() == SHA_EXCEL, 'El Excel no coincide con el de la S4'
    crudo = pd.read_excel(ruta, sheet_name='LISTA DE PRECIOS', header=None, dtype=str)
    reg = []
    for j in range(crudo.shape[1]):
        cat = crudo.iat[1, j]
        if pd.isna(cat) or not ls(cat): continue
        for i in range(2, crudo.shape[0]):
            v = crudo.iat[i, j]
            if pd.isna(v) or not ls(v): continue
            reg.append({'categoria': ls(cat), 'producto': ls(v)})
    t = pd.DataFrame(reg); t['ck'] = t.categoria.map(clave); t['pk'] = t.producto.map(clave)
    return t.drop_duplicates(['ck', 'pk']).reset_index(drop=True)

CAT = cargar_catalogo()
VACIAS = {'de','la','el','los','las','un','una','y','para','por','con','que','del','en','quiero','necesito','tienen','tiene','hay','busco','precio','cuanto','cuesta','disponible','stock','comprar','pedido','especial','condicion','condiciones','comercial','comerciales'}
def tokens(x): return {w for w in re.findall(r'[a-z0-9]+', clave(x)) if len(w) > 2 and w not in VACIAS}
TP = [tokens(p) for p in CAT.producto]; TC = [tokens(c) for c in CAT.categoria]
def n_coincidencias(q, lim=3):
    qq = tokens(q)
    if not qq: return 0
    return min(lim, sum(1 for p, c in zip(TP, TC) if 3*len(qq & p) + len(qq & c) > 0))

# ---------------------------------------------------------------- reglas v1 (S4/S5, sin cambios)
REGLAS_V1 = {'compra': ('comprar','pedido','cotizacion','cotizar','orden de compra','facturar','condicion especial','negociar','descuento'),
             'precio': ('precio','cuanto cuesta','valor','costo','tarifa'),
             'disponibilidad': ('stock','disponible','existencia','inventario','hay unidades'),
             'catalogo': ('catalogo','producto','tienen','ofrecen','busco','necesito')}
def intencion_v1(m):
    s = clave(m)
    for e in ('compra', 'precio', 'disponibilidad', 'catalogo'):
        if any(clave(p) in s for p in REGLAS_V1[e]): return e
    return 'desconocida'
def deriva_v1(m, n_items):
    return int(intencion_v1(m) != 'catalogo' or n_items == 0)

# ---------------------------------------------------------------- reglas v2 (S6: ajustes del backlog 3, 4 y 6)
# OJO: estas correcciones se escribieron mirando los fallos de las 82 consultas (en muestra).
# La mejora medida sobre ellas es optimista; la prueba honesta son los mensajes reales nuevos.
CORRECCION_ORTOGRAFICA = {'presio': 'precio', 'stok': 'stock', 'estoc': 'stock'}               # backlog 6
FUERA_DE_ALCANCE = ('reclam','factura ','incompleto','mal estado','horario','envios','entregan','fuera de')  # backlog 4
REGLAS_V2 = {'compra': REGLAS_V1['compra'] + ('adquirir','despachar','mandeme','reponer','llevar','separan','separar','abrir una cuenta','pedir','proforma'),
             'precio': REGLAS_V1['precio'] + ('a como','a cuanto','cuanto me sale','cuanto cobran','cuanto vale','cuanto sale'),
             'disponibilidad': REGLAS_V1['disponibilidad'] + ('queda','quedan','se agoto','llego','entrega inmediata','falta mucho','reciban','vuelve a haber','bodega'),
             'catalogo': ('catalogo','tienen','ofrecen','busco','necesito','necesita','manejan','venden','marcas','opciones','presentaciones')}  # sin 'producto' (backlog 3)
CANTIDAD_COMPRA = re.compile(r'\b(quiero|necesitar|necesito) \d')   # 'quiero 6 fundas', 'voy a necesitar 50 litros'
def _norm_v2(m):
    s = clave(m)
    return ' '.join(CORRECCION_ORTOGRAFICA.get(w, w) for w in re.findall(r'[a-z0-9]+', s)) + ' '
def intencion_v2(m):
    s = _norm_v2(m)
    if any(p in s for p in FUERA_DE_ALCANCE): return 'desconocida'
    if CANTIDAD_COMPRA.search(s): return 'compra'
    for e in ('compra', 'precio', 'disponibilidad', 'catalogo'):
        if any(clave(p) in s for p in REGLAS_V2[e]): return e
    return 'desconocida'
def deriva_v2(m, n_items):
    politica_catalogo_completo = 'catalogo completo' in _norm_v2(m)   # propuesta de política, por confirmar con ventas
    return int(intencion_v2(m) != 'catalogo' or n_items == 0 or politica_catalogo_completo)

REGLAS = {'v1': (intencion_v1, deriva_v1), 'v2': (intencion_v2, deriva_v2)}

# ---------------------------------------------------------------- modelo
UNIDADES = {'galon','galones','litro','litros','kilo','kilos','funda','fundas','bidon','bidones','caja','cajas','ml','kg','lb','libra','libras','gramos'}
_INTENCION_PALABRAS = {w for v in list(REGLAS_V1.values()) + list(REGLAS_V2.values()) for f in v for w in re.findall(r'[a-z0-9]+', clave(f))}
VOC_PRODUCTO = set().union(*TP, *TC) - _INTENCION_PALABRAS - VACIAS
def enmascarar(texto):
    """Backlog 5: cambia nombres de producto y unidades por marcas fijas para que no aporten ruido a la intención."""
    def f(m):
        w = clave(m.group(0))
        return 'xprod' if w in VOC_PRODUCTO else ('xunid' if w in UNIDADES else m.group(0))
    return re.sub(r'[A-Za-zÁÉÍÓÚáéíóúÑñÜü]+', f, texto)

def nuevo_modelo():
    return make_pipeline(make_union(
        TfidfVectorizer(analyzer='word', ngram_range=(1, 2), strip_accents='unicode', sublinear_tf=True),
        TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), strip_accents='unicode', sublinear_tf=True)),
        LogisticRegression(C=10, class_weight='balanced', max_iter=2000, random_state=SEED))

def deriva_modelo(clases, proba, n_items, umbral):
    """Responde solo si predice 'catalogo' con prob >= umbral y hay coincidencias; si no, deriva."""
    i_cat = list(clases).index('catalogo'); pred = np.array(clases)[proba.argmax(1)]
    auto = (pred == 'catalogo') & (proba[:, i_cat] >= umbral) & (n_items > 0)
    return (~auto).astype(int)

def metricas(y, p):
    tp = int(((y == 1) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum()); tn = int(((y == 0) & (p == 0)).sum())
    prec = tp/(tp+fp) if tp+fp else 0.0; rec = tp/(tp+fn) if tp+fn else 0.0
    f1 = 2*prec*rec/(prec+rec) if prec+rec else 0.0
    return dict(TP=tp, FN=fn, FP=fp, TN=tn, exactitud=(tp+tn)/len(y), precision=prec, recall=rec, F1=f1)

# ---------------------------------------------------------------- LA función de evaluación
def evaluar(reglas='v1', mascara=False, consultas=CONSULTAS, umbral=None):
    """Evalúa reglas y modelo con la partición 70/30 (semilla 20261123) y las 20 particiones de variación.
    reglas: 'v1' (S5) o 'v2' (S6) · mascara: enmascarar producto/unidad para el modelo ·
    umbral: None = elegirlo con CV en el entrenamiento (recall >= 95 %, mejor F1)."""
    f_int, f_der = REGLAS[reglas]
    d = pd.read_csv(consultas, encoding='utf-8-sig'); d['n_items'] = d.consulta.map(n_coincidencias)
    texto = d.consulta.map(enmascarar).values if mascara else d.consulta.values
    yi = d.intencion_real.values; yd = d.derivar_esperado.values; idx = np.arange(len(d))
    d['pred_regla'] = d.consulta.map(f_int)
    d['deriva_regla'] = [f_der(q, n) for q, n in zip(d.consulta, d.n_items)]
    itr, ite = train_test_split(idx, test_size=TEST_SIZE, stratify=yi, random_state=SEED)
    # umbral con CV dentro del entrenamiento (la prueba no se toca)
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(nuevo_modelo(), texto[itr], yi[itr], cv=skf, method='predict_proba')
    clases = sorted(set(yi)); filas = []
    for u in GRID_UMBRAL:
        mt = metricas(yd[itr], deriva_modelo(clases, oof, d.n_items.values[itr], u)); mt['umbral'] = u; filas.append(mt)
    barrido = pd.DataFrame(filas); ok = barrido[barrido.recall >= 0.95]
    elegido = float(ok.sort_values(['F1', 'umbral'], ascending=[False, False]).iloc[0].umbral) if len(ok) else float(barrido.sort_values('recall', ascending=False).iloc[0].umbral)
    if umbral is not None: elegido = float(umbral)
    m = nuevo_modelo().fit(texto[itr], yi[itr]); proba = m.predict_proba(texto[ite]); cls = m.classes_
    n_te = d.n_items.values[ite]; y_te = yd[ite]
    particion = f'estratificada por intención 70/30, semilla {SEED}'
    filas = []
    def fila(nombre, p, u):
        r = metricas(y_te, p); r.update(modelo=nombre, particion=particion, umbral=u, casos_prueba=len(ite), positivos=int(y_te.sum())); filas.append(r)
    fila('No derivar nunca', np.zeros(len(ite), int), '—')
    fila('Derivar siempre', np.ones(len(ite), int), '—')
    fila(f'Reglas {reglas}', d.deriva_regla.values[ite], '—')
    fila('TF-IDF + reg. logística (umbral 0,50)', deriva_modelo(cls, proba, n_te, 0.5), 0.5)
    fila(f'TF-IDF + reg. logística (umbral {elegido:.2f})', deriva_modelo(cls, proba, n_te, elegido), elegido)
    tabla = pd.DataFrame(filas)[['modelo','particion','umbral','casos_prueba','positivos','TP','FN','FP','TN','exactitud','precision','recall','F1']]
    # variación: 20 particiones aleatorias distintas
    rs = []
    for s in range(N_PARTICIONES):
        a, b = train_test_split(idx, test_size=TEST_SIZE, stratify=yi, random_state=1000 + s)
        mm = nuevo_modelo().fit(texto[a], yi[a]); pr = mm.predict_proba(texto[b]); nb = d.n_items.values[b]
        for nom, p in [('Derivar siempre', np.ones(len(b), int)), (f'Reglas {reglas}', d.deriva_regla.values[b]),
                       ('Modelo umbral 0,50', deriva_modelo(mm.classes_, pr, nb, 0.5)), (f'Modelo umbral {elegido:.2f}', deriva_modelo(mm.classes_, pr, nb, elegido))]:
            r = metricas(yd[b], p); r['modelo'] = nom; r['particion'] = s; rs.append(r)
    sens_crudo = pd.DataFrame(rs)
    sens = sens_crudo.groupby('modelo')[['exactitud','precision','recall','F1','FN','FP']].agg(['mean', 'std']).round(3)
    # predicciones de la prueba + etiqueta de error
    te = d.iloc[ite].copy(); te['pred_modelo'] = np.array(cls)[proba.argmax(1)]
    te['p_catalogo'] = proba[:, list(cls).index('catalogo')].round(3); te['deriva_modelo'] = deriva_modelo(cls, proba, n_te, elegido)
    te['error'] = np.select([(te.derivar_esperado == 1) & ((te.deriva_regla == 0) | (te.deriva_modelo == 0)),
                             (te.derivar_esperado == 0) & ((te.deriva_regla == 1) | (te.deriva_modelo == 1))],
                            ['FALSO NEGATIVO (no derivó)', 'FALSO POSITIVO (derivó de más)'], '')
    te['segmento'] = np.where(te.n_items > 0, 'menciona producto', 'sin producto reconocido')
    intencion = {'acierto_intencion_reglas_82': float((d.pred_regla == d.intencion_real).mean()),
                 'acierto_intencion_reglas_prueba': float((d.pred_regla.values[ite] == yi[ite]).mean())}
    meta = {'reglas': reglas, 'mascara_producto': mascara, 'umbral_elegido': elegido, 'semilla': SEED, 'test_size': TEST_SIZE,
            'n_total': len(d), 'n_entrenamiento': len(itr), 'n_prueba': len(ite), 'n_particiones_variacion': N_PARTICIONES, **intencion}
    return dict(tabla=tabla, barrido=barrido, sens=sens, sens_crudo=sens_crudo, pred=te, todas=d, meta=meta)


# ---------------------------------------------------------------- robustez ante casos de fallo conocidos (S6)
ROBUSTEZ = RAIZ/'data'/'casos_robustez_s6.csv'
def robustez(umbral=0.60, mascara=False):
    """Entrena con las 82 consultas y prueba con variantes NUEVAS de los tipos de fallo conocidos.
    Las variantes las redactó una IA conociendo las reglas v2: miden fragilidad, no desempeño real."""
    d = pd.read_csv(CONSULTAS, encoding='utf-8-sig'); r = pd.read_csv(ROBUSTEZ, encoding='utf-8-sig')
    r['n_items'] = r.consulta.map(n_coincidencias)
    f = (lambda s: s.map(enmascarar)) if mascara else (lambda s: s)
    m = nuevo_modelo().fit(f(d.consulta).values, d.intencion_real.values); pr = m.predict_proba(f(r.consulta).values)
    r['pred_modelo'] = np.array(m.classes_)[pr.argmax(1)]; r['deriva_modelo'] = deriva_modelo(m.classes_, pr, r.n_items.values, umbral)
    for v in ('v1', 'v2'):
        r[f'pred_reglas_{v}'] = r.consulta.map(REGLAS[v][0]); r[f'deriva_reglas_{v}'] = [REGLAS[v][1](q, n) for q, n in zip(r.consulta, r.n_items)]
    filas = []
    for tipo, g in list(r.groupby('tipo_caso', sort=False)) + [('TODOS', r)]:
        fila = {'tipo_caso': tipo, 'casos': len(g)}
        for nom, pi, dv in [('reglas_v1', 'pred_reglas_v1', 'deriva_reglas_v1'), ('reglas_v2', 'pred_reglas_v2', 'deriva_reglas_v2'), ('modelo', 'pred_modelo', 'deriva_modelo')]:
            fila[f'{nom}_intencion_ok'] = int((g[pi] == g.intencion_real).sum())
            fila[f'{nom}_FN'] = int(((g.derivar_esperado == 1) & (g[dv] == 0)).sum()); fila[f'{nom}_FP'] = int(((g.derivar_esperado == 0) & (g[dv] == 1)).sum())
        filas.append(fila)
    return pd.DataFrame(filas), r


def validar_externo(externo, entrenamiento=CONSULTAS, umbral=0.60, detalle=False):
    """Prueba limpia: entrena con `entrenamiento` y mide en mensajes que NO se usaron para escribir reglas ni entrenar
    (p. ej. data/mensajes_reales_s6.csv, mensajes reales de WhatsApp validados por ventas)."""
    d = pd.read_csv(entrenamiento, encoding='utf-8-sig'); x = pd.read_csv(externo, encoding='utf-8-sig'); x['n_items'] = x.consulta.map(n_coincidencias)
    m = nuevo_modelo().fit(d.consulta.values, d.intencion_real.values); pr = m.predict_proba(x.consulta.values)
    cand = {'Derivar siempre': np.ones(len(x), int), 'Reglas v1': np.array([deriva_v1(q, n) for q, n in zip(x.consulta, x.n_items)]),
            'Reglas v2': np.array([deriva_v2(q, n) for q, n in zip(x.consulta, x.n_items)]), f'Modelo umbral {umbral:.2f}': deriva_modelo(m.classes_, pr, x.n_items.values, umbral)}
    filas = []
    for nom, p in cand.items():
        r = metricas(x.derivar_esperado.values, p); r['modelo'] = nom; r['casos'] = len(x); filas.append(r)
    intenc = {'Reglas v1': x.consulta.map(intencion_v1), 'Reglas v2': x.consulta.map(intencion_v2), 'Modelo': pd.Series(np.array(m.classes_)[pr.argmax(1)], index=x.index)}
    t = pd.DataFrame(filas)[['modelo', 'casos', 'TP', 'FN', 'FP', 'TN', 'exactitud', 'precision', 'recall', 'F1']]
    t['acierto_intencion'] = [float((intenc[k.split(' umbral')[0]] == x.intencion_real).mean()) if k.split(' umbral')[0] in intenc else np.nan for k in t.modelo]
    if not detalle: return t
    det = x[['id', 'consulta', 'intencion_real', 'derivar_esperado', 'n_items']].copy()
    det['pred_reglas_v1'] = intenc['Reglas v1']; det['pred_reglas_v2'] = intenc['Reglas v2']; det['pred_modelo'] = intenc['Modelo']
    det['deriva_reglas_v2'] = cand['Reglas v2']; det['deriva_modelo'] = cand[f'Modelo umbral {umbral:.2f}']
    return t, det

# ---------------------------------------------------------------- guardado y CLI
def guardar(res, etiqueta, carpeta, fecha):
    carpeta = Path(carpeta); carpeta.mkdir(parents=True, exist_ok=True); suf = f'{etiqueta}_{fecha}_semilla{SEED}'
    res['tabla'].round(3).to_csv(carpeta/f'tabla_resultados_{suf}.csv', index=False, encoding='utf-8-sig')
    res['barrido'].round(3).to_csv(carpeta/f'barrido_umbral_entrenamiento_{suf}.csv', index=False, encoding='utf-8-sig')
    res['sens'].to_csv(carpeta/f'sensibilidad_particion_{suf}.csv', encoding='utf-8-sig')
    res['pred'].to_csv(carpeta/f'predicciones_prueba_{suf}.csv', index=False, encoding='utf-8-sig')
    return suf

def comparacion_antes_despues(configs):
    """Tabla S6: antes y después de cada ajuste (misma partición, misma semilla)."""
    filas = []
    for nombre, res in configs:
        t = res['tabla']; s = res['sens']; m = res['meta']
        u = m['umbral_elegido']
        r_reg = t[t.modelo.str.startswith('Reglas')].iloc[0]; r_mod = t[t.modelo.str.contains(f'umbral {u:.2f}'.replace('.', ','))].iloc[0] if False else t.iloc[4]
        sr = s.loc[f"Reglas {m['reglas']}"]; sm = s.loc[f'Modelo umbral {u:.2f}']
        filas.append({'configuracion': nombre, 'reglas': m['reglas'], 'enmascarado_producto': 'sí' if m['mascara_producto'] else 'no', 'umbral_modelo': u,
            'reglas_F1_prueba': r_reg.F1, 'reglas_recall_prueba': r_reg.recall, 'reglas_FN_prueba': int(r_reg.FN), 'reglas_FP_prueba': int(r_reg.FP),
            'modelo_F1_prueba': r_mod.F1, 'modelo_recall_prueba': r_mod.recall, 'modelo_FN_prueba': int(r_mod.FN), 'modelo_FP_prueba': int(r_mod.FP),
            'reglas_FN_medio_20part': sr[('FN', 'mean')], 'reglas_FP_medio_20part': sr[('FP', 'mean')], 'reglas_F1_medio_20part': sr[('F1', 'mean')],
            'modelo_FN_medio_20part': sm[('FN', 'mean')], 'modelo_FP_medio_20part': sm[('FP', 'mean')], 'modelo_F1_medio_20part': sm[('F1', 'mean')],
            'acierto_intencion_reglas_82': m['acierto_intencion_reglas_82']})
    return pd.DataFrame(filas)

def main():
    fecha = datetime.now(timezone.utc).strftime('%Y%m%d'); out = RAIZ/'results'
    configs = [('S5 (antes): reglas v1, modelo sin enmascarar', evaluar('v1', False)),
               ('S6-a: reglas v2 (cobertura, ortografía, fuera de alcance, política)', evaluar('v2', False)),
               ('S6-b: reglas v2 + enmascarado de producto en el modelo', evaluar('v2', True))]
    etq = ['s5_reglasv1', 's6a_reglasv2', 's6b_reglasv2_mascara']
    for (nom, res), e in zip(configs, etq): guardar(res, e, out, fecha)
    rob, rob_det = robustez(); rob.to_csv(out/f'robustez_s6_{fecha}_semilla{SEED}.csv', index=False, encoding='utf-8-sig'); rob_det.to_csv(out/f'robustez_s6_detalle_{fecha}_semilla{SEED}.csv', index=False, encoding='utf-8-sig')
    val = RAIZ/'data'/'consultas_s6_validadas.csv'; real = RAIZ/'data'/'mensajes_reales_s6.csv'
    if val.exists():  # etiquetas de ventas (Diana Santamaría): se mide el sistema SIN cambiarlo
        for reg in ('v1', 'v2'):
            r = evaluar(reg, False, consultas=val); guardar(r, f'ventas_reglas{reg}', out, fecha)
    cap = real if real.exists() else RAIZ/'data'/'mensajes_reales_capturas_s6.csv'
    if cap.exists():
        ent = val if val.exists() else CONSULTAS
        t_ext, d_ext = validar_externo(cap, entrenamiento=ent, detalle=True)
        t_ext.round(3).to_csv(out/f'validacion_mensajes_reales_{fecha}_semilla{SEED}.csv', index=False, encoding='utf-8-sig')
        d_ext.to_csv(out/f'validacion_mensajes_reales_detalle_{fecha}_semilla{SEED}.csv', index=False, encoding='utf-8-sig'); print(t_ext.round(3).to_string())
    comp = comparacion_antes_despues(configs); comp.round(3).to_csv(out/f'tabla_antes_despues_s6_{fecha}_semilla{SEED}.csv', index=False, encoding='utf-8-sig')
    json.dump({'fecha_utc': datetime.now(timezone.utc).isoformat(), 'semilla': SEED, 'particion': '70/30 estratificada por intención',
               'positivo': 'requiere asesor humano', 'sha256_excel': SHA_EXCEL, 'consultas_validadas_consulta_por_consulta': 82 if (RAIZ/'data'/'consultas_s6_validadas.csv').exists() else 0,
               'configuraciones': [{'nombre': n, **r['meta']} for n, r in configs],
               'versiones': {'python': platform.python_version(), 'pandas': pd.__version__, 'numpy': np.__version__, 'scikit-learn': sklearn.__version__}},
              open(out/f'registro_ejecucion_{fecha}_semilla{SEED}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(comp.round(3).T.to_string()); print(rob.to_string())

if __name__ == '__main__':
    main()
