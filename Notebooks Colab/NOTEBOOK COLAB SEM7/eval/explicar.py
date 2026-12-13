"""S7 · Interpretabilidad del modelo de texto (TF-IDF + regresión logística) de FhalconFood.

Responde tres preguntas con el mismo modelo, la misma partición 70/30 y la misma semilla que `evaluar.py`:
  1. ¿Qué pesa en general?            -> shap_global (SHAP por intención) y oclusion_grupos (cuánto baja el acierto al quitar un grupo de palabras)
  2. ¿Por qué este caso?              -> recibo_exacto (reparto exacto de Shapley por palabra) y lime_caso (aproximación local)
  3. ¿Qué pasa si quito la sospechosa? -> ablacion (reentrena sin esas palabras y mide acierto y brecha)
Uso:  python eval/explicar.py   (escribe tablas y gráficos en results/ y results/figuras/)"""
import re, sys, itertools, math, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluar as ev

RAIZ = ev.RAIZ
UMBRAL = 0.60
VALIDADAS = RAIZ/'data'/'consultas_s6_validadas.csv'
REALES = RAIZ/'data'/'mensajes_reales_s6.csv'

# Grupos de palabras para medir importancia global por oclusión (se quitan del texto de prueba y se mide cuánto baja el acierto)
GRUPOS = {
    'Marco de la pregunta (tienen, manejan, qué, para, que, algo)': r'\b(tienen|manejan|qu[eé]|para|algo)\b',
    'Palabras de precio (cuánto, precio, cuesta, vale, valor, costo)': r'\b(cu[aá]nto|precios?|cuesta|vale|valor|costo|cotizaci[oó]n)\b',
    'Palabras de compra (necesito, quiero, pedido, orden, comprar)': r'\b(necesito|quiero|quisiera|comprar|pedido|orden|llevar|adquirir|cierren)\b',
    'Palabras de disponibilidad (hay, disponible, existencia, stock)': r'\b(hay|disponibles?|existencias?|stock|bodega|unidades|falta|reciban)\b',
    'Saludo y cortesía (hola, buenas, favor, gracias)': r'\b(hola|buenos|buenas|buen|d[ií]as?|tardes|noches|porfavor|favor|gracias)\b',
    'Signos de pregunta (¿ ?)': r'[¿?]',
    'Cantidades y números': r'\b\d+(?:[.,]\d+)?\b',
}
MARCO = GRUPOS['Marco de la pregunta (tienen, manejan, qué, para, que, algo)']
SALUDO = GRUPOS['Saludo y cortesía (hola, buenas, favor, gracias)']

def quitar(texto, patron):
    return re.sub(r'\s+', ' ', re.sub(patron, ' ', texto, flags=re.I)).strip()

def cargar():
    d = pd.read_csv(VALIDADAS, encoding='utf-8-sig'); d['n_items'] = d.consulta.map(ev.n_coincidencias)
    r = pd.read_csv(REALES, encoding='utf-8-sig'); r['n_items'] = r.consulta.map(ev.n_coincidencias)
    yi = d.intencion_real.values; idx = np.arange(len(d))
    itr, ite = train_test_split(idx, test_size=ev.TEST_SIZE, stratify=yi, random_state=ev.SEED)
    m = ev.nuevo_modelo().fit(d.consulta.values[itr], yi[itr])
    return dict(d=d, r=r, itr=itr, ite=ite, modelo=m)

def prob_clase(m, clase):
    i = list(m.classes_).index(clase)
    return lambda X: m.predict_proba(list(X))[:, i]

# ------------------------------------------------------------------ 1. global
def shap_global(m, textos, clase, max_palabras=25):
    """SHAP (partition explainer de la librería shap, enmascarado de texto) sobre P(clase). Devuelve tabla por palabra:
    aporte absoluto medio (sobre todos los textos), aporte medio con signo cuando la palabra aparece, y n textos."""
    import shap
    ex = shap.Explainer(prob_clase(m, clase), shap.maskers.Text(r'\W+'), algorithm='partition')
    s = ex(list(textos)); acc = {}
    for dd, vv in zip(s.data, s.values):
        for w, v in zip(dd, vv):
            w = re.sub(r'\W+', '', w.strip().lower())
            if w: acc.setdefault(w, []).append(float(v))
    N = len(textos)
    t = pd.DataFrame([dict(palabra=w, aporte_abs_medio=sum(abs(x) for x in v)/N, aporte_con_signo=np.mean(v), n_textos=len(v)) for w, v in acc.items()])
    return t.sort_values('aporte_abs_medio', ascending=False).head(max_palabras).reset_index(drop=True), s

def oclusion_grupos(d, grupos=GRUPOS, n_part=ev.N_PARTICIONES):
    """En cada una de las 20 particiones: entrena con el entrenamiento, quita el grupo de palabras SOLO del texto de prueba
    y mide cuánto baja el acierto de intención (puntos) y cuánto cambia P(catálogo). Devuelve media y desviación."""
    yi = d.intencion_real.values; idx = np.arange(len(d)); filas = []
    for s in range(n_part):
        a, b = train_test_split(idx, test_size=ev.TEST_SIZE, stratify=yi, random_state=1000 + s)
        m = ev.nuevo_modelo().fit(d.consulta.values[a], yi[a]); Xb = d.consulta.values[b]; ic = list(m.classes_).index('catalogo')
        P0 = m.predict_proba(Xb); acc0 = (m.classes_[P0.argmax(1)] == yi[b]).mean()
        for g, pat in grupos.items():
            Xg = [quitar(x, pat) for x in Xb]; P1 = m.predict_proba(Xg); acc1 = (m.classes_[P1.argmax(1)] == yi[b]).mean()
            filas.append(dict(grupo=g, particion=s, baja_acierto_pts=100*(acc0 - acc1), cambio_p_catalogo=float(np.abs(P1[:, ic] - P0[:, ic]).mean()),
                              afecta_textos=float(np.mean([quitar(x, pat) != re.sub(r'\s+', ' ', x).strip() for x in Xb]))))
    f = pd.DataFrame(filas)
    return f.groupby('grupo').agg(baja_acierto_media=('baja_acierto_pts', 'mean'), baja_acierto_desv=('baja_acierto_pts', 'std'),
                                  cambio_p_catalogo=('cambio_p_catalogo', 'mean'), textos_afectados=('afecta_textos', 'mean')).sort_values('baja_acierto_media', ascending=False).reset_index()

# ------------------------------------------------------------------ 2. un caso
def recibo_exacto(m, texto, clase='catalogo'):
    """Reparto exacto de Shapley por palabra (≤ 14 palabras). 'Quitar' una palabra = borrarla del mensaje.
    partida = lo que el modelo dice de un mensaje vacío; resultado = lo que dice del mensaje completo; la suma de aportes cierra ambos."""
    f = prob_clase(m, clase); sp = [(mm.start(), mm.end()) for mm in re.finditer(r'\S+', texto)]; n = len(sp)
    assert n <= 14, 'recibo exacto solo para mensajes cortos'
    def txt(mask): return ' '.join(texto[sp[i][0]:sp[i][1]] for i in range(n) if mask >> i & 1)
    vals = {}; todas = [txt(k) for k in range(1 << n)]; P = f(todas)
    phi = np.zeros(n)
    for i in range(n):
        for k in range(1 << n):
            if k >> i & 1: continue
            w = math.factorial(bin(k).count('1')) * math.factorial(n - bin(k).count('1') - 1) / math.factorial(n)
            phi[i] += w * (P[k | (1 << i)] - P[k])
    partida, resultado = float(P[0]), float(P[(1 << n) - 1])
    assert abs(partida + phi.sum() - resultado) < 1e-9
    palabras = [re.sub(r'^\W+|\W+$', '', texto[a:b]) or texto[a:b] for a, b in sp]
    t = pd.DataFrame(dict(palabra=palabras, aporte=phi)).sort_values('aporte', key=np.abs, ascending=False).reset_index(drop=True)
    return t, partida, resultado

def lime_caso(m, texto, clase='catalogo', n=6, muestras=5000):
    from lime.lime_text import LimeTextExplainer
    ic = list(m.classes_).index(clase)
    e = LimeTextExplainer(class_names=list(m.classes_), random_state=ev.SEED)
    x = e.explain_instance(texto, m.predict_proba, labels=[ic], num_features=n, num_samples=muestras)
    return pd.DataFrame([(w.lower(), v) for w, v in x.as_list(label=ic)], columns=['palabra', 'peso_lime'])

def cambio_minimo(m, texto, cambios, clase='catalogo', n_items=None):
    """Cambia UNA cosa a la vez y vuelve a preguntar al modelo. cambios = {descripción: texto_nuevo}."""
    f = prob_clase(m, clase); filas = [('Mensaje original', texto, float(f([texto])[0]))]
    for k, v in cambios.items(): filas.append((k, v, float(f([v])[0])))
    t = pd.DataFrame(filas, columns=['cambio', 'texto', 'p_catalogo'])
    t['decision'] = np.where((t.p_catalogo >= UMBRAL) & ((n_items or 1) > 0), 'responde solo', 'deriva'); return t

# ------------------------------------------------------------------ 3. variable sospechosa
def ablacion(d, r, patron, n_part=ev.N_PARTICIONES):
    """Reentrena SIN las palabras del patrón (en entrenamiento y en prueba) y mide:
    acierto de derivación y de intención en las 20 particiones, resultado sobre los 19 mensajes reales (modelo con las 82),
    y la brecha = P(catálogo) media en consultas que SÍ son de catálogo, con marco de pregunta frente a sin marco."""
    yi, yd = d.intencion_real.values, d.derivar_esperado.values; idx = np.arange(len(d)); out = []
    f = patron if callable(patron) else ((lambda s: quitar(s, patron)) if patron else (lambda s: s))
    for s in range(n_part):
        a, b = train_test_split(idx, test_size=ev.TEST_SIZE, stratify=yi, random_state=1000 + s)
        m = ev.nuevo_modelo().fit([f(x) for x in d.consulta.values[a]], yi[a]); P = m.predict_proba([f(x) for x in d.consulta.values[b]])
        mt = ev.metricas(yd[b], ev.deriva_modelo(m.classes_, P, d.n_items.values[b], UMBRAL)); mt['acierto_intencion'] = float((m.classes_[P.argmax(1)] == yi[b]).mean()); out.append(mt)
    o = pd.DataFrame(out).mean()
    m = ev.nuevo_modelo().fit([f(x) for x in d.consulta.values], yi); P = m.predict_proba([f(x) for x in r.consulta.values])
    mr = ev.metricas(r.derivar_esperado.values, ev.deriva_modelo(m.classes_, P, r.n_items.values, UMBRAL))
    # brecha en validación cruzada (82 consultas): P(catálogo) de los casos de catálogo, con y sin marco
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    oof = cross_val_predict(ev.nuevo_modelo(), [f(x) for x in d.consulta.values], yi, cv=StratifiedKFold(5, shuffle=True, random_state=ev.SEED), method='predict_proba')
    ic = sorted(set(yi)).index('catalogo'); cat = yi == 'catalogo'; con = d.consulta.str.contains(MARCO, case=False, regex=True).values
    return dict(exactitud=o.exactitud, recall=o.recall, FN=o.FN, FP=o.FP, F1=o.F1, acierto_intencion=o.acierto_intencion,
                reales_TP=mr['TP'], reales_FN=mr['FN'], reales_FP=mr['FP'], reales_TN=mr['TN'],
                reales_acierto_intencion=float((m.classes_[P.argmax(1)] == r.intencion_real.values).mean()),
                p_cat_con_marco=float(oof[cat & con, ic].mean()), p_cat_sin_marco=float(oof[cat & ~con, ic].mean()),
                n_cat_con_marco=int((cat & con).sum()), n_cat_sin_marco=int((cat & ~con).sum()))

PRODUCTOS_PRUEBA = ['ácido cítrico', 'mayonesa', 'aceite cocinero', 'achiote en polvo', 'alginato de sodio', 'ablandador de carne', 'aderezo ranchero', 'palillos']
PLANTILLAS = ['¿Tienen {p}?', '¿Cuánto cuesta {p}?', 'Necesito comprar {p}', '¿Hay {p} disponible?']

def brecha_producto(d, itr, productos=PRODUCTOS_PRUEBA, plantillas=PLANTILLAS):
    """Mismo mensaje, cambiando SOLO el producto: P(catálogo) para cada producto. Brecha = máximo − mínimo entre productos.
    Se compara el modelo normal con el modelo reentrenado sin nombres de producto ni unidades (enmascarado)."""
    yi = d.intencion_real.values; filas = []
    for nombre, f in [('Modelo normal', lambda s: s), ('Sin nombres de producto', ev.enmascarar)]:
        m = ev.nuevo_modelo().fit([f(x) for x in d.consulta.values[itr]], yi[itr]); ic = list(m.classes_).index('catalogo')
        for pl in plantillas:
            P = m.predict_proba([f(pl.format(p=p)) for p in productos])[:, ic]
            filas.append(dict(modelo=nombre, plantilla=pl, minimo=P.min(), maximo=P.max(), brecha_pts=100*(P.max() - P.min()),
                              productos_que_responden_solo=int((P >= UMBRAL).sum()), de=len(productos)))
    return pd.DataFrame(filas)


# ------------------------------------------------------------------ gráficos (SHAP por intención, recibo, comparación, oclusión)
ROJO, AZUL, GRIS = '#B5122E', '#2F5D8A', '#6B6B6B'
def _plt():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#BBBBBB',
                         'axes.titlesize': 11, 'axes.labelsize': 9, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'figure.dpi': 150})
    return plt

VACIAS = {'de', 'me', 'por', 'el', 'en', 'del', 'con', 'la', 'los', 'las', 'un', 'una', 'se', 'y', 'a', 'al', 'lo', 'le', 'es', 'mi', 'su', 'si', 'o', 'u'}

def graf_shap_global(t, clase, ruta, n=10):
    plt = _plt(); t = t[~t.palabra.isin(VACIAS)].head(n).iloc[::-1]; fig, ax = plt.subplots(figsize=(6.2, 3.6))
    col = [ROJO if v >= 0 else AZUL for v in t.aporte_con_signo]
    ax.barh(t.palabra, t.aporte_abs_medio * 100, color=col, height=0.62)
    for y, (a, n_) in enumerate(zip(t.aporte_abs_medio, t.n_textos)): ax.text(a * 100 + 0.1, y, f'{a*100:.1f}  (en {n_} {"texto" if n_ == 1 else "textos"})', va='center', fontsize=8, color='#333')
    ax.set_xlabel(f'Aporte medio absoluto a P({clase}), en puntos porcentuales'); ax.set_xlim(0, t.aporte_abs_medio.max() * 100 * 1.45)
    ax.set_title(f'Palabras que más mueven la probabilidad de «{clase}»', loc='left', fontweight='bold'); ax.text(0, -0.2, 'Se omiten artículos y preposiciones sueltas (de, me, por, el, en…); están en el CSV.', transform=ax.transAxes, fontsize=7.5, color='#555')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ROJO, label=f'empuja hacia {clase}'), Patch(color=AZUL, label=f'empuja en contra')], frameon=False, fontsize=8, loc='lower right')
    fig.tight_layout(); fig.savefig(ruta, dpi=170); plt.close(fig)

def graf_recibo(t, partida, resultado, titulo, ruta, clase='catálogo'):
    plt = _plt(); t = t.iloc[::-1]; fig, ax = plt.subplots(figsize=(6.2, 0.55 * len(t) + 1.6))
    ax.barh(t.palabra, t.aporte * 100, color=[ROJO if v >= 0 else AZUL for v in t.aporte], height=0.6); ax.axvline(0, color='#888', lw=0.8)
    lim = max(abs(t.aporte).max() * 100 * 1.35, 5); ax.set_xlim(-lim, lim)
    for y, v in enumerate(t.aporte): ax.text(v * 100 + (0.025 if v >= 0 else -0.025) * lim, y, f'{v*100:+.1f}', va='center', ha='left' if v >= 0 else 'right', fontsize=8.5)
    ax.set_xlabel(f'Puntos que suma o resta a P({clase})')
    ax.set_title(titulo, loc='left', fontweight='bold', fontsize=9.5)
    ax.text(0, -0.16, f'Partida (mensaje vacío): {partida*100:.1f} %   ·   Resultado: {resultado*100:.1f} %   ·   Corte para responder solo: {UMBRAL*100:.0f} %',
            transform=ax.transAxes, fontsize=8.5, color='#333', va='top')
    fig.tight_layout(); fig.savefig(ruta, dpi=170, bbox_inches='tight'); plt.close(fig)

def graf_shap_lime(shap_t, lime_t, ruta, titulo):
    plt = _plt(); a = shap_t.head(4).copy(); b = lime_t.copy(); b['k'] = b.peso_lime.abs(); b = b.sort_values('k', ascending=False).head(4)
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.2), sharex=False)
    for ax, t, col, ti in [(axs[0], a.assign(v=a.aporte), 'v', 'SHAP (reparto exacto)'), (axs[1], b.assign(palabra=b.palabra, v=b.peso_lime), 'v', 'LIME (aproximación local)')]:
        t = t.iloc[::-1]; ax.barh(t.palabra, t.v * 100, color=[ROJO if v >= 0 else AZUL for v in t.v], height=0.6); ax.axvline(0, color='#888', lw=0.8)
        ax.set_title(ti, fontsize=9.5, loc='left', fontweight='bold'); ax.set_xlabel('puntos', fontsize=8)
    fig.suptitle(titulo, fontsize=9.5, x=0.01, ha='left'); fig.tight_layout(); fig.savefig(ruta, dpi=170); plt.close(fig)

def graf_oclusion(t, ruta):
    plt = _plt(); t = t.iloc[::-1]; fig, ax = plt.subplots(figsize=(6.4, 3.2))
    etq = [g.split(' (')[0] for g in t.grupo]
    ax.barh(etq, t.baja_acierto_media, xerr=t.baja_acierto_desv, color=[ROJO if v > 2 else '#B8B8B8' for v in t.baja_acierto_media], height=0.6, ecolor='#555', capsize=2)
    ax.axvline(0, color='#888', lw=0.8); ax.set_xlabel('Puntos que baja el acierto de intención (media ± desv., 20 particiones)')
    ax.set_title('Qué grupos de palabras sostienen las decisiones', loc='left', fontweight='bold'); fig.tight_layout(); fig.savefig(ruta, dpi=170, bbox_inches='tight'); plt.close(fig)

# ------------------------------------------------------------------ todo junto
CASO_Q040 = '¿Tienen disponible ácido cítrico?'
CASO_W002 = 'Por favor me puede ayudar con información de los palillos.'
CAMBIOS_Q040 = {'Quitar «Tienen»': '¿disponible ácido cítrico?', 'Cambiar «Tienen» por «Hay»': '¿Hay disponible ácido cítrico?',
                'Cambiar «Tienen» por «Manejan»': '¿Manejan disponible ácido cítrico?', 'Quitar «disponible»': '¿Tienen ácido cítrico?'}

def todo(salida=None):
    salida = Path(salida or RAIZ/'results'); fig = salida/'figuras'; fig.mkdir(parents=True, exist_ok=True)
    c = cargar(); d, r, m, ite, itr = c['d'], c['r'], c['modelo'], c['ite'], c['itr']; R = {}
    textos = list(d.consulta.values[ite]) + list(r.consulta.values)       # solo textos que el modelo no vio (25 de prueba + 19 reales)
    for cl in ['compra', 'catalogo']:
        t, _ = shap_global(m, textos, cl); R[f'shap_{cl}'] = t; t.round(4).to_csv(salida/f's7_shap_global_{cl}.csv', index=False, encoding='utf-8-sig')
        graf_shap_global(t, cl, fig/f's7_shap_global_{cl}.png')
    R['oclusion'] = oclusion_grupos(d); R['oclusion'].round(3).to_csv(salida/'s7_oclusion_grupos.csv', index=False, encoding='utf-8-sig'); graf_oclusion(R['oclusion'], fig/'s7_oclusion_grupos.png')
    for nombre, q in [('Q040', CASO_Q040), ('W002', CASO_W002)]:
        t, p0, p1 = recibo_exacto(m, q); R[f'recibo_{nombre}'] = (t, p0, p1); t.round(4).to_csv(salida/f's7_recibo_{nombre}.csv', index=False, encoding='utf-8-sig')
        graf_recibo(t, p0, p1, f'Recibo de {nombre}: «{q}»', fig/f's7_recibo_{nombre}.png')
        l = lime_caso(m, q); R[f'lime_{nombre}'] = l; l.round(4).to_csv(salida/f's7_lime_{nombre}.csv', index=False, encoding='utf-8-sig')
        graf_shap_lime(t, l, fig/f's7_shap_vs_lime_{nombre}.png', f'Mismo caso, dos métodos: «{q}»')
    n_items_q040 = int(d.loc[d.consulta == CASO_Q040, 'n_items'].iloc[0])
    R['cambios_Q040'] = cambio_minimo(m, CASO_Q040, CAMBIOS_Q040, n_items=n_items_q040); R['cambios_Q040'].round(3).to_csv(salida/'s7_cambio_minimo_Q040.csv', index=False, encoding='utf-8-sig')
    ab = {'Base (sin quitar nada)': ablacion(d, r, None), 'Sin marco de la pregunta': ablacion(d, r, MARCO),
          'Sin saludo y cortesía': ablacion(d, r, SALUDO), 'Sin nombres de producto ni unidades': ablacion(d, r, ev.enmascarar)}
    R['ablacion'] = pd.DataFrame(ab).T; R['ablacion'].round(3).to_csv(salida/'s7_ablacion.csv', encoding='utf-8-sig')
    R['brecha_producto'] = brecha_producto(d, itr); R['brecha_producto'].round(3).to_csv(salida/'s7_brecha_producto.csv', index=False, encoding='utf-8-sig')
    return R

if __name__ == '__main__':
    R = todo(); print('Listo: tablas s7_*.csv en results/ y gráficos en results/figuras/')
    for k in ('shap_compra', 'shap_catalogo', 'oclusion', 'cambios_Q040', 'ablacion'): print('\n' + k); print(R[k].round(3).to_string())
