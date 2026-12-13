"""Lee validacion_ventas_s6.xlsx (completado por ventas, Diana Santamaría) y escribe:
  data/consultas_s6_validadas.csv  -> las 82 consultas con las marcas de ventas aplicadas
  data/mensajes_reales_s6.csv      -> los 19 mensajes reales de campañas con las marcas de ventas
Reglas de lectura:
  - Derivación: 'Sí' conserva lo propuesto; 'No' lo invierte (derivar_esperado = 1 - propuesto).
  - Intención: 'Sí' conserva la propuesta; 'No' usa la columna de intención corregida solo si trae un nombre de intención válido
    (compra, precio, disponibilidad, catalogo, desconocida). Si ventas dijo 'No' sin dar la intención nueva, se conserva la propuesta
    y se marca intencion_validada = 'incorrecta_sin_etiqueta_nueva' (la derivación sí queda validada).
  - Si ventas marca 'Sí' en intención pero escribe otra intención en la columna de corrección, se usa la escrita (marcado 'confirmar').
Uso: python eval/importar_validacion.py [ruta.xlsx]"""
import sys
from pathlib import Path
import pandas as pd
RAIZ = Path(__file__).resolve().parent.parent
ruta = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ/'validacion_ventas_s6.xlsx'
INT = {'compra', 'precio', 'disponibilidad', 'catalogo', 'desconocida'}
COLS = ['id', 'consulta', 'intencion_propuesta', 'derivar_propuesto', 'intencion_ok', 'intencion_corregida', 'derivacion_ok', 'comentario']
def leer(hoja):
    x = pd.read_excel(ruta, sheet_name=hoja, dtype=str).fillna('').iloc[:, :8]; x.columns = COLS
    x = x[(x.id != '') & (x.intencion_ok != '') & (x.derivacion_ok != '')].copy()
    p = (x.derivar_propuesto == 'Sí').astype(int)
    x['derivar_esperado'] = p.where(x.derivacion_ok == 'Sí', 1 - p)
    def intencion(r):
        if r.intencion_corregida in INT and r.intencion_corregida != r.intencion_propuesta: return r.intencion_corregida
        return r.intencion_propuesta
    def estado(r):
        if r.intencion_ok == 'Sí': return 'confirmar' if (r.intencion_corregida in INT and r.intencion_corregida != r.intencion_propuesta) else 'sí'
        return 'corregida' if r.intencion_corregida in INT else 'incorrecta_sin_etiqueta_nueva'
    x['intencion_real'] = x.apply(intencion, axis=1); x['intencion_validada'] = x.apply(estado, axis=1)
    return x
c = leer('Consultas 82'); c['origen'] = 'borrador_asistido_por_IA'; c['validado_negocio'] = 'validado_ventas'
c[['id', 'consulta', 'intencion_real', 'derivar_esperado', 'intencion_validada', 'comentario', 'origen', 'validado_negocio']].to_csv(RAIZ/'data'/'consultas_s6_validadas.csv', index=False, encoding='utf-8-sig')
print(f'{len(c)} consultas validadas consulta por consulta; {int((c.derivar_esperado != (c.derivar_propuesto == "Sí").astype(int)).sum())} con derivación corregida; '
      f'{int((c.intencion_ok == "No").sum())} con intención marcada incorrecta ({int((c.intencion_validada == "incorrecta_sin_etiqueta_nueva").sum())} sin etiqueta nueva)')
m = leer('Mensajes Reales por Captura'); m['origen'] = 'mensaje_real_whatsapp'; m['validado_negocio'] = 'validado_ventas'
m[['id', 'consulta', 'intencion_real', 'derivar_esperado', 'intencion_validada', 'comentario', 'origen', 'validado_negocio']].to_csv(RAIZ/'data'/'mensajes_reales_s6.csv', index=False, encoding='utf-8-sig')
print(f'{len(m)} mensajes reales validados; a confirmar: {list(m[m.intencion_validada == "confirmar"].id)}')
