"""Revisa que los textos de clientes del repositorio no tengan datos personales directos.
Busca: teléfonos, correos, cédula/RUC (10 o 13 dígitos), enlaces, usuarios (@) y lugares de la lista LUGARES (generalizados a [ciudad]).
Uso: python eval/verificar_anonimizacion.py   -> imprime hallazgos y termina con código 1 si encuentra algo."""
import re, sys
from pathlib import Path
import pandas as pd
RAIZ = Path(__file__).resolve().parent.parent
ARCHIVOS = ['mensajes_reales_s6.csv', 'mensajes_reales_capturas_s6.csv', 'consultas_s6_validadas.csv', 'consultas_s5.csv', 'casos_robustez_s6.csv']
PATRONES = {'teléfono': r'(?<!\d)(?:\+?593[\s-]?)?0?9\d[\s-]?\d{3}[\s-]?\d{4}(?!\d)', 'correo': r'[\w.+-]+@[\w-]+\.[\w.]+', 'cédula/RUC': r'(?<!\d)\d{10}(?:\d{3})?(?!\d)',
            'enlace': r'https?://\S+|www\.\S+', 'usuario': r'(?<!\w)@\w{3,}'}
LUGARES = r'\b(ibarra|quito|guayaquil|cuenca|ambato|loja|manta|riobamba|latacunga|otavalo|tulc[aá]n|esmeraldas|machala)\b'
def revisar():
    hallazgos = []
    for nombre in ARCHIVOS:
        ruta = RAIZ/'data'/nombre
        if not ruta.exists(): continue
        d = pd.read_csv(ruta, encoding='utf-8-sig')
        for _, f in d.iterrows():
            real = nombre.startswith('mensajes_reales')   # los lugares solo importan en mensajes de clientes reales; las consultas redactadas son inventadas
            for tipo, pat in list(PATRONES.items()) + ([('lugar', LUGARES)] if real else []):
                if re.search(pat, str(f.consulta), flags=re.I): hallazgos.append((nombre, f['id'], tipo))
    return hallazgos
if __name__ == '__main__':
    h = revisar()
    print('Hallazgos:', h if h else 'ninguno (teléfonos, correos, cédulas, enlaces, usuarios y ciudades)')
    sys.exit(1 if h else 0)
