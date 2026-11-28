"""Diagnóstico del consumo eléctrico con lógica difusa — Proyecto U4, Inteligencia Artificial.

Uso:
    python main.py --controladas     # pruebas C1–C6 (no requieren descargar el modelo)
    python main.py --historicas      # pruebas H1–H3 con Chronos-Bolt Tiny y el dataset de Hugging Face
    python main.py --pruebas         # todas las pruebas + gráficas
    python main.py --interactivo     # diagnóstico de un corte preguntando los datos del aparato
    python main.py --graficas        # solo las funciones de pertenencia y la superficie
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

from consumo import datos, difuso, graficas
from consumo import recomendaciones as rec
from consumo.diagnostico import diagnosticar_corte, diagnosticar_valores, mensaje
from consumo.pronostico import Pronostico

BASE = os.path.dirname(os.path.abspath(__file__))
RUTA_DATOS = os.path.join(BASE, "data", "train.csv")
SALIDA = os.path.join(BASE, "resultados")

CASOS_HISTORICOS = [
    ("H1 · Mañana", "2016-02-15 06:50"),
    ("H2 · Mediodía", "2016-03-15 13:50"),
    ("H3 · Tarde", "2016-04-15 18:40"),
]

HECHOS_C2 = {"aa_encendido": True, "temp_termostato_c": 21, "habitacion_ocupada": True,
             "dias_desde_limpieza_filtro": 20}
HECHOS_C4 = dict(HECHOS_C2, temp_termostato_c=None)  # mismo caso, temperatura desconocida

CASOS_CONTROLADOS = [
    # caso, (p10, p50, p90), referencia, hechos, comprobación esperada (documento), prioridad esperada (equipo)
    ("C1 · Consumo habitual", (56, 80, 104), 80, None, "Exceso 0 % y amplitud 60 %", "15.0 baja (S2)"),
    ("C2 · Exceso", (96, 120, 144), 80, HECHOS_C2, "Exceso 50 % y amplitud 60 %", "50.0 media (S5)"),
    ("C3 · Exceso y banda amplia", (96, 144, 176), 80, None, "Exceso 80 % y amplitud 100 %", "95.0 alta (S9)"),
    ("C4 · Dato desconocido", (96, 120, 144), 80, HECHOS_C4,
     "Igual que C2 con la temperatura del termostato desconocida", "50.0 media; R1 queda pendiente"),
    ("C5 · Sin referencia", (96, 120, 144), None, None,
     "Mostrar el pronóstico e indicar que falta la referencia", "Sin calcular"),
    ("C6 · Traslape (comprobación manual)", (82, 100, 118), 80, None,
     "Exceso 25 % y amplitud 45 % (zona de traslape)", "33.3 baja (S1, S2, S4, S5)"),
]


def guardar(nombre: str, texto: str):
    os.makedirs(SALIDA, exist_ok=True)
    with open(os.path.join(SALIDA, nombre), "w", encoding="utf-8") as f:
        f.write(texto + "\n")


def resumen(d) -> dict:
    s = d.sugeno
    aplican = [e for e in d.recomendaciones if e.estado == "aplica"]
    pend = [e for e in d.recomendaciones if e.estado == "pendiente"]
    return {
        "caso": d.caso, "estado": d.estado,
        "corte": None if d.corte is None else f"{d.corte:%Y-%m-%d %H:%M}",
        "objetivo": None if d.objetivo is None else f"{d.objetivo:%Y-%m-%d %H:%M}",
        "cambios_corte": d.cambios_corte,
        "p10": None if d.pronostico is None else round(d.pronostico.p10, 2),
        "p50": None if d.pronostico is None else round(d.pronostico.p50, 2),
        "p90": None if d.pronostico is None else round(d.pronostico.p90, 2),
        "referencia": d.referencia, "real": d.real, "ultima_lectura": d.ultima_lectura,
        "exceso_%": None if s is None else round(s.exceso, 2),
        "amplitud_%": None if s is None else round(s.amplitud, 2),
        "prioridad": None if s is None else round(s.prioridad, 2),
        "nivel": None if s is None else s.nivel,
        "reglas_sugeno": [] if s is None else [f"{r[0]} (w={r[3]:.3f}, z={r[4]})" for r in s.activadas],
        "error_chronos_Wh": None if d.error_chronos is None else round(d.error_chronos, 2),
        "error_ultima_Wh": None if d.error_ultima is None else round(d.error_ultima, 2),
        "recomendaciones": [f"{e.regla.id} (grado {e.grado:.2f})" for e in aplican],
        "pendientes": [f"{e.regla.id}: confirmar {', '.join(e.faltantes)}" for e in pend],
    }


def pruebas_controladas() -> list:
    textos, filas = [], []
    for caso, (p10, p50, p90), ref, hechos, compr, esperado in CASOS_CONTROLADOS:
        d = diagnosticar_valores(caso, Pronostico(p10, p50, p90), ref, hechos)
        txt = mensaje(d)
        txt = txt.replace(" Consumo esperado en los próximos 10 min (Chronos)",
                          " Consumo esperado (valores cargados directamente)")
        encabezado = (f"\nEntradas: P10/P50/P90 = {p10}/{p50}/{p90} Wh, referencia = "
                      f"{'sin dato' if ref is None else f'{ref} Wh'}"
                      f"{'' if not hechos else f', hechos = {hechos}'}\n"
                      f"Comprobación del documento: {compr}\nResultado esperado por el equipo: {esperado}")
        print(encabezado)
        print(txt)
        textos.append(encabezado + "\n" + txt)
        r = resumen(d)
        r.update({"comprobacion": compr, "esperado": esperado})
        filas.append(r)
    guardar("controladas.txt", "\n".join(textos))
    guardar("controladas.json", json.dumps(filas, ensure_ascii=False, indent=2))
    return filas


def pruebas_historicas(ruta_datos: str, graficar: bool = True) -> list:
    from consumo.pronostico import PronosticadorChronos

    serie = datos.cargar_historico(ruta_datos)
    print(f"[i] Histórico (train): {len(serie)} lecturas, {serie.index[0]} a {serie.index[-1]}")
    print("[i] Cargando Chronos-Bolt Tiny...")
    modelo = PronosticadorChronos()
    textos, filas = [], []
    for caso, solicitado in CASOS_HISTORICOS:
        c = datos.corte_valido(serie, caso, solicitado)
        d = diagnosticar_corte(caso, serie, c.corte, modelo, hechos=None, cambios=c.cambios)
        txt = mensaje(d)
        print(txt)
        textos.append(txt)
        filas.append(resumen(d))
        if graficar and d.estado != "historial_insuficiente":
            nombre = caso.split(" ")[0]
            graficas.pronostico_historico(os.path.join(SALIDA, f"{nombre}_pronostico.png"), serie, d)
    df = pd.DataFrame(filas)
    print("\nComparación del error absoluto (Wh):")
    print(df[["caso", "corte", "objetivo", "p10", "p50", "p90", "referencia", "real", "exceso_%",
              "amplitud_%", "prioridad", "nivel", "error_chronos_Wh", "error_ultima_Wh"]].to_string(index=False))
    guardar("historicas.txt", "\n".join(textos))
    guardar("historicas.json", json.dumps(filas, ensure_ascii=False, indent=2, default=str))
    df.to_csv(os.path.join(SALIDA, "historicas.csv"), index=False)
    return filas


def leer_hecho(clave: str):
    resp = input(f"  {rec.PREGUNTAS[clave]} [Enter = no sé] ").strip().lower()
    if resp == "":
        return None
    if resp in ("s", "si", "sí", "y"):
        return True
    if resp in ("n", "no"):
        return False
    try:
        return float(resp)
    except ValueError:
        return None


def interactivo(ruta_datos: str, corte: str | None):
    from consumo.pronostico import PronosticadorChronos

    serie = datos.cargar_historico(ruta_datos)
    t = pd.Timestamp(corte) if corte else serie.index[-2]
    modelo = PronosticadorChronos()
    print("Responde los datos del aparato (Enter si no lo sabes; 'x' para omitir el aparato):")
    hechos = {}
    for clave in rec.PREGUNTAS:
        resp = input(f"  ¿Reportar '{clave}'? (Enter = sí, x = omitir) ").strip().lower()
        if resp == "x":
            continue
        hechos[clave] = leer_hecho(clave)
    print(mensaje(diagnosticar_corte("Interactivo", serie, t, modelo, hechos)))


def generar_graficas():
    os.makedirs(SALIDA, exist_ok=True)
    marcas = {"C1": (0, 60), "C2": (50, 60), "C3": (80, 100), "C6": (25, 45)}
    graficas.membresias(os.path.join(SALIDA, "funciones_pertenencia.png"), marcas)
    graficas.superficie(os.path.join(SALIDA, "superficie_sugeno.png"))
    guardar("matriz_sugeno.md", graficas.matriz_reglas())
    print(f"[i] Gráficas guardadas en {SALIDA}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Diagnóstico del consumo eléctrico con Chronos y lógica difusa")
    p.add_argument("--datos", default=RUTA_DATOS, help="CSV local con date y Appliances (se descarga si no existe)")
    p.add_argument("--controladas", action="store_true")
    p.add_argument("--historicas", action="store_true")
    p.add_argument("--pruebas", action="store_true")
    p.add_argument("--interactivo", action="store_true")
    p.add_argument("--corte", help="Fecha y hora de la última lectura para --interactivo")
    p.add_argument("--graficas", action="store_true")
    a = p.parse_args(argv)

    if not any([a.controladas, a.historicas, a.pruebas, a.interactivo, a.graficas]):
        p.print_help()
        return 0
    if a.graficas or a.pruebas:
        generar_graficas()
    if a.controladas or a.pruebas:
        pruebas_controladas()
    if a.historicas or a.pruebas:
        pruebas_historicas(a.datos)
    if a.interactivo:
        interactivo(a.datos, a.corte)
    return 0


if __name__ == "__main__":
    sys.exit(main())
