"""Integra pronóstico, referencia, lógica difusa y recomendaciones CFE,
y genera los mensajes para el usuario."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import datos, difuso, recomendaciones as rec
from .pronostico import Pronostico


@dataclass
class Diagnostico:
    caso: str
    estado: str  # "ok" | "historial_insuficiente" | "sin_referencia"
    corte: pd.Timestamp | None = None
    objetivo: pd.Timestamp | None = None
    pronostico: Pronostico | None = None
    referencia: float | None = None
    ultima_lectura: float | None = None
    sugeno: difuso.ResultadoSugeno | None = None
    recomendaciones: list = field(default_factory=list)
    real: float | None = None
    cambios_corte: list = field(default_factory=list)

    @property
    def exceso(self):
        return None if self.sugeno is None else self.sugeno.exceso

    @property
    def amplitud(self):
        return None if self.sugeno is None else self.sugeno.amplitud

    @property
    def error_chronos(self):
        if self.real is None or self.pronostico is None:
            return None
        return abs(self.pronostico.p50 - self.real)

    @property
    def error_ultima(self):
        if self.real is None or self.ultima_lectura is None:
            return None
        return abs(self.ultima_lectura - self.real)


def diagnosticar_valores(caso: str, pron: Pronostico, referencia, hechos: dict | None = None,
                         **extra) -> Diagnostico:
    """Diagnóstico a partir de un pronóstico y una referencia ya calculados."""
    d = Diagnostico(caso, "ok", pronostico=pron, referencia=referencia, **extra)
    exceso, amplitud = difuso.calcular_entradas(pron.p10, pron.p50, pron.p90, referencia)
    if exceso is None:
        d.estado = "sin_referencia"
    else:
        d.sugeno = difuso.inferir(exceso, amplitud)
    d.recomendaciones = rec.evaluar(hechos or {})
    return d


def diagnosticar_corte(caso: str, serie: pd.Series, corte: pd.Timestamp, modelo,
                       hechos: dict | None = None, cambios=None) -> Diagnostico:
    """Diagnóstico con datos históricos: Chronos + referencia de 14 días.

    La lectura real del objetivo se consulta DESPUÉS de calcular el pronóstico
    y la prioridad, solo para medir el error.
    """
    ctx = datos.contexto(serie, corte)
    objetivo = corte + datos.INTERVALO
    if ctx is None:
        return Diagnostico(caso, "historial_insuficiente", corte=corte, objetivo=objetivo,
                           cambios_corte=cambios or [])
    pron = modelo.pronosticar(ctx.to_numpy())
    historico_previo = serie.loc[:corte]  # nada posterior al corte
    referencia = datos.consumo_habitual(historico_previo, objetivo)
    d = diagnosticar_valores(caso, pron, referencia, hechos, corte=corte, objetivo=objetivo,
                             ultima_lectura=float(ctx.iloc[-1]), cambios_corte=cambios or [])
    d.real = float(serie[objetivo]) if objetivo in serie.index else None  # se revela al final
    return d


def _fmt(x, dec=1, suf=""):
    return "—" if x is None else f"{x:.{dec}f}{suf}"


def mensaje(d: Diagnostico) -> str:
    lin = ["=" * 78, f" CASO {d.caso}", "=" * 78]
    if d.corte is not None:
        lin.append(f" Última lectura disponible: {d.corte:%d/%m/%Y %H:%M}   "
                   f"Intervalo pronosticado: {d.objetivo:%d/%m/%Y %H:%M}")
    for c in d.cambios_corte:
        lin.append(f"   [corte movido] {c}")
    if d.estado == "historial_insuficiente":
        lin.append(" Historial insuficiente: no hay 144 lecturas consecutivas hasta el corte.")
        lin.append(" No se puede pronosticar ni calcular la prioridad.")
        return "\n".join(lin + ["=" * 78])

    p = d.pronostico
    lin.append(f" Consumo esperado en los próximos 10 min (Chronos): P50 = {p.p50:.1f} Wh")
    lin.append(f"   Banda predictiva P10–P90: {p.p10:.1f} – {p.p90:.1f} Wh")
    if d.estado == "sin_referencia":
        lin.append(" Consumo habitual: SIN DATO (no hay lecturas de la misma franja en los 14 días previos,")
        lin.append("   o la referencia vale cero). La prioridad queda SIN CALCULAR.")
        lin.append("   Para calcularla se necesita el consumo habitual de esa franja horaria.")
    else:
        s = d.sugeno
        dif = p.p50 - d.referencia
        if dif > 0:
            comp = f"{dif:.1f} Wh por encima de lo habitual"
        elif dif < 0:
            comp = f"{-dif:.1f} Wh por debajo de lo habitual"
        else:
            comp = "exactamente en lo habitual"
        lin.append(f" Consumo habitual (mediana 14 días, misma franja): {d.referencia:.1f} Wh")
        lin.append(f"   El pronóstico está {comp}"
                   f" -> exceso = {s.exceso:.1f} %, amplitud de banda = {s.amplitud:.1f} %")
        lin.append("")
        lin.append(" Lógica difusa (Sugeno orden 0, fuerza = mínimo, salida = promedio ponderado):")
        lin.extend("   " + x for x in s.traza().splitlines())
        lin.append("")
        lin.append(f" >>> PRIORIDAD DE VERIFICACIÓN: {s.prioridad:.1f} / 100  ({s.nivel.upper()})")
    lin.append("")
    lin.extend(" " + x for x in mensaje_recomendaciones(d.recomendaciones).splitlines())
    if d.real is not None:
        lin.append("")
        lin.append(f" Lectura real revelada: {d.real:.1f} Wh  |  error Chronos |P50−real| = "
                   f"{d.error_chronos:.1f} Wh  |  error última lectura ({d.ultima_lectura:.1f} Wh) = "
                   f"{d.error_ultima:.1f} Wh")
    lin.append("=" * 78)
    return "\n".join(lin)


def mensaje_recomendaciones(evals: list) -> str:
    aplican = [e for e in evals if e.estado == "aplica"]
    pend = [e for e in evals if e.estado == "pendiente"]
    lin = ["Acciones de ahorro sugeridas (CFE):"]
    if not aplican and not pend:
        lin.append("  (No se reportaron hechos de aparatos; no hay recomendaciones específicas.)")
    for i, e in enumerate(aplican, 1):
        r = e.regla
        lin.append(f"  {i}. [{r.id} · {r.equipo} · grado {e.grado:.2f}] {r.accion}")
        lin.append(f"     Regla: SI {r.antecedente}")
        lin.append(f"     Fuente: {rec.cita(r)}")
    for e in pend:
        r = e.regla
        preguntas = "; ".join(rec.PREGUNTAS.get(f, f) for f in e.faltantes)
        lin.append(f"  ? [{r.id} · {r.equipo}] No se puede evaluar: falta confirmar -> {preguntas}")
    return "\n".join(lin)
