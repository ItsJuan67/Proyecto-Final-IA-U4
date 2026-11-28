"""Gráficas de las funciones de pertenencia y de los pronósticos históricos."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .difuso import AMPLITUD, EXCESO, REGLAS  # noqa: E402

COLORES = ["#2a78d6", "#1aa37a", "#d9572b"]


def membresias(ruta: str, marcas: dict | None = None):
    """Grafica las pertenencias. ``marcas`` = {"nombre": (exceso, amplitud)} para señalar casos."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (titulo, fam, xmax, clave) in zip(axes, [
            ("Exceso de consumo (%)", EXCESO, 150, 0), ("Amplitud relativa de la banda (%)", AMPLITUD, 160, 1)]):
        x = np.linspace(0, xmax, 1201)
        for (et, f), c in zip(fam.items(), COLORES):
            ax.plot(x, [f(v) for v in x], color=c, lw=2.2, label=et)
        grupos = {}
        for nombre, valores in (marcas or {}).items():
            grupos.setdefault(min(valores[clave], xmax), []).append(nombre)
        for v, nombres in grupos.items():
            ax.axvline(v, color="#444", lw=1, ls="--")
            ax.text(v, 1.04, "/".join(nombres), ha="center", fontsize=8, color="#444")
        ax.set_title(titulo)
        ax.set_ylim(-0.02, 1.12)
        ax.set_ylabel("Grado de pertenencia")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, loc="center right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    fig.savefig(ruta, dpi=140)
    plt.close(fig)


def superficie(ruta: str):
    """Superficie de salida del sistema Sugeno (prioridad vs. exceso y amplitud)."""
    from .difuso import inferir

    ex = np.linspace(0, 120, 121)
    am = np.linspace(0, 140, 141)
    Z = np.array([[inferir(e, a).prioridad for e in ex] for a in am])
    fig, ax = plt.subplots(figsize=(7, 5))
    cs = ax.contourf(ex, am, Z, levels=np.arange(0, 101, 5), cmap="viridis")
    ax.contour(ex, am, Z, levels=[35, 70], colors="white", linewidths=1.2)
    fig.colorbar(cs, ax=ax, label="Prioridad (0–100)")
    ax.set_xlabel("Exceso (%)")
    ax.set_ylabel("Amplitud relativa (%)")
    ax.set_title("Superficie Sugeno (líneas blancas: cortes 35 y 70)")
    fig.tight_layout()
    fig.savefig(ruta, dpi=140)
    plt.close(fig)


def pronostico_historico(ruta: str, serie, diag):
    """Últimas 144 lecturas, banda P10–P90, P50, referencia y lectura real."""
    ctx = serie.loc[:diag.corte].iloc[-144:]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(ctx.index, ctx.values, color="#555", lw=1.2, label="Lecturas (contexto 144)")
    p = diag.pronostico
    ax.errorbar([diag.objetivo], [p.p50], yerr=[[p.p50 - p.p10], [p.p90 - p.p50]], fmt="o",
                color=COLORES[0], capsize=6, lw=2, label="Chronos P50 (P10–P90)")
    if diag.referencia is not None:
        ax.axhline(diag.referencia, color=COLORES[1], ls="--", lw=1.2, label="Consumo habitual")
    if diag.real is not None:
        ax.plot([diag.objetivo], [diag.real], "x", color=COLORES[2], ms=10, mew=2, label="Lectura real")
    titulo = f"{diag.caso} — objetivo {diag.objetivo:%d/%m/%Y %H:%M}"
    if diag.sugeno is not None:
        titulo += f" — prioridad {diag.sugeno.prioridad:.1f} ({diag.sugeno.nivel})"
    ax.set_title(titulo)
    ax.set_ylabel("Wh por 10 min")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(ruta, dpi=140)
    plt.close(fig)


def matriz_reglas() -> str:
    """Matriz de Sugeno en texto."""
    tab = {(e, a): z for _, e, a, z in REGLAS}
    lin = ["exceso \\ banda | estrecha | media | amplia", "---|---|---|---"]
    for e in EXCESO:
        lin.append(f"{e} | " + " | ".join(str(tab[(e, a)]) for a in AMPLITUD))
    return "\n".join(lin)
