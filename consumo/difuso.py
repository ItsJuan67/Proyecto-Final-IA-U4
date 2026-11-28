"""Sistema difuso Sugeno de orden cero para la prioridad de verificación.

Entradas (sección 3 del documento del proyecto):
    Exceso (%)            = max(0, (P50 - referencia) / referencia * 100)
    Amplitud relativa (%) = (P90 - P10) / referencia * 100

Salida: prioridad de verificación de 0 a 100.
    Fuerza de cada regla = mínimo de las pertenencias del antecedente.
    Salida = promedio ponderado de las constantes por las fuerzas.

Criterios del equipo
--------------------
Exceso: "bajo" es totalmente cierto hasta 10 % (variación normal) y deja de
serlo en 30 %; "medio" tiene su máximo en 40 % y se extiende de 10 a 70 %;
"alto" empieza en 50 % y es totalmente cierto desde 80 %. Así, cada valor
está en a lo más dos términos y todo exceso >= 0 activa al menos un término.

Amplitud: "estrecha" hasta 30 % (banda angosta, el modelo está seguro),
"media" con máximo en 60 % (ancho típico del caso C1) y "amplia" desde 100 %.

Constantes: el exceso define el escalón principal (baja ~10, media ~45,
alta ~85) y una banda más amplia suma prioridad porque aumenta la
posibilidad de que el consumo real quede muy por encima del P50.

Escala de interpretación: baja < 35 <= media < 70 <= alta.
"""
from __future__ import annotations

from dataclasses import dataclass, field

INF = float("inf")


def trapecio(x: float, a: float, b: float, c: float, d: float) -> float:
    """Pertenencia trapezoidal; a=b o c=d permiten hombros abiertos (incl. infinito)."""
    if x < a or x > d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a) / (b - a)
    return (d - x) / (d - c)


def triangulo(x: float, a: float, b: float, c: float) -> float:
    return trapecio(x, a, b, b, c)


EXCESO = {
    "bajo": lambda x: trapecio(x, -INF, -INF, 10, 30),
    "medio": lambda x: triangulo(x, 10, 40, 70),
    "alto": lambda x: trapecio(x, 50, 80, INF, INF),
}
AMPLITUD = {
    "estrecha": lambda x: trapecio(x, -INF, -INF, 30, 60),
    "media": lambda x: triangulo(x, 30, 60, 100),
    "amplia": lambda x: trapecio(x, 70, 100, INF, INF),
}
# Parámetros para graficar y documentar
PARAMETROS = {
    "exceso": {"bajo": "trapecio(-, -, 10, 30)", "medio": "triángulo(10, 40, 70)", "alto": "trapecio(50, 80, +, +)"},
    "amplitud": {"estrecha": "trapecio(-, -, 30, 60)", "media": "triángulo(30, 60, 100)",
                 "amplia": "trapecio(70, 100, +, +)"},
}

# Matriz de Sugeno: (exceso, amplitud) -> constante de prioridad
REGLAS = [
    ("S1", "bajo", "estrecha", 5),
    ("S2", "bajo", "media", 15),
    ("S3", "bajo", "amplia", 30),
    ("S4", "medio", "estrecha", 40),
    ("S5", "medio", "media", 50),
    ("S6", "medio", "amplia", 60),
    ("S7", "alto", "estrecha", 75),
    ("S8", "alto", "media", 85),
    ("S9", "alto", "amplia", 95),
]

CORTES_ESCALA = ((35, "baja"), (70, "media"), (INF, "alta"))


def escala(prioridad: float) -> str:
    for limite, etiqueta in CORTES_ESCALA:
        if prioridad < limite:
            return etiqueta
    return "alta"


def calcular_entradas(p10: float, p50: float, p90: float, referencia: float):
    """Exceso y amplitud relativa (%). Devuelve (None, None) si la referencia falta o es 0."""
    if referencia is None or referencia <= 0:
        return None, None
    exceso = max(0.0, (p50 - referencia) / referencia * 100)
    amplitud = (p90 - p10) / referencia * 100
    return exceso, amplitud


@dataclass
class ResultadoSugeno:
    exceso: float
    amplitud: float
    pertenencias: dict
    activadas: list = field(default_factory=list)  # (id, exceso, amplitud, fuerza, constante)
    prioridad: float = 0.0
    nivel: str = "baja"

    def traza(self) -> str:
        e, a = self.pertenencias["exceso"], self.pertenencias["amplitud"]
        lin = [f"Exceso = {self.exceso:.1f} %  ->  " + ", ".join(f"μ_{k}={v:.3f}" for k, v in e.items()),
               f"Amplitud = {self.amplitud:.1f} %  ->  " + ", ".join(f"μ_{k}={v:.3f}" for k, v in a.items()),
               "Reglas activadas:"]
        for rid, te, ta, w, z in self.activadas:
            lin.append(f"  {rid}: SI exceso es {te} Y banda es {ta} -> z={z}  "
                       f"w=min({e[te]:.3f}, {a[ta]:.3f})={w:.3f}")
        num = " + ".join(f"{w:.3f}·{z}" for _, _, _, w, z in self.activadas)
        den = " + ".join(f"{w:.3f}" for _, _, _, w, _ in self.activadas)
        lin.append(f"Prioridad = ({num}) / ({den}) = {self.prioridad:.2f}  ->  {self.nivel.upper()}")
        return "\n".join(lin)


def inferir(exceso: float, amplitud: float) -> ResultadoSugeno:
    mu_e = {k: f(exceso) for k, f in EXCESO.items()}
    mu_a = {k: f(amplitud) for k, f in AMPLITUD.items()}
    activadas = []
    for rid, te, ta, z in REGLAS:
        w = min(mu_e[te], mu_a[ta])
        if w > 0:
            activadas.append((rid, te, ta, w, z))
    if not activadas:  # no debería ocurrir: las funciones cubren todo el dominio
        raise ValueError("Ninguna regla se activó")
    suma_w = sum(a[3] for a in activadas)
    prioridad = sum(a[3] * a[4] for a in activadas) / suma_w
    return ResultadoSugeno(exceso, amplitud, {"exceso": mu_e, "amplitud": mu_a},
                           activadas, prioridad, escala(prioridad))
