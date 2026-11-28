"""Reglas de recomendación derivadas de publicaciones de la CFE.

Fuentes (sección 5 del documento del proyecto):
* [SMA] CFE, "Somos más que ahorro". https://app.cfe.mx/Libros/LIBRO_Somos_mas_que_ahorro.pdf
  - p. 58 "Conservación/ahorro de energía y eficiencia energética en aparatos electrónicos"
  - p. 60-61 "Consideraciones para aires acondicionados"
  - p. 62 "Iluminar y ahorrar es posible"
* [YHL] CFE, "¡Y se hizo la luz! 18 preguntas para aprender sobre energía eléctrica".
  https://app.cfe.mx/Libros/LIBRO_se_hizo_la_luz.pdf
  - p. 110 "¿Qué otras maneras hay para ahorrar la energía eléctrica?"
  - p. 111 "Tips para ahorrar energía de forma cotidiana"

Hechos del aparato
------------------
Los hechos se piden por separado (estado, ocupación, ajuste de temperatura...),
porque Appliances es un consumo agregado y no permite atribuir el consumo a
un equipo sin mediciones por aparato. Cada hecho puede valer:
  * un valor (True/False/número)  -> se evalúa la regla;
  * None                          -> dato DESCONOCIDO: si la regla lo necesita,
                                     queda pendiente y se indica qué confirmar;
  * ausente del diccionario       -> el usuario no reportó ese aparato: la regla
                                     no se evalúa (se mira el dato principal: el
                                     estado del equipo o la primera entrada).

Orden de las recomendaciones aplicables: puntaje = grado de activación x impacto
(el impacto es un criterio del equipo: el aire acondicionado y las fugas pesan
más porque son las cargas más grandes). Empates: por id. Las pendientes se
listan después, también por impacto.
"""
from __future__ import annotations

from dataclasses import dataclass, field

FUENTES = {
    "SMA": ("CFE. Somos más que ahorro", "https://app.cfe.mx/Libros/LIBRO_Somos_mas_que_ahorro.pdf"),
    "YHL": ("CFE (2023). ¡Y se hizo la luz! 18 preguntas para aprender sobre energía eléctrica",
            "https://app.cfe.mx/Libros/LIBRO_se_hizo_la_luz.pdf"),
}

PREGUNTAS = {
    "aa_encendido": "¿El aire acondicionado está encendido? (s/n)",
    "temp_termostato_c": "¿A qué temperatura (°C) está ajustado el termostato del aire acondicionado?",
    "habitacion_ocupada": "¿Hay alguien en la habitación donde está encendido el equipo/luces? (s/n)",
    "dias_desde_limpieza_filtro": "¿Cuántos días han pasado desde la última limpieza del filtro del aire acondicionado?",
    "horas_uso_aa": "¿Cuántas horas al día se usa el aire acondicionado?",
    "luces_encendidas": "¿Hay luces encendidas? (s/n)",
    "aparatos_en_espera": "¿Cuántos aparatos o cargadores están conectados sin usarse (en espera)?",
    "medidor_avanza_todo_apagado": "Con todo apagado y desconectado, ¿el medidor sigue avanzando? (s/n)",
    "distancia_refrigerador_cm": "¿A cuántos centímetros de la pared está el refrigerador?",
}


def rampa_descendente(x, total_en, cero_en):
    """1 si x <= total_en, 0 si x >= cero_en, lineal en medio."""
    if x <= total_en:
        return 1.0
    if x >= cero_en:
        return 0.0
    return (cero_en - x) / (cero_en - total_en)


def rampa_ascendente(x, cero_en, total_en):
    """0 si x <= cero_en, 1 si x >= total_en, lineal en medio."""
    if x <= cero_en:
        return 0.0
    if x >= total_en:
        return 1.0
    return (x - cero_en) / (total_en - cero_en)


@dataclass
class ReglaCFE:
    id: str
    equipo: str
    entradas: list
    antecedente: str
    accion: str
    fuente: str
    seccion: str
    umbral_documento: str
    umbral_equipo: str
    impacto: float
    grado: callable = field(repr=False, default=None)  # hechos -> [0,1]
    condicion_previa: tuple | None = None  # (hecho, valor) que debe cumplirse para evaluar
    gradual: bool = False


REGLAS_CFE = [
    ReglaCFE(
        "R1", "Aire acondicionado", ["aa_encendido", "temp_termostato_c"],
        "AA encendido Y termostato por debajo de 24 °C (activación gradual: 0 en 24 °C, 1 en 20 °C o menos)",
        "Sube el termostato al rango de 24 a 26 °C; por debajo de 20 °C el compresor trabaja de más.",
        "SMA", "p. 60, Consideraciones para aires acondicionados",
        "Temperatura óptima 24-26 °C; por debajo de 20 °C mayor trabajo del compresor.",
        "Rampa lineal entre 24 °C (grado 0) y 20 °C (grado 1).",
        1.0, lambda h: rampa_descendente(h["temp_termostato_c"], 20, 24),
        ("aa_encendido", True), gradual=True),
    ReglaCFE(
        "R2", "Aire acondicionado", ["aa_encendido", "habitacion_ocupada"],
        "AA encendido Y habitación desocupada",
        "Apaga el aire acondicionado al salir del espacio en el que lo estés usando.",
        "SMA", "p. 61, Consideraciones para aires acondicionados",
        "Apagar al salir del espacio.", "-",
        1.0, lambda h: float(h["habitacion_ocupada"] is False), ("aa_encendido", True)),
    ReglaCFE(
        "R3", "Aire acondicionado", ["dias_desde_limpieza_filtro"],
        "Días desde la última limpieza del filtro > 15",
        "Limpia el filtro de aire: los filtros sucios sobrecargan el compresor.",
        "SMA", "p. 61, Consideraciones para aires acondicionados",
        "Limpiar el filtro cada 15 días.", "-",
        0.7, lambda h: float(h["dias_desde_limpieza_filtro"] > 15)),
    ReglaCFE(
        "R4", "Aire acondicionado", ["horas_uso_aa"],
        "Horas de uso diario > 8 (activación gradual: 0 en 8 h, 1 en 12 h o más)",
        "Modera las horas de uso del equipo (de 3 a 8 horas); si tienes varios equipos, divide las horas.",
        "SMA", "p. 61, Consideraciones para aires acondicionados",
        "Uso recomendado de 3 a 8 horas.", "Rampa lineal entre 8 h (grado 0) y 12 h (grado 1).",
        0.8, lambda h: rampa_ascendente(h["horas_uso_aa"], 8, 12), gradual=True),
    ReglaCFE(
        "R5", "Iluminación", ["luces_encendidas", "habitacion_ocupada"],
        "Luces encendidas Y habitación desocupada",
        "Apaga las luces al momento de salir de una habitación vacía y aprovecha la luz natural.",
        "SMA", "p. 62, Iluminar y ahorrar es posible",
        "Apagar las luces de habitaciones vacías.", "-",
        0.5, lambda h: float(h["habitacion_ocupada"] is False), ("luces_encendidas", True)),
    ReglaCFE(
        "R6", "Aparatos electrónicos", ["aparatos_en_espera"],
        "Aparatos o cargadores conectados sin uso >= 1 (grado = n/3, máximo 1)",
        "Apaga y desconecta los aparatos y cargadores que no utilices: siguen consumiendo aunque estén apagados.",
        "SMA", "p. 58, Aparatos electrónicos; YHL p. 111 (\"vampiros\")",
        "Desconectar aparatos sin uso.", "Grado proporcional: 3 o más aparatos = 1.",
        0.4, lambda h: min(1.0, h["aparatos_en_espera"] / 3), gradual=True),
    ReglaCFE(
        "R7", "Instalación eléctrica", ["medidor_avanza_todo_apagado"],
        "Con todo desconectado, el medidor sigue avanzando",
        "Hay una posible fuga eléctrica: repórtala a la compañía suministradora.",
        "YHL", "p. 110, ¿Qué otras maneras hay para ahorrar la energía eléctrica?",
        "Revisar el medidor con todo desconectado.", "-",
        0.9, lambda h: float(h["medidor_avanza_todo_apagado"] is True)),
    ReglaCFE(
        "R8", "Refrigerador", ["distancia_refrigerador_cm"],
        "Distancia del refrigerador a la pared < 10 cm",
        "Separa el refrigerador 10 cm de la pared y aléjalo de fuentes de calor.",
        "YHL", "p. 111, Tips para ahorrar energía de forma cotidiana",
        "Ubicarlo a 10 cm de la pared.", "-",
        0.5, lambda h: float(h["distancia_refrigerador_cm"] < 10)),
]


@dataclass
class Evaluacion:
    regla: ReglaCFE
    estado: str  # "aplica" | "no_aplica" | "pendiente" | "sin_datos"
    grado: float = 0.0
    faltantes: list = field(default_factory=list)

    @property
    def puntaje(self) -> float:
        return self.grado * self.regla.impacto


def evaluar_regla(regla: ReglaCFE, hechos: dict) -> Evaluacion:
    # El aparato se considera reportado si viene su dato principal (el estado del
    # equipo cuando la regla lo exige, o su primera entrada en otro caso).
    principal = regla.condicion_previa[0] if regla.condicion_previa else regla.entradas[0]
    if principal not in hechos:
        return Evaluacion(regla, "sin_datos")
    if regla.condicion_previa:
        clave, valor = regla.condicion_previa
        if clave in hechos and hechos[clave] is not None and hechos[clave] != valor:
            return Evaluacion(regla, "no_aplica")
    faltantes = [e for e in regla.entradas if hechos.get(e) is None]
    if faltantes:
        return Evaluacion(regla, "pendiente", faltantes=faltantes)
    grado = float(regla.grado(hechos))
    return Evaluacion(regla, "aplica" if grado > 0 else "no_aplica", grado)


def evaluar(hechos: dict) -> list:
    """Evalúa todas las reglas y las devuelve ordenadas (aplicables primero)."""
    evals = [evaluar_regla(r, hechos) for r in REGLAS_CFE]
    aplican = sorted([e for e in evals if e.estado == "aplica"], key=lambda e: (-e.puntaje, e.regla.id))
    pend = sorted([e for e in evals if e.estado == "pendiente"], key=lambda e: (-e.regla.impacto, e.regla.id))
    resto = [e for e in evals if e.estado not in ("aplica", "pendiente")]
    return aplican + pend + resto


def cita(regla: ReglaCFE) -> str:
    titulo, url = FUENTES[regla.fuente]
    return f"{titulo}, {regla.seccion}. {url}"
