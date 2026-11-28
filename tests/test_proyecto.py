import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from consumo import datos, difuso  # noqa: E402
from consumo import recomendaciones as rec  # noqa: E402
from consumo.diagnostico import diagnosticar_corte, diagnosticar_valores  # noqa: E402
from consumo.pronostico import Pronostico, PronosticoFijo  # noqa: E402
import main  # noqa: E402


# ---------------- Lógica difusa (Sugeno) ----------------
@pytest.mark.parametrize("p,ref,exceso,amplitud,prioridad,nivel", [
    ((56, 80, 104), 80, 0, 60, 15, "baja"),        # C1
    ((96, 120, 144), 80, 50, 60, 50, "media"),     # C2
    ((96, 144, 176), 80, 80, 100, 95, "alta"),     # C3
    ((82, 100, 118), 80, 25, 45, 100 / 3, "baja"),  # C6 traslape
])
def test_casos_controlados(p, ref, exceso, amplitud, prioridad, nivel):
    e, a = difuso.calcular_entradas(*p, ref)
    assert e == pytest.approx(exceso) and a == pytest.approx(amplitud)
    r = difuso.inferir(e, a)
    assert r.prioridad == pytest.approx(prioridad)
    assert r.nivel == nivel


def test_traslape_a_mano():
    r = difuso.inferir(25, 45)
    assert {x[0]: x[3] for x in r.activadas} == pytest.approx({"S1": .25, "S2": .25, "S4": .5, "S5": .5})
    assert r.prioridad == pytest.approx((.25 * 5 + .25 * 15 + .5 * 40 + .5 * 50) / 1.5)


def test_sin_referencia():
    assert difuso.calcular_entradas(96, 120, 144, None) == (None, None)
    assert difuso.calcular_entradas(96, 120, 144, 0) == (None, None)


def test_exceso_nunca_negativo():
    e, _ = difuso.calcular_entradas(10, 40, 60, 80)
    assert e == 0


def test_toda_entrada_activa_alguna_regla_y_extremos():
    for e in np.linspace(0, 1000, 401):
        for a in np.linspace(0, 1000, 401):
            assert difuso.inferir(e, a).activadas
    assert difuso.inferir(0, 0).prioridad == 5
    assert difuso.inferir(1e6, 1e6).prioridad == 95


def test_monotonia_practica():
    """La prioridad no baja al crecer el exceso o la banda (tolerancia de 1 punto:
    con la fuerza por mínimo, en zonas de doble traslape hay caídas < 0.6 puntos)."""
    for a in range(0, 201, 5):
        v = [difuso.inferir(e, a).prioridad for e in range(0, 151, 1)]
        assert all(x <= y + 1.0 for x, y in zip(v, v[1:]))
    for e in range(0, 151, 5):
        v = [difuso.inferir(e, a).prioridad for a in range(0, 201, 1)]
        assert all(x <= y + 1.0 for x, y in zip(v, v[1:]))
    # Tendencia global: más exceso o más banda nunca reduce el nivel
    assert difuso.inferir(0, 60).prioridad < difuso.inferir(50, 60).prioridad < difuso.inferir(90, 60).prioridad
    assert difuso.inferir(50, 0).prioridad < difuso.inferir(50, 60).prioridad < difuso.inferir(50, 150).prioridad


# ---------------- Recomendaciones CFE ----------------
def test_c2_vs_c4():
    c2 = rec.evaluar(main.HECHOS_C2)
    c4 = rec.evaluar(main.HECHOS_C4)
    assert [e.regla.id for e in c2 if e.estado == "aplica"] == ["R1", "R3"]
    assert c2[0].grado == pytest.approx(0.75)  # 21 °C: (24-21)/(24-20)
    assert [e.regla.id for e in c4 if e.estado == "aplica"] == ["R3"]
    pend = [e for e in c4 if e.estado == "pendiente"]
    assert pend[0].regla.id == "R1" and pend[0].faltantes == ["temp_termostato_c"]


def test_regla_gradual_temperatura():
    r1 = rec.REGLAS_CFE[0]
    grados = [rec.evaluar_regla(r1, {"aa_encendido": True, "temp_termostato_c": t}).grado
              for t in (26, 24, 23, 22, 20, 18)]
    assert grados == pytest.approx([0, 0, .25, .5, 1, 1])


def test_aa_apagado_no_aplica():
    ev = rec.evaluar({"aa_encendido": False, "temp_termostato_c": 18})
    assert all(e.estado != "aplica" for e in ev if e.regla.id in ("R1", "R2"))


def test_sin_hechos_no_hay_recomendaciones():
    assert all(e.estado == "sin_datos" for e in rec.evaluar({}))


def test_todas_las_reglas_tienen_fuente_cfe():
    assert len(rec.REGLAS_CFE) >= 4
    assert any(r.gradual for r in rec.REGLAS_CFE)
    for r in rec.REGLAS_CFE:
        assert "app.cfe.mx" in rec.cita(r) and r.seccion.startswith("p.")


# ---------------- Datos y flujo histórico (con un pronosticador fijo) ----------------
@pytest.fixture
def serie():
    idx = pd.date_range("2016-01-11 00:00", "2016-02-20 23:50", freq="10min")
    rng = np.random.default_rng(0)
    return pd.Series(60 + 10 * rng.random(len(idx)), index=idx, name="Appliances")


def test_contexto_y_huecos(serie):
    t = pd.Timestamp("2016-02-15 06:50")
    assert len(datos.contexto(serie, t)) == 144
    con_hueco = serie.drop(pd.Timestamp("2016-02-15 03:00"))
    assert datos.contexto(con_hueco, t) is None


def test_referencia_mediana_14_dias(serie):
    obj = pd.Timestamp("2016-02-15 07:00")
    s = serie.copy()
    for d in range(1, 15):
        s[obj - pd.Timedelta(days=d)] = d * 10
    assert datos.consumo_habitual(s, obj) == pytest.approx(np.median([d * 10 for d in range(1, 15)]))


def test_corte_se_mueve_si_falta_lectura(serie):
    s = serie.drop(pd.Timestamp("2016-02-10 07:00"))  # falta la franja de un día previo
    c = datos.corte_valido(s, "H1", "2016-02-15 06:50")
    assert c.movido and c.corte == pd.Timestamp("2016-02-15 07:00") and c.cambios


def test_historico_no_usa_la_lectura_real(serie):
    t = pd.Timestamp("2016-02-15 06:50")
    modelo = PronosticoFijo(50, 70, 90)
    d1 = diagnosticar_corte("H", serie, t, modelo)
    s2 = serie.copy()
    s2[t + datos.INTERVALO] = 9999
    d2 = diagnosticar_corte("H", s2, t, modelo)
    assert d1.sugeno.prioridad == d2.sugeno.prioridad
    assert d2.real == 9999 and d2.error_chronos == pytest.approx(9999 - 70)
    assert d2.error_ultima == pytest.approx(abs(serie[t] - 9999))


def test_historial_insuficiente(serie):
    d = diagnosticar_corte("H", serie, pd.Timestamp("2016-01-11 12:00"), PronosticoFijo(1, 2, 3))
    assert d.estado == "historial_insuficiente"


def test_c5_muestra_pronostico_sin_prioridad():
    d = diagnosticar_valores("C5", Pronostico(96, 120, 144), None)
    assert d.estado == "sin_referencia" and d.sugeno is None and d.pronostico.p50 == 120
