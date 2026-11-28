"""Carga del histórico de lecturas y construcción de los cortes de prueba.

Fuente de datos
---------------
* Smart Home Appliance Energy Prediction (Hugging Face):
  https://huggingface.co/datasets/hoangbang/smart-home-energy-prediction
  Se usan las columnas ``date`` y ``Appliances`` de la partición ``train``.
* Ficha original (UCI, id 374): https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction
  ``Appliances`` = energía agregada en Wh por intervalo de 10 minutos.

La primera vez que se ejecuta, el programa descarga la partición train y
guarda una copia local en ``data/train.csv`` para no volver a descargarla.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import pandas as pd

DATASET_HF = "hoangbang/smart-home-energy-prediction"
INTERVALO = pd.Timedelta(minutes=10)
LECTURAS_CONTEXTO = 144  # 144 x 10 min = 24 h
DIAS_REFERENCIA = 14


def descargar_train(ruta_csv: str) -> pd.DataFrame:
    """Descarga la partición train desde Hugging Face y guarda date/Appliances."""
    from datasets import load_dataset  # importación diferida: solo si hace falta

    ds = load_dataset(DATASET_HF, split="train")
    df = ds.to_pandas()[["date", "Appliances"]]
    os.makedirs(os.path.dirname(ruta_csv) or ".", exist_ok=True)
    df.to_csv(ruta_csv, index=False)
    return df


def cargar_historico(ruta_csv: str, descargar: bool = True) -> pd.Series:
    """Devuelve la serie Appliances (Wh) indexada por fecha y hora, ordenada."""
    if os.path.exists(ruta_csv):
        df = pd.read_csv(ruta_csv)
    elif descargar:
        df = descargar_train(ruta_csv)
    else:
        raise FileNotFoundError(ruta_csv)
    df["date"] = pd.to_datetime(df["date"])
    serie = (df.drop_duplicates("date").sort_values("date")
               .set_index("date")["Appliances"].astype(float))
    serie.name = "Appliances"
    return serie


def contexto(serie: pd.Series, corte: pd.Timestamp, n: int = LECTURAS_CONTEXTO):
    """Las ``n`` lecturas consecutivas que terminan en ``corte``.

    Devuelve None si falta alguna (historial insuficiente o con huecos).
    """
    esperadas = pd.date_range(end=corte, periods=n, freq=INTERVALO)
    valores = serie.reindex(esperadas)
    if valores.isna().any():
        return None
    return valores


def lecturas_referencia(serie: pd.Series, objetivo: pd.Timestamp, dias: int = DIAS_REFERENCIA) -> pd.Series:
    """Lecturas de la misma franja horaria del objetivo en los ``dias`` días previos."""
    fechas = [objetivo - pd.Timedelta(days=d) for d in range(1, dias + 1)]
    return serie.reindex(fechas)


def consumo_habitual(serie: pd.Series, objetivo: pd.Timestamp, dias: int = DIAS_REFERENCIA):
    """Mediana de la misma franja en los 14 días previos (None si no hay datos)."""
    lect = lecturas_referencia(serie, objetivo, dias).dropna()
    if lect.empty:
        return None
    return float(lect.median())


@dataclass
class Corte:
    caso: str
    solicitado: pd.Timestamp
    corte: pd.Timestamp
    objetivo: pd.Timestamp
    cambios: list = field(default_factory=list)

    @property
    def movido(self) -> bool:
        return self.corte != self.solicitado


def corte_valido(serie: pd.Series, caso: str, solicitado: str | pd.Timestamp, max_pasos: int = 1000) -> Corte:
    """Busca, desde ``solicitado``, el primer corte que cumpla las condiciones de la sección 6.1:

    1. 144 lecturas consecutivas terminando en el corte.
    2. Una lectura en la franja objetivo en cada uno de los 14 días previos.
    3. Lectura real disponible en el intervalo objetivo (para calcular el error).
    """
    t0 = pd.Timestamp(solicitado)
    t = t0
    cambios = []
    for _ in range(max_pasos):
        objetivo = t + INTERVALO
        motivo = None
        if contexto(serie, t) is None:
            motivo = "no hay 144 lecturas consecutivas"
        elif lecturas_referencia(serie, objetivo).isna().any():
            motivo = "falta una lectura de la franja objetivo en los 14 días previos"
        elif objetivo not in serie.index:
            motivo = "no existe la lectura real del intervalo objetivo"
        if motivo is None:
            return Corte(caso, t0, t, objetivo, cambios)
        cambios.append(f"{t:%d/%m/%Y %H:%M}: {motivo}")
        t = t + INTERVALO
    raise ValueError(f"No se encontró un corte válido para {caso} desde {t0}")
