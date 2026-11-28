"""Pronóstico probabilístico con Chronos-Bolt Tiny.

Modelo: https://huggingface.co/amazon/chronos-bolt-tiny (se ejecuta localmente
con el paquete ``chronos-forecasting``). Recibe las 144 lecturas previas y
devuelve los cuantiles P10, P50 y P90 del siguiente intervalo de 10 minutos.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MODELO_HF = "amazon/chronos-bolt-tiny"
CUANTILES = (0.1, 0.5, 0.9)


@dataclass
class Pronostico:
    p10: float
    p50: float
    p90: float

    def __post_init__(self):
        # Garantiza el orden P10 <= P50 <= P90
        self.p10, self.p50, self.p90 = sorted((float(self.p10), float(self.p50), float(self.p90)))


class PronosticadorChronos:
    """Envoltura mínima de Chronos-Bolt Tiny."""

    def __init__(self, modelo: str = MODELO_HF, dispositivo: str = "cpu"):
        import torch
        from chronos import BaseChronosPipeline

        self._torch = torch
        self.pipeline = BaseChronosPipeline.from_pretrained(
            modelo, device_map=dispositivo, torch_dtype=torch.float32)

    def pronosticar(self, lecturas) -> Pronostico:
        ctx = self._torch.tensor(np.asarray(lecturas, dtype=np.float32))
        cuantiles, _media = self.pipeline.predict_quantiles(
            ctx, prediction_length=1, quantile_levels=list(CUANTILES))
        q = cuantiles[0, 0].detach().cpu().numpy()  # forma [serie, paso, cuantil]
        return Pronostico(*q)


class PronosticoFijo:
    """Pronosticador de valores dados (para las pruebas controladas C1-C5)."""

    def __init__(self, p10: float, p50: float, p90: float):
        self.valor = Pronostico(p10, p50, p90)

    def pronosticar(self, lecturas=None) -> Pronostico:
        return self.valor
