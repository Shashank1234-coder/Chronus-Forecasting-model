"""Step 3 - Chronos-3 wrapper. Loads the model once; one prediction at a time (the lock protects CPU / memory)."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from app.config import Settings
from app.pipeline.weights import resolve_model_path


@dataclass
class ForecastOut:
    total: np.ndarray      # (n,)    median of the horizon total
    p10: np.ndarray        # (n,)    10th percentile of the horizon total
    p90: np.ndarray        # (n,)    90th percentile of the horizon total
    weekly: np.ndarray     # (n, h)  median per week


class Forecaster(Protocol):
    def predict(self, inputs: Sequence, horizon: int) -> ForecastOut: ...


class ChronosForecaster:
    def __init__(self, s: Settings):
        self.s = s
        self._pipe = None
        self._lock = threading.RLock()

    def load(self) -> None:
        with self._lock:
            if self._pipe is None:
                from chronos import Chronos3Pipeline
                self._pipe = Chronos3Pipeline.from_pretrained(resolve_model_path(self.s.model_id), device_map=self.s.device)
                q = self._pipe.quantiles
                self._q = {p: q.index(p) for p in (0.1, 0.5, 0.9)}

    def predict(self, inputs: Sequence, horizon: int) -> ForecastOut:
        """inputs: arrays, or dicts with target / past_covariates / future_covariates (all the same kind)."""
        if len(inputs) == 0:
            z = np.zeros(0)
            return ForecastOut(z, z, z, np.zeros((0, horizon)))
        with self._lock:
            self.load()
            q, bs = self._q, self.s.batch_size
            total, p10, p90, weekly = [], [], [], []
            for i in range(0, len(inputs), bs):
                batch = list(inputs[i:i + bs])
                for p in self._pipe.predict(batch, prediction_length=horizon, aggregation="sum", cross_learning=False):
                    total.append(p[0, q[0.5], 0].item()); p10.append(p[0, q[0.1], 0].item()); p90.append(p[0, q[0.9], 0].item())
                for p in self._pipe.predict(batch, prediction_length=horizon, cross_learning=False):
                    weekly.append(p[0].numpy()[q[0.5]])
        return ForecastOut(np.array(total), np.array(p10), np.array(p90), np.array(weekly))
