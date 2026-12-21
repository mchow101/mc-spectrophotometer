"""NumPy inference for the notebook's exported CNN and log-ridge models."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


MODEL_PATH = Path(__file__).with_name("juice_models.json")


@dataclass(frozen=True)
class JuicePrediction:
    juice: str
    confidence: float
    concentration_pct: float | None


def load_juice_model():
    with MODEL_PATH.open(encoding="utf-8") as file:
        return json.load(file)


def _linear(model, features):
    return np.asarray(model["weights"]) @ features + model["intercept"]


def resample_cnn_spectrum(wavelength_nm, absorbance, grid):
    """Interpolate finite RAW absorbance values without extrapolating."""
    wavelength_nm = np.asarray(wavelength_nm, dtype=float)
    absorbance = np.asarray(absorbance, dtype=float)
    if wavelength_nm.ndim != 1 or wavelength_nm.shape != absorbance.shape:
        raise ValueError("The RAW spectrum and wavelength axis must have the same column grid.")
    finite = np.isfinite(wavelength_nm) & np.isfinite(absorbance)
    wavelength_nm, absorbance = wavelength_nm[finite], absorbance[finite]
    order = np.argsort(wavelength_nm)
    if (order.size < 2 or wavelength_nm[order[0]] > grid[0]
            or wavelength_nm[order[-1]] < grid[-1]):
        raise ValueError(f"The RAW spectrum must cover {grid[0]:g}–{grid[-1]:g} nm for juice prediction.")
    return np.interp(grid, wavelength_nm[order], absorbance[order])


def normalize_spectral_shape(spectra):
    rms = np.sqrt(np.mean(spectra**2, axis=-1, keepdims=True))
    return spectra / np.where(rms == 0, 1, rms)


def _cnn_probabilities(classifier, spectrum):
    grid = classifier["wavelength_nm"]
    signal = resample_cnn_spectrum(*spectrum, grid)
    if not np.any(signal):
        raise ValueError("The RAW spectrum has no measurable absorbance in the CNN range.")
    channels = normalize_spectral_shape(signal)[None, :]
    for layer in classifier["convolutions"]:
        weights = np.asarray(layer["weights"])
        width = weights.shape[-1]
        padded = np.pad(channels, ((0, 0), (width // 2, width // 2)))
        windows = sliding_window_view(padded, width, axis=-1)
        channels = np.maximum(np.einsum("ock,clk->ol", weights, windows)
                              + np.asarray(layer["bias"])[:, None], 0)
    pool_width = classifier["pool_width"]
    pooled = channels.reshape(channels.shape[0], -1, pool_width).mean(axis=-1)
    magnitude = (signal.mean() - classifier["mean_center"]) / classifier["mean_scale"]
    logits = _linear(classifier["output"], np.append(pooled.ravel(), magnitude))
    probabilities = np.exp(logits - logits.max())
    return probabilities / probabilities.sum()


def predict_juice(model, wavelength_nm, absorbance):
    """Predict from calibrated, same-column RAW apparent absorbance."""
    probabilities = _cnn_probabilities(model["classifier"], (wavelength_nm, absorbance))
    index = int(probabilities.argmax())
    juice = model["classes"][index]
    confidence = float(probabilities[index])

    wavelength_nm = np.asarray(wavelength_nm, dtype=float)
    absorbance = np.asarray(absorbance, dtype=float)
    edges = model["band_edges_nm"]
    finite = np.isfinite(wavelength_nm) & np.isfinite(absorbance)
    bands = []
    for low, high in zip(edges[:-1], edges[1:]):
        values = absorbance[finite & (wavelength_nm >= low) & (wavelength_nm < high)]
        if values.size == 0:
            return JuicePrediction(juice, confidence, None)
        bands.append(values.mean())
    # Clip on the log scale before exponentiating, equivalent to clipping the percentage.
    shared_log = _linear(model["shared_log_linear"], np.array([np.mean(bands)]))
    estimate = np.expm1(np.clip(shared_log, 0, np.log1p(100)))
    return JuicePrediction(juice, confidence, float(estimate))
