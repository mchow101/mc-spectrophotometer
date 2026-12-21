"""Linear wavelength calibration from paired Pi captures and bench scans."""

import csv
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from spectrophotometer_analysis import (
    CALIBRATION_PATH, DEFAULT_CROP, DEFAULT_ROTATION, DEFAULT_ROWS, FRAME_SIZE,
    blank_rgb_profile, fitted_wavelength_calibration, load_rgb, load_wavelength_model,
    match_blank_rgb_calibration, raw_rgb_crop, raw_column_spectra, rotate_and_crop,
)


def decode_frame(jpeg, dng):
    import rawpy

    image = load_rgb(BytesIO(jpeg))
    if image.size != FRAME_SIZE:
        raise ValueError("Use the unrotated 3280 × 2464 camera mode.")
    try:
        raw, white = raw_rgb_crop(BytesIO(dng), FRAME_SIZE, DEFAULT_ROTATION, DEFAULT_CROP)
    except rawpy.LibRawError as error:
        raise ValueError(f"Cannot read the paired DNG. {error}") from error
    return rotate_and_crop(image), raw, white


def sample_trace(blank, dark, sample):
    """Keep only the same-column RAW trace for each sample repeat."""
    return raw_column_spectra(blank[1], dark[1], {"sample": sample[1]}, DEFAULT_ROWS, blank[2])["sample"]


def read_scans(data, names):
    """Read tidy, wide or paired-column instrument CSVs, matching names without case."""
    rows = list(csv.reader(StringIO(data.decode("utf-8-sig")), strict=True))
    if not rows:
        raise ValueError("The reference CSV is empty.")
    header = [v.strip().casefold() for v in rows[0]]
    scans = {name.casefold(): [] for name in names}

    def append(name, row, x, y):
        if name not in scans or x >= len(row) or not row[x].strip():
            return
        try:
            nm = float(row[x])
            value = float(row[y]) if y < len(row) and row[y].strip() else np.nan
        except ValueError as error:
            raise ValueError(f"Check numeric wavelengths and absorbance for {name}.") from error
        if not np.isfinite(nm) or np.isinf(value):
            raise ValueError(f"Invalid reference values for {name}.")
        scans[name].append((nm, value))

    if {"sample", "wavelength_nm", "absorbance"}.issubset(header):
        key, x, y = map(header.index, ("sample", "wavelength_nm", "absorbance"))
        for row in rows[1:]:
            if key < len(row):
                append(row[key].strip().casefold(), row, x, y)
    else:
        # The bench export has three header rows and a separate wavelength axis per dye.
        wide = header[0] in ("wavelength_nm", "wavelength (nm)") if header else False
        for i, name in enumerate(header):
            if name in scans:
                for row in rows[1 if wide else 3:]:
                    append(name, row, 0 if wide else i, i if wide else i + 1)
    result = {}
    for name in names:
        pairs = scans[name.casefold()]
        if len(pairs) < 2:
            raise ValueError(f"Missing reference scan for {name}. Check the sample names.")
        nm, absorbance = np.asarray(sorted(pairs)).T
        finite = absorbance[np.isfinite(absorbance)]
        if np.any(np.diff(nm) <= 0) or finite.size < 2 or np.ptp(finite) == 0:
            raise ValueError(f"Use distinct wavelengths and varying absorbance for {name}.")
        result[name] = nm, absorbance
    return result


def fit_linear(traces, scans):
    """Notebook endpoint search with closed-form weighted nonnegative regression."""
    matrix = np.asarray(list(traces.values()), dtype=float)  # sample, repeat, column
    columns = np.flatnonzero(np.isfinite(matrix).all(axis=(0, 1)))
    if columns.size < 5:
        raise ValueError("Too few shared RAW columns. Check blank brightness and exposure.")
    fraction = (columns - columns[0]) / np.ptp(columns)
    # Retain the notebook's conservative reference mask across the entire search.
    bend = 0.6 * fraction * (1 - fraction)
    low = 610 + (400 - 610) * (fraction + bend)
    high = 730 + (525 - 730) * (fraction - bend)
    spectra = matrix[:, :, columns]
    median = np.median(spectra, axis=1)
    weights = 1 / (np.std(spectra, axis=1, ddof=1)**2 + 0.02**2)
    for i, name in enumerate(traces):
        nm, values = scans[name]
        left = np.maximum(np.searchsorted(nm, low, side="right") - 1, 0)
        right = np.minimum(np.searchsorted(nm, high), len(nm) - 1)
        missing = np.r_[0, np.cumsum(~np.isfinite(values))]
        usable = (low >= nm[0]) & (high <= nm[-1]) & (missing[right + 1] == missing[left])
        if usable.sum() < 2:
            raise ValueError(f"{name} needs more continuous reference coverage. Try 400–730 nm.")
        weights[i, ~usable] = 0
        if np.ptp(median[i, usable]) == 0:
            raise ValueError(f"{name} has a flat camera spectrum. Retake the sample.")
    weights /= weights.sum(axis=1, keepdims=True)
    mean = (weights * median).sum(axis=1)
    centered = median - mean[:, None]
    variance = (weights * centered**2).sum(axis=1)

    def score(red, blue):
        axis = red + (blue - red) * fraction
        target = np.stack([np.interp(axis, *scans[name]) for name in traces])
        target = np.where(weights > 0, target, 0)
        target_mean = (weights * target).sum(axis=1)
        delta = target - target_mean[:, None]
        target_var = (weights * delta**2).sum(axis=1)
        scale = np.maximum(0, (weights * centered * delta).sum(axis=1) / variance)
        adjusted = target_mean[:, None] + scale[:, None] * centered
        error = (weights * (adjusted - target)**2).sum(axis=1)
        loss = np.divide(error, target_var, out=np.ones_like(error), where=target_var > 1e-12)
        return loss.mean(), adjusted, np.sqrt(error), scale

    best = np.inf
    red_range, blue_range = (610, 730), (400, 525)
    for step in (2, 0.25, 0.05):
        for r in np.arange(red_range[0], red_range[1] + step / 2, step).clip(*red_range):
            for b in np.arange(blue_range[0], blue_range[1] + step / 2, step).clip(*blue_range):
                loss = score(r, b)[0]
                if loss < best:
                    best, red, blue = loss, r, b
        red_range = (max(610, red - step), min(730, red + step))
        blue_range = (max(400, blue - step), min(525, blue + step))
    endpoints = [round(float(red), 2), round(float(blue), 2)]
    _, adjusted, errors, scale = score(*endpoints)
    if not np.any(scale > 0):
        raise ValueError("No positive alignment found. Check the samples and reference scans.")
    return columns, endpoints, adjusted, errors, scale


def preview_calibration(traces, scans, blank, dark):
    columns, nm, adjusted, errors, scale = fit_linear(traces, scans)
    rgb, fractions = blank_rgb_profile(blank, dark, DEFAULT_ROWS)
    bright = columns[rgb[columns].max(axis=1) >= 8]
    if bright.size < 5:
        raise ValueError("The water blank is too dim for five RGB points.")
    anchors = np.array([40, 125, 215, 305, 415])
    if not np.isin(anchors, bright).all():
        anchors = bright[np.linspace(0, len(bright) - 1, 5).round().astype(int)]
    model = {
        "format": "linear-dye-v1", "image_size": FRAME_SIZE, "rotation": DEFAULT_ROTATION,
        "crop": DEFAULT_CROP, "rows": DEFAULT_ROWS, "columns": columns[[0, -1]].tolist(),
        "wavelength_nm": nm, "rgb_columns": anchors.tolist(),
        "rgb_fractions": fractions[anchors].round(8).tolist(),
    }
    data = (json.dumps(model, indent=2, allow_nan=False) + "\n").encode()
    loaded = load_wavelength_model(BytesIO(data))
    fitted = fitted_wavelength_calibration(FRAME_SIZE, DEFAULT_ROTATION, DEFAULT_CROP, model=loaded)
    match_blank_rgb_calibration(blank, dark, DEFAULT_ROWS, fitted)
    return data, fitted.wavelength_nm, columns, adjusted, errors, scale


def install_calibration(data, path=CALIBRATION_PATH):
    """Validate the preview bytes and replace the default in one filesystem operation."""
    load_wavelength_model(BytesIO(data))
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as staged:
            temporary = Path(staged.name)
            staged.write(data)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
