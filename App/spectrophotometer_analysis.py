"""Image processing and absorbance calculations for the spectrophotometer."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from matplotlib.colors import rgb_to_hsv
from PIL import Image


DEFAULT_ROTATION = 0
DEFAULT_CROP = (575, 1450, 1000, 1600)
DEFAULT_ROWS = (65, 95)
CALIBRATION_PATH = Path(__file__).with_name("wavelength_calibration.json")
FRAME_SIZE = (3280, 2464)


@dataclass
class WavelengthCalibration:
    pixel_columns: np.ndarray
    wavelength_nm: np.ndarray
    residuals_nm: np.ndarray
    is_placeholder: bool
    rgb_reference: tuple | None = None


def load_rgb(path):
    """Load an image as 8-bit RGB and close the source file."""
    with Image.open(path) as image:
        return image.convert("RGB")


def rotate_and_crop(image, rotation=DEFAULT_ROTATION, crop=DEFAULT_CROP):
    """Extract signed RGB values using bounds in the rotated image."""
    left, top, right, bottom = crop
    if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
        raise ValueError("The crop must fit inside the rotated image.")
    return np.asarray(image.rotate(rotation).crop(crop), dtype=np.int16)


def subtract_dark(rgb, dark_rgb):
    """Subtract matching dark-frame pixels while retaining negative values."""
    if rgb.shape != dark_rgb.shape:
        raise ValueError("The image and dark frame must have matching RGB shapes.")
    return rgb.astype(np.int16, copy=False) - dark_rgb.astype(np.int16, copy=False)


def band_signal(rgb, rows=DEFAULT_ROWS):
    """Average RGB across a band. The stop row is exclusive."""
    start, stop = rows
    if not 0 <= start < stop <= rgb.shape[0]:
        raise ValueError("The row band must fit inside the cropped image.")
    return rgb[start:stop].mean(axis=(0, 2))


HUE_MIN_VALUE = 8 / 255


def raw_geometry(raw, jpeg_size):
    pixels = raw.raw_image_visible
    if pixels.ndim != 2 or raw.raw_pattern is None:
        raise ValueError("Choose a DNG with a Bayer sensor mosaic.")
    if pixels.shape[::-1] != jpeg_size or raw.sizes.flip != 0:
        raise ValueError(
            f"DNG active area is {pixels.shape[1]} × {pixels.shape[0]}. "
            f"Use a paired JPEG and DNG with matching dimensions ({jpeg_size[0]} × {jpeg_size[1]}), "
            "orientation, and framing."
        )
    return pixels


def raw_rgb_crop(source, jpeg_size, rotation, crop):
    """Read linear camera RGB without per-image brightness or white balance."""
    import rawpy

    with rawpy.imread(source) as raw:
        raw_geometry(raw, jpeg_size)
        white_level = raw.white_level
        rgb = raw.postprocess(
            demosaic_algorithm=rawpy.DemosaicAlgorithm.LINEAR,
            output_color=rawpy.ColorSpace.raw, output_bps=16, gamma=(1, 1),
            no_auto_bright=True, no_auto_scale=True, user_flip=0,
            user_wb=[1, 1, 1, 1], user_black=0, user_cblack=[0, 0, 0, 0],
        )
    if rgb.shape[:2][::-1] != jpeg_size or white_level <= 0:
        raise ValueError("The decoded DNG pixel grid or white level is incompatible with this JPEG.")
    channels = [
        np.asarray(Image.fromarray(rgb[..., index]).rotate(rotation).crop(crop))
        for index in range(3)
    ]
    return np.stack(channels, axis=-1).astype(np.float32), white_level


def raw_column_spectra(blank_rgb, dark_rgb, samples, rows, white_level):
    """Return same-column absorbance for the app and its calibration workflow."""
    band = slice(*rows)

    def signal(rgb):
        corrected = np.clip((rgb[band] - dark_rgb[band]) / white_level, 0, 1)
        return corrected.max(axis=2).mean(axis=0)

    blank = signal(blank_rgb)
    columns = np.where(blank >= HUE_MIN_VALUE, np.arange(blank.size), np.nan)
    return {name: apparent_absorbance(signal(rgb), blank, columns) for name, rgb in samples.items()}


def mean_column_hue(band):
    hsv = rgb_to_hsv(band)
    reliable = (hsv[..., 1] >= 0.15) & (hsv[..., 2] >= HUE_MIN_VALUE)
    direction = np.where(reliable, np.exp(2j * np.pi * hsv[..., 0]), 0).sum(axis=0)
    hue = (np.rad2deg(np.angle(direction)) + 30) % 360 - 30
    hue[np.isclose(np.abs(direction), 0)] = np.nan
    return hue


@dataclass
class RawHueSpectrum:
    wavelength_nm: np.ndarray
    column_absorbance: np.ndarray
    hue_matched_absorbance: np.ndarray
    blank_columns: np.ndarray
    hue_distance_deg: np.ndarray


def raw_value_spectra(blank_rgb, dark_rgb, samples, rows, white_level, *, wavelength_nm=None, row_reduction="mean"):
    """Calculate RAW value absorbance using the same row reduction for blank and samples."""
    reducers = {"mean": np.mean, "max": np.max}
    if row_reduction not in reducers:
        raise ValueError("RAW row reduction must be 'mean' or 'max'.")
    reduce_rows = reducers[row_reduction]
    start, stop = rows
    dark = dark_rgb[start:stop]
    blank_band = np.clip((blank_rgb[start:stop] - dark) / white_level, 0, 1)
    hue = mean_column_hue(blank_band)
    if wavelength_nm is None:
        wavelength_nm = calibrate_wavelengths(blank_band.shape[1]).wavelength_nm
    if wavelength_nm.shape != hue.shape:
        raise ValueError("The wavelength axis must match the cropped RAW columns.")
    blank_value = reduce_rows(blank_band.max(axis=2), axis=0)
    usable_columns = np.where(blank_value >= HUE_MIN_VALUE, np.arange(hue.size), np.nan)
    reference_columns = np.flatnonzero(np.isfinite(hue) & np.isfinite(wavelength_nm))
    spectra = {}
    for label, rgb in samples.items():
        band = np.clip((rgb[start:stop] - dark) / white_level, 0, 1)
        sample_hue = mean_column_hue(band)
        matched_columns = np.full(hue.shape, np.nan)
        matched_blank_value = np.full(hue.shape, np.nan)
        hue_distance = np.full(hue.shape, np.nan)
        matched_wavelength = np.full(hue.shape, np.nan)
        if reference_columns.size:
            for column in np.flatnonzero(np.isfinite(sample_hue)):
                distance = np.abs((hue[reference_columns] - sample_hue[column] + 180) % 360 - 180)
                nearest = distance.min()
                tied = reference_columns[np.isclose(distance, nearest, rtol=0, atol=1e-6)]
                match = tied[np.argmin(np.abs(tied - column))]
                matched_columns[column] = match
                matched_blank_value[column] = blank_value[match]
                matched_wavelength[column] = wavelength_nm[match]
                hue_distance[column] = distance[np.searchsorted(reference_columns, match)]
        value = reduce_rows(band.max(axis=2), axis=0)
        hue_wavelengths = np.where(matched_blank_value >= HUE_MIN_VALUE, matched_wavelength, np.nan)
        spectra[label] = RawHueSpectrum(
            matched_wavelength,
            apparent_absorbance(value, blank_value, usable_columns),
            apparent_absorbance(value, matched_blank_value, hue_wavelengths),
            matched_columns,
            hue_distance,
        )
    return hue, wavelength_nm, spectra


def raw_sensor_profiles(source, jpeg_size, rotation, crop, rows):
    """Average native DNG sensor counts by Bayer colour in the JPEG crop."""
    import rawpy

    with rawpy.imread(source) as raw:
        pixels = raw_geometry(raw, jpeg_size)
        colours = raw.raw_colors_visible
        # Reserve zero for the blank area introduced by rotation.
        filter_image = Image.fromarray(colours + 1)
        count_image = Image.fromarray(pixels)
        start, stop = rows
        counts = np.asarray(count_image.rotate(rotation).crop(crop))[start:stop]
        filters = np.asarray(filter_image.rotate(rotation).crop(crop))[start:stop]
        profiles = {}
        description = raw.color_desc.decode("ascii").rstrip("\x00")
        for colour in dict.fromkeys(description):
            indices = [index + 1 for index, code in enumerate(description) if code == colour]
            selected = np.isin(filters, indices)
            denominator = selected.sum(axis=0)
            profile = np.full(counts.shape[1], np.nan)
            np.divide(np.where(selected, counts, 0).sum(axis=0), denominator, out=profile, where=denominator > 0)
            profiles[colour] = profile
    return profiles


def load_wavelength_model(source=CALIBRATION_PATH):
    """Read a notebook export from disk or an uploaded JSON file."""
    if hasattr(source, "read"):
        model = json.load(source)
    else:
        with Path(source).open(encoding="utf-8") as file:
            model = json.load(file)
    try:
        geometry = (model["image_size"], model["crop"], model["rows"], model["rotation"])
        if (model["format"] != "linear-dye-v1"
                or geometry != (list(FRAME_SIZE), list(DEFAULT_CROP), list(DEFAULT_ROWS), DEFAULT_ROTATION)):
            raise ValueError("Expected a linear-dye-v1 calibration for the default camera alignment.")
        columns = np.asarray(model["columns"])
        nm = np.asarray(model["wavelength_nm"], dtype=float)
        anchors = np.asarray(model["rgb_columns"])
        colors = np.asarray(model["rgb_fractions"], dtype=float)
    except (KeyError, TypeError, OverflowError) as error:
        raise ValueError("Incomplete or invalid wavelength calibration file.") from error
    if (columns.shape != (2,) or columns.dtype.kind not in "iu"
            or not 0 <= columns[0] < columns[1] < DEFAULT_CROP[2] - DEFAULT_CROP[0]
            or nm.shape != (2,) or not np.isfinite(nm).all() or not nm[0] > nm[1] > 0):
        raise ValueError("Expected two increasing crop columns with decreasing positive wavelengths.")
    if (anchors.shape != (5,) or anchors.dtype.kind not in "iu"
            or not np.all(anchors[1:] > anchors[:-1])
            or anchors[0] < columns[0] or anchors[-1] > columns[1]
            or colors.shape != (5, 3) or not np.isfinite(colors).all() or np.any(colors < 0)
            or not np.allclose(colors.sum(axis=1), 1)):
        raise ValueError("Expected five ordered RGB points inside the fitted range with normalised colours.")
    return columns.astype(int), nm, anchors.astype(int), colors


def fitted_wavelength_calibration(image_size, rotation, crop, *, model=None):
    """Map full-frame detector positions without extrapolating beyond the dye fit."""
    endpoints, nm, anchors, colors = load_wavelength_model() if model is None else model
    left, _, right, _ = crop
    columns = np.arange(right - left)
    wavelength_nm = np.full(columns.shape, np.nan)
    if image_size == FRAME_SIZE and np.isclose(rotation, DEFAULT_ROTATION, rtol=0, atol=1e-8):
        wavelength_nm = np.interp(left + columns, DEFAULT_CROP[0] + endpoints, nm,
                                  left=np.nan, right=np.nan)
    return WavelengthCalibration(columns, wavelength_nm, np.array([]), False, (anchors, colors))


def calibrate_wavelengths(column_count, reference_points=(), *, extrapolate=False):
    """Fit pixel-to-wavelength anchors, or use the 400–700 nm placeholder."""
    if column_count < 2:
        raise ValueError("Wavelength calibration requires at least two image columns.")
    columns = np.arange(column_count)
    points = np.asarray(reference_points, dtype=float)
    is_placeholder = points.size == 0
    if is_placeholder:
        points = np.array([(0, 400), (column_count - 1, 700)])
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise ValueError("Enter at least two (cropped column, wavelength in nm) pairs.")

    reference_columns, reference_nm = points.T
    if (
        not np.isfinite(points).all()
        or len(np.unique(reference_columns)) != len(points)
        or reference_columns.min() < 0
        or reference_columns.max() >= column_count
        or reference_nm.min() <= 0
        or np.ptp(reference_nm) == 0
    ):
        raise ValueError("Use distinct columns within the crop and positive, varying wavelengths.")

    slope, intercept = np.polyfit(reference_columns, reference_nm, 1)
    in_range = extrapolate | ((columns >= reference_columns.min()) & (columns <= reference_columns.max()))
    wavelength_nm = np.full(column_count, np.nan)
    wavelength_nm[in_range] = slope * columns[in_range] + intercept
    residuals = reference_nm - (slope * reference_columns + intercept)
    return WavelengthCalibration(columns, wavelength_nm, residuals, is_placeholder)


def rgb_calibration_r_squared(calibration, matched):
    residuals = calibration.residuals_nm
    reference_nm = calibration.wavelength_nm[matched] + residuals
    return float(1 - np.sum(residuals**2) / np.sum((reference_nm - reference_nm.mean())**2))


def blank_rgb_profile(blank_rgb, dark_rgb, rows):
    """Smooth the dark-corrected blank over five columns before normalising."""
    start, stop = rows
    band = np.clip(subtract_dark(blank_rgb, dark_rgb)[start:stop], 0, None).mean(axis=0)
    padded = np.pad(band, ((2, 2), (0, 0)), mode="edge")
    rgb = np.lib.stride_tricks.sliding_window_view(padded, 5, axis=0).mean(axis=-1)
    totals = rgb.sum(axis=1, keepdims=True)
    fractions = np.divide(rgb, totals, out=np.full_like(rgb, np.nan), where=totals > 0)
    return rgb, fractions


def match_blank_rgb_calibration(blank_rgb, dark_rgb, rows, fitted, *,
                                max_rgb_distance=0.25, min_r_squared=0.995):
    """Match the five blank colours exported with the linear fit."""
    if fitted.rgb_reference is None:
        raise ValueError("The fitted calibration has no RGB reference.")
    anchors, colors = fitted.rgb_reference
    rgb, fractions = blank_rgb_profile(blank_rgb, dark_rgb, rows)
    matched = []
    for anchor, color in zip(anchors, colors):
        candidates = np.arange(max(0, anchor - 50), min(len(rgb), anchor + 51))
        distance = np.linalg.norm(fractions[candidates] - color, axis=1)
        distance = np.where(np.isfinite(distance) & (rgb[candidates].max(axis=1) >= 8), distance, np.inf)
        nearest = np.lexsort((np.abs(candidates - anchor), distance))[0]
        if not np.isfinite(distance[nearest]) or distance[nearest] > max_rgb_distance:
            raise ValueError(f"No reliable RGB match near cropped column {anchor}.")
        matched.append(int(candidates[nearest]))
    if np.any(np.diff(matched) <= 0):
        raise ValueError("The RGB matches are not in wavelength order.")
    reference_points = np.column_stack((matched, fitted.wavelength_nm[anchors]))
    calibration = calibrate_wavelengths(len(fitted.pixel_columns), reference_points, extrapolate=True)
    r_squared = rgb_calibration_r_squared(calibration, matched)
    if not np.isfinite(r_squared) or r_squared < min_r_squared:
        raise ValueError(f"RGB wavelength fit R² {r_squared:.4f} is below {min_r_squared:.4f}.")
    return calibration, matched


def apparent_absorbance(sample_signal, blank_signal, wavelength_nm):
    """Calculate −log10(sample / blank) where both signals and wavelength are usable."""
    if not sample_signal.shape == blank_signal.shape == wavelength_nm.shape:
        raise ValueError("Sample, blank, and wavelength arrays must have matching shapes.")
    valid = (
        np.isfinite(wavelength_nm)
        & np.isfinite(blank_signal)
        & np.isfinite(sample_signal)
        & (blank_signal > 0)
        & (sample_signal > 0)
    )
    absorbance = np.full(wavelength_nm.shape, np.nan)
    absorbance[valid] = -np.log10(sample_signal[valid] / blank_signal[valid])
    return absorbance


def analyze_images(
    blank_path,
    dark_path,
    sample_paths,
    *,
    rotation=DEFAULT_ROTATION,
    crop=DEFAULT_CROP,
    rows=DEFAULT_ROWS,
    reference_points=(),
    calibration=None,
    use_pixel_columns=False,
):
    """Return the calibration and apparent absorbance arrays keyed by sample name."""
    blank = load_rgb(blank_path)
    dark = load_rgb(dark_path)
    if dark.size != blank.size:
        raise ValueError("The dark frame and blank must have matching image dimensions.")
    dark_rgb = rotate_and_crop(dark, rotation, crop)
    blank_rgb = rotate_and_crop(blank, rotation, crop)
    blank_signal = band_signal(subtract_dark(blank_rgb, dark_rgb), rows)
    if calibration is None:
        calibration = calibrate_wavelengths(blank_signal.size, reference_points)
    axis = calibration.pixel_columns if use_pixel_columns else calibration.wavelength_nm

    spectra = {}
    for name, path in sample_paths.items():
        sample = load_rgb(path)
        if sample.size != blank.size:
            raise ValueError(f"The image for {name} must match the blank dimensions.")
        sample_rgb = rotate_and_crop(sample, rotation, crop)
        sample_signal = band_signal(subtract_dark(sample_rgb, dark_rgb), rows)
        spectra[name] = apparent_absorbance(sample_signal, blank_signal, axis)
    return calibration, spectra
