"""Local Streamlit interface for the image spectrophotometer."""

import atexit
from base64 import b64encode
import csv
import json
from io import BytesIO, StringIO
from pathlib import Path
import re
import subprocess
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZIP_STORED, ZipFile

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw

import dye_calibration as dye
from juice_prediction import load_juice_model, predict_juice
from pi_password_ssh import connect_password, open_camera_request
from spectrophotometer_analysis import (
    DEFAULT_CROP,
    DEFAULT_ROTATION,
    DEFAULT_ROWS,
    WavelengthCalibration,
    load_wavelength_model,
    analyze_images,
    band_signal,
    calibrate_wavelengths,
    fitted_wavelength_calibration,
    load_rgb,
    match_blank_rgb_calibration,
    rgb_calibration_r_squared,
    raw_rgb_crop,
    raw_column_spectra,
    rotate_and_crop,
    subtract_dark,
)


CHART_CONFIG = {"modeBarButtonsToRemove": ["toImage"], "displaylogo": False}
MAX_CAPTURE_BYTES = 32 * 1024 * 1024
MAX_PAIRED_CAPTURE_BYTES = 64 * 1024 * 1024
CROP_JS = """
export default function ({parentElement, data, setTriggerValue}) {
    const surface = parentElement.querySelector(".crop-surface");
    const image = surface.querySelector("img");
    const box = surface.querySelector(".crop-box");
    const {width, height} = data;
    image.src = data.image;
    image.width = width;
    image.height = height;

    function draw([left, top, right, bottom]) {
        box.style.left = (100 * left / width) + "%";
        box.style.top = (100 * top / height) + "%";
        box.style.width = (100 * (right - left) / width) + "%";
        box.style.height = (100 * (bottom - top) / height) + "%";
    }

    function position(event) {
        const rect = surface.getBoundingClientRect();
        return [
            Math.max(0, Math.min(width, Math.round((event.clientX - rect.left) * width / rect.width))),
            Math.max(0, Math.min(height, Math.round((event.clientY - rect.top) * height / rect.height))),
        ];
    }

    let start = null;
    function bounds(event) {
        const [x, y] = position(event);
        return [Math.min(start[0], x), Math.min(start[1], y),
                Math.max(start[0], x), Math.max(start[1], y)];
    }

    draw(data.crop);
    surface.onpointerdown = (event) => {
        if (!event.isPrimary || event.button !== 0) return;
        start = position(event);
        surface.setPointerCapture(event.pointerId);
        draw(bounds(event));
    };
    surface.onpointermove = (event) => {
        if (start && event.isPrimary) draw(bounds(event));
    };
    surface.onpointerup = (event) => {
        if (!start || !event.isPrimary) return;
        const crop = bounds(event);
        start = null;
        if (crop[2] - crop[0] < 2 || crop[3] === crop[1]) {
            draw(data.crop);
            return;
        }
        draw(crop);
        setTriggerValue("drawn_crop", crop);
    };
    surface.onpointercancel = () => {
        start = null;
        draw(data.crop);
    };
}
"""


def draw_crop(image, crop):
    """Show a drag-to-crop preview in the rotated image's pixel coordinates."""
    editor = st.components.v2.component(
        "spectrophotometer_crop",
        html='<div class="crop-surface"><img alt="Rotated water blank" draggable="false">'
             '<div class="crop-box" aria-hidden="true"></div></div>',
        css="""
        .crop-surface { position: relative; width: 100%; cursor: crosshair; touch-action: none; }
        .crop-surface img { display: block; width: 100%; height: auto; user-select: none; }
        .crop-box { position: absolute; box-sizing: border-box; border: 2px solid #00e5ff;
                    background: #00e5ff22; pointer-events: none; }
        """,
        js=CROP_JS,
    )
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    result = editor(
        key="crop-editor",
        data={
            "image": "data:image/jpeg;base64," + b64encode(buffer.getvalue()).decode("ascii"),
            "width": image.width,
            "height": image.height,
            "crop": crop,
        },
        on_drawn_crop_change=lambda: None,
    )
    return result.drawn_crop


def open_pi_request(request, timeout):
    tunnel = st.session_state.get("pi_ssh_tunnel")
    if tunnel is not None and "client" in tunnel:
        return open_camera_request(tunnel["client"], request.full_url, request.get_method(), timeout)
    return urlopen(request, timeout=timeout)


def request_pi_capture(port, exposure_us, gain, dark=False, preview=False, paired=False):
    route = "/preview" if preview else "/capture/dark" if dark else "/capture"
    if paired:
        route += "/pair"
    query = urlencode({"exposure_us": exposure_us, "gain": gain})
    request = Request(f"http://127.0.0.1:{port}{route}?{query}", method="POST")
    content_type = "application/zip" if paired else "image/jpeg"
    limit = MAX_PAIRED_CAPTURE_BYTES if paired else MAX_CAPTURE_BYTES
    with open_pi_request(request, timeout=60 if paired else 20) as response:
        if response.headers.get_content_type() != content_type:
            raise ValueError("The Pi returned an unexpected capture format.")
        try:
            expected = int(response.headers["Content-Length"])
        except (TypeError, ValueError) as error:
            raise ValueError("The Pi response has no valid image length.") from error
        if expected <= 0:
            raise ValueError("The Pi returned an empty image.")
        if expected > limit:
            raise ValueError(f"The capture exceeded the {limit // (1024 * 1024)} MB size limit.")
        image = response.read(expected)
        if len(image) != expected:
            raise ValueError(f"The Pi image transfer ended early ({len(image):,} of {expected:,} bytes).")
        try:
            actual = (int(response.headers["X-Exposure-Time-Us"]), float(response.headers["X-Analogue-Gain"]))
        except (TypeError, ValueError) as error:
            raise ValueError("The Pi did not report the exposure and gain for this frame.") from error
    dng = None
    if paired:
        try:
            with ZipFile(BytesIO(image)) as archive:
                members = archive.infolist()
                if (
                    sorted(file.filename for file in members) != ["capture.dng", "capture.jpg"]
                    or any(file.compress_type != ZIP_STORED or file.file_size == 0 for file in members)
                    or sum(file.file_size for file in members) > limit
                ):
                    raise ValueError("The Pi returned an invalid JPEG and DNG package.")
                image = archive.read("capture.jpg")
                dng = archive.read("capture.dng")
        except (BadZipFile, RuntimeError) as error:
            raise ValueError("The Pi returned an unreadable JPEG and DNG package.") from error
    try:
        load_rgb(BytesIO(image))
    except OSError as error:
        raise ValueError(f"The Pi sent {len(image):,} bytes, but the JPEG could not be decoded.") from error
    return image, actual, dng


def stop_pi_preview(port):
    request = Request(f"http://127.0.0.1:{port}/preview/stop", method="POST")
    try:
        with open_pi_request(request, timeout=2):
            pass
    except OSError:
        # The Pi expires preview when requests stop arriving.
        pass


def camera_is_ready(port):
    try:
        request = Request(f"http://127.0.0.1:{port}/health")
        with open_pi_request(request, timeout=1) as response:
            return response.status == 204
    except OSError:
        return False


def close_tunnel(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    process.stderr.close()


def validate_ssh_address(host, username):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", host):
        raise ValueError("Enter the Pi hostname or IPv4 address.")
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", username):
        raise ValueError("Enter the Pi SSH username.")


def start_tunnel(host, username, port):
    validate_ssh_address(host, username)
    command = [
        "ssh", "-N", "-T",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=yes",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "ConnectTimeout=5",
        "-o", "ServerAliveInterval=5",
        "-o", "ServerAliveCountMax=2",
        "-o", "LogLevel=ERROR",
        "-L", f"127.0.0.1:{port}:127.0.0.1:8080",
        "-l", username, host,
    ]
    process = subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    atexit.register(close_tunnel, process)
    return process


def disconnect_tunnel(tunnel):
    active_port = st.session_state.pop("pi_preview_active", None)
    if active_port is not None:
        stop_pi_preview(active_port)
    st.session_state.pi_preview_enabled = False
    if "client" in tunnel:
        client = tunnel["client"]
        atexit.unregister(client.close)
        client.close()
    else:
        close_tunnel(tunnel["process"])
    st.session_state.pop("pi_ssh_tunnel", None)


def connect_with_password():
    state = st.session_state
    password = state.get("pi_ssh_password", "")
    state.pi_ssh_password = ""
    host, username = state.pi_ssh_host.strip(), state.pi_ssh_user.strip()
    try:
        validate_ssh_address(host, username)
        if not password:
            raise ValueError("Enter your Pi SSH password.")
        client = connect_password(host, username, password)
        atexit.register(client.close)
        state.pi_ssh_tunnel = {"client": client, "port": state.pi_ssh_port, "host": host, "username": username}
    except (OSError, ValueError) as error:
        state.pi_ssh_error = f"Could not connect: {error}"


def camera_connection():
    tunnel = st.session_state.get("pi_ssh_tunnel")
    connected = tunnel is not None
    with st.sidebar.expander(
        "Camera connection", expanded=not connected,
        key="camera-connected" if connected else "camera-disconnected",
    ):
        host = st.text_input("Pi hostname or IP address", value="mc-delicious-pi.local",
                             key="pi_ssh_host", disabled=tunnel is not None).strip()
        username = st.text_input("SSH username", key="pi_ssh_user", value="mc-delicious-pi", disabled=tunnel is not None).strip()
        port = st.number_input("Local SSH tunnel port", 1, 65535, 18080,
                               key="pi_ssh_port", disabled=tunnel is not None)
        if error := st.session_state.pop("pi_ssh_error", None):
            st.error(error)
        password_mode = st.radio("SSH authentication", ["SSH key", "Password"], horizontal=True,
                                 key="pi_ssh_auth", disabled=tunnel is not None) == "Password"
        if tunnel is None and password_mode:
            st.text_input("SSH password", key="pi_ssh_password", type="password")
            st.button("Connect", disabled=not (host and username), on_click=connect_with_password)
        if tunnel is None and not password_mode and st.button("Connect", disabled=not username):
            if camera_is_ready(port):
                st.info("A camera is already reachable on this port. You can use the existing tunnel.")
            else:
                try:
                    process = start_tunnel(host, username, port)
                    tunnel = {"process": process, "port": port, "host": host, "username": username}
                    st.session_state.pi_ssh_tunnel = tunnel
                    with st.spinner("Connecting to the Pi…"):
                        deadline = time.monotonic() + 3
                        while process.poll() is None and time.monotonic() < deadline:
                            if camera_is_ready(port):
                                break
                            time.sleep(0.15)
                    st.rerun()
                except (OSError, ValueError) as error:
                    st.error(f"Could not start SSH: {error}")

        if tunnel is not None:
            process = tunnel.get("process")
            client = tunnel.get("client")
            transport = client.get_transport() if client is not None else None
            port = tunnel["port"]
            if process is not None and process.poll() is not None:
                error = process.stderr.read().decode(errors="replace").strip()
                disconnect_tunnel(tunnel)
                st.error(error or "SSH disconnected.")
                return port, ("manual", port)
            if client is not None and (transport is None or not transport.is_active()):
                disconnect_tunnel(tunnel)
                st.error("SSH disconnected. Reconnect to the Pi.")
                return port, ("manual", port)
            if st.button("Disconnect"):
                disconnect_tunnel(tunnel)
                st.rerun()
            if camera_is_ready(port):
                st.sidebar.success(f"Camera ready · {tunnel['host']}")
            else:
                st.sidebar.warning("The camera server is unreachable through SSH.")
                st.button("Check camera", key="check_managed_camera")
            return port, (tunnel["username"], tunnel["host"], port)

        st.caption("You can also use a tunnel opened in PowerShell.")
        return port, ("manual", port)


def show_pi_preview(port, exposure_us, gain):
    enabled = st.toggle("Live development preview", key="pi_preview_enabled")
    if not enabled:
        active_port = st.session_state.pop("pi_preview_active", None)
        if active_port is not None:
            stop_pi_preview(active_port)
        return

    previous_port = st.session_state.get("pi_preview_active")
    if previous_port is not None and previous_port != port:
        stop_pi_preview(previous_port)
    st.session_state.pi_preview_active = port
    st.caption("The LED stays on during preview. Taking a measurement stops the preview.")

    @st.fragment(run_every=1.0)
    def refresh():
        try:
            image, _, _ = request_pi_capture(port, exposure_us, gain, preview=True)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            st.warning(f"Preview unavailable: {error}")
        else:
            # Deliver the frame with the fragment update so it has no separate media URL.
            encoded = b64encode(image).decode("ascii")
            st.html(
                f'<img src="data:image/jpeg;base64,{encoded}" alt="Live Pi camera preview" '
                'style="display:block;width:640px;max-width:100%;height:auto;border-radius:8px;">'
            )

    refresh()


def choose_pi_images(settings_tab):
    port, camera_key = camera_connection()
    with settings_tab:
        exposure, analogue_gain = st.columns(2)
        exposure_ms = exposure.number_input("Exposure (ms)", min_value=0.001, value=25.0, step=0.1, format="%.3f")
        gain = analogue_gain.number_input("Analogue gain (×)", min_value=0.01, value=2.0, step=0.1, format="%.2f")
    exposure_us = round(exposure_ms * 1000)
    capture_sets = st.session_state.setdefault("pi_captures", {})
    captures = capture_sets.setdefault(camera_key, capture_sets.get(port, {}) if camera_key[0] == "manual" else {})
    for name, default in (("blank", None), ("dark", None), ("samples", {}), ("latest", None)):
        captures.setdefault(name, default)
    samples = captures["samples"]
    settings = captures.setdefault("settings", {})
    sample_settings = settings.setdefault("samples", {})
    raw = captures.setdefault("raw", {"samples": {}})
    st.sidebar.header("Capture images")
    paired = st.sidebar.checkbox("Capture RAW (DNG) alongside JPEG")

    dark_clicked = st.sidebar.button("Capture dark", width="stretch")
    blank_clicked = st.sidebar.button("Capture water blank", width="stretch")
    sample_name = st.sidebar.text_input("Sample name").strip()
    sample_clicked = st.sidebar.button("Capture sample", type="primary", width="stretch", disabled=not sample_name)
    if dark_clicked or blank_clicked or sample_clicked:
        st.session_state.pi_preview_enabled = False
        active_port = st.session_state.pop("pi_preview_active", None)
        if active_port is not None:
            stop_pi_preview(active_port)
    try:
        if dark_clicked:
            captures["dark"], settings["dark"], raw["dark"] = request_pi_capture(
                port, exposure_us, gain, dark=True, paired=paired
            )
            captures["latest"] = ("Dark frame", captures["dark"], settings["dark"])
        if blank_clicked:
            captures["blank"], settings["blank"], raw["blank"] = request_pi_capture(
                port, exposure_us, gain, paired=paired
            )
            captures["latest"] = ("Water blank", captures["blank"], settings["blank"])
        if sample_clicked:
            samples[sample_name], sample_settings[sample_name], raw["samples"][sample_name] = request_pi_capture(
                port, exposure_us, gain, paired=paired
            )
            captures["latest"] = (sample_name, samples[sample_name], sample_settings[sample_name])
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        st.sidebar.error(f"Capture failed: {error}")

    inputs = None
    if captures["blank"] is not None and captures["dark"] is not None and samples:
        blank_settings = settings.get("blank")
        if (
            blank_settings is None
            or settings.get("dark") != blank_settings
            or any(sample_settings.get(name) != blank_settings for name in samples)
        ):
            return None, captures, (port, exposure_us, gain)
        inputs = (
            BytesIO(captures["blank"]),
            BytesIO(captures["dark"]),
            {label: BytesIO(image) for label, image in samples.items()},
        )
    return inputs, captures, (port, exposure_us, gain)


def display_capture_gallery(captures):
    if captures is None:
        st.info("Switch to Pi camera to view your captures.")
        return
    samples = captures["samples"]
    frames = [
        ("Dark frame", captures["dark"]),
        ("Water blank", captures["blank"]),
        *samples.items(),
    ]
    frames = [(label, image) for label, image in frames if image is not None]
    if not frames:
        st.info("Use the camera controls to take your first capture.")
        return
    for start in range(0, len(frames), 3):
        for column, (label, image) in zip(st.columns(3), frames[start:start + 3]):
            column.image(image, caption=label, width="stretch")
    if samples:
        remove = st.selectbox("Remove sample", list(samples), index=None, placeholder="Choose a sample")
        if st.button("Remove", disabled=remove is None):
            del samples[remove]
            captures["settings"]["samples"].pop(remove, None)
            captures["raw"]["samples"].pop(remove, None)
            st.rerun()


def choose_uploaded_images():
    image_types = ["jpg", "jpeg", "png"]
    blank = st.sidebar.file_uploader("Water blank", type=image_types)
    dark = st.sidebar.file_uploader("Dark frame", type=image_types)
    uploads = st.sidebar.file_uploader("Juice images", type=image_types, accept_multiple_files=True)
    samples = {}
    for index, upload in enumerate(uploads or (), start=1):
        label = st.sidebar.text_input(
            f"Sample {index} name", value=Path(upload.name).stem, key=f"label-{upload.file_id}"
        ).strip()
        if not label or label in samples:
            st.error("Give each sample a distinct name.")
            st.stop()
        samples[label] = BytesIO(upload.getvalue())
    return (
        BytesIO(blank.getvalue()) if blank is not None else None,
        BytesIO(dark.getvalue()) if dark is not None else None,
        samples,
    )


def extraction_controls(blank):
    width, height = blank.size
    if width < 2:
        raise ValueError("The water blank needs at least two columns.")
    default_crop = DEFAULT_CROP if DEFAULT_CROP[2] <= width and DEFAULT_CROP[3] <= height else (0, 0, width, height)
    saved_crop = st.session_state.get("alignment_crop", default_crop)
    left, top, right, bottom = saved_crop
    crop = saved_crop if 0 <= left < right <= width and 0 <= top < bottom <= height else default_crop

    rotation = st.number_input(
        "Rotation (°)", min_value=-180.0, max_value=180.0,
        value=float(DEFAULT_ROTATION), step=0.1, format="%.2f",
    )
    if st.button("Reset crop"):
        crop = default_crop
        st.session_state.alignment_crop = crop
    st.caption("Drag across the rotated water blank to draw the crop box.")
    drawn_crop = draw_crop(blank.rotate(rotation), crop)
    if drawn_crop is not None and tuple(drawn_crop) != crop:
        st.session_state.alignment_crop = tuple(drawn_crop)
        st.rerun()

    st.caption(f"Crop bounds (left, top, right, bottom): {crop}")
    crop_height = crop[3] - crop[1]
    start, stop = DEFAULT_ROWS if crop_height >= DEFAULT_ROWS[1] else (0, crop_height)
    first, last = st.slider(
        "Band row boundaries", 0, crop_height, (start, stop),
        help="Rows are relative to the crop. The upper boundary is excluded.",
        key=f"band-{crop_height}",
    )
    if first == last:
        raise ValueError("Select a band at least one row high.")
    return rotation, (left, top, right, bottom), (first, last)


def alignment_preview(image, rotation, crop, rows):
    cropped = image.rotate(rotation).crop(crop)
    first, stop = rows
    draw = ImageDraw.Draw(cropped)
    draw.rectangle((0, first, cropped.width - 1, stop - 1), outline="#ffb400", width=2)
    return cropped


def calibration_controls(blank_signal, fitted, *, rgb_matching=False):
    st.subheader("Wavelength calibration")
    options = ["Pixel columns", "Measured wavelengths"]
    if np.isfinite(fitted.wavelength_nm).any():
        options.insert(0, "Fitted linear calibration")
    else:
        st.info("Check the calibration file in Settings and use an unrotated 3280 × 2464 frame covering the fitted columns.")
    if rgb_matching:
        options.insert(0, "Match blank RGB reference points")
    mode = st.radio(
        "Horizontal axis", options,
        horizontal=True,
    )
    if mode != "Measured wavelengths":
        if mode == "Fitted linear calibration":
            st.caption("Columns outside the fitted dye range have no assigned wavelength.")
        return mode, fitted

    profile = go.Figure(go.Scatter(
        x=np.arange(blank_signal.size), y=blank_signal, mode="lines+markers", marker={"size": 4},
    ))
    profile.update_layout(xaxis_title="Cropped pixel column", yaxis_title="Dark-corrected blank signal")
    event = st.plotly_chart(
        profile, key="blank-profile", on_select="rerun", selection_mode="points", config=CHART_CONFIG,
    )
    if event.selection.points:
        st.caption(f"Selected cropped column: {event.selection.points[-1]['x']}")
    anchors = st.text_area(
        "Reference points",
        placeholder="50, 450\n250, 650",
        help="Enter one cropped column and reference wavelength in nm per line, separated by a comma.",
    )
    try:
        points = [tuple(map(float, line.split(","))) for line in anchors.splitlines() if line.strip()]
    except ValueError as error:
        raise ValueError("Enter numeric reference points as column, wavelength.") from error
    if len(points) < 2:
        st.info("Enter at least two measured reference points to display a calibrated spectrum.")
        return mode, None
    return mode, calibrate_wavelengths(blank_signal.size, points)


def display_spectra(calibration, spectra, mode, raw_names):
    if mode == "Pixel columns":
        x, axis_title = calibration.pixel_columns, "Cropped pixel column"
    else:
        x, axis_title = calibration.wavelength_nm, "Wavelength (nm)"
        if calibration.residuals_nm.size > 2:
            rms = np.sqrt(np.mean(calibration.residuals_nm ** 2))
            st.caption(f"Calibration RMS residual: {rms:.2f} nm")

    figure = go.Figure()
    for label, absorbance in spectra.items():
        source = "RAW" if label in raw_names else "JPEG / PNG"
        figure.add_scatter(x=x, y=absorbance, name=f"{label} · {source}", mode="lines", connectgaps=False)
        if not (np.isfinite(x) & np.isfinite(absorbance)).any():
            st.warning(f"{label} has no usable values in the selected band and calibration range.")
    figure.add_hline(y=0, line_color="gray", line_width=1)
    figure.update_layout(xaxis_title=axis_title, yaxis_title="Apparent absorbance")
    st.subheader("Absorbance spectra")
    if mode == "Match blank RGB reference points":
        wavelength_view = st.slider("Wavelength display range (nm)", 380, 780, (380, 780))
        figure.update_xaxes(range=list(wavelength_view))
        st.caption("The display covers the selected wavelength range. Curves appear where the detector recorded usable absorbance.")
    st.plotly_chart(figure, key="absorbance-spectra", config=CHART_CONFIG)
    if raw_names:
        st.caption("RAW traces use dark-corrected linear value at matching pixel columns.")
    if spectra.keys() - raw_names:
        st.caption("JPEG / PNG traces use 8-bit RGB values, which may be nonlinear.")


def analysis_csv(calibration, spectra, raw_spectra, references):
    columns = {"cropped_column": calibration.pixel_columns}
    columns["wavelength_nm"] = calibration.wavelength_nm
    columns.update(references)
    for name, values in spectra.items():
        source = "raw" if name in raw_spectra else "rgb"
        columns[f"absorbance_same_column_{source}: {name}"] = values
    output = StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(columns)
    writer.writerows(
        [value if np.isfinite(value) else "" for value in row] for row in zip(*columns.values())
    )
    return output.getvalue().encode("utf-8-sig")


def export_zip(csv_data, images):
    with BytesIO() as output:
        with ZipFile(output, "w") as archive:
            archive.writestr("spectra.csv", csv_data)
            for index, (label, source) in enumerate(images, start=1):
                name = re.sub(r"[^A-Za-z0-9_-]+", "_", label).strip("_")[:70] or "image"
                data = source.getvalue()
                with Image.open(BytesIO(data)) as image:
                    if image.format != "JPEG":
                        with BytesIO() as converted:
                            image.convert("RGB").save(converted, format="JPEG", quality=95)
                            data = converted.getvalue()
                archive.writestr(f"images/{index:02d}_{name}.jpg", data)
        return output.getvalue()


def uploaded_dng(label, key):
    upload = st.file_uploader(label, type=["dng"], key=key)
    return upload.getvalue() if upload is not None else None


def analyse_dngs(alignment, sample_names, captures):
    blank, rotation, crop, rows = alignment
    if captures is None:
        with st.sidebar.expander("Optional DNGs for juice predictions"):
            st.caption("Use matching framing, exposure and gain for all images.")
            blank_file = uploaded_dng("Water blank DNG", "dng-blank")
            dark_file = uploaded_dng("Dark frame DNG", "dng-dark")
            sample_files = {}
            for name in sample_names or ("Juice sample",):
                file = uploaded_dng(f"{name} DNG", f"sample-dng-{name}")
                if file is not None:
                    sample_files[name] = file
    else:
        raw = captures["raw"]
        blank_file, dark_file = raw.get("blank"), raw.get("dark")
        sample_files = {name: file for name, file in raw["samples"].items() if file is not None}
    if blank_file is None or dark_file is None or not sample_files:
        return
    if captures is not None:
        settings = captures["settings"]
        known_settings = [settings["blank"], settings["dark"], *(settings["samples"][n] for n in sample_files)]
        if len(set(known_settings)) > 1:
            st.warning("Recapture the RAW frames with matching exposure and gain.")
            return
    try:
        from rawpy import LibRawError
    except ImportError:
        st.error("Install rawpy in the laptop environment to read DNG files.")
        return
    try:
        blank_rgb, white_level = raw_rgb_crop(BytesIO(blank_file), blank.size, rotation, crop)
        dark_rgb, dark_white = raw_rgb_crop(BytesIO(dark_file), blank.size, rotation, crop)
        raw_samples = {}
        if dark_white != white_level:
            raise ValueError("The dark and blank DNGs must use the same sensor white level.")
        for name, file in sample_files.items():
            rgb, sample_white = raw_rgb_crop(BytesIO(file), blank.size, rotation, crop)
            if sample_white != white_level:
                raise ValueError(f"{name} and the blank must use the same sensor white level.")
            raw_samples[name] = rgb
        spectra = raw_column_spectra(blank_rgb, dark_rgb, raw_samples, rows, white_level)
    except (LibRawError, OSError, ValueError, RuntimeError) as error:
        st.error(f"Could not analyse the DNG images: {error}")
        return

    start, stop = rows
    raw_references = {
        "dark_raw_value_counts": dark_rgb[start:stop].max(axis=2).mean(axis=0),
        "blank_raw_value_counts": blank_rgb[start:stop].max(axis=2).mean(axis=0),
        "blank_corrected_raw_value_counts": np.clip(
            blank_rgb[start:stop] - dark_rgb[start:stop], 0, white_level
        ).max(axis=2).mean(axis=0),
    }
    return raw_references["blank_corrected_raw_value_counts"], spectra, raw_references


def capture_calibration_step(run, camera):
    port, exposure_us, gain = camera
    st.session_state.pi_preview_enabled = False
    active = st.session_state.pop("pi_preview_active", None)
    if active is not None:
        stop_pi_preview(active)
    index = len(run["frames"])
    repeats = 1 if index < 2 else 3
    frames = []
    with st.spinner("Capturing paired JPEG and RAW images…"):
        for _ in range(repeats):
            jpeg, settings, dng = request_pi_capture(
                port, exposure_us, gain, dark=index == 0, paired=True,
            )
            frame = dye.decode_frame(jpeg, dng)
            if index and (settings != run["settings"] or frame[2] != run["frames"][0][2]):
                raise ValueError("Exposure, gain or RAW white level changed. Restore the original camera settings.")
            if index == 0:
                run["settings"] = settings
            if index < 2:
                frames.append(frame)
            else:
                trace = dye.sample_trace(run["frames"][1], run["frames"][0], frame)
                if np.isfinite(trace).sum() < 5:
                    raise ValueError("Insufficient RAW signal. Check the blank and sample.")
                frames.append(trace)
    # Commit a sample only after all three requests succeed.
    run["frames"].append(frames[0] if index < 2 else frames)


def show_calibration_fit(run):
    data, axis, columns, adjusted, errors, scale = run["preview"]
    x0, x1 = columns[[0, -1]]
    red, blue = axis[x0], axis[x1]
    slope = (blue - red) / (x1 - x0)
    st.markdown("**4 · Review and confirm**")
    st.write(f"Columns {x0}–{x1} cover {red:.2f}–{blue:.2f} nm. "
             f"λ = {red - slope*x0:.3f} {slope:+.6f} × cropped column (nm).")
    if red in (610, 730) or blue in (400, 525):
        st.warning("An endpoint reached its search bound. Check the reference spectra before saving.")
    if blue > 500 or red < 640:
        st.warning("This fit does not span the full 500–640 nm juice model range.")
    names = run["names"]
    if np.any(scale == 0):
        st.warning("No positive spectral match for " + ", ".join(n for n, s in zip(names, scale) if s == 0))
    left, right = st.columns(2)
    with left:
        graph = go.Figure(go.Scatter(x=np.arange(x0, x1 + 1), y=axis[x0:x1 + 1], name="Linear fit"))
        anchors = json.loads(data)["rgb_columns"]
        graph.add_scatter(x=anchors, y=axis[anchors], mode="markers", name="Blank RGB points")
        graph.update_layout(xaxis_title="Cropped detector column (px)", yaxis_title="Wavelength (nm)",
                            legend_orientation="h", height=340, margin=dict(t=15))
        st.plotly_chart(graph, config=CHART_CONFIG)
    with right:
        name = st.selectbox("Check sample alignment", names)
        i = names.index(name)
        nm, values = run["scans"][name]
        visible = (nm >= blue) & (nm <= red)
        graph = go.Figure(go.Scatter(x=axis[columns], y=adjusted[i], name="Adjusted median"))
        graph.add_scatter(x=nm[visible], y=values[visible], name="Reference", line_dash="dash")
        graph.update_layout(xaxis_title="Wavelength (nm)", yaxis_title="Absorbance",
                            legend_orientation="h", height=270, margin=dict(t=10))
        st.plotly_chart(graph, config=CHART_CONFIG)
    st.caption("Weighted RMSE in absorbance units · " + " · ".join(
        f"{name} {err:.4f}" for name, err in zip(names, errors)))
    st.info("Saving replaces wavelength_calibration.json for all future sessions and clears any temporary JSON selection here.")
    if st.button("Confirm and save calibration", type="primary"):
        try:
            dye.install_calibration(data)
        except (OSError, ValueError) as error:
            st.error(f"Could not save calibration. {error}")
        else:
            st.session_state.pop("calibration_run")
            st.session_state["calibration_version"] = st.session_state.get("calibration_version", 0) + 1
            st.session_state["calibration_saved"] = True
            st.rerun()


def calibration_wizard(camera):
    state = st.session_state
    if state.pop("calibration_saved", False):
        st.success("Calibration saved and active.")
    if camera is None:
        st.caption("Select Pi camera to capture a new calibration.")
        return
    if "calibration_run" not in state:
        if not st.button("Calibrate with reference samples"):
            return
        state.calibration_run = {}
    run = state.calibration_run
    if st.button("Cancel calibration"):
        state.pop("calibration_run")
        st.rerun()
    if "names" not in run:
        st.markdown("**1 · Choose calibration samples**")
        st.caption("Enter the names used in the reference CSV. Dark and water frames are added separately. "
                   "Use the default crop and extraction band. Each sample is measured three times.")
        count = st.number_input("Number of samples", min_value=1, value=3, step=1)
        defaults = ("red", "green", "blue")
        with st.form("calibration_names"):
            names = [st.text_input(f"Sample {i+1}", defaults[i] if i < 3 else "",
                                   key=f"cal_name_{i}").strip() for i in range(count)]
            if st.form_submit_button("Start calibration captures"):
                if not all(names) or len({n.casefold() for n in names}) != count:
                    st.error("Give each sample a unique, nonempty name.")
                else:
                    run.update(names=names, frames=[], camera=camera, tunnel=state.get("pi_ssh_tunnel"))
                    st.rerun()
        return

    steps = ["Dark frame", "Water blank", *run["names"]]
    index = len(run["frames"])
    st.markdown("**2 · Capture the calibration images**")
    st.progress(index / len(steps), text=f"{index} of {len(steps)} complete")
    if index:
        st.caption("Captured in order · " + " · ".join(steps[:index]))
        if st.button(f"Retake {steps[index - 1]}"):
            run["frames"].pop()
            run.pop("preview", None)
            run.pop("scans", None)
            st.rerun()
    if index < len(steps):
        if camera != run["camera"] or state.get("pi_ssh_tunnel") is not run["tunnel"]:
            st.warning("Camera or settings changed. Restore the original exposure and gain or restart calibration.")
            return
        if index == 0:
            st.write("Prepare the dark frame. The Pi will switch off the LED for this capture.")
        elif index == 1:
            st.write("Insert the water blank.")
        else:
            st.write(f"Insert {steps[index]} and keep it in place for all three captures.")
        if st.button(f"Capture {steps[index]}", type="primary", key=f"cal_capture_{index}"):
            try:
                capture_calibration_step(run, camera)
            except (ImportError, OSError, RuntimeError, ValueError, Image.DecompressionBombError) as error:
                st.error(f"Capture failed. {error}")
            else:
                st.rerun()
        return

    st.markdown("**3 · Upload reference absorbance**")
    st.caption("Use the bench instrument CSV or columns sample, wavelength_nm, absorbance. "
               "A wavelength_nm column followed by one column per sample also works. Aim for 400–730 nm.")
    upload = st.file_uploader("Reference spectrophotometer CSV", type=["csv"], key="cal_reference")
    reference = upload.getvalue() if upload is not None else None
    if reference != run.get("reference"):
        run["reference"] = reference
        run.pop("preview", None)
        run.pop("scans", None)
    if reference is None:
        return
    if st.button("Fit calibration curve"):
        try:
            with st.spinner("Fitting wavelength endpoints…"):
                scans = dye.read_scans(reference, run["names"])
                dark, blank, *samples = run["frames"]
                traces = dict(zip(run["names"], samples))
                run["preview"] = dye.preview_calibration(traces, scans, blank[0], dark[0])
                run["scans"] = scans
        except (ValueError, csv.Error) as error:
            st.error(f"Calibration failed. {error}")
    if "preview" in run:
        show_calibration_fit(run)


def main():
    st.set_page_config(page_title="Spectrophotometer", layout="wide")
    st.title("Spectrophotometer")
    source = st.segmented_control(
        "Image source", ["Pi camera", "Upload images"],
        default="Pi camera", selection_mode="single",
    )
    spectra_tab, alignment_tab, captures_tab = st.tabs(
        ["Absorbance spectra", "Settings", "Captured images"]
    )
    inputs, captures = (None, None)
    blank_source, dark_source, alignment_samples = None, None, {}
    if source == "Pi camera":
        inputs, captures, preview_settings = choose_pi_images(alignment_tab)
        if captures["blank"] is not None:
            blank_source = BytesIO(captures["blank"])
            alignment_samples = {label: BytesIO(image) for label, image in captures["samples"].items()}
        if captures["dark"] is not None:
            dark_source = BytesIO(captures["dark"])
    else:
        active_port = st.session_state.pop("pi_preview_active", None)
        if active_port is not None:
            stop_pi_preview(active_port)
        if source is not None:
            blank_source, dark_source, alignment_samples = choose_uploaded_images()
            if blank_source is not None and dark_source is not None and alignment_samples:
                inputs = blank_source, dark_source, alignment_samples

    with captures_tab:
        display_capture_gallery(captures)

    with alignment_tab:
        st.subheader("Wavelength calibration")
        calibration_wizard(preview_settings if source == "Pi camera" else None)
        if source == "Pi camera":
            show_pi_preview(*preview_settings)
        st.subheader("Wavelength calibration file")
        upload = st.file_uploader("Use a calibration JSON for this session", type=["json"],
                                  key=f"calibration_file_{st.session_state.get('calibration_version', 0)}")
        try:
            wavelength_model = load_wavelength_model(BytesIO(upload.getvalue())) if upload else load_wavelength_model()
            endpoints, nm, _, _ = wavelength_model
            source_name = upload.name if upload else "wavelength_calibration.json"
            st.caption(f"{source_name} · Columns {endpoints[0]} to {endpoints[1]} · {nm[0]:.2f} to {nm[1]:.2f} nm")
        except (OSError, ValueError) as error:
            wavelength_model = None
            st.error(f"Calibration unavailable. {error}")
        alignment = render_alignment(blank_source, alignment_samples)
        if alignment is not None:
            blank, rotation, crop, _ = alignment
            if wavelength_model is None:
                columns = np.arange(crop[2] - crop[0])
                fitted = WavelengthCalibration(columns, np.full(columns.shape, np.nan), np.array([]), False)
            else:
                fitted = fitted_wavelength_calibration(blank.size, rotation, crop, model=wavelength_model)
    raw_result = None
    if alignment is not None:
        with spectra_tab:
            raw_result = analyse_dngs(alignment, tuple(alignment_samples), captures)

    if inputs is None and (raw_result is None or not raw_result[1]):
        with spectra_tab:
            if source == "Pi camera":
                if captures["blank"] is not None and captures["dark"] is not None and captures["samples"]:
                    st.info("Use matching camera settings for the dark frame, water blank, and samples to see the spectrum.")
                else:
                    st.info("Capture a dark frame, a water blank, and at least one named sample to see the spectrum.")
            else:
                st.info("Choose an image source and provide a dark frame, a water blank, and a sample.")
    elif alignment is not None:
        images = [("water_blank", blank_source), ("dark", dark_source), *alignment_samples.items()]
        images = [(name, image) for name, image in images if image is not None]
        with spectra_tab:
            render_analysis(inputs, alignment, raw_result, images, fitted, dark_source=dark_source)

    if captures is not None and captures.get("latest") is not None:
        label, image, *settings = captures["latest"]
        with spectra_tab:
            st.subheader("Latest capture")
            st.image(image, caption=label, width=560)
            if settings:
                exposure_us, gain = settings[0]
                st.caption(f"Camera reported {exposure_us / 1000:g} ms exposure and {gain:g}× analogue gain.")


def render_alignment(blank_source, samples):
    if blank_source is None:
        st.info("Capture or upload a water blank to adjust alignment.")
        return None
    try:
        blank = load_rgb(blank_source)
        rotation, crop, rows = extraction_controls(blank)
        preview = blank
        if samples:
            preview_options = ["Water blank", *(f"Sample: {label}" for label in samples)]
            selection = st.selectbox("Preview image", preview_options)
            if selection != "Water blank":
                preview = load_rgb(samples[selection.removeprefix("Sample: ")])
                if preview.size != blank.size:
                    st.warning("The sample preview must match the water blank dimensions. Showing the water blank.")
                    preview = blank
        st.image(alignment_preview(preview, rotation, crop, rows), caption="Cropped preview with extraction band in amber.")
        return blank, rotation, crop, rows
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        st.error(str(error))
        return None


def render_analysis(inputs, alignment, raw_result, images, fitted, *, dark_source=None):
    blank, rotation, crop, rows = alignment
    raw_signal, raw_spectra, references = raw_result if raw_result is not None else (None, {}, {})
    references = dict(references)
    blank_signal = raw_signal
    jpeg_samples = {}
    try:
        if inputs is not None:
            blank_source, dark_source, samples = inputs
            jpeg_samples = {label: source for label, source in samples.items() if label not in raw_spectra}
            dark = load_rgb(dark_source)
            if blank.size != dark.size:
                raise ValueError("The water blank and dark frame must have matching dimensions.")
            blank_rgb = rotate_and_crop(blank, rotation, crop)
            dark_rgb = rotate_and_crop(dark, rotation, crop)
            corrected = subtract_dark(blank_rgb, dark_rgb)
            references.update({
                "dark_rgb_mean": band_signal(dark_rgb, rows),
                "blank_rgb_mean": band_signal(blank_rgb, rows),
                "blank_corrected_rgb_mean": band_signal(corrected, rows),
            })
            if blank_signal is None:
                blank_signal = references["blank_corrected_rgb_mean"]
        rgb_matching = (
            dark_source is not None and tuple(crop) == DEFAULT_CROP and tuple(rows) == DEFAULT_ROWS
            and np.isfinite(fitted.wavelength_nm).any()
        )
        mode, calibration = calibration_controls(blank_signal, fitted, rgb_matching=rgb_matching)
        if mode == "Match blank RGB reference points":
            dark = load_rgb(dark_source)
            if dark.size != blank.size:
                raise ValueError("The water blank and dark frame must have matching dimensions.")
            try:
                calibration, matched = match_blank_rgb_calibration(
                    rotate_and_crop(blank, rotation, crop), rotate_and_crop(dark, rotation, crop),
                    rows, fitted,
                )
            except ValueError as error:
                st.warning(f"{error} Using the fitted linear calibration.")
            else:
                r_squared = rgb_calibration_r_squared(calibration, matched)
                st.caption(f"Matched cropped columns {', '.join(map(str, matched))}. "
                           f"Linear fit R² = {r_squared:.4f}. "
                           "The linear fit extends beyond the five matches to the edges of the crop.")
        if calibration is None:
            return
        spectra = dict(raw_spectra)
        if jpeg_samples:
            _, jpeg_spectra = analyze_images(
                blank_source, dark_source, jpeg_samples, rotation=rotation, crop=crop,
                rows=rows, calibration=calibration, use_pixel_columns=mode == "Pixel columns",
            )
            spectra.update(jpeg_spectra)
        display_spectra(calibration, spectra, mode, raw_spectra.keys())
        display_juice_predictions(fitted, alignment, raw_spectra, spectra)
        data = analysis_csv(calibration, spectra, raw_spectra, references)
        minimal, verbose = st.columns(2)
        minimal.download_button("Download CSV", data, "spectra.csv", "text/csv", on_click="ignore")
        verbose.download_button(
            "Download CSV and images", lambda: export_zip(data, images),
            "spectrophotometer.zip", "application/zip", on_click="ignore",
        )
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        st.error(str(error))


def display_juice_predictions(fitted, alignment, raw_spectra, spectra):
    if not spectra:
        return
    st.subheader("Juice predictions")
    if not raw_spectra:
        st.info("Provide a RAW sample, water blank, and dark frame to predict juice and concentration.")
        return

    _, rotation, crop, rows = alignment
    if (not np.isfinite(fitted.wavelength_nm).any()
            or not np.isclose(rotation, DEFAULT_ROTATION, rtol=0, atol=1e-8)
            or tuple(crop) != DEFAULT_CROP or tuple(rows) != DEFAULT_ROWS):
        st.info("Juice prediction uses the fitted wavelength calibration and the default crop and extraction band.")
        return
    try:
        model = load_juice_model()
    except (OSError, ValueError) as error:
        st.warning(f"Juice model unavailable: {error}")
        return

    results = []
    for name, spectrum in raw_spectra.items():
        try:
            prediction = predict_juice(model, fitted.wavelength_nm, spectrum)
        except ValueError as error:
            st.warning(f"{name}: {error}")
            continue
        results.append({
            "Sample": name,
            "Predicted juice": prediction.juice.title(),
            "CNN confidence": f"{prediction.confidence:.1%}",
            "Estimated concentration": (
                f"{prediction.concentration_pct:.1f}%" if prediction.concentration_pct is not None else "Unavailable"
            ),
        })
    if results:
        st.dataframe(results, hide_index=True)
        st.caption(
            "Confidence is the CNN’s estimated probability for the displayed juice. "
            "The model was trained on five known juices, and its probabilities have not been independently calibrated. "
            "A shared log-linear ridge model estimates concentration from mean band absorbance across all five juices."
        )
        if any(row["Estimated concentration"] == "Unavailable" for row in results):
            st.caption("Concentration requires usable RAW absorbance in all ten bands from 500 to 640 nm.")
    if any(name not in raw_spectra for name in spectra):
        st.caption("Add RAW captures for the JPEG-only samples to get their predictions.")


if __name__ == "__main__":
    main()
