"""Serve on-demand JPEG stills from a Raspberry Pi camera over an SSH tunnel."""

import argparse
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from math import isclose, isfinite
import time
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile


LED_GPIO = 17  # BCM GPIO number. Set to None to disable LED control.
PREVIEW_TIMEOUT = 5.0


class CameraServer(HTTPServer):
    def __init__(self, address, handler, led):
        super().__init__(address, handler)
        self.led = led
        self.preview_until = 0.0

    def stop_preview(self):
        if self.preview_until:
            self.preview_until = 0.0
            self.led.off()

    def service_actions(self):
        if self.preview_until and time.monotonic() >= self.preview_until:
            self.stop_preview()


def capture_controls(query, camera, colour_gains):
    if not query:
        return {}
    values = parse_qs(query, keep_blank_values=True)
    if set(values) != {"exposure_us", "gain"} or any(len(value) != 1 for value in values.values()):
        raise ValueError("Supply one exposure_us and one gain.")
    try:
        exposure = int(values["exposure_us"][0])
        gain = float(values["gain"][0])
    except ValueError as error:
        raise ValueError("Exposure must be an integer and gain must be numeric.") from error

    for name, value in (("ExposureTime", exposure), ("AnalogueGain", gain)):
        minimum, maximum, _ = camera.camera_controls[name]
        if not isfinite(value) or value <= 0 or not minimum <= value <= maximum:
            raise ValueError(f"{name} must be positive and within the camera range {minimum} to {maximum}.")
    return {
        "AeEnable": False,
        "ExposureTime": exposure,
        "AnalogueGain": gain,
        "AwbEnable": False,
        "ColourGains": colour_gains,
    }


def capture_frame(camera, controls):
    for _ in range(8 if controls else 1):
        request = camera.capture_request(flush=True)
        keep = False
        try:
            metadata = request.get_metadata()
            keep = not controls or (
                isclose(metadata.get("ExposureTime", 0), controls["ExposureTime"], rel_tol=0.02, abs_tol=100)
                and isclose(metadata.get("AnalogueGain", 0), controls["AnalogueGain"], rel_tol=0.05)
            )
            if keep:
                return request, metadata
        finally:
            if not keep:
                request.release()
    raise RuntimeError("The camera did not reach the requested exposure and gain.")


def capture_handler(camera, led=None, led_settle_seconds=0.1, colour_gains=(1.0, 1.0)):
    class CaptureHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/health":
                self.send_error(404)
                return
            self.send_response(204)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def do_POST(self):
            target = urlsplit(self.path)
            if target.path == "/preview/stop":
                self.server.stop_preview()
                self.send_response(204)
                self.end_headers()
                return
            preview = target.path == "/preview"
            paired = target.path in ("/capture/pair", "/capture/dark/pair")
            if not (preview or paired or target.path in ("/capture", "/capture/dark")):
                self.send_error(404)
                return
            dark = target.path in ("/capture/dark", "/capture/dark/pair")
            if (dark or preview) and led is None:
                self.send_error(503, "This request requires a configured LED GPIO")
                return
            if not preview:
                self.server.stop_preview()
            try:
                controls = capture_controls(target.query, camera, colour_gains)
            except ValueError as error:
                self.send_error(400, str(error))
                return

            with BytesIO() as image:
                request = None
                content_type = "image/jpeg"
                try:
                    if controls:
                        camera.set_controls(controls)
                    try:
                        led_was_on = preview and self.server.preview_until
                        if preview:
                            self.server.preview_until = time.monotonic() + PREVIEW_TIMEOUT
                        if led is not None and not dark and not led_was_on:
                            led.on()
                            time.sleep(led_settle_seconds)
                        request, metadata = capture_frame(camera, controls)
                    finally:
                        if led is not None and not dark and not preview:
                            led.off()
                    if preview:
                        thumbnail = request.make_image("main")
                        thumbnail.thumbnail((960, 720))
                        thumbnail.save(image, format="JPEG", quality=85)
                        self.server.preview_until = time.monotonic() + PREVIEW_TIMEOUT
                    else:
                        request.save("main", image, format="jpeg")
                    if paired:
                        with BytesIO() as dng, BytesIO() as package:
                            request.save_dng(dng)
                            with ZipFile(package, "w") as archive:
                                archive.writestr("capture.jpg", image.getvalue())
                                archive.writestr("capture.dng", dng.getvalue())
                            body = package.getvalue()
                        content_type = "application/zip"
                    else:
                        body = image.getvalue()
                except (OSError, RuntimeError, ValueError) as error:
                    if preview:
                        self.server.stop_preview()
                    self.log_error("Capture failed: %s", error)
                    self.send_error(503, "Camera capture failed")
                    return
                finally:
                    if request is not None:
                        request.release()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for key, header in (
                ("ExposureTime", "X-Exposure-Time-Us"),
                ("AnalogueGain", "X-Analogue-Gain"),
                ("SensorTimestamp", "X-Sensor-Timestamp-Ns"),
            ):
                if key in metadata:
                    self.send_header(header, str(metadata[key]))
            self.end_headers()
            self.wfile.write(body)

    return CaptureHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--led-settle-ms", type=int, default=100,
                        help="Delay between turning on the LED and requesting a frame")
    parser.add_argument("--exposure-us", type=int, help="Set manual exposure in microseconds")
    parser.add_argument("--gain", type=float, default=1.0, help="Analogue gain in manual mode")
    parser.add_argument("--colour-gains", type=float, nargs=2, default=(1.0, 1.0),
                        metavar=("RED", "BLUE"), help="White balance gains in manual mode")
    args = parser.parse_args()
    if args.led_settle_ms < 0:
        parser.error("LED settling time must be nonnegative.")
    if args.exposure_us is not None and (
        args.exposure_us <= 0 or args.gain <= 0 or min(args.colour_gains) <= 0
    ):
        parser.error("Manual exposure and gains must be positive.")

    try:
        from picamera2 import Picamera2
    except ImportError as error:
        parser.exit(1, f"Picamera2 is required on the Pi: {error}\n")

    with ExitStack() as devices:
        led = None
        if LED_GPIO is not None:
            try:
                from gpiozero import LED
            except ImportError as error:
                parser.exit(1, f"GPIO Zero is required for LED control: {error}\n")
            led = devices.enter_context(LED(LED_GPIO, initial_value=False))
        camera = devices.enter_context(Picamera2())
        controls = {}
        if args.exposure_us is not None:
            controls = {
                "AeEnable": False,
                "ExposureTime": args.exposure_us,
                "AnalogueGain": args.gain,
                "AwbEnable": False,
                "ColourGains": tuple(args.colour_gains),
            }
        camera.configure(camera.create_still_configuration(raw={}, controls=controls))
        camera.start()
        time.sleep(1)
        handler = capture_handler(camera, led, args.led_settle_ms / 1000, tuple(args.colour_gains))
        with CameraServer(("127.0.0.1", args.port), handler, led) as server:
            routes = "POST /capture and /capture/dark" if led is not None else "POST /capture"
            print(f"Listening on 127.0.0.1:{args.port} ({routes})", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.stop_preview()


if __name__ == "__main__":
    main()
