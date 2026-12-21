#!/usr/bin/env bash
set -euo pipefail

service=spectrophotometer-camera.service
install_dir=/opt/spectrophotometer-camera
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

if [[ $EUID -eq 0 ]]; then
    printf 'Run bash install-pi-camera.sh as your regular Pi user. The installer calls sudo when needed.\n' >&2
    exit 1
fi
for command in sudo apt-get systemctl; do
    if ! command -v "$command" >/dev/null; then
        printf 'This installer expects Raspberry Pi OS with %s available.\n' "$command" >&2
        exit 1
    fi
done
if [[ ! -r "$source_dir/pi_camera_server.py" ]]; then
    printf 'Extract the ZIP so pi_camera_server.py is beside this installer.\n' >&2
    exit 1
fi

pi_user=$(id -un)
if [[ ! $pi_user =~ ^[a-zA-Z0-9_-]+$ ]]; then
    printf 'Cannot use %s as the service account.\n' "$pi_user" >&2
    exit 1
fi
if systemctl --user is-active --quiet "$service" || systemctl --user is-enabled --quiet "$service"; then
    printf 'An existing user service is enabled or running. Disable it before installing the boot service:\n' >&2
    printf '  systemctl --user disable --now %s\n' "$service" >&2
    exit 1
fi

if ! /usr/bin/python3 -c 'import picamera2, gpiozero' >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends python3-picamera2 python3-gpiozero
fi

sudo install -d -m 755 "$install_dir"
sudo install -m 644 "$source_dir/pi_camera_server.py" "$install_dir/pi_camera_server.py"
sudo tee "/etc/systemd/system/$service" >/dev/null <<EOF
[Unit]
Description=Spectrophotometer camera server

[Service]
Type=simple
User=$pi_user
WorkingDirectory=$install_dir
ExecStart=/usr/bin/python3 -u $install_dir/pi_camera_server.py
Restart=on-failure
RestartSec=3s
KillSignal=SIGINT

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable "$service"
sudo systemctl restart "$service"

# Allow Picamera2 time to initialise before checking the local health endpoint.
if ! /usr/bin/python3 - "$service" <<'PY'
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

service = sys.argv[1]
for _ in range(20):
    running = subprocess.run(
        ["systemctl", "is-active", "--quiet", service], check=False,
    ).returncode == 0
    if running:
        try:
            with urlopen("http://127.0.0.1:8080/health", timeout=1) as response:
                if response.status == 200:
                    sys.exit(0)
        except (URLError, TimeoutError):
            pass
    time.sleep(1)
sys.exit(1)
PY
then
    printf 'The service is enabled at boot but did not pass its startup check. Recent logs follow.\n' >&2
    sudo journalctl -u "$service" -n 25 --no-pager >&2
    exit 1
fi

printf 'Camera server is responding on 127.0.0.1:8080 and is enabled at boot.\n'
