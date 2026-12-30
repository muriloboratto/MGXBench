#!/usr/bin/env bash
# bash howtoMGXStudioGetStarted.sh --sdumont
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

case "$#:${1:-}" in
    0:|1:--sdumont) ;;
    *)
        printf 'Uso: %s [--sdumont]\n' "$0" >&2
        exit 2
        ;;
esac

# Reuse the virtual environment documented for MGXBench Studio.
studio_python=.venv/bin/python
if [[ ! -x "$studio_python" ]]; then
    for candidate in python3 python3.12 python3.11 python3.10; do
        if "$candidate" -c 'import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 12))' 2>/dev/null; then
            "$candidate" -m venv .venv
            break
        fi
    done

    if [[ ! -x "$studio_python" ]]; then
        printf '%s\n' 'Instale o Python 3.10, 3.11 ou 3.12 para iniciar o MGXStudio.' >&2
        exit 1
    fi
fi

"$studio_python" -m pip install --disable-pip-version-check --quiet -r studio/requirements.txt

if [[ "${1:-}" == --sdumont ]]; then
    "$studio_python" -c '
import os
from pathlib import Path
import subprocess
import sys

from studio.remote import load_profile

profile = load_profile("sdumont")
connection = profile.ssh_connection()
if not connection.control_path:
    sys.exit("Configure ssh_control_path no perfil local do SDumont antes de usar --sdumont.")

socket_path = Path(connection.control_path).expanduser()
os.umask(0o077)
socket_path.parent.mkdir(parents=True, exist_ok=True)

ssh = ["ssh", "-S", str(socket_path), "-o", "StrictHostKeyChecking=yes"]
if connection.username:
    ssh.extend(("-l", connection.username))
if connection.port is not None:
    ssh.extend(("-p", str(connection.port)))
target = ["--", connection.alias]

check = subprocess.run([*ssh, "-O", "check", *target], capture_output=True)
if check.returncode:
    print("Autentique-se no SDumont neste Terminal para abrir o MGXStudio.", flush=True)
    try:
        authentication = subprocess.run([
            *ssh, "-M", "-fN", "-o", "BatchMode=no", "-o", "ControlPersist=30m",
            "-o", "ClearAllForwardings=yes", "-o", "ForwardAgent=no", *target,
        ])
    except KeyboardInterrupt:
        print("\nAutenticação cancelada.", file=sys.stderr)
        sys.exit(130)
    if authentication.returncode:
        sys.exit(authentication.returncode)
    # Confirm that OpenSSH actually bound the socket before starting the app.
    sys.exit(subprocess.run([*ssh, "-O", "check", *target], stdout=subprocess.DEVNULL).returncode)
'
fi

exec "$studio_python" -m streamlit run studio/app.py \
    --server.address 127.0.0.1 \
    --server.headless "${STREAMLIT_SERVER_HEADLESS:-false}"
