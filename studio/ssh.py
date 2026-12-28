"""Bounded OpenSSH calls using the local user's SSH configuration."""

from __future__ import annotations

import re
import shlex
import subprocess
from collections.abc import Sequence
from pathlib import Path

ALIAS = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


class SSHError(RuntimeError):
    """OpenSSH or the fixed remote command failed."""

    def __init__(self, message: str, returncode: int | None = None):
        super().__init__(message)
        self.returncode = returncode


def ssh_command(
    alias: str, remote_argv: Sequence[str], *, username: str = "", port: int | None = None,
    control_path: str | None = None,
) -> list[str]:
    if not ALIAS.fullmatch(alias):
        raise ValueError("Use an OpenSSH configuration alias without a username or shell punctuation.")
    if not remote_argv or any("\x00" in arg or "\n" in arg or "\r" in arg for arg in remote_argv):
        raise ValueError("Invalid remote command argument.")
    if username and not ALIAS.fullmatch(username):
        raise ValueError("Use a valid SSH username.")
    if port is not None and (type(port) is not int or not 1 <= port <= 65535):
        raise ValueError("Use an SSH port between 1 and 65535.")
    options = []
    if username:
        options.extend(("-l", username))
    if port is not None:
        options.extend(("-p", str(port)))
    if control_path:
        path = Path(control_path).expanduser()
        if not path.is_absolute() or "%" in str(path) or any(ord(char) < 32 for char in str(path)):
            raise ValueError("Use an absolute local SSH control socket path.")
        options.extend(("-o", "ControlMaster=no", "-S", str(path)))
    return [
        "ssh", "-T",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=yes",
        "-o", "ForwardAgent=no",
        "-o", "ClearAllForwardings=yes",
        "-o", "ConnectTimeout=10",
        "-o", "ConnectionAttempts=1",
        "-o", "ServerAliveInterval=10",
        "-o", "ServerAliveCountMax=2",
        *options, "--", alias, shlex.join(remote_argv),
    ]


class OpenSSH:
    def __init__(
        self, alias: str, timeout: int = 30, *, username: str = "", port: int | None = None,
        control_path: str | None = None,
    ):
        if not ALIAS.fullmatch(alias):
            raise ValueError("Use a valid OpenSSH configuration alias.")
        self.alias = alias
        self.timeout = timeout
        self.username = username
        self.port = port
        self.control_path = control_path
        ssh_command(alias, ("true",), **self.options)

    @property
    def options(self) -> dict:
        return {"username": self.username, "port": self.port, "control_path": self.control_path}

    def run(self, *remote_argv: str, stdin: bytes = b"") -> bytes:
        try:
            result = subprocess.run(
                ssh_command(self.alias, remote_argv, **self.options), input=stdin,
                capture_output=True, timeout=self.timeout, check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise SSHError(f"SSH command timed out on {self.alias}.") from error
        except OSError as error:
            raise SSHError(f"Could not start OpenSSH: {error}") from error
        if result.returncode:
            detail = result.stderr.decode("utf-8", errors="replace").strip()[-2000:]
            raise SSHError(detail or f"Remote command exited with status {result.returncode}.", result.returncode)
        return result.stdout

    def validate(self) -> str:
        return self.run("sbatch", "--version").decode("utf-8", errors="replace").strip()
