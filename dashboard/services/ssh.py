"""Bounded OpenSSH calls using the local user's SSH configuration."""

from __future__ import annotations

import re
import shlex
import subprocess
from collections.abc import Sequence

ALIAS = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


class SSHError(RuntimeError):
    """OpenSSH or the fixed remote command failed."""

    def __init__(self, message: str, returncode: int | None = None):
        super().__init__(message)
        self.returncode = returncode


def ssh_command(alias: str, remote_argv: Sequence[str]) -> list[str]:
    if not ALIAS.fullmatch(alias):
        raise ValueError("Use an OpenSSH configuration alias without a username or shell punctuation.")
    if not remote_argv or any("\x00" in arg or "\n" in arg or "\r" in arg for arg in remote_argv):
        raise ValueError("Invalid remote command argument.")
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
        "--", alias, shlex.join(remote_argv),
    ]


class OpenSSH:
    def __init__(self, alias: str, timeout: int = 30):
        if not ALIAS.fullmatch(alias):
            raise ValueError("Use a valid OpenSSH configuration alias.")
        self.alias = alias
        self.timeout = timeout

    def run(self, *remote_argv: str, stdin: bytes = b"") -> bytes:
        try:
            result = subprocess.run(
                ssh_command(self.alias, remote_argv), input=stdin,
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
