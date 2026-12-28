"""Local platform catalog and connection profiles for custom Slurm sites."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass

from studio.history import studio_home
from studio.ssh import OpenSSH

CUSTOM_PLATFORM = re.compile(r"custom-[a-z0-9][a-z0-9-]{0,47}")
CUSTOM_LAUNCHERS = {
    "mpirun": ("--launcher", "mpirun"),
    "srun": ("--launcher", "srun"),
    "srun-pmix": ("--launcher", "srun", "--launcher-args=--mpi=pmix"),
}


@dataclass(frozen=True)
class Platform:
    name: str
    gpu_model: str = ""
    location: str = ""


BUILTIN_PLATFORMS = {
    "sdumont": Platform("SDumont", "NVIDIA V100", "LNCC, Brazil"),
    "jureca": Platform("JURECA", "NVIDIA A100", "JSC, Germany"),
    "jupiter": Platform("JUPITER", "NVIDIA GH200", "JSC, Germany"),
}


class PlatformCatalog:
    def __init__(self):
        self.path = studio_home() / "platforms.sqlite3"
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS platforms (
                    id TEXT PRIMARY KEY,
                    name TEXT UNIQUE COLLATE NOCASE,
                    gpu_model TEXT,
                    location TEXT,
                    profile TEXT,
                    visible INTEGER NOT NULL DEFAULT 1
                )
            """)

    def _connect(self):
        return sqlite3.connect(self.path)

    def entries(self) -> tuple[dict[str, Platform], dict[str, Platform]]:
        platforms = BUILTIN_PLATFORMS.copy()
        hidden = {}
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT id, name, gpu_model, location, visible FROM platforms ORDER BY rowid")
            for key, name, gpu_model, location, visible in rows:
                if name is not None:
                    platforms[key] = Platform(name, gpu_model, location)
                if not visible:
                    hidden[key] = platforms.pop(key)
        return platforms, hidden

    def add(self, name: str, hostname: str, gpu_model: str, location: str) -> str:
        name, hostname, gpu_model, location = (value.strip() for value in (name, hostname, gpu_model, location))
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:48].rstrip("-")
        key = f"custom-{slug}"
        if not CUSTOM_PLATFORM.fullmatch(key):
            raise ValueError("Enter a platform name containing a letter from A to Z or a digit.")
        if name.casefold() in {platform.name.casefold() for platform in BUILTIN_PLATFORMS.values()}:
            raise ValueError("That platform already exists. Restore it if it was removed.")
        OpenSSH(hostname)
        profile = json.dumps({"hostname": hostname, "launcher": "mpirun"})
        with closing(self._connect()) as conn, conn:
            result = conn.execute(
                "INSERT INTO platforms (id, name, gpu_model, location, profile) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT DO NOTHING", (key, name, gpu_model, location, profile),
            )
            if not result.rowcount:
                raise ValueError("A platform with that name or a similar one already exists.")
        return key

    def set_visible(self, key: str, visible: bool) -> None:
        with closing(self._connect()) as conn, conn:
            if key in BUILTIN_PLATFORMS:
                conn.execute("INSERT INTO platforms (id, visible) VALUES (?, ?) "
                             "ON CONFLICT (id) DO UPDATE SET visible = excluded.visible", (key, visible))
            else:
                conn.execute("UPDATE platforms SET visible = ? WHERE id = ?", (visible, key))

    def profile(self, key: str) -> dict:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT profile FROM platforms WHERE id = ?", (key,)).fetchone()
        if row is None or row[0] is None:
            raise ValueError("The custom platform has no connection profile.")
        return json.loads(row[0])

    def save_profile(self, key: str, profile: dict) -> None:
        values = profile.copy()
        gpu_model = values.pop("gpu_model", "")
        with closing(self._connect()) as conn, conn:
            conn.execute("UPDATE platforms SET profile = ?, gpu_model = ? WHERE id = ?",
                         (json.dumps(values), gpu_model, key))
