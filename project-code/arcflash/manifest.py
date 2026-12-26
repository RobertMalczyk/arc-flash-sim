"""Manifest SHA-256: odczyt pliku SHA256SUMS i weryfikacja plików (T01)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def read_sums(sums_file: Path) -> dict[str, str]:
    """Czyta format `sha256sum`: '<hex>  <ścieżka>' lub '<hex> *<ścieżka>'."""
    out: dict[str, str] = {}
    for n, line in enumerate(Path(sums_file).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"{sums_file}:{n}: niepoprawny wiersz manifestu")
        out[parts[1].lstrip("*").strip()] = parts[0].lower()
    return out


@dataclass
class FileCheck:
    file: str
    expected: str
    actual: str | None

    @property
    def ok(self) -> bool:
        return self.actual == self.expected

    def as_dict(self) -> dict:
        return {"file": self.file, "expected": self.expected, "actual": self.actual, "ok": self.ok}


def verify(root: Path, sums: dict[str, str], overrides: dict[str, Path] | None = None) -> list[FileCheck]:
    """Sprawdza pliki z manifestu. `overrides` podmienia ścieżkę wybranego wpisu (np. kopię testową)."""
    overrides = overrides or {}
    res = []
    for rel, exp in sums.items():
        p = overrides.get(rel, Path(root) / rel)
        res.append(FileCheck(rel, exp, sha256_file(p) if p.exists() else None))
    return res
