"""Karta przypadku: wczytanie i walidacja schematu (jednostki w nazwach kluczy)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

FACES = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")


class CaseError(ValueError):
    """Karta niekompletna lub bez jednostek; eksport geometrii jest zablokowany."""


@dataclass(frozen=True)
class BoxCase:
    case_id: str
    dims_m: tuple[float, float, float]
    origin_m: tuple[float, float, float]
    panel_face: str
    panel_normal_card: tuple[float, float, float]
    power_csv: str | None
    raw: dict


def _vec3(v, name):
    if not (isinstance(v, (list, tuple)) and len(v) == 3 and all(isinstance(c, (int, float)) for c in v)):
        raise CaseError(f"{name}: oczekiwano 3 liczb")
    return tuple(float(c) for c in v)


def parse_box_case(d: dict) -> BoxCase:
    if "dimensions_m" not in d:
        bad = [k for k in d if k.startswith("dimension")]
        raise CaseError(
            "Brak wymiarów z jednostką ('dimensions_m')."
            + (f" Znaleziono {bad} bez jednostki — eksport zablokowany." if bad else "")
        )
    dm = d["dimensions_m"]
    try:
        dims = tuple(float(dm[k]) for k in ("x", "y", "z"))
    except (KeyError, TypeError, ValueError) as e:
        raise CaseError(f"dimensions_m: wymagane x, y, z liczbowe ({e})") from e
    if any(not (v > 0) for v in dims):
        raise CaseError(f"dimensions_m: wymiary muszą być dodatnie, jest {dims}")
    if "origin_m" not in d:
        raise CaseError("Brak 'origin_m' (początek ramy w metrach).")
    origin = _vec3(d["origin_m"], "origin_m")
    panel = d.get("panel") or {}
    face = panel.get("face")
    if face not in FACES:
        raise CaseError(f"panel.face: oczekiwano jednej z {FACES}, jest {face!r}")
    normal = _vec3(panel.get("normal", [0, 0, 0]), "panel.normal")
    src = d.get("source") or {}
    return BoxCase(str(d.get("case_id", "?")), dims, origin, face, normal, src.get("csv"), d)


def load_box_case(path: Path) -> BoxCase:
    return parse_box_case(json.loads(Path(path).read_text(encoding="utf-8")))
