"""Karta LI-CYL: walec (wymiary z jednostką w nazwie klucza) i dostarczona obwiednia envelope.geo."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .case import CaseError


@dataclass(frozen=True)
class CylCase:
    case_id: str
    family_id: str
    role: str
    diameter_m: float
    length_m: float
    electrode_diameter_m: float | None
    selected_gap_m: float | None
    published_approx_volume_m3: float | None
    source: str
    section: str
    scope: str
    raw: dict


def _pos(d, key, required=True):
    if key not in d:
        if not required:
            return None
        base = key.rsplit("_", 1)[0]
        bad = [k for k in d if k == base or (k.startswith(base) and not k.endswith("_m"))]
        raise CaseError(f"Brak '{key}' (wymiar z jednostką)."
                        + (f" Znaleziono {bad} bez jednostki — eksport zablokowany." if bad else ""))
    v = d[key]
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not v > 0:
        raise CaseError(f"{key}: oczekiwano liczby dodatniej, jest {v!r} — eksport zablokowany")
    return float(v)


def parse_cyl_case(d: dict) -> CylCase:
    return CylCase(
        case_id=str(d.get("case_id", "?")), family_id=str(d.get("family_id", "?")), role=str(d.get("role", "?")),
        diameter_m=_pos(d, "diameter_m"), length_m=_pos(d, "length_m"),
        electrode_diameter_m=_pos(d, "electrode_diameter_m", False), selected_gap_m=_pos(d, "selected_gap_m", False),
        published_approx_volume_m3=_pos(d, "published_approx_volume_m3", False),
        source=str(d.get("source", "")), section=str(d.get("section", "")), scope=str(d.get("model_scope", "")),
        raw=d)


def load_cyl_case(path: Path) -> CylCase:
    return parse_cyl_case(json.loads(Path(path).read_text(encoding="utf-8")))


_CYL = re.compile(r"Cylinder\s*\(\s*\d+\s*\)\s*=\s*\{([^}]*)\}")


def parse_envelope_geo(path: Path) -> dict:
    """Odczyt tekstowy jedynego `Cylinder(n) = {x,y,z, dx,dy,dz, r}` z pliku .geo (OCC)."""
    txt = Path(path).read_text(encoding="utf-8")
    if 'SetFactory("OpenCASCADE")' not in txt:
        raise CaseError(f"{path}: oczekiwano SetFactory(\"OpenCASCADE\")")
    m = _CYL.findall(txt)
    if len(m) != 1:
        raise CaseError(f"{path}: oczekiwano dokładnie jednego Cylinder, jest {len(m)}")
    v = [float(s) for s in m[0].split(",")]
    if len(v) != 7:
        raise CaseError(f"{path}: Cylinder wymaga 7 liczb, jest {len(v)}")
    x0, ax, r = v[0:3], v[3:6], v[6]
    L = sum(c * c for c in ax) ** 0.5
    return {"origin_m": x0, "axis_vec_m": ax, "radius_m": r, "length_m": L,
            "metres_declared": "Metres" in txt or "metres" in txt}


def check_consistency(case: CylCase, geo: dict, tol_m: float = 1e-6) -> dict:
    """C7: karta ↔ envelope.geo. Rzuca CaseError przy niezgodności."""
    dr = abs(geo["radius_m"] - case.diameter_m / 2)
    dl = abs(geo["length_m"] - case.length_m)
    out = {"dr_m": dr, "dL_m": dl, "tol_m": tol_m, "ok": dr <= tol_m and dl <= tol_m}
    if not out["ok"]:
        raise CaseError(f"Karta i envelope.geo niezgodne: |Δr| = {dr:.3g} m, |ΔL| = {dl:.3g} m (tol {tol_m} m)")
    return out
