"""Kontrola wejść przed startem (K02.5, T18): każdy błąd karty lub pliku ma kod przyczyny.

Jakikolwiek kod oznacza, że bieg nie startuje (status BLOCKED). Kontrola zbiera wszystkie błędy, nie tylko pierwszy.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .case import FACES, CaseError, parse_box_case

POWER_HEADER = ["t_s", "P_W"]
CLOSED = "closed_rigid_adiabatic"
WALL_OK_FOR_CLOSED = {"wall_rigid_adiabatic"}
TOL_M = 1e-6


def _err(kod: str, opis: str) -> dict:
    return {"kod": kod, "opis": opis}


def check_case(case_path: Path) -> list[dict]:
    case_path = Path(case_path)
    d = json.loads(case_path.read_text(encoding="utf-8"))
    errs: list[dict] = []

    # geometria i jednostki karty
    box = None
    try:
        box = parse_box_case(d)
    except CaseError as e:
        errs.append(_err("E_JEDNOSTKA" if "jednost" in str(e) else "E_KARTA", str(e)))

    # materiał gazu
    fl = d.get("fluid") or {}
    miss = [k for k in ("model", "gamma", "R_J_kgK") if fl.get(k) is None]
    if miss:
        errs.append(_err("E_MATERIAL", f"brak danych materiału gazu: fluid.{', fluid.'.join(miss)}"))
    else:
        if fl["model"] != "ideal_gas":
            errs.append(_err("E_MATERIAL", f"nieobsługiwany model gazu {fl['model']!r}"))
        if not (isinstance(fl["gamma"], (int, float)) and fl["gamma"] > 1):
            errs.append(_err("E_MATERIAL", f"fluid.gamma musi być > 1, jest {fl['gamma']!r}"))
        if not (isinstance(fl["R_J_kgK"], (int, float)) and fl["R_J_kgK"] > 0):
            errs.append(_err("E_MATERIAL", f"fluid.R_J_kgK musi być > 0, jest {fl['R_J_kgK']!r}"))

    # warunki brzegowe
    glob = d.get("boundary")
    for face, bc in (d.get("faces_bc") or {}).items():
        if face not in FACES:
            errs.append(_err("E_BC_SPRZECZNE", f"faces_bc: nieznana ściana {face!r}"))
        elif glob == CLOSED and bc not in WALL_OK_FOR_CLOSED:
            errs.append(_err("E_BC_SPRZECZNE", f"ściana {face}: {bc!r} sprzeczne z boundary={CLOSED!r}"))

    # przebieg mocy P(t)
    csv_name = (d.get("source") or {}).get("csv")
    pp = case_path.parent / csv_name if csv_name else None
    if pp is None or not pp.exists():
        errs.append(_err("E_BRAK_PT", f"brak pliku P(t): {csv_name!r} obok {case_path.name}"))
    else:
        with open(pp, newline="", encoding="utf-8") as f:
            head = next(csv.reader(f), [])
        if [c.strip() for c in head] != POWER_HEADER:
            errs.append(_err("E_JEDNOSTKA", f"{pp.name}: nagłówek {head} zamiast {POWER_HEADER} (SI: s, W)"))

    # sondy w domenie gazu (REF-BOX: prostopadłościan z karty)
    if box is not None:
        lo = box.origin_m
        hi = tuple(o + s for o, s in zip(box.origin_m, box.dims_m))
        for pr in d.get("probes") or []:
            xyz = pr.get("xyz_m")
            if not (isinstance(xyz, list) and len(xyz) == 3):
                errs.append(_err("E_JEDNOSTKA", f"sonda {pr.get('sensor_id')}: brak xyz_m [m]"))
            elif not all(l - TOL_M <= c <= h + TOL_M for c, l, h in zip(xyz, lo, hi)):
                errs.append(_err("E_SONDA_POZA_DOMENA", f"sonda {pr.get('sensor_id')} {xyz} m poza domeną gazu {lo}–{hi} m"))
    return errs
