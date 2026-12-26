"""Wyciąg ze źródła publikacyjnego (dosłowne cytaty ze stroną) i odczyt wartości z jednostkami.

Model czyta wyciąg JSON i sprawdza tylko skrót PDF. Dosłowność cytatów względem tekstu PDF sprawdza warstwa testowa (S1).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .manifest import sha256_file

UNIT = {"cm": 0.01, "mm": 0.001, "m": 1.0}


class SourceError(ValueError):
    pass


def load_excerpt(path: Path, root: Path) -> dict:
    ex = json.loads(Path(path).read_text(encoding="utf-8"))
    pdf = root / ex["plik"]
    if not pdf.exists():
        raise SourceError(f"brak pliku źródła {pdf}")
    actual = sha256_file(pdf)
    if actual != ex["sha256"]:
        raise SourceError(f"skrót PDF niezgodny z wyciągiem: {actual} ≠ {ex['sha256']}")
    ex["_pdf_sha256_ok"] = True
    return ex


def _q(ex, key):
    return ex["cytaty"][key]["tekst"]


def quantities(ex: dict) -> dict:
    """Wartości w SI odczytane z cytatów + rozdzielczość zapisu (pół jednostki ostatniej cyfry)."""
    m = re.search(r"diameter of\s+(\d+(?:\.\d+)?)\s*(cm|mm|m)\b.*?length of\s+(\d+(?:\.\d+)?)\s*(cm|mm|m)\b", _q(ex, "D_L"))
    if not m:
        raise SourceError("nie odczytano D i L z cytatu D_L")

    def val(num, unit):
        dec = len(num.split(".")[1]) if "." in num else 0
        return float(num) * UNIT[unit], 0.5 * 10 ** (-dec) * UNIT[unit]

    D, rD = val(m.group(1), m.group(2))
    L, rL = val(m.group(3), m.group(4))
    e = re.search(r"diameter\s+of\s+(\d+(?:\.\d+)?)\s*(cm|mm|m)\b", _q(ex, "elektrody"))
    de, _ = val(e.group(1), e.group(2))
    v = re.search(r"about\s+(\d+\.\d+)\s*m3", _q(ex, "V"))
    Vp = float(v.group(1))
    rV = 0.5 * 10 ** (-len(v.group(1).split(".")[1]))
    g = re.search(r"gap lengths are\s+([\d,\sand]+?)\s*(cm|mm|m)\b", _q(ex, "szczeliny_badane"))
    gaps = [float(x) * UNIT[g.group(2)] for x in re.findall(r"\d+(?:\.\d+)?", g.group(1))]
    c = re.search(r"size of\s+(\d+)\s*(cm)\s*×\s*(\d+)\s*(cm)", _q(ex, "pokrywa"))
    cover = (float(c.group(1)) * UNIT[c.group(2)], float(c.group(3)) * UNIT[c.group(4)])
    return {"D_m": D, "D_res_halfwidth_m": rD, "L_m": L, "L_res_halfwidth_m": rL, "electrode_d_m": de,
            "V_about_m3": Vp, "V_res_halfwidth_m3": rV, "gaps_m": gaps, "cover_m": cover,
            "electrodes_axial_A_B": "both ends of A and B" in _q(ex, "elektrody_mocowanie"),
            "arc_center": "center of the container" in _q(ex, "szczelina")}


def card_vs_source(case, q: dict, tol: float = 1e-12) -> dict:
    """S2: karta ↔ publikacja po zamianie jednostek."""
    rows = {"D_m": (case.diameter_m, q["D_m"]), "L_m": (case.length_m, q["L_m"]),
            "electrode_d_m": (case.electrode_diameter_m, q["electrode_d_m"]),
            "V_about_m3": (case.published_approx_volume_m3, q["V_about_m3"])}
    out = {k: {"karta": a, "publikacja": b, "diff": abs(a - b), "ok": abs(a - b) <= tol} for k, (a, b) in rows.items()}
    out["gap_in_published_set"] = {"karta": case.selected_gap_m, "publikacja": q["gaps_m"],
                                   "ok": any(abs(case.selected_gap_m - g) <= tol for g in q["gaps_m"])}
    out["all_ok"] = all(v["ok"] for v in out.values() if isinstance(v, dict))
    return out
