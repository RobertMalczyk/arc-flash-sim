"""K01 / przyrost 1 (geometria LI-CYL) — kryteria C1–C8, B1–B4 zamrożone w raporty/K01_specyfikacja.md.

Wzorce liczone tu niezależnie od kodu modelu, ze stałych specyfikacji (r = 0,35 m, L = 0,80 m).
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from arcflash.manifest import read_sums, sha256_file

ROOT = Path(__file__).resolve().parent.parent
INPUTS = ROOT / "inputs" / "startowe"
R, L = 0.35, 0.80
V_REF = math.pi * R ** 2 * L
A_LAT, A_END = 2 * math.pi * R * L, math.pi * R ** 2
REL_TOL, N_TOL, MESH_TOL, P_MIN = 1e-6, 1e-9, 1e-3, 1.5
NAMES2 = {"plaszcz", "dno_x_min", "dno_x_max"}


def rel(a, b):
    return abs(a - b) / abs(b)


def test_spec_frozen_before_run(k01_run):
    _, r = k01_run
    assert r["spec"]["sha256"] == sha256_file(ROOT / "raporty" / "K01_specyfikacja.md")


def test_manifest_model_inputs(k01_run):
    _, r = k01_run
    m = r["manifest"]
    assert m["n"] == m["n_ok"] == 2
    assert {f["file"] for f in m["files"]} == {"models/LI-CYL/case.json", "models/LI-CYL/envelope.geo"}


def test_C1_volume_step_export(k01_run):
    assert rel(k01_run[1]["readback_A_step"]["V_m3"], V_REF) <= REL_TOL


def test_C2_delivered_envelope_matches(k01_run):
    _, r = k01_run
    assert rel(r["readback_C_envelope_geo"]["V_m3"], V_REF) <= REL_TOL
    assert rel(r["readback_C_envelope_geo"]["V_m3"], r["readback_A_step"]["V_m3"]) <= REL_TOL


@pytest.mark.parametrize("src", ["readback_A_step", "readback_C_envelope_geo"])
def test_C3_areas(k01_run, src):
    a = k01_run[1][src]["areas_m2"]
    assert set(a) == NAMES2
    assert rel(a["plaszcz"], A_LAT) <= REL_TOL
    assert rel(a["dno_x_min"], A_END) <= REL_TOL and rel(a["dno_x_max"], A_END) <= REL_TOL


def test_C4_end_normals_outward(k01_run):
    _, r = k01_run
    for h, g in r["readback_B_msh"].items():
        assert np.array(g["groups"]["dno_x_max"]["n_mean"]) @ [1, 0, 0] >= 1 - N_TOL
        assert np.array(g["groups"]["dno_x_min"]["n_mean"]) @ [-1, 0, 0] >= 1 - N_TOL
        assert g["n_tri_flipped_to_outward"] == 0


def test_C5_mesh_volume_and_convergence(k01_run):
    _, r = k01_run
    assert rel(r["readback_B_msh"]["0.02"]["V_m3"], V_REF) <= MESH_TOL
    e04 = rel(r["readback_B_msh"]["0.04"]["V_m3"], V_REF)
    e02 = rel(r["readback_B_msh"]["0.02"]["V_m3"], V_REF)
    assert math.log(e04 / e02) / math.log(2) >= P_MIN
    assert r["readback_B_msh"]["0.02"]["V_m3"] < V_REF  # siatka wpisana zaniża V


def test_C6_names(k01_run):
    _, r = k01_run
    for g in r["readback_B_msh"].values():
        assert set(g["groups"]) == NAMES2 and g["groups_3d"] == ["gaz"]


def test_C7_card_geo_consistent(k01_run):
    c = k01_run[1]["consistency_C7"]
    assert c["ok"] and c["dr_m"] <= 1e-6 and c["dL_m"] <= 1e-6


def test_C8_provenance_complete(k01_run):
    out, r = k01_run
    rows = list(csv.DictReader(open(out / "pochodzenie_wymiarow.csv", encoding="utf-8")))
    need = ["D (średnica)", "L (długość)", "oś i początek", "den", "ścianki", "elektrody", "szczelina", "czujnika"]
    for key in need:
        hit = [x for x in rows if key in x["wymiar"]]
        assert len(hit) == 1, key
        assert all(hit[0][c].strip() for c in ("zrodlo", "wybor", "wplyw_V")), key
    # S3 (K01.2): status publikacji jawny w każdym wierszu, żaden niezweryfikowany
    assert all(x["status_publikacji"].startswith(("podane", "niepodane")) for x in rows)
    assert not [x for x in rows if "NIEZWERYF" in " ".join(x.values()).upper()]
    for key in ("D (średnica)", "L (długość)", "V publikowana", "elektrody"):
        z = [x for x in rows if key in x["wymiar"]][0]["zrodlo"]
        assert "Li 2017 s.8:" in z, key


def test_discrepancy_numbers(k01_run):
    d = k01_run[1]["discrepancy"]
    assert rel(d["delta_rel"], 0.311 / V_REF - 1) <= 1e-9
    assert d["rounding_explains"] is False
    u = 0.005 / math.sqrt(3)
    assert rel(d["U95_rel_V_dims"], 2 * math.sqrt((2 * u / (2 * R)) ** 2 + (u / L) ** 2)) <= 1e-9


def test_B1_missing_unit_blocks(k01_run):
    b = k01_run[1]["bad_cases"]["B1"]
    assert b["blocked"] and "bez jednostki" in b["error"]


def test_B2_one_byte_detected(k01_run):
    out, r = k01_run
    b = r["bad_cases"]["B2"]
    assert b["flagged"] == ["models/LI-CYL/case.json"] and b["original_still_ok"]
    orig = (INPUTS / "models/LI-CYL/case.json").read_bytes()
    bad = (out / "bledne" / "B2_case.json").read_bytes()
    assert len(orig) == len(bad) and sum(x != y for x, y in zip(orig, bad)) == 1
    assert sha256_file(out / "bledne" / "B2_case.json") != read_sums(INPUTS / "SHA256SUMS")["models/LI-CYL/case.json"]


@pytest.mark.parametrize("k", ["B3", "B4"])
def test_B3_B4_blocked(k01_run, k):
    assert k01_run[1]["bad_cases"][k]["blocked"]


def test_export_hashes(k01_run):
    out, r = k01_run
    e = r["export"]
    assert sha256_file(out / e["step"]) == e["sha256"]["step"]
    for h, p in e["msh"].items():
        assert sha256_file(out / p) == e["sha256"][f"msh_h{float(h):g}"]
    assert sha256_file(out / r["image"]) == r["image_sha256"]


def test_model_does_not_read_oracles(tmp_path):
    from arcflash.k01 import run
    opened, active = [], [True]
    sys.addaudithook(lambda ev, args: opened.append(str(args[0])) if active[0] and ev == "open" and args else None)
    try:
        run(INPUTS, tmp_path)
    finally:
        active[0] = False
    assert any("envelope.geo" in o for o in opened)
    assert not [o for o in opened if "technical-oracles" in o]


# ---------- K01.2: pochodzenie z publikacji (S1–S5) ----------
PDF = ROOT / "inputs" / "energies-10-00294.pdf"
PDF_SHA = "449d7ae126071b2b308be1c6c9c0600018668b71bd3bf1d1dddd58de064460a1"


def _norm(t):
    return " ".join(t.replace("ﬁ", "fi").replace("ﬂ", "fl").split())


def test_S1_quotes_verbatim_in_pdf(k01_run):
    import json
    import fitz
    out, r = k01_run
    assert sha256_file(PDF) == PDF_SHA == r["source"]["pdf_sha256"]
    ex = json.loads((ROOT / r["source"]["excerpt"]).read_text(encoding="utf-8"))
    assert sha256_file(ROOT / r["source"]["excerpt"]) == r["source"]["excerpt_sha256"]
    doc = fitz.open(PDF)
    missing = [k for k, c in ex["cytaty"].items() if _norm(c["tekst"]) not in _norm(doc[c["strona"] - 1].get_text())]
    assert missing == [] and len(ex["cytaty"]) >= 10


def test_S1_altered_quote_detected():
    import fitz
    page = _norm(fitz.open(PDF)[7].get_text())
    assert _norm("with a cross-section diameter of 70 cm and a length of 80 cm") in page
    assert _norm("with a cross-section diameter of 71 cm and a length of 80 cm") not in page


def test_S2_card_equals_publication(k01_run):
    s = k01_run[1]["card_vs_source_S2"]
    assert s["all_ok"]
    assert abs(s["D_m"]["publikacja"] - 0.70) <= 1e-12 and abs(s["L_m"]["publikacja"] - 0.80) <= 1e-12
    assert abs(s["electrode_d_m"]["publikacja"] - 0.02) <= 1e-12 and s["V_about_m3"]["publikacja"] == 0.311
    assert 0.1 in [round(g, 12) for g in s["gap_in_published_set"]["publikacja"]]


def test_S2_mismatch_detected():
    from arcflash.cylcase import parse_cyl_case
    from arcflash.source import card_vs_source
    import json
    d = json.loads((INPUTS / "models/LI-CYL/case.json").read_text(encoding="utf-8")); d["diameter_m"] = 0.71
    q = {"D_m": 0.7, "L_m": 0.8, "electrode_d_m": 0.02, "V_about_m3": 0.311, "gaps_m": [0.05, 0.1, 0.15]}
    assert card_vs_source(parse_cyl_case(d), q)["all_ok"] is False


def test_S4_resolution_from_source(k01_run):
    d = k01_run[1]["discrepancy"]
    assert d["dim_resolution_halfwidth_m"] == {"D": 0.005, "L": 0.005}
    assert abs(d["delta_rel"]) <= d["U95_rel_V_dims"]  # reguła ze specyfikacji
    assert "mieści się" in d["ocena"]


@pytest.mark.parametrize("g", [0.05, 0.10, 0.15])
def test_S5_electrode_variant(k01_run, g):
    rows = {round(x["g_m"], 12): x for x in k01_run[1]["electrode_variant_S5"]}
    x = rows[round(g, 12)]
    V_an = math.pi * R ** 2 * L - math.pi * 0.01 ** 2 * (L - g)
    assert rel(x["V_gas_occ_m3"], V_an) <= REL_TOL
    assert x["V_gas_occ_m3"] < V_REF
