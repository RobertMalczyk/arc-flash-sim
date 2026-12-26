"""K00 — kryteria zamrożone w raporty/K00_specyfikacja.md przed pierwszym przebiegiem."""
from pathlib import Path

import numpy as np
import pytest

from arcflash.case import CaseError, parse_box_case
from arcflash.manifest import read_sums, sha256_file, verify
from arcflash.power import PowerError, energy_J, load_power_csv

ROOT = Path(__file__).resolve().parent.parent
INPUTS = ROOT / "inputs" / "startowe"
REL_TOL = 1e-6          # V, A, E — próg techniczny K00
N_TOL = 1e-9            # n·(+x) ≥ 1 − N_TOL
NAMES = {"panel_x_max", "sciana_x_min", "sciana_y_min", "sciana_y_max", "sciana_z_min", "sciana_z_max"}


def rel(a, b):
    return abs(a - b) / abs(b)


# ---------- T01: manifest i pochodzenie ----------
def test_T01_package_manifest_all_ok():
    # Pełna paczka (6 plików, w tym wzorce) — sprawdzana w warstwie testowej, nie przez model.
    checks = verify(INPUTS, read_sums(INPUTS / "SHA256SUMS"))
    assert len(checks) == 6 and all(c.ok for c in checks)


def test_T01_model_inputs_manifest_ok(k00_run):
    _, r = k00_run
    m = r["manifest"]
    assert m["n"] == 2 and m["n_ok"] == 2
    assert {f["file"] for f in m["files"]} == {"models/REF-BOX/case.json", "models/REF-BOX/power.csv"}


def test_T01_one_byte_change_detected(k00_run):
    out, r = k00_run
    b = r["bad_case"]
    assert b["flagged"] == ["models/REF-BOX/power.csv"]
    assert b["original_still_ok"] is True
    # niezależnie: kopia różni się od oryginału dokładnie jednym bajtem i ma inny skrót
    orig = (INPUTS / b["file"]).read_bytes()
    bad = (out / b["copy"]).read_bytes()
    assert len(orig) == len(bad) and sum(x != y for x, y in zip(orig, bad)) == 1
    assert sha256_file(out / b["copy"]) != read_sums(INPUTS / "SHA256SUMS")[b["file"]]


def test_T01_manifest_unit_single_byte(tmp_path):
    f = tmp_path / "a.txt"; f.write_bytes(b"abc")
    sums = {"a.txt": sha256_file(f)}
    assert all(c.ok for c in verify(tmp_path, sums))
    f.write_bytes(b"abd")
    assert not verify(tmp_path, sums)[0].ok


def test_T01_export_evidence_hashes_match(k00_run):
    out, r = k00_run
    for k, h in r["export"]["sha256"].items():
        assert sha256_file(out / r["export"][k]) == h


def test_model_does_not_read_oracles(k00_run, tmp_path):
    """Rejestruje faktyczne otwarcia plików (audit hook) podczas pełnego przebiegu modelu."""
    import sys
    from arcflash.k00 import run
    _, r = k00_run
    assert all("reference" not in f for f in r["case"]["files_read"])
    opened, active = [], [True]
    sys.addaudithook(lambda ev, args: opened.append(str(args[0])) if active[0] and ev == "open" and args else None)
    try:
        run(INPUTS, "models/REF-BOX/case.json", tmp_path)
    finally:
        active[0] = False
    assert any("case.json" in o for o in opened)          # hook działa
    assert not [o for o in opened if "technical-oracles" in o]


# ---------- T36: geometria z karty, odczyt z eksportu ----------
@pytest.mark.parametrize("path", ["readback_A_step", "readback_B_msh"])
def test_T36_volume_from_export(k00_run, oracles, path):
    _, r = k00_run
    assert rel(r[path]["V_m3"], oracles["REF-BOX"]["V_m3"]) <= REL_TOL


@pytest.mark.parametrize("path", ["readback_A_step", "readback_B_msh"])
def test_T36_panel_area_from_export(k00_run, oracles, path):
    _, r = k00_run
    assert rel(r[path]["A_panel_m2"], oracles["REF-BOX"]["A_m2"]) <= REL_TOL


def test_T36_panel_normal_plus_x(k00_run):
    _, r = k00_run
    n = np.array(r["readback_B_msh"]["n_panel"])
    assert n @ np.array([1.0, 0, 0]) >= 1 - N_TOL
    assert np.allclose(n, r["case"]["panel_normal_card"], atol=N_TOL)  # zgodność z deklaracją karty


def test_T36_names_unique_and_complete(k00_run):
    _, r = k00_run
    b = r["readback_B_msh"]
    assert set(b["groups_2d"]) == NAMES and len(b["groups_2d"]) == len(NAMES)
    assert b["groups_3d"] == ["gaz"]


def test_T36_missing_unit_blocks_export(tmp_path):
    card = {"case_id": "BEZ-JEDN", "dimensions": {"x": 0.5, "y": 0.5, "z": 0.4}, "origin_m": [0, 0, 0],
            "panel": {"face": "x_max", "normal": [1, 0, 0]}}
    with pytest.raises(CaseError, match="bez jednostki"):
        parse_box_case(card)
    assert list(tmp_path.iterdir()) == []  # nic nie wyeksportowano


def test_T36_synthetic_1x05x04_with_frame_shift(tmp_path):
    from arcflash.geometry import build_and_export
    from arcflash.readback import parse_msh22, surface_metrics
    card = {"case_id": "SYN-1x05x04", "dimensions_m": {"x": 1.0, "y": 0.5, "z": 0.4}, "origin_m": [0, 0, 0],
            "panel": {"face": "x_max", "normal": [1, 0, 0]}}
    exp = build_and_export(parse_box_case(card), tmp_path, frame_shift_m=(0.1, 0.0, 0.0))
    m = parse_msh22(exp["msh"])
    assert rel(surface_metrics(m, "panel_x_max")["V_m3"], 0.2) <= 1e-3      # ≤0,1%
    # narożniki: rachunek niezależny (0,1; 0; 0) i (1,1; 0,5; 0,4)
    assert np.max(np.abs(m["X"].min(axis=0) - [0.1, 0, 0])) <= 1e-6
    assert np.max(np.abs(m["X"].max(axis=0) - [1.1, 0.5, 0.4])) <= 1e-6


def test_T36_rigid_transform_rotation():
    from arcflash.geometry import rigid_transform
    Rz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    p = rigid_transform(np.array([[1.0, 0, 0], [0, 0.5, 0.4]]), Rz, [0.1, 0, 0])
    assert np.max(np.abs(p - [[0.1, 1.0, 0], [-0.4, 0, 0.4]])) <= 1e-6
    with pytest.raises(ValueError):
        rigid_transform(np.zeros((1, 3)), np.diag([1, 1, -1.0]), [0, 0, 0])  # odbicie odrzucone


# ---------- Energia (wejście Replay, zakres K00) ----------
def test_energy_100J(k00_run, oracles):
    _, r = k00_run
    assert rel(r["energy"]["E_J"], oracles["REF-BOX"]["E_arc_J"]) <= REL_TOL


def test_energy_no_extrapolation():
    t, p = load_power_csv(INPUTS / "models/REF-BOX/power.csv")
    with pytest.raises(PowerError):
        energy_J(t, p, 0.0, 0.2)


def test_power_header_requires_units(tmp_path):
    f = tmp_path / "p.csv"; f.write_text("t,P\n0,1\n1,1\n", encoding="utf-8")
    with pytest.raises(PowerError):
        load_power_csv(f)
