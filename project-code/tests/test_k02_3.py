"""K02.3 (T50 Verification Framework). Kryteria: raporty/K02_3_specyfikacja.md (V1–V6).

Próg T50 (Katalog): 4/4 zgodne statusy dla próbek; 0 fałszywych PASS, jeśli regresja lub dowód są niepełne.
"""
import json
import shutil
from pathlib import Path

import pytest

from arcflash.manifest import sha256_file
from arcflash.verify import verdict

ROOT = Path(__file__).resolve().parents[1]
EXPECT = {"S1_poprawny": "PASS", "S2_roznica_5J": "FAIL", "S3_brak_wyniku": "BLOCKED", "S4_awaria_solvera": "FAIL",
          "S5_wymiana_granica": "PASS", "S6_ukryta_wymiana": "FAIL", "S7_regresja_niepelna": "BLOCKED",
          "S8_regresja_z_bledem": "FAIL", "S9_dowod_niepelny": "BLOCKED"}
CATALOG = ("S1_poprawny", "S2_roznica_5J", "S3_brak_wyniku", "S4_awaria_solvera")


def test_V1_catalog_4_of_4(k023_run):
    w = k023_run[1]["werdykty"]
    got = {k: w[k]["status"] for k in CATALOG}
    assert got == {k: EXPECT[k] for k in CATALOG}
    assert k023_run[1]["V1_katalog"] == {"zgodne": 4, "n": 4}


def test_V2_additional(k023_run):
    w = k023_run[1]["werdykty"]
    assert {k: v["status"] for k, v in w.items()} == EXPECT


def test_V3_no_false_pass(k023_run):
    w = k023_run[1]["werdykty"]
    assert k023_run[1]["V3_falszywe_PASS"] == []
    assert [k for k, v in w.items() if v["status"] == "PASS"] == ["S1_poprawny", "S5_wymiana_granica"]


def test_V3_exit0_with_5pct_is_fail(k023_run):
    v = k023_run[1]["werdykty"]["S2_roznica_5J"]
    b = v["bilans"]
    assert b["bilans_zgloszony_przez_solver"] == 0.0 and v["status"] == "FAIL"
    assert abs(b["blad_wzgl"] - 0.05) <= 1e-9 and "5.00%" in v["powod"]


def test_V4_verdict_fields(k023_run):
    for k, v in k023_run[1]["werdykty"].items():
        assert v["test"] == "T50" and v["run_id"].startswith(k) and v["limit"] == 0.02, k
        assert v["dowod"]["pliki"] and "regresja" in v["dowod"], k
        if v["status"] == "BLOCKED":
            assert v.get("odblokowanie"), k


def test_V5_independent_integral(k023_run, oracles):
    w = k023_run[1]["werdykty"]
    E = oracles["REF-BOX"]["E_arc_J"]
    for k in ("S1_poprawny", "S2_roznica_5J", "S5_wymiana_granica", "S6_ukryta_wymiana"):
        assert abs(w[k]["bilans"]["E_wej_J"] - E) / E <= 1e-9
    assert abs(w["S5_wymiana_granica"]["bilans"]["E_granice_J"] - 20.0) <= 1e-9
    assert abs(w["S6_ukryta_wymiana"]["bilans"]["blad_wzgl"] - 0.20) <= 1e-9
    assert abs(w["S1_poprawny"]["bilans"]["dU_J"] - 100.0) <= 1e-9


def test_V5_samples_on_disk_are_technical(k023_run):
    out = k023_run[0]
    for d in (out / "probki").iterdir():
        if d.is_dir():
            assert json.loads((d / "wyniki.json").read_text(encoding="utf-8"))["techniczny"] is True


def test_gate_recheck_on_disk(k023_run, tmp_path):
    """Niezależne ponowienie werdyktów z dysku + zmiana pliku mocy po fakcie → BLOCKED."""
    out, r = k023_run
    power = ROOT / "inputs/startowe/models/REF-BOX/power.csv"
    d = out / "probki" / r["werdykty"]["S1_poprawny"]["run_id"]
    v = verdict("T50", d, power, out / "regresja_fixture" / "ok.txt", [d / "wyniki.json"])
    assert v["status"] == "PASS"
    bad = tmp_path / "power.csv"
    shutil.copyfile(power, bad)
    bad.write_text(bad.read_text(encoding="utf-8").replace("0.1,1000", "0.1,1001"), encoding="utf-8")
    assert verdict("T50", d, bad, out / "regresja_fixture" / "ok.txt", [d / "wyniki.json"])["status"] == "BLOCKED"


def test_run_record(k023_run):
    out, r = k023_run
    assert r["spec"]["sha256"] == sha256_file(ROOT / r["spec"]["file"])
    assert (out / "werdykty.md").exists() and len(r["code_sha256"]) == 64
