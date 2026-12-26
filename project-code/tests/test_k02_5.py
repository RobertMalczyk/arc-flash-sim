"""K02.5 (T18 Odrzucenie złych danych, P1). Kryteria: raporty/K02_5_specyfikacja.md (B1–B5).

Próg T18 (Katalog): 8/8 właściwych odrzuceń. Przed startem brak wejścia = BLOCKED; błędne wyliczenie po starcie = FAIL.
Oczekiwania poniżej wpisane niezależnie od arcflash/k02_5.py (ze specyfikacji).
"""
import json
from pathlib import Path

import pytest

from arcflash.manifest import sha256_file
from arcflash.preflight import check_case

ROOT = Path(__file__).resolve().parent.parent
EXPECT = {  # bieg: (kod, status, etap)
    "U1_jednostka": ("E_JEDNOSTKA", "BLOCKED", "przed_startem"),
    "U2_material": ("E_MATERIAL", "BLOCKED", "przed_startem"),
    "U3_BC": ("E_BC_SPRZECZNE", "BLOCKED", "przed_startem"),
    "U4_brak_Pt": ("E_BRAK_PT", "BLOCKED", "przed_startem"),
    "U5_energia": ("E_BILANS", "FAIL", "po_starcie"),
    "U7_sonda": ("E_SONDA_POZA_DOMENA", "BLOCKED", "przed_startem"),
    "U8_solver": ("E_SOLVER", "FAIL", "po_starcie"),
}
ORIG = {"models/REF-BOX/case.json": ROOT / "inputs/startowe/models/REF-BOX/case.json",
        "models/REF-BOX/power.csv": ROOT / "inputs/startowe/models/REF-BOX/power.csv"}


@pytest.mark.parametrize("bid", sorted(EXPECT))
def test_B1_right_cause_and_status(k025_run, bid):
    r = k025_run[1]["biegi"][bid]
    kod, st, etap = EXPECT[bid]
    assert r["kody"] == [kod] and r["status"] == st and r["etap"] == etap


@pytest.mark.parametrize("bid", sorted(EXPECT))
def test_B2_success_path_cut(k025_run, bid):
    out, res = k025_run
    r = res["biegi"][bid]
    d = out / "biegi" / bid
    assert r["opublikowane"] == [] and not any((d / "opublikowane").iterdir())
    if r["status"] == "BLOCKED":
        assert r["start_solvera"] is False and not (d / "przebieg").exists()
    else:
        assert r["werdykt"]["status"] == "FAIL" and r["werdykt"]["test"] == "T18"


@pytest.mark.parametrize("bid", sorted(EXPECT) + ["K0_kontrola"])
def test_B3_manifest(k025_run, bid):
    out, res = k025_run
    r = res["biegi"][bid]
    m = r["manifest"]
    assert m["oryginaly"] == {k: sha256_file(p) for k, p in ORIG.items()}
    inp = out / "biegi" / bid / "wejscia"
    assert m["wejscia"] == {p.name: sha256_file(p) for p in sorted(inp.iterdir())}
    assert r["usterka"] and "status" in r and "kody" in r
    assert (out / "biegi" / bid / ("werdykt.json" if r["status"] == "PASS" else "odrzucenie.json")).exists()


def test_B3_each_run_has_exactly_one_defect(k025_run):
    """Kopia wejść różni się od oryginału tylko tam, gdzie usterka (K0: tylko dodana sonda wewnątrz)."""
    out, res = k025_run
    orig = json.loads(ORIG["models/REF-BOX/case.json"].read_text(encoding="utf-8"))
    changed = {}
    for bid in res["biegi"]:
        inp = out / "biegi" / bid / "wejscia"
        c = json.loads((inp / "case.json").read_text(encoding="utf-8"))
        keys = {k for k in set(c) | set(orig) if c.get(k) != orig.get(k)}
        pt = "brak" if not (inp / "power.csv").exists() else (
            "zmieniony" if sha256_file(inp / "power.csv") != sha256_file(ORIG["models/REF-BOX/power.csv"]) else "ok")
        changed[bid] = (sorted(keys), pt)
    assert changed == {"K0_kontrola": (["probes"], "ok"), "U1_jednostka": ([], "zmieniony"), "U2_material": (["fluid"], "ok"),
                       "U3_BC": (["faces_bc"], "ok"), "U4_brak_Pt": ([], "brak"), "U5_energia": ([], "ok"),
                       "U7_sonda": (["probes"], "ok"), "U8_solver": ([], "ok")}


def test_B4_positive_control(k025_run):
    out, res = k025_run
    r = res["biegi"]["K0_kontrola"]
    assert r["preflight"] == [] and r["status"] == "PASS" and r["opublikowane"] == ["wyniki.json"]
    b = r["werdykt"]["bilans"]
    assert abs(b["E_wej_J"] - 100.0) <= 1e-9 and abs(b["dU_J"] - 50.0) <= 1e-9 and abs(b["E_granice_J"] - 50.0) <= 1e-9


def test_U5_balance_value(k025_run):
    b = k025_run[1]["biegi"]["U5_energia"]["werdykt"]["bilans"]
    assert abs(b["blad_wzgl"] - 0.10) <= 1e-9 and abs(b["reszta_J"] + 10.0) <= 1e-9


def test_U6_not_faked(k025_run):
    out, res = k025_run
    u6 = res["niezbudowane"]["U6_tagi_siatek"]
    assert u6["zbudowana"] is False and u6["status"] == "BLOCKED" and u6["odblokowanie"]
    assert "U6_tagi_siatek" not in res["biegi"] and not (out / "biegi" / "U6_tagi_siatek").exists()


def test_T18_assessment(k025_run):
    s = k025_run[1]["podsumowanie"]
    assert s["zbudowane"] == 7 and s["wlasciwe_odrzucenia"] == 7 and s["wymagane"] == 8 and s["kontrola_dodatnia"] is True
    assert s["ocena_T18"] == "BLOCKED"  # 7/8: próg 8/8 nierozstrzygnięty, nie PASS


def test_preflight_live_on_original():
    """Oryginalna karta REF-BOX przechodzi kontrolę bez kodów (oryginały nienaruszone)."""
    assert check_case(ORIG["models/REF-BOX/case.json"]) == []


def test_run_record(k025_run):
    out, r = k025_run
    assert r["spec"]["sha256"] == sha256_file(ROOT / r["spec"]["file"]) and (out / "odrzucenia.md").exists()
