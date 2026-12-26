"""K01.3 — kryteria P1–P7 zamrożone w raporty/K01_3_specyfikacja.md (T20, strona agenta budującego)."""
import json
from pathlib import Path

import pytest

from arcflash.manifest import sha256_file
from arcflash.partition import AccessDenied, DevLoader, RegistryError, check_partition, load_registry, validate

ROOT = Path(__file__).resolve().parent.parent
REG = ROOT / "zrodla" / "rejestr_rodzin.json"


def test_spec_and_registry_hashes(k013_run):
    out, r = k013_run
    assert r["spec"]["sha256"] == sha256_file(ROOT / "raporty" / "K01_3_specyfikacja.md")
    assert r["registry"]["sha256"] == sha256_file(out / "rejestr_rodzin.snapshot.json")


def test_P1_real_registry_no_collision(k013_run):
    c = k013_run[1]["P1_partition"]
    assert c["n_kolizji"] == 0 and c["kolizje"] == []
    shared = {x["korzen"]: x["role"] for x in c["wspolna_rodzina_CAL_DEV"]}
    assert shared == {"Li2017": {"E1": "CAL", "E2": "DEV"}}  # DEV E2 dzieli rodzinę z CAL E1


def test_P1_roles_from_project_materials():
    reg = load_registry(REG)
    role = {e["exp_id"]: (f["family_id"], e["rola"]) for f in reg["rodziny"] for e in f["eksperymenty"]}
    assert role["E1"] == ("Li2017", "CAL") and role["E2"] == ("Li2017", "DEV")
    assert role["E3"] == ("Tanaka", "TEST") and role["HOLD"][1] == "HOLD"
    assert all(role[k][1] == "NIEPRZYPISANA" for k in ("E5", "E8", "N3"))


@pytest.mark.parametrize("k", ["P2_alias_doi", "P2b_alias_rodzic", "P3_podwojna_rodzina"])
def test_P2_P3_collision_detected(k013_run, k):
    assert k013_run[1]["fixtures"][k]["n_kolizji"] == 1


def test_P4_canary_zero_reads(k013_run):
    c = k013_run[1]["P4_P5_canary"]
    assert c["odczyty_udane"] == 0
    assert all(v["decyzja"] == "ODMOWA" and v["bajty"] == 0 for v in c["proby"].values())
    assert [d["decyzja"] for d in c["dziennik"]].count("ODMOWA") == 5
    assert c["skan_obszaru_budowy"]["trafienia"] == []


def test_P4_canary_not_written_to_results(k013_run):
    out, r = k013_run
    assert "CANARY-" not in (out / "results.json").read_text(encoding="utf-8")
    assert len(r["P4_P5_canary"]["token_sha256"]) == 64


def test_P5_default_closed_unknown_and_unassigned(tmp_path):
    reg = load_registry(REG)
    (tmp_path / "x.txt").write_text("x")
    ld = DevLoader(reg, store=tmp_path)
    for exp in ("E5", "N3", "E4", "BRAK"):
        with pytest.raises(AccessDenied):
            ld.open(exp, "x.txt")
    assert ld.reads == 0


def test_P5_positive_control_dev_read_allowed(tmp_path):
    """Kontrola dodatnia: bramka przepuszcza CAL/DEV znanej rodziny (inaczej 0 odczytów nic nie znaczy)."""
    reg = load_registry(REG)
    (tmp_path / "karta.txt").write_text("karta E1")
    ld = DevLoader(reg, store=tmp_path)
    assert ld.open("E1", "karta.txt") == b"karta E1" and ld.reads == 1
    with pytest.raises(AccessDenied):
        ld.open("E2", "../poza.txt")


def test_P6_doi_alias(k013_run):
    assert k013_run[1]["fixtures"]["P6_norm_doi"]["rowne"] is True


def test_P7_registry_hygiene(k013_run):
    h = k013_run[1]["P7_hygiene"]
    assert h["tanaka_publikacje"] == "U_POWIERNIKA" and h["tanaka_strzaly"] == ["U_POWIERNIKA"]
    assert h["wzorce_wartosci_pomiarowych"] == []


def test_registry_validation_rejects_bad_entries():
    reg = json.loads(REG.read_text(encoding="utf-8"))
    bad = json.loads(json.dumps(reg)); bad["rodziny"][0]["eksperymenty"][0]["rola"] = "CALX"
    with pytest.raises(RegistryError):
        validate(bad)
    bad = json.loads(json.dumps(reg)); bad["rodziny"][1]["eksperymenty"][0]["exp_id"] = "E1"
    with pytest.raises(RegistryError):
        validate(bad)
    bad = json.loads(json.dumps(reg)); bad["rodziny"][0]["rodzic"] = "NIE-MA"
    with pytest.raises(RegistryError):
        validate(bad)
