"""K01.3b — paczka powiernika, kryteria Q1–Q6 (raporty/K01_3_specyfikacja.md). Dane syntetyczne: wyłącznie wpisy rejestru."""
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from arcflash.manifest import sha256_file

ROOT = Path(__file__).resolve().parent.parent
PUB = ROOT / "zrodla" / "rejestr_rodzin.json"


def _mod():
    spec = importlib.util.spec_from_file_location("kontrola_T20", ROOT / "powiernik" / "kontrola_T20.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def _private(tmp, **over):
    fam = {"family_id": "Tanaka", "rodzic": None,
           "publikacje": [{"doi": "10.9999/syntetyczny.test.0042", "tytul": "Syntetyczny tytul rodziny testowej"}],
           "eksperymenty": [{"exp_id": "E3", "rola": "TEST", "strzaly": ["SYN-STRZAL-7781"]}],
           "znaczniki": ["ZNACZNIK-a1b2c3d4e5"]}
    fam.update(over)
    extra = over.pop("_extra", None) if "_extra" in over else None
    d = {"rodziny": [fam] + ([extra] if extra else [])}
    p = tmp / "prywatne.json"; p.write_text(json.dumps(d), encoding="utf-8")
    return p, d


def _project(tmp):
    proj = tmp / "proj"; (proj / "zrodla").mkdir(parents=True)
    shutil.copy(PUB, proj / "zrodla" / "rejestr_rodzin.json")
    (proj / "notatka.txt").write_text("Li 2017 doi 10.3390/en10030294 — CAL/DEV", encoding="utf-8")
    return proj


def test_Q1_clean_pass(tmp_path):
    m = _mod(); proj = _project(tmp_path); p, _ = _private(tmp_path)
    v = m.run(proj / "zrodla/rejestr_rodzin.json", p, proj)
    assert v["werdykt"] == "PASS" and v["n_kolizji"] == 0 and v["trafienia_w_projekcie"] == []
    assert v["n_identyfikatorow_TEST_HOLD_skanowanych"] == 4  # DOI, tytuł, strzał, znacznik


def test_Q2_alias_li_as_test_fail(tmp_path):
    m = _mod(); proj = _project(tmp_path)
    p, _ = _private(tmp_path, publikacje=[{"doi": "https://doi.org/10.3390/EN10030294", "tytul": "Syntetyczny tytul rodziny testowej"}])
    v = m.run(proj / "zrodla/rejestr_rodzin.json", p, proj)
    assert v["n_kolizji"] == 1 and v["werdykt"] == "FAIL"


def test_Q3_planted_identifier_found(tmp_path):
    m = _mod(); proj = _project(tmp_path); p, _ = _private(tmp_path)
    (proj / "runs").mkdir(); (proj / "runs" / "wyciek.csv").write_text("t,p\nSYN-STRZAL-7781,0\n", encoding="utf-8")
    v = m.run(proj / "zrodla/rejestr_rodzin.json", p, proj)
    assert v["trafienia_w_projekcie"] == ["runs/wyciek.csv"] and v["werdykt"] == "FAIL"


def test_Q4_verdict_has_no_private_strings(tmp_path):
    m = _mod(); proj = _project(tmp_path)
    extra = {"family_id": "TajnaRodzinaHOLD", "rodzic": "Li2017", "publikacje": [{"doi": "10.9999/syntetyczny.hold.77"}],
             "eksperymenty": [{"exp_id": "HX-SEKRET-1", "rola": "HOLD", "strzaly": ["SYN-HOLD-5550"]}]}
    p = tmp_path / "prywatne.json"
    d = {"rodziny": [json.loads(json.dumps(_private(tmp_path)[1]["rodziny"][0])), extra]}
    p.write_text(json.dumps(d), encoding="utf-8")
    v = m.run(proj / "zrodla/rejestr_rodzin.json", p, proj)
    assert v["n_kolizji"] == 1  # HOLD-potomek Li2017
    blob = json.dumps(v).lower()
    for s in ("10.9999/syntetyczny", "syntetyczny tytul", "syn-strzal-7781", "znacznik-a1b2c3d4e5",
              "tajnarodzinahold", "hx-sekret-1", "syn-hold-5550"):
        assert s not in blob, s
    assert "PRYWATNA-1" in json.dumps(v)


def test_Q5_partition_copy_identical():
    assert sha256_file(ROOT / "powiernik" / "partition.py") == sha256_file(ROOT / "arcflash" / "partition.py")


def test_Q6_bad_private_file(tmp_path):
    m = _mod(); proj = _project(tmp_path)
    p, _ = _private(tmp_path, eksperymenty=[{"exp_id": "E3", "rola": "TESTX", "strzaly": ["SYN-STRZAL-7781"]}])
    with pytest.raises(Exception):
        m.run(proj / "zrodla/rejestr_rodzin.json", p, proj)
    p2 = tmp_path / "wzor.json"; shutil.copy(ROOT / "powiernik" / "prywatne_rodziny.WZOR.json", p2)
    with pytest.raises(ValueError, match="niewypełnionych"):
        m.run(proj / "zrodla/rejestr_rodzin.json", p2, proj)


def test_Q_template_has_no_real_identifiers():
    t = (ROOT / "powiernik" / "prywatne_rodziny.WZOR.json").read_text(encoding="utf-8")
    assert "10." not in t  # żadnego DOI we wzorze
