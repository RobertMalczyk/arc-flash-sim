"""K02.1 (T34 Case & Run Manager). Kryteria: raporty/K02_1_specyfikacja.md (R1–R7).

Próg T34 (Katalog): 4 różne run_id, 1 hash wejść, 0 częściowych artefaktów w indeksie ukończonych.
"""
import json
from pathlib import Path

import pytest

from arcflash.manifest import sha256_file
from arcflash.runmgr import RunManager, RunRefused, input_hash

ROOT = Path(__file__).resolve().parents[1]


def test_R1_two_clean_starts(k021_run, oracles):
    r = k021_run[1]
    b1, b2 = r["biegi"]["b1"], r["biegi"]["b2"]
    assert b1["kod_wyjscia"] == b2["kod_wyjscia"] == 0
    assert b1["run_id"] != b2["run_id"]
    assert r["hash_wejsc"][b1["run_id"]] == r["hash_wejsc"][b2["run_id"]]
    e1, e2 = (r["bramka_raportu"][b["run_id"]]["E_J"] for b in (b1, b2))
    assert abs(e1 - e2) / e1 <= 1e-12
    assert abs(e1 - oracles["REF-BOX"]["E_arc_J"]) / oracles["REF-BOX"]["E_arc_J"] <= 1e-6


def test_R2_killed_run_excluded(k021_run):
    out, r = k021_run
    b3 = r["biegi"]["b3_przerwany"]
    assert b3["znacznik"] == "KROK1" and b3["kod_wyjscia"] != 0
    assert "energia.json" in b3["pliki_po"] and "COMPLETE.json" not in b3["pliki_po"]  # plik częściowy jest
    assert (out / "proby" / b3["run_id"] / "energia.json").exists()
    assert b3["run_id"] not in r["ukonczone"]
    assert r["bramka_raportu"][b3["run_id"]]["decyzja"] == "ODMOWA"
    assert [h["status"] for h in r["indeks"] if h["run_id"] == b3["run_id"]] == ["START"]


def test_R3_resume_has_parent(k021_run):
    r = k021_run[1]
    b3, b4 = r["biegi"]["b3_przerwany"]["run_id"], r["biegi"]["b4_ponowienie"]["run_id"]
    assert r["rodzic"][b4] == b3 and r["biegi"]["b4_ponowienie"]["kod_wyjscia"] == 0
    assert r["rodzic"][r["biegi"]["b1"]["run_id"]] is None and r["rodzic"][r["biegi"]["b2"]["run_id"]] is None
    assert b4 in r["ukonczone"] and r["hash_wejsc"][b4] == r["hash_wejsc"][b3]


def test_R4_threshold_T34(k021_run):
    r = k021_run[1]
    ids = r["run_ids"]
    assert len(set(ids)) == 4 and len(set(r["hash_wejsc"].values())) == 1
    b = r["biegi"]
    assert sorted(r["ukonczone"]) == sorted([b["b1"]["run_id"], b["b2"]["run_id"], b["b4_ponowienie"]["run_id"]])
    partial_in_done = [i for i in r["ukonczone"] if not r["weryfikacja"][i]["ok"]]
    assert partial_in_done == [] and b["b3_przerwany"]["run_id"] not in r["ukonczone"]


def test_R4_independent_recheck_on_disk(k021_run):
    """Niezależny odczyt z dysku (nie z results.json): indeks i katalogi prób."""
    out, r = k021_run
    m = RunManager(out / "proby")
    dirs = sorted(p.name for p in (out / "proby").iterdir() if p.is_dir())
    assert dirs == sorted(r["run_ids"])
    assert sorted(m.completed()) == sorted(r["ukonczone"])
    for i in m.completed():
        done = json.loads((out / "proby" / i / "COMPLETE.json").read_text(encoding="utf-8"))
        assert set(done["artefakty"]) == {"energia.json", "podsumowanie.json"}


def test_R5_history_preserved(k021_run):
    out, r = k021_run
    hist = r["indeks"]
    on_disk = [json.loads(l) for l in (out / "proby" / "index.jsonl").read_text(encoding="utf-8").splitlines()]
    assert on_disk == hist and len(hist) == 7  # 4×START + 3×UKONCZONY
    assert (out / "proby" / r["biegi"]["b3_przerwany"]["run_id"]).is_dir()


def test_R6_negatives(k021_run):
    n = k021_run[1]["R6"]
    assert n["zmieniony_bajt"]["decyzja"] == "ODMOWA" and "niezgodny" in n["zmieniony_bajt"]["powod"]
    assert n["plik_dopisany"]["decyzja"] == "ODMOWA" and "spoza listy" in n["plik_dopisany"]["powod"]
    assert n["zmieniona_konfiguracja"]["rozne"]


def test_R6_unit_refusals(tmp_path):
    from arcflash.k02_1 import CONFIG, FILES, job
    m = RunManager(tmp_path)
    with pytest.raises(RunRefused):
        m.start("X", FILES, CONFIG, parent="nie-istnieje")
    rid = job(tmp_path)
    assert m.open_for_report(rid)["complete"]["podsumowanie"]["E_J"] > 0
    (tmp_path / rid / "COMPLETE.json").unlink()
    with pytest.raises(RunRefused):
        m.open_for_report(rid)


def test_input_hash_order_independent():
    from arcflash.k02_1 import CONFIG, FILES
    rev = dict(reversed(list(FILES.items())))
    assert input_hash(FILES, CONFIG)[0] == input_hash(rev, dict(reversed(list(CONFIG.items()))))[0]


def test_run_record(k021_run):
    out, r = k021_run
    assert r["spec"]["sha256"] == sha256_file(ROOT / r["spec"]["file"])
    assert len(r["code_sha256"]) == 64 and "arcflash.k02_1" in r["command"]
    assert not (out / "kopia_R6").exists()
