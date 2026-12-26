"""K02.4 (T53 AI Experiment Monitor). Kryteria: raporty/K02_4_specyfikacja.md (A1–A9).

Próg T53 (Katalog): dokładne liczniki, koszt znany ±1%, 0 duplikatów i 0 nieoznaczonych braków.
Wzorzec: tests/fixtures/T53_dziennik_operatora.json (zapisany ręcznie, niezależnie od monitora).
"""
import json
from pathlib import Path

import pytest

from arcflash.manifest import sha256_file
from arcflash.monitor import MonitorRefused, account

ROOT = Path(__file__).resolve().parent.parent
LOG = json.loads((ROOT / "tests/fixtures/T53_dziennik_operatora.json").read_text(encoding="utf-8"))
FIX = ROOT / "inputs/fixture_TECH/T53"
OK = ("M1_baza", "M2_bez_stawki_CPU", "M3_stawka_CPU_0")
KEYS = ("tokeny", "tokeny_wej", "tokeny_wyj", "zdarzenia_unikalne", "duplikaty_usuniete", "interwencje",
        "minuty_czlowieka", "core_h", "czas_ai_s")


def _rec(run, t):
    return run[1]["rozliczenia"][t]


def _close(got, exp):
    if exp == "nieustalony":
        return got == "nieustalony"
    if exp == 0:
        return got == 0 and not isinstance(got, str)
    return isinstance(got, (int, float)) and abs(got - exp) / abs(exp) <= 0.01


@pytest.mark.parametrize("t", OK)
def test_A1_counters_exact(k024_run, t):
    l = _rec(k024_run, t)["liczniki"]
    assert {k: l[k] for k in KEYS} == {k: LOG["liczniki"][k] for k in KEYS}


@pytest.mark.parametrize("t", OK)
def test_A2_costs_vs_operator_log(k024_run, t):
    c = _rec(k024_run, t)["koszt"]
    exp = LOG["koszty_XTS"][t[:2]]
    for k, v in exp.items():
        assert _close(c[k], v), (k, c[k], v)


@pytest.mark.parametrize("t", OK)
def test_A3_no_duplicates(k024_run, t):
    l = _rec(k024_run, t)["liczniki"]
    assert l["duplikaty_id"] == ["E1"] and l["zdarzenia_wejscie"] - l["duplikaty_usuniete"] == l["zdarzenia_unikalne"]


def test_A4_missing_rate_vs_zero_rate(k024_run):
    m2, m3 = _rec(k024_run, "M2_bez_stawki_CPU"), _rec(k024_run, "M3_stawka_CPU_0")
    assert m2["liczniki"]["core_h"] == 2 and m2["koszt"]["cpu"] == "nieustalony" and m2["koszt"]["cpu_status"] != "znany"
    assert any(b["pole"] == "koszt.cpu" for b in m2["braki"])
    assert m3["koszt"]["cpu"] == 0 and not isinstance(m3["koszt"]["cpu"], str) and m3["koszt"]["cpu_status"] == "znany"
    assert m3["braki"] == []


@pytest.mark.parametrize("t", OK)
def test_A5_no_unmarked_gaps(k024_run, t):
    r = _rec(k024_run, t)
    assert r["nieoznaczone_braki"] == []
    marked = {b["pole"] for b in r["braki"]}
    for k, v in r["koszt"].items():  # niezależnie od unmarked_gaps
        if v is None or v == "nieustalony":
            assert f"koszt.{k}" in marked, k


def test_A6_conflict_refused(k024_run):
    r = _rec(k024_run, "M4_konflikt")
    assert r["odmowa"]["kod"] == "KONFLIKT_EVENT_ID" and "liczniki" not in r


@pytest.mark.parametrize("t", OK)
def test_A7_provenance(k024_run, t):
    r = _rec(k024_run, t)
    v = {"M1": "v1", "M2": "v2", "M3": "v3"}[t[:2]]
    assert r["run_id"].startswith(t) and r["sesja"] and r["waluta"] == "XTS"
    assert r["taryfa"]["wersja"] == v and r["taryfa"]["sha256"] == sha256_file(FIX / f"TK-{v}.json")
    assert r["taryfa"]["techniczna"] is True


def test_A8_table_for_M19(k024_run):
    out = k024_run[0]
    txt = (out / "koszty.md").read_text(encoding="utf-8")
    assert sum(txt.count(f"| {t} |") for t in OK) == 3 and "XTS" in txt


def test_runs_complete_and_record(k024_run):
    from arcflash.runmgr import RunManager
    out, r = k024_run
    mgr = RunManager(out / "proby")
    assert len(mgr.completed()) == 4
    assert r["spec"]["sha256"] == sha256_file(ROOT / r["spec"]["file"]) and r["techniczny"] is True


def test_live_recheck(tmp_path):
    """Niezależne wywołanie monitora z plików (nie z results.json) i konflikt w locie."""
    r = account(FIX / "zdarzenia.jsonl", FIX / "TK-v1.json", "x", "s")
    assert r["liczniki"]["tokeny"] == 200 and abs(r["koszt"]["razem"] - 2.32) <= 0.0232
    with pytest.raises(MonitorRefused) as e:
        account(FIX / "zdarzenia_konflikt.jsonl", FIX / "TK-v1.json", "x", "s")
    assert e.value.kod == "KONFLIKT_EVENT_ID"
