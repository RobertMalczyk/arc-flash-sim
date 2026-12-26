"""K02.6 (T27 — diagnoza DEV rejestru pracy AI). Specyfikacja: raporty/K02_6_specyfikacja.md.

Poprawność diagnozy sprawdzam na fixture TECH ze znanymi odpowiedziami (tests/fixtures/T27/oczekiwane.json, zapisane przed kodem).
Na prawdziwym przebiegu sprawdzam tylko niezmienniki — to diagnoza, nie odbiór T27.
"""
import json
from pathlib import Path

import pytest

from arcflash.audyt import audit, classify_session

ROOT = Path(__file__).resolve().parent.parent
FX = ROOT / "tests/fixtures/T27"
EXP = json.loads((FX / "oczekiwane.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def fx():
    return audit(FX / "praca_TECH.jsonl", [FX / "sesja_TECH.jsonl"])


def test_classify_prompts_and_exclusions(fx):
    b = fx["B"]["S-TECH"]
    for k in ("wiadomosci_czlowieka", "polecenia_lokalne", "wywolania", "linie_assistant", "poczatek", "koniec", "modele"):
        assert b[k] == EXP["B"][k], k


def test_tokens_dedup_vs_naive(fx):
    b = fx["B"]["S-TECH"]
    assert b["tokeny_dedup"] == EXP["B"]["tokeny_dedup"] and b["tokeny_naiwne"] == EXP["B"]["tokeny_naiwne"]
    assert b["konflikty_usage"] == 0


def test_times(fx):
    b = fx["B"]["S-TECH"]
    assert b["czas_ai_s"] == EXP["B"]["czas_ai_s"]
    assert b["przerwy_czlowieka_s_gorna_granica"] == EXP["B"]["przerwy_czlowieka_s_gorna_granica"]


@pytest.mark.parametrize("d", ["D1", "D2", "D3", "D4", "D5"])
def test_diagnoses(fx, d):
    for k, v in EXP[d].items():
        got = fx[d][k]
        if k == "niepokryte":
            got = [x["czas"] for x in got]
        assert got == v, (d, k, got, v)


def test_no_conversation_text_in_output(fx):
    s = json.dumps(fx, ensure_ascii=False)
    assert "zrób X" not in s and "ok dalej" not in s and "TECH</ide" not in s


def test_cutoff_drops_later_lines():
    import datetime as dt
    b = classify_session(FX / "sesja_TECH.jsonl", cutoff=dt.datetime(2026, 1, 1, 10, 4, tzinfo=dt.timezone.utc))
    assert len(b["wiadomosci_czlowieka"]) == 1 and b["wywolania"] == 2


# ---- niezmienniki na prawdziwym przebiegu ----
def test_real_invariants(k026_run):
    out, r = k026_run
    assert r["rola"] == "DEV" and r["B"]
    for k, s in r["B"].items():
        assert s["konflikty_usage"] == 0, k
        assert s["tokeny_dedup"]["razem"] <= s["tokeny_naiwne"]["razem"], k
        assert s["wywolania"] <= s["linie_assistant"], k
    for d in ("D1", "D2", "D3", "D4", "D5"):
        assert 0 <= next(v for kk, v in r[d].items() if kk in ("zgodne", "pokryte", "z_tokenami", "w_przedziale")) <= r[d]["n"]
    assert (out / "diagnoza.md").exists() and (out / "praca_ai_migawka.jsonl").exists()
    from arcflash.manifest import sha256_file
    assert r["A"]["sha256"] == sha256_file(out / "praca_ai_migawka.jsonl")
