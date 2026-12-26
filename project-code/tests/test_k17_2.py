"""Testy K17.2 (C4): końcowe wydanie raportu wyników. Spec. raporty/K17_1_specyfikacja.md §8.

Opcja --k172-run-dir: zapisany przebieg; bez opcji świeży (dev). Statusy wierszy czytane tu wprost z macierzy, liczby o pracy AI z praca_ai.json.
"""
import collections
import hashlib
import json
import re
from pathlib import Path

import openpyxl
import pytest

from arcflash import k14_4, k17_2 as M

ROOT = Path(__file__).resolve().parents[1]
PLIKI = {"raport.json", "raport.md", "raport.html", "wiersze.csv", "wielkosci.csv", "t28_probki.json"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(scope="session")
def konf():
    return json.loads((ROOT / "inputs/przypadki/C4/raport_C4.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def rap(k172_run):
    return json.loads((k172_run[0] / "raport.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def mac(konf):
    assert sha(ROOT / konf["macierz"]) == konf["macierz_sha256"]
    ws = openpyxl.load_workbook(ROOT / konf["macierz"], read_only=True)["Odbiory"]
    return {i: r for i, r in enumerate(ws.iter_rows(values_only=True), 1) if i >= 6 and r[1]}


def test_przebieg(k172_run):
    out, r = k172_run
    assert r["status"] == "PASS" and all(r["kontrole"].values()) and set(r["kontrole"]) == {"T52", "T28", "rowne_bajtowo", "bilans", "bez_PLAN"}
    assert r["niezgodnosci"] == [] and set(r["X"].values()) == {"PASS"} and len(r["X"]) == 14
    assert set(r["pliki_sha256"]) == PLIKI and {n: sha(out / n) for n in PLIKI} == r["pliki_sha256"]


def test_dwa_wydania_bajtowo_rowne(k172_run):
    out, r = k172_run
    a, b = (out / w for w in r["wydania"])
    assert a != b and all((a / n).read_bytes() == (b / n).read_bytes() == (out / n).read_bytes() for n in PLIKI)
    s = [json.loads((x / "results.json").read_text(encoding="utf-8")) for x in (a, b)]
    assert s[0]["run_id"] != s[1]["run_id"] and [x["T52"]["status"] for x in s] == [x["T28"]["status"] for x in s] == ["PASS", "PASS"]


def test_statusy_z_macierzy(rap, mac):
    """Macierz jest już zamknięta: każdy status raportu = status w macierzy, bez wierszy PLAN."""
    assert [w["nr"] for w in rap["wiersze"]] == list(mac)
    assert all(w["status"] == mac[w["nr"]][5] for w in rap["wiersze"])
    b = collections.Counter(r[5] for r in mac.values())
    assert b == {"PASS": 138, "FAIL": 5, "BLOCKED": 27} and rap["bilans"]["po"] == rap["bilans"]["przed"] == dict(b)
    assert [mac[n][5] for n in (87, 89, 90, 91, 92)] == ["PASS", "BLOCKED", "PASS", "PASS", "PASS"]
    w89 = next(w for w in rap["wiersze"] if w["nr"] == 89)
    assert w89["klasa"] == "brak_danych" and w89["przyczyna"] and w89["odblokowanie"]


def test_regresja_ostatnia(k172_run, konf):
    t = k172_run[1]["T28_regresja"]
    assert t["status"] == "PASS" and t["passed"] == t["testy"] >= 1852 and t["kod_zgodny"] and t["testy_zgodne"]
    k = json.loads((ROOT / "inputs/przypadki/C4/odtworzenie.json").read_text(encoding="utf-8"))
    assert konf["regresja"] == {"katalog": k["regresje"][1], **k["regresja"]}


def test_teksty_kroku_C3_zastapione(k172_run):
    for n in ("raport.md", "raport.html"):
        t = (k172_run[0] / n).read_text(encoding="utf-8")
        assert "Po C3" not in t and "Przed C3" not in t and "należą do ostatniego kroku" not in t and "w tym kroku" not in t and "powstanie w kroku" not in t
        assert "takich wierszy jest 0." in t and "Wiersze zakresowe zamknięte raportem wyników" in t
    md = (k172_run[0] / "raport.md").read_text(encoding="utf-8")
    assert all(f"| {s} | {n} |" in md for s, n in (("PASS", 138), ("FAIL", 5), ("BLOCKED", 27), ("PLAN", 0)))


def test_praca_ai_w_raporcie(rap, konf):
    """Liczby o pracy AI: te same co w praca_ai.json odebranego przebiegu K17.1."""
    p = konf["zrodla"]["PRACA"]
    assert re.fullmatch(r"runs/K17\.1-2026\d{4}T\d{6}-[0-9a-f]{8}/praca_ai\.json", p)
    d = json.loads((ROOT / p).read_text(encoding="utf-8"))
    w = {x["id"]: x["wartosc"] for x in rap["wielkosci"]}
    assert (w["ai_usd"], w["ai_h"], w["ai_raz"], w["ai_przyrosty"], w["ai_bledy"], w["ai_bl_test"], w["ai_bl_agent"], w["ai_bl_rec"], w["ai_bl_czl"]) == (
        d["koszt"]["razem_czesc_znana"], d["czas"]["agent_h"], d["wskazniki"]["pierwszy_raz"]["licznik"], d["wskazniki"]["pierwszy_raz"]["mianownik"],
        d["bledy"]["razem"], *(d["bledy"]["wykryl"][k] for k in ("test", "agent", "recenzent", "czlowiek")))
    assert "usd" not in w and w["odtw"] == 100 * json.loads((ROOT / konf["zrodla"]["K171"]).read_text(encoding="utf-8"))["T19"]["A3"]["max_roznica"]


def test_wyniki_te_same_co_w_C3(rap):
    """Wielkości i wnioski z C3 nie zmieniły się; dodane są tylko wielkości o pracy AI i odtworzeniu."""
    stary = json.loads((ROOT / "runs/K14.4-20261222T000653-9827462c/raport.json").read_text(encoding="utf-8"))
    a, b = ({x["id"]: (x["wartosc"], x["U95"], x["status"], x["typ"], x["zakres"]) for x in r["wielkosci"]} for r in (stary, rap))
    assert {k: v for k, v in a.items() if k != "usd"} == {k: v for k, v in b.items() if k in a} and len(b) == len(a) + 10 and next(x["wartosc"] for x in rap["wielkosci"] if x["id"] == "ai_inne") == 67
    assert [s["akapity"] for s in stary["sekcje"][:-1]] == [s["akapity"] for s in rap["sekcje"][:-1]]


def test_podmiana_wymaga_wszystkich_elementow(monkeypatch):
    rap = {"bilans": {"po": {"PASS": 1}}, "wiersze": []}
    monkeypatch.setattr(M, "_tabele_c3", lambda r, k: [("h2", "Wiersze zamknięte w tym kroku")])
    with pytest.raises(k14_4.RaportError, match="E_WEJSCIE"):
        M.tabele(rap, {})


def test_modul_C3_przywrocony():
    assert k14_4.tabele is M._tabele_c3 and k14_4.tabele.__module__ == "arcflash.k14_4"
