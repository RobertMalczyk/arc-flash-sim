"""K04.1 — T03 Jednostki i BC, T39 Boundary Conditions Manager (trzy znaczenia ciśnienia). Kryteria: raporty/K04_1_specyfikacja.md.
Wzorzec (niezależne odejmowanie w Pa) czytany wyłącznie tutaj: tests/fixtures/T03_T39_wzorzec.json."""
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

from arcflash.bc import BCError, StanBC, z_karty_przypadku

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/T03_T39_wzorzec.json").read_text(encoding="utf-8"))
TOL = 1.0              # Katalog T03 ≤1 Pa, T39 ±1 Pa
W3, W39 = WZ["T03"], WZ["T39"]


# ---------- T03 ----------
def test_A1_T03_jednostki(k041_run):
    _, r = k041_run
    t = r["T03"]
    assert abs(t["PA_Pa_abs"] - W3["PA_Pa_abs"]) <= TOL and abs(t["PB_Pa_abs"] - W3["PB_Pa_abs"]) <= TOL
    assert abs(t["dp_Pa"] - W3["dp_Pa"]) <= TOL


def test_A2_T03_temperatura_i_dodatniosc(k041_run):
    _, r = k041_run
    t = r["T03"]
    assert set(t["T_K"]) == {"T1", "T2"} and all(abs(v - W3["T_K"]) <= 1e-9 for v in t["T_K"].values())
    assert t["p_abs_wszystkie"] and all(v > 0 for v in t["p_abs_wszystkie"].values())


@pytest.mark.parametrize("b", ["B1", "B2", "B3", "B4"])
def test_A3_T03_bledne(k041_run, b):
    _, r = k041_run
    x = r["T03"]["bledne"][b]
    assert x["odmowa"] is True and x["kod"] == W3["kody"][b] and "wynik" not in x


# ---------- T39 ----------
def test_C1_trzy_znaczenia(k041_run):
    _, r = k041_run
    w = r["T39"]["W1"]
    for k in ("p_abs", "p_gauge", "p_rise"):
        assert abs(w["K1"][k] - W39["K1"][k]) <= TOL, k
    assert abs(w["S12"] - W39["S12"]) <= TOL


def test_C2_odwrocenie_stron(k041_run):
    _, r = k041_run
    for war in ("W1", "W2"):
        w = r["T39"][war]
        assert abs(w["S21"] - W39["S21"]) <= TOL and abs(w["S21"] + w["S12"]) <= TOL and w["S12"] > 0 > w["S21"]


def test_C3_W2_jak_W1(k041_run):
    _, r = k041_run
    key = lambda z: {(x["wielkosc"], x["obiekt"]): x["Pa"] for x in z}
    a, b = key(r["T39"]["W1"]["zestawienie"]), key(r["T39"]["W2"]["zestawienie"])
    assert a.keys() == b.keys() and len(a) == 7
    assert all(abs(a[k] - b[k]) <= TOL for k in a)
    raw = json.loads((ROOT / "inputs/fixture_TECH/T39/W2.json").read_text(encoding="utf-8"))["wartosci"]
    assert {raw[k]["typ"] for k in ("K1_p", "K2_p")} == {"przyrost", "wzgledem_otoczenia"}   # W2 naprawdę w innych postaciach


def test_C4_prog_klapy(k041_run):
    _, r = k041_run
    for war in ("W1", "W2"):
        p = r["T39"][war]["PROG_K1"]
        assert abs(p["p_abs_prog_Pa"] - W39["PROG_K1_abs"]) <= TOL and p["przekroczony"] is W39["PROG_K1_przekroczony"]
        assert p["odniesienie"] == "ATM"


@pytest.mark.parametrize("d", ["D1", "D2", "D3", "D4", "D5"])
def test_C5_bledne(k041_run, d):
    _, r = k041_run
    x = r["T39"]["bledne"][d]
    assert x["odmowa"] is True and x["kod"] == W39["kody"][d] and "wynik" not in x


def test_C5_zero_domyslnych_odniesien(k041_run):
    out, r = k041_run
    raw = json.loads((out / "wejscia" / "T39" / "W1.json").read_text(encoding="utf-8"))
    ids = set(raw["wartosci"]) | set(raw["regiony"])
    for z in r["T39"]["W1"]["zestawienie"]:
        refs = set(re.findall(r"[A-Za-z_0-9]+", z["odniesienie"])) & ids
        assert refs, z                                                 # odniesienie wskazuje element wejścia
    src = (ROOT / "arcflash" / "bc.py").read_text(encoding="utf-8")
    assert not re.search(r"101\s?325|1\.01325|\b1e5\b|\b100000\b|\b100_000\b", src)       # brak atmosfery w kodzie


def test_C6_karta_REF_BOX(k041_run):
    out, r = k041_run
    rb, wz = r["REF-BOX"], WZ["REF-BOX"]
    assert abs(rb["p0_abs"] - wz["p0_abs"]) <= TOL and abs(rb["otoczenie_abs"] - wz["otoczenie_abs"]) <= TOL
    assert rb["panel"]["normalna"] == wz["normalna"] and rb["panel"]["plus"] == "gaz"
    assert abs(rb["dp_wall_t0"] - wz["dp_wall_t0"]) <= TOL
    z = {(x["wielkosc"], x["obiekt"]): x["Pa"] for x in rb["zestawienie"]}
    assert abs(z[("p_gauge", "gaz")]) <= TOL and abs(z[("p_rise", "gaz")]) <= TOL
    k = json.loads((out / "bc_REF-BOX.json").read_text(encoding="utf-8"))
    assert all(v["typ"] == "absolutne" and "case.json" in v["zrodlo"] for v in k["wartosci"].values())


@pytest.mark.parametrize("war", ["W1", "W2"])
def test_C7_odczyt_karty_BC(k041_run, war):
    out, r = k041_run
    a = {(x["wielkosc"], x["obiekt"]): x["Pa"] for x in r["T39"][war]["zestawienie"]}
    b = {(x["wielkosc"], x["obiekt"]): x["Pa"] for x in r["T39"][f"odczyt_{war}"]["zestawienie"]}
    assert a.keys() == b.keys() and all(abs(a[k] - b[k]) <= TOL for k in a)
    k = json.loads((out / f"bc_{war}.json").read_text(encoding="utf-8"))
    assert {v["jednostka"] for v in k["wartosci"].values()} == {"Pa"}
    raw = json.loads((out / "wejscia" / "T39" / f"{war}.json").read_text(encoding="utf-8"))["wartosci"]
    assert {i: (v["typ"], v.get("odniesienie")) for i, v in k["wartosci"].items()} == \
           {i: (v["typ"], v.get("odniesienie")) for i, v in raw.items()}                 # typ i odniesienie zachowane
    pa = {i: v["p_abs_Pa"] for i, v in k["wartosci"].items()}                      # niezależne odejmowanie z karty
    assert abs(pa["K1_p"] - pa["ATM"] - W39["K1"]["p_gauge"]) <= TOL and abs(pa["K1_p"] - pa["K2_p"] - W39["S12"]) <= TOL


def test_N_metody_bledne(k041_run):
    _, r = k041_run
    for n in ("N1", "N2"):
        assert abs(r["N"][n]["Pa"] - W39[f"{n}_Pa"]) <= TOL
        assert abs(r["N"][n]["Pa"] - W39["S12"]) > TOL


def test_zestawienie_csv(k041_run):
    out, _ = k041_run
    lines = (out / "zestawienie_cisnien.csv").read_text(encoding="utf-8").splitlines()
    h = lines[0].split(";")
    rows = [dict(zip(h, ln.split(";"))) for ln in lines[1:]]
    assert {x["wielkosc"] for x in rows} == {"p_abs", "p_gauge", "p_rise", "dp_wall"}
    w1 = {(x["wielkosc"], x["obiekt"]): float(x["wartosc_Pa"]) for x in rows if x["wariant"] == "W1"}
    assert abs(w1[("p_gauge", "K1")] - W39["K1"]["p_gauge"]) <= TOL and abs(w1[("dp_wall", "S21")] - W39["S21"]) <= TOL
    assert all(x["typ"] and x["odniesienie"] and x["wzor"] for x in rows)


def test_wejscia_skroty_i_spec(k041_run):
    out, r = k041_run
    sh = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    for rel_p, h in r["wejscia_sha256"].items():
        assert sh(ROOT / rel_p) == h
    assert len(r["wejscia_sha256"]) == 13
    assert r["spec"]["sha256"] == sh(ROOT / r["spec"]["file"])
    assert (out / "T39_cisnienia.png").stat().st_size > 10_000


def test_model_nie_czyta_wzorca(tmp_path):
    from arcflash.k04_1 import run
    opened, active = [], [True]
    sys.addaudithook(lambda ev, args: opened.append(str(args[0])) if active[0] and ev == "open" and args else None)
    try:
        run(tmp_path)
    finally:
        active[0] = False
    assert any("W1.json" in o for o in opened)
    assert not [o for o in opened if "T03_T39_wzorzec" in o or "technical-oracles" in o]


# ---------- Jednostkowe: bc.py ----------
def _v(w, j, typ=None, odn=None, **kw):
    d = {"wartosc": w, "jednostka": j, **kw}
    if typ:
        d["typ"] = typ
    if odn:
        d["odniesienie"] = odn
    return d


@pytest.mark.parametrize("wart,kod", [
    ({"A": _v(1, "bar", "wzgledem_otoczenia", "B"), "B": _v(1, "bar", "przyrost", "A")}, "E_ODNIESIENIE"),   # cykl
    ({"A": _v(1, "bar", "absolutne", "B"), "B": _v(1, "bar", "absolutne")}, "E_ODNIESIENIE"),             # abs z odniesieniem
    ({"A": _v(1, "bar", "wzgledem_otoczenia", "X")}, "E_ODNIESIENIE"),                                     # odniesienie nieistniejące
    ({"A": _v(1, "atm", "absolutne")}, "E_JEDNOSTKA"),
    ({"A": _v(1, "bar", "nadcisnienie")}, "E_TYP"),
])
def test_bc_odmowy(wart, kod):
    with pytest.raises(BCError) as e:
        StanBC({"wartosci": wart})
    assert e.value.kod == kod


def test_bc_lancuch_i_niezaleznosc_postaci():
    s = StanBC({"wartosci": {"ATM": _v(0.98, "bar", "absolutne"), "P0": _v(30, "kPa", "wzgledem_otoczenia", "ATM"),
                             "P": _v(2.5, "kPa", "przyrost", "P0")}})
    assert s.p_abs("P") == pytest.approx(98000 + 30000 + 2500)


def test_bc_temperatura_jednostka():
    with pytest.raises(BCError) as e:
        StanBC({"temperatury": {"T": {"wartosc": 80, "jednostka": "°F"}}})
    assert e.value.kod == "E_JEDNOSTKA"


def test_bc_normalna_niejednostkowa():
    d = {"wartosci": {"A": _v(1, "bar", "absolutne"), "B": _v(2, "bar", "absolutne")}, "regiony": {"a": {"p": "A"}, "b": {"p": "B"}},
         "sciany": {"S": {"plus": "a", "minus": "b", "normalna": [2, 0, 0]}}}
    with pytest.raises(BCError) as e:
        StanBC(d)
    assert e.value.kod == "E_NORMALNA"


def test_karta_przypadku_bez_typu(tmp_path):
    p = tmp_path / "case.json"
    p.write_text(json.dumps({"fluid": {"initial_p_Pa": 100000}, "panel": {"outside_p_abs_Pa": 100000}}), encoding="utf-8")
    with pytest.raises(BCError) as e:
        z_karty_przypadku(p)
    assert e.value.kod == "E_TYP"
