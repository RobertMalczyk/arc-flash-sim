"""K03.3 — T40 Electrical Arc Model (wspólny interfejs mocy Replay i Predictive). Kryteria: raporty/K03_3_specyfikacja.md.
Wzorzec analityczny czytany wyłącznie tutaj: tests/fixtures/T40_wzorzec.json."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from arcflash import luk
from arcflash.czas import CzasError

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/T40_wzorzec.json").read_text(encoding="utf-8"))
PROG = 0.005        # Katalog T40: P i E ≤0,5%
PROG_T = 1e-9       # próg techniczny wartości próbek (dane bez szumu)
IN_REL = "inputs/fixture_TECH/T40"
# Schemat ze specyfikacji (zapisany niezależnie od luk.SCHEMAT_KLUCZE)
KLUCZE = {"schemat", "tryb", "rodzaj_wejscia", "port", "t_s", "P_W", "E_J", "status_E", "E_pokryte_J", "pokrycie", "luki_s",
          "okno_s", "jakosc", "uzycie", "wersja_prawa_luku", "konwencja", "wejscia", "szczegoly"}
Z_PRZEBIEGIEM = ["R1", "R2", "R3", "PR1", "G1"]


def rel(x, ref):
    return abs(x - ref) / abs(ref)


def _csv(out, n):
    d = np.loadtxt(out / f"moc_{n}.csv", delimiter=",", skiprows=1)
    return d[:, 0], d[:, 1]


def _meta(out, n):
    return json.loads((out / f"moc_{n}.json").read_text(encoding="utf-8"))


def _rekord(out, n):
    m = _meta(out, n)
    if m["t_s"] is not None:
        t, p = _csv(out, n)
        m["t_s"], m["P_W"] = t.tolist(), p.tolist()
    return m


def _trapz(t, p, a, b):
    inner = (t > a) & (t < b)
    tt = np.concatenate([[a], t[inner], [b]])
    pp = np.interp(tt, t, p)
    return float(np.sum(0.5 * (pp[1:] + pp[:-1]) * np.diff(tt)))


# ---------- C1–C3: P i E w obu trybach ----------
@pytest.mark.parametrize("n,tryb,rodzaj", [("R1", "Replay", "P(t)"), ("R2", "Replay", "U/I"), ("PR1", "Predictive", "obwod")])
def test_C1_C3_P_i_E(k033_run, n, tryb, rodzaj):
    out, r = k033_run
    w = r["wyniki"][n]
    assert w["tryb"] == tryb and w["rodzaj_wejscia"] == rodzaj and w["port"] == WZ["port_luku"]
    assert w["status_E"] == "pelna" and w["okno_s"] == WZ["okno_s"]
    assert rel(w["E_J"], WZ[n]["E_J"]) <= PROG and rel(w["P_sr_W"], WZ[n]["P_W"]) <= PROG
    t, p = _csv(out, n)                                                  # E niezależnie z tabeli mocy
    assert rel(_trapz(t, p, *WZ["okno_s"]), WZ[n]["E_J"]) <= PROG


def test_C3_prawo_obwodu(k033_run):
    out, r = k033_run
    s = r["wyniki"]["PR1"]["szczegoly"]
    assert rel(s["I_A"], WZ["PR1"]["I_A"]) <= PROG and rel(s["U_luk_V"], WZ["PR1"]["U_luk_V"]) <= PROG
    assert rel(s["U_luk_V"] * s["I_A"], WZ["PR1"]["P_W"]) <= PROG
    assert r["wyniki"]["PR1"]["wersja_prawa_luku"] == _meta(out, "PR1")["wersja_prawa_luku"] == WZ["PR1"]["wersja_prawa_luku"]
    t, p = _csv(out, "PR1")
    assert t[0] == 0.0 and t[-1] == 0.1 and np.max(np.abs(p - WZ["PR1"]["P_W"])) <= PROG_T * WZ["PR1"]["P_W"]


def test_C1_tabela_replay_wartosci(k033_run):
    out, _ = k033_run
    t, p = _csv(out, "R1")
    ref = np.where((t > -1e-9) & (t < 0.1 + 1e-9), WZ["R1"]["P_W"], 0.0)
    assert np.max(np.abs(p - ref)) <= PROG_T * WZ["R1"]["P_W"]


# ---------- C4: wspólny schemat ----------
def test_C4_wspolny_schemat(k033_run):
    out, _ = k033_run
    for n in Z_PRZEBIEGIEM + ["E1", "E2"]:
        m = _meta(out, n)
        assert set(m) == KLUCZE, n
        luk.sprawdz_schemat(_rekord(out, n))                              # walidator przyjmuje rekord odtworzony z plików
    heads = {n: (out / f"moc_{n}.csv").read_text(encoding="utf-8").splitlines()[0] for n in Z_PRZEBIEGIEM}
    assert set(heads.values()) == {"t_s,P_W"}
    assert {_meta(out, n)["tryb"] for n in Z_PRZEBIEGIEM} == {"Replay", "Predictive"}
    assert _meta(out, "R1")["wersja_prawa_luku"] is None and _meta(out, "PR1")["konwencja"] == _meta(out, "R1")["konwencja"]


def test_C4_wspolna_siatka(k033_run):
    out, r = k033_run
    lines = (out / "siatka_wspolna_1ms.csv").read_text(encoding="utf-8").splitlines()
    h = lines[0].split(",")
    rows = [ln.split(",") for ln in lines[1:]]
    assert len(rows) == 100 and r["siatka_wspolna"]["przedzialy"] == 100
    v = {n: np.array([float(x[h.index(f"{n}_P_W_sr")]) for x in rows]) for n in ("R1", "R2", "PR1")}
    for n in v:
        assert all(x[h.index(f"{n}_jakosc")] == "ok" for x in rows)
        assert np.max(np.abs(v[n] - WZ[n]["P_W"])) <= PROG * WZ[n]["P_W"]
    assert np.max(np.abs(v["PR1"] - v["R1"]) / v["R1"]) <= PROG
    t0 = np.array([float(x[0]) for x in rows])
    assert np.allclose(np.diff(t0), 1e-3)


# ---------- C5: 0 niejawnych luk ----------
def test_C5_luka_jawna(k033_run):
    out, r = k033_run
    m = _meta(out, "R3")
    assert m["E_J"] is None and m["status_E"] == "nieustalona (luka)" and m["jakosc"] == "luka"
    assert len(m["luki_s"]) == 1 and np.allclose(m["luki_s"][0], WZ["R3"]["luka_s"], atol=1e-9)
    assert rel(m["pokrycie"], WZ["R3"]["pokrycie"]) <= PROG and rel(m["E_pokryte_J"], WZ["R3"]["E_pokryte_J"]) <= PROG
    t, _ = _csv(out, "R3")                                               # niezależne wykrycie luk w tabeli mocy
    d = np.diff(t)
    assert int(np.sum(d > 1.5 * np.median(d))) == len(m["luki_s"])
    assert r["luki"]["R3"]["luki_s"] == m["luki_s"]


def test_C5_siatka_bez_wartosci_w_luce(k033_run):
    out, _ = k033_run
    lines = (out / "siatka_wspolna_1ms.csv").read_text(encoding="utf-8").splitlines()
    h = lines[0].split(",")
    g0, g1 = WZ["R3"]["luka_s"]
    for x in (ln.split(",") for ln in lines[1:]):
        a, b = float(x[0]), float(x[1])
        val, q = x[h.index("R3_P_W_sr")], x[h.index("R3_jakosc")]
        if a < g1 - 1e-9 and b > g0 + 1e-9:                               # przedział w luce
            assert q == "luka" and val == ""
        if q != "ok":
            assert val == ""


@pytest.mark.parametrize("n", ["R1", "R2", "PR1", "G1"])
def test_C5_bez_luk(k033_run, n):
    out, _ = k033_run
    m = _meta(out, n)
    assert m["luki_s"] == [] and m["pokrycie"] == 1.0 and m["jakosc"] == "ok"


# ---------- C6: błędne wejścia Predictive ----------
@pytest.mark.parametrize("x", ["X1", "X2", "X3", "X4"])
def test_C6_odrzucenia(k033_run, x):
    out, r = k033_run
    b = r["bledne"][x]
    assert b["odmowa"] is True and b["kod"] == WZ["kody"][x]
    assert "m" not in b and "E_J" not in b
    assert not (out / f"moc_{x}.csv").exists() and not (out / f"moc_{x}.json").exists()


# ---------- C7: zapis dostępu, 0 odczytów etykiet ----------
def test_C7_zapis_dostepu(k033_run):
    out, _ = k033_run
    d = json.loads((out / "dostep.json").read_text(encoding="utf-8"))
    assert f"{IN_REL}/R1.csv" in d["R1"] and f"{IN_REL}/R2.csv" in d["R2"]          # rejestrator działa
    for n in ["PR1", "G1", "X1", "X2", "X3", "X4"]:
        assert d[n] == [f"{IN_REL}/{n}.json"], (n, d[n])
    etykiety = {f"{IN_REL}/{f}" for f in ("R1.csv", "R2.csv", "R3.csv", "R1.json", "R2.json", "R3.json", "E1.json", "E2.json")}
    assert not etykiety & {p for n in ["PR1", "G1", "X1", "X2", "X3", "X4"] for p in d[n]}
    assert set(_meta(out, "PR1")["wejscia"]) == set(d["PR1"])                         # deklaracja = zapis dostępu


# ---------- C8: energia bez przebiegu ----------
@pytest.mark.parametrize("n", ["E1", "E2"])
def test_C8_tylko_E_nie_zasila_analizy_czasowej(k033_run, n):
    out, r = k033_run
    e = r["energia_bez_przebiegu"][n]
    for proba in ("przebieg_czasowy", "na_siatke"):
        assert e["analiza_czasowa"][proba]["odmowa"] is True and e["analiza_czasowa"][proba]["kod"] == WZ["kody"]["E1_czas"]
    assert e["tabela_mocy"] is False and not (out / f"moc_{n}.csv").exists()
    m = _meta(out, n)
    assert m["t_s"] is None and m["P_W"] is None and m["uzycie"] == "tylko_bilans" and m["jakosc"] == "bez_historii_czasowej"
    assert m["status_E"] == "tylko_E" and m["E_J"] == WZ[n]["E_J"]


@pytest.mark.parametrize("n", ["E1", "E2"])
def test_C8_bilans(k033_run, n):
    _, r = k033_run
    b = r["energia_bez_przebiegu"][n]["bilans_wobec_R1"]
    assert b["status"] == WZ[n]["bilans"] and b["e"] == pytest.approx(WZ[n]["e"], abs=1e-9) and b["prog"] == PROG
    assert b["E_ref_J"] == r["wyniki"]["R1"]["E_J"]


def test_C8_zapis_osobno(k033_run):
    _, r = k033_run
    assert set(r["energia_bez_przebiegu"]) == {"E1", "E2"} and "R3" in r["luki"]
    assert not set(r["energia_bez_przebiegu"]) & set(r["luki"])


# ---------- C9, N1, regresja ----------
def test_C9_luk_niepodtrzymany(k033_run):
    out, r = k033_run
    w = r["wyniki"]["G1"]
    assert w["szczegoly"]["I_A"] == WZ["G1"]["I_A"] and w["E_J"] == WZ["G1"]["E_J"]
    assert WZ["G1"]["flaga"] in w["szczegoly"]["flagi"] and np.all(_csv(out, "G1")[1] == 0.0)


def test_N1_bez_prawa_luku_odrzucone(k033_run):
    _, r = k033_run
    assert r["N1"]["P_W"] == pytest.approx(WZ["N1_P_zwarcie_W"])
    assert rel(r["N1"]["P_W"], WZ["PR1"]["P_W"]) > PROG


def test_regresja_power(k033_run):
    _, r = k033_run
    assert r["regresja"]["REF-BOX_energy_J"] == pytest.approx(100.0, rel=1e-12)


def test_wejscia_skroty_i_spec(k033_run):
    out, r = k033_run
    sh = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    for rel_p, h in r["wejscia_sha256"].items():
        assert sh(ROOT / rel_p) == h == sh(out / "wejscia" / Path(rel_p).name)
    assert len(r["wejscia_sha256"]) == 15
    for n in Z_PRZEBIEGIEM + ["E1", "E2"]:
        for p, h in _meta(out, n)["wejscia"].items():
            assert h == r["wejscia_sha256"][p]
    assert r["spec"]["sha256"] == sh(ROOT / r["spec"]["file"])
    assert (out / "T40_luk.png").stat().st_size > 10_000


def test_model_nie_czyta_wzorca(tmp_path):
    from arcflash.k03_3 import run
    opened, active = [], [True]
    sys.addaudithook(lambda ev, args: opened.append(str(args[0])) if active[0] and ev == "open" and args else None)
    try:
        run(tmp_path)
    finally:
        active[0] = False
    assert any("PR1.json" in o for o in opened)
    assert not [o for o in opened if "T40_wzorzec" in o or "technical-oracles" in o]


# ---------- Jednostkowe: luk.py na niezależnie zbudowanych danych ----------
PR = {"port": "X", "zrodlo": {"typ": "DC", "U_zr_V": 30.0}, "obwod": {"R_Ohm": 1.0, "L_H": 0.0},
      "prawo_luku": {"typ": "U_stale", "U_luk_V": 20.0, "wersja": "v"}, "t_zaplonu_s": 0.0, "t_wylaczenia_s": 0.1, "dt_s": 0.01}


def _pr(tmp_path, **upd):
    p = tmp_path / "p.json"
    p.write_text(json.dumps({**PR, **upd}), encoding="utf-8")
    return p


@pytest.mark.parametrize("upd,kod", [
    ({"obwod": {"R_Ohm": 1.0, "L_H": 0.0, "P_W": 200.0}}, "E_POMIAR_W_PREDICTIVE"),      # etykieta zagnieżdżona
    ({"rejestracja_mocy": "x.csv"}, "E_POMIAR_W_PREDICTIVE"),
    ({"kp": 0.5}, "E_PARAMETR"),
    ({"prawo_luku": {"typ": "Ayrton", "U_luk_V": 20.0, "wersja": "v"}}, "E_PRAWO"),
    ({"zrodlo": {"typ": "AC", "U_zr_V": 30.0}}, "E_ZAKRES"),
    ({"dt_s": 0.03}, "E_PARAMETR"),
])
def test_predictive_odmowy(tmp_path, upd, kod):
    with pytest.raises(CzasError) as e:
        luk.predictive(_pr(tmp_path, **upd))
    assert e.value.kod == kod


def test_predictive_nie_otwiera_wskazanego_pliku(tmp_path):
    cel = tmp_path / "zmierzona_moc.csv"
    cel.write_text("t_s,P_W\n0,200\n0.1,200\n", encoding="utf-8")
    with luk.zapis_dostepu() as log:
        with pytest.raises(CzasError):
            luk.predictive(_pr(tmp_path, P_W_zmierzona=str(cel)))
    assert not [p for p in log if p.endswith("zmierzona_moc.csv")] and any(p.endswith("p.json") for p in log)


def test_predictive_inne_liczby(tmp_path):
    m = luk.predictive(_pr(tmp_path, zrodlo={"typ": "DC", "U_zr_V": 50.0}, obwod={"R_Ohm": 2.0, "L_H": 0.0}))
    assert m["szczegoly"]["I_A"] == pytest.approx(15.0) and m["E_J"] == pytest.approx(30.0)   # (50−20)/2·20·0,1


def test_schemat_wykrywa_niejawna_luke():
    t = [0.0, 0.01, 0.02, 0.06, 0.07, 0.08, 0.09, 0.1]
    m = {"schemat": luk.SCHEMAT, "tryb": "Replay", "rodzaj_wejscia": "P(t)", "port": "X", "t_s": t, "P_W": [1.0] * len(t),
         "E_J": None, "status_E": "nieustalona (luka)", "E_pokryte_J": 0.06, "pokrycie": 0.6, "luki_s": [[0.02, 0.06]],
         "okno_s": [0.0, 0.1], "jakosc": "luka", "uzycie": "analiza_czasowa+bilans", "wersja_prawa_luku": None,
         "konwencja": luk.KONWENCJA, "wejscia": {"a": "0"}, "szczegoly": {}}
    luk.sprawdz_schemat(m)
    for zmiana in ({"luki_s": [], "jakosc": "ok"}, {"E_J": 0.1}, {"wersja_prawa_luku": "v"}, {"tryb": "Predictive"},
                   {"rodzaj_wejscia": "tylko_E"}, {"extra": 1}):
        with pytest.raises(CzasError) as e:
            luk.sprawdz_schemat({**m, **zmiana})
        assert e.value.kod == "E_SCHEMAT", zmiana


def test_bilans_nieustalony_bez_E(tmp_path):
    p = tmp_path / "e.json"
    p.write_text(json.dumps({"port": "X", "E_J": 20.0, "okno_s": [0, 0.1]}), encoding="utf-8")
    m = luk.tylko_energia(p, "X")
    assert luk.kontrola_bilansu(m, None)["status"] == "nieustalony"
    with pytest.raises(CzasError) as e:
        luk.tylko_energia(p, "Y")
    assert e.value.kod == "E_PORT"


def test_replay_zly_port_P(tmp_path):
    (tmp_path / "r.csv").write_text("t_lok_s,P_W\n0.0,1.0\n0.1,1.0\n", encoding="utf-8")
    (tmp_path / "r.json").write_text(json.dumps({"kanal": "P_W", "jednostka": "W", "zegar": "Z", "port": "Y",
                                                 "t_znacznik_lok_s": 0.0}), encoding="utf-8")
    with pytest.raises(CzasError) as e:
        luk.replay(tmp_path / "r.csv", "X", [0.0, 0.1])
    assert e.value.kod == "E_PORT"
