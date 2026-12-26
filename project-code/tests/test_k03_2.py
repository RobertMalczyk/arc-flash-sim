"""K03.2 — T05 Moc rzeczywista (wejście elektryczne Replay). Kryteria: raporty/K03_2_specyfikacja.md.
Wzorzec analityczny czytany wyłącznie tutaj: tests/fixtures/T05_wzorzec.json."""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from arcflash import moc
from arcflash.czas import CzasError, calka_okna

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/T05_wzorzec.json").read_text(encoding="utf-8"))
PAR, OCZ = WZ["parametry"], WZ["oczekiwane"]
PROG_E = 0.005           # Katalog T05: ≤0,5% E
PROG_P_T = 1e-6          # T6: próg techniczny chwilowej p(t) względem U·I (dane bez szumu)


def rel(x, ref):
    return abs(x - ref) / abs(ref)


def p_exact(t, case):
    w = 2 * math.pi * PAR["f_Hz"]
    tot = np.zeros_like(t)
    for f, d in OCZ[case]["fazy"].items():
        th, phi = PAR["theta_rad"][f], math.acos(d["cos_phi"])
        tot += 2 * d["U_V"] * d["I_A"] * np.sin(w * t - th) * np.sin(w * t - th - phi)
    return tot


# ---------- T1–T4: energia i moc czynna ----------
@pytest.mark.parametrize("case,okno", [("P1", "pelne"), ("P1", "niepelne"), ("P2", "pelne"), ("P2", "niepelne"), ("P3", "pelne")])
def test_T1_T4_energia(k032_run, case, okno):
    _, r = k032_run
    e = r["poprawne"][case]["okna"][okno]
    assert e["status_okna"] == "pelna"
    assert rel(e["E_J"], OCZ[case]["E_J"][okno]) <= PROG_E


@pytest.mark.parametrize("case", ["P1", "P2", "P3"])
def test_T1_T2_moc_czynna_pelne_okresy(k032_run, case):
    _, r = k032_run
    e = r["poprawne"][case]["okna"]["pelne"]
    a, b = PAR["okna_s"]["pelne"]
    assert ((b - a) * PAR["f_Hz"]) == pytest.approx(round((b - a) * PAR["f_Hz"]))      # całkowita liczba okresów
    assert rel(e["P_sr_W"], OCZ[case]["P_W"]) <= PROG_E


def test_T2_moce_faz(k032_run):
    _, r = k032_run
    fz = r["poprawne"]["P2"]["okna"]["pelne"]["fazy"]
    assert set(fz) == {"L1", "L2", "L3"}
    for f, d in OCZ["P2"]["fazy"].items():
        assert rel(fz[f]["P_sr_W"], d["P_W"]) <= PROG_E
    assert r["poprawne"]["P2"]["meta"]["topologia"] == "3f-gwiazda-N"


def test_T3_konwencja_zamiany_znaku(k032_run):
    out, r = k032_run
    m3, m1 = r["poprawne"]["P3"]["meta"], r["poprawne"]["P1"]["meta"]
    assert m3["prad_odwrocony"] is True and m1["prad_odwrocony"] is False
    assert m3["konwencja"].startswith("odbiornikowa") and m3["tryb"] == "Replay"
    raw = np.loadtxt(out / "wejscia" / "P3.csv", delimiter=",", skiprows=1)
    raw1 = np.loadtxt(out / "wejscia" / "P1.csv", delimiter=",", skiprows=1)
    assert np.allclose(raw[:, 2], -raw1[:, 2])                                   # w pliku prąd faktycznie odwrócony


# ---------- T5: przypadki błędne ----------
@pytest.mark.parametrize("b", ["B1", "B2", "B3", "B4", "B5"])
def test_T5_odrzucenia(k032_run, b):
    _, r = k032_run
    x = r["bledne"][b]
    assert x["odmowa"] is True and x["kod"] == OCZ["oczekiwane_kody"][b]
    assert "E_J" not in x and "wynik" not in x


# ---------- T6: wyjście P(t) (kontrakt F04a) ----------
@pytest.mark.parametrize("case", ["P1", "P2", "P3"])
def test_T6_seria_wyjsciowa(k032_run, case):
    out, r = k032_run
    d = np.loadtxt(out / f"moc_{case}.csv", delimiter=",", skiprows=1)
    scale = max(f["U_V"] * f["I_A"] for f in OCZ[case]["fazy"].values())
    assert np.max(np.abs(d[:, 1] - p_exact(d[:, 0], case))) <= PROG_P_T * scale
    a, b = PAR["okna_s"]["pelne"]
    ts = d[:, 0]
    inner = (ts > a) & (ts < b)
    tt = np.concatenate([[a], ts[inner], [b]]); pp = np.interp(tt, ts, d[:, 1])
    assert rel(float(np.sum(0.5 * (pp[1:] + pp[:-1]) * np.diff(tt))), r["poprawne"][case]["okna"]["pelne"]["E_J"]) <= 1e-9
    meta = json.loads((out / f"moc_{case}.json").read_text(encoding="utf-8"))
    assert {"port", "tryb", "topologia", "fazy", "konwencja", "prad_odwrocony"} <= set(meta)
    assert meta["port"] == PAR["port_luku"]


# ---------- N: metody błędne odrzucone kryterium ----------
def test_N1_iloczyn_skutecznych_odrzucony(k032_run):
    _, r = k032_run
    assert r["N1"]["P_W"] == pytest.approx(OCZ["N1_UI_P1_W"], rel=1e-3)
    assert rel(r["N1"]["P_W"], OCZ["P1"]["P_W"]) > PROG_E


def test_N2_trzy_razy_faza_odrzucone(k032_run):
    _, r = k032_run
    assert r["N2"]["P_W"] == pytest.approx(OCZ["N2_3xL1_P2_W"], rel=1e-3)
    assert rel(r["N2"]["P_W"], OCZ["P2"]["P_W"]) > PROG_E


# ---------- Pochodzenie i granica wzorca ----------
def test_wejscia_skroty_i_spec(k032_run):
    out, r = k032_run
    sh = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    for rel_p, h in r["wejscia_sha256"].items():
        assert sh(ROOT / rel_p) == h == sh(out / "wejscia" / Path(rel_p).name)
    assert len(r["wejscia_sha256"]) == 17
    assert r["spec"]["sha256"] == sh(ROOT / r["spec"]["file"])
    assert (out / "T05_moc.png").stat().st_size > 10_000


def test_model_nie_czyta_wzorca(tmp_path):
    from arcflash.k03_2 import run
    opened, active = [], [True]
    sys.addaudithook(lambda ev, args: opened.append(str(args[0])) if active[0] and ev == "open" and args else None)
    try:
        run(tmp_path)
    finally:
        active[0] = False
    assert any("P1.csv" in o for o in opened)
    assert not [o for o in opened if "T05_wzorzec" in o]


# ---------- Jednostkowe: moc.py na niezależnie zbudowanych plikach ----------
def _rec(tmp_path, head, rows, **meta):
    m = {"port": "X", "topologia": "1f", "fazy": ["L1"], "kierunek_pradu": "do_portu", "t_znacznik_lok_s": 0.0, "zegar": "Z"}
    m.update(meta)
    (tmp_path / "r.csv").write_text(head + "\n" + "\n".join(",".join(map(repr, r)) for r in rows) + "\n", encoding="utf-8")
    (tmp_path / "r.json").write_text(json.dumps(m), encoding="utf-8")
    return tmp_path / "r.csv"


def test_moc_dc_i_znak(tmp_path):
    rows = [(k * 0.01, 20.0, 10.0) for k in range(11)]                         # DC 20 V × 10 A = 200 W przez 0,1 s
    rec = moc.wczytaj_ui(_rec(tmp_path, "t_lok_s,u_L1_V,i_L1_A", rows), "X")
    assert moc.energia(rec, 0, 0.1)["E_J"] == pytest.approx(20.0)
    rec = moc.wczytaj_ui(_rec(tmp_path, "t_lok_s,u_L1_V,i_L1_A", rows, kierunek_pradu="od_portu"), "X")
    with pytest.raises(CzasError) as e:
        moc.energia(rec, 0, 0.1)
    assert e.value.kod == "E_ZNAK"


def test_moc_suma_faz_nie_iloczyn(tmp_path):
    rows = [(k * 0.01, 10.0, 1.0, 10.0, 2.0, 10.0, -1.0) for k in range(11)]   # 10 + 20 − 10 = 20 W
    rec = moc.wczytaj_ui(_rec(tmp_path, "t_lok_s,u_L1_V,i_L1_A,u_L2_V,i_L2_A,u_L3_V,i_L3_A", rows,
                              topologia="3f-gwiazda-N", fazy=["L1", "L2", "L3"]), "X")
    e = moc.energia(rec, 0, 0.1)
    assert e["P_sr_W"] == pytest.approx(20.0) and e["fazy"]["L3"]["P_sr_W"] == pytest.approx(-10.0)


@pytest.mark.parametrize("head,meta,kod", [
    ("t_lok_s,u_L1_V,i_L1_A", {"port": "Y"}, "E_PORT"),
    ("t_lok_s,u_L1_V,i_L1_A", {"topologia": "2f"}, "E_FAZY"),
    ("t_lok_s,u_L1_V,i_L1_mA", {}, "E_JEDNOSTKA"),
    ("t_lok_s,u_L1_V,i_L1_A", {"kierunek_pradu": "?"}, "E_KONWENCJA"),
])
def test_moc_odmowy(tmp_path, head, meta, kod):
    with pytest.raises(CzasError) as e:
        moc.wczytaj_ui(_rec(tmp_path, head, [(0.0, 1.0, 1.0), (0.1, 1.0, 1.0)], **meta), "X")
    assert e.value.kod == kod


def test_moc_luka_nan(tmp_path):
    rows = [(k * 0.01, 20.0, float("nan") if k in (4, 5) else 10.0) for k in range(11)]
    rec = moc.wczytaj_ui(_rec(tmp_path, "t_lok_s,u_L1_V,i_L1_A", rows), "X")
    e = moc.energia(rec, 0, 0.1)
    assert e["E_J"] is None and e["E_pokryte_J"] == pytest.approx(14.0) and rec["P"].luki == [pytest.approx((0.03, 0.06))]
