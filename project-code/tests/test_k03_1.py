"""K03.1 — T33 Czas i interpolacja (wejście elektryczne Replay). Kryteria: raporty/K03_1_specyfikacja.md.
Wzorzec analityczny czytany wyłącznie tutaj: tests/fixtures/T33_wzorzec.json."""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from arcflash import czas
from arcflash.power import PowerError, energy_J, load_power_csv

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/T33_wzorzec.json").read_text(encoding="utf-8"))
W, OCZ = WZ["wzorzec"], WZ["oczekiwane"]
PROG_CALKI = 0.01        # Katalog T33: ≤1% całki
PROG_CZASU = 1e-6        # A3: próg techniczny (dane bez szumu), względem amplitudy
SER = {"rej_A": "P", "rej_A_luka": "P", "rej_B": "dp", "rej_B_luka": "dp"}
LUKI = {"rej_A_luka": OCZ["luka_A_s"], "rej_B_luka": OCZ["luka_B_s"]}


def tri(t, s):
    t = np.asarray(t, dtype=float)
    a, p, e, h = s["t_start_s"], s["t_pik_s"], s["t_koniec_s"], s["amplituda"]
    return np.where((t >= a) & (t <= p), h * (t - a) / (p - a), np.where((t > p) & (t <= e), h * (e - t) / (e - p), 0.0))


def rel(x, ref):
    return abs(x - ref) / abs(ref)


def read_csv(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def exact(n):
    return {"P": OCZ["E_J"], "dp": OCZ["impuls_Pa_s"]}[SER[n]]


# ---------- A1, A6: całka w oknie i całka pokryta ----------
@pytest.mark.parametrize("n", ["rej_A", "rej_B"])
def test_A1_calka_pelna(k031_run, n):
    _, r = k031_run
    c = r["calki"][n]
    assert c["status_okna"] == "pelna" and c["pokrycie"] == 1.0
    assert rel(c["calka_okno"], exact(n)) <= PROG_CALKI


@pytest.mark.parametrize("n,key", [("rej_A_luka", "E_pokryte_J"), ("rej_B_luka", "impuls_pokryty_Pa_s")])
def test_A6_calka_pokryta_i_okno_nieustalone(k031_run, n, key):
    _, r = k031_run
    c = r["calki"][n]
    assert c["calka_okno"] is None and c["status_okna"].startswith("nieustalona")
    assert rel(c["calka_pokryta"], OCZ[key]) <= PROG_CALKI
    g0, g1 = LUKI[n]
    assert c["pokrycie"] == pytest.approx(1 - (g1 - g0) / (W["okno_s"][1] - W["okno_s"][0]), abs=1e-9)


# ---------- A2: zachowanie całki na siatce wspólnej (także niezależnie z CSV) ----------
@pytest.mark.parametrize("g", ["1ms", "20ms"])
@pytest.mark.parametrize("n", ["rej_A", "rej_B"])
def test_A2_siatka_zachowuje_calke(k031_run, g, n):
    out, r = k031_run
    s = r["siatki"][g][n]
    assert s["ok"] == s["przedzialy"] and rel(s["suma_calki"], exact(n)) <= PROG_CALKI
    head, rows = read_csv(out / f"seria_wspolna_{g}.csv")
    i = head.index(f"{n}_{'P_W' if SER[n] == 'P' else 'dp_Pa'}_sr")
    suma = sum(float(row[i]) * (float(row[1]) - float(row[0])) for row in rows)
    assert rel(suma, exact(n)) <= PROG_CALKI
    assert float(rows[0][0]) == W["okno_s"][0] and float(rows[-1][1]) == pytest.approx(W["okno_s"][1], abs=1e-12)


# ---------- A3: dwa zegary, znacznik zapłonu ----------
@pytest.mark.parametrize("n", list(SER))
def test_A3_dwa_zegary_znacznik(k031_run, n):
    out, r = k031_run
    _, rows = read_csv(out / f"wyrownane_{n}.csv")
    t = np.array([float(x[0]) for x in rows]); v = np.array([float(x[1]) for x in rows])
    s = W[SER[n]]
    assert np.max(np.abs(v - tri(t, s))) <= PROG_CZASU * s["amplituda"]
    # t_s = t_lok − znacznik, z surowych wejść skopiowanych do przebiegu
    meta = json.loads((out / "wejscia" / f"{n}.json").read_text(encoding="utf-8"))
    _, raw = read_csv(out / "wejscia" / f"{n}.csv")
    assert t[0] == pytest.approx(float(raw[0][0]) - meta["t_znacznik_lok_s"], abs=1e-9)
    assert meta["zegar"] == {"rej_A": "A", "rej_A_luka": "A", "rej_B": "B", "rej_B_luka": "B"}[n]


def test_A3_opoznienie_B_zachowane(k031_run):
    """Opóźnienie 3 ms Δp względem P zostaje (brak dopasowania piku): B przed 3 ms ma same zera."""
    out, _ = k031_run
    _, rows = read_csv(out / "wyrownane_rej_B.csv")
    pre = [float(v) for t, v in rows if 0 <= float(t) < W["dp"]["t_start_s"] - 1e-9]
    assert pre and max(pre) == 0.0


# ---------- A4: brak ekstrapolacji ----------
def test_A4_brak_ekstrapolacji(k031_run):
    _, r = k031_run
    e = r["ekstrapolacja"]
    for k in ("okno_za_koniec", "okno_przed_poczatek"):
        assert e[k]["odmowa"] and e[k]["kod"] == "E_EKSTRAPOLACJA" and "wynik" not in e[k]
    t_end = r["serie"]["rej_A"]["t_s_zakres"][1]
    oczek_poza = sum(1 for i in range(130) if (i + 1) * 0.001 > t_end + 1e-12)
    assert e["siatka_do_0_13"]["poza_danymi"] == oczek_poza == 4
    assert e["siatka_do_0_13_wartosci_poza"] == []


# ---------- A5: luki jawne, 0 ukrytych ----------
@pytest.mark.parametrize("n", list(SER))
def test_A5_luki_wykryte(k031_run, n):
    _, r = k031_run
    got = r["luki"][n]["luki_s"]
    if n in LUKI:
        assert len(got) == 1 and np.allclose(got[0], LUKI[n], atol=1e-9)
    else:
        assert got == []


@pytest.mark.parametrize("g", ["1ms", "20ms"])
def test_A5_zero_ukrytych_luk_w_siatce(k031_run, g):
    """Niezależnie od kodu: każdy przedział z wartością nie może nachodzić na lukę wzorca; każdy nachodzący ma flagę 'luka'."""
    out, _ = k031_run
    head, rows = read_csv(out / f"seria_wspolna_{g}.csv")
    ukryte, oznaczone, oczek = 0, 0, 0
    for n, (g0, g1) in LUKI.items():
        iv, iq = head.index(f"{n}_{'P_W' if SER[n] == 'P' else 'dp_Pa'}_sr"), head.index(f"{n}_jakosc")
        for row in rows:
            a, b = float(row[0]), float(row[1])
            if a < g1 and b > g0:
                oczek += 1
                ukryte += row[iv] != ""
                oznaczone += row[iq] == "luka"
    assert ukryte == 0 and oznaczone == oczek > 0


# ---------- A7: brak dopasowania piku ----------
def test_A7_maksimum_z_probek(k031_run):
    out, r = k031_run
    c = r["calki"]["rej_A_luka"]
    _, raw = read_csv(out / "wejscia" / "rej_A_luka.csv")
    m = max(float(v) for _, v in raw)
    assert c["maks_probek"] == m == pytest.approx(OCZ["P_max_probek_A_luka_W"])
    assert c["maks_probek"] < W["P"]["amplituda"] * 0.9 and c["maks_niepewne_luka"] is True


# ---------- A8: regresja energy_J (K00) ----------
def test_A8_regresja_energy_J(k031_run):
    _, r = k031_run
    g = r["regresja_energy_J"]
    assert g["refbox_E_J"] == 100.0
    assert g["energy_J_okno_z_luka"]["odmowa"] is True


def test_A8_energy_J_jednostkowo():
    t, p = load_power_csv(ROOT / "inputs/startowe/models/REF-BOX/power.csv")
    assert energy_J(t, p, 0.0, 0.1) == 100.0
    tt = np.array([0, 0.001, 0.002, 0.010, 0.011]); pp = np.ones(5) * 1000
    assert energy_J(tt, pp, 0.0, 0.002) == pytest.approx(2.0)          # okno przed luką: dozwolone
    with pytest.raises(PowerError):
        energy_J(tt, pp, 0.0, 0.011)                                  # okno przez lukę
    with pytest.raises(PowerError):
        energy_J(np.array([0, 0.001, 0.002, 0.003]), np.array([1, np.nan, 1, 1.0]), 0, 0.003)


# ---------- Przypadki błędne N1–N3: te same kryteria muszą je odrzucić ----------
def test_N1_wyrownanie_do_piku_wykryte(k031_run):
    out, r = k031_run
    _, rows = read_csv(out / "N1_wyrownane_rej_B.csv")
    t = np.array([float(x[0]) for x in rows]); v = np.array([float(x[1]) for x in rows])
    d = np.max(np.abs(v - tri(t, W["dp"]))) / W["dp"]["amplituda"]
    assert d > PROG_CZASU and d > 0.01
    assert r["N1"]["przesuniecie_s"] == pytest.approx(-OCZ["N1_przesuniecie_pik_s"], abs=5e-4)


def test_N2_interpolacja_przez_luke_wykryta(k031_run):
    _, r = k031_run
    assert rel(r["N2"]["E_J"], OCZ["E_J"]) > PROG_CALKI                 # A1 odrzuca
    assert r["N2"]["luki"] != [OCZ["luka_A_s"]]                          # A5 odrzuca (luka ukryta)
    assert r["N2"]["E_J"] == pytest.approx(OCZ["N2_E_interpolacja_J"], rel=1e-5)


def test_N3_probkowanie_punktowe_wykryte(k031_run):
    _, r = k031_run
    assert rel(r["N3"]["E_J"], OCZ["E_J"]) > PROG_CALKI
    assert r["N3"]["E_J"] == pytest.approx(OCZ["N3_E_punktowo_20ms_J"], rel=1e-3)


# ---------- Pochodzenie i granica wzorca ----------
def test_wejscia_skroty_i_spec(k031_run):
    out, r = k031_run
    import hashlib
    sh = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    for rel_p, h in r["wejscia_sha256"].items():
        assert sh(ROOT / rel_p) == h == sh(out / "wejscia" / Path(rel_p).name)
    assert len(r["wejscia_sha256"]) == 8
    assert r["spec"]["sha256"] == sh(ROOT / r["spec"]["file"])
    assert (out / "T33_czas.png").stat().st_size > 10_000


def test_model_nie_czyta_wzorca(tmp_path):
    from arcflash.k03_1 import run
    opened, active = [], [True]
    sys.addaudithook(lambda ev, args: opened.append(str(args[0])) if active[0] and ev == "open" and args else None)
    try:
        run(tmp_path)
    finally:
        active[0] = False
    assert any("rej_A.csv" in o for o in opened)
    assert not [o for o in opened if "T33_wzorzec" in o]


# ---------- Jednostkowe: czas.py na niezależnie zbudowanych tablicach ----------
def test_czas_luki_i_nan():
    t = np.arange(0, 1.0001, 0.1)
    assert czas.znajdz_luki(t) == []
    ok = np.ones(t.size, bool); ok[4:6] = False
    assert czas.znajdz_luki(t, ok) == [pytest.approx((0.3, 0.6))]
    tt = np.delete(t, [7])
    assert czas.znajdz_luki(tt) == [pytest.approx((0.6, 0.8))]


def _ser(t, v, luki=None):
    return czas.Seria(np.asarray(t, float), np.asarray(v, float), "P_W", "W", "X", "P", luki or [], "test")


def test_czas_srednia_z_calki_liniowa():
    t = np.linspace(0, 1, 11); s = _ser(t, 3 * t)                      # ∫ 3t na [0,1] = 1,5
    rows = czas.siatka_srednia(s, np.array([0, 0.25, 0.5, 1.0]))
    assert [x["jakosc"] for x in rows] == ["ok"] * 3
    assert [x["srednia"] for x in rows] == pytest.approx([0.375, 1.125, 2.25])
    assert sum(x["calka"] for x in rows) == pytest.approx(1.5)


def test_czas_okno_poza_danymi_i_luka():
    s = _ser([0, 1, 2, 5, 6], [1, 1, 1, 1, 1], [(2.0, 5.0)])
    with pytest.raises(czas.CzasError) as e:
        czas.calka_okna(s, 0, 7)
    assert e.value.kod == "E_EKSTRAPOLACJA"
    c = czas.calka_okna(s, 0, 6)
    assert c["calka_okno"] is None and c["calka_pokryta"] == pytest.approx(3.0) and c["pokrycie"] == pytest.approx(0.5)
    rows = czas.siatka_srednia(s, np.array([0, 2, 4, 6, 7]))
    assert [x["jakosc"] for x in rows] == ["ok", "luka", "luka", "poza_danymi"]
    assert all(math.isnan(x["srednia"]) for x in rows[1:])


@pytest.mark.parametrize("head,meta,kod", [
    ("t_s,P_W", {}, "E_FORMAT"),
    ("t_lok_s,P_kW", {"kanal": "P_kW", "jednostka": "kW"}, "E_JEDNOSTKA"),
    ("t_lok_s,P_W", {"_czas": "0,1\n0,2\n"}, "E_CZAS"),
])
def test_czas_wczytaj_odmowy(tmp_path, head, meta, kod):
    m = {"kanal": "P_W", "jednostka": "W", "zegar": "A", "port": "P", "t_znacznik_lok_s": 0.0}
    body = meta.pop("_czas", "0,1\n0.1,2\n")
    m.update(meta)
    (tmp_path / "x.csv").write_text(head + "\n" + body, encoding="utf-8")
    (tmp_path / "x.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(czas.CzasError) as e:
        czas.wczytaj(tmp_path / "x.csv")
    assert e.value.kod == kod
