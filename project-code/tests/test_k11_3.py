"""K11.3 — metryka T23 w M18 (TECH): czas pierwszego przekroczenia zadanego kąta klapy, |Δt_otw| ≤ max(2 ms, 2 okresy próbek) z U95.
Kryteria: raporty/K11_3_specyfikacja.md. Wzorce czytane wyłącznie tutaj: tests/fixtures/K11_3_wzorzec.json (tools/wzorce_K11_3.py,
bez importu arcflash, ułamki dokładne z wierzchołków i siatek definicji). Źródłem werdyktów jest rejestr porównań na dysku; chwile
przekroczenia test wyznacza także niezależnie z plików CSV (NumPy, gęsta siatka 1 µs + scipy brentq). results.json służy do lokalizacji."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K11_3_wzorzec.json").read_text(encoding="utf-8"))
WZ1 = json.loads((ROOT / "tests/fixtures/K11_1_wzorzec.json").read_text(encoding="utf-8"))
WZ2 = json.loads((ROOT / "tests/fixtures/K11_2_wzorzec.json").read_text(encoding="utf-8"))
FIX = ROOT / "inputs/fixture_TECH/K11_3"
OBS = ("O1", "O2", "O3", "O4", "O5", "O6", "O7")
OCENY = ("W", "X1", "X2", "X3", "X4", "X5")
TOL_E_MS = 1e-6                                 # kryterium 1
TOL_T_MS = 1e-9                                 # kryteria 2 i 3
U95 = WZ["U95_ms"]
POLA_TEKST = ("rodzina", "przypadek", "sensor_id", "wielkosc", "typ_cisnienia", "typ_obserwacji", "odniesienie", "jednostka", "frame_id")
POLA_LICZBY = ("xyz_rama_m", "t_zaplonu_s", "okno_s")


def shaf(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def J(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sciezka(out: Path, s: str) -> Path:
    return out / s[len("<przebieg>/"):] if s.startswith("<przebieg>/") else ROOT / s


def rejestr(out: Path, r: dict, v: str) -> list[dict]:
    p = sciezka(out, r[v]["wyjscie"]) / "rejestr_porownan.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def wiersz(rej: list[dict], q: str, et: str = "EXP", m: str = "t_otw") -> dict:
    w = [x for x in rej if x["obs_id"] == q and x["etykieta"] == et and x["metryka"] == m]
    assert len(w) == 1, (q, et, m, len(w))
    return w[0]


def wejscie(out: Path, r: dict, v: str):
    return sciezka(out, r[v]["wejscie"]["prognoza"]), sciezka(out, r[v]["wejscie"]["referencje"])


def tabela(out: Path, r: dict, v: str) -> dict:
    return J(sciezka(out, r[v]["wyjscie"]) / "tabela.json")["tabela"]


def ms(x):
    return None if x is None else x * 1e3


# ---------- odczyt niezależny (NumPy + brentq) ----------
def csv_kata(p: Path):
    L = Path(p).read_text(encoding="utf-8").splitlines()
    assert L[0] == "t_s,theta_rad"
    a = np.array([[float(x) for x in l.split(",")] for l in L[1:] if l.strip()])
    return a[:, 0], a[:, 1]


def niez_przekroczenie(p: Path, t_z: float, okno, prog_deg: float):
    """(t_otw − t_z [s], h [s]) albo None przy braku przekroczenia w oknie."""
    t, th = csv_kata(p)
    a, b = t_z + okno[0], t_z + okno[1]
    assert t[0] <= a + 1e-12 and t[-1] >= b - 1e-12
    thp = float(np.deg2rad(prog_deg))
    g = np.append(np.arange(a, b, 1e-6), b)
    f = np.interp(g, t, th)
    assert f[0] < thp
    i = np.flatnonzero(f >= thp)
    if not len(i):
        return None
    k = int(i[0])
    tc = brentq(lambda x: float(np.interp(x, t, th)) - thp, g[k - 1], g[k], xtol=1e-16, rtol=4 * np.finfo(float).eps)
    j = int(np.searchsorted(t, tc - 1e-12, side="left"))
    return tc - t_z, float(t[j] - t[j - 1])


# ---------- kryterium 8: funkcje (bez przebiegu, wartości ręczne) ----------
def test_U_przekroczenie_miedzy_probkami():
    from arcflash.ocena import przekroczenie
    tc, h = przekroczenie([0.0, 1.0], [0.0, math.radians(4.0)], 0.0, [0.0, 1.0], math.radians(2.0))
    assert tc == pytest.approx(0.5, abs=1e-12) and h == pytest.approx(1.0, abs=1e-12)


def test_U_okres_lokalny_siatka_nierownomierna():
    from arcflash.ocena import przekroczenie
    t = [0.0, 1.0, 1.4, 1.8, 4.0]
    th = [math.radians(x) for x in (0.0, 0.0, 1.0, 3.0, 3.0)]
    tc, h = przekroczenie(t, th, 0.0, [0.0, 4.0], math.radians(2.0))      # 1,4 + 0,4·(1/2) = 1,6; odcinek [1,4; 1,8]
    assert tc == pytest.approx(1.6, abs=1e-12) and h == pytest.approx(0.4, abs=1e-12)


@pytest.mark.parametrize("t,th_deg,kod", [([0.0, 1.0], [3.0, 3.0], "E_STAN_POCZATKOWY"), ([0.0, 1.0], [0.0, 1.0], "E_BRAK_PRZEKROCZENIA"),
                                          ([0.05, 1.0], [0.0, 4.0], "E_POKRYCIE")])
def test_U_blokady(t, th_deg, kod):
    from arcflash.ocena import OcenaError, przekroczenie
    with pytest.raises(OcenaError) as e:
        przekroczenie(t, [math.radians(x) for x in th_deg], 0.0, [0.0, 1.0], math.radians(2.0))
    assert e.value.kod == kod


def test_U_klucz_prog():
    from arcflash.ocena import roznice_klucza
    a = {k: "x" for k in POLA_TEKST} | {"xyz_rama_m": [0, 0, 0], "t_zaplonu_s": 0.01, "okno_s": [0.0, 0.1]}
    assert roznice_klucza(a | {"prog_kata_deg": 2.0}, a | {"prog_kata_deg": 3.0}) == ["prog_kata_deg"]
    assert roznice_klucza(a | {"prog_kata_deg": 2.0}, a) == ["prog_kata_deg"]
    assert roznice_klucza(a, a) == [] and roznice_klucza(a | {"prog_kata_deg": 2.0}, a | {"prog_kata_deg": 2.0}) == []


# ---------- kryterium 1: werdykty W ----------
def test_T23_werdykty_W(k113_run):
    out, r = k113_run
    rej, tab = rejestr(out, r, "W"), tabela(out, r, "W")
    ok = 0
    for q in OBS:
        w, z = wiersz(rej, q), WZ["EXP"][q]
        assert w["polaczenie"] and w["ref_id"] == f"R_{q}_EXP", q
        assert (w["werdykt"], w["kod"]) == (z["werdykt"], z["kod"]), (q, w["werdykt"], w["kod"], w["powod"])
        assert (tab[q]["EXP"]["werdykt"], tab[q]["EXP"]["kod"]) == (z["werdykt"], z["kod"]), q
        if z["e_ms"] is not None:
            assert w["e_ms"] == pytest.approx(z["e_ms"], abs=TOL_E_MS), q
            assert w["U95_ms"] == U95 and w["przedzial_ms"] == pytest.approx([w["e_ms"] - U95, w["e_ms"] + U95], abs=1e-12)
        else:
            assert w["e_ms"] is None and w["przedzial_ms"] is None
        assert w["e_pp"] is None and w["limit_pp"] is None                       # jednostki ms, nie p.p.
        ok += 1
    assert ok == 7
    assert wiersz(rej, "O2")["e_ms"] is not None and wiersz(rej, "O2")["werdykt"] == "FAIL"   # e i U95 także przy FAIL
    assert "prognoza" in wiersz(rej, "O6")["powod"] and "referencja" in wiersz(rej, "O7")["powod"]


# ---------- kryterium 2: chwile, okresy, limity ----------
def test_T23_chwile_okresy_limity(k113_run):
    out, r = k113_run
    rej = rejestr(out, r, "W")
    for q in OBS:
        w, z = wiersz(rej, q), WZ["EXP"][q]
        for pole, wz in (("wart_pred", "t_pred_ms"), ("wart_ref", "t_ref_ms")):
            if z[wz] is None:
                assert w[pole] is None, (q, pole)
            else:
                assert ms(w[pole]) == pytest.approx(z[wz], abs=TOL_T_MS), (q, pole, ms(w[pole]), z[wz])
        for pole, wz in (("okres_pred_ms", "h_pred_ms"), ("okres_ref_ms", "h_ref_ms"), ("limit_ms", "limit_ms")):
            if z[wz] is None:
                assert w[pole] is None, (q, pole)
            else:
                assert w[pole] == pytest.approx(z[wz], abs=TOL_T_MS), (q, pole, w[pole], z[wz])
        if z["dt_ms"] is not None:
            assert w["jednostka_bezwzgl"] == "s" and ms(w["blad_bezwzgl"]) == pytest.approx(z["dt_ms"], abs=TOL_T_MS), q
            assert w["limit_ms"] == pytest.approx(max(2.0, 2 * max(w["okres_pred_ms"], w["okres_ref_ms"])), abs=1e-12)
    assert WZ["EXP"]["O3"]["limit_ms"] == 5.0 and WZ["EXP"]["O1"]["limit_ms"] == 2.0           # obie gałęzie limitu


# ---------- kryterium 3: odczyt niezależny z CSV ----------
def test_T23_odczyt_niezalezny(k113_run):
    out, r = k113_run
    prog_d, mag_d = wejscie(out, r, "W")
    prog = {o["obs_id"]: o for o in J(prog_d / "prognoza.json")["obserwacje"]}
    rej, n = rejestr(out, r, "W"), 0
    for q in OBS:
        kl = prog[q]["klucz"]
        w = wiersz(rej, q)
        for strona, p, pt, ph in (("pred", prog_d / prog[q]["plik"], "wart_pred", "okres_pred_ms"),
                                  ("ref", mag_d / J(mag_d / f"R_{q}_EXP.json")["plik"], "wart_ref", "okres_ref_ms")):
            x = niez_przekroczenie(p, kl["t_zaplonu_s"], kl["okno_s"], kl["prog_kata_deg"])
            if x is None:
                assert w[pt] is None and w["kod"] == "E_BRAK_PRZEKROCZENIA", (q, strona)
            else:
                assert w[pt] is not None and w[ph] is not None, (q, strona, "rejestr bez chwili, odczyt niezależny ją znajduje", x)
                assert abs(ms(w[pt]) - ms(x[0])) <= TOL_T_MS and abs(w[ph] - ms(x[1])) <= TOL_T_MS, (q, strona, w[pt], x)
            n += 1
        if w["e_ms"] is not None:
            assert w["e_ms"] == pytest.approx(abs(ms(w["wart_pred"]) - ms(w["wart_ref"])), abs=TOL_T_MS)
    assert n == 14


def test_T23_kryterium_widzi_wielkosc(k113_run):
    """Dane rozróżniają błędne implementacje (spec: kontrola, że kryterium widzi wielkość)."""
    out, r = k113_run
    _, mag_d = wejscie(out, r, "W")
    t_z, thp = 0.01, float(np.deg2rad(2.0))
    W = {q: WZ["EXP"][q] for q in OBS}
    K = WZ["kontrole"]
    # O3: przekroczenie między klatkami 2,5 ms; pierwsza klatka ≥ 2° i limit 2 ms dają inny werdykt
    t3, _ = csv_kata(mag_d / "R_O3_EXP.csv")
    tc3 = t_z + W["O3"]["t_ref_ms"] / 1e3
    assert np.min(np.abs(t3 - tc3)) > 2e-4 and K["O3_pierwsza_probka"]["werdykt"] != W["O3"]["werdykt"] and K["O3_limit_2ms"] != W["O3"]["werdykt"]
    # O4: enkoder — największy odstęp w oknie (1,5 ms) ≠ lokalny okres (0,4 ms), werdykt inny
    t4, _ = csv_kata(mag_d / "R_O4_EXP.csv")
    m = (t4 >= t_z - 1e-12) & (t4 <= t_z + 0.1 + 1e-12)
    assert np.diff(t4[m]).max() == pytest.approx(1.5e-3, abs=1e-12) and W["O4"]["h_ref_ms"] == pytest.approx(0.4, abs=1e-12)
    assert K["O4_okres_max_w_oknie"]["werdykt"] != W["O4"]["werdykt"]
    # O1: szarpnięcie > progu przed zapłonem
    t1, th1 = csv_kata(mag_d / "R_O1_EXP.csv")
    assert th1[t1 < t_z].max() > thp and K["O1_od_poczatku_serii"]["werdykt"] != W["O1"]["werdykt"]
    # O5: po pierwszym przekroczeniu kąt wraca poniżej progu (zatrzask), ostatnie przekroczenie daje inny werdykt
    t5, th5 = csv_kata(mag_d / "R_O5_EXP.csv")
    po = (t5 > t_z + W["O5"]["t_ref_ms"] / 1e3) & (t5 < t_z + 0.015)
    assert th5[po].min() < thp and K["O5_ostatnie"]["werdykt"] != W["O5"]["werdykt"]
    # O7: referencja przekracza próg dopiero po końcu okna
    t7, th7 = csv_kata(mag_d / "R_O7_EXP.csv")
    assert th7[t7 <= t_z + 0.1].max() < thp and th7.max() > thp and K["O7_bez_konca_okna"]["werdykt"] != W["O7"]["werdykt"]
    # e ze znakiem: Δt < 0 w O1, O3
    assert W["O1"]["dt_ms"] < 0 and W["O3"]["dt_ms"] < 0


# ---------- kryterium 4: X1–X5 ----------
def _reszta_jak_W(out, r, v, zmienione):
    W, X = rejestr(out, r, "W"), rejestr(out, r, v)
    assert len(X) == len(W) == 7
    for a in X:
        if a["obs_id"] in zmienione:
            continue
        b = wiersz(W, a["obs_id"])
        assert (a["werdykt"], a["kod"], a["ref_id"], a["e_ms"]) == (b["werdykt"], b["kod"], b["ref_id"], b["e_ms"]), (v, a["obs_id"])


def _blok(out, r, v, q, kod):
    w = wiersz(rejestr(out, r, v), q)
    assert (w["werdykt"], w["kod"]) == ("BLOCKED", kod), (v, q, w["werdykt"], w["kod"], w["powod"])
    t = tabela(out, r, v)[q]["EXP"]
    assert (t["werdykt"], t["kod"]) == ("BLOCKED", kod), (v, q)
    return w


def test_T23_X1_rozny_prog(k113_run):
    out, r = k113_run
    assert J(wejscie(out, r, "X1")[1] / "R_O1_EXP.json")["klucz"]["prog_kata_deg"] == 3.0
    w = _blok(out, r, "X1", "O1", "E_NIEZGODNA_OBSERWACJA")
    assert not w["polaczenie"] and {"ref_id": "R_O1_EXP", "pola": ["prog_kata_deg"]} in w["diagnoza"]   # inne: różny sensor_id
    _reszta_jak_W(out, r, "X1", {"O1"})


def test_T23_X2_kamera_pozno(k113_run):
    out, r = k113_run
    mag = wejscie(out, r, "X2")[1]
    t, _ = csv_kata(mag / "R_O2_EXP.csv")
    assert t[0] > 0.01 + 4.9e-3 and J(mag / "R_O2_EXP.json")["sha256"] == shaf(mag / "R_O2_EXP.csv")
    w = _blok(out, r, "X2", "O2", "E_POKRYCIE")
    assert w["e_ms"] is None and "referencja" in w["powod"]
    _reszta_jak_W(out, r, "X2", {"O2"})


def test_T23_X3_brak_U95(k113_run):
    out, r = k113_run
    assert "U95_ms" not in J(wejscie(out, r, "X3")[1] / "R_O1_EXP.json")["metryki"]["t_otw"]
    w = _blok(out, r, "X3", "O1", "E_BRAK_U95")
    assert w["e_ms"] == pytest.approx(WZ["EXP"]["O1"]["e_ms"], abs=TOL_E_MS) and w["przedzial_ms"] is None   # e zapisane, nie PASS
    _reszta_jak_W(out, r, "X3", {"O1"})


def test_T23_X4_stan_poczatkowy(k113_run):
    out, r = k113_run
    mag = wejscie(out, r, "X4")[1]
    t, th = csv_kata(mag / "R_O3_EXP.csv")
    assert np.interp(0.01, t, th) >= np.deg2rad(2.0) and J(mag / "R_O3_EXP.json")["sha256"] == shaf(mag / "R_O3_EXP.csv")
    w = _blok(out, r, "X4", "O3", "E_STAN_POCZATKOWY")
    assert w["wart_ref"] is None and "referencja" in w["powod"]
    _reszta_jak_W(out, r, "X4", {"O3"})


def test_T23_X5_brak_progu(k113_run):
    out, r = k113_run
    prog_d, mag = wejscie(out, r, "X5")
    o1 = [o for o in J(prog_d / "prognoza.json")["obserwacje"] if o["obs_id"] == "O1"][0]
    assert "prog_kata_deg" not in o1["klucz"] and "prog_kata_deg" not in J(mag / "R_O1_EXP.json")["klucz"]
    w = _blok(out, r, "X5", "O1", "E_PROG_KATA")
    assert w["polaczenie"] and w["e_ms"] is None                                  # para zgodna, ale bez progu brak metryki
    assert all(x["kod"] != "E_PROGNOZA" for x in rejestr(out, r, "X5"))
    _reszta_jak_W(out, r, "X5", {"O1"})


# ---------- kryterium 5: S — osobne statusy T22 i T23 ----------
def test_T23_S_osobne_statusy(k113_run):
    out, r = k113_run
    rej, tab = rejestr(out, r, "S"), tabela(out, r, "S")
    assert sorted((x["obs_id"], x["etykieta"], x["metryka"]) for x in rej) == sorted(
        [("P1", "EXP", m) for m in ("pik_dp", "impuls_dp", "nrmse")] + [("P1", "NUM", "pik_dp"), ("O1", "EXP", "t_otw")])
    assert (tab["P1"]["EXP"]["werdykt"], tab["O1"]["EXP"]["werdykt"]) == (WZ["S"]["P1"]["T22"], WZ["S"]["O1"]["T23"])
    assert wiersz(rej, "P1", "EXP", "impuls_dp")["e_pp"] == pytest.approx(WZ["S"]["P1"]["impuls_e_pp"], abs=1e-6)
    assert set(tab["O1"]) == {"EXP"} and set(tab["P1"]) == {"EXP", "NUM"}
    w, w0 = wiersz(rej, "O1"), wiersz(rejestr(out, r, "W"), "O1")
    assert (w["werdykt"], w["e_ms"]) == (w0["werdykt"], w0["e_ms"])


# ---------- kryterium 6: zgodność wstecz (K1: dane K11.1, K2: dane K11.2) ----------
def test_K1_K2_bez_zmian(k113_run):
    out, r = k113_run
    rej, tab = rejestr(out, r, "K1"), tabela(out, r, "K1")
    assert len(rej) == 8 and {w["metryka"] for w in rej} == {"pik_dp"}
    for c in WZ1["tabela_W"]:
        w = wiersz(rej, c["sonda"], c["etykieta"], "pik_dp")
        assert (w["werdykt"], w["kod"], w["ref_id"]) == (c["werdykt"], c["kod"], c["ref_id"]), c
        assert (tab[c["sonda"]][c["etykieta"]]["werdykt"], tab[c["sonda"]][c["etykieta"]]["e_pp"]) == (w["werdykt"], w["e_pp"])
        if c["ref_id"]:
            assert w["e_pp"] == pytest.approx(WZ1["e_pp"][c["ref_id"]], abs=1e-6)
    rej, tab = rejestr(out, r, "K2"), tabela(out, r, "K2")
    assert len(rej) == 20
    for q, ms_ in WZ2["EXP"].items():
        for m, z in ms_.items():
            w = wiersz(rej, q, "EXP", m)
            assert (w["werdykt"], w["kod"]) == (z["werdykt"], z["kod"]), (q, m)
            if z["e_pp"] is not None:
                assert w["e_pp"] == pytest.approx(z["e_pp"], abs=1e-6), (q, m)
        assert (tab[q]["EXP"]["werdykt"], tab[q]["EXP"]["kod"]) == (WZ2["lacznie"][q]["werdykt"], WZ2["lacznie"][q]["kod"]), q


# ---------- kryterium 7: rejestr ----------
def klucz_rowny(a: dict, b: dict) -> bool:
    if any(a[k] != b[k] for k in POLA_TEKST) or a.get("prog_kata_deg") != b.get("prog_kata_deg"):
        return False
    for k in POLA_LICZBY:
        x = a[k] if isinstance(a[k], list) else [a[k]]
        y = b[k] if isinstance(b[k], list) else [b[k]]
        if len(x) != len(y) or any(abs(p - q) > 1e-12 for p, q in zip(x, y)):
            return False
    return True


def test_T23_rejestr_i_pary(k113_run):
    out, r = k113_run
    zle, polaczone = [], 0
    for v in OCENY + ("S", "K1", "K2"):
        prog_d, mag_d = wejscie(out, r, v)
        prog = {o["obs_id"]: o for o in J(prog_d / "prognoza.json")["obserwacje"]}
        fr = J(prog_d / "freeze.json")
        rej = rejestr(out, r, v)
        assert [w["nr"] for w in rej] == list(range(1, len(rej) + 1)), v
        if v in OCENY:
            assert {(w["obs_id"], w["etykieta"], w["metryka"]) for w in rej} == {(q, "EXP", "t_otw") for q in OBS}, v
        for w in rej:
            assert w["hash_freeze"] == fr["hash_freeze"] and w["sha256_serii_prognozy"] == shaf(prog_d / w["plik_prognozy"]), v
            if not w["polaczenie"]:
                assert w["e_ms"] is None and w["e_pp"] is None and w["ref_id"] is None, (v, w["obs_id"])
                continue
            polaczone += 1
            karta = J(mag_d / w["karta_ref"])
            assert shaf(mag_d / w["karta_ref"]) == w["sha256_karty_ref"] and w["sha256_serii_ref"] == shaf(mag_d / karta["plik"])
            if not klucz_rowny(karta["klucz"], prog[w["obs_id"]]["klucz"]):
                zle.append((v, w["obs_id"], w["metryka"]))
            if w["metryka"] == "t_otw":
                assert w["definicja_ruchu"] == karta["definicja_ruchu"] and w["definicja_ruchu"], (v, w["obs_id"])
    assert zle == [] and polaczone > 0
    assert sum(1 for w in rejestr(out, r, "W") if w["polaczenie"]) == 7
    assert "zatrzask" in wiersz(rejestr(out, r, "W"), "O5")["definicja_ruchu"]


def test_wejscia_bez_zmian(k113_run):
    out, r = k113_run
    man = J(FIX / "manifest.json")["pliki"]
    for rel, s in man.items():
        assert shaf(FIX / rel) == s, rel
        k = f"inputs/fixture_TECH/K11_3/{rel}"
        assert r["wejscia_sha256"][k] == s and r["wejscia_sha256_po"][k] == s, rel


def test_przebieg_metadane_i_obraz(k113_run):
    out, r = k113_run
    assert r["rodzaj"] == "TECH" and r["stage"] == "K11" and len(r["code_sha256"]) == 64 and r["env_testu"]["scipy"]
    assert r["spec"]["file"] == "raporty/K11_3_specyfikacja.md" and r["spec"]["sha256"] == shaf(ROOT / r["spec"]["file"])
    assert r["run_id"] == out.name and r["run_id"].startswith("K11.3-")
    assert r["W"]["metryki"] == {"EXP": ["t_otw"]} and r["W"]["limit_t23"]["min_ms"] == 2.0 and r["W"]["limit_t23"]["okresy"] == 2
    assert not (out / "wykres_blad.txt").exists()
    p = out / "K11_3_przebieg.png"
    assert p.is_file() and p.stat().st_size > 80_000
