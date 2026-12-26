"""K11.4 — T22 w M18 dla czujnika względnego (TECH): Δp(t) = p(t) − p_ref(t) z osobnej serii odniesienia karty referencji.
Kryteria: raporty/K11_4_specyfikacja.md. Wzorce czytane wyłącznie tutaj: tests/fixtures/K11_4_wzorzec.json (tools/wzorce_K11_4.py,
bez importu arcflash, ułamki dokładne z wierzchołków definicji). Źródłem werdyktów jest rejestr porównań na dysku; Δp i metryki liczy test
także niezależnie z plików CSV (NumPy, gęsta siatka 1 µs + próbki serii i p_ref + zera odcinków). results.json służy do lokalizacji."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K11_4_wzorzec.json").read_text(encoding="utf-8"))
WZ1 = json.loads((ROOT / "tests/fixtures/K11_1_wzorzec.json").read_text(encoding="utf-8"))
WZ2 = json.loads((ROOT / "tests/fixtures/K11_2_wzorzec.json").read_text(encoding="utf-8"))
WZ3 = json.loads((ROOT / "tests/fixtures/K11_3_wzorzec.json").read_text(encoding="utf-8"))
FIX = ROOT / "inputs/fixture_TECH/K11_4"
OBS = ("V1", "V2", "V3", "V4")
MET = ("pik_dp", "impuls_dp", "nrmse")
OCENY = ("W", "X1", "X2", "X3", "X4", "X5")
TOL_E = 1e-6                                  # p.p., kryterium 1
U95 = WZ["U95_pp"]
POLA_TEKST = ("rodzina", "przypadek", "sensor_id", "wielkosc", "typ_cisnienia", "typ_obserwacji", "odniesienie", "jednostka", "frame_id")
POLA_LICZBY = ("xyz_rama_m", "t_zaplonu_s", "okno_s")
DEF = {"V1": ("p_abs − p_ref(t)", "p_rel"), "V2": ("p_abs − p_ref(t)", "p_rel"), "V3": ("p_abs − p_ref(t)", "p_abs − p_ref(t)"),
       "V4": ("p_abs − p_abs(t_zaplonu)", "p_abs − p_abs(t_zaplonu)")}


def shaf(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def J(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sciezka(out: Path, s: str) -> Path:
    return out / s[len("<przebieg>/"):] if s.startswith("<przebieg>/") else ROOT / s


def rejestr(out: Path, r: dict, v: str) -> list[dict]:
    p = sciezka(out, r[v]["wyjscie"]) / "rejestr_porownan.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def wiersz(rej: list[dict], q: str, et: str = "EXP", m: str = "pik_dp") -> dict:
    w = [x for x in rej if x["obs_id"] == q and x["etykieta"] == et and x["metryka"] == m]
    assert len(w) == 1, (q, et, m, len(w))
    return w[0]


def wejscie(out: Path, r: dict, v: str):
    return sciezka(out, r[v]["wejscie"]["prognoza"]), sciezka(out, r[v]["wejscie"]["referencje"])


def tabela(out: Path, r: dict, v: str) -> dict:
    return J(sciezka(out, r[v]["wyjscie"]) / "tabela.json")["tabela"]


def zgodne(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-6 if b == 0 else abs(a - b) <= 1e-9 * abs(b)


# ---------- odczyt niezależny (NumPy) ----------
def csv(p: Path):
    L = Path(p).read_text(encoding="utf-8").splitlines()
    a = np.array([[float(x) for x in l.split(",")] for l in L[1:] if l.strip()])
    return L[0], a[:, 0], a[:, 1]


def siatka(a, b, *ts):
    g = [np.arange(a, b, 1e-6), np.array([a, b])] + [x[(x >= a) & (x <= b)] for x in ts]
    return np.unique(np.concatenate(g))


def zera(t, d, a, b):
    s = (d[:-1] * d[1:]) < 0
    z = t[:-1][s] - d[:-1][s] * (t[1:][s] - t[:-1][s]) / (d[1:][s] - d[:-1][s])
    return z[(z >= a) & (z <= b)]


def niez_dp(p: Path, pref: Path | None, typ: str, t_z: float, a: float, b: float):
    """(węzły, Δp na węzłach) w oknie; węzły zawierają wszystkie załamania Δp (próbki serii i p_ref), więc Δp jest liniowe między nimi."""
    nag, t, v = csv(p)
    assert t[0] <= a + 1e-12 and t[-1] >= b - 1e-12
    if typ == "wzrost_od_zaplonu":
        assert nag == "t_s,p_abs_Pa"
        i0 = int(np.argmin(np.abs(t - t_z)))
        assert abs(t[i0] - t_z) < 1e-12
        g = siatka(a, b, t)
        return g, np.interp(g, t, v) - v[i0]
    if nag == "t_s,p_rel_Pa":
        g = siatka(a, b, t)
        return g, np.interp(g, t, v)
    assert nag == "t_s,p_abs_Pa"
    nr, tr, vr = csv(pref)
    assert nr == "t_s,p_ref_Pa" and tr[0] <= a + 1e-12 and tr[-1] >= b - 1e-12
    g = siatka(a, b, t, tr)
    return g, np.interp(g, t, v) - np.interp(g, tr, vr)


def niez(pp: Path, pr: Path, pref: Path | None, typ: str, t_z: float, okno) -> dict:
    a, b = t_z + okno[0], t_z + okno[1]
    gp, dp = niez_dp(pp, pref, typ, t_z, a, b)
    gr, dr = niez_dp(pr, pref, typ, t_z, a, b)
    def imp(g, d):
        h = np.unique(np.concatenate([g, zera(g, d, a, b)]))
        return float(np.trapezoid(np.maximum(np.interp(h, g, d), 0.0), h))
    g = np.unique(np.concatenate([gp, gr]))
    dd = np.interp(g, gp, dp) - np.interp(g, gr, dr)
    rmse = math.sqrt(float(np.sum(np.diff(g) * (dd[:-1] ** 2 + dd[:-1] * dd[1:] + dd[1:] ** 2) / 3.0)) / (b - a))
    return {"pik_dp": (float(dp.max()), float(dr.max())), "impuls_dp": (imp(gp, dp), imp(gr, dr)), "nrmse": (rmse, float(dr.max() - dr.min()))}


# ---------- kryterium 8: funkcje (bez przebiegu, wartości ręczne) ----------
def test_U_wezel_pref_miedzy_probkami():
    from arcflash.ocena import dp_wzgledne
    t, d = dp_wzgledne([0.0, 1.0], [10.0, 10.0], False, ([0.0, 0.5, 1.0], [0.0, 4.0, 0.0]), 0.0, 1.0)
    assert t == pytest.approx([0.0, 0.5, 1.0], abs=1e-15) and d == pytest.approx([10.0, 6.0, 10.0], abs=1e-12)


def test_U_p_rel_bez_zmian():
    from arcflash.ocena import dp_wzgledne
    t, d = dp_wzgledne([0.0, 0.4, 1.0], [0.0, 7.0, 1.0], True, None, 0.0, 1.0)
    assert list(t) == [0.0, 0.4, 1.0] and list(d) == [0.0, 7.0, 1.0]


@pytest.mark.parametrize("pref,kod", [(([0.2, 1.0], [0.0, 0.0]), "E_POKRYCIE_PREF"), (None, "E_BRAK_PREF")])
def test_U_blokady_pref(pref, kod):
    from arcflash.ocena import OcenaError, dp_wzgledne
    with pytest.raises(OcenaError) as e:
        dp_wzgledne([0.0, 1.0], [10.0, 10.0], False, pref, 0.0, 1.0)
    assert e.value.kod == kod


def test_U_p_rel_przy_wzroscie(tmp_path):
    from arcflash.ocena import OcenaError, seria, seria_wzgl
    p = tmp_path / "s.csv"
    p.write_text("t_s,p_rel_Pa\n0.0,1.0\n1.0,2.0\n", encoding="utf-8")
    with pytest.raises(OcenaError) as e:
        seria(p)                                                       # typ wzrostu czyta wyłącznie p_abs
    assert e.value.kod == "E_SERIA"
    assert seria_wzgl(p) == ([0.0, 1.0], [1.0, 2.0], True)


# ---------- kryterium 1: werdykty W ----------
def test_T22R_werdykty_W(k114_run):
    out, r = k114_run
    rej, tab = rejestr(out, r, "W"), tabela(out, r, "W")
    assert len(rej) == 16
    ok = 0
    for q in OBS:
        for m in MET:
            w, z = wiersz(rej, q, "EXP", m), WZ["EXP"][q][m]
            assert w["polaczenie"] and w["ref_id"] == f"R_{q}_EXP", (q, m)
            assert (w["werdykt"], w["kod"]) == (z["werdykt"], z["kod"]), (q, m, w["werdykt"], w["kod"], w["powod"])
            assert w["e_pp"] == pytest.approx(z["e_pp"], abs=TOL_E), (q, m, w["e_pp"], z["e_pp"])
            assert w["U95_pp"] == U95 and w["przedzial_pp"] == pytest.approx([w["e_pp"] - U95, w["e_pp"] + U95], abs=1e-12)
            ok += 1
        assert (tab[q]["EXP"]["werdykt"], tab[q]["EXP"]["kod"]) == (WZ["lacznie"][q]["werdykt"], WZ["lacznie"][q]["kod"]), q
    w = wiersz(rej, "V1", "NUM")
    assert (w["werdykt"], w["kod"], w["ref_id"]) == ("PASS", None, "R_V1_NUM") and w["e_pp"] == pytest.approx(WZ["NUM"]["V1"]["pik_dp"]["e_pp"], abs=TOL_E)
    for q in ("V2", "V3", "V4"):
        assert (wiersz(rej, q, "NUM")["werdykt"], wiersz(rej, q, "NUM")["kod"]) == ("BLOCKED", "E_BRAK_REFERENCJI"), q
    ok += 4
    assert ok == 16
    assert wiersz(rej, "V3", "EXP", "nrmse")["werdykt"] == "FAIL" and wiersz(rej, "V3", "EXP", "nrmse")["e_pp"] is not None


# ---------- kryterium 2: błąd bezwzględny i mianowniki ----------
def test_T22R_bezwzgledne_i_mianowniki(k114_run):
    out, r = k114_run
    rej, n = rejestr(out, r, "W"), 0
    for q in OBS:
        for m in MET:
            w, z = wiersz(rej, q, "EXP", m), WZ["EXP"][q][m]
            for pole in ("blad_bezwzgl", "mianownik", "wart_ref") + (("wart_pred",) if m != "nrmse" else ()):
                assert zgodne(w[pole], z[pole]), (q, m, pole, w[pole], z[pole])
                n += 1
    z = WZ["NUM"]["V1"]["pik_dp"]
    w = wiersz(rej, "V1", "NUM")
    assert zgodne(w["blad_bezwzgl"], z["blad_bezwzgl"]) and zgodne(w["mianownik"], z["mianownik"])
    assert n == 44


# ---------- kryterium 3: odczyt niezależny z CSV ----------
def test_T22R_odczyt_niezalezny(k114_run):
    out, r = k114_run
    prog_d, mag_d = wejscie(out, r, "W")
    prog = {o["obs_id"]: o for o in J(prog_d / "prognoza.json")["obserwacje"]}
    rej, n = rejestr(out, r, "W"), 0
    for q in OBS:
        kl = prog[q]["klucz"]
        k = J(mag_d / f"R_{q}_EXP.json")
        x = niez(prog_d / prog[q]["plik"], mag_d / k["plik"], mag_d / k["plik_p_ref"] if k.get("plik_p_ref") else None,
                 kl["typ_cisnienia"], kl["t_zaplonu_s"], kl["okno_s"])
        for m in MET:
            w = wiersz(rej, q, "EXP", m)
            if m == "nrmse":
                assert zgodne(w["blad_bezwzgl"], x[m][0]) and zgodne(w["mianownik"], x[m][1]), (q, m, w["blad_bezwzgl"], x[m])
            else:
                assert zgodne(w["wart_pred"], x[m][0]) and zgodne(w["wart_ref"], x[m][1]), (q, m, w["wart_pred"], w["wart_ref"], x[m])
            n += 1
    assert n == 12


# ---------- kryterium 4: definicja Δp i p_ref w rejestrze ----------
def test_T22R_definicja_dp_i_pref(k114_run):
    out, r = k114_run
    _, mag_d = wejscie(out, r, "W")
    rej = rejestr(out, r, "W")
    for q in OBS:
        k = J(mag_d / f"R_{q}_EXP.json")
        for m in MET:
            w = wiersz(rej, q, "EXP", m)
            assert (w["definicja_dp"]["prognoza"], w["definicja_dp"]["referencja"]) == DEF[q], (q, m, w["definicja_dp"])
            if q == "V4":
                assert w["plik_p_ref"] is None and w["sha256_serii_p_ref"] is None
            else:
                assert w["plik_p_ref"] == k["plik_p_ref"] and w["sha256_serii_p_ref"] == shaf(mag_d / k["plik_p_ref"]), (q, m)


def test_T22R_kryterium_widzi_wielkosc(k114_run):
    """Dane rozróżniają błędne implementacje (spec: kontrola, że kryterium widzi wielkość)."""
    out, r = k114_run
    prog_d, mag_d = wejscie(out, r, "W")
    K, E = WZ["kontrole"], WZ["EXP"]
    t_z = 0.01
    # V1: p_ref zmienia się w oknie (wzrost od zapłonu ≠ p − p_ref(t)); prognoza p_abs zawiera tę zmianę
    _, t1, v1 = csv(mag_d / "R_V1_EXP_pref.csv")
    m = (t1 >= t_z) & (t1 <= t_z + 0.1)
    assert v1[m].max() - v1[m].min() >= 6000.0 - 1e-9
    assert K["V1_wzrost"]["impuls_dp"]["werdykt"] != E["V1"]["impuls_dp"]["werdykt"]
    assert K["V1_pref_stale_tz"]["impuls_dp"]["werdykt"] != E["V1"]["impuls_dp"]["werdykt"]
    # V2: minimum p_ref leży między próbkami prognozy (1 ms); bez sumy siatek pik ma inny werdykt
    _, t2, v2 = csv(mag_d / "R_V2_EXP_pref.csv")
    _, tp2, _ = csv(prog_d / "V2.csv")
    tmin = t2[int(np.argmin(v2))]
    assert np.min(np.abs(tp2 - tmin)) > 4e-4 and K["V2_bez_sumy_siatek"]["pik_dp"]["werdykt"] != E["V2"]["pik_dp"]["werdykt"]
    # V3: referencja p_abs z rampą p_ref; brak odjęcia, wzrost po obu stronach i znak odwrotny dają inne werdykty
    assert csv(mag_d / "R_V3_EXP.csv")[0] == "t_s,p_abs_Pa"
    assert K["V3_wzrost_obie"]["impuls_dp"]["werdykt"] != E["V3"]["impuls_dp"]["werdykt"]
    assert K["V3_ref_bez_odjecia"]["pik_dp"]["werdykt"] != E["V3"]["pik_dp"]["werdykt"]
    assert K["V1_znak_odwrotny"]["lacznie"] != WZ["lacznie"]["V1"]["werdykt"]
    # wybór 2: p_ref z prognozy dałby w V3 PASS (wybór wpływa na werdykt — zapisany w raporcie)
    assert K["V3_pref_z_prognozy"]["lacznie"] != WZ["lacznie"]["V3"]["werdykt"]


# ---------- kryterium 5: X1–X5 ----------
def _reszta_jak_W(out, r, v, zmienione):
    W, X = rejestr(out, r, "W"), rejestr(out, r, v)
    assert len(X) == len(W) == 16
    for a in X:
        if (a["obs_id"], a["etykieta"]) in zmienione:
            continue
        b = wiersz(W, a["obs_id"], a["etykieta"], a["metryka"])
        assert (a["werdykt"], a["kod"], a["ref_id"], a["e_pp"]) == (b["werdykt"], b["kod"], b["ref_id"], b["e_pp"]), (v, a["obs_id"], a["metryka"])


def _blok(out, r, v, q, kod, et="EXP", metryki=MET):
    rej = rejestr(out, r, v)
    for m in metryki:
        w = wiersz(rej, q, et, m)
        assert (w["werdykt"], w["kod"]) == ("BLOCKED", kod), (v, q, m, w["werdykt"], w["kod"], w["powod"])
        assert w["e_pp"] is None, (v, q, m)
    t = tabela(out, r, v)[q][et]
    assert (t["werdykt"], t["kod"]) == ("BLOCKED", kod), (v, q, et)
    return [wiersz(rej, q, et, m) for m in metryki]


def test_T22R_X1_pref_bez_pokrycia(k114_run):
    out, r = k114_run
    mag = wejscie(out, r, "X1")[1]
    _, t, _ = csv(mag / "R_V1_EXP_pref.csv")
    assert t[-1] < 0.11 - 1e-6 and J(mag / "R_V1_EXP.json")["sha256_p_ref"] == shaf(mag / "R_V1_EXP_pref.csv")
    _blok(out, r, "X1", "V1", "E_POKRYCIE_PREF")
    assert wiersz(rejestr(out, r, "X1"), "V1", "NUM")["werdykt"] == "PASS"          # NUM ma własną kopię p_ref
    _reszta_jak_W(out, r, "X1", {("V1", "EXP")})


def test_T22R_X2_brak_pref(k114_run):
    out, r = k114_run
    assert "plik_p_ref" not in J(wejscie(out, r, "X2")[1] / "R_V1_EXP.json")
    _blok(out, r, "X2", "V1", "E_BRAK_PREF")
    _reszta_jak_W(out, r, "X2", {("V1", "EXP")})


def test_T22R_X3_typ_cisnienia(k114_run):
    out, r = k114_run
    assert J(wejscie(out, r, "X3")[1] / "R_V2_EXP.json")["klucz"]["typ_cisnienia"] == "wzrost_od_zaplonu"
    for w in _blok(out, r, "X3", "V2", "E_NIEZGODNA_OBSERWACJA"):
        assert not w["polaczenie"] and {"ref_id": "R_V2_EXP", "pola": ["typ_cisnienia"]} in w["diagnoza"]
    _reszta_jak_W(out, r, "X3", {("V2", "EXP")})


def test_T22R_X4_pref_zmieniona(k114_run):
    out, r = k114_run
    mag = wejscie(out, r, "X4")[1]
    k = J(mag / "R_V3_EXP.json")
    assert k["sha256_p_ref"] != shaf(mag / k["plik_p_ref"]) and k["sha256"] == shaf(mag / k["plik"])
    for w in _blok(out, r, "X4", "V3", "E_REFERENCJA"):
        assert w["sha256_serii_p_ref"] == shaf(mag / k["plik_p_ref"])
    _reszta_jak_W(out, r, "X4", {("V3", "EXP")})


def test_T22R_X5_typ_spoza_M18(k114_run):
    out, r = k114_run
    prog_d, mag = wejscie(out, r, "X5")
    v1 = [o for o in J(prog_d / "prognoza.json")["obserwacje"] if o["obs_id"] == "V1"][0]
    assert v1["klucz"]["typ_cisnienia"] == "wzgledem_otoczenia" == J(mag / "R_V1_EXP.json")["klucz"]["typ_cisnienia"]
    for w in _blok(out, r, "X5", "V1", "E_TYP_CISNIENIA") + _blok(out, r, "X5", "V1", "E_TYP_CISNIENIA", "NUM", ("pik_dp",)):
        assert w["polaczenie"], w["metryka"]                                   # para zgodna, brak definicji Δp
    assert all(x["kod"] != "E_PROGNOZA" for x in rejestr(out, r, "X5"))
    _reszta_jak_W(out, r, "X5", {("V1", "EXP"), ("V1", "NUM")})


# ---------- kryterium 6: zgodność wstecz (K1: K11.1, K2: K11.2, K3: K11.3) ----------
def test_K1_K3_bez_zmian(k114_run):
    out, r = k114_run
    rej, tab = rejestr(out, r, "K1"), tabela(out, r, "K1")
    assert len(rej) == 8 and {w["metryka"] for w in rej} == {"pik_dp"}
    for c in WZ1["tabela_W"]:
        w = wiersz(rej, c["sonda"], c["etykieta"])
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
    rej, tab = rejestr(out, r, "K3"), tabela(out, r, "K3")
    assert len(rej) == 7
    for q, z in WZ3["EXP"].items():
        w = wiersz(rej, q, "EXP", "t_otw")
        assert (w["werdykt"], w["kod"]) == (z["werdykt"], z["kod"]) == (tab[q]["EXP"]["werdykt"], tab[q]["EXP"]["kod"]), q
        if z["e_ms"] is not None:
            assert w["e_ms"] == pytest.approx(z["e_ms"], abs=1e-6), q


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


def test_T22R_rejestr_i_pary(k114_run):
    out, r = k114_run
    zle, polaczone = [], 0
    for v in OCENY + ("K1", "K2", "K3"):
        prog_d, mag_d = wejscie(out, r, v)
        prog = {o["obs_id"]: o for o in J(prog_d / "prognoza.json")["obserwacje"]}
        fr = J(prog_d / "freeze.json")
        rej = rejestr(out, r, v)
        assert [w["nr"] for w in rej] == list(range(1, len(rej) + 1)), v
        if v in OCENY:
            assert {(w["obs_id"], w["etykieta"], w["metryka"]) for w in rej} == (
                {(q, "EXP", m) for q in OBS for m in MET} | {(q, "NUM", "pik_dp") for q in OBS}), v
        for w in rej:
            assert w["hash_freeze"] == fr["hash_freeze"] and w["sha256_serii_prognozy"] == shaf(prog_d / w["plik_prognozy"]), v
            assert w["ref_id"] != "R_V4_WZGL", (v, w["obs_id"], w["metryka"])          # pułapka F13 nigdy połączona
            if not w["polaczenie"]:
                assert w["e_pp"] is None and w["ref_id"] is None, (v, w["obs_id"])
                continue
            polaczone += 1
            karta = J(mag_d / w["karta_ref"])
            assert shaf(mag_d / w["karta_ref"]) == w["sha256_karty_ref"] and w["sha256_serii_ref"] == shaf(mag_d / karta["plik"])
            if not klucz_rowny(karta["klucz"], prog[w["obs_id"]]["klucz"]):
                zle.append((v, w["obs_id"], w["metryka"]))
    assert zle == [] and polaczone > 0
    assert sum(1 for w in rejestr(out, r, "W") if w["polaczenie"]) == 13


def test_wejscia_bez_zmian(k114_run):
    out, r = k114_run
    man = J(FIX / "manifest.json")["pliki"]
    for rel, s in man.items():
        assert shaf(FIX / rel) == s, rel
        k = f"inputs/fixture_TECH/K11_4/{rel}"
        assert r["wejscia_sha256"][k] == s and r["wejscia_sha256_po"][k] == s, rel


def test_przebieg_metadane_i_obraz(k114_run):
    out, r = k114_run
    assert r["rodzaj"] == "TECH" and r["stage"] == "K11" and len(r["code_sha256"]) == 64
    assert r["spec"]["file"] == "raporty/K11_4_specyfikacja.md" and r["spec"]["sha256"] == shaf(ROOT / r["spec"]["file"])
    assert r["run_id"] == out.name and r["run_id"].startswith("K11.4-")
    assert r["W"]["metryki"] == {"EXP": ["pik_dp", "impuls_dp", "nrmse"], "NUM": ["pik_dp"]}
    assert not (out / "wykres_blad.txt").exists()
    p = out / "K11_4_przebieg.png"
    assert p.is_file() and p.stat().st_size > 80_000
