"""K11.2 — metryki T22 w M18 (TECH): pik, impuls ∫max(Δp,0)dt i NRMSE = RMSE/(max(ref) − min(ref)) osobno, reguła U95, skala ≈0.
Kryteria: raporty/K11_2_specyfikacja.md. Wzorce czytane wyłącznie tutaj: tests/fixtures/K11_2_wzorzec.json (tools/wzorce_K11_2.py,
bez importu arcflash, ułamki dokładne z wierzchołków definicji). Źródłem werdyktów jest rejestr porównań na dysku; metryki liczy test
także niezależnie z plików CSV (NumPy, gęsta siatka 1 µs + próbki + zera odcinków). results.json służy do lokalizacji."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K11_2_wzorzec.json").read_text(encoding="utf-8"))
WZ1 = json.loads((ROOT / "tests/fixtures/K11_1_wzorzec.json").read_text(encoding="utf-8"))
FIX = ROOT / "inputs/fixture_TECH/K11_2"
OBS = ("Q1", "Q2", "Q3", "Q4", "Q5")
MET = ("pik_dp", "impuls_dp", "nrmse")
OCENY = ("W", "X1", "X2", "X3", "X4", "X5")
TOL_E = 1e-6                                  # p.p., kryterium 1
LIMIT, U95 = WZ["limit_pp"], WZ["U95_pp"]
JEDN = {"pik_dp": "Pa", "impuls_dp": "Pa·s", "nrmse": "Pa"}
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


def wiersz(rej: list[dict], q: str, et: str, m: str = "pik_dp") -> dict:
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
    assert L[0] == "t_s,p_abs_Pa"
    a = np.array([[float(x) for x in l.split(",")] for l in L[1:] if l.strip()])
    return a[:, 0], a[:, 1]


def dp_okna(p: Path, t_z: float, okno):
    t, v = csv(p)
    i0 = int(np.argmin(np.abs(t - t_z)))
    assert abs(t[i0] - t_z) < 1e-12
    a, b = t_z + okno[0], t_z + okno[1]
    assert t[0] <= a + 1e-12 and t[-1] >= b - 1e-12
    return t, v - v[i0], a, b


def siatka(a, b, *ts):
    g = [np.arange(a, b, 1e-6), np.array([a, b])] + [x[(x >= a) & (x <= b)] for x in ts]
    return np.unique(np.concatenate(g))


def zera(t, d, a, b):
    s = (d[:-1] * d[1:]) < 0
    z = t[:-1][s] - d[:-1][s] * (t[1:][s] - t[:-1][s]) / (d[1:][s] - d[:-1][s])
    return z[(z >= a) & (z <= b)]


def niez(pp: Path, pr: Path, t_z: float, okno) -> dict:
    tp, dp, a, b = dp_okna(pp, t_z, okno)
    tr, dr, _, _ = dp_okna(pr, t_z, okno)
    pik = lambda t, d: float(d[(t >= a - 1e-12) & (t <= b + 1e-12)].max())
    def imp(t, d):
        g = np.unique(np.concatenate([siatka(a, b, t), zera(t, d, a, b)]))
        return float(np.trapezoid(np.maximum(np.interp(g, t, d), 0.0), g))
    g = siatka(a, b, tp, tr)
    dd = np.interp(g, tp, dp) - np.interp(g, tr, dr)
    rmse = math.sqrt(float(np.sum(np.diff(g) * (dd[:-1] ** 2 + dd[:-1] * dd[1:] + dd[1:] ** 2) / 3.0)) / (b - a))
    gr = siatka(a, b, tr)
    zr = np.interp(gr, tr, dr)
    return {"pik_dp": (pik(tp, dp), pik(tr, dr)), "impuls_dp": (imp(tp, dp), imp(tr, dr)),
            "nrmse": (rmse, float(zr.max() - zr.min()))}


# ---------- kryterium 8: funkcje (bez przebiegu, wartości ręczne) ----------
def test_U_impuls_zero_w_odcinku():
    from arcflash.ocena import impuls_dp
    assert impuls_dp([0.0, 2.0], [10.0, -10.0]) == pytest.approx(5.0, abs=1e-12)    # zero w 1 s: ½·10·1
    assert impuls_dp([0.0, 2.0], [-10.0, 10.0]) == pytest.approx(5.0, abs=1e-12)
    assert impuls_dp([0.0, 1.0], [2.0, 4.0]) == pytest.approx(3.0, abs=1e-12)
    assert impuls_dp([0.0, 1.0], [-2.0, -4.0]) == 0.0


def test_U_rmse_siatki_niezgodne():
    from arcflash.ocena import rmse_okna
    assert rmse_okna([0.0, 1.0], [3.0, 3.0], [0.0, 0.3, 1.0], [0.0, 0.0, 0.0], 1.0) == pytest.approx(3.0, abs=1e-12)
    # d = t na [0; 1]: ∫t² = 1/3 → RMSE = √(1/3)
    assert rmse_okna([0.0, 1.0], [0.0, 1.0], [0.0, 0.7, 1.0], [0.0, 0.0, 0.0], 1.0) == pytest.approx(math.sqrt(1 / 3), abs=1e-12)


def test_U_okno_pokrycie_i_granica():
    from arcflash.ocena import OcenaError, okno_dp, pik_dp
    tw, dw = okno_dp([0.0, 0.04, 0.12], [100.0, 110.0, 150.0], 0.0, [0.0, 0.1])
    assert tw[-1] == pytest.approx(0.1, abs=1e-15) and dw[-1] == pytest.approx(40.0, abs=1e-9) and len(tw) == 3
    for f in (okno_dp, pik_dp):
        with pytest.raises(OcenaError) as e:
            f([0.0, 0.05], [100.0, 120.0], 0.0, [0.0, 0.1])
        assert e.value.kod == "E_POKRYCIE"


# ---------- kryterium 1: metryki osobno (20/20) ----------
def test_T22_metryki_osobno(k112_run):
    out, r = k112_run
    rej = rejestr(out, r, "W")
    ok = 0
    for q in OBS:
        for m in MET:
            w, z = wiersz(rej, q, "EXP", m), WZ["EXP"][q][m]
            assert w["polaczenie"] and w["ref_id"] == f"R_{q}_EXP", (q, m)
            assert (w["werdykt"], w["kod"]) == (z["werdykt"], z["kod"]), (q, m, w["werdykt"], w["kod"], w["powod"])
            if z["e_pp"] is not None:
                assert w["e_pp"] == pytest.approx(z["e_pp"], abs=TOL_E), (q, m)
                assert w["U95_pp"] == U95 and w["limit_pp"] == LIMIT
                assert w["przedzial_pp"] == pytest.approx([w["e_pp"] - U95, w["e_pp"] + U95], abs=1e-12)
            else:
                assert w["e_pp"] is None
            ok += 1
    n = wiersz(rej, "Q1", "NUM")
    assert (n["werdykt"], n["kod"], n["ref_id"]) == ("PASS", None, "R_Q1_NUM")
    assert n["e_pp"] == pytest.approx(WZ["NUM"]["Q1"]["pik_dp"]["e_pp"], abs=TOL_E)
    ok += 1
    for q in OBS[1:]:
        w = wiersz(rej, q, "NUM")
        assert (w["werdykt"], w["kod"]) == ("BLOCKED", "E_BRAK_REFERENCJI")
        ok += 1
    assert ok == 20
    assert not [x for x in rej if x["etykieta"] == "NUM" and x["metryka"] != "pik_dp"]          # NUM tylko pik (T25)
    assert wiersz(rej, "Q2", "EXP", "impuls_dp")["e_pp"] is not None                           # metryka i U95 także przy FAIL


# ---------- kryterium 2: werdykt łączny T22 ----------
def test_T22_werdykt_laczny(k112_run):
    out, r = k112_run
    tab, rej = tabela(out, r, "W"), rejestr(out, r, "W")
    for q in OBS:
        t = tab[q]["EXP"]
        assert (t["werdykt"], t["kod"]) == (WZ["lacznie"][q]["werdykt"], WZ["lacznie"][q]["kod"]), q
        ws = [wiersz(rej, q, "EXP", m)["werdykt"] for m in MET]                                  # reguła łączenia na rejestrze
        assert t["werdykt"] == ("FAIL" if "FAIL" in ws else "PASS" if set(ws) == {"PASS"} else "BLOCKED")
        assert {m: t["metryki"][m]["werdykt"] for m in MET} == dict(zip(MET, ws))
        assert r["W"]["tabela"][q]["EXP"]["werdykt"] == t["werdykt"]
    assert sum(tab[q]["EXP"]["werdykt"] == WZ["lacznie"][q]["werdykt"] for q in OBS) == 5


# ---------- kryterium 3: błąd bezwzględny i mianowniki ----------
def test_T22_blad_bezwzgledny(k112_run):
    out, r = k112_run
    rej = rejestr(out, r, "W")
    for q in OBS:
        for m in MET:
            w, z = wiersz(rej, q, "EXP", m), WZ["EXP"][q][m]
            assert w["jednostka_bezwzgl"] == JEDN[m]
            assert zgodne(w["blad_bezwzgl"], z["blad_bezwzgl"]), (q, m, w["blad_bezwzgl"], z["blad_bezwzgl"])
            assert zgodne(w["mianownik"], z["mianownik"]), (q, m, w["mianownik"], z["mianownik"])
            assert zgodne(w["wart_ref"], z["wart_ref"]), (q, m)
            if m != "nrmse":
                assert zgodne(w["wart_pred"], z["wart_pred"]), (q, m)
    assert wiersz(rej, "Q5", "EXP", "impuls_dp")["blad_bezwzgl"] == pytest.approx(0.9, abs=1e-9)    # przy E_SKALA też zapisany


# ---------- kryterium 4: odczyt niezależny z CSV ----------
def test_T22_odczyt_niezalezny(k112_run):
    out, r = k112_run
    prog_d, mag_d = wejscie(out, r, "W")
    prog = {o["obs_id"]: o for o in J(prog_d / "prognoza.json")["obserwacje"]}
    n = 0
    for q in OBS:
        kl = prog[q]["klucz"]
        x = niez(prog_d / prog[q]["plik"], mag_d / J(mag_d / f"R_{q}_EXP.json")["plik"], kl["t_zaplonu_s"], kl["okno_s"])
        rej = rejestr(out, r, "W")
        for m in ("pik_dp", "impuls_dp"):
            w = wiersz(rej, q, "EXP", m)
            assert zgodne(w["wart_pred"], x[m][0]) and zgodne(w["wart_ref"], x[m][1]), (q, m, w["wart_pred"], w["wart_ref"], x[m])
            n += 1
        w = wiersz(rej, q, "EXP", "nrmse")
        assert zgodne(w["blad_bezwzgl"], x["nrmse"][0]) and zgodne(w["mianownik"], x["nrmse"][1]), (q, w["blad_bezwzgl"], x["nrmse"])
        if w["e_pp"] is not None:
            assert w["e_pp"] == pytest.approx(x["nrmse"][0] / x["nrmse"][1] * 100, rel=1e-9)
        n += 1
    assert n == 15


def test_T22_kryterium_widzi_wielkosc(k112_run):
    """Dane rozróżniają błędne implementacje (spec: kontrola, że kryterium widzi wielkość)."""
    out, r = k112_run
    prog_d, mag_d = wejscie(out, r, "W")
    t_z, (a0, b0) = 0.01, (0.0, 0.1)
    a, b = t_z + a0, t_z + b0
    t1, v1 = csv(mag_d / "R_Q1_EXP.csv")
    i0 = int(np.argmin(np.abs(t1 - t_z)))
    assert (v1[t1 > b] - v1[i0]).max() > 1.2 * 40000.0                       # szpilka po oknie > pik
    assert v1[0] - v1[i0] == pytest.approx(-500.0, abs=1e-6)                 # dryf przed zapłonem: p[0] ≠ p(t_z)
    t2, v2 = csv(mag_d / "R_Q2_EXP.csv")
    i2 = int(np.argmin(np.abs(t2 - t_z)))
    assert (v2[t2 < t_z] - v2[i2]).max() > 15000.0                          # szpilka przed zapłonem
    assert not np.any(np.abs(t2 - b) < 1e-9) and np.interp(b, t2, v2 - v2[i2]) == pytest.approx(4000.0, abs=1e-6)
    t4, v4 = csv(mag_d / "R_Q4_EXP.csv")
    d4 = v4 - v4[int(np.argmin(np.abs(t4 - t_z)))]
    z = zera(t4, d4, a, b)
    assert len(z) == 1 and np.min(np.abs(t4 - z[0])) > 1e-4                 # zero między próbkami (≥0,1 ms od próbki)
    assert abs(WZ["kontrole"]["Q4_impuls_bez_obciecia_e_pp"] - WZ["EXP"]["Q4"]["impuls_dp"]["e_pp"]) > 1.0
    assert abs(WZ["kontrole"]["Q4_nrmse_mianownik_max_e_pp"] - WZ["EXP"]["Q4"]["nrmse"]["e_pp"]) > 1.0
    # RMSE po próbkach referencji (bez wag czasu) ≠ ważone czasem na siatce nierównomiernej
    tp, vp = csv(prog_d / "Q2.csv")
    dpp = vp - vp[int(np.argmin(np.abs(tp - t_z)))]
    m = (t2 >= a) & (t2 <= b)
    rmse_pr = math.sqrt(float(np.mean((np.interp(t2[m], tp, dpp) - (v2 - v2[i2])[m]) ** 2)))
    assert abs(rmse_pr - WZ["EXP"]["Q2"]["nrmse"]["blad_bezwzgl"]) > 0.01 * WZ["EXP"]["Q2"]["nrmse"]["blad_bezwzgl"]


# ---------- kryterium 5: X1–X5 ----------
def _reszta_jak_W(out, r, v, zmienione):
    W, X = rejestr(out, r, "W"), rejestr(out, r, v)
    assert len(X) == len(W) == 20
    for a in X:
        if (a["obs_id"], a["etykieta"]) in zmienione:
            continue
        b = wiersz(W, a["obs_id"], a["etykieta"], a["metryka"])
        assert (a["werdykt"], a["kod"], a["ref_id"], a["e_pp"]) == (b["werdykt"], b["kod"], b["ref_id"], b["e_pp"]), (v, a["obs_id"], a["metryka"])


def test_T22_X1_bez_ekstrapolacji(k112_run):
    out, r = k112_run
    mag = wejscie(out, r, "X1")[1]
    t, _ = csv(mag / "R_Q1_EXP.csv")
    assert t[-1] <= 0.09 + 1e-12 and J(mag / "R_Q1_EXP.json")["sha256"] == shaf(mag / "R_Q1_EXP.csv")
    rej = rejestr(out, r, "X1")
    for m in MET:
        w = wiersz(rej, "Q1", "EXP", m)
        assert (w["werdykt"], w["kod"], w["e_pp"]) == ("BLOCKED", "E_POKRYCIE", None), m
    assert (tabela(out, r, "X1")["Q1"]["EXP"]["werdykt"], tabela(out, r, "X1")["Q1"]["EXP"]["kod"]) == ("BLOCKED", "E_POKRYCIE")
    _reszta_jak_W(out, r, "X1", {("Q1", "EXP")})


def test_T22_X2_brak_U95_impulsu(k112_run):
    out, r = k112_run
    k = J(wejscie(out, r, "X2")[1] / "R_Q2_EXP.json")["metryki"]
    assert "U95_pp" not in k["impuls_dp"] and k["pik_dp"]["U95_pp"] == U95
    rej, W = rejestr(out, r, "X2"), rejestr(out, r, "W")
    w = wiersz(rej, "Q2", "EXP", "impuls_dp")
    assert (w["werdykt"], w["kod"]) == ("BLOCKED", "E_BRAK_U95")
    assert w["e_pp"] == pytest.approx(WZ["EXP"]["Q2"]["impuls_dp"]["e_pp"], abs=TOL_E)
    for m in ("pik_dp", "nrmse"):
        assert (wiersz(rej, "Q2", "EXP", m)["werdykt"], wiersz(rej, "Q2", "EXP", m)["e_pp"]) == \
               (wiersz(W, "Q2", "EXP", m)["werdykt"], wiersz(W, "Q2", "EXP", m)["e_pp"])
    t = tabela(out, r, "X2")["Q2"]["EXP"]
    assert (t["werdykt"], t["kod"]) == ("BLOCKED", "E_BRAK_U95")                     # nie FAIL
    _reszta_jak_W(out, r, "X2", {("Q2", "EXP")})


def test_T22_X3_karta_tylko_pik(k112_run):
    out, r = k112_run
    k = J(wejscie(out, r, "X3")[1] / "R_Q1_EXP.json")
    assert "metryki" not in k and k["metryka"] == "pik_dp"
    rej = rejestr(out, r, "X3")
    assert wiersz(rej, "Q1", "EXP")["werdykt"] == "PASS"
    for m in ("impuls_dp", "nrmse"):
        assert (wiersz(rej, "Q1", "EXP", m)["werdykt"], wiersz(rej, "Q1", "EXP", m)["kod"]) == ("BLOCKED", "E_BRAK_METRYKI")
    t = tabela(out, r, "X3")["Q1"]["EXP"]
    assert (t["werdykt"], t["kod"]) == ("BLOCKED", "E_BRAK_METRYKI")                 # nie PASS na samym piku
    _reszta_jak_W(out, r, "X3", {("Q1", "EXP")})


def test_T22_X4_prognoza_za_krotka(k112_run):
    out, r = k112_run
    prog = wejscie(out, r, "X4")[0]
    t, _ = csv(prog / "Q1.csv")
    assert t[-1] == pytest.approx(0.1, abs=1e-12) and J(prog / "freeze.json")["hash_freeze"] != J(FIX / "prognoza/freeze.json")["hash_freeze"]
    rej = rejestr(out, r, "X4")
    assert all(w["kod"] != "E_PROGNOZA" for w in rej)                                # pakiet zamrożony poprawnie
    for et, ms in (("EXP", MET), ("NUM", ("pik_dp",))):
        for m in ms:
            w = wiersz(rej, "Q1", et, m)
            assert (w["werdykt"], w["kod"]) == ("BLOCKED", "E_POKRYCIE"), (et, m)
    _reszta_jak_W(out, r, "X4", {("Q1", "EXP"), ("Q1", "NUM")})


def test_T22_X5_skala_nrmse(k112_run):
    out, r = k112_run
    k = J(wejscie(out, r, "X5")[1] / "R_Q1_EXP.json")["metryki"]
    rej = rejestr(out, r, "X5")
    w = wiersz(rej, "Q1", "EXP", "nrmse")
    assert k["nrmse"]["skala_min"] >= w["mianownik"]
    assert (w["werdykt"], w["kod"], w["e_pp"]) == ("BLOCKED", "E_SKALA", None)
    assert zgodne(w["blad_bezwzgl"], WZ["EXP"]["Q1"]["nrmse"]["blad_bezwzgl"])
    for m in ("pik_dp", "impuls_dp"):
        assert wiersz(rej, "Q1", "EXP", m)["werdykt"] == "PASS"
    assert tabela(out, r, "X5")["Q1"]["EXP"]["werdykt"] == "BLOCKED"
    _reszta_jak_W(out, r, "X5", {("Q1", "EXP")})


# ---------- kryterium 6: zgodność wstecz (dane K11.1, metryki domyślne) ----------
def test_K_tabela_K111_bez_zmian(k112_run):
    out, r = k112_run
    rej = rejestr(out, r, "K")
    assert len(rej) == 8 and {w["metryka"] for w in rej} == {"pik_dp"}
    tab = tabela(out, r, "K")
    for c in WZ1["tabela_W"]:
        w = wiersz(rej, c["sonda"], c["etykieta"])
        assert (w["werdykt"], w["kod"], w["ref_id"]) == (c["werdykt"], c["kod"], c["ref_id"]), c
        t = tab[c["sonda"]][c["etykieta"]]
        assert (t["werdykt"], t["kod"], t["e_pp"]) == (w["werdykt"], w["kod"], w["e_pp"])
        if c["ref_id"]:
            assert w["e_pp"] == pytest.approx(WZ1["e_pp"][c["ref_id"]], abs=TOL_E)


# ---------- kryterium 7: rejestr ----------
def klucz_rowny(a: dict, b: dict) -> bool:
    if any(a[k] != b[k] for k in POLA_TEKST):
        return False
    for k in POLA_LICZBY:
        x = a[k] if isinstance(a[k], list) else [a[k]]
        y = b[k] if isinstance(b[k], list) else [b[k]]
        if len(x) != len(y) or any(abs(p - q) > 1e-12 for p, q in zip(x, y)):
            return False
    return True


def test_T22_rejestr_i_pary(k112_run):
    out, r = k112_run
    zle, polaczone = [], 0
    for v in OCENY + ("K",):
        prog_d, mag_d = wejscie(out, r, v)
        prog = {o["obs_id"]: o for o in J(prog_d / "prognoza.json")["obserwacje"]}
        fr = J(prog_d / "freeze.json")
        rej = rejestr(out, r, v)
        assert [w["nr"] for w in rej] == list(range(1, len(rej) + 1)), v
        if v != "K":
            assert {(w["obs_id"], w["etykieta"], w["metryka"]) for w in rej} == \
                   {(q, "EXP", m) for q in OBS for m in MET} | {(q, "NUM", "pik_dp") for q in OBS}, v
        for w in rej:
            assert w["hash_freeze"] == fr["hash_freeze"] and w["sha256_serii_prognozy"] == shaf(prog_d / w["plik_prognozy"]), v
            if not w["polaczenie"]:
                assert w["e_pp"] is None and w["ref_id"] is None, (v, w["obs_id"])
                continue
            polaczone += 1
            karta = J(mag_d / w["karta_ref"])
            assert shaf(mag_d / w["karta_ref"]) == w["sha256_karty_ref"] and w["sha256_serii_ref"] == shaf(mag_d / karta["plik"])
            if not klucz_rowny(karta["klucz"], prog[w["obs_id"]]["klucz"]):
                zle.append((v, w["obs_id"], w["metryka"]))
    assert zle == [] and polaczone > 0
    assert sum(1 for w in rejestr(out, r, "W") if w["polaczenie"]) == 16


def test_wejscia_bez_zmian(k112_run):
    out, r = k112_run
    man = J(FIX / "manifest.json")["pliki"]
    for rel, s in man.items():
        assert shaf(FIX / rel) == s, rel
        k = f"inputs/fixture_TECH/K11_2/{rel}"
        assert r["wejscia_sha256"][k] == s and r["wejscia_sha256_po"][k] == s, rel


def test_przebieg_metadane_i_obraz(k112_run):
    out, r = k112_run
    assert r["rodzaj"] == "TECH" and r["stage"] == "K11" and len(r["code_sha256"]) == 64
    assert r["spec"]["file"] == "raporty/K11_2_specyfikacja.md" and r["spec"]["sha256"] == shaf(ROOT / r["spec"]["file"])
    assert r["run_id"] == out.name and r["run_id"].startswith("K11.2-")
    assert r["W"]["metryki"] == {"EXP": list(MET), "NUM": ["pik_dp"]}
    assert not (out / "wykres_blad.txt").exists()
    p = out / "K11_2_przebieg.png"
    assert p.is_file() and p.stat().st_size > 80_000
