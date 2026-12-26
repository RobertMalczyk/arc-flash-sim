"""K08.4 etap O (P11) — digitalizacja ΔPRE Tanaki (rys. 2) i ocena zamrożonej predykcji E3: T22 (D02) i T51 (M18).
Kryteria: raporty/K08_4_specyfikacja.md §5–§9 (K1–K13, X11–X20), §10 (TECH T-A…T-F). Odczyt niezależny: test sam liczy SHA i hash
kanoniczny manifestu predykcji, kolejność wpisów praca_ai, MNK kalibracji z par, odległości A–B z CSV (kod testu K08.3), łamaną,
metryki, wygładzenie i składniki referencji (kod testu K06.9), X_E z rekordu mocy, U95 własnym MC tym samym ziarnem, regułę D02
i werdykt strzału. Składnik położenia E3 liczy funkcjami odebranymi w K06.8 na własnym odczycie sond. Stałe ze spec., nie z results.
Brak przebiegu lub źródła → pytest.fail."""
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

import test_k06_9 as T69
import test_k08_3 as T3

ROOT = Path(__file__).resolve().parents[1]
SPEC_REL = "raporty/K08_4_specyfikacja.md"
UZUP_REL = "raporty/K08_4_uzupelnienie_O.md"
PRACA_REL = "rejestr/praca_ai.jsonl"
KARTA_PRE_REL = "inputs/przypadki/TANAKA-E3/rys2_karta_PRE.json"
KARTA_X_REL = "inputs/przypadki/TANAKA-E3/rys2_karta.json"
K083D = "runs/K08.3d-20261214T103458-fac60042"
K072 = "runs/K07.2-20261213T211533-0b1d495d"
SHA = {   # spec. §3 (etap O)
    KARTA_X_REL: "868dbb93c437117b1993b28541760161644502d43a2f99e6067902fc0a3f6dd3",
    "inputs/S07/ieejpes-128-12-1561.pdf": "ac94110904d05551e179b81b46aea214afcea7ce0228d649b53c813029252f74",
    f"{K083D}/results.json": "a037561b6918a202820af4b9fbeda1177c49994c7d940f4360a1f666fed66697",
    f"{K083D}/wejscie_P11/P_TANAKA-E3.csv": "4dbcb1f3529a2e33cd6c8ff671f25d26ae4a5b93158ba59175990c8c6b8613e2",
    f"{K072}/etap0.json": "f8db1c4303793d125e19d8d1bf206d81e3c34726ca91de8a7d8ef4a3cbf0033b",
    "runs/ZAMROZENIE-E3-20261214T065508-035d5a14/zamrozenie_E3.json": "a45aaa4af03b5e1719f772dfe501b39dfcbe545fc32d940a6e6aa5315dd5b7f6",
    "runs/ZAMROZENIE-E3-v2-20261214T090642/zamrozenie_E3_v2.json": "44f3875c47056267bc8b44e566b131116aebe7aa10ff662468944d90b754318c",
}
KP_CAL = 0.5329397750805427
KANAL = "TANAKA-E3-dPRE"
T_K, D, LIMIT_PP = 0.1401, 1e-5, 15.0
E_PUB_SPEC = 270754.03
MC = (1_000_000, 20261215, 0.95)
SKALA_MIN = {"pik_dp": 1000.0, "impuls_dp": 10.0, "nrmse": 1000.0}
MET = ("pik_Pa", "impuls_Pa_s", "krzywa")
SKL_MOD = ("h", "dt", "polozenie", "strefa", "schemat")
SKL_REF = ("AB", "rozdzielczosc", "zegar", "rozbieznosc")
M18_Q = {"pik_dp": "pik_Pa", "impuls_dp": "impuls_Pa_s", "nrmse": "krzywa"}
X_OCZ = {"X11": "E_KOLEJNOSC", "X12": "E_PREDYKCJA", "X13": "E_BRAK_JEDNOSTKI", "X14": "E_JEDNOSTKA_OSI", "X15": "E_DZIEDZINA",
         "X16": "E_POKRYCIE", "X19": "E_ZAPIS"}
KLUCZ = {"rodzina": "Tanaka2008", "przypadek": "E3", "sensor_id": "PRE", "wielkosc": "p", "typ_cisnienia": "wzgledne_p_ref",
         "typ_obserwacji": "sonda_scienna", "frame_id": "rama_E3", "xyz_rama_m": [0.55, 0.0, 0.0], "t_zaplonu_s": 0.0}


def shaf(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def kanon(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def zrodlo(rel) -> Path:
    p = ROOT / rel
    if not p.exists():
        pytest.fail(f"brak pliku źródłowego {rel}")
    return p


def js(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def jl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def csv_kol(p):
    rows = Path(p).read_text(encoding="utf-8").splitlines()
    return rows[0].split(","), np.array([[float(x) for x in r.split(",")] for r in rows[1:] if r.strip()])


def wzgl(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def d02(e_pp, u_pp):
    if e_pp + u_pp <= LIMIT_PP:
        return "PASS"
    if e_pp - u_pp > LIMIT_PP:
        return "FAIL"
    return "BLOCKED"


def strzal(ws):
    return "FAIL" if "FAIL" in ws else ("PASS" if all(w == "PASS" for w in ws) else "BLOCKED")


def u95(c):
    """Własne MC: X_i ~ U(−c_i; c_i), kwantyl 0,95 z |ΣX| (N, ziarno spec. §6)."""
    rng = np.random.default_rng(MC[1])
    X = rng.uniform(-1.0, 1.0, size=(MC[0], len(c))) * np.asarray(c, float)
    return float(np.quantile(np.abs(X.sum(axis=1)), MC[2]))


def imp0(t, y):
    g = np.maximum(np.r_[0.0, y], 0.0)
    return float(np.sum(0.5 * (g[1:] + g[:-1]) * np.diff(np.r_[0.0, t])))


def siatka(T):
    return np.arange(1, int(np.floor(T / D + 1e-9)) + 1) * D


def wpisy(rodzaj, zadanie="K08.4"):
    return [w for w in jl(zrodlo(PRACA_REL)) if w.get("zadanie") == zadanie and w.get("rodzaj") == rodzaj]


@pytest.fixture(scope="module")
def R(k084_run):
    out, r = k084_run
    if r.get("blad"):
        pytest.fail(f"przebieg z błędem: {r['blad']}")
    return out, r


@pytest.fixture(scope="module")
def P(R):
    """Przebieg etapu P (odbiorowy, cfd) wskazany przez przebieg O."""
    _, r = R
    p = Path(r["p_run"])
    p = p if p.is_absolute() else ROOT / p
    if not (p / "manifest_predykcji.json").is_file():
        pytest.fail(f"brak przebiegu P: {p}")
    return p, js(p / "results.json")


@pytest.fixture(scope="module")
def W(R, P):
    """Własne odczyty: ścieżki A i B, krzywe, okno, seria modelu, metryki i e (spec. §5–§6)."""
    out, r = R
    p_dir, _ = P
    k3d = js(zrodlo(f"{K083D}/results.json"))
    kx = js(zrodlo(KARTA_X_REL))
    o = {}
    for s in ("A", "B"):
        h, a = csv_kol(out / "kanaly" / f"{KANAL}_{s}.csv")
        assert h == ["t_s", "cisnienie_Pa"], h
        o[s] = (a[:, 0], a[:, 1])
    tA, yA = o["A"]
    tB, yB = o["B"]
    # zegar (R-E3-9, K06.9 §6): δx_ref = δx_moc = max(reszta_x A; B)/100 × rozpiętość_x; Δx_kol z A w (0; 2] ms; m = 0; 1/f_s pominięte
    K4x = k3d["kontrole"]["K4"]
    c0 = min(q["kolumny_px"][0] for q in kx["panele"])
    c1 = max(q["kolumny_px"][1] for q in kx["panele"])
    dx = max(K4x["A"]["x"]["reszta_max_pp"], K4x["B"]["x"]["reszta_max_pp"]) / 100.0 * abs(K4x["A"]["x"]["b"]) * (c1 - c0)
    tp = tA[tA > 0.0]
    u = np.unique(tp[tp <= 2e-3])
    if u.size < 2:      # luka ucięcia A po zapłonie → pierwsze 2 ms ścieżki A po zerze (odstępstwo od spec. §6, raport K08.4)
        u = np.unique(tp[tp <= tp.min() + 2e-3])
    dxk = float(np.median(np.diff(u)))
    a = dx + dx + dxk + 0.0
    T = min(T_K, min(float(tA.max()), float(tB.max())) - a)
    U = siatka(T)
    krA = T69.Kr(tA, yA, konw=not bool(tA.min() <= 0.0))
    krB = T69.Kr(tB, yB, konw=not bool(tB.min() <= 0.0))
    hs, s = csv_kol(p_dir / "seria_S_E3.csv")
    assert hs == ["t_s", "dp_Pa"] and s.shape[0] >= U.size
    assert np.max(np.abs(s[:U.size, 0] - U)) <= 1e-9
    m = s[:U.size, 1]
    Mr = T69.met(krA, T)
    Mm = {"pik_Pa": float(m.max()), "impuls_Pa_s": imp0(U, m), "zakres_Pa": float(m.max() - m.min())}
    f = krA.f(U)
    e = {"pik_Pa": abs(Mm["pik_Pa"] - Mr["pik_Pa"]) / Mr["pik_Pa"], "impuls_Pa_s": abs(Mm["impuls_Pa_s"] - Mr["impuls_Pa_s"]) / Mr["impuls_Pa_s"],
         "krzywa": float(np.sqrt(np.mean((m - f) ** 2)) / Mr["zakres_Pa"])}
    return {"tA": tA, "yA": yA, "tB": tB, "yB": yB, "dx": dx, "dxk": dxk, "a": a, "T": T, "U": U, "krA": krA, "krB": krB, "m": m,
            "Mr": Mr, "Mm": Mm, "e": e, "k3d": k3d, "kx": kx}


# ======================= K1 wejścia =======================
def test_K1_wejscia(R):
    out, r = R
    K1 = r["kontrole"]["K1"]
    for rel, s in SHA.items():
        assert shaf(zrodlo(rel)) == s, rel
        assert K1["sha_przed"][rel] == s, rel
    assert js(zrodlo(f"{K083D}/results.json"))["wejscia"][KARTA_X_REL]["sha256"] == SHA[KARTA_X_REL]
    wk = wpisy("karta_rys2_PRE")                       # wersje karty: rozstrzyga ostatni wpis
    assert wk and wk[-1]["sha256"] == shaf(zrodlo(KARTA_PRE_REL)) == K1["sha_przed"][KARTA_PRE_REL]
    for rel in (KARTA_PRE_REL, KARTA_X_REL):
        assert shaf(out / "wejscia" / Path(rel).name) == shaf(zrodlo(rel)), rel
    # uzupełnienie etapu O: ostatni wpis uzupelnienie_spec (K08.4) z SHA pliku, przed startem przebiegu O; SHA w results (recenzent, uwaga 3)
    wu = wpisy("uzupelnienie_spec")
    assert wu and wu[-1]["plik"] == UZUP_REL and wu[-1]["sha256"] == shaf(zrodlo(UZUP_REL))
    assert datetime.fromisoformat(wu[-1]["czas"]) < datetime.fromisoformat(r["started"])
    assert r["spec"]["uzupelnienie_O"] == {"file": UZUP_REL, "sha256": wu[-1]["sha256"]} and K1["sha_przed"][UZUP_REL] == wu[-1]["sha256"]
    # manifest E3 v3 (składnik U95 „schemat”, K08.4a) = SHA z wpisu zamrozenie_przed_E3_v3 (uwaga 7)
    (w3,) = wpisy("zamrozenie_przed_E3_v3", "K08.4a")
    assert shaf(zrodlo(w3["plik"])) == w3["sha256"] == K1["sha_przed"][w3["plik"]]
    assert K1["zgodne_ze_spec"][UZUP_REL] is True and K1["zgodne_ze_spec"][w3["plik"]] is True
    assert K1["przed_rowne_po"] is True and K1["status"] == "PASS"


# ======================= K2 kolejność =======================
def test_K2_kolejnosc(R, P):
    out, r = R
    p_dir, rP = P
    m = js(p_dir / "manifest_predykcji.json")
    h = kanon({k: v for k, v in m.items() if k != "hash"})
    assert h == m["hash"]
    wp = wpisy("predykcja_zamrozona")
    assert len(wp) == 1, "wymagany dokładnie jeden wpis predykcja_zamrozona (K08.4)"
    assert wp[0]["hash_manifestu"] == h and wp[0]["sha256"] == shaf(p_dir / "manifest_predykcji.json") and wp[0]["run_id"] == rP["run_id"]
    for f, s in m["pliki"].items():
        assert shaf(p_dir / f) == s, f
    for f, s in m["kod"].items():
        assert shaf(zrodlo(f)) == s, f
    assert set(m["kod"]) == {"arcflash/k08_4p.py", "arcflash/siatka.py"} and m["kp"] == KP_CAL
    assert rP["tryb"] == "cfd" and rP["odbior"]["przebieg_P"] == "PASS" and rP["blad"] is None
    assert all(rP["kontrole"][f"P{i}"]["status"] == "PASS" for i in range(1, 11))
    wk = wpisy("karta_rys2_PRE")
    t = datetime.fromisoformat
    assert wk and all(t(wp[0]["czas"]) < t(w["czas"]) for w in wk) and t(wk[-1]["czas"]) < t(r["started"])
    assert r["kontrole"]["K2"]["wpis_karty"]["czas"] == wk[-1]["czas"] and r["kontrole"]["K2"]["wpis_karty"]["n_wersji"] == len(wk)
    # wpis predykcji po przebiegu P (zamrożenie wyniku, nie planu)
    assert t(rP["finished"]) < t(wp[0]["czas"])
    K2 = r["kontrole"]["K2"]
    assert K2["hash_manifestu"] == h and K2["wpis_predykcji"]["czas"] == wp[0]["czas"] and K2["status"] == "PASS"


# ======================= K3 karta PRE i kalibracje =======================
def test_K3_karta_i_kalibracje(R, W):
    out, r = R
    k = js(zrodlo(KARTA_PRE_REL))
    p = k["panel"]
    assert p["kanal_id"] == KANAL and p["wielkosc"] == "cisnienie" and p["jednostka"] == "kPa"
    assert f"[{p['jednostka']}]" in p["etykieta_osi"] and len(p["etykiety_y"]) >= 3
    assert k["karta_osi_x"] == {"plik": KARTA_X_REL, "sha256": SHA[KARTA_X_REL]}
    zak = W["kx"]["zakaz"]["wiersz_od_px"]
    assert p["wiersze_px"][0] >= zak - 20, "panel ΔPRE poniżej panelu ENG (wiersze ≥ ok. 990)"
    K3 = r["kontrole"]["K3"]
    for s in ("A", "B"):
        c = K3["kalibracja_y"][s]
        a, b = T3.mnk(c["pary_px"])
        assert abs(a - c["a"]) <= 1e-9 * max(1.0, abs(a)) and abs(b - c["b"]) <= 1e-9 * abs(b), s
        assert c["n_podzialek"] >= 3 and len(c["pary_px"]) == c["n_podzialek"], s
        assert {v for _, v in c["pary_px"]} <= {e["wartosc"] for e in p["etykiety_y"]}, s
        assert b < 0, s                                              # wartość rośnie ku górze obrazu
        kx3 = W["k3d"]["kontrole"]["K4"][s]["x"]
        assert K3["kalibracja_x"][s]["a"] == pytest.approx(kx3["a"], rel=0, abs=1e-12)
        assert K3["kalibracja_x"][s]["b"] == pytest.approx(kx3["b"], rel=0, abs=1e-15)
    assert K3["kalibracja_x_jak_K083d"] == {"A": True, "B": True} and K3["status"] == "PASS"


# ======================= K4 kwalifikacja referencji =======================
def test_K4_rozrzut_AB(R, W):
    out, r = R
    K4 = r["kontrole"]["K4"]
    K3 = r["kontrole"]["K3"]
    p = js(zrodlo(KARTA_PRE_REL))["panel"]
    tA, yA, tB, yB = W["tA"], W["yA"], W["tB"], W["yB"]
    assert shaf(out / "kanaly" / f"{KANAL}_A.csv") == K4["csv"]["A"] and shaf(out / "kanaly" / f"{KANAL}_B.csv") == K4["csv"]["B"]
    assert not (len(tA) == len(tB) and np.array_equal(tA, tB) and np.array_equal(yA, yB)), "B = kopia A"
    assert K4["n_A"] == len(tA) and K4["n_B"] == len(tB)
    kx, ky = K3["kalibracja_x"]["A"], K3["kalibracja_y"]["A"]
    ax_, ay_ = (tA - kx["a"]) / kx["b"], (yA / 1000.0 - ky["a"]) / ky["b"]
    bx, by = (tB - kx["a"]) / kx["b"], (yB / 1000.0 - ky["a"]) / ky["b"]
    msk = (bx >= ax_.min()) & (bx <= ax_.max())
    for z in p.get("strefy_px", []):
        c0, r0, c1, r1 = z["obszar"]
        msk &= ~((bx >= c0) & (bx <= c1) & (by >= r0) & (by <= r1))
    for g in K4["A"]["luki_s"] + K4["B"]["luki_s"]:
        msk &= ~((bx >= (g[0] - kx["a"]) / kx["b"] - T3.MARG) & (bx <= (g[1] - kx["a"]) / kx["b"] + T3.MARG))
    d = T3.odl_lamana(bx[msk], by[msk], ax_, ay_)
    mx, p95 = float(d.max()), float(np.percentile(d, 95))
    ab = K4["rozrzut_AB"]
    assert abs(mx - ab["max_px"]) <= 1e-6 and abs(p95 - ab["p95_px"]) <= 1e-6, (mx, ab["max_px"], p95, ab["p95_px"])
    st = "PASS" if (mx <= T3.PROG_MAX and p95 <= T3.PROG_P95 and len(tB) > 1.5 * len(tA)) else "FAIL"
    assert K4["prog_max_px"] == T3.PROG_MAX and K4["prog_p95_px"] == T3.PROG_P95
    assert K4["status"] == st
    emax = max(abs(e["wartosc"]) for e in p["etykiety_y"]) * 1000.0
    assert np.max(np.abs(yA)) <= 1.2 * emax and np.max(np.abs(yA)) >= 0.1 * emax


# ======================= K5 okno =======================
def test_K5_okno(R, P, W):
    out, r = R
    K5 = r["kontrole"]["K5"]
    z, ok = K5["zegar"], K5["okno"]
    assert wzgl(z["dx_ref_s"], W["dx"]) <= 1e-12 and wzgl(z["dx_kol_s"], W["dxk"]) <= 1e-12 and wzgl(z["a_s"], W["a"]) <= 1e-12
    assert z["m_znacznik_s"] == 0.0 and wzgl(ok["T_s"], W["T"]) <= 1e-12 and ok["n_U"] == W["U"].size
    assert ok["T_s"] <= T_K and W["T"] > 0.0
    assert K5["konwencja_A"] == (W["krA"].zero is not None) and K5["seria_prefiks_bitowo"] is True
    assert r["wynik"]["metryki_modelu"]["pik_Pa"] == float(W["m"].max())
    assert K5["status"] == "PASS"


# ======================= K6 metryki =======================
def test_K6_metryki_i_bledy(R, W):
    _, r = R
    w = r["wynik"]
    for q in MET:
        assert wzgl(w["e"][q], W["e"][q]) <= 1e-9, q
    for q in ("pik_Pa", "impuls_Pa_s", "zakres_Pa"):
        assert wzgl(w["metryki_referencji"][q], W["Mr"][q]) <= 1e-9, q
        assert wzgl(w["metryki_modelu"][q], W["Mm"][q]) <= 1e-9, q
    assert r["kontrole"]["K6"]["status"] == "PASS"


# ======================= K7 X_E =======================
def xe_wlasne(U, m, Mr):
    tp, Pp = np.loadtxt(zrodlo(f"{K083D}/wejscie_P11/P_TANAKA-E3.csv"), delimiter=",", skiprows=1, unpack=True)
    Ec = np.r_[0.0, np.cumsum(0.5 * (Pp[1:] + Pp[:-1]) * np.diff(tp))]
    Er = np.interp(U, tp, Ec)
    E_pub = js(zrodlo(f"{K083D}/results.json"))["kontrole"]["K7"]["E_ENG_J"]
    assert abs(E_pub - E_PUB_SPEC) <= 0.005
    dE = E_pub - Er[-1]
    r_ = Er + dE * Er / Er[-1]                           # brak przedziałów ucięcia: g = E_rek/E_rek(T)
    s = float(np.sum(Er * r_) / np.sum(Er * Er))
    ksz = {"pik_Pa": abs(s * Er.max() - r_.max()) / r_.max(), "impuls_Pa_s": abs(imp0(U, s * Er) - imp0(U, r_)) / imp0(U, r_),
           "krzywa": float(np.sqrt(np.mean((s * Er - r_) ** 2)) / (r_.max() - min(r_.min(), 0.0)))}
    c = abs(dE) / Er[-1]
    lvl = {"pik_Pa": c, "impuls_Pa_s": c, "krzywa": c * float(np.sqrt(np.mean(m * m))) / Mr["zakres_Pa"]}
    return ksz, lvl, dE, Er[-1]


def test_K7_X_E(R, W):
    _, r = R
    ksz, lvl, dE, E_T = xe_wlasne(W["U"], W["m"], W["Mr"])
    xe = r["wynik"]["X_E"]
    assert wzgl(xe["dE_J"], dE) <= 1e-9 and wzgl(xe["E_rek_T_J"], E_T) <= 1e-12
    for q in MET:
        assert abs(xe["X_E"][q] - ksz[q]) <= 1e-9 * max(ksz[q], 1e-6), q   # kształt ≈ 0 (g proporcjonalne do E_rek)
        assert wzgl(r["wynik"]["poziom"][q], lvl[q]) <= 1e-9, q
    assert r["kontrole"]["K7"]["status"] == "PASS"


# ======================= K8 składniki modelu =======================
def poz_E3_wlasne(p_dir, T):
    """Składnik położenia z 35 punktów R biegu E3 (definicja K06.8) funkcjami odebranymi w K06.8 na własnym odczycie sond."""
    from arcflash import k06_8, zbieznosc
    h, a = csv_kol(p_dir / "sondy_E3.csv")
    ids = h[1:]
    assert len(ids) == 36 and ids[0] == "S_E3" and sum(i.startswith("R") for i in ids) == 35
    t, f = a[:, 0], a[:, 1:]
    Mx = {s: zbieznosc.pik_impuls(t, f[:, j], (0.0, T)) for j, s in enumerate(ids)}
    iR = [s for s in ids if s.startswith("R")]
    o = {q: max(abs(Mx[p][q] - Mx["S_E3"][q]) / Mx["S_E3"][q] for p in iR) for q in ("pik_Pa", "impuls_Pa_s")}
    o["krzywa"] = max(k06_8.przesuniecie(t, f[:, ids.index(p)], t, f[:, 0], (0.0, T)) for p in iR)
    return o


def test_K8_skladniki_modelu(R, P, W):
    _, r = R
    p_dir, _ = P
    e0 = js(zrodlo(f"{K072}/etap0.json"))["skladniki_modelu"]
    v3w = wpisy("zamrozenie_przed_E3_v3", "K08.4a")
    assert len(v3w) == 1
    sch = js(zrodlo(v3w[0]["plik"]))["skladnik_U95_schemat"]
    poz = poz_E3_wlasne(p_dir, W["T"])
    sk = r["wynik"]["skladniki_modelu"]
    for q in MET:
        for s in ("h", "dt", "strefa"):
            assert sk[q][s] == e0[q][s], (q, s)
        assert sk[q]["schemat"] == sch[q] and sch[q] > 0, q
        assert wzgl(sk[q]["polozenie_E3"], poz[q]) <= 1e-12 if poz[q] > 0 else sk[q]["polozenie_E3"] == 0.0
        assert sk[q]["polozenie"] == max(e0[q]["polozenie"], sk[q]["polozenie_E3"]), q
    t09 = r["wynik"]["T09_E3"]
    assert t09["status"] == "BLOCKED" and t09["przyczyna"] and t09["warunek_odblokowania"]
    assert r["kontrole"]["K8"]["status"] == "PASS"


# ======================= K9 składniki referencji, U95, werdykty =======================
def ref_wlasne(r, W):
    """AB, rozdzielczość, zegar (kod testu K06.9), rozbieżność 0 („jeden render”)."""
    A, B, T, Mr = W["krA"], W["krB"], W["T"], W["Mr"]
    sk = {"AB": T69.skl(B, A, Mr, T)}
    K3 = r["kontrole"]["K3"]
    p = js(zrodlo(KARTA_PRE_REL))["panel"]
    bA = abs(K3["kalibracja_y"]["A"]["b"])
    res = max(K3["kalibracja_y"]["A"]["reszta_max_pp"], K3["kalibracja_y"]["B"]["reszta_max_pp"])
    dy = res / 100.0 * bA * (p["wiersze_px"][1] - p["wiersze_px"][0]) * 1000.0 + 0.5 * p["szerokosc_linii_px"] * bA * 1000.0 + 0.5 * bA * 1000.0
    sk["rozdzielczosc"] = {"pik_Pa": dy / Mr["pik_Pa"], "impuls_Pa_s": dy * T / Mr["impuls_Pa_s"], "krzywa": dy / Mr["zakres_Pa"]}
    zm, zp = T69.skl(A.sh(-W["a"]), A, Mr, T), T69.skl(A.sh(+W["a"]), A, Mr, T)
    sk["zegar"] = {q: max(zm[q], zp[q]) for q in MET}
    sk["rozbieznosc"] = {q: 0.0 for q in MET}
    return sk, dy


def test_K9_U95_i_werdykty(R, P, W):
    _, r = R
    p_dir, _ = P
    w = r["wynik"]
    skr, dy = ref_wlasne(r, W)
    for s in SKL_REF:
        for q in MET:
            assert wzgl(w["skladniki_referencji"][s][q], skr[s][q]) <= 1e-9 if skr[s][q] > 0 else w["skladniki_referencji"][s][q] == 0.0, (s, q)
    assert wzgl(w["skladniki_referencji"]["rozdzielczosc"]["dy_Pa"], dy) <= 1e-12
    ksz, lvl, _, _ = xe_wlasne(W["U"], W["m"], W["Mr"])
    sk = w["skladniki_modelu"]
    Mm, Mr = W["Mm"], W["Mr"]
    k4 = r["kontrole"]["K4"]["status"]
    ws = []
    for q in MET:
        sc = Mm["zakres_Pa"] / Mr["zakres_Pa"] if q == "krzywa" else Mm[q] / Mr[q]
        c = [sk[q][x] * sc for x in SKL_MOD] + [skr[x][q] for x in SKL_REF] + [ksz[q], lvl[q]]
        Up = w["U95_por"][q]
        assert len(Up["skladniki"]) == 11 and Up["ziarno"] == MC[1] and Up["n_probek"] == MC[0] and Up["kwantyl"] == MC[2]
        assert np.allclose(Up["skladniki"], c, rtol=1e-9, atol=1e-15), q
        u = u95(c)
        assert wzgl(Up["U95"], u) <= 1e-9, (q, Up["U95"], u)
        v = d02(100 * W["e"][q], 100 * u) if k4 == "PASS" else "BLOCKED"
        assert w["decyzje"][q]["werdykt"] == v, q
        ws.append(v)
    assert w["werdykt_strzalu"] == strzal(ws)
    # O3: składniki modelu ×10 (obserwacja; ta sama reguła)
    for q in MET:
        sc = Mm["zakres_Pa"] / Mr["zakres_Pa"] if q == "krzywa" else Mm[q] / Mr[q]
        c10 = [sk[q][x] * sc * 10.0 for x in SKL_MOD] + [skr[x][q] for x in SKL_REF] + [ksz[q], lvl[q]]
        assert wzgl(w["obserwacje"]["O3_model_x10"][q]["U95"], u95(c10)) <= 1e-9, q
    assert r["kontrole"]["K9"]["status"] == "PASS"


# ======================= K10 M18 =======================
def test_K10_M18(R, P, W):
    out, r = R
    from arcflash import ocena
    pd, mag = out / "m18" / "prognoza", out / "m18" / "magazyn"
    fr, prog = js(pd / "freeze.json"), js(pd / "prognoza.json")
    assert shaf(pd / "prognoza.json") == fr["sha256_prognozy"] and ocena.sprawdz_prognoze(pd)["ok"]
    assert kanon({k: v for k, v in fr.items() if k != "hash_freeze"}) == fr["hash_freeze"]
    (o,) = prog["obserwacje"]
    U, m = W["U"], W["m"]
    assert shaf(pd / o["plik"]) == o["sha256"] == fr["pliki"][o["plik"]]
    L = (pd / o["plik"]).read_text(encoding="utf-8").splitlines()
    assert L[0] == "t_s,p_rel_Pa" and L[1] == "0.0,0.0"
    d = np.array([[float(v) for v in ln.split(",")] for ln in L[2:]])
    assert np.array_equal(d[:, 0], U) and np.array_equal(d[:, 1], m)        # prefiks zamrożonej serii bitowo
    assert {k: o["klucz"][k] for k in KLUCZ} == KLUCZ and o["klucz"]["okno_s"] == [0.0, float(U[-1])]       # spec. §7
    p_dir, _ = P
    kP = js(p_dir / "prognoza" / "prognoza.json")["obserwacje"][0]["klucz"]                  # pozostałe pola = klucz etapu P
    assert {k: v for k, v in o["klucz"].items() if k != "okno_s"} == {k: v for k, v in kP.items() if k != "okno_s"}
    kr = js(mag / "R_E3_EXP.json")
    assert kr["klucz"] == o["klucz"] and kr["etykieta"] == "EXP" and shaf(mag / kr["plik"]) == kr["sha256"]
    for mt, q in M18_Q.items():
        assert kr["metryki"][mt]["skala_min"] == SKALA_MIN[mt]
        assert kr["metryki"][mt]["U95_pp"] == 100.0 * r["wynik"]["U95_por"][q]["U95"]
    G = np.union1d(np.union1d(U, [W["T"]]), W["tA"][(W["tA"] > 0) & (W["tA"] <= W["T"])])
    _, a = csv_kol(mag / kr["plik"])
    assert np.array_equal(a[:, 0], np.r_[0.0, G]) and np.allclose(a[:, 1], W["krA"].f(np.r_[0.0, G]), rtol=1e-12, atol=1e-9)
    assert not (mag / "R_E3_NUM.json").exists()
    rp = jl(out / "m18" / "wynik" / "rejestr_porownan.jsonl")
    pol = sorted((x["obs_id"], x["etykieta"], x["metryka"]) for x in rp if x["polaczenie"])
    assert pol == sorted(("E3", "EXP", q) for q in M18_Q)
    assert all(x["kod"] == "E_BRAK_REFERENCJI" for x in rp if not x["polaczenie"])
    assert not any(x.get("kod") == "E_NIEZGODNA_OBSERWACJA" for x in rp)
    for x in rp:
        assert x["sha256_serii_prognozy"] == shaf(pd / x["plik_prognozy"]) and x["hash_freeze"] == fr["hash_freeze"]
        if x["polaczenie"]:
            assert x["e_pp"] == pytest.approx(100 * abs(x["blad_bezwzgl"]) / x["mianownik"], rel=1e-12)
            assert x["werdykt"] == d02(x["e_pp"], x["U95_pp"]), x["metryka"]
    m18 = r["wynik"]["M18"]
    assert datetime.fromisoformat(m18["czas_zamrozenia"]) < datetime.fromisoformat(m18["magazyn_utworzony"])
    assert r["kontrole"]["K10"]["status"] == "PASS"


# ======================= K11 przypadki błędne =======================
def test_K11_przypadki_bledne(R):
    out, r = R
    X = r["kontrole"]["K11"]["przypadki"]
    for k, kod in X_OCZ.items():
        assert X[k]["status"] == "ODMOWA" and X[k]["kod"] == kod, (k, X[k])
    assert sum(X["X11"]["odczyty_pikseli"].values()) == 0                    # odmowa przed odczytem pikseli
    assert X["X17"] == ["E_NIEZGODNA_OBSERWACJA"] and X["X18"] == ["E_PROGNOZA"] and X["X20"] == ["E_ZAMIENNIK"]
    assert X["X19"]["katalog_powstal"] is False and not (ROOT / "raporty" / "K08_4_X19_wynik").exists()
    assert not any(w.get("rodzaj") == "predykcja_zamrozona" and w.get("zadanie") == "K08.4" for w in jl(out / "bledne" / "X11_praca_ai.jsonl"))
    assert js(out / "bledne" / "X12_manifest_predykcji.json")["pliki"]["seria_S_E3.csv"] == "0" * 64
    assert r["kontrole"]["K11"]["status"] == "PASS"


# ======================= K12, K13 =======================
def test_K12_higiena(R):
    out, r = R
    a = r["audyt_otwarc"]
    assert not any(p.startswith("tests/") or "technical-oracles" in p for p in a["pliki"])
    assert all(r["env"].get(k) for k in ("python", "numpy", "scipy", "pymupdf", "matplotlib"))
    png = out / "K08_4.png"
    assert png.is_file() and png.stat().st_size > 20_000
    assert r["kontrole"]["K12"]["status"] == "PASS"


def test_K13_bez_strojenia(R):
    out, r = R
    K13 = r["kontrole"]["K13"]
    assert K13["wywolania_solvera"] == 0 and K13["kp_manifestu"] == KP_CAL and not (out / "cal").exists() and not (out / "cfd").exists()
    assert K13["status"] == "PASS"


# ======================= odbiór i etykiety =======================
def test_etykiety_spec(R):
    _, r = R
    s = zrodlo(SPEC_REL).read_text(encoding="utf-8")
    et = re.findall(r"„([^”]+)”", s[s.index("Etykiety (każdy raport i wiersz macierzy):"):s.index("Po odsłonięciu wyniku")])
    assert len(et) == 4 and r["wynik"]["etykiety"] == et == r["etykiety"]


def test_odbior(R, W):
    _, r = R
    K = r["kontrole"]
    wym = ("K1", "K2", "K3", "K5", "K6", "K7", "K8", "K9", "K10", "K11", "K12", "K13")
    assert tuple(r["odbior"]["wymagane"]) == wym
    ok = all(K[k]["status"] == "PASS" for k in wym)
    if K["K4"]["status"] == "PASS":
        v = strzal([d02(100 * W["e"][q], 100 * r["wynik"]["U95_por"][q]["U95"]) for q in MET])
    else:
        v = "BLOCKED"
    assert r["odbior"]["T22"] == (v if ok else "FAIL (przebieg)")
    assert r["odbior"]["T51"] == ("PASS" if ok and all(K[k]["status"] == "PASS" for k in ("K1", "K2", "K10", "K11")) else "FAIL")
    assert r["spec"]["sha256"] == shaf(zrodlo(SPEC_REL))


# ======================= TECH (spec. §10) =======================
def test_TECH_A_nrmse():
    from arcflash import k06_9, k08_1
    U = np.array([1.0, 2, 3, 4]) * 1e-5
    w = k08_1.metryki_strzalu(U, np.array([1.0, 2, 3, 4]), k06_9.Krzywa(U, np.array([1.0, 1, 3, 5]), konwencja=True), 4e-5)
    assert w["e"]["krzywa"] == pytest.approx(np.sqrt(0.5) / 4.0, rel=1e-12)


def test_TECH_BC_werdykty():
    from arcflash import k08_1, ocena
    for (e, u), ocz in (((19.64, 10.26), "BLOCKED"), ((1.99, 3.44), "PASS"), ((30.0, 10.0), "FAIL"), ((15.0, 0.0), "PASS")):
        assert ocena.decyzja(*ocena.przedzial(e, u), 15.0)[0] == ocz == d02(e, u)
    assert k08_1.werdykt_strzalu(["PASS", "BLOCKED", "PASS"]) == "BLOCKED" == strzal(["PASS", "BLOCKED", "PASS"])
    assert k08_1.werdykt_strzalu(["PASS", "FAIL", "BLOCKED"]) == "FAIL"


def test_TECH_D_X_E_bez_uciecia():
    """r = E·(1 + ΔE/E(T)) → c kształtu = 0, c_lvl = ΔE/E(T) (moc stała 2 W przez 1 s; E(T) = 2 J, E_pub = 3 J → c_lvl = 0,5)."""
    from arcflash import k08_4
    tp = np.linspace(0.0, 1.0, 101)
    U = np.arange(1, 101) * 0.01
    w = k08_4.x_e(U, tp, np.full(tp.size, 2.0), 3.0, np.ones(U.size))
    assert w["c_lvl"] == pytest.approx(0.5, rel=1e-12) and w["dE_J"] == pytest.approx(1.0, rel=1e-12)
    assert all(abs(w["X_E"][q]) <= 1e-12 for q in MET)
    lv = k08_4.poziom(w, {"zakres_Pa": 2.0})
    assert lv["pik_Pa"] == lv["impuls_Pa_s"] == pytest.approx(0.5) and lv["krzywa"] == pytest.approx(0.25, rel=1e-12)


def test_TECH_E_regula_polozenia():
    from arcflash import k08_4
    e0 = {"skladniki_modelu": {q: {"h": 0.1, "dt": 0.2, "strefa": 0.3, "polozenie": 0.0012} for q in MET}}
    poz = {"pik_Pa": {"wartosc": 0.0020, "punkt": "R1"}, "impuls_Pa_s": {"wartosc": 0.0005, "punkt": "R2"}, "krzywa": {"wartosc": 0.0, "punkt": "R3"}}
    sk = k08_4.skladniki_modelu(e0, poz, {q: 0.004 for q in MET})
    assert sk["pik_Pa"]["polozenie"] == 0.0020 and sk["impuls_Pa_s"]["polozenie"] == 0.0012 and sk["krzywa"]["polozenie"] == 0.0012
    assert all(sk[q]["schemat"] == 0.004 and sk[q]["h"] == 0.1 for q in MET)


def test_TECH_F_okno():
    from arcflash import k08_4
    A = {"t": np.array([-0.01, 0.05, 0.12])}
    B = {"t": np.array([-0.01, 0.06, 0.13])}
    w = k08_4.okno(A, B, 0.001)
    assert w["T_s"] == pytest.approx(0.119, rel=0, abs=1e-15) and w["n_U"] == 11900
    w = k08_4.okno({"t": np.array([0.0, 0.2])}, {"t": np.array([0.0, 0.3])}, 0.001)
    assert w["T_s"] == T_K


def test_TECH_G_bramka_kolejnosci(tmp_path):
    """Bez wpisu predykcja_zamrozona: odmowa E_KOLEJNOSC przed jakimkolwiek odczytem pikseli (obraz i render)."""
    from arcflash import k08_4
    pr = tmp_path / "praca.jsonl"
    pr.write_text(json.dumps({"zadanie": "K08.4", "rodzaj": "start_sesji", "czas": "2026-12-14T10:00:00+01:00"}) + "\n", encoding="utf-8")
    n0 = dict(k08_4.ODCZYTY_O)
    with pytest.raises(k08_4.K084Error) as ei:
        k08_4.sprawdz_kolejnosc(pr, tmp_path, None, None)
    assert ei.value.kod == "E_KOLEJNOSC"
    # spec. K2: dokładnie jeden wpis — dwa wpisy predykcja_zamrozona też odmowa E_KOLEJNOSC (przed manifestem i pikselami)
    wp = {"zadanie": "K08.4", "rodzaj": "predykcja_zamrozona", "czas": "2026-12-14T10:01:00+01:00", "hash_manifestu": "0" * 64}
    pr2 = tmp_path / "praca2.jsonl"
    pr2.write_text("".join(json.dumps(x) + "\n" for x in (wp, wp | {"czas": "2026-12-14T10:02:00+01:00"})), encoding="utf-8")
    with pytest.raises(k08_4.K084Error) as ei:
        k08_4.sprawdz_kolejnosc(pr2, tmp_path, None, None)
    assert ei.value.kod == "E_KOLEJNOSC" and ei.value.args and "2 wpisów" in str(ei.value)
    for fn in (lambda: k08_4.obraz_pelny(None, {}, {"ok": True}), lambda: k08_4.render_B_pelny(None, {}, None)):
        with pytest.raises(k08_4.K084Error) as ei:
            fn()
        assert ei.value.kod == "E_KOLEJNOSC"
    assert dict(k08_4.ODCZYTY_O) == n0
