"""Przebieg K04.4 — T07 Zamknięty gaz: 0D zbiornika Li E1 (karta-0D-v1) zasilany mocą Replay z K03.4 (krok P5 planu v6).

Uruchomienie:  python -X utf8 -m arcflash.k04_4 [--runs runs]
Kryteria: raporty/K04_4_specyfikacja.md (K1–K13, X1–X5). Łańcuch M07 luk.replay → M08 energia.rozdziel → M09 zerod.rozwiaz →
M06 bc.stan_gazu. Kod nie czyta wzorców (tests/, technical-oracles.json). Wartości γ, R, p₀, T₀ i kₚ pochodzą wyłącznie z karty
przypadku (strażnik T39). Wejścia tylko do odczytu; kopie w wejscia/ ze SHA256.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from . import bc, energia, luk, zerod
from .czas import CzasError
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

CARD_REL = "inputs/przypadki/LI-CYL-0D-E1/case.json"
LI2017_REL = "zrodla/karty_prob/LI2017.json"
SPEC_REL = "raporty/K04_4_specyfikacja.md"
ETYKIETA = "jawne, bez powiernika (D03 v3/v4)"
DT_WYJ_S = 1e-5                     # siatka wyjścia M09 = siatka rekordu Replay (10 µs)
RTOL, METODA = 1e-10, "RK45"
LIMIT_T07 = 0.005                   # Katalog T07: 0D ≤0,5%
TOL_REKORD = 1e-9                   # K2: rekord deterministyczny
TOL_V = 1e-6                        # K3: V wobec π(D/2)²L (K00)
TOL_M = 1e-9                        # K6: masa stała
TOL_M06 = 1e-9                      # K7
TOL_Q = 1e-9                        # K8
TOL_ZERO = 1e-6                     # K10, K11
CHWILE_S = (0.005, 0.010, 0.020, 0.030, 0.040, 0.050, 0.060)   # + koniec rekordu
WARIANTY_P0 = {"p0x0.95": 0.95, "p0x1.05": 1.05}
WARIANTY_T0 = {"T0-10K": -10.0, "T0+10K": 10.0}
LUKA_X2_S = (0.020, 0.021)
OKNO_X3_S = (0.0, 0.07)
ETYKIETA_ZAL = "publikacja nie podaje"


def _wzgl(p: Path, out: Path) -> str:
    p = Path(p).resolve()
    try:
        return "<przebieg>/" + p.relative_to(out.resolve()).as_posix()
    except ValueError:
        return p.relative_to(ROOT).as_posix()


def _status(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def _index(run_id: str) -> str | None:
    st = None
    for ln in (ROOT / "runs" / "INDEX.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            e = json.loads(ln)
            if e.get("run_id") == run_id:
                st = e.get("status")
    return st


def _csv(path: Path, head: list[str], cols: list) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(",".join(head) + "\n")
        for row in zip(*cols):
            f.write(",".join(repr(float(x)) for x in row) + "\n")


def _trapz(t, q) -> float:
    t, q = np.asarray(t, float), np.asarray(q, float)
    return float(np.sum(0.5 * (q[1:] + q[:-1]) * np.diff(t)))


def czesc_ujemna(t, P) -> float:
    """∫ min(P, 0) dt łamanej (z miejscami zerowymi odcinków)."""
    t, P = np.asarray(t, float), np.asarray(P, float)
    a, b, h = P[:-1], P[1:], np.diff(t)
    s = np.where((a <= 0) & (b <= 0), 0.5 * (a + b) * h, 0.0)
    m1 = (a < 0) & (b > 0)
    m2 = (b < 0) & (a > 0)
    s[m1] = 0.5 * a[m1] * h[m1] * a[m1] / (a[m1] - b[m1])
    s[m2] = 0.5 * b[m2] * h[m2] * b[m2] / (b[m2] - a[m2])
    return float(np.sum(s))


def _odcinki(maska: np.ndarray, t: np.ndarray) -> list:
    idx = np.nonzero(maska)[0]
    if idx.size == 0:
        return []
    grupy = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
    return [[float(t[g[0]]), float(t[g[-1]])] for g in grupy]


class _Licznik:
    def __init__(self, z):
        self.z, self.dziedzina_s, self.n = z, z.dziedzina_s, 0

    def __call__(self, t):
        self.n += 1
        return self.z(t)


def _probuj(fn, oczekiwany: str) -> dict:
    try:
        w = fn()
        rec = {"odmowa": False, "kod": None, "wynik": str(w)[:200]}
    except (CzasError, zerod.ZeroDError, bc.BCError) as e:
        rec = {"odmowa": True, "kod": e.kod, "komunikat": str(e)}
    except Exception as e:  # nieoczekiwany wyjątek: zapis z osobnym kodem, ocenia test kryterium
        rec = {"odmowa": True, "kod": f"WYJATEK_{type(e).__name__}", "komunikat": str(e)}
    rec["oczekiwany"] = oczekiwany
    rec["zgodny"] = rec["odmowa"] and rec["kod"] == oczekiwany
    return rec


def _zapisz_karte(d: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(d, indent=2, ensure_ascii=False) + "\n")
    return path


# ======================= wejścia (K1) =======================
def wejscia(out: Path, karta: dict) -> tuple[dict, dict]:
    rm, ob, geo = karta["source"]["rekord_M07"], karta["objetosc"]["zrodlo"], karta["geometria"]["zrodlo"]
    src = {"case.json": (CARD_REL, None), "P_LI-E1.csv": (rm["csv"], rm["sha256_csv"]), "P_LI-E1.json": (rm["json"], rm["sha256_json"]),
           "moc_LI-E1.json": (rm["zgodny_z"]["json"], rm["zgodny_z"]["sha256_json"]),
           "moc_LI-E1.csv": (rm["zgodny_z"]["csv"], rm["zgodny_z"]["sha256_csv"]),
           "K01_results.json": (ob["plik"], ob["sha256"]), "LI-CYL_case.json": (geo["plik"], geo["sha256"]),
           "LI2017.json": (LI2017_REL, karta["fluid"]["pochodzenie"]["nazwa"]["sha256"])}
    kat = out / "wejscia"
    przed, kopie, karta_sha = {}, {}, {}
    for nazwa, (rel, sha_karty) in src.items():
        p = ROOT / rel
        przed[rel] = sha256_file(p)
        if sha_karty is not None:
            karta_sha[rel] = {"karta": sha_karty, "zrodlo": przed[rel], "zgodne": sha_karty == przed[rel]}
        shutil.copyfile(p, kat / nazwa)
        kopie[nazwa] = sha256_file(kat / nazwa)
    po = {rel: sha256_file(ROOT / rel) for rel, _ in src.values()}
    k034 = Path(rm["csv"]).parts[1]
    idx = {k034: _index(k034), ob["run_id"]: _index(ob["run_id"])}
    ok = (all(v["zgodne"] for v in karta_sha.values()) and przed == po
          and all(kopie[n] == przed[rel] for n, (rel, _) in src.items())
          and idx[k034] == "ODEBRANY" and idx[ob["run_id"]] == "ODEBRANY_TECH")
    K1 = {"sha_w_karcie": karta_sha, "kopie_sha256": kopie, "przed_rowne_po": przed == po, "index": idx, "status": _status(ok)}
    return K1, {"przed": przed, "po": po}


# ======================= karta (K3) =======================
def kontrola_karty(karta: dict, k01: dict, licyl: dict) -> dict:
    fl, ob, geo, ot = karta["fluid"], karta["objetosc"], karta["geometria"], karta["otoczenie"]
    V_k01 = k01
    for k in ob["zrodlo"]["klucz"].split("."):
        V_k01 = V_k01[k]
    obj = zerod.objetosc_karty(karta)
    e_V = obj["V_m3"] / obj["V_geometrii_m3"] - 1.0
    poch = fl["pochodzenie"]
    etyk = {k: (poch.get(k) or {}).get("etykieta") == ETYKIETA_ZAL for k in zerod.POCHODZENIE_GAZU}
    cytat = (poch.get("nazwa") or {}).get("cytat") or {}
    ok = (obj["V_m3"] == V_k01 and abs(e_V) <= TOL_V and fl.get("nazwa") == "powietrze" and "air" in cytat.get("tekst", "")
          and all(etyk.values()) and ot["p_abs_Pa"] == fl["initial_p_abs_Pa"]
          and str(karta["source"].get("kp_pochodzenie", "")).startswith("start M01")
          and geo["diameter_m"] == licyl["diameter_m"] and geo["length_m"] == licyl["length_m"])
    return {"V_m3": obj["V_m3"], "V_K01_m3": V_k01, "V_geometrii_m3": obj["V_geometrii_m3"], "e_V_geom": e_V, "rodzaj_V": obj["rodzaj"],
            "gaz": fl.get("nazwa"), "cytat_gazu": cytat, "gamma": fl["gamma"], "R_J_kgK": fl["R_J_kgK"], "p0_abs_Pa": fl["initial_p_abs_Pa"],
            "T0_K": fl["initial_T_K"], "etykiety": etyk, "otoczenie_p_abs_Pa": ot["p_abs_Pa"], "kp": karta["source"]["kp"],
            "kp_pochodzenie": karta["source"].get("kp_pochodzenie"), "status": _status(ok)}


# ======================= przebieg =======================
def _przebieg(out: Path, res: dict) -> None:
    karta = json.loads((ROOT / CARD_REL).read_text(encoding="utf-8"))
    K = res["kontrole"]
    K["K1"], sha = wejscia(out, karta)
    res["wejscia_sha256"], res["wejscia_sha256_po"] = sha["przed"], sha["po"]
    kat = out / "wejscia"
    card = kat / "case.json"
    k01 = json.loads((kat / "K01_results.json").read_text(encoding="utf-8"))
    licyl = json.loads((kat / "LI-CYL_case.json").read_text(encoding="utf-8"))
    K["K3"] = kontrola_karty(karta, k01, licyl)
    rm = karta["source"]["rekord_M07"]
    okno = (float(rm["okno_s"][0]), float(rm["okno_s"][1]))

    # M07: rekord Replay z kopii wejścia (K2)
    m07 = luk.replay(kat / "P_LI-E1.csv", rm["port"], okno)
    d0 = out / "0D"
    luk.zapisz(m07, d0, "LI-E1")
    zap = json.loads((kat / "moc_LI-E1.json").read_text(encoding="utf-8"))
    zc = np.loadtxt(kat / "moc_LI-E1.csv", delimiter=",", skiprows=1)
    t, P = np.asarray(m07["t_s"], float), np.asarray(m07["P_W"], float)
    eE = abs(m07["E_J"] - zap["E_J"]) / abs(zap["E_J"])
    K["K2"] = {"E_J": m07["E_J"], "E_J_K034": zap["E_J"], "e_wzgl": eE, "n": int(t.size), "n_K034": int(zc.shape[0]),
               "tablice_rowne": bool(t.size == zc.shape[0] and np.array_equal(t, zc[:, 0]) and np.array_equal(P, zc[:, 1])),
               "port": m07["port"], "luki_s": m07["luki_s"], "okno_s": m07["okno_s"], "schemat": m07["schemat"], "tol": TOL_REKORD,
               "status": _status(eE <= TOL_REKORD and t.size == zc.shape[0] and not m07["luki_s"] and m07["port"] == zap["port"])}

    # M08: rozdział kₚ (K8 — zachowanie dla P < 0)
    kp = karta["source"]["kp"]
    m08 = energia.rozdziel(m07, kp, "gaz", f"{karta['case_id']}/case.json: source.kp ({karta['source'].get('kp_pochodzenie')})")
    _csv(d0 / "zrodlo_gaz.csv", ["t_s", "P_luk_W", "Q_gaz_W"], [m08["t_s"], m08["P_luk_W"], m08["Q_gaz_W"]])
    rej = m08["rejestr"]
    (d0 / "rejestr_energii.json").write_text(json.dumps(rej, indent=2, ensure_ascii=False), encoding="utf-8")
    Q = np.asarray(m08["Q_gaz_W"], float)
    dQ = float(np.max(np.abs(Q - kp * P)) / np.max(np.abs(Q)))
    En = czesc_ujemna(t, P)

    # M09: jedna komora z karty walca
    reg = zerod.region_z_karty(card)
    w = zerod.rozwiaz(reg, m08["zrodlo"], okno, DT_WYJ_S, rtol=RTOL, metoda=METODA)
    zerod.zapisz_serie(w, d0 / "serie_gaz.csv")
    ts, p, T, m = w["t_s"], w["p_abs_Pa"], w["T_K"], w["m_kg"]
    dp = p - p[0]
    V, g = reg.V_m3, reg.gamma
    K["K8"] = {"n_P_ujemne": int(np.sum(P < 0)), "n_Q_ujemne": int(np.sum(Q < 0)), "max_Q_minus_kpP_wzgl": dQ, "tol": TOL_Q,
               "odcinki_ms": [[a * 1e3, b * 1e3] for a, b in _odcinki(P < 0, t)], "P_min_W": float(P.min()),
               "t_min_ms": float(t[int(np.argmin(P))] * 1e3), "E_ujemna_J": En, "Q_ujemna_J": kp * En,
               "dp_wklad_Pa": (g - 1.0) * kp * En / V, "zachowanie": "M08 przyjmuje P < 0 bez kontroli i bez obcinania (Q̇gaz = kₚ·P)",
               "status": _status(dQ <= TOL_Q and int(np.sum(Q < 0)) == int(np.sum(P < 0)))}

    # wzorzec przebiegu (kontrola w przebiegu; test liczy własny z surowych plików)
    Ecum = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(t))])
    dp_wz = (g - 1.0) * kp * np.interp(ts, t, Ecum) / V
    dpk_wz = (g - 1.0) * kp * m07["E_J"] / V
    e4 = abs(dp[-1] - dpk_wz) / dpk_wz
    K["K4"] = {"dp_k_Pa": float(dp[-1]), "dp_wz_Pa": dpk_wz, "wzor": "(γ−1)·kₚ·E_J/V", "e_wzgl": e4, "limit": LIMIT_T07,
               "nosnik": w["nosnik"], "typ": w["typ"], "status": _status(e4 <= LIMIT_T07)}
    chw = {}
    for c in CHWILE_S + (okno[1],):
        k = int(np.argmin(np.abs(ts - c)))
        chw[f"{c * 1e3:g}"] = {"t_s": float(ts[k]), "dp_Pa": float(dp[k]), "dp_wz_Pa": float(dp_wz[k]),
                               "e_skali": float(abs(dp[k] - dp_wz[k]) / dpk_wz)}
    e5 = float(np.max(np.abs(dp - dp_wz)) / dpk_wz)
    K["K5"] = {"chwile_ms": chw, "max_e_skali": e5, "n_chwil": int(ts.size), "skala_Pa": dpk_wz, "limit": LIMIT_T07,
               "status": _status(e5 <= LIMIT_T07 and max(v["e_skali"] for v in chw.values()) <= LIMIT_T07)}
    m0 = reg.p0_abs_Pa * V / (reg.R_J_kgK * reg.T0_K)
    dT_wz = rej["Q_gaz_J"] / (m0 * reg.cv)
    e6 = abs((T[-1] - T[0]) - dT_wz) / dT_wz
    em = float(np.max(np.abs(m - m0)) / m0)
    K["K6"] = {"dT_k_K": float(T[-1] - T[0]), "dT_wz_K": dT_wz, "wzor": "Q_gaz/(m₀·cᵥ)", "e_wzgl": e6, "limit": LIMIT_T07,
               "m0_kg": m0, "max_dm_wzgl": em, "tol_m": TOL_M, "T_k_K": float(T[-1]), "status": _status(e6 <= LIMIT_T07 and em <= TOL_M)}

    # M06: ciśnienia z typem i odniesieniem w każdej chwili (K7)
    baza = bc.z_karty_przypadku(card)
    rows = []
    for tt, pp in zip(ts, p):
        st = bc.stan_gazu(baza, pp, tt, f"M09 {out.name}")
        rows.append((tt, st.p_abs_regionu("gaz"), st.p_rise("gaz"), st.p_gauge("gaz")))
    c = np.array(rows)
    _csv(d0 / "cisnienia.csv", ["t_s", "p_abs_Pa", "p_rise_Pa", "p_gauge_Pa"], list(c.T))
    zest = bc.stan_gazu(baza, p[-1], ts[-1], f"M09 {out.name}").zestawienie()
    zk = {z["wielkosc"]: z for z in zest if z["obiekt"] == "gaz"}
    e7 = float(np.max(np.abs(c[:, 2] - dp)) / dpk_wz)
    K["K7"] = {"max_e_p_rise_skali": e7, "tol": TOL_M06, "zestawienie_koniec": zest,
               "typy": {k: (zk[k]["typ"], zk[k]["odniesienie"]) for k in ("p_rise", "p_gauge")},
               "status": _status(e7 <= TOL_M06 and zk["p_rise"]["typ"] == "przyrost" and "GAZ_p0" in zk["p_rise"]["odniesienie"]
                                 and zk["p_gauge"]["typ"] == "wzgledem_otoczenia" and "otoczenie" in zk["p_gauge"]["odniesienie"]
                                 and w["nosnik"] == "region:gaz" and w["typ"] == zerod.TYP)}

    # koniec zapisu (K9)
    k60 = int(np.argmin(np.abs(t - 0.060)))
    K["K9"] = {"okno_solvera_s": [float(ts[0]), float(ts[-1])], "dziedzina_rekordu_s": m07["okno_s"], "P_koniec_W": float(P[-1]),
               "E_po_60ms_J": _trapz(t[k60:], P[k60:]), "E_10ms_przy_P_koniec_J": float(P[-1]) * 0.010,
               "regula": "0D tylko na dziedzinie rekordu; bez ekstrapolacji i bez P = 0 po końcu (reguła okna P7)",
               "status": _status([float(ts[0]), float(ts[-1])] == list(m07["okno_s"]) and float(ts[-1]) == okno[1])}

    # wrażliwość p₀, T₀ (K10) i wariant V (K11) — karty wariantów w warianty/
    war = {}
    for nazwa, f in WARIANTY_P0.items():
        dv = copy.deepcopy(karta)
        dv["fluid"]["initial_p_abs_Pa"] *= f
        dv["otoczenie"]["p_abs_Pa"] *= f
        war[nazwa] = dv
    for nazwa, dT in WARIANTY_T0.items():
        dv = copy.deepcopy(karta)
        dv["fluid"]["initial_T_K"] += dT
        war[nazwa] = dv
    wyn_w = {}
    for nazwa, dv in war.items():
        rw = zerod.region_z_karty(_zapisz_karte(dv, out / "warianty" / f"{nazwa}.json"))
        ww = zerod.rozwiaz(rw, m08["zrodlo"], okno, DT_WYJ_S, rtol=RTOL, metoda=METODA)
        m0w = rw.p0_abs_Pa * rw.V_m3 / (rw.R_J_kgK * rw.T0_K)
        dTw = rej["Q_gaz_J"] / (m0w * rw.cv)
        dpw = float(ww["p_abs_Pa"][-1] - ww["p_abs_Pa"][0])
        wyn_w[nazwa] = {"p0_abs_Pa": rw.p0_abs_Pa, "T0_K": rw.T0_K, "dp_k_Pa": dpw, "e_dp_wzgl": dpw / float(dp[-1]) - 1.0,
                        "dT_k_K": float(ww["T_K"][-1] - ww["T_K"][0]), "dT_wz_K": dTw,
                        "e_dT": abs(float(ww["T_K"][-1] - ww["T_K"][0]) - dTw) / dTw, "T_k_K": float(ww["T_K"][-1]), "m0_kg": m0w}
    K["K10"] = {"warianty": wyn_w, "tol_dp": TOL_ZERO, "limit_dT": LIMIT_T07,
                "status": _status(all(abs(v["e_dp_wzgl"]) <= TOL_ZERO and v["e_dT"] <= LIMIT_T07 for v in wyn_w.values()))}
    dV = copy.deepcopy(karta)
    dV["objetosc"] = {"V_m3": licyl["published_approx_volume_m3"], "rodzaj": "wariant",
                      "zrodlo": {"plik": karta["geometria"]["zrodlo"]["plik"], "sha256": karta["geometria"]["zrodlo"]["sha256"],
                                 "klucz": "published_approx_volume_m3",
                                 "cytat": {"strona": 8, "tekst": "The volume of this container is about 0.311 m3."}}}
    reg_V = zerod.region_z_karty(_zapisz_karte(dV, out / "warianty" / "V0.311.json"))
    wV = zerod.rozwiaz(reg_V, m08["zrodlo"], okno, DT_WYJ_S, rtol=RTOL, metoda=METODA)
    dpV = float(wV["p_abs_Pa"][-1] - wV["p_abs_Pa"][0])
    oczek = V / reg_V.V_m3
    K["K11"] = {"V_wariant_m3": reg_V.V_m3, "dp_k_Pa": dpV, "stosunek": dpV / float(dp[-1]), "oczekiwany_stosunek": oczek,
                "zmiana_wzgl": dpV / float(dp[-1]) - 1.0, "tol": TOL_ZERO,
                "status": _status(abs(dpV / float(dp[-1]) - oczek) <= TOL_ZERO)}

    # przypadki błędne (K12)
    X = {"X1": _probuj(lambda: luk.replay(kat / "P_LI-E1.csv", "LI2017/E2/luk", okno), "E_PORT")}
    x2 = out / "bledne" / "X2"
    x2.mkdir(parents=True)
    L = (kat / "P_LI-E1.csv").read_text(encoding="utf-8").splitlines()
    zost = [L[0]] + [ln for ln in L[1:] if ln.strip() and not LUKA_X2_S[0] < float(ln.split(",")[0]) < LUKA_X2_S[1]]
    with open(x2 / "P_LI-E1.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(zost) + "\n")
    shutil.copyfile(kat / "P_LI-E1.json", x2 / "P_LI-E1.json")
    X["X2"] = _probuj(lambda: energia.rozdziel(luk.replay(x2 / "P_LI-E1.csv", rm["port"], okno), kp, "gaz", "X2")["rejestr"], "E_LUKA")
    X["X2"]["usuniete_probki"] = len(L) - len(zost)
    X["X3"] = _probuj(lambda: luk.replay(kat / "P_LI-E1.csv", rm["port"], OKNO_X3_S), "E_EKSTRAPOLACJA")
    lz = _Licznik(m08["zrodlo"])
    X["X3b"] = _probuj(lambda: zerod.rozwiaz(reg, lz, OKNO_X3_S, DT_WYJ_S)["p_abs_Pa"][-1], "E_EKSTRAPOLACJA")
    X["X3b"]["wywolania_zrodla"] = lz.n
    X["X3b"]["zgodny"] = X["X3b"]["zgodny"] and lz.n == 0
    d4 = copy.deepcopy(karta)
    d4["objetosc"]["V_m3"] = licyl["published_approx_volume_m3"]
    X["X4"] = _probuj(lambda: zerod.region_z_karty(_zapisz_karte(d4, out / "bledne" / "X4_case.json")), "E_OBJETOSC")
    d5 = copy.deepcopy(karta)
    d5["fluid"]["pochodzenie"].pop("initial_p_abs_Pa")
    X["X5"] = _probuj(lambda: zerod.region_z_karty(_zapisz_karte(d5, out / "bledne" / "X5_case.json")), "E_PARAMETR")
    K["K12"] = {"przypadki": X, "zgodne": sum(x["zgodny"] for x in X.values()), "wymagane": len(X),
                "status": _status(all(x["zgodny"] for x in X.values()))}

    res["wynik"] = {"region": {"id": reg.id, "V_m3": V, "gamma": g, "R_J_kgK": reg.R_J_kgK, "p0_abs_Pa": reg.p0_abs_Pa, "T0_K": reg.T0_K},
                    "rejestr_energii": rej, "dp_k_Pa": float(dp[-1]), "p_k_Pa": float(p[-1]), "T_k_K": float(T[-1]),
                    "dT_k_K": float(T[-1] - T[0]), "m0_kg": float(m[0]), "t_k_s": float(ts[-1]), "n_chwil": int(ts.size),
                    "nosnik": w["nosnik"], "typ": w["typ"], "solver": w["solver"],
                    "pliki": {"moc_M07": "0D/moc_LI-E1.csv", "zrodlo_M08": "0D/zrodlo_gaz.csv", "rejestr_M08": "0D/rejestr_energii.json",
                              "serie_M09": "0D/serie_gaz.csv", "cisnienia_M06": "0D/cisnienia.csv"}}
    res["_wykres"] = {"t": t, "P": P, "Q": Q, "ts": ts, "dp": dp, "dp_wz": dp_wz, "T": T, "tV": wV["t_s"],
                      "dpV": wV["p_abs_Pa"] - wV["p_abs_Pa"][0]}


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K04.4-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    for sub in ("wejscia", "0D", "warianty", "bledne"):
        (out / sub).mkdir()
    import matplotlib
    import scipy
    env = env_versions() | {"scipy": scipy.__version__, "matplotlib": matplotlib.__version__}
    res = {"run_id": run_id, "stage": "K04", "increment": "K04.4 T07: 0D zbiornika Li E1 zasilany mocą z K03.4 (P5)",
           "rodzaj": "weryfikacja obliczeń wzorcem analitycznym na wejściu Replay z publikacji, " + ETYKIETA,
           "started": t0.isoformat(), "code_sha256": code_hash(), "env": env,
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)}, "karta": CARD_REL,
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k04_4"] + sys.argv[1:]),
           "parametry": {"dt_wyj_s": DT_WYJ_S, "rtol": RTOL, "metoda": METODA, "limit_T07": LIMIT_T07, "warianty_p0": WARIANTY_P0,
                         "warianty_T0_K": WARIANTY_T0, "luka_X2_s": LUKA_X2_S, "okno_X3_s": OKNO_X3_S},
           "kontrole": {}, "blad": None}
    with luk.zapis_dostepu() as audyt:
        try:
            _przebieg(out, res)
        except Exception as e:  # odmowa karty bazowej albo błąd łańcucha: zapis zamiast wywrócenia (test fikstury to wykrywa)
            res["blad"] = f"{type(e).__name__}: {e}"
    wyk = res.pop("_wykres", None)
    res["audyt_otwarc"] = {"pliki": list(audyt), "pod_tests": [p for p in audyt if p.startswith("tests/")],
                           "oracle": [p for p in audyt if "technical-oracles" in p]}
    K = res["kontrole"]
    K["K13"] = {"audyt_pod_tests": res["audyt_otwarc"]["pod_tests"], "audyt_oracle": res["audyt_otwarc"]["oracle"],
                "wersje": {k: env.get(k) for k in ("python", "numpy", "scipy", "matplotlib")},
                "status": _status(not res["audyt_otwarc"]["pod_tests"] and not res["audyt_otwarc"]["oracle"]
                                  and all(env.get(k) for k in ("python", "numpy", "scipy", "matplotlib")))}
    wym = [f"K{i}" for i in range(1, 14)]
    res["status"] = "PASS" if res["blad"] is None and all((K.get(k) or {}).get("status") == "PASS" for k in wym) else "FAIL"
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    if wyk is not None:
        try:
            _plot(out, res, wyk)
        except Exception as e:  # wykres nie może wywrócić przebiegu — brak obrazu wykrywa test
            (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    return out


def _plot(out: Path, res: dict, d: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "0.9",
                         "grid.linewidth": 0.6, "axes.edgecolor": "0.6", "font.size": 9})
    K, w = res["kontrole"], res["wynik"]
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.6))
    a1, a2, a3, a4 = ax.ravel()
    a1.plot(d["t"] * 1e3, d["P"] / 1e3, color="#257de0", lw=1.0, label="P(t) łuku — rekord M07 (Replay, K03.4)")
    a1.plot(d["t"] * 1e3, d["Q"] / 1e3, color="#f47230", lw=1.0, label=f"moc do gazu kₚ·P (M08, kₚ = {w['rejestr_energii']['kp']})")
    neg = d["P"] < 0
    a1.plot(d["t"][neg] * 1e3, d["P"][neg] / 1e3, "o", ms=2.5, color="0.2", label=f"P < 0: {int(neg.sum())} pkt (zachowanie M08)")
    a1.set(title="Wejście: moc łuku E1 (6 kV) i moc oddana gazowi", xlabel="czas od zapłonu [ms]", ylabel="moc [kW]")
    a1.legend(frameon=False, fontsize=8)
    a2.plot(d["ts"] * 1e3, d["dp"] / 1e3, color="#257de0", lw=2.2, label="M09 0D: Δp = p − p₀ (V z K01)")
    a2.plot(d["tV"] * 1e3, d["dpV"] / 1e3, color="#00b894", lw=1.2, ls="--", label=f"wariant V = {K['K11']['V_wariant_m3']} m³ "
            f"({K['K11']['zmiana_wzgl'] * 100:+.3f}%)")
    ch = K["K5"]["chwile_ms"]
    a2.plot([v["t_s"] * 1e3 for v in ch.values()], [v["dp_wz_Pa"] / 1e3 for v in ch.values()], "s", mfc="none", mec="k", ms=7,
            label="wzorzec (γ−1)·kₚ·∫P dt/V w chwilach spec.")
    a2.annotate(f"Δp_k = {w['dp_k_Pa']:.1f} Pa\n(wzorzec {K['K4']['dp_wz_Pa']:.1f} Pa, e = {K['K4']['e_wzgl']:.1e})",
                xy=(w["t_k_s"] * 1e3, w["dp_k_Pa"] / 1e3), xytext=(30, 6), fontsize=8, arrowprops=dict(arrowstyle="->", color="0.4"))
    a2.set(title="T07: przyrost ciśnienia średniego komory (0D, Li E1)", xlabel="czas od zapłonu [ms]", ylabel="Δp [kPa]")
    a2.legend(frameon=False, fontsize=8, loc="lower right")
    a3.plot(d["ts"] * 1e3, d["T"] - d["T"][0], color="#f47230", lw=2.0, label="M09 0D: T − T₀")
    for nazwa, v in K["K10"]["warianty"].items():
        a3.plot([w["t_k_s"] * 1e3], [v["dT_k_K"]], "o", ms=5, label=f"{nazwa}: ΔT_k = {v['dT_k_K']:.2f} K, Δp_k e = {v['e_dp_wzgl']:.1e}")
    a3.set(title=f"Temperatura średnia: ΔT_k = {w['dT_k_K']:.3f} K (p₀, T₀ — założenia, publikacja nie podaje)",
           xlabel="czas od zapłonu [ms]", ylabel="ΔT [K]")
    a3.legend(frameon=False, fontsize=7.5, loc="lower right")
    a4.axis("off")
    lin = [f"Status K04.4 (T07, 0D Li E1): {res['status']}", ""]
    opis = {"K1": "wejścia i pochodzenie", "K2": "rekord M07 = moc_LI-E1", "K3": "karta (V K01, etykiety)", "K4": "Δp_k ≤0,5%",
            "K5": "Δp(t) ≤0,5% skali", "K6": "ΔT_k ≤0,5%, m stała", "K7": "M06 p_rise, p_gauge", "K8": "P<0 przez M08",
            "K9": "okno = rekord", "K10": "p₀/T₀: Δp bez zmian", "K11": "wariant V 0,311", "K12": "przypadki błędne",
            "K13": "higiena"}
    for k, o in opis.items():
        lin.append(f"{k:4s} {o:28s} {K.get(k, {}).get('status')}")
    lin += ["", f"E = {K['K2']['E_J']:.1f} J (dolna, −5,87% wobec 27 488 J z tekstu)", f"V = {w['region']['V_m3']:.6f} m³ (K01), "
            f"γ {w['region']['gamma']}, kₚ {w['rejestr_energii']['kp']}", f"p₀ {w['region']['p0_abs_Pa']:.0f} Pa, T₀ {w['region']['T0_K']} K "
            "— założenia", f"P < 0: E {K['K8']['E_ujemna_J']:.3f} J → Δp {K['K8']['dp_wklad_Pa']:.3f} Pa",
            f"koniec zapisu {K['K9']['okno_solvera_s'][1] * 1e3:.2f} ms, P = {K['K9']['P_koniec_W']:.0f} W",
            "", f"run_id: {res['run_id']}", "nośnik region:gaz, typ srednia_komory; " + ETYKIETA,
            "Krzywe Δp z publikacji nie są tu kryterium (P6a/P7)."]
    a4.text(0.0, 0.98, "\n".join(lin), va="top", fontsize=8.5, family="monospace")
    fig.suptitle("K04.4 — 0D zbiornika Li 2017, strzał E1 (6 kV), moc Replay z K03.4 (weryfikacja wzorcem analitycznym T07)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "K04_4_0D.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()
