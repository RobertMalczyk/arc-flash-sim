"""Przebieg K06.9 — składniki U95 referencji ciśnienia Li 2017: E1 NUM (rys. 14 'Calculated'), E1 EXP (rys. 14 'Measured'),
E2 EXP (rys. 11a); krok P6b planu v9, część 2. Bez CFD i bez wyników modelu: krzywe Li tylko po stronie referencji.

Uruchomienie:  python -X utf8 -m arcflash.k06_9 [--runs runs]
Kryteria: raporty/K06_9_specyfikacja.md (K1–K10, X1–X6, T1–T7). Karta: inputs/przypadki/LI-REF-U95/karta.json.
Składniki: AB (dwie ekstrakcje), rozdzielczość rysunku, zegar (półszerokość a), rozbieżność 14/11b (C3 t₀ K01.7; E2 = oszacowanie
z E1); metryki pik, impuls, krzywa ρ (wygładzenie 2 ms + człon szumu); łączenie Monte Carlo k06_8.u95_mc (bez zmian).
Kod nie czyta wzorców (tests/, technical-oracles.json) ani wyników modelu (strażnik E_MODEL).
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

from . import luk
from .k00 import ROOT, code_hash, env_versions
from .k06_8 import K068Error, u95_mc
from .manifest import sha256_file

CARD_REL = "inputs/przypadki/LI-REF-U95/karta.json"
SPEC_REL = "raporty/K06_9_specyfikacja.md"
K017 = "runs/K01.7-20261211T080952-2edb5ae8"
K018 = "runs/K01.8-20261211T100406-61b5eb1b"
K034 = "runs/K03.4-20261211T131144-877b81b9"
K068 = "runs/K06.8-20261211T214052-a2bfb141"
PDF_REL = "inputs/energies-10-00294.pdf"
WEJSCIA = {   # spec. §3
    f"{K017}/results.json": "d359e207ba9ded5b2eb71d838d85a8aa14d47653e7c58e33bc3b8120a7e6b42c",
    f"{K017}/kanaly/LI-E1-dp14_A.csv": "e6096d89750b0e214ed1828368559045dd17d4f8e3490b823033ca32494bc3c6",
    f"{K017}/kanaly/LI-E1-dp14_B.csv": "376d29fcac128497226a278252cdf98f147e62e13483fb736ada8f5b4455ef73",
    f"{K017}/kanaly/LI-E1-dp11b_A.csv": "daded99f9d57a1bf666fdf569521c6100bf66a022ac9c749ac5ce540a27d2ac8",
    f"{K017}/kanaly/LI-E2-dp11a_A.csv": "829a48aeb9bc632695a9e7fa6c10af051f1bfe6f90686348dd65e1f5da990372",
    f"{K017}/kanaly/LI-E2-dp11a_B.csv": "de4813653dbe194449954f211e1e8089facc89a0dcc0f8abfb8c1e40d60b3e75",
    f"{K018}/results.json": "f168e755f1038d3046ca960dfaf813b63de280a458384cef6d148a166ab7e97d",
    f"{K018}/kanaly/LI-E1-dp14-calc_A.csv": "5585950959aaf12119612148700358fc3d61e96ea9feeadef63d0d30cb18526a",
    f"{K018}/kanaly/LI-E1-dp14-calc_B.csv": "f13a116060b74647a0c82ae7feed4235f7846c8c87ca3ad4f2542aa27d282695",
    f"{K034}/moc_LI-E1.json": "682aa1400deafa8c70a66585f16594af3ed19487f8de992449833b710c9c6358",
    f"{K034}/moc_LI-E2.json": "40f708408baef293f6c3e2b766f289e84b10622e6163188ef7477de8c11ef613",
    f"{K068}/results.json": "449b9c9aa9b9a3cadd9cdf1a4fc560f177220065332259b8b40a77cc8926a361",
    PDF_REL: "449d7ae126071b2b308be1c6c9c0600018668b71bd3bf1d1dddd58de064460a1",
}
INDEX_OCZ = {"K01.7-20261211T080952-2edb5ae8": "ODEBRANY_WYNIK_FAIL", "K01.8-20261211T100406-61b5eb1b": "ODEBRANY",
             "K03.4-20261211T131144-877b81b9": "ODEBRANY", "K06.8-20261211T214052-a2bfb141": "ODEBRANY"}
STALE = {"siatka_s": 1e-5, "wygladzanie_s": 2e-3, "probkowanie_Hz": 5000, "mc": {"N": 1_000_000, "ziarno": 20261213, "kwantyl": 0.95}}
WZORZEC_MODELU = ("/cfd/", "postprocessing", "/0d/")
SKLADNIKI = ("AB", "rozdzielczosc", "zegar", "rozbieznosc")
METRYKI = ("pik_Pa", "impuls_Pa_s", "krzywa")
TOL_BBOX_PT = 1e-3
POLOKNO_ZAPAD_E1_S = (0.0, 0.002)
ETYKIETA = "jawne, bez powiernika (D03 v3/v4)"


class K069Error(ValueError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


def _status(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


# ======================= wejścia =======================
def wejscie(rel: str) -> Path:
    """Plik wejściowy z listy spec. §3 (SHA przypięte). Ścieżka wyniku modelu → E_MODEL przed otwarciem; spoza listy → E_WEJSCIE."""
    r = rel.replace("\\", "/")
    if r not in WEJSCIA:
        if any(w in r.lower() for w in WZORZEC_MODELU):
            raise K069Error("E_MODEL", f"{r}: wynik modelu — K06.9 nie czyta wyników modelu")
        raise K069Error("E_WEJSCIE", f"{r}: poza listą wejść spec. §3")
    p = ROOT / r
    sprawdz_sha(p, WEJSCIA[r])
    return p


def sprawdz_sha(p: Path, ocz: str) -> None:
    s = sha256_file(p)
    if s != ocz:
        raise K069Error("E_WEJSCIE", f"{p.name}: SHA {s[:16]}… ≠ {ocz[:16]}…")


def czytaj_csv(p: Path) -> tuple[np.ndarray, np.ndarray]:
    d = np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2)
    return d[:, 0].astype(float), d[:, 1].astype(float)


def status_index(run_id: str) -> str | None:
    st = None
    for ln in (ROOT / "runs/INDEX.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            d = json.loads(ln)
            if d["run_id"] == run_id:
                st = d["status"]
    return st


# ======================= krzywa jako funkcja czasu (spec. §4) =======================
class Krzywa:
    """Ścieżka (tv, yv) przesunięta tak, że czas krzywej = tv + przes; konwencja E1: f = 0 dla t ≤ zero, liniowo od (zero; 0)
    do pierwszego wierzchołka; bez konwencji dziedzina = [min tv; max tv]."""

    def __init__(self, tv, yv, przes: float = 0.0, konwencja: bool = False, nazwa: str = ""):
        self.tv = np.asarray(tv, float) + float(przes)
        self.yv = np.asarray(yv, float)
        self.konwencja = bool(konwencja)
        self.zero = float(przes) if konwencja else None
        self.nazwa = nazwa

    def przesun(self, tau: float) -> "Krzywa":
        k = copy.copy(self)
        k.tv = self.tv + float(tau)
        k.zero = None if self.zero is None else self.zero + float(tau)
        return k

    def f(self, t) -> np.ndarray:
        return wartosc(self.tv, self.yv, t, self.zero)

    @property
    def t_kon(self) -> float:
        return float(np.max(self.tv))


def wartosc(tv, yv, t, zero: float | None = None) -> np.ndarray:
    """f(t) = średnia interpolacji liniowej wszystkich odcinków o rosnącym t pokrywających t (pionowe i cofające się pomijane);
    brak odcinka → NaN. zero ≠ None (konwencja E1): t ≤ zero → 0; zero < t < tv[0] → liniowo od (zero; 0) do (tv[0]; yv[0])."""
    tv, yv = np.asarray(tv, float), np.asarray(yv, float)
    t = np.atleast_1d(np.asarray(t, float))
    order = np.argsort(t, kind="stable")
    ts = t[order]
    suma, licz = np.zeros(ts.size), np.zeros(ts.size)
    for i in range(tv.size - 1):
        t0, t1 = tv[i], tv[i + 1]
        if not t1 > t0:
            continue
        lo, hi = np.searchsorted(ts, t0, "left"), np.searchsorted(ts, t1, "right")
        if hi > lo:
            x = ts[lo:hi]
            suma[lo:hi] += yv[i] + (yv[i + 1] - yv[i]) * (x - t0) / (t1 - t0)
            licz[lo:hi] += 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(licz > 0, suma / np.where(licz > 0, licz, 1.0), np.nan)
    if zero is not None:
        przed = ts <= zero
        w[przed] = 0.0
        lin = (ts > zero) & (ts < tv[0])
        w[lin] = yv[0] * (ts[lin] - zero) / (tv[0] - zero)
    out = np.empty_like(w)
    out[order] = w
    return out


# ======================= okno, metryki, wygładzenie (spec. §5) =======================
def siatka_U(T: float, d: float) -> np.ndarray:
    K = int(np.floor(T / d + 1e-9))
    return np.arange(1, K + 1) * d


def zbior_oceny(kr: Krzywa, T: float, d: float) -> np.ndarray:
    tw = kr.tv[(kr.tv > 0.0) & (kr.tv <= T)]
    return np.union1d(np.union1d(siatka_U(T, d), [T]), tw)


def metryki(kr: Krzywa, T: float, d: float) -> dict:
    """pik = max z f na G(W) i wierzchołków w W; impuls = trapezy max(f, 0) na {0} ∪ G(W); zakres = pik − min (ten sam zbiór)."""
    G = zbior_oceny(kr, T, d)
    fG = kr.f(G)
    f0 = kr.f([0.0])[0]
    if not np.all(np.isfinite(fG)) or not np.isfinite(f0):
        raise K069Error("E_DZIEDZINA", f"{kr.nazwa}: krzywa niezdefiniowana na (0; {T}] s (dane do {kr.t_kon} s)")
    wv = (kr.tv > 0.0) & (kr.tv <= T)
    tw, yw = kr.tv[wv], kr.yv[wv]
    if yw.size and yw.max() > fG.max():
        i = int(np.argmax(yw))
        pik, tp = float(yw[i]), float(tw[i])
    else:
        i = int(np.argmax(fG))
        pik, tp = float(fG[i]), float(G[i])
    mn = float(min(fG.min(), yw.min() if yw.size else np.inf))
    tc = np.concatenate([[0.0], G])
    fc = np.maximum(np.concatenate([[f0], fG]), 0.0)
    imp = float(np.sum(0.5 * (fc[1:] + fc[:-1]) * np.diff(tc)))
    return {"pik_Pa": pik, "t_piku_s": tp, "impuls_Pa_s": imp, "zakres_Pa": pik - mn, "min_Pa": mn, "n_G": int(G.size)}


def wygladz(kr: Krzywa, T: float, d: float, m: int) -> np.ndarray:
    """S(f) na U(W): średnia z 2m + 1 punktów siatki d wokół t, tylko punkty w dziedzinie (NaN pomijane)."""
    K = int(np.floor(T / d + 1e-9))
    k = np.arange(1 - m, K + m + 1)
    f = kr.f(k * d)
    ok = np.isfinite(f)
    c = np.concatenate([[0.0], np.cumsum(np.where(ok, f, 0.0))])
    n = np.concatenate([[0.0], np.cumsum(ok.astype(float))])
    i = np.arange(m, m + K)                      # indeksy punktów U(W) w k
    s = (c[i + m + 1] - c[i - m]) / (n[i + m + 1] - n[i - m])
    return s


def szum(kr: Krzywa, T: float, d: float, m: int) -> float:
    U = siatka_U(T, d)
    return float(np.sqrt(np.mean((kr.f(U) - wygladz(kr, T, d, m)) ** 2)))


def rho(kr1: Krzywa, kr0: Krzywa, T: float, d: float, m: int, zakres0: float) -> float:
    """ρ(f′, f) = [RMS(S(f′) − S(f)) + |σ_n(f′) − σ_n(f)|] / zakres(f)."""
    dS = wygladz(kr1, T, d, m) - wygladz(kr0, T, d, m)
    return float((np.sqrt(np.mean(dS * dS)) + abs(szum(kr1, T, d, m) - szum(kr0, T, d, m))) / zakres0)


def rho_surowe(kr1: Krzywa, kr0: Krzywa, T: float, d: float, zakres0: float) -> float:
    U = siatka_U(T, d)
    r = kr1.f(U) - kr0.f(U)
    return float(np.sqrt(np.mean(r * r)) / zakres0)


def skladnik(kr1: Krzywa, kr0: Krzywa, M0: dict, T: float, d: float, m: int) -> dict:
    M1 = metryki(kr1, T, d)
    dS = wygladz(kr1, T, d, m) - wygladz(kr0, T, d, m)
    czl = {"rms_dS_Pa": float(np.sqrt(np.mean(dS * dS))), "sigma_n_1_Pa": szum(kr1, T, d, m), "sigma_n_0_Pa": szum(kr0, T, d, m)}
    return {"pik_Pa": abs(M1["pik_Pa"] - M0["pik_Pa"]) / M0["pik_Pa"], "impuls_Pa_s": abs(M1["impuls_Pa_s"] - M0["impuls_Pa_s"]) / M0["impuls_Pa_s"],
            "krzywa": rho(kr1, kr0, T, d, m, M0["zakres_Pa"]), "krzywa_surowa": rho_surowe(kr1, kr0, T, d, M0["zakres_Pa"]), "metryki": M1,
            "krzywa_czlony": czl}


# ======================= rozdzielczość i zegar (spec. §6) =======================
def rozdzielczosc(kal: dict, M0: dict, T: float) -> dict:
    """δy = max(reszta_y A; B)/100·rozpiętość_y + ½·linia·|b_y,A|·mnożnik_y + ½·q_y; stałe przesunięcie → c_pik, c_impuls, ρ."""
    os_ = kal["os"]
    r = max(kal["kalibracja"]["A"][os_]["reszta_max_pp"], kal["kalibracja"]["B"][os_]["reszta_max_pp"])
    czl = {"kalibracja_y_Pa": r / 100.0 * kal["rozpietosc_SI"]["y"],
           "linia_Pa": 0.5 * kal["szerokosc_pt"] * abs(kal["kalibracja"]["A"][os_]["b"]) * kal["jednostki_SI"]["mnoznik_y"],
           "kwant_y_Pa": 0.5 * kal["kwant"]["y"]["q_SI"] if kal["kwant"]["y"]["q_SI"] is not None else 0.0}
    dy = sum(czl.values())
    return {"dy_Pa": dy, "czlony": czl, "pik_Pa": dy / M0["pik_Pa"], "impuls_Pa_s": dy * T / M0["impuls_Pa_s"],
            "krzywa": dy / M0["zakres_Pa"], "krzywa_surowa": dy / M0["zakres_Pa"]}


def dx_kal(kal: dict) -> float:
    """Odczyt zera osi x rysunku: max(reszta_x A; B)/100 × rozpiętość_x [s]."""
    return max(kal["kalibracja"]["A"]["x"]["reszta_max_pp"], kal["kalibracja"]["B"]["x"]["reszta_max_pp"]) / 100.0 * kal["rozpietosc_SI"]["x"]


def dx_kol(tv, lo: float, hi: float) -> float:
    u = np.unique(np.asarray(tv, float)[(np.asarray(tv) >= lo) & (np.asarray(tv) <= hi)])
    if u.size < 2:
        raise K069Error("E_ZEGAR", f"za mało wierzchołków w [{lo}; {hi}] s")
    return float(np.median(np.diff(u)))


def polszerokosc_zegara(dx_ref: float, dx_moc: float, dt_s: float, dx_kolumny: float, m_znacznik: float) -> float:
    return float(dx_ref + dx_moc + max(dt_s, dx_kolumny) + m_znacznik)


def kontrola_zapadu(t_zapad: float, przedzialy, a: float) -> dict:
    z0 = min(float(p[0]) for p in przedzialy)
    z1 = max(float(p[1]) for p in przedzialy)
    ok = z0 - a <= t_zapad <= z1 + a
    return {"t_zapad_s": float(t_zapad), "zaplon_s": [z0, z1], "a_s": float(a), "przedzial_s": [z0 - a, z1 + a],
            "status": "PASS" if ok else "BLOCKED", "kod": None if ok else "E_ZEGAR"}


def bbox_kolek_pdf(pdf: Path, strona: int, kolor) -> list[list[float]]:
    import fitz
    with fitz.open(pdf) as doc:
        pg = doc[int(strona) - 1]
        out = []
        for dr in pg.get_drawings():
            c = dr.get("color")
            if c and all(abs(a - b) <= 2e-3 for a, b in zip(c, kolor)) and len(dr["items"]) == 4 and all(it[0] == "c" for it in dr["items"]):
                r = dr["rect"]
                out.append([float(r.x0), float(r.y0), float(r.x1), float(r.y1)])
    return out


def zero_E2(kolko: dict, kal_x: dict, mnoznik_t: float, pdf: Path) -> dict:
    """t_kółko = (a_x + b_x·x_środka)·mnożnik_t; bbox karty musi być rysunkiem PDF (strona, barwa, 4 krzywe) — inaczej E_ZNACZNIK."""
    bb = [float(v) for v in kolko["bbox_pt"]]
    rys = bbox_kolek_pdf(pdf, kolko["strona"], kolko["kolor_rgb"])
    if not any(max(abs(p - q) for p, q in zip(bb, r)) <= TOL_BBOX_PT for r in rys):
        raise K069Error("E_ZNACZNIK", f"bbox kółka {bb} nie odpowiada żadnemu kółku PDF {rys}")
    xc = 0.5 * (bb[0] + bb[2])
    return {"x_srodka_pt": xc, "t_kolko_s": (kal_x["a"] + kal_x["b"] * xc) * mnoznik_t, "kolka_pdf_pt": rys}


# ======================= referencje =======================
def _kanaly(res: dict) -> dict:
    return res["kanaly"]


def _okno_mocy(p: Path) -> float:
    o = json.loads(p.read_text(encoding="utf-8"))["okno_s"]
    if isinstance(o, str):
        o = json.loads(o)
    return float(o[1])


def _wczytaj(out: Path) -> dict:
    """Wejścia (SHA przypięte) i kopie w wejscia/."""
    kat = out / "wejscia"
    d = {"pliki": {}}
    for rel in WEJSCIA:
        p = wejscie(rel)
        if not rel.endswith(".pdf"):
            dst = kat / rel.replace("/", "__")
            shutil.copyfile(p, dst)
        d["pliki"][rel] = p
    d["r17"] = json.loads(d["pliki"][f"{K017}/results.json"].read_text(encoding="utf-8"))
    d["r18"] = json.loads(d["pliki"][f"{K018}/results.json"].read_text(encoding="utf-8"))
    d["r68"] = json.loads(d["pliki"][f"{K068}/results.json"].read_text(encoding="utf-8"))
    d["tk"] = {"E1": _okno_mocy(d["pliki"][f"{K034}/moc_LI-E1.json"]), "E2": _okno_mocy(d["pliki"][f"{K034}/moc_LI-E2.json"])}
    c = lambda rel: czytaj_csv(d["pliki"][rel])
    d["sc"] = {"calc_A": c(f"{K018}/kanaly/LI-E1-dp14-calc_A.csv"), "calc_B": c(f"{K018}/kanaly/LI-E1-dp14-calc_B.csv"),
               "m14_A": c(f"{K017}/kanaly/LI-E1-dp14_A.csv"), "m14_B": c(f"{K017}/kanaly/LI-E1-dp14_B.csv"),
               "d11b_A": c(f"{K017}/kanaly/LI-E1-dp11b_A.csv"),
               "d11a_A": c(f"{K017}/kanaly/LI-E2-dp11a_A.csv"), "d11a_B": c(f"{K017}/kanaly/LI-E2-dp11a_B.csv")}
    return d


def kontrola_karty(karta: dict) -> dict:
    zg = {k: karta[k] for k in ("siatka_s", "wygladzanie_s", "probkowanie_Hz", "mc")}
    ok = zg == STALE and set(karta["referencje"]) == {"E1-NUM", "E1-EXP", "E2-EXP"} and karta["referencje"]["E1-NUM"]["rozbieznosc"] is None
    return {"stale": zg, "status": _status(ok)}


def zegar_wszystkie(d: dict, karta: dict, pdf: Path) -> dict:
    k17, k18 = _kanaly(d["r17"]), _kanaly(d["r18"])
    fs = 1.0 / float(karta["probkowanie_Hz"])
    sc = d["sc"]
    z = {}
    for ref, kal, tA in (("E1-NUM", k18["LI-E1-dp14-calc"], sc["calc_A"][0]), ("E1-EXP", k17["LI-E1-dp14"], sc["m14_A"][0])):
        czl = {"dx_ref_s": dx_kal(kal), "dx_moc_s": dx_kal(k17[karta["referencje"][ref]["moc"]["kanal_osi"]]), "dt_s": fs,
               "dx_kol_s": dx_kol(tA, 1e-12, POLOKNO_ZAPAD_E1_S[1]), "m_znacznik_s": 0.0}
        z[ref] = {"czlony": czl, "a_s": polszerokosc_zegara(czl["dx_ref_s"], czl["dx_moc_s"], czl["dt_s"], czl["dx_kol_s"], 0.0), "zero_s": 0.0}
    # kontrola zapadu E1-EXP
    tA, yA = sc["m14_A"]
    w = (tA > POLOKNO_ZAPAD_E1_S[0]) & (tA <= POLOKNO_ZAPAD_E1_S[1])
    tz = float(tA[w][int(np.argmin(yA[w]))])
    z["E1-EXP"]["kontrola_zapadu"] = kontrola_zapadu(tz, k17[karta["referencje"]["E1-EXP"]["kontrola_zapadu"]["kanal_zaplonu"]]["przedzialy_uciete"]["A"],
                                                     z["E1-EXP"]["a_s"])
    # E2
    re2 = karta["referencje"]["E2-EXP"]
    kal = k17[re2["kanal_kalibracji"]]
    zk = zero_E2(re2["zero"]["kolko"], kal["kalibracja"]["A"]["x"], kal["jednostki_SI"]["mnoznik_t"], pdf)
    tk = zk["t_kolko_s"]
    v2 = k17["LI-E2-dp11a"]
    t_pr = float(v2["t_s_s"])
    tA, yA = sc["d11a_A"]
    h = float(re2["zero"]["zapad"]["polokno_s"])
    w = (tA >= tk - h) & (tA <= tk + h)
    i = int(np.argmin(yA[w]))
    t_zap, y_zap = float(tA[w][i]), float(yA[w][i])
    ob = v2["okno_bazy_s"]
    s_tlo = float(np.std(yA[(tA >= ob[0]) & (tA <= ob[1])]))
    wazny = y_zap < -float(re2["zero"]["zapad"]["prog_sigma"]) * s_tlo
    m_zn = max(abs(t_pr - tk), abs(t_zap - tk) if wazny else 0.0)
    czl = {"dx_ref_s": dx_kal(kal), "dx_moc_s": dx_kal(k17[re2["moc"]["kanal_osi"]]), "dt_s": fs, "dx_kol_s": dx_kol(tA, tk - h, tk + h),
           "m_znacznik_s": m_zn}
    z["E2-EXP"] = {"czlony": czl, "a_s": polszerokosc_zegara(czl["dx_ref_s"], czl["dx_moc_s"], czl["dt_s"], czl["dx_kol_s"], m_zn),
                   "zero_s": tk, "znaczniki": {**zk, "t_prostokat_s": t_pr, "t_zapad_s": t_zap, "y_zapad_Pa": y_zap, "s_tlo_Pa": s_tlo,
                                               "zapad_wazny": bool(wazny), "okno_tla_s": ob}}
    return z


def krzywe(d: dict, zeg: dict) -> dict:
    sc, k17 = d["sc"], _kanaly(d["r17"])
    t0 = float(d["r17"]["kontrole"]["C3"]["t0_s"])
    z2 = zeg["E2-EXP"]["zero_s"]
    return {"E1-NUM": {"A": Krzywa(*sc["calc_A"], konwencja=True, nazwa="LI-E1-dp14-calc A"),
                       "B": Krzywa(*sc["calc_B"], konwencja=True, nazwa="LI-E1-dp14-calc B")},
            "E1-EXP": {"A": Krzywa(*sc["m14_A"], konwencja=True, nazwa="LI-E1-dp14 A"),
                       "B": Krzywa(*sc["m14_B"], konwencja=True, nazwa="LI-E1-dp14 B"),
                       "r11": Krzywa(*sc["d11b_A"], przes=-t0, nazwa="LI-E1-dp11b A (t − t₀ C3)")},
            "E2-EXP": {"A": Krzywa(*sc["d11a_A"], przes=-z2, nazwa="LI-E2-dp11a A (t − t_kółko)"),
                       "B": Krzywa(*sc["d11a_B"], przes=-z2, nazwa="LI-E2-dp11a B (t − t_kółko)")},
            "_t0_C3_s": t0, "_baza_11b": k17["LI-E1-dp11b"]["baza_SI"]}


def okna(d: dict, zeg: dict, kr: dict) -> dict:
    tk1 = min(kr["E1-NUM"]["A"].t_kon, kr["E1-NUM"]["B"].t_kon, kr["E1-EXP"]["A"].t_kon, kr["E1-EXP"]["B"].t_kon)
    a1 = max(zeg["E1-NUM"]["a_s"], zeg["E1-EXP"]["a_s"])
    tk2 = min(kr["E2-EXP"]["A"].t_kon, kr["E2-EXP"]["B"].t_kon)            # już na osi od zera E2
    return {"E1": {"T_s": min(d["tk"]["E1"], tk1 - a1), "t_k_moc_s": d["tk"]["E1"], "t_kon_ref_s": tk1, "a_s": a1},
            "E2": {"T_s": min(d["tk"]["E2"], tk2 - zeg["E2-EXP"]["a_s"]), "t_k_moc_s": d["tk"]["E2"], "t_kon_ref_s": tk2,
                   "a_s": zeg["E2-EXP"]["a_s"]}}


def referencja(ref: str, kr: dict, kal: dict, a: float, T: float, d_s: float, m: int, rozb: dict | None) -> dict:
    A = kr["A"]
    M0 = metryki(A, T, d_s)
    S0 = wygladz(A, T, d_s, m)
    nom = {**M0, "sigma_n_Pa": szum(A, T, d_s, m), "max_S_Pa": float(np.max(S0)), "t_max_S_s": float(siatka_U(T, d_s)[int(np.argmax(S0))])}
    sk = {"AB": skladnik(kr["B"], A, M0, T, d_s, m), "rozdzielczosc": rozdzielczosc(kal, M0, T)}
    zm, zp = skladnik(A.przesun(-a), A, M0, T, d_s, m), skladnik(A.przesun(+a), A, M0, T, d_s, m)
    sk["zegar"] = {k: max(zm[k], zp[k]) for k in ("pik_Pa", "impuls_Pa_s", "krzywa", "krzywa_surowa")}
    sk["zegar"]["metryki_minus"], sk["zegar"]["metryki_plus"] = zm["metryki"], zp["metryki"]
    sk["zegar"]["krzywa_czlony_minus"], sk["zegar"]["krzywa_czlony_plus"] = zm["krzywa_czlony"], zp["krzywa_czlony"]
    if rozb is None:
        sk["rozbieznosc"] = {"pik_Pa": 0.0, "impuls_Pa_s": 0.0, "krzywa": 0.0, "krzywa_surowa": 0.0, "uwaga": "nie dotyczy (spec. §6)"}
    elif "krzywa_r11" in rozb:
        sk["rozbieznosc"] = skladnik(rozb["krzywa_r11"], A, M0, T, d_s, m)
    else:
        sk["rozbieznosc"] = {**{k: rozb["wartosci"][k] for k in ("pik_Pa", "impuls_Pa_s", "krzywa", "krzywa_surowa")},
                             "uwaga": "oszacowanie z E1 (D-DIGIT v2)", "z_referencji": rozb["z_referencji"]}
    mc = STALE["mc"]
    U = {met: u95_mc([sk[s][met] for s in SKLADNIKI], mc["N"], mc["ziarno"], mc["kwantyl"]) for met in METRYKI}
    U["krzywa_gorna"] = u95_mc([sk[s]["krzywa_surowa"] for s in SKLADNIKI], mc["N"], mc["ziarno"], mc["kwantyl"])
    return {"okno_s": [0.0, T], "nominal": nom, "skladniki": sk, "U95": U}


def polaczenie(r68: dict) -> dict:
    k10 = r68["kontrole"]["K10"]
    return {"zasada": {
        "pik_impuls": "e = |M_m − M_r|/M_r; U95_por = kwantyl 0,95 z |Σ X_i^mod·(M_m/M_r) + Σ X_j^ref + X_E|, X ~ U(−c; c) niezależne (MC)",
        "NRMSE": "e = NRMSE; U95_por = kwantyl 0,95 z |Σ X_i^mod,ρ·(zakres_m/zakres_r) + Σ X_j^ref,ρ + X_E,ρ|",
        "model": "składniki K06.8 (siatka, krok, położenie, strefa) przeliczone dla sondy i okna P7 z zapisanych serii K06.8",
        "referencja": "składniki K06.9 tej referencji (NUM: bez rozbieżności 14/11b; EXP: z nią) dla okna P7",
        "energia": "X_E — „wejście energii”, reguła w spec. P7 przed CAL",
        "werdykt": "D02: PASS gdy e + U95 ≤ 15%; FAIL gdy e − U95 > 15%; inaczej BLOCKED; NUM i EXP osobno"},
        "model_K06_8_informacyjnie": {"run_id": r68["run_id"], "okno_s": [0.0, 0.06628], "sonda": "S5",
                                      "U95": {m: k10["U95"][m]["U95"] for m in METRYKI}, "skladniki": k10["skladniki"],
                                      "uwaga": "okno (0; 66,28] ms ≠ okno referencji E1 — nie łączyć bez przeliczenia (spec. §6)"}}


# ======================= przypadki błędne (spec. §8) =======================
def przypadki_bledne(out: Path, d: dict, karta: dict, kr: dict, zeg: dict, ok: dict, pdf: Path) -> dict:
    def proba(ocz, fn):
        try:
            w = fn()
            if isinstance(w, dict) and w.get("kod"):
                return {"odmowa": True, "kod": w["kod"], "oczekiwany": ocz, "zgodny": w["kod"] == ocz, "status": w.get("status")}
            return {"odmowa": False, "kod": None, "oczekiwany": ocz, "zgodny": False}
        except (K069Error, K068Error) as e:
            return {"odmowa": True, "kod": e.kod, "oczekiwany": ocz, "zgodny": e.kod == ocz, "opis": str(e)[:200]}
    X = {}
    A = kr["E1-NUM"]["A"].przesun(-zeg["E1-NUM"]["a_s"])
    X["X1"] = proba("E_DZIEDZINA", lambda: metryki(A, ok["E1"]["t_kon_ref_s"], STALE["siatka_s"]))
    k2 = copy.deepcopy(karta["referencje"]["E2-EXP"]["zero"]["kolko"])
    k2["bbox_pt"] = [k2["bbox_pt"][0] + 2.0, k2["bbox_pt"][1], k2["bbox_pt"][2] + 2.0, k2["bbox_pt"][3]]
    kal = _kanaly(d["r17"])["LI-E2-p11a"]
    X["X2"] = proba("E_ZNACZNIK", lambda: zero_E2(k2, kal["kalibracja"]["A"]["x"], kal["jednostki_SI"]["mnoznik_t"], pdf))
    (out / "bledne").mkdir(exist_ok=True)
    src = d["pliki"][f"{K017}/kanaly/LI-E1-dp14_A.csv"]
    b = bytearray(src.read_bytes())
    i = b.index(b",", 40) + 1
    b[i] = ord("9") if b[i] != ord("9") else ord("8")
    dst = out / "bledne" / "X3_LI-E1-dp14_A.csv"
    dst.write_bytes(bytes(b))
    X["X3"] = proba("E_WEJSCIE", lambda: sprawdz_sha(dst, WEJSCIA[f"{K017}/kanaly/LI-E1-dp14_A.csv"]))
    X["X4"] = {"nan": proba("E_SKLADNIK", lambda: u95_mc([float("nan"), 0.01, 0.0, 0.0], 1000, 1, 0.95)),
               "ujemny": proba("E_SKLADNIK", lambda: u95_mc([-0.01, 0.01, 0.0, 0.0], 1000, 1, 0.95))}
    X["X4"]["zgodny"] = X["X4"]["nan"]["zgodny"] and X["X4"]["ujemny"]["zgodny"]
    X["X5"] = proba("E_ZEGAR", lambda: kontrola_zapadu(0.005, _kanaly(d["r17"])["LI-E1-u"]["przedzialy_uciete"]["A"], zeg["E1-EXP"]["a_s"]))
    X["X6"] = proba("E_MODEL", lambda: wejscie(f"{K068}/cfd/B/case/postProcessing/sondy/0/p"))
    return X


# ======================= przebieg =======================
def _przebieg(out: Path, res: dict) -> None:
    K = res["kontrole"]
    karta = json.loads((ROOT / CARD_REL).read_text(encoding="utf-8"))
    d = _wczytaj(out)
    shutil.copyfile(ROOT / CARD_REL, out / "wejscia" / "karta.json")
    pdf = d["pliki"][PDF_REL]
    st_idx = {r: status_index(r) for r in INDEX_OCZ}
    K["K1"] = {"wejscia_sha256": {r: sha256_file(p) for r, p in d["pliki"].items()}, "index": st_idx,
               "status": _status(all(st_idx[r] == s for r, s in INDEX_OCZ.items()))}
    K["K2"] = kontrola_karty(karta)
    zeg = zegar_wszystkie(d, karta, pdf)
    K["K2"]["kolko_pdf"] = zeg["E2-EXP"]["znaczniki"]["kolka_pdf_pt"]
    K["K3"] = {"zegar": zeg, "status": "PASS"}
    kr = krzywe(d, zeg)
    ok = okna(d, zeg, kr)
    K["K4"] = {"okna": ok, "t0_C3_s": kr["_t0_C3_s"], "status": "PASS"}
    d_s, m = STALE["siatka_s"], int(round(STALE["wygladzanie_s"] / (2 * STALE["siatka_s"])))
    k17, k18 = _kanaly(d["r17"]), _kanaly(d["r18"])
    refs = {}
    refs["E1-NUM"] = referencja("E1-NUM", kr["E1-NUM"], k18["LI-E1-dp14-calc"], zeg["E1-NUM"]["a_s"], ok["E1"]["T_s"], d_s, m, None)
    refs["E1-EXP"] = referencja("E1-EXP", kr["E1-EXP"], k17["LI-E1-dp14"], zeg["E1-EXP"]["a_s"], ok["E1"]["T_s"], d_s, m,
                                {"krzywa_r11": kr["E1-EXP"]["r11"]})
    e1 = refs["E1-EXP"]["skladniki"]["rozbieznosc"]
    refs["E2-EXP"] = referencja("E2-EXP", kr["E2-EXP"], k17["LI-E2-p11a"], zeg["E2-EXP"]["a_s"], ok["E2"]["T_s"], d_s, m,
                                {"wartosci": e1, "z_referencji": "E1-EXP"})
    for r, v in refs.items():
        v.update(typ=karta["referencje"][r]["typ"], kanal=karta["referencje"][r]["kanal"], a_s=zeg[r]["a_s"])
        v["status"] = zeg["E1-EXP"]["kontrola_zapadu"]["status"] if r == "E1-EXP" else "PASS"
    res["referencje"] = refs
    fin = lambda v: np.isfinite(v) and v >= 0
    K["K5"] = {"status": _status(all(fin(refs[r]["nominal"][k]) for r in refs for k in ("pik_Pa", "impuls_Pa_s", "zakres_Pa", "sigma_n_Pa")))}
    K["K6"] = {"status": _status(all(fin(refs[r]["skladniki"][s][met]) for r in refs for s in SKLADNIKI for met in METRYKI)
                                 and all(refs["E1-NUM"]["skladniki"]["rozbieznosc"][met] == 0.0 for met in METRYKI))}
    K["K7"] = {"status": _status(all(fin(refs[r]["U95"][met]["U95"]) for r in refs for met in METRYKI + ("krzywa_gorna",)))}
    K["K8"] = {"status": _status(all(refs["E2-EXP"]["skladniki"]["rozbieznosc"][met] == e1[met] for met in METRYKI + ("krzywa_surowa",))
                                 and refs["E2-EXP"]["skladniki"]["rozbieznosc"]["uwaga"] == "oszacowanie z E1 (D-DIGIT v2)")}
    X = przypadki_bledne(out, d, karta, kr, zeg, ok, pdf)
    res["bledne"] = X
    K["K9"] = {"status": _status(all(X[k]["zgodny"] for k in X))}
    res["polaczenie"] = polaczenie(d["r68"])
    res["obserwacje"] = {
        "O1_pik_a_maxS": {r: {"pik_Pa": refs[r]["nominal"]["pik_Pa"], "t_piku_s": refs[r]["nominal"]["t_piku_s"],
                              "max_S_Pa": refs[r]["nominal"]["max_S_Pa"], "t_max_S_s": refs[r]["nominal"]["t_max_S_s"]} for r in refs},
        "O2_szum_do_zakresu": {r: refs[r]["nominal"]["sigma_n_Pa"] / refs[r]["nominal"]["zakres_Pa"] for r in refs},
        "O3_rho_surowe": {r: {s: refs[r]["skladniki"][s]["krzywa_surowa"] for s in SKLADNIKI} for r in refs},
        "O4_znaczniki": {"E2": zeg["E2-EXP"]["znaczniki"], "E1_zapad_14": zeg["E1-EXP"]["kontrola_zapadu"]}}
    res["wejscia_sha256_po"] = {r: sha256_file(ROOT / r) for r in WEJSCIA}
    res["_wykres"] = {"kr": kr, "ok": ok, "zeg": zeg, "d_s": d_s, "m": m}


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K06.9-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "wejscia").mkdir()
    import fitz
    import matplotlib
    env = env_versions() | {"matplotlib": matplotlib.__version__, "pymupdf": fitz.VersionBind}
    res = {"run_id": run_id, "stage": "K06", "increment": "K06.9 składniki U95 referencji ciśnienia Li E1 (NUM, EXP) i E2 (EXP) — P6b cz. 2",
           "rodzaj": "budżet niepewności referencji z jawnej publikacji (bez CFD, bez wyników modelu), " + ETYKIETA,
           "wiersz_macierzy": "K01/T35 „Li E1/E2 U95 referencji ciśnienia (K06.9)”",
           "started": t0.isoformat(), "code_sha256": code_hash(), "env": env,
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)}, "karta": CARD_REL, "karta_sha256": sha256_file(ROOT / CARD_REL),
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k06_9"] + sys.argv[1:]),
           "parametry": {**STALE, "m_wygladzania": int(round(STALE["wygladzanie_s"] / (2 * STALE["siatka_s"]))), "skladniki": list(SKLADNIKI),
                         "tol_bbox_pt": TOL_BBOX_PT, "polokno_zapadu_E1_s": list(POLOKNO_ZAPAD_E1_S)},
           "wejscia_sha256": {r: sha256_file(ROOT / r) for r in WEJSCIA}, "kontrole": {}, "blad": None}
    with luk.zapis_dostepu() as audyt:
        try:
            _przebieg(out, res)
        except Exception as e:  # odmowa wejścia, znacznika lub dziedziny: zapis zamiast wywrócenia
            res["blad"] = f"{type(e).__name__}: {e}"
    wyk = res.pop("_wykres", None)
    pl = list(audyt)
    res["audyt_otwarc"] = {"pliki": pl, "pod_tests": [p for p in pl if p.startswith("tests/")],
                           "oracle": [p for p in pl if "technical-oracles" in p],
                           "model": [p for p in pl if any(w in p.lower() for w in WZORZEC_MODELU)
                                     or p.startswith(("runs/K04.4", "runs/K06.7")) or (p.startswith("runs/K06.8") and not p.endswith("results.json"))]}
    K = res["kontrole"]
    K["K10"] = {"audyt": {k: res["audyt_otwarc"][k] for k in ("pod_tests", "oracle", "model")},
                "wersje": {k: env.get(k) for k in ("python", "numpy", "pymupdf", "matplotlib")},
                "status": _status(not res["audyt_otwarc"]["pod_tests"] and not res["audyt_otwarc"]["oracle"] and not res["audyt_otwarc"]["model"]
                                  and all(env.get(k) for k in ("python", "numpy", "pymupdf", "matplotlib")))}
    if K.get("K1"):
        K["K1"]["status"] = _status(K["K1"]["status"] == "PASS" and res["wejscia_sha256"] == res.get("wejscia_sha256_po"))
    tech = [f"K{i}" for i in range(1, 11)]
    if res["blad"] is not None or not all((K.get(k) or {}).get("status") == "PASS" for k in tech):
        res["status"] = "FAIL"
    elif any(v["status"] == "BLOCKED" for v in res["referencje"].values()):
        res["status"] = "BLOCKED"
    else:
        res["status"] = "PASS"
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    res["czas_przebiegu_s"] = (dt.datetime.fromisoformat(res["finished"]) - t0).total_seconds()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                                      encoding="utf-8")
    if res.get("referencje"):
        _csv(out, res)
    if wyk is not None:
        try:
            _plot(out, res, wyk)
        except Exception as e:  # wykres nie może wywrócić przebiegu — brak obrazu wykrywa test
            (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    return out


def _csv(out: Path, res: dict) -> None:
    lines = ["referencja,typ,metryka," + ",".join(SKLADNIKI) + ",U95,suma_liniowa,rss_2sigma"]
    for r, v in res["referencje"].items():
        for met in METRYKI:
            u = v["U95"][met]
            lines.append(",".join([r, v["typ"], met] + [repr(float(v["skladniki"][s][met])) for s in SKLADNIKI]
                                  + [repr(u["U95"]), repr(u["suma_liniowa"]), repr(u["rss_2sigma"])]))
    with open(out / "skladniki_U95_ref.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def _plot(out: Path, res: dict, w: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kr, ok, zeg, d_s, m = w["kr"], w["ok"], w["zeg"], w["d_s"], w["m"]
    R = res["referencje"]
    fig, ax = plt.subplots(2, 3, figsize=(19, 10.5))
    T1, T2 = ok["E1"]["T_s"], ok["E2"]["T_s"]
    U1, U2 = siatka_U(T1, d_s), siatka_U(T2, d_s)
    a = ax[0, 0]
    for ref, kol in (("E1-EXP", "#257de0"), ("E1-NUM", "#f47230")):
        A = kr[ref]["A"]
        a.plot(U1 * 1e3, A.f(U1) / 1e3, lw=0.5 if ref == "E1-EXP" else 1.5, color=kol, label=f"{ref} {R[ref]['kanal']} (A)")
        a.plot(U1 * 1e3, wygladz(A, T1, d_s, m) / 1e3, lw=1.0, ls="--", color=kol, alpha=0.8, label=f"{ref} S(f), 2 ms")
        n = R[ref]["nominal"]
        a.plot(n["t_piku_s"] * 1e3, n["pik_Pa"] / 1e3, "v", color=kol, ms=7)
    a.set(xlabel="czas od początku łuku [ms]", ylabel="Δp [kPa]", title=f"E1: referencje NUM i EXP w oknie (0; {T1 * 1e3:.3f}] ms (▼ pik)")
    a.legend(fontsize=7, loc="lower right")
    a.grid(color="0.9")
    a = ax[0, 1]
    A, r11 = kr["E1-EXP"]["A"], kr["E1-EXP"]["r11"]
    a.plot(U1 * 1e3, wygladz(A, T1, d_s, m) / 1e3, color="#257de0", label="rys. 14 'Measured' S(f)")
    a.plot(U1 * 1e3, wygladz(r11, T1, d_s, m) / 1e3, color="#7a3db8",
           label=f"rys. 11b − baza, t − t₀ (C3 t₀ = {kr['_t0_C3_s'] * 1e3:.2f} ms) S(f)")
    rz = R["E1-EXP"]["skladniki"]["rozbieznosc"]
    a.set(xlabel="czas [ms]", ylabel="Δp [kPa]",
          title=f"Rozbieżność 14/11b (EXP E1): pik {rz['pik_Pa'] * 100:.2f}%, impuls {rz['impuls_Pa_s'] * 100:.2f}%, ρ {rz['krzywa'] * 100:.2f}%")
    a.legend(fontsize=8, loc="lower right")
    a.grid(color="0.9")
    a = ax[0, 2]
    tA, yA = kr["E1-EXP"]["A"].tv, kr["E1-EXP"]["A"].yv
    wv = tA <= 0.004
    a.plot(tA[wv] * 1e3, yA[wv] / 1e3, "o-", ms=3, lw=0.6, color="#257de0", label="E1-EXP 'Measured' A (wierzchołki)")
    tc, yc = kr["E1-NUM"]["A"].tv, kr["E1-NUM"]["A"].yv
    wc = tc <= 0.004
    a.plot(tc[wc] * 1e3, yc[wc] / 1e3, "s-", ms=2, lw=0.8, color="#f47230", label="E1-NUM 'Calculated' A")
    kz = zeg["E1-EXP"]["kontrola_zapadu"]
    a.axvspan(kz["zaplon_s"][0] * 1e3, kz["zaplon_s"][1] * 1e3, color="0.8", alpha=0.6, label="szpilka zapłonu rys. 9c (ucięcie U)")
    a.axvspan(kz["przedzial_s"][0] * 1e3, kz["przedzial_s"][1] * 1e3, color="0.9", alpha=0.5, label=f"± a = {kz['a_s'] * 1e3:.3f} ms")
    a.axvline(kz["t_zapad_s"] * 1e3, color="#257de0", ls=":", label=f"zapad 14: {kz['t_zapad_s'] * 1e3:.3f} ms — {kz['status']}")
    a.set(xlabel="czas [ms]", ylabel="Δp [kPa]", title="E1: zegar — zapad przy zapłonie a szpilka rys. 9c", xlim=(-1, 4))
    a.legend(fontsize=7, loc="lower right")
    a.grid(color="0.9")
    a = ax[1, 0]
    zn = zeg["E2-EXP"]["znaczniki"]
    tk = zn["t_kolko_s"]
    t2, y2 = kr["E2-EXP"]["A"].tv + tk, kr["E2-EXP"]["A"].yv
    w2 = (t2 >= tk - 0.015) & (t2 <= tk + 0.015)
    a.plot(t2[w2] * 1e3, y2[w2] / 1e3, "o-", ms=2, lw=0.5, color="#1f8a5b", label="E2 rys. 11a − baza (A)")
    a.axvline(tk * 1e3, color="#bf00bf", lw=1.5, label=f"kółko 'Starting point of arcing' {tk * 1e3:.3f} ms (zero E2)")
    a.axvline(zn["t_prostokat_s"] * 1e3, color="red", ls="--", label=f"prostokąt 'Arc duration' {zn['t_prostokat_s'] * 1e3:.3f} ms")
    a.axvline(zn["t_zapad_s"] * 1e3, color="k", ls=":", label=f"zapad {zn['t_zapad_s'] * 1e3:.3f} ms ({'ważny' if zn['zapad_wazny'] else 'nieważny'})")
    a.axvspan((tk - zeg["E2-EXP"]["a_s"]) * 1e3, (tk + zeg["E2-EXP"]["a_s"]) * 1e3, color="#bf00bf", alpha=0.1,
              label=f"± a_E2 = {zeg['E2-EXP']['a_s'] * 1e3:.3f} ms")
    a.set(xlabel="czas osi rys. 11a [ms]", ylabel="Δp [kPa]", title="E2: zero zegara — znaczniki autorów i zapad")
    a.legend(fontsize=7, loc="upper left")
    a.grid(color="0.9")
    a = ax[1, 1]
    A2 = kr["E2-EXP"]["A"]
    a.plot(U2 * 1e3, A2.f(U2) / 1e3, lw=0.5, color="#1f8a5b", label="E2 (A), t − t_kółko")
    a.plot(U2 * 1e3, wygladz(A2, T2, d_s, m) / 1e3, color="#1f8a5b", ls="--", label="S(f), 2 ms")
    for tau, kol in ((-zeg["E2-EXP"]["a_s"], "0.5"), (zeg["E2-EXP"]["a_s"], "0.2")):
        a.plot(U2 * 1e3, wygladz(A2.przesun(tau), T2, d_s, m) / 1e3, color=kol, lw=0.8, label=f"S(f) przesunięte τ = {tau * 1e3:+.3f} ms")
    a.set(xlabel="czas od zapłonu E2 [ms]", ylabel="Δp [kPa]", title=f"E2: referencja w oknie (0; {T2 * 1e3:.2f}] ms i przesunięcia zegara")
    a.legend(fontsize=7, loc="lower right")
    a.grid(color="0.9")
    a = ax[1, 2]
    wid = 0.2
    kol = {"AB": "#9aa5b1", "rozdzielczosc": "#5b8def", "zegar": "#e0a43a", "rozbieznosc": "#c0504d"}
    etyk = []
    for j, ref in enumerate(R):
        for i, met in enumerate(METRYKI):
            base = j * 3.6 + i * 1.1
            for k, s in enumerate(SKLADNIKI):
                a.bar(base + k * wid, R[ref]["skladniki"][s][met] * 100, wid, color=kol[s], label=s if (j == 0 and i == 0) else None)
            a.plot(base + 1.5 * wid, R[ref]["U95"][met]["U95"] * 100, "k_", ms=18, mew=2, label="U95 MC" if (j == 0 and i == 0) else None)
            etyk.append((base + 1.5 * wid, f"{ref}\n{met.split('_')[0]}"))
    a.set_xticks([p for p, _ in etyk], [e for _, e in etyk], fontsize=6)
    a.set(ylabel="% (pik, impuls: względnie; krzywa: ρ)", title="Składniki U95 referencji i U95 (MC, N 10⁶, ziarno 20261213)")
    a.legend(fontsize=7)
    a.grid(axis="y", color="0.9")
    fig.suptitle(f"K06.9: składniki U95 referencji ciśnienia Li (NUM E1, EXP E1, EXP E2) — {res['run_id']} — status {res['status']} "
                 f"(bez wyników modelu)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "K06_9_referencje.png", dpi=90)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()
