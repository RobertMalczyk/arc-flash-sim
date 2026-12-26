"""Przebieg K03.4 — T35 (diagnoza T05/T33): moc i energia łuku Li 2017 E1 (6 kV, rys. 9c) i E2 (4,35 kV, rys. 9b) z kanałów K01.7;
porównanie E1 z energią z tekstu (27,488 kJ, s. 12) i z ∫P rys. 13; składniki U95 energii; wyjście Replay (M07-moc-v1) dla P5.

Uruchomienie:  python -X utf8 -m arcflash.k03_4 [--runs runs] [--k017 runs/K01.7-20261211T080952-2edb5ae8]
Kryteria: raporty/K03_4_specyfikacja.md. Źródło K01.7 tylko do odczytu (kopie w <przebieg>/wejscia/ ze SHA256).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import sys
import traceback
from pathlib import Path

import fitz
import numpy as np

from . import luk
from .digit_karta import wzgl, zapisz_json
from .k00 import ROOT, code_hash, env_versions
from .k01_8 import srednia as srednia_pokrycia
from .manifest import sha256_file

SPEC_REL = "raporty/K03_4_specyfikacja.md"
PDF_REL = "inputs/energies-10-00294.pdf"
K017_DOMYSLNY = "runs/K01.7-20261211T080952-2edb5ae8"
H_S = 1e-5                      # krok siatki okna i serii Replay (10 µs)
E1_REF_J, PROG_K3 = 27488.0, 0.10
OKNO_DIAG_S, N_OKIEN = 5e-3, 12
STRZALY = {"E1": {"rysunek": "9c", "u": "LI-E1-u", "i": "LI-E1-i", "rola": "CAL"},
           "E2": {"rysunek": "9b", "u": "LI-E2-u", "i": "LI-E2-i", "rola": "DEV"}}
KANAL_P13 = "LI-E1-P"
KANALY = ["LI-E1-u", "LI-E1-i", "LI-E2-u", "LI-E2-i", KANAL_P13]
CYTATY = {
    "E1": {"strona": 12, "tekst": "The arc energy is about 27.488 kJ"},
    "rys13": {"strona": 12, "tekst": "which is obtained by the arc voltage times arc current"},
    "rys9": {"strona": 8, "tekst": "The typical waveforms of the current and arc voltage at different arc energy values are shown in Figure 9"},
    "minimum": {"strona": 11, "tekst": "the minimum arc energy is about 5.982 kJ in the experiments"},
    "temperatura": {"strona": 12, "tekst": "the average temperature is only about 323 K when the arc energy is 33.326 kJ"},
    "napiecia": {"strona": 10, "tekst": "charging voltages are 4.35 and 6 kV (g = 10 cm)"},
}
ETYKIETA = "jawne, bez powiernika (D03 v3/v4)"
CHARAKTER = "pomiar (digitalizacja rysunku publikacji Li 2017)"

_AKT: list[list[str]] = []
_HOOK = [False]


def _hook(ev: str, args) -> None:
    if _AKT and ev == "open":
        try:
            _AKT[-1].append(os.path.abspath(str(args[0])))
        except Exception:
            pass


class K034Error(ValueError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


# ---------- funkcja ścieżki u*(t) i całka dokładna dla estymatora (spec. definicje 1, 4) ----------
def csv(p: Path):
    d = np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2)
    return d[:, 0], d[:, 1]


def odcinki(t, y) -> tuple:
    """Odcinki łamanej o t₀ ≠ t₁ (krawędzie pionowe bez wagi), uporządkowane rosnąco w t: (lo, hi, y_lo, y_hi)."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    t0, t1, y0, y1 = t[:-1], t[1:], y[:-1], y[1:]
    m = t1 != t0
    t0, t1, y0, y1 = t0[m], t1[m], y0[m], y1[m]
    sw = t1 < t0
    return np.where(sw, t1, t0), np.where(sw, t0, t1), np.where(sw, y1, y0), np.where(sw, y0, y1)


def _srednia_przejsc(seg, x, pokrycie) -> np.ndarray:
    lo, hi, ylo, yhi = seg
    v = ylo[None, :] + (yhi - ylo)[None, :] * (x[:, None] - lo[None, :]) / (hi - lo)[None, :]
    n = pokrycie.sum(axis=1)
    if np.any(n == 0):
        raise K034Error("E_EKSTRAPOLACJA", f"brak odcinka ścieżki w {x[n == 0][:3]} s")
    return np.sum(np.where(pokrycie, v, 0.0), axis=1) / n


def wartosci(seg, x) -> np.ndarray:
    """u*(x): średnia wartości odcinków zawierających x (domknięte)."""
    x = np.asarray(x, float)
    lo, hi = seg[0], seg[1]
    return _srednia_przejsc(seg, x, (lo[None, :] <= x[:, None]) & (hi[None, :] >= x[:, None]))


def _na_odcinkach(seg, a, b):
    """u* w a, środku i b odcinków [a, b] o stałym zbiorze przejść (odcinki ścieżki pokrywające cały [a, b])."""
    lo, hi = seg[0], seg[1]
    pok = (lo[None, :] <= a[:, None]) & (hi[None, :] >= b[:, None])
    return [_srednia_przejsc(seg, x, pok) for x in (a, 0.5 * (a + b), b)]


def podzial(segs, a: float, b: float, granice=()) -> np.ndarray:
    pts = [a, b] + [float(g) for g in granice if a < g < b]
    for s in segs:
        for t in (s[0], s[1]):
            pts += t[(t > a) & (t < b)].tolist()
    return np.unique(np.asarray(pts, float))


def _maska(x, przedzialy) -> np.ndarray:
    m = np.zeros(x.size, bool)
    for g0, g1 in przedzialy:
        m |= (x > g0) & (x < g1)
    return m


def calka(segs, a: float, b: float, wyklucz=(), tylko=None, fun=None) -> float:
    """∫_a^b fun(u*₁, u*₂, …) dt bez przedziałów `wyklucz` (lub tylko na `tylko`); domyślnie iloczyn. Simpson na odcinkach podziału
    (dokładny dla iloczynu dwóch funkcji liniowych)."""
    gr = [g for p in list(wyklucz) + list(tylko or []) for g in p[:2]]
    pts = podzial(segs, a, b, gr)
    A, B = pts[:-1], pts[1:]
    M = 0.5 * (A + B)
    keep = ~_maska(M, wyklucz)
    if tylko is not None:
        keep &= _maska(M, tylko)
    A, B = A[keep], B[keep]
    if A.size == 0:
        return 0.0
    vals = [_na_odcinkach(s, A, B) for s in segs]
    f = fun or (lambda *v: np.prod(v, axis=0))
    Pa, Pm, Pb = (f(*[v[k] for v in vals]) for k in range(3))
    return float(np.sum((B - A) / 6.0 * (Pa + 4.0 * Pm + Pb)))


def koniec_okna(*sciezki) -> float:
    """T = h·⌊min(koniec ścieżek)/h⌋ (spec. definicja 3)."""
    return round(np.floor(min(float(np.max(t)) for t in sciezki) / H_S + 1e-9)) * H_S


# ---------- strzał: E_dol, E_gor, digitalizacja, seria Replay ----------
def _uciecie_w_oknie(przedzialy, T: float) -> list:
    return [[max(0.0, p[0]), min(T, p[1])] for p in przedzialy if min(T, p[1]) > max(0.0, p[0])]


def warunek_pradu(seg_i, ti_wierz, yi_wierz, przedzialy, q: float) -> dict:
    """Spec. def. 6: w każdym przedziale i ≥ −q i Δi ≥ −q (i*(a), wierzchołki I wewnątrz w kolejności ścieżki, i*(b))."""
    sek, ok = [], True
    for a, b in przedzialy:
        w = (ti_wierz > a) & (ti_wierz < b)
        s = [float(wartosci(seg_i, [a])[0])] + yi_wierz[w].tolist() + [float(wartosci(seg_i, [b])[0])]
        d = np.diff(s)
        ok_p = bool(min(s) >= -q and (d.size == 0 or d.min() >= -q))
        ok &= ok_p
        sek.append({"przedzial_s": [a, b], "i_A": s, "min_i_A": float(min(s)), "min_przyrost_A": float(d.min()) if d.size else None,
                    "spelniony": ok_p})
    return {"q_I_A": q, "przedzialy": sek, "spelniony": ok}


def strzal(nazwa: str, kan: dict, k017: dict) -> dict:
    s = STRZALY[nazwa]
    vu, vi = k017["kanaly"][s["u"]], k017["kanaly"][s["i"]]
    ch = {(k, m): csv(kan[(k, m)]) for k in (s["u"], s["i"]) for m in ("A", "B")}
    seg = {km: odcinki(*v) for km, v in ch.items()}
    T = koniec_okna(*[v[0] for v in ch.values()])
    if T <= 0 or min(float(np.min(v[0])) for v in ch.values()) > 0:
        raise K034Error("E_EKSTRAPOLACJA", f"{nazwa}: ścieżki nie pokrywają [0; T]")
    sA = [seg[(s["u"], "A")], seg[(s["i"], "A")]]
    sB = [seg[(s["u"], "B")], seg[(s["i"], "B")]]
    E_dol = calka(sA, 0.0, T)
    # ucięcie (def. 5, 6)
    U0 = float(vu["strzal"]["napiecie_ladowania_kV"]) * 1e3
    pu = vu["przedzialy_uciete"]
    kier = sorted({p[2] for p in pu["A"] + pu["B"]})
    uc_A = _uciecie_w_oknie(pu["A"], T)
    q_I = float(vi["kwant"]["y"]["q_SI"])
    ti, yi = ch[(s["i"], "A")]
    war = warunek_pradu(sA[1], ti, yi, uc_A, q_I)
    if kier not in ([], ["gora"]):
        E_gor, powod = None, f"przedziały ucięcia z kierunkiem {kier} — ograniczenie górne zdefiniowane tylko dla 'gora'"
    elif not war["spelniony"]:
        E_gor, powod = None, "warunek prądu (i ≥ −q, Δi ≥ −q) niespełniony w przedziale ucięcia — U ≤ U₀ nieuzasadnione"
    else:
        dE = calka(sA, 0.0, T, tylko=uc_A, fun=lambda u, i: U0 * np.maximum(i, 0.0) - u * i)
        E_gor, powod = E_dol + dE, None
    # digitalizacja (def. 7)
    wyk = [list(g[:2]) for g in vu["luki_B_s"] + vi["luki_B_s"] + pu["A"] + pu["B"]]
    E_Aw, E_Bw = calka(sA, 0.0, T, wyklucz=wyk), calka(sB, 0.0, T, wyklucz=wyk)
    d_rel = abs(E_Aw - E_Bw) / E_Aw
    # seria Replay (def. 10)
    N = int(round(T / H_S))
    t = np.arange(N + 1) * H_S
    P = wartosci(sA[0], t) * wartosci(sA[1], t)
    return {"rysunek": s["rysunek"], "rola": s["rola"], "kanaly": {"u": s["u"], "i": s["i"]}, "okno_s": [0.0, T], "h_s": H_S,
            "E_dol_J": E_dol, "E_gor_J": E_gor,
            "uciecie": {"przedzialy_A_s": pu["A"], "przedzialy_B_s": pu["B"], "przedzialy_A_w_oknie_s": uc_A, "U0_V": U0,
                        "granica_ramki_V": vu["wartosc_graniczna_SI"], "warunek_pradu": war, "E_gor_powod_braku": powod,
                        "dE_J": None if E_gor is None else E_gor - E_dol,
                        "konwencja_dolna": "cięciwa między wierzchołkami brzegowymi A (łamana CSV)",
                        "uzasadnienie_gornej": "u_łuku ≤ U_C ≤ U₀ przy i ≥ 0 i di/dt ≥ 0 (obwód szeregowy, |U_C| ≤ U₀)"},
            "digitalizacja": {"wykluczenia_s": wyk, "E_A_wsp_J": E_Aw, "E_B_wsp_J": E_Bw, "delta_wzgl": d_rel, "u_dig_J": d_rel * E_dol,
                              "udzial_E_dol_poza_D_wsp": (E_dol - E_Aw) / E_dol},
            "_seria": (t, P)}


def rys13(kan: dict, k017: dict, T1: float, E1: float, seria_E1) -> dict:
    v = k017["kanaly"][KANAL_P13]
    tA, yA = csv(kan[(KANAL_P13, "A")])
    tB, yB = csv(kan[(KANAL_P13, "B")])
    if min(tA.max(), tB.max()) < T1 or max(tA.min(), tB.min()) > 0:
        raise K034Error("E_EKSTRAPOLACJA", f"rys. 13 nie pokrywa [0; {T1}] s")
    sA, sB = odcinki(tA, yA), odcinki(tB, yB)
    E13 = calka([sA], 0.0, T1)
    wyk = [list(g[:2]) for g in v["luki_B_s"] + v["przedzialy_uciete"]["A"] + v["przedzialy_uciete"]["B"]]
    E_Aw, E_Bw = calka([sA], 0.0, T1, wyklucz=wyk), calka([sB], 0.0, T1, wyklucz=wyk)
    sU, sI = seria_E1
    okna = []
    for k in range(N_OKIEN + 1):
        a, b = (k * OKNO_DIAG_S, (k + 1) * OKNO_DIAG_S) if k < N_OKIEN else (N_OKIEN * OKNO_DIAG_S, T1)
        p9 = calka([sU, sI], a, b) / (b - a)
        p13 = srednia_pokrycia(tA, yA, a, b)
        okna.append({"okno_s": [a, b], "P_9c_W": p9, "P_13_W": p13, "d_W": p9 - p13})
    return {"kanal": KANAL_P13, "okno_s": [0.0, T1], "E13_dol_J": E13, "przedzialy_uciete_A_s": v["przedzialy_uciete"]["A"],
            "granica_ramki_W": v["wartosc_graniczna_SI"],
            "digitalizacja": {"wykluczenia_s": wyk, "E_A_wsp_J": E_Aw, "E_B_wsp_J": E_Bw, "delta_wzgl": abs(E_Aw - E_Bw) / E_Aw},
            "okna": okna, "max_abs_d_W": float(max(abs(o["d_W"]) for o in okna)),
            "wejscie_energii": {"E1_J": E1, "E13_J": E13, "roznica_J": E1 - E13, "e13": (E1 - E13) / E13}}


def zapisz_replay(out: Path, nazwa: str, st: dict, pochodzenie: dict) -> dict:
    """CSV t_lok_s,P_W + JSON (meta czas.wczytaj + pochodzenie M02) → luk.replay → luk.zapisz → kontrola_bilansu wobec E_dol."""
    t, P = st["_seria"]
    kat = out / "wejscie_P5"
    kat.mkdir(exist_ok=True)
    p = kat / f"P_LI-{nazwa}.csv"
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write("t_lok_s,P_W\n" + "".join(f"{float(a)!r},{float(b)!r}\n" for a, b in zip(t, P)))
    port = f"LI2017/{nazwa}/luk"
    meta = {"kanal": "P_W", "jednostka": "W", "zegar": f"rys. {st['rysunek']}: zero osi = początek łuku (publikacja)", "port": port,
            "t_znacznik_lok_s": 0.0, "pochodzenie": pochodzenie}
    zapisz_json(p.with_suffix(".json"), meta)
    rek = luk.replay(p, port, st["okno_s"])
    luk.zapisz(rek, out, f"LI-{nazwa}")
    kb = luk.kontrola_bilansu(rek, st["E_dol_J"])
    return {"csv": wzgl(p, out, ROOT), "json": wzgl(p.with_suffix(".json"), out, ROOT), "moc": f"<przebieg>/moc_LI-{nazwa}.csv",
            "port": port, "E_J": rek["E_J"], "luki_s": rek["luki_s"], "jakosc": rek["jakosc"], "kontrola_bilansu": kb,
            "n": int(t.size), "P_max_W": float(np.max(P))}


# ---------- kontrole ----------
def tekst_pdf() -> dict[int, str]:
    doc = fitz.open(ROOT / PDF_REL)
    t = {i + 1: re.sub(r"\s+", " ", doc[i].get_text()) for i in range(doc.page_count)}
    doc.close()
    return t


def cytaty() -> dict:
    tx = tekst_pdf()
    zn = {k: c["tekst"] in tx[c["strona"]] for k, c in CYTATY.items()}
    kj9 = "kJ" in tx[9]
    ok = all(zn.values()) and not kj9
    return {"cytaty": CYTATY, "znalezione": zn, "kJ_na_s9": kj9, "E1_ref_J": E1_REF_J if zn["E1"] else None,
            "E2_ref": {"wartosc_J": None, "status": "bez referencji",
                       "sprawdzone": ["s. 8 (rys. 9: przebiegi przy różnych energiach, bez liczb)", "s. 9 (rys. 9: brak 'kJ' w tekście, render)",
                                      "s. 11 (5,982 kJ = minimum wszystkich prób)", "s. 12 (33,326 kJ, strzał nieprzypisany)",
                                      "rys. 12 (punkty bez oznaczenia strzałów; bez nowej digitalizacji, D01 v1)"]},
            "status": "PASS" if ok else "FAIL"}


def zrodlo(k017: str) -> tuple[dict, list[Path], dict]:
    src = ROOT / k017
    rid = src.name
    st = [json.loads(x) for x in (ROOT / "runs/INDEX.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    stat = [d["status"] for d in st if d["run_id"] == rid]
    r = json.loads((src / "results.json").read_text(encoding="utf-8"))
    pliki = [src / "results.json"] + [src / "kanaly" / f"{k}_{m}.csv" for k in KANALY for m in ("A", "B")]
    zgod = {f"{k}_{m}": r["kanaly"][k]["pliki"][m]["sha256"] == sha256_file(src / "kanaly" / f"{k}_{m}.csv")
            for k in KANALY for m in ("A", "B")}
    info = {"run_id": rid, "status_index": stat[-1] if stat else None,
            "kanaly_przyjete": {k: r["kanaly"][k]["status"] for k in KANALY},
            "C2_zegar": {k: r["kontrole"].get(f"C2 LI-{k}", {}).get("status") for k in ("9b", "9c")}, "sha256_zgodne_z_results": zgod}
    ok = (bool(stat) and stat[-1].startswith("ODEBRANY") and all(v == "przyjety" for v in info["kanaly_przyjete"].values())
          and all(v == "PASS" for v in info["C2_zegar"].values()) and all(zgod.values()))
    info["status"] = "PASS" if ok else "BLOCKED"
    return info, pliki, r


def run(runs: Path, k017: str = K017_DOMYSLNY, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K03.4-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    env = env_versions() | {"pymupdf": fitz.VersionBind}
    import matplotlib
    import scipy
    env.update(scipy=scipy.__version__, matplotlib=matplotlib.__version__)
    res = {"run_id": run_id, "stage": "K03", "increment": "K03.4 T35 (diagnoza T05/T33): moc i energia łuku Li E1/E2",
           "rodzaj": "przetworzenie jawnej publikacji (kanały K01.7), " + ETYKIETA, "started": t0.isoformat(), "code_sha256": code_hash(),
           "env": env, "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k03_4"] + sys.argv[1:]),
           "parametry": {"h_s": H_S, "E1_ref_J": E1_REF_J, "prog_K3": PROG_K3, "okno_diag_s": OKNO_DIAG_S, "n_okien": N_OKIEN}}
    if not _HOOK[0]:
        sys.addaudithook(_hook)
        _HOOK[0] = True
    log: list[str] = []
    _AKT.append(log)
    kontrole, strz, r13, blad = {}, {}, None, None
    try:
        info, pliki, k = zrodlo(k017)
        wej = [ROOT / PDF_REL] + pliki
        res["wejscia_sha256"] = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in wej}
        kat = out / "wejscia"
        kat.mkdir()
        kan = {}
        for p in pliki:
            d = kat / ("K01.7_results.json" if p.name == "results.json" else p.name)
            shutil.copyfile(p, d)
            if p.suffix == ".csv":
                kid, m = p.stem.rsplit("_", 1)
                kan[(kid, m)] = d
        res["wejscia_kopie"] = {wzgl(d, out, ROOT): sha256_file(d) for d in sorted(kat.iterdir())}
        kontrole["K1"] = info
        kontrole["K2"] = cytaty()
        for n in STRZALY:
            strz[n] = strzal(n, kan, k)
        e1 = strz["E1"]
        r13 = rys13(kan, k, e1["okno_s"][1], e1["E_dol_J"], [odcinki(*csv(kan[("LI-E1-u", "A")])), odcinki(*csv(kan[("LI-E1-i", "A")]))])
        E1, Eg, ud = e1["E_dol_J"], e1["E_gor_J"], e1["digitalizacja"]["u_dig_J"]
        e = (E1 - E1_REF_J) / E1_REF_J
        kontrole["K3"] = {"E1_J": E1, "E_ref_J": E1_REF_J, "e_wzgl": e, "prog": PROG_K3, "status": "PASS" if abs(e) <= PROG_K3 else "FAIL",
                          "E_gor_J": Eg, "u_dig_J": ud,
                          "ref_w_przedziale": None if Eg is None else bool(E1 - ud <= E1_REF_J <= Eg + ud),
                          "uwaga": "próg techniczny zamrożony 08:43 przed DEV; wynik DEV −5,8% znany przed spec."}
        for n, st in strz.items():
            poch = {"pdf": PDF_REL, "sha256_pdf": res["wejscia_sha256"][PDF_REL], "rysunek": f"rys. {st['rysunek']}",
                    "przebieg_zrodlowy": info["run_id"],
                    "kanaly": {kk: {m: {"plik": wzgl(kan[(kk, m)], out, ROOT), "sha256": sha256_file(kan[(kk, m)])} for m in ("A", "B")}
                               for kk in (st["kanaly"]["u"], st["kanaly"]["i"])},
                    "metoda": "P = u*·i* ścieżki A (spec. K03.4 def. 1–2, 10), siatka h 10 µs", "strzal": n, "rola": st["rola"],
                    "etykieta": ETYKIETA, "charakter": CHARAKTER, "typ": "dolna granica w przedziale ucięcia napięcia (cięciwa)",
                    "przedzialy_uciete_s": st["uciecie"]["przedzialy_A_w_oknie_s"], "U0_V": st["uciecie"]["U0_V"],
                    "E_dol_J": st["E_dol_J"], "E_gor_J": st["E_gor_J"], "u_dig_J": st["digitalizacja"]["u_dig_J"],
                    "spec": {"file": SPEC_REL, "sha256": res["spec"]["sha256"]}}
            st["replay"] = zapisz_replay(out, n, st, poch)
        rp = [st["replay"] for st in strz.values()]
        kontrole["K8"] = {"rekordy": {n: {"port": st["replay"]["port"], "E_J": st["replay"]["E_J"], "luki_s": st["replay"]["luki_s"],
                                          "kontrola_bilansu": st["replay"]["kontrola_bilansu"]["status"]} for n, st in strz.items()},
                          "status": "PASS" if all(x["luki_s"] == [] and x["kontrola_bilansu"]["status"] == "zgodny" and x["E_J"] > 0
                                                  for x in rp) else "FAIL"}
    except Exception as ex:  # błąd nie wywraca przebiegu — braki wykrywają testy
        blad = {"blad": repr(ex), "kod": getattr(ex, "kod", None), "slad": traceback.format_exc()[-2000:]}
        for kk in ("K1", "K2", "K3", "K8"):
            kontrole.setdefault(kk, {"status": "BLOCKED", "powod": repr(ex)})
    finally:
        _AKT.remove(log)
    sk = {}
    for n, st in strz.items():
        sk[n] = {"digitalizacja": {k_: st["digitalizacja"][k_] for k_ in ("delta_wzgl", "u_dig_J", "udzial_E_dol_poza_D_wsp")},
                 "uciecie": {"E_dol_J": st["E_dol_J"], "E_gor_J": st["E_gor_J"], "dE_J": st["uciecie"]["dE_J"],
                             "powod_braku": st["uciecie"]["E_gor_powod_braku"]},
                 "wejscie_energii": None}
    if "E1" in sk and r13:
        sk["E1"]["wejscie_energii"] = {"ref_J": E1_REF_J, "roznica_ref_J": strz["E1"]["E_dol_J"] - E1_REF_J,
                                       "e_ref": kontrole["K3"]["e_wzgl"], **r13["wejscie_energii"]}
    if "E2" in sk:
        sk["E2"]["wejscie_energii"] = {"status": "bez referencji (publikacja nie podaje energii 4,35 kV)"}
    zapisz_json(out / "skladniki_U95_energii.json", sk)
    for st in strz.values():
        st.pop("_seria", None)
    kontrole["K4"] = {n: {"E_dol_J": st["E_dol_J"], "E_gor_J": st["E_gor_J"], "warunek_pradu": st["uciecie"]["warunek_pradu"]["spelniony"]}
                      for n, st in strz.items()} | {"status": "ZAPIS"}
    kontrole["K5"] = {n: st["digitalizacja"]["delta_wzgl"] for n, st in strz.items()} | {"rys13": r13["digitalizacja"]["delta_wzgl"] if r13 else None,
                                                                                       "status": "ZAPIS"}
    kontrole["K6"] = {"E13_dol_J": r13["E13_dol_J"] if r13 else None, "status": "ZAPIS"}
    kontrole["K7"] = {"E2_J": strz["E2"]["E_dol_J"] if "E2" in strz else None, "referencja": "brak", "status": "ZAPIS"}
    pod_tests = sorted({wzgl(p, out, ROOT) for p in log if Path(p).is_relative_to(ROOT / "tests")})
    res.update({"zrodlo": kontrole.get("K1"), "strzaly": strz, "rys13": r13, "kontrole": kontrole, "blad": blad,
                "audyt_otwarc": {"pliki": sorted({wzgl(p, out, ROOT) for p in log}), "pod_tests": pod_tests}})
    if "wejscia_sha256" in res:
        res["wejscia_sha256_po"] = {p: sha256_file(ROOT / p) for p in res["wejscia_sha256"]}
        ok9 = res["wejscia_sha256"] == res["wejscia_sha256_po"] and not pod_tests
    else:
        ok9 = False
    kontrole["K9"] = {"status": "PASS" if ok9 else "FAIL", "obraz": "K03_4_moc.png"}
    st_ = [kontrole[k]["status"] for k in ("K1", "K2", "K3", "K8", "K9")]
    res["status_kontroli_przebiegu"] = "BLOCKED" if kontrole["K1"]["status"] == "BLOCKED" else "FAIL" if "FAIL" in st_ else \
        "BLOCKED" if "BLOCKED" in st_ else "PASS"
    res["zakres"] = ("Energia łuku Li z rysunków publikacji (kanały K01.7), " + ETYKIETA + ". E1, E2 = dolne granice w przedziale ucięcia "
                     "napięcia; E_gor z U ≤ U₀ (założenie obwodu). Próg K3 techniczny (nie D02). T05/T40 bez nowego PASS.")
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    zapisz_json(out / "results.json", res)
    try:
        _plot(out, res)
    except Exception as ex:  # obraz nie może wywrócić przebiegu — brak obrazu wykrywa test
        (out / "wykres_blad.txt").write_text(repr(ex) + "\n" + traceback.format_exc(), encoding="utf-8")
    return out


KOL = {"9c": "#257de0", "13": "#f47230", "9b": "#00b894"}   # paleta kategoryczna (walidator dataviz: PASS, kontrast WARN → legenda)


def _plot(out: Path, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "0.9",
                         "grid.linewidth": 0.6, "axes.edgecolor": "0.6", "font.size": 9})
    e1, e2, r13 = res["strzaly"]["E1"], res["strzaly"]["E2"], res["rys13"]
    s1 = csv(out / "moc_LI-E1.csv")
    s2 = csv(out / "moc_LI-E2.csv")
    t13, p13 = csv(out / "wejscia" / f"{KANAL_P13}_A.csv")
    m13 = (t13 >= -2e-3) & (t13 <= e1["okno_s"][1])
    ti, yi = csv(out / "wejscia" / "LI-E1-i_A.csv")
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
    (a1, a2, a3), (a4, a5, a6) = ax
    a1.plot(s1[0] * 1e3, s1[1] / 1e3, lw=1.0, color=KOL["9c"], label="P = u·i z rys. 9c (A)")
    a1.plot(t13[m13] * 1e3, p13[m13] / 1e3, lw=1.0, ls="--", color=KOL["13"], label="P z rys. 13 (A)")
    for o in r13["okna"]:
        a, b = np.array(o["okno_s"]) * 1e3
        a1.hlines(o["P_9c_W"] / 1e3, a, b, color=KOL["9c"], lw=2.2, alpha=0.6)
        a1.hlines(o["P_13_W"] / 1e3, a, b, color=KOL["13"], lw=2.2, alpha=0.6)
    a1.set(title="E1 (6 kV): moc łuku z dwóch rysunków; kreski = średnie okien 5 ms", xlabel="czas od początku łuku [ms]",
           ylabel="moc [kW]", xlim=(-1, 70), ylim=(-250, 2100))
    a1.legend(frameon=False, loc="upper right")
    # zoom zapłonu
    z = s1[0] <= 3e-3
    a2.plot(s1[0][z] * 1e3, s1[1][z] / 1e3, lw=1.4, color=KOL["9c"], label="P 9c, dolna (cięciwa w przedziale ucięcia U)")
    mz = (t13 >= 0) & (t13 <= 3e-3)
    a2.plot(t13[mz] * 1e3, p13[mz] / 1e3, lw=1.4, ls="--", color=KOL["13"], label="P rys. 13 (A, cięciwa w swoim przedziale)")
    U0 = e1["uciecie"]["U0_V"]
    for k, (a, b) in enumerate(e1["uciecie"]["przedzialy_A_w_oknie_s"]):
        a2.axvspan(a * 1e3, b * 1e3, color="0.85", zorder=0, label="przedział ucięcia U (9c, A)" if k == 0 else None)
        tt = np.linspace(a, b, 50)
        ii = np.interp(tt, ti, yi)
        a2.plot(tt * 1e3, U0 * np.maximum(ii, 0) / 1e3, color="0.3", lw=1.2, ls=":", label="górna: U₀·i (U₀ = 6 kV)" if k == 0 else None)
    for a, b, _ in r13["przedzialy_uciete_A_s"]:
        a2.axvline(a * 1e3, color=KOL["13"], lw=0.6)
        a2.axvline(b * 1e3, color=KOL["13"], lw=0.6)
    a2.axhline(r13["granica_ramki_W"]["gora"] / 1e3, color=KOL["13"], lw=0.8, ls="-.", label="górna krawędź ramki rys. 13 (2000 kW)")
    a2.set(title="E1: zapłon — szpilka nad ramką (wartość nieznana)", xlabel="czas od początku łuku [ms]", ylabel="moc [kW]",
           xlim=(0, 3))
    a2.legend(frameon=False, loc="upper right", fontsize=8)
    # energia narastająco E1
    def narast(t, p):
        return np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(t))])
    a3.plot(s1[0] * 1e3, narast(*s1) / 1e3, lw=2, color=KOL["9c"], label=f"∫u·i (9c), dolna: {e1['E_dol_J'] / 1e3:.2f} kJ")
    t13w = np.clip(t13[(t13 >= 0) & (t13 <= e1["okno_s"][1])], 0, None)
    a3.plot(t13w * 1e3, narast(t13w, p13[(t13 >= 0) & (t13 <= e1["okno_s"][1])]) / 1e3, lw=1.6, ls="--", color=KOL["13"],
            label=f"∫P (13), dolna: {r13['E13_dol_J'] / 1e3:.2f} kJ")
    ref = res["parametry"]["E1_ref_J"] / 1e3
    a3.axhspan(ref * 0.9, ref * 1.1, color="0.92", zorder=0, label="27,488 kJ ± 10% (próg K3)")
    a3.axhline(ref, color="0.35", ls="-", lw=1)
    if e1["E_gor_J"] is not None:
        T = e1["okno_s"][1] * 1e3
        a3.errorbar([T + 1.5], [e1["E_dol_J"] / 1e3], yerr=[[0], [(e1["E_gor_J"] - e1["E_dol_J"]) / 1e3]], color="0.2", capsize=4,
                    lw=1.2, label=f"ucięcie: do {e1['E_gor_J'] / 1e3:.2f} kJ (U ≤ U₀)")
    a3.set(title=f"E1: energia narastająco — K3 {res['kontrole']['K3']['status']} ({res['kontrole']['K3']['e_wzgl'] * 100:+.2f}%)",
           xlabel="czas od początku łuku [ms]", ylabel="energia [kJ]", xlim=(-1, 72))
    a3.legend(frameon=False, loc="lower right", fontsize=8)
    a4.plot(s2[0] * 1e3, s2[1] / 1e3, lw=1.0, color=KOL["9b"], label="P = u·i z rys. 9b (A)")
    a4.set(title="E2 (4,35 kV): moc łuku", xlabel="czas od początku łuku [ms]", ylabel="moc [kW]", xlim=(-1, 62))
    a4.legend(frameon=False, loc="upper right")
    a5.plot(s2[0] * 1e3, narast(*s2) / 1e3, lw=2, color=KOL["9b"], label=f"∫u·i (9b), dolna: {e2['E_dol_J'] / 1e3:.2f} kJ")
    if e2["E_gor_J"] is not None:
        T = e2["okno_s"][1] * 1e3
        a5.errorbar([T + 1.5], [e2["E_dol_J"] / 1e3], yerr=[[0], [(e2["E_gor_J"] - e2["E_dol_J"]) / 1e3]], color="0.2", capsize=4,
                    lw=1.2, label=f"ucięcie: do {e2['E_gor_J'] / 1e3:.2f} kJ (U ≤ 4,35 kV)")
    a5.set(title="E2: energia narastająco — publikacja nie podaje referencji", xlabel="czas od początku łuku [ms]",
           ylabel="energia [kJ]", xlim=(-1, 64))
    a5.legend(frameon=False, loc="lower right", fontsize=8)
    c = [0.5 * (o["okno_s"][0] + o["okno_s"][1]) * 1e3 for o in r13["okna"]]
    w = [(o["okno_s"][1] - o["okno_s"][0]) * 1e3 * 0.8 for o in r13["okna"]]
    a6.bar(c, [o["d_W"] / 1e3 for o in r13["okna"]], width=w, color=KOL["9c"])
    a6.axhline(0, color="0.4", lw=0.8)
    a6.set(title="E1: różnica średnich okien P(9c) − P(13)", xlabel="okno [ms]", ylabel="różnica mocy [kW]")
    fig.suptitle(f"K03.4 (T35, diagnoza T05/T33): moc i energia łuku Li 2017 z rysunków publikacji — {res['run_id']} "
                 f"(porównanie jawne, bez powiernika)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "K03_4_moc.png", dpi=90)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--k017", default=K017_DOMYSLNY)
    a = ap.parse_args(argv)
    print(run(Path(a.runs), a.k017))


if __name__ == "__main__":
    main()
