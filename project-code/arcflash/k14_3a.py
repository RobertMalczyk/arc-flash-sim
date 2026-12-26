"""K14.3a (C2a) — bieg P1 V3 z polami i stanami restartu co 0,2 ms (501 chwil) i T19 P1 (powtarzalność wobec odebranego P1 K15.3b).

Uruchomienie:  python -X utf8 -m arcflash.k14_3a [--runs runs] [--dev --koniec 0.002]
Kryteria: raporty/K14_3a_specyfikacja.md (A1–A14, T19 §6–§7, X1–X14 §8). Karta: wariant inputs/przypadki/V3-DEMO/klapa_B3_pola.json
(różni się od przypiętej klapa_B3.json wyłącznie kluczem cfd.zapis_pol_co_krokow). Obliczenia przez odebrane funkcje K15.3b:
przygotuj → bieg("P1") → ocena_biegu → scena (tylko CSV); bez k15_3b.run() (P2, P1s, X5). Moduł nie zmienia plików przypiętych.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from . import cfd, repro
from . import k15_3a as A
from . import k15_3b as B
from . import klapa_cfd as KC
from . import sprzezenie as SP
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

WARIANT_02MS_REL = "inputs/przypadki/V3-DEMO/klapa_B3_pola.json"       # co 20 (0,2 ms): przebieg roboczy pomiaru narzutu
WARIANT_REL = "inputs/przypadki/V3-DEMO/klapa_B3_pola1ms.json"         # co 100 (1 ms): reguła §10 po przebiegu roboczym (uzupełnienie 1)
NARZUT_RUN = "K14.3a-DEV-20261217T133623"                              # formalny przebieg roboczy §10 (narzut 11,6% > 10%)
NARZUT_RUN_SHA = "b5fd033d380d6ebfb03ea80e85be7f060b12e13f695087b40b0a17466d6c3b0d"
KARTA_REL = B.KARTA_KLAPY_REL
KARTA_SHA = "b606c00997cdbb7382cdb3951466a2861beccec2dbf8a63f9fd8c893b28ef001"
KLUCZ = ("cfd", "zapis_pol_co_krokow")
SPEC_REL = "raporty/K14_3a_specyfikacja.md"
REF_RUN = "K15.3b-20261215T141402-1e058d57"
REF_RESULTS_SHA = "38642b904bb82d185f159d8efa36e34cc088540c7f55ec888f8fbad4fe822255"
K142B_RUN = "K14.2-20261217T101945-0426911c"
K142B_INDEKS_SHA = "8fc582416344f70a689ce65f05abf3b07e9d0f1deed48dc078809b4221897344"
WEJ_FIZ = ("inputs/przypadki/V3-DEMO/cfd_B3.json", "inputs/przypadki/V3-DEMO/zawias_B3.json", "zrodla/karty_V3/DEMO-V3.json",
           "inputs/przypadki/V3-DEMO/siatki.json", "runs/K07.2-20261213T211533-0b1d495d/zamrozenie_P7.json",
           "runs/ZAMROZENIE-E3-v3-20261214T151159/zamrozenie_E3_v3.json", "tools/wsl/k15_3.sh")
CSV_P1 = (("ksiega.csv", "t_do"), ("historia.csv", "t_s"), ("zdarzenia.csv", "t_s"))
CSV_SCENA = (("przebiegi.csv", "t_s"), ("klapa.csv", "t_s"), ("dT_viol.csv", "t_s"))
POLA = ("p", "T", "U", "phi", "rho")
NARZUT_PROG, CO_ZAPAS = 0.10, 100
N_NARZUT, POWT = (0, 100, 250, 500), 3
D04_PRZED_H, D04_PRZED_GORNE_H, D04_LIMIT_H = 20.879, 21.812, 24.0
OKNO_TOL = 1e-9
KORZEN_NARZUT = "arcflash_k14_3a"
ETYKIETA = ("pokaz techniczny V3 na geometrii demo (D01 v2); jawne, bez powiernika (D03 v4); EXP V3 BLOCKED; T19 = powtarzalność "
            "biegu P1 na tym komputerze, nie dokładność modelu")


class K143aError(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


BLEDY = B.BLEDY + (K143aError,)
_json, _wjson, _status = A._json, A._wjson, A._status


# ======================= A1, A2, A13: wariant karty, odstęp zapisu, decyzja odstępu =======================
def liscie(d, pre: tuple = ()) -> dict:
    """Karta → {ścieżka kluczy: wartość liścia}."""
    if isinstance(d, dict):
        out = {}
        for k, v in d.items():
            out |= liscie(v, pre + (k,))
        return out
    return {pre: d}


def kontrola_wariantu(kw: dict, kref: dict, sha_ref: str) -> dict:
    """[A1] wariant = karta przypięta poza jednym liściem cfd.zapis_pol_co_krokow; SHA karty przypiętej = KARTA_SHA."""
    if sha_ref != KARTA_SHA:
        raise K143aError("E_WARIANT", f"{KARTA_REL}: SHA {sha_ref[:16]}… ≠ {KARTA_SHA[:16]}… (karta przypięta zmieniona)")
    lw, lr = liscie(kw), liscie(kref)
    rozne = sorted("/".join(k) for k in set(lw) | set(lr) if k not in lw or k not in lr or lw[k] != lr[k] or type(lw[k]) is not type(lr[k]))
    if rozne != ["/".join(KLUCZ)]:
        raise K143aError("E_WARIANT", f"wariant karty różni się od {KARTA_REL} liśćmi {rozne} (dozwolony tylko {'/'.join(KLUCZ)})")
    return {"status": "PASS", "rozne": rozne, "co_wariant": lw[KLUCZ], "co_przypiety": lr[KLUCZ], "n_lisci": len(lr)}


def kontrola_odstepu(co: int, kroki: int, i_konca: int) -> dict:
    """[A2] co wielokrotnością odcinka i dzielnikiem okna."""
    if isinstance(co, bool) or not isinstance(co, int) or co <= 0 or co % kroki or i_konca % co:
        raise K143aError("E_PARAMETR", f"zapis_pol_co_krokow = {co!r}: wymagane co % {kroki} == 0 i {i_konca} % co == 0")
    return {"status": "PASS", "co": co, "kroki_odcinka": kroki, "i_konca": i_konca, "n_chwil": i_konca // co}


def decyzja_odstepu(narzut: float) -> int:
    """[A13] narzut > 10% → co = 100 (1 ms), inaczej 20 (0,2 ms); NaN → E_NARZUT."""
    if not isinstance(narzut, (int, float)) or not math.isfinite(narzut):
        raise K143aError("E_NARZUT", f"narzut = {narzut!r} — nie liczba skończona, bieg nie startuje")
    return CO_ZAPAS if narzut > NARZUT_PROG else 20


# ======================= A7, A8: hash_wejsc i konfiguracja =======================
def bez_klucza(kl: dict) -> dict:
    k = copy.deepcopy(kl)
    del k[KLUCZ[0]][KLUCZ[1]]
    return k


def hash_wejsc(kl: dict, pliki_sha: dict, mesh_id: str) -> tuple[str, dict]:
    """[A7] SHA-256 JSON (sort_keys, separators) wejść fizycznych: karta klapy bez cfd.zapis_pol_co_krokow, SHA plików WEJ_FIZ, mesh_id."""
    D = {"karta_klapy": bez_klucza(kl), "pliki": {r: pliki_sha.get(r) for r in WEJ_FIZ}, "mesh_id_B3": mesh_id}
    s = json.dumps(D, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(s.encode("utf-8")).hexdigest(), D


def mpi(case: Path) -> str:
    case = Path(case)
    proc = sorted(p.name for p in case.glob("processor*"))
    if (case / "system" / "decomposeParDict").exists() or proc:
        return f"rozkład: decomposeParDict={(case / 'system' / 'decomposeParDict').exists()}, {proc}"
    return "seryjny: 1 proces"


def meta_ref(root: Path = ROOT) -> dict:
    """Konfiguracja odebranego P1 z jego zapisów: karta klapy (SHA = wejscia_sha256 odebranego), SHA wejść, mesh_id, obraz, mpi, uklad."""
    rr = Path(root) / "runs" / REF_RUN
    r = _json(rr / "results.json")
    b = _json(rr / "cfd" / "P1" / "bieg.json")
    kref = _json(Path(root) / KARTA_REL)
    zg_karta = sha256_file(Path(root) / KARTA_REL) == r["wejscia_sha256"].get(KARTA_REL)
    h, _ = hash_wejsc(kref, r["wejscia_sha256"], r["kontrole"]["K2"]["mesh_id_B3"])
    return {"hash_wejsc": h if zg_karta else None, "obraz": {"openfoam": b["openfoam"], "python": r["env"]["python"], "numpy": r["env"]["numpy"],
                                                             "scipy": r["env"]["scipy"]},
            "mpi": mpi(rr / "cfd" / "P1" / "case"), "uklad": b["uklad"], "karta_zgodna_z_wejsciami": zg_karta}


def porownaj_konfiguracje(mr: dict, mn: dict) -> dict:
    """[A7] hash_wejsc, obraz, mpi (repro.CONFIG_KEYS); [A8] uklad z bieg.json dokładnie."""
    conf = {k: {"odebrany": mr.get(k), "nowy": mn.get(k), "zgodne": mr.get(k) is not None and mr.get(k) == mn.get(k)} for k in repro.CONFIG_KEYS}
    ur, un = mr.get("uklad"), mn.get("uklad")
    ruz = sorted(k for k in set(ur or {}) | set(un or {}) if (ur or {}).get(k, "brak") != (un or {}).get(k, "brak"))
    conf["uklad"] = {"zgodne": ur is not None and un is not None and not ruz, "rozne": ruz}
    ok = all(v["zgodne"] for v in conf.values())
    return {"status": "ZGODNA" if ok else "NIEPOROWNYWALNE", "konfiguracja": conf,
            "powod": "" if ok else "niezgodne: " + ", ".join(k for k, v in conf.items() if not v["zgodne"])}


# ======================= A5, A6, A12: chwile, stany, ślad =======================
def kontrola_chwil(chwile: list, jest_zero: bool, co: int, i_konca: int, dts: float, prec: int) -> dict:
    """[A5] katalogi czasu > 0 = nazwa_czasu(j·co), j = 1…i_konca/co, kolejno, bez braków i nadmiarów; katalog 0 obecny."""
    ocz = [KC.nazwa_czasu(j * co, dts, prec) for j in range(1, i_konca // co + 1)]
    brak = [c for c in ocz if c not in set(chwile)]
    nadm = [c for c in chwile if c not in set(ocz)]
    if brak or nadm or list(chwile) != ocz or not jest_zero:
        raise K143aError("E_CHWILE", f"chwile pól: braki {brak[:5]} ({len(brak)}), nadmiarowe {nadm[:5]} ({len(nadm)}), katalog 0: {jest_zero}")
    return {"status": "PASS", "n_chwil": len(ocz), "pierwsza": ocz[0] if ocz else None, "ostatnia": ocz[-1] if ocz else None}


def sha_katalogu(d: Path) -> dict:
    """Pliki katalogu chwili jak GazCFD.pliki_sha: ścieżka './…' → SHA-256."""
    return {"./" + p.relative_to(d).as_posix(): sha256_file(p) for p in sorted(Path(d).rglob("*")) if p.is_file()}


def slad_chwili(case_ch: Path, stan: Path, sha_stanu: str) -> dict:
    """[A6] skrót stanu = SHA pliku; pliki_sha256 stanu = SHA plików katalogu chwili w kopii runs/."""
    s = sha256_file(stan)
    if s != sha_stanu:
        raise K143aError("E_SLAD", f"{Path(stan).name}: SHA {s[:16]}… ≠ {sha_stanu[:16]}… z bieg.json")
    zap = _json(stan)["pliki_sha256"]
    akt = sha_katalogu(case_ch)
    if akt != zap:
        zle = sorted(f for f in set(akt) | set(zap) if akt.get(f) != zap.get(f))
        raise K143aError("E_SLAD", f"chwila {Path(case_ch).name}: pliki niezgodne ze stanem restartu: {zle}")
    return akt


def kontrola_sladu(out: Path, run_id: str, dts: float, chwile: list, prec: int = 6) -> dict:
    """[A6][A12] stany 0 i każdej chwili; ślad klatek scena/klatki_pol.csv (run_id, chwila, i, t_s, p/T/U z SHA = stan)."""
    bdir = Path(out) / "cfd" / "P1"
    st = _json(bdir / "bieg.json")["stany"]
    ocz = ["0"] + list(chwile)
    if sorted(st, key=lambda c: st[c]["i"]) != ocz:
        raise K143aError("E_SLAD", f"stany {len(st)} ≠ chwile {len(ocz)}: {sorted(set(st) ^ set(ocz))[:5]}")
    wiersze = []
    for c in ocz:
        akt = slad_chwili(bdir / "case" / c, bdir / "stany" / st[c]["plik"], st[c]["sha256"])
        if KC.nazwa_czasu(int(st[c]["i"]), dts, prec) != c:
            raise K143aError("E_SLAD", f"stan {c}: i = {st[c]['i']} nie odpowiada nazwie chwili")
        w = [run_id, c, str(int(st[c]["i"])), repr(int(st[c]["i"]) * dts)]
        for f in ("p", "T", "U"):
            if f"./{f}" not in akt:
                raise K143aError("E_SLAD", f"chwila {c}: brak pliku {f}")
            w += [f"cfd/P1/case/{c}/{f}", akt[f"./{f}"]]
        wiersze.append(",".join(w))
    S = Path(out) / "scena"
    S.mkdir(parents=True, exist_ok=True)
    (S / "klatki_pol.csv").write_text("run_id,chwila,i,t_s,plik_p,sha256_p,plik_T,sha256_T,plik_U,sha256_U\n" + "\n".join(wiersze) + "\n",
                                      encoding="utf-8", newline="\n")
    return {"status": "PASS", "n_stanow": len(st), "n_klatek": len(wiersze), "plik": "scena/klatki_pol.csv",
            "sha256": sha256_file(S / "klatki_pol.csv")}


# ======================= A9, A10: T19 =======================
def przytnij(path: Path, kol: str | None, t_k: float, n: int | None = None) -> list[str]:
    """Nagłówek + wiersze z t ≤ t_k + OKNO_TOL (kol) albo pierwsze n wierszy (jsonl, kol None)."""
    L = Path(path).read_text(encoding="utf-8").splitlines()
    if kol is None:
        return L[:n]
    if not L or not L[0].strip():
        return []                    # zapisz_csv bez wierszy: plik bez nagłówka = tabela pusta
    j = L[0].split(",").index(kol)
    W = [x for x in L[1:] if x.strip() and float(x.split(",")[j]) <= t_k + OKNO_TOL]
    return [L[0]] + W if W else []   # 0 wierszy w oknie = treść pusta (spec. §7.1)


def sha_txt(L: list[str]) -> str:
    return hashlib.sha256((("\n".join(L) + "\n") if L else "").encode("utf-8")).hexdigest()


def _tabela(L: list[str]) -> tuple[list[str], list[list[str]]]:
    return (L[0].split(","), [x.split(",") for x in L[1:]]) if L else ([], [])


def metryki(p1: Path, scena: Path, t_k: float, p0: float) -> dict:
    """§7.2: piki i impulsy (p − p₀) 10 kolumn przebiegów; θ_max, A_max, W końcowe; chwile zdarzeń; pik |ṁ|, ΣΔM, ΣQ, liczba kroków."""
    m = {}
    h, R = _tabela(przytnij(Path(scena) / "przebiegi.csv", "t_s", t_k))
    X = np.array([[float(v) for v in r] for r in R], dtype=float).reshape(len(R), len(h))
    for j, c in enumerate(h[1:], 1):
        d = X[:, j] - p0
        m[f"przebiegi:{c}:pik"] = float(np.max(d)) if d.size else float("nan")
        m[f"przebiegi:{c}:impuls"] = float(np.trapezoid(d, X[:, 0])) if d.size > 1 else float("nan")
    h, R = _tabela(przytnij(Path(p1) / "historia.csv", "t_s", t_k))
    c = {k: h.index(k) for k in ("theta_rad", "A_m2", "W_J")}
    m["historia:theta_max"] = max(float(r[c["theta_rad"]]) for r in R)
    m["historia:A_max"] = max(float(r[c["A_m2"]]) for r in R)
    m["historia:W_konc"] = float(R[-1][c["W_J"]])
    h, R = _tabela(przytnij(Path(p1) / "zdarzenia.csv", "t_s", t_k))
    for r in R:
        m[f"zdarzenia:{r[h.index('zdarzenie')]}_t"] = float(r[h.index("t_s")])
    h, R = _tabela(przytnij(Path(p1) / "ksiega.csv", "t_do", t_k))
    c = {k: h.index(k) for k in ("mdot_s", "mdot_e", "dM_kg", "Q_J")}
    m["ksiega:pik_mdot"] = max([abs(0.5 * (float(r[c["mdot_s"]]) + float(r[c["mdot_e"]]))) for r in R] + [0.0])
    m["ksiega:suma_dM"] = float(sum(float(r[c["dM_kg"]]) for r in R))
    m["ksiega:suma_Q"] = float(sum(float(r[c["Q_J"]]) for r in R))
    m["ksiega:n_krokow"] = float(len(R))
    return m


def internal(path: Path) -> np.ndarray:
    """internalField pliku pola OpenFOAM (ascii): uniform → 1 wartość; nonuniform List<scalar|vector> → tablica (n) albo (n, 3)."""
    s = Path(path).read_text(encoding="utf-8")
    m = re.search(r"internalField\s+(nonuniform\s+List<(\w+)>\s*(\d+)\s*\(|uniform\s+([^;]+);)", s)
    if not m:
        raise K143aError("E_T19_POLE", f"{path}: brak internalField")
    if m.group(4) is not None:
        return np.array(m.group(4).replace("(", " ").replace(")", " ").split(), dtype=float)
    n, k = int(m.group(3)), s.index("\n)", m.end())
    v = np.array(s[m.end():k].replace("(", " ").replace(")", " ").split(), dtype=float)
    if m.group(2) == "vector":
        v = v.reshape(-1, 3)
    if v.shape[0] != n:
        raise K143aError("E_T19_POLE", f"{path}: {v.shape[0]} wartości ≠ {n}")
    return v


def porownaj_pola(case_n: Path, case_r: Path, chwile: list) -> dict:
    """[A10] §7.3: e = max|a − b| / max|b| (U: normy), pliki o równym SHA e = 0."""
    out, zle, nan = {}, [], []
    for c in chwile:
        for f in POLA:
            a, b = Path(case_n) / c / f, Path(case_r) / c / f
            if not a.exists() and not b.exists():
                continue
            if not a.exists() or not b.exists():
                out[f"{c}/{f}"] = {"e": float("inf"), "powod": "brak pliku"}
                zle.append(f"{c}/{f}")
                continue
            if sha256_file(a) == sha256_file(b):
                out[f"{c}/{f}"] = {"e": 0.0, "sha_zgodny": True}
                continue
            va, vb = internal(a), internal(b)
            if va.shape != vb.shape:
                e = float("inf")
            else:
                d = np.linalg.norm(va - vb, axis=1) if va.ndim == 2 else np.abs(va - vb)
                sk = np.max(np.linalg.norm(vb, axis=1) if vb.ndim == 2 else np.abs(vb)) if vb.size else float("nan")
                e = float(np.max(d) / sk) if d.size and sk > 0 else float("nan")
            out[f"{c}/{f}"] = {"e": e, "sha_zgodny": False}
            if not math.isfinite(e) and e != float("inf"):
                nan.append(f"{c}/{f}")
            elif e > repro.REL_LIMIT:
                zle.append(f"{c}/{f}")
    return {"pola": out, "przekroczone": zle, "nan": nan, "max_e": max([v["e"] for v in out.values()] + [0.0]),
            "status": "PASS" if not zle and not nan else "FAIL"}


def tabela_sha(out_n: Path, ref: Path, t_k: float, chwile_wsp: list) -> dict:
    """[A9] §7.1: SHA treści przyciętej do okna (CSV, jsonl) i plików katalogów chwil wspólnych."""
    pn, pr = Path(out_n) / "cfd" / "P1", Path(ref) / "cfd" / "P1"
    T = {}
    for f, kol in CSV_P1:
        T[f"cfd/P1/{f}"] = (sha_txt(przytnij(pn / f, kol, t_k)), sha_txt(przytnij(pr / f, kol, t_k)))
    n = len(przytnij(pn / "ksiega.csv", "t_do", t_k)) - 1
    T["cfd/P1/wejscia.jsonl"] = (sha_txt(przytnij(pn / "wejscia.jsonl", None, t_k, n)), sha_txt(przytnij(pr / "wejscia.jsonl", None, t_k, n)))
    for f, kol in CSV_SCENA:
        T[f"scena/{f}"] = (sha_txt(przytnij(Path(out_n) / "scena" / f, kol, t_k)), sha_txt(przytnij(Path(ref) / "scena" / f, kol, t_k)))
    for c in chwile_wsp:
        a, b = sha_katalogu(pn / "case" / c), sha_katalogu(pr / "case" / c)
        for f in sorted(set(a) | set(b)):
            T[f"cfd/P1/case/{c}/{f[2:]}"] = (a.get(f), b.get(f))
    tab = {k: {"nowy": a, "odebrany": b, "zgodny": a is not None and a == b} for k, (a, b) in T.items()}
    return {"pliki": tab, "n": len(tab), "n_zgodnych": sum(v["zgodny"] for v in tab.values()),
            "niezgodne": sorted(k for k, v in tab.items() if not v["zgodny"])}


def t19(mr: dict, mn: dict, met_r: dict, met_n: dict, pola: dict) -> dict:
    """T19: konfiguracja (A7, A8) → NIEPOROWNYWALNE; metryki repro.compare ≤ 1% i pola ≤ 1%; NaN jawnie → FAIL E_NAN."""
    k = porownaj_konfiguracje(mr, mn)
    if k["status"] != "ZGODNA":
        return {"status": "NIEPOROWNYWALNE", "kody": ["NIEPOROWNYWALNE"], "konfiguracja": k, "metryki": {}, "pola": pola}
    nan = sorted(x for x in set(met_r) | set(met_n) if not math.isfinite(met_r.get(x, float("nan"))) or not math.isfinite(met_n.get(x, float("nan"))))
    c = repro.compare({x: mr[x] for x in repro.CONFIG_KEYS}, met_r, {x: mn[x] for x in repro.CONFIG_KEYS}, met_n)
    kody = (["E_NAN"] if nan or pola["nan"] else []) + (["E_T19_METRYKA"] if c["status"] != "PASS" else []) + (["E_T19_POLE"] if pola["przekroczone"] else [])
    mx = max([v.get("roznica_wzgl", 0.0) for v in c["metryki"].values()] + [0.0])
    return {"status": "PASS" if not kody else "FAIL", "kody": kody, "konfiguracja": k, "metryki": c["metryki"], "metryki_status": c["status"],
            "max_roznica_wzgl": mx, "nan_metryki": nan, "pola": pola, "limit": repro.REL_LIMIT}


def kontrola_odebranego(root: Path, sha_oczek: str, pliki: list) -> dict:
    """[A11] SHA results.json odebranego = oczekiwany; SHA porównywanych plików odebranych (do porównania przed i po T19)."""
    rr = Path(root) / "runs" / REF_RUN
    s = sha256_file(rr / "results.json")
    if s != sha_oczek:
        raise K143aError("E_ODEBRANY", f"results.json {REF_RUN}: SHA {s[:16]}… ≠ {sha_oczek[:16]}…")
    return {"results_sha256": s, "pliki": {p: sha256_file(rr / p) for p in pliki}}


# ======================= A13: pomiar narzutu (§10) =======================
def pomiar_narzutu(out: Path, run_id: str, dts: float, prec: int, root: Path = ROOT) -> dict:
    rr = Path(root) / "runs" / REF_RUN / "cfd" / "P1"
    b = _json(rr / "bieg.json")
    zeg = float(b["zegar_biegu_s"])
    pw = SP.Powloka()
    base = f"{pw.home}/{KORZEN_NARZUT}/narzut_{run_id}"
    t = {}
    try:
        gaz = KC.GazCFD(pw, {}, f"{base}/case", {}, dts, prec, 20)
        for N in N_NARZUT:
            nazwy = [KC.nazwa_czasu(20 * j, dts, prec) for j in range(1, N + 1)]
            kod, w = pw.run(f"rm -rf '{base}' && mkdir -p '{base}/case/postProcessing/a' '{base}/case/0' && cd '{base}/case'"
                            + "".join(f" && mkdir {' '.join(nazwy[i:i + 100])}" for i in range(0, N, 100)))
            if kod != 0:
                raise K143aError("E_NARZUT", f"katalogi syntetyczne N = {N}: {w[-3:]}")
            S = KC.Stan(20 * N, nazwy[-1] if N else "0", {}, {}, None)
            cmd = gaz._cofnij_cmd(S)
            t[N] = []
            for _ in range(POWT):
                t0 = time.perf_counter()
                kod, w = pw.run(cmd)
                t[N].append(time.perf_counter() - t0)
                if kod != 0:
                    raise K143aError("E_NARZUT", f"_cofnij_cmd N = {N}: {w[-3:]}")
            kod, w = pw.run(f"cd '{base}/case' && ls -d [0-9]* | wc -l")
            if kod != 0 or int(w[-1]) != N + 1:
                raise K143aError("E_NARZUT", f"_cofnij_cmd usunął katalogi (N = {N}: zostało {w[-1:]})")
        xs = np.array([N for N in N_NARZUT for _ in range(POWT)], float)
        ys = np.array([v for N in N_NARZUT for v in t[N]], float)
        c1, c0 = (float(x) for x in np.polyfit(xs, ys, 1))
        kod, w = pw.run(f"cp -r '{cfd.wslpath(rr / 'case' / '0.05')}' '{base}/case/0.05'")
        if kod != 0:
            raise K143aError("E_NARZUT", f"kopia chwili 0.05: {w[-3:]}")
        t_sha = []
        for _ in range(POWT):
            t0 = time.perf_counter()
            gaz.pliki_sha("0.05")
            t_sha.append(time.perf_counter() - t0)
        S5, meta = KC.wczytaj_stan(rr / "stany" / "stan_0.05.json")
        t_st = []
        for _ in range(POWT):
            t0 = time.perf_counter()
            KC.zapisz_stan(S5, meta["pliki_sha256"], Path(out) / "narzut_stan_proba.json", {"run_id": run_id, "bieg": "pomiar_narzutu"})
            t_st.append(time.perf_counter() - t0)
        (Path(out) / "narzut_stan_proba.json").unlink()
    finally:
        pw.run(f"rm -rf '{base}'")
        pw.close()
    Bs = float(np.mean(t_sha) + np.mean(t_st))
    w_j = np.zeros(500)
    for r in KC.wczytaj_csv(rr / "iteracje.csv"):
        if r.get("status") == "iteracja":
            w_j[int(r["i_od"]) // 20] += 1
    j = np.arange(1, 501)
    dN = j - (1 + (j - 1) // 50)
    extra = float(np.sum(w_j * c1 * dN) + 500 * Bs)
    narzut = extra / zeg
    return {"c1_s_na_katalog": c1, "c0_s": c0, "czasy_cofnij_s": {str(k): v for k, v in t.items()}, "B_s_na_odcinek": Bs, "t_pliki_sha_s": t_sha,
            "t_zapis_stanu_s": t_st, "wywolania_ref": int(w_j.sum()), "extra_s": extra, "zegar_ref_P1_s": zeg, "narzut": narzut,
            "narzut_ostatniego_odcinka": float((w_j[-1] * c1 * dN[-1] + Bs) / (zeg / 500)), "prog": NARZUT_PROG}


def wywolania_porownanie(out: Path, root: Path = ROOT) -> dict:
    """Informacyjnie: czasy wywołań nowego biegu a te same wywołania (nr, poziom, k) odebranego P1."""
    rn = [r for r in KC.wczytaj_csv(Path(out) / "cfd" / "P1" / "iteracje.csv") if r.get("status") == "iteracja"]
    rr = {(r["nr"], r["poziom"], r["k"]): r for r in KC.wczytaj_csv(Path(root) / "runs" / REF_RUN / "cfd" / "P1" / "iteracje.csv")
          if r.get("status") == "iteracja"}
    par = [(r["czas_s"], rr[(r["nr"], r["poziom"], r["k"])]["czas_s"]) for r in rn if (r["nr"], r["poziom"], r["k"]) in rr]
    sn, sr = sum(a for a, _ in par), sum(b for _, b in par)
    return {"n_wywolan_nowy": len(rn), "n_par": len(par), "suma_nowy_s": sn, "suma_ref_s": sr, "stosunek": sn / sr if sr else None}


# ======================= przypadki błędne X (§8) =======================
def _zmien(v):
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return v + 1
    if isinstance(v, float):
        return v * 1.01 + 1e-9
    if isinstance(v, str):
        return v + "_X"
    return "X"


def _ustaw(d: dict, sciezka: tuple, v) -> None:
    for k in sciezka[:-1]:
        d = d[k]
    d[sciezka[-1]] = v


def przypadki_bledne(out: Path, kw: dict, kref: dict, mr: dict, mn: dict, chwile: list, co: int, kroki: int, i_konca: int, dts: float,
                     prec: int, t_k: float, p0: float, sp_n: dict, root: Path = ROOT) -> dict:
    X = Path(out) / "X"
    X.mkdir(parents=True, exist_ok=True)
    rr = Path(root) / "runs" / REF_RUN
    bdir = Path(out) / "cfd" / "P1"
    st = _json(bdir / "bieg.json")["stany"]

    def x1():
        k = copy.deepcopy(kw)
        k["cfd"]["n_outer"] = 4
        kontrola_wariantu(k, kref, KARTA_SHA)

    def x3():
        k = copy.deepcopy(kw)
        k["wejscia"]["karta_zawiasu"]["sha256"] = "0" * 64
        B.kontrola_kart(k, _json(Path(root) / kw["wejscia"]["karta_zawiasu"]["plik"]), root)

    def x6():
        c = chwile[len(chwile) // 2]
        dst = X / "X6" / "case" / c
        shutil.copytree(bdir / "case" / c, dst)
        f = dst / "p"
        b = bytearray(f.read_bytes())
        j = b.index(b"internalField") + 60
        b[j] = ord("7") if b[j] != ord("7") else ord("8")
        f.write_bytes(bytes(b))
        slad_chwili(dst, bdir / "stany" / st[c]["plik"], st[c]["sha256"])

    def x7():
        n, ok, zle = 0, 0, []
        for s in liscie(kw):
            if s == KLUCZ:
                continue
            k = copy.deepcopy(kw)
            _ustaw(k, s, _zmien(liscie(kw)[s]))
            h, _ = hash_wejsc(k, sp_n, mn["mesh_id"])
            n += 1
            w = porownaj_konfiguracje(mr, mn | {"hash_wejsc": h})
            ok += w["status"] == "NIEPOROWNYWALNE"
            if w["status"] != "NIEPOROWNYWALNE":
                zle.append("/".join(s))
        _wjson(X / "X7.json", {"n": n, "n_nieporownywalne": ok, "zle": zle})
        if ok == n and n > 0:
            raise K143aError("NIEPOROWNYWALNE", f"{ok}/{n} liści karty klapy (poza {'/'.join(KLUCZ)}) → NIEPOROWNYWALNE")
        raise K143aError("E_X7", f"tylko {ok}/{n}: {zle[:5]}")

    def x8():
        s = dict(sp_n)
        r0 = WEJ_FIZ[0]
        s[r0] = "f" * 64
        h, _ = hash_wejsc(kw, s, mn["mesh_id"])
        w = porownaj_konfiguracje(mr, mn | {"hash_wejsc": h})
        if w["status"] == "NIEPOROWNYWALNE":
            raise K143aError("NIEPOROWNYWALNE", w["powod"])

    def x9():
        w = porownaj_konfiguracje(mr, mn | {"uklad": mn["uklad"] | {"Cd": 0.81}})
        if w["status"] == "NIEPOROWNYWALNE":
            raise K143aError("NIEPOROWNYWALNE", w["powod"])

    def x10():
        c = "0.01"
        dst = X / "X10" / "case" / c
        dst.mkdir(parents=True, exist_ok=True)
        s = (rr / "cfd" / "P1" / "case" / c / "p").read_text(encoding="utf-8")
        m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*\d+\s*\(\s*", s)
        e = s.index("\n", m.end())
        v = float(s[m.end():e])
        (dst / "p").write_text(s[:m.end()] + repr(2.0 * v) + s[e:], encoding="utf-8", newline="\n")
        r = porownaj_pola(X / "X10" / "case", rr / "cfd" / "P1" / "case", [c])
        if r["status"] == "FAIL":
            raise K143aError("E_T19_POLE", f"{r['przekroczone']} max e {r['max_e']:.3g}")

    def x11():
        S = X / "X11" / "scena"
        S.mkdir(parents=True, exist_ok=True)
        L = (Path(out) / "scena" / "przebiegi.csv").read_text(encoding="utf-8").splitlines()
        j = len(L) // 2
        L[j] = L[j].split(",")[0] + "," + ",".join(["nan"] + L[j].split(",")[2:])
        (S / "przebiegi.csv").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
        for f, _ in CSV_SCENA[1:]:
            shutil.copy2(Path(out) / "scena" / f, S / f)
        met_x = metryki(bdir, S, t_k, p0)
        met_r = metryki(rr / "cfd" / "P1", rr / "scena", t_k, p0)
        w = t19(mr, mn, met_r, met_x, {"nan": [], "przekroczone": []})
        if "E_NAN" in w["kody"]:
            raise K143aError("E_NAN", f"metryki NaN: {w['nan_metryki']}")

    def x12():
        kontrola_odebranego(root, REF_RESULTS_SHA[:-1] + ("0" if REF_RESULTS_SHA[-1] != "0" else "1"), [])

    def x13():
        c = decyzja_odstepu(NARZUT_PROG + 1e-4)
        if c == CO_ZAPAS:
            raise K143aError("CO_100", f"narzut {NARZUT_PROG + 1e-4} → co = {c}")

    zad = {"X1": x1, "X2": lambda: kontrola_odstepu(30, kroki, i_konca), "X3": x3,
           "X4": lambda: kontrola_chwil(chwile[:len(chwile) // 2] + chwile[len(chwile) // 2 + 1:], True, co, i_konca, dts, prec),
           "X5": lambda: kontrola_chwil(sorted(chwile + [KC.nazwa_czasu(co + kroki // 2, dts, prec)], key=float), True, co, i_konca, dts, prec),
           "X6": x6, "X7": x7, "X8": x8, "X9": x9, "X10": x10, "X11": x11, "X12": x12, "X13": x13,
           "X14": lambda: decyzja_odstepu(float("nan"))}
    ocz = {"X1": "E_WARIANT", "X2": "E_PARAMETR", "X3": "E_WEJSCIE", "X4": "E_CHWILE", "X5": "E_CHWILE", "X6": "E_SLAD", "X7": "NIEPOROWNYWALNE",
           "X8": "NIEPOROWNYWALNE", "X9": "NIEPOROWNYWALNE", "X10": "E_T19_POLE", "X11": "E_NAN", "X12": "E_ODEBRANY", "X13": "CO_100",
           "X14": "E_NARZUT"}
    res = {}
    for x, f in zad.items():
        n0 = len(cfd.WYWOLANIA_SOLVERA)
        try:
            f()
            r = {"odmowa": False, "kod": None}
        except Exception as e:  # noqa: BLE001 — kod ocenia test
            r = {"odmowa": True, "kod": getattr(e, "kod", None) or f"WYJATEK_{type(e).__name__}", "komunikat": str(e)[:300]}
        r["starty_solvera"] = len(cfd.WYWOLANIA_SOLVERA) - n0
        r["oczekiwany"] = ocz[x]
        r["status"] = _status(r["odmowa"] and r["kod"] == ocz[x] and r["starty_solvera"] == 0)
        res[x] = r
    n_ok = sum(r["status"] == "PASS" for r in res.values())
    o = {"przypadki": res, "n_ok": n_ok, "n": len(res), "status": _status(n_ok == len(res))}
    _wjson(X / "X.json", o)
    return o


# ======================= przebieg =======================
def narzut_roboczy(root: Path = ROOT) -> dict:
    """[A13] Narzut z formalnego przebiegu roboczego §10 (uzupełnienie 1): results.json o przypiętym SHA, wynik pomiaru tamtego biegu."""
    f = Path(root) / "runs" / NARZUT_RUN / "results.json"
    s = sha256_file(f) if f.exists() else None
    if s != NARZUT_RUN_SHA:
        raise K143aError("E_NARZUT", f"przebieg roboczy {NARZUT_RUN}: SHA results.json {s} ≠ {NARZUT_RUN_SHA[:16]}…")
    return _json(f)["kontrole"]["A13"]["narzut"] | {"zrodlo_run_id": NARZUT_RUN, "zrodlo_results_sha256": s}


def run(runs: Path, koniec: float | None = None, dev: bool = False, root: Path = ROOT, run_id: str | None = None,
        wariant: str = WARIANT_REL, pomiar: bool = False) -> Path:
    """wariant: karta klapy (A1); pomiar: True = pomiar narzutu w tym przebiegu (przebieg roboczy §10), False = narzut z NARZUT_RUN."""
    WARIANT_REL = wariant  # noqa: N806 — wariant tego przebiegu
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or (f"K14.3a-{t0:%Y%m%dT%H%M%S}-{kod[:8]}" if not dev else f"K14.3a-DEV-{t0:%Y%m%dT%H%M%S}")
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    import scipy
    rr = Path(root) / "runs" / REF_RUN
    wej = [WARIANT_REL, KARTA_REL, SPEC_REL, A.SKRYPT_REL] + list(WEJ_FIZ) + [f"runs/{REF_RUN}/results.json",
                                                                                  f"runs/{K142B_RUN}/indeks.json"]
    wej = list(dict.fromkeys(wej))
    sha_przed = {r: sha256_file(Path(root) / r) for r in wej}
    res = {"run_id": run_id, "stage": "K14", "increment": "K14.3a (C2a) bieg P1 V3 z gęstym zapisem pól i T19 P1", "rodzaj": "TECH" if not dev else "DEV",
           "wariant": WARIANT_REL,
           "etykieta": ETYKIETA, "started": t0.isoformat(), "code_sha256": kod, "env": env_versions() | {"scipy": scipy.__version__},
           "spec": {"file": SPEC_REL, "sha256": sha_przed[SPEC_REL]}, "wejscia_sha256": sha_przed, "dev": dev,
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k14_3a"] + sys.argv[1:]), "odebrany": REF_RUN,
           "droga_indeksu": {"wybor": "b", "seria_z": K142B_RUN, "indeks_sha256": sha_przed[f"runs/{K142B_RUN}/indeks.json"],
                             "indeks_sha_oczekiwany": K142B_INDEKS_SHA, "pola_z": "scena/klatki_pol.csv tego przebiegu",
                             "warunek": "T19 PASS (spec. §9)"},
           "kontrole": {}}
    K = res["kontrole"]
    try:
        kw, kb, zaw = B.wczytaj_karty(root, WARIANT_REL)
        kref = _json(Path(root) / KARTA_REL)
        K["A1"] = kontrola_wariantu(kw, kref, sha_przed[KARTA_REL])
        dts, prec = float(kw["cfd"]["dt_s"]), int(kw["cfd"]["time_precision"])
        co, kroki = kw["cfd"]["zapis_pol_co_krokow"], int(kw["biegi"]["P1"]["kroki_odcinka"])
        kon = float(koniec) if koniec is not None else float(kw["biegi"]["P1"]["koniec_s"])
        i_konca = B._i(kon, dts)
        res["okno_s"] = [0.0, kon]
        K["A2"] = kontrola_odstepu(co, kroki, i_konca)
        k1 = B.kontrola_wejsc(kw, kb, root)          # [A3] wejścia K15.3a, karty B3 i zawiasu (E_WEJSCIE); SHA przed/po niżej
        kz = B.kontrola_kart(kw, zaw, root)
        kk = A.kontrola_karty(kb, root)
        K["A3"] = {"status": _status(k1["status"] == "PASS"), "K15_3a": k1, "karty": "PASS", "kp": kk["kp"]}
        if K["A3"]["status"] != "PASS":
            raise K143aError("E_WEJSCIE", f"wejścia K15.3a: {k1}")
        fz = res["czasy_faz_s"] = {}
        tf = time.perf_counter()
        nz = pomiar_narzutu(out, run_id, dts, prec, root) | {"zrodlo_run_id": run_id} if pomiar else narzut_roboczy(root)
        fz["pomiar_narzutu"] = time.perf_counter() - tf
        dec = decyzja_odstepu(nz["narzut"])
        K["A13"] = {"status": _status(dec == co), "narzut": nz, "co_z_reguly": dec, "co_karty": co}
        if dec != co and not pomiar:
            raise K143aError("E_NARZUT", f"reguła §10: narzut {nz['narzut']:.4f} → co = {dec}, karta ma {co}; bieg nie startuje")
        baza = out / "cfd" / "baza" / "case"
        tf = time.perf_counter()
        pb = B.przygotuj(baza, kb, kw, kk, root)
        fz["przygotuj"] = time.perf_counter() - tf
        tf = time.perf_counter()
        res["przypadek"] = {"mesh_id_B3": pb["mesh_id_B3"], "para": pb["ctx"]["para"], "sondy": pb["sondy"]}
        bg = B.bieg("P1", out / "cfd" / "P1", run_id, baza, kb, kw, kz, kk["kp"], kroki, kon)
        res["bieg"] = {k: bg.get(k) for k in ("status", "kod", "komunikat", "biegi_solvera", "czas_wywolan_s", "zegar_biegu_s", "start", "openfoam")}
        if bg["status"] != "OBLICZONE":
            raise K143aError("E_BIEG", f"bieg P1: {bg.get('kod')} {bg.get('komunikat')}")
        bdir = out / "cfd" / "P1"
        o = B.ocena_biegu(bdir, baza, kz, kl=kw, t_koniec=kon)
        zw = o.get("zwolnienie", {})                 # [A4] ocena biegu jak K4/K5/K8 K15.3b; okno robocze bez progu zwolnienia
        zw_ok = zw.get("status") == "PASS" or (dev and not zw.get("zwolnienie_s") and zw.get("pierwsza_chwila_progu_s") is None
                                               and not zw.get("kontakt_krok"))
        skl = {"reszty": o.get("reszty", {}).get("status") == "PASS", "ksiega": o.get("ksiega", {}).get("status") == "PASS", "zwolnienie": zw_ok,
               "praca": o.get("praca", {}).get("status") == "PASS", "energia": o.get("energia_zrodla", {}).get("e", 1.0) <= B.TOL_MOCY,
               "log": o.get("log", {}).get("n_bledow_FATAL", 1) == 0, "status_biegu": o.get("status_biegu") == "OBLICZONE"}
        K["A4"] = {"status": _status(all(skl.values())), "skladniki": skl, "ocena_status_funkcji": o.get("status"),
                   "ocena": {k: v for k, v in o.items() if not k.startswith("_") and k not in ("wynik",)}}
        if K["A4"]["status"] != "PASS":
            raise K143aError("E_BIEG", f"ocena biegu P1: {skl}")
        sc = B.scena(out, o, bdir, pb["sondy"], kz)
        res["scena_csv"] = {k: v for k, v in sc.items() if k not in ("status", "chwile_pol")} | {"status_K13_pominiety": sc["status"]}
        case = bdir / "case"
        chwile = cfd.czasy_zapisu(case)
        K["A5"] = kontrola_chwil(chwile, (case / "0").is_dir(), co, i_konca, dts, prec)
        K["A6"] = K["A12"] = kontrola_sladu(out, run_id, dts, chwile, prec)
        chw_r = ["0"] + cfd.czasy_zapisu(rr / "cfd" / "P1" / "case")
        wsp = [c for c in ["0"] + chwile if c in chw_r]
        t_k = min(kon, float(_json(rr / "cfd" / "P1" / "bieg.json")["koniec_s"]))
        p0 = float(kb["fluid"]["initial_p_abs_Pa"])
        ref_pliki = ([f"cfd/P1/{f}" for f, _ in CSV_P1] + ["cfd/P1/wejscia.jsonl"] + [f"scena/{f}" for f, _ in CSV_SCENA]
                     + [f"cfd/P1/case/{c}/{f[2:]}" for c in wsp for f in sha_katalogu(rr / "cfd" / "P1" / "case" / c)])
        od_przed = kontrola_odebranego(root, REF_RESULTS_SHA, ref_pliki)
        mr = meta_ref(root)
        sp_n = {r: sha_przed[r] for r in WEJ_FIZ}
        h, D = hash_wejsc(kw, sp_n, pb["mesh_id_B3"])
        mn = {"hash_wejsc": h, "obraz": {"openfoam": bg["openfoam"], "python": res["env"]["python"], "numpy": res["env"]["numpy"],
                                         "scipy": res["env"]["scipy"]}, "mpi": mpi(case), "uklad": bg.get("uklad") or _json(bdir / "bieg.json")["uklad"],
              "mesh_id": pb["mesh_id_B3"]}
        tab = tabela_sha(out, rr, t_k, wsp)
        met_r, met_n = metryki(rr / "cfd" / "P1", rr / "scena", t_k, p0), metryki(bdir, out / "scena", t_k, p0)
        pola = porownaj_pola(case, rr / "cfd" / "P1" / "case", [c for c in wsp if c != "0"])
        T = t19(mr, mn, met_r, met_n, pola)
        od_po = kontrola_odebranego(root, REF_RESULTS_SHA, ref_pliki)
        K["A11"] = {"status": _status(od_przed == od_po), "results_sha256": od_po["results_sha256"], "n_plikow": len(ref_pliki)}
        K["A7"] = {"status": _status(T["konfiguracja"]["status"] == "ZGODNA"), "hash_wejsc_nowy": h, "hash_wejsc_odebrany": mr["hash_wejsc"],
                   "D": D, "konfiguracja": T["konfiguracja"]}
        K["A8"] = {"status": _status(T["konfiguracja"]["konfiguracja"]["uklad"]["zgodne"]), "rozne": T["konfiguracja"]["konfiguracja"]["uklad"]["rozne"]}
        K["A9"] = tab | {"status": "ZAPIS"}
        K["A10"] = {"status": _status(T["status"] == "PASS"), "kody": T["kody"], "max_roznica_wzgl": T.get("max_roznica_wzgl"),
                    "max_e_pola": pola["max_e"]}
        res["T19"] = {"status": T["status"], "kody": T["kody"], "okno_wspolne_s": [0.0, t_k], "chwile_wspolne": wsp, "n_plikow_sha": tab["n"],
                      "n_zgodnych_sha": tab["n_zgodnych"], "niezgodne_sha": tab["niezgodne"], "metryki": T["metryki"], "pola": T["pola"],
                      "max_roznica_wzgl": T.get("max_roznica_wzgl"), "max_e_pola": pola["max_e"], "limit": repro.REL_LIMIT,
                      "iteracje_bez_czasu": _iteracje_bez_czasu(bdir, rr / "cfd" / "P1", t_k)}
        res["informacyjnie"] = {"kryterium_C": o.get("kryterium_C"), "dT_viol": o.get("dT_viol"), "zwolnienie": zw,
                                "wywolania": wywolania_porownanie(out, root), "etykieta_T": sc["etykieta_T"], "T_stref": sc["T_stref"]}
        fz["bieg_i_kontrole_T19"] = time.perf_counter() - tf
        tf = time.perf_counter()
        res["X"] = przypadki_bledne(out, kw, kref, mr, mn, chwile, co, kroki, i_konca, dts, prec, t_k, p0, sp_n, root)
        fz["przypadki_X"] = time.perf_counter() - tf
        ten = float(bg.get("zegar_biegu_s") or 0.0) / 3600.0   # [A14] bilans D04 v3
        res["d04"] = {"przed_h": D04_PRZED_H, "przed_gorne_h": D04_PRZED_GORNE_H, "ten_bieg_h": ten, "po_h": D04_PRZED_H + ten,
                      "po_gorne_h": D04_PRZED_GORNE_H + ten, "limit_h": D04_LIMIT_H, "przekroczenie_24h": D04_PRZED_GORNE_H + ten > D04_LIMIT_H,
                      "uwaga": "suma przyrostu (przebiegi robocze, świeże testy, bieg pełny) w raporcie; D04 v3: bieg P1 sceny bez zatrzymania limitem"}
        K["A14"] = {"status": "ZAPIS", **res["d04"]}
        try:
            _plot(out, res, chwile, chw_r, kw, kb)
            res["obraz"] = {"plik": "K14_3a.png", "sha256": sha256_file(out / "K14_3a.png")}
        except Exception as e:  # noqa: BLE001 — obraz nie jest kryterium
            res["obraz"] = {"blad": repr(e)}
    except BLEDY as e:
        res["odmowa"] = {"kod": e.kod, "komunikat": str(e)}
    sha_po = {r: sha256_file(Path(root) / r) for r in wej}
    res["wejscia_po"] = {"zgodne": sha_po == sha_przed, "zmienione": sorted(r for r in wej if sha_po[r] != sha_przed[r])}
    if "A3" in K and not res["wejscia_po"]["zgodne"]:
        K["A3"]["status"] = "FAIL"
    wym = ["A1", "A2", "A3", "A4", "A5", "A6", "A11", "A12", "A13"]
    res["K14_3a"] = _status("odmowa" not in res and all(K.get(a, {}).get("status") == "PASS" for a in wym)
                            and res.get("T19", {}).get("status") == "PASS" and res.get("X", {}).get("status") == "PASS")
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()
                           and not p.relative_to(out).as_posix().startswith(("cfd/P1/case/", "X/", "cfd/baza/case/constant/polyMesh"))}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    _wjson(out / "results.json", res)
    return out


def _iteracje_bez_czasu(pn: Path, pr: Path, t_k: float) -> dict:
    """Informacyjnie (§7.1): iteracje.csv bez kolumny czas_s, wiersze z t_do ≤ t_k."""
    def wiersze(p):
        L = przytnij(p / "iteracje.csv", "t_do", t_k)
        j = L[0].split(",").index("czas_s")
        return [",".join(x for i, x in enumerate(r.split(",")) if i != j) for r in L]
    a, b = wiersze(pn), wiersze(pr)
    return {"zgodne": a == b, "n_nowy": len(a) - 1, "n_odebrany": len(b) - 1}


def _plot(out: Path, res: dict, chwile: list, chw_r: list, kw: dict, kb: dict) -> None:
    """K14_3a.png: Δp̄ przedziałów i otoczenia z chwilami pól (nowy bieg i odebrany), T_max pól w chwilach, θ(t), tabela T19."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p0 = float(kb["fluid"]["initial_p_abs_Pa"])
    L = (Path(out) / "scena" / "przebiegi.csv").read_text(encoding="utf-8").splitlines()
    h = L[0].split(",")
    X = np.array([[float(v) for v in x.split(",")] for x in L[1:]])
    case = Path(out) / "cfd" / "P1" / "case"
    tn = np.array([float(c) for c in chwile])
    Tmax = np.array([float(np.max(internal(case / c / "T"))) for c in chwile])
    fig, ax = plt.subplots(2, 2, figsize=(16, 9.5))
    a = ax[0, 0]
    for z, lab in (("p_przedzial_luku_Pa", "przedział łuku"), ("p_przedzial_wylacznika_Pa", "przedział wyłącznika"), ("p_otoczenie_Pa", "otoczenie"),
                   ("p_panel_Pa", "panel (p̄ płatu)")):
        a.plot(X[:, 0] * 1e3, (X[:, h.index(z)] - p0) / 1e3, lw=0.9, label=f"p̄ − p₀ {lab}")
    yl = a.get_ylim()
    a.vlines(tn * 1e3, yl[0], yl[0] + 0.04 * (yl[1] - yl[0]), color="k", lw=0.3, label=f"chwile pól tego biegu: {len(chwile) + 1} (co {(tn[0] if len(tn) else 0) * 1e3:g} ms)".replace(".", ","))
    a.plot([float(c) * 1e3 for c in chw_r], [yl[0] + 0.07 * (yl[1] - yl[0])] * len(chw_r), "rv", ms=6, label=f"chwile pól odebranego P1: {len(chw_r)}")
    a.set_ylim(yl)
    a.axvspan(0, 80, color="orange", alpha=0.07, label="łuk (scenariusz zadany, kₚ·5 MW)")
    a.set_xlabel("t [ms]"), a.set_ylabel("Δp [kPa]"), a.legend(fontsize=7, loc="upper right"), a.set_title("Ciśnienia V3 (P1) i chwile zapisu pól")
    a = ax[0, 1]
    a.plot(tn * 1e3, Tmax, ".", ms=2.5, label="max T pola w chwili zapisu (T, internalField)")
    a.set_yscale("log")
    a.set_xlabel("t [ms]"), a.set_ylabel("T [K]"), a.legend(fontsize=7)
    a.set_title("T_max w domenie z 500 chwil pól\n" + res["informacyjnie"]["etykieta_T"][:95], fontsize=9)
    a = ax[1, 0]
    H = KC.wczytaj_csv(Path(out) / "cfd" / "P1" / "historia.csv")
    a.plot([r["t_s"] * 1e3 for r in H], [math.degrees(r["theta_rad"]) for r in H], lw=0.9, label="θ klapy (M11, historia M12)")
    a.set_xlabel("t [ms]"), a.set_ylabel("θ [°]"), a.legend(fontsize=7), a.set_title("Kąt klapy")
    a = ax[1, 1]
    a.axis("off")
    T = res["T19"]
    txt = [f"T19 P1 V3: {T['status']}  (limit {T['limit']:.0%}; kody {T['kody'] or '—'})",
           f"hash_wejsc: {res['kontrole']['A7']['hash_wejsc_nowy'][:16]}… = odebrany: {res['kontrole']['A7']['status']}",
           f"okno wspólne 0–{T['okno_wspolne_s'][1]:g} s, chwile wspólne: {len(T['chwile_wspolne'])}",
           f"pliki SHA zgodne: {T['n_zgodnych_sha']}/{T['n_plikow_sha']}",
           f"max różnica metryk: {T['max_roznica_wzgl']:.3g}; max e pól: {T['max_e_pola']:.3g}",
           f"chwile pól: {len(chwile) + 1} (A5 {res['kontrole']['A5']['status']}), ślad: {res['kontrole']['A12']['n_klatek']} klatek",
           f"narzut zapisu (§10): {res['kontrole']['A13']['narzut']['narzut']:.2%} średnio → co = {res['kontrole']['A13']['co_z_reguly']}",
           f"X: {res['X']['n_ok']}/{res['X']['n']}", "", ETYKIETA[:70], ETYKIETA[70:140]]
    a.text(0.01, 0.98, "\n".join(txt), va="top", fontsize=9.5, family="monospace")
    fig.suptitle(f"K14.3a {res['run_id']} — V3 P1 z polami co {tn[0] * 1e3:g} ms (pokaz techniczny, EXP BLOCKED)".replace(".", ",", 1)
                 if len(tn) else f"K14.3a {res['run_id']}")
    fig.tight_layout()
    fig.savefig(Path(out) / "K14_3a.png", dpi=105)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--koniec", type=float, default=None)
    ap.add_argument("--wariant", default=WARIANT_REL)
    ap.add_argument("--pomiar", action="store_true", help="pomiar narzutu w tym przebiegu (przebieg roboczy §10)")
    a = ap.parse_args(argv)
    print(run(Path(a.runs), koniec=a.koniec, dev=a.dev, wariant=a.wariant, pomiar=a.pomiar))
    return 0


if __name__ == "__main__":
    sys.exit(main())
