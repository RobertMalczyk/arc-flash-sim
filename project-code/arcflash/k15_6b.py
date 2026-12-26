"""Przebiegi K15.6bs (bieg CFD) i K15.6b (ocena) — przypadek C5 „bliżej NIST” z klapą i polami co 1 ms: T08, T16.

Uruchomienie:  python -X utf8 -m arcflash.k15_6b bieg [--siatka RUN_ID] [--koniec 0.01] [--run-id ID]
               python -X utf8 -m arcflash.k15_6b ocena --bieg RUN_ID [--run-id ID]
Kryteria: raporty/K15_6b_specyfikacja.md z uzupełnieniem 1 (U1–U8). Obliczenia przez odebrane funkcje K15.3b, K15.3c i K14.3a z kartami C5. Liczba ścian zszycia
i koniec łuku, które w K15.3a/b są stałymi V3, są tu liczone z siatki i z karty.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

from . import cfd, encje, oss
from . import k14_3a as P
from . import k15_3a as A
from . import k15_3b as B
from . import k15_3c as S3
from . import k15_6a2 as G
from . import klapa_cfd as KC
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

SPEC_REL = "raporty/K15_6b_specyfikacja.md"
UZUP_REL = "raporty/K15_6b_specyfikacja_uzupelnienie_1.md"
ETYKIETA = G.ETYKIETA
SONDY = ("S1_wyl", "S2_luk", "S3_panel", "S4_otoczenie")
LIMIT_SONDY = 0.01            # L9: ≤ 1% rozpiętości p pola
TOL_POLOZENIA = 1e-9
V3_OCENA = "runs/K14.3a-20261217T134353-8084ebee/scena"      # do porównania w L11 i na obrazie
_status, _json, _wjson = A._status, A._json, A._wjson


class K156bError(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


BLEDY = P.BLEDY + (K156bError, S3.K153cError)


# ======================= wejścia (L1) =======================
def wczytaj(root: Path, siatka_run: str) -> dict:
    """Karty C5 z siatką przebiegu K15.6a (wpis `siatka_B2` w pamięci, jak czytają go funkcje K15.3a)."""
    kl, kb, zaw = B.wczytaj_karty(root, G.KLAPA_REL)
    r = _json(Path(root) / "runs" / siatka_run / "results.json")
    kb["wejscia"]["siatka_B2"] = {"run_id": siatka_run, "case": f"runs/{siatka_run}/{r['CFD']['case']}", "mesh_id": r["CFD"]["mesh_id"],
                                  "siatka_id": r["siatki"]["CFD"]["id"]}
    return {"kl": kl, "kb": kb, "zaw": zaw, "K15_6a": r}


def kontrola_wejsc(w: dict, root: Path, dev: bool) -> dict:
    """L1: SHA kart i zamrożeń, zakres energii (odmowy funkcji K15.3a/b), K15.6a odebrany z T02 i T37 PASS, mesh_id siatki z plików."""
    kz = B.kontrola_kart(w["kl"], w["zaw"], root)
    kk = A.kontrola_karty(w["kb"], root)
    sb = w["kb"]["wejscia"]["siatka_B2"]
    mid = encje.mesh_id_polymesh(Path(root) / sb["case"], w["kb"]["case_id"], sb["siatka_id"])
    if mid != sb["mesh_id"]:
        raise K156bError("E_WEJSCIE", f"mesh_id siatki {mid} ≠ {sb['mesh_id']} z wyniku K15.6a")
    r, idx = w["K15_6a"], A._index(sb["run_id"], root)
    if not (r["T02"] == r["T37"] == "PASS") or not (dev or idx in ("ODEBRANY", "ODEBRANY_TECH")):
        raise K156bError("E_WEJSCIE", f"K15.6a {sb['run_id']}: T02 {r['T02']}, T37 {r['T37']}, INDEX {idx}")
    zle = [n for n in (G.KARTA_REL, G.SIATKI_REL, G.CFD_REL, G.KLAPA_REL) if r["wejscia_sha256"].get(n) != sha256_file(Path(root) / n)]
    if zle:                                        # U6: siatka z innych kart niż obecne
        raise K156bError("E_WEJSCIE", f"K15.6a {sb['run_id']} powstało z innych kart: {zle}")
    return {"kz": kz, "kk": kk, "L1": {"status": "PASS", "siatka": sb, "INDEX": idx, "kp": kk["kp"], "gestosci": kk["gestosci_karta"],
                                       "K15_6a_results_sha256": sha256_file(Path(root) / "runs" / sb["run_id"] / "results.json")}}


def kontrola_strefy(baza: Path, kb: dict, demo: dict) -> dict:
    """U7 (L2): energia na objętość strefy zmierzonej w siatce w zakresie B′, objętość strefy wobec sześcianu, komórki w przedziale łuku."""
    st, sz = cfd.czytaj_strefy(baza), kb["strefa_zrodla"]
    V = float(P.internal(Path(baza) / "0" / "V")[st[sz["nazwa"]]].sum())
    g, zk = A.gestosci(kb, demo, V), kb["zakres_sprawdzony_Bprim"]
    e_V, reg = abs(V / float(sz["bok_m"]) ** 3 - 1.0), bool(np.all(np.isin(st[sz["nazwa"]], st[sz["region"]])))
    zakr = all(float(zk[c][0]) <= g[c] <= float(zk[c][1]) for c in ("E_na_V_przedzialu_kJ_m3", "E_na_V_strefy_MJ_m3"))
    return {"status": _status(zakr and reg and e_V <= float(sz["tol_V_wzgl"])), "V_strefy_m3": V, "e_V_wzgl": e_V, "komorki_w_przedziale": reg,
            "E_na_V_strefy_MJ_m3": g["E_na_V_strefy_MJ_m3"], "E_na_V_przedzialu_kJ_m3": g["E_na_V_przedzialu_kJ_m3"], "w_zakresie": zakr}


# ======================= bieg =======================
def run_bieg(runs: Path, siatka_run: str, koniec: float | None = None, run_id: str | None = None, root: Path = ROOT) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod, dev = code_hash(), koniec is not None
    run_id = run_id or (f"K15.6bs-DEV-{t0:%Y%m%dT%H%M%S}" if dev else f"K15.6bs-{t0:%Y%m%dT%H%M%S}-{kod[:8]}")
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    w = wczytaj(root, siatka_run)
    we = kontrola_wejsc(w, root, dev)
    kl, kb = w["kl"], w["kb"]
    kon = float(koniec) if dev else float(kl["biegi"]["P1"]["koniec_s"])
    wej = [G.KLAPA_REL, G.CFD_REL, G.KARTA_REL, G.SIATKI_REL, kl["wejscia"]["karta_zawiasu"]["plik"], SPEC_REL, G.UZUP_REL, A.SKRYPT_REL,
           *(kb["wejscia"][n]["plik"] for n in ("zamrozenie_P7", "zamrozenie_E3_v3"))]
    res = {"run_id": run_id, "stage": "K15", "increment": "K15.6bs (C5) bieg CFD z klapą i polami co 1 ms", "rodzaj": "DEV" if dev else "TECH",
           "etykieta": ETYKIETA, "started": t0.isoformat(), "code_sha256": kod, "env": env_versions(), "okno_s": [0.0, kon], "siatka_run": siatka_run,
           "wejscia_sha256": {r: sha256_file(Path(root) / r) for r in wej}, "L1": we["L1"],
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k15_6b"] + sys.argv[1:])}
    baza = out / "cfd" / "baza" / "case"
    pb = B.przygotuj(baza, kb, kl, we["kk"], root)
    res["przypadek"] = {k: pb[k] for k in ("mesh_id_B3", "sondy", "zrodlo", "faceZone", "system")}
    ctx = _json(baza.parent / "przygotowanie.json")
    res["L2"] = S3.opis_poziomu(Path(root) / kb["wejscia"]["siatka_B2"]["case"], baza, kb, ctx, we["kk"]["demo"])
    res["L2"]["strefa"] = kontrola_strefy(baza, kb, we["kk"]["demo"])
    res["L2"]["status"] = _status(res["L2"]["status"] == res["L2"]["strefa"]["status"] == "PASS")
    res["L3"] = B.kontrola_przypadku(baza, kb, kl)
    if res["L2"]["status"] != "PASS" or res["L3"]["status"] != "PASS":
        _wjson(out / "results.json", res | {"status": "ODMOWA"})
        raise K156bError("E_PRZYPADEK", f"L2 {res['L2']['status']}, L3 {res['L3']['bledy']}; solver nie startuje")
    b = B.bieg("P1", out / "cfd" / "P1", run_id, baza, kb, kl, we["kz"], we["kk"]["kp"], int(kl["biegi"]["P1"]["kroki_odcinka"]), kon)
    res["bieg"] = {k: b.get(k) for k in ("status", "kod", "komunikat", "wynik", "biegi_solvera", "czas_wywolan_s", "zegar_biegu_s", "start", "openfoam")}
    res["status"] = b["status"] if b["status"] != "OBLICZONE" or b["wynik"]["status"] == "ukonczony" else "PRZERWANY"       # U2
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()
                           and not p.relative_to(out).as_posix().startswith("cfd/P1/case/0")}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    _wjson(out / "results.json", res)
    return out


def prognoza(bieg_dir: Path) -> dict:
    """K15.6a §5: zegar próby + reszta okna 0,1 s w tempie 1500 kroków solvera na 5 ms (V3) razy czas kroku fazy otwartej próby."""
    bieg_dir = Path(bieg_dir)
    r = _json(bieg_dir / "results.json")
    I = [x for x in KC.wczytaj_csv(bieg_dir / "cfd/P1/iteracje.csv") if x["status"] == "iteracja"]
    H = KC.wczytaj_csv(bieg_dir / "cfd/P1/historia.csv")
    otw = [h["t_s"] for h in H if h["zwolniony"]]
    t_zw = min(otw) if otw else None
    f = [x for x in I if t_zw is not None and x["t_od"] >= t_zw - 1e-12] or I
    krok = sum(x["czas_s"] for x in f) / sum(x["i_do"] - x["i_od"] for x in f)
    zeg, kon = r["bieg"]["zegar_biegu_s"], r["okno_s"][1]
    kroki = sum(x["i_do"] - x["i_od"] for x in f) / (kon - (t_zw or 0.0)) * 0.005        # kroki solvera na 5 ms zmierzone w tej fazie
    return {"t_zwolnienia_s": t_zw, "s_na_krok_solvera": krok, "wywolania_fazy": len(f), "kroki_na_5ms": kroki, "zegar_proby_h": zeg / 3600,
            "prognoza_biegu_h": (zeg + (0.1 - kon) / 0.005 * max(1500.0, kroki) * krok) / 3600, "limit_h": 5.5}


# ======================= ocena =======================
def energia_zrodla(Q_ksiegi: float, kp: float, sc: dict, okno: float) -> dict:
    ocz = kp * float(sc["P_W"]) * max(0.0, min(float(sc["t_do_s"]), okno) - float(sc["t_od_s"]))
    e = abs(Q_ksiegi - ocz) / ocz if ocz > 0 else math.inf
    return {"status": _status(e <= A.TOL_MOCY), "Q_ksiegi_J": Q_ksiegi, "Q_oczekiwane_J": ocz, "e": e}


def t16(baza: Path, case: Path, kb: dict, demo: dict, chwile: list, p0: float, zamiana: bool = False) -> dict:
    """L9: komórka każdej sondy z geometrii siatki, położenie z nagłówka probes, wartość = p komórki w każdej chwili pól."""
    pm = encje.czytaj_polymesh(baza)
    C = np.asarray(encje._pole_wektor(Path(baza) / "0" / "C", pm["n_cells"]))
    sd = S3.czytaj_sondy_starty(Path(case) / "postProcessing.tar.gz")
    v = sd["v"][:, [1, 0, 2, 3]] if zamiana else sd["v"]
    pkt, tol = demo["pola"]["sondy"]["wartosc"], float(kb["sondy"]["tol_slad_m"])
    S, kom = {}, {}
    for j, sid in enumerate(SONDY):
        x, poz = np.asarray(pkt[sid]["punkt_m"], float), sd["polozenia"][j]
        if kb["sondy"][sid]["metoda"] == "punkt_w_komorce":
            c, d, ocz = S3.komorka_zawierajaca(pm, C, x), 0.0, x
        else:
            b = pm["boundary"][kb["sondy"][sid]["patch"]]
            idx = np.arange(b["startFace"], b["startFace"] + b["nFaces"])
            _, cf = encje.geometria_scian(pm["points"], [pm["faces"][i] for i in idx])
            i = int(np.argmin(np.linalg.norm(cf - x, axis=1)))
            c, d = int(pm["owner"][idx[i]]), float(np.linalg.norm(cf[i] - x))
            ocz = C[c]
        kom[sid] = c
        S[sid] = {"komorka": int(c), "punkt_karty_m": x.tolist(), "srodek_komorki_m": C[c].tolist(), "slad_do_sciany_m": d,
                  "e_polozenia_m": float(np.max(np.abs(poz - ocz))), "max_e_wartosci": 0.0, "max_roznica_Pa": 0.0}
    for ch in chwile:
        if float(ch) == 0.0:
            p, s = np.full(pm["n_cells"], P.internal(Path(case) / "0" / "p").item()), np.full(4, p0)      # stan początkowy jednorodny
        else:
            p = oss.read_foam_scalar_field(Path(case) / ch / "p")
            s = v[int(np.argmin(np.abs(sd["t"] - float(ch))))]
        roz = float(p.max() - p.min())
        for j, sid in enumerate(SONDY):
            e = abs(float(s[j]) - float(p[kom[sid]]))
            S[sid]["max_roznica_Pa"] = max(S[sid]["max_roznica_Pa"], e)
            S[sid]["max_e_wartosci"] = max(S[sid]["max_e_wartosci"], e / roz if roz > 0 else (0.0 if e == 0 else math.inf))
    skon = bool(np.all(np.isfinite(sd["v"])))
    zle = [sid for sid, r in S.items() if not (r["slad_do_sciany_m"] <= tol and r["e_polozenia_m"] <= TOL_POLOZENIA and r["max_e_wartosci"] <= LIMIT_SONDY)]
    if zle or not skon or not sd["naglowki_rowne"]:
        raise K156bError("E_SONDY", f"sondy {zle}: {[S[z] for z in zle]}; skończone {skon}, nagłówki równe {sd['naglowki_rowne']}")
    return {"status": "PASS", "sondy": S, "n_rekordow": int(sd["t"].size), "n_chwil_pol": len(chwile), "limit": LIMIT_SONDY}


def porownanie(csv_c5: Path, zw: list, root: Path, p0: float) -> dict:
    """L11: szczyty CFD C5 i V3, stosunek, chwila; kryteria B1 i B2 z wyniku CFD (fakt, bez progu odbioru)."""
    def szczyty(plik):
        L = Path(plik).read_text(encoding="utf-8").splitlines()
        h = L[0].split(",")
        X = np.array([[float(x) for x in w.split(",")] for w in L[1:]])
        d = {k: X[:, h.index(f"p_{n}_Pa")] - p0 for k, n in (("luk", "przedzial_luku"), ("wyl", "przedzial_wylacznika"), ("panel", "panel"))}
        return {k: {"szczyt_Pa": float(v.max()), "t_ms": float(X[int(v.argmax()), 0] * 1e3)} for k, v in d.items()}
    c, v = szczyty(csv_c5), szczyty(Path(root) / V3_OCENA / "przebiegi.csv")
    st = {n: s["wyl"]["szczyt_Pa"] / s["luk"]["szczyt_Pa"] for n, s in (("C5", c), ("V3", v))}
    return {"C5": c, "V3": v, "stosunek": st, "zwolnienie_ms": [1e3 * t for t in zw], "prognoza_0D": {"szczyt_luk_Pa": 21541, "t_ms": 19.14, "stosunek": 0.099, "zwolnienie_ms": 7.03},
            "B1_blizej_28kPa": abs(c["luk"]["szczyt_Pa"] - 28e3) < abs(v["luk"]["szczyt_Pa"] - 28e3), "B2_blizej_0_165": abs(st["C5"] - 0.165) < abs(st["V3"] - 0.165)}


def przypadki_bledne(out: Path, w: dict, we: dict, bdir: Path, baza: Path, d: dict, chwile: list, p0: float, root: Path) -> dict:
    X = out / "X"
    X.mkdir()
    kb, kl = w["kb"], w["kl"]

    def x1():
        k = copy.deepcopy(w)
        k["kl"]["wejscia"]["karta_zawiasu"]["sha256"] = "0" * 64
        kontrola_wejsc(k, root, True)

    def x2():
        k = copy.deepcopy(w)
        k["kb"]["wejscia"]["siatka_B2"]["mesh_id"] = "V3-DEMO:CFD_h008:cc6868945f8eee54"
        kontrola_wejsc(k, root, True)

    def x3():
        k = copy.deepcopy(w)
        k["kb"]["scenariusz_mocy"]["P_W"] = 46.5e6 / 2.05
        kontrola_wejsc(k, root, True)

    def x4():
        c = chwile[len(chwile) // 2]
        shutil.copytree(bdir / "case" / c, X / "X4" / c)
        f = X / "X4" / c / "p"
        t = bytearray(f.read_bytes())
        j = t.index(b"internalField") + 60
        while not chr(t[j]).isdigit():
            j += 1
        t[j] = ord("7") if t[j] != ord("7") else ord("8")
        f.write_bytes(bytes(t))
        st = d["bieg"]["stany"][c]
        P.slad_chwili(X / "X4" / c, bdir / "stany" / st["plik"], st["sha256"])

    def x5():
        K = d["ksiega"]
        r = KC.sprawdz_ksiege(K[:3] + [K[2]] + K[3:], d["historia"])
        if r["status"] == "FAIL":
            raise KC.KlapaCfdError(r["kod"], r["powod"])

    zad = {"X1": (x1, "E_WEJSCIE"), "X2": (x2, "E_WEJSCIE"), "X3": (x3, "E_ZAKRES"), "X4": (x4, "E_SLAD"), "X5": (x5, "E_KSIEGA_DUPLIKAT"),
           "X6": (lambda: t16(baza, bdir / "case", kb, we["kk"]["demo"], chwile[-3:], p0, zamiana=True), "E_SONDY")}
    res = {}
    for x, (f, ocz) in zad.items():
        n0 = len(cfd.WYWOLANIA_SOLVERA)
        try:
            f()
            kod, msg = None, "przyjęty"
        except BLEDY as e:
            kod, msg = e.kod, str(e)[:300]
        n = len(cfd.WYWOLANIA_SOLVERA) - n0
        res[x] = {"kod": kod, "oczekiwany": ocz, "komunikat": msg, "starty_solvera": n, "zgodny": kod == ocz and n == 0}
    return {"status": _status(all(r["zgodny"] for r in res.values())), "przypadki": res, "n_zgodnych": sum(r["zgodny"] for r in res.values()), "n": len(res)}


def proba(f) -> dict:
    """U4: odmowa kontroli → FAIL z kodem w wyniku, a nie wyjątek przed zapisem."""
    try:
        return f()
    except BLEDY as e:
        return {"status": "FAIL", "kod": e.kod, "komunikat": str(e)[:500]}


def zwolnienie_L4(z: dict) -> str:
    """U1: jedno zwolnienie w pierwszej chwili progu, θ ≤ θ_max, A = A_geo(θ). Liczba kontaktów nie jest kryterium (L11)."""
    zw, p = z["zwolnienie_s"], z["pierwsza_chwila_progu_s"]
    return _status(len(zw) == 1 and p is not None and abs(zw[0] - p) <= 1e-12 and z["max_theta_rad"] <= z["theta_max_rad"] and z["max_e_A_geo"] <= 1e-12)


def skonczone_bilanse(bl: dict) -> bool:
    """U8: każda reszta masy i energii skończona (max() listy może pominąć NaN)."""
    v = [g[k] for g in bl["grupy"].values() for k in ("max_rm", "max_re")] + [bl["przedzialy"]["max_rm_wylacznika"], bl["przedzialy"]["max_rm_luku"]]
    return bool(np.all(np.isfinite(np.asarray(v, float))))


def run_ocena(runs: Path, bieg_run: str | Path, run_id: str | None = None, root: Path = ROOT) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"K15.6b-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    zr = Path(root) / "runs" / bieg_run
    rb = _json(zr / "results.json")
    dev, kon = rb["rodzaj"] == "DEV", float(rb["okno_s"][1])
    if rb["status"] == "PRZERWANY":
        _wjson(out / "results.json", {"run_id": run_id, "stage": "K15", "bieg_run": str(bieg_run), "bieg": rb["bieg"], "T08": "BLOCKED", "T16": "BLOCKED",
                                      "kontrole": {"L4": {"status": "FAIL", **rb["bieg"]["wynik"]}}, "powod": "bieg przerwany brakiem zbieżności (L4)"})
        return out
    if rb["status"] != "OBLICZONE":
        raise K156bError("E_BIEG", f"{bieg_run}: {rb['bieg']}")
    zle = sorted(r for r, s in rb["pliki_sha256"].items() if not (zr / r).is_file() or sha256_file(zr / r) != s)
    if zle:
        raise K156bError("E_WEJSCIE", f"pliki biegu zmienione od zapisu: {zle[:5]} ({len(zle)})")
    w = wczytaj(root, rb["siatka_run"])
    we = kontrola_wejsc(w, root, dev)
    kl, kb, kz = w["kl"], w["kb"], we["kz"]
    bdir, baza = zr / "cfd/P1", zr / "cfd/baza/case"
    p0, dts = float(kb["fluid"]["initial_p_abs_Pa"]), float(kl["cfd"]["dt_s"])
    zgodne = all(sha256_file(Path(root) / r) == s for r, s in rb["wejscia_sha256"].items() if r != SPEC_REL)
    res = {"run_id": run_id, "stage": "K15", "increment": "K15.6b (C5) ocena biegu CFD z klapą (T08, T16)", "rodzaj": "DEV" if dev else "TECH", "etykieta": ETYKIETA,
           "started": t0.isoformat(), "code_sha256": kod, "env": env_versions(), "bieg_run": str(bieg_run), "bieg_results_sha256": sha256_file(zr / "results.json"),
           "bieg_code_sha256": rb["code_sha256"], "spec": {"file": SPEC_REL, "sha256": sha256_file(Path(root) / SPEC_REL), "uzupelnienie_1_sha256": sha256_file(Path(root) / UZUP_REL), "uzupelnienie_2_sha256": sha256_file(Path(root) / G.UZUP_REL)}, "okno_s": rb["okno_s"],
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k15_6b"] + sys.argv[1:])}
    K = res["kontrole"] = {"L1": we["L1"] | {"status": _status(zgodne), "karty_jak_w_biegu": zgodne}, "L2": rb["L2"], "L3": B.kontrola_przypadku(baza, kb, kl)}
    K["L2"]["strefa"] = kontrola_strefy(baza, kb, we["kk"]["demo"])
    K["L2"]["status"] = _status(K["L2"]["status"] == K["L2"]["strefa"]["status"] == "PASS")
    try:
        o = B.ocena_biegu(bdir, baza, kz, kl, kon)
    except BLEDY as e:                             # U4: serie albo księga nieczytelne, bilansu nie da się policzyć
        K["L7"] = {"status": "FAIL", "kod": e.kod, "komunikat": str(e)[:500]}
        _wjson(out / "results.json", res | {"T08": "FAIL", "T16": "FAIL"})
        return out
    d = o["_d"]
    ez = energia_zrodla(sum(r["Q_J"] for r in d["ksiega"]), we["kk"]["kp"], kb["scenariusz_mocy"], kon)
    st_it = [x["status"] for x in KC.wczytaj_csv(bdir / "iteracje.csv")]
    awarie, powroty = st_it.count("awaria_solvera"), st_it.count("brak_zbieznosci_powrot")
    skl = {n: o[n]["status"] == "PASS" for n in ("reszty", "ksiega", "praca")} | {
        "zwolnienie": zwolnienie_L4(o["zwolnienie"]) == "PASS", "energia_zrodla": ez["status"] == "PASS", "log": o["log"]["n_bledow_FATAL"] <= awarie}      # U1, U5
    K["L4"] = {"status": _status(all(skl.values())), "skladniki": skl, "energia_zrodla": ez, **{n: o[n] for n in ("reszty", "zwolnienie", "praca", "log", "wynik")}}
    bl = o["bilans"]
    for g in bl["grupy"].values():
        g.pop("re_fazy")                       # granica faz 0,08 s jest stałą V3
    sk = skonczone_bilanse(bl)
    K["L5"] = {"status": _status(bl["T08"]["status"] == "PASS" and sk), "skonczone": sk,**{n: bl[n] for n in ("T08", "grupy", "przedzialy", "E_skala_J", "M_przetransportowana_kg", "e_H_portu")}}
    K["L6"], K["L7"] = bl["T43"], o["serie"]
    sc = B.scena(out, o, bdir, rb["przypadek"]["sondy"], kz)
    K["L7"] = {**K["L7"], "scena_skonczone": bool(sc["skonczone"]), "status": _status(K["L7"]["status"] == "PASS" and bool(sc["skonczone"]))}
    chwile = cfd.czasy_zapisu(bdir / "case")
    co, prec = int(kl["cfd"]["zapis_pol_co_krokow"]), int(kl["cfd"]["time_precision"])
    K["L8"] = proba(lambda: P.kontrola_chwil(chwile, (bdir / "case/0").is_dir(), co, B._i(kon, dts), dts, prec)
                    | {"slad": slad(out, zr, str(bieg_run), dts, chwile, prec)})
    K["L9"] = proba(lambda: t16(baza, bdir / "case", kb, we["kk"]["demo"], ["0", *chwile], p0))
    se = S3.serie_biegu(bdir / "case", 0.0, dts, kon, prec)
    K["L10"] = S3.kryterium_C_biegu(bdir, baza, se, kon, 0.0)
    K["L11"] = {"status": "ZAPIS", **porownanie(out / "scena/przebiegi.csv", o["zwolnienie"]["zwolnienie_s"], root, p0), "T_stref": sc["T_stref"], "etykieta_T": sc["etykieta_T"],
                "max_Courant": o["log"]["max_Courant"], "solver_h": rb["bieg"]["zegar_biegu_s"] / 3600, "wywolania": rb["bieg"]["biegi_solvera"], "kontakty_klapy": len(o["zwolnienie"]["kontakt_krok"]),
                "awarie_cofniete": awarie, "powroty_polowienia": powroty, "wpisy_FATAL": o["log"]["n_bledow_FATAL"]}
    res["X"] = przypadki_bledne(out, w, we, bdir, baza, d, chwile, p0, root)
    dobre = lambda *n: all(K[x]["status"] == "PASS" for x in n) and res["X"]["status"] == "PASS"
    res["T08"], res["T16"] = _status(dobre(*(f"L{i}" for i in range(1, 9)))), _status(dobre("L1", "L2", "L7", "L8", "L9"))
    res["kryterium_C"] = K["L10"]["status"]
    _plot(out, res, kb, p0, root)
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file() and "X" not in p.relative_to(out).parts}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    _wjson(out / "results.json", res)
    return out


def slad(out: Path, zr: Path, bieg_run: str, dts: float, chwile: list, prec: int) -> dict:
    """L8: ślad klatek jak K14.3a (`kontrola_sladu`), ale zapisany w przebiegu oceny; pola zostają w przebiegu K15.6bs."""
    st = _json(zr / "cfd/P1/bieg.json")["stany"]
    if sorted(st, key=lambda c: st[c]["i"]) != ["0", *chwile]:
        raise K156bError("E_SLAD", f"stany {len(st)} ≠ chwile {len(chwile) + 1}")
    L = ["run_id,chwila,i,t_s,plik_p,sha256_p,plik_T,sha256_T,plik_U,sha256_U"]
    for c in ["0", *chwile]:
        a = P.slad_chwili(zr / "cfd/P1/case" / c, zr / "cfd/P1/stany" / st[c]["plik"], st[c]["sha256"])
        if KC.nazwa_czasu(int(st[c]["i"]), dts, prec) != c or not all(f"./{f}" in a for f in "pTU"):
            raise K156bError("E_SLAD", f"chwila {c}: numer kroku {st[c]['i']} albo brak pola")
        L.append(",".join([bieg_run, c, str(int(st[c]["i"])), repr(int(st[c]["i"]) * dts), *(x for f in "pTU" for x in (f"cfd/P1/case/{c}/{f}", a[f"./{f}"]))]))
    (out / "scena/klatki_pol.csv").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    return {"status": "PASS", "n_klatek": len(L) - 1, "plik": "scena/klatki_pol.csv"}


def _plot(out: Path, res: dict, kb: dict, p0: float, root: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def czyt(p):
        L = Path(p).read_text(encoding="utf-8").splitlines()
        return L[0].split(","), np.array([[float(x) for x in w.split(",")] for w in L[1:]])
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    kon = res["okno_s"][1] * 1e3
    for kat, st, n in ((out / "scena", "-", "nowy przypadek"), (Path(root) / V3_OCENA, "--", "przypadek V3")):
        h, X = czyt(kat / "przebiegi.csv")
        for k, kol, lab in (("p_przedzial_luku_Pa", "#c0392b", "przedział łuku"), ("p_przedzial_wylacznika_Pa", "#2471a3", "przedział wyłącznika")):
            ax[0].plot(X[:, 0] * 1e3, (X[:, h.index(k)] - p0) / 1e3, st, color=kol, lw=1.4 if st == "-" else 0.9, label=f"{lab}, {n}")
        h, X = czyt(kat / "klapa.csv")
        ax[1].plot(X[:, 0] * 1e3, np.degrees(X[:, 1]), st, color="#1e8449", label=f"kąt klapy, {n}")
    h, X = czyt(out / "scena/przebiegi.csv")
    for k, kol, lab in (("p_panel_Pa", "#e8590c", "średnia na panelu"), ("S3_panel_Pa", "#7f8c8d", "sonda S3 w środku panelu")):
        ax[2].plot(X[:, 0] * 1e3, (X[:, h.index(k)] - p0) / 1e3, color=kol, lw=1, label=lab)
    for a, t, y in zip(ax, ("Średni wzrost ciśnienia w przedziałach", "Otwarcie klapy", "Obciążenie panelu, nowy przypadek"), ("kPa", "stopnie", "kPa")):
        a.axvspan(0, 1e3 * kb["scenariusz_mocy"]["t_do_s"], color="orange", alpha=0.08, label="łuk, nowy przypadek")
        a.set(title=t, xlabel="czas [ms]", ylabel=y, xlim=(0, kon)), a.grid(alpha=0.3), a.legend(fontsize=8)
    fig.suptitle(f"C5: wariant scenariusza, nie walidacja (moc {kb['scenariusz_mocy']['P_W'] / 1e6:.2f} MW)   T08 {res['T08']}, T16 {res['T16']}, "
                 f"kryterium temperatury {res['kryterium_C']}   {res['run_id']}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "K15_6b.png", dpi=110)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tryb", choices=("bieg", "ocena", "prognoza"))
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--siatka"), ap.add_argument("--bieg"), ap.add_argument("--run-id"), ap.add_argument("--koniec", type=float)
    a = ap.parse_args(argv)
    if a.tryb == "bieg":
        print(run_bieg(Path(a.runs), a.siatka, a.koniec, a.run_id))
    elif a.tryb == "ocena":
        print(run_ocena(Path(a.runs), a.bieg, a.run_id))
    else:
        print(json.dumps(prognoza(Path(a.runs) / a.bieg), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
