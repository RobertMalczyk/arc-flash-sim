"""Przebiegi K15.3cs (siatki i biegi T09 V3) i K15.3c (ocena: T16, T47, T09, U95 dyskretyzacji, półkrok, kryterium C, scena).

Uruchomienie:
  python -X utf8 -m arcflash.k15_3c biegi [--roboczy] [--runs runs]
  python -X utf8 -m arcflash.k15_3c ocena --cs <run_id K15.3cs> [--runs runs]
Kryteria: raporty/K15_3c_specyfikacja.md z uzupełnieniem raporty/K15_3c_specyfikacja_uzupelnienie.md. Karta T09:
inputs/przypadki/V3-DEMO/k15_3c_T09.json. Funkcje K15.2b, K15.3a, K15.3b, K06.8, M14 (sondy), zbieżności i K10.2 są wywoływane
bez zmian; moduły zamrożone bez zmian. Siatki osi h: kod K15.2b z wymuszoną zgodną siatką dwóch ścian otworu przegrody (gmsh
setPeriodic, tożsamość) — kontekst `_zgodna_siatka_otworu` podmienia `k15_2a.zbuduj_model` tylko na czas generowania.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import datetime as dt
import math
import re
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

from . import cfd, encje, oss, port_cfd, zbieznosc
from . import k06_8, k08_4a
from . import k10_2 as K102
from . import k15_2a, k15_2b
from . import k15_3a as A
from . import k15_3b as B
from . import klapa_cfd as KC
from . import sondy as M14
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

KARTA_T09_REL = "inputs/przypadki/V3-DEMO/k15_3c_T09.json"
SPEC_REL = "raporty/K15_3c_specyfikacja.md"
SPEC_UZ_REL = "raporty/K15_3c_specyfikacja_uzupelnienie.md"
SPEC_WSP_REL = "raporty/K15_3_specyfikacja.md"
SPEC_B_REL = "raporty/K15_3b_specyfikacja.md"
K153B_RUN = "K15.3b-20261215T141402-1e058d57"
K153B_RESULTS_SHA = "38642b904bb82d185f159d8efa36e34cc088540c7f55ec888f8fbad4fe822255"
K153B_MESH_B3 = "V3-DEMO:CFD_h008_B3:d3fc88ac1daad808"
K153A_RUN = B.K153A_RUN
K152B_RUN = "K15.2b-20261214T193740-dae5b225"
H_LITERALY = {"h0113": (0.11313708498984762, 0.7071067811865476), "h008": (0.08, 0.5),
              "h0057": (0.056568542494923796, 0.35355339059327373)}          # spec. §4.2 (Gmsh czuły na ostatni bit)
LIMIT_H, LIMIT_CZAS, LIMIT_POLKROK, PROG_C = 0.05, 0.03, 0.03, -1.0
TOL_T16_ROZP, TOL_T47_PA, TOL_POZ, TOL_THETA, TOL_O9 = 0.01, 1.0, 1e-9, 1e-12, 1e-9
MC_N, MC_ZIARNO, MC_Q = 10 ** 6, 20261215, 0.95
SONDY = ("S1_wyl", "S2_luk", "S3_panel", "S4_otoczenie")
CH = {"CH_LUK": "przedzial_luku", "CH_WYL": "przedzial_wylacznika", "CH_OT": "otoczenie"}
GLOWNE = ("H1", "H3", "T1", "T3")
POLKROKI = ("H1p", "H3p")
KOLEJNOSC = ("H1", "T1", "H1p", "T3", "H3", "H3p")
POZIOM_BIEGU = {"h0113": "H1", "h008": "T1", "h0057": "H3"}      # przypadek bazowy, na którym sprawdzam S2 poziomu
CHWILE_P1 = ("0.01", "0.02", "0.03", "0.04", "0.05", "0.06", "0.07", "0.08", "0.09", "0.1")
OS_K068 = {"h": "h", "czas": "dt"}
OPERATORY_V3 = dict(M14.OPERATORY) | {("srednia_powierzchniowa", "openfoam_funkcje"): "srednia_wazona_polem",
                                      ("srednia_komory", "openfoam_funkcje"): "srednia_wazona_objetoscia"}
RAMA = {"ramy": {"V3-rama-1": {"origin_m": [0.0, 0.0, 0.0], "osie": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}}}
_status, _json, _wjson, _index = A._status, A._json, A._wjson, A._index


class K153cError(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


BLEDY = B.BLEDY + (K153cError, zbieznosc.ZbieznoscError, k06_8.K068Error, M14.SondyError)


def _rel(p: Path, root: Path) -> str:
    return Path(p).resolve().relative_to(Path(root).resolve()).as_posix()


def _calk(x: float, tol: float = 1e-9) -> int | None:
    n = round(x)
    return int(n) if abs(x - n) <= tol * max(1.0, abs(x)) else None


# ======================= karta T09 (spec. §4.2, S1) =======================
def wczytaj_karte_T09(root: Path = ROOT, rel: str = KARTA_T09_REL) -> dict:
    return _json(Path(root) / rel)


def kontrola_karty_T09(kt: dict, root: Path = ROOT) -> dict:
    """SHA wejść karty (E_WEJSCIE); h poziomów = literały spec. §4.2, h008 = CFD_h008 karty siatek (E_KARTA); każdy bieg osi różni
    się od B jedną wielkością, Δt i Δt_c ×2 na osi czasu (E_OS); kroki odcinka biegów osi = B, półkroki = B/2; okna i zapis pól
    całkowite w Δt_c i krokach odcinka (E_KARTA). Zwraca parametry biegów."""
    root = Path(root)
    for n in ("karta_siatek", "karta_klapy"):
        w = kt["wejscia"][n]
        s = sha256_file(root / w["plik"])
        if s != w["sha256"]:
            raise K153cError("E_WEJSCIE", f"{w['plik']}: SHA {s[:16]}… ≠ {w['sha256'][:16]}… z karty T09")
    ks = _json(root / kt["wejscia"]["karta_siatek"]["plik"])
    S = kt["siatki"]
    if set(S) != set(H_LITERALY):
        raise K153cError("E_KARTA", f"poziomy siatek {sorted(S)}")
    for k, (ho, hot) in H_LITERALY.items():
        if (float(S[k]["h_obudowa_m"]), float(S[k]["h_otoczenie_m"])) != (ho, hot) or S[k]["id"] != f"CFD_{k}":
            raise K153cError("E_KARTA", f"{k}: {S[k]} ≠ literały spec. §4.2 ({ho!r}, {hot!r})")
    c = ks["CFD"]
    if (S["h008"]["h_obudowa_m"], S["h008"]["h_otoczenie_m"], S["h008"]["id"]) != (c["h_obudowa_m"], c["h_otoczenie_m"], c["id"]):
        raise K153cError("E_KARTA", "poziom h008 ≠ CFD_h008 karty siatek K15.2b")
    Bk = kt["B"]
    P = {"B": {"siatka": Bk["siatka"], "dt_s": float(Bk["dt_s"]), "kroki": int(Bk["kroki_odcinka"])}}
    for r in GLOWNE:
        b = kt["biegi"][r]
        P[r] = {"siatka": b["siatka"], "dt_s": float(b["dt_s"]), "kroki": int(b["kroki_odcinka"])}
        if P[r]["kroki"] != P["B"]["kroki"]:
            raise K153cError("E_OS", f"{r}: kroki odcinka {P[r]['kroki']} ≠ B {P['B']['kroki']} (Δt i Δt_c zmieniają się razem)")
    for r in POLKROKI:
        b = kt["biegi"][r]
        if b.get("bazowy") not in GLOWNE or set(b) - {"bazowy", "kroki_odcinka"}:
            raise K153cError("E_KARTA", f"{r}: bieg bazowy {b.get('bazowy')!r}, pola {sorted(b)}")
        pb = P[b["bazowy"]]
        if int(b["kroki_odcinka"]) * 2 != pb["kroki"]:
            raise K153cError("E_OS", f"{r}: półkrok = kroki odcinka biegu bazowego / 2 przy tym samym Δt i siatce")
        P[r] = {"siatka": pb["siatka"], "dt_s": pb["dt_s"], "kroki": int(b["kroki_odcinka"]), "bazowy": b["bazowy"], "os": "polkrok"}
    for p in P.values():
        p["dtc_s"] = p["dt_s"] * p["kroki"]
    osie = kt["osie"]
    if osie["h"][1] != "B" or osie["czas"][1] != "B" or sorted(osie["h"][::2] + osie["czas"][::2]) != sorted(GLOWNE):
        raise K153cError("E_OS", f"osie {osie}: B w środku obu osi, każdy bieg główny na jednej osi")
    b = P["B"]
    for os_, rr in (("h", osie["h"]), ("czas", osie["czas"])):
        for r in (rr[0], rr[2]):
            p = P[r]
            inna_siatka = p["siatka"] != b["siatka"]
            inny_czas = (p["dt_s"], p["dtc_s"]) != (b["dt_s"], b["dtc_s"])
            if os_ == "h" and (not inna_siatka or inny_czas):
                raise K153cError("E_OS", f"{r} na osi h: inna siatka {inna_siatka}, inny czas {inny_czas} — dwie osie albo żadna")
            if os_ == "czas":
                if inna_siatka or not inny_czas:
                    raise K153cError("E_OS", f"{r} na osi czasu: inna siatka {inna_siatka}, inny czas {inny_czas}")
                f = p["dt_s"] / b["dt_s"]
                if not (abs(f - 2.0) <= 1e-12 or abs(f - 0.5) <= 1e-12) or abs(p["dtc_s"] / b["dtc_s"] - f) > 1e-12:
                    raise K153cError("E_OS", f"{r}: Δt i Δt_c ×2 względem B (Δt ×{f!r})")
            p["os"] = os_
    if [P[osie["h"][0]]["siatka"], b["siatka"], P[osie["h"][2]]["siatka"]] != ["h0113", "h008", "h0057"]:
        raise K153cError("E_OS", "oś h: siatki od najgrubszej (h0113, h008, h0057)")
    if not P[osie["czas"][0]]["dt_s"] > b["dt_s"] > P[osie["czas"][2]]["dt_s"]:
        raise K153cError("E_OS", "oś czasu: Δt od największego")
    co_s = float(kt["zapis_pol_co_s"])
    for W in (float(kt["okno_s"]), float(kt["okno_robocze_s"])):
        for r, p in P.items():
            if _calk(W / p["dtc_s"]) is None or _calk(W / co_s) is None:
                raise K153cError("E_KARTA", f"okno {W!r} s nie jest wielokrotnością Δt_c {r} ({p['dtc_s']!r} s) i zapisu pól")
    for r, p in P.items():
        co = _calk(co_s / p["dt_s"])
        if co is None or co % p["kroki"]:
            raise K153cError("E_KARTA", f"{r}: zapis pól co {co_s!r} s ≠ całkowita wielokrotność kroków odcinka")
        p["co"] = co
    return P


# ======================= siatki (spec. §4.2, S2) =======================
@contextlib.contextmanager
def _zgodna_siatka_otworu(kt: dict):
    """Na czas generowania: po budowie modelu OCC K15.2a ściana slave dostaje siatkę ściany master (setPeriodic, tożsamość)."""
    import gmsh
    z = kt["zgodna_siatka_otworu"]
    oryg = k15_2a.zbuduj_model
    zapis: list = []

    def zb(geo, *a, **k):
        g = oryg(geo, *a, **k)
        m, s = [int(x) for x in g[z["master"]]["encje"]], [int(x) for x in g[z["slave"]]["encje"]]
        gmsh.model.mesh.setPeriodic(2, s, m, [float(x) for x in z["przeksztalcenie"]])
        zapis.append({"master": m, "slave": s})
        return g

    k15_2a.zbuduj_model = zb
    try:
        yield zapis
    finally:
        k15_2a.zbuduj_model = oryg


def siatka_poziomu(klucz: str, kt: dict, d: Path, root: Path = ROOT, zgodna: bool = True) -> dict:
    """Siatka CFD poziomu kodem K15.2b (gmsh, import, kontrole) do d/CFD; zgodna=False bez wymuszenia (przypadek XS2)."""
    ks = _json(Path(root) / k15_2b.KARTA_SIATEK_REL)
    geo = k15_2a.wczytaj_karte(Path(root) / ks["karta"], root)
    lv = kt["siatki"][klucz]
    s = dict(ks["CFD"], id=lv["id"], h_obudowa_m=float(lv["h_obudowa_m"]), h_otoczenie_m=float(lv["h_otoczenie_m"]))
    t0 = time.perf_counter()
    if zgodna:
        with _zgodna_siatka_otworu(kt) as zap:
            cf = k15_2b.eksport_cfd(geo, s, ks["rama"], Path(d) / "CFD")
    else:
        zap = []
        cf = k15_2b.eksport_cfd(geo, s, ks["rama"], Path(d) / "CFD")
    kon = k15_2b.kontrole_cfd(geo, cf)
    return {"siatka": {k: s[k] for k in ("id", "h_obudowa_m", "h_otoczenie_m")}, "mesh_id": cf["opis"]["mesh_id"], "bledy": cf["bledy"],
            "kontrole_K15_2b": {k: v.get("status") for k, v in kon.items()}, "zgodna_siatka_otworu": zap,
            "case": Path(d) / "CFD" / "case", "czas_s": time.perf_counter() - t0}


def opis_poziomu(src: Path, case: Path, kb: dict, ctx: dict, demo: dict) -> dict:
    """S2 jednego poziomu: N_SZYCIE z danej siatki (R8), zszycie, strefa, checkMesh, para klapy, sondy."""
    a, b = kb["otwor_przegrody"]["platy"]
    os_, ob = A.opis_siatki(src), A.opis_siatki(case)
    N = int(os_["platy"][a])
    fz = ob["faceZones"]
    szycie = (N > 0 and os_["platy"][b] == N and ob["platy"][a] == 0 and ob["platy"][b] == 0 and len(fz) == 1
              and list(fz.values())[0] == N and ob["n_scian_wewn"] == os_["n_scian_wewn"] + N and ob["n_komorek"] == os_["n_komorek"])
    cm = cfd.tabele_checkmesh(Path(case) / "log.checkMesh")
    cm_ok = cm["mesh_ok"] and cm["n_bledow_gwiazdka"] == 0 and cm["n_nieudanych"] == 0
    st = cfd.strefa_po_imporcie(case, kb["strefa_zrodla"]["nazwa"])
    para = ctx["para"]
    para_ok = para["dA"] <= port_cfd.TOL_PARY and abs(para["n_a_dot_n_b"] + 1.0) <= port_cfd.TOL_PARY
    tol = float(kb["sondy"]["tol_slad_m"])
    ot = demo["pola"]["otoczenie"]["wartosc"]
    lo = np.array([ot["x_od_m"], ot["y_od_m"], ot["z_od_m"]], float)
    hi = lo + float(ot["bok_m"])
    sd = []
    for s in ctx["sondy"]:
        if s["metoda"] == "przyscienne_wlasciciel":
            ok = s["d_slad_sciana_m"] <= tol
        else:
            x = np.asarray(s["punkt_m"], float)
            ok = bool(np.all(x > lo) and np.all(x < hi))
        sd.append({k: s.get(k) for k in ("sensor_id", "metoda", "sciana", "d_slad_sciana_m", "komorka", "punkt_m")} | {"ok": bool(ok)})
    ok = szycie and cm_ok and st["n_komorek"] > 0 and para_ok and all(x["ok"] for x in sd)
    return {"status": _status(ok), "N_SZYCIE": N, "szycie_ok": bool(szycie), "n_komorek": int(ob["n_komorek"]),
            "strefy": {z: v["n"] for z, v in ob["strefy"].items()}, "n_scian_wewn": [os_["n_scian_wewn"], ob["n_scian_wewn"]],
            "platy_otworu_przed": [os_["platy"][a], os_["platy"][b]], "platy_otworu_po": [ob["platy"][a], ob["platy"][b]], "faceZones": fz,
            "checkMesh": {k: cm[k] for k in ("mesh_ok", "n_bledow_gwiazdka", "n_nieudanych", "n_komorek")},
            "strefa_zrodla": {"n": st["n_komorek"], "V_m3": st["V_m3"], "e_V": st["V_m3"] / float(kb["strefa_zrodla"]["bok_m"]) ** 3 - 1.0},
            "para_klapy": {k: para[k] for k in ("A_m2", "dA", "n_a_dot_n_b", "n_scian")}, "sondy_tol_m": tol, "sondy": sd,
            "mesh_id_B3": ctx["mesh_id_B3"]}


# ======================= przypadki biegów (S3) =======================
def przygotuj_bieg(r: str, p: dict, kb: dict, kl: dict, kt: dict, src_rel: str, mesh_id: str, run_id: str, C: Path, kk: dict,
                   root: Path = ROOT) -> dict:
    """Przypadek bazowy biegu: kopie kart B3 i klapy (siatka poziomu, tolerancja śladu = h obudowy poziomu, Δt, zapis pól co 10 ms,
    kroki odcinka) → k15_3b.przygotuj. Kroki odcinka biegu (Δt_c = kroki·Δt) z parametrów karty T09."""
    lv = kt["siatki"][p["siatka"]]
    kb_r, kl_r = copy.deepcopy(kb), copy.deepcopy(kl)
    kb_r["wejscia"]["siatka_B2"] = {"run_id": run_id, "case": src_rel, "mesh_id": mesh_id, "siatka_id": lv["id"]}
    kb_r["sondy"]["tol_slad_m"] = float(lv["h_obudowa_m"])
    kb_r["cfd"]["dt_s"] = kl_r["cfd"]["dt_s"] = float(p["dt_s"])
    kb_r["cfd"]["zapis_co_krokow"] = kl_r["cfd"]["zapis_pol_co_krokow"] = int(p["co"])
    kl_r["biegi"]["P1"]["kroki_odcinka"] = int(p["kroki"])
    case = Path(C) / f"baza_{r}" / "case"
    pb = B.przygotuj(case, kb_r, kl_r, kk, root)
    return {"kb": kb_r, "kl": kl_r, "case": case, "ctx": pb["ctx"], "kroki": int(p["kroki"])}


PLIKI_TOZSAME = ("system/fvSchemes", "system/fvSolution", "constant/thermophysicalProperties", "constant/turbulenceProperties",
                 "0/p", "0/T", "0/U")


def _cd_norm(s: str) -> str:
    s = re.sub(r"(?m)^deltaT\s+[^;]+;", "deltaT X;", s)
    s = re.sub(r"(?m)^writeInterval\s+[^;]+;", "writeInterval X;", s)
    return re.sub(r"probeLocations\s*\([^;]*\)\s*;", "probeLocations X;", s, flags=re.S)


def punkty_sond_controldict(cd: str) -> np.ndarray:
    m = re.search(r"probeLocations\s*\((.*?)\)\s*;", cd, flags=re.S)
    if not m:
        return np.zeros((0, 3))
    return np.array(re.findall(r"\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)", m.group(1)), float).reshape(-1, 3)


def porownaj_z_baza_P1(case: Path, baza_P1: Path, p: dict, sondy_pkt: list, kb_r: dict, kb: dict, pin: dict) -> dict:
    """S3: pliki PLIKI_TOZSAME bajtowo = baza P1 (baza P1 = pliki_sha256 K15.3b tam, gdzie przypięte); controlDict = baza P1 poza
    deltaT (= Δt biegu), writeInterval (= kroki odcinka) i punktami sond (= przygotowanie tej siatki); topoSetDict: tekst
    k15_3a.topo_dict karty biegu = karty P1 i plik usunięty z przypadku (jak w P1); oś czasu: polyMesh bajtowo = baza P1."""
    case, baza_P1 = Path(case), Path(baza_P1)
    rozne = [f for f in PLIKI_TOZSAME if (case / f).read_bytes() != (baza_P1 / f).read_bytes()]
    ref = {f: sha256_file(baza_P1 / f) == pin[f"cfd/baza/case/{f}"] for f in PLIKI_TOZSAME + ("system/controlDict",)
           if f"cfd/baza/case/{f}" in pin}
    cd = (case / "system" / "controlDict").read_text(encoding="utf-8")
    cd0 = (baza_P1 / "system" / "controlDict").read_text(encoding="utf-8")
    dT = float(re.search(r"(?m)^deltaT\s+([^;\s]+);", cd).group(1))
    wi = int(re.search(r"(?m)^writeInterval\s+([^;\s]+);", cd).group(1))
    pkt = punkty_sond_controldict(cd)
    pkt_ok = pkt.shape == (len(sondy_pkt), 3) and float(np.max(np.abs(pkt - np.asarray(sondy_pkt, float)))) <= TOL_POZ
    topo = (A.topo_dict(kb_r) == A.topo_dict(kb) and not (case / "system" / "topoSetDict").exists()
            and not (baza_P1 / "system" / "topoSetDict").exists())
    siatka = {}
    if p.get("os") == "czas":
        siatka = {f: (case / "constant/polyMesh" / f).read_bytes() == (baza_P1 / "constant/polyMesh" / f).read_bytes() for f in encje.PLIKI_POLYMESH}
    ok = (not rozne and all(ref.values()) and _cd_norm(cd) == _cd_norm(cd0) and dT == p["dt_s"] and wi == p["kroki"] and pkt_ok and topo
          and all(siatka.values()))
    return {"status": _status(ok), "pliki_rozne": rozne, "baza_P1_zgodna_z_K15_3b": ref, "controlDict_poza_osia_rowny": _cd_norm(cd) == _cd_norm(cd0),
            "deltaT": dT, "writeInterval": wi, "punkty_sond_zgodne": bool(pkt_ok), "topoSetDict": bool(topo), "polyMesh_rowny_P1": siatka}


# ======================= półkrok: start (spec. §4.2, S5) =======================
def start_polkroku(stany: dict, dts: float, okno: float, t_zw: float | None, odstep: float = 0.005) -> dict:
    """Największa chwila zapisu stanu ≤ okno/2; gdy zwolnienie w biegu bazowym: t_s ≤ t_zw − odstęp (inaczej E_PARAMETR)."""
    kand = [c for c, v in stany.items() if int(v["i"]) * dts <= 0.5 * okno + 1e-12]
    if not kand:
        raise K153cError("E_PARAMETR", "brak zapisanego stanu ≤ okno/2")
    c = max(kand, key=lambda x: int(stany[x]["i"]))
    ts = int(stany[c]["i"]) * dts
    if t_zw is not None and ts > t_zw - odstep + 1e-12:
        raise K153cError("E_PARAMETR", f"start półkroku {ts!r} s > t_zw − {odstep} = {t_zw - odstep!r} s")
    return {"chwila": c, "i": int(stany[c]["i"]), "t_s": ts, "t_zw_s": t_zw}


def t_zwolnienia(ksiega: list) -> float | None:
    tz = [float(x.split("@")[1]) for r in ksiega for x in str(r.get("zdarzenia") or "").split(";") if x.startswith("zwolnienie@")]
    return tz[0] if tz else None


# ======================= ocena biegu (S4) =======================
def ocena_s4(o: dict, roboczy: bool) -> dict:
    """S4: kontrole k15_3b.ocena_biegu bez warunku zwolnienia + zwolnienie raz (K8 K15.3b) albo — tylko w przebiegu roboczym — brak
    zwolnienia w oknie (bez progu, bez zwolnienia na starcie, θ = 0, A = 0)."""
    if "reszty" not in o:
        return {"status": "FAIL", "powod": o.get("komunikat") or o.get("status_biegu") or o.get("kod")}
    zw = o["zwolnienie"]
    bez_zw = (not zw["zwolnienie_s"] and zw["pierwsza_chwila_progu_s"] is None and not zw["zwolniony_na_starcie"]
              and zw["max_theta_rad"] == 0.0 and zw["max_e_A_geo"] <= 1e-12)
    zw_ok = zw["status"] == "PASS" or (roboczy and bez_zw)
    ok = (o["reszty"]["status"] == "PASS" and o["ksiega"]["status"] == "PASS" and zw_ok and o["praca"]["status"] == "PASS"
          and o["energia_zrodla"]["e"] <= A.TOL_MOCY and o["log"]["n_bledow_FATAL"] == 0 and o["serie"]["status"] == "PASS")
    return {"status": _status(ok), "zwolnienie_ok": bool(zw_ok), "bez_zwolnienia_w_oknie": bool(bez_zw), "zwolnienie_s": zw["zwolnienie_s"],
            "max_r_A": o["reszty"]["max_r_A"], "max_r_p": o["reszty"]["max_r_p"], "e_energii": o["energia_zrodla"]["e"],
            "praca_max_e": max(o["praca"]["max_e_strony"], o["praca"]["max_e_zastosowana"], o["praca"]["e_suma"])}


# ======================= przebieg K15.3cs =======================
def kontrola_wejsc(root: Path, wyniki_K153b: Path | None = None) -> dict:
    """S1 (część): SHA results K15.3b (E_WEJSCIE przed siatką), statusy INDEX K15.3b, K15.3a, K15.2b."""
    f = Path(wyniki_K153b) if wyniki_K153b else Path(root) / "runs" / K153B_RUN / "results.json"
    s = sha256_file(f)
    if s != K153B_RESULTS_SHA:
        raise K153cError("E_WEJSCIE", f"{f.name} K15.3b: SHA {s[:16]}… ≠ {K153B_RESULTS_SHA[:16]}…")
    st = {r: _index(r, root) for r in (K153B_RUN, K153A_RUN, K152B_RUN)}
    ok = st[K153B_RUN] == "ODEBRANY_WYNIK_FAIL" and st[K153A_RUN] == "ODEBRANY" and st[K152B_RUN] == "ODEBRANY"
    return {"status": _status(ok), "K15_3b_results_sha256": s, "INDEX": st}


def przypadki_bledne_S(out: Path, kt: dict, root: Path) -> dict:
    """XS1–XS4 (spec. §8): oczekiwany kod odmowy, 0 startów solvera (rejestr cfd i brak log.rhoPimpleFoam w X/)."""
    X = Path(out) / "X"
    X.mkdir(parents=True, exist_ok=True)
    wy = {}
    n0 = len(cfd.WYWOLANIA_SOLVERA)

    def zap(n, ocz, f):
        try:
            f()
            wy[n] = {"kod": None, "oczekiwany": ocz, "status": "FAIL", "powod": "brak odmowy"}
        except BLEDY as e:
            wy[n] = {"kod": e.kod, "oczekiwany": ocz, "status": _status(e.kod == ocz), "komunikat": str(e)[:300]}

    kx = copy.deepcopy(kt)
    kx["biegi"]["T1"]["siatka"] = "h0113"
    _wjson(X / "XS1_karta.json", kx)
    zap("XS1", "E_OS", lambda: kontrola_karty_T09(_json(X / "XS1_karta.json"), root))

    def xs2():
        d = X / "XS2"
        sp = siatka_poziomu("h0057", kt, d, root, zgodna=False)
        kl, kb, _ = B.wczytaj_karty(root)
        case = d / "baza" / "case"
        case.mkdir(parents=True, exist_ok=True)
        A.kopiuj_siatke(sp["case"], case, sp["mesh_id"], kb["case_id"], kt["siatki"]["h0057"]["id"])
        A.przygotuj_siatke(case, kb)
    zap("XS2", "E_SIATKA", xs2)
    st = {"0": {"i": 0}, "0.01": {"i": 1000}, "0.02": {"i": 2000}, "0.03": {"i": 3000}}
    zap("XS3", "E_PARAMETR", lambda: start_polkroku(st, 1e-5, 0.05, 0.024))
    data = bytearray((Path(root) / "runs" / K153B_RUN / "results.json").read_bytes())
    i = data.index(b'"run_id"')
    data[i + 1] = ord("R")
    (X / "XS4_results.json").write_bytes(bytes(data))
    zap("XS4", "E_WEJSCIE", lambda: kontrola_wejsc(root, X / "XS4_results.json"))
    starty = (len(cfd.WYWOLANIA_SOLVERA) - n0) + len(list(X.rglob("log.rhoPimpleFoam")))
    _wjson(X / "X.json", wy)
    ok = all(v["status"] == "PASS" for v in wy.values()) and starty == 0
    return {"status": _status(ok), "n_ok": sum(v["status"] == "PASS" for v in wy.values()), "n": len(wy), "starty_solvera": starty,
            "przypadki": wy}


NAZWY_PLIKOW = encje.PLIKI_POLYMESH + ("V", "C", "fvOptions", "controlDict", "fvSchemes", "fvSolution", "p", "T", "U", "faceZones",
                                       "thermophysicalProperties", "turbulenceProperties", "log.checkMesh", "log.rhoPimpleFoam")


def pliki_sha(out: Path) -> dict:
    """SHA plików wyników i przypadków (R10: także thermophysicalProperties); bez X/ i bez results.json."""
    out = Path(out)
    wy = {}
    for p in sorted(out.rglob("*")):
        rel = p.relative_to(out).as_posix()
        if (p.is_file() and not rel.startswith("X/") and rel != "results.json"
                and (p.suffix in (".json", ".csv", ".jsonl", ".gz", ".png", ".msh") or p.name in NAZWY_PLIKOW)):
            wy[rel] = sha256_file(p)
    return wy


def run_biegi(runs: Path, run_id: str | None = None, root: Path = ROOT, roboczy: bool = False) -> Path:
    root = Path(root)
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"K15.3cs-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    kt = wczytaj_karte_T09(root)
    kl, kb, zaw = B.wczytaj_karty(root)
    wej = [KARTA_T09_REL, SPEC_REL, SPEC_UZ_REL, SPEC_WSP_REL, SPEC_B_REL, B.KARTA_KLAPY_REL, kl["wejscia"]["karta_B3"]["plik"],
           kl["wejscia"]["karta_zawiasu"]["plik"], kt["wejscia"]["karta_siatek"]["plik"], kb["wejscia"]["karta_demo"]["plik"],
           f"runs/{K153B_RUN}/results.json"]
    sha_przed = {r: sha256_file(root / r) for r in wej}
    import scipy
    W = float(kt["okno_robocze_s"] if roboczy else kt["okno_s"])
    res = {"run_id": run_id, "stage": "K15", "increment": "K15.3cs siatki i biegi T09 V3 (osie h i czasu, półkroki)",
           "rodzaj": "ROBOCZY" if roboczy else "TECH", "etykieta": B.ETYKIETA, "okno_s": W, "started": t0.isoformat(), "code_sha256": kod,
           "env": env_versions() | {"scipy": scipy.__version__}, "spec": {"file": SPEC_REL, "sha256": sha_przed[SPEC_REL]},
           "karta_T09": {"file": KARTA_T09_REL, "sha256": sha_przed[KARTA_T09_REL]}, "wejscia_sha256": sha_przed,
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k15_3c"] + sys.argv[1:]), "kontrole": {}}
    K = res["kontrole"]
    k1 = kontrola_wejsc(root)
    P = kontrola_karty_T09(kt, root)
    kz = B.kontrola_kart(kl, zaw, root)
    kk = A.kontrola_karty(kb, root)
    res["parametry_biegow"] = P
    pin = _json(root / "runs" / K153B_RUN / "results.json")["pliki_sha256"]
    # siatki
    M = {}
    for lvl in ("h0113", "h008", "h0057"):
        sp = siatka_poziomu(lvl, kt, out / "siatki" / lvl, root)
        sp["case_rel"] = _rel(sp["case"], root)
        M[lvl] = sp
    res["siatki"] = {k: {x: v[x] for x in v if x != "case"} for k, v in M.items()}
    # przypadki bazowe biegów głównych
    baza_P1 = root / "runs" / K153B_RUN / "cfd" / "baza" / "case"
    C = out / "cfd"
    pr, s3 = {}, {}
    for r in GLOWNE:
        p = P[r]
        pr[r] = przygotuj_bieg(r, p, kb, kl, kt, M[p["siatka"]]["case_rel"], M[p["siatka"]]["mesh_id"], run_id, C, kk, root)
        s3[r] = porownaj_z_baza_P1(pr[r]["case"], baza_P1, p, pr[r]["ctx"]["sondy_pkt"], pr[r]["kb"], kb, pin)
    for r in POLKROKI:
        pr[r] = dict(pr[P[r]["bazowy"]], kroki=int(P[r]["kroki"]))
    # S2
    s2 = {}
    for lvl, r in POZIOM_BIEGU.items():
        s2[lvl] = opis_poziomu(M[lvl]["case"], pr[r]["case"], pr[r]["kb"], pr[r]["ctx"], kk["demo"])
        s2[lvl]["kontrole_K15_2b"] = M[lvl]["kontrole_K15_2b"]
        s2[lvl]["kontrole_K15_2b_ok"] = all(v == "PASS" for v in M[lvl]["kontrole_K15_2b"].values()) and not M[lvl]["bledy"]
    N = [s2[x]["n_komorek"] for x in ("h0113", "h008", "h0057")]
    r_h = k06_8.r_osi_h(N)
    tozs = {"mesh_id_zrodla_h008": M["h008"]["mesh_id"], "mesh_id_K15_2b": kb["wejscia"]["siatka_B2"]["mesh_id"],
            "mesh_id_B3_T1": pr["T1"]["ctx"]["mesh_id_B3"], "mesh_id_B3_T3": pr["T3"]["ctx"]["mesh_id_B3"], "mesh_id_B3_K15_3b": K153B_MESH_B3}
    tozs_ok = (tozs["mesh_id_zrodla_h008"] == tozs["mesh_id_K15_2b"]
               and tozs["mesh_id_B3_T1"] == tozs["mesh_id_B3_T3"] == tozs["mesh_id_B3_K15_3b"])
    K["S2"] = {"status": _status(all(v["status"] == "PASS" and v["kontrole_K15_2b_ok"] for v in s2.values()) and tozs_ok
                                 and N[0] < N[1] < N[2] and all(1.25 <= x <= 1.60 for x in r_h)),
               "poziomy": s2, "N": N, "r_h": r_h, "tozsamosc_h008_z_P1": tozs | {"ok": tozs_ok}}
    K["S3"] = {"status": _status(all(v["status"] == "PASS" for v in s3.values())), "biegi": s3}
    K["S7"] = przypadki_bledne_S(out, kt, root)
    # biegi (kolejno)
    biegi, starty = {}, {}
    for r in KOLEJNOSC:
        p = P[r]
        restart = None
        if r in POLKROKI:
            rb = p["bazowy"]
            if biegi.get(rb, {}).get("status") != "OBLICZONE":
                biegi[r] = {"status": "ODMOWA", "kod": "E_PARAMETR", "komunikat": f"bieg bazowy {rb} nieobliczony"}
                continue
            try:
                sp = start_polkroku(biegi[rb]["stany"], p["dt_s"], W, t_zwolnienia(B.czytaj(C / rb)["ksiega"]),
                                    float(kt["polkrok"]["odstep_od_zwolnienia_s"]))
            except BLEDY as e:
                biegi[r] = {"status": "ODMOWA", "kod": e.kod, "komunikat": str(e)}
                continue
            starty[r] = sp
            restart = K102._restart(C / rb, sp["chwila"], biegi[rb]["stany"]) if sp["i"] > 0 else None
        biegi[r] = B.bieg(r, C / r, run_id, pr[r]["case"], pr[r]["kb"], pr[r]["kl"], kz, kk["kp"], pr[r]["kroki"], W, restart=restart)
    res["biegi"] = {n: {k: v.get(k) for k in ("status", "kod", "komunikat", "biegi_solvera", "czas_wywolan_s", "zegar_biegu_s", "start",
                                              "restart", "restart_pliki_zgodne", "kroki_odcinka")} | {"wynik": (v.get("wynik") or {}).get("status")}
                    for n, v in biegi.items()}
    res["starty_polkrokow"] = starty
    oc, s4 = {}, {}
    for r in KOLEJNOSC:
        if biegi.get(r, {}).get("status") == "OBLICZONE":
            try:
                oc[r] = B.ocena_biegu(C / r, pr[r]["case"], kz, pr[r]["kl"], W)
            except BLEDY as e:
                oc[r] = {"status": "FAIL", "kod": e.kod, "komunikat": str(e)}
        s4[r] = ocena_s4(oc.get(r, {"komunikat": biegi.get(r, {}).get("komunikat")}), roboczy)
    res["ocena_biegow"] = {n: {k: v for k, v in o.items() if not k.startswith("_") and k not in ("bilans", "wynik")} for n, o in oc.items()}
    K["S4"] = {"status": _status(all(s4[r]["status"] == "PASS" for r in KOLEJNOSC)), "biegi": s4, "roboczy": roboczy}
    s5 = {}
    for r in POLKROKI:
        b = biegi.get(r, {})
        sp = starty.get(r)
        ok = b.get("status") == "OBLICZONE" and sp is not None and (sp["i"] == 0 or b.get("restart_pliki_zgodne") is True)
        s5[r] = {"start": sp, "restart": b.get("restart"), "restart_pliki_zgodne": b.get("restart_pliki_zgodne"), "status": _status(ok)}
    K["S5"] = {"status": _status(all(v["status"] == "PASS" for v in s5.values())), "biegi": s5}
    n_kom = {r: s2[P[r]["siatka"]]["n_komorek"] for r in KOLEJNOSC}
    kroki = {r: int(sum(int(x["i_do"]) - int(x["i_od"]) for x in B.czytaj(C / r)["iteracje"] if x["status"] == "iteracja"))
             for r in KOLEJNOSC if (C / r / "iteracje.csv").exists()}
    czas = {r: float(biegi[r].get("czas_wywolan_s") or 0.0) for r in biegi}
    K["S6"] = {"status": "ZAPIS", "czas_wywolan_s": czas, "zegar_biegow_s": {r: biegi[r].get("zegar_biegu_s") for r in biegi},
               "wywolania": {r: biegi[r].get("biegi_solvera") for r in biegi}, "kroki_solvera": kroki, "komorki": n_kom,
               "us_na_komorke_krok": {r: czas[r] / (n_kom[r] * kroki[r]) * 1e6 for r in kroki if kroki[r]},
               "suma_czasu_wywolan_s": float(sum(czas.values())), "suma_czasu_wywolan_h": float(sum(czas.values())) / 3600.0,
               "suma_zegara_h": float(sum(float(biegi[r].get("zegar_biegu_s") or 0.0) for r in biegi)) / 3600.0}
    sha_po = {r: sha256_file(root / r) for r in wej}
    res["wejscia_po"] = {"zgodne": sha_po == sha_przed, "zmienione": sorted(r for r in wej if sha_po[r] != sha_przed[r])}
    K["S1"] = {"status": _status(k1["status"] == "PASS" and res["wejscia_po"]["zgodne"]), "wejscia": k1, "karta_T09": "PASS"}
    res["S"] = _status(all(K[c]["status"] in ("PASS", "ZAPIS") for c in ("S1", "S2", "S3", "S4", "S5", "S6", "S7")))
    res["pliki_sha256"] = pliki_sha(out)
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    _wjson(out / "results.json", res)
    return out


# ======================= adapter sond V3 (spec. §3.2) =======================
def czytaj_sondy_starty(tar_path: Path, obj: str = "sondy", pole: str = "p") -> dict:
    """Sondy z wielu katalogów startu: położenia z nagłówka (# Probe) każdego pliku, wiersze sklejone po chwili startu
    (luki widać w rekordach jako E_BRAK_PROBKI)."""
    pliki = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            cz = m.name.split("/")
            if m.isfile() and len(cz) == 4 and cz[0] == "postProcessing" and cz[1] == obj and cz[3] == pole:
                pliki.append((float(cz[2]), cz[2], tf.extractfile(m).read().decode("utf-8")))
    if not pliki:
        raise K153cError("E_SONDY", f"brak {obj}/*/{pole} w {Path(tar_path).name}")
    pliki.sort(key=lambda x: x[0])
    naglowki, t, v, start = [], [], [], []
    for _, nm, txt in pliki:
        poz = []
        for ln in txt.splitlines():
            m = re.match(r"#\s*Probe\s+(\d+)\s*\(([^)]*)\)", ln)
            if m:
                poz.append([float(a) for a in m.group(2).split()])
            elif ln.strip() and not ln.startswith("#"):
                a = ln.split()
                t.append(float(a[0]))
                v.append([float(x) for x in a[1:]])
                start.append(nm)
        naglowki.append(poz)
    pz = np.asarray(naglowki[0], float)
    rowne = all(np.array_equal(np.asarray(h, float), pz) for h in naglowki)
    return {"t": np.asarray(t, float), "v": np.asarray(v, float), "start": start, "polozenia": pz, "naglowki_rowne": bool(rowne),
            "n_plikow": len(pliki)}


def komorka_zawierajaca(pm: dict, C: np.ndarray, x, n_kand: int = 200) -> int:
    """Komórka zawierająca punkt: dla każdej ściany komórki (x − środek ściany)·n_zewn ≤ 0 (komórki wypukłe, ściany płaskie), szukana
    wśród n_kand komórek o najbliższych środkach; brak → E_SONDA_POZA_DOMENA."""
    x = np.asarray(x, float)
    P = np.asarray(pm["points"], float)
    lo, hi = P.min(0), P.max(0)
    if np.any(x < lo - 1e-12) or np.any(x > hi + 1e-12):
        raise K153cError("E_SONDA_POZA_DOMENA", f"punkt {x.tolist()} poza obrysem siatki {lo.tolist()}–{hi.tolist()}")
    own, nei, F = np.asarray(pm["owner"]), np.asarray(pm["neighbour"]), pm["faces"]
    kand = np.argsort(np.linalg.norm(C - x, axis=1))[:n_kand]
    sc: dict[int, list] = {int(c): [] for c in kand}
    for i in np.nonzero(np.isin(own, kand))[0]:
        sc[int(own[i])].append((int(i), 1.0))
    for i in np.nonzero(np.isin(nei, kand))[0]:
        sc[int(nei[i])].append((int(i), -1.0))
    for c in kand:
        ok = True
        for i, sg in sc[int(c)]:
            pts = P[np.asarray(F[i])]
            n = np.zeros(3)
            for j in range(1, len(pts) - 1):
                n += np.cross(pts[j] - pts[0], pts[j + 1] - pts[0])
            d = x - pts.mean(0)
            if float(np.dot(d, sg * n)) > 1e-12 * float(np.linalg.norm(n)) * max(1.0, float(np.linalg.norm(d))):
                ok = False
                break
        if ok:
            return int(c)
    raise K153cError("E_SONDA_POZA_DOMENA", f"punkt {x.tolist()} nie leży w żadnej z {n_kand} komórek o najbliższych środkach")


def operator(typ: str, rodzaj: str) -> str:
    o = OPERATORY_V3.get((typ, rodzaj))
    if o is None:
        raise K153cError("E_TYP_OBSERWACJI", f"typ {typ} nie jest dostępny z nośnika {rodzaj}")
    return o


def theta_przyjete(d: dict) -> dict:
    """THETA z historii przyjętej M12 (historia.csv); kontrola: θ księgi w t_do kroku = θ historii (≤ 10⁻¹²)."""
    H = d["historia"]
    th = {round(float(h["t_s"]), 12): float(h["theta_rad"]) for h in H}
    e = max([abs(th[round(float(r["t_do"]), 12)] - float(r["theta"])) for r in d["ksiega"]] + [0.0])
    return {"t": np.array([float(h["t_s"]) for h in H]), "theta": np.array([float(h["theta_rad"]) for h in H]), "e_ksiega": e}


def theta_z_iteracji(iteracje: list, wiersz: dict, ksiega: list) -> float:
    """XO5/D6: kąt z wiersza dziennika iteracji — dozwolony tylko dla wiersza przyjętego (ostatni wiersz ostatniej próby kroku)."""
    r = next((k for k in ksiega if int(k["krok"]) == int(wiersz["nr"])), None)
    if r is None:
        raise K153cError("E_HISTORIA_NIEPRZYJETA", f"iteracja nr {wiersz['nr']} bez kroku w księdze")
    g = K102.proba_przyjeta(iteracje, r)
    if not g or g[-1] is not wiersz:
        raise K153cError("E_HISTORIA_NIEPRZYJETA", f"wiersz iteracji k = {wiersz.get('k')} kroku {r['krok']} nie jest przyjęty")
    return float(wiersz["theta"])


def sprawdz_wartosci_komorki(cell: int, t_s: np.ndarray, v: np.ndarray, pola: dict) -> dict:
    """Wartość sondy w chwilach zapisu = p komórki: T16 (c) ≤ 1% rozpiętości pola, T47 (a) ≤ 1 Pa (flaga E_SONDY, gdy nie)."""
    wy = []
    for ch, p in pola.items():
        j = int(np.argmin(np.abs(t_s - float(ch))))
        if abs(t_s[j] - float(ch)) > 1e-9:
            wy.append({"chwila": ch, "brak": True})
            continue
        d = abs(float(v[j]) - float(p[cell]))
        wy.append({"chwila": ch, "roznica_Pa": d, "rozpietosc_Pa": float(p.max() - p.min()), "wzgl_rozp": d / float(p.max() - p.min())})
    ok16 = all("brak" not in w and w["wzgl_rozp"] <= TOL_T16_ROZP for w in wy)
    ok47 = all("brak" not in w and w["roznica_Pa"] <= TOL_T47_PA for w in wy)
    return {"flaga_T16c": "OK" if ok16 else "E_SONDY", "flaga_T47a": "OK" if ok47 else "E_SONDY", "chwile": wy,
            "max_roznica_Pa": max([w.get("roznica_Pa", math.inf) for w in wy] + [0.0]),
            "max_wzgl_rozp": max([w.get("wzgl_rozp", math.inf) for w in wy] + [0.0])}


def rekordy_serii(sid: str, typ: str, rodzaj: str, tk: np.ndarray, t: np.ndarray, v: np.ndarray, start: list, extra: dict, zrodlo: str,
                  sha: str) -> list[dict]:
    """Rekord M14 dla każdego kroku tk: wartość próbki w tej chwili (|Δt| ≤ 10⁻⁹·max(1, t)); brak → E_BRAK_PROBKI (bez interpolacji)."""
    op = operator(typ, rodzaj)
    n = t.size
    j = np.clip(np.searchsorted(t, tk), 0, max(n - 1, 0))
    jm = np.clip(j - 1, 0, max(n - 1, 0))
    if n:
        j = np.where(np.abs(t[jm] - tk) < np.abs(t[j] - tk), jm, j)
    baza = {k: None for k in M14.KOLUMNY} | {"sensor_id": sid, "typ_obserwacji": typ, "operator": op, "wielkosc": "p", "jednostka": "Pa",
                                             "typ_cisnienia": "absolutne", "odniesienie": "ciśnienie absolutne", "zrodlo_run_id": K153B_RUN,
                                             "nosnik": f"{rodzaj}: K15.3b P1", "zrodlo_sha256": sha} | extra
    out = []
    for k, tt in enumerate(tk):
        ok = n > 0 and abs(float(t[j[k]]) - float(tt)) <= 1e-9 * max(1.0, float(tt)) and bool(np.isfinite(v[j[k]]))
        rec = dict(baza, t_s=float(tt))
        if ok:
            rec.update(wartosc=float(v[j[k]]), flaga="OK", zrodlo=zrodlo.replace("{start}", str(start[j[k]])))
        else:
            rec.update(flaga="E_BRAK_PROBKI", komunikat=f"brak próbki w chwili {float(tt)!r} s (bez interpolacji)", zrodlo=zrodlo)
        out.append(rec)
    return out


def rekordy_v3(root: Path) -> dict:
    """Rekordy M14 V3 na P1 K15.3b: S1–S4 (probes), PANEL i CH_* (obiekty funkcyjne), THETA (historia przyjęta M12) oraz dane
    do kryteriów T16 i T47 (położenia, pola chwil zapisu)."""
    R = Path(root) / "runs" / K153B_RUN
    baza, P1 = R / "cfd" / "baza" / "case", R / "cfd" / "P1"
    tar = P1 / "case" / "postProcessing.tar.gz"
    sha_tar = sha256_file(tar)
    kl, kb, _ = B.wczytaj_karty(root)
    demo = _json(Path(root) / kb["wejscia"]["karta_demo"]["plik"])
    ks = _json(Path(root) / k15_2b.KARTA_SIATEK_REL)["CFD"]
    h, h_ot = float(ks["h_obudowa_m"]), float(ks["h_otoczenie_m"])
    karta_pkt = {s: demo["pola"]["sondy"]["wartosc"][s]["punkt_m"] for s in SONDY}
    ctx = _json(baza.parent / "przygotowanie.json")
    pm = encje.czytaj_polymesh(baza)
    n = int(pm["n_cells"])
    Cc = M14.srodki_komorek(baza, n)
    rama = M14._rama(RAMA, "V3-rama-1")
    sp = czytaj_sondy_starty(tar)
    poz = {}
    for j, sid in enumerate(SONDY):
        s = next(x for x in ctx["sondy"] if x["sensor_id"] == sid)
        hdr = sp["polozenia"][j]
        x_k = np.asarray(karta_pkt[sid], float)
        if s["metoda"] == "przyscienne_wlasciciel":
            pl = kb["sondy"][sid]["patch"]
            b = pm["boundary"][pl]
            s0, nf = int(b["startFace"]), int(b["nFaces"])
            _, cf = encje.geometria_scian(pm["points"], pm["faces"][s0:s0 + nf])
            k = int(np.argmin(np.linalg.norm(cf - x_k, axis=1)))
            f, cell = s0 + k, int(pm["owner"][s0 + k])
            pkt = Cc[cell]
            d_sl = float(np.linalg.norm(cf[k] - x_k))
            e_hdr = float(np.linalg.norm(hdr - pkt))
            ok = (s["sciana"] == pl and f == int(s["sciana_nr"]) and d_sl <= h and cell == int(s["komorka"])
                  and float(np.linalg.norm(pkt - np.asarray(s["punkt_m"], float))) <= TOL_POZ and e_hdr <= TOL_POZ)
            poz[sid] = {"metoda": s["metoda"], "plat": pl, "sciana_nr": f, "d_slad_sciana_m": d_sl, "prog_sladu_m": h, "komorka": cell,
                        "punkt_m": pkt.tolist(), "naglowek_m": hdr.tolist(), "e_naglowek_punkt_m": e_hdr, "prog_pozycji_m": 0.1 * h,
                        "d_slad_punkt_m": float(np.linalg.norm(pkt - x_k))}
        else:
            cell = komorka_zawierajaca(pm, Cc, x_k)
            pkt = Cc[cell]
            e_hdr = float(np.linalg.norm(hdr - x_k))
            ok = e_hdr <= TOL_POZ
            poz[sid] = {"metoda": s["metoda"], "komorka": cell, "zawiera_punkt_karty": True, "punkt_karty_m": x_k.tolist(), "punkt_m": pkt.tolist(),
                        "naglowek_m": hdr.tolist(), "e_naglowek_karta_m": e_hdr, "prog_pozycji_m": 0.1 * h_ot,
                        "d_karta_punkt_m": float(np.linalg.norm(pkt - x_k))}
        x_r = M14.do_ramy(rama, pkt)
        poz[sid]["blad_pozycji_m"] = float(np.linalg.norm(M14.do_siatki(rama, x_r) - Cc[cell]))
        poz[sid]["blad_powrotu_ramy_m"] = float(np.linalg.norm(M14.do_siatki(rama, x_r) - pkt))
        poz[sid]["xyz_rama_m"] = x_r.tolist()
        poz[sid]["status"] = _status(ok and poz[sid]["blad_pozycji_m"] <= poz[sid]["prog_pozycji_m"]
                                     and poz[sid]["blad_powrotu_ramy_m"] <= M14.TOL_RAMY)
    pola = {c: oss.read_foam_scalar_field(P1 / "case" / c / "p") for c in CHWILE_P1}
    dts = float(kl["cfd"]["dt_s"])
    tk = dts * np.arange(1, int(round(0.1 / dts)) + 1)
    rek, spr = [], {}
    for j, sid in enumerate(SONDY):
        cell = poz[sid]["komorka"]
        spr[sid] = sprawdz_wartosci_komorki(cell, sp["t"], sp["v"][:, j], pola)
        rek += rekordy_serii(sid, "wartosc_lokalna", "openfoam_probes", tk, sp["t"], sp["v"][:, j], sp["start"],
                             {"frame_id": "V3-rama-1", "xyz_rama_m": poz[sid]["xyz_rama_m"], "xyz_siatki_m": poz[sid]["punkt_m"],
                              "blad_pozycji_m": poz[sid]["blad_pozycji_m"], "komorka": cell},
                             f"{K153B_RUN}/cfd/P1/case/postProcessing.tar.gz:postProcessing/sondy/{{start}}/p", sha_tar)
    s = B.serie(P1 / "case", 0.0, dts, 0.1, int(kl["cfd"]["time_precision"]))
    V = oss.read_foam_scalar_field(baza / "0" / "V")
    st = cfd.czytaj_strefy(baza)
    bp = pm["boundary"]["panel_y_max"]
    s0, nf = int(bp["startFace"]), int(bp["nFaces"])
    Sf, _ = encje.geometria_scian(pm["points"], pm["faces"][s0:s0 + nf])
    Af = np.linalg.norm(Sf, axis=1)
    own_p = np.asarray(pm["owner"][s0:s0 + nf])
    fo = {"PANEL": ("srednia_powierzchniowa", "panel", "areaAverage(p)", "surfaceFieldValue.dat"),
          **{k: ("srednia_komory", f"{z}_sr", "volAverage(p)", "volFieldValue.dat") for k, z in CH.items()}}
    for sid, (typ, obj, kol, plik) in fo.items():
        t_, v_ = s[obj]["t"], B.kolumna(s, obj, kol)
        if sid == "PANEL":
            wz = {c: float(np.sum(p[own_p] * Af) / np.sum(Af)) for c, p in pola.items()}
            extra = {"plat": "panel_y_max", "A_plat_m2": float(np.sum(Af))}
        else:
            i = np.asarray(st[CH[sid]])
            wz = {c: float(np.sum(p[i] * V[i]) / np.sum(V[i])) for c, p in pola.items()}
            extra = {"region": CH[sid]}
        rr = []
        for c, w in wz.items():
            jj = int(np.argmin(np.abs(t_ - float(c))))
            rr.append({"chwila": c, "fo_Pa": float(v_[jj]), "pola_Pa": w, "roznica_Pa": abs(float(v_[jj]) - w)})
        spr[sid] = {"flaga_T47a": "OK" if all(x["roznica_Pa"] <= TOL_T47_PA for x in rr) else "E_SONDY", "chwile": rr,
                    "max_roznica_Pa": max(x["roznica_Pa"] for x in rr)}
        rek += rekordy_serii(sid, typ, "openfoam_funkcje", tk, t_, v_, ["(seria sklejona)"] * t_.size, extra,
                             f"{K153B_RUN}/cfd/P1/case/postProcessing.tar.gz:postProcessing/{obj}/*/{plik}", sha_tar)
    d1 = B.czytaj(P1)
    th = theta_przyjete(d1)
    kc = KC.wczytaj_csv(R / "scena" / "klapa.csv")
    mt = {round(float(x), 12): float(y) for x, y in zip(th["t"], th["theta"])}
    e_kl = max(abs(mt[round(float(r["t_s"]), 12)] - float(r["theta_rad"])) for r in kc)
    sha_h = sha256_file(P1 / "historia.csv")
    op_th = operator("kat_zawiasu", "historia_M12")
    for t_, v_ in zip(th["t"], th["theta"]):
        rek.append({k: None for k in M14.KOLUMNY} | {
            "sensor_id": "THETA", "typ_obserwacji": "kat_zawiasu", "operator": op_th, "wielkosc": "theta", "jednostka": "rad", "t_s": float(t_),
            "wartosc": float(v_), "flaga": "OK", "nosnik": "historia_M12: historia.csv P1 (kroki przyjęte)",
            "zrodlo": f"{K153B_RUN}/cfd/P1/historia.csv", "zrodlo_sha256": sha_h, "zrodlo_run_id": K153B_RUN})
    return {"rek": rek, "poz": poz, "spr": spr, "fo": fo, "theta": {"e_ksiega": th["e_ksiega"], "e_klapa_csv": e_kl, "n": int(th["t"].size)},
            "sp": sp, "n_krokow": int(tk.size), "p0": zbieznosc.p0_przypadku(baza), "p_ot": float(kb["fluid"]["initial_p_abs_Pa"]),
            "pm": pm, "Cc": Cc, "pola": pola, "karta_pkt": karta_pkt}


def t16_t47(out: Path, root: Path, run_id: str) -> dict:
    """T16 (a, a′, b, c) i T47 (a–c) na P1 K15.3b; zapis sondy.csv, sensor.json, sondy_cisnienia.csv."""
    rv = rekordy_v3(root)
    rek, poz, spr, fo = rv["rek"], rv["poz"], rv["spr"], rv["fo"]
    M14.zapisz_csv(rek, Path(out) / "sondy.csv", run_id)
    p0, p_ot = rv["p0"], rv["p_ot"]
    o_r = f"p − p₀, p₀ = internalField 0/p przypadku bazowego K15.3b = {p0!r} Pa"
    o_g = f"p − p_otoczenia, p_otoczenia = fluid.initial_p_abs_Pa karty B3 = {p_ot!r} Pa"
    with open(Path(out) / "sondy_cisnienia.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("sensor_id;t_s;p_Pa;p_rise_Pa;odniesienie_rise;p_gauge_Pa;odniesienie_gauge\n")
        for r in rek:
            if r["sensor_id"] != "THETA" and r["flaga"] == "OK":
                f.write(f"{r['sensor_id']};{r['t_s']!r};{r['wartosc']!r};{r['wartosc'] - p0!r};{o_r};{r['wartosc'] - p_ot!r};{o_g}\n")
    meta = {"sondy": {sid: poz[sid] | {"operator": operator("wartosc_lokalna", "openfoam_probes"), "typ_obserwacji": "wartosc_lokalna",
                                       "wartosci_pol": spr[sid]} for sid in SONDY},
            "obiekty_funkcyjne": {sid: {"typ_obserwacji": fo[sid][0], "operator": operator(fo[sid][0], "openfoam_funkcje"), "obiekt": fo[sid][1],
                                        "wartosci_pol": spr[sid]} for sid in fo},
            "THETA": {"operator": operator("kat_zawiasu", "historia_M12")} | rv["theta"],
            "rama": {"id": "V3-rama-1", "jednostka": "m", "przeksztalcenie": "tożsamość (karta siatek K15.2b: rama bez przesunięcia i obrotu)"},
            "naglowki_rowne": rv["sp"]["naglowki_rowne"], "n_plikow_sond": rv["sp"]["n_plikow"], "p0_Pa": p0, "p_otoczenia_Pa": p_ot}
    _wjson(Path(out) / "sensor.json", meta)
    flagi: dict = {}
    for r in rek:
        flagi.setdefault(r["sensor_id"], {}).setdefault(r["flaga"], 0)
        flagi[r["sensor_id"]][r["flaga"]] += 1
    nk = rv["n_krokow"]
    b_ok = all(flagi.get(sid) == {"OK": nk} for sid in SONDY)
    pola_ok = all(r.get("typ_obserwacji") and r.get("operator") and r.get("t_s") is not None and r.get("nosnik") and r.get("zrodlo")
                  and r.get("zrodlo_sha256") for r in rek)
    t16 = {"a": {sid: poz[sid]["status"] for sid in SONDY}, "b": {"n_krokow": nk, "flagi": flagi, "status": _status(b_ok)},
           "c": {sid: spr[sid]["flaga_T16c"] for sid in SONDY}, "c_max_wzgl_rozp": {sid: spr[sid]["max_wzgl_rozp"] for sid in SONDY},
           "naglowki_rowne": rv["sp"]["naglowki_rowne"]}
    t16["status"] = _status(all(v == "PASS" for v in t16["a"].values()) and b_ok and all(v == "OK" for v in t16["c"].values())
                            and rv["sp"]["naglowki_rowne"])
    th_ok = rv["theta"]["e_ksiega"] <= TOL_THETA and rv["theta"]["e_klapa_csv"] <= TOL_THETA
    t47 = {"a": {sid: spr[sid]["flaga_T47a"] for sid in list(SONDY) + list(fo)} | {"THETA": "OK" if th_ok else "E_HISTORIA"},
           "a_max_roznica_Pa": {sid: spr[sid]["max_roznica_Pa"] for sid in list(SONDY) + list(fo)},
           "b": {"n_rekordow": len(rek), "wszystkie_pola": bool(pola_ok)}, "c": "sondy_cisnienia.csv"}
    t47["status_ab"] = _status(all(v == "OK" for v in t47["a"].values()) and pola_ok)
    return {"T16": t16, "T47": t47, "rv": rv}


# ======================= serie i metryki T09 (spec. §4.3) =======================
def serie_biegu(case: Path, t0: float, dts: float, t1: float, prec: int = 6) -> dict:
    """Sygnały p_abs (t ściśle rosnący, co Δt): S1–S4 (sondy), PANEL, CH_* (obiekty funkcyjne); p₀ z 0/p przypadku."""
    s = B.serie(case, t0, dts, t1, prec)
    out = {"t": s["sondy"]["t"], "p0": zbieznosc.p0_przypadku(case)}
    for j, sid in enumerate(SONDY):
        out[sid] = s["sondy"]["v"][:, j + 1]
    out["PANEL"] = B.kolumna(s, "panel", "areaAverage(p)")
    for k, z in CH.items():
        out[k] = B.kolumna(s, f"{z}_sr", "volAverage(p)")
    out["_s"] = s
    return out


def metryki(se: dict, W: float, sygnaly=SONDY + ("PANEL",) + tuple(CH)) -> dict:
    """Pik i impuls p_rise = p − p₀ (p₀ z 0/p przypadku) w (0; W] — zbieznosc.pik_impuls."""
    return {sid: zbieznosc.pik_impuls(se["t"], se[sid] - se["p0"], (0.0, W)) for sid in sygnaly}


def pik_mdot(d: dict, t_od: float, t_do: float) -> float:
    K = [r for r in d["ksiega"] if float(r["t_od"]) >= t_od - 1e-12 and float(r["t_do"]) <= t_do + 1e-12]
    return float(max([abs(0.5 * (float(r["mdot_s"]) + float(r["mdot_e"]))) for r in K] + [0.0]))


def zmiana_polkroku(a: float, a_pol: float) -> float:
    if a == 0.0 and a_pol == 0.0:
        return 0.0
    if a == 0.0:
        return math.inf
    return abs(a_pol / a - 1.0)


def piki_nadcisnienia(d: dict, se: dict, t_od: float, t_do: float) -> dict:
    """Pik |ṁ| (½(ṁ_s+ṁ_e) księgi, odcinki w [t_od; t_do]) i piki nadciśnienia p̄ − p₀ przedziałów i panelu w (t_od; t_do]."""
    w = (se["t"] > t_od + 1e-12) & (se["t"] <= t_do + 1e-12)
    out = {"pik_mdot_kg_s": pik_mdot(d, t_od, t_do)}
    for k in ("CH_LUK", "CH_WYL", "PANEL"):
        out[f"pik_nadcisnienia_{k}_Pa"] = float((se[k][w] - se["p0"]).max())
    return out


def polkrok(d_a: dict, se_a: dict, d_b: dict, se_b: dict, t_od: float, t_do: float) -> dict:
    a, b = piki_nadcisnienia(d_a, se_a, t_od, t_do), piki_nadcisnienia(d_b, se_b, t_od, t_do)
    zm = {k: {"krok": a[k], "polkrok": b[k], "zmiana": zmiana_polkroku(a[k], b[k])} for k in a}
    return {"status": _status(all(v["zmiana"] <= LIMIT_POLKROK for v in zm.values())), "okno_s": [t_od, t_do], "piki": zm,
            "limit": LIMIT_POLKROK, "skala": "nadciśnienie p̄ − p₀ (R9)"}


# ======================= kryterium C z poprawką pracy klapy (spec. §5) =======================
def w_od(ksiega: list, V_luk: float):
    """w(t) = ΣW₁_zast(t)/V_łuku: W₁ zastosowane z księgi, część odcinka proporcjonalnie do czasu."""
    to = np.array([float(r["t_od"]) for r in ksiega])
    td = np.array([float(r["t_do"]) for r in ksiega])
    W1 = np.array([float(r["W1_zast_J"]) for r in ksiega])

    def f(tq):
        tq = np.atleast_1d(np.asarray(tq, float))
        fr = np.clip((tq[:, None] - to[None, :]) / (td - to)[None, :], 0.0, 1.0)
        return (fr * W1[None, :]).sum(1) / V_luk
    return f


def poprawka_C(T, p, w, kappa: float):
    """Odbiór energii w przy stałej V przesuwa ΔT_viol o −κ·w·T/p (1. rząd); poprawka = +κ·w·T/p (R4)."""
    return kappa * np.asarray(w, float) * np.asarray(T, float) / np.asarray(p, float)


def komorki_C(chdir: Path, n: int, st: dict, Cc: np.ndarray, cf: np.ndarray, w: float, kap: float, T0: float, p0: float) -> dict:
    """Kryterium C w komórkach przedziałów obudowy w chwili zapisu; poprawka tylko w przedziale łuku; zasięg komórek < −1 K."""
    p, T = oss.read_foam_scalar_field(Path(chdir) / "p"), oss.read_foam_scalar_field(Path(chdir) / "T")
    if p.size != n or T.size != n:
        raise K153cError("E_POLE", f"{chdir}: pole {p.size}/{T.size} wartości ≠ {n} komórek siatki")
    out = {}
    for z in A.OBUDOWA:
        i = np.asarray(st[z])
        dk = (T - T0 * (p / p0) ** kap)[i] + (poprawka_C(T, p, w, kap)[i] if z == "przedzial_luku" else 0.0)
        zim = i[dk < PROG_C]
        odl = np.sqrt(((Cc[zim][:, None, :] - cf[None, :, :]) ** 2).sum(-1)).min(1) if zim.size else np.zeros(0)
        out[z] = {"min_K": float(dk.min()), "n_ponizej": int(zim.size), "n_komorek": int(i.size), "w_J_m3": w if z == "przedzial_luku" else 0.0,
                  "max_odl_od_klapy_m": float(odl.max()) if odl.size else None}
    return out


def kryterium_C_biegu(bdir: Path, baza: Path, se: dict, W: float, t_start: float) -> dict:
    """Seria (min T, min p przedziału, co krok) i komórki (chwile pól co 10 ms w (t_start; W]) z poprawką pracy klapy."""
    g = k08_4a.gaz(baza)
    kap, T0, p0 = g["kappa"], g["T0_K"], g["p0_Pa"]
    d = B.czytaj(bdir)
    V_luk = float(d["bieg"]["uklad"]["V_m3"]["przedzial_luku"])
    wf = w_od(d["ksiega"], V_luk)
    s = se["_s"]
    wy: dict = {"seria": {}, "komorki": {}}
    for z in A.OBUDOWA:
        t = s[f"{z}_min"]["t"]
        pm_, Tm = B.kolumna(s, f"{z}_min", "min(p)"), B.kolumna(s, f"{z}_min", "min(T)")
        dv = Tm - T0 * (pm_ / p0) ** kap
        dk = dv + (poprawka_C(Tm, pm_, wf(t), kap) if z == "przedzial_luku" else 0.0)
        m = t <= W + 1e-12
        i = int(np.argmin(dk[m]))
        wy["seria"][z] = {"min_K": float(dk[m][i]), "t_min_s": float(t[m][i]), "min_bez_poprawki_K": float(dv[m].min()),
                          "n_ponizej": int((dk[m] < PROG_C).sum())}
    case = Path(bdir) / "case"
    st = cfd.czytaj_strefy(baza)
    pmh = encje.czytaj_polymesh(baza)
    n = int(pmh["n_cells"])
    Cc = M14.srodki_komorek(baza, n)
    b = pmh["boundary"]["klapa_luk"]
    s0, nf = int(b["startFace"]), int(b["nFaces"])
    _, cf = encje.geometria_scian(pmh["points"], pmh["faces"][s0:s0 + nf])
    for c in sorted([x.name for x in case.iterdir() if x.is_dir() and re.fullmatch(r"[0-9.]+", x.name) and x.name != "0"], key=float):
        tc = float(c)
        if t_start + 1e-12 < tc <= W + 1e-12 and _calk(tc / 0.01) is not None:
            wy["komorki"][c] = komorki_C(case / c, n, st, Cc, cf, float(wf(tc)[0]), kap, T0, p0)
    ok = all(v["min_K"] >= PROG_C for v in wy["seria"].values()) and all(v[z]["min_K"] >= PROG_C for v in wy["komorki"].values() for z in v)
    wy |= {"status": _status(ok), "prog_K": PROG_C, "V_luku_m3": V_luk, "n_chwil_pol": len(wy["komorki"])}
    return wy


# ======================= ważność biegów, T09, U95 (spec. §4.3–4.4) =======================
def waznosc(kc: dict, kc_B: dict, pk: dict, pk_B: dict | None, polkroki: list) -> tuple[dict, dict]:
    """Bieg osi ważny dla T09, gdy spełnia kryterium C (§5) i półkrok (§6); powody nieważności."""
    pow_: dict = {r: [] for r in ("B",) + GLOWNE}
    for r in GLOWNE:
        if kc[r]["status"] != "PASS":
            pow_[r].append("kryterium C")
    if kc_B["status"] != "PASS":
        pow_["B"].append("kryterium C (P1)")
    if pk_B is not None and pk_B["status"] != "PASS":
        pow_["B"].append("półkrok P1→P2")
    for a, b in polkroki:
        r = b if a == "B" else a
        if pk[f"{a}->{b}"]["status"] != "PASS":
            pow_[r].append(f"półkrok {a}->{b}")
        if b in POLKROKI and kc[b]["status"] != "PASS":
            pow_[a].append(f"kryterium C biegu {b}")
    return {r: not v for r, v in pow_.items()}, pow_


def ocena_T09(oceny: dict, wazne: dict, osie: dict) -> dict:
    """oceny[(oś, sygnał, metryka)] = werdykt reguły; bieg osi nieważny → BLOCKED; werdykt jak k06_8.ocena_t09."""
    wy = {}
    for (os_, sid, met), w in oceny.items():
        niewazne = [r for r in osie[os_] if not wazne.get(r, False)]
        wy[f"{os_}|{sid}|{met}"] = {"regula": w, "niewazne": niewazne, "werdykt": "BLOCKED" if niewazne else w}
    return {"oceny": wy, "werdykt": k06_8.ocena_t09([v["werdykt"] for v in wy.values()])}


def t09(M: dict, przypadki: dict, kt: dict, dtc: dict) -> dict:
    """Reguła T09 (k06_8.ocena_osi_sondy: spójność osi z plików przypadków, r, zbieznosc.ocena_osi) dla sygnałów T09; Δt_c z ksiąg:
    oś h — równe, oś czasu — w proporcji Δt. Niespójność osi (E_OS) → BLOCKED wszystkich ocen osi."""
    osie = kt["osie"]
    oc, szcz, info = {}, {}, {}
    for os_, lim in (("h", LIMIT_H), ("czas", LIMIT_CZAS)):
        rr = osie[os_]
        pp = [(r, przypadki[r]) for r in rr]
        d = [dtc[r] for r in rr]
        e_os = None
        if os_ == "h" and len(set(d)) != 1:
            e_os = f"oś h: różne Δt_c {d}"
        if os_ == "czas":
            dts = [zbieznosc.dt_przypadku(c) for _, c in pp]
            if any(abs(d[i] / d[i + 1] - dts[i] / dts[i + 1]) > 1e-12 for i in range(2)):
                e_os = f"oś czasu: Δt_c {d} nie w proporcji Δt {dts}"
        for sid in kt["sygnaly_T09"]:
            try:
                if e_os:
                    raise k06_8.K068Error("E_OS", e_os)
                o = k06_8.ocena_osi_sondy(OS_K068[os_], pp, M, sid, lim)
            except k06_8.K068Error as e:
                o = {"blad": str(e), "kod": e.kod, "pik": {"werdykt": "BLOCKED", "kod": e.kod}, "impuls": {"werdykt": "BLOCKED", "kod": e.kod}}
            szcz[f"{os_}|{sid}"] = o
            for met in ("pik", "impuls"):
                oc[(os_, sid, met)] = o[met]["werdykt"]
        o0 = szcz[f"{os_}|{kt['sygnaly_T09'][0]}"]
        r = [o0.get("r21", 2.0), o0.get("r32", 2.0)]
        for sid in list(kt["sygnaly_informacyjne"]) + ["MDOT"]:
            try:
                f = [M[b][sid]["pik_Pa"] for b in rr]
                info[f"{os_}|{sid}|pik"] = zbieznosc.ocena_osi(f, lim, r[0], r[1]) | {"uwaga": "informacyjnie"}
            except (ZeroDivisionError, ValueError, KeyError) as e:
                info[f"{os_}|{sid}|pik"] = {"blad": repr(e), "uwaga": "informacyjnie"}
    return {"oceny": oc, "szczegoly": szcz, "informacyjnie": info}


def u95_skladnikow(c) -> dict:
    """U95 = kwantyl MC_Q z |X_h + X_t|, X_i ~ U(−c_i; c_i), N = MC_N, ziarno MC_ZIARNO (k06_8.u95_mc)."""
    return k06_8.u95_mc(c, MC_N, MC_ZIARNO, MC_Q)


def u95(se: dict, M: dict, kt: dict, W: float, werdykt_T09: str) -> dict:
    wy = {}
    for sid in kt["sygnaly_T09"]:
        e = {}
        for met, kk in (("pik", "pik_Pa"), ("impuls", "impuls_Pa_s")):
            b = M["B"][sid][kk]
            c = [abs(M["H3"][sid][kk] - b) / b, abs(M["T3"][sid][kk] - b) / b]
            e[met] = u95_skladnikow(c) | {"c_h": c[0], "c_czas": c[1], "wartosc_B": b}
        fB = se["B"][sid] - se["B"]["p0"]
        c = [k06_8.przesuniecie(se[r]["t"], se[r][sid] - se[r]["p0"], se["B"]["t"], fB, (0.0, W)) for r in ("H3", "T3")]
        wB = (se["B"]["t"] > 0) & (se["B"]["t"] <= W + 1e-12)
        e["krzywa"] = u95_skladnikow(c) | {"c_h": c[0], "c_czas": c[1], "zakres_B_Pa": float(fB[wB].max() - fB[wB].min())}
        for v in e.values():
            v["adnotacja"] = None if werdykt_T09 == "PASS" else f"T09 {werdykt_T09}: składniki liczone mimo braku PASS (spec. §4.4)"
        wy[sid] = e
    return wy


# ======================= przypadki błędne oceny (spec. §8 z uzupełnieniem) =======================
def przypadki_bledne_O(out: Path, root: Path, se_B: dict, W: float, cs: Path, rv: dict) -> dict:
    X = Path(out) / "X"
    X.mkdir(parents=True, exist_ok=True)
    R = Path(root) / "runs" / K153B_RUN
    baza, P1 = R / "cfd" / "baza" / "case", R / "cfd" / "P1"
    wy = {}

    def zap(nm, ocz, f, zwraca_kod=False):
        try:
            r = f()
            if zwraca_kod:
                wy[nm] = {"kod": r, "oczekiwany": ocz, "status": _status(r == ocz)}
            else:
                wy[nm] = {"kod": None, "oczekiwany": ocz, "status": "FAIL", "powod": "brak odmowy", "wynik": str(r)[:200]}
        except BLEDY as e:
            wy[nm] = {"kod": e.kod, "oczekiwany": ocz, "status": _status(e.kod == ocz), "komunikat": str(e)[:300]}

    pm, Cc, sp = rv["pm"], rv["Cc"], rv["sp"]
    x4 = np.asarray(rv["karta_pkt"]["S4_otoczenie"], float)

    def xo1():
        from . import fala
        c = fala.komorka_sondy(baza, x4)["komorka"]
        w = sprawdz_wartosci_komorki(c, sp["t"], sp["v"][:, 3], rv["pola"])
        wy["XO1_szczegoly"] = {"komorka_najblizszego_srodka": c, "komorka_zawierajaca": rv["poz"]["S4_otoczenie"]["komorka"],
                               "max_roznica_Pa": w["max_roznica_Pa"], "flaga_T16c": w["flaga_T16c"]}
        return w["flaga_T47a"]
    zap("XO1", "E_SONDY", xo1, zwraca_kod=True)
    zap("XO2", "E_SONDA_POZA_DOMENA", lambda: komorka_zawierajaca(pm, Cc, [x4[0], x4[1], 9.0]))
    zap("XO3", "E_TYP_OBSERWACJI", lambda: operator("wartosc_lokalna", "zerod_serie"))

    def xo4():
        k = int(np.argmin(np.abs(sp["t"] - 0.0251)))
        t_, v_ = np.delete(sp["t"], k), np.delete(sp["v"][:, 0], k)
        tk = 1e-5 * np.arange(1, 10001)
        r = rekordy_serii("S1_wyl", "wartosc_lokalna", "openfoam_probes", tk, t_, v_, ["XO4"] * t_.size, {}, "XO4", "-")
        zle = [x for x in r if x["flaga"] != "OK"]
        return zle[0]["flaga"] if len(zle) == 1 and abs(zle[0]["t_s"] - 0.0251) <= 1e-12 else f"{len(zle)} flag"
    zap("XO4", "E_BRAK_PROBKI", xo4, zwraca_kod=True)

    def xo5():
        d = B.czytaj(P1)
        r = next(k for k in d["ksiega"] if int(k["iteracje"]) >= 2)
        g = K102.proba_przyjeta(d["iteracje"], r)
        return theta_z_iteracji(d["iteracje"], g[-2], d["ksiega"])
    zap("XO5", "E_HISTORIA_NIEPRZYJETA", xo5)
    zap("XO6", "E_NIEUPORZADKOWANA", lambda: zbieznosc.ocena_osi([100.0, 100.5, 102.0], LIMIT_H, 1.4, 1.4)["kod"], zwraca_kod=True)
    zap("XO7", "E_SKLADNIK", lambda: u95_skladnikow([float("nan"), 0.01]))
    m = se_B["t"] <= W + 1e-12
    zap("XO8", "E_OKNO", lambda: zbieznosc.pik_impuls(se_B["t"][m], (se_B["S1_wyl"] - se_B["p0"])[m], (0.0, W + 0.01)))

    def xo9():
        st = cfd.czytaj_strefy(baza)
        b = pm["boundary"]["klapa_luk"]
        _, cf = encje.geometria_scian(pm["points"], pm["faces"][int(b["startFace"]):int(b["startFace"]) + int(b["nFaces"])])
        ch = min((x for x in (Path(cs) / "cfd" / "H1" / "case").iterdir() if x.is_dir() and x.name != "0" and re.fullmatch(r"[0-9.]+", x.name)),
                 key=lambda x: float(x.name))
        g = k08_4a.gaz(baza)
        return komorki_C(ch, int(pm["n_cells"]), st, Cc, cf, 0.0, g["kappa"], g["T0_K"], g["p0_Pa"])
    zap("XO9", "E_POLE", xo9)
    _wjson(X / "X.json", wy)
    ids = [f"XO{i}" for i in range(1, 10)]
    return {"status": _status(all(wy[i]["status"] == "PASS" for i in ids)), "n_ok": sum(wy[i]["status"] == "PASS" for i in ids), "n": len(ids),
            "przypadki": wy}


# ======================= przebieg K15.3c (ocena) =======================
def pliki_K153b_uzyte(W: float) -> list[str]:
    """Pliki K15.3b czytane przez ocenę (O1: SHA = pliki_sha256 K15.3b)."""
    f = [f"cfd/P1/case/{c}/p" for c in CHWILE_P1] + [f"cfd/P1/case/{c}/T" for c in CHWILE_P1 if float(c) <= W + 1e-12]
    f += [f"{x}/{n}" for x in ("cfd/P1", "cfd/P2") for n in ("ksiega.csv", "historia.csv", "iteracje.csv", "bieg.json", "wejscia.jsonl")]
    f += [f"{x}/case/{n}" for x in ("cfd/P1", "cfd/P2") for n in ("postProcessing.tar.gz", "0/p", "0/V", "system/controlDict",
                                                                    "constant/polyMesh/owner")]
    f += [f"cfd/baza/case/0/{n}" for n in ("C", "V", "p", "T")] + [f"cfd/baza/case/constant/polyMesh/{n}" for n in encje.PLIKI_POLYMESH]
    return f + ["cfd/baza/przygotowanie.json", "scena/klapa.csv"]


def run_ocena(runs: Path, cs_run: str, run_id: str | None = None, root: Path = ROOT) -> Path:
    root = Path(root)
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"K15.3c-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    cs = Path(runs) / cs_run
    rs = _json(cs / "results.json")
    kt = wczytaj_karte_T09(root)
    kl, kb, zaw = B.wczytaj_karty(root)
    wej = [KARTA_T09_REL, SPEC_REL, SPEC_UZ_REL, SPEC_WSP_REL, SPEC_B_REL, B.KARTA_KLAPY_REL, kl["wejscia"]["karta_B3"]["plik"],
           kl["wejscia"]["karta_zawiasu"]["plik"], kt["wejscia"]["karta_siatek"]["plik"], kb["wejscia"]["karta_demo"]["plik"],
           f"runs/{K153B_RUN}/results.json", _rel(cs / "results.json", root)]
    sha_przed = {r: sha256_file(root / r) for r in wej}
    import scipy
    W = float(rs["okno_s"])
    res = {"run_id": run_id, "stage": "K15", "increment": "K15.3c ocena: T16, T47 (P1 K15.3b), T09 i U95 dyskretyzacji (K15.3cs)",
           "rodzaj": rs["rodzaj"], "etykieta": B.ETYKIETA, "okno_s": W, "K15_3cs": cs_run, "started": t0.isoformat(), "code_sha256": kod,
           "env": env_versions() | {"scipy": scipy.__version__}, "spec": {"file": SPEC_REL, "sha256": sha_przed[SPEC_REL]},
           "wejscia_sha256": sha_przed, "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k15_3c"] + sys.argv[1:]),
           "kontrole": {}}
    K = res["kontrole"]
    # O1: wejścia
    k1 = kontrola_wejsc(root)
    R = root / "runs" / K153B_RUN
    pin = _json(R / "results.json")["pliki_sha256"]
    uzyte = pliki_K153b_uzyte(W)
    zle_b = [f for f in uzyte if pin.get(f) is None or pin[f] != sha256_file(R / f)]
    f_tp = "cfd/baza/case/constant/thermophysicalProperties"
    tp_ok = sha256_file(R / f_tp) == rs["pliki_sha256"].get("cfd/baza_H1/case/constant/thermophysicalProperties")
    Cb = M14.srodki_komorek(R / "cfd" / "baza" / "case", int(oss.read_foam_scalar_field(R / "cfd/baza/case/0/V").size))
    Cxyz = np.column_stack([oss.read_foam_scalar_field(R / "cfd/baza/case/0" / f"C{k}") for k in "xyz"])
    cxyz_ok = Cxyz.shape == Cb.shape and float(np.max(np.abs(Cxyz - Cb))) == 0.0
    zle_s = [f for f, s in rs["pliki_sha256"].items() if not (cs / f).exists() or sha256_file(cs / f) != s]
    t_cs = dt.datetime.fromisoformat(rs["finished"])
    st_cs = _index(cs_run, root)
    odebr = st_cs == "ODEBRANY_TECH" if rs["rodzaj"] == "TECH" else True
    o1_ok = (k1["status"] == "PASS" and not zle_b and tp_ok and cxyz_ok and not zle_s and rs.get("S") == "PASS" and t0 > t_cs and odebr
             and all(rs["kontrole"][c]["status"] in ("PASS", "ZAPIS") for c in ("S1", "S2", "S3", "S4", "S5", "S6", "S7")))
    # O2, O3 (a–c): T16, T47
    tt = t16_t47(out, root, run_id)
    K["O2"] = tt["T16"]
    # serie
    P = rs["parametry_biegow"]
    prec = int(kl["cfd"]["time_precision"])
    se = {"B": serie_biegu(R / "cfd" / "P1" / "case", 0.0, P["B"]["dt_s"], 0.1, prec)}
    dd = {"B": B.czytaj(R / "cfd" / "P1")}
    ts = {"B": 0.0}
    for r in KOLEJNOSC:
        ts[r] = int(rs["biegi"][r]["start"]["i"]) * P[r]["dt_s"]
        se[r] = serie_biegu(cs / "cfd" / r / "case", ts[r], P[r]["dt_s"], W, prec)
        dd[r] = B.czytaj(cs / "cfd" / r)
    d_P2 = B.czytaj(R / "cfd" / "P2")
    t_p2 = int(d_P2["bieg"]["start"]["i"]) * P["B"]["dt_s"]
    se["P2"] = serie_biegu(R / "cfd" / "P2" / "case", t_p2, P["B"]["dt_s"], 0.1, prec)
    dd["P2"] = d_P2
    # O4: kryterium C
    bazy = {r: cs / "cfd" / f"baza_{r if r in GLOWNE else P[r]['bazowy']}" / "case" for r in KOLEJNOSC}
    kc = {r: kryterium_C_biegu(cs / "cfd" / r, bazy[r], se[r], W, ts[r]) for r in KOLEJNOSC}
    kc_B = kryterium_C_biegu(R / "cfd" / "P1", R / "cfd" / "baza" / "case", se["B"], W, 0.0)
    K["O4"] = {"status": _status(all(v["status"] == "PASS" for v in kc.values())), "biegi": kc, "B_informacyjnie": kc_B}
    # O5: półkrok
    pk = {f"{a}->{b}": polkrok(dd[a], se[a], dd[b], se[b], ts[b] if b in POLKROKI else 0.0, W) for a, b in kt["polkroki"]}
    pk_B = polkrok(dd["B"], se["B"], dd["P2"], se["P2"], t_p2, W) if W > t_p2 + 1e-12 else None
    pk_B100 = polkrok(dd["B"], se["B"], dd["P2"], se["P2"], t_p2, 0.1)
    K["O5"] = {"status": _status(all(v["status"] == "PASS" for v in pk.values()) and (pk_B is None or pk_B["status"] == "PASS")),
               "pary": pk, "P1_P2": pk_B, "P1_P2_do_0_1_informacyjnie": pk_B100}
    # O6, O7: T09
    wazne, powody = waznosc(kc, kc_B, pk, pk_B, kt["polkroki"])
    M = {r: metryki(se[r], W) for r in ("B",) + GLOWNE}
    for r in ("B",) + GLOWNE:
        M[r]["MDOT"] = {"pik_Pa": pik_mdot(dd[r], 0.0, W), "jednostka": "kg/s"}
    przypadki = {"B": R / "cfd" / "P1" / "case"} | {r: cs / "cfd" / r / "case" for r in GLOWNE}
    dtc = {r: float(dd[r]["ksiega"][0]["dt"]) for r in ("B",) + GLOWNE}
    tw = t09(M, przypadki, kt, dtc)
    ot = ocena_T09(tw["oceny"], wazne, kt["osie"])
    K["O6"] = {"status": k06_8.ocena_t09([v["werdykt"] for k, v in ot["oceny"].items() if k.startswith("h|")]), "limit": LIMIT_H}
    K["O7"] = {"status": k06_8.ocena_t09([v["werdykt"] for k, v in ot["oceny"].items() if k.startswith("czas|")]), "limit": LIMIT_CZAS}
    res["T09"] = {"werdykt": ot["werdykt"], "oceny": ot["oceny"], "reguly": tw["szczegoly"], "wazne": wazne, "powody_niewaznosci": powody,
                  "informacyjnie": tw["informacyjnie"], "metryki": M, "dt_c_s": dtc}
    _metryki_csv(out, M)
    # O8: U95
    U = u95(se, M, kt, W, ot["werdykt"])
    U2 = u95(se, M, kt, W, ot["werdykt"])
    o8 = all(np.isfinite(U[s][m][k]) and U[s][m][k] >= 0 and abs(U[s][m][k] - U2[s][m][k]) <= 1e-12
             for s in U for m in U[s] for k in ("U95", "c_h", "c_czas"))
    K["O8"] = {"status": _status(o8 and len(U) == 4 and all(len(v) == 3 for v in U.values())), "U95": U}
    # O9: drugi parser
    K["O9"] = metryki_drugim_parserem(M, U, cs, R, W, kt)
    # O10 i O3 (d)
    K["O10"] = przypadki_bledne_O(out, root, se["B"], W, cs, tt["rv"])
    d_ok = all(K["O10"]["przypadki"][f"XO{i}"]["status"] == "PASS" for i in range(1, 6))
    K["O3"] = {k: v for k, v in tt["T47"].items() if k != "status_ab"} | {"d": _status(d_ok),
                                                                           "status": _status(tt["T47"]["status_ab"] == "PASS" and d_ok)}
    # O11: scena
    K["O11"] = scena(out, se, U, W)
    try:
        _plot(out, se, U, W, kt, res)
        K["O11"]["obraz"] = {"plik": "K15_3c.png", "sha256": sha256_file(out / "K15_3c.png")}
    except Exception as e:  # noqa: BLE001 — obraz jest częścią O11
        K["O11"]["obraz"] = {"blad": repr(e)}
        K["O11"]["status"] = "FAIL"
    sha_po = {r: sha256_file(root / r) for r in wej}
    res["wejscia_po"] = {"zgodne": sha_po == sha_przed, "zmienione": sorted(r for r in wej if sha_po[r] != sha_przed[r])}
    K["O1"] = {"status": _status(o1_ok and res["wejscia_po"]["zgodne"]), "wejscia": k1, "pliki_K15_3b_niezgodne": zle_b,
               "thermophysicalProperties_P1_rowne_K15_3cs": tp_ok, "Cxyz_rowne_0C": cxyz_ok, "pliki_K15_3cs_niezgodne": zle_s,
               "K15_3cs_S": rs.get("S"), "K15_3cs_INDEX": st_cs, "K15_3cs_rodzaj": rs["rodzaj"], "K15_3cs_koniec": rs["finished"],
               "start_oceny": t0.isoformat()}
    res["T16"] = _status(K["O1"]["status"] == "PASS" and K["O2"]["status"] == "PASS")
    res["T47"] = _status(K["O1"]["status"] == "PASS" and K["O3"]["status"] == "PASS" and K["O10"]["status"] == "PASS")
    wiarygodny = all(K[c]["status"] == "PASS" for c in ("O1", "O8", "O9", "O11"))
    res["T09_wiersz"] = ot["werdykt"] if wiarygodny else "FAIL"
    res["pliki_sha256"] = pliki_sha(out)
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    _wjson(out / "results.json", res)
    return out


def _metryki_csv(out: Path, M: dict) -> None:
    d = Path(out) / "t09"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "metryki.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("bieg,sygnal,pik,t_piku_s,impuls_Pa_s,jednostka_piku\n")
        for r, m in M.items():
            for sid, v in m.items():
                f.write(f"{r},{sid},{v['pik_Pa']!r},{v.get('t_piku_s')!r},{v.get('impuls_Pa_s')!r},{v.get('jednostka', 'Pa')}\n")


def _seria_surowa(case: Path, obj: str, plik: str, kol: int) -> tuple[np.ndarray, np.ndarray]:
    """Drugi parser (O9): np.loadtxt każdego katalogu startu z archiwum, sklejenie po chwili startu."""
    bloki = []
    with tarfile.open(Path(case) / "postProcessing.tar.gz", "r:gz") as tf:
        for m in tf.getmembers():
            cz = m.name.split("/")
            if m.isfile() and len(cz) == 4 and cz[1] == obj and cz[3] == plik:
                bloki.append((float(cz[2]), np.loadtxt(tf.extractfile(m), comments="#", ndmin=2)))
    bloki.sort(key=lambda x: x[0])
    a = np.vstack([b for _, b in bloki])
    return a[:, 0], a[:, kol]


def metryki_drugim_parserem(M: dict, U: dict, cs: Path, R: Path, W: float, kt: dict) -> dict:
    """O9: pik i impuls sygnałów T09 (S1–S3 z plików sond, PANEL z surfaceFieldValue.dat) i ρ (H3, T3 wobec B) z surowych plików
    drugim parserem = wyniki (≤ 10⁻⁹ wzgl.)."""
    zle, n = [], 0
    fz: dict = {}
    for r, case in [("B", R / "cfd" / "P1" / "case")] + [(r, cs / "cfd" / r / "case") for r in GLOWNE]:
        p0 = float(re.search(r"internalField\s+uniform\s+([^;\s]+)", (case / "0" / "p").read_text(encoding="utf-8")).group(1))
        fz[r] = {}
        for sid in kt["sygnaly_T09"]:
            t, v = _seria_surowa(case, "panel", "surfaceFieldValue.dat", 1) if sid == "PANEL" else \
                _seria_surowa(case, "sondy", "p", 1 + SONDY.index(sid))
            fz[r][sid] = (t, v - p0)
            w = (t > 0) & (t <= W + 1e-9)
            y = v[w] - p0
            tc = np.concatenate([[0.0], t[w]])
            yc = np.concatenate([[0.0], np.maximum(y, 0.0)])
            for nm, x1, x2 in (("pik", float(y.max()), M[r][sid]["pik_Pa"]),
                               ("impuls", float(np.sum(0.5 * (yc[1:] + yc[:-1]) * np.diff(tc))), M[r][sid]["impuls_Pa_s"])):
                n += 1
                if abs(x1 - x2) > TOL_O9 * abs(x2):
                    zle.append({"bieg": r, "sygnal": sid, "metryka": nm, "parser2": x1, "wynik": x2})
    for sid in kt["sygnaly_T09"]:
        tB, fB = fz["B"][sid]
        wB = (tB > 0) & (tB <= W + 1e-9)
        for r, kl_ in (("H3", "c_h"), ("T3", "c_czas")):
            ta, fa = fz[r][sid]
            idx = {round(float(x), 9): i for i, x in enumerate(ta)}
            k = np.array([idx[round(float(x), 9)] for x in tB[wB]])
            rho = float(np.sqrt(np.mean((fa[k] - fB[wB]) ** 2)) / (fB[wB].max() - fB[wB].min()))
            n += 1
            if abs(rho - U[sid]["krzywa"][kl_]) > TOL_O9 * abs(U[sid]["krzywa"][kl_]):
                zle.append({"bieg": r, "sygnal": sid, "metryka": "rho", "parser2": rho, "wynik": U[sid]["krzywa"][kl_]})
    return {"status": _status(not zle), "n_porownan": n, "niezgodne": zle, "tolerancja_wzgl": TOL_O9}


def scena(out: Path, se: dict, U: dict, W: float) -> dict:
    S = Path(out) / "scena"
    S.mkdir(parents=True, exist_ok=True)
    pliki, ok = {}, True
    kol = list(SONDY) + ["PANEL"] + list(CH)
    for r in ("B",) + GLOWNE:
        s = se[r]
        w = (s["t"] > 0) & (s["t"] <= W + 1e-12)
        a = np.column_stack([s["t"][w]] + [s[k][w] - s["p0"] for k in kol])
        ok = ok and bool(np.all(np.isfinite(a))) and a.shape[0] == int(round(W / float(s["t"][1] - s["t"][0])))
        f = S / f"t09_{r}.csv"
        np.savetxt(f, a, delimiter=",", header="t_s," + ",".join(f"{k}_rise_Pa" for k in kol), comments="", fmt="%.17g")
        pliki[f.name] = sha256_file(f)
    f = S / "u95_dyskretyzacji.csv"
    with open(f, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("sygnal,metryka,c_h,c_czas,U95,suma_liniowa,rss_2sigma\n")
        for sid, e in U.items():
            for m, v in e.items():
                fh.write(f"{sid},{m},{v['c_h']!r},{v['c_czas']!r},{v['U95']!r},{v['suma_liniowa']!r},{v['rss_2sigma']!r}\n")
    pliki[f.name] = sha256_file(f)
    return {"status": _status(ok), "pliki": pliki, "okno_s": W}


def _plot(out: Path, se: dict, U: dict, W: float, kt: dict, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sy = kt["sygnaly_T09"]
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)
    kol = {"H1": "#9aa5b1", "B": "#111111", "H3": "#1f77b4", "T1": "#d8a657", "T3": "#c0392b"}
    opis = {"H1": "h 0,113 m", "B": "P1 K15.3b (h 0,08 m, Δt 10 µs)", "H3": "h 0,057 m", "T1": "Δt 20 µs, Δt_c 0,4 ms",
            "T3": "Δt 5 µs, Δt_c 0,1 ms"}
    o = res["T09"]["oceny"]
    for a_, sid in zip(ax.ravel(), sy):
        for r in ("H1", "T1", "T3", "H3", "B"):
            s = se[r]
            w = (s["t"] > 0) & (s["t"] <= W + 1e-12)
            a_.plot(s["t"][w] * 1e3, (s[sid][w] - s["p0"]) / 1e3, color=kol[r], lw=2.0 if r == "B" else 1.0, label=opis[r],
                    zorder=5 if r == "B" else 3)
        s = se["B"]
        w = (s["t"] > 0) & (s["t"] <= W + 1e-12)
        f = (s[sid][w] - s["p0"]) / 1e3
        u = U[sid]["krzywa"]["U95"] * U[sid]["krzywa"]["zakres_B_Pa"] / 1e3
        a_.fill_between(s["t"][w] * 1e3, f - u, f + u, color="#111111", alpha=0.15, lw=0,
                        label=f"P1 ± U95 krzywej ({U[sid]['krzywa']['U95'] * 100:.2f}% zakresu)")
        a_.set_title(f"{sid}: U95 piku {U[sid]['pik']['U95'] * 100:.2f}%, impulsu {U[sid]['impuls']['U95'] * 100:.2f}%\n"
                     f"T09 oś h {o[f'h|{sid}|pik']['werdykt']}/{o[f'h|{sid}|impuls']['werdykt']}, "
                     f"oś czasu {o[f'czas|{sid}|pik']['werdykt']}/{o[f'czas|{sid}|impuls']['werdykt']} (pik/impuls)", fontsize=9)
        a_.set_ylabel("nadciśnienie p − p₀ [kPa]")
        a_.grid(alpha=0.3)
    for a_ in ax[1]:
        a_.set_xlabel("t [ms]")
    ax[0][0].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"K15.3c: zbieżność sond V3 (okno 0–{W * 1e3:.0f} ms; {res['rodzaj']}); T09 {res['T09']['werdykt']}. "
                 "Pokaz techniczny na geometrii demo, bez pomiaru V3.", fontsize=10)
    fig.tight_layout()
    fig.savefig(Path(out) / "K15_3c.png", dpi=130)
    plt.close(fig)


# ======================= CLI =======================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="arcflash.k15_3c")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("biegi")
    a1.add_argument("--runs", default=str(ROOT / "runs"))
    a1.add_argument("--roboczy", action="store_true")
    a2 = sub.add_parser("ocena")
    a2.add_argument("--runs", default=str(ROOT / "runs"))
    a2.add_argument("--cs", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "biegi":
        out = run_biegi(Path(a.runs), roboczy=a.roboczy)
        r = _json(out / "results.json")
        print(out.name, "S:", r["S"], {k: v["status"] for k, v in r["kontrole"].items()})
    else:
        out = run_ocena(Path(a.runs), a.cs)
        r = _json(out / "results.json")
        print(out.name, "T16", r["T16"], "T47", r["T47"], "T09", r["T09_wiersz"], {k: v["status"] for k, v in r["kontrole"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
