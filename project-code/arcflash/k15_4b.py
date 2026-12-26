"""Przebieg K15.4b (B4, część 2) — T09 V3: zbieżność u_max środka panelu po siatce FEA (28×40, 40×56, 56×80 przy Δt 0,1 ms) i po
kroku czasu (0,2 / 0,1 / 0,05 ms na 40×56), wejścia zamrożone (ta sama karta amplitudy bajtowo, materiał, podpory i deck; różni się
tylko siatka albo Δt i INC); H2: e = ΔV_max/V przedziału łuku z biegu sceny K15.4a, U95 = 5%·e (albo (4% + max ε₂₃)·e), reguła
CLAUDE.md. Przypadki błędne XO (sekwencja nieuporządkowana) i XH (ΔV/V 1,2%).

Uruchomienie:  python -X utf8 -m arcflash.k15_4b [--roboczy] [--runs runs]
Specyfikacja: raporty/K15_4_specyfikacja.md §6 (T09, H2), §4 W7 (biegi T09: węzeł środka co przyrost, bez .frd), §7 (etykiety)
i raporty/K15_4_specyfikacja_uzupelnienie_1.md (U1–U3: etykiety E7, E4 w wersji 2, E8; U4: wykonanie K15.4b); karta
inputs/przypadki/V3-DEMO/fea_B4.json (T09, H2, siatki). Wejście: ostatni przebieg K15.4a ODEBRANY* w INDEX (spec. §2).
--roboczy: ten sam kod i ta sama karta, biegi do okno_robocze_s (przebieg roboczy; nie trafia do INDEX).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np

from . import encje, k06_8, k15_2a, zbieznosc
from . import k15_4a as A4
from . import karty_ccx as M13
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

_status, _json, _wjson, _index = A4._status, A4._json, A4._wjson, A4._index

KARTA_REL, SPEC_REL = A4.KARTA_REL, A4.SPEC_REL
SPEC_UZUP_REL = "raporty/K15_4_specyfikacja_uzupelnienie_1.md"
PROG_H2 = 0.01                       # plan: „zmiana objętości przez u przekracza 1%” (spec. §6)
XO_SEKWENCJA = [100.0, 100.5, 102.0]  # spec. §6 XO (wzór K15.3c XO6)
XH_E = 0.012                         # spec. §6 XH
OPIS_H2 = "interpretacja jednokierunkowa wstrzymana"
KOLEJNOSC = ("h1", "h2", "h3", "dt1", "dt3")
ETYKIETA = A4.ETYKIETA
# etykiety dosłownie: E1–E3, E5, E6 ze spec. §7 (jak K15.4a), E4 w wersji 2, E7 i E8 z uzupełnienia 1 (U1–U3)
ETYKIETY = {
    "E1": A4.ETYKIETY["E1"],
    "E2": A4.ETYKIETY["E2"],
    "E3": A4.ETYKIETY["E3"],
    "E4": "Obciążenie jednorodne równe średniej ciśnienia ważonej polem (definicja karty B3). Niejednorodność pola na panelu: "
          "RMS(p − p̄) ≤ 1,12% Δp̄ w 20–60 ms, do 54% Δp̄ w 90–100 ms przy Δp̄ ≤ 8,3% szczytu; wpływ na u_c w 40 i 50 ms: −0,16% "
          "i +0,12% (statyka NLGEOM, DEV).",
    "E5": A4.ETYKIETY["E5"],
    "E6": A4.ETYKIETY["E6"],
    "E7": "Brzeg panelu utwierdzony i nieprzesuwny w płaszczyźnie (rama sztywna; DOF 1–6 na obwodzie). Przy brzegu przesuwnym "
          "w płaszczyźnie ugięcie środka w szczycie obciążenia jest o 77,9% większe (9,28 wobec 5,22 mm), a σ_vM w węzłach o 25,2% "
          "większe (210,7 wobec 168,3 MPa); statyka NLGEOM, siatka DEV 40×56. Rama rzeczywista leży między tymi przypadkami; u_max, "
          "ΔV i σ_vM dotyczą ramy sztywnej (względem podatności ramy są dolnym oszacowaniem).",
    "E8": "σ_vM,max sceny 218,4 MPa w 47 ms, zapas 7,07% do Re = 235 MPa. Zapas odpowiada +11,9% obciążenia; wpływ E1 (do +9% "
          "ciśnień) daje σ ≈ 231 MPa (zapas 1,7%); σ węzłowe rośnie z zagęszczeniem siatki (+6,4% przy 28×40 → 40×56, statyka DEV); "
          "przy brzegu przesuwnym (E7) szacunek ok. 273 MPa > Re. Założenie sprężyste nie jest wykazane z zapasem względem tych wpływów.",
}
# etykiety każdego wykresu (uzupełnienie 1 U4 pkt 4; lekcja R6 recenzji K15.4a: u(t) i ΔV(t) zależą od obciążenia CFD B3)
ETYKIETY_WYKRESOW = {"T09_u_c": ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"),
                     "H2": ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8")}
KOLOR = {**A4.KOLOR, "s3": "#00b894"}   # slot 3 palety referencyjnej (dataviz)
PLIKI_K154A = ("results.json", "ccx/dyn/obciazenie_amp.inp", "ccx/dyn/obciazenie_cload.inp", "ccx/dyn/dyn.dat", "ccx/material.inp",
               "siatki/FEA_S/FEA_S.inp", "obciazenie/FEA_S/obciazenie_cload.inp", "obciazenie/FEA_B/obciazenie_cload.inp")


class K154bError(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


# ======================= wejścia (S1: karta i K15.4a z INDEX) =======================
def przebieg_K154a(root: Path) -> dict:
    """Ostatni wpis K15.4a w INDEX; bramka: status ODEBRANY* (spec. §2: K15.4b wymaga K15.4a ODEBRANY*)."""
    ost = None
    for ln in (Path(root) / "runs" / "INDEX.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            if str(r.get("run_id", "")).startswith("K15.4a-"):
                ost = r
    if ost is None or not str(ost.get("status", "")).startswith("ODEBRANY"):
        raise K154bError("E_WEJSCIE", f"brak przebiegu K15.4a ODEBRANY* w INDEX (ostatni wpis: {ost})")
    return {"run_id": ost["run_id"], "status": ost["status"]}


def wejscia_K154a(rid: str, root: Path) -> dict:
    """SHA plików K15.4a czytanych przez K15.4b wobec pliki_sha256 tego przebiegu; results.json: SHA z pierwszego odczytu."""
    d = Path(root) / "runs" / rid
    r = _json(d / "results.json")
    zle = [p for p in PLIKI_K154A[1:] if sha256_file(d / p) != r["pliki_sha256"].get(p)]
    if zle or r.get("rodzaj") != "TECH":
        raise K154bError("E_WEJSCIE", f"K15.4a {rid}: SHA ≠ pliki_sha256 {zle} albo rodzaj {r.get('rodzaj')} ≠ TECH")
    return {f"runs/{rid}/{p}": sha256_file(d / p) for p in PLIKI_K154A}


def kontrola_wejsc(k: dict, root: Path) -> dict:
    """S1: wejścia karty i pliki przypięte jak K15.4a (`k15_4a.kontrola_wejsc`) oraz bramka i pliki K15.4a."""
    s = A4.kontrola_wejsc(k, root)
    a = przebieg_K154a(root)
    s["bramki_INDEX"]["K15.4a"] = {"run_id": a["run_id"], "status": a["status"], "wymagany": "ODEBRANY*", "zgodny": True}
    s["K15_4a_sha256"] = wejscia_K154a(a["run_id"], root)
    s["status"] = _status(all(v["zgodny"] for v in s["bramki_INDEX"].values()))
    return s


def wejscia_po(S1: dict, root: Path) -> dict:
    pl = {**S1["wejscia_sha256"], **S1["przypiete_sha256"], **S1["czytane_sha256"], **S1["K15_4a_sha256"]}
    zm = sorted(p for p, s in pl.items() if sha256_file(Path(root) / p) != s)
    return {"zgodne": not zm, "zmienione": zm, "n_plikow": len(pl)}


# ======================= poziomy T09 i wejścia zamrożone =======================
def poziomy(k: dict, roboczy: bool) -> dict:
    """Pięć biegów (spec. §6): oś h = siatki karty przy Δt bazowym, oś Δt = kroki karty na siatce osi Δt; poziom bazowy h2 wspólny."""
    t9, dyn = k["T09"], k["dynamika"]
    dt0 = float(dyn["dt_s"])
    t_k = float(k["okno_robocze_s"]) if roboczy else float(dyn["t_konca_s"])
    h, d_ = list(t9["os_h"]), [float(x) for x in t9["os_dt_s"]]
    if len(h) != 3 or len(d_) != 3 or h[1] != t9["siatka_osi_dt"] or d_[1] != dt0 or not d_[0] > d_[1] > d_[2]:
        raise K154bError("E_KARTA", f"T09: poziom bazowy osi h ({h[1]}, {dt0}) ≠ osi Δt ({t9['siatka_osi_dt']}, {d_[1]}) albo kroki {d_} nie maleją")
    P = {f"h{i + 1}": {"siatka": s, "dt_s": dt0} for i, s in enumerate(h)}
    P["dt1"], P["dt3"] = {"siatka": h[1], "dt_s": d_[0]}, {"siatka": h[1], "dt_s": d_[2]}
    for nm, v in P.items():
        v.update(t_k_s=t_k, inc=int(round(t_k / v["dt_s"])), job=f"t09_{nm}")
    return P


def szkielet_decku(tekst: str) -> list[str]:
    """Deck bez danych zależnych od siatki i Δt (węzły NSET, wiersz danych *DYNAMIC, INC kroku) — dla kontroli wejść zamrożonych."""
    out, w_nset, po_dyn = [], False, False
    for ln in tekst.splitlines():
        s = ln.strip()
        if s.startswith("*"):
            w_nset = s.upper().replace(" ", "").startswith("*NSET,")
            po_dyn = s.upper().startswith("*DYNAMIC")
            out.append(re.sub(r"INC=\d+", "INC=<inc>", s))
            continue
        if w_nset:
            continue
        if po_dyn:
            out.append("<dt>, <t_k>")
            po_dyn = False
            continue
        out.append(s)
    return out


def kontrola_zamrozenia(out: Path, P: dict, a_dir: Path) -> dict:
    """S7: karta amplitudy i materiał każdego poziomu bajtowo równe plikom biegu sceny K15.4a; szkielety decków równe; różnią się
    tylko siatka (fea.inp, *CLOAD, węzły NSET) albo Δt i INC."""
    amp, mat = (a_dir / "ccx" / "dyn" / "obciazenie_amp.inp").read_bytes(), (a_dir / "ccx" / "material.inp").read_bytes()
    sz = {nm: szkielet_decku((out / "T09" / nm / f"{v['job']}.inp").read_text(encoding="utf-8")) for nm, v in P.items()}
    r = {nm: {"amp_rowna_K15_4a": (out / "T09" / nm / "obciazenie_amp.inp").read_bytes() == amp,
              "material_rowny_K15_4a": (out / "T09" / nm / "material.inp").read_bytes() == mat,
              "szkielet_rowny_h2": sz[nm] == sz["h2"]} for nm in P}
    return {"status": _status(all(all(v.values()) for v in r.values())), "poziomy": r,
            "amp_sha256": sha256_file(a_dir / "ccx" / "dyn" / "obciazenie_amp.inp"), "material_sha256": sha256_file(a_dir / "ccx" / "material.inp")}


# ======================= siatka FEA_S2 i siły M12 (S6) =======================
def siatka_S2(k: dict, root: Path, out: Path) -> dict:
    """FEA_S2 (56×80): generator W1, eksport M04, para CFD B2 ↔ FEA_S2, M12 pola p₀ + Δp_ref → karta *CLOAD; kontrola sił jak T45
    (ΣF i moment wobec O karty, progi T45)."""
    ks = _json(root / k["wejscia"]["karta_siatek"]["plik"])
    geo = k15_2a.wczytaj_karte(root / ks["karta"], root)
    demo = _json(root / k["wejscia"]["karta_demo"]["plik"])["pola"]["panel"]["wartosc"]
    mapa = _json(root / k["wejscia"]["mapa_encji_K15_2b"]["plik"])
    s = A4.siatka_fea(k, "FEA_S2", geo, ks["rama"], mapa["eksporty"]["CFD"], ks["para_panelu"], out / "siatki" / "FEA_S2")
    A_demo = (demo["x_do_m"] - demo["x_od_m"]) * (demo["z_do_m"] - demo["z_od_m"])
    r = {"mesh_id": s["mesh_id"], "n": s["n"], "n_wezlow": s["n_wezlow"], "n_elementow": s["n_elementow"], "pole_m2": s["pole_m2"],
         "A_demo_m2": A_demo, "bledy_eksportu": s["bledy_eksportu"], "bledy_pary": s["bledy_pary"], "inp": A4._rel(s["inp"], out)}
    if s["para"] is None:
        raise K154bError("E_PARA", f"para CFD B2 ↔ FEA_S2 odrzucona: {s['bledy_pary'] or s['bledy_eksportu']}")
    seria = A4.seria_dp(k, root)
    wz = A4.wzorce(k, demo)
    sciana, druga = A4.strony(k, demo["normalna"], seria["p0"])
    case = root / k["case_cfd_B2"]
    n_f = len(A4.M12.plat_cfd(case, k["zbior"])["faces"])
    kat = out / "obciazenie" / "FEA_S2"
    m = A4.mapuj_pole(case, s["inp"], s["para"], [seria["p0"] + seria["dp_ref"]] * n_f, sciana, druga, wz["T45"]["O_m"], kat,
                      k["obciazenie"]["region_gazu"], {"pole": "jednorodne p0 + dp_ref (pole odniesienia karty rozdzielonej)", "t_s": "umowne (przebieg: amplituda)"})
    if m["status"] != "PRZYJETE":
        raise K154bError("E_M12", f"FEA_S2: {m['kody']}")
    kr = A4.karta_rozdzielona(m["sily"], s["inp"], k["zbior"], seria["t"], seria["a"], kat, k["obciazenie"]["nazwa_amplitudy"],
                              ["K15.4b M13 karta rozdzielona FEA_S2 (W5): a(t) = dp(t)/dp_ref (biegi T09 czytaja amplitude biegu sceny K15.4a)"])
    sc = A4.sumy_cload(kat / "obciazenie_cload.inp", s["inp"], wz["T45"]["O_m"])
    eF, eM = A4._e(sc["F_N"], wz["T45"]["F_N"]), A4._e(sc["M_Nm"], wz["T45"]["M_O_Nm"])
    r.update({"cload": A4._rel(kat / "obciazenie_cload.inp", out), "karta": kr, **sc, "e_F": eF, "e_M": eM,
              "status": _status(not s["bledy_eksportu"] and not s["bledy_pary"] and s["pole_m2"] is not None
                                and abs(s["pole_m2"] - A_demo) <= 1e-9 * A_demo and eF <= A4.PROGI["T45_F"] and eM <= A4.PROGI["T45_M"]
                                and sc["min_F_y_N"] is not None and sc["min_F_y_N"] > 0 and sc["max_abs_F_poza_y_N"] == 0.0)})
    return {"kontrola": r, "inp": s["inp"], "cload": kat / "obciazenie_cload.inp"}


# ======================= przygotowanie biegów =======================
def przygotuj(k: dict, root: Path, out: Path, roboczy: bool, a_rid: str) -> dict:
    """Siatki i karty poziomów, katalogi i decki CCX (bez solvera; test P odtwarza). Amplituda i materiał: kopie bajtowe z biegu sceny
    K15.4a; *CLOAD: FEA_B i FEA_S z K15.4a (M12 tamtego przebiegu), FEA_S2 z M12 tego przebiegu."""
    out = Path(out)
    a_dir = Path(root) / "runs" / a_rid
    demo = _json(root / k["wejscia"]["karta_demo"]["plik"])["pola"]["panel"]["wartosc"]
    s2 = siatka_S2(k, root, out)
    siatki = {"FEA_B": {"inp": Path(root) / k["wejscia"]["FEA_B"]["plik"], "cload": a_dir / "obciazenie" / "FEA_B" / "obciazenie_cload.inp"},
              "FEA_S": {"inp": a_dir / "siatki" / "FEA_S" / "FEA_S.inp", "cload": a_dir / "obciazenie" / "FEA_S" / "obciazenie_cload.inp"},
              "FEA_S2": {"inp": s2["inp"], "cload": s2["cload"]}}
    for v in siatki.values():
        d = encje.czytaj_inp(v["inp"])
        v.update(mesh_id=d["naglowek_mesh_id"], n_wezlow=len(d["wezly"]), n_elementow=len(d["elementy"]),
                 podpory=M13.podpory_brzegu(v["inp"], k["zbior"], k["podpory"]), wezel_P=M13.wezel_punktu(v["inp"], k["punkt_m"]))
    P = poziomy(k, roboczy)
    dyn, g = k["dynamika"], float(demo["grubosc_m"])
    for nm, p in P.items():
        s = siatki[p["siatka"]]
        d = out / "T09" / nm
        d.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(s["inp"], d / "fea.inp")
        shutil.copyfile(a_dir / "ccx" / "material.inp", d / "material.inp")
        shutil.copyfile(a_dir / "ccx" / "dyn" / "obciazenie_amp.inp", d / "obciazenie_amp.inp")
        shutil.copyfile(s["cload"], d / "obciazenie_cload.inp")
        A4._zapisz(d / f"{p['job']}.inp", A4.deck_dynamiki(s["podpory"], s["wezel_P"], g, p["dt_s"], p["t_k_s"], p["inc"], float(dyn["alpha_hht"]),
                                                          1, nlgeom=bool(dyn["nlgeom"]), panel=False, pliki=False, elset=k["zbior"],
                                                          nazwa_ccx=k["material_ccx"]))
        p.update(katalog=d, mesh_id=s["mesh_id"], n_elementow=s["n_elementow"], wezel_P=s["wezel_P"])
    return {"S6": s2["kontrola"], "poziomy": P, "siatki": siatki, "a_dir": a_dir}


# ======================= ocena =======================
def ocena_poziomu(p: dict, kod_ccx) -> dict:
    """Kompletność (kod, log, .sta, przyrosty) i u_c co przyrost z .dat: u_max = max u_c, t(u_max)."""
    d, job = p["katalog"], p["job"]
    kp = M13.kompletnosc(d, job, p["t_k_s"], kod_ccx)
    o = A4.odczyt_dyn(d, job, p["wezel_P"], None, None) if (d / f"{job}.dat").exists() else {"t_s": [], "u_c_m": []}
    r = {"siatka": p["siatka"], "dt_s": p["dt_s"], "inc": p["inc"], "mesh_id": p["mesh_id"], "n_elementow": p["n_elementow"],
         "wezel_P": p["wezel_P"], "kompletnosc": kp, "n_zapisow": len(o["t_s"])}
    if o["t_s"]:
        j = int(np.argmax(o["u_c_m"]))
        r.update(u_max_m=o["u_c_m"][j], t_u_max_s=o["t_s"][j], u_c_koniec_m=o["u_c_m"][-1])
    r["status"] = _status(kp["kompletny"] and kp["n_przyrostow"] == p["inc"] and len(o["t_s"]) == p["inc"])
    return r


def ocena_T09(k: dict, L: dict) -> dict:
    """Osie h (r = √(N_el,drobna/N_el,gruba), powłoka 2D) i Δt (r = Δt_gruby/Δt_drobny) przez zbieznosc.ocena_osi; poziom
    niekompletny → oś BLOCKED (E_POZIOM); T09 = k06_8.ocena_t09 (FAIL > BLOCKED > PASS)."""
    t9 = k["T09"]
    osie = {"h": (("h1", "h2", "h3"), float(t9["limit_h"])), "dt": (("dt1", "h2", "dt3"), float(t9["limit_dt"]))}
    out = {}
    for o, (nm, lim) in osie.items():
        if any(L[x]["status"] != "PASS" for x in nm):
            out[o] = {"poziomy": list(nm), "werdykt": "BLOCKED", "kod": "E_POZIOM", "opis": "bieg poziomu niekompletny", "eps23": None}
            continue
        if o == "h":
            r21, r32 = math.sqrt(L[nm[1]]["n_elementow"] / L[nm[0]]["n_elementow"]), math.sqrt(L[nm[2]]["n_elementow"] / L[nm[1]]["n_elementow"])
        else:
            r21, r32 = L[nm[0]]["dt_s"] / L[nm[1]]["dt_s"], L[nm[1]]["dt_s"] / L[nm[2]]["dt_s"]
        out[o] = {"poziomy": list(nm), **zbieznosc.ocena_osi([L[x]["u_max_m"] for x in nm], lim, r21, r32)}
    return {"osie": out, "werdykt": k06_8.ocena_t09([v["werdykt"] for v in out.values()]), "wielkosc": "u_max = max po przyrostach u_c (.dat co przyrost)"}


def ocena_H2(k: dict, e: float | None, eps_max: float | None) -> dict:
    """H2 (spec. §6): U95 = U95_wzgl·e, a gdy max ε₂₃ T09 > eps_T09_wliczony_ponad: (U95_probkowanie_wzgl + max ε₂₃)·e. PASS gdy
    e + U95 ≤ 1%, FAIL gdy e − U95 > 1%, inaczej BLOCKED; FAIL i BLOCKED: kod E_H2 i opis „interpretacja jednokierunkowa wstrzymana”."""
    h = k["H2"]
    if e is None or eps_max is None:
        return {"e": e, "eps_T09_max": eps_max, "limit": PROG_H2, "werdykt": "BLOCKED", "kod": "E_H2",
                "opis": OPIS_H2 + ("; brak e" if e is None else "; brak ε₂₃ T09")}
    wz = float(h["U95_wzgl"]) if eps_max <= float(h["eps_T09_wliczony_ponad"]) else float(h["U95_probkowanie_wzgl"]) + eps_max
    U95 = wz * e
    w = "PASS" if e + U95 <= PROG_H2 else ("FAIL" if e - U95 > PROG_H2 else "BLOCKED")
    return {"e": e, "U95": U95, "U95_wzgl": wz, "eps_T09_max": eps_max, "limit": PROG_H2, "e_plus_U95": e + U95, "e_minus_U95": e - U95,
            "werdykt": w, "kod": None if w == "PASS" else "E_H2", "opis": None if w == "PASS" else OPIS_H2}


def dane_H2(k: dict, root: Path, a_dir: Path) -> dict:
    """e = ΔV_max/V z biegu sceny K15.4a: ΔV(t) = Σ a_i·u_y,i (węzły panelu co 1 ms w .dat, a_i z *CLOAD karty FEA_S); V z mapy encji."""
    ar = _json(a_dir / "results.json")
    inp_S = a_dir / "siatki" / "FEA_S" / "FEA_S.inp"
    a_i = A4.wagi_dV(a_dir / "ccx" / "dyn" / "obciazenie_cload.inp", float(k["obciazenie"]["dp_ref_Pa"]))
    o = A4.odczyt_dyn(a_dir / "ccx" / "dyn", "dyn", M13.wezel_punktu(inp_S, k["punkt_m"]), k["zbior"], a_i)
    mapa = _json(root / k["wejscia"]["mapa_encji_K15_2b"]["plik"])
    V = float(mapa["eksporty"]["CFD"]["encje"][k["H2"]["przedzial"]]["V_m3"])
    j = int(np.argmax(o["dV_m3"]))
    dV = float(o["dV_m3"][j])
    zg = abs(dV - float(ar["wyniki"]["dV_max_m3"])) <= 1e-12 * abs(dV)
    return {"dV_max_m3": dV, "t_dV_max_s": o["t_plat_s"][j], "V_m3": V, "e": dV / V, "n_chwil": len(o["t_plat_s"]),
            "zgodny_z_K15_4a": zg, "dV_max_K15_4a_m3": ar["wyniki"]["dV_max_m3"], "przedzial": k["H2"]["przedzial"],
            "Z1_K15_4a": ar["kontrole"]["Z1"]["status"], "t_s": o["t_plat_s"], "dV_m3": o["dV_m3"]}


def otwor(root: Path, k: dict) -> dict:
    """„Otwór 5%”: panel nie ma otworu; odległości obwiedni panelu od obwiedni klapy i od płaszczyzny otworu przegrody (karta demo)."""
    pola = _json(root / k["wejscia"]["karta_demo"]["plik"])["pola"]
    pn, kl, ot = pola["panel"]["wartosc"], pola["klapa"]["wartosc"], pola["otwor_przegrody"]["wartosc"]
    yp = float(pola["przedzialy"]["wartosc"]["przegroda_y_m"])
    lo_p, hi_p = np.array([pn["x_od_m"], pn["y_m"], pn["z_od_m"]]), np.array([pn["x_do_m"], pn["y_m"], pn["z_do_m"]])
    c = kl["srodek_xy_m"]
    lo_k = np.array([c[0] - kl["b_m"] / 2, c[1] - kl["L_m"] / 2, kl["z_m"]])
    hi_k = np.array([c[0] + kl["b_m"] / 2, c[1] + kl["L_m"] / 2, kl["z_m"]])
    d_k = float(np.linalg.norm(np.maximum(0.0, np.maximum(lo_k - hi_p, lo_p - hi_k))))
    return {"dotyczy": False, "opis": "panel nie zawiera otworu ani krawędzi otworu (karta demo)", "d_klapa_m": d_k,
            "d_plaszczyzna_otworu_przegrody_m": abs(float(pn["y_m"]) - yp), "otwor_przegrody_bok_m": ot["bok_m"]}


def kontrola_XO(k: dict) -> dict:
    """XO: sekwencja syntetyczna [100; 100,5; 102] (|d₂₃| ≥ |d₁₂|) → BLOCKED E_NIEUPORZADKOWANA (funkcja oceny osi)."""
    o = zbieznosc.ocena_osi(XO_SEKWENCJA, float(k["T09"]["limit_h"]), math.sqrt(2.0), math.sqrt(2.0))
    return {"sekwencja": XO_SEKWENCJA, "ocena": o, "status": _status(o["werdykt"] == "BLOCKED" and o["kod"] == "E_NIEUPORZADKOWANA")}


def kontrola_XH(k: dict) -> dict:
    """XH: ΔV/V syntetyczne 1,2% (ε₂₃ = 0) → E_H2 z opisem wstrzymania (funkcja oceny H2)."""
    o = ocena_H2(k, XH_E, 0.0)
    return {"e": XH_E, "ocena": o, "status": _status(o["kod"] == "E_H2" and o["werdykt"] == "FAIL" and o["opis"] == OPIS_H2)}


# ======================= ocena z plików przebiegu (run i testy na zapisanym przebiegu) =======================
def kontekst(out: Path, k: dict, roboczy: bool) -> dict:
    """Poziomy T09 odtworzone z katalogu przebiegu (bez generowania plików): katalog, mesh_id, liczba elementów i węzeł środka
    z fea.inp poziomu."""
    P = poziomy(k, roboczy)
    for nm, p in P.items():
        d = Path(out) / "T09" / nm
        dd = encje.czytaj_inp(d / "fea.inp")
        p.update(katalog=d, mesh_id=dd["naglowek_mesh_id"], n_elementow=len(dd["elementy"]), wezel_P=M13.wezel_punktu(d / "fea.inp", k["punkt_m"]))
    return P


def ocen(out: Path, root: Path, k: dict, roboczy: bool, czasy: dict, a_dir: Path) -> tuple[dict, dict, dict]:
    """Ocena z plików przebiegu bez solvera: S7 (zamrożenie), poziomy, T09, XO, H2 (z biegu sceny K15.4a), XH. Zwraca (kontrole,
    poziomy, dane H2 z serią ΔV(t))."""
    P = kontekst(out, k, roboczy)
    K = {"S7": kontrola_zamrozenia(out, P, a_dir)}
    L = {nm: ocena_poziomu(P[nm], (czasy.get(P[nm]["job"]) or {}).get("kod")) for nm in KOLEJNOSC}
    K["poziomy"] = L
    K["T09"] = ocena_T09(k, L)
    K["XO"] = kontrola_XO(k)
    h2d = dane_H2(k, root, a_dir)
    eps = [v["eps23"] for v in K["T09"]["osie"].values() if v.get("eps23") is not None]
    K["H2"] = {**ocena_H2(k, h2d["e"], max(eps) if len(eps) == 2 else None),
               "dane": {x: v for x, v in h2d.items() if x not in ("t_s", "dV_m3")}, "otwor": otwor(root, k)}
    K["XH"] = kontrola_XH(k)
    return K, P, h2d


def werdykty(K: dict, h2d: dict, ar: dict, wpo: dict) -> dict:
    """Werdykty przebiegu z kontroli (czysta funkcja; uzupełnienie 1 U4 pkt 1–2): S1 po biegu (zmiana wejść → FAIL, S_kod
    E_WEJSCIE), T09, H2, S = S1 i S4–S7, X = XO i XH, wyniki (u_max poziomu bazowego BLOCKED z etykietą Z1, gdy Z1 przebiegu K15.4a
    nie jest PASS)."""
    L = K["poziomy"]
    z1 = h2d["Z1_K15_4a"] == "PASS"
    s1 = K["S1"]["status"] if wpo["zgodne"] else "FAIL"
    S = _status(s1 == "PASS" and all(K[x]["status"] in ("PASS", "ZAPIS") for x in ("S4", "S5", "S6", "S7")))
    X = _status(K["XO"]["status"] == "PASS" and K["XH"]["status"] == "PASS")
    u_b = L["h2"].get("u_max_m")
    u_sc = ar["wyniki"]["u_max_sceny_m"]
    wyn = {"u_max_m": u_b if z1 else None, "t_u_max_s": L["h2"].get("t_u_max_s"), "u_max_poziomu_bazowego_m": u_b,
           "u_max_status": ("ZAPIS" if z1 else "BLOCKED"), "T09": K["T09"]["werdykt"],
           "u_max_opis": "u_c,max poziomu bazowego T09 (40×56, Δt 0,1 ms, zapis co przyrost)" + ("" if z1 else f"; BLOCKED: {A4.ETYKIETA_Z1}"),
           "u_max_sceny_K15_4a_m": u_sc, "u_max_sceny_do_bazowego": (u_sc / u_b) if u_b else None,
           "e_H2": h2d["e"], "U95_H2": K["H2"].get("U95"), "H2": K["H2"]["werdykt"]}
    return {"S1": s1, "T09": K["T09"]["werdykt"], "H2": K["H2"]["werdykt"], "S": S, "S_kod": None if wpo["zgodne"] else "E_WEJSCIE",
            "X": X, "wyniki": wyn}


# ======================= wykresy (zapis, nie kryterium) =======================
def _stopka(fig, kody, szer: int = 190) -> float:
    """Etykiety dosłownie (ETYKIETY tego modułu: E4 w wersji 2, E7, E8) jako stopka małym drukiem; zwraca ułamek wysokości."""
    import textwrap
    lin = []
    for kod in kody:
        lin += textwrap.wrap(f"{kod}: {ETYKIETY[kod]}", szer)
    fig.text(0.01, 0.006, "\n".join(lin), fontsize=6, color=KOLOR["tekst2"], va="bottom", ha="left", linespacing=1.25)
    return (len(lin) * 0.105 + 0.12) / fig.get_size_inches()[1]


def _pl(x: float, n: int) -> str:
    """Liczba w zapisie polskim na wykresach: przecinek dziesiętny, znak minus (U+2212)."""
    return f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def wykresy(out: Path, res: dict, P: dict, h2d: dict) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    W = out / "wykresy"
    W.mkdir(exist_ok=True)
    K = res["kontrole"]
    L, T = K["poziomy"], K["T09"]
    nag = f"K15.4b  run_id: {res['run_id']}  ({res['rodzaj']}; pokaz techniczny V3, geometria demo)"
    pliki, zakres = {}, {}
    opis_p = {"h1": "28×40 (FEA_B), Δt 0,1 ms", "h2": "40×56 (FEA_S), Δt 0,1 ms", "h3": "56×80 (FEA_S2), Δt 0,1 ms",
              "dt1": "40×56, Δt 0,2 ms", "dt3": "40×56, Δt 0,05 ms"}
    styl = [(KOLOR["s1"], "-", 2.4), (KOLOR["s2"], "-", 1.4), (KOLOR["s3"], "--", 1.2)]
    # 1. u_c(t) na obu osiach T09
    fig, axs = plt.subplots(2, 1, figsize=(9, 10.4), sharex=True)
    for ax, o in zip(axs, ("h", "dt")):
        osv = T["osie"][o]
        for (c, ls, lw), nm in zip(styl, osv["poziomy"]):
            p = P[nm]
            if not (p["katalog"] / f"{p['job']}.dat").exists():
                continue
            u = A4.odczyt_dyn(p["katalog"], p["job"], p["wezel_P"], None, None)
            um = L[nm].get("u_max_m")
            ax.plot(np.array([0.0] + u["t_s"]) * 1e3, np.array([0.0] + u["u_c_m"]) * 1e3, color=c, ls=ls, lw=lw,
                    label=f"{opis_p[nm]}: u_max = {_pl(um * 1e3, 3)} mm" if um is not None else opis_p[nm])
        ax.set_ylabel("u_y środka [mm]")
        ax.legend(frameon=False, fontsize=8, labelcolor=KOLOR["tekst"], loc="upper left")
        eps, lim = osv.get("eps23"), osv.get("limit")
        A4._osie(ax, f"Oś {'h (siatka FEA)' if o == 'h' else 'Δt (krok czasu)'}: ε₂₃ = "
                     f"{'—' if eps is None else _pl(eps * 100, 3) + '%'} (limit {'—' if lim is None else f'{lim * 100:.0f}%'}) → {osv['werdykt']}"
                     + (f" {osv['kod']}" if osv.get("kod") else ""))
    axs[1].set_xlabel("t [ms]")
    ek = ETYKIETY_WYKRESOW["T09_u_c"]
    fig.suptitle(f"{nag}\nT09 u_max panelu: zapis co przyrost, wejścia zamrożone (amplituda i materiał K15.4a bajtowo)\n"
                 f"Etykiety {', '.join(ek)}: pełne teksty w stopce", fontsize=9, color=KOLOR["tekst"], x=0.01, ha="left")
    fig.tight_layout(rect=(0, _stopka(fig, ek), 1, 0.945))
    pliki["T09_u_c"] = W / "K15_4b_T09_u_c.png"
    fig.savefig(pliki["T09_u_c"], dpi=110)
    plt.close(fig)
    # 2. H2: ΔV/V(t) sceny K15.4a, e ± U95, próg 1%; oś od min(0; min ΔV/V) (uzupełnienie 1 U4 pkt 5)
    H = K["H2"]
    fig, ax = plt.subplots(figsize=(9, 7.8))
    y = np.array([0.0] + h2d["dV_m3"]) / h2d["V_m3"] * 100
    ax.plot(np.array([0.0] + h2d["t_s"]) * 1e3, y, color=KOLOR["s1"], lw=1.8)
    if H.get("U95") is not None:
        ax.errorbar([h2d["t_dV_max_s"] * 1e3], [H["e"] * 100], yerr=[[H["U95"] * 100], [H["U95"] * 100]], fmt="o", ms=5,
                    color=KOLOR["tekst"], capsize=4, lw=1.0)
    ax.axhline(PROG_H2 * 100, color=KOLOR["tekst2"], lw=1.0, ls="--")
    ax.axhline(0.0, color=KOLOR["tekst2"], lw=0.6)
    ax.text(1, PROG_H2 * 100, " próg H2: 1%", va="bottom", fontsize=8, color=KOLOR["tekst2"], transform=ax.get_yaxis_transform())
    zakres["H2"] = [min(0.0, 1.1 * float(np.min(y))), max(1.15, 1.1 * (H["e"] + (H.get("U95") or 0.0)) * 100)]
    ax.set_ylim(*zakres["H2"])
    ax.set_xlabel("t [ms]")
    ax.set_ylabel("ΔV/V przedziału łuku [%]")
    tyt = (f"H2: e = ΔV_max/V = {_pl(H['e'] * 100, 4)}%, U95 = {_pl(H['U95'] * 100, 4)}% (punkt z wąsami) → {H['werdykt']}; "
           f"min ΔV/V = {_pl(float(np.min(y)), 4)}%" if H.get("U95") is not None else f"H2: {H['werdykt']} ({H.get('opis')})")
    A4._osie(ax, tyt)
    ek = ETYKIETY_WYKRESOW["H2"]
    fig.suptitle(f"{nag}\nΔV(t) z biegu sceny K15.4a {K['S1']['bramki_INDEX']['K15.4a']['run_id']} (węzły panelu co 1 ms)\n"
                 f"Etykiety {', '.join(ek)}: pełne teksty w stopce", fontsize=9, color=KOLOR["tekst"], x=0.01, ha="left")
    fig.tight_layout(rect=(0, _stopka(fig, ek), 1, 0.925))
    pliki["H2"] = W / "K15_4b_H2.png"
    fig.savefig(pliki["H2"], dpi=110)
    plt.close(fig)
    return {n: {"plik": A4._rel(p, out), "sha256": sha256_file(p), "etykiety": list(ETYKIETY_WYKRESOW[n]),
                **({"zakres_y_pct": zakres[n]} if n in zakres else {})} for n, p in pliki.items()}


# ======================= przebieg =======================
def run(runs: Path, run_id: str | None = None, root: Path = ROOT, roboczy: bool = False) -> Path:
    import scipy
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"K15.4b-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    k = A4.wczytaj_karte(root)
    res = {"run_id": run_id, "stage": "K15",
           "increment": "K15.4b T09 u_max panelu V3 (siatka FEA i krok czasu, wejścia zamrożone) i H2 ΔV/V przedziału łuku",
           "rodzaj": "ROBOCZY" if roboczy else "TECH", "etykieta": ETYKIETA, "etykiety": ETYKIETY, "started": t0.isoformat(), "code_sha256": kod,
           "env": env_versions() | {"scipy": scipy.__version__}, "spec": {"file": SPEC_REL, "sha256": sha256_file(root / SPEC_REL)},
           "spec_uzupelnienie": {"file": SPEC_UZUP_REL, "sha256": sha256_file(root / SPEC_UZUP_REL)},
           "karta": {"file": KARTA_REL, "sha256": sha256_file(root / KARTA_REL)},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k15_4b"] + sys.argv[1:]), "kontrole": {}}
    K = res["kontrole"]
    K["S4"] = A4.kontrola_karty(k)
    K["S1"] = kontrola_wejsc(k, root)
    a_rid = K["S1"]["bramki_INDEX"]["K15.4a"]["run_id"]
    gen = przygotuj(k, root, out, roboczy, a_rid)
    P = gen["poziomy"]
    K["S6"] = gen["S6"]
    K["S7"] = kontrola_zamrozenia(out, P, gen["a_dir"])
    if K["S7"]["status"] != "PASS":
        raise K154bError("E_ZAMROZENIE", f"wejścia poziomów T09 nie są zamrożone: {K['S7']['poziomy']}")
    res["okno_s"] = P["h2"]["t_k_s"]
    cz = {}
    for nm in KOLEJNOSC:
        cz[P[nm]["job"]] = A4.uruchom(P[nm]["katalog"], P[nm]["job"], int(k["timeout_ccx_s"]))
    kpl = [v for v in cz.values() if v["czas_calculix_s"] is not None]
    K["S5"] = {"status": "ZAPIS", "wywolania": cz, "suma_zegara_s": sum(v["czas_s"] for v in cz.values()),
               "suma_calculix_s": sum(v["czas_calculix_s"] for v in kpl), "n_biegow_z_czasem_calculix": len(kpl),
               "suma_calculix_opis": "tylko biegi kompletne (wiersz „Total CalculiX Time” w logu)",
               "suma_zegara_h": sum(v["czas_s"] for v in cz.values()) / 3600, "wersja_ccx": next((v["wersja"] for v in cz.values() if v["wersja"]), None)}
    Ko, P, h2d = ocen(out, root, k, roboczy, cz, gen["a_dir"])
    K.update(Ko)
    res["wejscia_po"] = wejscia_po(K["S1"], root)
    W = werdykty(K, h2d, _json(gen["a_dir"] / "results.json"), res["wejscia_po"])
    K["S1"]["status"] = W.pop("S1")
    res.update(W)
    try:
        res["wykresy"] = wykresy(out, res, P, h2d)
    except Exception as e:  # wykres nie jest kryterium (lekcja K03.3)
        res["wykresy"] = {"status": "BRAK", "blad": repr(e)}
    res["pliki_sha256"] = {A4._rel(p, out): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file() and p.name != "results.json"}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    _wjson(out / "results.json", res)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--roboczy", action="store_true")
    a = ap.parse_args(argv)
    print(run(Path(a.runs), roboczy=a.roboczy))
    return 0


if __name__ == "__main__":
    sys.exit(main())
