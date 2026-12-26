"""Przebieg K14.1 — synchronizacja sond, pola i panelu na wspólnym zegarze z przebiegów TECH K06.1, K12.3 i K13.4
(T48, T17 TECH częściowy).

Widoki: POLE (M10: Δp̄ ściany panelu), SONDA (M14 maksimum_domeny), OBC_B i OBC_S (ΣF_x tablic M12), PANEL_U (u_x(P) CCX K13.4).
Zegar wspólny: t = t_solver CFD − znacznik (pierwsza chwila tablicy źródła fvOptions z q > 0). Zegar wzorcowy: funkcje solvera K06.1
(panel_srednia, panel_calka) w każdym kroku. Kontrole widoku: E_RUN_ID (index, results_run_id), E_MESH_ID (deklaracja, tablica,
lancuch), E_ZEGAR (znacznik, siatka, pvd, wartosc), E_ODCZYT. Widok z niespełnioną kontrolą ma BLOKADA we wszystkich klatkach i nie
ma wartości. Klatki: suma chwil natywnych widoków przyjętych ∪ klatki żądane; brak próbki → BRAK_PROBKI bez interpolacji.
Wykres rysuje wyłącznie z CSV (synchronizacja.csv, zegar_wzorcowy.csv).

Uruchomienie:  python -X utf8 -m arcflash.k14_1 [--runs runs]
Wykres z CSV:  python -X utf8 -m arcflash.k14_1 --wykres <katalog przebiegu>
Kryteria: raporty/K14_1_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/K14_1_wzorzec.json).
Korzeń przebiegów źródłowych: zmienna ARCFLASH_RUNS (domyślnie ROOT/runs).
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import io
import json
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import encje, sondy
from . import wyniki_cfd as M10
from .k00 import ROOT, code_hash, env_versions
from .k12_3 import znacznik_fvoptions
from .manifest import sha256_file

SPEC_REL = "raporty/K14_1_specyfikacja.md"
KARTA_REL = "inputs/fixture_TECH/K14_1/karta_K14_1.json"
WIDOKI = ("POLE", "SONDA", "OBC_B", "OBC_S", "PANEL_U")
TABLICE = ("OBC_B", "OBC_S")
TOL_T = 1e-12          # zgodność chwil: klatka, siatka tablicy, PVD
TOL_T_REF = 1e-9       # dobór wiersza funkcji solvera (zapis z 6 cyframi znaczącymi)
TOL_ZEGARA = 1e-3      # E_ZEGAR wartosc: |x − x_ref| ≤ 10⁻³·skala (T48: 0,1% skali)
KOLUMNY = ["klatka", "t_s", "widok", "status", "kody", "zrodlo_run_id", "katalog", "mesh_id", "etykieta_zrodla", "t_zrodla_s",
           "wielkosc", "typ", "wartosc", "jednostka", "plik_klatki", "sha256_klatki", "plik_wartosci"]
PNG = "K14_1_wykres.png"
BLEDY_ODCZYTU = (OSError, KeyError, ValueError, IndexError, TypeError, ET.ParseError, M10.WynikiError)


def korzen() -> Path:
    return Path(os.environ.get("ARCFLASH_RUNS") or (ROOT / "runs"))


def _k(kod: str, kontrola: str, msg: str) -> dict:
    return {"kod": kod, "kontrola": kontrola, "komunikat": msg}


def _J(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ======================= przebieg źródłowy i mesh_id =======================
def status_index(root: Path, run_id: str) -> str | None:
    st, f = None, Path(root) / "INDEX.jsonl"
    if f.is_file():
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                d = json.loads(ln)
                if d.get("run_id") == run_id:
                    st = d.get("status")
    return st


def kontrola_przebiegu(root: Path, run_id: str) -> list[dict]:
    out = []
    st = status_index(root, run_id)
    if st is None or not str(st).startswith("ODEBRANY"):
        out.append(_k("E_RUN_ID", "index", f"{run_id}: status w INDEX.jsonl korzenia = {st!r} (wymagany ODEBRANY…)"))
    rj = Path(root) / run_id / "results.json"
    rid = _J(rj).get("run_id") if rj.is_file() else None
    if rid != run_id:
        out.append(_k("E_RUN_ID", "results_run_id", f"{run_id}/results.json: run_id {rid!r} ≠ {run_id!r} (obcy przebieg)"))
    return out


def mesh_z_plikow(deklarowany: str, sciezka: Path, cfd: bool) -> str:
    """mesh_id przeliczony z plików z prefiksem (case_id:siatka) deklaracji: polyMesh (M04 mesh_id_polymesh) albo treść INP."""
    cz = str(deklarowany).split(":")
    if len(cz) != 3:
        return f"<nieczytelna deklaracja {deklarowany!r}>"
    if cfd:
        return encje.mesh_id_polymesh(sciezka, cz[0], cz[1])
    return encje.mesh_id_inp_tresci(encje.czytaj_inp(sciezka)["tresc"], cz[0], cz[1])


def deklaracja(nazwa: str, mz: str, sp: dict) -> list[dict]:
    """E_MESH_ID deklaracja: mesh_id przeliczony z plików = mesh_id z karty widoku."""
    if mz != sp["mesh_id"]:
        return [_k("E_MESH_ID", "deklaracja", f"{nazwa}: mesh_id z plików {mz} ≠ deklaracja {sp['mesh_id']}")]
    return []


# ======================= zegar wzorcowy (funkcje solvera K06.1) =======================
def _chwila_zaplonu(case: Path, zn: float) -> str:
    hit = [c for c in M10.chwile(case) if abs(M10.czas_chwili(case, c) - zn) <= TOL_T]
    if len(hit) != 1:
        raise ValueError(f"brak zapisu pól w chwili zapłonu t₀ = {zn!r} s")
    return hit[0]


def wzorzec(case: Path, zw: dict, plat: str, zn: float) -> dict:
    """Δp̄_ref(t) = areaAverage(p)(t) − p̄(t₀); ∫p dA (t) (areaIntegrate); t = 0: pole zapisu chwili zapłonu (M10). A z nagłówka pliku całki."""
    sat = M10.Siatka(case)
    g = sat.plat(plat)
    c0 = _chwila_zaplonu(case, zn)
    w0 = M10.wartosci_sciany(case, c0, plat, sat)
    p0 = float(np.sum(w0["wartosci"] * g["pola_m2"]) / np.sum(g["pola_m2"]))
    I0 = float(np.sum(w0["wartosci"] * g["pola_m2"]))
    s = M10.czytaj_postprocessing(case / zw["srednia"])
    c = M10.czytaj_postprocessing(case / zw["calka"])
    if s["Time"].shape != c["Time"].shape or np.abs(s["Time"] - c["Time"]).max() > 0:
        raise ValueError("chwile panel_srednia ≠ panel_calka")
    A = float(re.search(r"^#\s*Area\s*:\s*(\S+)", (case / zw["calka"]).read_text(encoding="utf-8"), re.M).group(1))
    t_sol = np.concatenate([[w0["t_s"]], s["Time"]])
    return {"t_s": t_sol - zn, "t_solver_s": t_sol, "pbar_Pa": np.concatenate([[p0], s["areaAverage(p)"]]),
            "I_N": np.concatenate([[I0], c["areaIntegrate(p)"]]), "A_m2": A, "p0_Pa": p0, "chwila_t0": c0,
            "pliki": [f"{zw['srednia']}", f"{zw['calka']}", f"{c0}/p"]}


def _ref(ref: dict, t: float) -> int | None:
    i = int(np.argmin(np.abs(ref["t_s"] - t)))
    return i if abs(ref["t_s"][i] - t) <= TOL_T_REF else None


def _spojnosc(nat: list[dict], ref: dict, x_ref: np.ndarray, klucz: str, okno) -> tuple[list[dict], dict]:
    """E_ZEGAR wartosc: |x(t) − x_ref(t)| ≤ TOL_ZEGARA·skala w każdej chwili natywnej; skala = max |x_ref| w oknie."""
    m = (ref["t_s"] >= okno[0] - TOL_T) & (ref["t_s"] <= okno[1] + TOL_T)
    skala = float(np.max(np.abs(x_ref[m])))
    odch, brak = 0.0, []
    for n in nat:
        i = _ref(ref, n["t"])
        if i is None:
            brak.append(n["t"])
            continue
        odch = max(odch, abs(n[klucz] - float(x_ref[i])))
    kon = []
    if brak:
        kon.append(_k("E_ZEGAR", "wartosc", f"brak wiersza zegara wzorcowego w chwilach {brak[:3]} s"))
    if odch > TOL_ZEGARA * skala:
        kon.append(_k("E_ZEGAR", "wartosc", f"max |x − x_ref| = {odch!r} > {TOL_ZEGARA}·skala ({TOL_ZEGARA * skala!r})"))
    return kon, {"max_odchylenie": odch, "skala": skala, "tol": TOL_ZEGARA * skala}


# ======================= widoki =======================
def widok_pole(sp: dict, case: Path, Z: dict) -> dict:
    mz = mesh_z_plikow(sp["mesh_id"], case, True)
    kon = deklaracja("POLE", mz, sp)
    sat = M10.Siatka(case)
    g = sat.plat(sp["plat"])
    nat = []
    for c in M10.chwile(case):
        w = M10.wartosci_sciany(case, c, sp["plat"], sat)
        pbar = float(np.sum(w["wartosci"] * g["pola_m2"]) / np.sum(g["pola_m2"]))
        nat.append({"t": w["t_s"] - Z["zn"], "t_zrodla": w["t_s"], "etykieta": f"chwila {c}", "abs": pbar,
                    "plik": f"{c}/p", "plik_wartosci": f"{c}/p"})
    p0 = [n["abs"] for n in nat if abs(n["t"]) <= TOL_T]
    if len(p0) != 1:
        raise ValueError("POLE: brak zapisu w chwili zapłonu")
    for n in nat:
        n["wartosc"] = n["abs"] - p0[0]
    k2, sp_ = _spojnosc(nat, Z["ref"], Z["ref"]["pbar_Pa"] - Z["ref"]["p0_Pa"], "wartosc", Z["okno"])
    return {"kontrole": kon + k2, "natywne": nat, "mesh_id_z_plikow": mz, "spojnosc": sp_}


def sonda_m14(sp: dict, case: Path, zn: float, chwile_t: list[float]) -> list[dict]:
    """M14 bez zmian: maksimum_domeny (operator maksimum_po_komorkach) z pól OpenFOAM, przyrost od pola t₀; chwile zegara solvera."""
    karta = {"ramy": {}, "nosniki": {"K061": {"rodzaj": "openfoam_pola", "zrodlo": f"{sp['run_id']}/{sp['katalog']}", "run_id": sp["run_id"],
                                              "pole": "p", "t_zaplonu_s": zn, "opis": "pola zapisu przypadku K06.1 (M10)"}},
             "sondy": [{"sensor_id": sp["sensor_id"], "typ_obserwacji": "maksimum_domeny", "nosnik": "K061", "pole": "p",
                        "typ_cisnienia": "przyrost", "t_zaplonu_s": zn, "chwile_s": [t + zn for t in chwile_t]}]}
    return sondy.rekordy(karta, {"K061": case})


def widok_sonda(sp: dict, case: Path, Z: dict) -> dict:
    mz = mesh_z_plikow(sp["mesh_id"], case, True)
    kon = deklaracja("SONDA", mz, sp)
    tz =[M10.czas_chwili(case, c) for c in M10.chwile(case)]
    rek = sonda_m14(sp, case, Z["zn"], [t - Z["zn"] for t in tz])
    zle = sorted({r["flaga"] for r in rek if r["flaga"] != "OK"})
    if zle:
        kon.append(_k("E_ODCZYT", "M14", f"SONDA: M14 w chwilach zapisu zwrócił flagi {zle}"))
    nat = [{"t": t - Z["zn"], "t_zrodla": t, "etykieta": f"chwila {r['chwila']}", "wartosc": r["wartosc"],
            "plik": f"{r['chwila']}/p", "plik_wartosci": f"{r['chwila']}/p"} for t, r in zip(tz, rek) if r["flaga"] == "OK"]
    return {"kontrole": kon, "natywne": nat, "mesh_id_z_plikow": mz, "spojnosc": None}


def czytaj_sily(path: Path) -> dict:
    """Tablica M12 `sily.csv`: nagłówek `# klucz=wartość`, wiersze mesh_id,node_id,dof,t_s,F,jednostka → ΣF DOF 1 w chwilach."""
    meta, S, mesh, jedn = {}, {}, set(), set()
    with open(path, encoding="utf-8", newline="") as f:
        linie = f.read().splitlines()
    i = 0
    while i < len(linie) and linie[i].startswith("#"):
        if "=" in linie[i]:
            k, v = linie[i][1:].strip().split("=", 1)
            meta[k.strip()] = v.strip()
        i += 1
    for r in csv.DictReader(linie[i:]):
        mesh.add(r["mesh_id"])
        jedn.add(r["jednostka"])
        t = float(r["t_s"])
        S.setdefault(t, 0.0)
        if int(r["dof"]) == 1:
            S[t] += float(r["F"])
    if jedn != {"N"}:
        raise ValueError(f"{path.name}: jednostki {sorted(jedn)} (wymagane N)")
    ts = sorted(S)
    return {"meta": meta, "t": ts, "Fx": [S[t] for t in ts], "mesh_ids": mesh}


def _kontrole_lancucha(sp: dict, d: Path, Z: dict, nazwa: str) -> tuple[list[dict], str, dict, float]:
    """Wspólne dla OBC i PANEL_U: mesh_id (deklaracja, tablica, lancuch), zegar tablicy (znacznik), p_druga łańcucha (M06)."""
    mz = mesh_z_plikow(sp["mesh_id"], d / "fea.inp", False)
    kon = deklaracja(nazwa, mz, sp)
    S = czytaj_sily(d / "sily.csv")
    m_inp = mesh_z_plikow(encje.czytaj_inp(d / "fea.inp")["naglowek_mesh_id"] or sp["mesh_id"], d / "fea.inp", False)
    if S["mesh_ids"] != {m_inp}:
        kon.append(_k("E_MESH_ID", "tablica", f"{nazwa}: mesh_id w sily.csv {sorted(S['mesh_ids'])} ≠ treść fea.inp {m_inp}"))
    m_cfd = _J(d / "para.json")["CFD"]["mesh_id"]
    if mesh_z_plikow(m_cfd, Z["case"], True) != m_cfd:
        kon.append(_k("E_MESH_ID", "lancuch", f"{nazwa}: siatka CFD łańcucha {m_cfd} ≠ polyMesh przypadku pola"))
    zeg, zt = S["meta"].get("zegar"), S["meta"].get("t_znacznik_s")
    if zeg != Z["nazwa_zegara"] or zt is None or abs(float(zt) - Z["zn"]) > TOL_T:
        kon.append(_k("E_ZEGAR", "znacznik", f"{nazwa}: sily.csv zegar={zeg!r}, t_znacznik_s={zt!r} ≠ {Z['nazwa_zegara']!r}, {Z['zn']!r}"))
    dr = _J(d / "druga.json")
    if dr.get("typ") != "absolutne" or dr.get("jednostka") != "Pa":
        raise ValueError(f"{nazwa}: druga.json bez ciśnienia bezwzględnego w Pa")
    return kon, mz, S, float(dr["wartosc"])


def widok_tablica(sp: dict, d: Path, Z: dict, nazwa: str) -> dict:
    kon, mz, S, p_dr = _kontrole_lancucha(sp, d, Z, nazwa)
    nat = [{"t": t, "t_zrodla": t, "etykieta": f"t_s tablicy {t!r}", "wartosc": F, "plik": "sily.csv", "plik_wartosci": "sily.csv"}
           for t, F in zip(S["t"], S["Fx"])]
    F_ref = Z["ref"]["I_N"] - p_dr * Z["ref"]["A_m2"]
    k2, sp_ = _spojnosc(nat, Z["ref"], F_ref, "wartosc", Z["okno"])
    return {"kontrole": kon + k2, "natywne": nat, "mesh_id_z_plikow": mz, "spojnosc": sp_, "p_druga_Pa": p_dr}


def _pvd(path: Path) -> dict:
    return {e.get("file"): float(e.get("timestep")) for e in ET.parse(path).getroot().iter("DataSet")}


def _csv_wiersze(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def widok_panel(sp: dict, d: Path, Z: dict) -> dict:
    kon, mz, S, p_dr = _kontrole_lancucha(sp, d, Z, "PANEL_U")
    IX = _csv_wiersze(d / "indeks_czasu.csv")
    H = _csv_wiersze(d / "historia.csv")
    pvd = _pvd(d / "przebieg.pvd")
    siatka = np.array(S["t"])
    poza_siatka, poza_pvd, nat = [], [], []
    for w in IX:
        t = float(w["t_s"])
        if np.min(np.abs(siatka - t)) > TOL_T:
            poza_siatka.append(t)
        if w["plik_vtu"] not in pvd or abs(pvd[w["plik_vtu"]] - t) > TOL_T:
            poza_pvd.append(t)
        h = H[int(w["krok"]) - 1]
        nat.append({"t": t, "t_zrodla": t, "etykieta": f"krok {w['krok']}, klatka FRD {w['klatka_frd']}", "wartosc": float(h["u_x_P_m"]),
                    "F_zadana": float(w["F_zadana_N"]), "plik": w["plik_vtu"], "plik_wartosci": "historia.csv"})
    if poza_siatka:
        kon.append(_k("E_ZEGAR", "siatka", f"PANEL_U: chwile indeksu spoza siatki tablicy: {poza_siatka[:3]} s"))
    if poza_pvd:
        kon.append(_k("E_ZEGAR", "pvd", f"PANEL_U: chwile indeksu ≠ timestep PVD: {poza_pvd[:3]} s"))
    F_ref = Z["ref"]["I_N"] - p_dr * Z["ref"]["A_m2"]
    k2, sp_ = _spojnosc(nat, Z["ref"], F_ref, "F_zadana", Z["okno"])
    return {"kontrole": kon + k2, "natywne": nat, "mesh_id_z_plikow": mz, "spojnosc": sp_, "p_druga_Pa": p_dr}


# ======================= synchronizacja =======================
def _probka(nat: list[dict], t: float) -> dict | None:
    hit = [n for n in nat if abs(n["t"] - t) <= TOL_T]
    return hit[0] if len(hit) == 1 else None


def _sciezka(sp: dict, rel: str) -> str:
    baza = f"<przebieg>/{sp['korzen']}" if sp.get("korzen") else "<korzen>"
    return f"{baza}/{sp['run_id']}/{sp['katalog']}/{rel}"


def synchronizuj(karta: dict, out: Path, root: Path | None = None) -> dict:
    """Pełna synchronizacja widoków karty. Nie zapisuje plików. Korzeń widoku: `korzen` (względem out) albo korzeń przebiegów."""
    root = Path(root) if root else korzen()
    W = karta["widoki"]

    def kat(n):
        sp = W[n]
        r = (Path(out) / sp["korzen"]) if sp.get("korzen") else root
        return r, r / sp["run_id"] / sp["katalog"]

    _, case = kat(karta["zegar"]["widok_zegara"])
    zn = znacznik_fvoptions(case / "constant/fvOptions")
    ref = wzorzec(case, karta["zegar_wzorcowy"], W["POLE"]["plat"], zn)
    okno = [float(x) for x in karta["okno_s"]]
    Z = {"zn": zn, "ref": ref, "case": case, "okno": okno, "nazwa_zegara": karta["zegar"]["nazwa_w_tablicach"]}
    V, sha = {}, {}
    for n in WIDOKI:
        sp = W[n]
        r, d = kat(n)
        kon = kontrola_przebiegu(r, sp["run_id"])
        try:
            if n == "POLE":
                v = widok_pole(sp, d, Z)
            elif n == "SONDA":
                v = widok_sonda(sp, d, Z)
            elif n in TABLICE:
                v = widok_tablica(sp, d, Z, n)
            else:
                v = widok_panel(sp, d, Z)
        except BLEDY_ODCZYTU as e:
            v = {"kontrole": [_k("E_ODCZYT", "odczyt", f"{n}: {type(e).__name__}: {e}")], "natywne": [], "mesh_id_z_plikow": None,
                 "spojnosc": None}
        v["kontrole"] = kon + v["kontrole"]
        v["status"] = "OK" if not v["kontrole"] else "BLOKADA"
        v["katalog_abs"] = d
        V[n] = v
    zad = [float(t) for t in karta.get("klatki_zadane_s", [])]
    ts = sorted([x["t"] for v in V.values() if v["status"] == "OK" for x in v["natywne"]] + zad)
    klatki = []
    for t in ts:
        if not klatki or t - klatki[-1] > TOL_T:
            klatki.append(t)
    m14 = None
    if V["SONDA"]["status"] == "OK":
        m14 = sonda_m14(W["SONDA"], V["SONDA"]["katalog_abs"], zn, klatki)
    wiersze = []
    for i, t in enumerate(klatki):
        for n in WIDOKI:
            sp, v = W[n], V[n]
            w = {k: "" for k in KOLUMNY}
            w.update(klatka=i, t_s=t, widok=n, zrodlo_run_id=sp["run_id"], katalog=sp["katalog"], wielkosc=sp["wielkosc"], typ=sp["typ"],
                     jednostka=sp["jednostka"])
            if v["status"] != "OK":
                w.update(status="BLOKADA", kody="+".join(sorted({k["kod"] for k in v["kontrole"]})))
                wiersze.append(w)
                continue
            w["mesh_id"] = v["mesh_id_z_plikow"]
            if n == "SONDA":
                r = m14[i]
                x = None if r["flaga"] != "OK" else {"t_zrodla": M10.czas_chwili(v["katalog_abs"], r["chwila"]),
                                                     "etykieta": f"chwila {r['chwila']}", "wartosc": r["wartosc"],
                                                     "plik": f"{r['chwila']}/p", "plik_wartosci": f"{r['chwila']}/p"}
                kod_braku = r["flaga"]
            else:
                x = _probka(v["natywne"], t)
                kod_braku = "E_BRAK_PROBKI"
            if x is None:
                w.update(status="BRAK_PROBKI", kody=kod_braku)
            else:
                pk = v["katalog_abs"] / x["plik"]
                if pk not in sha:
                    sha[pk] = sha256_file(pk)
                w.update(status="OK", etykieta_zrodla=x["etykieta"], t_zrodla_s=x["t_zrodla"], wartosc=x["wartosc"],
                         plik_klatki=_sciezka(sp, x["plik"]), sha256_klatki=sha[pk], plik_wartosci=_sciezka(sp, x["plik_wartosci"]))
            wiersze.append(w)
    ile = {s: sum(1 for w in wiersze if w["status"] == s) for s in ("OK", "BRAK_PROBKI", "BLOKADA")}
    widoki = {n: {"status": V[n]["status"], "kody": sorted({k["kod"] for k in V[n]["kontrole"]}),
                  "kontrole": [k["kontrola"] for k in V[n]["kontrole"]], "komunikaty": [k["komunikat"] for k in V[n]["kontrole"]],
                  "run_id": W[n]["run_id"], "katalog": W[n]["katalog"], "korzen": W[n].get("korzen"),
                  "mesh_id_deklarowany": W[n]["mesh_id"], "mesh_id_z_plikow": V[n]["mesh_id_z_plikow"],
                  "n_natywnych": len(V[n]["natywne"]), "spojnosc": V[n]["spojnosc"], "p_druga_Pa": V[n].get("p_druga_Pa"),
                  "wielkosc": W[n]["wielkosc"], "typ": W[n]["typ"], "jednostka": W[n]["jednostka"]} for n in WIDOKI}
    druga = V[karta["zegar_wzorcowy"]["druga_z"]].get("p_druga_Pa")
    return {"zegar": {"nazwa": karta["zegar"]["nazwa"], "znacznik_s": zn, "zrodlo_znacznika": _sciezka(W["POLE"], "constant/fvOptions"),
                      "chwila_t0": ref["chwila_t0"], "p0_Pa": ref["p0_Pa"], "A_m2": ref["A_m2"], "p_druga_Pa": druga,
                      "druga_z": karta["zegar_wzorcowy"]["druga_z"], "pliki": [_sciezka(W["POLE"], p) for p in ref["pliki"]]},
            "okno_s": okno, "klatki_s": klatki, "n_klatek": len(klatki), "n_ok": ile["OK"], "n_brak": ile["BRAK_PROBKI"],
            "n_blokada": ile["BLOKADA"], "widoki": widoki, "zakresy_zablokowane": karta.get("zakresy_zablokowane", []),
            "wiersze": wiersze, "_ref": ref}


# ======================= zapis CSV / indeks =======================
def _txt(v) -> str:
    if v is None or v == "":
        return ""
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    return str(v)


def zapisz(S: dict, d: Path, run_id: str) -> dict:
    """synchronizacja.csv (nagłówek '# meta {json}'), zegar_wzorcowy.csv, indeks.json; zwraca skróty plików."""
    d.mkdir(parents=True, exist_ok=True)
    meta = {"run_id": run_id, "zegar": S["zegar"]["nazwa"], "znacznik_s": S["zegar"]["znacznik_s"],
            "widoki": {n: {k: v[k] for k in ("status", "kody", "kontrole", "run_id", "mesh_id_z_plikow", "wielkosc", "typ", "jednostka")}
                       for n, v in S["widoki"].items()},
            "zakresy_zablokowane": [{k: z[k] for k in ("widok", "status")} for z in S["zakresy_zablokowane"]]}
    b = io.StringIO()
    b.write("# meta " + json.dumps(meta, ensure_ascii=False) + "\n")
    wr = csv.writer(b, lineterminator="\n")
    wr.writerow(KOLUMNY)
    for w in S["wiersze"]:
        wr.writerow([_txt(w[k]) for k in KOLUMNY])
    with open(d / "synchronizacja.csv", "w", encoding="utf-8", newline="") as f:
        f.write(b.getvalue())
    ref, z = S["_ref"], S["zegar"]
    p_dr = z["p_druga_Pa"]
    mr = {"run_id": run_id, "zrodlo": "funkcje solvera K06.1 (panel_srednia areaAverage p, panel_calka areaIntegrate p), t = 0 z pola zapisu t₀",
          "pliki": z["pliki"], "p0_Pa": ref["p0_Pa"], "A_m2": ref["A_m2"], "p_druga_Pa": p_dr, "druga_z": z["druga_z"],
          "dp_ref": "areaAverage(p) − p0", "F_ref": "areaIntegrate(p) − p_druga·A"}
    b = io.StringIO()
    b.write("# meta " + json.dumps(mr, ensure_ascii=False) + "\n")
    wr = csv.writer(b, lineterminator="\n")
    wr.writerow(["t_s", "t_solver_s", "dp_ref_Pa", "F_ref_N"])
    m = (ref["t_s"] >= S["okno_s"][0] - TOL_T) & (ref["t_s"] <= S["okno_s"][1] + TOL_T)
    for t, ts, pb, I in zip(ref["t_s"][m], ref["t_solver_s"][m], ref["pbar_Pa"][m], ref["I_N"][m]):
        wr.writerow([_txt(t), _txt(ts), _txt(pb - ref["p0_Pa"]), _txt(I - p_dr * ref["A_m2"])])
    with open(d / "zegar_wzorcowy.csv", "w", encoding="utf-8", newline="") as f:
        f.write(b.getvalue())
    ind = {k: v for k, v in S.items() if k not in ("wiersze", "_ref")}
    with open(d / "indeks.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(ind, ensure_ascii=False, indent=1, default=float) + "\n")
    return {p: sha256_file(d / p) for p in ("synchronizacja.csv", "zegar_wzorcowy.csv", "indeks.json")}


def czytaj_csv(path: Path) -> tuple[dict, list[dict]]:
    with open(path, encoding="utf-8", newline="") as f:
        linie = f.read().splitlines()
    meta = json.loads(linie[0][len("# meta "):]) if linie and linie[0].startswith("# meta ") else {}
    return meta, list(csv.DictReader(linie[1:] if meta else linie))


# ======================= wykres wyłącznie z CSV =======================
STYL = {"POLE": ("o", "#1f5fa8", 0), "SONDA": ("x", "#d1495b", 0), "OBC_B": ("s", "#2a9d55", 1), "OBC_S": ("^", "#7b3fa0", 1),
        "PANEL_U": ("D", "#c46a00", 2)}
MNOZNIK = {"POLE": 1.0, "SONDA": 1.0, "OBC_B": 1.0, "OBC_S": 1.0, "PANEL_U": 1e3}


def rysuj(sync_csv: Path, ref_csv: Path):
    """Figura z CSV K14.1 (bez dostępu do przebiegów źródłowych). Oś t w ms; u_x w mm."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    meta, rows = czytaj_csv(sync_csv)
    mr, ref = czytaj_csv(ref_csv)
    fig, ax = plt.subplots(3, 1, figsize=(13, 10), sharex=True, gridspec_kw={"left": 0.08, "right": 0.70, "top": 0.90, "bottom": 0.07})
    tr = np.array([float(r["t_s"]) for r in ref]) * 1e3
    ax[0].plot(tr, [float(r["dp_ref_Pa"]) for r in ref], "-", color="0.55", lw=1.2, label="REF Δp̄ funkcja solvera K06.1 (0,1 ms)", zorder=1)
    ax[1].plot(tr, [float(r["F_ref_N"]) for r in ref], "-", color="0.55", lw=1.2, label="REF F = ∫p dA − p_druga·A (0,1 ms)", zorder=1)
    for n, (mk, kol, ia) in STYL.items():
        wv = meta["widoki"][n]
        ok = [r for r in rows if r["widok"] == n and r["status"] == "OK"]
        if wv["status"] != "OK" or not ok:
            continue
        mid = wv["mesh_id_z_plikow"].split(":")[-1]
        ax[ia].plot([float(r["t_s"]) * 1e3 for r in ok], [float(r["wartosc"]) * MNOZNIK[n] for r in ok], mk, ls="none", color=kol, ms=6,
                    mfc="none" if mk in "os^D" else kol, label=f"{n} {wv['run_id'].split('-')[0]}…{wv['run_id'][-8:]} mesh {mid} ({len(ok)})",
                    zorder=3)
    ax[0].set_ylabel("Δp przyrost od zapłonu (Pa)")
    ax[1].set_ylabel("F_x na panel (N), różnica stron")
    ax[2].set_ylabel("u_x(P) węzeł 300677 (mm)")
    ax[2].set_xlabel("t od zapłonu (ms), zegar wspólny: t_solver CFD K06.1 − znacznik fvOptions")
    for a in ax:
        a.grid(alpha=0.3)
        if a.get_legend_handles_labels()[0]:
            a.legend(loc="upper left", fontsize=8)
        a.set_xlim(-3, 153)
    tk = sorted({float(r["t_s"]) for r in rows})
    for t in tk:
        ax[2].axvline(t * 1e3, color="0.85", lw=0.6, zorder=0)
    fig.suptitle(f"K14.1 synchronizacja widoków na wspólnym zegarze (TECH, niewalidowane)  {meta['run_id']}\n"
                 f"źródła: " + ", ".join(sorted({v['run_id'] for v in meta['widoki'].values()})) +
                 f"\nklatki {len(tk)} (pionowe linie w dolnym panelu), wiersze OK {sum(r['status'] == 'OK' for r in rows)}, "
                 f"BRAK_PROBKI {sum(r['status'] == 'BRAK_PROBKI' for r in rows)}, BLOKADA {sum(r['status'] == 'BLOKADA' for r in rows)}",
                 fontsize=10)
    lin = ["Widoki (status, kody):"]
    for n, wv in meta["widoki"].items():
        lin.append(f"{n}: {wv['status']}" + (f" {'+'.join(wv['kody'])} {wv['kontrole']}" if wv["status"] != "OK" else ""))
    lin += ["", "Zakresy zablokowane:"] + [f"{z['widok']}: {z['status']}" for z in meta["zakresy_zablokowane"]]
    lin += ["", "BRAK_PROBKI i BLOKADA", "nie są rysowane;", "bez interpolacji w czasie.", "",
            f"REF p0 = {mr['p0_Pa']:.3f} Pa (t₀)", f"p_druga = {mr['p_druga_Pa']:.1f} Pa ({mr['druga_z']})", f"A = {mr['A_m2']} m²"]
    fig.text(0.72, 0.88, "\n".join(lin), va="top", ha="left", fontsize=8.5, family="monospace",
             bbox={"boxstyle": "round", "fc": "#f7f7f7", "ec": "0.6"})
    return fig


def wykres(d: Path, sync_csv: Path | None = None, ref_csv: Path | None = None, png: Path | None = None) -> str:
    import matplotlib.pyplot as plt
    fig = rysuj(sync_csv or d / "synchronizacja.csv", ref_csv or d / "zegar_wzorcowy.csv")
    p = png or d / PNG
    fig.savefig(p, dpi=100, metadata={"Software": None})
    plt.close(fig)
    return sha256_file(p)


# ======================= przypadki błędne =======================
PLIKI_TABLICY = ["sily.csv", "fea.inp", "para.json", "druga.json"]
PLIKI_PANELU = PLIKI_TABLICY + ["indeks_czasu.csv", "historia.csv", "przebieg.pvd", "vtu"]


def _kopia(out: Path, root: Path, nazwa: str, run_id: str, katalog: str, pliki: list[str], index: bool = True,
           run_id_results: str | None = None) -> tuple[str, Path]:
    kr = Path(out) / "bledne" / nazwa / "korzen"
    d = kr / run_id / katalog
    d.mkdir(parents=True, exist_ok=True)
    for p in pliki:
        s = root / run_id / katalog / p
        if s.is_dir():
            shutil.copytree(s, d / p)
        else:
            shutil.copyfile(s, d / p)
    res = _J(root / run_id / "results.json")
    if run_id_results:
        res["run_id"] = run_id_results
    with open(kr / run_id / "results.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"run_id": res["run_id"], "uwaga": "K14.1: kopia minimalna results.json przebiegu źródłowego (pole run_id)"},
                           ensure_ascii=False) + "\n")
    with open(kr / "INDEX.jsonl", "w", encoding="utf-8", newline="\n") as f:
        if index:
            f.write(json.dumps({"run_id": run_id, "status": status_index(root, run_id)}, ensure_ascii=False) + "\n")
    return f"bledne/{nazwa}/korzen", d


def _przesun_wezel(path: Path) -> None:
    raw = path.read_text(encoding="utf-8")
    linie = raw.split("\n")
    i = next(j for j, ln in enumerate(linie) if ln.strip().upper().startswith("*NODE")) + 1
    c = [x.strip() for x in linie[i].split(",")]
    c[1] = repr(float(c[1]) + 0.001)
    linie[i] = ", ".join(c)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(linie))


def _przesun_kolumne(path: Path, kol: str, dt_s: float) -> None:
    with open(path, encoding="utf-8", newline="") as f:
        linie = f.read().splitlines()
    k = 0
    while linie[k].startswith("#"):
        k += 1
    rd = list(csv.reader(linie[k:]))
    j = rd[0].index(kol)
    b = io.StringIO()
    b.write("".join(ln + "\n" for ln in linie[:k]))
    wr = csv.writer(b, lineterminator="\n")
    wr.writerow(rd[0])
    for r in rd[1:]:
        r[j] = repr(float(r[j]) + dt_s)
        wr.writerow(r)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(b.getvalue())


def _zmien_naglowek(path: Path, stary: str, nowy: str) -> None:
    s = path.read_text(encoding="utf-8")
    assert s.count(stary) == 1, stary
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(s.replace(stary, nowy))


OPISY_X = {
    "X1": "karta: OBC_S deklaruje mesh_id FEA_B (stara siatka K12.3)",
    "X2": "kopia K13.4 P: fea.inp z jednym węzłem przesuniętym o 1 mm (nagłówek bez zmian)",
    "X3": "karta: POLE deklaruje mesh_id siatki CFD T37",
    "X4": "kopia K13.4 P: indeks_czasu.csv z t_s + 1 ms",
    "X5": "kopia K12.3 P_B: sily.csv z t_s + 5 ms (chwile na siatce 5 ms)",
    "X6": "kopia K12.3 P_B: nagłówek t_znacznik_s=0.002",
    "X7": "obcy run_id: kopia K12.3 P_B, results.json z run_id przebiegu roboczego",
    "X8": "przebieg nieodebrany: kopia K12.3 P_B bez wpisu w INDEX.jsonl korzenia",
    "X9": "żądana klatka 0,0125 s (poza zapisami i siatką)",
}
MESH_T37_CFD = "T37-REF-BOX:T37_CFD:6168c472b424f166"
RUN_ROBOCZY_K123 = "K12.3-20261209T123041-e56ebb1c"


def karty_x(out: Path, karta: dict, root: Path) -> dict:
    """Karty X1–X9 (kopie plików w out/bledne/Xn/korzen). Zwraca {Xn: karta}."""
    W = karta["widoki"]
    K = {}
    for n in OPISY_X:
        K[n] = copy.deepcopy(karta)
    K["X1"]["widoki"]["OBC_S"]["mesh_id"] = W["OBC_B"]["mesh_id"]
    kr, d = _kopia(out, root, "X2", W["OBC_S"]["run_id"], W["OBC_S"]["katalog"], PLIKI_PANELU)
    _przesun_wezel(d / "fea.inp")
    K["X2"]["widoki"]["OBC_S"]["korzen"] = kr
    K["X2"]["widoki"]["PANEL_U"]["korzen"] = kr
    K["X3"]["widoki"]["POLE"]["mesh_id"] = MESH_T37_CFD
    kr, d = _kopia(out, root, "X4", W["PANEL_U"]["run_id"], W["PANEL_U"]["katalog"], PLIKI_PANELU)
    _przesun_kolumne(d / "indeks_czasu.csv", "t_s", 0.001)
    K["X4"]["widoki"]["PANEL_U"]["korzen"] = kr
    kr, d = _kopia(out, root, "X5", W["OBC_B"]["run_id"], W["OBC_B"]["katalog"], PLIKI_TABLICY)
    _przesun_kolumne(d / "sily.csv", "t_s", 0.005)
    K["X5"]["widoki"]["OBC_B"]["korzen"] = kr
    kr, d = _kopia(out, root, "X6", W["OBC_B"]["run_id"], W["OBC_B"]["katalog"], PLIKI_TABLICY)
    _zmien_naglowek(d / "sily.csv", "# t_znacznik_s=0.0\n", "# t_znacznik_s=0.002\n")
    K["X6"]["widoki"]["OBC_B"]["korzen"] = kr
    kr, _ = _kopia(out, root, "X7", W["OBC_B"]["run_id"], W["OBC_B"]["katalog"], PLIKI_TABLICY, run_id_results=RUN_ROBOCZY_K123)
    K["X7"]["widoki"]["OBC_B"]["korzen"] = kr
    kr, _ = _kopia(out, root, "X8", W["OBC_B"]["run_id"], W["OBC_B"]["katalog"], PLIKI_TABLICY, index=False)
    K["X8"]["widoki"]["OBC_B"]["korzen"] = kr
    K["X9"]["klatki_zadane_s"] = [0.0125]
    for n, k in K.items():
        dx = Path(out) / "bledne" / n
        dx.mkdir(parents=True, exist_ok=True)
        with open(dx / "karta.json", "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(k, ensure_ascii=False, indent=1) + "\n")
    return K


def podsumowanie(S: dict) -> dict:
    return {"n_klatek": S["n_klatek"], "n_ok": S["n_ok"], "n_brak": S["n_brak"], "n_blokada": S["n_blokada"],
            "widoki": {n: {k: v[k] for k in ("status", "kody", "kontrole", "mesh_id_z_plikow")} for n, v in S["widoki"].items()},
            "klatki_s": S["klatki_s"]}


# ======================= przebieg =======================
def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K14.1-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    root = korzen()
    karta = _J(ROOT / KARTA_REL)
    shutil.copyfile(ROOT / KARTA_REL, out / "karta.json")
    res = {"run_id": run_id, "stage": "K14", "increment": "K14.1 synchronizacja sond, pola i panelu na wspólnym zegarze (TECH V3 częściowy)",
           "rodzaj": "TECH", "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {KARTA_REL: sha256_file(ROOT / KARTA_REL)},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k14_1"] + sys.argv[1:]),
           "korzen_zrodel": "<korzen> = ARCFLASH_RUNS albo ROOT/runs",
           "zrodla": {rid: {"status_index": status_index(root, rid), "results_sha256": sha256_file(root / rid / "results.json")}
                      for rid in sorted({w["run_id"] for w in karta["widoki"].values()})}}
    S = synchronizuj(karta, out, root)
    res["P"] = {**podsumowanie(S), "pliki_sha256": zapisz(S, out, run_id), "zegar": S["zegar"],
                "spojnosc": {n: v["spojnosc"] for n, v in S["widoki"].items()}}
    res["X"] = {}
    for n, k in karty_x(out, karta, root).items():
        SX = synchronizuj(k, out, root)
        res["X"][n] = {"opis": OPISY_X[n], **podsumowanie(SX), "pliki_sha256": zapisz(SX, out / "bledne" / n, f"{run_id}/{n}"),
                       "komunikaty": {m: v["komunikaty"] for m, v in SX["widoki"].items() if v["komunikaty"]}}
    res["zakres"] = ("TECH V3 częściowy: wspólny zegar i indeks klatek pięciu widoków z odebranych przebiegów TECH (K06.1, K12.3, K13.4); "
                     "bez klapy (BLOCKED), bez pomiaru (EXP BLOCKED: T35, D03 v2), bez sceny 3D i animacji (WIZ-01.3–01.5 odłożone).")
    try:
        res["wykres"] = {"plik": PNG, "sha256": wykres(out), "zrodla": ["synchronizacja.csv", "zegar_wzorcowy.csv"]}
    except Exception as e:  # wykres nie może wywrócić przebiegu — brak obrazu wykrywa test G
        res["wykres"] = {"blad": repr(e)}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    with open(out / "results.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(res, indent=2, ensure_ascii=False, default=float) + "\n")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--wykres", default=None, help="narysować wykres z CSV istniejącego katalogu przebiegu (do pliku K14_1_wykres_odtw.png)")
    a = ap.parse_args(argv)
    if a.wykres:
        d = Path(a.wykres)
        print(wykres(d, png=d / "K14_1_wykres_odtw.png"))
        return
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()
