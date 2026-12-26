"""Przebieg K13.4 — panel w CCX (TECH V3): płyta S4 panelu x_max pod obciążeniem T54 z pola ściennego K06.1 (łańcuch K12.3: M04 → M10
→ M06 → M12 → M13) na siatce konstrukcyjnej FEA_S; CCX 2.22 statyka w krokach (koniec kroku = t_k od zapłonu) i drgania własne;
rekord punktu, składowej i czasu; eksport FRD → VTU/PVD z indeksem (M13 `eksport_frd`), odczyt VTK; przypadki błędne X1–X3.

Uruchomienie:  python -X utf8 -m arcflash.k13_4 [--runs runs]
Kryteria: raporty/K13_4_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/K13_4_wzorzec.json). Pole „analityka” to własny
rachunek kodu z kart (wykres, raport kodu); test porównuje go z wzorcem niezależnym.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import shutil
import sys
import textwrap
from pathlib import Path

import numpy as np

from . import bc, encje, k12_2, k12_3, oss, panel
from . import eksport_frd as EKS
from . import karty_ccx as M13
from . import material as M05
from . import wyniki_cfd as M10
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

FIX = ROOT / "inputs/fixture_TECH/K13_4"
KARTA = FIX / "karta_K13_4.json"
SPEC_REL = "raporty/K13_4_specyfikacja.md"
ZBIOR = panel.ZBIOR
RODZAJ = "statyka liniowa w krokach (CCX *STATIC): koniec kroku k = t_k siatki FEA, obciążenie quasi-statyczne"
STAN = "obciążenie quasi-statyczne: tabela M12 w chwili t_s"
N_NAVIER = 199
TOL_T_S = 1e-9
NAGLOWEK_HIST = ("t_s", "krok", "przyrost", "u_x_P_m", "u_y_P_m", "u_z_P_m", "RF_x_N", "F_x_tabeli_N", "F_x_podpory_N")

_rel, sciezka, _zapisz, _J = k12_2._rel, k12_2.sciezka, k12_2._zapisz, k12_2._J


# ======================= własny rachunek kodu (raport i wykres; test ma wzorzec niezależny) =======================
def analityka(E: float, nu: float, rho: float, h: float, a: float, b: float) -> dict:
    """Płyta Kirchhoffa SS a × b: D, w/q w środku (Navier, m, n nieparzyste ≤ N_NAVIER), f₁₁."""
    D = E * h ** 3 / (12 * (1 - nu ** 2))
    s = 0.0
    for m in range(1, N_NAVIER + 1, 2):
        for n in range(1, N_NAVIER + 1, 2):
            s += (-1) ** ((m + n) // 2 - 1) / (m * n * ((m / a) ** 2 + (n / b) ** 2) ** 2)
    f11 = math.pi / 2 * (1 / a ** 2 + 1 / b ** 2) * math.sqrt(D / (rho * h))
    return {"D_Nm": D, "w_na_q_m_Pa": 16 / (math.pi ** 6 * D) * s, "f11_Hz": f11, "a_m": a, "b_m": b, "h_m": h, "A_m2": a * b,
            "N_NAVIER": N_NAVIER}


def w_linii(y: np.ndarray, a: float, b: float, D: float, q: float) -> np.ndarray:
    """Navier: ugięcie wzdłuż linii z = b/2 (wykres)."""
    w = np.zeros_like(y, dtype=float)
    for m in range(1, 80, 2):
        for n in range(1, 80, 2):
            w += np.sin(m * np.pi * y / a) * np.sin(n * np.pi / 2) / (m * n * ((m / a) ** 2 + (n / b) ** 2) ** 2)
    return 16 * q / (np.pi ** 6 * D) * w


# ======================= para K06.1 ↔ FEA_S (M04, jak K12.3) =======================
def para_s(inp: Path, d: Path) -> dict:
    """Eksport CFD (kopia K06.1) i eksport FEA_S przez `opisz_* → mapa_eksportu → sprawdz_eksport`, potem `sprawdz_pare`."""
    karta, k123, rb, k43 = _J(KARTA), _J(k12_3.KARTA), _J(k12_3.REFBOX), _J(k12_3.T43)
    ks = karta["siatka_konstrukcji"]
    n = [float(v) for v in rb["panel"]["normal"]]
    dc = k12_3.deklaracje_cfd(k123, n)
    oc = encje.opisz_polymesh(k12_3.CASE, k43["case_id"], k43["siatki"][0]["id"], dc)
    gm = _J(k12_3.K061 / "cfd/gmsh/mapa_gmsh.json")
    mc = encje.mapa_eksportu(oc, gm["grupy"], gm["siatka"], k123["rama"])
    bl_c = encje.sprawdz_eksport(mc, oc, dc)
    df = [{"nazwa": ZBIOR, "rodzaj": "ELSET+NSET", "wymagana": True, "normalna": n}]
    of = encje.opisz_inp(inp, ks["case_id"], ks["id"], df)
    A = float(rb["dimensions_m"]["y"]) * float(rb["dimensions_m"]["z"])
    sf = {"id": ks["id"], "typ": ks["typ"], "n_y": ks["n_y"], "n_z": ks["n_z"]}
    mf = encje.mapa_eksportu(of, {k: {"A_geo_m2": A} for k in of["encje"]}, sf, k123["rama"])
    bl_f = encje.sprawdz_eksport(mf, of, df)
    p = {"nazwa": ZBIOR, "CFD": k123["plat"], "FEA": ZBIOR}
    bl_p = encje.sprawdz_pare(mc, mf, p) if not (bl_c or bl_f) else []
    d.mkdir(parents=True, exist_ok=True)
    _zapisz(d / "mapa_CFD.json", mc)
    _zapisz(d / "mapa_FEA.json", mf)
    bledy = bl_c + bl_f + bl_p
    wyn = {"warstwa": "M04", "fea": "S", "mesh_id_CFD": mc["mesh_id"], "mesh_id_FEA": mf["mesh_id"],
           "FEA": {k: mf["encje"].get(ZBIOR, {}).get(k) for k in ("n_elementow", "n_wezlow", "pole_m2", "wektor_pola_m2", "obwiednia_m")}}
    if bledy:
        return {**wyn, "status": "ODMOWA", "kody": sorted({b["kod"] for b in bledy}), "bledy": bledy}
    _zapisz(d / "para.json", {"para": p, "CFD": {"mesh_id": mc["mesh_id"], "encja": mc["encje"][p["CFD"]]},
                              "FEA": {"mesh_id": mf["mesh_id"], "encja": mf["encje"][p["FEA"]]}, "rama": k123["rama"],
                              "uwaga": "K13.4: para siatka CFD K06.1 ↔ FEA_S (siatka konstrukcyjna panelu), adapter M04 jak K12.3"})
    return {**wyn, "status": "PRZYJETA"}


# ======================= wywołanie przypadku =======================
def _odmowa(warstwa: str, e, d: Path) -> dict:
    return {"status": "ODMOWA", "warstwa": warstwa, "kody": sorted({b["kod"] for b in e.bledy}), "bledy": e.bledy,
            "pliki": sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file())}


def _blizszy(slownik: dict, t: float):
    k = min(slownik, key=lambda x: abs(x - t)) if slownik else None
    return slownik[k] if k is not None and abs(k - t) <= TOL_T_S else None


def _wezly_P_frd(W: dict, xyz, h: float) -> list[int]:
    """Węzły rozwinięte powłoki w P: te same (y, z), |x − x_P| ≤ h/2 (+1e-9)."""
    return sorted(n for n, x in W.items() if abs(x[1] - xyz[1]) <= 1e-9 and abs(x[2] - xyz[2]) <= 1e-9 and abs(x[0] - xyz[0]) <= h / 2 + 1e-9)


def wywolaj(wyw: dict, out: Path) -> dict:
    """Wywołanie z `wywolanie.json` (używają go też testy X i R): podpory i punkt (M13) → obciążenie (M12 albo gotowa tabela → M13)
    → materiał M05, decki [→ CCX statyka/częstość → odczyt → eksport FRD → VTU/PVD → VTK]."""
    d = out / wyw["katalog"]
    d.mkdir(parents=True, exist_ok=True)
    karta = _J(sciezka(wyw["karta"], out))
    inp = sciezka(wyw["inp"], out)
    try:
        pod = M13.podpory_brzegu(inp, ZBIOR, wyw["podpory"])
        nP = M13.wezel_punktu(inp, wyw["punkt_m"])
    except M13.KartyError as e:
        return _odmowa("M13", e, d)
    if wyw["obciazenie"] == "M12":
        r = k12_2.wywolaj({k: wyw[k] for k in ("katalog", "inp", "case_cfd", "seria", "sciana", "druga", "para", "O_m", "siatka_s",
                                               "tol_impulsu", "rama_celu")} | {"warstwa": "M12", "ccx": False}, out)
        if r["status"] != "PRZYJETY":
            return {**r, "pliki": sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file())}
        sily = d / "sily.csv"
    else:
        sily = sciezka(wyw["sily"], out)
        try:
            M13.karta_historii(sily, inp, ZBIOR, wyw["rama_celu"], d)
        except M13.KartyError as e:
            return _odmowa("M13", e, d)
    shutil.copyfile(inp, d / "fea.inp")
    stal, braki = M05.wczytaj_stal(_J(ROOT / karta["karta_stali"]))
    if stal is None:
        return {"status": "ODMOWA", "warstwa": "M05", "kody": sorted({b["kod"] for b in braki}), "bledy": braki}
    mat = M05.eksport_ccx(stal, d / "material.inp", karta["material_ccx"], z_plastycznoscia=False)
    h = float(_J(ROOT / karta["karta_K12_3"])["konstrukcja"]["grubosc_m"])
    G = [float(x) for x in wyw["siatka_s"]]
    (d / "stat.inp").write_text(M13.deck_panelu("statyka", "fea.inp", pod, nP, h, G, nazwa_ccx=karta["material_ccx"]), encoding="utf-8",
                                newline="\n")
    (d / "freq.inp").write_text(M13.deck_panelu("czestosc", "fea.inp", pod, nP, h, nazwa_ccx=karta["material_ccx"],
                                                n_postaci=int(karta["czestosc"]["n_postaci"])), encoding="utf-8", newline="\n")
    Wi = encje.czytaj_inp(inp)
    rb = _J(k12_3.REFBOX)
    a, b = float(rb["dimensions_m"]["y"]), float(rb["dimensions_m"]["z"])
    an = analityka(stal.E, stal.nu, stal.rho, h, a, b)
    pkt = {"mesh_id": Wi["naglowek_mesh_id"], "node_id": nP, "xyz_m": [float(v) for v in Wi["wezly"][nP]], "skladowa": karta["punkt"]["skladowa"],
           "dof": M13.SKLADOWE.index(karta["punkt"]["skladowa"]) + 1, "jednostka": "m", "nset_decku": "PUNKT"}
    res = {"status": "PRZYJETY", "mesh_id": Wi["naglowek_mesh_id"], "n_wezlow": len(Wi["wezly"]), "n_elementow": len(Wi["elementy"]),
           "material": mat, "grubosc_m": h, "podpory": {"nset": pod["nset"], "dof": pod["dof"], "n_wezlow": len(pod["wezly"])},
           "punkt": pkt, "analityka": an, "sily_sha256": sha256_file(sily)}
    if not wyw.get("ccx"):
        return res
    res["ccx"] = {}
    i_s = pkt["dof"] - 1
    if "stat" in wyw["ccx"]:
        c = M13.uruchom_ccx(d, "stat")
        res["ccx"]["stat"] = c
        res["kompletnosc"] = M13.kompletnosc(d, "stat", G[-1], c["kod"])
        if (d / "stat.dat").exists():
            U = [x for x in M13.czytaj_przemieszczenia(d / "stat.dat", "PUNKT") if x["postac"] is None]
            R = {r["czas"]: r for r in M13.czytaj_reakcje(d / "stat.dat", M13.NSET_PODPOR)}
            sta = M13.czytaj_sta(d / "stat.sta") if (d / "stat.sta").exists() else []
            tab = {r["t_s"]: r for r in M13.obciazenie_tabeli(sily, inp, ZBIOR, wyw["O_m"])}
            H = []
            for x in U:
                t = x["czas"]
                u = x["U"].get(nP)
                kp = M13.krok_przyrost(sta, t) or {}
                rr, tb = _blizszy(R, t), _blizszy(tab, t)
                H.append({"t_s": t, "krok": kp.get("krok"), "przyrost": kp.get("przyrost"), "u_x_P_m": u[0], "u_y_P_m": u[1], "u_z_P_m": u[2],
                          "RF_x_N": None if rr is None or rr["suma"] is None else rr["suma"][0],
                          "F_x_tabeli_N": None if tb is None else tb["F_wolne_N"][0] + tb["F_podpory_N"][0],
                          "F_x_podpory_N": None if tb is None else tb["F_podpory_N"][0]})
            _csv(d / "historia.csv", H)
            res["historia"] = H
            if H:
                k = H[-1]
                # wzorzec niezależny od badanych kart (uzupełnienie 1): q(t) = F_CFD(t)/A, zwrot dodatni = normalna karty REF-BOX
                cfd = k12_3.calka_cfd(float(_J(sciezka(wyw["druga"], out))["wartosc"]))
                sgn = float(rb["panel"]["normal"][i_s])
                q = [sgn * float(np.interp(w["t_s"], cfd["t_s"], cfd["F_N"])) / an["A_m2"] for w in H]
                s_u = an["w_na_q_m_Pa"] * q[-1] if q[-1] else None
                e_t = [None if (qq is None or not s_u) else (w["u_x_P_m"] - an["w_na_q_m_Pa"] * qq) / abs(s_u) for w, qq in zip(H, q)]
                res["rekord"] = {**pkt, "wartosc_m": k["u_x_P_m"] if i_s == 0 else [k["u_x_P_m"], k["u_y_P_m"], k["u_z_P_m"]][i_s],
                                 "u_m": [k["u_x_P_m"], k["u_y_P_m"], k["u_z_P_m"]], "t_s": k["t_s"], "czas_ccx": k["t_s"], "krok": k["krok"],
                                 "przyrost": k["przyrost"], "plik": "stat.dat", "rodzaj_stanu": RODZAJ,
                                 "czas": "t_s od zapłonu = czas całkowity CCX (amplitudy TIME=TOTAL TIME, koniec kroku k = t_k)"}
                res["raport_kodu"] = {"q_T_Pa": q[-1], "w_ref_T_m": s_u, "e_K1": None if not s_u else (k["u_x_P_m"] - s_u) / s_u,
                                      "e_K1t_max": max((abs(v) for v in e_t if v is not None), default=None),
                                      "F_podpory_udzial": None if not k["F_x_tabeli_N"] else k["F_x_podpory_N"] / k["F_x_tabeli_N"],
                                      "male_u": max(abs(w["u_x_P_m"]) for w in H) / h}
    if "freq" in wyw["ccx"]:
        c = M13.uruchom_ccx(d, "freq")
        res["ccx"]["freq"] = c
        if (d / "freq.dat").exists():
            ks = {x["postac"]: x["U"].get(nP) for x in M13.czytaj_przemieszczenia(d / "freq.dat", "PUNKT") if x["postac"] is not None}
            po = []
            for r in M13.czytaj_czestosci(d / "freq.dat"):
                u = ks.get(r["nr"])
                po.append({**r, "node_id": nP, "ksztalt_P": u,
                           "skladowa_dominujaca": None if u is None else M13.SKLADOWE[max(range(3), key=lambda i: abs(u[i]))]})
            res["postacie"] = po
            if po:
                res["raport_kodu"] = {**res.get("raport_kodu", {}), "f1_Hz": po[0]["f_Hz"], "e_K2": (po[0]["f_Hz"] - an["f11_Hz"]) / an["f11_Hz"],
                                      "f1_razy_T": po[0]["f_Hz"] * (G[-1] - G[0])}
    if wyw.get("eksport") and (d / "stat.frd").exists():
        res.update(_eksport(d, karta, wyw, res, sily, inp, h))
    res["pliki"] = sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file() and "vtu" not in p.parts)
    return res


def _eksport(d: Path, karta: dict, wyw: dict, res: dict, sily: Path, inp: Path, h: float) -> dict:
    tab = {r["t_s"]: r["F_wolne_N"][0] + r["F_podpory_N"][0] for r in M13.obciazenie_tabeli(sily, inp, ZBIOR, wyw["O_m"])}

    def stan(t: float, krok: int):
        return STAN, None, _blizszy(tab, t)
    pkt = res["punkt"]
    opis = {"mesh_id": res["mesh_id"], "jednostki": karta["jednostki"], "t0": karta["czas"]["t0"], "punkt_odczytu": pkt,
            "czas": {"jednostka": "s", "rodzaj": karta["czas"]["rodzaj"] + " (t_s = czas całkowity CCX, amplitudy TIME=TOTAL TIME)",
                     "identyfikacja_chwili": "(faza, klatka_frd) i t_s; jedna faza, klatka FRD = krok CCX"},
            "wezly": "węzły rozwinięte powłoki CCX 2.22 (C3D8, x = x_P ± h/2); węzeł pierwotny S4 tylko w .dat",
            "stan_obciazenia": "F_zadana_N = ΣF_x tabeli M12 w t_s (wszystkie węzły, w tym podpory)"}
    try:
        e = EKS.eksport([{"faza": 1, "frd": d / "stat.frd"}], karta["pola"], d, stan, opis=opis, rodzaj_analizy=RODZAJ)
    except M13.KartyError as ex:
        return {"eksport": _odmowa("M13 eksport", ex, d)}
    Wr = e["wiersze"]
    uP = EKS.u_w_punkcie(d, Wr, pkt["xyz_m"])
    xv = [float(v) for v in oss.read_vtu(d / Wr[0]["plik_vtu"])["punkty"][uP["id_punktu_vtu"]]]
    F = e["frd"][0]["frd"]
    nf = min(F["wezly"], key=lambda n: sum((F["wezly"][n][i] - xv[i]) ** 2 for i in range(3)))
    s_u = abs(res.get("raport_kodu", {}).get("w_ref_T_m") or 0.0)
    frd_u = [F["klatki"][w["klatka_frd"] - 1]["DISP"][nf] for w in Wr]
    e_k = max(max(abs(x - y) for x, y in zip(a_, b_)) for a_, b_ in zip(uP["U"], frd_u)) / s_u if s_u else None
    wP = _wezly_P_frd(F["wezly"], pkt["xyz_m"], h)
    Hd = {w["t_s"]: w["u_x_P_m"] for w in res.get("historia", [])}
    e_d = max(abs(F["klatki"][w["klatka_frd"] - 1]["DISP"][n][0] - Hd[w["t_s"]]) for w in Wr for n in wP if w["t_s"] in Hd) / s_u if s_u and wP else None
    vtk = EKS.odczyt_vtk(d, pkt["xyz_m"])
    return {"eksport": {"status": "EKSPORT", "n_chwil": len(Wr), "konwersja": e["konwersja"], "tablice": e["tablice"]},
            "konwersja_kodu": {"id_punktu_vtu": uP["id_punktu_vtu"], "xyz_punktu_vtu": xv, "odleglosc_m": uP["odleglosc_m"], "wezel_frd": nf,
                               "e_max_skali_u": e_k, "wezly_P_frd": wP, "e_dat_frd_skali_u": e_d},
            "vtk": vtk}


def _csv(path: Path, wiersze: list[dict]) -> None:
    lin = [",".join(NAGLOWEK_HIST)]
    for w in wiersze:
        lin.append(",".join("" if w[k] is None else (str(w[k]) if isinstance(w[k], int) else repr(float(w[k]))) for k in NAGLOWEK_HIST))
    path.write_text("\n".join(lin) + "\n", encoding="utf-8", newline="\n")


def _zapisz_wywolanie(out: Path, d: Path, wyw: dict) -> dict:
    wyw = {"katalog": _rel(d, out)[len("<przebieg>/"):], **wyw}
    _zapisz(d / "wywolanie.json", wyw)
    r = wywolaj(wyw, out)
    _zapisz(d / "wynik.json", r)
    return {"wywolanie": f"{wyw['katalog']}/wywolanie.json", **r}


# ======================= przypadki =======================
def _odwroc_znak(src: Path, dst: Path) -> None:
    """X1: tabela sił z odwróconym znakiem (zamiana strony po M12; nagłówek i komentarze bez zmian)."""
    lin = []
    for ln in src.read_text(encoding="utf-8").splitlines():
        c = ln.split(",")
        if not ln.startswith("#") and len(c) == 6 and c[4] != "F":
            c[4] = repr(-float(c[4]) + 0.0)
            ln = ",".join(c)
        lin.append(ln)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(lin) + "\n", encoding="utf-8", newline="\n")


def przypadki(out: Path) -> dict:
    karta, k123, rb = _J(KARTA), _J(k12_3.KARTA), _J(k12_3.REFBOX)
    res = {}
    # --- siatka konstrukcyjna i pary
    inp_S = out / "model" / "FEA_S.inp"
    inp_S.parent.mkdir(parents=True, exist_ok=True)
    res["siatka_S"] = panel.siatka_panelu(karta["siatka_konstrukcji"], rb, inp_S)
    res["siatka_S"]["plik"] = _rel(inp_S, out)
    res["para"] = {"S": para_s(inp_S, out / "para_S"),
                   "B": k12_3.para("B", k123["plat"], out / "para_B")}
    # --- źródło K06.1 i strony ściany (M06), jak K12.3
    stan = bc.z_karty_przypadku(k12_3.REFBOX)
    z = k123["zrodlo"]
    druga, sciana = k12_3.strony(stan, z["sciana"], z["region_gazu"])
    k43 = _J(k12_3.T43)
    mid_cfd = encje.mesh_id_polymesh(k12_3.CASE, k43["case_id"], k43["siatki"][0]["id"])
    tz = k12_3.znacznik_fvoptions(k12_3.CASE / "constant/fvOptions")
    seria = M10.seria_scian(k12_3.CASE, ZBIOR, z["chwile"], mid_cfd, z["zegar"], tz, z["region_gazu"])
    G = k12_2.siatka(k123["siatka_FEA"]["dt_s"], k123["siatka_FEA"]["t_koniec_s"])
    cfd = k12_3.calka_cfd(druga["wartosc"])
    res.update(siatka_s=G, znacznik_s=tz, druga=druga, sciana=sciana,
               cfd={"A_m2": cfd["A_m2"], "Fx_siatka_N": [float(np.interp(t, cfd["t_s"], cfd["F_N"])) for t in G]})
    P_xyz = panel.punkt_srodka(rb)

    def wyw_bazowe(nazwa: str, fea: str, inp: Path, **kw) -> dict:
        d = out / nazwa
        pd = out / f"para_{fea}" / "para.json"
        for k, v in (("seria", seria), ("sciana", sciana), ("druga", druga)):
            _zapisz(d / f"{k}.json", v)
        if pd.exists():
            shutil.copyfile(pd, d / "para.json")
        return {"karta": _rel(KARTA, out), "siatka_FEA": fea, "inp": _rel(inp, out), "obciazenie": "M12", "case_cfd": _rel(k12_3.CASE, out),
                "seria": _rel(d / "seria.json", out), "sciana": _rel(d / "sciana.json", out), "druga": _rel(d / "druga.json", out),
                "para": _rel(d / "para.json", out), "O_m": k123["punkt_momentu_m"], "siatka_s": G, "tol_impulsu": k123["tol_impulsu"],
                "rama_celu": k123["rama"]["id"], "podpory": karta["podpory"], "punkt_m": P_xyz, "ccx": ["stat", "freq"], "eksport": True, **kw}

    if res["para"]["S"]["status"] == "PRZYJETA":
        res["P"] = _zapisz_wywolanie(out, out / "P", wyw_bazowe("P", "S", inp_S))
    else:
        res["P"] = {"status": "BRAK_WEJSCIA", "opis": f"para S odrzucona ({res['para']['S'].get('kody')})"}
    X = {}
    if (out / "P" / "sily.csv").exists():
        _odwroc_znak(out / "P" / "sily.csv", out / "bledne" / "X1" / "sily_odwrocone.csv")
        X["X1"] = _zapisz_wywolanie(out, out / "bledne/X1", {
            **{k: v for k, v in wyw_bazowe("bledne/X1", "S", inp_S).items() if k not in ("seria", "sciana", "para", "case_cfd")},
            "obciazenie": "tabela", "sily": _rel(out / "bledne/X1/sily_odwrocone.csv", out), "ccx": ["stat"], "eksport": False})
    else:
        X["X1"] = {"status": "BRAK_WEJSCIA", "opis": "brak P/sily.csv"}
    X["X2a"] = _zapisz_wywolanie(out, out / "bledne/X2a", wyw_bazowe("bledne/X2a", "S", inp_S, podpory=None))
    X["X2b"] = _zapisz_wywolanie(out, out / "bledne/X2b", wyw_bazowe("bledne/X2b", "S", inp_S, podpory={**karta["podpory"], "dof": [1]}))
    if res["para"]["B"]["status"] == "PRZYJETA":
        X["X3"] = _zapisz_wywolanie(out, out / "bledne/X3", wyw_bazowe("bledne/X3", "B", k12_3.INP["B"], eksport=False))
    else:
        X["X3"] = {"status": "BRAK_WEJSCIA", "opis": f"para B odrzucona ({res['para']['B'].get('kody')})"}
    opis = {"X1": "zła strona / znak obciążenia: tabela sił P z odwróconym znakiem (zamiana strony po M12)",
            "X2a": "brak podpór", "X2b": "podpory tylko DOF 1",
            "X3": "siatka transferowa FEA_B (S4 10×8) jako model konstrukcji, ten sam łańcuch"}
    for k, v in X.items():
        v["opis"] = opis[k]
    res["bledne"] = X
    return res


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K13.4-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    k = _J(KARTA)
    wej = [KARTA, k12_3.KARTA, k12_3.REFBOX, ROOT / k["karta_stali"], k12_3.INP["B"], k12_3.CALKA, ROOT / M13.SKRYPT_CCX,
           ROOT / EKS.SKRYPT_VTU, ROOT / EKS.SKRYPT_VTK]
    res = {"run_id": run_id, "stage": "K13", "increment": "K13.4 panel w CCX: płyta S4 pod obciążeniem T54 z pełnego transferu (T14 panel, "
                                                         "eksport T46 panel)",
           "rodzaj": "TECH", "wariant": "V3", "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in wej},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k13_4"] + sys.argv[1:])}
    res.update(przypadki(out))
    wsz = [res["P"], *res["bledne"].values()]
    res["env"]["ccx"] = sorted({c["wersja"] for v in wsz for c in (v.get("ccx") or {}).values() if c.get("wersja")})
    res["env"]["ccx2paraview"] = sorted({c["wersje"] for v in wsz for c in (v.get("eksport") or {}).get("konwersja", []) if c.get("wersje")})
    vo = out / "P" / "vtk_odczyt.json"
    res["env"]["vtk_odczyt"] = json.loads(vo.read_text())["vtk"] if vo.exists() else None
    res["zakres"] = ("TECH V3: panel x_max REF-BOX (0,5 × 0,4 m) jako płyta stalowa 3 mm S4 40×32 (FEA_S), podpory brzegu DOF 1–3 (swobodne "
                     "podparcie); obciążenie T54 z pola ściennego K06.1 łańcuchem K12.3 (M04 → M10 → M06 → M12 → M13); CCX 2.22 statyka w 20 "
                     "krokach (t_k od zapłonu) i *FREQUENCY; eksport ccx2paraview → przebieg.pvd + indeks; odczyt VTK. Quasi-statyka: bez "
                     "dynamiki, plastyczności i pomiaru.")
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    try:
        _plot(out, res)
    except Exception as e:  # wykres nie może wywrócić przebiegu — brak obrazu wykrywa test
        (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    return out


# ======================= wykres =======================
def _plot(out: Path, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P = res["P"]
    an = P["analityka"]
    fig, ax = plt.subplots(1, 3, figsize=(21, 6.8), gridspec_kw={"width_ratios": [1.1, 1.0, 0.9]})
    # (1) u_x(P, t)
    t_w = np.array(res["siatka_s"])
    Fc = np.array(res["cfd"]["Fx_siatka_N"])
    ax[0].plot(t_w * 1e3, an["w_na_q_m_Pa"] * Fc / an["A_m2"] * 1e6, "k--", lw=1, label="wzorzec: Navier (płyta SS) × q(t), q = F_CFD(t)/A")
    for v, et, kol, mk in ((P, "P: FEA_S 40×32, u_x(P) z stat.dat", "C0", "o"), (res["bledne"].get("X3", {}), "X3: FEA_B 10×8 (siatka transferowa)", "C3", "s"),
                           (res["bledne"].get("X1", {}), "X1: znak odwrócony", "C1", "v")):
        H = v.get("historia") or []
        if H:
            ax[0].plot([0] + [w["t_s"] * 1e3 for w in H], [0] + [w["u_x_P_m"] * 1e6 for w in H], mk + "-", ms=3.5, lw=1, color=kol, label=et)
    ix = _indeks(out / "P")
    if ix:
        uP = EKS.u_w_punkcie(out / "P", ix, P["punkt"]["xyz_m"])
        ax[0].plot([float(w["t_s"]) * 1e3 for w in ix], [u[0] * 1e6 for u in uP["U"]], "x", ms=7, color="C2", label="P: u_x z VTU (przebieg.pvd)")
    r = P.get("rekord")
    if r:
        ax[0].annotate(f"P: węzeł {r['node_id']} {tuple(round(v, 3) for v in r['xyz_m'])} m, {r['skladowa']},\n"
                       f"t = {r['t_s']:g} s (krok {r['krok']}, przyrost {r['przyrost']}): {r['wartosc_m'] * 1e6:.4f} µm",
                       (r["t_s"] * 1e3, r["wartosc_m"] * 1e6), xytext=(8, 40), textcoords="offset points", fontsize=8,
                       arrowprops={"arrowstyle": "->", "lw": 0.6})
    ax[0].set_xlabel("t_s od zapłonu [ms] (koniec kroku statycznego CCX)")
    ax[0].set_ylabel("u_x w środku panelu [µm] (+x = na zewnątrz)")
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=7.5, loc="upper left")
    ax[0].set_title("Ugięcie środka panelu w czasie (quasi-statyka, obciążenie T54 z K06.1)", fontsize=10)
    # (2) linia z = b/2 w t = 0,1 s z VTU
    if ix:
        v = oss.read_vtu(out / "P" / ix[-1]["plik_vtu"])
        X = v["punkty"].astype(float)
        zc = P["punkt"]["xyz_m"][2]
        m = (np.abs(X[:, 2] - zc) < 1e-6) & (X[:, 0] > P["punkt"]["xyz_m"][0])
        o = np.argsort(X[m, 1])
        ax[1].plot(X[m, 1][o], v["PointData"]["U"][m][o, 0] * 1e6, "o", ms=3, color="C0", label="P: u_x z VTU (węzły rozwinięte x = 0,5 + h/2), t = 0,1 s")
        y = np.linspace(0, an["a_m"], 201)
        ax[1].plot(y, w_linii(y, an["a_m"], an["b_m"], an["D_Nm"], Fc[-1] / an["A_m2"]) * 1e6, "k-", lw=1, label="Navier, linia z = b/2")
    ax[1].set_xlabel("y [m] (z = 0,2 m)")
    ax[1].set_ylabel("u_x [µm]")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=7.5, loc="lower center")
    ax[1].set_title("Linia ugięcia przez środek panelu w t = 0,1 s", fontsize=10)
    # (3) tekst
    ax[2].axis("off")
    rk = P.get("raport_kodu", {})
    lin = [f"Przebieg {res['run_id']}", f"CCX: {', '.join(res['env'].get('ccx', []))}", f"ccx2paraview: {', '.join(res['env'].get('ccx2paraview', []))}",
           f"VTK (odczyt): {res['env'].get('vtk_odczyt')}", "", f"FEA_S: {P.get('mesh_id')}", f"  {P.get('n_wezlow')} węzłów, {P.get('n_elementow')} S4, h = {P.get('grubosc_m')} m",
           f"  podpory: brzeg {P.get('podpory', {}).get('n_wezlow')} węzłów, DOF {P.get('podpory', {}).get('dof')}"]
    if rk:
        lin += [f"Raport kodu (ocenia test wobec wzorca niezależnego):",
                f"  u_x(P, 0,1 s) wobec Naviera: {rk.get('e_K1', float('nan')) * 100:+.3f}% (próg 2%)",
                f"  maks. błąd historii: {rk.get('e_K1t_max', float('nan')) * 100:.3f}% skali (próg 2%)",
                f"  f₁ = {rk.get('f1_Hz', float('nan')):.3f} Hz wobec f₁₁ {an['f11_Hz']:.3f}: {rk.get('e_K2', float('nan')) * 100:+.3f}% (próg 3%)",
                f"  f₁·T = {rk.get('f1_razy_T', float('nan')):.2f} (quasi-statyka), w/h = {rk.get('male_u', float('nan')):.4f}",
                f"  siła węzłów podpór: {rk.get('F_podpory_udzial', float('nan')) * 100:.2f}% ΣF_x"]
    kk = P.get("konwersja_kodu")
    if kk:
        lin.append(f"  eksport: {P['eksport'].get('n_chwil')} chwil, FRD↔VTU {kk['e_max_skali_u']:.2g} s_u, .dat↔FRD {kk['e_dat_frd_skali_u']:.2g} s_u")
    lin += ["", "Przypadki błędne:"]
    for k_, v in res["bledne"].items():
        if v["status"] == "ODMOWA":
            s = f"ODMOWA {v['warstwa']} {','.join(v['kody'])}"
        elif v.get("raport_kodu"):
            r_ = v["raport_kodu"]
            s = f"K1 {r_.get('e_K1', float('nan')) * 100:+.1f}%" + (f", K2 {r_['e_K2'] * 100:+.1f}%" if "e_K2" in r_ else "")
        else:
            s = v["status"]
        lin += textwrap.wrap(f" {k_} {v['opis']}:", 70, subsequent_indent="     ") + [f"     {s}"]
    ax[2].text(0, 1, "\n".join(lin), va="top", ha="left", fontsize=8.2, family="DejaVu Sans")
    fig.suptitle("K13.4 (T14 panel, T46 panel; TECH V3): panel x_max jako płyta S4 w CCX 2.22 — obciążenie T54 z pola ściennego K06.1 "
                 "(łańcuch K12.3), eksport FRD → VTU/PVD", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out / "K13_4_przebieg.png", dpi=110)
    plt.close(fig)


def _indeks(d: Path) -> list[dict]:
    import csv
    p = d / "indeks_czasu.csv"
    if not p.exists():
        return []
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()
