"""Przebieg K12.3 — pełny transfer T54 V3 z pola ściennego K06.1 i T39 w K12 (TECH V3).

Łańcuch: kopia K06.1 (siatka, p na płacie co 0,01 s, areaIntegrate co 0,1 ms) → para siatek K06.1 ↔ FEA (adapter M04 z K05.3)
→ M10 `seria_scian` → M06 (druga strona i karta ściany z karty REF-BOX) → M12 `mapuj_historie` (siatka 5 ms, kontrola impulsu)
→ M13 `*AMPLITUDE`/`*CLOAD` → CCX 2.22 (statyka w krokach) → reakcje. Niezależna całka CFD z `surfaceFieldValue.dat`.
T39: karty W1/W2 z K04.1 → M06 → M12 `mapuj` (jedna chwila) → `*CLOAD`. Przypadki błędne X1a–X3d.

Uruchomienie:  python -X utf8 -m arcflash.k12_3 [--runs runs]
Kryteria: raporty/K12_3_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/K12_3_wzorzec.json).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

import numpy as np

from . import bc, encje, k12_2
from . import karty_ccx as M13
from . import mapowanie as M12
from . import power
from . import wyniki_cfd as M10
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

FIX = ROOT / "inputs/fixture_TECH/K12_3"
KARTA = FIX / "karta_K12_3.json"
K061 = FIX / "K06_1"
CASE = K061 / "cfd/case"
CALKA = CASE / "postProcessing/panel_calka/0/surfaceFieldValue.dat"
T37 = ROOT / "inputs/fixture_TECH/K12_1/T37"
INP = {"R": T37 / "FEA/FEA_R.inp", "B": T37 / "FEA/FEA_B.inp"}
REFBOX = ROOT / "inputs/startowe/models/REF-BOX/case.json"
POWER = REFBOX.parent / "power.csv"
T43 = ROOT / "inputs/fixture_TECH/T43/case_REFBOX_CFD.json"
SPEC_REL = "raporty/K12_3_specyfikacja.md"
ZBIOR = "panel_x_max"
JOB = "k12_3"

_rel, sciezka, _zapisz, _J, siatka, _edytuj = k12_2._rel, k12_2.sciezka, k12_2._zapisz, k12_2._J, k12_2.siatka, k12_2._edytuj


# ======================= para siatek (M04, adapter K05.3 bez zmian) =======================
def deklaracje_cfd(karta: dict, n: list[float]) -> list[dict]:
    out = []
    for e in karta["encje_CFD"]:
        d = {k: v for k, v in e.items() if k in ("nazwa", "rodzaj", "wymagana")}
        if e.get("plat"):
            d["normalna"] = n
        elif e.get("reszta"):
            d["normalna"] = "na_zewnatrz"
        out.append(d)
    return out


def para(fea: str, plat_cfd: str, d: Path) -> dict:
    """Eksport CFD (kopia siatki K06.1) i eksport FEA (T37) przez `opisz_* → mapa_eksportu → sprawdz_eksport`, potem `sprawdz_pare`.
    Para przyjęta → `para.json`; inaczej odmowa M04, plik nie powstaje."""
    karta, k43, rb, m37 = _J(KARTA), _J(T43), _J(REFBOX), _J(T37 / "mapa_encji.json")
    n = [float(v) for v in rb["panel"]["normal"]]
    dc = deklaracje_cfd(karta, n)
    oc = encje.opisz_polymesh(CASE, k43["case_id"], k43["siatki"][0]["id"], dc)
    gm = _J(K061 / "cfd/gmsh/mapa_gmsh.json")
    mc = encje.mapa_eksportu(oc, gm["grupy"], gm["siatka"], karta["rama"])
    bl_c = encje.sprawdz_eksport(mc, oc, dc)
    ef = m37["eksporty"]["FEA"]
    df = [{"nazwa": ZBIOR, "rodzaj": "ELSET+NSET", "wymagana": True, "normalna": n}]
    of = encje.opisz_inp(INP[fea], m37["case_id"], ef["siatka"]["id"], df)
    mf = encje.mapa_eksportu(of, {k: {"A_geo_m2": ef["encje"][ZBIOR]["pole_geo_m2"]} for k in of["encje"]}, ef["siatka"], m37["rama"])
    bl_f = encje.sprawdz_eksport(mf, of, df)
    p = {"nazwa": ZBIOR, "CFD": plat_cfd, "FEA": ZBIOR}
    bl_p = encje.sprawdz_pare(mc, mf, p) if not (bl_c or bl_f) else []
    d.mkdir(parents=True, exist_ok=True)
    _zapisz(d / "mapa_CFD.json", mc)
    _zapisz(d / "mapa_FEA.json", mf)
    bledy = bl_c + bl_f + bl_p
    wyn = {"warstwa": "M04", "fea": fea, "plat_CFD": plat_cfd, "mesh_id_CFD": mc["mesh_id"], "mesh_id_FEA": mf["mesh_id"],
           "bledy_eksportu_CFD": bl_c, "bledy_eksportu_FEA": bl_f, "bledy_pary": bl_p,
           "CFD": {k: mc["encje"].get(plat_cfd, {}).get(k) for k in ("n_scian", "n_wezlow", "pole_m2", "wektor_pola_m2", "obwiednia_m")},
           "FEA": {k: mf["encje"].get(ZBIOR, {}).get(k) for k in ("n_elementow", "n_wezlow", "pole_m2", "wektor_pola_m2", "obwiednia_m")},
           "n_komorek_CFD": oc["n_komorek"], "pokrycie_CFD": oc["pokrycie"]}
    if bledy:
        return {**wyn, "status": "ODMOWA", "kody": sorted({b["kod"] for b in bledy}), "bledy": bledy}
    _zapisz(d / "para.json", {"para": p, "CFD": {"mesh_id": mc["mesh_id"], "encja": mc["encje"][p["CFD"]]},
                              "FEA": {"mesh_id": mf["mesh_id"], "encja": mf["encje"][p["FEA"]]}, "rama": karta["rama"],
                              "uwaga": "K12.3: para siatka CFD K06.1 ↔ FEA T37, przyjęta przez adapter M04 (sprawdz_eksport, sprawdz_pare)"})
    return {**wyn, "status": "PRZYJETA"}


# ======================= źródło: znacznik, seria, strony ściany =======================
def znacznik_fvoptions(path: Path) -> float:
    """Znacznik zapłonu w zegarze CFD: pierwsza chwila tabeli źródła (`table ( (t q) … )`) z q > 0."""
    s = Path(path).read_text(encoding="utf-8")
    i = s.index("table")
    pary = re.findall(r"\(\s*([^\s()]+)\s+([^\s()]+)\s*\)", s[i:s.index(";", i)])
    for t, q in pary:
        if float(q) > 0:
            return float(t)
    raise ValueError(f"{path}: tabela źródła bez q > 0")


def strony(stan: bc.StanBC, sciana_id: str, region_pola: str) -> tuple[dict, dict]:
    """Karta ściany i druga strona z M06: region pola musi być plus albo minus ściany; druga = przeciwna strona jako p_abs
    (łańcuch odniesień M06, bez wartości domyślnych)."""
    plus, minus = stan._strony(sciana_id)
    if region_pola not in (plus, minus):
        raise bc.BCError("E_STRONA", f"ściana {sciana_id}: region pola {region_pola!r} nie jest stroną ({plus}, {minus})")
    reg = minus if region_pola == plus else plus
    druga = {"region": reg, "wartosc": stan.p_abs_regionu(reg), "jednostka": "Pa", "typ": "absolutne",
             "zrodlo": f"M06 {stan.zrodlo}: p_abs regionu {reg} (ściana {sciana_id})"}
    w = stan.sciany[sciana_id]
    return druga, {"id": sciana_id, "plus": plus, "minus": minus, "normalna": [float(v) for v in w["normalna"]]}


def znaczenia(stan: bc.StanBC, reg: str, sciana_id: str) -> dict:
    return {"p_abs_Pa": stan.p_abs_regionu(reg), "p_gauge_Pa": stan.p_gauge(reg), "p_rise_Pa": stan.p_rise(reg),
            "dp_wall_Pa": stan.dp_wall(sciana_id), "sciana": sciana_id, "region": reg}


def calka_cfd(p_druga: float) -> dict:
    """Niezależna całka CFD: F_CFD(t) = areaIntegrate(p)(t) − p_druga·A (A z nagłówka pliku); t = 0 z pola `0/p` (Σ p_f·A_f).
    Impuls w oknie: trapezy po wszystkich wierszach (0,1 ms)."""
    tekst = CALKA.read_text(encoding="utf-8")
    A = float(re.search(r"^#\s*Area\s*:\s*(\S+)", tekst, re.M).group(1))
    d = M10.czytaj_postprocessing(CALKA)
    w0 = M10.wartosci_sciany(CASE, "0", ZBIOR)
    g = M10.Siatka(CASE).plat(ZBIOR)
    t = np.concatenate([[0.0], d["Time"]])
    I = np.concatenate([[float(np.sum(w0["wartosci"] * g["pola_m2"]))], d["areaIntegrate(p)"]])
    return {"t_s": t, "F_N": I - p_druga * A, "A_m2": A, "pIntA_0_N": float(I[0]), "n_wierszy": int(t.size)}


def lancuch(rb: dict, okno) -> dict:
    """T54: od mocy i czasu do siły i impulsu (wzór z karty REF-BOX; P liniowe między węzłami → E(t) kwadratowe, całka dokładna)."""
    t, P = power.load_power_csv(POWER)
    a, b = okno
    E = power.energy_J(t, P, a, b)
    d = rb["dimensions_m"]
    V, A = d["x"] * d["y"] * d["z"], d["y"] * d["z"]
    g, kp = rb["fluid"]["gamma"], rb["source"]["kp"]
    c = (g - 1.0) * kp / V * A                          # F = c·E(t)
    IE, Ek = 0.0, 0.0
    for i in range(t.size - 1):
        h = t[i + 1] - t[i]
        IE += Ek * h + P[i] * h * h / 2 + (P[i + 1] - P[i]) * h * h / 6
        Ek += 0.5 * (P[i] + P[i + 1]) * h
    return {"E_luk_J": E, "kp": kp, "Q_gaz_J": kp * E, "gamma": g, "V_m3": V, "A_m2": A, "dp_T_Pa": (g - 1.0) * kp * E / V,
            "p_abs_T_Pa": rb["fluid"]["initial_p_abs_Pa"] + (g - 1.0) * kp * E / V, "Fx_T_N": c * E, "I_Ns": c * IE,
            "zrodlo": "karta REF-BOX właściciela: power.csv, kp, gamma, wymiary (panel x_max = y·z)"}


# ======================= wywołania (zapisane w wywolanie.json; testy X wołają je ponownie) =======================
def wywolaj(wyw: dict, out: Path) -> dict:
    d = out / wyw["katalog"]
    d.mkdir(parents=True, exist_ok=True)
    if wyw["warstwa"] == "M04":
        return para(wyw["fea"], wyw["plat_cfd"], d)
    if wyw["warstwa"] == "M12_chwila":
        J = lambda k: _J(sciezka(wyw[k], out))
        inp = sciezka(wyw["inp"], out)
        try:
            p = J("para")
            wiersze, rap = M12.mapuj(sciezka(wyw["case_cfd"], out), inp, p, J("pole"), J("sciana"), J("druga"), wyw["O_m"])
            M12.zapisz_sily(d / "sily.csv", wiersze, p["rama"]["id"])
            _zapisz(d / "raport.json", rap)
            k = M13.karta_cload(d / "sily.csv", inp, ZBIOR, d / "cload.inp")
            return {"status": "PRZYJETY", "warstwa": "M12", "karta": k, "F_N": rap["wezly"]["F_N"], "M_Nm": rap["wezly"]["M_Nm"],
                    "pole_m2": rap["zrodlo"]["pole_m2"]}
        except (M12.MapowanieError, M13.KartyError) as e:
            return {"status": "ODMOWA", "warstwa": "M12" if isinstance(e, M12.MapowanieError) else "M13", "kody": e.kody, "bledy": e.bledy}
    return k12_2.wywolaj({**wyw, "job": JOB}, out)


def _zapisz_wywolanie(out: Path, d: Path, wyw: dict) -> dict:
    wyw = {"katalog": _rel(d, out)[len("<przebieg>/"):], **wyw}
    _zapisz(d / "wywolanie.json", wyw)
    return {"wywolanie": f"{wyw['katalog']}/wywolanie.json", **wywolaj(wyw, out)}


def _hist(out: Path, nazwa: str, seria: dict, para_d: dict, inp: Path, druga: dict, sciana: dict, karta: dict, G, **kw) -> dict:
    d = out / nazwa
    for k, v in (("seria", seria), ("sciana", sciana), ("druga", druga), ("para", para_d)):
        _zapisz(d / f"{k}.json", v)
    wyw = {"warstwa": "M12", "case_cfd": _rel(CASE, out), "inp": _rel(inp, out), "seria": _rel(d / "seria.json", out),
           "sciana": _rel(d / "sciana.json", out), "druga": _rel(d / "druga.json", out), "para": _rel(d / "para.json", out),
           "O_m": karta["punkt_momentu_m"], "siatka_s": G, "tol_impulsu": karta["tol_impulsu"], "rama_celu": para_d["rama"]["id"],
           "konstrukcja": karta["konstrukcja"], **kw}
    return _zapisz_wywolanie(out, d, wyw)


def _chwila(out: Path, nazwa: str, pole: dict, para_d: dict, druga: dict, sciana: dict, karta: dict, extra: dict | None = None) -> dict:
    d = out / nazwa
    for k, v in (("pole", pole), ("sciana", sciana), ("druga", druga), ("para", para_d), *((extra or {}).items())):
        _zapisz(d / f"{k}.json", v)
    wyw = {"warstwa": "M12_chwila", "case_cfd": _rel(CASE, out), "inp": _rel(INP["B"], out), "pole": _rel(d / "pole.json", out),
           "sciana": _rel(d / "sciana.json", out), "druga": _rel(d / "druga.json", out), "para": _rel(d / "para.json", out),
           "O_m": karta["punkt_momentu_m"]}
    return _zapisz_wywolanie(out, d, wyw)


def indeks_mapowania(para_d: dict, inp: Path, druga: dict, sciana: dict, path: Path) -> dict:
    """Indeks mapowania z operatora M12 (ta sama geometria co `mapuj`): waga(ściana f, węzeł) = Σ a/3·N_i / A_f."""
    pole = {"mesh_id": para_d["CFD"]["mesh_id"], "plat": ZBIOR, "region": "gaz", "typ": "absolutne", "jednostka": "Pa",
            "wartosci": [druga["wartosc"]] * int(para_d["CFD"]["encja"]["n_scian"])}
    errs, ctx = M12.kontrole(CASE, inp, para_d, pole, sciana, druga)
    if errs:
        raise M12.MapowanieError(errs)
    op = M12.operator(ctx)
    A_f = np.linalg.norm(ctx["pc"]["S"], axis=1)
    W = {}
    for f, w, a, N in zip(op["f"], op["w"], op["a"], op["N"]):
        k = (int(f), int(op["wezly"][w]))
        W[k] = W.get(k, 0.0) + a / 3.0 * N / A_f[f]
    lin = ["# M12 indeks mapowania: sciana CFD (indeks w płacie, kolejność polyMesh) → węzeł FEA, waga = udział siły ściany",
           f"# mesh_id_CFD={para_d['CFD']['mesh_id']}", f"# mesh_id_FEA={para_d['FEA']['mesh_id']}", "sciana,node_id,waga"]
    lin += [f"{f},{n},{float(v)!r}" for (f, n), v in sorted(W.items())]
    path.write_text("\n".join(lin) + "\n", encoding="utf-8", newline="\n")
    s = np.zeros(len(A_f))
    for (f, _), v in W.items():
        s[f] += v
    return {"plik": path.name, "n_wpisow": len(W), "n_scian": int(len(A_f)), "max_odchylenie_sumy_wag": float(np.max(np.abs(s - 1.0)))}


# ======================= przypadki =======================
def przypadki(out: Path) -> dict:
    karta, rb = _J(KARTA), _J(REFBOX)
    res = {}
    # --- para siatek wobec T37
    P = {f: _zapisz_wywolanie(out, out / f"para_{f}", {"warstwa": "M04", "fea": f, "plat_cfd": karta["plat"]}) for f in ("B", "R")}
    para_T37 = _J(T37 / "przekazanie/para.json")
    res["para"] = {"B": P["B"], "R": P["R"], "T37": {"mesh_id_CFD": para_T37["CFD"]["mesh_id"], "mesh_id_FEA": para_T37["FEA"]["mesh_id"],
                                                     "plik": _rel(T37 / "przekazanie/para.json", out)}}
    # --- źródło K06.1 i strony ściany (M06 z karty REF-BOX)
    stan = bc.z_karty_przypadku(REFBOX)
    z = karta["zrodlo"]
    druga, sciana = strony(stan, z["sciana"], z["region_gazu"])
    k43 = _J(T43)
    mid_cfd = encje.mesh_id_polymesh(CASE, k43["case_id"], k43["siatki"][0]["id"])
    tz = znacznik_fvoptions(CASE / "constant/fvOptions")
    seria = M10.seria_scian(CASE, ZBIOR, z["chwile"], mid_cfd, z["zegar"], tz, z["region_gazu"])
    G = siatka(karta["siatka_FEA"]["dt_s"], karta["siatka_FEA"]["t_koniec_s"])
    res.update(siatka_s=G, znacznik_s=tz, mesh_id_seria=mid_cfd, druga=druga, sciana=sciana,
               chwile_zrodla=[{"chwila": c["chwila"], "t_zegar_s": c["t_zegar_s"]} for c in seria["chwile"]])
    cfd = calka_cfd(druga["wartosc"])
    okno = karta["okno_oceny_s"]
    I_cfd = float(M12.calka_okna(cfd["t_s"], cfd["F_N"][:, None], okno[0], okno[1])[0])
    F_cfd_T = float(np.interp(okno[1], cfd["t_s"], cfd["F_N"]))
    res["cfd"] = {"plik": _rel(CALKA, out), "A_m2": cfd["A_m2"], "pIntA_0_N": cfd["pIntA_0_N"], "n_wierszy": cfd["n_wierszy"],
                  "Fx_T_N": F_cfd_T, "I_Ns": I_cfd, "Fx_siatka_N": [float(np.interp(t, cfd["t_s"], cfd["F_N"])) for t in G]}
    # --- przypadki dodatnie P_B, P_R
    for f in ("B", "R"):
        if P[f]["status"] != "PRZYJETA":
            res[f"P_{f}"] = {"status": "BRAK_WEJSCIA", "opis": f"para {f} odrzucona ({P[f].get('kody')})"}
            continue
        pd = _J(out / f"para_{f}" / "para.json")
        res[f"P_{f}"] = {"siatka_FEA": f, **_hist(out, f"P_{f}", seria, pd, INP[f], druga, sciana, karta, G)}
        try:
            res[f"P_{f}"]["indeks_mapowania"] = indeks_mapowania(pd, INP[f], druga, sciana, out / f"P_{f}" / "indeks_mapowania.csv")
        except M12.MapowanieError as e:
            res[f"P_{f}"]["indeks_mapowania"] = {"status": "ODMOWA", "kody": e.kody}
    res["wyniki"] = wyniki(out, G, res, okno)
    res["lancuch"] = {**lancuch(rb, okno), "dp_CFD_K061_Pa": dp_k061(okno[1]), "F_CFD_T_N": F_cfd_T, "I_CFD_Ns": I_cfd,
                      **{k: res["wyniki"].get("P_B", {}).get(k) for k in ("Fx_T_tabela_N", "I_tabela_Ns", "Fx_T_reakcje_N", "I_reakcje_Ns")}}
    res["T39"] = t39(out, karta)
    res["bledne"] = bledne(out, karta, seria, druga, sciana, G)
    return res


def dp_k061(t: float) -> float | None:
    r = _J(K061 / "results.json")
    w = [z["wartosc"] for z in r["zestawienie"] if z["wielkosc"] == "dp_Pa" and z["zrodlo"] == "CFD pole" and abs(z["t_s"] - t) < 1e-12]
    return w[0] if w else None


def wyniki(out: Path, G, res: dict, okno) -> dict:
    """Sumy tabeli (siatka) i reakcji CCX dla P_B, P_R (raport; kryteria liczy test z kart i .dat)."""
    w = {}
    g = np.asarray(G, float)
    for c in ("P_B", "P_R"):
        d = out / c
        if not (d / "sily.csv").exists():
            continue
        rap = _J(d / "raport.json")
        F = np.array([s["F_N"] for s in rap["siatka"]])
        r = {"Fx_tabela_N": [float(v) for v in F[:, 0]], "Fy_max_abs_N": float(np.max(np.abs(F[:, 1]))),
             "Fz_max_abs_N": float(np.max(np.abs(F[:, 2]))), "Fx_T_tabela_N": float(np.interp(okno[1], g, F[:, 0])),
             "I_tabela_Ns": float(np.trapezoid(F[:, 0], g)), "M_O_max_Nm": float(np.max(np.linalg.norm([s["M_Nm"] for s in rap["siatka"]], axis=1)))}
        if (d / "reakcje.json").exists():
            rr = _J(d / "reakcje.json")
            tp = {q["t_s"]: q for q in rr["tabela"]}
            Fr = [np.zeros(3)] + [-np.asarray(q["RF_N"]) + np.asarray(tp[min(tp, key=lambda s: abs(s - q["t_s"]))]["F_podpory_N"])
                                  for q in rr["bilans"]]
            tr = np.array([0.0] + [q["t_s"] for q in rr["bilans"]])
            Fr = np.array(Fr)
            r.update(Fx_reakcje_N=[float(v) for v in Fr[:, 0]], t_reakcje_s=[float(v) for v in tr], Fx_T_reakcje_N=float(np.interp(okno[1], tr, Fr[:, 0])),
                     I_reakcje_Ns=float(np.trapezoid(Fr[:, 0], tr)), Fyz_reakcje_max_abs_N=float(np.max(np.abs(Fr[:, 1:]))))
        w[c] = r
    return w


def t39(out: Path, karta: dict) -> dict:
    kt = karta["T39"]
    reg = kt["region_pola"]
    pb = out / "para_B" / "para.json"
    if not pb.exists():
        return {k: {"status": "BRAK_WEJSCIA", "opis": "para B odrzucona"} for k in kt["przypadki"]}
    pd = _J(pb)
    n_f = int(pd["CFD"]["encja"]["n_scian"])
    res = {}
    for gk, c in kt["przypadki"].items():
        src = ROOT / kt["karty"][c["karta"]]
        dct = _J(src)
        opis_zr = src.relative_to(ROOT).as_posix()
        if c.get("zamiana_wartosci"):
            a, b = c["zamiana_wartosci"]
            wa, wb = dct["wartosci"][a], dct["wartosci"][b]
            for k in ("wartosc", "jednostka", "typ"):
                wa[k], wb[k] = wb[k], wa[k]
            opis_zr += f" (zamienione wartości {a} ↔ {b})"
        stan = bc.StanBC(dct, opis_zr)
        druga, sciana = strony(stan, c["sciana"], reg)
        pole = {"mesh_id": pd["CFD"]["mesh_id"], "plat": ZBIOR, "region": reg, "typ": "absolutne", "jednostka": "Pa",
                "t_s": stan.p[stan.regiony[reg]["p"]].t_s, "wartosci": [stan.p_abs_regionu(reg)] * n_f,
                "zrodlo": f"T39: p_abs regionu {reg} z M06 ({opis_zr}) jednorodnie na płacie siatki K06.1"}
        res[gk] = {"karta": opis_zr, "opis": c["opis"], "znaczenia": znaczenia(stan, reg, c["sciana"]),
                   **_chwila(out, f"T39/{gk}", pole, pd, druga, sciana, karta, {"stan": stan.karta()})}
    return res


def bledne(out: Path, karta: dict, seria: dict, druga: dict, sciana: dict, G) -> dict:
    X, kb = {}, karta["bledne"]
    pb = out / "para_B" / "para.json"
    para_T37 = _J(T37 / "przekazanie/para.json")
    X["X2d"] = _zapisz_wywolanie(out, out / "bledne/X2d", {"warstwa": "M04", "fea": "B", "plat_cfd": kb["X2d_plat_CFD"]})
    X["X2c"] = _hist(out, "bledne/X2c", seria, para_T37, INP["B"], druga, sciana, karta, G)
    if not pb.exists():
        for k in ("X1a", "X1b", "X2a", "X2b", "X3a", "X3b", "X3c", "X3d"):
            X[k] = {"status": "BRAK_WEJSCIA", "opis": "para B odrzucona"}
        return _pliki(out, X)
    pd = _J(pb)
    s1a = {**sciana, "plus": sciana["minus"], "minus": sciana["plus"]}
    X["X1a"] = _hist(out, "bledne/X1a", seria, pd, INP["B"], druga, s1a, karta, G)
    X["X2a"] = _hist(out, "bledne/X2a", seria, pd, INP["R"], druga, sciana, karta, G)
    d3a = {k: v for k, v in druga.items() if k != "typ"}
    d3b = {"region": druga["region"], "wartosc": 0.0, "jednostka": "Pa", "typ": "wzgledem_otoczenia",
           "zrodlo": "X3b: nadciśnienie 0 Pa bez odniesienia"}
    d3c = {"region": druga["region"], **kb["X3c_druga"]}
    d3d = {k: v for k, v in druga.items() if k != "region"}
    for k, dd in (("X3a", d3a), ("X3b", d3b), ("X3c", d3c), ("X3d", d3d)):
        X[k] = _hist(out, f"bledne/{k}", seria, pd, INP["B"], dd, sciana, karta, G)
    hb = out / "P_B"
    baza = {"siatka_s": G, "rama_celu": pd["rama"]["id"], "O_m": karta["punkt_momentu_m"], "konstrukcja": karta["konstrukcja"]}
    if not (hb / "sily.csv").exists():
        X["X1b"] = X["X2b"] = {"status": "BRAK_WEJSCIA", "opis": "P_B nie dał tabeli"}
    else:
        nag = lambda l: l.startswith("#") or l.startswith("mesh_id,")
        flip = lambda l: l if nag(l) else ",".join(c if i != 4 else repr(-float(c)) for i, c in enumerate(l.split(",")))
        d = out / "bledne/X1b"
        _edytuj(hb / "sily.csv", d / "sily_wejscie.csv", lambda L: [flip(l) for l in L])
        X["X1b"] = _zapisz_wywolanie(out, d, {"warstwa": "M13", "sily": _rel(d / "sily_wejscie.csv", out), "inp": _rel(INP["B"], out), **baza})
        d = out / "bledne/X2b"
        _edytuj(hb / "sily.csv", d / "sily_wejscie.csv", lambda L: L)
        X["X2b"] = _zapisz_wywolanie(out, d, {"warstwa": "M13", "sily": _rel(d / "sily_wejscie.csv", out), "inp": _rel(INP["R"], out), **baza})
    return _pliki(out, X)


def _pliki(out: Path, X: dict) -> dict:
    for k, v in X.items():
        d = out / "bledne" / k
        wyj = ("para.json",) if v.get("warstwa") == "M04" else ("sily.csv", "obciazenie_amp.inp", "obciazenie_cload.inp", f"{JOB}.dat", "reakcje.json")
        v["pliki_wyjscia"] = sorted(p.name for p in d.iterdir() if p.name in wyj) if d.exists() else []
    return X


# ======================= przebieg =======================
def _wersja(pakiet: str) -> str:
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(pakiet)
    except PackageNotFoundError:
        return "brak"


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K12.3-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    wej = [KARTA, REFBOX, POWER, T43, ROOT / "inputs/fixture_TECH/T38/stal.json", ROOT / "inputs/fixture_TECH/T39/W1.json",
           ROOT / "inputs/fixture_TECH/T39/W2.json", ROOT / M13.SKRYPT_CCX] + sorted(p for p in K061.rglob("*") if p.is_file()) + \
        sorted(p for p in T37.rglob("*") if p.is_file())
    res = {"run_id": run_id, "stage": "K12", "increment": "K12.3 pełny transfer T54 V3 z pola ściennego K06.1 + T39 w K12",
           "rodzaj": "TECH", "wariant": "V3", "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in wej},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k12_3"] + sys.argv[1:])}
    res.update(przypadki(out))
    wer = {v.get("ccx", {}).get("wersja") for v in [res.get("P_B", {}), res.get("P_R", {}), *res["bledne"].values()]
           if isinstance(v.get("ccx"), dict)}
    res["env"]["ccx"] = sorted(w for w in wer if w)
    res["env"]["scipy"] = _wersja("scipy")
    res["zakres"] = ("TECH V3: pole p na płacie z przebiegu K06.1 (11 zapisów 0–0,1 s, siatka REF-BOX-CFD/tet) → para K06.1 ↔ FEA_B/FEA_R "
                     "(M04) → siły węzłowe → siatka 5 ms → *AMPLITUDE/*CLOAD → CCX 2.22 statyka w 20 krokach → reakcje; niezależna "
                     "całka areaIntegrate(p) co 0,1 ms; T39 (W1/W2 K04.1) przez M06 → M12. Bez dynamiki i odpowiedzi (K13).")
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    try:
        _plot(out, res)
    except Exception as e:  # wykres nie może wywrócić przebiegu — brak obrazu wykrywa test
        (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    return out


def _plot(out: Path, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = res["lancuch"]
    fig, ax = plt.subplots(2, 2, figsize=(15, 10.5))
    ms = 1e3
    G = np.array(res["siatka_s"])
    x = ax[0, 0]
    tt = np.linspace(0, 0.1, 201)
    x.plot(tt * ms, L["Fx_T_N"] / 0.1 * tt, "k-", lw=0.8, label=f"wzór: (γ−1)kₚ∫P dt/V·A, {L['Fx_T_N']:.4g} N przy 0,1 s")
    c = res["cfd"]
    x.plot(G * ms, c["Fx_siatka_N"], "-", color="0.6", lw=3, alpha=0.6, label="CFD K06.1: areaIntegrate(p) − p_druga·A (co 0,1 ms)")
    rp = out / "P_B" / "raport.json"
    if rp.exists():
        r = _J(rp)
        x.plot([q["t_s"] * ms for q in r["zrodlo_chwile"]], [q["wezly"]["F_N"][0] for q in r["zrodlo_chwile"]], "o", ms=6, mfc="none",
               color="C1", label="węzły FEA_B w chwilach zapisu pola (11)")
    w = res["wyniki"].get("P_B", {})
    if w:
        x.plot(G * ms, w["Fx_tabela_N"], "s", ms=3, color="C0", label="tabela M12 = amplitudy CCX, siatka 5 ms")
    if "Fx_reakcje_N" in w:
        x.plot(np.array(w["t_reakcje_s"]) * ms, w["Fx_reakcje_N"], "x", ms=7, color="C3", label="reakcja CCX: −ΣRF + ΣF węzłów podpór")
    x.set(xlabel="t_s od zapłonu [ms]", ylabel="Fₓ na panel [N]")
    x.set_title("T54 V3: siła na panel 0,2 m² z pola ściennego K06.1 (druga strona 100 kPa abs z karty REF-BOX)", fontsize=9)
    x.grid(alpha=0.3)
    x.legend(fontsize=8)
    x = ax[0, 1]
    Fc = np.array(c["Fx_siatka_N"])
    for k, col, lab in (("P_B", "C0", "P_B tabela"), ("P_R", "C2", "P_R tabela")):
        ww = res["wyniki"].get(k)
        if ww:
            x.semilogy(G[1:] * ms, np.maximum(np.abs(np.array(ww["Fx_tabela_N"][1:]) - Fc[1:]) / c["Fx_T_N"], 1e-16), "o-", ms=3, color=col, label=lab)
            if "Fx_reakcje_N" in ww:
                tr = np.array(ww["t_reakcje_s"])
                e = np.abs(np.array(ww["Fx_reakcje_N"][1:]) - np.interp(tr[1:], G, Fc)) / c["Fx_T_N"]
                x.semilogy(tr[1:] * ms, np.maximum(e, 1e-16), "x--", ms=5, color=col, label=f"{k} reakcje CCX")
    x.axhline(0.01, color="k", ls="--", label="próg K4/K5 1%")
    x.set(xlabel="t_s [ms]", ylabel="|Fₓ − F_CFD| / F_CFD(0,1 s)")
    x.set_title("Błąd siły wobec niezależnej całki CFD w każdej chwili siatki (także między zapisami pola)", fontsize=9)
    x.grid(alpha=0.3)
    x.legend(fontsize=8)
    x = ax[1, 0]
    T = res["T39"]
    names = [k for k in T if "znaczenia" in T[k]]
    kol = [("p_abs_Pa", "p_abs"), ("p_gauge_Pa", "p_gauge (wzgl. otoczenia)"), ("p_rise_Pa", "p_rise (od startu)"), ("dp_wall_Pa", "Δp_wall (M06)")]
    xx = np.arange(len(names))
    wdt = 0.15
    for i, (k, lab) in enumerate(kol):
        x.bar(xx + (i - 2) * wdt, [T[n]["znaczenia"][k] / 1e3 for n in names], wdt, label=lab)
    x.bar(xx + 2 * wdt, [T[n].get("F_N", [np.nan])[0] / T[n].get("pole_m2", np.nan) / 1e3 for n in names], wdt, color="k", label="Fₓ/A z tabeli M12")
    x.set_xticks(xx, [f"{n}\n{T[n]['znaczenia']['sciana']}" for n in names])
    x.axhline(0, color="k", lw=0.5)
    x.set(ylabel="[kPa]")
    x.set_title("T39 w K12: znaczenia ciśnienia przy panelu (W1/W2 K04.1) i obciążenie przekazane przez M12", fontsize=9)
    x.set_ylim(-25, 240)
    x.legend(fontsize=7, ncol=3, loc="upper center")
    x.grid(alpha=0.3, axis="y")
    x = ax[1, 1]
    x.axis("off")
    Lt = [f"run_id {res['run_id']}", f"CCX: {', '.join(res['env'].get('ccx', [])) or '—'}", "",
          "Łańcuch T54 (od mocy i czasu do siły i impulsu):",
          f"  E_łuk {L['E_luk_J']:.6g} J → Q_gaz {L['Q_gaz_J']:.6g} J → Δp {L['dp_T_Pa']:.6g} Pa (CFD K06.1: {L['dp_CFD_K061_Pa']!s:.12})",
          f"  wzór: Fₓ(0,1) {L['Fx_T_N']:.6g} N, I {L['I_Ns']:.6g} N·s",
          f"  CFD areaIntegrate: Fₓ(0,1) {L['F_CFD_T_N']:.9g} N, I {L['I_CFD_Ns']:.9g} N·s",
          f"  tabela/karty P_B: Fₓ(0,1) {L.get('Fx_T_tabela_N')!s:.12} N, I {L.get('I_tabela_Ns')!s:.12} N·s",
          f"  reakcje CCX P_B: Fₓ(0,1) {L.get('Fx_T_reakcje_N')!s:.12} N, I {L.get('I_reakcje_Ns')!s:.12} N·s", "",
          f"Para: B {res['para']['B']['status']} ({res['para']['B']['mesh_id_CFD']} ↔ {res['para']['B']['mesh_id_FEA']})",
          f"      T37: CFD {res['para']['T37']['mesh_id_CFD']} (inna siatka)", "", "Przypadki błędne:"]
    for k, v in res["bledne"].items():
        Lt.append(f"  {k:4s} {v['status']:12s} {v.get('warstwa', ''):4s} {','.join(v.get('kody', []))}"
                  + ("  (CCX liczy; ocena K1: Fₓ z kart < 0)" if k == "X1b" else ""))
    x.text(-0.05, 0.98, "\n".join(Lt), va="top", fontsize=7.5, family="monospace")
    fig.tight_layout()
    fig.savefig(out / "K12_3_przebieg.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()
