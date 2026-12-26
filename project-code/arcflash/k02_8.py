"""Przebieg K02.8 (T29): środowisko i importy OSS — Poiseuille (pimpleFoam), stan jednorodny (rhoPimpleFoam),
belka B31 (CalculiX 2.22) i scena FRD → VTU (ccx2paraview).

Uruchomienie:  python -X utf8 -m arcflash.k02_8 [--runs runs] [--wsl-distro Ubuntu-22.04]
Kod wyjścia: 0 PASS, 1 FAIL, 2 BLOCKED. Specyfikacja: raporty/K02_8_specyfikacja.md.
Przypadek niewykonany z powodu środowiska dostaje BLOCKED z warunkiem odblokowania, nigdy liczbę zastępczą.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import oss
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

SPEC_REL = "raporty/K02_8_specyfikacja.md"
SCRIPT_REL = "tools/wsl/t29_przypadki.sh"
INPUT_RELS = ["inputs/T29/b31_kroki.inp"] + [f"inputs/T29/rhoPimple_jednorodny/{p}" for p in (
    "0/U", "0/p", "0/T", "constant/thermophysicalProperties", "constant/turbulenceProperties", "constant/fvOptions_grzanie",
    "system/blockMeshDict", "system/controlDict", "system/fvSchemes", "system/fvSolution")]

LIM_PROFIL, LIM_CCX, LIM_DRYF, LIM_P0, LIM_V3, LIM_CZAS = 0.02, 0.02, 1e-4, 1e-3, 1e-6, 1e-9
# Parametry tutoriala planarPoiseuille (v2312; sprawdzane z log.WatersKing w P0): K [m/s²], h [m], ν [m²/s], ν_M [m²/s], λ [s]
POIS = {"K": 5.0, "h": 1.0, "nu": 0.1, "nuM": 1.0, "lam": 5.0}
# rhoPimple_jednorodny: p0 [Pa], T0 [K], V [m³], M [kg/kmol], cp [J/(kg K)], Q [W] wariantu R2, t_k [s]
RHO = {"p0": 101325.0, "T0": 300.0, "V": 0.5 * 0.5 * 0.4, "M": 28.96, "cp": 1005.0, "Q": 1.0e4, "t_end": 0.01}
RR = 8314.462618  # J/(kmol K)
# b31.inp: L, E, b (przekrój b×b), F_k w klatkach b31_kroki (czas całkowity CCX = numer kroku)
B31 = {"L": 10.0, "E": 1.0e7, "b": 0.25, "F": {1.0: 0.25, 2.0: 0.5, 3.0: 0.75, 4.0: 1.0}}

ODBLOKUJ_WSL = ("uruchomić WSL z dystrybucją Ubuntu-22.04 i zainstalować OpenFOAM v2312, ccx 2.22 i ccx2paraview "
                "(tools/wsl/instaluj_T29.sh, tools/wsl/instaluj_T29b.sh), potem powtórzyć K02.8")


def wslpath(p: Path) -> str:
    p = Path(p).resolve()
    return f"/mnt/{p.drive[0].lower()}{p.as_posix()[2:]}"


def _blocked(przyczyna: str, warunek: str) -> dict:
    return {"status": "BLOCKED", "przyczyna": przyczyna, "warunek_odblokowania": warunek}


def _need(files: list[Path], section_rc: dict, sections: list[str], tool: str):
    """BLOCKED, gdy sekcja skryptu skończyła się błędem lub brakuje wyjść (przyczyna środowiskowa)."""
    bad = [s for s in sections if section_rc.get(s) != 0]
    miss = [f.name for f in files if not f.exists()]
    if bad or miss:
        return _blocked(f"{tool}: sekcje z błędem {bad or '-'}, brak plików {miss or '-'}",
                        f"naprawić {tool} w WSL (log w oss/), powtórzyć K02.8")
    return None


# ------------------------------------------------------------------ ocena przypadków

def eval_poiseuille(o: Path, rc: dict) -> dict:
    M, S = o / "poiseuille/Maxwell", o / "poiseuille/Stokes"
    out = {}
    wk = lambda eta, t: oss.waters_king(eta, t, POIS["K"], POIS["h"], POIS["nu"], POIS["nuM"], POIS["lam"])
    nw = lambda eta, t: oss.poiseuille_newton(eta, t, POIS["K"], POIS["h"], POIS["nu"])
    b = _need([M / "probe_U", M / "Cy", M / "line_U_t1.xy", M / "line_U_t2.xy"], rc, ["P_Maxwell"], "pimpleFoam (Maxwell)")
    if b:
        out["P1"] = out["P2"] = b
    else:
        t, u = oss.read_probe_vector(M / "probe_U")
        cy = oss.read_foam_scalar_field(M / "Cy")
        eta_s = (POIS["h"] - cy[-1]) / POIS["h"]  # środek komórki sondy (ostatnia komórka przy osi)
        ref = wk(eta_s, t)
        e = oss.e_rel(u[:, 0], ref)
        k = int(np.argmax(np.abs(u[:, 0] - ref)))
        out["P1"] = {"status": oss.ocena(e, LIM_PROFIL), "e": e, "limit": LIM_PROFIL, "n_chwil": int(t.size), "eta_sondy": eta_s,
                     "max_roznica_przy_t_s": float(t[k]), "U_num_t_end": float(u[-1, 0]), "U_wz_t_end": float(ref[-1]),
                     "wielkosc": "U_x(t) w osi [m/s]", "wzorzec": "Waters–King (Oldroyd-B), 200 wyrazów"}
        prof = {}
        for tt in (1, 2):
            a = oss.read_xy(M / f"line_U_t{tt}.xy")
            prof[tt] = (a[:, 1], wk((POIS["h"] - a[:, 0]) / POIS["h"], float(tt)))
        e = oss.e_rel(np.concatenate([prof[1][0], prof[2][0]]), np.concatenate([prof[1][1], prof[2][1]]))
        out["P2"] = {"status": oss.ocena(e, LIM_PROFIL), "e": e, "limit": LIM_PROFIL, "n_punktow": int(sum(len(v[0]) for v in prof.values())),
                     "e_t1": oss.e_rel(*prof[1]), "e_t2": oss.e_rel(*prof[2]), "wielkosc": "U_x(y) przy t=1 i 2 s [m/s]",
                     "wzorzec": "Waters–King (Oldroyd-B)"}
    b = _need([S / "line_U_t1.xy", S / "line_U_t2.xy"], rc, ["P_Stokes"], "pimpleFoam (Stokes)")
    if b:
        out["P3"] = b
    else:
        prof = {}
        for tt in (1, 2):
            a = oss.read_xy(S / f"line_U_t{tt}.xy")
            prof[tt] = (a[:, 1], nw((POIS["h"] - a[:, 0]) / POIS["h"], float(tt)))
        e = oss.e_rel(np.concatenate([prof[1][0], prof[2][0]]), np.concatenate([prof[1][1], prof[2][1]]))
        out["P3"] = {"status": oss.ocena(e, LIM_PROFIL), "e": e, "limit": LIM_PROFIL, "e_t1": oss.e_rel(*prof[1]), "e_t2": oss.e_rel(*prof[2]),
                     "wielkosc": "U_x(y) przy t=1 i 2 s [m/s]", "wzorzec": "szereg rozruchu Poiseuille'a, płyn newtonowski"}
    b = _need([M / "WatersKing.dat", M / "log.WatersKing", M / "Cy"], rc, ["P_WatersKing"], "WatersKing (wmake)")
    if b:
        out["P0"] = b
    else:
        tw, uw = oss.read_watersking_dat(M / "WatersKing.dat")
        par = oss.read_watersking_log(M / "log.WatersKing")
        nu0 = POIS["nu"] + POIS["nuM"]
        mine = {"E": POIS["lam"] * nu0 / POIS["h"] ** 2, "beta": POIS["nu"] / nu0, "K": POIS["K"], "UInf": POIS["K"] * POIS["h"] ** 2 / (3 * nu0)}
        par_ok = all(abs(par[k] - mine[k]) <= 1e-6 * max(1.0, abs(mine[k])) for k in mine)
        eta_s = (POIS["h"] - oss.read_foam_scalar_field(M / "Cy")[-1]) / POIS["h"]
        e = oss.e_rel(wk(eta_s, tw), uw)
        out["P0"] = {"status": "PASS" if (e <= LIM_P0 and par_ok) else "FAIL", "e": e, "limit": LIM_P0, "parametry_log": par,
                     "parametry_wlasne": mine, "parametry_zgodne": par_ok, "rola": "kontrola implementacji wzorca (nie kryterium T29)"}
    return out


def _drift(case: Path) -> dict:
    mm = oss.read_field_minmax(case / "fieldMinMax.dat")
    dp = max(np.max(np.abs(mm["min(p)"] - RHO["p0"])), np.max(np.abs(mm["max(p)"] - RHO["p0"]))) / RHO["p0"]
    dT = max(np.max(np.abs(mm["min(T)"] - RHO["T0"])), np.max(np.abs(mm["max(T)"] - RHO["T0"]))) / RHO["T0"]
    fields = sorted((d for d in case.iterdir() if d.is_dir()), key=lambda d: float(d.name))
    fp = max(float(np.max(np.abs(oss.read_foam_scalar_field(d / "p") - RHO["p0"]))) for d in fields) / RHO["p0"]
    fT = max(float(np.max(np.abs(oss.read_foam_scalar_field(d / "T") - RHO["T0"]))) for d in fields) / RHO["T0"]
    return {"dryf_p": float(max(dp, fp)), "dryf_T": float(max(dT, fT)), "dryf_p_minmax": float(dp), "dryf_T_minmax": float(dT),
            "dryf_p_pola": fp, "dryf_T_pola": fT, "n_krokow": int(mm["Time"].size), "t_koniec": float(mm["Time"][-1]),
            "chwile_pol": [d.name for d in fields], "T_koniec_srednia": float(np.mean(oss.read_foam_scalar_field(fields[-1] / "T"))),
            "p_koniec_srednia": float(np.mean(oss.read_foam_scalar_field(fields[-1] / "p"))),
            "t_T": mm["Time"].tolist(), "Tmax": mm["max(T)"].tolist()}


def eval_rho(o: Path, rc: dict) -> dict:
    out = {}
    J, G = o / "rho_jednorodny", o / "rho_grzanie"
    b = _need([J / "fieldMinMax.dat", J / "0.01" / "p", J / "0.01" / "T"], rc, ["R_jednorodny"], "rhoPimpleFoam")
    if b:
        out["R1"] = b
    else:
        d = _drift(J)
        ok = d["dryf_p"] <= LIM_DRYF and d["dryf_T"] <= LIM_DRYF and d["n_krokow"] == 100
        out["R1"] = {"status": "PASS" if ok else "FAIL", "limit": LIM_DRYF, **d}
    b = _need([G / "fieldMinMax.dat", G / "0.01" / "T"], rc, ["R_grzanie"], "rhoPimpleFoam (grzanie)")
    if b:
        out["R2"] = b
    else:
        d = _drift(G)
        R = RR / RHO["M"]
        m = RHO["p0"] * RHO["V"] / (R * RHO["T0"])
        dT_a = RHO["Q"] * RHO["t_end"] / (m * (RHO["cp"] - R))
        wykryto = d["dryf_p"] > LIM_DRYF or d["dryf_T"] > LIM_DRYF
        out["R2"] = {"status": "PASS" if wykryto else "FAIL", "wykryto_dryf": wykryto, "limit": LIM_DRYF, **d,
                     "informacyjnie": {"dT_num_K": d["T_koniec_srednia"] - RHO["T0"], "dT_wz_K": dT_a,
                                       "dp_num_Pa": d["p_koniec_srednia"] - RHO["p0"], "dp_wz_Pa": RHO["p0"] * dT_a / RHO["T0"],
                                       "Q_J": RHO["Q"] * RHO["t_end"], "m_kg": m, "uwaga": "bez kryterium T29"}}
    return out


def _vtu_vs_frd(vtu: dict, frd_nodes: dict, disp: dict) -> float:
    ids = np.array(sorted(disp))
    xyz = np.array([frd_nodes[i] for i in ids])
    U = np.array([disp[i][:3] for i in ids])
    P = vtu["punkty"].astype(float)
    idx = [int(np.argmin(np.sum((xyz - p) ** 2, axis=1))) for p in P]
    dist = max(float(np.sqrt(np.sum((xyz[j] - p) ** 2))) for j, p in zip(idx, P))
    if dist > 1e-5 or len(set(idx)) != len(idx):
        return float("inf")
    return float(np.max(np.abs(vtu["PointData"]["U"] - U[idx])) / np.max(np.abs(U)))


def eval_ccx(o: Path, rc: dict) -> dict:
    out = {}
    C = o / "ccx"
    b = _need([C / "b31.dat", C / "b31.frd", C / "b31.dat.ref", C / "b31.frd.ref"], rc, ["C_b31"], "ccx 2.22")
    if b:
        out["C1"] = b
    else:
        d, dr = oss.read_dat_stresses(C / "b31.dat"), oss.read_dat_stresses(C / "b31.dat.ref")
        f, fr = oss.read_frd(C / "b31.frd"), oss.read_frd(C / "b31.frd.ref")
        same_layout = len(d) == len(dr) and all(np.array_equal(a[1][:, :2], b_[1][:, :2]) for a, b_ in zip(d, dr))
        e_dat = max(oss.e_rel(a[1][:, 2:], b_[1][:, 2:]) for a, b_ in zip(d, dr)) if same_layout else float("inf")
        e_frd = {}
        for name in ("DISP", "STRESS"):
            a, r = f["klatki"][-1]["pola"].get(name, {}), fr["klatki"][-1]["pola"].get(name, {})
            e_frd[name] = oss.e_rel([a[k] for k in sorted(r)], [r[k] for k in sorted(r)]) if set(a) == set(r) and r else float("inf")
        e = max(e_dat, *e_frd.values())
        out["C1"] = {"status": oss.ocena(e, LIM_CCX), "e": e, "limit": LIM_CCX, "e_dat_naprezenia": e_dat, "e_frd": e_frd,
                     "n_punktow_calkowania": int(sum(len(a[1]) for a in d)), "n_wezlow": len(f["wezly"]),
                     "wzorzec": "b31.dat.ref, b31.frd.ref z ccx_2.22.test.tar.bz2"}
    b = _need([C / "b31_kroki.frd"], rc, ["C_b31_kroki"], "ccx 2.22")
    if b:
        out["C2"] = b
    else:
        f = oss.read_frd(C / "b31_kroki.frd")
        tip = sorted(n for n, c in f["wezly"].items() if abs(c[2] - B31["L"]) < 1e-6)
        rows = []
        for k in f["klatki"]:
            dnum = float(np.mean([k["pola"]["DISP"][n][0] for n in tip]))
            Fk = B31["F"].get(k["czas"])
            dwz = oss.cantilever_tip(Fk, B31["L"], B31["E"], B31["b"]) if Fk is not None else float("nan")
            rows.append({"t": k["czas"], "F": Fk, "delta_num": dnum, "delta_wz": dwz, "e": abs(dnum - dwz) / abs(dwz)})
        e = max(r["e"] for r in rows) if rows else float("inf")
        ok = len(rows) == 4 and [r["t"] for r in rows] == sorted(B31["F"]) and e <= LIM_CCX
        out["C2"] = {"status": "PASS" if ok else "FAIL", "e": e, "limit": LIM_CCX, "klatki": rows, "wezly_konca": tip,
                     "wzorzec": "Euler–Bernoulli δ = F L³/(3 E I), I = b⁴/12"}
    return out


def eval_vtu(o: Path, rc: dict) -> dict:
    C = o / "ccx"
    jobs = {"b31": C / "vtu_b31", "b31_kroki": C / "vtu_b31_kroki"}
    b = _need([C / f"{j}.frd" for j in jobs] + list(jobs.values()), rc, ["V_b31", "V_b31_kroki"], "ccx2paraview")
    if b:
        return {"V1": b, "V2": b, "V3": b, "V4": b}
    v1, v2, v3 = [], [], []
    for j, d in jobs.items():
        f = oss.read_frd(C / f"{j}.frd")
        t_frd = [k["czas"] for k in f["klatki"]]
        vtus = sorted(d.glob("*.vtu"))
        pvds = sorted(d.glob("*.pvd"))
        if len(t_frd) > 1:
            pv = oss.read_pvd(pvds[0]) if pvds else []
            files = [d / fn for fn, _ in pv]
            dt_max = max((abs(a - b_) for a, b_ in zip([t for _, t in pv], t_frd)), default=float("inf"))
            ok1 = len(vtus) == len(t_frd) == len(pv) and dt_max <= LIM_CZAS and all(p.exists() for p in files)
        else:
            files, dt_max = vtus, 0.0
            ok1 = len(vtus) == 1
        v1.append({"zadanie": j, "klatki_frd": len(t_frd), "pliki_vtu": len(vtus), "czasy_frd": t_frd,
                   "czasy_pvd": [t for _, t in oss.read_pvd(pvds[0])] if pvds else "brak PVD (1 klatka)", "max_roznica_czasu": dt_max, "ok": ok1})
        for p, k in zip(files, f["klatki"]):
            v = oss.read_vtu(p)
            req = [n for n in ("U", "S") if n not in v["PointData"]]
            v2.append({"plik": f"{j}/{p.name}", "pola": sorted(v["PointData"]) + sorted(v["CellData"]), "puste": v["puste"], "brak_wymaganych": req,
                       "n_punktow": v["n_punktow"], "n_komorek": v["n_komorek"]})
            v3.append({"plik": f"{j}/{p.name}", "czas": k["czas"],
                       "e": _vtu_vs_frd(v, f["wezly"], k["pola"]["DISP"]) if "U" in v["PointData"] else float("inf")})
    n_puste = sum(len(x["puste"]) + len(x["brak_wymaganych"]) for x in v2)
    e3 = max(x["e"] for x in v3)
    # V4: kopia pierwszego VTU z opróżnioną tablicą U musi dać dokładnie 1 puste pole
    src = sorted(jobs["b31"].glob("*.vtu"))[0]
    s = src.read_text(encoding="utf-8")
    i0 = s.index('Name="U"')
    a0, a1 = s.rindex("<DataArray", 0, i0), s.index(">", i0) + 1
    e_end = s.index("</DataArray>", a1)
    head = s[a0:a1].replace('format="binary"', 'format="ascii"')
    mut = s[:a0] + head + s[e_end:]
    pv4 = C / "V4_kopia_pusta_U.vtu"
    pv4.write_text(mut, encoding="utf-8")
    r4 = oss.read_vtu(pv4)
    return {"V1": {"status": "PASS" if all(x["ok"] for x in v1) else "FAIL", "zadania": v1},
            "V2": {"status": "PASS" if n_puste == 0 and v2 else "FAIL", "puste_pola": n_puste, "pliki": v2, "limit": 0},
            "V3": {"status": oss.ocena(e3, LIM_V3), "e": e3, "limit": LIM_V3, "pliki": v3},
            "V4": {"status": "PASS" if len(r4["puste"]) == 1 and r4["puste"][0]["pole"] == "U" else "FAIL", "plik": "oss/ccx/V4_kopia_pusta_U.vtu",
                   "zgloszone_puste": r4["puste"]}}


KRYTERIA = ["P1", "P2", "P3", "R1", "R2", "C1", "C2", "V1", "V2", "V3", "V4"]


def summarize(cases: dict) -> dict:
    st = {k: cases.get(k, {}).get("status", "BLOCKED") for k in KRYTERIA}
    if any(v == "FAIL" for v in st.values()):
        oc = "FAIL"
    elif any(v == "BLOCKED" for v in st.values()):
        oc = "BLOCKED"
    else:
        oc = "PASS"
    return {"ocena_przypadkow": oc, "statusy": st, "pass": sum(v == "PASS" for v in st.values()), "z": len(KRYTERIA),
            "kontrola_P0": cases.get("P0", {}).get("status", "BLOCKED"),
            "blokady": {k: {"przyczyna": cases[k]["przyczyna"], "warunek": cases[k]["warunek_odblokowania"]}
                        for k in KRYTERIA if st[k] == "BLOCKED" and k in cases}}


# ------------------------------------------------------------------ przebieg

def _wsl(distro: str, out_oss: Path, timeout=1200) -> dict:
    cmd = ["wsl", "-d", distro, "--", "bash", wslpath(ROOT / SCRIPT_REL), wslpath(out_oss), wslpath(ROOT)]
    t0 = dt.datetime.now()
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout)
        rc, raw = p.returncode, (p.stdout + b"\n" + p.stderr)
    except (OSError, subprocess.TimeoutExpired) as ex:
        rc, raw = -1, str(ex).encode()
    txt = raw.replace(b"\x00", b"").decode("utf-8", errors="replace")  # wsl.exe pisze komunikaty w UTF-16
    return {"polecenie": " ".join(cmd), "kod": rc, "czas_s": (dt.datetime.now() - t0).total_seconds(), "wyjscie": txt[-4000:]}


def _status_file(o: Path) -> dict:
    p = o / "status.txt"
    if not p.exists():
        return {}
    return {k: int(v) for k, v in (l.split("=", 1) for l in p.read_text(encoding="utf-8").splitlines() if "=" in l)}


def _versions(o: Path) -> dict:
    p = o / "wersje.txt"
    return dict(l.split("=", 1) for l in p.read_text(encoding="utf-8").splitlines() if "=" in l) if p.exists() else {}


def _time_v(p: Path) -> dict:
    if not p.exists():
        return {}
    s = p.read_text(encoding="utf-8", errors="replace")
    import re
    w = re.search(r"Elapsed \(wall clock\) time.*: (\S+)", s)
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", s)
    return {"czas_scienny": w.group(1) if w else None, "RAM_szczyt_kB": int(m.group(1)) if m else None}


def plot(out: Path, o: Path, cases: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    M, S = o / "poiseuille/Maxwell", o / "poiseuille/Stokes"
    if cases["P1"]["status"] != "BLOCKED":
        t, u = oss.read_probe_vector(M / "probe_U")
        tt = np.linspace(0, 2, 401)
        ax[0, 0].plot(tt, oss.waters_king(cases["P1"]["eta_sondy"], tt, POIS["K"], POIS["h"], POIS["nu"], POIS["nuM"], POIS["lam"]), "k-", label="Waters–King")
        ax[0, 0].plot(t[::10], u[::10, 0], "o", ms=3, label="pimpleFoam (Maxwell)")
        ax[0, 0].set(xlabel="t [s]", ylabel="U_x w osi [m/s]", title=f"P1 Maxwell: e = {cases['P1']['e']*100:.2f}% (limit 2%)")
        ax[0, 0].legend()
    for case, lab, fn, key in ((M, "Maxwell", lambda e, t: oss.waters_king(e, t, POIS["K"], POIS["h"], POIS["nu"], POIS["nuM"], POIS["lam"]), "P2"),
                               (S, "Stokes", lambda e, t: oss.poiseuille_newton(e, t, POIS["K"], POIS["h"], POIS["nu"]), "P3")):
        if cases[key]["status"] == "BLOCKED":
            continue
        for tt_, c in ((1, "C0"), (2, "C1")):
            a = oss.read_xy(case / f"line_U_t{tt_}.xy")
            yy = np.linspace(0, 1, 101)
            ax[0, 1].plot(fn(1 - yy, float(tt_)), yy, "-", color=c if lab == "Maxwell" else ("C2" if tt_ == 1 else "C3"), lw=1)
            ax[0, 1].plot(a[:, 1], a[:, 0], "o", ms=2.5, color=c if lab == "Maxwell" else ("C2" if tt_ == 1 else "C3"), label=f"{lab} t={tt_} s")
    ax[0, 1].set(xlabel="U_x [m/s]", ylabel="y [m] (0 = ściana, 1 = oś)", title=f"P2/P3 profile: e = {cases['P2'].get('e', float('nan'))*100:.2f}% / {cases['P3'].get('e', float('nan'))*100:.3f}%")
    ax[0, 1].legend(fontsize=8)
    for key, lab in (("R1", "jednorodny"), ("R2", "grzanie 10 kW (R2)")):
        if cases[key]["status"] != "BLOCKED":
            ax[1, 0].plot(np.array(cases[key]["t_T"]) * 1e3, cases[key]["Tmax"], label=lab)
    ax[1, 0].axhline(RHO["T0"] * (1 + LIM_DRYF), color="r", ls="--", lw=0.8, label="T₀(1+10⁻⁴)")
    ax[1, 0].set(xlabel="t [ms]", ylabel="max T [K]", title=f"R1 dryf p/T: {cases['R1'].get('dryf_p', float('nan')):.1e} / {cases['R1'].get('dryf_T', float('nan')):.1e}")
    ax[1, 0].legend(fontsize=8)
    if cases["C2"]["status"] != "BLOCKED":
        r = cases["C2"]["klatki"]
        ax[1, 1].plot([x["F"] for x in r], [x["delta_wz"] for x in r], "k-", label="F L³/(3EI)")
        ax[1, 1].plot([x["F"] for x in r], [x["delta_num"] for x in r], "o", label="ccx B31 (klatki 1–4)")
        ax[1, 1].set(xlabel="F", ylabel="ugięcie końca δ", title=f"C2 B31: e = {cases['C2']['e']*100:.2f}% (limit 2%)")
        ax[1, 1].legend()
    fig.suptitle(f"K02.8 / T29 — {out.name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "T29_wykresy.png", dpi=110)
    plt.close(fig)


def run(runs: Path, distro: str = "Ubuntu-22.04", run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K02.8-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    o = out / "oss"
    w = _wsl(distro, o)
    (out / "wsl.log").write_text(f"{w['polecenie']}\nkod={w['kod']} czas_s={w['czas_s']:.1f}\n{w['wyjscie']}\n", encoding="utf-8")
    rc = _status_file(o)
    if w["kod"] != 0 or rc.get("koniec") != 0:
        why = f"wywołanie WSL ({distro}) zakończone kodem {w['kod']}; status skryptu: {rc or 'brak'}"
        cases = {k: _blocked(why, ODBLOKUJ_WSL) for k in KRYTERIA + ["P0"]}
    else:
        cases = {**eval_poiseuille(o, rc), **eval_rho(o, rc), **eval_ccx(o, rc), **eval_vtu(o, rc)}
    summ = summarize(cases)
    res = {"run_id": run_id, "stage": "K02", "increment": "K02.8 T29 Środowisko i importy OSS", "rodzaj": "TECH",
           "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions(), "wsl_distro": distro,
           "wersje_oss": _versions(o), "status_sekcji": rc, "wsl": {k: w[k] for k in ("polecenie", "kod", "czas_s")},
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia": {r: sha256_file(ROOT / r) for r in INPUT_RELS + [SCRIPT_REL]},
           "zasoby": {n: _time_v(o / p) for n, p in (("pimpleFoam_Maxwell", "poiseuille/Maxwell/time.txt"), ("pimpleFoam_Stokes", "poiseuille/Stokes/time.txt"),
                                                     ("rhoPimpleFoam", "rho_jednorodny/time.txt"), ("rhoPimpleFoam_grzanie", "rho_grzanie/time.txt"),
                                                     ("ccx_b31", "ccx/time_ccx_b31.txt"), ("ccx_b31_kroki", "ccx/time_ccx_b31_kroki.txt"))},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k02_8"] + sys.argv[1:]),
           "przypadki": cases, "podsumowanie": summ}
    if summ["ocena_przypadkow"] != "BLOCKED" or any(c.get("status") != "BLOCKED" for c in cases.values()):
        try:
            plot(out, o, cases)
        except Exception as ex:  # wykres nie jest kryterium
            res["wykres_blad"] = repr(ex)
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return out


EXIT = {"PASS": 0, "FAIL": 1, "BLOCKED": 2}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--wsl-distro", default="Ubuntu-22.04")
    a = ap.parse_args(argv)
    out = run(Path(a.runs), a.wsl_distro)
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    s = res["podsumowanie"]
    print(out)
    print(f"ocena przypadków: {s['ocena_przypadkow']} ({s['pass']}/{s['z']}); statusy: {s['statusy']}")
    return EXIT[s["ocena_przypadkow"]]


if __name__ == "__main__":
    sys.exit(main())
