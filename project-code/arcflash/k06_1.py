"""Przebieg K06.1 — T43 CFD Solver Adapter (M10, F06) + T07/T54 (TECH CFD, V1) + T32 (V1) na REF-BOX.

Uruchomienie:  python -X utf8 -m arcflash.k06_1 [--runs runs]
Kryteria: raporty/K06_1_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/K06_1_wzorzec.json, technical-oracles.json).
Karta właściciela REF-BOX (wymiary, gaz, kₚ, power.csv) + karta TECH (siatka, Δt, zapis, płaty) → Gmsh z płatem panel_x_max →
OpenFOAM v2312 rhoPimpleFoam 0–0,15 s (źródło 0–0,1 s) → adapter arcflash/wyniki_cfd.py (pola z dysku) → zestawienie wzór / 0D /
CFD pole / CFD funkcja solvera. Przypadki błędne B1–B4 to kopie chwili 0,1 s w `bledne/`; adapter odmawia tylko danej wielkości.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

from . import cfd, energia, luk, siatka, verify, wyniki_cfd, zerod
from .k00 import ROOT, code_hash, env_versions
from .k05_1 import _jsonable, _probuj
from .manifest import sha256_file
from .power import load_power_csv

OWNER_REL = "inputs/startowe/models/REF-BOX/case.json"
POWER_REL = "inputs/startowe/models/REF-BOX/power.csv"
TECH_REL = "inputs/fixture_TECH/T43/case_REFBOX_CFD.json"
SPEC_REL = "raporty/K06_1_specyfikacja.md"
SZABLON_RELS = [f"inputs/fixture_TECH/T41/szablon/{p}" for p in ("system/fvSchemes", "system/fvSolution", "constant/turbulenceProperties")]
SKRYPTY_RELS = [cfd.SKRYPT_REL, cfd.SKRYPT_NAZWANE_REL]
PANEL = "panel_x_max"
DT_0D = 1e-3
WIELKOSCI = ("p", "T", "U", "rho", "e", "phi")

FUNKCJE = """
functions
{
    // K06.1 (T43): dane liczone przez solver w trakcie biegu — niezależny nośnik do porównania z adapterem
    zapis_e
    {
        type            writeObjects;
        libs            (utilityFunctionObjects);
        objects         (e);
        writeControl    writeTime;
    }
    srednie
    {
        type            volFieldValue;
        libs            (fieldFunctionObjects);
        fields          (p T rho);
        operation       volAverage;
        regionType      all;
        writeFields     false;
        writeControl    timeStep;
        writeInterval   1;
        log             false;
    }
    masa
    {
        type            volFieldValue;
        libs            (fieldFunctionObjects);
        fields          (rho);
        operation       volIntegrate;
        regionType      all;
        writeFields     false;
        writeControl    timeStep;
        writeInterval   1;
        log             false;
    }
    panel_srednia
    {
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        fields          (p);
        operation       areaAverage;
        regionType      patch;
        name            panel_x_max;
        writeFields     false;
        writeControl    timeStep;
        writeInterval   1;
        log             false;
    }
    panel_calka
    {
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        fields          (p);
        operation       areaIntegrate;
        regionType      patch;
        name            panel_x_max;
        writeFields     false;
        writeControl    timeStep;
        writeInterval   1;
        log             false;
    }
}
"""


def _rel(p: Path, out: Path) -> str:
    return Path(p).relative_to(out).as_posix()


def _karta(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _geo(owner: dict) -> dict:
    d = owner["dimensions_m"]
    return {"ksztalt": "prostopadloscian", "origin_m": [float(x) for x in owner["origin_m"]], "dims_m": [float(d["x"]), float(d["y"]), float(d["z"])]}


def _pp(case: Path, obiekt: str, plik: str) -> dict:
    """postProcessing/<obiekt>/0/<plik> → kolumny (czytaj_postprocessing)."""
    f = Path(case) / "postProcessing" / obiekt / "0" / plik
    return wyniki_cfd.czytaj_postprocessing(f) if f.exists() else {}


def _w_chwili(kol: dict, nazwa: str, t: float) -> float | None:
    if not kol or nazwa not in kol:
        return None
    i = int(np.argmin(np.abs(kol["Time"] - t)))
    return float(kol[nazwa][i]) if abs(kol["Time"][i] - t) <= 1e-9 else None


# ======================= 0D (M09) z karty właściciela =======================
def galaz_0d(out: Path, owner_path: Path, kp: float, kp_zrodlo: str) -> dict:
    d = out / "0D"
    d.mkdir(parents=True)
    m07 = luk.replay_karta(owner_path)
    rozd = energia.rozdziel(m07, kp, "gaz", kp_zrodlo)
    reg = zerod.region_z_karty(owner_path)
    w = zerod.rozwiaz(reg, rozd["zrodlo"], (float(rozd["t_s"][0]), float(rozd["t_s"][-1])), DT_0D)
    zerod.zapisz_serie(w, d / "serie_gaz.csv")
    return {"region": reg.id, "V_m3": reg.V_m3, "rejestr": rozd["rejestr"], "t_s": w["t_s"], "p_abs_Pa": w["p_abs_Pa"], "T_K": w["T_K"],
            "m_kg": w["m_kg"], "p0_Pa": float(w["p_abs_Pa"][0]), "p_k_Pa": float(w["p_abs_Pa"][-1]),
            "dp_Pa": float(w["p_abs_Pa"][-1] - w["p_abs_Pa"][0]), "dT_K": float(w["T_K"][-1] - w["T_K"][0]),
            "dU_J": float(w["U_J"][-1] - w["U_J"][0]), "m0_kg": float(w["m_kg"][0]), "typ": w["typ"], "nosnik": w["nosnik"],
            "solver": w["solver"], "seria": "0D/serie_gaz.csv"}


# ======================= CFD =======================
def galaz_cfd(out: Path, owner: dict, tech: dict, rozd: dict, power: Path) -> dict:
    spec = tech["siatki"][0]
    d = out / "cfd"
    platy = [s["nazwa"] for s in tech["sciany"]]
    nazwa = tech["strefa"]["nazwa"]
    g = siatka.zbuduj_grupy(_geo(owner), spec, d / "gmsh", grupy_scian=tech["sciany"], objetosc=nazwa)
    case = d / "case"
    imp = cfd.importuj_nazwane(g["msh"], case, platy)
    karta = dict(owner, cfd=tech["cfd"])
    sysd = cfd.zapisz_system(case, karta, (0.0, float(tech["cfd"]["t_koniec_s"])))
    cd = case / "system" / "controlDict"
    cd.write_text(cd.read_text(encoding="utf-8") + FUNKCJE, encoding="utf-8", newline="\n")
    wy = {"siatka": spec, "msh": _rel(g["msh"], out), "case": _rel(case, out), "mapa": "cfd/gmsh/mapa_gmsh.json",
          "gmsh_grupy": {k: {kk: v for kk, v in gr.items() if kk != "encje"} for k, gr in g["mapa"]["grupy"].items()},
          "import": {"kod": imp["kod"], "czas_s": imp["czas_s"], "checkMesh": imp["checkMesh"], "patchIntegrate": imp["patchIntegrate"]},
          "controlDict": "cfd/case/system/controlDict", "okno_solvera_s": [0.0, float(tech["cfd"]["t_koniec_s"])]}
    if imp["kod"] != 0 or not imp["checkMesh"]["mesh_ok"]:
        return wy | {"status": "BLOCKED", "przyczyna": f"import OpenFOAM: kod {imp['kod']}, mesh_ok {imp['checkMesh']['mesh_ok']}",
                     "warunek_odblokowania": "naprawić OpenFOAM v2312 w WSL, powtórzyć K06.1"}
    st = cfd.strefa_po_imporcie(case, nazwa, g["mapa"]["grupy"][nazwa]["V_geo_m3"])
    wy["strefa"] = {k: v for k, v in st.items() if k != "komorki"}
    zr = energia.normalizuj(rozd, st)
    wy["zrodlo_M08"] = {"jednostka": zr["jednostka"], "strefa": zr["strefa"], "V_strefy_m3": zr["V_strefy_m3"], "n_komorek": zr["n_komorek"],
                        "t_s": zr["t_s"], "q_v_W_m3": zr["q_v"]}
    wy["przygotowanie"] = cfd.przygotuj(case, karta, zr, patche=platy)
    bieg = cfd.uruchom(case)
    wy["solver"] = {k: bieg[k] for k in ("polecenie", "kod", "czas_s", "log_N_komorek", "log_V_m3", "zakonczony", "n_krokow")}
    if bieg["kod"] != 0 or not bieg["zakonczony"]:
        return wy | {"status": "BLOCKED", "przyczyna": f"rhoPimpleFoam: kod {bieg['kod']}, zakończony {bieg['zakonczony']}",
                     "warunek_odblokowania": "sprawdzić log.rhoPimpleFoam, naprawić przypadek, powtórzyć K06.1"}
    kp = float(owner["source"]["kp"])
    chwile = cfd.czasy_zapisu(case)
    wy["chwile_zapisu"] = chwile
    wy["suma_zrodla"] = verify.suma_zrodla(case, power, kp)
    t_zr = float(rozd["t_s"][-1])
    wy["energia_pol"] = verify.energia_pol(case, float(owner["fluid"]["gamma"]), float(owner["fluid"]["R_J_kgK"]), power, kp,
                                           [c for c in chwile if float(c) <= t_zr + 1e-12])
    # adapter M10: wszystkie chwile z dysku
    eks = wyniki_cfd.eksport(case, WIELKOSCI, platy=(PANEL,))
    wy["adapter"] = eks
    wyniki_cfd.zapisz_csv(eks, d / "wyniki_cfd.csv", out.name)
    wy["adapter_csv"] = "cfd/wyniki_cfd.csv"
    wy["funkcje_solvera"] = {
        "srednie": {"plik": "cfd/case/postProcessing/srednie/0/volFieldValue.dat", **_pp(case, "srednie", "volFieldValue.dat")},
        "masa": {"plik": "cfd/case/postProcessing/masa/0/volFieldValue.dat", **_pp(case, "masa", "volFieldValue.dat")},
        "panel_srednia": {"plik": "cfd/case/postProcessing/panel_srednia/0/surfaceFieldValue.dat",
                          **_pp(case, "panel_srednia", "surfaceFieldValue.dat")},
        "panel_calka": {"plik": "cfd/case/postProcessing/panel_calka/0/surfaceFieldValue.dat",
                        **_pp(case, "panel_calka", "surfaceFieldValue.dat")}}
    wy["status"] = "OBLICZONE"
    return wy


# ======================= przypadki błędne B1–B4 (kopie chwili 0,1 s) =======================
def _kopia(src: Path, dst: Path, chwila: str) -> Path:
    (dst / "constant").mkdir(parents=True)
    shutil.copytree(src / "constant" / "polyMesh", dst / "constant" / "polyMesh")
    (dst / "0").mkdir()
    shutil.copyfile(src / "0" / "V", dst / "0" / "V")
    shutil.copytree(src / chwila, dst / chwila)
    return dst


def przypadki_bledne(out: Path, case: Path, chwila: str) -> dict:
    b = out / "bledne"
    b.mkdir()
    res = {}

    def wykonaj(klucz, edycja, opis):
        c = _kopia(case, b / klucz / "case", chwila)
        edycja(c / chwila)
        r = _probuj(lambda: wyniki_cfd.eksport(c, WIELKOSCI, platy=(PANEL,), wybrane=[chwila]))
        if r["odmowa"]:
            res[klucz] = {"edycja": opis, "case": _rel(c, out), "wyjatek_calego_eksportu": r}
            return
        e = r["wynik"]
        res[klucz] = {"edycja": opis, "case": _rel(c, out), "chwile": e["chwile"],
                      "rekordy": [{k: v for k, v in x.items() if k in ("wielkosc", "status", "kod", "komunikat", "wartosc")} for x in e["rekordy"]]}

    def b1(d: Path):
        (d / "T").unlink()

    def b2(d: Path):
        f = d / "phi"
        s = f.read_text(encoding="utf-8")
        f.write_text(re.sub(r"dimensions\s+\[[^\]]*\]\s*;", "dimensions      [0 3 -1 0 0 0 0];", s, count=1), encoding="utf-8", newline="\n")

    def b3(d: Path):
        f = d / "p"
        s = f.read_text(encoding="utf-8")
        f.write_text(re.sub(rf"\b{PANEL}\s*\{{[^{{}}]*\}}", "", s, count=1), encoding="utf-8", newline="\n")

    def b4(d: Path):
        f = d / "uniform" / "time"
        s = f.read_text(encoding="utf-8")
        f.write_text(re.sub(r"(^\s*value\s+)([0-9.eE+\-]+)(\s*;)", lambda m: f"{m.group(1)}{float(chwila) + 0.01!r}{m.group(3)}", s, count=1,
                            flags=re.M), encoding="utf-8", newline="\n")

    wykonaj("B1_brak_T", b1, f"usunięty plik {chwila}/T")
    wykonaj("B2_phi_objetosciowy", b2, f"{chwila}/phi: wymiary [0 3 -1 0 0 0 0] (strumień objętościowy bez ρ)")
    wykonaj("B3_brak_wpisu_panelu", b3, f"{chwila}/p: usunięty wpis {PANEL} z boundaryField")
    wykonaj("B4_czas_niezgodny", b4, f"{chwila}/uniform/time: value = {float(chwila) + 0.01!r}")
    return res


# ======================= zestawienie (M14: nośnik każdego wyniku) =======================
def zestawienie(res: dict, owner: dict, run_id: str) -> list[dict]:
    """Δp i ΔT: wzór (z karty) / 0D (M09) / CFD pole (adapter) / CFD funkcja solvera (volFieldValue), w chwilach zapisu."""
    c = res["cfd"]
    fl = owner["fluid"]
    g, R = float(fl["gamma"]), float(fl["R_J_kgK"])
    d = owner["dimensions_m"]
    V = float(d["x"]) * float(d["y"]) * float(d["z"])
    m0 = float(fl["initial_p_abs_Pa"]) * V / (R * float(fl["initial_T_K"]))
    cv = R / (g - 1.0)
    kp = float(owner["source"]["kp"])
    t_p, P = load_power_csv(ROOT / POWER_REL)
    t_p, P = np.asarray(t_p, float), np.asarray(P, float)
    eks = c["adapter"]
    s0 = c["funkcje_solvera"]["srednie"]
    o = res["0D"]
    p0 = wyniki_cfd.rekord(eks, "0", "p")["wartosc"]
    T0 = wyniki_cfd.rekord(eks, "0", "T")["wartosc"]
    out = []
    for ch in eks["chwile"]:
        if ch["status"] != "OK" or ch["chwila"] == "0":
            continue
        t = ch["t_s"]
        tt = np.concatenate([t_p[t_p < t], [min(t, t_p[-1])]]) if t > t_p[0] else np.array([t_p[0]])
        Q = kp * float(np.sum(0.5 * (np.interp(tt[1:], t_p, P) + np.interp(tt[:-1], t_p, P)) * np.diff(tt)))
        wzor = {"dp_Pa": (g - 1.0) * Q / V, "dT_K": Q / (m0 * cv)}
        i0 = int(np.argmin(np.abs(np.asarray(o["t_s"]) - min(t, o["t_s"][-1]))))
        zd = {"dp_Pa": float(o["p_abs_Pa"][i0] - o["p_abs_Pa"][0]), "dT_K": float(o["T_K"][i0] - o["T_K"][0])} \
            if abs(o["t_s"][i0] - t) <= 1e-9 else None
        pole = {"dp_Pa": wyniki_cfd.rekord(eks, ch["chwila"], "p")["wartosc"] - p0,
                "dT_K": wyniki_cfd.rekord(eks, ch["chwila"], "T")["wartosc"] - T0}
        pf, Tf = _w_chwili(s0, "volAverage(p)", t), _w_chwili(s0, "volAverage(T)", t)
        fun = {"dp_Pa": pf - p0 if pf is not None else None, "dT_K": Tf - T0 if Tf is not None else None}
        for wlk, jedn in (("dp_Pa", "Pa"), ("dT_K", "K")):
            typ = "przyrost od p₀ (średnia komory)" if wlk == "dp_Pa" else None
            for zr, nos, val in (("wzór", "rachunek z karty: (γ−1)kₚ∫P dt / V; kₚ∫P dt/(m₀cᵥ)", wzor[wlk]),
                                 ("0D", "M09 zerod (średnia komory)", None if zd is None else zd[wlk]),
                                 ("CFD pole", wyniki_cfd.NOSNIK + " → adapter M10, średnia objętościowa", pole[wlk]),
                                 ("CFD funkcja solvera", "volFieldValue volAverage (postProcessing/srednie)", fun[wlk])):
                if val is None:
                    continue
                out.append({"run_id": run_id, "t_s": t, "wielkosc": wlk, "zrodlo": zr, "wartosc": float(val), "jednostka": jedn,
                            "typ_cisnienia": typ, "nosnik": nos})
    return out


# ======================= przebieg =======================
def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"K06.1-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    owner_path, power = ROOT / OWNER_REL, ROOT / POWER_REL
    owner, tech = _karta(OWNER_REL), _karta(TECH_REL)
    import scipy
    res = {"run_id": run_id, "stage": "K06", "increment": "K06.1 T43 CFD Solver Adapter + T07/T54 (TECH CFD) + T32 (V1)", "rodzaj": "TECH",
           "started": t0.isoformat(), "code_sha256": kod, "env": env_versions() | {"scipy": scipy.__version__},
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {r: sha256_file(ROOT / r) for r in [OWNER_REL, POWER_REL, TECH_REL] + SKRYPTY_RELS + SZABLON_RELS},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k06_1"] + sys.argv[1:])}
    kp = float(owner["source"]["kp"])
    kp_zr = tech["kp_zrodlo"]
    res["0D"] = galaz_0d(out, owner_path, kp, kp_zr)
    m07 = luk.replay_karta(owner_path)
    res["M07"] = {"E_J": m07["E_J"], "t_s": m07["t_s"], "P_W": m07["P_W"], "tryb": m07["tryb"], "port": m07["port"]}
    rozd = energia.rozdziel(m07, kp, tech["strefa"]["nazwa"], kp_zr)
    res["M08"] = rozd["rejestr"]
    r = _probuj(lambda: galaz_cfd(out, owner, tech, rozd, power))
    res["cfd"] = r["wynik"] if not r["odmowa"] else {"status": "ODMOWA", **r}
    if res["cfd"].get("status") == "OBLICZONE":
        case = out / res["cfd"]["case"]
        ch = next(c for c in res["cfd"]["chwile_zapisu"] if abs(float(c) - float(rozd["t_s"][-1])) <= 1e-12)
        res["bledne"] = przypadki_bledne(out, case, ch)
        res["zestawienie"] = zestawienie(res, owner, run_id)
        with open(out / "zestawienie.csv", "w", encoding="utf-8", newline="") as f:
            f.write("run_id;t_s;wielkosc;zrodlo;wartosc;jednostka;typ_cisnienia;nosnik\n")
            for w in res["zestawienie"]:
                f.write(";".join("" if w[k] is None else (repr(w[k]) if isinstance(w[k], float) else str(w[k]))
                                 for k in ("run_id", "t_s", "wielkosc", "zrodlo", "wartosc", "jednostka", "typ_cisnienia", "nosnik")) + "\n")
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()
                           and (p.suffix in (".msh", ".json", ".csv", ".dat") or p.name in ("fvOptions", "cellZones", "V", "p", "T", "U", "rho",
                                                                                            "e", "phi", "time", "controlDict", "boundary")
                                or p.name.startswith("log."))}
    try:
        _plot(out, res)
    except Exception as ex:  # wykres nie jest kryterium
        res["wykres_blad"] = repr(ex)
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(_jsonable(res), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def _plot(out: Path, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = res.get("zestawienie") or []
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.5))
    sty = {"wzór": ("k--", None), "0D": ("C0-", None), "CFD pole": ("o", "C3"), "CFD funkcja solvera": ("x", "C2")}
    for a, wlk, jedn in ((ax[0], "dp_Pa", "Δp̄ od p₀ [Pa]"), (ax[1], "dT_K", "ΔT̄ [K]")):
        for zr, (fmt, col) in sty.items():
            w = sorted((r["t_s"], r["wartosc"]) for r in z if r["wielkosc"] == wlk and r["zrodlo"] == zr)
            if w:
                a.plot(*zip(*w), fmt, ms=7, mfc="none", label=zr, **({"color": col} if col else {}))
        a.axvline(0.1, color="0.6", lw=0.8, ls=":")
        a.set(xlabel="t [s]", ylabel=jedn, title=f"{jedn}: źródło 0–0,1 s, potem bez źródła")
        a.legend(fontsize=8)
    a = ax[2]
    a.axis("off")
    c = res.get("cfd", {})
    lin = [f"status CFD: {c.get('status')}"]
    if c.get("status") == "OBLICZONE":
        eks = c["adapter"]
        lin += [f"siatka: {eks['n_komorek']} kom., V = {eks['V_m3']:.6f} m³, panel A = {eks['platy'][PANEL]['A_m2']:.6f} m²",
                f"solver: {c['solver']['n_krokow']} kroków, {c['solver']['czas_s']:.0f} s",
                f"Σq̇ᵥΔV: {np.mean(c['suma_zrodla']['P_cfd_W']):.4f} W, E {c['suma_zrodla']['E_cfd_J']:.4f} J",
                f"ΔE z pól (≤0,1 s): e_max {c['energia_pol']['e_max']:.2e}"]
        for k, v in (res.get("bledne") or {}).items():
            odm = [f"{r['wielkosc']}:{r['kod']}" for r in v.get("rekordy", []) if r["status"] == "ODMOWA"]
            lin.append(f"{k}: odmowy {', '.join(odm) if odm else 'brak'}")
    a.text(0, 1, "\n".join(lin), va="top", family="monospace", fontsize=8)
    fig.suptitle(f"K06.1 / T43, T07, T54, T32 — {out.name} (TECH; REF-BOX 1000 W, kₚ 0,5)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "K06_1_przebieg.png", dpi=110)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    out = run(Path(a.runs))
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
