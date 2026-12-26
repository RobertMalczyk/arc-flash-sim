"""Przebieg K06.2 — T09 zbieżność osobno h i Δt (V1: pik i impuls Δp na panelu) na REF-BOX z małą strefą i krótkim impulsem.

Uruchomienie:  python -X utf8 -m arcflash.k06_2 [--runs runs] [--dev]
Kryteria: raporty/K06_2_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/K06_2_wzorzec.json, technical-oracles.json).
Karta właściciela REF-BOX (wymiary, gaz, kₚ) + karta TECH T09 (strefa, impuls mocy, 3 siatki, 3 kroki, okno, biegi) →
Gmsh (strefa + płat panel_x_max) → OpenFOAM v2312 rhoPimpleFoam, 5 biegów równolegle → analiza arcflash/zbieznosc.py
(pik, impuls, ε₂₃, uporządkowanie, GCI) + adapter wyniki_cfd (ściana z komórek właścicieli wobec funkcji solvera).
Przypadki błędne X1–X5: trójki liczb i kopie fragmentów przypadków w `bledne/`.
--dev: próba DEV potoku (h₁, Δt₁, okno 0,002 s), bez oceny kryteriów.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

from . import cfd, energia, luk, siatka, verify, wyniki_cfd, zbieznosc
from .k00 import ROOT, code_hash, env_versions
from .k05_1 import _jsonable
from .k06_1 import FUNKCJE, PANEL, _geo, _karta, _pp, _rel
from .manifest import sha256_file


def _probuj(fn) -> dict:
    """Odmowa z kodem błędu modułu (ZbieznoscError, WynikiError, CfdError, CzasError…); inny wyjątek → WYJATEK_<typ>."""
    try:
        return {"odmowa": False, "wynik": fn()}
    except Exception as e:  # noqa: BLE001 — zapis z kodem, ocenia test kryterium
        return {"odmowa": True, "kod": getattr(e, "kod", None) or f"WYJATEK_{type(e).__name__}", "komunikat": str(e)}

OWNER_REL = "inputs/startowe/models/REF-BOX/case.json"
TECH_REL = "inputs/fixture_TECH/T09/case_REFBOX_PULS.json"
SPEC_REL = "raporty/K06_2_specyfikacja.md"
SZABLON_RELS = [f"inputs/fixture_TECH/T41/szablon/{p}" for p in ("system/fvSchemes", "system/fvSolution", "constant/turbulenceProperties")]
SKRYPTY_RELS = [cfd.SKRYPT_REL, cfd.SKRYPT_NAZWANE_REL]
LIMITY = {"h": 0.05, "dt": 0.03}       # plan: ≤5% dla h, ≤3% dla Δt (dwa najdrobniejsze poziomy)


def karta_biegu(owner: dict, tech: dict, bieg: dict) -> dict:
    dt_s = float(tech["kroki_s"][bieg["krok"]])
    co = int(round(float(tech["zapis_pol_co_s"]) / dt_s))
    return dict(owner, cfd={"dt_s": dt_s, "zapis_co_krokow": co, "t_koniec_s": float(tech["okno_s"][1])})


def przygotuj_bieg(case: Path, owner: dict, tech: dict, bieg: dict, rozd: dict, ru: float = cfd.RU_SOLVERA) -> dict:
    """Słowniki przypadku po imporcie siatki (deterministycznie): controlDict z Δt i zapisem biegu + funkcje solvera, źródło M08
    na strefę zmierzoną po imporcie, pola początkowe i fvOptions (cfd.przygotuj). Test P odtwarza je i porównuje bajtowo."""
    case = Path(case)
    karta = karta_biegu(owner, tech, bieg)
    cfd.zapisz_system(case, karta, (float(tech["okno_s"][0]), float(tech["okno_s"][1])))
    cd = case / "system" / "controlDict"
    cd.write_text(cd.read_text(encoding="utf-8") + FUNKCJE, encoding="utf-8", newline="\n")
    nazwa = tech["strefa"]["nazwa"]
    st = cfd.strefa_po_imporcie(case, nazwa)
    zr = energia.normalizuj(rozd, st)
    prz = cfd.przygotuj(case, karta, zr, patche=[s["nazwa"] for s in tech["sciany"]], ru=ru)
    return {"karta_cfd": karta["cfd"], "strefa": {k: v for k, v in st.items() if k != "komorki"},
            "zrodlo_M08": {"jednostka": zr["jednostka"], "V_strefy_m3": zr["V_strefy_m3"], "n_komorek": zr["n_komorek"],
                           "t_s": zr["t_s"], "q_v_W_m3": zr["q_v"]}, "przygotowanie": prz}


def _siatki(out: Path, owner: dict, tech: dict, ids: set[str]) -> dict:
    strefa = dict(tech["strefa"])
    wy = {}
    for spec in tech["siatki"]:
        if spec["id"] not in ids:
            continue
        g = siatka.zbuduj_grupy(_geo(owner), spec, out / "cfd" / "siatki" / spec["id"], grupy_scian=tech["sciany"], strefa=strefa)
        wy[spec["id"]] = {"msh": g["msh"], "spec": spec,
                          "grupy": {k: {kk: v for kk, v in gr.items() if kk != "encje"} for k, gr in g["mapa"]["grupy"].items()}}
    return wy


def _import(out: Path, bieg: dict, sia: dict, platy: list[str]) -> dict:
    case = out / "cfd" / bieg["id"] / "case"
    imp = cfd.importuj_nazwane(sia[bieg["siatka"]]["msh"], case, platy)
    return {"case": case, "imp": imp}


def _bieg_wynik(out: Path, owner: dict, tech: dict, bieg: dict, case: Path, imp: dict, prz: dict, solv: dict, power: Path) -> dict:
    kp = float(owner["source"]["kp"])
    w = {"id": bieg["id"], "siatka": bieg["siatka"], "krok": bieg["krok"], "os": bieg["os"], "case": _rel(case, out),
         "import": {"kod": imp["kod"], "czas_s": imp["czas_s"], "checkMesh": imp["checkMesh"], "patchIntegrate": imp["patchIntegrate"]},
         **prz, "solver": {k: solv[k] for k in ("polecenie", "kod", "czas_s", "log_N_komorek", "log_V_m3", "zakonczony", "n_krokow")}}
    w["reszty"] = zbieznosc.reszty_logu(case / "log.rhoPimpleFoam")
    if solv["kod"] != 0 or not solv["zakonczony"]:
        w["status"] = "BLOCKED"
        w["przyczyna"] = f"rhoPimpleFoam: kod {solv['kod']}, zakończony {solv['zakonczony']}"
        return w
    w["suma_zrodla"] = verify.suma_zrodla(case, power, kp)
    w["funkcje_solvera"] = {
        "srednie": {"plik": f"{w['case']}/postProcessing/srednie/0/volFieldValue.dat", **_pp(case, "srednie", "volFieldValue.dat")},
        "masa": {"plik": f"{w['case']}/postProcessing/masa/0/volFieldValue.dat", **_pp(case, "masa", "volFieldValue.dat")},
        "panel_srednia": {"plik": f"{w['case']}/{zbieznosc.PANEL_DAT}", **_pp(case, "panel_srednia", "surfaceFieldValue.dat")}}
    w["chwile_zapisu"] = cfd.czasy_zapisu(case)
    eks = wyniki_cfd.eksport(case, ("p", "T"), platy=(PANEL,))
    w["adapter"] = eks
    wyniki_cfd.zapisz_csv(eks, case.parent / "wyniki_cfd.csv", out.name)
    w["adapter_csv"] = _rel(case.parent / "wyniki_cfd.csv", out)
    r = _probuj(lambda: zbieznosc.metryki_biegu(case, tech["okno_s"]))
    w["metryki"] = r["wynik"] if not r["odmowa"] else {"status": "ODMOWA", **r}
    w["status"] = "OBLICZONE"
    return w


# ======================= przypadki błędne X1–X5 =======================
def _kopia_lekka(src: Path, dst: Path) -> Path:
    for rel in ("system/controlDict", "0/p", "0/V", "constant/polyMesh/owner", zbieznosc.PANEL_DAT):
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / rel, dst / rel)
    return dst


def przypadki_bledne(out: Path, tech: dict, cases: dict[str, Path]) -> dict:
    b = out / "bledne"
    b.mkdir()
    res = {}
    okno = tech["okno_s"]
    for k, (f, os_) in {"X1": ([100.0, 100.5, 102.0], "h"), "X2": ([80.0, 100.0, 108.0], "h")}.items():
        o = zbieznosc.ocena_osi(f, LIMITY[os_], 1.4, 1.4)
        res[k] = {"wejscie": f, "os": os_, "werdykt": o["werdykt"], "kod": o["kod"], "eps23": o["eps23"], "uporzadkowana": o["uporzadkowana"]}

    # X3: bieg osi h z innym Δt w controlDict → E_OS
    x3 = _kopia_lekka(cases["h1_dt3"], b / "X3" / "case")
    cd = x3 / "system" / "controlDict"
    s = cd.read_text(encoding="utf-8")
    cd.write_text(re.sub(r"^(deltaT\s+)[^;]+;", lambda m: f"{m.group(1)}{float(tech['kroki_s']['dt2'])!r};", s, count=1, flags=re.M),
                  encoding="utf-8", newline="\n")
    biegi = [("h1_dt3(X3)", x3), ("h2_dt3", cases["h2_dt3"]), ("h3_dt3", cases["h3_dt3"])]
    r = _probuj(lambda: zbieznosc.ocena_biegow("h", biegi, okno, LIMITY["h"]))
    res["X3"] = {"edycja": f"controlDict biegu h1_dt3: deltaT = Δt₂", "case": _rel(x3, out), "odmowa": r["odmowa"],
                 "kod": r.get("kod"), "komunikat": r.get("komunikat")}

    # X4: seria h2_dt3 ucięta do 0,008 s → E_OKNO
    x4 = _kopia_lekka(cases["h2_dt3"], b / "X4" / "case")
    f = x4 / zbieznosc.PANEL_DAT
    lin = f.read_text(encoding="utf-8").splitlines(keepends=True)
    f.write_text("".join(ln for ln in lin if ln.startswith("#") or not ln.strip() or float(ln.split()[0]) <= 0.008 + 1e-12),
                 encoding="utf-8", newline="")
    r = _probuj(lambda: zbieznosc.metryki_biegu(x4, okno))
    res["X4"] = {"edycja": "seria panelu h2_dt3 ucięta do 0,008 s", "case": _rel(x4, out), "odmowa": r["odmowa"],
                 "kod": r.get("kod"), "komunikat": r.get("komunikat")}

    # X5: 0/p niejednorodne → E_ODNIESIENIE
    x5 = _kopia_lekka(cases["h1_dt3"], b / "X5" / "case")
    n = zbieznosc.siatka_przypadku(x5)["n_komorek"]
    f = x5 / "0" / "p"
    s = f.read_text(encoding="utf-8")
    lista = "\n".join(repr(100000.0 + (i % 2)) for i in range(n))
    f.write_text(re.sub(r"internalField\s+uniform\s+[^;]+;", lambda m: f"internalField   nonuniform List<scalar> {n}\n(\n{lista}\n);", s, count=1),
                 encoding="utf-8", newline="\n")
    r = _probuj(lambda: zbieznosc.metryki_biegu(x5, okno))
    res["X5"] = {"edycja": "0/p biegu h1_dt3: pole niejednorodne (100 000 / 100 001 Pa)", "case": _rel(x5, out), "odmowa": r["odmowa"],
                 "kod": r.get("kod"), "komunikat": r.get("komunikat")}
    return res


# ======================= przebieg =======================
def run(runs: Path, run_id: str | None = None, dev: bool = False) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"K06.2{'-DEV' if dev else ''}-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    owner, tech = _karta(OWNER_REL), _karta(TECH_REL)
    if dev:
        tech = dict(tech, okno_s=[0.0, 0.002], biegi=[{"id": "h1_dt1", "siatka": "h1", "krok": "dt1", "os": ["dev"]}], osie={})
    power = ROOT / tech["moc_csv"]
    import scipy
    res = {"run_id": run_id, "stage": "K06", "increment": "K06.2 T09 zbieżność osobno h i Δt (V1: pik i impuls Δp na panelu)",
           "rodzaj": "DEV" if dev else "TECH", "started": t0.isoformat(), "code_sha256": kod, "env": env_versions() | {"scipy": scipy.__version__},
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {r: sha256_file(ROOT / r) for r in [OWNER_REL, TECH_REL, tech["moc_csv"]] + SKRYPTY_RELS + SZABLON_RELS},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k06_2"] + sys.argv[1:]), "okno_s": tech["okno_s"],
           "limity": LIMITY}
    kp = float(owner["source"]["kp"])
    karta_mocy = dict(owner, source=dict(owner["source"], csv=Path(tech["moc_csv"]).name), case_id=tech["case_id"])
    kp_path = out / "karta_mocy" / "case.json"
    kp_path.parent.mkdir(parents=True)
    kp_path.write_text(json.dumps(karta_mocy, indent=1, ensure_ascii=False), encoding="utf-8")
    shutil.copyfile(power, kp_path.parent / Path(tech["moc_csv"]).name)
    m07 = luk.replay_karta(kp_path)
    res["M07"] = {"E_J": m07["E_J"], "t_s": m07["t_s"], "P_W": m07["P_W"], "tryb": m07["tryb"], "port": m07["port"]}
    rozd = energia.rozdziel(m07, kp, tech["strefa"]["nazwa"], tech["kp_zrodlo"])
    res["M08"] = rozd["rejestr"]
    platy = [s["nazwa"] for s in tech["sciany"]]
    sia = _siatki(out, owner, tech, {b["siatka"] for b in tech["biegi"]})
    res["siatki"] = {k: {"msh": _rel(v["msh"], out), "spec": v["spec"], "grupy": v["grupy"]} for k, v in sia.items()}
    with cf.ThreadPoolExecutor(max_workers=len(tech["biegi"])) as ex:
        imp = dict(zip([b["id"] for b in tech["biegi"]], ex.map(lambda b: _import(out, b, sia, platy), tech["biegi"])))
    prz, blok = {}, {}
    for b in tech["biegi"]:
        i = imp[b["id"]]["imp"]
        if i["kod"] != 0 or not i["checkMesh"]["mesh_ok"]:
            blok[b["id"]] = f"import OpenFOAM: kod {i['kod']}, mesh_ok {i['checkMesh']['mesh_ok']}"
            continue
        r = _probuj(lambda: przygotuj_bieg(imp[b["id"]]["case"], owner, tech, b, rozd))
        if r["odmowa"]:
            blok[b["id"]] = f"przygotowanie: {r}"
        else:
            prz[b["id"]] = r["wynik"]
    gotowe = [b for b in tech["biegi"] if b["id"] in prz]
    with cf.ThreadPoolExecutor(max_workers=max(1, len(gotowe))) as ex:
        solv = dict(zip([b["id"] for b in gotowe], ex.map(lambda b: cfd.uruchom(imp[b["id"]]["case"]), gotowe)))
    res["biegi"] = {}
    for b in tech["biegi"]:
        if b["id"] in blok:
            res["biegi"][b["id"]] = {"id": b["id"], "status": "BLOCKED", "przyczyna": blok[b["id"]]}
            continue
        r = _probuj(lambda: _bieg_wynik(out, owner, tech, b, imp[b["id"]]["case"], imp[b["id"]]["imp"], prz[b["id"]], solv[b["id"]], power))
        res["biegi"][b["id"]] = r["wynik"] if not r["odmowa"] else {"id": b["id"], "status": "ODMOWA", **r}
    cases = {k: imp[k]["case"] for k in imp}
    if not dev and all(v.get("status") == "OBLICZONE" for v in res["biegi"].values()):
        res["osie"] = {}
        for os_, ids in tech["osie"].items():
            r = _probuj(lambda: zbieznosc.ocena_biegow(os_, [(i, cases[i]) for i in ids], tech["okno_s"], LIMITY[os_]))
            res["osie"][os_] = r["wynik"] if not r["odmowa"] else {"status": "ODMOWA", **r}
        res["bledne"] = przypadki_bledne(out, tech, cases)
        _csv(out, res)
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()
                           and (p.suffix in (".msh", ".json", ".csv", ".dat") or p.name in ("fvOptions", "cellZones", "V", "p", "time", "controlDict",
                                                                                            "boundary", "owner") or p.name.startswith("log."))}
    try:
        _plot(out, res)
    except Exception as ex:  # wykres nie jest kryterium
        res["wykres_blad"] = repr(ex)
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(_jsonable(res), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def _csv(out: Path, res: dict) -> None:
    with open(out / "zbieznosc.csv", "w", encoding="utf-8", newline="") as f:
        f.write("run_id;bieg;os;h_m;dt_s;n_komorek;pik_Pa;t_piku_s;impuls_Pa_s;typ_cisnienia;nosnik\n")
        for k, b in res["biegi"].items():
            m = b.get("metryki") or {}
            if "pik_Pa" not in m:
                f.write(f"{res['run_id']};{k};{'+'.join(b.get('os', []))};;;;;;;;ODMOWA {m.get('kod')}\n")
                continue
            f.write(";".join([res["run_id"], k, "+".join(b["os"]), repr(float(res["siatki"][b["siatka"]]["spec"]["h_m"])),
                              repr(float(b["karta_cfd"]["dt_s"])),
                str(b["import"]["checkMesh"]["n_komorek"]), repr(float(m["pik_Pa"])), repr(float(m["t_piku_s"])),
                repr(float(m["impuls_Pa_s"])), m["typ_cisnienia"], "surfaceFieldValue areaAverage(p) panel_x_max (solver, co krok)"]) + "\n")


def _plot(out: Path, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
    a = ax[0]
    for i, (k, b) in enumerate(res.get("biegi", {}).items()):
        fs = b.get("funkcje_solvera", {}).get("panel_srednia", {})
        if "Time" in fs and isinstance(b.get("metryki"), dict) and "p0_Pa" in b["metryki"]:
            a.plot(fs["Time"] * 1e3, np.asarray(fs["areaAverage(p)"]) - b["metryki"]["p0_Pa"], lw=1.0, label=k, color=f"C{i}")
        sr = b.get("funkcje_solvera", {}).get("srednie", {})
        if "Time" in sr and k == "h3_dt3":
            a.plot(sr["Time"] * 1e3, np.asarray(sr["volAverage(p)"]) - b["metryki"]["p0_Pa"], "k:", lw=1.0, label="h3_dt3: średnia komory")
    a.axvspan(0, 2, color="0.9", zorder=0)
    a.set(xlabel="t [ms]", ylabel="Δp panelu od p₀ [Pa]", title="Δp na panelu x_max (średnia płata, solver co krok); szare: źródło")
    a.legend(fontsize=8)
    for a, met, jedn in ((ax[1], "pik", "pik Δp [Pa]"), (ax[2], "impuls", "impuls ∫max(Δp,0)dt [Pa·s]")):
        for os_, styl in (("h", "o-"), ("dt", "s--")):
            o = (res.get("osie") or {}).get(os_)
            if not o or "status" in o:
                continue
            e = o[met]
            a.plot([1, 2, 3], e["f"], styl, label=f"oś {os_}: ε₂₃ = {100 * e['eps23']:.2f}% (limit {100 * e['limit']:.0f}%) → {e['werdykt']}")
        a.set(xticks=[1, 2, 3], xticklabels=["1 (gruby)", "2", "3 (drobny)"], xlabel="poziom", ylabel=jedn, title=jedn)
        a.legend(fontsize=8)
    fig.suptitle(f"K06.2 / T09 — {out.name} ({res.get('rodzaj')}; REF-BOX, strefa 0,2 m, impuls 2 ms, 100 J, kₚ 0,5)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "K06_2_zbieznosc.png", dpi=110)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args(argv)
    out = run(Path(a.runs), dev=a.dev)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
