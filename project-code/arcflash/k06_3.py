"""Przebieg K06.3 — T30 propagacja fali w długim kanale (TECH, V1): mały impuls ciśnienia, dwie sondy przed odbiciem.

Uruchomienie:  python -X utf8 -m arcflash.k06_3 [--runs runs] [--dev]
Kryteria: raporty/K06_3_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/K06_3_wzorzec.json, technical-oracles.json).
Gaz z karty właściciela REF-BOX + karta TECH T30 (kanał 4 × 0,02 × 0,02 m, impuls gaussowski bez źródła, sondy S_A i S_B,
biegi `plus` x₀ = 1 m i `minus` x₀ = 3 m) → Gmsh hex → OpenFOAM v2312 rhoPimpleFoam, 2 biegi równolegle →
arcflash/fala.py (piki Δp sond, Δt_AB, kierunek, u_x przy pikach) + adapter wyniki_cfd (wartości komórek sond w chwilach zapisu).
Przypadki błędne X1–X4 w `bledne/`. --dev: próba DEV potoku (tylko bieg `plus`), bez oceny i bez przypadków błędnych.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from . import cfd, fala, siatka, wyniki_cfd, zbieznosc
from .k00 import ROOT, code_hash, env_versions
from .k05_1 import _jsonable
from .k06_1 import _karta, _pp, _rel
from .manifest import sha256_file

OWNER_REL = "inputs/startowe/models/REF-BOX/case.json"
TECH_REL = "inputs/fixture_TECH/T30/case_KANAL.json"
SPEC_REL = "raporty/K06_3_specyfikacja.md"
SZABLON_RELS = [f"inputs/fixture_TECH/T41/szablon/{p}" for p in ("system/fvSchemes", "system/fvSolution", "constant/turbulenceProperties")]
SKRYPTY_RELS = [cfd.SKRYPT_NAZWANE_REL]
PLATY = ["sciany"]
STREFA = "obszar_impulsu"


def _probuj(fn) -> dict:
    try:
        return {"odmowa": False, "wynik": fn()}
    except Exception as e:  # noqa: BLE001 — zapis z kodem, ocenia test kryterium
        return {"odmowa": True, "kod": getattr(e, "kod", None) or f"WYJATEK_{type(e).__name__}", "komunikat": str(e)}


def karta_siatki(tech: dict, bieg: dict) -> dict:
    k = tech["kanal"]
    x0, pol = float(bieg["x0_m"]), float(tech["impuls"]["polszerokosc_obszaru_m"])
    return {"case_id": f"{tech['case_id']}:{bieg['id']}", "origin_m": [float(v) for v in k["origin_m"]],
            "dimensions_m": dict(zip("xyz", [float(v) for v in k["dims_m"]])), "siatki": [tech["siatka"]],
            "strefa": {"nazwa": STREFA, "ksztalt": "prostopadloscian", "origin_m": [x0 - pol, float(k["origin_m"][1]), float(k["origin_m"][2])],
                       "dims_m": [2 * pol, float(k["dims_m"][1]), float(k["dims_m"][2])]}}


def przygotuj_bieg(case: Path, owner: dict, tech: dict, bieg: dict, ru: float = cfd.RU_SOLVERA) -> dict:
    """Kontrole planu (sondy w kanale, okno przed odbiciem) → controlDict (Δt, okno, zapis pól, sondy, masa) → warunek
    początkowy impulsu (0/p, 0/T, 0/U, gaz). Deterministycznie: test P odtwarza pliki i porównuje bajtowo."""
    case = Path(case)
    fala.sondy_w_domenie(tech["kanal"], tech["sondy"])
    imp = tech["impuls"]
    okno = fala.okno_przed_odbiciem(tech["kanal"], owner["fluid"], float(bieg["x0_m"]), float(imp["sigma_m"]), tech["sondy"],
                                    tech["okno_s"], float(tech["margines_odbicia_sigma"]))
    dt_s = float(tech["dt_s"])
    karta = {"cfd": {"dt_s": dt_s, "zapis_co_krokow": int(round(float(tech["zapis_pol_co_s"]) / dt_s))}}
    cfd.zapisz_system(case, karta, tech["okno_s"])
    cd = case / "system" / "controlDict"
    cd.write_text(cd.read_text(encoding="utf-8") + fala.funkcje(tech["sondy"]), encoding="utf-8", newline="\n")
    ic = fala.impuls_poczatkowy(case, owner, float(bieg["x0_m"]), float(imp["A_Pa"]),
                                float(imp["sigma_m"]), PLATY, ru=ru)
    return {"okno_planu": okno, "karta_cfd": karta["cfd"], "impuls": ic}


def _siatka(out: Path, tech: dict, bieg: dict) -> dict:
    d = out / "cfd" / "siatki" / bieg["id"]
    d.mkdir(parents=True)
    kp = d / "karta_siatki.json"
    kp.write_text(json.dumps(karta_siatki(tech, bieg), indent=1, ensure_ascii=False), encoding="utf-8")
    k = siatka.wczytaj_karte(kp)
    g = siatka.zbuduj(k, tech["siatka"], d)
    return {"msh": g["msh"], "grupy": {n: {kk: v for kk, v in gr.items() if kk != "encje"} for n, gr in g["mapa"]["grupy"].items()},
            "karta": _rel(kp, out)}


def _sondy_vs_pola(case: Path, tech: dict) -> list[dict]:
    """W każdej chwili zapisu: wartość sondy (plik probes) i wartość komórki sondy w pliku pola (adapter wyniki_cfd)."""
    s = fala.czytaj_sondy(case)
    n = zbieznosc.siatka_przypadku(case)["n_komorek"]
    wy = []
    for j, sd in enumerate(tech["sondy"]):
        kom = fala.komorka_sondy(case, sd["xyz_m"])
        for c in cfd.czasy_zapisu(case):
            t = wyniki_cfd.czas_chwili(case, c)
            i = int(np.argmin(np.abs(s["t"] - t)))
            p = wyniki_cfd.czytaj_pole(case, c, "p", n)["wartosci"][kom["komorka"]]
            U = wyniki_cfd.czytaj_pole(case, c, "U", n)["wartosci"][kom["komorka"]]
            wy.append({"sonda": sd["sensor_id"], "chwila": c, "t_s": t, "t_sondy_s": float(s["t"][i]), "komorka": kom["komorka"],
                       "p_sonda_Pa": float(s["p"][i, j]), "p_pole_Pa": float(p), "ux_sonda_m_s": float(s["U"][i, j, 0]), "ux_pole_m_s": float(U[0])})
    return wy


def _bieg_wynik(out: Path, owner: dict, tech: dict, bieg: dict, case: Path, imp: dict, prz: dict, solv: dict) -> dict:
    w = {"id": bieg["id"], "x0_m": bieg["x0_m"], "case": _rel(case, out),
         "import": {"kod": imp["kod"], "czas_s": imp["czas_s"], "checkMesh": imp["checkMesh"]}, **prz,
         "solver": {k: solv[k] for k in ("polecenie", "kod", "czas_s", "zakonczony", "n_krokow")}}
    w["reszty"] = zbieznosc.reszty_logu(case / "log.rhoPimpleFoam")
    if solv["kod"] != 0 or not solv["zakonczony"]:
        w["status"] = "BLOCKED"
        w["przyczyna"] = f"rhoPimpleFoam: kod {solv['kod']}, zakończony {solv['zakonczony']}"
        return w
    w["masa"] = {"plik": f"{w['case']}/postProcessing/masa/0/volFieldValue.dat", **_pp(case, "masa", "volFieldValue.dat")}
    w["chwile_zapisu"] = cfd.czasy_zapisu(case)
    w["sondy_komorki"] = {sd["sensor_id"]: fala.komorka_sondy(case, sd["xyz_m"]) for sd in tech["sondy"]}
    r = _probuj(lambda: _sondy_vs_pola(case, tech))
    w["sondy_vs_pola"] = r["wynik"] if not r["odmowa"] else {"status": "ODMOWA", **r}
    eks = wyniki_cfd.eksport(case, ("p", "T", "U"), platy=())
    wyniki_cfd.zapisz_csv(eks, case.parent / "wyniki_cfd.csv", out.name)
    w["adapter_csv"] = _rel(case.parent / "wyniki_cfd.csv", out)
    w["adapter_odmowy"] = [x for x in eks["rekordy"] if x.get("status") != "OK"]
    r = _probuj(lambda: fala.przelot(case, tech, owner["fluid"]))
    w["przelot"] = r["wynik"] if not r["odmowa"] else {"status": "ODMOWA", **r}
    w["status"] = "OBLICZONE"
    return w


# ======================= przypadki błędne X1–X4 =======================
def _kopia_sond(src: Path, dst: Path) -> Path:
    for rel in (f"{fala.SONDY_DIR}/p", f"{fala.SONDY_DIR}/U"):
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / rel, dst / rel)
    return dst


def przypadki_bledne(out: Path, owner: dict, tech: dict, cases: dict[str, Path]) -> dict:
    b = out / "bledne"
    b.mkdir()
    res = {}
    plus = next(x for x in tech["biegi"] if x["id"] == "plus")

    # X1: sonda poza kanałem → E_SONDA_POZA_DOMENA, bez zapisu przypadku i bez startu solvera
    x1 = b / "X1" / "case"
    x1.mkdir(parents=True)
    t1 = dict(tech, sondy=[tech["sondy"][0], dict(tech["sondy"][1], xyz_m=[4.2, 0.005, 0.005])])
    n0 = len(cfd.WYWOLANIA_SOLVERA)
    r = _probuj(lambda: przygotuj_bieg(x1, owner, t1, plus))
    res["X1"] = {"edycja": "sonda S_B w x = 4,2 m (poza kanałem 0–4 m)", "odmowa": r["odmowa"], "kod": r.get("kod"), "komunikat": r.get("komunikat"),
                 "starty_solvera": len(cfd.WYWOLANIA_SOLVERA) - n0, "pliki_przypadku": sorted(p.relative_to(x1).as_posix() for p in x1.rglob("*") if p.is_file())}

    # X2: okno 0–10 ms → E_ODBICIE
    t2 = dict(tech, okno_s=[0.0, 0.01])
    r = _probuj(lambda: fala.okno_przed_odbiciem(t2["kanal"], owner["fluid"], float(plus["x0_m"]), float(tech["impuls"]["sigma_m"]),
                                                 t2["sondy"], t2["okno_s"], float(tech["margines_odbicia_sigma"])))
    res["X2"] = {"edycja": "okno 0–10 ms (bieg plus)", "odmowa": r["odmowa"], "kod": r.get("kod"), "komunikat": r.get("komunikat")}

    # X3: serie sond biegu plus ucięte do 4 ms → E_OKNO
    x3 = _kopia_sond(cases["plus"], b / "X3" / "case")
    for pole in ("p", "U"):
        f = x3 / fala.SONDY_DIR / pole
        lin = f.read_text(encoding="utf-8").splitlines(keepends=True)
        f.write_text("".join(ln for ln in lin if ln.startswith("#") or not ln.strip() or float(ln.split()[0]) <= 0.004 + 1e-12),
                     encoding="utf-8", newline="")
    r = _probuj(lambda: fala.przelot(x3, tech, owner["fluid"]))
    res["X3"] = {"edycja": "serie sond biegu plus ucięte do 4 ms", "case": _rel(x3, out), "odmowa": r["odmowa"], "kod": r.get("kod"),
                 "komunikat": r.get("komunikat")}

    # X4: p sondy S_B biegu plus = p₀ (brak fali) → E_BRAK_FALI
    x4 = _kopia_sond(cases["plus"], b / "X4" / "case")
    f = x4 / fala.SONDY_DIR / "p"
    p0 = float(owner["fluid"]["initial_p_abs_Pa"])
    lin = []
    for ln in f.read_text(encoding="utf-8").splitlines(keepends=True):
        if ln.startswith("#") or not ln.strip():
            lin.append(ln)
        else:
            a = ln.split()
            lin.append(f"{a[0]} {a[1]} {p0!r}\n")
    f.write_text("".join(lin), encoding="utf-8", newline="")
    r = _probuj(lambda: fala.przelot(x4, tech, owner["fluid"]))
    res["X4"] = {"edycja": "p sondy S_B biegu plus zastąpione przez p₀", "case": _rel(x4, out), "odmowa": r["odmowa"], "kod": r.get("kod"),
                 "komunikat": r.get("komunikat")}
    return res


# ======================= przebieg =======================
def run(runs: Path, run_id: str | None = None, dev: bool = False) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"K06.3{'-DEV' if dev else ''}-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    owner, tech = _karta(OWNER_REL), _karta(TECH_REL)
    if dev:
        tech = dict(tech, biegi=[b for b in tech["biegi"] if b["id"] == "plus"])   # okno pełne: E_ODBICIE wymaga dotarcia w oknie
    res = {"run_id": run_id, "stage": "K06", "increment": "K06.3 T30 propagacja fali w długim kanale (TECH, V1)",
           "rodzaj": "DEV" if dev else "TECH", "started": t0.isoformat(), "code_sha256": kod, "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {r: sha256_file(ROOT / r) for r in [OWNER_REL, TECH_REL] + SKRYPTY_RELS + SZABLON_RELS},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k06_3"] + sys.argv[1:]), "okno_s": tech["okno_s"]}
    sia = {b["id"]: _siatka(out, tech, b) for b in tech["biegi"]}
    res["siatki"] = {k: {"msh": _rel(v["msh"], out), "karta": v["karta"], "grupy": v["grupy"]} for k, v in sia.items()}
    cases = {b["id"]: out / "cfd" / b["id"] / "case" for b in tech["biegi"]}
    with cf.ThreadPoolExecutor(max_workers=len(tech["biegi"])) as ex:
        imp = dict(zip(cases, ex.map(lambda b: cfd.importuj_nazwane(sia[b["id"]]["msh"], cases[b["id"]], PLATY), tech["biegi"])))
    prz, blok = {}, {}
    for b in tech["biegi"]:
        i = imp[b["id"]]
        if i["kod"] != 0 or not i["checkMesh"]["mesh_ok"]:
            blok[b["id"]] = f"import OpenFOAM: kod {i['kod']}, mesh_ok {i['checkMesh']['mesh_ok']}"
            continue
        r = _probuj(lambda: przygotuj_bieg(cases[b["id"]], owner, tech, b))
        if r["odmowa"]:
            blok[b["id"]] = f"przygotowanie: {r}"
        else:
            prz[b["id"]] = r["wynik"]
    gotowe = [b for b in tech["biegi"] if b["id"] in prz]
    with cf.ThreadPoolExecutor(max_workers=max(1, len(gotowe))) as ex:
        solv = dict(zip([b["id"] for b in gotowe], ex.map(lambda b: cfd.uruchom(cases[b["id"]]), gotowe)))
    res["biegi"] = {}
    for b in tech["biegi"]:
        if b["id"] in blok:
            res["biegi"][b["id"]] = {"id": b["id"], "status": "BLOCKED", "przyczyna": blok[b["id"]]}
            continue
        r = _probuj(lambda: _bieg_wynik(out, owner, tech, b, cases[b["id"]], imp[b["id"]], prz[b["id"]], solv[b["id"]]))
        res["biegi"][b["id"]] = r["wynik"] if not r["odmowa"] else {"id": b["id"], "status": "ODMOWA", **r}
    if not dev and all(v.get("status") == "OBLICZONE" for v in res["biegi"].values()):
        res["bledne"] = przypadki_bledne(out, owner, tech, cases)
        _csv(out, res)
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()
                           and (p.suffix in (".msh", ".json", ".csv", ".dat") or p.name in ("p", "T", "U", "Cx", "V", "time", "controlDict",
                                                                                            "boundary", "owner") or p.name.startswith("log."))}
    try:
        _plot(out, res, owner)
    except Exception as ex:  # wykres nie jest kryterium
        res["wykres_blad"] = repr(ex)
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(_jsonable(res), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def _csv(out: Path, res: dict) -> None:
    with open(out / "przelot.csv", "w", encoding="utf-8", newline="") as f:
        f.write("run_id;bieg;sonda;x_m;t_piku_s;dp_piku_Pa;ux_przy_piku_m_s;dt_AB_s;kierunek;typ_cisnienia;nosnik\n")
        for k, b in res["biegi"].items():
            pr = b.get("przelot") or {}
            if "sondy" not in pr:
                f.write(f"{res['run_id']};{k};;;;;;;;;ODMOWA {pr.get('kod')}\n")
                continue
            for sid, s in pr["sondy"].items():
                f.write(";".join([res["run_id"], k, sid, repr(float(s["xyz_m"][0])), repr(float(s["t_piku_s"])), repr(float(s["dp_piku_Pa"])),
                                  repr(float(s["ux_przy_piku_m_s"])), repr(float(pr["dt_AB_s"])), pr["kierunek"], "przyrost od p₀",
                                  "probes (wartość komórki, solver co krok)"]) + "\n")


def _plot(out: Path, res: dict, owner: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    biegi = [b for b in res.get("biegi", {}).values() if b.get("status") == "OBLICZONE"]
    fig, ax = plt.subplots(1, max(1, len(biegi)), figsize=(8 * max(1, len(biegi)), 5.2), squeeze=False)
    p0 = float(owner["fluid"]["initial_p_abs_Pa"])
    for a, b in zip(ax[0], biegi):
        s = fala.czytaj_sondy(out / b["case"])
        pr = b.get("przelot") or {}
        for j, (sid, styl) in enumerate((("S_A", "C0"), ("S_B", "C3"))):
            a.plot(s["t"] * 1e3, s["p"][:, j] - p0, color=styl, lw=1.2, label=f"{sid} x = {s['polozenia'][j, 0]:.3f} m")
            if sid in pr.get("sondy", {}):
                ps = pr["sondy"][sid]
                a.plot(ps["t_piku_s"] * 1e3, ps["dp_piku_Pa"], "v", color=styl, ms=8)
                a.annotate(f"{ps['t_piku_s'] * 1e3:.4f} ms", (ps["t_piku_s"] * 1e3, ps["dp_piku_Pa"]), textcoords="offset points",
                           xytext=(5, 6), fontsize=8, color=styl)
        okno = b.get("okno_planu", {}).get("sondy", {})
        if okno:
            t_odb = min(v["t_odbicia_s"] - v["margines_s"] for v in okno.values())
            a.axvspan(t_odb * 1e3, max(t_odb * 1e3, s["t"][-1] * 1e3) + 0.3, color="0.9", zorder=0, label="fala odbita (bez marginesu 4σ/c₀)")
        if "dt_AB_s" in pr:
            a.set_title(f"bieg {b['id']} (x₀ = {b['x0_m']} m): Δt_AB = {pr['dt_AB_s'] * 1e3:+.4f} ms, kierunek {pr['kierunek']}", fontsize=10)
        a.set(xlabel="t [ms]", ylabel="Δp = p − p₀ w komórce sondy [Pa]")
        a.axhline(0, color="k", lw=0.5)
        a.legend(fontsize=8, loc="upper right")
    fig.suptitle(f"K06.3 / T30 — {out.name} ({res.get('rodzaj')}; kanał 4 × 0,02 × 0,02 m, impuls gaussowski A = 200 Pa, σ = 0,05 m, "
                 f"bez źródła; sondy: probes, wartość komórki co krok)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "K06_3_fala.png", dpi=110)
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
