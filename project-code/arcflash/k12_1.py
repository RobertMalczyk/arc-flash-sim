"""Przebieg K12.1 — mapowanie przestrzenne obciążenia panelu (TECH V3): T45 V3 (Δp 10 kPa, 0,2 m², 2 000 N, 200 N·m) i T13 część
przestrzenna (pola stałe i liniowe, dwie siatki FEA, zwrot); M12 F08 (`mapowanie.py`) → M13 `*CLOAD` (`karty_ccx.py`); X1–X7.

Uruchomienie:  python -X utf8 -m arcflash.k12_1 [--runs runs]
Kryteria: raporty/K12_1_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/K12_1_wzorzec.json). Pole CFD jest syntetyczne
(wartość pola analitycznego w środku ciężkości ściany płata), CCX nie jest uruchamiany (K12.2).
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from . import encje
from . import karty_ccx as M13
from . import mapowanie as M12
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

FIX = ROOT / "inputs/fixture_TECH/K12_1"
T37 = FIX / "T37"
CASE = T37 / "CFD/case"
INP = {"R": T37 / "FEA/FEA_R.inp", "B": T37 / "FEA/FEA_B.inp"}
KARTA = FIX / "karta_K12_1.json"
SPEC_REL = "raporty/K12_1_specyfikacja.md"
MID_CFD_INNY = "T37-REF-BOX:T37_CFD:17dcf652a50ec9e5"     # K05.3 D3: płat CFD zmieniony po wydaniu mapy (inna siatka)
ZBIOR = "panel_x_max"


def _rel(p: Path, out: Path) -> str:
    p = Path(p).resolve()
    o = out.resolve()
    return "<przebieg>/" + p.relative_to(o).as_posix() if o in p.parents else p.relative_to(ROOT).as_posix()


def sciezka(s: str, out: Path) -> Path:
    return out / s[len("<przebieg>/"):] if s.startswith("<przebieg>/") else ROOT / s


def pary(karta_par: dict, mapa: dict) -> dict:
    """Para B = przekazanie K05.3 (CFD ↔ FEA_B). Para R: ta sama encja, cel FEA_R (eksport przyjęty w K05.3 H5, numeracja Gmsh)."""
    pr = copy.deepcopy(karta_par)
    pr["FEA"]["mesh_id"] = pr["FEA"]["encja"]["mesh_id"] = mapa["poprzednie"]["FEA"]["mesh_id"]
    pr["uwaga"] = "K12.1: para CFD ↔ FEA_R (poprzedni eksport z mapy encji), do T13 na drugiej siatce FEA"
    return {"B": karta_par, "R": pr}


def pole_syntetyczne(karta: dict, nazwa: str, mid_cfd: str) -> dict:
    d = karta["pola"][nazwa]
    pc = M12.plat_cfd(CASE, ZBIOR)
    y, z = pc["c"][:, 1], pc["c"][:, 2]
    w = d["p0_Pa"] + d["dp_dy_Pa_m"] * (y - d["y0_m"]) + d["dp_dz_Pa_m"] * (z - d["z0_m"])
    return {"mesh_id": mid_cfd, "plat": ZBIOR, "t_s": karta["t_s"], "region": "gaz", "typ": "absolutne", "jednostka": "Pa",
            "zrodlo": f"syntetyczne pole {nazwa} ({d['opis']}) w środkach ciężkości ścian (karta K12.1)",
            "wartosci": [float(v) for v in w]}


def _zapisz(path: Path, d: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def wywolaj(wyw: dict, out: Path) -> dict:
    """Wywołanie zapisane w `wywolanie.json` (używają go też testy X): warstwa M12 (mapuj + tabela) albo M13 (karta *CLOAD)."""
    d = out / wyw["katalog"]
    J = lambda k: json.loads(sciezka(wyw[k], out).read_text(encoding="utf-8"))
    try:
        if wyw["warstwa"] == "M12":
            wiersze, rap = M12.mapuj(sciezka(wyw["case_cfd"], out), sciezka(wyw["inp"], out), J("para"), J("pole"), J("sciana"), J("druga"),
                                     wyw["O_m"])
            M12.zapisz_sily(d / "sily.csv", wiersze, J("para")["rama"]["id"])
            _zapisz(d / "raport.json", rap)
            if not wyw.get("cload", True):
                return {"status": "PRZYJETY", "warstwa": "M12"}
            c = M13.karta_cload(d / "sily.csv", sciezka(wyw["inp"], out), ZBIOR, d / "cload.inp")
        else:
            c = M13.karta_cload(sciezka(wyw["sily"], out), sciezka(wyw["inp"], out), ZBIOR, d / "cload.inp")
        return {"status": "PRZYJETY", "cload": c}
    except (M12.MapowanieError, M13.KartyError) as e:
        return {"status": "ODMOWA", "warstwa": "M12" if isinstance(e, M12.MapowanieError) else "M13", "kody": e.kody, "bledy": e.bledy}


def _przypadek(out: Path, nazwa: str, pole: dict, sciana: dict, druga: dict, para: dict, inp: Path, O, **kw) -> dict:
    d = out / nazwa
    for k, v in (("pole", pole), ("sciana", sciana), ("druga", druga), ("para", para)):
        _zapisz(d / f"{k}.json", v)
    wyw = {"warstwa": "M12", "katalog": _rel(d, out)[len("<przebieg>/"):], "case_cfd": _rel(CASE, out), "inp": _rel(inp, out),
           "pole": _rel(d / "pole.json", out), "sciana": _rel(d / "sciana.json", out), "druga": _rel(d / "druga.json", out),
           "para": _rel(d / "para.json", out), "O_m": list(O), **kw}
    _zapisz(d / "wywolanie.json", wyw)
    return {"wywolanie": f"{wyw['katalog']}/wywolanie.json", **wywolaj(wyw, out)}


def _inp_zmieniony(src: Path, dst: Path, fn) -> str:
    """Kopia INP z usterką (fn na liniach treści) i nagłówkiem mesh_id spójnym z nową treścią (eksport błędny, ale spójny)."""
    raw = src.read_bytes()
    nl = raw.find(b"\n")
    nag = raw[:nl].decode("utf-8")[len(encje.NAGLOWEK_INP):].strip()
    lin = raw[nl + 1:].decode("utf-8").split("\n")
    tresc = "\n".join(fn(lin)).encode("utf-8")
    mid = encje.mesh_id_inp_tresci(tresc, *M12.czesci_mesh_id(nag))
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes((encje.NAGLOWEK_INP + mid + "\n").encode("utf-8") + tresc)
    return mid


def _odwroc_element(lin: list[str]) -> list[str]:
    i = lin.index(next(l for l in lin if l.startswith("*ELEMENT"))) + 1
    c = [x.strip() for x in lin[i].split(",")]
    lin[i] = ", ".join([c[0]] + c[1:][::-1])
    return lin


def _y_098(lin: list[str]) -> list[str]:
    out, w = [], False
    for l in lin:
        if l.startswith("*"):
            w = l.upper().startswith("*NODE")
        elif w and l.strip():
            c = [x.strip() for x in l.split(",")]
            l = f"{c[0]}, {c[1]}, {float(c[2]) * 0.98!r}, {c[3]}"
        out.append(l)
    return out


def _sily_edit(src: Path, dst: Path, fn) -> None:
    lin = src.read_text(encoding="utf-8").splitlines()
    out = [l if (l.startswith("#") or l.startswith("mesh_id,")) else fn(l) for l in lin]
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")


def przypadki(out: Path) -> dict:
    karta = json.loads(KARTA.read_text(encoding="utf-8"))
    para_B = json.loads((T37 / "przekazanie/para.json").read_text(encoding="utf-8"))
    mapa = json.loads((T37 / "mapa_encji.json").read_text(encoding="utf-8"))
    P = pary(para_B, mapa)
    mid_cfd = para_B["CFD"]["mesh_id"]
    O = karta["punkt_momentu_m"]
    druga = {"region": "otoczenie", **karta["otoczenie"]}
    sc = karta["sciany"]
    pola = {n: pole_syntetyczne(karta, n, mid_cfd) for n in ("S", "L", "Z")}
    res = {}
    for n, pole, s, siatka in (("S_R", "S", "zwykla", "R"), ("S_B", "S", "zwykla", "B"), ("L_R", "L", "zwykla", "R"),
                               ("L_B", "L", "zwykla", "B"), ("Z_B", "Z", "zwykla", "B"), ("Zs_B", "S", "odwrocona_spojnie", "B")):
        res[n] = {"siatka_FEA": siatka, "pole": pole, "sciana": s,
                  **_przypadek(out, n, pola[pole], sc[s], druga, P[siatka], INP[siatka], O)}
    X = {}
    xb = out / "bledne"
    X["X1"] = _przypadek(out, "bledne/X1", pola["S"], sc["X1_odwrocona_normalna"], druga, P["B"], INP["B"], O)
    pX2 = copy.deepcopy(P["B"])
    mid2 = _inp_zmieniony(INP["B"], xb / "X2" / "FEA_B_X2.inp", _odwroc_element)
    pX2["FEA"]["mesh_id"] = pX2["FEA"]["encja"]["mesh_id"] = mid2
    X["X2"] = _przypadek(out, "bledne/X2", pola["S"], sc["zwykla"], druga, pX2, xb / "X2" / "FEA_B_X2.inp", O)
    X["X3a"] = _przypadek(out, "bledne/X3a", pola["S"], sc["zwykla"], druga, P["B"], INP["R"], O)
    for k, src, fn in (("X3b", "S_R", None),
                       ("X3c", "S_R", lambda l, m=P["B"]["FEA"]["mesh_id"]: ",".join([m] + l.split(",")[1:])),
                       ("X4", "S_B", lambda l: ",".join(l.split(",")[:4] + [repr(10000.0) if l.split(",")[2] == "1" else "0.0", "Pa"]))):
        d = xb / k
        d.mkdir(parents=True, exist_ok=True)
        if not (out / src / "sily.csv").exists():         # przypadek źródłowy odrzucony: X bez wejścia, przebieg trwa dalej
            X[k] = {"status": "BRAK_WEJSCIA", "opis": f"{src}/sily.csv nie powstał ({res[src]['status']})"}
            continue
        if fn is None:
            shutil.copyfile(out / src / "sily.csv", d / "sily_wejscie.csv")
        else:
            _sily_edit(out / src / "sily.csv", d / "sily_wejscie.csv", fn)
        wyw = {"warstwa": "M13", "katalog": f"bledne/{k}", "sily": _rel(d / "sily_wejscie.csv", out), "inp": _rel(INP["B"], out)}
        _zapisz(d / "wywolanie.json", wyw)
        X[k] = {"wywolanie": f"bledne/{k}/wywolanie.json", **wywolaj(wyw, out)}
    pS5 = dict(pola["S"], mesh_id=MID_CFD_INNY)
    X["X5"] = _przypadek(out, "bledne/X5", pS5, sc["zwykla"], druga, P["B"], INP["B"], O)
    pX6 = copy.deepcopy(P["B"])
    mid6 = _inp_zmieniony(INP["B"], xb / "X6" / "FEA_B_X6.inp", _y_098)
    pX6["FEA"]["mesh_id"] = pX6["FEA"]["encja"]["mesh_id"] = mid6
    X["X6"] = _przypadek(out, "bledne/X6", pola["S"], sc["zwykla"], druga, pX6, xb / "X6" / "FEA_B_X6.inp", O)
    p7 = dict(pola["S"], typ="przyrost", odniesienie="GAZ_p0", wartosci=[v - 100000.0 for v in pola["S"]["wartosci"]])
    X["X7"] = _przypadek(out, "bledne/X7", p7, sc["zwykla"], druga, P["B"], INP["B"], O)
    for k, v in X.items():
        d = out / "bledne" / k
        v["pliki_wyjscia"] = sorted(p.name for p in d.iterdir() if p.name in ("sily.csv", "cload.inp", "raport.json"))
    res["bledne"] = X
    res["ccx_uruchomiony"] = False
    return res


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K12.1-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    wej = [KARTA, T37 / "pochodzenie.json"] + sorted(p for p in T37.rglob("*") if p.is_file() and p.name != "pochodzenie.json")
    res = {"run_id": run_id, "stage": "K12", "increment": "K12.1 mapowanie przestrzenne obciążenia (T45 V3, T13 część przestrzenna)",
           "rodzaj": "TECH", "wariant": "V3", "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in wej},
           "pochodzenie": json.loads((T37 / "pochodzenie.json").read_text(encoding="utf-8")),
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k12_1"] + sys.argv[1:])}
    res.update(przypadki(out))
    res["zakres"] = ("TECH V3, jedna chwila: pole syntetyczne na ścianach płata CFD T37 → siły węzłowe FEA_R i FEA_B → *CLOAD. "
                     "Bez czasu/*AMPLITUDE, bez CCX i reakcji (K12.2), bez pola K06.1 i T54 (K12.3).")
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
    from matplotlib.collections import PolyCollection
    pc = M12.plat_cfd(CASE, ZBIOR)
    d = encje.czytaj_inp(INP["B"])
    pf = M12.plat_fea(d, ZBIOR)
    O = json.loads(KARTA.read_text(encoding="utf-8"))["punkt_momentu_m"]
    fig, ax = plt.subplots(2, 2, figsize=(15, 10.5))
    for x, case in ((ax[0, 0], "S_B"), (ax[0, 1], "L_B")):
        tri = [pc["P"][f][:, 1:] for f in pc["faces"]]
        x.add_collection(PolyCollection(tri, facecolors="none", edgecolors="0.7", lw=0.6))
        x.add_collection(PolyCollection([q[:, 1:] for q in pf["X"]], facecolors="none", edgecolors="C0", lw=0.8))
        c = M13.czytaj_cload(out / case / "cload.inp") if (out / case / "cload.inp").exists() else {"wiersze": []}
        Fx = {n: F for n, k, F in c["wiersze"] if k == 1}
        XY = np.array([d["wezly"][n][1:] for n in Fx])
        V = np.array(list(Fx.values()))
        if len(V):
            sc = x.scatter(XY[:, 0], XY[:, 1], c=V, s=60, cmap="viridis", zorder=3, edgecolors="k", lw=0.4)
            fig.colorbar(sc, ax=x, label="Fₓ węzła [N] (z cload.inp)")
            for (yy, zz), v in zip(XY, V):
                x.annotate(f"{v:.2f}", (yy, zz), fontsize=5.5, xytext=(2, 2), textcoords="offset points")
        x.plot([O[1]], [O[2]], "r*", ms=12, zorder=4)
        x.annotate("O", (O[1], O[2]), color="r", xytext=(4, -10), textcoords="offset points")
        r = res[case]
        rp = json.loads((out / case / "raport.json").read_text(encoding="utf-8")) if (out / case / "raport.json").exists() else {}
        F, M = rp.get("wezly", {}).get("F_N", [np.nan] * 3), rp.get("wezly", {}).get("M_Nm", [np.nan] * 3)
        x.set(xlim=(-0.02, 0.52), ylim=(-0.02, 0.42), aspect="equal", xlabel="y [m]", ylabel="z [m]")
        x.set_title(f"{case} ({r['status']}): płat x = 0,5 m; CFD {len(pc['faces'])} trójkątów (szare),\n"
                    f"FEA_B {len(pf['X'])} × S4 (niebieskie); Fₓ węzłów z cload.inp\n"
                    f"F = ({F[0]:.3f}; {F[1]:.1g}; {F[2]:.1g}) N;  M_O = ({M[0]:.1g}; {M[1]:.3f}; {M[2]:.3f}) N·m", fontsize=9)
    x = ax[1, 0]
    wz = {"S": ([2000.0, 0, 0], [0, 200.0, -200.0]), "L": ([2000.0, 0, 0], [0, 253.3333333, -233.3333333]),
          "Z": ([-2000.0, 0, 0], [0, -200.0, 200.0])}     # tylko wykres; kryteria liczy test z fixture
    nazwy = ["S_R", "S_B", "L_R", "L_B", "Z_B", "Zs_B"]
    eF, eM = [], []
    for n in nazwy:
        rp = json.loads((out / n / "raport.json").read_text(encoding="utf-8")) if (out / n / "raport.json").exists() else None
        Fw, Mw = wz[res[n]["pole"]]
        eF.append(np.linalg.norm(np.subtract(rp["wezly"]["F_N"], Fw)) / np.linalg.norm(Fw) if rp else np.nan)
        eM.append(np.linalg.norm(np.subtract(rp["wezly"]["M_Nm"], Mw)) / np.linalg.norm(Mw) if rp else np.nan)
    i = np.arange(len(nazwy))
    x.bar(i - 0.2, np.maximum(eF, 1e-17), 0.4, label="‖F − F_wz‖/‖F_wz‖ (próg 1%)", color="C0")
    x.bar(i + 0.2, np.maximum(eM, 1e-17), 0.4, label="‖M − M_wz‖/‖M_wz‖ (próg 2%)", color="C1")
    x.axhline(0.01, color="C0", ls="--")
    x.axhline(0.02, color="C1", ls="--")
    x.set(yscale="log", xticks=i, xticklabels=nazwy, ylabel="błąd względny wobec wzoru")
    x.set_title("T45 V3 / T13: siła i moment węzłów wobec wzoru (przerywane: progi)\n"
                "L: pole stałe na ścianach CFD daje ~0,3% różnicy M wobec całki analitycznej", fontsize=9)
    x.legend(fontsize=8)
    x.grid(alpha=0.3, axis="y")
    x = ax[1, 1]
    x.axis("off")
    L = [f"run_id {res['run_id']}", "", "Przypadki błędne (odmowa przed CCX; CCX nie uruchamiany):"]
    for k, v in res["bledne"].items():
        L.append(f"  {k:4s} {v['status']:8s} {v.get('warstwa', ''):4s} {','.join(v.get('kody', []))}  pliki: {v['pliki_wyjscia'] or '—'}")
    L += ["", "X1 normalna −x przy plus = gaz; X2 odwrócony element FEA; X3a INP FEA_R zamiast FEA_B;",
          "X3b tabela FEA_R → cel FEA_B; X3c mesh_id podmieniony, węzły R; X4 jednostka Pa;",
          "X5 pole z innej siatki CFD; X6 FEA y × 0,98 (dziura); X7 pole typu przyrost", "",
          "TECH V3, jedna chwila (t = 0,1 s); pole syntetyczne; czas i CCX w K12.2"]
    x.text(-0.05, 0.98, "\n".join(L), va="top", fontsize=8, family="monospace")
    fig.tight_layout()
    fig.savefig(out / "K12_1_przebieg.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()
