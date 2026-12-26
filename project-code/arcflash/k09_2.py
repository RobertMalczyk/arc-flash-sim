"""Przebieg K09.2 — dwie komory REF-PAIR w CFD z portem jako parą ścian (TECH V2): T43 V2, T31 CFD, T08 CFD.

Uruchomienie:  python -X utf8 -m arcflash.k09_2 [--runs runs] [--dev]
Kryteria: raporty/K09_2_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/K09_2_wzorzec.json, technical-oracles.json).
Biegi A, R, B, D (pętla zewnętrzna M12 ↔ M10, arcflash/sprzezenie.py) i metody błędne N1–N3 równolegle (osobne powłoki WSL);
przypadki błędne X1–X8 w `X/`. --dev: tylko A i D, bez X i N.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from . import bilans_pary as BP
from . import cfd, oss, port_cfd
from . import przypadek_pary as PP
from . import sprzezenie as S
from .k00 import ROOT, code_hash, env_versions
from .k05_1 import _jsonable
from .manifest import sha256_file
from .wyniki_cfd import czytaj_pole

K092_REL = "inputs/fixture_TECH/K09_2"
PRZYPADKI = {i: f"{K092_REL}/case_{i}.json" for i in ("A", "R", "B", "D")}
N_WARIANTY = {"N1": "N1_objetosciowy", "N2": "N2_lokalny", "N3": "N3_jedna_iteracja"}
N_ODCINKOW_N = 40
SPEC_REL = "raporty/K09_2_specyfikacja.md"
SZABLON_RELS = [f"inputs/fixture_TECH/T41/szablon/{p}" for p in ("system/fvSchemes", "system/fvSolution", "constant/turbulenceProperties")]
STALOSC_TOL = {"p_Pa": 1.0, "T_K": 0.003}          # spec: konwencja K09.1


def _probuj(fn) -> dict:
    try:
        return {"odmowa": False, "wynik": fn()}
    except Exception as e:  # noqa: BLE001 — zapis z kodem, ocenia test kryterium
        return {"odmowa": True, "kod": getattr(e, "kod", None) or f"WYJATEK_{type(e).__name__}", "komunikat": str(e)}


def wejscia() -> list[str]:
    rels = list(PRZYPADKI.values()) + [f"{K092_REL}/case_odwr.json"]
    gaz = sorted({json.loads((ROOT / r).read_text(encoding="utf-8"))["karta_gazu"] for r in PRZYPADKI.values()})
    return rels + gaz + SZABLON_RELS


# ======================= ocena jednego biegu (z plików na dysku) =======================
def poczatek(case: Path, k: dict) -> dict:
    """Stan początkowy stref z pól 0/ (p, T), objętości 0/V i cellZones zapisanego przypadku."""
    V = oss.read_foam_scalar_field(Path(case) / "0" / "V")
    strefy = cfd.czytaj_strefy(case)
    p = czytaj_pole(case, "0", "p", V.size)["wartosci"]
    T = czytaj_pole(case, "0", "T", V.size)["wartosci"]
    return BP.stan_poczatkowy(V, {r.id: strefy[r.id] for r in k["regiony"]}, p, T, k["gamma"], k["R"])


def ocena(case_dir: Path, karta_rel: str) -> dict:
    """T43 (M1, M2 lub M4), T08, stan końcowy z plików przypadku (case/, ksiega_port_12.csv)."""
    k = PP.karta(ROOT / karta_rel)
    case = Path(case_dir) / "case"
    ks = S.czytaj_ksiege(Path(case_dir) / "ksiega_port_12.csv")
    kom = [r.id for r in k["regiony"]]
    pocz = poczatek(case, k)
    r = _probuj(lambda: BP.przygotuj(case, ks, float(k["tech"]["cfd"]["dt_s"]), kom, k["tech"]["port"]["platy"]))
    if r["odmowa"]:
        return {"status": "BLOCKED", "kod": r["kod"], "powod": r["komunikat"]}
    pr = r["wynik"]
    cp = k["gamma"] * k["R"] / (k["gamma"] - 1.0)
    a, b = k["port"].a, k["port"].b
    out = {"poczatek": pocz, "koncowe_p_Pa": BP.koncowe(pr, pocz), "n_krokow": int(pr["t"].size),
           "t08": BP.t08(pr, ks, pocz, k["gamma"], cp, stalosc_tol=STALOSC_TOL)}
    out["t43"] = BP.zamkniety(pr, ks, a, b) if k["port"].zamkniety else BP.t43(pr, ks, a, b)
    m = np.asarray(ks["mdot_kg_s"], float)
    dpt = np.asarray(ks["pt_1_Pa"], float) - np.asarray(ks["pt_2_Pa"], float)
    poza = np.abs(dpt) > 10.0
    out["znak"] = {"n_poza_pasem": int(poza.sum()), "n_dodatnich": int(np.sum(m[poza] > 0)), "n_ujemnych": int(np.sum(m[poza] < 0)),
                   "zmiany_znaku_mdot": int(np.sum(np.diff(np.sign(m)) != 0)), "rezimy": sorted(set(ks["rezim"])),
                   "n_krytycznych": int(sum(1 for x in ks["rezim"] if x == "krytyczny"))}
    return out


def ped(case_dir: Path, karta_rel: str) -> list[dict]:
    """M3: prędkość warunku na obu płatach w zatrzymanych chwilach i ṁ odcinka kończącego się w tej chwili."""
    k = PP.karta(ROOT / karta_rel)
    if k["port"].zamkniety:            # płaty ścienne (noSlip): brak strugi, M3 nie dotyczy
        return []
    case = Path(case_dir) / "case"
    ks = S.czytaj_ksiege(Path(case_dir) / "ksiega_port_12.csv")
    out = []
    for ch in sorted((d.name for d in case.iterdir() if d.is_dir() and _liczba(d.name) and float(d.name) > 0), key=float):
        j = int(np.argmin(np.abs(np.asarray(ks["t_do_s"]) - float(ch))))
        w = {"chwila": ch, "mdot_kg_s": float(ks["mdot_kg_s"][j])}
        for pl in k["tech"]["port"]["platy"].values():
            w[pl] = port_cfd.predkosc_platu(case, ch, pl)
        out.append(w)
    return out


def _liczba(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


# ======================= przypadki błędne X =======================
def _kopia_oceny(src: Path, dst: Path) -> Path:
    """Kopia plików potrzebnych do oceny (księga, 0/, polyMesh, archiwum serii)."""
    (dst / "case" / "constant").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "ksiega_port_12.csv", dst / "ksiega_port_12.csv")
    shutil.copytree(src / "case" / "0", dst / "case" / "0")
    shutil.copytree(src / "case" / "constant" / "polyMesh", dst / "case" / "constant" / "polyMesh")
    shutil.copyfile(src / "case" / "postProcessing.tar.gz", dst / "case" / "postProcessing.tar.gz")
    return dst


def przypadki_bledne(out: Path, run_id: str, cfd_dirs: dict[str, Path]) -> dict:
    X = out / "X"
    X.mkdir(exist_ok=True)
    res = {}
    n0 = len(S.WYWOLANIA_SOLVERA)

    def x1(case):                      # objętości komórek × (1 + 10⁻⁶) w liście internalField
        f = case / "0" / "V"
        s = f.read_text(encoding="utf-8")
        j = s.index("(", s.index("internalField"))
        k = s.index(")", j)
        nowe = "\n".join(repr(float(v) * (1 + 1e-6)) for v in s[j + 1:k].split())
        f.write_text(s[:j + 1] + "\n" + nowe + "\n" + s[k:], encoding="utf-8", newline="\n")

    def x2(case):
        from .encje import czytaj_boundary
        pm = case / "constant" / "polyMesh"
        b = czytaj_boundary(pm / "boundary")["port_2"]
        s = (pm / "faces").read_text(encoding="utf-8")
        lines = s.split("\n")
        j0 = next(i for i, ln in enumerate(lines) if ln.strip() == "(") + 1
        for i in range(j0 + b["startFace"], j0 + b["startFace"] + b["nFaces"]):
            ln = lines[i]
            n, rest = ln.split("(", 1)
            lines[i] = f"{n}({' '.join(reversed(rest.rstrip(')').split()))})"
        (pm / "faces").write_text("\n".join(lines), encoding="utf-8", newline="\n")

    for nazwa, kw in (("X1", {"przed_kontrola": x1}), ("X2", {"przed_kontrola": x2}), ("X3", {"jednostka": "m3/s"})):
        przed = len(S.WYWOLANIA_SOLVERA)
        r = S.bieg(ROOT / PRZYPADKI["A"], X / nazwa, run_id, f"X-{nazwa}", n_odcinkow=1, **kw)
        res[nazwa] = {"status": r["status"], "kod": r.get("kod"), "komunikat": r.get("komunikat"),
                      "starty_solvera": len(S.WYWOLANIA_SOLVERA) - przed}
    # X4: eksport strumienia bez wpisu port_2 w φ (kopia zatrzymanej chwili A)
    A = cfd_dirs["A"]
    ch = sorted((d.name for d in (A / "case").iterdir() if d.is_dir() and _liczba(d.name) and float(d.name) > 0), key=float)[len(_chwile(A)) // 2]
    d4 = X / "X4" / "case"
    shutil.copytree(A / "case" / ch, d4 / ch)
    shutil.copytree(A / "case" / "constant" / "polyMesh", d4 / "constant" / "polyMesh")
    f = d4 / ch / "phi"
    s = f.read_text(encoding="utf-8")
    i0 = s.index("port_2", s.index("boundaryField"))
    i1 = s.index("}", i0) + 1
    f.write_text(s[:i0] + s[i1:], encoding="utf-8", newline="\n")
    n_sc = {p: port_cfd.plat(A / "case", p)["n_scian"] for p in ("port_1", "port_2")}
    res["X4"] = {"chwila": ch, "eksport": port_cfd.eksport_strumieni(d4, ch, ["port_1", "port_2"], n_sc),
                 "eksport_pelny": port_cfd.eksport_strumieni(A / "case", ch, ["port_1", "port_2"], n_sc)}
    # X5: φ port_2 × 1,01 przez cały bieg (poprawka po przebiegu roboczym: od połowy biegu strumień ≈ 0, zmiana nie jest błędem masy)
    # X8: usunięty jeden odcinek serii
    t_pol = float(S.czytaj_ksiege(A / "ksiega_port_12.csv")["t_do_s"][-1]) / 2
    d5 = _kopia_oceny(A, X / "X5")
    BP.zmien_archiwum(d5 / "case", lambda o, od, t: BP.skaluj_kolumne(t, 0.0, 1, 1.01) if o == "port_2" else t)
    res["X5"] = ocena(d5, PRZYPADKI["A"])["t43"]
    d8 = _kopia_oceny(A, X / "X8")
    od8 = sorted({od for od in BP.serie(A / "case")["port_1"]["odcinki"]}, key=float)[7]
    BP.zmien_archiwum(d8 / "case", lambda o, od, t: None if (o == "port_1" and od == od8) else t)
    r8 = ocena(d8, PRZYPADKI["A"])
    res["X8"] = {"usuniety_odcinek": od8, "status": r8.get("status"), "kod": r8.get("kod"), "powod": r8.get("powod")}
    # X6: ∫ρ dV komory_1 A × 1,01 od połowy biegu → T08 E_BILANS_MASY (bilans T08 liczy z φ i całek komór)
    d6 = _kopia_oceny(A, X / "X6")
    BP.zmien_archiwum(d6 / "case", lambda o, od, t: BP.skaluj_kolumne(t, t_pol, 1, 1.01) if o == "komora_1" else t)
    res["X6"] = ocena(d6, PRZYPADKI["A"])["t08"]
    # X10: księga A z ṁ × 2 → T43 M2 E_KSIEGA_STRUMIEN (księga ≠ strumień płatów)
    d10 = _kopia_oceny(A, X / "X10")
    ks = (d10 / "ksiega_port_12.csv").read_text(encoding="utf-8").splitlines()
    kol = ks[1].split(",")
    im = kol.index("mdot_kg_s")
    nowe = ks[:2] + [",".join(repr(float(v) * 2) if j == im else v for j, v in enumerate(ln.split(","))) for ln in ks[2:]]
    (d10 / "ksiega_port_12.csv").write_text("\n".join(nowe) + "\n", encoding="utf-8", newline="\n")
    res["X10"] = ocena(d10, PRZYPADKI["A"])["t43"]
    # X7: D z φ port_1 = 1e-9 w jednym kroku
    D = cfd_dirs["D"]
    d7 = _kopia_oceny(D, X / "X7")
    od7 = sorted(BP.serie(D / "case")["port_1"]["odcinki"], key=float)[3]

    def f7(o, od, t):
        if o != "port_1" or od != od7:
            return t
        lines = t.splitlines()
        j = next(i for i, ln in enumerate(lines) if ln.strip() and not ln.startswith("#"))
        w = lines[j].split()
        w[1] = repr(1e-9)
        lines[j] = "\t".join(w)
        return "\n".join(lines) + "\n"
    BP.zmien_archiwum(d7 / "case", f7)
    res["X7"] = ocena(d7, PRZYPADKI["D"])["t43"]
    res["starty_solvera_X1_X3"] = len(S.WYWOLANIA_SOLVERA) - n0
    return res


def _chwile(cdir: Path) -> list[str]:
    return sorted((d.name for d in (cdir / "case").iterdir() if d.is_dir() and _liczba(d.name) and float(d.name) > 0), key=float)


# ======================= przebieg =======================
def run(runs: Path, run_id: str | None = None, dev: bool = False) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"K09.2{'-DEV' if dev else ''}-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    przyp = {k: v for k, v in PRZYPADKI.items() if not dev or k in ("A", "D")}
    res = {"run_id": run_id, "stage": "K09", "increment": "K09.2 dwie komory w CFD, port jako para ścian (TECH V2): T43 V2, T31 CFD, T08 CFD",
           "rodzaj": "DEV" if dev else "TECH", "started": t0.isoformat(), "code_sha256": kod, "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {r: sha256_file(ROOT / r) for r in wejscia()},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k09_2"] + sys.argv[1:]),
           "stalosc_tol": STALOSC_TOL, "R_u_solvera": cfd.RU_SOLVERA}
    zadania = {i: (ROOT / rel, out / "cfd" / i, i, None, None) for i, rel in przyp.items()}
    if not dev:
        zadania |= {n: (ROOT / PRZYPADKI["A"], out / "N" / n, n, w, N_ODCINKOW_N) for n, w in N_WARIANTY.items()}
    with cf.ThreadPoolExecutor(max_workers=len(zadania)) as ex:
        fut = {i: ex.submit(S.bieg, z[0], z[1], run_id, z[2], z[4], z[3]) for i, z in zadania.items()}
        biegi = {i: f.result() for i, f in fut.items()}
    res["biegi"] = {}
    for i in przyp:
        b = biegi[i]
        if b["status"] == "OBLICZONE":
            b["ocena"] = ocena(out / "cfd" / i, przyp[i])
            r = _probuj(lambda: ped(out / "cfd" / i, przyp[i]))
            b["ped"] = r["wynik"] if not r["odmowa"] else r
        res["biegi"][i] = b
    if not dev:
        res["N"] = {}
        for n in N_WARIANTY:
            b = biegi[n]
            if b["status"] == "OBLICZONE":
                b["ocena"] = ocena(out / "N" / n, PRZYPADKI["A"])
            res["N"][n] = b
        if all(res["biegi"][i]["status"] == "OBLICZONE" for i in przyp):
            res["X"] = przypadki_bledne(out, run_id, {i: out / "cfd" / i for i in przyp})
    _csv(out, res)
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()
                           and (p.suffix in (".json", ".csv", ".gz") or p.name in ("p", "T", "U", "phi", "V", "time", "controlDict", "fvSolution",
                                                                                    "blockMeshDict", "boundary", "owner", "faces", "points",
                                                                                    "cellZones", "thermophysicalProperties")
                                or p.name.startswith(("log.", "mdot_", "T_port")))}
    try:
        _plot(out, res)
    except Exception as ex:  # wykres nie jest kryterium
        res["wykres_blad"] = repr(ex)
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(_jsonable(res), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def _csv(out: Path, res: dict) -> None:
    with open(out / "zestawienie.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["run_id", "przypadek", "status", "n_odcinkow", "p_konc_komora_1_Pa", "p_konc_komora_2_Pa", "T43_status", "max_M1", "max_M2_a",
                    "max_M2_b", "T08_status", "T08_tryb", "nosnik"])
        for i, b in res["biegi"].items():
            o = b.get("ocena") or {}
            t43, t08 = o.get("t43") or {}, o.get("t08") or {}
            kp = o.get("koncowe_p_Pa") or {}
            w.writerow([res["run_id"], i, b["status"], b.get("n_odcinkow"), kp.get("komora_1"), kp.get("komora_2"), t43.get("status"),
                        t43.get("max_M1"), t43.get("max_M2_a"), t43.get("max_M2_b"), t08.get("status"), t08.get("tryb"),
                        "CFD rhoPimpleFoam: volIntegrate(p)/V strefy; Σφ płatów co krok; księga M12"])


def _plot(out: Path, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(15, 10))
    kol = {"A": "C0", "R": "C1", "B": "C2", "D": "C7"}
    for i, b in res["biegi"].items():
        if b["status"] != "OBLICZONE":
            continue
        cd = out / "cfd" / i
        k = PP.karta(ROOT / PRZYPADKI[i])
        pr = BP.przygotuj(cd / "case", S.czytaj_ksiege(cd / "ksiega_port_12.csv"), float(k["tech"]["cfd"]["dt_s"]),
                          [r.id for r in k["regiony"]], k["tech"]["port"]["platy"])
        pp = BP.przebieg_p(pr, b["ocena"]["poczatek"])
        for z, ls in (("komora_1", "-"), ("komora_2", "--")):
            ax[0, 0].plot(pp["t"] * 1e3, pp[z] / 1e3, ls, color=kol[i], lw=1.2, label=f"{i} {z}")
        V = [r.V_m3 for r in k["regiony"]]
        p0 = [r.p0_abs_Pa for r in k["regiony"]]
        ax[0, 0].axhline((p0[0] * V[0] + p0[1] * V[1]) / sum(V) / 1e3, color=kol[i], lw=0.6, ls=":")
        ks = S.czytaj_ksiege(cd / "ksiega_port_12.csv")
        s = pr["s"]
        ax[0, 1].step(np.asarray(ks["t_od_s"]) * 1e3, ks["mdot_kg_s"], where="post", color=kol[i], lw=1.4, label=f"{i} ṁ księgi M12")
        ax[0, 1].plot(s["port_1"]["t"] * 1e3, BP.kolumna(s, "port_1", "sum(phi)"), ".", color=kol[i], ms=1.5, alpha=0.6)
        ax[0, 1].plot(s["port_2"]["t"] * 1e3, -BP.kolumna(s, "port_2", "sum(phi)"), "x", color=kol[i], ms=1.5, alpha=0.6)
        t43 = b["ocena"]["t43"]
        if "max_M1" in t43:
            m = np.asarray(ks["mdot_kg_s"], float)
            dtc = np.asarray(ks["t_do_s"]) - np.asarray(ks["t_od_s"])
            M = np.cumsum(np.abs(m) * dtc)
            Ca = np.cumsum(BP.kolumna(s, "port_1", "sum(phi)")) * pr["dt"]
            Cb = np.cumsum(BP.kolumna(s, "port_2", "sum(phi)")) * pr["dt"]
            ax[1, 0].semilogy(np.asarray(ks["t_do_s"]) * 1e3, np.maximum(np.abs(Ca[pr["idx"]] + Cb[pr["idx"]]) / M, 1e-16), color=kol[i],
                              label=f"{i} M1 (max {t43['max_M1']:.2e})")
    for n, b in (res.get("N") or {}).items():
        if b.get("status") == "OBLICZONE" and n in ("N1", "N3"):
            t = b["ocena"]["t43"]
            ax[1, 0].plot([], [], " ", label=f"{n} ({'objętościowy bez ρ' if n == 'N1' else '1 iteracja PIMPLE'}): M1 {t.get('max_M1', 0):.2e}, "
                                            f"M2 {max(t.get('max_M2_a', 0), t.get('max_M2_b', 0)):.2e} → {t.get('status')}")
    ax[1, 0].axhline(0.005, color="r", lw=1, label="próg T43 0,5%")
    ax[0, 0].set(xlabel="t [ms]", ylabel="p̄ komory [kPa abs]", title="T31: średnie ciśnienie komór (CFD), linie kropkowe = p_final")
    ax[0, 0].legend(fontsize=7, ncol=2)
    ax[0, 1].set(xlabel="t [ms]", ylabel="ṁ [kg/s]", title="ṁ księgi M12 (schodki) i Σφ płatów co krok (• port_1, × −port_2)")
    ax[0, 1].legend(fontsize=7)
    ax[1, 0].set(xlabel="t [ms]", ylabel="|Σφ₁Δt + Σφ₂Δt| / Σ|ṁ|Δt_c", title="T43 M1 w przyjętych chwilach")
    ax[1, 0].legend(fontsize=7)
    a = ax[1, 1]
    a.axis("off")
    lines = []
    for i, b in res["biegi"].items():
        o = b.get("ocena") or {}
        t43, t08, kp = o.get("t43") or {}, o.get("t08") or {}, o.get("koncowe_p_Pa") or {}
        lines.append(f"{i}: {b['status']}, {b.get('n_odcinkow')} odc.; p̄ końc. {kp.get('komora_1', float('nan')):.1f} / "
                     f"{kp.get('komora_2', float('nan')):.1f} Pa; T43 {t43.get('status')}; T08 {t08.get('status')} ({t08.get('tryb')})")
    for x, v in (res.get("X") or {}).items():
        if x == "X4" and isinstance(v, dict):
            e = v.get("eksport") or {}
            lines.append("X4: " + ", ".join(f"{p} {w.get('status')} {w.get('kod') or ''}".strip() for p, w in e.items()))
        elif isinstance(v, dict):
            lines.append(f"{x}: {v.get('status', '')} {v.get('kod', '')}".strip())
    a.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=8)
    fig.suptitle(f"K09.2 — {out.name} ({res.get('rodzaj')}): dwie komory, port jako para ścian, sprzężenie M12 ↔ M10 co 0,25 ms", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "K09_2_przebieg.png", dpi=110)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args(argv)
    print(run(Path(a.runs), dev=a.dev))
    return 0


if __name__ == "__main__":
    sys.exit(main())
