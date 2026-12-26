"""Przebieg K09.1 — karta REF-PAIR i wzorce analityczne portu w 0D (V2): T10 (prawo portu statycznie i wypływ krytyczny),
T31 0D (wyrównanie przy V₁ ≠ V₂, rewers), T42 V2, T08 V2 0D (w tym test stałości przy zamkniętym porcie).

Uruchomienie:  python -X utf8 -m arcflash.k09_1 [--runs runs]
Kryteria: raporty/K09_1_specyfikacja.md. Kod nie czyta wzorców (technical-oracles.json, tests/fixtures/K09_1_wzorzec.json);
tutaj liczone są tylko wyniki modelu i metody błędne N1–N3 do pokazania, że kryteria je odrzucają.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import shutil
import sys
from pathlib import Path

from . import k04_3
from . import port as M12
from . import zerod
from .k00 import ROOT, code_hash
from .manifest import sha256_file
from .runmgr import RunManager
from .verify import bilans_komor

CASE_REL = "inputs/startowe/models/REF-PAIR/case.json"
K091_REL = "inputs/fixture_TECH/K09_1"
PRZYPADKI = {"A": CASE_REL, "B": f"{K091_REL}/case_nierowne.json", "C": f"{K091_REL}/case_nierowne_odwr.json",
             "D": f"{K091_REL}/case_zamkniety.json", "F": f"{K091_REL}/case_wyplyw_krytyczny.json"}
AKCJA_T02_REL = f"{K091_REL}/case_akcja_t02.json"
SPEC_REL = "raporty/K09_1_specyfikacja.md"
CONFIG = dict(k04_3.CONFIG) | {"model": "arcflash.k04_3 bieg (K09.1): siec_z_karty_pary → rozwiaz_siec (M09) z prawem portu M12"}
STALOSC_TOL = {"p_Pa": 1.0, "T_K": 0.003}          # spec: ta sama konwencja co K04.2
G, R, A_T10, PT, TT = 1.4, 287.0, 0.001, 120e3, 300.0
# siatka T10 (spec): Δp tuż nad Δp_lin, 100 Pa, 1 kPa; π podkrytyczne; plateau π ≤ π*
P1_PUNKTY = {"dp_12Pa": PT - 12.0, "dp_100Pa": PT - 100.0, "dp_1000Pa": PT - 1000.0,
             "pi_0.9500": PT * 0.95, "pi_0.9000": PT * 0.9, "pi_0.8333": PT * 5 / 6, "pi_0.7000": PT * 0.7, "pi_0.6000": PT * 0.6,
             "pi_0.5300": PT * 0.53}
P2_PUNKTY = {"pi_0.52": PT * 0.52, "pi_0.4": PT * 0.4, "pi_0.2": PT * 0.2, "pi_0.05": PT * 0.05}
P5_DP = (0.5, 5.0, 9.99)


def _w(pa, Ta, pb, Tb, Cd=1.0, A=A_T10) -> dict:
    return M12.wydatek(pa, Ta, pb, Tb, Cd, A, G, R)


# ======================= T10 statycznie (prawo M12 wołane wprost) =======================
def prawo_statycznie() -> dict:
    ps = M12.pi_kryt(G)
    P1 = {k: {"p_odb_Pa": p, **_w(PT, TT, p, TT)} for k, p in P1_PUNKTY.items()}
    P2 = {k: {"p_odb_Pa": p, **_w(PT, TT, p, TT)} for k, p in P2_PUNKTY.items()}
    P3 = {"a_100kPa_350K_b_120kPa_300K": _w(100e3, 350.0, 120e3, 300.0), "a_120kPa_300K_b_100kPa_350K": _w(120e3, 300.0, 100e3, 350.0)}
    P4 = {"rowne_p_rozne_T": _w(110e3, 300.0, 110e3, 350.0), "rowne_p_rowne_T": _w(110e3, 300.0, 110e3, 300.0)}
    ref = _w(PT, TT, PT - M12.PRAWO["dp_lin_Pa"], TT)["mdot"]
    P5 = {f"dp_{dp:g}Pa": {"dp_Pa": dp, "plus": _w(PT, TT, PT - dp, TT), "minus": _w(PT - dp, TT, PT, TT)} for dp in P5_DP}
    P5_info = {"mdot_dp_lin_kg_s": ref, "dp_lin_Pa": M12.PRAWO["dp_lin_Pa"]}
    P6 = {"Cd_0_5": _w(PT, TT, 100e3, TT, 0.5)["mdot"], "Cd_1": _w(PT, TT, 100e3, TT, 1.0)["mdot"]}
    P6["stosunek"] = P6["Cd_0_5"] / P6["Cd_1"]
    ciag = {"pi_kryt": ps, "przed": _w(PT, TT, PT * ps * (1 + 1e-12), TT)["mdot"], "po": _w(PT, TT, PT * ps * (1 - 1e-12), TT)["mdot"]}
    return {"gaz": {"gamma": G, "R_J_kgK": R}, "A_m2": A_T10, "Cd": 1.0, "p_t_Pa": PT, "T_t_K": TT, "pi_kryt": ps,
            "P1": P1, "P2": P2, "P3": P3, "P4": P4, "P5": P5, "P5_info": P5_info, "P6": P6, "ciaglosc": ciag, "prawo": dict(M12.PRAWO)}


def wzor_wyplywu(case_path: Path, t_s) -> dict:
    """Wypływ dławiony z komory 1 (dawca izentropowo) — wzór zamknięty z wejść karty, tylko do wykresu (ocena: test z fixture)."""
    f = json.loads(Path(case_path).read_text(encoding="utf-8"))
    V1, p10, T10, CdA = f["volumes_m3"][0], f["p_abs_Pa"][0], f["initial_T_K"][0], f["Cd"] * f["port_area_m2"]
    g, Rg = f["gamma"], f["R_J_kgK"]
    C = CdA * math.sqrt(g / Rg) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))
    k = g * C * Rg * math.sqrt(T10) / V1
    x = [(1.0 + (g - 1.0) / (2.0 * g) * k * t) ** (-2.0 * g / (g - 1.0)) for t in t_s]
    return {"p1_Pa": [p10 * v for v in x], "T1_K": [T10 * v ** ((g - 1.0) / g) for v in x]}


# ======================= metody błędne N1–N3 (pokazują, że kryteria odrzucają) =======================
def metody_bledne(F_case: Path, B_case: Path, t_s: list[float]) -> dict:
    rho = PT / (R * TT)
    n1 = {k: {"p_odb_Pa": p, "mdot": A_T10 * math.sqrt(2.0 * rho * (PT - p))} for k, p in P2_PUNKTY.items()}
    f = json.loads(F_case.read_text(encoding="utf-8"))
    V1, p10, T10, CdA = f["volumes_m3"][0], f["p_abs_Pa"][0], f["initial_T_K"][0], f["Cd"] * f["port_area_m2"]
    C = CdA * math.sqrt(G / R) * (2.0 / (G + 1.0)) ** ((G + 1.0) / (2.0 * (G - 1.0)))
    n2 = {"t_s": t_s, "p1_Pa": [p10 * math.exp(-C * R * math.sqrt(T10) * t / V1) for t in t_s], "T1_K": [T10] * len(t_s),
          "metoda": "komora izotermiczna: dm/dt = −C·p/√T₀, p ∝ m"}
    b = json.loads(B_case.read_text(encoding="utf-8"))
    n3 = {"p_final_Pa": sum(b["p_abs_Pa"]) / 2.0, "metoda": "średnia arytmetyczna ciśnień (bez wag objętości)"}
    return {"N1": {"metoda": "wydatek nieściśliwy A·√(2ρΔp) w punktach plateau", "punkty": n1}, "N2": n2, "N3": n3}


# ======================= przypadki błędne X1–X6 =======================
def _edytuj(src: Path, dst: Path, fn) -> None:
    k04_3._edytuj(src, dst, fn)


def przypadki_bledne(out: Path, biegi: dict) -> dict:
    X = {}
    sD, kD = k04_3._pliki_bieg(biegi["D"])
    caseD, caseF, caseB = (ROOT / PRZYPADKI[x] for x in ("D", "F", "B"))

    d = out / "X1"
    d.mkdir(parents=True)
    s1 = {rid: d / p.name for rid, p in sD.items()}

    def dryf(r):
        if r["t_s"] >= 0.5 - 1e-12:
            r["p_abs_Pa"] += 5.0
    _edytuj(sD["komora_1"], s1["komora_1"], dryf)
    shutil.copyfile(sD["komora_2"], s1["komora_2"])
    shutil.copyfile(kD[0], d / kD[0].name)
    b = bilans_komor(s1, [d / kD[0].name], caseD, stalosc_tol=STALOSC_TOL)
    X["X1"] = {"opis": "D: seria komora_1 z dryfem p +5 Pa od t = 0,5 s (kopia TECH)", "oczekiwany_kod": "E_STALOSC",
               "T08": {y: b.get(y) for y in ("status", "kod", "powod", "tryb")}, "katalog": "X/X1"}

    b = bilans_komor(sD, kD, caseD)
    X["X2"] = {"opis": "D: bilans bez stalosc_tol", "oczekiwany_kod": "E_BRAK_DANYCH",
               "T08": {y: b.get(y) for y in ("status", "kod", "powod", "tryb")}}

    sF, kF = k04_3._pliki_bieg(biegi["F"])
    d = out / "X3"
    d.mkdir(parents=True)
    shutil.copyfile(kF[0], d / kF[0].name)
    shutil.copyfile(kF[0], d / (kF[0].stem + "_kopia.csv"))
    b = bilans_komor(sF, [d / kF[0].name, d / (kF[0].stem + "_kopia.csv")], caseF)
    X["X3"] = {"opis": "F: księga portu zapisana dwa razy", "oczekiwany_kod": "E_PORT_DUPLIKAT",
               "T08": {y: b.get(y) for y in ("status", "kod", "powod")}, "katalog": "X/X3"}

    licz = k04_3._Licznik(M12.wydatek)
    org, M12.wydatek = M12.wydatek, licz
    try:
        def x4():
            reg, porty, _ = zerod.siec_z_karty_pary(ROOT / AKCJA_T02_REL)
            return zerod.rozwiaz_siec(reg, porty, {}, [0.0, 1.0], 1e-3) and "przyjęta"
        X["X4"] = {"opis": "karta z initial_action „open port at t=0.2”", "oczekiwany_kod": "E_PARAMETR", **k04_3._probuj(x4)}
        reg, _, _ = zerod.siec_z_karty_pary(ROOT / CASE_REL)
        P = M12.Port
        run = lambda pp: zerod.rozwiaz_siec(reg, pp, {}, [0.0, 1.0], 1e-3) and "przyjęta"
        X["X5"] = {"opis": "port z t_otwarcia NaN / −1 s / zamkniety = „tak”", "oczekiwany_kod": "E_PORT",
                   "NaN": k04_3._probuj(lambda: run([P("port_12", "komora_1", "komora_2", 0.8, 0.001, float("nan"))])),
                   "minus_1s": k04_3._probuj(lambda: run([P("port_12", "komora_1", "komora_2", 0.8, 0.001, -1.0)])),
                   "zamkniety_tak": k04_3._probuj(lambda: run([P("port_12", "komora_1", "komora_2", 0.8, 0.001, 0.0, "tak")]))}
    finally:
        M12.wydatek = org
    X["wywolania_prawa_portu_X4_X5"] = licz.n

    sB, kB = k04_3._pliki_bieg(biegi["B"])
    d = out / "X6"
    d.mkdir(parents=True)
    for rid, p in sB.items():
        shutil.copyfile(p, d / p.name)

    def podwojny(r):
        r["mdot_kg_s"] *= 2.0
    _edytuj(kB[0], d / kB[0].name, podwojny)
    b = bilans_komor({rid: d / p.name for rid, p in sB.items()}, [d / kB[0].name], caseB, stalosc_tol=STALOSC_TOL)
    X["X6"] = {"opis": "B: księga ṁ × 2 (podwójny strumień), bilans z stalosc_tol", "oczekiwany_kod": "E_BILANS_MASY",
               "T08": {y: b.get(y) for y in ("status", "kod", "powod", "tryb")}, "katalog": "X/X6"}
    for x in ("X4",):
        if not X[x].get("odmowa"):
            X[x]["wynik"] = str(X[x].get("wynik"))
    for k in ("NaN", "minus_1s", "zamkniety_tak"):
        if not X["X5"][k].get("odmowa"):
            X["X5"][k]["wynik"] = str(X["X5"][k].get("wynik"))
    return X


# ======================= przebieg odbiorowy =======================
def _przypadek(root: Path, pid: str, rel: str) -> dict:
    case = ROOT / rel
    b = k04_3.bieg_0d(root, f"K09.1-{pid}", case, CONFIG)
    w = json.loads((b["dir"] / "wyniki.json").read_text(encoding="utf-8"))
    s, k = k04_3._pliki_bieg(b)
    bl = (bilans_komor(s, k, case, stalosc_tol=STALOSC_TOL) if b["kod_wyjscia"] == 0
          else {"status": "FAIL", "kod": "E_SOLVER", "powod": b["stderr"]})
    rid = b["run_id"]
    return {"run_id": rid, "kod_wyjscia": b["kod_wyjscia"], "karta": rel, "wyniki": w, "dir": b["dir"],
            "bilans": {x: bl.get(x) for x in ("status", "kod", "powod", "tryb", "domena", "regiony", "porty")},
            "serie": {r: f"biegi/{rid}/0D/serie_{r}.csv" for r in ("komora_1", "komora_2")}, "ksiega": f"biegi/{rid}/0D/ksiega_port_12.csv",
            "obserwacje": f"biegi/{rid}/0D/obserwacje.json", "przebieg_ok": RunManager(root).verify(rid)["ok"]}


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K09.1-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=False)
    wej = {r: sha256_file(ROOT / r) for r in list(PRZYPADKI.values()) + [AKCJA_T02_REL]}
    root = out / "biegi"
    biegi = {pid: _przypadek(root, pid, rel) for pid, rel in PRZYPADKI.items()}
    tF = [float(x) for x in zerod.wczytaj_serie(biegi["F"]["dir"] / "0D" / "serie_komora_1.csv")["t_s"]]
    X = przypadki_bledne(out / "X", biegi)
    res = {"run_id": run_id, "stage": "K09", "increment": "K09.1 karta REF-PAIR i wzorce analityczne portu w 0D (T10, T31 0D, T42 V2, T08 V2 0D)",
           "rodzaj": "TECH", "started": t0.isoformat(), "code_sha256": code_hash(), "env": k04_3.image()["env"],
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)}, "wejscia_sha256": wej,
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k09_1"] + sys.argv[1:]),
           "konfiguracja": CONFIG, "stalosc_tol": STALOSC_TOL,
           "przypadki": {pid: {k: v for k, v in b.items() if k != "dir"} for pid, b in biegi.items()},
           "T10_statycznie": prawo_statycznie(), "N": metody_bledne(ROOT / PRZYPADKI["F"], ROOT / PRZYPADKI["B"], tF), "X": X,
           "zakres": "V2 0D, port o stałym przekroju otwarty w t = 0 albo zamknięty przez cały bieg. Przebieg przejściowy A–C bez wzorca; "
                     "F ze wzorcem zamkniętym. CFD (T43, T31/T08 CFD) → K09.2; klapa i otwarcie w trakcie biegu → K10."}
    res["pola_3D"] = {"pliki": k04_3.skan_pol_3d(out), "liczba": len(k04_3.skan_pol_3d(out))}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    try:
        _plot(out, biegi, res)
    except Exception as e:  # wykres nie może wywrócić przebiegu — brak obrazu wykrywa test
        (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    return out


def _plot(out: Path, biegi: dict, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    S = lambda pid, r: zerod.wczytaj_serie(biegi[pid]["dir"] / "0D" / f"serie_{r}.csv")
    K = lambda pid: zerod.wczytaj_ksiege(biegi[pid]["dir"] / "0D" / "ksiega_port_12.csv")
    fig, ax = plt.subplots(2, 2, figsize=(14, 9.5))
    # (a) prawo portu ṁ(π)
    x = ax[0, 0]
    pis = np.concatenate([np.linspace(0.02, 0.999, 400), [0.9999]])
    md = [_w(PT, TT, PT * p, TT)["mdot"] for p in pis]
    x.plot(pis, md, "C0", lw=2, label="M12 v1 (Cd = 1, A = 0,001 m², 120 kPa, 300 K)")
    T = res["T10_statycznie"]
    pp = list(T["P1"].values()) + list(T["P2"].values())
    x.plot([q["p_odb_Pa"] / PT for q in pp], [q["mdot"] for q in pp], "ko", ms=4, label="punkty oceny T10 (wzorzec: test, [S16] przez M)")
    n1 = res["N"]["N1"]["punkty"]
    x.plot([q["p_odb_Pa"] / PT for q in n1.values()], [q["mdot"] for q in n1.values()], "rx", ms=7, label="N1 metoda błędna: nieściśliwy")
    x.axvline(T["pi_kryt"], color="k", ls=":", lw=1, label=f"π* = {T['pi_kryt']:.4f} (plateau: dławienie)")
    x.set(xlabel="π = p_odb/p_daw", ylabel="ṁ [kg/s]", title="T10: prawo portu M12, wydatek krytyczny i podkrytyczny",
          ylim=(0, 1.08 * max(q["mdot"] for q in n1.values())))
    x.legend(fontsize=8, loc="upper right")
    x.grid(alpha=0.3)
    # (b) wypływ krytyczny F
    x = ax[0, 1]
    s1, kf = S("F", "komora_1"), K("F")
    x.plot(s1["t_s"], s1["p_abs_Pa"] / 1e3, "C3", lw=2.5, label="M09 0D: p₁ (średnia komory)")
    x.plot(res["N"]["N2"]["t_s"], np.array(res["N"]["N2"]["p1_Pa"]) / 1e3, "C7", ls="--", lw=1.2, label="N2 metoda błędna: izotermicznie")
    tw = np.linspace(0.0, 1.0, 11)
    wz = wzor_wyplywu(ROOT / PRZYPADKI["F"], tw)
    x.plot(tw, np.array(wz["p1_Pa"]) / 1e3, "ks", ms=5, mfc="none", label="wzór zamknięty z karty: p₁")
    x2 = x.twinx()
    x2.plot(s1["t_s"], s1["T_K"], "C1", lw=2, label="M09 0D: T₁")
    x2.plot(tw, wz["T1_K"], "k^", ms=5, mfc="none", label="wzór zamknięty z karty: T₁")
    x.set(xlabel="t [s]", ylabel="p₁ [kPa abs]", title="F: wypływ dławiony 300 kPa → 1 kPa (Cd = 1); ocena wobec wzoru: test")
    x2.set_ylabel("T₁ [K]")
    kr = sum(1 for r in kf["rezim"] if r == "krytyczny")
    x.text(0.03, 0.04, f"reżim krytyczny w {kr}/{len(kf['rezim'])} chwilach\np₁(1 s) = {s1['p_abs_Pa'][-1]:.1f} Pa, T₁(1 s) = {s1['T_K'][-1]:.3f} K",
           transform=x.transAxes, fontsize=9)
    h1, l1 = x.get_legend_handles_labels()
    h2, l2 = x2.get_legend_handles_labels()
    x.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    x.grid(alpha=0.3)
    # (c) T31 A, B, C
    x = ax[1, 0]
    for pid, c in (("A", "C2"), ("B", "C0"), ("C", "C4")):
        for r, ls in (("komora_1", "-"), ("komora_2", "--")):
            s = S(pid, r)
            m = s["t_s"] <= 0.4
            x.plot(s["t_s"][m] * 1e3, s["p_abs_Pa"][m] / 1e3, c, ls=ls, lw=1.8, label=f"{pid} {r}")
        car = json.loads((ROOT / PRZYPADKI[pid]).read_text(encoding="utf-8"))
        V, p = car["volumes_m3"], car["p_abs_Pa"]
        x.axhline((p[0] * V[0] + p[1] * V[1]) / (V[0] + V[1]) / 1e3, color=c, ls=":", lw=1)
    x.set(xlabel="t [ms]", ylabel="p_abs [kPa]",
          title="T31 0D: wyrównanie A, B, C; kropki: (p₁V₁+p₂V₂)/(V₁+V₂)\nprzebieg czasowy = model, bez wzorca")
    x.legend(fontsize=7, ncol=3)
    x.grid(alpha=0.3)
    # (d) werdykty
    x = ax[1, 1]
    x.axis("off")
    lines = [f"run_id {res['run_id']}", ""]
    for pid, b in biegi.items():
        w = b["wyniki"]["regiony"]
        lines.append(f"{pid} {Path(b['karta']).name}: p(1 s) {w['komora_1']['p_k_Pa']:.1f} / {w['komora_2']['p_k_Pa']:.1f} Pa; "
                     f"T08 {b['bilans']['status']} ({b['bilans'].get('tryb') or 'bilans'})")
    kd = K("D")
    lines += ["", f"D port zamknięty: max |ṁ| = {np.max(np.abs(kd['mdot_kg_s'])):.1e} kg/s, reżim {sorted(set(kd['rezim']))}",
              "", "Przypadki błędne:"]
    X = res["X"]
    for k in ("X1", "X2", "X3", "X6"):
        lines.append(f"  {k}: {X[k]['T08']['status']} {X[k]['T08']['kod']}")
    lines.append(f"  X4: {X['X4'].get('kod')}   X5: {[X['X5'][k].get('kod') for k in ('NaN', 'minus_1s', 'zamkniety_tak')]}")
    lines += ["", f"pola 3D w przebiegu: {res['pola_3D']['liczba']}", "typ wyników: srednia_komory; SciPy solve_ivp RK45, rtol 1e-10"]
    x.text(0.0, 0.98, "\n".join(lines), va="top", fontsize=8.3, family="monospace")
    fig.tight_layout()
    fig.savefig(out / "K09_1_przebieg.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()
