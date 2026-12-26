"""Przebieg K11.2 — metryki T22 w M18 (TECH): pik, impuls ∫max(Δp,0)dt i NRMSE = RMSE/(max(ref) − min(ref)) w tym samym oknie,
osobno, z regułą U₉₅ i skalą ≈0; dane syntetyczne odcinkowo liniowe na siatkach niezgodnych (rodzina SYN-T22).

Uruchomienie:  python -X utf8 -m arcflash.k11_2 [--runs runs]
Kryteria: raporty/K11_2_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/K11_2_wzorzec.json). Zmiany wejść X istnieją tylko
w tym runnerze, w kopiach w katalogu przebiegu; oryginały inputs/fixture_TECH/K11_2/ bez zmian. Wariant K ocenia dane K11.1 nowym M18
z domyślnymi metrykami (zgodność wstecz).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
from pathlib import Path

from . import ocena as M18
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

FIX = ROOT / "inputs/fixture_TECH/K11_2"
FIX_K111 = ROOT / "inputs/fixture_TECH/K11_1"
SPEC_REL = "raporty/K11_2_specyfikacja.md"
OBS = ("Q1", "Q2", "Q3", "Q4", "Q5")
MET = ("pik_dp", "impuls_dp", "nrmse")
T_X1 = 0.09                      # X1: referencja R_Q1_EXP ucięta do t ≤ 0,09 s (koniec okna 0,11 s)


def _wzgl(s: str, out: Path) -> str:
    p = Path(os.path.abspath(s))
    o = Path(os.path.abspath(out))
    if p == o or o in p.parents:
        return "<przebieg>/" + p.relative_to(o).as_posix() if p != o else "<przebieg>"
    r = Path(os.path.abspath(ROOT))
    return p.relative_to(r).as_posix() if r in p.parents else p.as_posix()


def _zapisz_json(p: Path, o: dict) -> None:
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(o, indent=2, ensure_ascii=False) + "\n")


def _kopia_ref(dst: Path, rid: str, karta=None, seria=None) -> Path:
    """Kopia magazynu referencji; karta(k) zmienia kartę rid, seria(linie) zmienia jej CSV (skrót w karcie przeliczony)."""
    dst.mkdir(parents=True)
    for p in sorted((FIX / "referencje").iterdir()):
        shutil.copyfile(p, dst / p.name)
    kp = dst / f"{rid}.json"
    k = json.loads(kp.read_text(encoding="utf-8"))
    if seria:
        sp = dst / k["plik"]
        L = sp.read_text(encoding="utf-8").splitlines()
        with open(sp, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(seria(L)) + "\n")
        k["sha256"] = sha256_file(sp)
    if karta:
        k = karta(k)
    _zapisz_json(kp, k)
    return dst


def _ocena(out: Path, nazwa: str, prog: Path, mag: Path, opis: str, metryki=M18.METRYKI_T22) -> dict:
    wyj = out / nazwa / "ocena"
    w = M18.ocen(prog, mag, wyj, metryki)
    w.pop("rekordy")
    return {"opis": opis, "wejscie": {"prognoza": _wzgl(str(prog), out), "referencje": _wzgl(str(mag), out)},
            "wyjscie": _wzgl(str(wyj), out), **w}


def _x1_utnij(L: list[str]) -> list[str]:
    return [L[0]] + [ln for ln in L[1:] if float(ln.split(",")[0]) <= T_X1]


def _x2(k: dict) -> dict:
    k["metryki"]["impuls_dp"].pop("U95_pp")
    return k


def _x3(k: dict) -> dict:
    m = k.pop("metryki")
    k.update(schemat="M18-referencja-v1", metryka="pik_dp", U95_pp=m["pik_dp"]["U95_pp"], skala_min_Pa=m["pik_dp"]["skala_min"])
    return k


def _x5(k: dict) -> dict:
    k["metryki"]["nrmse"]["skala_min"] = 50000.0
    return k


def warianty(out: Path) -> dict:
    res = {}
    prog, mag = FIX / "prognoza", FIX / "referencje"
    res["W"] = _ocena(out, "W", prog, mag, "prognoza Q1–Q5 + magazyn EXP/NUM, metryki T22 (EXP: pik, impuls, NRMSE; NUM: pik)")
    m1 = _kopia_ref(out / "X1" / "wejscie" / "referencje", "R_Q1_EXP", seria=_x1_utnij)
    res["X1"] = _ocena(out, "X1", prog, m1, f"R_Q1_EXP ucięta do t ≤ {T_X1} s (okno do 0,11 s)") | {"zmiana": {"ref_id": "R_Q1_EXP", "t_max_s": T_X1}}
    m2 = _kopia_ref(out / "X2" / "wejscie" / "referencje", "R_Q2_EXP", karta=_x2)
    res["X2"] = _ocena(out, "X2", prog, m2, "R_Q2_EXP: karta bez U95_pp impulsu") | {"zmiana": {"ref_id": "R_Q2_EXP", "pole": "metryki.impuls_dp.U95_pp"}}
    m3 = _kopia_ref(out / "X3" / "wejscie" / "referencje", "R_Q1_EXP", karta=_x3)
    res["X3"] = _ocena(out, "X3", prog, m3, "R_Q1_EXP: karta v1 (tylko pik)") | {"zmiana": {"ref_id": "R_Q1_EXP", "schemat": "M18-referencja-v1"}}
    res["X4"] = _ocena(out, "X4", FIX / "prognoza_X4", mag, "pakiet prognoza_X4 (zamrożony): Q1 kończy się w 0,10 s") | {
        "zmiana": {"pakiet": "prognoza_X4", "obs_id": "Q1", "t_max_s": 0.1}}
    m5 = _kopia_ref(out / "X5" / "wejscie" / "referencje", "R_Q1_EXP", karta=_x5)
    res["X5"] = _ocena(out, "X5", prog, m5, "R_Q1_EXP: skala_min NRMSE = 50 000 Pa (≥ zakres)") | {"zmiana": {"ref_id": "R_Q1_EXP", "pole": "metryki.nrmse.skala_min"}}
    res["K"] = _ocena(out, "K", FIX_K111 / "prognoza", FIX_K111 / "referencje", "dane K11.1, nowy M18, metryki domyślne (sam pik)",
                      metryki=None)
    return res


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K11.2-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    wej = sorted(p for p in FIX.rglob("*") if p.is_file())
    res = {"run_id": run_id, "stage": "K11", "increment": "K11.2 metryki T22 w M18: pik, impuls ∫max(Δp,0)dt i NRMSE osobno, U95, skala ≈0 (TECH)",
           "rodzaj": "TECH", "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in wej},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k11_2"] + sys.argv[1:])}
    res.update(warianty(out))
    res["wejscia_sha256_po"] = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sorted(q for q in FIX.rglob("*") if q.is_file())}
    res["zakres"] = ("TECH: metryki T22 M18 na jawnych danych syntetycznych (rodzina SYN-T22), odcinkowo liniowych na siatkach niezgodnych. "
                     "Bez izolowanego runnera (D03 v2); U95 i skala z karty referencji; wiersze EXP T22 bez zmian.")
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    try:
        _plot(out, res)
    except Exception as e:  # wykres nie może wywrócić przebiegu — brak obrazu wykrywa test
        (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    return out


KOLOR = {"PASS": "#2a9d55", "FAIL": "#d1495b", "BLOCKED": "#e9a23b"}
NAZWA = {"pik_dp": "pik", "impuls_dp": "impuls", "nrmse": "NRMSE"}


def _dp(p: Path, t_z: float):
    """Δp do wykresu: odczyt własny CSV, odniesienie = próbka w chwili zapłonu."""
    L = p.read_text(encoding="utf-8").splitlines()[1:]
    t, v = zip(*[(float(a), float(b)) for a, b in (x.split(",") for x in L if x.strip())])
    i0 = min(range(len(t)), key=lambda i: abs(t[i] - t_z))
    return [(x - t_z) * 1e3 for x in t], [y - v[i0] for y in v]


def _f(v, n, s=1.0):  # wykres nie może się wywrócić na wyniku bez wartości
    return "—" if v is None else f"{v * s:.{n}f}"


def _plot(out: Path, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(20, 11))
    gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.15], hspace=0.32, wspace=0.28)
    W = res["W"]["tabela"]
    t_z = 0.01
    for i, q in enumerate(OBS):
        x = fig.add_subplot(gs[0, i])
        tp, dp = _dp(FIX / "prognoza" / f"{q}.csv", t_z)
        tr, dr = _dp(FIX / "referencje" / f"R_{q}_EXP.csv", t_z)
        x.axvspan(0, 100, color="0.93", zorder=0)
        x.fill_between(tr, [max(v, 0) / 1e3 for v in dr], 0, where=[0 <= t <= 100 for t in tr], color="C1", alpha=0.18, lw=0)
        x.plot(tp, [v / 1e3 for v in dp], "-", color="C0", lw=1.5, label="prognoza (0,1 ms)")
        x.plot(tr, [v / 1e3 for v in dr], "o", color="C1", ms=2.3, label="ref. EXP (nierówn.)")
        if (FIX / "referencje" / f"R_{q}_NUM.csv").is_file():
            tn, dn = _dp(FIX / "referencje" / f"R_{q}_NUM.csv", t_z)
            x.plot(tn, [v / 1e3 for v in dn], "s", color="C2", ms=1.6, label="ref. NUM (0,5 ms)")
        lw = W[q]["EXP"]
        x.set_title(f"{q}: T22 {lw['werdykt']}" + (f" ({lw['kod']})" if lw["kod"] else ""), color=KOLOR[lw["werdykt"]], fontsize=10.5)
        m = lw["metryki"]
        x.text(0.98, 0.97, "\n".join(f"{NAZWA[k]}: e {_f(m[k]['e_pp'], 2)}  {m[k]['werdykt']}" for k in MET), transform=x.transAxes,
               ha="right", va="top", fontsize=7.3, family="monospace", bbox={"fc": "white", "ec": "0.7", "alpha": 0.85})
        x.set(xlabel="t − t_zapłonu [ms]", xlim=(-12, 122))
        lo_y, hi_y = min(min(dp), min(dr)) / 1e3, max(max(dp), max(dr)) / 1e3
        x.set_ylim(lo_y - 0.06 * (hi_y - lo_y), hi_y + 0.42 * (hi_y - lo_y))      # zapas na ramkę metryk (szpilki widoczne)
        if i == 0:
            x.set_ylabel("Δp = p_abs − p_abs(t_zapłonu) [kPa]")
            x.legend(fontsize=6.8, loc="center right")
        if q == "Q5":
            x.text(88, 0.05, "skala ≈ 0:\nmianowniki\n< skala_min", ha="center", fontsize=7, color="0.3")
        x.grid(alpha=0.3)
    # przedziały metryk
    x = fig.add_subplot(gs[1, 0:3])
    y, lab = 0, []
    for q in OBS:
        for k in MET:
            r = W[q]["EXP"]["metryki"][k]
            if r["przedzial_pp"]:
                lo, hi = r["przedzial_pp"]
                x.plot([max(lo, 0), hi], [y, y], "-", color=KOLOR[r["werdykt"]], lw=7, solid_capstyle="butt")
                x.plot([r["e_pp"]], [y], "k|", ms=13, mew=2)
            else:
                x.text(0.3, y, f"{r['kod']} (nierozstrzygalne)", va="center", fontsize=8, color=KOLOR[r["werdykt"]])
            lab.append(f"{q} EXP {NAZWA[k]}: {r['werdykt']}")
            y += 1
    r = W["Q1"]["NUM"]["metryki"]["pik_dp"]
    lo, hi = r["przedzial_pp"] or (0, 0)
    x.plot([lo, hi], [y, y], "-", color=KOLOR[r["werdykt"]], lw=7, solid_capstyle="butt")
    x.plot([r["e_pp"] or 0], [y], "k|", ms=13, mew=2)
    lab.append(f"Q1 NUM pik: {r['werdykt']}")
    x.axvline(15, color="k", ls="--", lw=1.2, label="limit 15% (D02 v1), osobno dla piku, impulsu i NRMSE")
    x.set(yticks=range(len(lab)), yticklabels=lab, xlim=(0, 27), xlabel="e [p.p.], przedział [e − U₉₅; e + U₉₅] (U₉₅ 2 p.p.)",
          title="W: werdykty metryk T22 (reguła plan s. 10); EXP osobno, NUM tylko pik")
    x.tick_params(axis="y", labelsize=7.5)
    x.invert_yaxis()
    x.legend(fontsize=8, loc="lower right")
    x.grid(alpha=0.3, axis="x")
    # tabela
    x = fig.add_subplot(gs[1, 3:5])
    x.axis("off")
    L = [f"run_id {res['run_id']}", "", "Błąd bezwzględny (W, EXP):", "  obs   Δpik [kPa]   ΔI [Pa·s]   RMSE [Pa]   T22"]
    for q in OBS:
        m = W[q]["EXP"]["metryki"]
        L.append(f"  {q}   {_f(m['pik_dp']['blad_bezwzgl'], 3, 1e-3):>9s}   {_f(m['impuls_dp']['blad_bezwzgl'], 3):>9s}   "
                 f"{_f(m['nrmse']['blad_bezwzgl'], 1):>9s}   {W[q]['EXP']['werdykt']} {W[q]['EXP']['kod'] or ''}")
    L += ["", "Przypadki błędne / graniczne:"]
    for n, q in (("X1", "Q1"), ("X2", "Q2"), ("X3", "Q1"), ("X4", "Q1"), ("X5", "Q1")):
        t = res[n]["tabela"][q]["EXP"]
        kody = ", ".join(f"{NAZWA[k]} {t['metryki'][k]['werdykt'][0]}{'/' + t['metryki'][k]['kod'] if t['metryki'][k]['kod'] else ''}"
                         for k in MET)
        L.append(f"  {n} {res[n]['opis'][:60]}")
        L.append(f"      {q}: {kody} → T22 {t['werdykt']}")
    k = res["K"]["tabela"]
    L += ["", "K: dane K11.1 nowym M18 (sam pik): " + ", ".join(f"{s} {k[s]['EXP']['werdykt']}" for s in ("P1", "P2", "P3", "P4")),
          "", "TECH: dane syntetyczne jawne, odcinkowo liniowe; bez izolowanego runnera (D03)"]
    x.text(-0.02, 0.99, "\n".join(L), va="top", fontsize=7.6, family="monospace")
    fig.suptitle("K11.2 (T22 TECH): pik, impuls ∫max(Δp,0)dt i NRMSE = RMSE/(max(ref) − min(ref)) w oknie 0–100 ms od zapłonu; pole "
                 "impulsu referencji zacienione", fontsize=11.5)
    fig.savefig(out / "K11_2_przebieg.png", dpi=105)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()
