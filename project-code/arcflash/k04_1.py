"""Przebieg K04.1 (T03 Jednostki i BC, T39 Boundary Conditions Manager — trzy znaczenia ciśnienia).

Uruchomienie:  python -X utf8 -m arcflash.k04_1 [--runs runs]
Kryteria: raporty/K04_1_specyfikacja.md. Wejścia TECH: inputs/fixture_TECH/T03, T39 (nie pomiar) i karta REF-BOX.
Kod nie czyta wzorca (tests/fixtures/T03_T39_wzorzec.json) — oceniają go testy.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

from .bc import BCError, StanBC, z_karty_przypadku
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

FX = ROOT / "inputs" / "fixture_TECH"
CASE_REL = "inputs/startowe/models/REF-BOX/case.json"
SPEC_REL = "raporty/K04_1_specyfikacja.md"
B_T03 = ["B1", "B2", "B3", "B4"]
D_T39 = ["D1", "D2", "D3", "D4", "D5"]


def _probuj(fn) -> dict:
    try:
        return {"odmowa": False, "wynik": fn()}
    except BCError as e:
        return {"odmowa": True, "kod": e.kod, "komunikat": str(e)}
    except Exception as e:  # nieoczekiwany wyjątek: zapis z osobnym kodem, ocenia test kryterium (nie wywraca przebiegu)
        return {"odmowa": True, "kod": f"WYJATEK_{type(e).__name__}", "komunikat": str(e)}


def _t39(stan: StanBC) -> dict:
    return {"zestawienie": stan.zestawienie(), "K1": {"p_abs": stan.p_abs_regionu("K1"), "p_gauge": stan.p_gauge("K1"),
                                                      "p_rise": stan.p_rise("K1")},
            "S12": stan.dp_wall("S12"), "S21": stan.dp_wall("S21"), "PROG_K1": stan.prog("PROG_K1")}


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K04.1-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=False)
    wej = {}
    for sub in ("T03", "T39"):
        (out / "wejscia" / sub).mkdir(parents=True)
        for p in sorted((FX / sub).iterdir()):
            shutil.copyfile(p, out / "wejscia" / sub / p.name)
            wej[f"inputs/fixture_TECH/{sub}/{p.name}"] = sha256_file(p)
    shutil.copyfile(ROOT / CASE_REL, out / "wejscia" / "REF-BOX_case.json")
    wej[CASE_REL] = sha256_file(ROOT / CASE_REL)

    # T03: jednostki i odniesienie p_ref
    s03 = StanBC.wczytaj(FX / "T03" / "stan.json")
    t03 = {"PA_Pa_abs": s03.p_abs("PA"), "PB_Pa_abs": s03.p_abs("PB"), "dp_Pa": s03.p_abs("PB") - s03.p_abs("PA"),
           "T_K": dict(s03.T), "p_abs_wszystkie": {k: s03.p_abs(k) for k in s03.p},
           "bledne": {b: _probuj(lambda b=b: StanBC.wczytaj(FX / "T03" / f"{b}.json").p_abs("PB")) for b in B_T03}}

    # T39: trzy znaczenia ciśnienia, odwrócenie stron, dwie postaci wejścia, próg
    w1, w2 = StanBC.wczytaj(FX / "T39" / "W1.json"), StanBC.wczytaj(FX / "T39" / "W2.json")
    t39 = {"W1": _t39(w1), "W2": _t39(w2)}
    bledne = {}
    for d in D_T39:
        if d == "D4":   # wczytanie poprawne, odmowa dopiero przy żądaniu p_gauge bez wskazanego otoczenia
            bledne[d] = _probuj(lambda: StanBC.wczytaj(FX / "T39" / "D4.json").p_gauge("K1"))
        else:
            bledne[d] = _probuj(lambda d=d: _t39(StanBC.wczytaj(FX / "T39" / f"{d}.json")))
    t39["bledne"] = bledne

    # Odczyt BC: eksport karty i ponowne wczytanie (W2 ma typy mieszane — sprawdza zachowanie typu i odniesienia)
    for war, st in (("W1", w1), ("W2", w2)):
        (out / f"bc_{war}.json").write_text(json.dumps(st.karta(), indent=2, ensure_ascii=False), encoding="utf-8")
        t39[f"odczyt_{war}"] = _t39(StanBC.wczytaj(out / f"bc_{war}.json"))

    # Karta REF-BOX (wejście K04.2)
    rb = z_karty_przypadku(ROOT / CASE_REL)
    (out / "bc_REF-BOX.json").write_text(json.dumps(rb.karta(), indent=2, ensure_ascii=False), encoding="utf-8")
    refbox = {"zestawienie": rb.zestawienie(), "p0_abs": rb.p_abs("GAZ_p0"), "otoczenie_abs": rb.p_abs("OTOCZENIE_PANELU"),
              "panel": rb.sciany["panel_x_max"], "dp_wall_t0": rb.dp_wall("panel_x_max"), "T0_K": rb.T.get("GAZ_T0")}

    # Metody błędne
    N = {"N1": {"metoda": "obciążenie S12 względem atmosfery (p_gauge K1)", "Pa": w1.p_gauge("K1")},
         "N2": {"metoda": "K2 z W2 (względem otoczenia) wzięte jako bezwzględne", "Pa": w2.p_abs_regionu("K1") - w2.p["K2_p"].Pa}}

    with open(out / "zestawienie_cisnien.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("wariant;wielkosc;obiekt;wartosc_Pa;t_s;typ;odniesienie;wzor\n")
        for war, rows in (("W1", t39["W1"]["zestawienie"]), ("W2", t39["W2"]["zestawienie"]), ("REF-BOX", refbox["zestawienie"])):
            for r in rows:
                f.write(f"{war};{r['wielkosc']};{r['obiekt']};{r['Pa']!r};{'' if r['t_s'] is None else r['t_s']};"
                        f"{r['typ']};{r['odniesienie']};{r['wzor']}\n")

    res = {"run_id": run_id, "stage": "K04", "increment": "K04.1 Jednostki i trzy znaczenia ciśnienia (T03, T39)", "rodzaj": "TECH",
           "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)}, "wejscia_sha256": wej,
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k04_1"] + sys.argv[1:]),
           "T03": t03, "T39": t39, "REF-BOX": refbox, "N": N}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    _plot(out, w1, t39, N)
    return out


def _plot(out, w1, t39, N):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": [1.3, 1]})
    x = ax[0]
    poz = {"otoczenie": 0, "K1 (t₀)": 1, "K1 (t)": 2, "K2 (t)": 3}
    val = {"otoczenie": w1.p_abs("ATM"), "K1 (t₀)": w1.p_abs("K1_p0"), "K1 (t)": w1.p_abs("K1_p"), "K2 (t)": w1.p_abs("K2_p")}
    for k, i in poz.items():
        x.hlines(val[k] / 1e3, i - 0.3, i + 0.3, lw=3, color="C0" if "K1" in k else "C7")
        x.text(i, val[k] / 1e3 + 1.5, f"{k}\n{val[k] / 1e3:.0f} kPa abs", ha="center", fontsize=8)
    w = t39["W1"]
    for (a, b, lab, c, xx) in ((val["otoczenie"], val["K1 (t)"], f"p_gauge = {w['K1']['p_gauge'] / 1e3:.0f} kPa", "C1", 2.45),
                               (val["K1 (t₀)"], val["K1 (t)"], f"p_rise = {w['K1']['p_rise'] / 1e3:.0f} kPa", "C2", 1.6),
                               (val["K2 (t)"], val["K1 (t)"], f"Δp_wall S12 = {w['S12'] / 1e3:+.0f} kPa\n(S21: {w['S21'] / 1e3:+.0f} kPa)", "C3", 3.4)):
        x.annotate("", xy=(xx, b / 1e3), xytext=(xx, a / 1e3), arrowprops=dict(arrowstyle="<->", color=c, lw=1.5))
        x.text(xx + 0.05, (a + b) / 2e3, lab, color=c, fontsize=8, va="center")
    x.axhline(w["PROG_K1"]["p_abs_prog_Pa"] / 1e3, color="r", ls=":", lw=1)
    x.text(-0.4, w["PROG_K1"]["p_abs_prog_Pa"] / 1e3 + 1, f"próg klapy 70 kPa wzgl. ATM = {w['PROG_K1']['p_abs_prog_Pa'] / 1e3:.0f} kPa abs",
           color="r", fontsize=8)
    x.set(xlim=(-0.5, 4.3), ylim=(90, 190), xticks=[], ylabel="p_abs [kPa]", title="T39: trzy znaczenia ciśnienia (W1; W2 identyczny)")
    x = ax[1]
    nm = ["S12 poprawnie", "N1: wzgl. atmosfery", "N2: wzgl. jako abs"]
    vv = [w["S12"], N["N1"]["Pa"], N["N2"]["Pa"]]
    bars = x.bar(nm, [v / 1e3 for v in vv], color=["C3", "0.6", "0.6"])
    for bb, v in zip(bars, vv):
        x.text(bb.get_x() + bb.get_width() / 2, v / 1e3 + 2, f"{v / 1e3:.0f} kPa", ha="center", fontsize=9)
    x.set(ylabel="obciążenie ściany [kPa]", title="Obciążenie ściany K1|K2\nniejawne odniesienie = fałszywa siła", ylim=(0, 125))
    x.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(out / "T39_cisnienia.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    print(run(Path(ap.parse_args(argv).runs)))


if __name__ == "__main__":
    main()
