"""Przebieg K03.2 (T05 Moc rzeczywista, wejście elektryczne Replay).

Uruchomienie:  python -X utf8 -m arcflash.k03_2 [--runs runs]
Kryteria: raporty/K03_2_specyfikacja.md. Wejścia TECH: inputs/fixture_TECH/T05 (nie pomiar).
Kod nie czyta wzorca (tests/fixtures/T05_wzorzec.json) — oceniają go testy.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from . import moc
from .czas import CzasError
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

IN = ROOT / "inputs" / "fixture_TECH" / "T05"
SPEC_REL = "raporty/K03_2_specyfikacja.md"
POPRAWNE = {"P1": ["pelne", "niepelne"], "P2": ["pelne", "niepelne"], "P3": ["pelne"]}
BLEDNE = ["B1", "B2", "B3", "B4", "B5"]


def _probuj(name: str, port: str, okno) -> dict:
    try:
        rec = moc.wczytaj_ui(IN / f"{name}.csv", port)
        e = moc.energia(rec, *okno)
        return {"odmowa": False, "E_J": e["E_J"], "wynik": e}
    except CzasError as err:
        return {"odmowa": True, "kod": err.kod, "komunikat": str(err)}


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K03.2-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "wejscia").mkdir()
    wej = {}
    for p in sorted(IN.iterdir()):
        shutil.copyfile(p, out / "wejscia" / p.name)
        wej[f"inputs/fixture_TECH/T05/{p.name}"] = sha256_file(p)
    karta = json.loads((IN / "karta.json").read_text(encoding="utf-8"))
    port, okna = karta["port_luku"], karta["okna_s"]

    poprawne, rec = {}, {}
    for name, ow in POPRAWNE.items():
        rec[name] = moc.wczytaj_ui(IN / f"{name}.csv", port)
        poprawne[name] = {"meta": rec[name]["meta"], "okna": {o: moc.energia(rec[name], *okna[o]) for o in ow}}
        s = rec[name]["P"]
        with open(out / f"moc_{name}.csv", "w", encoding="utf-8", newline="\n") as f:
            f.write("t_s,P_W\n" + "".join(f"{t!r},{v!r}\n" for t, v in zip(s.t_s.tolist(), s.v.tolist())))
        (out / f"moc_{name}.json").write_text(json.dumps(rec[name]["meta"], indent=2, ensure_ascii=False), encoding="utf-8")
    bledne = {b: _probuj(b, port, okna["pelne"]) for b in BLEDNE}

    # Metody błędne (N): kryterium ≤0,5% musi je odrzucić
    a, b = okna["pelne"]
    raw = np.loadtxt(IN / "P1.csv", delimiter=",", skiprows=1)
    meta1 = json.loads((IN / "P1.json").read_text(encoding="utf-8"))
    ts = raw[:, 0] - meta1["t_znacznik_lok_s"]
    w = (ts >= a) & (ts < b)
    N1 = {"metoda": "iloczyn wartości skutecznych U·I (P1)",
          "P_W": float(np.sqrt(np.mean(raw[w, 1] ** 2)) * np.sqrt(np.mean(raw[w, 2] ** 2)))}
    N2 = {"metoda": "3 × moc fazy L1 (P2)", "P_W": 3 * poprawne["P2"]["okna"]["pelne"]["fazy"]["L1"]["P_sr_W"]}

    res = {"run_id": run_id, "stage": "K03", "increment": "K03.2 Moc rzeczywista (T05)", "rodzaj": "TECH",
           "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)}, "wejscia_sha256": wej,
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k03_2"] + sys.argv[1:]),
           "port_luku": port, "okna_s": okna, "poprawne": poprawne, "bledne": bledne, "N1": N1, "N2": N2}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    _plot(out, rec, poprawne, bledne, N1, N2)
    return out


def _plot(out, rec, poprawne, bledne, N1, N2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(10, 11))
    raw = np.loadtxt(IN / "P1.csv", delimiter=",", skiprows=1)
    m = json.loads((IN / "P1.json").read_text(encoding="utf-8"))["t_znacznik_lok_s"]
    sel = (raw[:, 0] - m >= 0) & (raw[:, 0] - m <= 0.04)
    x = ax[0]
    x.plot((raw[sel, 0] - m) * 1e3, raw[sel, 1], label="u_L1 [V]")
    x.plot((raw[sel, 0] - m) * 1e3, raw[sel, 2] * 10, label="i_L1 × 10 [A]")
    s = rec["P1"]["P"]; k = (s.t_s >= 0) & (s.t_s <= 0.04)
    x.plot(s.t_s[k] * 1e3, s.v[k], label="p = u·i [W]")
    x.axhline(poprawne["P1"]["okna"]["pelne"]["P_sr_W"], color="k", ls="--",
              label=f"P czynna (5 okresów) = {poprawne['P1']['okna']['pelne']['P_sr_W']:.3f} W")
    x.axhline(N1["P_W"], color="r", ls=":", label=f"N1 (błąd): U_rms·I_rms = {N1['P_W']:.1f} W")
    x.set(title="P1: 1 faza, cosφ = 0,8 — moc chwilowa i czynna", xlabel="t_s [ms]")
    x.legend(fontsize=8, loc="lower right")
    x = ax[1]
    for f, sf in rec["P2"]["fazy"].items():
        x.plot(sf.t_s[(sf.t_s >= 0) & (sf.t_s <= 0.04)] * 1e3, sf.v[(sf.t_s >= 0) & (sf.t_s <= 0.04)], lw=0.8,
               label=f"p_{f}, P = {poprawne['P2']['okna']['pelne']['fazy'][f]['P_sr_W']:.2f} W")
    s = rec["P2"]["P"]; k = (s.t_s >= 0) & (s.t_s <= 0.04)
    x.plot(s.t_s[k] * 1e3, s.v[k], "k", label=f"Σ uₖiₖ, P = {poprawne['P2']['okna']['pelne']['P_sr_W']:.2f} W")
    x.axhline(N2["P_W"], color="r", ls=":", label=f"N2 (błąd): 3 × P_L1 = {N2['P_W']:.0f} W")
    x.set(title="P2: 3 fazy, gwiazda z N, niesymetryczny", xlabel="t_s [ms]", ylabel="W")
    x.legend(fontsize=8, loc="upper right")
    x = ax[2]
    names = ["P1", "P3"] + list(bledne)
    vals = [poprawne["P1"]["okna"]["pelne"]["E_J"], poprawne["P3"]["okna"]["pelne"]["E_J"]] + [0] * len(bledne)
    bars = x.bar(names, vals, color=["C0", "C2"] + ["C3"] * len(bledne))
    for bb, n in zip(bars, names):
        lab = f"{bb.get_height():.3f} J" if n in ("P1", "P3") else f"odrzucone\n{bledne[n].get('kod')}"
        x.text(bb.get_x() + bb.get_width() / 2, max(bb.get_height(), 2) + 1, lab, ha="center", fontsize=8)
    x.set(title="E w 5 okresach: P3 = prąd odwrócony z deklaracją; B1–B5 odrzucone bez liczby", ylabel="E [J]", ylim=(0, 100))
    fig.tight_layout()
    fig.savefig(out / "T05_moc.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    print(run(Path(ap.parse_args(argv).runs)))


if __name__ == "__main__":
    main()
