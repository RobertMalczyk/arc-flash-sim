"""Przebieg K03.3 (T40 Electrical Arc Model: wspólny interfejs mocy Replay i Predictive, energia bez przebiegu).

Uruchomienie:  python -X utf8 -m arcflash.k03_3 [--runs runs]
Kryteria: raporty/K03_3_specyfikacja.md. Wejścia TECH: inputs/fixture_TECH/T40 (nie pomiar).
Kod nie czyta wzorca (tests/fixtures/T40_wzorzec.json) — oceniają go testy.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from . import luk
from .czas import CzasError
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file
from .power import energy_J, load_power_csv

IN = ROOT / "inputs" / "fixture_TECH" / "T40"
SPEC_REL = "raporty/K03_3_specyfikacja.md"
REPLAY = ["R1", "R2", "R3"]
PREDICTIVE = ["PR1", "G1"]
TYLKO_E = ["E1", "E2"]
BLEDNE = ["X1", "X2", "X3", "X4"]


def _wywolaj(fn, *args) -> tuple[dict, list[str]]:
    with luk.zapis_dostepu() as log:
        try:
            m = fn(*args)
            wynik = {"odmowa": False, "m": m}
        except CzasError as err:
            wynik = {"odmowa": True, "kod": err.kod, "komunikat": str(err)}
    return wynik, list(log)


def _wymagany(w: dict, n: str) -> dict:
    """Poprawne wejście odrzucone (np. E_SCHEMAT) przerywa przebieg jawnie, z kodem — bez częściowych wyników."""
    if w["odmowa"]:
        raise RuntimeError(f"{n}: poprawne wejście odrzucone — {w['komunikat']}")
    return w["m"]


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K03.3-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "wejscia").mkdir()
    wej = {}
    for p in sorted(IN.iterdir()):
        shutil.copyfile(p, out / "wejscia" / p.name)
        wej[f"inputs/fixture_TECH/T40/{p.name}"] = sha256_file(p)
    karta = json.loads((IN / "karta.json").read_text(encoding="utf-8"))
    port, okno = karta["port_luku"], karta["okno_s"]

    rek, dostep, bledne = {}, {}, {}
    for n in REPLAY:
        w, dostep[n] = _wywolaj(luk.replay, IN / f"{n}.csv", port, okno)
        rek[n] = _wymagany(w, n)
    for n in PREDICTIVE:
        w, dostep[n] = _wywolaj(luk.predictive, IN / f"{n}.json")
        rek[n] = _wymagany(w, n)
    for n in TYLKO_E:
        w, dostep[n] = _wywolaj(luk.tylko_energia, IN / f"{n}.json", port)
        rek[n] = _wymagany(w, n)
    for n in BLEDNE:
        w, dostep[n] = _wywolaj(luk.predictive, IN / f"{n}.json")
        bledne[n] = {k: v for k, v in w.items() if k != "m"}
    for n, m in rek.items():
        luk.zapisz(m, out, n)

    # Wspólna siatka 1 ms (wejście M08): Replay i Predictive na tej samej siatce czasu
    siatka = np.round(np.arange(okno[0], okno[1] + 1e-12, karta["siatka_dt_s"]), 12)
    na_s = {n: luk.na_siatke(rek[n], siatka) for n in ("R1", "R2", "R3", "PR1")}
    with open(out / "siatka_wspolna_1ms.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("t0_s,t1_s," + ",".join(f"{n}_P_W_sr,{n}_jakosc" for n in na_s) + "\n")
        for k in range(len(siatka) - 1):
            row = [repr(na_s["R1"][k]["t0_s"]), repr(na_s["R1"][k]["t1_s"])]
            for n in na_s:
                x = na_s[n][k]
                row += ["" if x["jakosc"] != "ok" else repr(x["srednia"]), x["jakosc"]]
            f.write(",".join(row) + "\n")

    # Energia bez przebiegu: osobny zapis statusu (tylko bilans; analiza czasowa odrzucona)
    e_bez = {}
    for n in TYLKO_E:
        proby = {}
        for nazwa, fn in (("przebieg_czasowy", lambda m: luk.przebieg_czasowy(m)), ("na_siatke", lambda m: luk.na_siatke(m, siatka))):
            try:
                fn(rek[n])
                proby[nazwa] = {"odmowa": False}
            except CzasError as err:
                proby[nazwa] = {"odmowa": True, "kod": err.kod, "komunikat": str(err)}
        e_bez[n] = {"E_J": rek[n]["E_J"], "uzycie": rek[n]["uzycie"], "analiza_czasowa": proby,
                    "bilans_wobec_R1": luk.kontrola_bilansu(rek[n], rek["R1"]["E_J"]),
                    "tabela_mocy": (out / f"moc_{n}.csv").exists()}

    # Metoda błędna N1: Predictive bez prawa łuku (zwarcie bezłukowe)
    pr = rek["PR1"]["szczegoly"]
    N1 = {"metoda": "P = U_zr²/R (bez prawa łuku)", "P_W": pr["U_zr_V"] ** 2 / pr["R_Ohm"]}

    # Regresja interfejsu K00: power.energy_J na REF-BOX
    t, p = load_power_csv(ROOT / "inputs/startowe/models/REF-BOX/power.csv")
    regresja = {"REF-BOX_energy_J": energy_J(t, p, 0.0, 0.1)}

    podsum = {n: {k: (rek[n][k] if not isinstance(rek[n][k], list) or k in ("luki_s", "okno_s") else f"{len(rek[n][k])} próbek")
                  for k in rek[n]} for n in rek}
    for n in rek:
        if rek[n]["E_J"] is not None and rek[n]["P_W"] is not None:
            a, b = rek[n]["okno_s"]
            podsum[n]["P_sr_W"] = rek[n]["E_J"] / (b - a)

    res = {"run_id": run_id, "stage": "K03", "increment": "K03.3 Electrical Arc Model (T40)", "rodzaj": "TECH",
           "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)}, "wejscia_sha256": wej,
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k03_3"] + sys.argv[1:]),
           "port_luku": port, "okno_s": okno, "schemat": luk.SCHEMAT, "wyniki": podsum, "bledne": bledne,
           "energia_bez_przebiegu": e_bez,
           "luki": {n: {"luki_s": rek[n]["luki_s"], "status_E": rek[n]["status_E"], "pokrycie": rek[n]["pokrycie"],
                        "E_pokryte_J": rek[n]["E_pokryte_J"], "jakosc": rek[n]["jakosc"]} for n in REPLAY + PREDICTIVE},
           "siatka_wspolna": {"dt_s": karta["siatka_dt_s"], "przedzialy": len(siatka) - 1,
                              "jakosc": {n: {q: sum(x["jakosc"] == q for x in v) for q in ("ok", "luka", "poza_danymi")}
                                         for n, v in na_s.items()}},
           "N1": N1, "regresja": regresja}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "dostep.json").write_text(json.dumps(dostep, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    _plot(out, rek, na_s, siatka, bledne, e_bez)
    return out


def _plot(out, rek, na_s, siatka, bledne, e_bez):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(10, 11))
    x = ax[0]
    for n, st, lab in (("R1", "-", "Replay P(t) R1"), ("R2", "--", "Replay U/I R2"), ("PR1", ":", "Predictive PR1 (obwód)")):
        x.plot(np.asarray(rek[n]["t_s"]) * 1e3, rek[n]["P_W"], st, lw=2, label=f"{lab}: E = {rek[n]['E_J']:.6f} J")
    x.axhline(e_bez["E1"]["E_J"] / 0.1, color="0.6", lw=0.5)
    x.set(title="Dwie tabele mocy, jeden schemat M07-moc-v1 (t_s, P_W, E_J, tryb, port)", xlabel="t_s [ms]", ylabel="P [W]",
          ylim=(-10, 260))
    x.legend(fontsize=8, loc="lower center")
    x = ax[1]
    tc = 0.5 * (siatka[:-1] + siatka[1:]) * 1e3
    for n, mk in (("R1", "o"), ("PR1", "x"), ("R3", "s")):
        v = [np.nan if q["jakosc"] != "ok" else q["srednia"] for q in na_s[n]]
        x.plot(tc, v, mk, ms=3, label=f"{n} na siatce 1 ms")
    for g0, g1 in rek["R3"]["luki_s"]:
        x.axvspan(g0 * 1e3, g1 * 1e3, color="r", alpha=0.2, label=f"luka R3 (jawna), pokrycie {rek['R3']['pokrycie']:.2f}")
    x.set(title=f"Wspólna siatka 1 ms; R3: E okna '{rek['R3']['status_E']}', E pokryte = {rek['R3']['E_pokryte_J']:.4f} J",
          xlabel="t_s [ms]", ylabel="P̄ [W]", ylim=(150, 230))
    x.legend(fontsize=8, loc="lower right")
    x = ax[2]
    names = ["E1", "E2"] + list(bledne)
    vals = [e_bez["E1"]["E_J"], e_bez["E2"]["E_J"]] + [0] * len(bledne)
    bars = x.bar(names, vals, color=["C2", "C1"] + ["C3"] * len(bledne))
    for bb, n in zip(bars, names):
        if n in e_bez:
            bl = e_bez[n]["bilans_wobec_R1"]
            pc = e_bez[n]["analiza_czasowa"]["przebieg_czasowy"]
            lab = f"tylko bilans: {bl['status']}\n(e = {bl['e']:.1%})\nP(t): {pc.get('kod', 'PRZYJĘTE (błąd)')}"
        else:   # wykres nie może przerwać przebiegu: przyjęcie błędnego wejścia ocenia test C6
            lab = f"odrzucone\n{bledne[n]['kod']}" if bledne[n]["odmowa"] else "PRZYJĘTE (błąd)"
        x.text(bb.get_x() + bb.get_width() / 2, max(bb.get_height(), 1) + 0.5, lab, ha="center", fontsize=7)
    x.set(title="Energia bez przebiegu (E1, E2) tylko do bilansu; X1–X4: błędne wejścia Predictive odrzucone",
          ylabel="E [J]", ylim=(0, 40))
    fig.tight_layout()
    fig.savefig(out / "T40_luk.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    print(run(Path(ap.parse_args(argv).runs)))


if __name__ == "__main__":
    main()
