"""Przebieg K03.1 (T33 Czas i interpolacja, wejście elektryczne Replay).

Uruchomienie:  python -X utf8 -m arcflash.k03_1 [--runs runs]
Kryteria: raporty/K03_1_specyfikacja.md. Wejścia TECH: inputs/fixture_TECH/T33 (nie pomiar).
Kod nie czyta wzorca (tests/fixtures/T33_wzorzec.json) — oceniają go testy.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from . import czas
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file
from .power import PowerError, energy_J, load_power_csv

IN = ROOT / "inputs" / "fixture_TECH" / "T33"
REFBOX_POWER = ROOT / "inputs" / "startowe" / "models" / "REF-BOX" / "power.csv"
SPEC_REL = "raporty/K03_1_specyfikacja.md"
OKNO = (0.0, 0.12)
SIATKI = {"1ms": 0.001, "20ms": 0.02}
PLIKI = ["rej_A", "rej_A_luka", "rej_B", "rej_B_luka"]


def _grid(step: float, a: float, b: float) -> np.ndarray:
    n = int(round((b - a) / step))
    return a + step * np.arange(n + 1)


def _csv(path: Path, header: str, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(header + "\n")
        for r in rows:
            f.write(",".join("" if (isinstance(x, float) and np.isnan(x)) else (repr(x) if isinstance(x, float) else str(x)) for x in r) + "\n")


def _odmowa(fn) -> dict:
    try:
        return {"odmowa": False, "wynik": fn()}
    except (czas.CzasError, PowerError) as e:
        return {"odmowa": True, "kod": getattr(e, "kod", "PowerError"), "komunikat": str(e)}


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K03.1-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "wejscia").mkdir()
    wej = {}
    for n in PLIKI:
        for ext in (".csv", ".json"):
            shutil.copyfile(IN / f"{n}{ext}", out / "wejscia" / f"{n}{ext}")
            wej[f"inputs/fixture_TECH/T33/{n}{ext}"] = sha256_file(IN / f"{n}{ext}")
    S = {n: czas.wczytaj(IN / f"{n}.csv") for n in PLIKI}
    a, b = OKNO

    # Serie wyrównane do znacznika (A3) — artefakty oceniane przez testy
    for n, s in S.items():
        _csv(out / f"wyrownane_{n}.csv", f"t_s,{s.kanal}", zip(s.t_s.tolist(), s.v.tolist()))

    calki = {n: czas.calka_okna(s, a, b) for n, s in S.items()}
    siatki = {}
    for g, step in SIATKI.items():
        grid = _grid(step, a, b)
        cols = {n: czas.siatka_srednia(S[n], grid) for n in PLIKI}
        rows = []
        for i in range(len(grid) - 1):
            r = [cols["rej_A"][i]["t0_s"], cols["rej_A"][i]["t1_s"]]
            for n in PLIKI:
                r += [cols[n][i]["srednia"], cols[n][i]["jakosc"]]
            rows.append(r)
        hdr = "t0_s,t1_s," + ",".join(f"{n}_{S[n].kanal}_sr,{n}_jakosc" for n in PLIKI)
        _csv(out / f"seria_wspolna_{g}.csv", hdr, rows)
        siatki[g] = {n: {"suma_calki": float(sum(c["calka"] for c in cols[n] if c["jakosc"] == "ok")),
                         "przedzialy": len(cols[n]),
                         "ok": sum(c["jakosc"] == "ok" for c in cols[n]),
                         "luka": sum(c["jakosc"] == "luka" for c in cols[n]),
                         "poza_danymi": sum(c["jakosc"] == "poza_danymi" for c in cols[n])} for n in PLIKI}

    # A4: brak ekstrapolacji
    sA = S["rej_A"]
    ekstrap = {"okno_za_koniec": _odmowa(lambda: czas.calka_okna(sA, 0.0, 0.13)),
               "okno_przed_poczatek": _odmowa(lambda: czas.calka_okna(sA, -0.03, 0.12)),
               "siatka_do_0_13": {k: sum(c["jakosc"] == k for c in czas.siatka_srednia(sA, _grid(0.001, 0.0, 0.13)))
                                  for k in ("ok", "luka", "poza_danymi")},
               "siatka_do_0_13_wartosci_poza": [c["srednia"] for c in czas.siatka_srednia(sA, _grid(0.001, 0.0, 0.13))
                                               if c["jakosc"] == "poza_danymi" and not np.isnan(c["srednia"])]}

    # A8: regresja energy_J (K00) i odmowa dla okna z luką
    tr, pr = load_power_csv(REFBOX_POWER)
    sAl = S["rej_A_luka"]
    regresja = {"refbox_E_J": energy_J(tr, pr, 0.0, 0.1),
                "energy_J_okno_z_luka": _odmowa(lambda: energy_J(sAl.t_s, sAl.v, a, b))}

    # Przypadki błędne (celowo zła metoda) — testy muszą je odrzucić tymi samymi kryteriami
    sB = S["rej_B"]
    t_pk_A, t_pk_B = float(sA.t_s[np.argmax(sA.v)]), float(sB.t_s[np.argmax(sB.v)])
    N1 = {"metoda": "wyrównanie B do piku A (dopasowanie maksimum)", "przesuniecie_s": t_pk_A - t_pk_B}
    _csv(out / "N1_wyrownane_rej_B.csv", "t_s,dp_Pa", zip((sB.t_s + N1["przesuniecie_s"]).tolist(), sB.v.tolist()))
    inner = (sAl.t_s > a) & (sAl.t_s < b)
    tt = np.concatenate([[a], sAl.t_s[inner], [b]])
    pp = np.interp(tt, sAl.t_s, sAl.v)
    N2 = {"metoda": "luka uzupełniona interpolacją liniową", "E_J": float(np.sum(0.5 * (pp[1:] + pp[:-1]) * np.diff(tt))), "luki": []}
    g20 = _grid(0.02, a, b)
    p20 = np.interp(g20, sA.t_s, sA.v)
    N3 = {"metoda": "siatka 20 ms przez próbkowanie punktowe", "E_J": float(np.sum(0.5 * (p20[1:] + p20[:-1]) * np.diff(g20)))}

    luki = {n: {"zegar": s.zegar, "kanal": s.kanal, "luki_s": s.luki} for n, s in S.items()}
    (out / "luki.json").write_text(json.dumps(luki, indent=2, ensure_ascii=False), encoding="utf-8")

    res = {"run_id": run_id, "stage": "K03", "increment": "K03.1 Czas i interpolacja (T33)", "rodzaj": "TECH",
           "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)}, "wejscia_sha256": wej,
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k03_1"] + sys.argv[1:]),
           "okno_s": list(OKNO), "prog_luki_x_mediana": czas.PROG_LUKI,
           "serie": {n: {"zegar": s.zegar, "kanal": s.kanal, "port": s.port, "jednostka": s.jednostka,
                         "t_s_zakres": [float(s.t_s[0]), float(s.t_s[-1])], "n_probek": int(s.t_s.size)} for n, s in S.items()},
           "calki": calki, "siatki": siatki, "luki": luki, "ekstrapolacja": ekstrap, "regresja_energy_J": regresja,
           "N1": N1, "N2": N2, "N3": N3}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    _plot(out, S, siatki, N1, N2)
    return out


def _plot(out: Path, S: dict, siatki: dict, N1: dict, N2: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(10, 11))
    sA, sB, sAl = S["rej_A"], S["rej_B"], S["rej_A_luka"]
    x = ax[0]
    x.plot(sA.t_s * 1e3, sA.v, label="A: P [W] (zegar A, 10 kHz)")
    x2 = x.twinx()
    x2.plot(sB.t_s * 1e3, sB.v, "C1", label="B: Δp [Pa] (zegar B, 2,5 kHz), wyrównanie znacznikiem")
    x2.plot((sB.t_s + N1["przesuniecie_s"]) * 1e3, sB.v, "C3--", label=f"N1 (błąd): B wyrównane do piku A ({N1['przesuniecie_s']*1e3:+.1f} ms)")
    x.axvline(0, color="k", lw=0.8)
    x.set(title="Dwa zegary po przejściu na t_s (t₀ = znacznik zapłonu)", xlabel="t_s [ms]", ylabel="P [W]")
    x2.set_ylabel("Δp [Pa]")
    h1, l1 = x.get_legend_handles_labels(); h2, l2 = x2.get_legend_handles_labels()
    x.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    x = ax[1]
    x.plot(sAl.t_s * 1e3, sAl.v, ".", ms=2, label="A z luką: próbki")
    rows = czas.siatka_srednia(sAl, _grid(0.001, *OKNO))
    x.step([r["t0_s"] * 1e3 for r in rows], [r["srednia"] for r in rows], where="post", label="średnia 1 ms (pusta w luce)")
    for g0, g1 in sAl.luki:
        x.axvspan(g0 * 1e3, g1 * 1e3, color="r", alpha=0.15, label=f"luka {g0*1e3:.2f}–{g1*1e3:.2f} ms")
        x.plot([g0 * 1e3, g1 * 1e3], np.interp([g0, g1], sAl.t_s, sAl.v), "r--", label=f"N2 (błąd): interpolacja przez lukę, E = {N2['E_J']:.2f} J")
    x.set(title="Przerwa w rejestracji: luka jawna, bez uzupełniania i bez odtwarzania piku", xlabel="t_s [ms]", ylabel="P [W]")
    x.legend(fontsize=8)
    x = ax[2]
    rows = czas.siatka_srednia(sA, _grid(0.02, *OKNO))
    x.plot(sA.t_s * 1e3, sA.v, lw=0.8, label="A: próbki")
    x.step([r["t0_s"] * 1e3 for r in rows] + [rows[-1]["t1_s"] * 1e3], [r["srednia"] for r in rows] + [rows[-1]["srednia"]], where="post",
           label=f"średnia z całki 20 ms: ΣP̄Δt = {siatki['20ms']['rej_A']['suma_calki']:.3f} J")
    g = _grid(0.02, *OKNO)
    x.plot(g * 1e3, np.interp(g, sA.t_s, sA.v), "C3o--", label="N3 (błąd): próbkowanie punktowe 20 ms")
    x.set(title="Siatka wspólna 20 ms: zachowanie całki", xlabel="t_s [ms]", ylabel="P [W]")
    x.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "T33_czas.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    print(run(Path(ap.parse_args(argv).runs)))


if __name__ == "__main__":
    main()
