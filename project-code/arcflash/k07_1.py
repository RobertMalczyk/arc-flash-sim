"""Przebieg K07.1 — menedżer kalibracji M16 na syntetycznym CAL (TECH): T21 (odzysk kₚ, odmowa wspólnego strojenia parametrów
współliniowych) i T49 (start, granice, budżet 20 biegów, niezależne liczniki, ID kandydatów, freeze, odmowa dostępu TEST/HOLD).

Uruchomienie:  python -X utf8 -m arcflash.k07_1 [--runs runs]
Kryteria: raporty/K07_1_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/K07_1_wzorzec.json). Wstrzyknięcie W3 (uszkodzenie
serii kandydata po COMPLETE) istnieje tylko w tym runnerze, nie w M16.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import sys
from pathlib import Path

import scipy

from . import kalibracja as M16
from . import luk
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

FIX = ROOT / "inputs/fixture_TECH/K07_1"
KARTA = ROOT / "inputs/startowe/models/REF-BOX/case.json"
REJ_SYN = FIX / "rejestr_syn.json"
REJ_PROJ = ROOT / "zrodla/rejestr_rodzin.json"
SPEC_REL = "raporty/K07_1_specyfikacja.md"
KP_KATALOG = 0.42          # Katalog T49: definicja syntetycznego CAL; tylko linia na wykresie i okno wstrzyknięcia W3
W3_OKNO = 0.005
WEJSCIA = [FIX / "cal_syn.csv", FIX / "cal_G.csv", REJ_SYN, KARTA, KARTA.parent / "power.csv", REJ_PROJ]


def _model(prot: dict) -> M16.Model0D:
    s = prot["solver"]
    return M16.Model0D(KARTA, s["okno_s"], s["dt_wyj_s"], s["rtol"])


def _kalibracja(out: Path, wariant: str, prot: dict, exp_id: str = "SYN-CAL-1", wstrzykniecie=None, zamroz: bool = True) -> dict:
    cal = M16.wczytaj_cal(REJ_SYN, FIX, exp_id)
    m = M16.Menedzer(out / wariant, wariant, prot, cal, _model(prot), wstrzykniecie)
    w = m.kalibruj()
    w["cal"] = {k: cal[k] for k in ("exp_id", "rodzina", "rola", "plik", "sha256", "rejestr", "sha256_rejestru", "reads", "dziennik")}
    w["katalog"] = f"{wariant}"
    if zamroz:
        try:
            fr = m.zamroz(w)
            w["freeze"] = {"status": "ZAPISANY", "plik": f"{wariant}/freeze.json", "hash_freeze": fr["hash_freeze"],
                           "sha256_protokolu": fr["sha256"]["protokol"]}
        except M16.KalibracjaError as e:
            w["freeze"] = {"status": "ODMOWA", "kod": e.kod, "opis": str(e)}
    w["_m"] = m
    return w


def _wzgl(s: str, out: Path) -> str:
    """Ścieżka z audytu: wewnątrz przebiegu → '<przebieg>/rel' (niezależnie od położenia katalogu), inaczej bez zmian."""
    p = (Path(s) if Path(s).is_absolute() else ROOT / s).resolve()
    o = out.resolve()
    return "<przebieg>/" + p.relative_to(o).as_posix() if o in p.parents else s


def _w3_wstrzykniecie(rec: dict, d: Path) -> None:
    """TECH: seria kandydata z |kₚ − 0,42| ≤ 0,005 uszkodzona po COMPLETE (ostatni wiersz: p + 1 Pa)."""
    if abs(rec["theta"]["kp"] - KP_KATALOG) <= W3_OKNO:
        p = d / "serie_gaz.csv"
        L = p.read_text(encoding="utf-8").splitlines()
        c = L[-1].split(",")
        c[1] = repr(float(c[1]) + 1.0)
        L[-1] = ",".join(c)
        p.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
        rec["wstrzykniecie"] = "seria uszkodzona po COMPLETE (p + 1 Pa w ostatnim wierszu)"


def warianty(out: Path) -> dict:
    res = {}
    base = M16.protokol_bazowy(KARTA, "SYN-CAL-1")
    # W1 z audytem otwieranych plików (A)
    with luk.zapis_dostepu() as log:
        w1 = _kalibracja(out, "W1", base)
    res["A"] = {"pliki": [_wzgl(s, out) for s in log], "uwaga": "ścieżki wewnątrz przebiegu jako <przebieg>/…"}
    m1 = w1.pop("_m")
    res["W1"] = w1
    # F: druga próba zamrożenia i protokół z innym budżetem
    fsha = sha256_file(out / "W1" / "freeze.json") if (out / "W1" / "freeze.json").exists() else None
    try:
        m1.zamroz(w1)
        f2 = {"status": "ZAPISANY_DRUGI_RAZ"}
    except M16.KalibracjaError as e:
        f2 = {"status": "ODMOWA", "kod": e.kod}
    p21 = copy.deepcopy(base)
    p21["budzet_biegow"] = 21
    inny = m1.tresc_freeze(w1["wybrany"], p21) if w1.get("wybrany") else None
    res["F"] = {"druga_proba": f2, "sha256_freeze_przed": fsha,
                "sha256_freeze_po": sha256_file(out / "W1" / "freeze.json") if (out / "W1" / "freeze.json").exists() else None,
                "inny_protokol": {"budzet_biegow": 21, "sha256_protokolu": inny["sha256"]["protokol"] if inny else None,
                                  "hash_freeze": inny["hash_freeze"] if inny else None},
                "sprawdz_freeze": M16.sprawdz_freeze(out / "W1" / "freeze.json") if fsha else None}
    # W2: kₚ + f_P (współliniowe)
    p2 = copy.deepcopy(base)
    p2["parametry"] = [{"nazwa": "kp", "start": base["parametry"][0]["start"], "granice": [0.0, 1.0]},
                       {"nazwa": "f_P", "start": 1.0, "granice": [0.5, 2.0]}]
    p2["zamrozone"] = {}
    w2 = _kalibracja(out, "W2", p2)
    w2.pop("_m")
    res["W2"] = w2
    # W2k: kₚ + p₀ (kontrola: rząd pełny)
    p2k = copy.deepcopy(base)
    p2k["parametry"] = [{"nazwa": "kp", "start": base["parametry"][0]["start"], "granice": [0.0, 1.0]},
                        {"nazwa": "p0_abs_Pa", "start": 100000.0, "granice": [99000.0, 101000.0]}]
    w2k = _kalibracja(out, "W2k", p2k, zamroz=False)
    w2k.pop("_m")
    res["W2k"] = w2k
    # W3: FAIL kandydata, który wygrałby
    w3 = _kalibracja(out, "W3", base, wstrzykniecie=_w3_wstrzykniecie, zamroz=False)
    w3.pop("_m")
    res["W3"] = w3
    # B: budżet 5
    pb = copy.deepcopy(base)
    pb["budzet_biegow"] = 5
    wb = _kalibracja(out, "B", pb)
    wb.pop("_m")
    res["B"] = wb
    # G: kₚ prawdziwe poza [0, 1]
    pg = copy.deepcopy(base)
    pg["exp_id"] = "SYN-CAL-G"
    wg = _kalibracja(out, "G", pg, exp_id="SYN-CAL-G")
    wg.pop("_m")
    res["G"] = wg
    # D: próby odczytu TEST, HOLD i DEV z rejestru projektu (bramka budującego), bez magazynu
    D = {}
    for e in ("E3", "HOLD", "E2"):
        try:
            M16.wczytaj_cal(REJ_PROJ, None, e)
            D[e] = {"status": "ODCZYT"}
        except M16.KalibracjaError as x:
            D[e] = {"status": "ODMOWA", "kod": x.kod, "opis": str(x), "reads": x.szczegoly.get("reads"),
                    "dziennik": x.szczegoly.get("dziennik"), "rola": x.szczegoly.get("rola")}
    D["katalogi_kandydatow"] = 0
    res["D"] = D
    return res


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K07.1-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    res = {"run_id": run_id, "stage": "K07", "increment": "K07.1 menedżer kalibracji M16 na syntetycznym CAL (T21, T49, TECH)",
           "rodzaj": "TECH", "started": t0.isoformat(), "code_sha256": code_hash(), "env": {**env_versions(), "scipy": scipy.__version__},
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in WEJSCIA},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k07_1"] + sys.argv[1:])}
    res.update(warianty(out))
    res["zakres"] = ("TECH: menedżer kalibracji na danych syntetycznych o znanym kₚ (Katalog T49: 0,42). Nie strojenie na CAL E1; "
                     "etap K07 BLOCKED (K01, T35, T20 w pauzie). Część TEST/HOLD = odmowa bramki budującego, bez T20.")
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
    fig, ax = plt.subplots(2, 2, figsize=(14, 9.5))
    x = ax[0, 0]
    h = [q for q in res["W1"]["historia"] if q["status"] == "DOPUSZCZONY"]
    x.plot([q["theta"]["kp"] for q in h], [q["J_Pa2"] for q in h], "o", color="C0", label="kandydaci W1 (dopuszczeni)")
    for q in h:
        x.annotate(q["kandydat_id"], (q["theta"]["kp"], q["J_Pa2"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    wb = res["W1"]["wybrany"]
    if wb:
        x.plot([wb["theta"]["kp"]], [wb["J_Pa2"]], "*", color="C3", ms=14, label=f"wybrany {wb['kandydat_id']}: kₚ = {wb['theta']['kp']:.5f}")
    x.axvline(KP_KATALOG, color="k", ls=":", label="kₚ = 0,42 (definicja Katalogu T49, tylko wykres)")
    x.set(xlabel="kₚ", ylabel="J = MSE p [Pa²]", yscale="log", title="W1: funkcja celu kandydatów (z plików dopuszczonych biegów)")
    x.legend(fontsize=8)
    x.grid(alpha=0.3)
    x = ax[0, 1]
    for n, col in (("W1", "C0"), ("W3", "C1"), ("B", "C2"), ("G", "C4")):
        hh = res[n]["historia"]
        x.plot([q["n"] for q in hh], [q["theta"]["kp"] for q in hh], "-", color=col, lw=1, alpha=0.6)
        ok = [q for q in hh if q["status"] == "DOPUSZCZONY"]
        fl = [q for q in hh if q["status"] != "DOPUSZCZONY"]
        x.plot([q["n"] for q in ok], [q["theta"]["kp"] for q in ok], "o", color=col, ms=4, label=f"{n} ({len(hh)} biegów)")
        if fl:
            x.plot([q["n"] for q in fl], [q["theta"]["kp"] for q in fl], "x", color="C3", ms=8, mew=2)
    x.plot([], [], "x", color="C3", ms=8, mew=2, label="FAIL (bez J)")
    x.axhline(KP_KATALOG, color="k", ls=":")
    x.axhline(1.0, color="0.5", ls="--", lw=1)
    x.set(xlabel="numer biegu", ylabel="kₚ kandydata", title="Biegi kandydatów: W1, W3 (FAIL), B (budżet 5), G (CAL kₚ = 1,2)")
    x.legend(fontsize=8)
    x.grid(alpha=0.3)
    x = ax[1, 0]
    for i, (n, col) in enumerate((("W2", "C3"), ("W2k", "C2"))):
        cz = res[n].get("czulosc") or {}
        sw = cz.get("sigma_wzgl") or []
        x.bar([i * 3 + j for j in range(len(sw))], [max(v, 1e-18) for v in sw], color=col,
              label=f"{n}: {'+'.join(cz.get('parametry', []))}, rząd {cz.get('rzad')} → {cz.get('decyzja')}")
    x.axhline(1e-3, color="k", ls="--", label="τ = 1e-3")
    x.set(yscale="log", ylabel="σᵢ/σ₁ (kolumny normowane)", xticks=[0, 1, 3, 4], xticklabels=["σ₁", "σ₂", "σ₁", "σ₂"],
          title="T21: rząd macierzy czułości przed strojeniem wspólnym")
    x.legend(fontsize=8)
    x.grid(alpha=0.3, axis="y")
    x = ax[1, 1]
    x.axis("off")
    L = [f"run_id {res['run_id']}", ""]
    for n in ("W1", "W2", "W2k", "W3", "B", "G"):
        w = res[n]
        wb = w.get("wybrany")
        li = w["liczniki"]
        fr = w.get("freeze") or {}
        L.append(f"{n:3s} biegi {li['menedzer']:2d}/{li['budzet']:2d}  idx {li['index_START']:2d}  nfev {li['scipy_nfev']}  "
                 + (f"kₚ {wb['theta']['kp']:.5f} ({wb['kandydat_id']})" if wb else "bez wyboru")
                 + (f"  {w['blad']['kod']}" if w.get("blad") else "") + (f"  freeze {fr.get('status')} {fr.get('kod') or ''}" if fr else ""))
    L += ["", "D (bramka budującego):"] + [f"  {e}: {v['status']} {v.get('kod')} reads={v.get('reads')}" for e, v in res["D"].items()
                                          if isinstance(v, dict)]
    L += [f"F: druga próba {res['F']['druga_proba'].get('kod')}, freeze bez zmian: "
          f"{res['F']['sha256_freeze_przed'] == res['F']['sha256_freeze_po']}",
          f"A: plików otwartych w W1 {len(res['A']['pliki'])}", "", "TECH: dane syntetyczne, nie strojenie na CAL E1"]
    x.text(-0.05, 0.98, "\n".join(L), va="top", fontsize=7.4, family="monospace")
    fig.tight_layout()
    fig.savefig(out / "K07_1_przebieg.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()
