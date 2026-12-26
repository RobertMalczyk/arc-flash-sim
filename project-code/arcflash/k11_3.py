"""Przebieg K11.3 — metryka T23 w M18 (TECH): czas pierwszego przekroczenia zadanego kąta klapy (2°), |Δt_otw| wobec
max(2 ms, 2 lokalne okresy próbek) z regułą U₉₅ w ms; dane syntetyczne odcinkowo liniowe na siatkach niezgodnych (rodzina SYN-T23).

Uruchomienie:  python -X utf8 -m arcflash.k11_3 [--runs runs]
Kryteria: raporty/K11_3_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/K11_3_wzorzec.json). Zmiany wejść X istnieją tylko
w tym runnerze, w kopiach w katalogu przebiegu; oryginały inputs/fixture_TECH/K11_3/ bez zmian. Wariant S: ciśnienie i kąt w jednej
ocenie (osobne statusy T22 i T23). K1, K2: dane K11.1 i K11.2 nowym M18 (zgodność wstecz).
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import math
import shutil
import sys
from pathlib import Path

from . import ocena as M18
from .k00 import ROOT, code_hash, env_versions
from .k11_2 import _wzgl, _zapisz_json
from .manifest import sha256_file

FIX = ROOT / "inputs/fixture_TECH/K11_3"
FIX_K111 = ROOT / "inputs/fixture_TECH/K11_1"
FIX_K112 = ROOT / "inputs/fixture_TECH/K11_2"
SPEC_REL = "raporty/K11_3_specyfikacja.md"
OBS = ("O1", "O2", "O3", "O4", "O5", "O6", "O7")
METRYKI_S = {"EXP": M18.METRYKI_T22["EXP"] + M18.METRYKI_T23["EXP"], "NUM": M18.METRYKI_T22["NUM"]}
T_X2_MS = 5.0                    # X2: kamera wyzwolona późno — próbki od t' = 5 ms
X4_ZERO_DEG = 3.0                # X4: zero enkodera przesunięte o +3°


def _kopia_ref(dst: Path, rid: str, karta=None, seria=None) -> Path:
    """Kopia magazynu K11.3; karta(k) zmienia kartę rid, seria(linie) zmienia jej CSV (skrót w karcie przeliczony)."""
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


def _ocena(out: Path, nazwa: str, prog: Path, mag: Path, opis: str, metryki=M18.METRYKI_T23) -> dict:
    wyj = out / nazwa / "ocena"
    w = M18.ocen(prog, mag, wyj, metryki)
    w.pop("rekordy")
    return {"opis": opis, "wejscie": {"prognoza": _wzgl(str(prog), out), "referencje": _wzgl(str(mag), out)},
            "wyjscie": _wzgl(str(wyj), out), **w}


def _x1(k: dict) -> dict:
    k["klucz"]["prog_kata_deg"] = 3.0
    return k


def _x2_pozno(L: list[str]) -> list[str]:
    return [L[0]] + [ln for ln in L[1:] if float(ln.split(",")[0]) >= 0.01 + T_X2_MS / 1e3 - 1e-12]


def _x3(k: dict) -> dict:
    k["metryki"]["t_otw"].pop("U95_ms")
    return k


def _x4_zero(L: list[str]) -> list[str]:
    return [L[0]] + [f"{a},{float(b) + math.radians(X4_ZERO_DEG)!r}" for a, b in (ln.split(",") for ln in L[1:])]


def _x5(k: dict) -> dict:
    k["klucz"].pop("prog_kata_deg")
    return k


def warianty(out: Path) -> dict:
    res = {}
    prog, mag = FIX / "prognoza", FIX / "referencje"
    res["W"] = _ocena(out, "W", prog, mag, "prognoza kąta O1–O7 + magazyn EXP, metryka T23 (t_otw)")
    m1 = _kopia_ref(out / "X1" / "wejscie" / "referencje", "R_O1_EXP", karta=_x1)
    res["X1"] = _ocena(out, "X1", prog, m1, "R_O1_EXP: karta z progiem 3° (prognoza 2°)") | {"zmiana": {"ref_id": "R_O1_EXP", "prog_kata_deg": 3.0}}
    m2 = _kopia_ref(out / "X2" / "wejscie" / "referencje", "R_O2_EXP", seria=_x2_pozno)
    res["X2"] = _ocena(out, "X2", prog, m2, f"R_O2_EXP: kamera wyzwolona późno (próbki od t' = {T_X2_MS:g} ms)") | {
        "zmiana": {"ref_id": "R_O2_EXP", "t_min_od_zaplonu_ms": T_X2_MS}}
    m3 = _kopia_ref(out / "X3" / "wejscie" / "referencje", "R_O1_EXP", karta=_x3)
    res["X3"] = _ocena(out, "X3", prog, m3, "R_O1_EXP: karta bez U95_ms") | {"zmiana": {"ref_id": "R_O1_EXP", "pole": "metryki.t_otw.U95_ms"}}
    m4 = _kopia_ref(out / "X4" / "wejscie" / "referencje", "R_O3_EXP", seria=_x4_zero)
    res["X4"] = _ocena(out, "X4", prog, m4, f"R_O3_EXP: zero enkodera przesunięte o +{X4_ZERO_DEG:g}°") | {
        "zmiana": {"ref_id": "R_O3_EXP", "przesuniecie_deg": X4_ZERO_DEG}}
    m5 = _kopia_ref(out / "X5" / "wejscie" / "referencje", "R_O1_EXP", karta=_x5)
    res["X5"] = _ocena(out, "X5", FIX / "prognoza_X5", m5, "pakiet prognoza_X5 i karta R_O1_EXP bez prog_kata_deg (obie strony)") | {
        "zmiana": {"pakiet": "prognoza_X5", "ref_id": "R_O1_EXP", "pole": "klucz.prog_kata_deg"}}
    res["S"] = _ocena(out, "S", FIX / "prognoza_S", mag, "pakiet S: ciśnienie P1 i kąt O1, metryki T22 ∪ T23", metryki=METRYKI_S)
    res["K1"] = _ocena(out, "K1", FIX_K111 / "prognoza", FIX_K111 / "referencje", "dane K11.1, nowy M18, metryki domyślne (sam pik)",
                       metryki=None)
    res["K2"] = _ocena(out, "K2", FIX_K112 / "prognoza", FIX_K112 / "referencje", "dane K11.2, nowy M18, metryki T22",
                       metryki=M18.METRYKI_T22)
    return res


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K11.3-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    wej = sorted(p for p in FIX.rglob("*") if p.is_file())
    res = {"run_id": run_id, "stage": "K11", "increment": "K11.3 metryka T23 w M18: czas pierwszego przekroczenia kąta, max(2 ms, 2 okresy), U95 (TECH)",
           "rodzaj": "TECH", "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions(),
           "env_testu": {"scipy": importlib.metadata.version("scipy")},          # odczyt niezależny w tests/test_k11_3.py (brentq)
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in wej},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k11_3"] + sys.argv[1:])}
    res.update(warianty(out))
    res["wejscia_sha256_po"] = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sorted(q for q in FIX.rglob("*") if q.is_file())}
    res["zakres"] = ("TECH: metryka T23 M18 na jawnych danych syntetycznych (rodzina SYN-T23), odcinkowo liniowych na siatkach niezgodnych "
                     "(kamera 2 kHz, 400 kl./s, enkoder zdarzeniowy). Bez izolowanego runnera (D03 v2); U95 z karty; wiersz EXP T23 bez zmian.")
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    try:
        _plot(out, res)
    except Exception as e:  # wykres nie może wywrócić przebiegu — brak obrazu wykrywa test
        (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    return out


KOLOR = {"PASS": "#2a9d55", "FAIL": "#d1495b", "BLOCKED": "#e9a23b"}


def _theta(p: Path, t_z: float):
    """θ do wykresu: odczyt własny CSV [rad] → (t' [ms], θ [°])."""
    L = p.read_text(encoding="utf-8").splitlines()[1:]
    t, v = zip(*[(float(a), float(b)) for a, b in (x.split(",") for x in L if x.strip())])
    return [(x - t_z) * 1e3 for x in t], [math.degrees(y) for y in v]


def _f(v, n, s=1.0):  # wykres nie może się wywrócić na wyniku bez wartości
    return "—" if v is None else f"{v * s:.{n}f}"


def _rej(out: Path, res: dict, v: str) -> dict:
    p = out / res[v]["wyjscie"].replace("<przebieg>/", "") / "rejestr_porownan.jsonl"
    return {(x["obs_id"], x["metryka"]): x for x in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if x["etykieta"] == "EXP"}


def _plot(out: Path, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(21, 11.5))
    gs = fig.add_gridspec(2, 7, height_ratios=[1, 1.1], hspace=0.33, wspace=0.32)
    W = res["W"]["tabela"]
    R = _rej(out, res, "W")
    t_z = 0.01
    for i, q in enumerate(OBS):
        x = fig.add_subplot(gs[0, i])
        tp, vp = _theta(FIX / "prognoza" / f"{q}.csv", t_z)
        tr, vr = _theta(FIX / "referencje" / f"R_{q}_EXP.csv", t_z)
        x.axvspan(0, 100, color="0.93", zorder=0)
        x.axhline(2.0, color="k", ls=":", lw=1, label="próg 2°")
        x.plot(tp, vp, "-", color="C0", lw=1.5, label="prognoza (0,1 ms)")
        x.plot(tr, vr, "o", color="C1", ms=2.4, label="ref. EXP")
        r = R[(q, "t_otw")]
        for t_s, c in ((r["wart_pred"], "C0"), (r["wart_ref"], "C1")):
            if t_s is not None:
                x.axvline(t_s * 1e3, color=c, lw=1.1, ls="--")
        lw = W[q]["EXP"]
        x.set_title(f"{q}: T23 {lw['werdykt']}" + (f"\n({lw['kod']})" if lw["kod"] else ""), color=KOLOR[lw["werdykt"]], fontsize=10)
        hi = max(max(vp), max(vr))
        x.set(xlabel="t − t_zapłonu [ms]", xlim=(-12, 122) if q == "O7" else (-12, 32), ylim=(-0.05 * hi, hi * 1.45))
        x.text(0.97, 0.97, f"Δt {_f(r['blad_bezwzgl'], 3, 1e3)} ms\nlimit {_f(r['limit_ms'], 1)} ms\nh_ref {_f(r['okres_ref_ms'], 2)} ms",
               transform=x.transAxes, ha="right", va="top", fontsize=7.2, family="monospace", bbox={"fc": "white", "ec": "0.7", "alpha": 0.85})
        if i == 0:
            x.set_ylabel("θ od pozycji zamkniętej [°]")
            x.legend(fontsize=6.5, loc="center left")
        x.grid(alpha=0.3)
    # przedziały
    x = fig.add_subplot(gs[1, 0:3])
    for y, q in enumerate(OBS):
        r = R[(q, "t_otw")]
        if r["przedzial_ms"]:
            lo, hi = r["przedzial_ms"]
            x.plot([max(lo, 0), hi], [y, y], "-", color=KOLOR[r["werdykt"]], lw=8, solid_capstyle="butt")
            x.plot([r["e_ms"]], [y], "k|", ms=14, mew=2)
            x.plot([r["limit_ms"]] * 2, [y - 0.38, y + 0.38], "k-", lw=2)
        else:
            x.text(0.15, y, f"{r['kod']}", va="center", fontsize=8.5, color=KOLOR[r["werdykt"]])
    x.set(yticks=range(len(OBS)), yticklabels=[f"{q}: {W[q]['EXP']['werdykt']}" for q in OBS], xlim=(0, 7), ylim=(-0.6, len(OBS) - 0.4),
          xlabel="e = |Δt_otw| [ms], przedział [e − U₉₅; e + U₉₅] (U₉₅ 0,5 ms); pionowa kreska = limit max(2 ms, 2 okresy) danej obserwacji",
          title="W: werdykty T23 (reguła plan s. 10, D02 v1)")
    x.invert_yaxis()
    x.grid(alpha=0.3, axis="x")
    # tabela
    x = fig.add_subplot(gs[1, 3:7])
    x.axis("off")
    L = [f"run_id {res['run_id']}", "", "W (EXP, próg 2°):", "  obs  t_pred [ms]  t_ref [ms]  Δt [ms]  h_pred  h_ref  limit   T23"]
    for q in OBS:
        r = R[(q, "t_otw")]
        L.append(f"  {q}  {_f(r['wart_pred'], 4, 1e3):>10s}  {_f(r['wart_ref'], 4, 1e3):>10s}  {_f(r['blad_bezwzgl'], 4, 1e3):>7s}  "
                 f"{_f(r['okres_pred_ms'], 2):>6s}  {_f(r['okres_ref_ms'], 2):>5s}  {_f(r['limit_ms'], 1):>5s}   {r['werdykt']} {r['kod'] or ''}")
    L += ["", "Przypadki błędne / graniczne:"]
    for n, q in (("X1", "O1"), ("X2", "O2"), ("X3", "O1"), ("X4", "O3"), ("X5", "O1")):
        t = res[n]["tabela"][q]["EXP"]
        L.append(f"  {n} {res[n]['opis'][:70]}")
        L.append(f"      {q}: T23 {t['werdykt']} {t['kod'] or ''}")
    s = res["S"]["tabela"]
    L += ["", f"S (jedna ocena): P1 ciśnienie T22 {s['P1']['EXP']['werdykt']}  |  O1 kąt T23 {s['O1']['EXP']['werdykt']}  (osobne statusy)"]
    k1, k2 = res["K1"]["tabela"], res["K2"]["tabela"]
    L += ["K1 dane K11.1 (sam pik): " + ", ".join(f"{p} {k1[p]['EXP']['werdykt']}" for p in ("P1", "P2", "P3", "P4")),
          "K2 dane K11.2 (T22): " + ", ".join(f"{p} {k2[p]['EXP']['werdykt']}" for p in ("Q1", "Q2", "Q3", "Q4", "Q5")),
          "", "TECH: dane syntetyczne jawne, odcinkowo liniowe; bez izolowanego runnera (D03)"]
    x.text(-0.02, 0.99, "\n".join(L), va="top", fontsize=7.6, family="monospace")
    fig.suptitle("K11.3 (T23 TECH): pierwsze przekroczenie 2° (interpolacja liniowa), |Δt_otw| ≤ max(2 ms, 2 lokalne okresy próbek) z U₉₅; "
                 "przerywane: t_otw prognozy (niebieska) i referencji (pomarańczowa)", fontsize=11.5)
    fig.savefig(out / "K11_3_przebieg.png", dpi=105)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()
