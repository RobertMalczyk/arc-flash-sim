"""Przebieg K11.1 — rama oceny niezależnej M18 (T51 TECH): tablica werdyktów z U₉₅ (8/20/15%, limit 15%), etykieta NUM bez zmiany
statusu EXP, podmiany klucza obserwacji (sensor_id, typ ciśnienia, rodzina, czas obciążenia), zmieniona prognoza, skala, brak U₉₅,
strażnik zapisu i audyt zapisów.

Uruchomienie:  python -X utf8 -m arcflash.k11_1 [--runs runs]
Kryteria: raporty/K11_1_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/K11_1_wzorzec.json). Zmiany wejść X istnieją tylko
w tym runnerze, w kopiach w katalogu przebiegu; oryginały inputs/fixture_TECH/K11_1/ bez zmian.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import shutil
import sys
from pathlib import Path

from . import ocena as M18
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

FIX = ROOT / "inputs/fixture_TECH/K11_1"
SPEC_REL = "raporty/K11_1_specyfikacja.md"
X8_CEL = FIX / "_ocena_X8"
# X: (opis, ref_id, pole klucza, nowa wartość)
PODMIANY = {"X1": ("R_P1_EXP: sensor_id P1 → P9", "R_P1_EXP", "sensor_id", "P9"),
            "X2": ("R_P1_EXP: typ_cisnienia → nadcisnienie_wzgl_otoczenia", "R_P1_EXP", "typ_cisnienia", "nadcisnienie_wzgl_otoczenia"),
            "X3": ("R_P1_EXP: rodzina → SYN-T51-B", "R_P1_EXP", "rodzina", "SYN-T51-B"),
            "X4": ("R_P1_EXP: t_zaplonu_s → 0,005 s (czas obciążenia)", "R_P1_EXP", "t_zaplonu_s", 0.005)}

# ---------------------------------------------------------------- audyt zapisów
_AKT: list[list[str]] = []
_HOOK = [False]
_W_FLAGI = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


def _zapisz(p) -> None:
    if isinstance(p, int):
        return
    s = os.path.abspath(os.fsdecode(p))
    for log in _AKT:
        log.append(s)


def _hook(ev: str, args) -> None:
    if not _AKT:
        return
    try:
        if ev == "open":
            path, mode, flags = args
            if (mode is not None and any(c in str(mode) for c in "wax+")) or (mode is None and isinstance(flags, int) and flags & _W_FLAGI):
                _zapisz(path)
        elif ev in ("os.mkdir", "os.remove", "os.rmdir", "os.truncate"):
            _zapisz(args[0])
        elif ev in ("os.rename", "os.replace", "os.link", "os.symlink"):
            _zapisz(args[0])
            _zapisz(args[1])
        elif ev in ("shutil.copyfile", "shutil.copytree", "shutil.move"):
            _zapisz(args[1])
    except Exception:  # audyt nie może wywrócić oceny; brak wpisu wykrywa test kompletności (rejestr, tabela)
        pass


@contextlib.contextmanager
def audyt_zapisow():
    if not _HOOK[0]:
        sys.addaudithook(_hook)
        _HOOK[0] = True
    log: list[str] = []
    _AKT.append(log)
    try:
        yield log
    finally:
        _AKT.remove(log)
        log[:] = list(dict.fromkeys(log))


def _wzgl(s: str, out: Path) -> str:
    """Ścieżka przenośna: w przebiegu → '<przebieg>/rel', w projekcie → względna wobec ROOT, inaczej bezwzględna."""
    p = Path(os.path.abspath(s))
    o = Path(os.path.abspath(out))
    if p == o or o in p.parents:
        return "<przebieg>/" + p.relative_to(o).as_posix() if p != o else "<przebieg>"
    r = Path(os.path.abspath(ROOT))
    return p.relative_to(r).as_posix() if r in p.parents else p.as_posix()


# ---------------------------------------------------------------- wejścia wariantów
def _zapisz_json(p: Path, o: dict) -> None:
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(o, indent=2, ensure_ascii=False) + "\n")


def _kopia_ref(dst: Path, bez_num: bool = False, zmiana=None) -> Path:
    dst.mkdir(parents=True)
    for p in sorted((FIX / "referencje").iterdir()):
        k = json.loads(p.read_text(encoding="utf-8")) if p.suffix == ".json" else None
        if bez_num and ("_NUM" in p.stem):
            continue
        if k is not None and zmiana and k["ref_id"] == zmiana[0]:
            zmiana[1](k)
            _zapisz_json(dst / p.name, k)
        else:
            shutil.copyfile(p, dst / p.name)
    return dst


def _ocena(out: Path, nazwa: str, prog: Path, mag: Path, opis: str) -> dict:
    wyj = out / nazwa / "ocena"
    w = M18.ocen(prog, mag, wyj)
    w.pop("rekordy")
    return {"opis": opis, "wejscie": {"prognoza": _wzgl(str(prog), out), "referencje": _wzgl(str(mag), out)},
            "wyjscie": _wzgl(str(wyj), out), **w}


def warianty(out: Path) -> dict:
    res = {}
    prog, mag = FIX / "prognoza", FIX / "referencje"
    (out / "W").mkdir()
    with audyt_zapisow() as log:
        res["W"] = _ocena(out, "W", prog, mag, "prognoza zamrożona + pełny magazyn (z pułapką P1)")
    res["A"] = {"zapisy": [_wzgl(s, out) for s in log], "zakres": "<przebieg>/W/",
                "uwaga": "zdarzenia audytu: open (tryb zapisu), os.mkdir/remove/rmdir/rename/replace/link/symlink/truncate, shutil.*"}
    res["W0"] = _ocena(out, "W0", prog, _kopia_ref(out / "W0" / "wejscie" / "referencje", bez_num=True), "jak W bez referencji NUM")
    for x, (opis, rid, pole, nowa) in PODMIANY.items():
        mag_x = _kopia_ref(out / x / "wejscie" / "referencje", zmiana=(rid, lambda k, pole=pole, nowa=nowa: k["klucz"].update({pole: nowa})))
        res[x] = _ocena(out, x, prog, mag_x, opis) | {"podmiana": {"ref_id": rid, "pole": pole, "wartosc": nowa}}
    # X5: prognoza zmieniona po zamrożeniu (P1 +1 Pa w piku, t = 0,03 s)
    p5 = out / "X5" / "wejscie" / "prognoza"
    shutil.copytree(prog, p5)
    L = (p5 / "P1.csv").read_text(encoding="utf-8").splitlines()
    i = next(j for j, ln in enumerate(L) if ln.startswith("0.03,"))
    t, v = L[i].split(",")
    L[i] = f"{t},{float(v) + 1.0!r}"
    with open(p5 / "P1.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    res["X5"] = _ocena(out, "X5", p5, mag, "prognoza P1 +1 Pa w piku po zamrożeniu") | {"zmiana": {"plik": "P1.csv", "wiersz": i + 1}}
    m6 = _kopia_ref(out / "X6" / "wejscie" / "referencje", zmiana=("R_P1_EXP", lambda k: k.update(skala_min_Pa=50000.0)))
    res["X6"] = _ocena(out, "X6", prog, m6, "R_P1_EXP: skala_min_Pa = 50 000 (≥ pik)")
    m7 = _kopia_ref(out / "X7" / "wejscie" / "referencje", zmiana=("R_P2_EXP", lambda k: k.pop("U95_pp")))
    res["X7"] = _ocena(out, "X7", prog, m7, "R_P2_EXP bez U95_pp")
    try:
        M18.ocen(prog, mag, X8_CEL)
        res["X8"] = {"status": "ZAPISANO", "cel": _wzgl(str(X8_CEL), out)}
    except M18.OcenaError as e:
        res["X8"] = {"status": "ODMOWA", "kod": e.kod, "opis": str(e), "cel": _wzgl(str(X8_CEL), out)}
    res["X8"]["cel_istnieje"] = X8_CEL.exists()
    return res


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K11.1-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    wej = sorted(p for p in FIX.rglob("*") if p.is_file())
    res = {"run_id": run_id, "stage": "K11", "increment": "K11.1 rama oceny niezależnej M18: tablica werdyktów z U95 i etykieta NUM (T51, TECH)",
           "rodzaj": "TECH", "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in wej},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k11_1"] + sys.argv[1:])}
    res.update(warianty(out))
    res["wejscia_sha256_po"] = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sorted(q for q in FIX.rglob("*") if q.is_file())}
    res["zakres"] = ("TECH: logika oceny M18 na jawnych danych syntetycznych (rodzina SYN-T51). Bez izolowanego runnera powiernika "
                     "(D03 v2, T20 w pauzie); U95 jako wejście karty referencji; wiersze EXP (K11/T22, T23) bez zmian.")
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    try:
        _plot(out, res)
    except Exception as e:  # wykres nie może wywrócić przebiegu — brak obrazu wykrywa test
        (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    return out


KOLOR = {"PASS": "#2a9d55", "FAIL": "#d1495b", "BLOCKED": "#e9a23b"}


def _plot(out: Path, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(19, 6.6), gridspec_kw={"width_ratios": [1.15, 1, 1.05]})
    x = ax[0]
    prog = json.loads((FIX / "prognoza/prognoza.json").read_text(encoding="utf-8"))
    for i, o in enumerate(prog["obserwacje"]):
        t, p = M18.seria(FIX / "prognoza" / o["plik"])
        x.plot([q * 1e3 for q in t], [(v - p[0]) / 1e3 for v in p], "-", color=f"C{i}", lw=1.6, label=f"{o['obs_id']} prognoza")
    for k in sorted((FIX / "referencje").glob("*.json")):
        c = json.loads(k.read_text(encoding="utf-8"))
        t, p = M18.seria(FIX / "referencje" / c["plik"])
        i = ["P1", "P2", "P3", "P4"].index(c["klucz"]["sensor_id"])
        st = {"EXP": "o", "NUM": "s"}[c["etykieta"]]
        x.plot([q * 1e3 for q in t], [(v - p[0]) / 1e3 for v in p], st, color=f"C{i}", ms=2.4 if c["etykieta"] == "EXP" else 2.0,
               alpha=0.35 if "WABIK" in c["ref_id"] else 0.8, label=f"{c['ref_id']}" + (" (pułapka)" if "WABIK" in c["ref_id"] else ""))
    x.axvspan(0, 100, color="0.92", zorder=0)
    x.text(50, 0.5, "okno porównania 0–100 ms od zapłonu", ha="center", fontsize=8, color="0.35")
    c2 = json.loads((FIX / "referencje/R_P2_EXP.json").read_text(encoding="utf-8"))
    t2, p2 = M18.seria(FIX / "referencje" / c2["plik"])
    j = max((i for i in range(len(t2)) if t2[i] > 0.1), key=lambda i: p2[i])
    x.annotate("R_P2_EXP: punkt po oknie\n(poza metryką)", ((t2[j]) * 1e3, (p2[j] - p2[0]) / 1e3), xytext=(72, 56),
               fontsize=7.5, arrowprops={"arrowstyle": "->", "color": "C1"})
    x.set(xlabel="t od zapłonu [ms]", ylabel="Δp = p_abs − p_abs(t_zapłonu) [kPa]", ylim=(-2, 74),
          title="TECH: prognoza (linie), referencje EXP (o) i NUM (□)")
    x.legend(fontsize=6.5, ncol=3, loc="upper left")
    x.grid(alpha=0.3)
    x = ax[1]
    W = res["W"]["tabela"]
    y, lab = 0, []
    for s in ("P1", "P2", "P3", "P4"):
        for et in ("EXP", "NUM"):
            r = W[s][et]
            if r["przedzial_pp"]:
                lo, hi = r["przedzial_pp"]
                x.plot([lo, hi], [y, y], "-", color=KOLOR[r["werdykt"]], lw=7, solid_capstyle="butt")
                x.plot([r["e_pp"]], [y], "k|", ms=14, mew=2)
            else:
                x.text(0.5, y, r["kod"], va="center", fontsize=8, color=KOLOR[r["werdykt"]])
            lab.append(f"{s} {et}: {r['werdykt']}")
            y += 1
    x.axvline(15, color="k", ls="--", lw=1.2, label="limit 15% (D02 v1)")
    x.set(yticks=range(len(lab)), yticklabels=lab, xlim=(0, 25), xlabel="błąd piku Δp e [p.p.], przedział [e − U₉₅; e + U₉₅]",
          title="W: tablica werdyktów (reguła plan s. 10)")
    x.invert_yaxis()
    x.legend(fontsize=8, loc="lower right")
    x.grid(alpha=0.3, axis="x")
    x = ax[2]
    x.axis("off")
    def f(v, n):  # wykres nie może się wywrócić na wyniku bez metryki
        return "—" if v is None else f"{v:.{n}f}"

    L = [f"run_id {res['run_id']}", "", "Katalog T51: e 8 / 20 / 15%, U₉₅ 2 p.p., limit 15%"]
    for s in ("P1", "P2", "P3"):
        r = W[s]["EXP"]
        lo, hi = r["przedzial_pp"] or (None, None)
        L.append(f"  {s} EXP e {f(r['e_pp'], 6)}  [{f(lo, 3)}; {f(hi, 3)}]  → {r['werdykt']} {r['kod'] or ''}")
    L += ["", "NUM osobno (EXP bez zmian):"]
    for s in ("P3", "P4"):
        L.append(f"  {s}: NUM {W[s]['NUM']['werdykt']} e {f(W[s]['NUM']['e_pp'], 3)}; EXP {W[s]['EXP']['werdykt']} {W[s]['EXP']['kod'] or ''}")
    L += ["", "Przypadki błędne (obserwacja P1/P2 EXP):"]
    for n in ("X1", "X2", "X3", "X4", "X6"):
        r = res[n]["tabela"]["P1"]["EXP"]
        L.append(f"  {n} {res[n]['opis'][:44]:44s} → {r['werdykt']} {r['kod']}")
    L.append(f"  X5 prognoza zmieniona → {sorted({str(v[e]['kod']) for v in res['X5']['tabela'].values() for e in v})}, "
             f"połączeń {res['X5']['polaczone']}")
    L.append(f"  X7 R_P2_EXP bez U95 → {res['X7']['tabela']['P2']['EXP']['werdykt']} {res['X7']['tabela']['P2']['EXP']['kod']}")
    L.append(f"  X8 wyjście w inputs/ → {res['X8']['status']} {res['X8'].get('kod')}, katalog: {res['X8']['cel_istnieje']}")
    poza = [z for z in res["A"]["zapisy"] if not z.startswith("<przebieg>/W/")]
    L += ["", f"A: zapisów w ocenie W {len(res['A']['zapisy'])}, poza <przebieg>/W/: {len(poza)}",
          f"Połączone pary W: {res['W']['polaczone']}/{res['W']['liczba_porownan']}", "",
          "TECH: dane syntetyczne jawne; bez izolowanego runnera (D03)"]
    x.text(-0.02, 0.98, "\n".join(L), va="top", fontsize=7.6, family="monospace")
    fig.tight_layout()
    fig.savefig(out / "K11_1_przebieg.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()
