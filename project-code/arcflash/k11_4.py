"""Przebieg K11.4 — T22 w M18 dla czujnika względnego (TECH): Δp(t) = p(t) − p_ref(t) z osobnej serii odniesienia karty referencji,
pik, impuls i NRMSE osobno z regułą U₉₅; typ ciśnienia w kluczu wybiera definicję Δp; dane syntetyczne odcinkowo liniowe na siatkach
niezgodnych (rodzina SYN-T22R).

Uruchomienie:  python -X utf8 -m arcflash.k11_4 [--runs runs]
Kryteria: raporty/K11_4_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/K11_4_wzorzec.json). Zmiany wejść X istnieją tylko
w tym runnerze, w kopiach w katalogu przebiegu; oryginały inputs/fixture_TECH/K11_4/ bez zmian. Warianty K1–K3 oceniają dane K11.1–K11.3
nowym M18 (zgodność wstecz).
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

FIX = ROOT / "inputs/fixture_TECH/K11_4"
FIX_K111, FIX_K112, FIX_K113 = (ROOT / f"inputs/fixture_TECH/K11_{i}" for i in (1, 2, 3))
SPEC_REL = "raporty/K11_4_specyfikacja.md"
OBS = ("V1", "V2", "V3", "V4")
MET = ("pik_dp", "impuls_dp", "nrmse")
T_X1 = 0.09                      # X1: p_ref R_V1_EXP ucięta do t ≤ 0,09 s (koniec okna 0,11 s)
X4_DP = 500.0                    # X4: jedna próbka p_ref R_V3_EXP +500 Pa, karta bez zmian
TYP_X5 = "wzgledem_otoczenia"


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


def _kopia_ref(dst: Path, zmiany: dict) -> Path:
    """Kopia magazynu referencji; zmiany: {ref_id: (karta(k) | None, pref(linie) | None, przelicz_skrot)}."""
    dst.mkdir(parents=True)
    for p in sorted((FIX / "referencje").iterdir()):
        shutil.copyfile(p, dst / p.name)
    for rid, (karta, pref, przelicz) in zmiany.items():
        kp = dst / f"{rid}.json"
        k = json.loads(kp.read_text(encoding="utf-8"))
        if pref:
            sp = dst / k["plik_p_ref"]
            L = sp.read_text(encoding="utf-8").splitlines()
            with open(sp, "w", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(pref(L)) + "\n")
            if przelicz:
                k["sha256_p_ref"] = sha256_file(sp)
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
    for f in ("plik_p_ref", "sha256_p_ref", "p_ref_opis"):
        k.pop(f)
    return k


def _x3(k: dict) -> dict:
    k["klucz"]["typ_cisnienia"] = "wzrost_od_zaplonu"
    return k


def _x4_probka(L: list[str]) -> list[str]:
    """Próbka p_ref w środku rampy (t najbliższe 0,07 s) +500 Pa."""
    i = min(range(1, len(L)), key=lambda j: abs(float(L[j].split(",")[0]) - 0.07))
    a, b = L[i].split(",")
    return L[:i] + [f"{a},{float(b) + X4_DP!r}"] + L[i + 1:]


def _x5(k: dict) -> dict:
    k["klucz"]["typ_cisnienia"] = TYP_X5
    return k


def warianty(out: Path) -> dict:
    res = {}
    prog, mag = FIX / "prognoza", FIX / "referencje"
    res["W"] = _ocena(out, "W", prog, mag, "prognoza V1–V4 + magazyn EXP/NUM z pułapką F13, metryki T22 (EXP: pik, impuls, NRMSE; NUM: pik)")
    m1 = _kopia_ref(out / "X1" / "wejscie" / "referencje", {"R_V1_EXP": (None, _x1_utnij, True)})
    res["X1"] = _ocena(out, "X1", prog, m1, f"p_ref R_V1_EXP ucięta do t ≤ {T_X1} s (okno do 0,11 s; skrót przeliczony)") | {
        "zmiana": {"ref_id": "R_V1_EXP", "plik": "R_V1_EXP_pref.csv", "t_max_s": T_X1}}
    m2 = _kopia_ref(out / "X2" / "wejscie" / "referencje", {"R_V1_EXP": (_x2, None, False)})
    res["X2"] = _ocena(out, "X2", prog, m2, "karta R_V1_EXP bez plik_p_ref i sha256_p_ref") | {
        "zmiana": {"ref_id": "R_V1_EXP", "pola": ["plik_p_ref", "sha256_p_ref", "p_ref_opis"]}}
    m3 = _kopia_ref(out / "X3" / "wejscie" / "referencje", {"R_V2_EXP": (_x3, None, False)})
    res["X3"] = _ocena(out, "X3", prog, m3, "karta R_V2_EXP z typ_cisnienia = wzrost_od_zaplonu") | {
        "zmiana": {"ref_id": "R_V2_EXP", "pole": "klucz.typ_cisnienia", "wartosc": "wzrost_od_zaplonu"}}
    m4 = _kopia_ref(out / "X4" / "wejscie" / "referencje", {"R_V3_EXP": (None, _x4_probka, False)})
    res["X4"] = _ocena(out, "X4", prog, m4, f"p_ref R_V3_EXP: jedna próbka +{X4_DP:g} Pa, karta bez zmian") | {
        "zmiana": {"ref_id": "R_V3_EXP", "plik": "R_V3_EXP_pref.csv", "dp_Pa": X4_DP}}
    m5 = _kopia_ref(out / "X5" / "wejscie" / "referencje", {"R_V1_EXP": (_x5, None, False), "R_V1_NUM": (_x5, None, False)})
    res["X5"] = _ocena(out, "X5", FIX / "prognoza_X5", m5, f"pakiet prognoza_X5 (zamrożony): V1 z typem {TYP_X5}; karty V1 z tym samym typem") | {
        "zmiana": {"pakiet": "prognoza_X5", "obs_id": "V1", "typ_cisnienia": TYP_X5, "karty": ["R_V1_EXP", "R_V1_NUM"]}}
    res["K1"] = _ocena(out, "K1", FIX_K111 / "prognoza", FIX_K111 / "referencje", "dane K11.1, nowy M18, metryki domyślne (sam pik)",
                       metryki=None)
    res["K2"] = _ocena(out, "K2", FIX_K112 / "prognoza", FIX_K112 / "referencje", "dane K11.2, nowy M18, metryki T22")
    res["K3"] = _ocena(out, "K3", FIX_K113 / "prognoza", FIX_K113 / "referencje", "dane K11.3 (W), nowy M18, metryki T23",
                       metryki=M18.METRYKI_T23)
    return res


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K11.4-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    wej = sorted(p for p in FIX.rglob("*") if p.is_file())
    res = {"run_id": run_id, "stage": "K11", "increment": "K11.4 T22 w M18 dla czujnika względnego: Δp = p − p_ref(t) z osobnej serii (TECH)",
           "rodzaj": "TECH", "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in wej},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k11_4"] + sys.argv[1:])}
    res.update(warianty(out))
    res["wejscia_sha256_po"] = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sorted(q for q in FIX.rglob("*") if q.is_file())}
    res["zakres"] = ("TECH: definicja Δp czujnika względnego w M18 na jawnych danych syntetycznych (rodzina SYN-T22R), odcinkowo liniowych "
                     "na siatkach niezgodnych; p_ref z karty referencji. Bez izolowanego runnera (D03 v2); U95 i skala z karty; wiersze EXP T22 bez zmian.")
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    try:
        _plot(out, res)
    except Exception as e:  # wykres nie może wywrócić przebiegu — brak obrazu wykrywa test
        (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    return out


KOLOR = {"PASS": "#2a9d55", "FAIL": "#d1495b", "BLOCKED": "#e9a23b"}
NAZWA = {"pik_dp": "pik", "impuls_dp": "impuls", "nrmse": "NRMSE"}


def _csv(p: Path):
    L = p.read_text(encoding="utf-8").splitlines()
    return L[0], [tuple(float(x) for x in l.split(",")) for l in L[1:] if l.strip()]


def _interp(T, V, x):
    for (t0, v0), (t1, v1) in zip(zip(T, V), zip(T[1:], V[1:])):
        if t0 <= x <= t1:
            return v0 + (v1 - v0) * (x - t0) / (t1 - t0)
    return V[0] if x < T[0] else V[-1]


def _dp_wykres(p: Path, pref: Path | None, t_z: float):
    """Δp do wykresu, odczyt własny CSV: p_rel bez zmian; p_abs minus p_ref (suma siatek) albo minus p(t_zapłonu) przy braku p_ref."""
    nag, d = _csv(p)
    t, v = [x for x, _ in d], [y for _, y in d]
    if nag.endswith("p_rel_Pa"):
        return [(x - t_z) * 1e3 for x in t], v
    if pref is None:
        i0 = min(range(len(t)), key=lambda i: abs(t[i] - t_z))
        return [(x - t_z) * 1e3 for x in t], [y - v[i0] for y in v]
    _, r = _csv(pref)
    tr, vr = [x for x, _ in r], [y for _, y in r]
    tu = sorted(set(t) | {x for x in tr if t[0] <= x <= t[-1]})
    return [(x - t_z) * 1e3 for x in tu], [_interp(t, v, x) - _interp(tr, vr, x) for x in tu]


def _f(v, n, s=1.0):  # wykres nie może się wywrócić na wyniku bez wartości
    return "—" if v is None else f"{v * s:.{n}f}"


def _plot(out: Path, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(20, 11.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.1], hspace=0.3, wspace=0.25)
    W = res["W"]["tabela"]
    t_z, R = 0.01, FIX / "referencje"
    for i, q in enumerate(OBS):
        x = fig.add_subplot(gs[0, i])
        k = json.loads((R / f"R_{q}_EXP.json").read_text(encoding="utf-8"))
        pref = R / k["plik_p_ref"] if k.get("plik_p_ref") else None
        tp, dp = _dp_wykres(FIX / "prognoza" / f"{q}.csv", pref, t_z)
        tr, dr = _dp_wykres(R / k["plik"], pref, t_z)
        x.axvspan(0, 100, color="0.93", zorder=0)
        x.plot(tp, [v / 1e3 for v in dp], "-", color="C0", lw=1.5, label="Δp prognozy")
        x.plot(tr, [v / 1e3 for v in dr], "o", color="C1", ms=2.2, label="Δp ref. EXP")
        yp = [0.0]
        if pref is not None:
            _, r = _csv(pref)
            pb = r[0][1]
            yp = [(b - pb) / 1e3 for _, b in r]
            x.plot([(a - t_z) * 1e3 for a, _ in r], yp, "--", color="C4", lw=1.1, label="p_ref − p_ref(0) (oś ta sama)")
        lw = W[q]["EXP"]
        x.set_title(f"{q} ({k['klucz']['typ_cisnienia']}): T22 {lw['werdykt']}", color=KOLOR[lw["werdykt"]], fontsize=10.5)
        m = lw["metryki"]
        x.text(0.98, 0.97, "\n".join(f"{NAZWA[a]}: e {_f(m[a]['e_pp'], 2)}  {m[a]['werdykt']}" for a in MET), transform=x.transAxes,
               ha="right", va="top", fontsize=7.6, family="monospace", bbox={"fc": "white", "ec": "0.7", "alpha": 0.85})
        x.set(xlabel="t − t_zapłonu [ms]", xlim=(-5, 122))
        lo_y, hi_y = min(min(dp) / 1e3, min(dr) / 1e3, min(yp)), max(max(dp), max(dr)) / 1e3
        x.set_ylim(min(lo_y, -1) - 0.06 * (hi_y - lo_y), hi_y + 0.45 * (hi_y - lo_y))
        if q == "V2":
            ax2 = x.inset_axes([0.42, 0.25, 0.3, 0.3])
            ax2.plot(tp, [v / 1e3 for v in dp], "-", color="C0", lw=1.2)
            ax2.plot(tr, [v / 1e3 for v in dr], "o", color="C1", ms=2.5)
            ax2.set(xlim=(19.5, 21.5), ylim=(36, 52))
            ax2.tick_params(labelsize=6.5)
            ax2.set_title("20–21 ms: węzeł p_ref", fontsize=7)
        if i == 0:
            x.set_ylabel("Δp [kPa]")
            x.legend(fontsize=6.8, loc="upper left")
        x.grid(alpha=0.3)
    x = fig.add_subplot(gs[1, 0:2])
    y, lab = 0, []
    for q in OBS:
        for a in MET:
            r = W[q]["EXP"]["metryki"][a]
            if r["przedzial_pp"]:
                lo, hi = r["przedzial_pp"]
                x.plot([max(lo, 0), hi], [y, y], "-", color=KOLOR[r["werdykt"]], lw=7, solid_capstyle="butt")
                x.plot([r["e_pp"]], [y], "k|", ms=13, mew=2)
            else:
                x.text(0.3, y, str(r["kod"]), va="center", fontsize=8, color=KOLOR[r["werdykt"]])
            lab.append(f"{q} EXP {NAZWA[a]}: {r['werdykt']}")
            y += 1
    r = W["V1"]["NUM"]["metryki"]["pik_dp"]
    lo, hi = r["przedzial_pp"] or (0, 0)
    x.plot([lo, hi], [y, y], "-", color=KOLOR[r["werdykt"]], lw=7, solid_capstyle="butt")
    x.plot([r["e_pp"] or 0], [y], "k|", ms=13, mew=2)
    lab.append(f"V1 NUM pik: {r['werdykt']}")
    x.axvline(15, color="k", ls="--", lw=1.2, label="limit 15% (D02 v1)")
    x.set(yticks=range(len(lab)), yticklabels=lab, xlim=(0, 27), xlabel="e [p.p.], przedział [e − U₉₅; e + U₉₅] (U₉₅ 2 p.p.)",
          title="W: werdykty metryk T22 (reguła plan s. 10)")
    x.tick_params(axis="y", labelsize=7.5)
    x.invert_yaxis()
    x.legend(fontsize=8, loc="lower right")
    x.grid(alpha=0.3, axis="x")
    x = fig.add_subplot(gs[1, 2:4])
    x.axis("off")
    rej = [json.loads(l) for l in (out / "W" / "ocena" / "rejestr_porownan.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dfn = {w["obs_id"]: w["definicja_dp"] for w in rej if w["etykieta"] == "EXP" and w["metryka"] == "pik_dp"}
    L = [f"run_id {res['run_id']}", "", "Błąd bezwzględny (W, EXP) i definicja Δp (prognoza | referencja):",
         "  obs   Δpik [kPa]   ΔI [Pa·s]   RMSE [Pa]   T22"]
    for q in OBS:
        m = W[q]["EXP"]["metryki"]
        L.append(f"  {q}   {_f(m['pik_dp']['blad_bezwzgl'], 3, 1e-3):>9s}   {_f(m['impuls_dp']['blad_bezwzgl'], 3):>9s}   "
                 f"{_f(m['nrmse']['blad_bezwzgl'], 1):>9s}   {W[q]['EXP']['werdykt']}")
        d = dfn.get(q) or {}
        L.append(f"        Δp: {d.get('prognoza')} | {d.get('referencja')}")
    L += ["", "Przypadki błędne / graniczne (EXP, metryki pik/impuls/NRMSE):"]
    for n, q in (("X1", "V1"), ("X2", "V1"), ("X3", "V2"), ("X4", "V3"), ("X5", "V1")):
        t = res[n]["tabela"][q]["EXP"]
        kody = sorted({str(t["metryki"][a]["kod"]) for a in MET})
        L.append(f"  {n} {res[n]['opis'][:84]}")
        L.append(f"      {q}: {t['werdykt']} {'+'.join(kody)}")
    K = {v: res[v]["tabela"] for v in ("K1", "K2", "K3")}
    L += ["", "K1 (K11.1, pik): " + ", ".join(f"{s} {K['K1'][s]['EXP']['werdykt']}" for s in ("P1", "P2", "P3", "P4")),
          "K2 (K11.2, T22): " + ", ".join(f"{s} {K['K2'][s]['EXP']['werdykt']}" for s in ("Q1", "Q2", "Q3", "Q4", "Q5")),
          "K3 (K11.3, T23): " + ", ".join(f"{s} {K['K3'][s]['EXP']['werdykt'][0]}" for s in sorted(K["K3"])),
          "", "TECH: dane syntetyczne jawne, odcinkowo liniowe; p_ref z karty referencji; bez izolowanego runnera (D03)"]
    x.text(-0.02, 0.99, "\n".join(L), va="top", fontsize=7.6, family="monospace")
    fig.suptitle("K11.4 (T22 TECH, czujnik względny): Δp(t) = p(t) − p_ref(t), pik, impuls i NRMSE w oknie 0–100 ms od zapłonu", fontsize=12)
    fig.savefig(out / "K11_4_przebieg.png", dpi=105)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()
