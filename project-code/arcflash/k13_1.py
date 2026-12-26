"""Przebieg K13.1 — wspornik sprężysty w CCX (TECH V3, T14): ugięcie końca wobec FL³/(3EI) i pierwsza częstość wobec wzoru belki;
stal z karty T38 przez M05 (eksport sprężysty), obciążenie przez tabelę F08 → M13 *CLOAD, podpory z kontrolą M13 (E_PODPORY),
CCX 2.22 w WSL (statyka i *FREQUENCY), rekord punktu, składowej i czasu przemieszczenia; X1a–X3b.

Uruchomienie:  python -X utf8 -m arcflash.k13_1 [--runs runs]
Kryteria: raporty/K13_1_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/K13_1_wzorzec.json). Pole „analityka” w wynikach
to własny rachunek kodu z kart (do wykresu i raportu kodu); test porównuje go z wzorcem niezależnym.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np

from . import karty_ccx as M13
from . import material as M05
from . import wspornik
from .k00 import ROOT, code_hash, env_versions
from .k12_2 import _J, _rel, _zapisz, sciezka
from .manifest import sha256_file

FIX = ROOT / "inputs/fixture_TECH/K13_1"
KARTA = FIX / "karta_K13_1.json"
STAL = ROOT / "inputs/fixture_TECH/T38/stal.json"
SPEC_REL = "raporty/K13_1_specyfikacja.md"
JOB = {"statyka": "stat", "czestosc": "freq"}
B1L = 1.8751040687119611


def analityka(karta: dict, E: float, rho: float) -> dict:
    """Własny rachunek kodu (Euler–Bernoulli) z kart: δ = F·L³/(3EI), f₁ = (β₁L)²/(2π)·√(EI/(ρA·L⁴)); I względem osi zginania obciążenia."""
    g, o = karta["geometria"], karta["obciazenie"]
    L, b, h = g["L_m"], g["b_m"], g["h_m"]
    I = b * h ** 3 / 12 if int(o["dof"]) == 3 else h * b ** 3 / 12
    F = float(o["znak"]) * float(o["F_N"])
    return {"I_m4": I, "delta_m": F * L ** 3 / (3 * E * I),
            "f1_Hz": B1L ** 2 / (2 * math.pi) * math.sqrt(E * b * h ** 3 / 12 / (rho * b * h * L ** 4))}


def _ccx(d: Path, rodzaj: str) -> dict:
    r = M13.uruchom_ccx(d, JOB[rodzaj])
    return {**r, "status": "OK" if r["kod"] == 0 and r["dat"] else "BLAD_SOLVERA"}


def wywolaj(wyw: dict, out: Path) -> dict:
    """Wywołanie z `wywolanie.json` (używają go też testy X i R): M05 (karta stali) → model → M13 (siły, podpory) → karty, decki [→ CCX]."""
    d = sciezka(wyw["katalog"], out)
    d.mkdir(parents=True, exist_ok=True)
    karta, kst = _J(sciezka(wyw["karta"], out)), _J(sciezka(wyw["karta_stali"], out))
    stal, braki = M05.wczytaj_stal(kst)
    if stal is None:
        return {"status": "ODMOWA", "warstwa": "M05", "kody": sorted({b["kod"] for b in braki if b["blokuje"] == "karta"}), "bledy": braki,
                "pliki": sorted(p.name for p in d.iterdir())}
    mdl = wspornik.zapisz_model(karta, d)
    inp, sily, errs, przyj = d / "siatka.inp", d / "sily.csv", [], None
    try:
        przyj = M13.przyjmij_sily(sily, inp, karta["obciazenie"]["nset"])
    except M13.KartyError as e:
        errs += e.bledy
    obc = {w["node_id"] for w in M13.czytaj_sily(sily)["wiersze"]}
    try:
        pod = M13.przyjmij_podpory(inp, karta.get("podpory"), obc)
    except M13.KartyError as e:
        errs += e.bledy
    if errs:
        return {"status": "ODMOWA", "warstwa": "M13", "kody": sorted({b["kod"] for b in errs}), "bledy": errs,
                "pliki": sorted(p.name for p in d.iterdir())}
    km = karta["material"]
    mat = M05.eksport_ccx(stal, d / "material.inp", km["nazwa_ccx"], z_plastycznoscia=km["z_plastycznoscia"])
    cl = M13.zapisz_cload(d / "obciazenie.inp", przyj)
    for r in wyw["rodzaje"]:
        (d / f"{JOB[r]}.inp").write_text(M13.deck_wspornika(r, pod, nazwa_ccx=km["nazwa_ccx"], n_postaci=karta["drgania"]["n_postaci"]),
                                         encoding="utf-8", newline="\n")
    res = {"status": "PRZYJETY", "mesh_id": mdl["mesh_id"], "n_wezlow": mdl["n_wezlow"], "n_elementow": mdl["n_elementow"],
           "zbiory": mdl["zbiory"], "material": mat, "karty": cl, "podpory": {k: v for k, v in pod.items() if k != "wezly"},
           "n_wezlow_podpor": len(pod["wezly"]), "analityka": analityka(karta, stal.E, stal.rho)}
    if not wyw.get("ccx", True):
        return res
    L = float(karta["geometria"]["L_m"])
    W = mdl["siatka"]
    xw = {n: x for n, x, _, _ in W["wezly"]}
    if "statyka" in wyw["rodzaje"]:
        c = res["ccx_statyka"] = _ccx(d, "statyka")
        if c["status"] == "OK":
            rec = M13.rekord_przemieszczenia(d / "stat.dat", inp, karta["odczyt"]["nset"], karta["odczyt"]["skladowa"], "stat.dat")
            rf = M13.czytaj_reakcje(d / "stat.dat", pod["nset"])
            Fk = [0.0, 0.0, 0.0]
            for n, dof, f in M13.czytaj_cload(d / "obciazenie.inp")["wiersze"]:
                Fk[dof - 1] += f
            osb = [b for b in M13.czytaj_przemieszczenia(d / "stat.dat", "OS") if b["postac"] is None][0]["U"]
            res["przemieszczenie"] = rec
            res["male_u"] = {"u_L": abs(rec["wartosc_m"]) / L, "u_max_L": max(abs(v) for v in rec["u_m"]) / L,
                             "granica": karta["odczyt"]["male_u_L"],
                             "spelnione": max(abs(v) for v in rec["u_m"]) / L <= karta["odczyt"]["male_u_L"]}
            res["reakcje"] = {"RF_suma_N": rf[-1]["suma"], "F_karty_N": Fk, "n_wezlow_RF": len(rf[-1]["RF"]), "czas_ccx": rf[-1]["czas"],
                              "R1": max(abs(rf[-1]["suma"][i] + Fk[i]) for i in range(3)) / max(abs(v) for v in Fk)}
            res["os_statyka"] = [{"node_id": n, "x_m": xw[n], "u_m": [float(v) for v in osb[n]]} for n in sorted(osb, key=xw.get)]
            a = res["analityka"]
            a["e_K1"] = (rec["wartosc_m"] - a["delta_m"]) / abs(a["delta_m"])
    if "czestosc" in wyw["rodzaje"]:
        c = res["ccx_czestosc"] = _ccx(d, "czestosc")
        if c["status"] == "OK":
            res["postacie"] = M13.postacie(d / "freq.dat", inp, karta["odczyt"]["nset"])
            b1 = [b for b in M13.czytaj_przemieszczenia(d / "freq.dat", "OS") if b["postac"] == 1]
            if b1:
                res["os_postac1"] = [{"node_id": n, "x_m": xw[n], "u": [float(v) for v in b1[0]["U"][n]]} for n in sorted(b1[0]["U"], key=xw.get)]
            if res["postacie"]:
                a = res["analityka"]
                a["e_K2"] = (res["postacie"][0]["f_Hz"] - a["f1_Hz"]) / a["f1_Hz"]
    res["pliki"] = sorted(p.name for p in d.iterdir())
    return res


def _zapisz_wywolanie(out: Path, d: Path, wyw: dict) -> dict:
    wyw = {"katalog": _rel(d, out), **wyw}
    _zapisz(d / "wywolanie.json", wyw)
    r = wywolaj(wyw, out)
    _zapisz(d / "wynik.json", r)
    return {"wywolanie": _rel(d / "wywolanie.json", out), **r}


def _x(out: Path, nazwa: str, zmiana_karty=None, zmiana_stali=None, rodzaje=("statyka", "czestosc")) -> dict:
    d = out / "bledne" / nazwa
    d.mkdir(parents=True, exist_ok=True)
    k, s = _J(KARTA), _J(STAL)
    pk, ps = KARTA, STAL
    if zmiana_karty:
        zmiana_karty(k)
        pk = d / "karta.json"
        _zapisz(pk, k)
    if zmiana_stali:
        zmiana_stali(s)
        ps = d / "stal.json"
        _zapisz(ps, s)
    return _zapisz_wywolanie(out, d, {"karta": _rel(pk, out), "karta_stali": _rel(ps, out), "rodzaje": list(rodzaje), "ccx": True})


def przypadki(out: Path) -> dict:
    P = _zapisz_wywolanie(out, out / "P", {"karta": _rel(KARTA, out), "karta_stali": _rel(STAL, out), "rodzaje": ["statyka", "czestosc"],
                                           "ccx": True})
    X = {
        "X1a": _x(out, "X1a", zmiana_stali=lambda s: s["E"].update(jednostka="N/mm2")),
        "X1b": _x(out, "X1b", zmiana_stali=lambda s: s["E"].update(jednostka="MPa")),
        "X2a": _x(out, "X2a", zmiana_karty=lambda k: k.update(podpory=None)),
        "X2b": _x(out, "X2b", zmiana_karty=lambda k: k["podpory"].update(dof=[1])),
        "X2c": _x(out, "X2c", zmiana_karty=lambda k: k["podpory"].update(nset="KONIEC")),
        "X3a": _x(out, "X3a", zmiana_karty=lambda k: k["obciazenie"].update(dof=2), rodzaje=("statyka",)),
        "X3b": _x(out, "X3b", zmiana_karty=lambda k: k["obciazenie"].update(dof=4), rodzaje=("statyka",)),
    }
    opis = {"X1a": "zła jednostka E: 200 N/mm2 (spoza M05)", "X1b": "zła jednostka E: 200 MPa (dozwolona, skala 10³ za mała)",
            "X2a": "brak utwierdzenia (karta bez podpór)", "X2b": "utwierdzenie tylko DOF 1", "X2c": "utwierdzenie na końcu obciążonym",
            "X3a": "obciążenie w DOF 2 zamiast 3", "X3b": "obciążenie w DOF 4"}
    for k, v in X.items():
        v["opis"] = opis[k]
    return {"P": P, "bledne": X}


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K13.1-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    wej = [KARTA, STAL, ROOT / M13.SKRYPT_CCX]
    res = {"run_id": run_id, "stage": "K13", "increment": "K13.1 wspornik sprężysty w CCX (T14: ugięcie końca, pierwsza częstość)",
           "rodzaj": "TECH", "wariant": "V3", "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in wej},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k13_1"] + sys.argv[1:])}
    res.update(przypadki(out))
    wer = set()
    for v in [res["P"], *res["bledne"].values()]:
        for k in ("ccx_statyka", "ccx_czestosc"):
            if isinstance(v.get(k), dict) and v[k].get("wersja"):
                wer.add(v[k]["wersja"])
    res["env"]["ccx"] = sorted(wer)
    res["zakres"] = ("TECH V3: wspornik C3D8I 40×2×2 (L 1 m, 0,03 × 0,02 m), stal sprężysta z karty T38 przez M05, F 100 N na końcu "
                     "(−z) przez tabelę F08 → M13 *CLOAD; CCX 2.22 statyka liniowa i *FREQUENCY. Czas statyki = czas kroku CCX (1,0), "
                     "bez czasu fizycznego. Bez plastyczności i odciążenia (T15), eksportu dwóch faz i VTU (T46), panelu.")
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
    karta, P = _J(KARTA), res["P"]
    g = karta["geometria"]
    L = g["L_m"]
    a = P.get("analityka", {})
    fig, ax = plt.subplots(1, 3, figsize=(18, 6), gridspec_kw={"width_ratios": [1.15, 1.15, 1]})
    xx = np.linspace(0, L, 301)
    if "os_statyka" in P and a:
        EI = karta["obciazenie"]["F_N"] * L ** 3 / (3 * abs(a["delta_m"]))
        w = -karta["obciazenie"]["F_N"] * xx ** 2 * (3 * L - xx) / (6 * EI)
        ax[0].plot(xx, w * 1e3, "k-", lw=1, label="wzór: w(x) = −F·x²(3L − x)/(6EI)")
        ax[0].plot([o["x_m"] for o in P["os_statyka"]], [o["u_m"][2] * 1e3 for o in P["os_statyka"]], "o", ms=4, mfc="none", color="C0",
                   label="CCX: u_z węzłów osi (y = z = 0)")
        pr = P["przemieszczenie"]
        ax[0].plot([pr["xyz_m"][0]], [pr["wartosc_m"] * 1e3], "*", ms=14, color="C3",
                   label=f"P węzeł {pr['node_id']}: u_z = {pr['wartosc_m'] * 1e3:.4f} mm (t_CCX {pr['czas_ccx']:g})")
        ax[0].set_title(f"Ugięcie: wzór δ = {a['delta_m'] * 1e3:.4f} mm, CCX {pr['wartosc_m'] * 1e3:.4f} mm, "
                        f"błąd {a.get('e_K1', float('nan')) * 100:+.2f}% (próg 2%)", fontsize=10)
    ax[0].set_xlabel("x [m]")
    ax[0].set_ylabel("u_z [mm]")
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8, loc="lower left")
    if "os_postac1" in P and P.get("postacie"):
        s = (math.cosh(B1L) + math.cos(B1L)) / (math.sinh(B1L) + math.sin(B1L))
        bx = B1L * xx / L
        phi = np.cosh(bx) - np.cos(bx) - s * (np.sinh(bx) - np.sin(bx))
        ax[1].plot(xx, phi / phi[-1], "k-", lw=1, label="wzór: postać 1 belki (znormalizowana na końcu)")
        uz = np.array([o["u"][2] for o in P["os_postac1"]])
        ax[1].plot([o["x_m"] for o in P["os_postac1"]], uz / uz[-1], "o", ms=4, mfc="none", color="C1", label="CCX: postać 1, u_z osi")
        f = P["postacie"][0]
        ax[1].set_title(f"Postać 1 ({f['skladowa_dominujaca']}): wzór f₁ = {a['f1_Hz']:.4f} Hz, CCX {f['f_Hz']:.4f} Hz, "
                        f"błąd {a.get('e_K2', float('nan')) * 100:+.2f}% (próg 3%)", fontsize=10)
    ax[1].set_xlabel("x [m]")
    ax[1].set_ylabel("u_z / u_z(L) [–]")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=8, loc="upper left")
    ax[2].axis("off")
    lin = [f"Przebieg {res['run_id']}", f"CCX: {', '.join(res['env'].get('ccx', []))}", "",
           f"Model: {P.get('mesh_id', '?')}", f"  {P.get('n_elementow')} el. C3D8I, {P.get('n_wezlow')} węzłów; podpory {P.get('n_wezlow_podpor')} węzłów DOF 1–3",
           f"  E w CCX {P.get('material', {}).get('E_Pa', float('nan')):.4g} Pa, ν {P.get('material', {}).get('nu')}, "
           f"ρ {P.get('material', {}).get('rho')} kg/m³"]
    if "reakcje" in P:
        lin.append(f"  ΣRF = {[round(v, 6) for v in P['reakcje']['RF_suma_N']]} N, bilans R1 {P['reakcje']['R1']:.1e}")
        lin.append(f"  małe u: |u_P|/L = {P['male_u']['u_L'] * 100:.3f}% (granica 1%)")
    if P.get("postacie"):
        lin.append("  postacie [Hz]: " + ", ".join(f"{p['f_Hz']:.3f} ({p['skladowa_dominujaca']})" for p in P["postacie"]))
    lin += ["", "Przypadki błędne:"]
    for k, v in res["bledne"].items():
        if v["status"] == "ODMOWA":
            s = f"ODMOWA {v['warstwa']} {','.join(v['kody'])}"
        else:
            pr, an = v.get("przemieszczenie", {}), v.get("analityka", {})
            s = (f"przyjęty, CCX: u_z(P) = {pr.get('wartosc_m', float('nan')):.4g} m (dominuje {pr.get('skladowa_dominujaca')})"
                 + (f", f₁ {v['postacie'][0]['f_Hz']:.4g} Hz" if v.get("postacie") else ""))
        lin.append(f" {k} {v['opis']}:")
        lin.append(f"     {s}")
    ax[2].text(0, 1, "\n".join(lin), va="top", ha="left", fontsize=8.6, family="DejaVu Sans")
    fig.suptitle("K13.1 (T14, TECH V3): wspornik sprężysty w CCX 2.22 — ugięcie końca i pierwsza częstość wobec wzorów belki", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "K13_1_przebieg.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()
