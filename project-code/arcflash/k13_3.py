"""Przebieg K13.3 — adapter konstrukcji M13 (TECH V3, T46): pręt z pełnym cyklem T15 w dwóch fazach (dwa biegi CCX 2.22 z *RESTART,
dynamika bezpośrednia), przekazanie stanu RF → *CLOAD, eksport FRD → VTU/PVD (ccx2paraview) z indeksem czasu, pól, jednostek i stanu
obciążenia, odczyt VTK w WSL; u_res po potwierdzonym odciążeniu i uspokojeniu wobec ε_res = max(0, ε_max − σy/E) ≤2% skali.

Uruchomienie:  python -X utf8 -m arcflash.k13_3 [--runs runs]
Kryteria: raporty/K13_3_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/K13_3_wzorzec.json). Pole „analityka” to własny
rachunek kodu z kart (wykres, raport kodu); test porównuje go z wzorcem niezależnym.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from . import eksport_frd as EKS
from . import karty_ccx as M13
from . import material as M05
from . import pret
from .k00 import ROOT, code_hash, env_versions
from .k12_2 import _J, _rel, _zapisz, sciezka
from .manifest import sha256_file

FIX = ROOT / "inputs/fixture_TECH/K13_3"
KARTA = FIX / "karta_K13_3.json"
SPEC_REL = "raporty/K13_3_specyfikacja.md"
NAGLOWEK_HIST = ("t_s", "faza", "u_x_P_m", "eps_P", "F_x_koniec_N", "F_x_podstawa_N", "sxx_sr_Pa", "peeq_max")
TOL_T_DAT_S = 1e-10            # czas bloku .dat (7 cyfr) wobec czasu klatki FRD (6 cyfr): te same wartości dziesiętne


def analityka(karta: dict, E: float, sigma_y: float) -> dict:
    """Własny rachunek kodu z kart: ε_max = u_max/L, ε_y = σy/E, ε_res = max(0, ε_max − ε_y), Δε_el, s_ε = max(ε_max, ε_y),
    s_u = u_max, F_skala = A₀·min(E·ε_max, σy)."""
    g = karta["geometria"]
    L, A0 = float(g["L_m"]), float(g["b_m"]) * float(g["h_m"])
    u_max = float(karta["fazy"][0]["kroki"][0]["u_m"])
    e_max, e_y = u_max / L, sigma_y / E
    e_res = max(0.0, e_max - e_y)
    return {"L_m": L, "A0_m2": A0, "u_max_m": u_max, "eps_max": e_max, "eps_y": e_y, "eps_res": e_res, "d_eps_el": e_max - e_res,
            "skala_eps": max(e_max, e_y), "skala_u_m": u_max, "F_skala_N": A0 * min(E * e_max, sigma_y)}


def _dopasuj(t: float, slownik: dict):
    k = min(slownik, key=lambda x: abs(x - t)) if slownik else None
    return slownik[k] if k is not None and abs(k - t) <= TOL_T_DAT_S else None


def historia(d: Path, jobs: list[tuple[int, str]], inp: Path, L: float) -> list[dict]:
    """Historia z .dat faz: u_x(P), F_x końca i podstawy (sumy RF), σ_xx (średnia po punktach całkowania), PEEQ maks.; ε = u_x(P)/L."""
    W = M13.encje.czytaj_inp(inp)
    n = W["nset"]["punkt"][0]
    out = []
    for faza, job in jobs:
        dat = d / f"{job}.dat"
        if not dat.exists():
            continue
        U = {b["czas"]: b["U"][n] for b in M13.czytaj_przemieszczenia(dat, "PUNKT") if b["postac"] is None}
        Fk = {r["czas"]: r["suma"][0] for r in M13.czytaj_reakcje(dat, "KONIEC")}
        Fp = {r["czas"]: r["suma"][0] for r in M13.czytaj_reakcje(dat, "PODSTAWA")}
        S = {b["czas"]: b["wartosci"] for b in M13.czytaj_el(dat, "S")}
        PE = {b["czas"]: b["wartosci"] for b in M13.czytaj_el(dat, "PEEQ")}
        for t in U:
            sxx = [v[0] for v in S.get(t, {}).values()]
            pe = [v[0] for v in PE.get(t, {}).values()]
            out.append({"t_s": t, "faza": faza, "u_x_P_m": U[t][0], "eps_P": U[t][0] / L, "F_x_koniec_N": Fk.get(t), "F_x_podstawa_N": Fp.get(t),
                        "sxx_sr_Pa": float(np.mean(sxx)) if sxx else None, "peeq_max": max(pe) if pe else None})
    return out


def _csv(path: Path, wiersze: list[dict]) -> None:
    lin = [",".join(NAGLOWEK_HIST)]
    for w in wiersze:
        lin.append(",".join("" if w[k] is None else (str(w[k]) if isinstance(w[k], int) else repr(float(w[k]))) for k in NAGLOWEK_HIST))
    path.write_text("\n".join(lin) + "\n", encoding="utf-8", newline="\n")


def _odmowa(warstwa: str, e: M13.KartyError, d: Path) -> dict:
    return {"status": "ODMOWA", "warstwa": warstwa, "kody": sorted({b["kod"] for b in e.bledy}), "bledy": e.bledy,
            "pliki": sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file())}


def _eksport_obcy(wyw: dict, out: Path, d: Path) -> dict:
    """X5–X7: eksport FRD innego przypadku (bez CCX) z kartą tego przypadku."""
    karta = _J(sciezka(wyw["karta"], out))
    fazy = [{"faza": f["faza"], "frd": sciezka(f["frd"], out)} for f in wyw["fazy_frd"]]
    brak = [f["frd"] for f in wyw["fazy_frd"] if not sciezka(f["frd"], out).is_file()]
    if brak:                                     # FRD przypadku źródłowego nie powstał (np. P niekompletny): brak wejścia, nie wywrócenie
        return {"status": "BRAK_WEJSCIA", "opis": f"brak pliku FRD przypadku źródłowego: {', '.join(brak)}"}
    try:
        e = EKS.eksport(fazy, karta["pola"], d)
    except M13.KartyError as ex:
        return _odmowa("M13 eksport", ex, d)
    return {"status": "EKSPORT", "n_chwil": len(e["wiersze"]), "pliki": sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file())}


def wywolaj(wyw: dict, out: Path) -> dict:
    """Wywołanie z `wywolanie.json` (używają go też testy X i R): M05 → model → M13 (fazy) → deck fazy 1 [→ CCX → przekazanie →
    deck fazy 2 → CCX] → eksport FRD → VTU/PVD + indeks → odczyt VTK → stan końcowy → T46."""
    d = sciezka(wyw["katalog"], out)
    d.mkdir(parents=True, exist_ok=True)
    if wyw.get("tryb") == "eksport":
        return _eksport_obcy(wyw, out, d)
    karta, kst = _J(sciezka(wyw["karta"], out)), _J(sciezka(wyw["karta_stali"], out))
    stal, braki = M05.wczytaj_stal(kst)
    if stal is None or [b for b in braki if b["blokuje"] == "plastycznosc"]:
        return {"status": "ODMOWA", "warstwa": "M05", "kody": sorted({b["kod"] for b in braki}), "bledy": braki}
    mdl = pret.zapisz_model(karta, d)
    inp = d / "siatka.inp"
    try:
        przyj = M13.przyjmij_fazy(inp, karta)
    except M13.KartyError as e:
        return _odmowa("M13", e, d)
    km = karta["material"]
    mat = M05.eksport_ccx(stal, d / "material.inp", km["nazwa_ccx"], z_plastycznoscia=True)
    mp = M05.model_plastycznosci(stal)
    a = analityka(karta, stal.E, mp["sigma_y_Pa"])
    cof = float(karta["fazy"][0]["kroki"][1]["cofniecie_ulamek_eps_y"]) * mp["sigma_y_Pa"] / stal.E * a["L_m"]
    (d / "faza1.inp").write_text(M13.deck_fazy1(przyj, cof, karta["pola"], nazwa_ccx=km["nazwa_ccx"]), encoding="utf-8", newline="\n")
    res = {"status": "PRZYJETY", "mesh_id": mdl["mesh_id"], "n_wezlow": mdl["n_wezlow"], "n_elementow": mdl["n_elementow"],
           "material": mat, "plastycznosc": mp, "analityka": a, "cofniecie_m": cof, "kroki_ccx": przyj["kroki"], "dt_s": przyj["dt_s"],
           "zapis_co": przyj["zapis_co"]}
    if not wyw.get("ccx", True):
        return res
    # ---- faza 1
    c1 = M13.uruchom_ccx(d, "faza1")
    kompl = [M13.kompletnosc(d, "faza1", przyj["t_konca_fazy_s"][1], c1["kod"])]
    res["ccx"] = {"faza1": c1}
    fazy = [{"faza": 1, "frd": d / "faza1.frd"}] if (d / "faza1.frd").exists() else []
    F0x = None
    # ---- przekazanie stanu i faza 2 (restart)
    if len(przyj["fazy"]) > 1:
        if kompl[0]["kompletny"]:
            t_rf, rf = M13.reakcje_konca(d / "faza1.dat", przyj["fazy"][1]["kroki"][0]["nset"])
            F0x = float(sum(v[0] for v in rf.values()))
            (d / "faza2.inp").write_text(M13.deck_fazy2(przyj, rf, t_rf, karta["pola"]), encoding="utf-8", newline="\n")
            shutil.copyfile(d / "faza1.rout", d / "faza2.rin")
            res["przekazanie"] = {"t_s": t_rf, "nset": przyj["fazy"][1]["kroki"][0]["nset"], "RF_N": {str(k): v for k, v in sorted(rf.items())},
                                  "F0_x_suma_N": F0x, "rout_sha256": sha256_file(d / "faza1.rout"), "rin_sha256": sha256_file(d / "faza2.rin")}
            c2 = M13.uruchom_ccx(d, "faza2")
            res["ccx"]["faza2"] = c2
            kompl.append(M13.kompletnosc(d, "faza2", przyj["t_konca_fazy_s"][2], c2["kod"]))
            if (d / "faza2.frd").exists():
                fazy.append({"faza": 2, "frd": d / "faza2.frd"})
        else:
            kompl.append({"job": "faza2", "kompletny": False, "kod": "E_URWANY", "przyczyny": ["faza 1 niekompletna — faza 2 nie uruchomiona"]})
    res["kompletnosc"] = kompl
    # ---- eksport FRD → VTU/PVD + indeks
    stan_fn = EKS.obciazenie_zadane(przyj, a["u_max_m"], cof, F0x)
    Wi = M13.encje.czytaj_inp(inp)
    nP = Wi["nset"]["punkt"][0]
    pkt = {"mesh_id": Wi["naglowek_mesh_id"], "node_id": nP, "xyz_m": [float(v) for v in Wi["wezly"][nP]], "skladowa": "u_x", "dof": 1,
           "jednostka": "m"}
    try:
        e = EKS.eksport(fazy, karta["pola"], d, stan_fn, opis={"mesh_id": mdl["mesh_id"], "jednostki": karta["jednostki"],
                                                              "t0": karta["czas"]["t0"], "punkt_odczytu": pkt})
    except M13.KartyError as ex:
        res["eksport"] = _odmowa("M13 eksport", ex, d)
        res["T46"] = {"konwersja": {"status": "BLOCKED", "kody": res["eksport"]["kody"]}, "mechanika": {"status": "BLOCKED", "kody": res["eksport"]["kody"]}}
        return res
    Wr = e["wiersze"]
    res["eksport"] = {"status": "EKSPORT", "n_chwil": len(Wr), "konwersja": e["konwersja"], "tablice": e["tablice"]}
    uP = EKS.u_w_punkcie(d, Wr, pkt["xyz_m"])
    L = a["L_m"]
    eps = [u[0] / L for u in uP["U"]]
    # kontrola konwersji kodu: u(P) z FRD (ta sama klatka) wobec VTU
    frd_u = [f["frd"]["klatki"][w["klatka_frd"] - 1]["DISP"][nP] for f in e["frd"] for w in Wr if w["faza"] == f["faza"]]
    e_konw = max(max(abs(x - y) for x, y in zip(a_, b_)) for a_, b_ in zip(uP["U"], frd_u)) / a["skala_u_m"]
    vtk = EKS.odczyt_vtk(d, pkt["xyz_m"])
    H = historia(d, [(1, "faza1"), (2, "faza2")], inp, L)
    _csv(d / "historia.csv", H)
    rf_pod = {}
    hp = {h["t_s"]: h["F_x_podstawa_N"] for h in H}
    for w in Wr:
        rf_pod[w["t_s"]] = _dopasuj(w["t_s"], hp)
    stan = EKS.stan_koncowy(Wr, eps, rf_pod, kompl, len(przyj["fazy"]) > 1, karta["stan_koncowy"], a["skala_eps"], a["F_skala_N"])
    i_pk = int(np.argmax(eps))
    pk = Wr[i_pk]
    pik = {**pkt, "wartosc_m": uP["U"][i_pk][0], "eps": eps[i_pk], **{k: pk[k] for k in ("t_s", "faza", "krok", "przyrost", "klatka_frd", "plik_vtu",
                                                                                          "stan_obciazenia")}}
    kon = {**pkt, "wartosc_m": uP["U"][-1][0], "eps": eps[-1], **{k: Wr[-1][k] for k in ("t_s", "faza", "krok", "przyrost", "klatka_frd", "plik_vtu",
                                                                                         "stan_obciazenia")}}
    t46m = {"status": "OCENIONA" if stan["ocenialny"] else "BLOCKED", "kody": stan["kody"], "opis": stan["opis"]}
    if stan["ocenialny"]:
        er = stan["eps_srednia_W"]
        t46m["wynik"] = {"eps_res": er, "u_res_m": er * L, "d_eps_el": eps[i_pk] - er, "e_K1": (er - a["eps_res"]) / a["skala_eps"],
                         "e_K2": ((eps[i_pk] - er) - a["d_eps_el"]) / a["skala_eps"], "okno": stan["okno"]}
    else:
        t46m["wynik_opisowy"] = {"eps_ostatnia": eps[-1], "eps_srednia_W": stan["eps_srednia_W"], "okno": stan["okno"]}
    res.update(punkt=pkt, pik=pik, koniec=kon, stan_koncowy=stan, n_zapisow_dat=len(H),
               konwersja_kodu={"id_punktu_vtu": uP["id_punktu_vtu"], "odleglosc_m": uP["odleglosc_m"], "e_max_skali_u": e_konw},
               vtk=vtk, T46={"konwersja": {"status": "OCENIONA", "n_chwil": len(Wr), "e_max_skali_u": e_konw}, "mechanika": t46m})
    idx = json.loads((d / "indeks.json").read_text(encoding="utf-8"))
    idx.update(pik=pik, stan_koncowy=stan, u_res=t46m.get("wynik"), kompletnosc=kompl, przekazanie=res.get("przekazanie"))
    (d / "indeks.json").write_text(json.dumps(idx, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    res["pliki"] = sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file() and "vtu" not in p.parts)
    return res


def _zapisz_wywolanie(out: Path, d: Path, wyw: dict) -> dict:
    wyw = {"katalog": _rel(d, out), **wyw}
    _zapisz(d / "wywolanie.json", wyw)
    r = wywolaj(wyw, out)
    _zapisz(d / "wynik.json", r)
    return {"wywolanie": _rel(d / "wywolanie.json", out), **r}


def _przypadek(out: Path, nazwa: str, zmiana_karty=None) -> dict:
    d = out / nazwa
    d.mkdir(parents=True, exist_ok=True)
    k = _J(KARTA)
    pk = KARTA
    if zmiana_karty:
        zmiana_karty(k)
        pk = d / "karta.json"
        _zapisz(pk, k)
    return _zapisz_wywolanie(out, d, {"karta": _rel(pk, out), "karta_stali": k["material"]["karta"], "ccx": True})


def _eksport_X(out: Path, nazwa: str, fazy_frd: list[tuple[int, str]], zmiana_karty=None) -> dict:
    d = out / nazwa
    d.mkdir(parents=True, exist_ok=True)
    k, pk = _J(KARTA), KARTA
    if zmiana_karty:
        zmiana_karty(k)
        pk = d / "karta.json"
        _zapisz(pk, k)
    return _zapisz_wywolanie(out, d, {"tryb": "eksport", "karta": _rel(pk, out),
                                      "fazy_frd": [{"faza": f, "frd": _rel(out / p, out)} for f, p in fazy_frd]})


def _krok2(k: dict) -> dict:
    return k["fazy"][1]["kroki"][0]


def przypadki(out: Path) -> dict:
    P = _przypadek(out, "P")
    X = {
        "X3a": _przypadek(out, "bledne/X3a", zmiana_karty=lambda k: k.update(fazy=k["fazy"][:1])),
        "X3b": _przypadek(out, "bledne/X3b", zmiana_karty=lambda k: _krok2(k).update(limit_przyrostow=150)),
        "X4": _przypadek(out, "bledne/X4", zmiana_karty=lambda k: _krok2(k).update(czas_rampy_s=k["czas"]["dt_s"])),
        "X5": _eksport_X(out, "bledne/X5", [(1, "P/faza1.frd"), (2, "P/faza1.frd")]),
        "X6": _eksport_X(out, "bledne/X6", [(2, "P/faza2.frd"), (1, "P/faza1.frd")]),
        "X7": _eksport_X(out, "bledne/X7", [(1, "P/faza1.frd"), (2, "P/faza2.frd")],
                         zmiana_karty=lambda k: next(p for p in k["pola"] if p["frd"] == "PE").update(skladowe=6)),
        "X8": _przypadek(out, "bledne/X8", zmiana_karty=lambda k: k["jednostki"].update(dlugosc="mm")),
    }
    opis = {"X3a": "bieg urwany po fazie 1 (karta bez fazy 2)", "X3b": "faza 2 urwana przez solver (limit 150 przyrostów w kroku 3)",
            "X4": "zwolnienie skokowe (czas rampy = Δt)", "X5": "chwila powtórzona (FRD fazy 1 przypadku P podany dwa razy)",
            "X6": "kolejność odwrócona (faza 2 przed fazą 1)", "X7": "złe pole: karta żąda PE jako tensora (6 składowych)",
            "X8": "zła jednostka: karta deklaruje długość w mm"}
    for k, v in X.items():
        v["opis"] = opis[k]
    return {"P": P, "bledne": X}


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K13.3-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    wej = [KARTA, ROOT / "inputs/fixture_TECH/K13_2/stal_idealna.json", ROOT / M13.SKRYPT_CCX, ROOT / EKS.SKRYPT_VTU, ROOT / EKS.SKRYPT_VTK]
    res = {"run_id": run_id, "stage": "K13", "increment": "K13.3 adapter konstrukcji M13: dwie fazy z restartem CCX, FRD → VTU/PVD z indeksem (T46)",
           "rodzaj": "TECH", "wariant": "V3", "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in wej},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k13_3"] + sys.argv[1:])}
    res.update(przypadki(out))
    wsz = [res["P"], *res["bledne"].values()]
    res["env"]["ccx"] = sorted({c["wersja"] for v in wsz for c in (v.get("ccx") or {}).values() if c.get("wersja")})
    res["env"]["ccx2paraview"] = sorted({k["wersje"] for v in wsz for k in (v.get("eksport") or {}).get("konwersja", []) if k.get("wersje")})
    vo = out / "P" / "vtk_odczyt.json"
    res["env"]["vtk_odczyt"] = json.loads(vo.read_text())["vtk"] if vo.exists() else None
    res["zakres"] = ("TECH V3: pręt C3D8 8×1×1 (L 0,2 m), stal idealnie sprężysto-plastyczna (karta K13.2) przez M05; CCX 2.22 dwa biegi z *RESTART: "
                     "faza 1 *DYNAMIC, DIRECT, NLGEOM (obciążanie u_max 2 ms, cofnięcie 0,5 ms), faza 2 zwolnienie *CLOAD = RF × rampa 2 ms i "
                     "uspokojenie do 8,5 ms; eksport ccx2paraview → przebieg.pvd + indeks; odczyt VTK. Bez tłumienia, panelu, pomiaru.")
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    try:
        _plot(out, res)
    except Exception as e:  # wykres nie może wywrócić przebiegu — brak obrazu wykrywa test
        (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    return out


def _indeks(out: Path, nazwa: str) -> list[dict]:
    p = out / nazwa / "indeks_czasu.csv"
    if not p.exists():
        return []
    lin = p.read_text(encoding="utf-8").splitlines()
    kol = lin[0].split(",")
    return [dict(zip(kol, ln.split(","))) for ln in lin[1:]]


def _plot(out: Path, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P = res["P"]
    a = P["analityka"]
    fig, ax = plt.subplots(1, 3, figsize=(20, 6.6), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    for nazwa, v, kol, et in (("P", P, "C0", "P"), ("bledne/X3b", res["bledne"]["X3b"], "C1", "X3b urwany"),
                              ("bledne/X4", res["bledne"]["X4"], "C3", "X4 skokowe zwolnienie")):
        ix = _indeks(out, nazwa)
        if not ix or "punkt" not in v:
            continue
        uP = EKS.u_w_punkcie(out / nazwa, ix, v["punkt"]["xyz_m"])
        t = np.array([float(w["t_s"]) for w in ix]) * 1e3
        ax[0].plot(t, np.array([u[0] for u in uP["U"]]) / a["L_m"] * 1e3, "-", color=kol, lw=1, label=f"{et}: ε(P) = u_x/L z VTU (przebieg.pvd)")
    for k in P["kroki_ccx"]:
        ax[0].axvline(k["t_do_s"] * 1e3, color="0.6", lw=0.6, ls=":")
    ax[0].axhline(a["eps_res"] * 1e3, color="k", ls="--", lw=0.8, label=f"wzorzec T15 ε_res = {a['eps_res'] * 1e3:.4g} ‰")
    m = P.get("T46", {}).get("mechanika", {})
    if m.get("wynik"):
        w = m["wynik"]
        ax[0].axvspan(w["okno"]["t_od_s"] * 1e3, w["okno"]["t_do_s"] * 1e3, color="C2", alpha=0.15,
                      label=f"okno W: ε_res = {w['eps_res'] * 1e3:.5f} ‰, błąd {w['e_K1'] * 100:+.3f}% skali (próg 2%)")
    pk = P.get("pik")
    if pk:
        ax[0].plot([pk["t_s"] * 1e3], [pk["eps"] * 1e3], "v", ms=9, color="C0",
                   label=f"pik: t {pk['t_s'] * 1e3:g} ms, faza {pk['faza']}, krok {pk['krok']}, przyrost {pk['przyrost']}")
    ax[0].set_xlabel("t_s od początku obciążenia [ms] (kroki: obciążanie | cofnięcie || restart: zwolnienie 2 ms + uspokojenie)")
    ax[0].set_ylabel("ε = u_x(P)/L [‰]")
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=7.5, loc="lower center")
    ax[0].set_title("Pręt T15 w dwóch fazach CCX (dynamika), odczyt z eksportu VTU", fontsize=10)
    ix = _indeks(out, "P")
    if ix:
        for f, kol in (("1", "C0"), ("2", "C1")):
            r = [w for w in ix if w["faza"] == f]
            ax[1].plot([float(w["t_s"]) * 1e3 for w in r], [int(w["przyrost"]) for w in r], "o", ms=3, color=kol, label=f"faza {f}: przyrost CCX")
            ax[1].plot([float(w["t_s"]) * 1e3 for w in r], [int(w["klatka_frd"]) for w in r], "x", ms=3, color=kol, alpha=0.6,
                       label=f"faza {f}: klatka FRD / plik VTU")
        ax[1].plot([float(w["t_s"]) * 1e3 for w in ix], [int(w["lp"]) for w in ix], "k-", lw=0.8, label="lp w indeksie (przebieg.pvd)")
    ax[1].set_xlabel("t_s [ms]")
    ax[1].set_ylabel("numer")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=7.5)
    ax[1].set_title("Restart numeracji: przyrost i klatka FRD od 1 w każdej fazie; indeks po t_s", fontsize=10)
    ax[2].axis("off")
    lin = [f"Przebieg {res['run_id']}", f"CCX: {', '.join(res['env'].get('ccx', []))}", f"ccx2paraview: {', '.join(res['env'].get('ccx2paraview', []))}",
           f"VTK (odczyt): {res['env'].get('vtk_odczyt')}", "", f"Model: {P.get('mesh_id')}"]
    if "T46" in P:
        k = P["T46"]["konwersja"]
        lin.append(f" P: {k['n_chwil']} chwil, konwersja u (kod) {k['e_max_skali_u']:.2g} skali")
        if m.get("wynik"):
            lin.append(f"    ε_res {m['wynik']['eps_res']:.7g} (wzór {a['eps_res']:.6g}), K2 {m['wynik']['e_K2'] * 100:+.3f}% skali")
        st = P["stan_koncowy"]
        lin.append(f"    rozrzut W {st['rozrzut_skali'] * 100:.3f}% skali, RF podstawy {st['RF_podstawy_srednia_N']:.3g} N")
    lin += ["", "Przypadki błędne:"]
    for k, v in res["bledne"].items():
        if v["status"] == "ODMOWA":
            s = f"ODMOWA {v['warstwa']} {','.join(v['kody'])}"
        elif "T46" in v:
            mm = v["T46"]["mechanika"]
            s = f"T46 mech. {mm['status']} {','.join(mm.get('kody', []))}; {v.get('eksport', {}).get('n_chwil')} chwil"
        else:
            s = v["status"]
        lin += [f" {k} {v['opis']}:", f"     {s}"]
    ax[2].text(0, 1, "\n".join(lin), va="top", ha="left", fontsize=8.2, family="DejaVu Sans")
    fig.suptitle("K13.3 (T46, TECH V3): adapter konstrukcji M13 — dwie fazy z restartem CCX 2.22, FRD → VTU/PVD z indeksem czasu", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "K13_3_przebieg.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()
