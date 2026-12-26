"""Przebieg K13.2 — pręt idealnie sprężysto-plastyczny, pełen cykl w CCX (TECH V3, T15 i część V3 T38): obciążenie wymuszonym
przemieszczeniem ponad σy, odciążenie do F = 0 (zdjęcie więzu), ε_res wobec max(0, ε_max − σy/E) ≤2% skali odkształcenia;
karta stali przez M05 z *PLASTIC, podparcie i cykl przez M13 (E_PODPORY, E_CYKL), CCX 2.22 w WSL (NLGEOM), stan odciążony
potwierdzony z wyników (E_NIEODCIAZONY), rekord punktu, składowej i czasu (pseudo-czas kroków CCX); G (poniżej σy), X1–X5.

Uruchomienie:  python -X utf8 -m arcflash.k13_2 [--runs runs]
Kryteria: raporty/K13_2_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/K13_2_wzorzec.json). Pole „analityka” to własny
rachunek kodu z kart (wykres, raport kodu); test porównuje go z wzorcem niezależnym.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

from . import karty_ccx as M13
from . import material as M05
from . import pret
from .k00 import ROOT, code_hash, env_versions
from .k12_2 import _J, _rel, _zapisz, sciezka
from .manifest import sha256_file

FIX = ROOT / "inputs/fixture_TECH/K13_2"
KARTA = FIX / "karta_K13_2.json"
STAL = FIX / "stal_idealna.json"
STAL_T38 = ROOT / "inputs/fixture_TECH/T38/stal.json"
SPEC_REL = "raporty/K13_2_specyfikacja.md"
JOB = "cykl"
NAGLOWEK_HIST = ("t_ccx", "krok", "przyrost", "u_x_P_m", "eps_P", "F_x_koniec_N", "F_x_podstawa_N", "sxx_sr_Pa", "sxx_min_Pa",
                 "sxx_max_Pa", "peeq_max")


def analityka(karta: dict, E: float, sigma_y: float | None) -> dict:
    """Własny rachunek kodu z kart: ε_max = u_max/L, ε_y = σy/E, ε_res = max(0, ε_max − ε_y), Δε_el = ε_max − ε_res,
    s_ε = max(ε_max, ε_y), F_skala = A₀·min(E·ε_max, σy). Bez σy (plastyczność zablokowana): s_ε = ε_max, F_skala = A₀·E·ε_max."""
    g = karta["geometria"]
    L, A0 = float(g["L_m"]), float(g["b_m"]) * float(g["h_m"])
    e_max = float(karta["cykl"][0]["u_m"]) / L
    if sigma_y is None:
        return {"L_m": L, "A0_m2": A0, "eps_max": e_max, "eps_y": None, "eps_res": None, "d_eps_el": None, "skala_eps": e_max,
                "F_skala_N": A0 * E * e_max}
    e_y = sigma_y / E
    e_res = max(0.0, e_max - e_y)
    return {"L_m": L, "A0_m2": A0, "eps_max": e_max, "eps_y": e_y, "eps_res": e_res, "d_eps_el": e_max - e_res,
            "skala_eps": max(e_max, e_y), "F_skala_N": A0 * min(E * e_max, sigma_y)}


def historia(d: Path, inp: Path, L: float, punkt: str = "PUNKT") -> tuple[list[dict], dict]:
    """Historia cyklu z cykl.dat (+ krok/przyrost z cykl.sta): u_x(P), F_x końca i podstawy, σ_xx (średnia, min, maks. po punktach
    całkowania), PEEQ maks.; ε = u_x(P)/L. Zwraca (wiersze, punkt)."""
    dat = d / f"{JOB}.dat"
    W = M13.encje.czytaj_inp(inp)
    n = W["nset"][punkt.casefold()][0]
    U = {b["czas"]: b["U"][n] for b in M13.czytaj_przemieszczenia(dat, punkt) if b["postac"] is None}
    Fk = {r["czas"]: r["suma"][0] for r in M13.czytaj_reakcje(dat, "KONIEC")}
    Fp = {r["czas"]: r["suma"][0] for r in M13.czytaj_reakcje(dat, "PODSTAWA")}
    S = {b["czas"]: b["wartosci"] for b in M13.czytaj_el(dat, "S")}
    PE = {b["czas"]: b["wartosci"] for b in M13.czytaj_el(dat, "PEEQ")}
    sta = M13.czytaj_sta(d / f"{JOB}.sta") if (d / f"{JOB}.sta").exists() else []
    out = []
    for t in U:
        kp = M13.krok_przyrost(sta, t) or {}
        sxx = [v[0] for v in S.get(t, {}).values()]
        pe = [v[0] for v in PE.get(t, {}).values()]
        out.append({"t_ccx": t, "krok": kp.get("krok"), "przyrost": kp.get("przyrost"), "u_x_P_m": U[t][0], "eps_P": U[t][0] / L,
                    "F_x_koniec_N": Fk.get(t), "F_x_podstawa_N": Fp.get(t),
                    "sxx_sr_Pa": float(np.mean(sxx)) if sxx else None, "sxx_min_Pa": min(sxx) if sxx else None,
                    "sxx_max_Pa": max(sxx) if sxx else None, "peeq_max": max(pe) if pe else None})
    return out, {"mesh_id": W["naglowek_mesh_id"], "node_id": n, "xyz_m": [float(v) for v in W["wezly"][n]]}


def _csv(path: Path, wiersze: list[dict]) -> None:
    lin = [",".join(NAGLOWEK_HIST)]
    for w in wiersze:
        lin.append(",".join("" if w[k] is None else (str(w[k]) if isinstance(w[k], int) else repr(float(w[k]))) for k in NAGLOWEK_HIST))
    path.write_text("\n".join(lin) + "\n", encoding="utf-8", newline="\n")


def rekord(w: dict, pkt: dict, stan: str) -> dict:
    """F09/K13: punkt (węzeł, xyz, mesh_id), składowa (u_x, DOF 1, m), czas (pseudo-czas całkowity CCX, krok, przyrost), stan."""
    return {**pkt, "skladowa": "u_x", "dof": 1, "jednostka": "m", "wartosc_m": w["u_x_P_m"], "czas_ccx": w["t_ccx"], "krok": w["krok"],
            "przyrost": w["przyrost"], "rodzaj_czasu": "pseudo-czas całkowity kroków CCX (krok n trwa od n−1 do n; opis kroków w 'kroki_ccx'), "
                                                         "bez czasu fizycznego",
            "stan": stan, "plik": f"{JOB}.dat"}


def wywolaj(wyw: dict, out: Path) -> dict:
    """Wywołanie z `wywolanie.json` (używają go też testy X i R): M05 (karta stali) → model → M13 (podparcie, cykl) → karty, deck [→ CCX]."""
    d = sciezka(wyw["katalog"], out)
    d.mkdir(parents=True, exist_ok=True)
    karta, kst = _J(sciezka(wyw["karta"], out)), _J(sciezka(wyw["karta_stali"], out))
    stal, braki = M05.wczytaj_stal(kst)
    if stal is None:
        return {"status": "ODMOWA", "warstwa": "M05", "kody": sorted({b["kod"] for b in braki if b["blokuje"] == "karta"}), "bledy": braki,
                "pliki": sorted(p.name for p in d.iterdir())}
    blok = [b for b in braki if b["blokuje"] == "plastycznosc"]
    mdl = pret.zapisz_model(karta, d)
    inp = d / "siatka.inp"
    try:
        przyj = M13.przyjmij_cykl(inp, karta)
    except M13.KartyError as e:
        return {"status": "ODMOWA", "warstwa": "M13", "kody": sorted({b["kod"] for b in e.bledy}), "bledy": e.bledy,
                "pliki": sorted(p.name for p in d.iterdir())}
    km = karta["material"]
    mat = M05.eksport_ccx(stal, d / "material.inp", km["nazwa_ccx"], z_plastycznoscia=True)
    mp = None if blok else M05.model_plastycznosci(stal)
    a = analityka(karta, stal.E, None if mp is None else mp["sigma_y_Pa"])
    przyj = {**przyj, "cykl": copy.deepcopy(przyj["cykl"])}
    for f in przyj["cykl"]:       # uzupełnienie 1: Δu = ułamek·(σy/E)·L z karty; bez krzywej (cykl sprężysty) cofnięcie zbędne
        if f.get("cofniecie_ulamek_eps_y") is not None and mp is not None:
            f["cofniecie_m"] = float(f["cofniecie_ulamek_eps_y"]) * mp["sigma_y_Pa"] / stal.E * a["L_m"]
    deck = M13.deck_cyklu(przyj, nazwa_ccx=km["nazwa_ccx"])
    (d / f"{JOB}.inp").write_text(deck, encoding="utf-8", newline="\n")
    kroki = [ln[len("** faza: "):] for ln in deck.splitlines() if ln.startswith("** faza: ")]
    res = {"status": "PRZYJETY", "mesh_id": mdl["mesh_id"], "n_wezlow": mdl["n_wezlow"], "n_elementow": mdl["n_elementow"],
           "zbiory": mdl["zbiory"], "material": mat, "plastycznosc": mp if mp else {"blokada": blok}, "cykl": przyj, "analityka": a,
           "kroki_ccx": [{"krok": i + 1, "t_od": float(i), "t_do": float(i + 1), "opis": k} for i, k in enumerate(kroki)]}
    if not wyw.get("ccx", True):
        return res
    c = M13.uruchom_ccx(d, JOB)
    res["ccx"] = {**c, "status": "OK" if c["kod"] == 0 and c["dat"] else "BLAD_SOLVERA"}
    H, pkt = [], {}
    if c["dat"]:
        try:
            H, pkt = historia(d, inp, a["L_m"])
        except (KeyError, ValueError, IndexError) as e:      # błąd odczytu nie wywraca przebiegu: u_res BLOCKED przez stan
            res["odczyt_blad"] = {"kod": "E_ODCZYT", "opis": repr(e)}
    _csv(d / "historia.csv", H)
    res["n_zapisow"] = len(H)
    stan = res["stan"] = M13.stan_cyklu(H, a["F_skala_N"], c["kod"])
    if H:
        i_pk = max(range(len(H)), key=lambda i: H[i]["eps_P"])
        pk, en = H[i_pk], H[-1]
        res["szczyt"] = rekord(pk, pkt, "szczyt (obciążony, sterowanie przemieszczeniem)")
        res["koniec"] = rekord(en, pkt, "po odciążeniu (F = 0)" if stan["odciazony"] else "NIEODCIĄŻONY (stan obciążony)")
        res["pomiar"] = {"eps_max": pk["eps_P"], "eps_end": en["eps_P"], "peeq_end": en["peeq_max"], "sxx_szczyt_min_Pa": pk["sxx_min_Pa"],
                         "sxx_szczyt_max_Pa": pk["sxx_max_Pa"], "F_szczyt_N": pk["F_x_koniec_N"],
                         "E_sieczny_Pa": pk["F_x_koniec_N"] / (a["A0_m2"] * pk["eps_P"]) if pk["eps_P"] else None}
    # status u_res i oceny T15 (kolejność: krzywa z karty → model plastyczności → stan odciążony)
    if blok:
        b = blok[0]
        t15 = {"status": "BLOCKED", "kod": b["kod"], "material": b["material"], "wielkosc": b["wielkosc"],
               "opis": f"{b['opis']}; wykonano cykl sprężysty (bez *PLASTIC), u(t) zapisane, u_res bez oceny"}
    elif mp["rodzaj"] != "idealna":
        t15 = {"status": "BLOCKED", "kod": "E_MODEL", "material": stal.nazwa, "wielkosc": "krzywa_plastyczna",
               "opis": f"krzywa ma {mp['n_punktow']} punkty (wzmocnienie); wzorzec T15 wymaga plastyczności idealnej — wynik CCX tylko opisowy"}
    elif not stan["odciazony"]:
        t15 = {"status": "BLOCKED", "kod": "E_NIEODCIAZONY", "material": stal.nazwa, "wielkosc": "u_res", "opis": stan["opis"]}
    else:
        t15 = {"status": "OCENIONY", "kod": None}
    if H and stan["odciazony"]:
        p = res["pomiar"]
        u = {"eps_res": p["eps_end"], "d_eps_el": p["eps_max"] - p["eps_end"], "u_res_m": H[-1]["u_x_P_m"]}
        if a["eps_res"] is not None:
            s = a["skala_eps"]
            u.update(e_K1=(u["eps_res"] - a["eps_res"]) / s, e_K2=(u["d_eps_el"] - a["d_eps_el"]) / s,
                     e_K3=None if p["peeq_end"] is None else (p["peeq_end"] - a["eps_res"]) / s)
        t15["wynik" if t15["status"] == "OCENIONY" else "wynik_opisowy"] = u
    res["T15"] = t15
    res["pliki"] = sorted(p.name for p in d.iterdir())
    return res


def _zapisz_wywolanie(out: Path, d: Path, wyw: dict) -> dict:
    wyw = {"katalog": _rel(d, out), **wyw}
    _zapisz(d / "wywolanie.json", wyw)
    r = wywolaj(wyw, out)
    _zapisz(d / "wynik.json", r)
    return {"wywolanie": _rel(d / "wywolanie.json", out), **r}


def _przypadek(out: Path, nazwa: str, zmiana_karty=None, zmiana_stali=None, stal: Path = STAL) -> dict:
    d = out / nazwa
    d.mkdir(parents=True, exist_ok=True)
    k, s = _J(KARTA), _J(stal)
    pk, ps = KARTA, stal
    if zmiana_karty:
        zmiana_karty(k)
        pk = d / "karta.json"
        _zapisz(pk, k)
    if zmiana_stali:
        zmiana_stali(s)
        ps = d / "stal.json"
        _zapisz(ps, s)
    return _zapisz_wywolanie(out, d, {"karta": _rel(pk, out), "karta_stali": _rel(ps, out), "ccx": True})


def _granica(k: dict) -> None:
    k["cykl"][0]["u_m"] = k["granica"]["u_m"]


def przypadki(out: Path) -> dict:
    P = _przypadek(out, "P")
    G = _przypadek(out, "G", zmiana_karty=_granica)
    X = {
        "X1": _przypadek(out, "bledne/X1", zmiana_stali=lambda s: s.pop("krzywa_plastyczna")),
        "X2": _przypadek(out, "bledne/X2", zmiana_stali=lambda s: s["krzywa_plastyczna"].update(
            punkty=[[q[1], q[0]] for q in s["krzywa_plastyczna"]["punkty"]])),
        "X3": _przypadek(out, "bledne/X3", zmiana_karty=lambda k: k.update(cykl=k["cykl"][:1])),
        "X4": _przypadek(out, "bledne/X4", stal=STAL_T38),
        "X5": _przypadek(out, "bledne/X5", zmiana_karty=lambda k: k["cykl"].__setitem__(1, {
            "faza": "odciazenie", "sterowanie": "przemieszczenie", "nset": "KONIEC", "dof": 1, "u_m": 0.0, "przyrost": 0.25})),
    }
    opis = {"X1": "brak krzywej plastycznej w karcie stali", "X2": "kolumny krzywej zamienione (wartości, nagłówek bez zmian)",
            "X3": "bieg urwany przed odciążeniem (karta bez fazy odciążenia)", "X4": "karta T38 ze wzmocnieniem H 1 GPa (nie idealna)",
            "X5": "odciążenie do u = 0 zamiast F = 0"}
    for k, v in X.items():
        v["opis"] = opis[k]
    return {"P": P, "G": G, "bledne": X}


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K13.2-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    wej = [KARTA, STAL, STAL_T38, ROOT / M13.SKRYPT_CCX]
    res = {"run_id": run_id, "stage": "K13", "increment": "K13.2 pręt idealnie sprężysto-plastyczny, pełen cykl w CCX (T15, T38 V3)",
           "rodzaj": "TECH", "wariant": "V3", "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in wej},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k13_2"] + sys.argv[1:])}
    res.update(przypadki(out))
    wer = {v["ccx"]["wersja"] for v in [res["P"], res["G"], *res["bledne"].values()] if isinstance(v.get("ccx"), dict) and v["ccx"].get("wersja")}
    res["env"]["ccx"] = sorted(wer)
    res["zakres"] = ("TECH V3: pręt C3D8 8×1×1 (L 0,2 m, 0,010 × 0,012 m), podparcie 3-2-1, stal idealnie sprężysto-plastyczna z karty TECH "
                     "przez M05 (*PLASTIC jeden punkt σy 250 MPa); CCX 2.22 *STATIC, NLGEOM: krok 1 u_x końca = u_max, krok 2 zdjęcie więzu "
                     "(F = 0). Czas = pseudo-czas kroków CCX. Bez dynamiki, dwóch faz z restartem numeracji i FRD → VTU (T46), ściskania, panelu.")
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    try:
        _plot(out, res)
    except Exception as e:  # wykres nie może wywrócić przebiegu — brak obrazu wykrywa test
        (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    return out


def _hist(out: Path, nazwa: str) -> dict:
    p = out / nazwa / "historia.csv"
    if not p.exists():
        return {}
    lin = p.read_text(encoding="utf-8").splitlines()
    kol = lin[0].split(",")
    w = [dict(zip(kol, ln.split(","))) for ln in lin[1:]]
    return {k: np.array([float(x[k]) if x[k] else np.nan for x in w]) for k in kol}


def _plot(out: Path, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P, G = res["P"], res["G"]
    a = P["analityka"]
    fig, ax = plt.subplots(1, 3, figsize=(19, 6.4), gridspec_kw={"width_ratios": [1.1, 1.1, 1]})
    E, sy = P["material"]["E_Pa"], P["plastycznosc"]["sigma_y_Pa"]
    em, ey, er = a["eps_max"], a["eps_y"], a["eps_res"]
    ax[0].plot(np.array([0, ey, em, er]) * 1e3, np.array([0, sy, sy, 0]) / 1e6, "k-", lw=1, label="wzorzec: idealnie sprężysto-plastyczny (P)")
    for nazwa, kol, et in (("P", "C0", "P"), ("G", "C2", "G (poniżej σy)"), ("bledne/X4", "C3", "X4 karta ze wzmocnieniem")):
        h = _hist(out, nazwa)
        if h:
            ax[0].plot(h["eps_P"] * 1e3, h["sxx_sr_Pa"] / 1e6, "o-", ms=4, mfc="none", color=kol, lw=0.8, label=f"CCX {et}: σ_xx (średnia) – ε = u_x(P)/L")
    ax[0].set_xlabel("ε = u_x(P)/L [‰]")
    ax[0].set_ylabel("σ_xx [MPa]")
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8, loc="lower center")
    ax[0].set_title(f"Cykl σ–ε: σy = {sy / 1e6:g} MPa, E = {E / 1e9:g} GPa", fontsize=10)
    for nazwa, v, kol, et in (("P", P, "C0", "P"), ("G", G, "C2", "G")):
        h = _hist(out, nazwa)
        if not h:
            continue
        ax[1].plot(h["t_ccx"], h["eps_P"] * 1e3, "o-", ms=4, mfc="none", color=kol, lw=0.8, label=f"CCX {et}: ε(t) w P")
        av = v["analityka"]
        ax[1].axhline(av["eps_res"] * 1e3, color=kol, ls="--", lw=0.8, label=f"{et}: wzorzec ε_res = {av['eps_res'] * 1e3:.4g} ‰")
        w = v.get("T15", {}).get("wynik")
        if w and "koniec" in v:
            ax[1].plot([v["koniec"]["czas_ccx"]], [w["eps_res"] * 1e3], "*", ms=13, color="C3" if et == "P" else "C1",
                       label=f"{et}: ε_res = {w['eps_res'] * 1e3:.5f} ‰ (t_CCX {v['koniec']['czas_ccx']:g}, krok {v['koniec']['krok']}, "
                             f"przyrost {v['koniec']['przyrost']}), błąd {w['e_K1'] * 100:+.3f}% skali")
    ax[1].set_xlabel("pseudo-czas CCX [–] (krok 1: obciążenie, 2: cofnięcie sprężyste, 3: zwolnienie, F = 0)")
    ax[1].set_ylabel("ε = u_x(P)/L [‰]")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=7.5, loc="center right")
    ax[1].set_title("Pozostałość trwała i powrót sprężysty (próg 2% skali odkształcenia)", fontsize=10)
    ax[2].axis("off")
    lin = [f"Przebieg {res['run_id']}", f"CCX: {', '.join(res['env'].get('ccx', []))}", "",
           f"Model: {P.get('mesh_id', '?')}", f"  {P.get('n_elementow')} el. C3D8, {P.get('n_wezlow')} węzłów, podparcie 3-2-1, NLGEOM",
           f"  E {E:.4g} Pa, ν {P['material']['nu']}, *PLASTIC σy {sy:.4g} Pa (1 punkt)"]
    for k, v in (("P", P), ("G", G)):
        w, st = v.get("T15", {}).get("wynik", {}), v.get("stan", {})
        lin.append(f" {k}: ε_max {v['pomiar']['eps_max']:.6g}, ε_res {w.get('eps_res', float('nan')):.6g} (wzór {v['analityka']['eps_res']:.6g}), "
                   f"PEEQ {v['pomiar']['peeq_end'] if v['pomiar']['peeq_end'] is not None else 0:.6g}")
        lin.append(f"     F_end {st.get('F_end_N', float('nan')):.2g} N, σ_xx szczytu {v['pomiar']['sxx_szczyt_max_Pa'] / 1e6:.6g} MPa")
    lin += ["", "Przypadki błędne:"]
    for k, v in res["bledne"].items():
        t = v.get("T15", {})
        s = f"ODMOWA {v['warstwa']} {','.join(v['kody'])}" if v["status"] == "ODMOWA" else f"T15 {t.get('status')} {t.get('kod') or ''}"
        if v.get("pomiar"):
            s += f"; ε_end {v['pomiar']['eps_end']:.4g}, σ szczytu {v['pomiar']['sxx_szczyt_max_Pa'] / 1e6:.5g} MPa"
        lin.append(f" {k} {v['opis']}:")
        lin.append(f"     {s}")
    ax[2].text(0, 1, "\n".join(lin), va="top", ha="left", fontsize=8.4, family="DejaVu Sans")
    fig.suptitle("K13.2 (T15, TECH V3): pręt idealnie sprężysto-plastyczny w CCX 2.22 — pełen cykl, ε_res = max(0, ε_max − σy/E)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "K13_2_przebieg.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()
