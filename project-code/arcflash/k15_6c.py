"""Przebieg K15.6c — panel przypadku C5 „bliżej NIST” w CalculiX: dynamika NLGEOM z materiałem idealnie sprężysto-plastycznym (T13, T45, T46).

Uruchomienie:  python -X utf8 -m arcflash.k15_6c --ocena RUN_ID [--run-id ID]
Kryteria: raporty/K15_6c_specyfikacja.md. Obciążenie, siatka, wzorce i oceny przez odebrane funkcje K15.4a (panel V3) z kartą C5; nowe są:
złożenie wejść z przebiegów C5, *PLASTIC, zapis PEEQ, kontrole P1 i P2 oraz obraz. Komentarze w plikach .inp pochodzą z K15.4a.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import sys
from pathlib import Path

import numpy as np

from . import eksport_frd as EKS
from . import encje
from . import k15_4a as A4
from . import k15_6a2 as G
from . import karty_ccx as M13
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

KARTA_REL = G.D + "fea.json"
SPEC_REL = "raporty/K15_6c_specyfikacja.md"
UZUP_REL = "raporty/K15_6c_specyfikacja_uzupelnienie_1.md"
ETYKIETA = G.ETYKIETA
MESH_V3 = "V3-DEMO:FEA_panel_h0025"                  # przedrostek mesh_id panelu V3 (X2)
TOL_RE = 1e-3
UZUP2_REL = G.UZUP_REL                                # siatka S2, krok 5 µs (D-C5-SIATKA)
POLA = A4.POLA_KARTY + [{"frd": "PE", "skladowe": 1}]
STATUSY = {"siatka": ("ODEBRANY",), "bieg": ("ODEBRANY_TECH",), "ocena": ("ODEBRANY",)}
_status, _json, _wjson, _index = A4._status, A4._json, A4._wjson, A4._index


class K156cError(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


# ======================= wejścia (S1) =======================
def zloz(root: Path, ocena_run: str, out: Path) -> tuple[dict, dict]:
    """Karta C5 w układzie karty B4, którą czytają funkcje K15.4a, i kontrola S1: SHA plików przebiegów C5 oraz statusy w INDEX."""
    root = Path(root)
    k = _json(root / KARTA_REL)
    ro = _json(root / "runs" / ocena_run / "results.json")
    rb = _json(root / "runs" / ro["bieg_run"] / "results.json")
    rs = _json(root / "runs" / rb["siatka_run"] / "results.json")
    dev = ro["rodzaj"] == "DEV"
    biegi = {"siatka": (rb["siatka_run"], rs), "bieg": (ro["bieg_run"], rb), "ocena": (ocena_run, ro)}
    S = {n: f"runs/{rid}" for n, (rid, _) in biegi.items()}
    okno = float(rb["okno_s"][1])
    chwile = [f"{okno * i / 10:.6g}" for i in range(1, 11)]
    pliki = {"seria_K15_3b": f"{S['ocena']}/scena/przebiegi.csv", "karta_B3": G.CFD_REL, "karta_demo": G.KARTA_REL, "karta_siatek": G.SIATKI_REL,
             "mapa_zrodlo": f"{S['siatka']}/mapa_encji.json", "para_K15_2b": f"{S['siatka']}/przekazanie/para.json",
             "FEA_B": f"{S['siatka']}/FEA/FEA_B.inp", "FEA_R": f"{S['siatka']}/FEA/FEA_R.inp"}
    k["wejscia"] = {n: {"plik": p, "sha256": sha256_file(root / p)} for n, p in pliki.items()}
    k["case_cfd_B2"], k["case_cfd_P1"] = f"{S['siatka']}/CFD/case", f"{S['bieg']}/cfd/P1/case"
    k["chwile_pol_P1"] = chwile
    k["dynamika"]["t_konca_s"] = okno
    k["okno_robocze_s"] = okno
    k["T13"]["chwile_R1_s"] = [round(u * okno, 9) for u in k["T13"]["chwile_R1_ulamek_okna"]]
    # SHA zapisane przez przebiegi źródłowe
    zle = []
    czyt = [pliki[n] for n in ("seria_K15_3b", "mapa_zrodlo", "para_K15_2b", "FEA_B", "FEA_R")] + [f"{S['ocena']}/scena/klatki_pol.csv"]
    with open(root / S["ocena"] / "scena/klatki_pol.csv", encoding="utf-8", newline="") as f:       # SHA pól: ślad klatek oceny K15.6b
        slad = {r["chwila"]: r["sha256_p"] for r in csv.DictReader(f)}
    zle += [c for c in chwile if slad.get(c) != sha256_file(root / k["case_cfd_P1"] / c / "p")]
    czyt += [f"{k['case_cfd_B2']}/constant/polyMesh/{f}" for f in ("points", "faces", "owner", "neighbour", "boundary")]
    for p in czyt:
        n = next(x for x, d in S.items() if p.startswith(d + "/"))
        if biegi[n][1]["pliki_sha256"].get(p[len(S[n]) + 1:]) != sha256_file(root / p):
            zle.append(p)
    st = {n: {"run_id": rid, "INDEX": _index(rid, root), "results_sha256": sha256_file(root / "runs" / rid / "results.json")} for n, (rid, _) in biegi.items()}
    zgodne = dev or all(st[n]["INDEX"] in STATUSY[n] for n in st)
    if zle or not zgodne or not (rs["T37"] == "PASS" and ro["T08"] == "PASS"):
        raise K156cError("E_WEJSCIE", f"pliki niezgodne {zle[:4]}; INDEX {[(n, x['INDEX']) for n, x in st.items()]}; T37 {rs['T37']}, T08 {ro['T08']}")
    # mapa encji C5 z obcym mesh_id do przypadku X2 (siatka panelu V3)
    m = _json(root / pliki["mapa_zrodlo"])
    v3 = _json(root / "runs/K15.2b-20261214T193740-dae5b225/mapa_encji.json")
    m["poprzednie"] = {"FEA": {"mesh_id": next(e["mesh_id"] for n, e in v3["eksporty"].items() if n != "CFD")}}
    (out / "wejscia").mkdir()
    _wjson(out / "wejscia/mapa_encji.json", m)
    k["wejscia"]["mapa_encji_K15_2b"] = {"plik": str((out / "wejscia/mapa_encji.json").resolve()), "sha256": sha256_file(out / "wejscia/mapa_encji.json")}
    demo_re = float(_json(root / G.KARTA_REL)["pola"]["panel"]["wartosc"]["material"]["Re_Pa"])
    if demo_re != float(k["plastycznosc"]["Re_Pa"]):
        raise K156cError("E_WEJSCIE", f"Re karty panelu {demo_re} ≠ {k['plastycznosc']['Re_Pa']} z karty FEA")
    return k, {"status": "PASS", "przebiegi": st, "wejscia_sha256": {w["plik"]: w["sha256"] for n, w in k["wejscia"].items() if n != "mapa_encji_K15_2b"}
               | {KARTA_REL: sha256_file(root / KARTA_REL)}, "okno_s": okno}


# ======================= decki plastyczne =======================
def elementy_kontrolne(inp: Path, punkty) -> dict:
    """Elementy S4 najbliższe punktom kontrolnym (środek panelu, środki brzegów): {numer punktu: numer elementu}."""
    W = encje.czytaj_inp(inp)
    nr = sorted(W["elementy"])
    c = np.array([np.mean([W["wezly"][n] for n in W["elementy"][e]["wezly"]], axis=0) for e in nr])
    return {i: int(nr[int(np.argmin(np.linalg.norm(c - np.asarray(p, float), axis=1)))]) for i, p in enumerate(punkty)}


def material_plastyczny(txt: str, Re: float) -> str:
    return txt.rstrip("\n") + f"\n*PLASTIC\n{Re!r}, 0.\n"


def deck_plastyczny(txt: str, elementy: dict, co: int) -> str:
    """Deck K15.4a z zapisem PEEQ w .frd oraz σ i PEEQ punktów całkowania elementów kontrolnych w .dat."""
    a, b = "*STEP, NLGEOM", f"*EL FILE, FREQUENCY={co}\nS\n"
    if txt.count(a) != 1 or txt.count(b) != 1:
        raise K156cError("E_DECK", "deck K15.4a ma inną postać niż oczekiwana")
    zb = "*ELSET, ELSET=KONTROLA\n" + ", ".join(str(e) for e in sorted(set(elementy.values()))) + "\n"
    return txt.replace(a, zb + a).replace(b, f"*EL PRINT, ELSET=KONTROLA, FREQUENCY={co}\nS, PEEQ\n*EL FILE, FREQUENCY={co}\nS, PE\n")


# ======================= oceny P1, P2 =======================
def pole_frd(frd: Path, blok: str) -> list[tuple]:
    """Skalar pierwszej składowej bloku .frd: [(t, {węzeł: wartość})] w kolejności klatek."""
    out, L, i = [], Path(frd).read_text(encoding="utf-8", errors="replace").splitlines(), 0
    while i < len(L):
        if re.match(r"^\s+100C", L[i]) and i + 1 < len(L) and L[i + 1].split()[1:2] == [blok]:
            t, d = float(re.match(r"^\s+100C\S*\s+\d+\s+(\S+)", L[i]).group(1)), {}
            i += 1
            while not L[i].startswith(" -3"):
                if L[i].startswith(" -1"):
                    d[int(L[i][3:13])] = float(L[i][13:25])
                i += 1
            out.append((t, d))
        i += 1
    return out


def czytaj_punkty(dat: Path, wielkosc: str, elset: str = "KONTROLA") -> list[dict]:
    """Bloki *EL PRINT jak M13.czytaj_el, ale z powłokami: CCX dopisuje w wierszu σ kolumnę „_shell_…”, której M13 nie zna."""
    nazwa, n, out, akt = M13.EL_WIELKOSC[wielkosc], (6 if wielkosc == "S" else 1), [], None
    for ln in Path(dat).read_text(encoding="utf-8", errors="replace").splitlines():
        if "for set" in ln:
            h = re.match(r"^\s*(.+?)\s*\(.*?\)\s*for set\s+(\S+)\s+and time\s+(\S+)", ln)
            akt = {"czas": float(h.group(3)), "wartosci": {}} if h and h.group(1) == nazwa and h.group(2).upper() == elset else None
            if akt is not None:
                out.append(akt)
            continue
        c = ln.split()
        if akt is not None and len(c) >= 2 + n and c[0].isdigit():
            akt["wartosci"][(int(c[0]), int(c[1]))] = [float(x) for x in c[2:2 + n]]
    return out


def ocena_P1(dat: Path, Re: float, n_ocz: int, n_el: int) -> dict:
    """σ_vM ≤ Re(1 + 10⁻³) i PEEQ niemalejące w punktach całkowania elementów kontrolnych, w każdej zapisanej chwili."""
    S, E = czytaj_punkty(dat, "S"), czytaj_punkty(dat, "PEEQ")
    if len(S) != n_ocz or len(E) != n_ocz:
        return {"status": "FAIL", "opis": f"zapisy σ {len(S)}, PEEQ {len(E)}, oczekiwane {n_ocz}"}
    kl = sorted(E[0]["wartosci"])
    pelne = len({x[0] for x in kl}) == n_el and all(sorted(b["wartosci"]) == kl for b in S + E)
    if not pelne:
        return {"status": "FAIL", "opis": f"niepełne bloki elementów kontrolnych ({len(kl)} punktów)"}
    vm = np.array([[A4.von_mises(*(b["wartosci"][x][j] for j in (0, 1, 2, 3, 5, 4))) for x in kl] for b in S])
    pe = np.array([[b["wartosci"][x][0] for x in kl] for b in E])
    dpe = float(np.diff(pe, axis=0).min()) if len(pe) > 1 else 0.0
    ok = bool(np.isfinite(vm).all() and np.isfinite(pe).all() and vm.max() <= Re * (1 + TOL_RE) and pe.min() >= -1e-9 and dpe >= -1e-9)
    return {"status": _status(ok), "vM_max_Pa": float(vm.max()), "vM_max_do_Re": float(vm.max() / Re), "min_przyrost_PEEQ": dpe, "PEEQ_max_punkty": float(pe.max()),
            "n_punktow": len(kl), "t_pierwszej_plastycznosci_s": next((float(b["czas"]) for b, w in zip(E, pe) if w.max() > 0), None)}


def ocena_P2(frd: Path, inp: Path, a_i: dict, n_ocz: int, prog: float) -> dict:
    """Pole PEEQ z .frd (węzły, ekstrapolacja CCX: wartości ujemne możliwe, uzupełnienie 1): liczba klatek, skończoność, udział pola panelu z PEEQ > prog (maks. po grubości, wagi = pola węzłów)."""
    P = pole_frd(frd, "PE")
    if len(P) != n_ocz:
        return {"status": "FAIL", "opis": f"klatki PEEQ {len(P)}, oczekiwane {n_ocz}"}
    W, X = encje.czytaj_inp(inp)["wezly"], EKS.klatki_frd(frd)["wezly"]
    nr = sorted(W)
    xz = np.array([[W[n][0], W[n][2]] for n in nr])
    kon = P[-1][1]
    m, odl = np.zeros(len(nr)), 0.0
    for n, v in kon.items():
        d = np.hypot(xz[:, 0] - X[n][0], xz[:, 1] - X[n][2])
        j = int(np.argmin(d))
        odl = max(odl, float(d[j]))
        m[j] = max(m[j], v)
    a = np.array([a_i.get(n, 0.0) for n in nr])
    mn, mx = min(min(d.values()) for _, d in P), max(kon.values())
    skon = all(np.isfinite(list(d.values())).all() for _, d in P)
    return {"status": _status(skon and odl <= 1e-5), "n_klatek": len(P), "min": float(mn), "PEEQ_max_wezly": float(mx),
            "udzial_pola_plastycznego": float(a[m > prog].sum() / a.sum()), "prog": prog, "max_odleglosc_wezlow_m": odl, "_mapa": (xz, m)}


def eksport_sceny(ctx: dict, d: Path, out_e: Path, pola: list, dt_opis: str) -> dict:
    ta, aa = A4.czytaj_amplitude(d / "obciazenie_amp.inp", ctx["nazwa_amp"])
    Fy = ctx["suma_F_ref_y_N"]
    opis = {"mesh_id": ctx["mesh_id_S"], "jednostki": {"dlugosc": "m", "sila": "N", "naprezenie": "Pa", "czas": "s"}, "t0": "zapłon łuku (t = 0 serii K15.6b)",
            "punkt_odczytu": {"xyz_m": A4.punkt_zewnetrzny(ctx), "opis": "węzeł rozwinięty zewnętrzny środka panelu"}, "etykiety": {"C5": ETYKIETA}, "material": dt_opis}
    try:
        e = EKS.eksport([{"faza": 1, "frd": next(d.glob("*.frd"))}], pola, out_e, lambda t, krok: ("Δp(t) średnia na panelu − p₀", None, float(np.interp(t, ta, aa)) * Fy),
                        opis=opis, rodzaj_analizy="dynamika bezpośrednia NLGEOM, panel C5, materiał idealnie sprężysto-plastyczny")
    except M13.KartyError as ex:
        return {"status": "ODMOWA", "kody": ex.kody, "bledy": ex.bledy}
    return {"status": "EKSPORT", "konwersja": e["konwersja"], "tablice": e["tablice"], "n_wierszy": len(e["wiersze"])}


def kontrola_dlugosci(t: np.ndarray, okno: float, dt_s: float) -> dict:
    """O1 (uzupełnienie 1): seria obciążenia ma okno / Δt + 1 chwil (Δt solvera z karty CFD) i kończy się z końcem okna."""
    n = round(okno / dt_s) + 1
    return {"n_oczekiwane": n, "t_konca_s": float(t[-1]), "dlugosc": _status(len(t) == n and abs(float(t[-1]) - okno) <= 1e-9)}


# ======================= przebieg =======================
def przygotuj(k: dict, root: Path, out: Path) -> dict:
    gen = A4.przygotuj(k, root, out, False)
    d, job = gen["ccx"]["DYN"], A4.JOBY["DYN"]
    el = elementy_kontrolne(gen["obciazenie"]["FEA_S"]["inp"], k["punkty_kontrolne_m"])
    for p, f in ((d / "material.inp", lambda t: material_plastyczny(t, float(k["plastycznosc"]["Re_Pa"]))),
                 (d / f"{job}.inp", lambda t: deck_plastyczny(t, el, gen["co"]))):
        A4._zapisz(p, f(p.read_text(encoding="utf-8")))
    gen["elementy_kontrolne"] = el
    return gen


def ocen(out: Path, root: Path, k: dict, cz: dict, konwertuj: bool = True) -> dict:
    """Wszystkie kontrole z plików przebiegu; test może ją powtórzyć na zapisanym przebiegu bez CalculiX."""
    ctx = A4.kontekst(out, root, k, False, cz)
    K, dyn, wz = A4.ocen(ctx, k)
    K["Z1_wezly_frd"] = K.pop("Z1") | {"status": "ZAPIS", "etykieta": "σ_vM ekstrapolowane do węzłów mogą przekroczyć Re; granicę sprawdza P1 w punktach całkowania"}
    d, job, n = ctx["ccx"]["DYN"], A4.JOBY["DYN"], ctx["inc"] // ctx["co"]
    el = elementy_kontrolne(ctx["obciazenie"]["FEA_S"]["inp"], k["punkty_kontrolne_m"])
    K["P1"] = ocena_P1(d / f"{job}.dat", float(k["plastycznosc"]["Re_Pa"]), n, len(set(el.values()))) | {"elementy": el}
    p2 = ocena_P2(d / f"{job}.frd", ctx["obciazenie"]["FEA_S"]["inp"], ctx["a_i"], n, float(k["prog_PEEQ_pola"]))
    mapa = p2.pop("_mapa", None)
    K["P2"] = p2
    if dyn["status"] == "PASS":
        ex = eksport_sceny(ctx, d, out / "scena", POLA, "*PLASTIC, Re 235 MPa, bez wzmocnienia") if konwertuj else {"status": "EKSPORT"}
        K["T46_eksport"] = {**ex, **A4.ocena_eksportu(ctx, d, job, out / "scena", float(dyn["u_max_m"]))} if ex["status"] == "EKSPORT" else ex
        K["T46"] = A4.ocena_T46(K["T46_eksport"], K["M1"], K["M2"], K["R1"], n)
    else:
        K["T46_eksport"], K["T46"] = {"status": "BLOCKED"}, {"status": "BLOCKED", "kod": "E_URWANY"}
    x3, d3 = K["X3"], ctx["ccx"]["X3"]
    if "szczyt_dostepny" in x3:
        ex = eksport_sceny(ctx, d3, out / "X3/eksport", A4.POLA_KARTY, "sprężysty") if konwertuj else {"status": "EKSPORT"}
        x3["eksport"] = {**ex, **A4.ocena_eksportu(ctx, d3, A4.JOBY["X3"], out / "X3/eksport", x3["szczyt_dostepny"]["s_u_m"])} if ex["status"] == "EKSPORT" else ex
    x3["status"] = A4.status_X3(x3, x3.get("eksport", {}))
    return {"K": K, "dyn": dyn, "wz": wz, "ctx": ctx, "mapa": mapa}


def wyniki(k: dict, o: dict) -> dict:
    d, ctx = o["dyn"], o["ctx"]
    t, u = np.array(d["t_s"]), np.array(d["u_c_m"])
    a, b = (float(x) for x in k["srednia_koncowa_s"])
    w = (t >= a - 1e-9) & (t <= b + 1e-9)
    dv = d["dV_max_m3"] / ctx["V_m3"]
    return {"u_max_m": d["u_max_m"], "t_u_max_s": d["t_u_max_s"], "u_min_m": d["u_min_m"], "u_srednie_koncowe_m": float(u[w].mean()) if w.any() else None,
            "okno_sredniej_s": [a, b], "n_sredniej": int(w.sum()), "PEEQ_max_punkty": o["K"]["P1"].get("PEEQ_max_punkty"), "PEEQ_max_wezly": o["K"]["P2"].get("PEEQ_max_wezly"),
            "udzial_pola_plastycznego": o["K"]["P2"].get("udzial_pola_plastycznego"), "dV_V_max": dv, "sprzezenie_jednokierunkowe_w_progu_H2": dv <= float(k["H2"]["prog_dV_V"]),
            "dp_max_Pa": ctx["seria"]["O1"]["dp_max_Pa"], "t_dp_max_s": ctx["seria"]["O1"]["t_dp_max_s"]}


def werdykty(K: dict) -> dict:
    ok = lambda *n: all(K[x]["status"] == "PASS" for x in n)
    X = ok("X1", "X2", "X3")
    return {"X": _status(X), "T45": _status(ok("T45", "S1") and X), "T13": _status(ok("T13", "O1", "S1") and X),
            "T46": _status(ok("T46", "M1", "M2", "R1", "O5", "P1", "P2", "S2", "S3") and X)}


def run(runs: Path, ocena_run: str, run_id: str | None = None, root: Path = ROOT) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    out = Path(runs).resolve() / (run_id or f"K15.6c-{t0:%Y%m%dT%H%M%S}-{kod[:8]}")
    out.mkdir(parents=True, exist_ok=False)
    k, S1 = zloz(root, ocena_run, out)
    res = {"run_id": out.name, "stage": "K15", "increment": "K15.6c (C5) panel plastycznie (T13, T45, T46)", "etykieta": ETYKIETA, "started": t0.isoformat(),
           "code_sha256": kod, "env": env_versions(), "spec": {"file": SPEC_REL, "sha256": sha256_file(root / SPEC_REL), "uzupelnienie_1_sha256": sha256_file(root / UZUP_REL), "uzupelnienie_siatki_sha256": sha256_file(root / UZUP2_REL)}, "ocena_run": ocena_run, "okno_s": S1["okno_s"],
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k15_6c"] + sys.argv[1:])}
    gen = przygotuj(k, root, out)
    dl = kontrola_dlugosci(gen["seria"]["t"], float(S1["okno_s"]), float(_json(root / G.CFD_REL)["cfd"]["dt_s"]))
    gen["seria"]["O1"] |= dl | {"status": _status(gen["seria"]["O1"]["status"] == dl["dlugosc"] == "PASS")}
    cz = {A4.JOBY[n]: A4.uruchom(gen["ccx"][n], A4.JOBY[n], int(k["timeout_ccx_s"])) for n in ("M1", "M2", "R1", "DYN", "X3")}
    _wjson(out / "wywolania_ccx.json", cz)
    o = ocen(out, root, k, cz)
    K = res["kontrole"] = {"S1": S1, "S2": gen["S2"], "S3": gen["S3"], "O1": gen["seria"]["O1"], "X1": gen["X1"], "X2": gen["X2"], **o["K"]}
    res |= werdykty(K)
    res["wyniki"] = wyniki(k, o) if o["dyn"]["status"] == "PASS" else {"status": "BLOCKED", "kod": "E_URWANY"}
    res["suma_ccx_h"] = sum(v["czas_s"] for v in cz.values()) / 3600
    if o["dyn"]["status"] == "PASS":
        A4._przebieg_csv(out / "przebieg_u.csv", o["dyn"], o["ctx"])
        _plot(out, res, o)
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    _wjson(out / "results.json", res)
    return out


def _plot(out: Path, res: dict, o: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w, s, d = res["wyniki"], o["ctx"]["seria"], o["dyn"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1.2, 1.2, 0.9]})
    ax[0].plot(s["t"] * 1e3, s["dp"] / 1e3, color="#e8590c", lw=1)
    ax[0].set(title="Różnica ciśnień na panelu (średnia)", xlabel="czas [ms]", ylabel="kPa")
    ax[1].plot(np.array(d["t_s"]) * 1e3, np.array(d["u_c_m"]) * 1e3, color="#1971c2", lw=1.3, label="środek panelu")
    ax[1].plot(w["t_u_max_s"] * 1e3, w["u_max_m"] * 1e3, "o", color="#c0392b", label=f"szczyt {w['u_max_m'] * 1e3:.2f} mm".replace(".", ","))
    if w["u_srednie_koncowe_m"] is not None:
        ax[1].hlines(w["u_srednie_koncowe_m"] * 1e3, *(1e3 * x for x in w["okno_sredniej_s"]), color="#2f9e44", lw=2,
                     label=f"średnia 80–100 ms (nie trwałe) {w['u_srednie_koncowe_m'] * 1e3:.2f} mm".replace(".", ","))
    ax[1].set(title="Ugięcie środka panelu", xlabel="czas [ms]", ylabel="mm")
    ax[1].legend(fontsize=9)
    xz, m = o["mapa"]
    if m.max() > 0:
        f = ax[2].tricontourf(xz[:, 0], xz[:, 1], m * 100, levels=np.linspace(0, m.max() * 100, 13), cmap="YlOrRd")
        fig.colorbar(f, ax=ax[2], label="%", format="%.2g")
    else:
        ax[2].text(0.5, 0.5, "brak odkształceń\nplastycznych", ha="center", va="center", transform=ax[2].transAxes)
    ax[2].set(title="Odkształcenie plastyczne na końcu\n(ekstrapolowane do węzłów)", xlabel="x [m]", ylabel="z [m]", aspect="equal", xlim=(xz[:, 0].min(), xz[:, 0].max()),
              ylim=(xz[:, 1].min(), xz[:, 1].max()))
    for a in ax[:2]:
        a.grid(alpha=0.3)
    fig.suptitle(f"C5: panel stalowy 2,5 mm, wariant scenariusza, nie walidacja   T13 {res['T13']}, T45 {res['T45']}, T46 {res['T46']}   {res['run_id']}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "K15_6c.png", dpi=110)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--ocena", required=True), ap.add_argument("--run-id")
    a = ap.parse_args(argv)
    out = run(Path(a.runs), a.ocena, a.run_id)
    r = _json(out / "results.json")
    print(json.dumps({"run": str(out), **{x: r[x] for x in ("T13", "T45", "T46", "X", "wyniki", "suma_ccx_h")}}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
