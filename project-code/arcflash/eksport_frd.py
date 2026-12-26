"""M13 Structural Solver Adapter — eksport FRD → VTU/PVD z indeksem czasu, pól, jednostek i stanu obciążenia (F09, T46).

Kryteria: raporty/K13_3_specyfikacja.md. Każda faza (osobny bieg CCX, restart numeracji przyrostów i klatek FRD) jest konwertowana
ccx2paraview (WSL, tools/wsl/k13_3_vtu.sh) do własnego katalogu; adapter składa jedną serię `przebieg.pvd` (timestep = t_s) oraz
`indeks_czasu.csv` i `indeks.json`. Chwilę identyfikuje (faza, klatka FRD) i t_s — nie numer przyrostu ani klatki.
Odmowa eksportu (brak PVD i indeksu): E_CZAS (chwile scalonej serii nie są ściśle rosnące, liczba VTU ≠ klatki FRD, czas PVD
ccx2paraview ≠ czas FRD), E_POLE (blok żądany w karcie brak albo liczba składowych ≠ karta; tablica VTU spoza tabeli pól).
"""
from __future__ import annotations

import csv
import json
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import oss
from .karty_ccx import KartyError, _err, rampa

SKRYPT_VTU = "tools/wsl/k13_3_vtu.sh"
SKRYPT_VTK = "tools/wsl/k13_3_vtk.py"
VTK_PY = "/opt/ccx2paraview-venv/bin/python"
TOL_DT_S = 1e-9                # chwile scalonej serii: t[i+1] − t[i] > TOL
TOL_T_PVD_S = 1e-12            # czas PVD ccx2paraview wobec czasu 100C FRD
RODZAJ_ANALIZY = "dynamika bezpośrednia (CCX *DYNAMIC, DIRECT, NLGEOM)"
ZAPIS_VTU = ("ccx2paraview Converter z zapisem synchronicznym (tools/wsl/k13_3_ccx2paraview.py): obejście wyścigu wątku zapisu "
             "w ccx2paraview 3.2.0, który przesuwa pola VTU o jedną klatkę")
NAGLOWEK_INDEKSU = ("lp", "t_s", "faza", "krok", "przyrost", "klatka_frd", "plik_vtu", "rodzaj_analizy", "stan_obciazenia", "u_zadane_m",
                    "F_zadana_N")

# Tabela pól VTU (ccx2paraview z FRD CCX 2.22): rodzaj, miejsce na siatce, składowe, jednostka (SI karty), pochodzenie
TABELA_POL = {
    "U": {"blok_frd": "DISP", "rodzaj": "wektor przemieszczenia", "miejsce": "węzły", "skladowe": 3, "nazwy_skladowych": ["x", "y", "z"],
          "jednostka": "m", "pochodzenie": "CCX .frd (blok DISP)"},
    "VELO": {"blok_frd": "VELO", "rodzaj": "wektor prędkości", "miejsce": "węzły", "skladowe": 3, "nazwy_skladowych": ["x", "y", "z"],
             "jednostka": "m/s", "pochodzenie": "CCX .frd (blok VELO)"},
    "S": {"blok_frd": "STRESS", "rodzaj": "tensor naprężenia (CCX przy NLGEOM: Cauchy'ego)",
          "miejsce": "węzły — CCX ekstrapoluje z punktów całkowania i uśrednia między elementami", "skladowe": 6,
          "nazwy_skladowych": ["XX", "YY", "ZZ", "XY", "YZ", "ZX"], "jednostka": "Pa", "pochodzenie": "CCX .frd (blok STRESS)"},
    "S_Mises": {"blok_frd": "STRESS", "rodzaj": "skalar: naprężenie zredukowane Misesa", "miejsce": "węzły", "skladowe": 1,
                "nazwy_skladowych": ["S_Mises"], "jednostka": "Pa", "pochodzenie": "ccx2paraview (pole pochodne z S)"},
    "S_Principal": {"blok_frd": "STRESS", "rodzaj": "naprężenia główne Min, Mid, Max i Worst", "miejsce": "węzły", "skladowe": 4,
                    "nazwy_skladowych": ["Min", "Mid", "Max", "Worst"], "jednostka": "Pa", "pochodzenie": "ccx2paraview (pole pochodne z S)"},
    "PEEQ": {"blok_frd": "PE", "rodzaj": "skalar: zastępcze odkształcenie plastyczne PEEQ (CCX 2.22 zamienia żądanie PE na PEEQ — "
                                         "ostrzeżenie w logu; to nie tensor PE)",
             "miejsce": "węzły — ekstrapolacja CCX z punktów całkowania (w .dat PEEQ jest w punktach całkowania)", "skladowe": 1,
             "nazwy_skladowych": ["PE"], "jednostka": "-", "pochodzenie": "CCX .frd (blok PE)"},
    "ERROR": {"blok_frd": "ERROR", "rodzaj": "skalar: estymator błędu naprężeń CCX", "miejsce": "węzły", "skladowe": 1,
              "nazwy_skladowych": ["STR"], "jednostka": "%", "pochodzenie": "CCX .frd (blok ERROR, nagłówek STR(%)); bez interpretacji"},
}


def klatki_frd(path: Path) -> dict:
    """FRD CCX: węzły (2C) i klatki (bloki o tym samym czasie 100C): klatka (1… w pliku), t_s, krok i przyrost (rekord 1PSTEP),
    bloki {nazwa: liczba składowych (rekordy -5 bez 'ALL')}, wartości DISP {węzeł: [ux, uy, uz]}."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    W, K = {}, []
    i, n = 0, len(lines)
    pstep = None
    while i < n:
        l = lines[i]
        if l.startswith("    2C"):
            i += 1
            while not lines[i].startswith(" -3"):
                W[int(lines[i][3:13])] = tuple(float(lines[i][13 + 12 * k:25 + 12 * k]) for k in range(3))
                i += 1
        elif l.strip().startswith("1PSTEP"):
            c = l.split()
            pstep = (int(c[1]), int(c[2]), int(c[3]))          # licznik bloku, przyrost, krok
        elif re.match(r"^\s+100C", l):
            t = float(re.match(r"^\s+100C\S*\s+\d+\s+(\S+)", l).group(1))
            h = lines[i + 1].split()
            nazwa, i = h[1], i + 2
            sk = 0
            while lines[i].startswith(" -5"):
                if lines[i].split()[1] != "ALL":
                    sk += 1
                i += 1
            vals = {}
            while not lines[i].startswith(" -3"):
                r = lines[i]
                if r.startswith(" -1") and nazwa == "DISP":
                    vals[int(r[3:13])] = [float(r[13 + 12 * k:25 + 12 * k]) for k in range(3)]
                i += 1
            if not K or K[-1]["t_s"] != t or nazwa in K[-1]["bloki"]:
                K.append({"klatka": len(K) + 1, "t_s": t, "krok": pstep[2] if pstep else None, "przyrost": pstep[1] if pstep else None,
                          "bloki": {}, "DISP": {}})
            K[-1]["bloki"][nazwa] = sk
            if nazwa == "DISP":
                K[-1]["DISP"] = vals
        i += 1
    return {"wezly": W, "klatki": K}


def sprawdz_serie(fazy: list[dict], pola_karty: list[dict]) -> list[dict]:
    """Przed konwersją: E_CZAS (scalone chwile nie są ściśle rosnące) i E_POLE (blok żądany brak albo składowe ≠ karta)."""
    errs = []
    t = [(f["faza"], k["klatka"], k["t_s"]) for f in fazy for k in f["frd"]["klatki"]]
    zle = [(a, b) for a, b in zip(t, t[1:]) if not b[2] - a[2] > TOL_DT_S]
    if not t:
        errs.append(_err("E_CZAS", "brak klatek FRD"))
    if zle:
        errs.append(_err("E_CZAS", f"{len(zle)} par chwil nie rośnie ściśle (np. faza/klatka/t {zle[0][0]} → {zle[0][1]}): "
                                   "chwila powtórzona albo kolejność faz odwrócona"))
    for p in pola_karty:
        for f in fazy:
            bad = [(k["klatka"], k["bloki"].get(p["frd"])) for k in f["frd"]["klatki"] if k["bloki"].get(p["frd"]) != p["skladowe"]]
            if bad:
                errs.append(_err("E_POLE", f"pole {p['frd']}: karta deklaruje {p['skladowe']} składowych, w .frd fazy {f['faza']} "
                                           f"{bad[0][1]} (klatka {bad[0][0]}; {len(bad)} klatek)" +
                                 (" — CCX 2.22 zapisuje w bloku PE skalar PEEQ, nie tensor" if p["frd"] == "PE" else "")))
                break
    return errs


def konwertuj(frd: Path, katalog: Path) -> dict:
    """ccx2paraview w WSL: VTU klatek FRD w `katalog` + PVD (gdy > 1 klatka). Zwraca kod, wersje i listę (plik, timestep)."""
    from .cfd import _wsl, wslpath
    katalog = Path(katalog)
    if katalog.exists():
        shutil.rmtree(katalog)
    w = _wsl([wslpath(Path(frd)), wslpath(katalog)], timeout=1800, skrypt=SKRYPT_VTU)
    v = re.search(r"ccx2paraview=(.*)", w["wyjscie"])
    pvd = sorted(katalog.glob("*.pvd"))
    vtu = sorted(katalog.glob("*.vtu"))
    seria = [(f, t) for f, t in oss.read_pvd(pvd[0])] if pvd else ([(vtu[0].name, None)] if len(vtu) == 1 else [])
    return {"kod": w["kod"], "czas_s": w["czas_s"], "wersje": v.group(1).strip() if v else None, "zapis": ZAPIS_VTU,
            "pvd": pvd[0].name if pvd else None,
            "n_vtu": len(vtu), "seria": seria, "wyjscie": w["wyjscie"][-600:] if w["kod"] != 0 else ""}


def obciazenie_zadane(przyjete: dict, u_max: float, cofniecie_m: float, F0x_N: float | None):
    """Stan obciążenia klatki z decku (te same punkty amplitud, interpolacja liniowa jak w CCX): f(t, krok) → (stan, u_zad, F_zad)."""
    kroki = {k["krok_ccx"]: k for k in przyjete["kroki"]}
    f1 = przyjete["fazy"][0]["kroki"]
    amp = {"obciazanie": rampa(0.0, 1.0, float(f1[0]["czas_s"])), "cofniecie": rampa(1.0, (u_max - cofniecie_m) / u_max, float(f1[1]["czas_s"]))}
    t_r = None
    if len(przyjete["fazy"]) > 1:
        z = przyjete["fazy"][1]["kroki"][0]
        t_r = float(z["czas_rampy_s"])
        amp["zwolnienie"] = rampa(1.0, 0.0, t_r) + [(1.0, 0.0)]

    def f(t: float, krok: int):
        k = kroki[krok]
        tau = t - k["t_od_s"]
        a = amp[k["nazwa"]]
        v = float(np.interp(tau, [p[0] for p in a], [p[1] for p in a]))
        if k["nazwa"] == "obciazanie":
            return "obciążanie (u zadane)", u_max * v, None
        if k["nazwa"] == "cofniecie":
            return "cofnięcie (u zadane)", u_max * v, None
        if tau < t_r - 1e-12:
            return "zwolnienie (F zadana = a(t)·F0)", None, F0x_N * v
        return "bez obciążenia zewnętrznego (F zadana = 0)", None, 0.0
    return f


def _pvd(path: Path, wiersze: list[dict]) -> None:
    root = ET.Element("VTKFile", type="Collection", version="0.1", byte_order="LittleEndian")
    col = ET.SubElement(root, "Collection")
    for w in wiersze:
        ET.SubElement(col, "DataSet", timestep=repr(float(w["t_s"])), group="", part="0", file=w["plik_vtu"])
    ET.indent(root)
    Path(path).write_text('<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode") + "\n", encoding="utf-8", newline="\n")


def _csv(path: Path, wiersze: list[dict]) -> None:
    def fmt(v):
        return "" if v is None else (str(v) if isinstance(v, (int, str)) else repr(float(v)))
    with open(path, "w", encoding="utf-8", newline="") as f:          # pola z przecinkiem (rodzaj analizy) w cudzysłowie RFC 4180
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(NAGLOWEK_INDEKSU)
        wr.writerows([fmt(w[k]) for k in NAGLOWEK_INDEKSU] for w in wiersze)


def eksport(fazy: list[dict], pola_karty: list[dict], out: Path, stan_fn=None, opis: dict | None = None,
            rodzaj_analizy: str = RODZAJ_ANALIZY) -> dict:
    """fazy: [{faza, frd (ścieżka)}] w kolejności przebiegu. Kontrola serii przed konwersją → konwersja ccx2paraview na fazę
    (`out/vtu/faza<n>/`) → kontrola VTU (liczba, czas, tablice) → `przebieg.pvd`, `indeks_czasu.csv`, `indeks.json`.
    Odmowa: KartyError (E_CZAS, E_POLE); PVD i indeks nie powstają."""
    out = Path(out)
    F = [{"faza": f["faza"], "plik": Path(f["frd"]), "frd": klatki_frd(f["frd"])} for f in fazy]
    errs = sprawdz_serie(F, pola_karty)
    if errs:
        raise KartyError(errs)
    konw, wiersze = [], []
    for f in F:
        kat = out / "vtu" / f"faza{f['faza']}"
        c = konwertuj(f["plik"], kat)
        konw.append({"faza": f["faza"], "frd": f["plik"].name, "katalog": kat.relative_to(out).as_posix(), **{k: v for k, v in c.items() if k != "seria"}})
        K = f["frd"]["klatki"]
        if c["kod"] != 0 or len(c["seria"]) != len(K) or c["n_vtu"] != len(K):
            errs.append(_err("E_CZAS", f"faza {f['faza']}: ccx2paraview kod {c['kod']}, {c['n_vtu']} VTU, {len(c['seria'])} pozycji PVD, "
                                       f"{len(K)} klatek FRD"))
            continue
        for k, (plik, t) in zip(K, c["seria"]):
            if t is not None and abs(t - k["t_s"]) > TOL_T_PVD_S:
                errs.append(_err("E_CZAS", f"faza {f['faza']} klatka {k['klatka']}: czas PVD ccx2paraview {t!r} ≠ czas FRD {k['t_s']!r}"))
                break
            st, uz, fz = stan_fn(k["t_s"], k["krok"]) if stan_fn else (None, None, None)
            wiersze.append({"lp": len(wiersze) + 1, "t_s": k["t_s"], "faza": f["faza"], "krok": k["krok"], "przyrost": k["przyrost"],
                            "klatka_frd": k["klatka"], "plik_vtu": f"{kat.relative_to(out).as_posix()}/{plik}", "rodzaj_analizy": rodzaj_analizy,
                            "stan_obciazenia": st, "u_zadane_m": uz, "F_zadana_N": fz})
    if errs:
        raise KartyError(errs)
    tablice = {}
    for w in wiersze[:1] + [x for i, x in enumerate(wiersze[1:]) if x["faza"] != wiersze[i]["faza"]]:
        v = oss.read_vtu(out / w["plik_vtu"])
        tablice.update({n: (a.shape[1] if a.ndim > 1 else 1) for n, a in v["PointData"].items()})
    for n, sk in sorted(tablice.items()):
        if n not in TABELA_POL or TABELA_POL[n]["skladowe"] != sk:
            errs.append(_err("E_POLE", f"tablica VTU {n} ({sk} składowych) nieopisana w tabeli pól adaptera"))
    if errs:
        raise KartyError(errs)
    _pvd(out / "przebieg.pvd", wiersze)
    _csv(out / "indeks_czasu.csv", wiersze)
    idx = {"przebieg_pvd": "przebieg.pvd", "indeks_czasu": "indeks_czasu.csv", "n_chwil": len(wiersze),
           "czas": {"jednostka": "s", "rodzaj": "czas fizyczny = czas całkowity CCX (wszystkie kroki *DYNAMIC)",
                    "identyfikacja_chwili": "(faza, klatka_frd) i t_s; numer przyrostu i klatki FRD zaczyna się od 1 w każdej fazie (restart)"},
           "pola": {n: TABELA_POL[n] for n in sorted(tablice)}, "fazy": konw, **(opis or {})}
    (out / "indeks.json").write_text(json.dumps(idx, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return {"wiersze": wiersze, "konwersja": konw, "tablice": tablice, "indeks": idx, "frd": F}


def u_w_punkcie(out: Path, wiersze: list[dict], xyz) -> dict:
    """U z każdego VTU serii w punkcie najbliższym xyz (współrzędne VTU: Float32 ccx2paraview)."""
    xyz = np.asarray(xyz, float)
    U, idx, odl = [], None, None
    for w in wiersze:
        v = oss.read_vtu(Path(out) / w["plik_vtu"])
        if idx is None:
            d = np.linalg.norm(v["punkty"].astype(float) - xyz, axis=1)
            idx, odl = int(np.argmin(d)), float(np.min(d))
        U.append([float(x) for x in v["PointData"]["U"][idx]])
    return {"id_punktu_vtu": idx, "odleglosc_m": odl, "U": U}


def odczyt_vtk(out: Path, xyz) -> dict:
    """Niezależny odczyt `przebieg.pvd` biblioteką VTK w WSL (tools/wsl/k13_3_vtk.py) → out/vtk_odczyt.json."""
    import datetime as dt
    import subprocess
    from .cfd import DISTRO, wslpath
    from .k00 import ROOT
    out = Path(out)
    cmd = ["wsl", "-d", DISTRO, "--", VTK_PY, wslpath(ROOT / SKRYPT_VTK), wslpath(out), "przebieg.pvd",
           *[repr(float(v)) for v in xyz], wslpath(out / "vtk_odczyt.json")]
    t0 = dt.datetime.now()
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=900)
        rc, txt = p.returncode, (p.stdout + p.stderr).replace(b"\x00", b"").decode("utf-8", errors="replace")[-1500:]
    except (OSError, subprocess.TimeoutExpired) as ex:
        rc, txt = -1, str(ex)
    return {"kod": rc, "czas_s": (dt.datetime.now() - t0).total_seconds(), "wyjscie": txt if rc else "",
            "plik": "vtk_odczyt.json" if (out / "vtk_odczyt.json").exists() else None}


def stan_koncowy(wiersze: list[dict], eps: list[float], rf_podstawy: dict, kompletnosc: list[dict], faza2: bool, karta_stan: dict,
                 s_eps: float, F_skala: float) -> dict:
    """Stan końcowy z WYNIKÓW (F09, T46). Okno W = t ≥ t_end − okno_s. Kody (wszystkie zebrane): E_URWANY (faza niekompletna),
    E_NIEODCIAZONY (brak fazy 2, w W F zadana ≠ 0 albo brak F zadanej, |średnia RF_x podstawy w W| > tol_F·F_skala),
    E_NIEUSPOKOJONY (< min_klatek w W, rozrzut ε(P) w W > tol·s_ε). Brak kodu → u_res oceniane (średnia z W)."""
    if not (s_eps > 0 and F_skala > 0):
        raise ValueError("skale muszą być dodatnie")
    t = np.array([w["t_s"] for w in wiersze])
    e = np.array(eps, float)
    W = t >= t[-1] - float(karta_stan["okno_s"]) - 1e-12 if len(t) else np.array([], bool)
    kody, opis = [], []
    nk = [k for k in kompletnosc if not k["kompletny"]]
    if nk:
        kody.append("E_URWANY")
        opis += [f"{k['job']}: {'; '.join(k['przyczyny'])}" for k in nk]
    rf = [rf_podstawy.get(w["t_s"]) for w, m in zip(wiersze, W) if m]
    F_zad = [w["F_zadana_N"] for w, m in zip(wiersze, W) if m]
    rf_sr = float(np.mean(rf)) if rf and all(x is not None for x in rf) else None
    if not faza2:
        kody.append("E_NIEODCIAZONY")
        opis.append("brak fazy 2 (zwolnienia): bieg zakończony w stanie obciążonym")
    elif any(f is None or f != 0.0 for f in F_zad) or rf_sr is None or abs(rf_sr) > float(karta_stan["tol_F_skali"]) * F_skala:
        kody.append("E_NIEODCIAZONY")
        opis.append(f"w oknie W: F zadana ≠ 0 w {sum(1 for f in F_zad if f is None or f != 0.0)} klatkach; średnia RF_x podstawy "
                    f"{rf_sr!r} N (tol {karta_stan['tol_F_skali']}·F_skala = {float(karta_stan['tol_F_skali']) * F_skala!r} N)")
    nW = int(W.sum())
    rozrzut = float(np.ptp(e[W])) if nW else None
    if nW < int(karta_stan["min_klatek"]) or rozrzut > float(karta_stan["tol_rozrzut_skali_eps"]) * s_eps:
        kody.append("E_NIEUSPOKOJONY")
        opis.append(f"okno W: {nW} klatek (min {karta_stan['min_klatek']}), rozrzut ε(P) {rozrzut!r} "
                    f"(tol {karta_stan['tol_rozrzut_skali_eps']}·s_ε = {float(karta_stan['tol_rozrzut_skali_eps']) * s_eps!r})")
    return {"ocenialny": not kody, "kody": kody, "opis": "; ".join(opis) if opis else "stan po odciążeniu i uspokojeniu potwierdzony",
            "okno": {"t_od_s": float(t[-1] - float(karta_stan["okno_s"])) if len(t) else None, "t_do_s": float(t[-1]) if len(t) else None,
                     "n_klatek": nW},
            "rozrzut_eps": rozrzut, "rozrzut_skali": None if rozrzut is None else rozrzut / s_eps, "RF_podstawy_srednia_N": rf_sr,
            "RF_skali": None if rf_sr is None else rf_sr / F_skala, "eps_srednia_W": float(np.mean(e[W])) if nW else None}
