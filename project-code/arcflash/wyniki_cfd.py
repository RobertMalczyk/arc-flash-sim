"""M10 CFD Solver Adapter — odczyt wyników z dysku (K06.1, T43; F06).

Czyta chwile zapisu OpenFOAM (nazwa katalogu = uniform/time), pola p, T, U, ρ, e i strumień φ z kontrolą wymiarów,
liczby wartości i obecności pliku; dane ścian (p na wskazanym płacie) z wpisu boundaryField — dla zeroGradient wartość
ściany = komórka właściciela. Odmowa dotyczy tylko danej wielkości; reszta jest eksportowana. Każdy rekord niesie wielkość,
operator, jednostkę, rodzaj ciśnienia i nośnik (M14: zachowanie nośnika wyniku).
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

from .encje import czytaj_boundary, czytaj_etykiety, czytaj_punkty, czytaj_sciany, geometria_scian

POLA = {  # nazwa: (wymiary OpenFOAM, jednostka SI, wektor, powierzchniowe)
    "p": ("[1 -1 -2 0 0 0 0]", "Pa", False, False),
    "T": ("[0 0 0 1 0 0 0]", "K", False, False),
    "U": ("[0 1 -1 0 0 0 0]", "m/s", True, False),
    "rho": ("[1 -3 0 0 0 0 0]", "kg/m3", False, False),
    "e": ("[0 2 -2 0 0 0 0]", "J/kg", False, False),
    "phi": ("[1 0 -1 0 0 0 0]", "kg/s", False, True),
}
NOSNIK = "pole CFD (komórki, plik chwili zapisu)"
TOL_CZASU = 1e-12


class WynikiError(ValueError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


def _bez_komentarzy(s: str) -> str:
    return re.sub(r"//.*", "", re.sub(r"/\*.*?\*/", "", s, flags=re.S))


def chwile(case: Path) -> list[str]:
    out = []
    for d in Path(case).iterdir():
        try:
            if d.is_dir():
                float(d.name)
                out.append(d.name)
        except ValueError:
            pass
    return sorted(out, key=float)


def czas_chwili(case: Path, nazwa: str) -> float:
    """Czas fizyczny chwili: nazwa katalogu; dla t > 0 musi się zgadzać z uniform/time (value) — inaczej E_CZAS."""
    t = float(nazwa)
    if t == 0.0:
        return 0.0
    f = Path(case) / nazwa / "uniform" / "time"
    if not f.exists():
        raise WynikiError("E_CZAS", f"{nazwa}: brak uniform/time")
    m = re.search(r"^\s*value\s+([0-9.eE+\-]+)\s*;", _bez_komentarzy(f.read_text(encoding="utf-8")), re.M)
    if not m or abs(float(m.group(1)) - t) > TOL_CZASU * max(1.0, abs(t)):
        raise WynikiError("E_CZAS", f"katalog {nazwa} ≠ uniform/time {m.group(1) if m else None}")
    return t


def _lista(s: str, i: int, n: int, wektor: bool) -> np.ndarray:
    j = s.index("(", i)
    if wektor:
        k = s.index("\n)", j)
        w = re.findall(r"\(([^()]*)\)", s[j + 1:k])
        return np.array([x.split() for x in w[:n]], float)
    k = s.index(")", j)
    return np.array(s[j + 1:k].split(), float)[:n]


def czytaj_pole(case: Path, chwila: str, nazwa: str, n: int) -> dict:
    """Pole wewnętrzne (n wartości, dla φ: liczba ścian wewnętrznych) i surowy blok boundaryField."""
    wym, jedn, wektor, pow_ = POLA[nazwa]
    f = Path(case) / chwila / nazwa
    if not f.exists():
        raise WynikiError("E_BRAK_POLA", f"{chwila}/{nazwa}: brak pliku")
    s = _bez_komentarzy(f.read_text(encoding="utf-8", errors="replace"))
    m = re.search(r"dimensions\s+(\[[^\]]*\])\s*;", s)
    if not m or " ".join(m.group(1).split()) != wym:
        raise WynikiError("E_JEDNOSTKA", f"{chwila}/{nazwa}: wymiary {m.group(1) if m else None}, wymagane {wym} ({jedn})")
    i = s.index("internalField")
    mu = re.match(r"internalField\s+uniform\s+(\([^)]*\)|[-0-9.eE+]+)\s*;", s[i:])
    if mu:
        v = mu.group(1)
        val = np.tile(np.array(v.strip("()").split(), float), (n, 1)) if wektor else np.full(n, float(v))
    else:
        mn = re.match(r"internalField\s+nonuniform\s+List<\w+>\s*(\d+)", s[i:])
        if not mn:
            raise WynikiError("E_BRAK_POLA", f"{chwila}/{nazwa}: brak internalField")
        k = int(mn.group(1))
        if k != n:
            raise WynikiError("E_ROZMIAR", f"{chwila}/{nazwa}: {k} wartości, oczekiwano {n}")
        val = _lista(s, i + mn.end(), n, wektor)
    if len(val) != n:
        raise WynikiError("E_ROZMIAR", f"{chwila}/{nazwa}: odczytano {len(val)} wartości, oczekiwano {n}")
    b = s[s.index("boundaryField"):] if "boundaryField" in s else ""
    return {"wartosci": val, "jednostka": jedn, "boundaryField": b}


def _wpis_platu(boundary: str, plat: str) -> str | None:
    m = re.search(rf"\b{re.escape(plat)}\s*\{{([^{{}}]*)\}}", boundary)
    return m.group(1) if m else None


class Siatka:
    def __init__(self, case: Path):
        pm = Path(case) / "constant" / "polyMesh"
        self.points = czytaj_punkty(pm / "points")
        self.faces = czytaj_sciany(pm / "faces")
        self.owner = czytaj_etykiety(pm / "owner")
        self.boundary = czytaj_boundary(pm / "boundary")
        nei = czytaj_etykiety(pm / "neighbour")
        self.n_kom = int(max(self.owner.max(), nei.max(initial=-1))) + 1
        self.n_wewn = min(int(b["startFace"]) for b in self.boundary.values())
        s = _bez_komentarzy((Path(case) / "0" / "V").read_text(encoding="utf-8"))
        i = s.index("internalField")
        mn = re.match(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)", s[i:])
        self.V = _lista(s, i + mn.end(), int(mn.group(1)), False)
        if self.V.size != self.n_kom:
            raise WynikiError("E_ROZMIAR", f"0/V: {self.V.size} objętości, {self.n_kom} komórek")

    def plat(self, nazwa: str) -> dict:
        if nazwa not in self.boundary:
            raise WynikiError("E_BRAK_POLA_SCIANY", f"płat {nazwa!r} nie istnieje w polyMesh")
        b = self.boundary[nazwa]
        s0, n = int(b["startFace"]), int(b["nFaces"])
        S, _ = geometria_scian(self.points, self.faces[s0:s0 + n])
        A = np.linalg.norm(S, axis=1)
        return {"wlasciciele": self.owner[s0:s0 + n], "pola_m2": A, "A_m2": float(A.sum()), "n_scian": n}


def _wartosci_platu(p_pole: dict, g: dict, pl: str, c: str) -> tuple[np.ndarray, str]:
    """Wartości p na ścianach płata (kolejność polyMesh): zeroGradient → komórka właściciela, `value uniform` → wartość;
    inaczej E_BRAK_POLA_SCIANY."""
    wpis = _wpis_platu(p_pole["boundaryField"], pl)
    if wpis is None:
        raise WynikiError("E_BRAK_POLA_SCIANY", f"{c}/p: brak wpisu płata {pl!r} w boundaryField")
    typ = re.search(r"type\s+(\w+)\s*;", wpis).group(1)
    if typ == "zeroGradient":
        return p_pole["wartosci"][g["wlasciciele"]], typ
    if "value" in wpis and re.search(r"value\s+uniform\s+([-0-9.eE+]+)", wpis):
        return np.full(g["n_scian"], float(re.search(r"value\s+uniform\s+([-0-9.eE+]+)", wpis).group(1))), typ
    raise WynikiError("E_BRAK_POLA_SCIANY", f"{c}/p: płat {pl!r} typu {typ} bez wartości do odczytu")


def wartosci_sciany(case: Path, chwila: str, plat: str, sat: "Siatka | None" = None) -> dict:
    """K12.3: p [Pa, absolutne] na każdej ścianie płata w chwili zapisu (kolejność ścian polyMesh) i czas chwili (uniform/time)."""
    sat = sat or Siatka(case)
    g = sat.plat(plat)
    t = czas_chwili(case, chwila)
    vf, typ = _wartosci_platu(czytaj_pole(case, chwila, "p", sat.n_kom), g, plat, chwila)
    return {"chwila": chwila, "t_s": t, "wartosci": vf, "typ_bc": typ, "n_scian": g["n_scian"], "A_m2": g["A_m2"]}


def seria_scian(case: Path, plat: str, chwile_: list[str], mesh_id: str, zegar: str, t_znacznik_s: float, region: str) -> dict:
    """K12.3: seria pól na płacie dla M12 (`mapowanie.mapuj_historie`): wartości ścian w kolejnych chwilach zapisu, czas zegara CFD
    = uniform/time, znacznik zapłonu w tym zegarze, typ „absolutne”, jednostka Pa, nośnik i mesh_id siatki, z której czytano."""
    sat = Siatka(case)
    ch = [wartosci_sciany(case, c, plat, sat) for c in chwile_]
    return {"mesh_id": mesh_id, "plat": plat, "region": region, "typ": "absolutne", "jednostka": "Pa",
            "zrodlo": f"M10 wyniki_cfd.seria_scian: p na ścianach płata {plat} (boundaryField {ch[0]['typ_bc']}), chwile {chwile_}",
            "nosnik": "dane ścian CFD (boundaryField p)",
            "czas": {"zegar": zegar, "jednostka": "s", "t_znacznik_s": float(t_znacznik_s)},
            "chwile": [{"chwila": c["chwila"], "t_zegar_s": c["t_s"], "wartosci": [float(v) for v in c["wartosci"]]} for c in ch]}


def _stat(v: np.ndarray, V: np.ndarray) -> dict:
    if v.ndim == 2:
        v = np.linalg.norm(v, axis=1)
    return {"srednia_V": float(np.sum(v * V) / np.sum(V)), "min": float(v.min()), "max": float(v.max())}


def eksport(case: Path, wielkosci=("p", "T", "U", "rho", "e", "phi"), platy=("panel_x_max",), wybrane: list[str] | None = None) -> dict:
    """Rekordy wyników dla każdej chwili: per wielkość statystyki albo odmowa z kodem; dane ścian p na płatach."""
    case = Path(case)
    sat = Siatka(case)
    geo = {p: (sat.plat(p) if p in sat.boundary else None) for p in platy}
    rek, chw = [], []
    for c in (wybrane or chwile(case)):
        try:
            t = czas_chwili(case, c)
        except WynikiError as e:
            chw.append({"chwila": c, "status": "ODMOWA", "kod": e.kod, "komunikat": str(e)})
            rek.append({"chwila": c, "t_s": None, "wielkosc": "*", "status": "ODMOWA", "kod": e.kod, "komunikat": str(e)})
            continue
        chw.append({"chwila": c, "t_s": t, "status": "OK"})
        p_pole = None
        for w in wielkosci:
            baza = {"chwila": c, "t_s": t, "wielkosc": w, "jednostka": POLA[w][1], "nosnik": NOSNIK,
                    "typ_cisnienia": "absolutne" if w == "p" else None}
            if c == "0" and w in ("e", "phi", "rho"):
                continue                      # w chwili 0 te pola nie są zapisywane (warunek początkowy)
            try:
                n = sat.n_wewn if POLA[w][3] else sat.n_kom
                pole = czytaj_pole(case, c, w, n)
                if w == "phi":
                    rek.append({**baza, "operator": "suma |φ| po ścianach wewnętrznych", "status": "OK",
                                "wartosc": float(np.sum(np.abs(pole["wartosci"])))})
                    continue
                st = _stat(pole["wartosci"], sat.V)
                rek.append({**baza, "operator": "średnia objętościowa" if w != "U" else "średnia |U| objętościowa", "status": "OK",
                            "wartosc": st["srednia_V"], "min": st["min"], "max": st["max"]})
                if w == "p":
                    p_pole = pole
            except WynikiError as e:
                rek.append({**baza, "status": "ODMOWA", "kod": e.kod, "komunikat": str(e)})
        for pl, g in geo.items():
            baza = {"chwila": c, "t_s": t, "wielkosc": f"p_sciany:{pl}", "jednostka": "Pa", "typ_cisnienia": "absolutne",
                    "operator": "średnia ważona polem ścian płata", "nosnik": "dane ścian CFD (boundaryField p)"}
            try:
                if p_pole is None:
                    raise WynikiError("E_BRAK_POLA", f"{c}: brak pola p — nie można odczytać ściany {pl}")
                if g is None:
                    raise WynikiError("E_BRAK_POLA_SCIANY", f"płat {pl!r} nie istnieje w polyMesh")
                vf, typ = _wartosci_platu(p_pole, g, pl, c)
                rek.append({**baza, "status": "OK", "wartosc": float(np.sum(vf * g["pola_m2"]) / g["A_m2"]), "A_m2": g["A_m2"],
                            "n_scian": g["n_scian"], "typ_bc": typ})
            except WynikiError as e:
                rek.append({**baza, "status": "ODMOWA", "kod": e.kod, "komunikat": str(e)})
    return {"chwile": chw, "rekordy": rek, "n_komorek": sat.n_kom, "V_m3": float(sat.V.sum()),
            "platy": {p: ({"A_m2": g["A_m2"], "n_scian": g["n_scian"]} if g else None) for p, g in geo.items()}}


def zapisz_csv(eks: dict, path: Path, run_id: str) -> None:
    kol = ["run_id", "chwila", "t_s", "wielkosc", "operator", "wartosc", "jednostka", "typ_cisnienia", "nosnik", "status", "kod"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(kol)
        for r in eks["rekordy"]:
            w.writerow([run_id] + [("" if r.get(k) is None else (repr(float(r[k])) if k in ("t_s", "wartosc") else r[k])) for k in kol[1:]])


def rekord(eks: dict, chwila: str, wielkosc: str) -> dict:
    return next(r for r in eks["rekordy"] if r["chwila"] == chwila and r["wielkosc"] == wielkosc)


def czytaj_postprocessing(path: Path) -> dict:
    """Plik .dat obiektu funkcyjnego (volFieldValue / surfaceFieldValue): {nazwa kolumny: tablica}."""
    nag, wiersze = None, []
    for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("#"):
            k = ln.lstrip("#").split()
            if k and k[0] == "Time":
                nag = k
            continue
        if ln.strip():
            wiersze.append([float(x) for x in ln.split()])
    a = np.array(wiersze, float)
    return {k: a[:, i] for i, k in enumerate(nag)} if nag else {}
