"""M14 Virtual Sensors (K06.4: T16 + T47; F10): sondy wirtualne z jawnym typem obserwacji, operatorem, ramą i flagą.

Kryteria: raporty/K06_4_specyfikacja.md. Zasady:
- typy obserwacji są rozłączne: wartość lokalna (punkt), średnia powierzchniowa (płat), średnia komory (0D M09), kąt zawiasu (M12);
- pozycja sondy: oryginał w ramie (frame_id) i położenie w ramie siatki x = origin + Σ lᵢ·eᵢ; rekord niesie oba i błąd odtworzenia
  (odległość punktu żądanego od punktu, którego wartość podano);
- nośniki: `vtk_pvd` (pole w węzłach VTU, indeks czasu PVD; punkt = interpolacja liniowa P1 w czworościanach podziału komórki,
  płat = średnia ważona polem ścian brzegowych na płaszczyźnie), `openfoam_probes` (wartość komórki z pliku probes),
  `zerod_serie` (średnia komory 0D przez zerod.obserwacja), `historia_M12` (w V1 brak),
  `openfoam_pola` (WIZ-01.2: pola chwil zapisu przypadku OpenFOAM przez adapter M10; typ `maksimum_domeny`, operator
  „maksimum po komórkach internalMesh”, przyrost komórka po komórce od pola t₀; rekord niesie komórkę maksimum i jej środek);
- błędy definicji (rama, nośnik, płat, typ, odniesienie) → SondyError przed próbkowaniem; błędy próbkowania → flaga rekordu
  bez wartości: E_SONDA_POZA_DOMENA, E_BRAK_PROBKI (brak chwili lub pliku; bez interpolacji w czasie), E_TYP_OBSERWACJI
  (np. punkt z 0D), E_ODNIESIENIE (brak próbki w chwili zapłonu dla przyrostu), E_BRAK_HISTORII_M12, E_SONDY, E_PLAT.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from . import dataset, fala, oss, zerod
from . import wyniki_cfd as wc

TYPY = ("wartosc_lokalna", "srednia_powierzchniowa", "srednia_komory", "kat_zawiasu", "maksimum_domeny")
RODZAJE = ("vtk_pvd", "openfoam_probes", "zerod_serie", "historia_M12", "openfoam_pola")
OPERATORY = {  # (typ obserwacji, rodzaj nośnika) → operator; brak pary → E_TYP_OBSERWACJI
    ("wartosc_lokalna", "vtk_pvd"): "interpolacja_liniowa_P1",
    ("wartosc_lokalna", "openfoam_probes"): "wartosc_komorki",
    ("srednia_powierzchniowa", "vtk_pvd"): "srednia_wazona_polem",
    ("srednia_komory", "zerod_serie"): zerod.TYP,
    ("kat_zawiasu", "historia_M12"): "historia_przyjeta_M12",
    ("maksimum_domeny", "openfoam_pola"): "maksimum_po_komorkach",     # WIZ-01.2: tylko pola CFD; 0D/punkt/płat nie mają domeny komórek
}
TOL_BARY = 1e-9
TOL_PLASZCZYZNY = 1e-9
TOL_CZASU = 1e-12
TOL_POZYCJI_PROBES = 1e-9
TOL_RAMY = 1e-9
HEX_TET = ((0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6))
HEX_SCIANY = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
KOLUMNY = ["sensor_id", "typ_obserwacji", "operator", "wielkosc", "jednostka", "typ_cisnienia", "odniesienie", "frame_id",
           "xyz_rama_m", "xyz_siatki_m", "blad_pozycji_m", "plat", "A_plat_m2", "region", "chwila", "t_s", "wartosc", "flaga",
           "nosnik", "zrodlo", "zrodlo_sha256", "komunikat", "komorka", "zrodlo_run_id"]


class SondyError(ValueError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


# ---------------------------------------------------------------- karta, ramy
def wczytaj_karte(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _rama(karta: dict, fid) -> dict:
    r = karta.get("ramy", {}).get(fid)
    if r is None:
        raise SondyError("E_RAMA", f"nieznana rama {fid!r}")
    E = np.asarray(r["osie"], float)
    if E.shape != (3, 3) or np.abs(E @ E.T - np.eye(3)).max() > TOL_RAMY or abs(np.linalg.det(E) - 1.0) > TOL_RAMY:
        raise SondyError("E_RAMA", f"rama {fid!r}: osie nie są ortonormalne i prawoskrętne")
    return {"origin_m": np.asarray(r["origin_m"], float), "osie": E}


def do_siatki(rama: dict, l) -> np.ndarray:
    """x_siatki = origin + Σ lᵢ·eᵢ (eᵢ = wiersze macierzy osi, zapisane w ramie siatki)."""
    return rama["origin_m"] + rama["osie"].T @ np.asarray(l, float)


def do_ramy(rama: dict, x) -> np.ndarray:
    return rama["osie"] @ (np.asarray(x, float) - rama["origin_m"])


def sprawdz_karte(karta: dict) -> None:
    """Błędy definicji → SondyError przed próbkowaniem (0 rekordów)."""
    nos = karta.get("nosniki", {})
    for nid, n in nos.items():
        if n.get("rodzaj") not in RODZAJE:
            raise SondyError("E_NOSNIK", f"nośnik {nid!r}: rodzaj {n.get('rodzaj')!r}")
    widziane = set()
    for s in karta.get("sondy", []):
        sid = s.get("sensor_id")
        if not sid or sid in widziane:
            raise SondyError("E_TYP", f"brak lub powtórzony sensor_id {sid!r}")
        widziane.add(sid)
        if s.get("typ_obserwacji") not in TYPY:
            raise SondyError("E_TYP", f"{sid}: typ obserwacji {s.get('typ_obserwacji')!r}")
        if s.get("nosnik") not in nos:
            raise SondyError("E_NOSNIK", f"{sid}: nieznany nośnik {s.get('nosnik')!r}")
        if s["typ_obserwacji"] == "wartosc_lokalna":
            _rama(karta, s.get("frame_id"))
            if np.asarray(s.get("xyz_m"), float).shape != (3,):
                raise SondyError("E_TYP", f"{sid}: położenie xyz_m musi mieć 3 współrzędne")
        if nos[s["nosnik"]]["rodzaj"] == "openfoam_pola" and s.get("pole", nos[s["nosnik"]].get("pole")) not in wc.POLA:
            raise SondyError("E_TYP", f"{sid}: pole {s.get('pole', nos[s['nosnik']].get('pole'))!r} spoza adaptera M10 {sorted(wc.POLA)}")
        if s["typ_obserwacji"] == "srednia_powierzchniowa" and s.get("plat") not in nos[s["nosnik"]].get("platy", {}):
            raise SondyError("E_PLAT", f"{sid}: płat {s.get('plat')!r} nie jest zdefiniowany w nośniku {s['nosnik']!r}")
        tc = s.get("typ_cisnienia")
        if tc is not None:
            if tc not in dataset.PRESSURE_TYPES:
                raise SondyError("E_ODNIESIENIE", f"{sid}: typ ciśnienia {tc!r} spoza {dataset.PRESSURE_TYPES}")
            if tc == "wzgledem_otoczenia" and "p_otoczenia_Pa" not in s:
                raise SondyError("E_ODNIESIENIE", f"{sid}: nadciśnienie względem otoczenia bez p_otoczenia_Pa")
            if tc == "przyrost" and "t_zaplonu_s" not in nos[s["nosnik"]] and "t_zaplonu_s" not in s:
                raise SondyError("E_ODNIESIENIE", f"{sid}: przyrost bez chwili zapłonu t_zaplonu_s")


# ---------------------------------------------------------------- geometria pola VTK
def _sha(path: Path, cache: dict) -> str:
    p = Path(path)
    if p not in cache:
        cache[p] = hashlib.sha256(p.read_bytes()).hexdigest()
    return cache[p]


def tety(d: dict) -> np.ndarray:
    k = d["komorki"]
    conn, off, typ = k["connectivity"].astype(int), k["offsets"].astype(int), k["types"].astype(int)
    st = np.concatenate([[0], off[:-1]])
    out = []
    for a, b, t in zip(st, off, typ):
        c = conn[a:b]
        if t == 12 and c.size == 8:
            out += [c[list(q)] for q in HEX_TET]
        elif t == 10 and c.size == 4:
            out.append(c)
        else:
            raise SondyError("E_TYP_KOMORKI", f"komórka VTK typu {t} ({c.size} węzłów) nieobsługiwana (12 = heksaedr, 10 = czworościan)")
    return np.asarray(out, int)


def lokalizuj(P: np.ndarray, T: np.ndarray, x) -> tuple[int, np.ndarray] | None:
    """Czworościan zawierający punkt i współrzędne barycentryczne (λ ≥ −tol); None = poza domeną."""
    x = np.asarray(x, float)
    V = P[T]                                   # (n, 4, 3)
    M = np.transpose(V[:, 1:, :] - V[:, :1, :], (0, 2, 1))
    l123 = np.linalg.solve(M, (x - V[:, 0, :])[..., None])[..., 0]
    lam = np.column_stack([1.0 - l123.sum(axis=1), l123])
    ok = np.flatnonzero(np.all(lam >= -TOL_BARY, axis=1))
    if ok.size == 0:
        return None
    i = int(ok[0])
    return i, lam[i]


def wartosc_punktu(P: np.ndarray, T: np.ndarray, v: np.ndarray, x) -> float | None:
    h = lokalizuj(P, T, x)
    if h is None:
        return None
    i, lam = h
    return float(lam @ v[T[i]])


def sciany_platu(P: np.ndarray, d: dict, plat: dict) -> np.ndarray:
    """Ściany brzegowe (występujące w jednej komórce) leżące na płaszczyźnie os = wartość."""
    k = d["komorki"]
    conn, off = k["connectivity"].astype(int), k["offsets"].astype(int)
    st = np.concatenate([[0], off[:-1]])
    os_ = "xyz".index(plat["os"])
    w = float(plat["wartosc_m"])
    licz, sc = {}, []
    for a, b in zip(st, off):
        c = conn[a:b]
        for f in HEX_SCIANY:
            q = c[list(f)]
            klucz = tuple(sorted(q.tolist()))
            licz[klucz] = licz.get(klucz, 0) + 1
            if np.all(np.abs(P[q, os_] - w) <= TOL_PLASZCZYZNY):
                sc.append(q)
    return np.asarray([q for q in sc if licz[tuple(sorted(q.tolist()))] == 1], int)


def srednia_platu(P: np.ndarray, S: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    """Średnia ważona polem: czworokąt = 2 trójkąty, całka trójkąta = pole · średnia wierzchołków (dokładna dla pola liniowego)."""
    calka, A = 0.0, 0.0
    for q in S:
        for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
            a = 0.5 * float(np.linalg.norm(np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])))
            calka += a * float(np.mean(v[list(t)]))
            A += a
    return calka / A, A


class PoleVTK:
    def __init__(self, katalog: Path, nos: dict):
        self.katalog = Path(katalog)
        self.nos = nos
        self.pvd = self.katalog / nos["pvd"]
        self.indeks = oss.read_pvd(self.pvd)
        self._c = {}

    def chwila(self, t: float):
        """(plik, dane VTU, czworościany) albo None, gdy chwili nie ma w indeksie lub brak pliku."""
        hit = [f for f, tt in self.indeks if abs(tt - float(t)) <= TOL_CZASU * max(1.0, abs(float(t)))]
        if len(hit) != 1 or not (self.katalog / hit[0]).exists():
            return None
        f = self.katalog / hit[0]
        if f not in self._c:
            d = oss.read_vtu(f)
            self._c[f] = (f, d, tety(d))
        return self._c[f]


# ---------------------------------------------------------------- rekordy
def _xyz(v) -> str | None:
    return None if v is None else " ".join(repr(float(a)) for a in v)


def _odniesienie(s: dict, nos: dict, v: float, ref: float | None, t0) -> tuple[float, str]:
    tc = s.get("typ_cisnienia")
    if tc == "absolutne":
        return v, "ciśnienie absolutne (wartość nośnika)"
    if tc == "przyrost":
        return v - ref, f"p(t₀ = {t0!r} s) tej samej sondy = {ref!r} Pa"
    return v - float(s["p_otoczenia_Pa"]), f"p_otoczenia = {float(s['p_otoczenia_Pa'])!r} Pa"


def _vtk(s: dict, nos: dict, pole: PoleVTK, baza: dict, sha: dict) -> list[dict]:
    chwile = [float(t) for t in s.get("chwile_s", nos["chwile_s"])]
    typ = s["typ_obserwacji"]
    platy = nos.get("platy", {})

    def probka(t):
        c = pole.chwila(t)
        if c is None:
            return {"flaga": "E_BRAK_PROBKI", "komunikat": f"brak chwili {t!r} s w indeksie {pole.pvd.name} lub brak pliku",
                    "zrodlo": f"{nos['zrodlo']}/{nos['pvd']}", "zrodlo_sha256": _sha(pole.pvd, sha)}
        f, d, T = c
        zr = {"chwila": f.name, "zrodlo": f"{nos['zrodlo']}/{f.name}", "zrodlo_sha256": _sha(f, sha)}
        if nos["pole"] not in d["PointData"]:
            return {**zr, "flaga": "E_BRAK_PROBKI", "komunikat": f"{f.name}: brak pola {nos['pole']!r} w PointData"}
        P, v = d["punkty"], np.asarray(d["PointData"][nos["pole"]], float)
        if typ == "wartosc_lokalna":
            w = wartosc_punktu(P, T, v, baza["_x"])
            if w is None:
                return {**zr, "flaga": "E_SONDA_POZA_DOMENA", "komunikat": f"punkt {baza['xyz_siatki_m']} m poza komórkami pola"}
            return {**zr, "flaga": "OK", "v": w, "blad_pozycji_m": 0.0}
        S = sciany_platu(P, d, platy[s["plat"]])
        if S.size == 0:
            return {**zr, "flaga": "E_PLAT", "komunikat": f"płat {s['plat']!r}: brak ścian brzegowych na płaszczyźnie"}
        w, A = srednia_platu(P, S, v)
        return {**zr, "flaga": "OK", "v": w, "A_plat_m2": A}

    ref, t0 = None, None
    if s.get("typ_cisnienia") == "przyrost":
        t0 = float(s.get("t_zaplonu_s", nos.get("t_zaplonu_s")))
        r0 = probka(t0)
        ref = r0.get("v") if r0["flaga"] == "OK" else None
    out = []
    for t in chwile:
        r = probka(t)
        rec = {**baza, "chwila": r.get("chwila"), "t_s": t, "zrodlo": r["zrodlo"], "zrodlo_sha256": r["zrodlo_sha256"],
               "flaga": r["flaga"], "komunikat": r.get("komunikat"), "wartosc": None}
        if "A_plat_m2" in r:
            rec["A_plat_m2"] = r["A_plat_m2"]
        if "blad_pozycji_m" in r:
            rec["blad_pozycji_m"] = r["blad_pozycji_m"]
        if s.get("typ_cisnienia") == "przyrost" and ref is None:
            rec.update(flaga="E_ODNIESIENIE", komunikat=f"brak próbki tej sondy w chwili zapłonu t₀ = {t0!r} s — przyrostu nie liczę"
                       + (f" (ta chwila: {r['flaga']})" if r["flaga"] != "OK" else ""))
        elif r["flaga"] == "OK":
            rec["wartosc"], rec["odniesienie"] = _odniesienie(s, nos, r["v"], ref, t0)
        out.append(rec)
    return out


def _probes(s: dict, nos: dict, katalog: Path, baza: dict, sha: dict) -> list[dict]:
    sd = fala.czytaj_sondy(katalog)
    f = Path(katalog) / fala.SONDY_DIR / nos["pole"]
    zr = {"zrodlo": f"{nos['zrodlo']}/{fala.SONDY_DIR}/{nos['pole']}", "zrodlo_sha256": _sha(f, sha)}
    dist = np.linalg.norm(sd["polozenia"] - baza["_x"], axis=1)
    j = int(np.argmin(dist))
    if dist[j] > TOL_POZYCJI_PROBES:
        return [{**baza, **zr, "chwila": None, "t_s": None, "wartosc": None, "flaga": "E_SONDY",
                 "komunikat": f"brak kolumny probes w położeniu {baza['xyz_siatki_m']} m (najbliższa {dist[j]:.3g} m)"}]
    kom = fala.komorka_sondy(katalog, baza["_x"])
    seria = sd[nos["pole"]][:, j]
    out = []
    for t, v in zip(sd["t"], seria):
        ok = bool(np.isfinite(v))
        rec = {**baza, **zr, "chwila": None, "t_s": float(t), "blad_pozycji_m": kom["odleglosc_m"],
               "flaga": "OK" if ok else "E_BRAK_PROBKI", "komunikat": None if ok else "wartość nieskończona", "wartosc": None}
        if ok:
            rec["wartosc"], rec["odniesienie"] = _odniesienie(s, nos, float(v), None, None)
        out.append(rec)
    return out


def _zerod(s: dict, nos: dict, katalog: Path, baza: dict, sha: dict) -> list[dict]:
    f = Path(katalog) / nos["plik"]
    w = zerod.wczytaj_serie(f)
    zr = {"zrodlo": f"{nos['zrodlo']}/{nos['plik']}", "zrodlo_sha256": _sha(f, sha)}
    wynik = {"nosnik": w["meta"].get("nosnik", ""), **{k: v for k, v in w.items() if k != "meta"}}
    pol = s.get("xyz_m") if s["typ_obserwacji"] == "wartosc_lokalna" else None
    ob = zerod.obserwacja(wynik, nos["wielkosc"], s["typ_obserwacji"], region=s.get("region"), polozenie_m=pol)
    if ob["status"] != "ok":
        return [{**baza, **zr, "chwila": None, "t_s": None, "wartosc": None, "flaga": "E_TYP_OBSERWACJI",
                 "komunikat": f"0D ({ob['kod']}): {ob.get('powod')}"}]
    baza = {**baza, "region": ob["nosnik"]}
    return [{**baza, **zr, "chwila": None, "t_s": t, "wartosc": v, "flaga": "OK", "komunikat": None,
             "odniesienie": "ciśnienie absolutne (średnia komory 0D)"} for t, v in zip(ob["t_s"], ob["wartosci"])]


def maksimum_komorek(v: np.ndarray, v0: np.ndarray | None = None) -> tuple[float, int]:
    """Operator `maksimum_po_komorkach`: max_i (v_i − v0_i) (v0 = None: max_i v_i) i numer komórki maksimum."""
    w = np.asarray(v, float) if v0 is None else np.asarray(v, float) - np.asarray(v0, float)
    i = int(np.argmax(w))
    return float(w[i]), i


def srodki_komorek(case: Path, n: int) -> np.ndarray:
    """Środki komórek z pola 0/C (writeCellCentres), n × 3."""
    s = wc._bez_komentarzy((Path(case) / "0" / "C").read_text(encoding="utf-8"))
    i = s.index("internalField")
    m = re.match(r"internalField\s+nonuniform\s+List<vector>\s*(\d+)", s[i:])
    if not m or int(m.group(1)) != n:
        raise SondyError("E_SONDY", f"0/C: brak listy {n} środków komórek")
    return wc._lista(s, i + m.end(), n, True)


def _pola(s: dict, nos: dict, katalog: Path, baza: dict, sha: dict) -> list[dict]:
    """Maksimum po komórkach domeny z pól chwil zapisu (adapter M10). Bez interpolacji w czasie: chwila spoza zapisów → E_BRAK_PROBKI."""
    case = Path(katalog)
    pole = s.get("pole", nos.get("pole"))
    sat = wc.Siatka(case)
    n = sat.n_kom
    C = srodki_komorek(case, n)
    zapisy = wc.chwile(case)
    baza = {**baza, "region": f"domena: wszystkie komórki internalMesh ({n})", "zrodlo_run_id": nos.get("run_id"),
            "jednostka": wc.POLA[pole][1], "wielkosc": s.get("wielkosc", nos.get("wielkosc", pole))}

    def czytaj(t: float):
        hit = [c for c in zapisy if abs(float(c) - float(t)) <= TOL_CZASU * max(1.0, abs(float(t)))]
        if len(hit) != 1:
            return None, {"flaga": "E_BRAK_PROBKI", "komunikat": f"chwila {t!r} s nie jest zapisem pól (zapisy {zapisy}); bez interpolacji"}
        c = hit[0]
        f = case / c / pole
        zr = {"chwila": c, "zrodlo": f"{nos['zrodlo']}/{c}/{pole}", "zrodlo_sha256": _sha(f, sha) if f.exists() else None}
        try:
            wc.czas_chwili(case, c)
            return wc.czytaj_pole(case, c, pole, n)["wartosci"], zr
        except wc.WynikiError as e:
            return None, {**zr, "flaga": "E_BRAK_PROBKI", "komunikat": str(e)}

    chwile = [float(t) for t in (s.get("chwile_s") or nos.get("chwile_s") or [float(c) for c in zapisy])]
    tc = s.get("typ_cisnienia")
    v0, t0, z0 = None, None, None
    if tc == "przyrost":
        t0 = float(s.get("t_zaplonu_s", nos.get("t_zaplonu_s")))
        v0, z0 = czytaj(t0)
    out = []
    for t in chwile:
        v, zr = czytaj(t)
        rec = {**baza, "chwila": zr.get("chwila"), "t_s": t, "zrodlo": zr.get("zrodlo"), "zrodlo_sha256": zr.get("zrodlo_sha256"),
               "flaga": zr.get("flaga", "OK"), "komunikat": zr.get("komunikat"), "wartosc": None}
        if v is not None and tc == "przyrost" and v0 is None:
            rec.update(flaga="E_ODNIESIENIE", komunikat=f"brak pola {pole} w chwili zapłonu t₀ = {t0!r} s ({z0.get('komunikat')}) — przyrostu nie liczę")
        elif v is not None:
            if tc == "przyrost":
                w, i = maksimum_komorek(v, v0)
                rec["odniesienie"] = f"pole {pole}(t₀ = {t0!r} s) tej samej komórki ({z0['zrodlo']})"
            elif tc == "wzgledem_otoczenia":
                w, i = maksimum_komorek(v, np.full(n, float(s["p_otoczenia_Pa"])))
                rec["odniesienie"] = f"p_otoczenia = {float(s['p_otoczenia_Pa'])!r} Pa"
            else:
                w, i = maksimum_komorek(v)
                rec["odniesienie"] = "ciśnienie absolutne (wartość pola)" if tc == "absolutne" else None
            rec.update(wartosc=w, komorka=i, xyz_siatki_m=[float(a) for a in C[i]], frame_id="siatka")
        out.append(rec)
    return out


def rekordy(karta: dict, katalogi: dict) -> list[dict]:
    """Rekordy wszystkich sond karty. katalogi: nośnik → katalog z plikami (kopia wejścia przebiegu)."""
    sprawdz_karte(karta)
    sha, pola, out = {}, {}, []
    for s in karta["sondy"]:
        nid = s["nosnik"]
        nos = karta["nosniki"][nid]
        typ = s["typ_obserwacji"]
        oper = OPERATORY.get((typ, nos["rodzaj"]))
        baza = {k: None for k in KOLUMNY}
        baza.update({"sensor_id": s["sensor_id"], "typ_obserwacji": typ, "operator": oper or f"brak operatora {typ} dla {nos['rodzaj']}",
                     "wielkosc": s.get("wielkosc", nos.get("wielkosc")), "jednostka": s.get("jednostka", nos.get("jednostka")),
                     "typ_cisnienia": s.get("typ_cisnienia"), "nosnik": f"{nid}: {nos.get('opis', nos['rodzaj'])}",
                     "plat": s.get("plat"), "region": s.get("region"), "_x": None})
        if typ == "wartosc_lokalna":
            r = _rama(karta, s["frame_id"])
            x = do_siatki(r, s["xyz_m"])
            baza.update({"frame_id": s["frame_id"], "xyz_rama_m": [float(a) for a in s["xyz_m"]], "xyz_siatki_m": [float(a) for a in x], "_x": x})
        if typ == "kat_zawiasu" or nos["rodzaj"] == "historia_M12":
            kat = katalogi.get(nid)
            if kat is None or nos.get("zrodlo") is None:
                out += [{**baza, "chwila": None, "t_s": float(t), "wartosc": None, "flaga": "E_BRAK_HISTORII_M12",
                         "komunikat": "brak przyjętej historii kąta M12 (V2: M11/M12); kąt nie jest podstawiany"} for t in s.get("chwile_s", [None])]
                continue
        if nos["rodzaj"] == "zerod_serie":
            out += _zerod(s, nos, katalogi[nid], baza, sha)
        elif oper is None:
            out += [{**baza, "chwila": None, "t_s": (None if t is None else float(t)), "wartosc": None, "flaga": "E_TYP_OBSERWACJI",
                     "komunikat": f"typ {typ} nie jest dostępny z nośnika {nos['rodzaj']}"} for t in s.get("chwile_s", [None])]
        elif nos["rodzaj"] == "vtk_pvd":
            if nid not in pola:
                pola[nid] = PoleVTK(katalogi[nid], nos)
            out += _vtk(s, nos, pola[nid], baza, sha)
        elif nos["rodzaj"] == "openfoam_probes":
            out += _probes(s, nos, katalogi[nid], baza, sha)
        elif nos["rodzaj"] == "openfoam_pola":
            out += _pola(s, nos, katalogi[nid], baza, sha)
    for r in out:
        r.pop("_x", None)
    return out


# ---------------------------------------------------------------- zapis
def _pole_csv(r: dict, k: str) -> str:
    v = r.get(k)
    if v is None:
        return ""
    if k in ("xyz_rama_m", "xyz_siatki_m"):
        return _xyz(v)
    if isinstance(v, float) or k in ("t_s", "wartosc", "blad_pozycji_m", "A_plat_m2"):
        return repr(float(v))
    return str(v)


def zapisz_csv(rek: list[dict], path: Path, run_id: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["run_id"] + KOLUMNY)
        for r in rek:
            w.writerow([run_id] + [_pole_csv(r, k) for k in KOLUMNY])


def czytaj_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def metadane(karta: dict, rek: list[dict]) -> dict:
    """sensor.json: definicje, ramy, położenie oryginalne i w siatce, błąd odtworzenia (powrót do ramy i błąd pozycji rekordów)."""
    sondy = []
    for s in karta["sondy"]:
        nos = karta["nosniki"][s["nosnik"]]
        d = {"sensor_id": s["sensor_id"], "typ_obserwacji": s["typ_obserwacji"], "nosnik": s["nosnik"],
             "operator": OPERATORY.get((s["typ_obserwacji"], nos["rodzaj"])), "typ_cisnienia": s.get("typ_cisnienia"),
             "plat": s.get("plat"), "region": s.get("region"),
             "flagi": sorted({r["flaga"] for r in rek if r["sensor_id"] == s["sensor_id"]})}
        if s["typ_obserwacji"] == "wartosc_lokalna":
            r = _rama(karta, s["frame_id"])
            x = do_siatki(r, s["xyz_m"])
            l2 = do_ramy(r, x)
            bp = [r_["blad_pozycji_m"] for r_ in rek if r_["sensor_id"] == s["sensor_id"] and r_.get("blad_pozycji_m") is not None]
            d.update({"frame_id": s["frame_id"], "xyz_rama_m": [float(a) for a in s["xyz_m"]], "xyz_siatki_m": x.tolist(),
                      "powrot_do_ramy_m": l2.tolist(), "blad_powrotu_m": float(np.linalg.norm(l2 - np.asarray(s["xyz_m"], float))),
                      "blad_pozycji_max_m": (max(bp) if bp else None)})
        sondy.append(d)
    return {"rama_siatki": karta.get("rama_siatki"), "ramy": karta["ramy"], "sondy": sondy,
            "nosniki": {k: {kk: v.get(kk) for kk in ("rodzaj", "zrodlo", "opis", "jednostka", "typ_cisnienia")} for k, v in karta["nosniki"].items()}}
