"""Przebieg K15.2a (B2, część 1) — karta demo V3, model geometryczny OCC, niezależne odczyty eksportu, T36, widok do sceny C2.

Uruchomienie:  python -X utf8 -m arcflash.k15_2a [--runs runs]
Kryteria: raporty/K15_2a_specyfikacja.md. Model czyta tylko kartę demo (zrodla/karty_V3/DEMO-V3.json) i kartę źródłową NIST-2-19.
Trzy objętości (dwa przedziały obudowy i otoczenie) to osobne bryły OCC; płaty (otwór przegrody, klapa, panel) odciśnięte w ścianie
swojej bryły (fragmentacja tylko w obrębie bryły). Karta bez jednostki wymiaru albo bez osi zawiasu klapy nie daje eksportu.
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

from .geometry import rigid_transform
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file
from .readback import parse_msh22

KARTA_REL = "zrodla/karty_V3/DEMO-V3.json"
SPEC_REL = "raporty/K15_2a_specyfikacja.md"
ETYKIETY = ("publikacja podaje", "wybór agenta")
SCIANY = {"przedzial_wylacznika": "sciany_wyl", "przedzial_luku": "sciany_luk"}
LIMIT_V = 1e-3          # T36: błąd V ≤ 0,1%
LIMIT_A = 1e-3          # K3: błąd pola ≤ 0,1%
TOL_N = 1e-9            # K3: cos ≥ 1 − 1e-9
TOL_POL = 1e-6          # K5, K6: ≤ 1 µm
TOL_PARY = 1e-12        # K4: pary portów (jak port_cfd.TOL_PARY)
TOL_BB = 1e-6           # OCC poszerza obwiednie o ~1e-7 m
H_OBUDOWA, H_OTOCZENIE = 0.1, 0.6
PRZESUNIECIE_SYN = (0.1, 0.0, 0.0)
INCH = 0.0254


class K152Error(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


# ======================= karta =======================
def _liczby(v, n: int | None, co: str):
    w = v if isinstance(v, list) else [v]
    if (n is not None and len(w) != n) or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in w):
        raise K152Error("E_GEOMETRIA", f"{co}: oczekiwano {n or 1} liczb, jest {v!r}")
    return [float(x) for x in w] if isinstance(v, list) else float(v)


def _m(d: dict, k: str, co: str, n: int | None = None):
    """Wymiar w metrach: klucz `<k>_m`; klucz bez jednostki → E_JEDNOSTKA (T36: brak jednostki blokuje eksport)."""
    if f"{k}_m" in d:
        return _liczby(d[f"{k}_m"], n, f"{co}.{k}_m")
    if k in d:
        raise K152Error("E_JEDNOSTKA", f"{co}.{k}: wymiar bez jednostki")
    raise K152Error("E_GEOMETRIA", f"{co}: brak pola {k}_m")


def sprawdz_pochodzenie(k: dict, root: Path) -> dict:
    """K1: etykiety pól, uzasadnienie i wpływ wyborów agenta, pola źródła dosłownie i SHA karty źródłowej."""
    pola = k.get("pola") or {}
    for n, p in pola.items():
        poch = p.get("pochodzenie") or {}
        e = poch.get("etykieta")
        if e not in ETYKIETY:
            raise K152Error("E_POCHODZENIE", f"{n}: etykieta {e!r} spoza {ETYKIETY}")
        if e == "wybór agenta" and not (str(poch.get("uzasadnienie") or "").strip() and str(poch.get("wplyw") or "").strip()):
            raise K152Error("E_POCHODZENIE", f"{n}: wybór agenta bez uzasadnienia lub wpływu")
    zr = k.get("zrodlo") or {}
    p_zr = root / zr.get("karta", "")
    if not p_zr.is_file() or sha256_file(p_zr) != zr.get("sha256"):
        raise K152Error("E_ZRODLO", f"karta źródłowa {zr.get('karta')!r}: brak pliku albo SHA różny od zapisanego")
    nist = json.loads(p_zr.read_text(encoding="utf-8"))["pola"]
    for n in zr.get("pola_dosłownie") or []:
        if n not in pola or pola[n] != nist.get(n) or pola[n]["pochodzenie"]["etykieta"] != "publikacja podaje":
            raise K152Error("E_ZRODLO", f"{n}: pole różne od karty źródłowej")
    if "geometria.zewnetrzne_m" not in zr.get("pola_dosłownie", []):
        raise K152Error("E_ZRODLO", "wymiary zewnętrzne nie pochodzą dosłownie z karty źródłowej")
    return {"n_pol": len(pola), "etykiety": {e: sum(p["pochodzenie"]["etykieta"] == e for p in pola.values()) for e in ETYKIETY},
            "dosłownie": list(zr["pola_dosłownie"]), "karta_zrodla": zr["karta"], "sha256_zrodla": zr["sha256"]}


def _w_przedziale(a: float, lo: float, hi: float) -> bool:
    return lo + TOL_POL < a < hi - TOL_POL


def wczytaj_karte(path: Path, root: Path = ROOT) -> dict:
    """Karta demo → opis geometrii (regiony, płaty, oś zawiasu, sondy). Odmowy z kodem; nic nie zapisuje."""
    k = json.loads(Path(path).read_text(encoding="utf-8"))
    poch = sprawdz_pochodzenie(k, root)
    pola = k["pola"]
    if "geometria.zewnetrzne" in pola:
        raise K152Error("E_JEDNOSTKA", "geometria.zewnetrzne: wymiar bez jednostki")
    W, L, H = _liczby(pola["geometria.zewnetrzne_m"]["wartosc"], 3, "geometria.zewnetrzne_m")
    dl = _m(pola["geometria.dlugosc_wybor"]["wartosc"], "dlugosc", "geometria.dlugosc_wybor")
    if abs(dl - L) > TOL_POL:
        raise K152Error("E_GEOMETRIA", f"wybrana długość {dl} m ≠ wymiar zewnętrzny {L} m")
    pz = pola["przedzialy"]["wartosc"]
    yp = _m(pz, "przegroda_y", "przedzialy")
    wyl, luk = pz["przedzial_wylacznika"], pz["przedzial_luku"]
    zakresy = [(_m(wyl, "y_od", "przedzial_wylacznika"), _m(wyl, "y_do", "przedzial_wylacznika")),
               (_m(luk, "y_od", "przedzial_luku"), _m(luk, "y_do", "przedzial_luku"))]
    if not (abs(zakresy[0][0]) <= TOL_POL and abs(zakresy[0][1] - yp) <= TOL_POL and abs(zakresy[1][0] - yp) <= TOL_POL
            and abs(zakresy[1][1] - L) <= TOL_POL and 0 < yp < L):
        raise K152Error("E_GEOMETRIA", f"przedziały {zakresy} nie dzielą obudowy [0; {L}] przegrodą {yp}")
    ot = pola["otoczenie"]["wartosc"]
    o0 = [_m(ot, "x_od", "otoczenie"), _m(ot, "y_od", "otoczenie"), _m(ot, "z_od", "otoczenie")]
    bok = _m(ot, "bok", "otoczenie")
    reg = {wyl["nazwa"]: {"lo": [0.0, 0.0, 0.0], "hi": [W, yp, H]}, luk["nazwa"]: {"lo": [0.0, yp, 0.0], "hi": [W, L, H]},
           ot["nazwa"]: {"lo": o0, "hi": [o0[0] + bok, o0[1] + bok, o0[2] + bok]}}
    if abs(o0[2] - H) > TOL_POL:
        raise K152Error("E_GEOMETRIA", f"otoczenie: podłoga z = {o0[2]} m ≠ dach obudowy {H} m")
    sciany = {wyl["nazwa"]: SCIANY["przedzial_wylacznika"], luk["nazwa"]: SCIANY["przedzial_luku"], ot["nazwa"]: ot["sciany"]}
    platy = []

    def plat(nazwa, region, os_, wartosc, lo2, hi2):
        if region not in reg:
            raise K152Error("E_NAZWA", f"płat {nazwa}: region {region!r} nieznany")
        r = reg[region]
        c = 0.5 * (r["lo"][os_] + r["hi"][os_])
        if min(abs(wartosc - r["lo"][os_]), abs(wartosc - r["hi"][os_])) > TOL_POL:
            raise K152Error("E_GEOMETRIA", f"płat {nazwa}: płaszczyzna {'xyz'[os_]} = {wartosc} nie jest ścianą regionu {region}")
        inne = [i for i in range(3) if i != os_]
        for j, i in enumerate(inne):
            if not (_w_przedziale(lo2[j], r["lo"][i], r["hi"][i]) and _w_przedziale(hi2[j], r["lo"][i], r["hi"][i]) and lo2[j] < hi2[j]):
                raise K152Error("E_GEOMETRIA", f"płat {nazwa} wystaje poza ścianę regionu {region} (oś {'xyz'[i]})")
        n = [0.0, 0.0, 0.0]
        n[os_] = 1.0 if wartosc > c else -1.0
        platy.append({"nazwa": nazwa, "region": region, "os": os_, "wartosc": wartosc, "lo2": list(lo2), "hi2": list(hi2), "normalna": n,
                      "pole_m2": (hi2[0] - lo2[0]) * (hi2[1] - lo2[1])})

    op = pola["otwor_przegrody"]["wartosc"]
    a = _m(op, "bok", "otwor_przegrody")
    sx, sz = _m(op, "srodek_xz", "otwor_przegrody", 2)
    for region, nazwa in op["platy"].items():
        plat(nazwa, region, 1, yp, (sx - a / 2, sz - a / 2), (sx + a / 2, sz + a / 2))
    kl = pola["klapa"]["wartosc"]
    b, Lk = _m(kl, "b", "klapa"), _m(kl, "L", "klapa")
    cx, cy = _m(kl, "srodek_xy", "klapa", 2)
    zk = _m(kl, "z", "klapa")
    for region, nazwa in kl["platy"].items():
        plat(nazwa, region, 2, zk, (cx - b / 2, cy - Lk / 2), (cx + b / 2, cy + Lk / 2))
    if not any(p["region"] == luk["nazwa"] and p["nazwa"] in kl["platy"].values() for p in platy):
        raise K152Error("E_GEOMETRIA", "klapa nie leży w dachu przedziału łuku")
    oz = kl.get("os_zawiasu")
    if not isinstance(oz, dict):
        raise K152Error("E_OS_ZAWIASU", "klapa bez osi zawiasu")
    p0 = np.array(_m(oz, "punkt", "klapa.os_zawiasu", 3))
    kier = np.array(_liczby(oz.get("kierunek"), 3, "klapa.os_zawiasu.kierunek"))
    dlo = _m(oz, "dlugosc", "klapa.os_zawiasu")
    if abs(np.linalg.norm(kier) - 1.0) > 1e-9:
        raise K152Error("E_OS_ZAWIASU", f"kierunek osi {kier.tolist()} nie jest wersorem")
    p1 = p0 + dlo * kier
    rog = [np.array([x, y, zk]) for x, y in ((cx - b / 2, cy - Lk / 2), (cx + b / 2, cy - Lk / 2), (cx + b / 2, cy + Lk / 2), (cx - b / 2, cy + Lk / 2))]
    krawedzie = [(rog[i], rog[(i + 1) % 4]) for i in range(4)]
    na_krawedzi = [i for i, (u, v) in enumerate(krawedzie) if (np.max(np.abs(p0 - u)) <= TOL_POL and np.max(np.abs(p1 - v)) <= TOL_POL)
                   or (np.max(np.abs(p0 - v)) <= TOL_POL and np.max(np.abs(p1 - u)) <= TOL_POL)]
    if len(na_krawedzi) != 1:
        raise K152Error("E_OS_ZAWIASU", f"oś zawiasu {p0.tolist()}→{p1.tolist()} nie pokrywa krawędzi klapy")
    pn = pola["panel"]["wartosc"]
    plat(pn["nazwa"], luk["nazwa"], 1, _m(pn, "y", "panel"), (_m(pn, "x_od", "panel"), _m(pn, "z_od", "panel")),
         (_m(pn, "x_do", "panel"), _m(pn, "z_do", "panel")))
    _m(pn, "grubosc", "panel")
    nazwy = list(reg) + [p["nazwa"] for p in platy] + list(sciany.values())
    powt = sorted({n for n in nazwy if nazwy.count(n) > 1})
    if powt:
        raise K152Error("E_NAZWA", f"nazwy niejednoznaczne: {powt}")
    sondy = {n: {"punkt_m": _liczby(s["punkt_m"] if "punkt_m" in s else _m(s, "punkt", n, 3), 3, n), "encja": s["encja"]}
             for n, s in pola["sondy"]["wartosc"].items()}
    return {"case_id": k["case_id"], "rama": k["rama"], "W": W, "L": L, "H": H, "yp": yp, "regiony": reg, "platy": platy, "sciany": sciany,
            "klapa": {"b_m": b, "L_m": Lk, "srodek_xy_m": [cx, cy], "z_m": zk, "os_p0": p0.tolist(), "os_p1": p1.tolist(),
                      "krawedz": int(na_krawedzi[0]), "naroza": [r.tolist() for r in rog]},
            "panel": {"nazwa": pn["nazwa"], "naroza": [[x, pn["y_m"], z] for x, z in ((pn["x_od_m"], pn["z_od_m"]), (pn["x_do_m"], pn["z_od_m"]),
                                                                                    (pn["x_do_m"], pn["z_do_m"]), (pn["x_od_m"], pn["z_do_m"]))]},
            "sondy": sondy, "pochodzenie": poch}


# ======================= model OCC i eksport =======================
def _prostokat(occ, os_: int, wartosc: float, lo2, hi2, t) -> int:
    inne = [i for i in range(3) if i != os_]
    pts = []
    for a, b in ((lo2[0], lo2[1]), (hi2[0], lo2[1]), (hi2[0], hi2[1]), (lo2[0], hi2[1])):
        p = [0.0, 0.0, 0.0]
        p[os_], p[inne[0]], p[inne[1]] = wartosc, a, b
        pts.append(occ.addPoint(*(np.array(p) + t)))
    ls = [occ.addLine(pts[i], pts[(i + 1) % 4]) for i in range(4)]
    return occ.addPlaneSurface([occ.addCurveLoop(ls)])


def _bb_rowne(bb, lo, hi, tol=TOL_BB) -> bool:
    return all(abs(bb[i] - lo[i]) <= tol and abs(bb[3 + i] - hi[i]) <= tol for i in range(3))


def _plat_lohi(p: dict, t) -> tuple[list, list]:
    inne = [i for i in range(3) if i != p["os"]]
    lo, hi = [0.0] * 3, [0.0] * 3
    lo[p["os"]] = hi[p["os"]] = p["wartosc"]
    for j, i in enumerate(inne):
        lo[i], hi[i] = p["lo2"][j], p["hi2"][j]
    return (np.array(lo) + t).tolist(), (np.array(hi) + t).tolist()


def zbuduj_model(geo: dict, przesuniecie=(0.0, 0.0, 0.0)) -> dict:
    """W aktywnej sesji Gmsh: bryły regionów, odciśnięte płaty, grupy fizyczne. Zwraca encje grup (do siatki 2D tutaj i 3D w K15.2b)."""
    import gmsh
    occ = gmsh.model.occ
    t = np.array(przesuniecie, float)
    encje: dict[str, dict] = {}
    for rn, r in geo["regiony"].items():
        lo = np.array(r["lo"]) + t
        box = occ.addBox(*lo, *(np.array(r["hi"]) - np.array(r["lo"])))
        pl = [p for p in geo["platy"] if p["region"] == rn]
        if pl:
            occ.fragment([(3, box)], [(2, _prostokat(occ, p["os"], p["wartosc"], p["lo2"], p["hi2"], t)) for p in pl])
        encje[rn] = {"box": box, "platy": [p["nazwa"] for p in pl]}
    occ.synchronize()
    vols = [v for _, v in gmsh.model.getEntities(3)]
    grupy = {}
    for rn, r in geo["regiony"].items():
        lo, hi = (np.array(r["lo"]) + t).tolist(), (np.array(r["hi"]) + t).tolist()
        v = [x for x in vols if _bb_rowne(gmsh.model.getBoundingBox(3, x), lo, hi)]
        if len(v) != 1:
            raise K152Error("E_GEOMETRIA", f"region {rn}: {len(v)} brył OCC")
        brzeg = [f for _, f in gmsh.model.getBoundary([(3, v[0])], oriented=False)]
        wolne = list(brzeg)
        for p in geo["platy"]:
            if p["region"] != rn:
                continue
            plo, phi = _plat_lohi(p, t)
            fs = [f for f in brzeg if _bb_rowne(gmsh.model.getBoundingBox(2, f), plo, phi)]
            if len(fs) != 1:
                raise K152Error("E_GEOMETRIA", f"płat {p['nazwa']}: {len(fs)} ścian OCC")
            grupy[p["nazwa"]] = {"wymiar": 2, "region": rn, "encje": fs, "A_geo_m2": occ.getMass(2, fs[0])}
            wolne.remove(fs[0])
        grupy[geo["sciany"][rn]] = {"wymiar": 2, "region": rn, "encje": wolne, "A_geo_m2": sum(occ.getMass(2, f) for f in wolne)}
        grupy[rn] = {"wymiar": 3, "region": rn, "encje": v, "V_geo_m3": occ.getMass(3, v[0])}
    for n, g in grupy.items():
        g["tag_fizyczny"] = gmsh.model.addPhysicalGroup(g["wymiar"], g["encje"], name=n)
    return grupy


def _rozmiary(geo: dict, t, h_obudowa: float, h_otoczenie: float) -> None:
    import gmsh
    ot = [n for n in geo["regiony"] if n not in SCIANY]
    gmsh.option.setNumber("Mesh.MeshSizeMax", h_otoczenie)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.25 * h_obudowa)
    for _, p in gmsh.model.getEntities(0):
        x, y, z = gmsh.model.getValue(0, p, [])
        w_ot = any(all(geo["regiony"][n]["lo"][i] + t[i] - TOL_BB <= c <= geo["regiony"][n]["hi"][i] + t[i] + TOL_BB for i, c in enumerate((x, y, z)))
                   for n in ot) and z > geo["H"] + t[2] + TOL_BB
        gmsh.model.mesh.setSize([(0, p)], h_otoczenie if w_ot else h_obudowa)


def eksport(geo: dict, out_dir: Path, przesuniecie=(0.0, 0.0, 0.0), h_obudowa: float = H_OBUDOWA, h_otoczenie: float = H_OTOCZENIE) -> dict:
    """STEP (bryły), MSH 2.2 (siatka powierzchni z grupami), mapa_gmsh.json. Wywoływany dopiero po przyjęciu karty."""
    import gmsh
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gmsh.initialize(["-noenv"])
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(geo["case_id"])
        grupy = zbuduj_model(geo, przesuniecie)
        step, msh = out_dir / f"{geo['case_id']}.step", out_dir / f"{geo['case_id']}_powierzchnia.msh"
        gmsh.write(str(step))
        _rozmiary(geo, np.array(przesuniecie, float), h_obudowa, h_otoczenie)
        gmsh.model.mesh.generate(2)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.option.setNumber("Mesh.SaveAll", 0)
        gmsh.write(str(msh))
        wersja = gmsh.__version__
    finally:
        gmsh.finalize()
    mapa = {"case_id": geo["case_id"], "rama": geo["rama"], "przesuniecie_m": list(przesuniecie), "gmsh": wersja,
            "h_m": {"obudowa": h_obudowa, "otoczenie": h_otoczenie}, "grupy": grupy}
    (out_dir / "mapa_gmsh.json").write_text(json.dumps(mapa, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"step": step, "msh": msh, "mapa": out_dir / "mapa_gmsh.json", "grupy": grupy}


# ======================= niezależne odczyty eksportu =======================
def odczyt_step(step: Path, geo: dict, przesuniecie=(0.0, 0.0, 0.0)) -> dict:
    """A: nowa sesja Gmsh/OCC, import STEP; V brył i pola płatów rozpoznanych po obwiedni z karty."""
    import gmsh
    t = np.array(przesuniecie, float)
    gmsh.initialize(["-noenv"])
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("odczyt")
        gmsh.model.occ.importShapes(str(step))
        gmsh.model.occ.synchronize()
        vols = gmsh.model.getEntities(3)
        V, brzeg = {}, {}
        for rn, r in geo["regiony"].items():
            m = [v for _, v in vols if _bb_rowne(gmsh.model.getBoundingBox(3, v), np.array(r["lo"]) + t, np.array(r["hi"]) + t)]
            V[rn] = gmsh.model.occ.getMass(3, m[0]) if len(m) == 1 else None
            brzeg[rn] = [f for _, f in gmsh.model.getBoundary([(3, m[0])], oriented=False)] if len(m) == 1 else []
        A = {}
        for p in geo["platy"]:   # płat szukany w brzegu bryły swojego regionu (pary portów leżą w tym samym miejscu dwóch brył)
            lo, hi = _plat_lohi(p, t)
            m = [f for f in brzeg[p["region"]] if _bb_rowne(gmsh.model.getBoundingBox(2, f), lo, hi)]
            A[p["nazwa"]] = gmsh.model.occ.getMass(2, m[0]) if len(m) == 1 else None
        return {"V_m3": V, "A_m2": A, "n_bryl": len(vols), "n_powierzchni": len(gmsh.model.getEntities(2))}
    finally:
        gmsh.finalize()


def odczyt_msh(msh: Path, geo: dict) -> dict:
    """B: własny parser MSH 2.2 (readback.parse_msh22); dla każdego regionu V z dywergencji po trójkątach jego grup (zwrot na zewnątrz
    względem środka węzłów regionu — bryły wypukłe), zamkniętość (każda krawędź w 2 trójkątach), obwiednia; pola i normalne grup."""
    m = parse_msh22(msh)
    X, tri, phys = m["X"], m["tri"], m["phys"]
    n2 = {n: t for (d, t), n in m["names"].items() if d == 2}
    n3 = sorted(n for (d, _), n in m["names"].items() if d == 3)
    wszystkie = [n for (_, _), n in m["names"].items()]
    grupy_reg = {rn: [p["nazwa"] for p in geo["platy"] if p["region"] == rn] + [geo["sciany"][rn]] for rn in geo["regiony"]}
    reg, grp = {}, {}
    for rn, gs in grupy_reg.items():
        mask = np.isin(phys, [n2[g] for g in gs if g in n2])
        T = tri[mask]
        a, b, c = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]
        cr = np.cross(b - a, c - a)
        cen = X[np.unique(T)].mean(axis=0)
        tc = (a + b + c) / 3.0
        out = np.einsum("ij,ij->i", cr, tc - cen) >= 0
        cro = np.where(out[:, None], cr, -cr)
        kr = {}
        for e in np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1):
            kr[tuple(e)] = kr.get(tuple(e), 0) + 1
        P = X[np.unique(T)]
        reg[rn] = {"V_m3": float(np.sum(np.einsum("ij,ij->i", tc, cro)) / 6.0), "n_tri": int(len(T)),
                   "zamkniety": bool(kr) and all(v == 2 for v in kr.values()), "obwiednia_m": P.min(axis=0).tolist() + P.max(axis=0).tolist()}
        for g in gs:
            if g not in n2:
                continue
            mg = phys[mask] == n2[g]
            s = cro[mg].sum(axis=0)
            grp[g] = {"region": rn, "A_m2": float(np.linalg.norm(cr[mg], axis=1).sum() / 2.0), "n_tri": int(mg.sum()),
                      "n": (s / np.linalg.norm(s)).tolist()}
    return {"regiony": reg, "grupy": grp, "grupy_2d": sorted(n2), "grupy_3d": n3, "nazwy_wszystkie": wszystkie,
            "n_tri": int(len(tri)), "n_wezlow": int(len(X))}


# ======================= kontrole =======================
def wzorzec(geo: dict) -> dict:
    """§3: wzorzec z wymiarów karty (rachunek, nie eksport)."""
    V = {rn: float(np.prod(np.array(r["hi"]) - np.array(r["lo"]))) for rn, r in geo["regiony"].items()}
    return {"V_m3": V, "A_m2": {p["nazwa"]: p["pole_m2"] for p in geo["platy"]}, "n": {p["nazwa"]: p["normalna"] for p in geo["platy"]}}


def _e(x, ref) -> float:
    return abs(float(x) - float(ref)) / abs(float(ref)) if x is not None else float("inf")


def k2_k3(geo: dict, A: dict, B: dict, wz: dict) -> tuple[dict, dict]:
    k2 = {rn: {"wzorzec_m3": wz["V_m3"][rn], "STEP_m3": A["V_m3"][rn], "MSH_m3": B["regiony"][rn]["V_m3"],
               "e_STEP": _e(A["V_m3"][rn], wz["V_m3"][rn]), "e_MSH": _e(B["regiony"][rn]["V_m3"], wz["V_m3"][rn]),
               "zamkniety_MSH": B["regiony"][rn]["zamkniety"]} for rn in geo["regiony"]}
    ok2 = all(v["e_STEP"] <= LIMIT_V and v["e_MSH"] <= LIMIT_V and v["zamkniety_MSH"] for v in k2.values())
    k3 = {}
    for p in geo["platy"]:
        g = B["grupy"].get(p["nazwa"])
        cos = float(np.dot(g["n"], p["normalna"])) if g else None
        k3[p["nazwa"]] = {"wzorzec_m2": p["pole_m2"], "MSH_m2": g["A_m2"] if g else None, "STEP_m2": A["A_m2"][p["nazwa"]],
                          "e_MSH": _e(g["A_m2"] if g else None, p["pole_m2"]), "e_STEP": _e(A["A_m2"][p["nazwa"]], p["pole_m2"]),
                          "n_wzorzec": p["normalna"], "n_MSH": g["n"] if g else None, "cos": cos}
    ok3 = all(v["e_MSH"] <= LIMIT_A and v["e_STEP"] <= LIMIT_A and v["cos"] is not None and v["cos"] >= 1 - TOL_N for v in k3.values())
    return {"status": "PASS" if ok2 else "FAIL", "limit": LIMIT_V, "objetosci": k2}, {"status": "PASS" if ok3 else "FAIL", "limit": LIMIT_A, "platy": k3}


def k4(geo: dict, B: dict, grupy: dict, pary: list[tuple[str, str]]) -> dict:
    oczek2 = sorted([p["nazwa"] for p in geo["platy"]] + list(geo["sciany"].values()))
    oczek3 = sorted(geo["regiony"])
    powt = sorted({n for n in B["nazwy_wszystkie"] if B["nazwy_wszystkie"].count(n) > 1})
    wlasciciel = {n: g["region"] for n, g in grupy.items() if g["wymiar"] == 2}
    jedna = all(sum(1 for rn in geo["regiony"] if wlasciciel.get(n) == rn) == 1 for n in oczek2)
    wp = {}
    for a, b in pary:
        ga, gb = B["grupy"][a], B["grupy"][b]
        wp[f"{a}/{b}"] = {"dA": abs(ga["A_m2"] - gb["A_m2"]) / max(ga["A_m2"], gb["A_m2"]), "n_a_n_b": float(np.dot(ga["n"], gb["n"]))}
    ok = (B["grupy_2d"] == oczek2 and B["grupy_3d"] == oczek3 and not powt and jedna
          and all(v["dA"] <= TOL_PARY and v["n_a_n_b"] <= -1 + TOL_PARY for v in wp.values()))
    return {"status": "PASS" if ok else "FAIL", "grupy_2d": B["grupy_2d"], "grupy_3d": B["grupy_3d"], "oczekiwane_2d": oczek2,
            "oczekiwane_3d": oczek3, "powtorzone": powt, "grupa_w_jednej_objetosci": jedna, "wlasciciel": wlasciciel, "pary": wp}


def punkty_karty(geo: dict) -> dict:
    p = {"os_zawiasu_p0": geo["klapa"]["os_p0"], "os_zawiasu_p1": geo["klapa"]["os_p1"]}
    p.update({f"{n}": s["punkt_m"] for n, s in geo["sondy"].items()})
    p.update({f"panel_naroze_{i}": v for i, v in enumerate(geo["panel"]["naroza"])})
    return p


def k5(geo: dict, B_syn: dict) -> dict:
    t = np.array(PRZESUNIECIE_SYN)
    a = {}
    for rn, r in geo["regiony"].items():
        ob = np.array(B_syn["regiony"][rn]["obwiednia_m"])
        ocz = np.concatenate([np.array(r["lo"]) + t, np.array(r["hi"]) + t])
        a[rn] = {"obwiednia_MSH_m": ob.tolist(), "oczekiwana_m": ocz.tolist(), "max_odchylka_m": float(np.max(np.abs(ob - ocz)))}
    Rz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    pk = punkty_karty(geo)
    nazwy = list(pk)
    P = np.array([pk[n] for n in nazwy])
    G = rigid_transform(P, Rz, t)
    niez = np.c_[-P[:, 1] + t[0], P[:, 0] + t[1], P[:, 2] + t[2]]
    b = {n: {"lokalny_m": P[i].tolist(), "macierz_m": G[i].tolist(), "niezalezny_m": niez[i].tolist(),
             "odchylka_m": float(np.max(np.abs(G[i] - niez[i])))} for i, n in enumerate(nazwy)}
    mx = max([v["max_odchylka_m"] for v in a.values()] + [v["odchylka_m"] for v in b.values()])
    return {"status": "PASS" if mx <= TOL_POL else "FAIL", "limit_m": TOL_POL, "przesuniecie_m": list(PRZESUNIECIE_SYN),
            "a_obwiednie": a, "b_punkty_Rz90": b, "max_odchylka_m": mx}


def encja_punktu(geo: dict, p) -> str | None:
    """Encja karty, na której leży punkt: płat (pierwszeństwo), ściany regionu albo wnętrze regionu (≥ 1 µm od brzegu)."""
    p = np.asarray(p, float)
    for pl in geo["platy"]:
        lo, hi = _plat_lohi(pl, np.zeros(3))
        if all(lo[i] - TOL_POL <= p[i] <= hi[i] + TOL_POL for i in range(3)):
            return pl["nazwa"]
    for rn, r in geo["regiony"].items():
        lo, hi = np.array(r["lo"]), np.array(r["hi"])
        if np.all(p >= lo - TOL_POL) and np.all(p <= hi + TOL_POL):
            if np.all(p > lo + TOL_POL) and np.all(p < hi - TOL_POL):
                return rn
            return geo["sciany"][rn]
    return None


def k6(geo: dict) -> dict:
    s = {n: {"punkt_m": v["punkt_m"], "encja_karty": v["encja"], "encja_z_polozenia": encja_punktu(geo, v["punkt_m"])} for n, v in geo["sondy"].items()}
    kl = geo["klapa"]
    rog = np.array(kl["naroza"])
    kraw = (rog[kl["krawedz"]], rog[(kl["krawedz"] + 1) % 4])
    d_os = max(min(np.max(np.abs(np.array(kl["os_p0"]) - kraw[0])), np.max(np.abs(np.array(kl["os_p0"]) - kraw[1]))),
               min(np.max(np.abs(np.array(kl["os_p1"]) - kraw[0])), np.max(np.abs(np.array(kl["os_p1"]) - kraw[1]))))
    reg = {p["nazwa"]: p["region"] for p in geo["platy"]}
    ot = [n for n in geo["regiony"] if n not in SCIANY][0]
    polozenia = {"klapa_w_dachu_luku": any(p["region"] == "przedzial_luku" and p["os"] == 2 and abs(p["wartosc"] - geo["H"]) <= TOL_POL
                                           for p in geo["platy"] if p["nazwa"] == "klapa_luk"),
                 "panel_w_tylnej_scianie": any(p["os"] == 1 and abs(p["wartosc"] - geo["L"]) <= TOL_POL and p["region"] == "przedzial_luku"
                                               for p in geo["platy"] if p["nazwa"] == geo["panel"]["nazwa"]),
                 "otwor_w_przegrodzie": all(p["os"] == 1 and abs(p["wartosc"] - geo["yp"]) <= TOL_POL for p in geo["platy"]
                                            if p["nazwa"].startswith("otwor_przegrody")),
                 "otoczenie_nad_dachem": abs(geo["regiony"][ot]["lo"][2] - geo["H"]) <= TOL_POL}
    ok = all(v["encja_karty"] == v["encja_z_polozenia"] for v in s.values()) and d_os <= TOL_POL and all(polozenia.values())
    return {"status": "PASS" if ok else "FAIL", "sondy": s, "os_zawiasu_odl_od_krawedzi_m": float(d_os), "polozenia": polozenia, "regiony_platow": reg}


def k7(geo: dict) -> dict:
    W, L, H, yp = geo["W"], geo["L"], geo["H"], geo["yp"]
    war = {f"{x:g} in": {"L_m": x * INCH, "dV_calosc": x * INCH / L - 1, "dV_luk": (x * INCH - yp) / (L - yp) - 1} for x in (79.0, 79.25, 80.0)}
    t = 0.0025
    return {"dlugosc": war, "scianka_2_5mm": {"dV_calosc": (W - 2 * t) * (L - 2 * t) * (H - 2 * t) / (W * L * H) - 1}}


# ======================= przypadki błędne =======================
def _x_karty(k: dict) -> dict:
    def x1(d):
        kl = d["pola"]["klapa"]["wartosc"]
        kl["b"] = kl.pop("b_m")

    def x2(d):
        d["pola"]["klapa"]["wartosc"].pop("os_zawiasu")

    def x3(d):
        d["pola"]["klapa"]["wartosc"]["os_zawiasu"]["punkt_m"][1] += 0.01

    def x4(d):
        d["pola"]["panel"]["wartosc"]["nazwa"] = "klapa_luk"

    def x5(d):
        d["pola"]["klapa"]["wartosc"]["srodek_xy_m"][1] = 1.9

    def x6(d):
        d["pola"]["otwor_przegrody"]["pochodzenie"]["uzasadnienie"] = ""

    def x7(d):
        d["pola"]["geometria.zewnetrzne_m"]["wartosc"][1] = 2.032

    return {"X1": ("E_JEDNOSTKA", "klapa: klucz b bez jednostki", x1), "X2": ("E_OS_ZAWIASU", "klapa bez osi zawiasu", x2),
            "X3": ("E_OS_ZAWIASU", "oś zawiasu przesunięta o 1 cm w y", x3), "X4": ("E_NAZWA", "panel nazwany klapa_luk", x4),
            "X5": ("E_GEOMETRIA", "klapa wystaje poza dach przedziału łuku (środek y 1,9 m)", x5),
            "X6": ("E_POCHODZENIE", "otwór przegrody: wybór agenta bez uzasadnienia", x6),
            "X7": ("E_ZRODLO", "długość 2,032 m (80 in) zamiast pola karty NIST", x7)}


def przypadki_bledne(out: Path, k: dict, root: Path) -> dict:
    b = out / "bledne"
    b.mkdir()
    res = {}
    for xid, (kod_ocz, opis, f) in _x_karty(k).items():
        d = copy.deepcopy(k)
        f(d)
        pk = b / f"{xid}_karta.json"
        pk.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
        ek = b / f"{xid}_eksport"
        ek.mkdir()
        try:
            eksport(wczytaj_karte(pk, root), ek)
            kod, msg = None, "eksport wykonany"
        except K152Error as ex:
            kod, msg = ex.kod, str(ex)
        pusty = not any(ek.iterdir())
        res[xid] = {"opis": opis, "kod_oczekiwany": kod_ocz, "kod": kod, "komunikat": msg, "eksport_pusty": pusty,
                    "zgodny": kod == kod_ocz and pusty, "karta_sha256": sha256_file(pk)}
    return {"status": "PASS" if all(v["zgodny"] for v in res.values()) else "FAIL", "przypadki": res,
            "n_zgodnych": sum(v["zgodny"] for v in res.values()), "n": len(res)}


# ======================= widok (scena C2) =======================
def _plot(out: Path, res: dict, geo: dict, msh: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    m = parse_msh22(msh)
    X, tri, phys = m["X"], m["tri"], m["phys"]
    n2 = {n: t for (d, t), n in m["names"].items() if d == 2}
    kol = {"sciany_wyl": ("#74c0fc", 0.10), "sciany_luk": ("#ffa8a8", 0.10), "otwor_przegrody_wyl": ("#2f9e44", 0.8),
           "otwor_przegrody_luk": ("#2f9e44", 0.8), "klapa_luk": ("#1971c2", 0.85), "panel_y_max": ("#e8590c", 0.85),
           "klapa_otoczenie": ("#1971c2", 0.25), "sciany_otoczenia": ("#adb5bd", 0.03)}
    fig = plt.figure(figsize=(17, 8.5), dpi=110)
    for j, (tytul, zakres) in enumerate((("obudowa: przedziały, panel, klapa z osią zawiasu, sondy", None),
                                          ("całość z otoczeniem (warunek oddalony, R08)", "calosc"))):
        ax = fig.add_subplot(1, 2, j + 1, projection="3d")
        for n, (c, al) in kol.items():
            if n not in n2 or (zakres is None and n in ("sciany_otoczenia", "klapa_otoczenie")):
                continue
            mk = phys == n2[n]
            ax.add_collection3d(Poly3DCollection(X[tri[mk]], facecolor=c, alpha=al, edgecolor="none"))
        for rn, r in geo["regiony"].items():
            lo, hi = np.array(r["lo"]), np.array(r["hi"])
            V = np.array([[lo[0] if i & 1 == 0 else hi[0], lo[1] if i & 2 == 0 else hi[1], lo[2] if i & 4 == 0 else hi[2]] for i in range(8)])
            E = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
            if zakres is None and rn not in SCIANY:
                continue
            ax.add_collection3d(Line3DCollection([[V[a], V[b]] for a, b in E], colors="#495057", linewidths=0.6))
        kl = geo["klapa"]
        ax.plot(*np.array([kl["os_p0"], kl["os_p1"]]).T, color="#c92a2a", lw=3)
        ax.text(*(np.array(kl["os_p0"]) + [0, -0.05, 0.12]), "oś zawiasu (+x)", color="#c92a2a", fontsize=8)
        for n, s in geo["sondy"].items():
            if zakres is None and n == "S4_otoczenie":
                continue
            ax.scatter(*s["punkt_m"], color="k", s=18)
            ax.text(*(np.array(s["punkt_m"]) + [0.03, 0.03, 0.05]), n, fontsize=8)
        if zakres is None:
            for rn in SCIANY:
                r = geo["regiony"][rn]
                c = 0.5 * (np.array(r["lo"]) + np.array(r["hi"]))
                ax.text(c[0] + 0.5, c[1], geo["H"] + 0.15, f"{rn}\nV = {res['kontrole']['K2']['objetosci'][rn]['MSH_m3']:.6f} m³",
                        fontsize=8, ha="center")
            pc = np.mean(geo["panel"]["naroza"], axis=0)
            ax.text(pc[0] + 0.55, pc[1] + 0.1, pc[2], f"panel_y_max\nA = {res['kontrole']['K3']['platy']['panel_y_max']['MSH_m2']:.4f} m², n = +y",
                    color="#e8590c", fontsize=8)
            ax.set(xlim=(-0.3, 1.4), ylim=(-0.2, 2.3), zlim=(0, 2.6))
            ax.set_box_aspect((1.7, 2.5, 2.6))
        else:
            ot = geo["regiony"]["otoczenie"]
            ax.set(xlim=(ot["lo"][0], ot["hi"][0]), ylim=(ot["lo"][1], ot["hi"][1]), zlim=(0, ot["hi"][2]))
            ax.set_box_aspect((6, 6, 8.3))
        ax.set_xlabel("x [m] (szerokość)")
        ax.set_ylabel("y [m] (głębokość)")
        ax.set_zlabel("z [m] (wysokość)")
        ax.set_title(tytul, fontsize=10)
        ax.view_init(elev=20, azim=-50)
    fig.suptitle(f"K15.2a / {geo['case_id']} — geometria demo V3 (wymiary zewnętrzne NIST 2-19, reszta: wybór agenta)  run_id: {res['run_id']}",
                 fontsize=11)
    fig.text(0.01, 0.01, f"T36: {res['T36']}; V z eksportu (STEP/MSH) wobec rachunku z karty, max błąd {max(max(v['e_STEP'], v['e_MSH']) for v in res['kontrole']['K2']['objetosci'].values()):.1e}; "
                         "etykieta: pokaz techniczny V3, EXP BLOCKED (D01 v2)", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(out / "K15_2a_widok.png")
    plt.close(fig)


# ======================= przebieg =======================
def run(runs: Path, run_id: str | None = None, root: Path = ROOT) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"K15.2a-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    karta = root / KARTA_REL
    k = json.loads(karta.read_text(encoding="utf-8"))
    res = {"run_id": run_id, "stage": "K15", "increment": "K15.2a karta demo V3 + geometria OCC + T36", "rodzaj": "TECH",
           "etykieta": "pokaz techniczny V3 na geometrii demo (D01 v2); jawne, bez powiernika (D03 v4)",
           "started": t0.isoformat(), "code_sha256": kod, "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(root / SPEC_REL)},
           "wejscia_sha256": {KARTA_REL: sha256_file(karta), k["zrodlo"]["karta"]: sha256_file(root / k["zrodlo"]["karta"])},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k15_2a"] + sys.argv[1:]), "kontrole": {}}
    geo = wczytaj_karte(karta, root)
    res["kontrole"]["K1"] = {"status": "PASS", **geo["pochodzenie"]}
    ex = eksport(geo, out / "model")
    res["eksport"] = {"step": "model/" + ex["step"].name, "msh": "model/" + ex["msh"].name, "mapa": "model/mapa_gmsh.json",
                      "sha256": {n: sha256_file(ex[n]) for n in ("step", "msh", "mapa")}}
    A = odczyt_step(ex["step"], geo)
    B = odczyt_msh(ex["msh"], geo)
    res["odczyt_A_STEP"], res["odczyt_B_MSH"] = A, {kk: v for kk, v in B.items() if kk != "nazwy_wszystkie"}
    wz = wzorzec(geo)
    res["wzorzec"] = wz
    res["kontrole"]["K2"], res["kontrole"]["K3"] = k2_k3(geo, A, B, wz)
    pary = [tuple(k["pola"]["otwor_przegrody"]["wartosc"]["platy"].values()), tuple(k["pola"]["klapa"]["wartosc"]["platy"].values())]
    res["kontrole"]["K4"] = k4(geo, B, ex["grupy"], pary)
    ex_s = eksport(geo, out / "syntetyczny", przesuniecie=PRZESUNIECIE_SYN)
    res["kontrole"]["K5"] = k5(geo, odczyt_msh(ex_s["msh"], geo))
    res["kontrole"]["K6"] = k6(geo)
    res["kontrole"]["K7"] = {"status": "ZAPIS", **k7(geo)}
    res["X"] = przypadki_bledne(out, k, root)
    ok = all(res["kontrole"][c]["status"] == "PASS" for c in ("K1", "K2", "K3", "K4", "K5", "K6")) and res["X"]["status"] == "PASS"
    res["T36"] = "PASS" if ok else "FAIL"
    try:
        _plot(out, res, geo, ex["msh"])
        res["kontrole"]["K8"] = {"status": "ZAPIS", "plik": "K15_2a_widok.png", "sha256": sha256_file(out / "K15_2a_widok.png")}
    except Exception as e:  # widok nie jest kryterium (lekcja K03.3)
        res["kontrole"]["K8"] = {"status": "BRAK", "blad": repr(e)}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
