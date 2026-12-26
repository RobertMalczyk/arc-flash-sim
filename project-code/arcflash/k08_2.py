"""K08.2 (P9): zamrożenie przed E3, pobranie S07, karta E3 Tanaka i model geometryczny (T35, T02).

Kryteria: raporty/K08_2_specyfikacja.md. Model czyta wymiary wyłącznie z karty inputs/przypadki/TANAKA-E3/karta.json.
Uruchomienie:  python -X utf8 -m arcflash.k08_2 [--runs runs]
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

from . import kalibracja as M16
from . import luk
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file
from .partition import AccessDenied, DevLoader, check_partition, validate
from .readback import group_metrics, parse_msh22

SPEC_REL = "raporty/K08_2_specyfikacja.md"
MANIFEST_REL = "runs/ZAMROZENIE-E3-20261214T065508-035d5a14/zamrozenie_E3.json"
MANIFEST_HASH = "e58d01282e02a6226b1161532912abd6a8e1f5096be33f8ca83675dd5c9f7ea4"
PRACA_REL = "rejestr/praca_ai.jsonl"
PDF_REL = "inputs/S07/ieejpes-128-12-1561.pdf"
PDF_SHA = "ac94110904d05551e179b81b46aea214afcea7ce0228d649b53c813029252f74"
ZRODLO_REL = "inputs/S07/zrodlo.json"
WYCIAG_REL = "zrodla/Tanaka2008_wyciag.json"
KARTA_REL = "inputs/przypadki/TANAKA-E3/karta.json"
REJ1_REL, REJ1_SHA = "zrodla/rejestr_rodzin.json", "30688571e6046b3045b0edbf6112342c789618a176e228d0d3ed78e19371bde6"
REJ2_REL = "zrodla/rejestr_rodzin_v2.json"
ZAM_P7_HASH = "a4a8b05de5c7e85b3e09a4a64a579aaf47685c18456780de2d1b3479c504feaa"
KP_CAL = 0.5329397750805427
H_SIATKI = 0.04
TOL_CAD, TOL_SIATKA = 1e-6, 0.01
ETYKIETY = {"publikacja podaje": ("cytat",), "wybór agenta": ("uzasadnienie", "wplyw"), "publikacja nie podaje": ("zalozenie", "wplyw")}
GRUPY = ("plaszcz_x", "plaszcz_z", "kolnierz_x_min", "kolnierz_x_max", "kolnierz_z_min", "kolnierz_z_max")
P0_ATM = 101325.0


class K082Error(RuntimeError):
    def __init__(self, kod: str, msg: str, odczyty: dict | None = None):
        super().__init__(f"{kod}: {msg}")
        self.kod, self.odczyty = kod, odczyty or {}


def _json(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _czas(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s)


def _wpisy(praca: Path, rodzaj: str, zadanie: str = "K08.2") -> list[dict]:
    out = []
    for ln in Path(praca).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            d = json.loads(ln)
            if d.get("rodzaj") == rodzaj and d.get("zadanie") == zadanie:
                out.append(d)
    return out


# ---------------- K1, K2, K3: zamrożenie, kolejność, PDF ----------------
def sprawdz_zamrozenie(manifest: Path, praca: Path, root: Path = ROOT) -> dict:
    m = _json(manifest)
    h = M16.sha256_obj({k: v for k, v in m.items() if k != "hash"})
    wp = _wpisy(praca, "zamrozenie_przed_E3")
    od = {"hash_odtworzony": h, "hash_pola": m.get("hash"), "hash_spec": MANIFEST_HASH, "n_wpisow": len(wp)}
    if h != m.get("hash") or h != MANIFEST_HASH:
        raise K082Error("E_ZAMROZENIE", f"hash manifestu odtworzony {h[:16]}… ≠ pole {str(m.get('hash'))[:16]}… / spec.", od)
    if len(wp) != 1 or wp[0].get("hash_manifestu") != h or wp[0].get("sha256") != sha256_file(manifest):
        raise K082Error("E_ZAMROZENIE", "wpis zamrożenia w praca_ai niezgodny z manifestem", od | {"wpisy": wp})
    reg_sha = sha256_file(root / m["reguly"]["plik"])
    sciezka = {f: (m["kod_sha256"][f], sha256_file(root / f)) for f in m["sciezka_predykcji"]}
    zmienione = sorted(f for f, (a, b) in sciezka.items() if a != b)
    z7 = _json(root / m["zamrozenie_P7"]["plik"])
    h7 = M16.sha256_obj({k: v for k, v in z7.items() if k != "hash"})
    dok = {f: (s, sha256_file(root / f)) for f, s in m["dokumenty_sha256"].items()}
    dok_zm = sorted(f for f, (a, b) in dok.items() if a != b and "plan_wariant1" not in f)
    od |= {"reguly_sha": reg_sha, "n_sciezka": len(sciezka), "zmienione_sciezka": zmienione, "hash_P7": h7, "kp_CAL": z7["kp_CAL"],
           "dokumenty_zmienione": dok_zm, "wpis_czas": wp[0]["czas"]}
    ok = (reg_sha == m["reguly"]["sha256"] and not zmienione and h7 == ZAM_P7_HASH == m["zamrozenie_P7"]["hash_odtworzony"]
          and z7["kp_CAL"] == KP_CAL and not dok_zm)
    if not ok:
        raise K082Error("E_ZAMROZENIE", "pliki zamrożone zmienione po wpisie", od)
    return od


def sprawdz_kolejnosc(praca: Path, zrodlo: dict) -> dict:
    zam, pob = _wpisy(praca, "zamrozenie_przed_E3"), _wpisy(praca, "pobranie_S07")
    od = {"zamrozenia": [w["czas"] for w in zam], "pobrania": [w["czas"] for w in pob], "pobrano_start": zrodlo["pobrano"]["start"]}
    if not zam or not pob:
        raise K082Error("E_KOLEJNOSC", "brak wpisu zamrożenia lub pobrania", od)
    t_pob0 = min(_czas(w["czas"]) for w in pob)
    przed = [w for w in zam if _czas(w["czas"]) < t_pob0]
    t_z, t_s = _czas(zam[0]["czas"]), _czas(zrodlo["pobrano"]["start"])
    if len(przed) != 1 or len(zam) != 1 or not (t_z < t_s < t_pob0):
        raise K082Error("E_KOLEJNOSC", f"wymagane zamrożenie < start pobrania < wpis pobrania: {od}", od)
    return od | {"roznica_s": (t_s - t_z).total_seconds()}


def sprawdz_pdf(pdf: Path, zrodlo: dict, praca: Path, wyciag: dict) -> dict:
    b = Path(pdf).read_bytes()
    import hashlib
    s = hashlib.sha256(b).hexdigest()
    pob = _wpisy(praca, "pobranie_S07")
    od = {"sha_pliku": s, "sha_zrodlo": zrodlo["sha256"], "sha_wpisu": [w.get("sha256") for w in pob], "sha_wyciagu": wyciag["sha256"],
          "naglowek": b[:5].decode("latin-1"), "rozmiar_B": len(b)}
    if not (s == PDF_SHA == zrodlo["sha256"] == wyciag["sha256"] and pob and all(w.get("sha256") == s for w in pob)
            and b.startswith(b"%PDF") and len(b) == zrodlo["rozmiar_B"]):
        raise K082Error("E_PDF", f"SHA PDF {s[:16]}… niezgodny ze źródłem/wpisem/wyciągiem", od)
    return od


# ---------------- K4, K9: karta ----------------
def pola_karty(k: dict, sciezka: str = "") -> list[tuple[str, dict]]:
    """Węzły-pola: słowniki z kluczem 'wartosc' lub 'regula' (oraz rama)."""
    out = []
    if isinstance(k, dict):
        if ("wartosc" in k or "regula" in k or sciezka == "rama") and sciezka:
            out.append((sciezka, k))
        for kk, v in k.items():
            if kk != "pochodzenie":
                out += pola_karty(v, f"{sciezka}.{kk}" if sciezka else kk)
    return out


def _rowne(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return a == b


def sprawdz_karte(k: dict, wyc: dict) -> dict:
    pola = pola_karty(k)
    lista = []
    for s, p in pola:
        po = p.get("pochodzenie")
        if not isinstance(po, dict):
            raise K082Error("E_POCHODZENIE", f"pole {s} bez pochodzenia", {"pole": s})
        et = po.get("etykieta")
        if et not in ETYKIETY or any(not po.get(x) for x in ETYKIETY[et]):
            raise K082Error("E_ETYKIETA", f"pole {s}: etykieta {et!r} bez wymaganych {ETYKIETY.get(et)}", {"pole": s, "pochodzenie": po})
        if po.get("cytat") is not None and po["cytat"] not in wyc["cytaty"]:
            raise K082Error("E_ETYKIETA", f"pole {s}: cytat {po['cytat']!r} spoza wyciągu", {"pole": s})
        if "klucz_wyciagu" in p and not _rowne(p["wartosc"], wyc["wielkosci"][p["klucz_wyciagu"]]):
            raise K082Error("E_ZRODLO", f"pole {s} = {p['wartosc']!r} ≠ wyciąg {p['klucz_wyciagu']} = {wyc['wielkosci'][p['klucz_wyciagu']]!r}",
                            {"pole": s, "karta": p["wartosc"], "wyciag": wyc["wielkosci"][p["klucz_wyciagu"]]})
        lista.append({"pole": s, "etykieta": et, "wartosc": p.get("wartosc", p.get("regula")), "cytat": po.get("cytat"),
                      "wplyw": po.get("wplyw"), "klucz_wyciagu": p.get("klucz_wyciagu")})
    ist = {"geometria.walec_czujnika.L_m", "geometria.walec_czujnika.D_m", "geometria.walec_elektrod.L_m", "geometria.walec_elektrod.D_m",
           "czujnik.punkt_m", "elektrody.srodek_przerwy_m", "elektrody.przerwa_m", "gaz", "elektrody.material"}
    dost = {s for s, p in pola if p.get("wartosc") is not None}
    braki = sorted(ist - dost)
    return {"n_pol": len(lista), "pola": lista, "etykiety": {e: sum(x["etykieta"] == e for x in lista) for e in ETYKIETY},
            "braki_istotne": braki, "nieistotne_bez_wartosci": sorted(s for s, p in pola if p.get("wartosc", 0) is None)}


def geometria(k: dict) -> dict:
    g = k["geometria"]
    r1, r2 = g["walec_czujnika"]["D_m"]["wartosc"] / 2, g["walec_elektrod"]["D_m"]["wartosc"] / 2
    if r1 != r2:
        raise K082Error("E_GEOMETRIA", f"średnice różne {r1} ≠ {r2}: wzór §5 nie dotyczy")
    return {"r": r1, "L1": g["walec_czujnika"]["L_m"]["wartosc"], "L2": g["walec_elektrod"]["L_m"]["wartosc"],
            "czujnik": [float(x) for x in k["czujnik"]["punkt_m"]["wartosc"]], "kolnierz": k["czujnik"]["kolnierz"]["wartosc"],
            "luk": [float(x) for x in k["elektrody"]["srodek_przerwy_m"]["wartosc"]], "de": k["elektrody"]["D_m"]["wartosc"],
            "g": k["elektrody"]["przerwa_m"]["wartosc"]}


def wzorzec(r: float, L1: float, L2: float) -> dict:
    return {"V_m3": math.pi * r * r * (L1 + L2) - 16.0 * r ** 3 / 3.0, "plaszcz_x": 2 * math.pi * r * L1 - 8 * r * r,
            "plaszcz_z": 2 * math.pi * r * L2 - 8 * r * r, **{f"kolnierz_{a}_{s}": math.pi * r * r for a in "xz" for s in ("min", "max")}}


def w_domenie(p, geo: dict, tol: float = 1e-12) -> bool:
    x, y, z = p
    r, L1, L2 = geo["r"], geo["L1"], geo["L2"]
    return (abs(x) <= L1 / 2 + tol and y * y + z * z <= r * r + tol) or (abs(z) <= L2 / 2 + tol and x * x + y * y <= r * r + tol)


def sprawdz_czujnik(geo: dict) -> dict:
    r, L1, L2 = geo["r"], geo["L1"], geo["L2"]
    x, y, z = geo["czujnik"]
    plaszczyzna = {"kolnierz_x_max": (0, L1 / 2), "kolnierz_x_min": (0, -L1 / 2), "kolnierz_z_max": (2, L2 / 2), "kolnierz_z_min": (2, -L2 / 2)}
    ax, val = plaszczyzna[geo["kolnierz"]]
    d = abs(geo["czujnik"][ax] - val)
    rr = math.hypot(*[c for i, c in enumerate(geo["czujnik"]) if i != ax])
    elek = [[0.0, 0.0, s * geo["g"] / 2] for s in (-1, 1)] + [[0.0, 0.0, s * L2 / 2] for s in (-1, 1)]
    od = {"odl_od_kolnierza_m": d, "r_w_kolnierzu_m": rr, "luk_w_domenie": w_domenie(geo["luk"], geo),
          "elektrody_w_domenie": all(w_domenie(p, geo) for p in elek), "bok_max_szescianu_m": 2 * r / math.sqrt(2),
          "odl_czujnik_luk_m": math.dist(geo["czujnik"], geo["luk"])}
    if d > 1e-9 or rr > r or not od["luk_w_domenie"] or not od["elektrody_w_domenie"]:
        raise K082Error("E_CZUJNIK", f"czujnik poza kołnierzem {geo['kolnierz']} (d = {d:.3g} m, r = {rr:.3g} m) lub łuk poza domeną", od)
    return od


# ---------------- K5: model geometryczny ----------------
def _klasyfikuj(bb, geo: dict, tol: float = 1e-6) -> str:
    x0, y0, z0, x1, y1, z1 = bb
    r, L1, L2 = geo["r"], geo["L1"], geo["L2"]
    if abs(x1 - x0) < tol:
        return "kolnierz_x_max" if abs(x0 - L1 / 2) < tol else "kolnierz_x_min" if abs(x0 + L1 / 2) < tol else "inna"
    if abs(z1 - z0) < tol:
        return "kolnierz_z_max" if abs(z0 - L2 / 2) < tol else "kolnierz_z_min" if abs(z0 + L2 / 2) < tol else "inna"
    if max(abs(x0), abs(x1)) > r + tol:
        return "plaszcz_x"
    if max(abs(z0), abs(z1)) > r + tol:
        return "plaszcz_z"
    return "inna"


def zbuduj(geo: dict, out: Path, h: float = H_SIATKI) -> dict:
    import gmsh
    out.mkdir(parents=True, exist_ok=True)
    r, L1, L2 = geo["r"], geo["L1"], geo["L2"]
    gmsh.initialize(["-noenv"])
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("TANAKA-E3")
        a = gmsh.model.occ.addCylinder(-L1 / 2, 0, 0, L1, 0, 0, r)
        b = gmsh.model.occ.addCylinder(0, 0, -L2 / 2, 0, 0, L2, r)
        res, _ = gmsh.model.occ.fuse([(3, a)], [(3, b)])
        gmsh.model.occ.synchronize()
        vols = [t for d, t in res if d == 3]
        if len(vols) != 1:
            raise K082Error("E_GEOMETRIA", f"fuzja dała {len(vols)} brył")
        grupy: dict[str, list[int]] = {}
        for _, t in gmsh.model.getBoundary([(3, vols[0])], oriented=False):
            n = _klasyfikuj(gmsh.model.getBoundingBox(2, t), geo)
            if n == "inna":
                raise K082Error("E_GEOMETRIA", f"nie rozpoznano powierzchni {t}")
            grupy.setdefault(n, []).append(t)
        if set(grupy) != set(GRUPY):
            raise K082Error("E_GEOMETRIA", f"grupy {sorted(grupy)}")
        gmsh.model.addPhysicalGroup(3, vols, name="gaz")
        for n in GRUPY:
            gmsh.model.addPhysicalGroup(2, grupy[n], name=n)
        step, geo_u, msh = out / "TANAKA-E3.step", out / "TANAKA-E3.geo_unrolled", out / f"TANAKA-E3_surf_h{h:g}.msh"
        gmsh.write(str(step))
        gmsh.write(str(geo_u))
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.SaveAll", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.25 * h)
        gmsh.model.mesh.generate(2)
        gmsh.write(str(msh))
    finally:
        gmsh.finalize()
    return {"step": step, "geo_unrolled": geo_u, "msh": msh, "powierzchnie": {n: sorted(v) for n, v in grupy.items()}}


def odczyt_step(step: Path, geo: dict) -> dict:
    """Nowa sesja Gmsh/OCC: import STEP → V, pola wg klasyfikacji bbox, normalna kołnierza x_max (getNormal w środku parametrów)."""
    import gmsh
    gmsh.initialize(["-noenv"])
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("odczyt")
        gmsh.model.occ.importShapes(str(step))
        gmsh.model.occ.synchronize()
        vols = gmsh.model.getEntities(3)
        V = sum(gmsh.model.occ.getMass(3, t) for _, t in vols)
        pola: dict[str, float] = {}
        n_x = None
        for _, t in gmsh.model.getEntities(2):
            n = _klasyfikuj(gmsh.model.getBoundingBox(2, t), geo)
            pola[n] = pola.get(n, 0.0) + gmsh.model.occ.getMass(2, t)
            if n == "kolnierz_x_max":
                lo, hi = gmsh.model.getParametrizationBounds(2, t)
                uv = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2]
                nn = np.array(gmsh.model.getNormal(t, uv))
                c = np.array(gmsh.model.occ.getCenterOfMass(2, t))
                n_x = (nn if float(np.dot(nn, c)) >= 0 else -nn).tolist()   # na zewnątrz: od środka bryły (początek ramy)
        return {"V_m3": V, "pola_m2": pola, "n_kolnierz_x_max": n_x, "n_bryl": len(vols), "n_powierzchni": len(gmsh.model.getEntities(2))}
    finally:
        gmsh.finalize()


def odczyt_siatki(msh: Path) -> dict:
    g = group_metrics(parse_msh22(msh))
    return {"V_m3": g["V_m3"], "pola_m2": {n: v["A_m2"] for n, v in g["groups"].items()},
            "n_kolnierz_x_max": g["groups"]["kolnierz_x_max"]["n_mean"], "n_tri": g["n_tri_total"],
            "n_odwroconych": g["n_tri_flipped_to_outward"], "grupy_3d": g["groups_3d"]}


def porownaj(odczyt: dict, wz: dict, tol: float) -> dict:
    e = {"V_m3": abs(odczyt["V_m3"] / wz["V_m3"] - 1)}
    e.update({n: abs(odczyt["pola_m2"].get(n, 0.0) / wz[n] - 1) for n in GRUPY})
    cos = float(np.dot(odczyt["n_kolnierz_x_max"], [1.0, 0.0, 0.0]) / np.linalg.norm(odczyt["n_kolnierz_x_max"]))
    return {"bledy_wzgl": e, "max_blad": max(e.values()), "tol": tol, "cos_n_x": cos,
            "status": "PASS" if max(e.values()) <= tol and cos >= 0.999 else "FAIL"}


# ---------------- K7, K8 ----------------
def rozbieznosc_V(geo: dict, V: float, V_pub: float) -> dict:
    f = lambda r, a, b: math.pi * r * r * (a + b) - 16 * r ** 3 / 3   # noqa: E731
    d = V_pub / V - 1
    war = {}
    for nazwa, res_ in (("±0,05 m", 0.05), ("±0,005 m", 0.005)):
        dV = [abs(f(geo["r"] + s * res_ / 2, geo["L1"] + s * res_, geo["L2"] + s * res_) / V - 1) for s in (-1, 1)]
        war[nazwa] = {"polszerokosc_wymiaru_m": res_, "zakres_dV_rel": max(dV), "wyjasnia": abs(d) <= max(dV)}
    t = 0.005
    V_zew = f(geo["r"] - t, geo["L1"] - 2 * t, geo["L2"] - 2 * t)
    return {"V_m3": V, "V_pub_m3": V_pub, "delta_rel": d, "przedzial_zaokraglenia_V_pub": [(V_pub - 0.005) / V - 1, (V_pub + 0.005) / V - 1],
            "zaokraglenie_wyjasnia": (V_pub - 0.005) / V - 1 <= 0 <= (V_pub + 0.005) / V - 1, "rozdzielczosc_wymiarow": war,
            "wariant_zewnetrzne_scianka_5mm": {"V_m3": V_zew, "dV_rel": V_zew / V - 1},
            "wplyw_dp_izochoryczne_rel": V / V_pub - 1,
            "ocena": "obserwacja: V z wymiarów (wewnętrznych) +{:.2f}% wobec 'około 0,32'; publikacja leży między wariantem wymiarów wewnętrznych i zewnętrznych ze ścianką 5 mm".format(100 * (V / V_pub - 1))}


def sprawdz_rejestr(root: Path = ROOT) -> dict:
    r1 = sha256_file(root / REJ1_REL)
    reg = _json(root / REJ2_REL)
    validate(reg)
    cp = check_partition(reg)
    tan = next(f for f in reg["rodziny"] if f["family_id"] == "Tanaka")
    e3 = next(e for e in tan["eksperymenty"] if e["exp_id"] == "E3")
    dl = DevLoader(reg, store=root / "inputs")
    try:
        dl.open("E3", "S07/ieejpes-128-12-1561.pdf")
        odm = False
    except AccessDenied:
        odm = True
    pub = tan["publikacje"][0]
    korz = cp["korzenie"]
    osobno = not any({"Li2017", "Tanaka"} <= set(v) for v in korz.values())
    ok = (r1 == REJ1_SHA and reg["wersja"] == 2 and e3["rola"] == "TEST" and odm and dl.reads == 0 and pub["sha256"] == PDF_SHA
          and pub["plik"] == PDF_REL and cp["n_kolizji"] == 0 and osobno and reg["poprzednia"]["sha256"] == REJ1_SHA)
    return {"status": "PASS" if ok else "FAIL", "sha_v1": r1, "rola_E3": e3["rola"], "odmowa_bramki_E3": odm, "odczyty_bramki": dl.reads,
            "dziennik_bramki": dl.log, "n_kolizji": cp["n_kolizji"], "osobne_korzenie": osobno, "pub_sha": pub["sha256"]}


def warunek_kp(k: dict, wyc: dict) -> dict:
    mat, gaz, p0 = k["elektrody"]["material"], k["gaz"], k["p0_Pa"]
    w = {"material": {"wartosc": mat["wartosc"], "spelniony": mat["wartosc"] == "Cu", "cytat": wyc["cytaty"][mat["pochodzenie"]["cytat"]]},
         "gaz": {"wartosc": gaz["wartosc"], "spelniony": gaz["wartosc"] == "powietrze", "cytat": wyc["cytaty"][gaz["pochodzenie"]["cytat"]]},
         "p0": {"wartosc": p0["wartosc"], "spelniony": 0.5 * P0_ATM <= p0["wartosc"] <= 2 * P0_ATM, "cytat": wyc["cytaty"][p0["pochodzenie"]["cytat"]]}}
    return {"warunki": w, "status": "spełniony" if all(v["spelniony"] for v in w.values()) else "niespełniony",
            "uwaga": "R-E3-14: status, nie założenie; inne niż Li: przerwa 50 mm (Li 100 mm), prąd, objętość i kształt komory — to sprawdza H1"}


# ---------------- K10: przypadki błędne ----------------
def _probuj(fn, kod: str) -> dict:
    try:
        od = fn()
        return {"status": "BRAK_ODMOWY", "kod": None, "oczekiwany": kod, "odczyty": od}
    except K082Error as e:
        return {"status": "ODMOWA" if e.kod == kod else "INNA_ODMOWA", "kod": e.kod, "oczekiwany": kod, "komunikat": str(e), "odczyty": e.odczyty}


def przypadki_bledne(out: Path, root: Path, k: dict, wyc: dict, zr: dict) -> dict:
    d = out / "bledne"
    d.mkdir()
    # X1: wpis zamrożenia przeniesiony po pobranie
    lines = (root / PRACA_REL).read_text(encoding="utf-8").splitlines()
    nowe = []
    for ln in lines:
        if ln.strip():
            w = json.loads(ln)
            if w.get("rodzaj") == "zamrozenie_przed_E3" and w.get("zadanie") == "K08.2":
                w["czas"] = (_czas(w["czas"]) + dt.timedelta(hours=1)).isoformat(timespec="seconds")
            nowe.append(json.dumps(w, ensure_ascii=False))
    p1 = d / "X1_praca_ai.jsonl"
    p1.write_text("\n".join(nowe) + "\n", encoding="utf-8", newline="\n")
    # X2: PDF z bajtem zmienionym
    b = bytearray((root / PDF_REL).read_bytes())
    b[len(b) // 2] ^= 0xFF
    p2 = d / "X2.pdf"
    p2.write_bytes(bytes(b))
    # X3–X6: kopie karty
    k3 = copy.deepcopy(k)
    del k3["geometria"]["walec_czujnika"]["L_m"]["pochodzenie"]
    k4 = copy.deepcopy(k)
    del k4["geometria"]["przeciecie_osi"]["pochodzenie"]["wplyw"]
    k5 = copy.deepcopy(k)
    k5["geometria"]["walec_czujnika"]["L_m"]["wartosc"] = 1.0
    k6 = copy.deepcopy(k)
    k6["czujnik"]["punkt_m"]["wartosc"] = [0.54, 0.0, 0.0]
    for n, kk in (("X3", k3), ("X4", k4), ("X5", k5), ("X6", k6)):
        (d / f"{n}_karta.json").write_text(json.dumps(kk, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    # X7: manifest z jednym znakiem hash zmienionym
    m = _json(root / MANIFEST_REL)
    m["hash"] = ("0" if m["hash"][0] != "0" else "1") + m["hash"][1:]
    p7 = d / "X7_zamrozenie_E3.json"
    p7.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    X = {
        "X1": _probuj(lambda: sprawdz_kolejnosc(p1, zr), "E_KOLEJNOSC"),
        "X2": _probuj(lambda: sprawdz_pdf(p2, zr, root / PRACA_REL, wyc), "E_PDF"),
        "X3": _probuj(lambda: sprawdz_karte(_json(d / "X3_karta.json"), wyc), "E_POCHODZENIE"),
        "X4": _probuj(lambda: sprawdz_karte(_json(d / "X4_karta.json"), wyc), "E_ETYKIETA"),
        "X5": _probuj(lambda: sprawdz_karte(_json(d / "X5_karta.json"), wyc), "E_ZRODLO"),
        "X6": _probuj(lambda: sprawdz_czujnik(geometria(_json(d / "X6_karta.json"))), "E_CZUJNIK"),
        "X7": _probuj(lambda: sprawdz_zamrozenie(p7, root / PRACA_REL, root), "E_ZAMROZENIE"),
    }
    return {"przypadki": X, "n_ok": sum(v["status"] == "ODMOWA" for v in X.values()), "n": len(X)}


# ---------------- obraz ----------------
def _plot(out: Path, res: dict, msh: Path, geo: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    m = parse_msh22(msh)
    X, tri, phys = m["X"], m["tri"], m["phys"]
    kol = {n: c for n, c in zip(GRUPY, ("#9db4c0", "#c2b280", "#5c6b73", "#d1495b", "#8d99ae", "#8d99ae"))}
    tag = {n: t for (dd, t), n in m["names"].items() if dd == 2}
    fig = plt.figure(figsize=(9, 7.5))
    ax = fig.add_subplot(111, projection="3d")
    for n in GRUPY:
        s = tri[phys == tag[n]]
        ax.add_collection3d(Poly3DCollection(X[s], facecolor=kol[n], edgecolor="none", alpha=0.18 if "plaszcz" in n else 0.45,
                                             label=n))
    cz, lk = geo["czujnik"], geo["luk"]
    ax.scatter(*cz, color="#d1495b", s=60, depthshade=False)
    ax.text(cz[0] + 0.03, cz[1], cz[2] + 0.06, "czujnik (kołnierz x_max)", color="#d1495b")
    for s in (-1, 1):
        ax.plot([0, 0], [0, 0], [s * geo["g"] / 2, s * geo["L2"] / 2], color="#b5651d", lw=4)
    ax.scatter(*lk, color="k", s=25)
    ax.text(lk[0] + 0.03, lk[1], lk[2] - 0.08, f"przerwa {geo['g'] * 1000:.0f} mm", color="k")
    a = round(res["kontrole"]["K6"]["bok_max_szescianu_m"] - 0.0036, 2)
    c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * a / 2
    for i in range(8):
        for j in range(i + 1, 8):
            if np.sum(np.abs(c[i] - c[j]) > 1e-12) == 1:
                ax.plot(*zip(c[i], c[j]), color="#2a9d8f", lw=0.8)
    ax.quiver(geo["L1"] / 2, 0, 0, 0.2, 0, 0, color="#d1495b")
    ax.set_xlim(-0.6, 0.6); ax.set_ylim(-0.6, 0.6); ax.set_zlim(-0.6, 0.6)
    ax.set_xlabel("x [m] (walec 1,1 m)"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m] (walec elektrod 1,0 m)")
    K5 = res["kontrole"]["K5"]
    ax.set_title(f"TANAKA-E3 (S07): V STEP {K5['step']['V_m3']:.6f} m³, wzorzec {K5['wzorzec']['V_m3']:.6f} m³; V_pub 0,32 m³\n"
                 f"normalna kołnierza czujnika +x (cos {K5['porownanie_step']['cos_n_x']:.6f}); sześcian {a:.2f} m = największy bok reguły R-E3-4\n"
                 f"{res['run_id']}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "K08_2.png", dpi=120)
    plt.close(fig)


# ---------------- przebieg ----------------
def _przebieg(out: Path, res: dict, root: Path) -> None:
    K = res["kontrole"]
    w = out / "wejscia"
    for rel in (PDF_REL, ZRODLO_REL, WYCIAG_REL, KARTA_REL, REJ1_REL, REJ2_REL, MANIFEST_REL):
        (w / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / rel, w / rel)
    res["wejscia_sha256"] = {rel: sha256_file(root / rel) for rel in (PDF_REL, ZRODLO_REL, WYCIAG_REL, KARTA_REL, REJ1_REL, REJ2_REL, MANIFEST_REL)}
    zr, wyc, k = _json(root / ZRODLO_REL), _json(root / WYCIAG_REL), _json(root / KARTA_REL)

    def krok(kid, fn):
        try:
            K[kid] = {"status": "PASS", **fn()}
        except K082Error as e:
            K[kid] = {"status": "FAIL", "kod": e.kod, "komunikat": str(e), "odczyty": e.odczyty}

    krok("K1", lambda: sprawdz_zamrozenie(root / MANIFEST_REL, root / PRACA_REL, root))
    krok("K2", lambda: sprawdz_kolejnosc(root / PRACA_REL, zr))
    krok("K3", lambda: sprawdz_pdf(root / PDF_REL, zr, root / PRACA_REL, wyc))
    krok("K4", lambda: sprawdz_karte(k, wyc))
    geo = geometria(k)
    res["geometria"] = geo
    krok("K6", lambda: sprawdz_czujnik(geo))
    wz = wzorzec(geo["r"], geo["L1"], geo["L2"])
    ex = zbuduj(geo, out / "geometria")
    st, si = odczyt_step(ex["step"], geo), odczyt_siatki(ex["msh"])
    p_st, p_si = porownaj(st, wz, TOL_CAD), porownaj(si, wz, TOL_SIATKA)
    K["K5"] = {"status": "PASS" if p_st["status"] == p_si["status"] == "PASS" else "FAIL", "wzorzec": wz, "step": st, "siatka": si,
               "porownanie_step": p_st, "porownanie_siatka": p_si, "pliki": {n: sha256_file(p) for n, p in
                                                                              (("step", ex["step"]), ("geo_unrolled", ex["geo_unrolled"]), ("msh", ex["msh"]))},
               "powierzchnie": ex["powierzchnie"], "h_m": H_SIATKI}
    K["K7"] = {"status": "ZAPIS", **rozbieznosc_V(geo, st["V_m3"], k["V_pub_m3"]["wartosc"])}
    K["K8"] = sprawdz_rejestr(root)
    wk = warunek_kp(k, wyc)
    K["K9"] = {**{("status_warunku" if x == "status" else x): v for x, v in wk.items()},
               "status": "PASS" if len(wk["warunki"]) == 3 and all(v["cytat"] for v in wk["warunki"].values()) else "FAIL"}
    bl = przypadki_bledne(out, root, k, wyc, zr)
    K["K10"] = {"status": "PASS" if bl["n_ok"] == bl["n"] else "FAIL", **bl}
    res["_msh"] = ex["msh"]


def run(runs: Path, run_id: str | None = None, root: Path = ROOT) -> Path:
    import matplotlib
    import pypdf
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K08.2-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    res = {"run_id": run_id, "stage": "K08", "increment": "K08.2 zamrożenie przed E3, pobranie S07, karta E3 Tanaka i model geometryczny (P9)",
           "rodzaj": "TECH karta i geometria; jawne, bez powiernika; agent widział dane wejściowe i referencję w tej samej publikacji",
           "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions() | {"matplotlib": matplotlib.__version__, "pypdf": pypdf.__version__},
           "spec": {"file": SPEC_REL, "sha256": sha256_file(root / SPEC_REL)},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k08_2"] + sys.argv[1:]), "kontrole": {}, "blad": None}
    with luk.zapis_dostepu() as audyt:
        try:
            _przebieg(out, res, root)
        except Exception as e:  # zapis zamiast wywrócenia
            import traceback
            res["blad"] = f"{type(e).__name__}: {e}"
            res["blad_slad"] = traceback.format_exc()[-3000:]
    msh = res.pop("_msh", None)
    pl = list(audyt)
    res["audyt_otwarc"] = {"n": len(pl), "pod_tests": [p for p in pl if p.startswith("tests/")],
                           "oracle": [p for p in pl if "technical-oracles" in p], "pliki": pl}
    K = res["kontrole"]
    try:
        if msh is not None:
            _plot(out, res, msh, res["geometria"])
    except Exception as e:  # brak obrazu wykrywa K11
        (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    pdf_czytany = [p for p in pl if p.endswith(".pdf")]
    K["K11"] = {"status": "PASS" if (not res["audyt_otwarc"]["pod_tests"] and not res["audyt_otwarc"]["oracle"] and (out / "K08_2.png").is_file()
                                     and res["blad"] is None) else "FAIL",
                "pdf_otwierane": pdf_czytany, "uwaga_pdf": "PDF otwierany wyłącznie do SHA (bajty) i kopii; bez ekstrakcji treści"}
    wymagane = ("K1", "K2", "K3", "K4", "K5", "K6", "K8", "K9", "K10", "K11")
    ok = res["blad"] is None and all(K.get(x, {}).get("status") == "PASS" for x in wymagane)
    braki = K.get("K4", {}).get("braki_istotne", ["K4 niewykonane"])
    res["odbior"] = {
        "T35": "PASS" if ok and not braki else ("BLOCKED" if ok else "FAIL"),
        "T02": "PASS" if K.get("K5", {}).get("status") == "PASS" else "FAIL",
        "braki_istotne": braki, "przebieg": "PASS" if ok else "FAIL"}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    out = run(Path(a.runs))
    r = _json(out / "results.json")
    print(json.dumps({"run": str(out), "odbior": r["odbior"], "blad": r["blad"],
                      "kontrole": {k: v.get("status") for k, v in r["kontrole"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
