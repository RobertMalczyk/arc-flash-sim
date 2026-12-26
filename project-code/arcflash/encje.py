"""M04 Mesh Manager — część K05.3 (T02, T37; F02, F08): tożsamość encji po eksporcie, mesh_id, mapa encji, adapter eksportu.

Kryteria: raporty/K05_3_specyfikacja.md. Zasady:
- mesh_id = `<case_id>:<id siatki>:<16 znaków sha256 treści>`; polyMesh: pliki points, faces, owner, neighbour, boundary, cellZones;
  INP: treść po linii nagłówka `** mesh_id = …`,
- encje opisuje się z plików eksportu własnymi parserami (polyMesh, INP), nie ze stanu Gmsh,
- adapter (`sprawdz_eksport`, strona odbiorcy) zbiera wszystkie błędy z kodami; jakikolwiek kod = eksport odrzucony,
- karta deklaruje encje (nazwa, rodzaj, wymagana, normalna); tag spoza deklaracji to sierocy tag,
- kontrola pary (`sprawdz_pare`, przed mapowaniem M12): tag po obu stronach i ta sama encja geometryczna; nazwy INP bez wielkości liter (CCX).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from . import cfd, oss

PLIKI_POLYMESH = ("points", "faces", "owner", "neighbour", "boundary", "cellZones")
TOL_NORMALNEJ = 1e-9     # płaszczyzna: n·n_zadana ≥ 1 − 1e-9
LIMIT_POLA = 0.01        # T37: błąd pola ≤ 1%
TOL_OBWIEDNI_M = 1e-6    # Gmsh/OCC poszerza obwiednie o ~1e-7 m
NAGLOWEK_INP = "** mesh_id = "


class EncjeError(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


def _err(kod: str, opis: str) -> dict:
    return {"kod": kod, "opis": opis}


# ======================= parser polyMesh =======================
def _tresc_foam(path: Path) -> str:
    s = Path(path).read_text(encoding="utf-8", errors="replace")
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.S)
    s = re.sub(r"//[^\n]*", "", s)
    i = s.find("FoamFile")
    if i >= 0:
        s = s[s.index("}", i) + 1:]
    return s


def czytaj_punkty(path: Path) -> np.ndarray:
    s = _tresc_foam(path)
    m = re.search(r"(\d+)\s*\(", s)
    n = int(m.group(1))
    v = re.findall(r"\(\s*([^()\s]+)\s+([^()\s]+)\s+([^()\s]+)\s*\)", s[m.end():])
    if len(v) != n:
        raise EncjeError("E_FORMAT", f"{path}: {len(v)} punktów zamiast {n}")
    return np.array(v, dtype=float).reshape(n, 3)


def czytaj_sciany(path: Path) -> list[np.ndarray]:
    s = _tresc_foam(path)
    m = re.search(r"(\d+)\s*\(", s)
    n = int(m.group(1))
    f = [np.array(b.split(), dtype=np.int64) for a, b in re.findall(r"(\d+)\s*\(([^()]*)\)", s[m.end():])]
    if len(f) != n:
        raise EncjeError("E_FORMAT", f"{path}: {len(f)} ścian zamiast {n}")
    return f


def czytaj_etykiety(path: Path) -> np.ndarray:
    s = _tresc_foam(path)
    m = re.search(r"\d+\s*[({]", s)
    v, _ = cfd._lista_etykiet(s, m.start())
    return v


def czytaj_boundary(path: Path) -> dict:
    s = _tresc_foam(path)
    out = {}
    for m in re.finditer(r"(\w+)\s*\{([^{}]*)\}", s):
        d = dict(re.findall(r"(\w+)\s+([^;]+);", m.group(2)))
        if "nFaces" in d and "startFace" in d:
            out[m.group(1)] = {"type": d.get("type", "").strip(), "nFaces": int(d["nFaces"]), "startFace": int(d["startFace"])}
    return out


def czytaj_polymesh(case: Path) -> dict:
    pm = Path(case) / "constant" / "polyMesh"
    own = czytaj_etykiety(pm / "owner")
    nei = czytaj_etykiety(pm / "neighbour")
    n_cells = int(max(own.max(initial=-1), nei.max(initial=-1)) + 1)
    return {"points": czytaj_punkty(pm / "points"), "faces": czytaj_sciany(pm / "faces"), "owner": own, "neighbour": nei,
            "boundary": czytaj_boundary(pm / "boundary"), "cellZones": cfd.czytaj_strefy(case), "n_cells": n_cells}


def geometria_scian(points: np.ndarray, faces: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Wektor pola (wachlarz trójkątów od pierwszego wierzchołka; zwrot z kolejności wierzchołków) i środek (średnia wierzchołków)."""
    S = np.zeros((len(faces), 3))
    c = np.zeros((len(faces), 3))
    for k in sorted({len(f) for f in faces}):
        idx = [i for i, f in enumerate(faces) if len(f) == k]
        P = points[np.array([faces[i] for i in idx])]          # (m, k, 3)
        acc = np.zeros((len(idx), 3))
        for j in range(1, k - 1):
            acc += np.cross(P[:, j] - P[:, 0], P[:, j + 1] - P[:, 0])
        S[idx] = 0.5 * acc
        c[idx] = P.mean(axis=1)
    return S, c


# ======================= mesh_id =======================
def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def skroty_polymesh(case: Path) -> dict:
    pm = Path(case) / "constant" / "polyMesh"
    return {n: (_sha((pm / n).read_bytes()) if (pm / n).exists() else "brak") for n in PLIKI_POLYMESH}


def mesh_id_polymesh(case: Path, case_id: str, siatka_id: str) -> str:
    sk = skroty_polymesh(case)
    return f"{case_id}:{siatka_id}:{_sha(''.join(f'{n}={sk[n]};' for n in PLIKI_POLYMESH).encode())[:16]}"


def mesh_id_inp_tresci(tresc: bytes, case_id: str, siatka_id: str) -> str:
    return f"{case_id}:{siatka_id}:{_sha(tresc)[:16]}"


# ======================= INP: eksport i parser =======================
def _normalna_elementu(X: np.ndarray) -> np.ndarray:
    acc = np.zeros(3)
    for j in range(1, len(X) - 1):
        acc += np.cross(X[j] - X[0], X[j + 1] - X[0])
    return 0.5 * acc


def eksport_inp(path: Path, wezly_id, wezly_xyz, elementy_id, elementy_wezly, nazwa: str, typ: str, normalna,
                case_id: str, siatka_id: str, przenumerowanie: dict | None = None, dodatkowe_zbiory: dict | None = None) -> dict:
    """Zapis INP płata: *NODE, *ELEMENT TYPE=typ ELSET=nazwa, *NSET=nazwa; zwrot normalnej elementu wymuszony na `normalna` (karta);
    opcjonalne przenumerowanie (permutacja z ziarnem, numery od `wezly_od` / `elementy_od`); nagłówek `** mesh_id`."""
    wid = np.asarray(wezly_id, dtype=np.int64)
    X = np.asarray(wezly_xyz, float)
    eid = np.asarray(elementy_id, dtype=np.int64)
    E = np.asarray(elementy_wezly, dtype=np.int64)
    pos = {int(t): i for i, t in enumerate(wid)}
    n_zad = np.asarray(normalna, float)
    odwrocone = 0
    E2 = E.copy()
    for k in range(len(E)):
        if _normalna_elementu(X[[pos[int(t)] for t in E[k]]]) @ n_zad < 0:
            E2[k] = E[k][::-1]
            odwrocone += 1
    if przenumerowanie:
        rng = np.random.default_rng(int(przenumerowanie["ziarno"]))
        nw = int(przenumerowanie["wezly_od"]) + rng.permutation(len(wid))
        ne = int(przenumerowanie["elementy_od"]) + rng.permutation(len(eid))
    else:
        nw, ne = wid, eid
    mapa_w = {int(o): int(n) for o, n in zip(wid, nw)}
    lin = [f"** M04 arcflash/encje.py: eksport FEA płata {nazwa} (rama w m; zwrot normalnej {list(map(float, n_zad))} z karty)",
           "*NODE"]
    for i in np.argsort(nw):
        lin.append(f"{int(nw[i])}, {float(X[i, 0])!r}, {float(X[i, 1])!r}, {float(X[i, 2])!r}")
    lin.append(f"*ELEMENT, TYPE={typ}, ELSET={nazwa}")
    for k in np.argsort(ne):
        lin.append(f"{int(ne[k])}, " + ", ".join(str(mapa_w[int(t)]) for t in E2[k]))
    uzyte = sorted({mapa_w[int(t)] for t in E2.ravel()})
    lin.append(f"*NSET, NSET={nazwa}")
    lin += [", ".join(str(v) for v in uzyte[i:i + 16]) for i in range(0, len(uzyte), 16)]
    for zb, ids in (dodatkowe_zbiory or {}).items():
        lin.append(f"*ELSET, ELSET={zb}")
        lin += [", ".join(str(v) for v in ids[i:i + 16]) for i in range(0, len(ids), 16)]
    tresc = ("\n".join(lin) + "\n").encode("utf-8")
    mid = mesh_id_inp_tresci(tresc, case_id, siatka_id)
    Path(path).write_bytes((NAGLOWEK_INP + mid + "\n").encode("utf-8") + tresc)
    return {"plik": str(path), "mesh_id": mid, "n_wezlow": len(wid), "n_elementow": len(eid), "odwrocone_przez_M04": odwrocone,
            "numery_elementow_inp": {int(o): int(n) for o, n in zip(eid, ne)}}


def czytaj_inp(path: Path) -> dict:
    """Parser INP (CCX): nagłówek mesh_id, *NODE, *ELEMENT (TYPE, ELSET), *ELSET, *NSET. Nazwy zbiorów bez wielkości liter."""
    raw = Path(path).read_bytes()
    nl = raw.find(b"\n")
    pierwsza = raw[:nl].decode("utf-8", errors="replace") if nl >= 0 else ""
    naglowek = pierwsza[len(NAGLOWEK_INP):].strip() if pierwsza.startswith(NAGLOWEK_INP) else None
    tresc = raw[nl + 1:] if naglowek is not None else raw
    wezly, elementy, elset, nset, nazwy = {}, {}, {}, {}, {}
    blok, cel, typ = None, None, None
    for ln in raw.decode("utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith("**"):
            continue
        if s.startswith("*"):
            parts = [p.strip() for p in s.split(",")]
            kw = parts[0].upper()
            opt = {p.split("=")[0].strip().upper(): p.split("=", 1)[1].strip() for p in parts[1:] if "=" in p}
            blok, cel, typ = kw, None, None
            if kw == "*ELEMENT":
                typ = opt.get("TYPE")
                cel = opt.get("ELSET")
            elif kw == "*ELSET":
                cel = opt.get("ELSET")
            elif kw == "*NSET":
                cel = opt.get("NSET")
            if cel:
                nazwy.setdefault(cel.casefold(), cel)
                (nset if kw == "*NSET" else elset).setdefault(cel.casefold(), [])
            continue
        w = [x.strip() for x in s.split(",") if x.strip()]
        if blok == "*NODE":
            wezly[int(w[0])] = [float(v) for v in w[1:4]]
        elif blok == "*ELEMENT":
            elementy[int(w[0])] = {"typ": typ, "wezly": [int(v) for v in w[1:]]}
            if cel:
                elset[cel.casefold()].append(int(w[0]))
        elif blok == "*ELSET" and cel:
            elset[cel.casefold()] += [int(v) for v in w]
        elif blok == "*NSET" and cel:
            nset[cel.casefold()] += [int(v) for v in w]
    return {"naglowek_mesh_id": naglowek, "tresc_sha": _sha(tresc), "tresc": tresc, "wezly": wezly, "elementy": elementy,
            "elset": elset, "nset": nset, "nazwy": nazwy}


# ======================= opis eksportu z plików =======================
def _bbox(P: np.ndarray) -> list[float]:
    return [float(v) for v in np.concatenate([P.min(axis=0), P.max(axis=0)])] if len(P) else []


def _orientacja(S: np.ndarray, c: np.ndarray, normalna, os_walca=None) -> dict:
    """Zgodność zwrotu ścian z zadanym: wektor → n·n_zad ≥ 1 − TOL; 'promieniowa' → n·r̂ > 0 (oś walca: punkt, kierunek)."""
    A = np.linalg.norm(S, axis=1)
    n = S / np.where(A > 0, A, 1.0)[:, None]
    if normalna is None or normalna == "na_zewnatrz":
        return {"n_zgodnych": int(len(S)), "min_cos": None}
    if normalna == "promieniowa":
        p0, d = np.asarray(os_walca[0], float), np.asarray(os_walca[1], float)
        r = (c - p0) - np.outer((c - p0) @ d, d)
        r /= np.linalg.norm(r, axis=1)[:, None]
        cos = np.sum(n * r, axis=1)
        return {"n_zgodnych": int(np.sum(cos > 0)), "min_cos": float(cos.min()) if len(cos) else None}
    cos = n @ np.asarray(normalna, float)
    return {"n_zgodnych": int(np.sum(cos >= 1 - TOL_NORMALNEJ)), "min_cos": float(cos.min()) if len(cos) else None}


def opisz_polymesh(case: Path, case_id: str, siatka_id: str, deklaracje: list[dict], os_walca=None) -> dict:
    """Niezależna lista encji eksportu CFD z plików polyMesh (+ 0/V, 0/C OpenFOAM): patche, strefy, pokrycie, orientacja."""
    case = Path(case)
    pm = czytaj_polymesh(case)
    P, F, own = pm["points"], pm["faces"], pm["owner"]
    dekl = {d["nazwa"]: d for d in deklaracje}
    V = oss.read_foam_scalar_field(case / "0" / "V") if (case / "0" / "V").exists() else None
    C = np.asarray(_pole_wektor(case / "0" / "C", pm["n_cells"])) if (case / "0" / "C").exists() else None
    enc, n_bf, n_bf_out = {}, 0, 0
    S_brzeg = np.zeros(3)
    xS = 0.0
    for nazwa, b in pm["boundary"].items():
        idx = np.arange(b["startFace"], b["startFace"] + b["nFaces"])
        fs = [F[i] for i in idx]
        S, c = geometria_scian(P, fs) if fs else (np.zeros((0, 3)), np.zeros((0, 3)))
        A = float(np.sum(np.linalg.norm(S, axis=1)))
        S_brzeg += S.sum(axis=0)
        xS += float(np.sum(np.einsum("ij,ij->i", c, S)))
        out_ = int(np.sum(np.einsum("ij,ij->i", c - C[own[idx]], S) > 0)) if C is not None and len(idx) else None
        n_bf += len(idx)
        n_bf_out += out_ or 0
        pts = np.unique(np.concatenate(fs)) if fs else np.array([], dtype=np.int64)
        d = dekl.get(nazwa, {})
        enc[nazwa] = {"rodzaj": "patch", "typ": b["type"], "n_scian": int(len(idx)), "n_wezlow": int(pts.size), "pole_m2": A,
                      "wektor_pola_m2": [float(v) for v in S.sum(axis=0)], "obwiednia_m": _bbox(P[pts]) if pts.size else [],
                      "na_zewnatrz": out_, "orientacja": _orientacja(S, c, d.get("normalna"), os_walca),
                      "normalna_zadana": d.get("normalna")}
    w_strefach = np.zeros(pm["n_cells"], dtype=np.int64)
    for nazwa, kom in pm["cellZones"].items():
        w_strefach[kom] += 1
        enc[nazwa] = {"rodzaj": "cellZone", "n_komorek": int(kom.size), "V_m3": float(np.sum(V[kom])) if V is not None else None}
    return {"eksport": "CFD", "format": "OpenFOAM polyMesh", "mesh_id": mesh_id_polymesh(case, case_id, siatka_id),
            "pliki_sha256": skroty_polymesh(case), "encje": enc, "n_komorek": pm["n_cells"],
            "pokrycie": {"komorki_bez_strefy": int(np.sum(w_strefach == 0)), "komorki_w_wielu_strefach": int(np.sum(w_strefach > 1)),
                         "sciany_brzegowe": n_bf, "sciany_brzegowe_na_zewnatrz": n_bf_out if C is not None else None,
                         "min_V_komorki_m3": float(V.min()) if V is not None else None},
            "brzeg": {"suma_wektorow_pola_m2": [float(v) for v in S_brzeg], "V_dywergencja_m3": xS / 3.0,
                      "V_suma_komorek_m3": float(np.sum(V)) if V is not None else None}}


def _pole_wektor(path: Path, n: int) -> np.ndarray:
    s = _tresc_foam(path)
    m = re.search(r"internalField\s+nonuniform\s+List<vector>\s*(\d+)\s*\(", s)
    v = re.findall(r"\(\s*([^()\s]+)\s+([^()\s]+)\s+([^()\s]+)\s*\)", s[m.end():])[:int(m.group(1))]
    if int(m.group(1)) != n or len(v) != n:
        raise EncjeError("E_FORMAT", f"{path}: {len(v)} wektorów zamiast {n}")
    return np.array(v, dtype=float)


def opisz_inp(path: Path, case_id: str, siatka_id: str, deklaracje: list[dict]) -> dict:
    """Niezależna lista encji eksportu FEA z pliku INP: zbiory, elementy, węzły, pole, normalne, pokrycie."""
    d = czytaj_inp(path)
    W, E = d["wezly"], d["elementy"]
    dekl = {x["nazwa"].casefold(): x for x in deklaracje}
    enc = {}
    for key in sorted(set(d["elset"]) | set(d["nset"])):
        el = [e for e in d["elset"].get(key, []) if e in E]
        if el:
            X = [np.array([W[t] for t in E[e]["wezly"]]) for e in el]
            S = np.array([_normalna_elementu(x) for x in X])
            c = np.array([x.mean(axis=0) for x in X])
        else:
            S, c = np.zeros((0, 3)), np.zeros((0, 3))
        w_el = sorted({t for e in el for t in E[e]["wezly"]})
        ns = sorted(set(d["nset"].get(key, [])))
        P = np.array([W[t] for t in w_el]) if w_el else np.zeros((0, 3))
        dk = dekl.get(key, {})
        enc[d["nazwy"][key]] = {"rodzaj": "ELSET+NSET" if key in d["elset"] and key in d["nset"] else "ELSET" if key in d["elset"] else "NSET",
                                "n_elementow": len(el), "n_wezlow": len(w_el), "nset_n": len(ns), "nset_rowny_wezlom": ns == w_el,
                                "typy": sorted({E[e]["typ"] for e in el}), "pole_m2": float(np.sum(np.linalg.norm(S, axis=1))),
                                "wektor_pola_m2": [float(v) for v in S.sum(axis=0)], "obwiednia_m": _bbox(P),
                                "orientacja": _orientacja(S, c, dk.get("normalna")), "normalna_zadana": dk.get("normalna")}
    w_ref = {t for e in E.values() for t in e["wezly"]}
    w_zb = {e for v in d["elset"].values() for e in v}
    mid = mesh_id_inp_tresci(d["tresc"], case_id, siatka_id)
    return {"eksport": "FEA", "format": "CalculiX INP", "mesh_id": mid, "naglowek_mesh_id": d["naglowek_mesh_id"],
            "pliki_sha256": {Path(path).name: _sha(Path(path).read_bytes())}, "encje": enc,
            "n_wezlow": len(W), "n_elementow": len(E),
            "pokrycie": {"elementy_poza_zbiorami": len(set(E) - w_zb), "wezly_bez_elementu": len(set(W) - w_ref),
                         "brakujace_wezly_elementow": len(w_ref - set(W))}}


# ======================= mapa encji (M04) i adapter eksportu (odbiorca) =======================
def mapa_eksportu(opis: dict, geometria: dict, siatka: dict, rama: dict) -> dict:
    """Wpis eksportu do mapy encji: mesh_id, format, skróty, encje z mesh_id i polem/objętością z geometrii OCC (A_geo, V_geo)."""
    enc = {}
    for n, e in opis["encje"].items():
        g = geometria.get(n, {})
        enc[n] = {**{k: v for k, v in e.items() if k not in ("orientacja", "na_zewnatrz")}, "mesh_id": opis["mesh_id"],
                  **({"pole_geo_m2": g["A_geo_m2"]} if "A_geo_m2" in g else {}), **({"V_geo_m3": g["V_geo_m3"]} if "V_geo_m3" in g else {})}
    return {"eksport": opis["eksport"], "format": opis["format"], "mesh_id": opis["mesh_id"], "siatka": siatka, "rama": rama,
            "pliki_sha256": opis["pliki_sha256"], "encje": enc}


def _klucz(n: str, fea: bool) -> str:
    return n.casefold() if fea else n


def sprawdz_eksport(mapa: dict, opis: dict, deklaracje: list[dict]) -> list[dict]:
    """Adapter eksportu (odbiorca M10/M13): opis z plików (`opisz_polymesh`/`opisz_inp`) wobec mapy M04 i deklaracji karty.
    Zwraca listę błędów z kodami (pusta = eksport przyjęty)."""
    errs = []
    fea = opis["eksport"] == "FEA"
    if opis["mesh_id"] != mapa.get("mesh_id"):
        errs.append(_err("E_MESH_ID", f"mesh_id z plików {opis['mesh_id']} ≠ mapa {mapa.get('mesh_id')}"))
    if fea and opis.get("naglowek_mesh_id") != opis["mesh_id"]:
        errs.append(_err("E_MESH_ID", f"nagłówek INP {opis.get('naglowek_mesh_id')!r} ≠ skrót treści {opis['mesh_id']}"))
    for n, e in mapa.get("encje", {}).items():
        if e.get("mesh_id") != mapa.get("mesh_id"):
            errs.append(_err("E_MESH_ID", f"encja {n}: mesh_id {e.get('mesh_id')} ≠ eksport {mapa.get('mesh_id')}"))
    plik = {_klucz(n, fea): (n, e) for n, e in opis["encje"].items()}
    dekl = {_klucz(d["nazwa"], fea): d for d in deklaracje}
    w_mapie = {_klucz(n, fea) for n in mapa.get("encje", {})}
    for k, d in dekl.items():
        e = plik.get(k, (None, None))[1]
        ile = None if e is None else e.get("n_scian", e.get("n_komorek", e.get("n_elementow")))
        if d.get("wymagana") and not ile:
            errs.append(_err("E_BRAK_ENCJI", f"encja wymagana {d['nazwa']} ({d['rodzaj']}): {'brak w pliku' if e is None else 'pusta'}"))
    for k in sorted(set(plik) - set(dekl)):
        errs.append(_err("E_SIEROTA", f"tag {plik[k][0]!r} w pliku, niezadeklarowany w karcie"))
    for k in sorted(w_mapie - set(plik)):
        errs.append(_err("E_SIEROTA", f"tag {k!r} w mapie, nieobecny w pliku"))
    pk = opis["pokrycie"]
    if not fea:
        if any(d["rodzaj"] == "cellZone" for d in deklaracje) and (pk["komorki_bez_strefy"] or pk["komorki_w_wielu_strefach"]):
            errs.append(_err("E_POKRYCIE", f"komórki bez strefy {pk['komorki_bez_strefy']}, w wielu strefach {pk['komorki_w_wielu_strefach']}"))
        if pk["sciany_brzegowe_na_zewnatrz"] is not None and pk["sciany_brzegowe_na_zewnatrz"] != pk["sciany_brzegowe"]:
            errs.append(_err("E_ORIENTACJA", f"ściany brzegowe na zewnątrz {pk['sciany_brzegowe_na_zewnatrz']}/{pk['sciany_brzegowe']}"))
    else:
        if pk["elementy_poza_zbiorami"] or pk["wezly_bez_elementu"] or pk["brakujace_wezly_elementow"]:
            errs.append(_err("E_POKRYCIE", f"elementy poza zbiorami {pk['elementy_poza_zbiorami']}, węzły bez elementu {pk['wezly_bez_elementu']}, "
                                           f"brakujące węzły {pk['brakujace_wezly_elementow']}"))
        for k, d in dekl.items():
            e = plik.get(k, (None, None))[1]
            if e is not None and d["rodzaj"] == "ELSET+NSET" and (e["rodzaj"] != "ELSET+NSET" or not e["nset_rowny_wezlom"]):
                errs.append(_err("E_POKRYCIE", f"{d['nazwa']}: NSET ≠ węzły elementów zbioru"))
    for k, d in dekl.items():
        e = plik.get(k, (None, None))[1]
        if e is None or "orientacja" not in e:
            continue
        n_ent = e.get("n_scian", e.get("n_elementow", 0))
        if e["orientacja"]["n_zgodnych"] != n_ent:
            errs.append(_err("E_ORIENTACJA", f"{d['nazwa']}: zwrot zgodny z {d.get('normalna')} w {e['orientacja']['n_zgodnych']}/{n_ent}"))
        m = mapa.get("encje", {}).get(plik[k][0], {})
        if "pole_geo_m2" in m and m["pole_geo_m2"] > 0:
            ep = abs(e["pole_m2"] - m["pole_geo_m2"]) / m["pole_geo_m2"]
            if not ep <= LIMIT_POLA:
                errs.append(_err("E_POLE", f"{d['nazwa']}: pole z węzłów {e['pole_m2']:.6g} m² wobec geometrii {m['pole_geo_m2']:.6g} m² (e = {ep:.3%})"))
    return errs


def sprawdz_pare(mapa_cfd: dict, mapa_fea: dict, para: dict) -> list[dict]:
    """Para encji CFD ↔ FEA przed mapowaniem M12 (F02/F08): oba tagi obecne, ta sama rama, ta sama encja geometryczna
    (obwiednia ≤ 1e-6 m, ten sam zwrot normalnej, pole ≤ 1%). Inaczej E_TAGI_ROZLACZNE."""
    errs = []
    a = mapa_cfd.get("encje", {}).get(para["CFD"])
    b = {n.casefold(): e for n, e in mapa_fea.get("encje", {}).items()}.get(para["FEA"].casefold())
    if a is None or b is None:
        return [_err("E_TAGI_ROZLACZNE", f"para {para['nazwa']}: tag CFD {para['CFD']!r} {'jest' if a else 'brak'}, "
                                         f"tag FEA {para['FEA']!r} {'jest' if b else 'brak'} (tagi FEA: {sorted(mapa_fea.get('encje', {}))})")]
    if (mapa_cfd.get("rama") or {}).get("id") != (mapa_fea.get("rama") or {}).get("id"):
        errs.append(_err("E_TAGI_ROZLACZNE", f"rama CFD {mapa_cfd.get('rama')} ≠ FEA {mapa_fea.get('rama')}"))
    ba, bb = np.asarray(a["obwiednia_m"], float), np.asarray(b["obwiednia_m"], float)
    if ba.shape != (6,) or bb.shape != (6,) or float(np.max(np.abs(ba - bb))) > TOL_OBWIEDNI_M:
        errs.append(_err("E_TAGI_ROZLACZNE", f"obwiednie różne: CFD {a['obwiednia_m']} FEA {b['obwiednia_m']}"))
    na, nb = np.asarray(a["wektor_pola_m2"], float), np.asarray(b["wektor_pola_m2"], float)
    if not (np.linalg.norm(na) > 0 and np.linalg.norm(nb) > 0) or na @ nb / (np.linalg.norm(na) * np.linalg.norm(nb)) < 1 - TOL_NORMALNEJ:
        errs.append(_err("E_TAGI_ROZLACZNE", f"normalne różne: CFD {a['wektor_pola_m2']} FEA {b['wektor_pola_m2']}"))
    if not abs(a["pole_m2"] - b["pole_m2"]) <= LIMIT_POLA * max(a["pole_m2"], b["pole_m2"]):
        errs.append(_err("E_TAGI_ROZLACZNE", f"pola różne: CFD {a['pole_m2']} FEA {b['pole_m2']} m²"))
    return errs


def wezly_wspolne(P_a: np.ndarray, P_b: np.ndarray, tol: float = 1e-9) -> int:
    """Liczba węzłów P_b pokrywających się (≤ tol) z którymkolwiek węzłem P_a (siatki niezgodne → mniej niż wszystkie)."""
    P_a, P_b = np.asarray(P_a, float), np.asarray(P_b, float)
    return int(sum(bool(np.any(np.max(np.abs(P_a - p), axis=1) <= tol)) for p in P_b))


def zapisz_json(path: Path, d: dict) -> None:
    Path(path).write_text(json.dumps(d, indent=2, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                          encoding="utf-8")
