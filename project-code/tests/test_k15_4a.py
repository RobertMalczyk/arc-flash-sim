"""K15.4a — panel V3 w CCX dynamicznie (B4, część 1): obciążenie z różnicy stron (p̄ panelu K15.3b − p₀) przez M12 i kartę
rozdzieloną M13 (*AMPLITUDE DP × *CLOAD), bieg *DYNAMIC DIRECT NLGEOM na FEA_S 40×56: u(t), ΔV(t), eksport VTU/PVD; X1–X3.
Kryteria: raporty/K15_4_specyfikacja.md §5 (T45, T13, T46 V3; S1–S5, O1, O5, M1, M2, R1, Z1) i §7 (etykiety). Wzorce czytane
wyłącznie tutaj: tests/fixtures/K15_4a_wzorzec.json (tools/wzorce_K15_4a.py, bez importu arcflash). Stałe ze spec., nie z results
ani z karty. Odczyt niezależny: własne parsery INP, decków i kart CCX, .dat, .sta, .log, .frd (DISP, STRESS), VTU, PVD, indeksu,
CSV serii, polyMesh i pól OpenFOAM w tym pliku (bez arcflash). Testy K i P wołają kod (arcflash.k15_4a) na danych zapisanego
przebiegu (mutacje kodu oceniane bez ponownego CCX)."""
import base64
import csv
import functools
import hashlib
import json
import re
import struct
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def J(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def shaf(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


WZ = J(ROOT / "tests/fixtures/K15_4a_wzorzec.json")
SPEC, SPEC_SHA = "raporty/K15_4_specyfikacja.md", "377d9f35715dc8bb62c95c82dd43cf63d2dcef3a6ac3ba63cfce636f746e3739"
KARTA = "inputs/przypadki/V3-DEMO/fea_B4.json"
RUN_B2, RUN_3B, RUN_3C = "runs/K15.2b-20261214T193740-dae5b225", "runs/K15.3b-20261215T141402-1e058d57", "runs/K15.3c-20261216T074758-02280148"
SERIA = ROOT / RUN_3B / "scena/przebiegi.csv"
CASE_B2, CASE_P1 = ROOT / RUN_B2 / "CFD/case", ROOT / RUN_3B / "cfd/P1/case"
KARTA_B3, DEMO, PORT = "inputs/przypadki/V3-DEMO/cfd_B3.json", "zrodla/karty_V3/DEMO-V3.json", "decyzje/D-V3-PORT.md"
# §2, §4 W9, §5 (spec.)
P0 = 102100.0
DP_MAX, T_DP_MAX, N_SERII = 11491.87, 0.04377, 10001
PUNKT = np.array([0.4572, 2.0193, 1.143])
NAROZNIK = np.array([0.1072, 2.0193, 0.643])
O_T45 = PUNKT + np.array([0.1, 0.0, 0.0])
X0, Z0, LX, LZ, NX, NZ = 0.1072, 0.643, 0.7, 1.0, 40, 56
A_PANEL, H, E_PA, NU, RHO, RE = 0.7, 0.0025, 210e9, 0.3, 7850.0, 235e6
V_LUKU = 2.13066154512
DT, CO, INC_X3 = 1e-4, 10, 150
R1_T = [0.01, 0.02, 0.04377, 0.06, 0.1]
CHWILE_P1 = ["0.01", "0.02", "0.03", "0.04", "0.05", "0.06", "0.07", "0.08", "0.09", "0.1"]
RODZAJ = "dynamika bezpośrednia (CCX *DYNAMIC, DIRECT, NLGEOM), panel V3"
PR = {"T45_F": 0.01, "T45_M": 0.02, "T13_F": 0.01, "T13_M": 0.02, "T13_I": 0.01, "T46_konwersja": 1e-3, "T46_mech": 0.02, "T14_f1": 0.03,
      "R1": 1e-5, "t_s": 1e-9, "O1": 1e-9}
F_T45, M_T45 = np.array([0.0, 7000.0, 0.0]), np.array([0.0, 0.0, -700.0])
I_X, I_Z = LZ * LX ** 3 / 12, LX * LZ ** 3 / 12
M_T13 = np.array([-10000.0 * I_Z, 0.0, 6000.0 * I_X])          # (−g_z·I_z; 0; g_x·I_x) = (−583,33; 0; 171,50) N·m
I_TRI = 0.5 * 7000.0 * 0.01


def okno(r: dict) -> tuple[float, int]:
    """(t_k, przyrosty) biegów dynamicznych: odbiorowy 0,1 s / 1000, roboczy (--roboczy) 0,02 s / 200 (spec. §1, §4 W6)."""
    return (0.02, 200) if r["rodzaj"] == "ROBOCZY" else (0.1, 1000)


def _e(x, ref) -> float:
    return float(np.linalg.norm(np.asarray(x, float) - np.asarray(ref, float)) / np.linalg.norm(np.asarray(ref, float)))


def _norm(s: str) -> str:
    return " ".join(s.replace("`", "").split())


# ---------- parsery niezależne: CCX ----------
@functools.lru_cache(maxsize=None)
def inp(path: str) -> dict:
    """INP: nagłówek mesh_id i skrót treści, węzły, elementy (typ, węzły), NSET-y."""
    raw = Path(path).read_bytes()
    nl = raw.find(b"\n")
    nag = raw[:nl].decode("utf-8")[len("** mesh_id = "):].strip()
    W, E, NS, blok, cel, typ = {}, {}, {}, None, None, None
    for ln in raw.decode("utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("**"):
            continue
        if s.startswith("*"):
            u = s.upper().replace(" ", "")
            blok = "N" if u.split(",")[0] == "*NODE" else "E" if u.startswith("*ELEMENT") else "S" if u.startswith("*NSET,NSET=") else None
            if blok == "S":
                cel = u.split("NSET=")[1].split(",")[0]
                NS.setdefault(cel, [])
            if blok == "E":
                typ = u.split("TYPE=")[1].split(",")[0]
            continue
        c = [x.strip() for x in s.split(",") if x.strip()]
        if blok == "N":
            W[int(c[0])] = np.array([float(v) for v in c[1:4]])
        elif blok == "E":
            E[int(c[0])] = (typ, [int(v) for v in c[1:]])
        elif blok == "S":
            NS[cel] += [int(v) for v in c]
    return {"naglowek": nag, "mesh_id_tresci": f"{nag.rsplit(':', 1)[0]}:{hashlib.sha256(raw[nl + 1:]).hexdigest()[:16]}", "W": W, "E": E,
            "NS": NS}


def slowa_kluczowe(path: Path) -> list:
    """[(słowo, {opcje z '='}, {flagi}, [wiersze danych jako listy pól])] pliku CCX."""
    out = []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("**"):
            continue
        if s.startswith("*"):
            p = [x.strip() for x in s.split(",")]
            out.append((p[0].upper(), {q.split("=")[0].strip().upper(): q.split("=", 1)[1].strip() for q in p[1:] if "=" in q},
                        {q.upper() for q in p[1:] if "=" not in q}, []))
        elif out:
            out[-1][3].append([x.strip() for x in s.split(",") if x.strip()])
    return out


def kroki_decku(path: Path) -> list:
    kroki = [[]]
    for k in slowa_kluczowe(path):
        if k[0] == "*STEP":
            kroki.append([k])
            continue
        kroki[-1].append(k)
    return kroki


def nset_decku(path: Path, nazwa: str) -> list:
    return [int(v) for s, o, f, w in kroki_decku(path)[0] if s == "*NSET" and o.get("NSET", "").upper() == nazwa for r in w for v in r]


def amplituda(path: Path, nazwa: str) -> tuple[np.ndarray, np.ndarray]:
    for s, o, f, w in slowa_kluczowe(path):
        if s == "*AMPLITUDE" and o.get("NAME") == nazwa:
            assert o.get("TIME") == "TOTAL TIME", o
            v = [float(x) for r in w for x in r]
            return np.array(v[0::2]), np.array(v[1::2])
    raise AssertionError(f"brak *AMPLITUDE {nazwa} w {path}")


def cload(path: Path) -> tuple[list, dict]:
    """[(węzeł, dof, F)] i opcje *CLOAD; mesh_id z komentarza nagłówka."""
    rows, opc = [], None
    for s, o, f, w in slowa_kluczowe(path):
        if s == "*CLOAD":
            opc = o
            rows += [(int(r[0]), int(r[1]), float(r[2])) for r in w]
    return rows, opc


def sumy(rows: list, W: dict, O) -> tuple[np.ndarray, np.ndarray]:
    F, M = np.zeros(3), np.zeros(3)
    for n, dof, v in rows:
        f = np.zeros(3)
        f[dof - 1] = v
        F += f
        M += np.cross(W[n] - np.asarray(O, float), f)
    return F, M


@functools.lru_cache(maxsize=None)
def dat_bloki(path: str) -> dict:
    """{('U'|'RF'|'RFT', zbiór): [(czas, {węzeł|'suma': [..]})]} (bloki w kolejności pliku; dynamika i statyka)."""
    out, akt = {}, None
    for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        for pref, rodz in (("displacements", "U"), ("forces", "RF"), ("total force", "RFT")):
            if s.startswith(pref) and "for set " in s:
                c = s.split()
                out.setdefault((rodz, c[c.index("set") + 1].upper()), []).append((float(c[-1]), {}))
                akt = (rodz, out[(rodz, c[c.index("set") + 1].upper())][-1][1])
                break
        else:
            c = s.split()
            if akt is None or not c:
                continue
            try:
                v = [float(x) for x in c]
            except ValueError:
                akt = None
                continue
            rodz, slot = akt
            if rodz in ("U", "RF") and len(v) == 4:
                slot[int(v[0])] = v[1:]
            elif rodz == "RFT" and len(v) == 3:
                slot["suma"] = v
            else:
                akt = None
    return out


def dat_f(path: Path) -> tuple[list, dict]:
    """Tabela EIGENVALUE OUTPUT [(nr, λ, rad/s, Hz)] i postacie U w PUNKT {nr: [ux, uy, uz]}."""
    tab, ks, w_tab, nr, akt = [], {}, False, None, False
    for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if "E I G E N V A L U E   O U T P U T" in ln:
            w_tab = True
            continue
        if "P A R T I C I P A T I O N" in ln:
            w_tab = False
        if "EIGENVALUENUMBER" in ln.replace(" ", ""):
            nr = int(ln.split()[-1])
            continue
        if ln.strip().startswith("displacements") and "PUNKT" in ln:
            akt = True
            continue
        c = ln.split()
        if w_tab and len(c) == 5:
            try:
                tab.append((int(c[0]), *[float(x) for x in c[1:4]]))
            except ValueError:
                pass
        elif akt and len(c) == 4:
            ks[nr] = [float(x) for x in c[1:]]
            akt = False
    return tab, ks


def sta(path: Path) -> list:
    out = []
    for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        c = ln.split()
        if len(c) == 7 and all(x.isdigit() for x in c[:3]):
            out.append((int(c[0]), int(c[1]), float(c[4])))
    return out


def vm(s) -> float:
    xx, yy, zz, xy, yz, zx = s
    return float(np.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3.0 * (xy ** 2 + yz ** 2 + zx ** 2)))


@functools.lru_cache(maxsize=None)
def frd(path: str) -> dict:
    """Węzły (2C) i klatki .frd: [{t, krok, przyrost, bloki {nazwa: składowe}, DISP {węzeł: [3]}, vM_max}] (klatka = ten sam czas 100CL)."""
    W, K, ps, blk, w_wez = {}, [], None, None, False
    for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("    2C"):
            w_wez = True
            continue
        if w_wez:
            if ln.startswith(" -3"):
                w_wez = False
            elif ln.startswith(" -1"):
                W[int(ln[3:13])] = np.array([float(ln[13 + 12 * i:25 + 12 * i]) for i in range(3)])
            continue
        if ln.startswith("    1PSTEP"):
            c = ln.split()
            ps = (int(c[3]), int(c[2]))
        elif ln.startswith("  100CL"):
            t = float(ln.split()[2])
            if not K or K[-1]["t"] != t:
                K.append({"t": t, "krok": ps[0] if ps else None, "przyrost": ps[1] if ps else None, "bloki": {}, "DISP": {}, "vM_max": None})
        elif ln.startswith(" -4"):
            blk = ln.split()[1]
            K[-1]["bloki"][blk] = 0
        elif ln.startswith(" -5") and blk:
            if ln.split()[1] != "ALL":
                K[-1]["bloki"][blk] += 1
        elif ln.startswith(" -1") and blk == "DISP":
            K[-1]["DISP"][int(ln[3:13])] = [float(ln[13 + 12 * i:25 + 12 * i]) for i in range(3)]
        elif ln.startswith(" -1") and blk == "STRESS":
            v = vm([float(ln[13 + 12 * i:25 + 12 * i]) for i in range(6)])
            K[-1]["vM_max"] = v if K[-1]["vM_max"] is None else max(K[-1]["vM_max"], v)
        elif ln.startswith(" -3"):
            blk = None
    return {"W": W, "K": K}


_T = {"Float32": "<f4", "Float64": "<f8", "Int64": "<i8", "UInt8": "u1", "Int32": "<i4"}


def _tablica(da) -> np.ndarray:
    s = "".join((da.text or "").split())
    nb = struct.unpack("<I", base64.b64decode(s[:8])[:4])[0]
    hl = 4 * (3 + nb)
    hc = -(-hl // 3) * 4
    h = struct.unpack(f"<{3 + nb}I", base64.b64decode(s[:hc])[:hl])
    dane, pos, raw = base64.b64decode(s[hc:]), 0, b""
    for cs in h[3:]:
        raw += zlib.decompress(dane[pos:pos + cs])
        pos += cs
    return np.frombuffer(raw, _T[da.get("type")])


def vtu(path: Path) -> dict:
    root = ET.parse(path).getroot()
    assert root.get("header_type") == "UInt32" and root.get("compressor") == "vtkZLibDataCompressor", root.attrib
    pc = root.find("UnstructuredGrid/Piece")
    n = int(pc.get("NumberOfPoints"))
    pts = _tablica(pc.find("Points/DataArray")).astype(float).reshape(n, 3)
    pd = {da.get("Name"): _tablica(da).reshape(n, int(da.get("NumberOfComponents", "1"))) for da in pc.findall("PointData/DataArray")}
    return {"n": n, "punkty": pts, "PD": pd}


def pvd(path: Path) -> list:
    return [(d.get("file"), float(d.get("timestep"))) for d in ET.parse(path).getroot().iter("DataSet")]


def indeks(D: Path) -> list:
    with open(D / "indeks_czasu.csv", encoding="utf-8", newline="") as f:
        lin = list(csv.reader(f))
    kol = lin[0]
    out = []
    for ln in lin[1:]:
        assert len(ln) == len(kol), ln
        w = dict(zip(kol, ln))
        out.append({"lp": int(w["lp"]), "t": float(w["t_s"]), "faza": int(w["faza"]), "krok": int(w["krok"]), "przyrost": int(w["przyrost"]),
                    "klatka": int(w["klatka_frd"]), "plik": w["plik_vtu"], "rodzaj": w["rodzaj_analizy"], "stan": w["stan_obciazenia"],
                    "u_zad": w["u_zadane_m"], "F_zad": float(w["F_zadana_N"]) if w["F_zadana_N"] else None})
    return out


# ---------- parsery niezależne: OpenFOAM i seria ----------
def _foam_lista(tekst: str, start: int = 0) -> tuple[list[str], int]:
    """Pierwsza lista OpenFOAM od pozycji start: 'N' w osobnym wierszu, potem '(' … ')' (wpisy wierszami)."""
    m = re.compile(r"^\s*(\d+)\s*\n\s*\(\s*\n", re.M).search(tekst, start)
    n = int(m.group(1))
    wiersze = tekst[m.end():].split("\n", n)[:n]
    return [w.strip() for w in wiersze], m.end()


@functools.lru_cache(maxsize=None)
def polymesh(case: str) -> dict:
    pm = Path(case) / "constant" / "polyMesh"
    P = np.array([[float(v) for v in w.strip("()").split()] for w in _foam_lista((pm / "points").read_text(encoding="utf-8"))[0]])
    F = [[int(v) for v in w[w.index("(") + 1:w.rindex(")")].split()] for w in _foam_lista((pm / "faces").read_text(encoding="utf-8"))[0]]
    own = np.array([int(w) for w in _foam_lista((pm / "owner").read_text(encoding="utf-8"))[0]])
    b = (pm / "boundary").read_text(encoding="utf-8")
    B = {m.group(1): {"n": int(re.search(r"nFaces\s+(\d+);", m.group(2)).group(1)), "s": int(re.search(r"startFace\s+(\d+);", m.group(2)).group(1))}
         for m in re.finditer(r"^\s{4}(\w+)\s*\n\s{4}\{(.*?)\}", b, re.M | re.S)}
    return {"P": P, "F": F, "own": own, "B": B}


def plat(case: Path, nazwa: str = "panel_y_max") -> dict:
    """Ściany płata: wektor pola (wachlarz trójkątów z wierzchołka 0), pole, środek pola, właściciele."""
    m = polymesh(str(case))
    b = m["B"][nazwa]
    S, A, C = [], [], []
    for f in m["F"][b["s"]:b["s"] + b["n"]]:
        X = m["P"][f]
        s, a, c = np.zeros(3), 0.0, np.zeros(3)
        for j in range(1, len(X) - 1):
            t = 0.5 * np.cross(X[j] - X[0], X[j + 1] - X[0])
            s += t
            a += np.linalg.norm(t)
            c += np.linalg.norm(t) * (X[0] + X[j] + X[j + 1]) / 3.0
        S.append(s)
        A.append(a)
        C.append(c / a)
    return {"S": np.array(S), "A": np.array(A), "C": np.array(C), "own": m["own"][b["s"]:b["s"] + b["n"]]}


def pole_p_plat(case: Path, chwila: str) -> np.ndarray:
    """p na ścianach panel_y_max (warunek zeroGradient: wartość komórki właściciela — sprawdzane w pliku pola)."""
    s = (Path(case) / chwila / "p").read_text(encoding="utf-8")
    assert re.search(r"panel_y_max\s*\{\s*type\s+zeroGradient;\s*\}", s), chwila
    i = s.index("internalField")
    m = re.match(r"internalField\s+uniform\s+([-0-9.eE+]+);", s[i:])
    pl = plat(case)
    if m:
        return np.full(len(pl["A"]), float(m.group(1)))
    vals, _ = _foam_lista(s, i)
    return np.array([float(v) for v in vals])[pl["own"]]


@functools.lru_cache(maxsize=None)
def seria() -> dict:
    t, p = [], []
    with open(SERIA, encoding="utf-8", newline="") as f:
        for w in csv.DictReader(f):
            t.append(float(w["t_s"]))
            p.append(float(w["p_panel_Pa"]))
    p0 = float(J(ROOT / KARTA_B3)["fluid"]["initial_p_abs_Pa"])
    t, p = np.array([0.0] + t), np.array([p0] + p)
    return {"t": t, "dp": p - p0, "p0": p0, "n_csv": len(t) - 1}


# ---------- pomocnicze: przebieg ----------
def wezly_siatki(out: Path) -> dict:
    return inp(str(out / "siatki/FEA_S/FEA_S.inp"))["W"]


def wezel_P(out: Path) -> int:
    W = wezly_siatki(out)
    k = [n for n, x in W.items() if np.max(np.abs(x - PUNKT)) <= 1e-9]
    assert len(k) == 1, k
    return k[0]


def brzeg(out: Path) -> set:
    W = wezly_siatki(out)
    return {n for n, x in W.items() if min(abs(x[0] - X0), abs(x[0] - X0 - LX), abs(x[2] - Z0), abs(x[2] - Z0 - LZ)) <= 1e-9}


def karta_F(out: Path, d: str = "ccx/dyn") -> tuple[np.ndarray, np.ndarray, float, list]:
    """(t, a, ΣF_y,ref, wiersze *CLOAD) karty rozdzielonej katalogu."""
    t, a = amplituda(out / d / "obciazenie_amp.inp", "DP")
    rows, o = cload(out / d / "obciazenie_cload.inp")
    assert o == {"AMPLITUDE": "DP"}, o
    return t, a, sum(v for _, dof, v in rows if dof == 2), rows


def u_c(out: Path, job: str) -> list:
    """[(t, u_y)] węzła środka z .dat biegu (bloki U w PUNKT)."""
    n = wezel_P(out)
    return [(t, b[n][1]) for t, b in dat_bloki(str(out / "ccx" / job / f"{job}.dat"))[("U", "PUNKT")]]


def dV_dat(out: Path, job: str = "dyn") -> list:
    """[(t, ΔV)] = Σ_e A_e·średnia(u_y węzłów elementu) z bloków U płata w .dat (wzór niezależny od wag M12)."""
    d = inp(str(out / "siatki/FEA_S/FEA_S.inp"))
    W = d["W"]
    el = [(abs(np.cross(W[q[2]] - W[q[0]], W[q[3]] - W[q[1]])[1]) / 2, q) for _, q in d["E"].values()]
    return [(t, sum(A * np.mean([b[n][1] for n in q]) for A, q in el))
            for t, b in dat_bloki(str(out / "ccx" / job / f"{job}.dat"))[("U", "PANEL_Y_MAX")]]


def ij(x, tol: float = 1e-12) -> tuple[int, int]:
    """Indeks (i, j) węzła siatki 40×56 z (x, z); tol: INP pełna precyzja 1e-12, .frd 6 cyfr znaczących (z ≥ 1: rozdzielczość 1e-5) 6e-6."""
    i, j = round((x[0] - X0) / (LX / NX)), round((x[2] - Z0) / (LZ / NZ))
    assert abs(x[0] - X0 - i * LX / NX) <= tol and abs(x[2] - Z0 - j * LZ / NZ) <= tol, x
    return i, j


def dV_frd(out: Path, job: str = "dyn") -> list:
    """[(t, ΔV)] z węzłów rozwiniętych .frd: średnia u_y dwóch powierzchni (y_P ± h/2) w węźle (i, j), potem Σ_e A_e·średnia."""
    F = frd(str(out / "ccx" / job / f"{job}.frd"))
    d = inp(str(out / "siatki/FEA_S/FEA_S.inp"))
    W = d["W"]
    para = {}
    for nf, x in F["W"].items():
        assert abs(abs(x[1] - PUNKT[1]) - H / 2) <= 6e-6, (nf, x)
        para.setdefault(ij(x, 6e-6), []).append(nf)
    assert len(para) == len(W) and all(len(v) == 2 for v in para.values())
    klucz = {n: ij(x) for n, x in W.items()}
    el = [(abs(np.cross(W[q[2]] - W[q[0]], W[q[3]] - W[q[1]])[1]) / 2, q) for _, q in d["E"].values()]
    out_ = []
    for k in F["K"]:
        u = {n: 0.5 * sum(k["DISP"][m][1] for m in para[klucz[n]]) for n in W}
        out_.append((k["t"], sum(A * np.mean([u[n] for n in q]) for A, q in el)))
    return out_


def czasy(r: dict) -> dict:
    return r["kontrole"]["S5"]["wywolania"]


@functools.lru_cache(maxsize=None)
def ocena_kodu(rd: str) -> tuple:
    """Kod (arcflash.k15_4a) na zapisanym przebiegu: kontekst z plików, ocena bez solvera i bez konwersji VTU."""
    from arcflash import k15_4a as K
    out = Path(rd)
    r = J(out / "results.json")
    k = K.wczytaj_karte(ROOT)
    ctx = K.kontekst(out, ROOT, k, r["rodzaj"] == "ROBOCZY", czasy(r))
    Kc, dyn, wz = K.ocen(ctx, k)
    K.eksporty(ctx, Kc, dyn, konwertuj=False)
    return Kc, dyn, wz, ctx


# ---------- W: wzorce, wejścia, etykiety ----------
def test_W0_wzorce_i_progi():
    D = E_PA * H ** 3 / (12 * (1 - NU ** 2))
    assert WZ["D_Nm"] == pytest.approx(D, rel=1e-12) and WZ["a_m"] == pytest.approx(LX, rel=1e-12) and WZ["b_m"] == LZ
    assert WZ["A_m2"] == pytest.approx(A_PANEL, rel=1e-12) and WZ["h_m"] == H and WZ["E_Pa"] == E_PA and WZ["rho_kg_m3"] == RHO
    a_T = 0.00207 + (LZ / LX - 1.4) / 0.1 * (0.0022 - 0.00207)          # Timoshenko tab. 35, interpolacja b/a = 1/0,7
    assert abs(WZ["alfa"] / a_T - 1) <= 1e-3 and 1.99 <= WZ["rzad_obserwowany_alfa"] <= 2.01 and 1.99 <= WZ["rzad_obserwowany_f1"] <= 2.01
    assert WZ["w_c_q_ref_m"] == pytest.approx(WZ["alfa"] * 1e4 * LX ** 4 / D, rel=1e-12)
    f_fd = [x["f1_Hz"] for x in WZ["fd"]]
    assert WZ["f1_Hz"] == pytest.approx(f_fd[2] + (f_fd[2] - f_fd[1]) / 3, rel=1e-9) and 35.0 < WZ["f1_Hz"] < 35.3
    assert np.allclose(WZ["T45"]["F_N"], F_T45, atol=1e-9) and np.allclose(WZ["T45"]["O_m"], O_T45, atol=1e-12)
    assert np.allclose(WZ["T45"]["M_O_Nm"], M_T45, atol=1e-9) and np.allclose(WZ["T13_liniowe"]["M_c_Nm"], M_T13, atol=1e-9)
    assert M_T13 == pytest.approx([-583.333333, 0.0, 171.5], abs=1e-5) and WZ["T13_trojkat"]["I_Ns"] == pytest.approx(I_TRI, rel=1e-12) == 35.0
    assert list(WZ["srodek_m"]) == list(PUNKT) and list(WZ["narozniki_O_m"]) == list(NAROZNIK)
    assert {x: v for x, v in WZ["progi"].items() if x != "H2"} == PR and WZ["progi"]["H2"] == 0.01


def test_W1_wejscia_specyfikacja_karta_wersje(k154a_run):
    out, r = k154a_run
    assert r["stage"] == "K15" and r["rodzaj"] in ("TECH", "ROBOCZY") and r["run_id"] == out.name and out.name.startswith("K15.4a-")
    assert r["spec"] == {"file": SPEC, "sha256": SPEC_SHA} and shaf(ROOT / SPEC) == SPEC_SHA
    assert r["karta"] == {"file": KARTA, "sha256": shaf(ROOT / KARTA)}
    S1 = r["kontrole"]["S1"]
    assert S1["status"] == "PASS" and all(v["zgodny"] for v in S1["bramki_INDEX"].values())
    assert {e: v["status"] for e, v in S1["bramki_INDEX"].items()} == {"K15.2b": "ODEBRANY", "K15.3b": "ODEBRANY_WYNIK_FAIL", "K15.3c": "ODEBRANY"}
    for grupa in ("wejscia_sha256", "przypiete_sha256", "czytane_sha256"):
        for rel, s in S1[grupa].items():
            assert shaf(ROOT / rel) == s, rel
    k = J(ROOT / KARTA)
    assert {w["plik"]: w["sha256"] for w in k["wejscia"].values()} == S1["wejscia_sha256"]
    r3b = J(ROOT / RUN_3B / "results.json")["pliki_sha256"]
    assert k["chwile_pol_P1"] == CHWILE_P1 and k["case_cfd_P1"] == f"{RUN_3B}/cfd/P1/case" and k["case_cfd_B2"] == f"{RUN_B2}/CFD/case"
    for ch in ["0"] + CHWILE_P1:
        rel = f"{RUN_3B}/cfd/P1/case/{ch}/p"
        assert S1["przypiete_sha256"][rel] == r3b[f"cfd/P1/case/{ch}/p"] == shaf(ROOT / rel), ch
    assert {f"{RUN_3B}/cfd/P1/case/{ch}/uniform/time" for ch in CHWILE_P1} == set(S1["czytane_sha256"])
    assert r["wejscia_po"] == {"zgodne": True, "zmienione": [], "n_plikow": len(S1["wejscia_sha256"]) + len(S1["przypiete_sha256"])
                               + len(S1["czytane_sha256"])}
    assert r["kontrole"]["S4"]["status"] == "PASS" and r["S"] == "PASS"
    S5 = r["kontrole"]["S5"]
    assert "2.22" in S5["wersja_ccx"] and set(S5["wywolania"]) == {"m1", "m2", "r1", "dyn", "x3"}
    assert S5["suma_zegara_s"] == pytest.approx(sum(v["czas_s"] for v in S5["wywolania"].values()), rel=1e-12)
    assert r["env"]["numpy"] and r["env"]["scipy"]


def _etykiety_spec() -> dict:
    s = (ROOT / SPEC).read_text(encoding="utf-8")
    sek = s[s.index("## 7. Etykiety"):s.index("## 8. ")]
    return {m.group(1): _norm(m.group(2)) for m in re.finditer(r"\*\*(E\d) \([^)]*\):\*\* „(.*?)”", sek, re.S)}


def test_W2_etykiety_doslownie(k154a_run):
    out, r = k154a_run
    sp = _etykiety_spec()
    assert sorted(sp) == ["E1", "E2", "E3", "E4", "E5", "E6"]
    L = (ROOT / PORT).read_text(encoding="utf-8").splitlines()
    i = next(n for n, x in enumerate(L) if "Tekst do raportu i sceny V3 od teraz" in x)
    blok = []
    for x in L[i + 1:]:
        if not x.lstrip().startswith(">"):
            break
        blok.append(x.lstrip()[1:])
    e1 = _norm(" ".join(blok)).strip("„”")
    assert e1 == sp["E1"] and e1.startswith("Uproszczenie: praca klapy") and e1.endswith("o ≤ 1,25%.")
    assert {x: _norm(v) for x, v in r["etykiety"].items()} == sp
    assert r["etykieta"] == "pokaz techniczny V3 na geometrii demo (D01 v2); jawne, bez powiernika (D03 v4); TECH"
    w = r["wykresy"]
    assert set(w) == {"obciazenie", "u_c", "mapa_uy", "dV_V"}
    for v in w.values():
        assert (out / v["plik"]).stat().st_size > 20000 and shaf(out / v["plik"]) == v["sha256"]


# ---------- O1, S2, S3: seria i siatki ----------
def test_O1_seria_dp_i_amplituda(k154a_run):
    out, r = k154a_run
    s = seria()
    assert s["p0"] == P0 and s["n_csv"] == N_SERII - 1 and len(s["t"]) == N_SERII and s["t"][0] == 0.0
    assert np.all(np.diff(s["t"]) > 0) and s["t"][1] == pytest.approx(1e-5, abs=1e-15) and s["t"][-1] == pytest.approx(0.1, abs=1e-12)
    i = int(np.argmax(s["dp"]))
    assert s["dp"][i] == pytest.approx(DP_MAX, abs=0.005) and s["t"][i] == pytest.approx(T_DP_MAX, abs=1e-12)
    O1 = r["kontrole"]["O1"]
    assert O1["status"] == "PASS" and O1["n"] == N_SERII and O1["p0_Pa"] == P0 and O1["pole_0_P1_max_odch_od_p0_Pa"] == 0.0
    assert abs(O1["dp_max_Pa"] - s["dp"][i]) <= PR["O1"] * abs(s["dp"][i]) and abs(O1["t_dp_max_s"] - s["t"][i]) <= PR["O1"]
    assert np.all(pole_p_plat(CASE_P1, "0") == P0)                       # punkt (0; 0): pole początkowe p₀ na ścianach panelu
    for d in ("obciazenie/FEA_S", "obciazenie/FEA_B", "ccx/dyn", "ccx/r1", "ccx/x3"):
        t, a = amplituda(out / d / "obciazenie_amp.inp", "DP")
        assert len(t) == N_SERII and np.max(np.abs(t - s["t"])) <= 1e-12, d
        assert np.max(np.abs(a - s["dp"] / 1e4)) <= PR["O1"] * np.max(np.abs(s["dp"] / 1e4)), d


def test_S2_generator_odtwarza_FEA_R(k154a_run):
    out, r = k154a_run
    a, b = out / "siatki/S2/FEA_R.inp", ROOT / RUN_B2 / "FEA/FEA_R.inp"
    da, db = inp(str(a)), inp(str(b))
    assert set(da["W"]) == set(db["W"]) and all(np.array_equal(da["W"][n], db["W"][n]) for n in db["W"]) and da["E"] == db["E"]
    assert a.read_bytes().split(b"\n", 2)[2] == b.read_bytes().split(b"\n", 2)[2] and len(db["W"]) == 1189 and len(db["E"]) == 1120
    assert r["kontrole"]["S2"]["status"] == "PASS"


def test_S3_siatka_FEA_S_i_para(k154a_run):
    out, r = k154a_run
    d = inp(str(out / "siatki/FEA_S/FEA_S.inp"))
    W, E = d["W"], d["E"]
    assert len(W) == (NX + 1) * (NZ + 1) and len(E) == NX * NZ and {t for t, _ in E.values()} == {"S4"}
    assert sorted(d["NS"]["PANEL_Y_MAX"]) == sorted(W) and d["naglowek"] == d["mesh_id_tresci"]
    assert d["naglowek"].startswith("V3-DEMO:FEA_panel_40x56:")
    assert {ij(x) for x in W.values()} == {(i, j) for i in range(NX + 1) for j in range(NZ + 1)}
    assert all(abs(x[1] - PUNKT[1]) <= 1e-12 for x in W.values())
    A, n_plus = 0.0, 0
    for _, q in E.values():
        s = np.cross(W[q[2]] - W[q[0]], W[q[3]] - W[q[1]]) / 2
        A += np.linalg.norm(s)
        n_plus += s[1] > 0
    assert A == pytest.approx(A_PANEL, rel=1e-12) and n_plus == len(E)
    p = J(out / "siatki/FEA_S/para.json")
    assert p["FEA"]["mesh_id"] == d["naglowek"] and p["CFD"]["mesh_id"] == J(ROOT / RUN_B2 / "mapa_encji.json")["eksporty"]["CFD"]["mesh_id"]
    assert p["para"] == {"nazwa": "panel", "CFD": "panel_y_max", "FEA": "panel_y_max"} and p["rama"]["id"] == "V3-rama-1"
    assert r["kontrole"]["S3"]["status"] == "PASS" and r["kontrole"]["S3"]["mesh_id"] == d["naglowek"]


# ---------- T45, X1, X2 ----------
@pytest.mark.parametrize("siatka", ["FEA_S", "FEA_B"])
def test_T45_sily_i_moment_odczyt_INP(k154a_run, siatka):
    out, r = k154a_run
    D = out / "obciazenie" / siatka
    p_inp = out / "siatki/FEA_S/FEA_S.inp" if siatka == "FEA_S" else ROOT / RUN_B2 / "FEA/FEA_B.inp"
    d = inp(str(p_inp))
    rows, o = cload(D / "obciazenie_cload.inp")
    F, M = sumy(rows, d["W"], O_T45)
    assert _e(F, F_T45) <= PR["T45_F"] and _e(M, M_T45) <= PR["T45_M"], (F, M)
    assert o == {"AMPLITUDE": "DP"} and {dof for _, dof, _ in rows} == {2} and min(v for _, _, v in rows) > 0
    assert (D / "obciazenie_cload.inp").read_text(encoding="utf-8").splitlines()[0] == f"** mesh_id = {d['naglowek']}"
    L = [x for x in (D / "sily.csv").read_text(encoding="utf-8").splitlines() if x and not x.startswith("#")]
    assert L[0] == "mesh_id,node_id,dof,t_s,F,jednostka"
    sc = [x.split(",") for x in L[1:]]
    assert {c[0] for c in sc} == {d["naglowek"]} and {c[5] for c in sc} == {"N"} and len(sc) == 3 * len(d["W"])
    assert {(int(c[1]), int(c[2])) for c in sc} == {(n, k) for n in d["W"] for k in (1, 2, 3)}
    Fs = np.zeros(3)
    for c in sc:
        Fs[int(c[2]) - 1] += float(c[4])
    assert np.linalg.norm(Fs - F) <= 1e-10 * np.linalg.norm(F)        # bilans portu: tabela sił (repr) = karta (12 cyfr, zera pominięte)
    v = r["kontrole"]["T45"]["siatki"][siatka]
    assert np.linalg.norm(np.array(v["F_N"]) - F) <= 1e-12 * np.linalg.norm(F_T45) and np.linalg.norm(np.array(v["M_Nm"]) - M) <= 1e-12 * np.linalg.norm(M_T45)
    assert v["e_F"] == pytest.approx(_e(F, F_T45), abs=1e-12) and v["e_M"] == pytest.approx(_e(M, M_T45), abs=1e-12) and v["status"] == "PASS"
    assert r["kontrole"]["T45"]["status"] == r["T45"] == "PASS"


@pytest.mark.parametrize("x,kod", [("X1", "E_NORMALNA"), ("X2", "E_MESH_ID")])
def test_X1_X2_odmowa_przed_CCX(k154a_run, x, kod):
    out, r = k154a_run
    v = r["kontrole"][x]
    assert v["status"] == "PASS" and v["wynik_M12"] == "ODMOWA" and kod in v["kody"] and v["pliki"] == [] and not (out / x).exists()


def test_X_kod_odmowy_ponownie(k154a_run, tmp_path):
    """X1, X2: kod (arcflash.k15_4a.mapuj_pole) ponownie na tych samych wejściach → te same kody, katalog i pliki nie powstają."""
    from arcflash import k15_4a as K
    out, r = k154a_run
    k = K.wczytaj_karte(ROOT)
    para = J(ROOT / RUN_B2 / "przekazanie/para.json")
    sciana, druga = K.strony(k, [0.0, 1.0, 0.0], P0)
    n = len(plat(CASE_B2)["A"])
    O = list(O_T45)
    v1 = K.mapuj_pole(CASE_B2, ROOT / RUN_B2 / "FEA/FEA_B.inp", para, [P0 + 1e4] * n, {**sciana, "normalna": [0.0, -1.0, 0.0]}, druga, O,
                      tmp_path / "X1", "przedzial_luku", {})
    p2 = json.loads(json.dumps(para))
    p2["FEA"]["mesh_id"] = J(ROOT / RUN_B2 / "mapa_encji.json")["poprzednie"]["FEA"]["mesh_id"]
    v2 = K.mapuj_pole(CASE_B2, ROOT / RUN_B2 / "FEA/FEA_B.inp", p2, [P0 + 1e4] * n, sciana, druga, O, tmp_path / "X2", "przedzial_luku", {})
    assert v1["status"] == v2["status"] == "ODMOWA" and "E_NORMALNA" in v1["kody"] and "E_MESH_ID" in v2["kody"]
    assert not (tmp_path / "X1").exists() and not (tmp_path / "X2").exists()
    v0 = K.mapuj_pole(CASE_B2, ROOT / RUN_B2 / "FEA/FEA_B.inp", para, [P0 + 1e4] * n, sciana, druga, O, tmp_path / "OK", "przedzial_luku", {})

    def dane(p: Path) -> list:
        return [x for x in p.read_text(encoding="utf-8").splitlines() if not x.startswith("#")]
    assert v0["status"] == "PRZYJETE" and dane(tmp_path / "OK" / "sily.csv") == dane(out / "obciazenie/FEA_B/sily.csv")


# ---------- T13 ----------
@pytest.mark.parametrize("siatka", ["FEA_S", "FEA_B"])
def test_T13_i_pole_liniowe_dwie_siatki(k154a_run, siatka):
    out, r = k154a_run
    p_inp = out / "siatki/FEA_S/FEA_S.inp" if siatka == "FEA_S" else ROOT / RUN_B2 / "FEA/FEA_B.inp"
    d = inp(str(p_inp))
    rows, o = cload(out / "T13" / f"liniowe_{siatka}" / "cload.inp")
    F, M = sumy(rows, d["W"], PUNKT)
    assert o == {} and _e(F, F_T45) <= PR["T13_F"] and _e(M, M_T13) <= PR["T13_M"], (F, M)
    assert all(v > 0 for _, dof, v in rows if dof == 2) and all(v == 0.0 for _, dof, v in rows if dof != 2)
    assert {n for n, dof, _ in rows if dof == 2} == set(d["W"])
    v = r["kontrole"]["T13"]["i_pole_stale_i_liniowe"][siatka]
    assert v["e_F"] == pytest.approx(_e(F, F_T45), abs=1e-12) and v["e_M"] == pytest.approx(_e(M, M_T13), abs=1e-12) and v["status"] == "PASS"


def test_T13_ii_impuls_trojkatny(k154a_run):
    out, r = k154a_run
    D = out / "T13/trojkat"
    t, a = amplituda(D / "obciazenie_amp.inp", "TRI")
    rows, o = cload(D / "obciazenie_cload.inp")
    Fy = sum(v for _, dof, v in rows if dof == 2)
    assert o == {"AMPLITUDE": "TRI"} and len(t) == 1001 and np.max(np.abs(t - np.arange(1001) * 1e-5)) <= 1e-15
    assert a[0] == 0.0 and a[500] == pytest.approx(1.0, abs=1e-12) and a[-1] == pytest.approx(0.0, abs=1e-12) and Fy == pytest.approx(7000.0, rel=1e-12)
    I_k = float(np.trapezoid(a, t)) * Fy
    tc = np.arange(101) * DT
    I_c = float(np.trapezoid(np.interp(tc, t, a), tc)) * Fy
    assert abs(I_k - I_TRI) / I_TRI <= PR["T13_I"] and abs(I_c - I_TRI) / I_TRI <= PR["T13_I"], (I_k, I_c)
    v = r["kontrole"]["T13"]["ii_impuls_trojkatny"]
    assert v["I_karta_Ns"] == pytest.approx(I_k, rel=1e-12) and v["I_przyrosty_CCX_Ns"] == pytest.approx(I_c, rel=1e-12) and v["status"] == "PASS"


def test_T13_iii_obciazenie_rzeczywiste(k154a_run):
    out, r = k154a_run
    s = seria()
    pc = plat(CASE_B2)
    A, c = float(pc["A"].sum()), (pc["C"] * pc["A"][:, None]).sum(axis=0) / pc["A"].sum()
    assert A == pytest.approx(A_PANEL, rel=1e-12) and np.allclose(pc["S"] / pc["A"][:, None], [0, 1, 0], atol=1e-12)
    t, a, Fy, rows = karta_F(out, "obciazenie/FEA_S")
    F_c, F_k = s["dp"] * A, a * Fy
    eF = float(np.max(np.abs(F_k - F_c)) / np.max(np.abs(F_c)))
    eI = abs(float(np.trapezoid(F_k, t)) - float(np.trapezoid(F_c, s["t"]))) / abs(float(np.trapezoid(F_c, s["t"])))
    _, M_ref = sumy(rows, wezly_siatki(out), NAROZNIK)
    M_c = np.outer(F_c, np.cross(c - NAROZNIK, [0.0, 1.0, 0.0]))
    eM = float(np.max(np.linalg.norm(np.outer(a, M_ref) - M_c, axis=1)) / np.max(np.linalg.norm(M_c, axis=1)))
    assert eF <= PR["T13_F"] and eI <= PR["T13_I"] and eM <= PR["T13_M"], (eF, eI, eM)
    p1 = plat(CASE_P1)
    k = J(ROOT / KARTA)
    for ch in k["chwile_pol_P1"]:
        F_p1 = float(((pole_p_plat(CASE_P1, ch) - P0) * p1["A"]).sum())
        assert abs(float(np.interp(float(ch), t, a)) * Fy - F_p1) <= PR["T13_F"] * np.max(np.abs(F_c)), ch
    v = r["kontrole"]["T13"]["iii_obciazenie_rzeczywiste"]
    assert v["e_F_max_skali"] == pytest.approx(eF, abs=1e-9) and v["e_I"] == pytest.approx(eI, abs=1e-9) and v["e_M_max_skali"] == pytest.approx(eM, abs=1e-9)
    assert v["status"] == "PASS" and r["kontrole"]["T13"]["status"] == r["T13"] == "PASS"
    assert len(r["kontrole"]["O3i"]["chwile"]) == 10 and r["kontrole"]["O3i"]["status"] == "INFORMACYJNIE"


# ---------- M1, M2, R1 ----------
def test_M1_statyka_wobec_plyty(k154a_run):
    out, r = k154a_run
    D = out / "ccx/m1"
    assert "*ERROR" not in (D / "m1.log").read_text(encoding="utf-8", errors="replace") and sta(D / "m1.sta")[-1][2] == pytest.approx(1.0, abs=1e-9)
    t, a = amplituda(D / "obciazenie_amp.inp", "DP")
    assert list(t) == [0.0, 1.0] and list(a) == [1.0, 1.0]
    (tu, u), = u_c(out, "m1")
    w = WZ["w_c_q_ref_m"]
    assert abs(u / w - 1) <= PR["T46_mech"], (u, w)
    v = r["kontrole"]["M1"]
    assert v["u_c_m"] == u and v["e"] == pytest.approx(u / w - 1, abs=1e-6) and v["status"] == "PASS"


def test_M2_czestosc_wobec_plyty(k154a_run):
    out, r = k154a_run
    tab, ks = dat_f(out / "ccx/m2/m2.dat")
    assert len(tab) == 4 and abs(ks[1][1]) >= 10 * max(abs(ks[1][0]), abs(ks[1][2])), (tab, ks)
    e = tab[0][3] / WZ["f1_Hz"] - 1
    assert abs(e) <= PR["T14_f1"], (tab[0], WZ["f1_Hz"])
    v = r["kontrole"]["M2"]
    assert v["f1_Hz"] == tab[0][3] and v["e"] == pytest.approx(e, abs=1e-6) and v["status"] == "PASS"


def test_R1_bilans_reakcji_karty_rozdzielonej(k154a_run):
    out, r = k154a_run
    D = out / "ccx/r1"
    t, a, Fy, rows = karta_F(out, "ccx/r1")
    pod = set(nset_decku(D / "r1.inp", "PODPORY"))
    assert pod == brzeg(out) and len(pod) == 2 * (NX + 1) + 2 * (NZ + 1) - 4
    s = seria()
    bl = dat_bloki(str(D / "r1.dat"))[("RFT", "PODPORY")]
    assert [x for x, _ in bl] == pytest.approx(R1_T, abs=PR["t_s"]) and len(sta(D / "r1.sta")) == len(R1_T)
    for tz, b in bl:
        ak = float(np.interp(tz, t, a))
        F_all, F_wol = np.zeros(3), np.zeros(3)
        for n, dof, v in rows:
            F_all[dof - 1] += ak * v
            if n not in pod:
                F_wol[dof - 1] += ak * v
        assert np.linalg.norm(np.array(b["suma"]) + F_wol) <= PR["R1"] * np.linalg.norm(F_all), (tz, b["suma"], F_wol)
        dp = float(np.interp(tz, s["t"], s["dp"]))
        assert abs(F_all[1] - dp * A_PANEL) <= PR["R1"] * abs(dp * A_PANEL), (tz, F_all, dp)
    assert r["kontrole"]["R1"]["status"] == "PASS"


# ---------- O5, Z1, ΔV ----------
def test_O5_kompletnosc_i_ugiecie(k154a_run):
    out, r = k154a_run
    t_k, inc = okno(r)
    D = out / "ccx/dyn"
    log = (D / "dyn.log").read_text(encoding="utf-8", errors="replace")
    assert "*ERROR" not in log and "Version 2.22" in log and czasy(r)["dyn"]["kod"] == 0
    s = sta(D / "dyn.sta")
    assert len(s) == inc and [x[1] for x in s] == list(range(1, inc + 1)) and s[-1][2] == pytest.approx(t_k, abs=PR["t_s"])
    assert max(abs(x[2] - (i + 1) * DT) for i, x in enumerate(s)) <= 5e-7 * t_k
    h = u_c(out, "dyn")
    assert len(h) == inc // CO and [x for x, _ in h] == pytest.approx([(i + 1) * CO * DT for i in range(inc // CO)], abs=PR["t_s"])
    j = int(np.argmax([u for _, u in h]))
    v = r["kontrole"]["O5"]
    assert v["status"] == "PASS" and v["u_c_m"] == [u for _, u in h] and v["u_max_m"] == h[j][1] and v["t_u_max_s"] == h[j][0]
    P = dict(dat_bloki(str(D / "dyn.dat"))[("U", "PANEL_Y_MAX")])[h[j][0]]
    assert len(P) == (NX + 1) * (NZ + 1) and max(x[1] for x in P.values()) == v["klatka_szczytu"]["u_y_max_wezly_m"]
    assert r["wyniki"]["u_max_sceny_m"] == h[j][1] and r["wyniki"]["t_u_max_s"] == h[j][0]


def test_Z1_naprezenia_ponizej_Re(k154a_run):
    out, r = k154a_run
    t_k, inc = okno(r)
    F = frd(str(out / "ccx/dyn/dyn.frd"))
    assert len(F["K"]) == inc // CO and all(k["bloki"].get("STRESS") == 6 and k["bloki"].get("DISP") == 3 for k in F["K"])
    v_max = max(k["vM_max"] for k in F["K"])
    v = r["kontrole"]["Z1"]
    assert v["vM_max_Pa"] == pytest.approx(v_max, rel=1e-12) and v["Re_Pa"] == RE == J(ROOT / DEMO)["pola"]["panel"]["wartosc"]["material"]["Re_Pa"]
    assert (v["status"] == "PASS") == (v_max < RE) and (r["wyniki"]["u_max_status"] == "ZAPIS") == (v_max < RE)
    assert r["wyniki"]["u_max_m"] == (max(u for _, u in u_c(out, "dyn")) if v_max < RE else None)
    if v_max >= RE:
        assert r["wyniki"]["u_max_m"] is None and r["wyniki"]["etykieta_modelu"] == "model sprężysty przekroczony"


def test_DV_objetosc_z_ugiecia_dwie_drogi(k154a_run):
    out, r = k154a_run
    v = r["kontrole"]["O5"]
    a = dV_dat(out)
    b = dV_frd(out)
    s = max(abs(x) for _, x in a)
    assert [t for t, _ in a] == v["t_plat_s"] and len(b) == len(a) and all(abs(x[0] - y[0]) <= PR["t_s"] for x, y in zip(a, b))
    assert max(abs(x - y) for (_, x), y in zip(a, v["dV_m3"])) <= 1e-9 * s
    assert max(abs(x[1] - y[1]) for x, y in zip(a, b)) <= 1e-6 * s                  # spec. §6: .frd (średnia obu powierzchni) ≤ 1e-6·ΔV_max
    assert r["V_m3"]["wartosc"] == pytest.approx(V_LUKU, rel=1e-11) and r["wyniki"]["dV_V_max"] == pytest.approx(max(v["dV_m3"]) / V_LUKU, rel=1e-10)


# ---------- T46: eksport ----------
def _eksport(out: Path, oe: Path, job: str, s_u: float, n_ocz: int, F_ref: tuple) -> float:
    ix = indeks(oe)
    t = [w["t"] for w in ix]
    assert len(ix) == n_ocz and [w["lp"] for w in ix] == list(range(1, n_ocz + 1)) and all(b - a > 0 for a, b in zip(t, t[1:]))
    assert t == pytest.approx([(i + 1) * CO * DT for i in range(n_ocz)], abs=PR["t_s"]) and {w["faza"] for w in ix} == {1}
    Fr = frd(str(out / "ccx" / job / f"{job}.frd"))
    assert [w["klatka"] for w in ix] == list(range(1, n_ocz + 1)) and [w["przyrost"] for w in ix] == [(i + 1) * CO for i in range(n_ocz)]
    ta, aa, Fy = F_ref
    for w in ix:
        assert w["rodzaj"] == RODZAJ and w["stan"] and w["u_zad"] == "" and w["krok"] == 1
        assert abs(w["F_zad"] - float(np.interp(w["t"], ta, aa)) * Fy) <= 1e-9 * Fy, w
        assert Fr["K"][w["klatka"] - 1]["t"] == pytest.approx(w["t"], abs=PR["t_s"])
    assert pvd(oe / "przebieg.pvd") == [(w["plik"], pytest.approx(w["t"], abs=1e-12)) for w in ix]
    xyz = PUNKT + np.array([0.0, H / 2, 0.0])
    v0 = vtu(oe / ix[0]["plik"])
    dd = np.linalg.norm(v0["punkty"] - xyz, axis=1)
    k = int(np.argmin(dd))
    assert dd[k] <= 1e-6
    nf = min(Fr["W"], key=lambda n: np.linalg.norm(Fr["W"][n] - xyz))
    assert np.linalg.norm(Fr["W"][nf] - xyz) <= 1e-6
    e = 0.0
    for w in ix:
        v = vtu(oe / w["plik"])
        assert v["n"] == len(Fr["W"]) and v["PD"]["U"].shape[1] == 3 and v["PD"]["S"].shape[1] == 6
        e = max(e, float(np.max(np.abs(v["PD"]["U"][k].astype(float) - np.array(Fr["K"][w["klatka"] - 1]["DISP"][nf])))) / s_u)
    idx = J(oe / "indeks.json")
    assert idx["n_chwil"] == n_ocz and idx["pola"]["U"]["jednostka"] == "m" and idx["pola"]["S"]["jednostka"] == "Pa" and idx["czas"]["jednostka"] == "s"
    assert idx["jednostki"]["dlugosc"] == "m" and {x: _norm(v) for x, v in idx["etykiety"].items()} == _etykiety_spec()
    return e


def test_T46_eksport_FRD_VTU_i_mechanika(k154a_run):
    out, r = k154a_run
    t_k, inc = okno(r)
    h = u_c(out, "dyn")
    s_u = max(u for _, u in h)
    ta, aa, Fy, _ = karta_F(out)
    e = _eksport(out, out / "scena", "dyn", s_u, inc // CO, (ta, aa, Fy))
    assert e <= PR["T46_konwersja"], e
    v, T = r["kontrole"]["T46_eksport"], r["kontrole"]["T46"]
    assert v["e_konwersji_skali_u"] == pytest.approx(e, abs=1e-12) and v["s_u_m"] == s_u and v["n_chwil"] == inc // CO
    assert T["status"] == r["T46"] == "PASS" and T["mechanika_M1"] and T["czestosc_M2"] and T["warunek_R1"] and T["chwile_100proc"]


def test_X3_bieg_urwany(k154a_run):
    out, r = k154a_run
    t_k, inc = okno(r)
    D = out / "ccx/x3"
    s = sta(D / "x3.sta")
    assert len(s) == INC_X3 and s[-1][2] == pytest.approx(INC_X3 * DT, abs=PR["t_s"]) and czasy(r)["x3"]["kod"] != 0
    v = r["kontrole"]["X3"]
    h = u_c(out, "x3")
    j = int(np.argmax([u for _, u in h]))
    assert v["kompletnosc"]["kod"] == "E_URWANY" and v["szczyt_dostepny"]["u_m"] == h[j][1] and v["szczyt_dostepny"]["t_s"] == h[j][0]
    assert v["szczyt_dostepny"]["opis"] == "w oknie 0–15 ms (bieg urwany)"
    assert v["u_max_okna"] == {"status": "BLOCKED", "kod": "E_URWANY"} and v["dV_max"] == {"status": "BLOCKED", "kod": "E_URWANY"}
    ta, aa, Fy, _ = karta_F(out, "ccx/x3")
    e = _eksport(out, out / "X3/eksport", "x3", max(abs(u) for _, u in h), INC_X3 // CO, (ta, aa, Fy))
    assert e <= PR["T46_konwersja"] and v["eksport"]["e_konwersji_skali_u"] == pytest.approx(e, abs=1e-12)
    assert v["status"] == "PASS" and r["X"] == "PASS"


# ---------- P: wejścia CCX od nowa (bez solvera) i semantyka decków ----------
def test_P_wejscia_CCX_od_nowa_i_semantyka(k154a_run, tmp_path):
    from arcflash import k15_4a as K
    out, r = k154a_run
    t_k, inc = okno(r)
    k = K.wczytaj_karte(ROOT)
    K.przygotuj(k, ROOT, tmp_path / "P", r["rodzaj"] == "ROBOCZY")

    def pliki(d: Path) -> dict:
        return {p.relative_to(d).as_posix(): p.read_bytes() for top in ("siatki", "obciazenie", "T13", "ccx") for p in (d / top).rglob("*")
                if p.is_file() and "gmsh" not in p.parts and (top != "ccx" or p.suffix == ".inp")}
    a, b = pliki(tmp_path / "P"), pliki(out)
    assert set(a) == set(b) and len(a) > 30
    for f in sorted(a):
        assert a[f] == b[f], f
    demo = J(ROOT / DEMO)["pola"]["panel"]["wartosc"]
    assert demo["grubosc_m"] == H and demo["material"]["E_Pa"] == E_PA and demo["material"]["rho_kg_m3"] == RHO
    m = {s: w for s, o, f, w in slowa_kluczowe(out / "ccx/material.inp")}
    assert m["*ELASTIC"] == [[repr(E_PA), repr(NU)]] and m["*DENSITY"] == [[repr(RHO)]] and "*PLASTIC" not in m
    for job, inc_ in (("dyn", inc), ("x3", INC_X3)):
        D = out / "ccx" / job
        kr = kroki_decku(D / f"{job}.inp")
        assert len(kr) == 2
        mod = {s: (o, f, w) for s, o, f, w in kr[0]}
        assert [w for s, o, f, w in kr[0] if s == "*INCLUDE"] == [[], [], []]
        assert [o["INPUT"] for s, o, f, w in kr[0] if s == "*INCLUDE"] == ["fea.inp", "material.inp", "obciazenie_amp.inp"]
        assert mod["*SHELL SECTION"][0] == {"ELSET": "panel_y_max", "MATERIAL": "STAL_DEMO"} and mod["*SHELL SECTION"][2] == [[repr(H)]]
        assert mod["*BOUNDARY"][2] == [["PODPORY", "1", "6"]] and set(nset_decku(D / f"{job}.inp", "PODPORY")) == brzeg(out)
        assert nset_decku(D / f"{job}.inp", "PUNKT") == [wezel_P(out)]
        st = kr[1]
        assert st[0][0] == "*STEP" and st[0][2] == {"NLGEOM"} and st[0][1] == {"INC": str(inc_)}
        dyn = [(o, f, w) for s, o, f, w in st if s == "*DYNAMIC"]
        assert dyn == [({"ALPHA": "-0.05"}, {"DIRECT"}, [["0.0001", f"{t_k:.12g}"]])]
        assert [o["INPUT"] for s, o, f, w in st if s == "*INCLUDE"] == ["obciazenie_cload.inp"]
        wy = [(s, o, w) for s, o, f, w in st if s in ("*NODE PRINT", "*NODE FILE", "*EL FILE")]
        assert wy == [("*NODE PRINT", {"NSET": "PUNKT", "FREQUENCY": "10"}, [["U"]]), ("*NODE PRINT", {"NSET": "panel_y_max", "FREQUENCY": "10"}, [["U"]]),
                      ("*NODE FILE", {"FREQUENCY": "10"}, [["U"]]), ("*EL FILE", {"FREQUENCY": "10"}, [["S"]])]
        assert not {s for s, o, f, w in st + kr[0]} & {"*DAMPING", "*PLASTIC", "*STATIC", "*MODAL DAMPING"}
        assert (D / "fea.inp").read_bytes() == (out / "siatki/FEA_S/FEA_S.inp").read_bytes()


# ---------- K: kod na zapisanym przebiegu (bez solvera i konwersji) wobec odczytu niezależnego ----------
def test_K_wzorce_karta_seria_kodu():
    from arcflash import k15_4a as K
    k = K.wczytaj_karte(ROOT)
    demo = J(ROOT / DEMO)["pola"]["panel"]["wartosc"]
    w = K.wzorce(k, demo)
    assert np.allclose(w["T45"]["F_N"], F_T45, atol=1e-9) and np.allclose(w["T45"]["O_m"], O_T45, atol=1e-12)
    assert np.allclose(w["T45"]["M_O_Nm"], M_T45, atol=1e-9) and np.allclose(w["T13_liniowe"]["M_c_Nm"], M_T13, atol=1e-9)
    assert w["T13_trojkat"]["I_Ns"] == pytest.approx(I_TRI, rel=1e-12) and np.allclose(w["srodek_m"], PUNKT, atol=1e-12)
    assert np.allclose(w["narozniki_O_m"], NAROZNIK, atol=1e-12)
    wp = K.wzorzec_plyty(demo)
    assert wp["alfa"] == pytest.approx(WZ["alfa"], rel=1e-5) and wp["f1_Hz"] == pytest.approx(WZ["f1_Hz"], rel=1e-5)
    assert wp["D_Nm"] == pytest.approx(WZ["D_Nm"], rel=1e-12) and K.kontrola_karty(k)["status"] == "PASS"
    s, sk = seria(), K.seria_dp(k, ROOT)
    assert np.array_equal(sk["t"], s["t"]) and np.max(np.abs(sk["dp"] - s["dp"])) == 0.0 and sk["p0"] == P0 and sk["O1"]["status"] == "PASS"
    assert sk["a"] == pytest.approx(s["dp"] / 1e4, abs=1e-15)


def test_K_ocena_kodu_na_zapisanym_przebiegu(k154a_run):
    out, r = k154a_run
    t_k, inc = okno(r)
    Kc, dyn, wz, ctx = ocena_kodu(str(out))
    # T45, T13 wobec odczytu niezależnego
    for siatka in ("FEA_S", "FEA_B"):
        p_inp = out / "siatki/FEA_S/FEA_S.inp" if siatka == "FEA_S" else ROOT / RUN_B2 / "FEA/FEA_B.inp"
        F, M = sumy(cload(out / "obciazenie" / siatka / "obciazenie_cload.inp")[0], inp(str(p_inp))["W"], O_T45)
        assert Kc["T45"]["siatki"][siatka]["e_F"] == pytest.approx(_e(F, F_T45), abs=1e-12)
        assert Kc["T45"]["siatki"][siatka]["e_M"] == pytest.approx(_e(M, M_T45), abs=1e-12)
        F, M = sumy(cload(out / "T13" / f"liniowe_{siatka}" / "cload.inp")[0], inp(str(p_inp))["W"], PUNKT)
        assert Kc["T13"]["i_pole_stale_i_liniowe"][siatka]["e_M"] == pytest.approx(_e(M, M_T13), abs=1e-12)
    # M1, M2, R1
    (_, u), = u_c(out, "m1")
    assert Kc["M1"]["u_c_m"] == u and Kc["M1"]["e"] == pytest.approx(u / WZ["w_c_q_ref_m"] - 1, abs=1e-6)
    assert Kc["M2"]["f1_Hz"] == dat_f(out / "ccx/m2/m2.dat")[0][0][3] and Kc["R1"]["status"] == "PASS"
    assert [x["t_dat_s"] for x in Kc["R1"]["chwile"]] == pytest.approx(R1_T, abs=PR["t_s"])
    # O5, ΔV, Z1
    h = u_c(out, "dyn")
    j = int(np.argmax([x for _, x in h]))
    assert dyn["status"] == "PASS" and dyn["u_c_m"] == [x for _, x in h] and dyn["u_max_m"] == h[j][1] and dyn["t_u_max_s"] == h[j][0]
    a = dV_dat(out)
    s = max(abs(x) for _, x in a)
    assert len(dyn["dV_m3"]) == len(a) and max(abs(x - y) for (_, x), y in zip(a, dyn["dV_m3"])) <= 1e-9 * s
    F = frd(str(out / "ccx/dyn/dyn.frd"))
    assert Kc["Z1"]["vM_max_Pa"] == pytest.approx(max(k["vM_max"] for k in F["K"]), rel=1e-12)
    # T46 i X3 (ocena zapisanego eksportu)
    ta, aa, Fy, _ = karta_F(out)
    e = _eksport(out, out / "scena", "dyn", h[j][1], inc // CO, (ta, aa, Fy))
    assert Kc["T46_eksport"]["e_konwersji_skali_u"] == pytest.approx(e, abs=1e-12) and Kc["T46"]["status"] == "PASS"
    assert Kc["T46_eksport"]["chwile"]["max_odch_od_siatki_zapisu_s"] <= PR["t_s"] and Kc["T46_eksport"]["n_chwil"] == inc // CO
    x3 = Kc["X3"]
    h3 = u_c(out, "x3")
    assert x3["kompletnosc"]["kod"] == "E_URWANY" and x3["u_max_okna"]["status"] == "BLOCKED" and x3["dV_max"]["status"] == "BLOCKED"
    assert x3["szczyt_dostepny"]["opis"] == "w oknie 0–15 ms (bieg urwany)" and x3["szczyt_dostepny"]["u_m"] == max(u for _, u in h3)
    ta3, aa3, Fy3, _ = karta_F(out, "ccx/x3")
    e3 = _eksport(out, out / "X3/eksport", "x3", max(abs(u) for _, u in h3), INC_X3 // CO, (ta3, aa3, Fy3))
    assert x3["eksport"]["e_konwersji_skali_u"] == pytest.approx(e3, abs=1e-12) and x3["status"] == "PASS"
    # S1 kodu (wejścia, pliki przypięte i czytane, bramki INDEX) = zapis przebiegu
    from arcflash import k15_4a as K
    assert K.kontrola_wejsc(K.wczytaj_karte(ROOT), ROOT) == r["kontrole"]["S1"]
    # wynik kodu = zapis przebiegu (results)
    for kl in ("T45", "T13", "M1", "M2", "R1", "Z1", "T46"):
        assert Kc[kl]["status"] == r["kontrole"][kl]["status"], kl
    assert Kc["O5"]["u_max_m"] == r["kontrole"]["O5"]["u_max_m"] and Kc["O5"]["dV_max_m3"] == pytest.approx(r["kontrole"]["O5"]["dV_max_m3"], rel=1e-14)
