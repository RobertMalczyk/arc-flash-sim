"""T29 (K02.8): niezależne czytniki wyjść OSS (OpenFOAM, CalculiX FRD/DAT, VTU/PVD) i wzorce analityczne.

Czytnik VTU nie używa vtk: XML + base64 + zlib wg formatu VTK XML, żeby odczyt sceny był niezależny od konwertera.
"""
from __future__ import annotations

import base64
import math
import re
import zlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- metryka i ocena

def e_rel(num, ref) -> float:
    """max_i |num_i − ref_i| / max_i |ref_i| (specyfikacja K02.8)."""
    num, ref = np.asarray(num, float), np.asarray(ref, float)
    if num.shape != ref.shape or ref.size == 0:
        raise ValueError(f"niezgodne kształty {num.shape} vs {ref.shape}")
    return float(np.max(np.abs(num - ref)) / np.max(np.abs(ref)))


def ocena(e: float, limit: float) -> str:
    return "PASS" if (e == e and e <= limit) else "FAIL"


# ---------------------------------------------------------------- wzorce analityczne

def poiseuille_newton(eta, t, K, h, nu, n=200):
    """Rozruch płaskiego Poiseuille'a, płyn newtonowski; eta = odległość od osi / h."""
    eta, t = np.broadcast_arrays(np.asarray(eta, float), np.asarray(t, float))
    s = np.zeros_like(eta)
    for k in range(n):
        m = 2 * k + 1
        s += 32 * (-1) ** k / (m ** 3 * math.pi ** 3) * np.cos(m * math.pi * eta / 2) * np.exp(-m * m * math.pi ** 2 * nu * t / (4 * h * h))
    return K * h * h / (2 * nu) * ((1 - eta ** 2) - s)


def waters_king(eta, t, K, h, nu_s, nu_p, lam, n=200):
    """Waters i King (1970): rozruch płaskiego Poiseuille'a, płyn Oldroyd-B (Maxwell + rozpuszczalnik).
    eta = odległość od osi / h; nu_s rozpuszczalnik, nu_p polimer, lam czas relaksacji. Postać stabilna numerycznie."""
    eta, t = np.broadcast_arrays(np.asarray(eta, float), np.asarray(t, float))
    nu0 = nu_s + nu_p
    E, beta, uinf, T = lam * nu0 / h ** 2, nu_s / nu0, K * h * h / (3 * nu0), t / lam
    s = np.zeros_like(eta)
    for k in range(1, n + 1):
        a = (2 * k - 1) / 2 * math.pi * math.sqrt(E)
        b = (1 + beta * a * a) / 2
        d = b * b - a * a
        if abs(d) < 1e-14:
            A = np.exp(-b * T) * ((b - a * a) * T + 1)
        elif d > 0:
            c = math.sqrt(d)
            r = (b - a * a) / c
            A = 0.5 * ((1 + r) * np.exp((c - b) * T) + (1 - r) * np.exp(-(c + b) * T))
        else:
            c = math.sqrt(-d)
            A = np.exp(-b * T) * ((b - a * a) / c * np.sin(c * T) + np.cos(c * T))
        B = 48 * (-1) ** k / ((2 * k - 1) * math.pi) ** 3 * np.cos((2 * k - 1) * math.pi * eta / 2)
        s += A * B
    return uinf * (1.5 * (1 - eta ** 2) + s)


def cantilever_tip(F, L, E, b) -> float:
    """Euler–Bernoulli: ugięcie końca wspornika o przekroju kwadratowym b×b, δ = F L³ / (3 E I), I = b⁴/12."""
    return F * L ** 3 / (3 * E * b ** 4 / 12)


# ---------------------------------------------------------------- OpenFOAM

def read_foam_scalar_field(path: Path) -> np.ndarray:
    s = Path(path).read_text(encoding="utf-8")
    m = re.search(r"internalField\s+uniform\s+([^;\s]+)\s*;", s)
    if m:
        return np.array([float(m.group(1))])
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\((.*?)\)\s*;", s, re.S)
    if not m:
        raise ValueError(f"{path}: brak internalField")
    v = np.array(m.group(2).split(), float)
    if v.size != int(m.group(1)):
        raise ValueError(f"{path}: {v.size} wartości zamiast {m.group(1)}")
    return v


def read_probe_vector(path: Path) -> tuple[np.ndarray, np.ndarray]:
    t, u = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        a = line.replace("(", " ").replace(")", " ").split()
        t.append(float(a[0]))
        u.append([float(x) for x in a[1:4]])
    return np.array(t), np.array(u)


def read_xy(path: Path) -> np.ndarray:
    return np.array([[float(x) for x in l.split()] for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")])


def read_field_minmax(path: Path) -> dict[str, np.ndarray]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    head = [l for l in lines if l.startswith("# Time")][-1].lstrip("#").split()
    rows = np.array([[float(x) for x in l.split()] for l in lines if l.strip() and not l.startswith("#")])
    return {h: rows[:, i] for i, h in enumerate(head)}


def read_watersking_dat(path: Path) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([[float(x) for x in l.split()] for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()])
    return a[:, 0], a[:, 1]


def read_watersking_log(path: Path) -> dict[str, float]:
    s = Path(path).read_text(encoding="utf-8")
    return {k: float(re.search(rf"^{k}\s*=\s*(\S+)", s, re.M).group(1)) for k in ("E", "beta", "K", "UInf")}


# ---------------------------------------------------------------- CalculiX

def read_frd(path: Path) -> dict:
    """Węzły (2C) i bloki wyników (100C + -4 NAZWA ... -3), pogrupowane w klatki wg czasu."""
    nodes, frames = {}, []
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    i, n = 0, len(lines)
    t = None
    while i < n:
        l = lines[i]
        if l.startswith("    2C"):
            i += 1
            while not lines[i].startswith(" -3"):
                nodes[int(lines[i][3:13])] = tuple(float(lines[i][13 + 12 * k:25 + 12 * k]) for k in range(3))
                i += 1
        elif re.match(r"^\s+100C", l):
            t = float(re.match(r"^\s+100C\S*\s+\d+\s+(\S+)", l).group(1))
        elif l.startswith(" -4"):
            name = l.split()[1]
            i += 1
            vals = {}
            while not lines[i].startswith(" -3"):
                r = lines[i]
                if r.startswith(" -1"):
                    m = (len(r.rstrip()) - 13) // 12
                    vals[int(r[3:13])] = [float(r[13 + 12 * k:25 + 12 * k]) for k in range(m)]
                i += 1
            if not frames or frames[-1]["czas"] != t:
                frames.append({"czas": t, "pola": {}})
            frames[-1]["pola"][name] = vals
        i += 1
    return {"wezly": nodes, "klatki": frames}


def read_dat_stresses(path: Path) -> list[tuple[float, np.ndarray]]:
    """Bloki 'stresses (...) and time T' z pliku .dat: [(T, tablica [elem, ip, sxx, syy, szz, sxy, sxz, syz])]."""
    out, cur = [], None
    for l in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.search(r"stresses .* time\s+(\S+)", l)
        if m:
            cur = []
            out.append((float(m.group(1)), cur))
            continue
        a = l.split()
        if cur is not None and len(a) == 8:
            try:
                cur.append([float(x) for x in a])
            except ValueError:
                cur = None
        elif cur is not None and a and len(a) != 8:
            cur = None
    return [(t, np.array(r)) for t, r in out]


# ---------------------------------------------------------------- VTU / PVD

_DT = {"Float32": "<f4", "Float64": "<f8", "Int8": "i1", "UInt8": "u1", "Int16": "<i2", "UInt16": "<u2",
       "Int32": "<i4", "UInt32": "<u4", "Int64": "<i8", "UInt64": "<u8"}


def _b64(s: str) -> bytes:
    return base64.b64decode(s + "=" * (-len(s) % 4))


def _decode_array(da: ET.Element, compressed: bool, header_type: str) -> np.ndarray:
    dtype = np.dtype(_DT[da.get("type")])
    fmt = da.get("format", "ascii")
    text = (da.text or "").strip()
    if fmt == "ascii":
        return np.array(text.split(), dtype=dtype) if text else np.array([], dtype=dtype)
    if fmt != "binary":
        raise ValueError(f"format {fmt} nieobsługiwany")
    if not text:
        return np.array([], dtype=dtype)
    hs = 8 if header_type == "UInt64" else 4
    ht = "<u8" if hs == 8 else "<u4"
    if not compressed:
        raw = _b64(text)
        nbytes = int(np.frombuffer(raw[:hs], ht)[0])
        return np.frombuffer(raw[hs:hs + nbytes], dtype)
    nb = int(np.frombuffer(_b64(text[:8 if hs == 4 else 12])[:hs], ht)[0])  # pierwsze słowo nagłówka = liczba bloków
    hlen = (3 + nb) * hs
    henc = 4 * math.ceil(hlen / 3)
    head = np.frombuffer(_b64(text[:henc])[:hlen], ht)
    sizes = head[3:3 + nb]
    data = _b64(text[henc:])
    out, pos = [], 0
    for cs in sizes:
        out.append(zlib.decompress(data[pos:pos + int(cs)]))
        pos += int(cs)
    return np.frombuffer(b"".join(out), dtype)


def read_vtu(path: Path) -> dict:
    root = ET.parse(path).getroot()
    if root.get("byte_order", "LittleEndian") != "LittleEndian":
        raise ValueError("obsługiwany tylko LittleEndian")
    comp = root.get("compressor") is not None
    if comp and "ZLib" not in root.get("compressor"):
        raise ValueError(f"kompresja {root.get('compressor')} nieobsługiwana")
    ht = root.get("header_type", "UInt32")
    piece = root.find("UnstructuredGrid/Piece")
    npts, ncell = int(piece.get("NumberOfPoints")), int(piece.get("NumberOfCells"))
    res = {"n_punktow": npts, "n_komorek": ncell, "punkty": None, "PointData": {}, "CellData": {}, "puste": []}
    pts = piece.find("Points/DataArray")
    res["punkty"] = _decode_array(pts, comp, ht).reshape(-1, 3)
    cel = piece.find("Cells")
    if cel is not None:   # K06.4 (M14): połączenia komórek do lokalizacji punktu
        res["komorki"] = {da.get("Name"): _decode_array(da, comp, ht) for da in cel.findall("DataArray")}
    for sec, nexp in (("PointData", npts), ("CellData", ncell)):
        el = piece.find(sec)
        if el is None:
            continue
        for da in el.findall("DataArray"):
            name = da.get("Name")
            nc = int(da.get("NumberOfComponents", "1"))
            try:
                v = _decode_array(da, comp, ht)
            except Exception as ex:  # nieczytelne = puste
                res["puste"].append({"sekcja": sec, "pole": name, "powod": f"błąd dekodowania: {ex}"})
                continue
            why = None
            if v.size == 0:
                why = "0 elementów"
            elif v.size != nexp * nc:
                why = f"{v.size} elementów zamiast {nexp}×{nc}"
            elif not np.all(np.isfinite(v)):
                why = "wartości nieskończone/NaN"
            if why:
                res["puste"].append({"sekcja": sec, "pole": name, "powod": why})
            else:
                res[sec][name] = v.reshape(nexp, nc) if nc > 1 else v
    return res


def read_pvd(path: Path) -> list[tuple[str, float]]:
    root = ET.parse(path).getroot()
    return [(d.get("file"), float(d.get("timestep"))) for d in root.iter("DataSet")]
