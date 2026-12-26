"""K13.3 — adapter konstrukcji M13 (TECH V3, T46): pręt z pełnym cyklem T15 w dwóch fazach CCX z restartem, eksport FRD → VTU/PVD
z indeksem czasu, pól, jednostek i stanu obciążenia; konwersja u ≤0,1% skali, wartość trwała ≤2% skali T15; X3a–X8.
Kryteria: raporty/K13_3_specyfikacja.md (z uzupełnieniem 1). Wzorce czytane wyłącznie tutaj: tests/fixtures/K13_3_wzorzec.json
(tools/wzorce_K13_3.py, bez importu arcflash). Odczyt niezależny: własne parsery INP, decku, .dat, .sta, .log, .frd (z 1PSTEP), VTU
(XML + base64 + zlib) i PVD w tym pliku (bez arcflash). Testy X_kod, R, U wołają kod (arcflash.k13_3, karty_ccx, eksport_frd)."""
import base64
import csv
import hashlib
import json
import math
import shutil
import struct
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K13_3_wzorzec.json").read_text(encoding="utf-8"))
PR = WZ["progi"]
L, S_EPS, S_U, F_SK = WZ["L_m"], WZ["skala_eps"], WZ["skala_u_m"], WZ["F_skala_N"]
P_XYZ = np.array([0.2, 0.0, 0.0])
KAT = {"P": "P", **{x: f"bledne/{x}" for x in ("X3a", "X3b", "X4", "X5", "X6", "X7", "X8")}}
Z_CCX = ("P", "X3a", "X3b", "X4")
JEDN_POL = {"U": ("m", 3), "VELO": ("m/s", 3), "S": ("Pa", 6), "S_Mises": ("Pa", 1), "S_Principal": ("Pa", 4), "PEEQ": ("-", 1), "ERROR": ("%", 1)}


def shaf(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def J(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def wynik(r: dict, c: str) -> dict:
    return r["P"] if c == "P" else r["bledne"][c]


# ---------- parsery niezależne ----------
def inp(path: Path) -> dict:
    """INP: nagłówek mesh_id i skrót treści, węzły, NSET-y."""
    raw = Path(path).read_bytes()
    nl = raw.find(b"\n")
    nag = raw[:nl].decode("utf-8")[len("** mesh_id = "):].strip()
    W, NS, blok, cel = {}, {}, None, None
    for ln in raw.decode("utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("**"):
            continue
        if s.startswith("*"):
            u = s.upper().replace(" ", "")
            blok = "N" if u == "*NODE" else "S" if u.startswith("*NSET,NSET=") else None
            if blok == "S":
                cel = u.split("NSET=")[1].split(",")[0]
                NS.setdefault(cel, [])
            continue
        c = [x.strip() for x in s.split(",") if x.strip()]
        if blok == "N":
            W[int(c[0])] = np.array([float(v) for v in c[1:4]])
        elif blok == "S":
            NS[cel] += [int(v) for v in c]
    return {"naglowek": nag, "mesh_id_tresci": f"{nag.rsplit(':', 1)[0]}:{hashlib.sha256(raw[nl + 1:]).hexdigest()[:16]}", "W": W, "NS": NS}


def wezel_P(D: Path) -> int:
    d = inp(D / "siatka.inp")
    k = [n for n, x in d["W"].items() if np.max(np.abs(x - P_XYZ)) <= 1e-12]
    assert len(k) == 1 and d["NS"]["PUNKT"] == k, k
    return k[0]


def slowa_kluczowe(path: Path) -> list:
    """[(słowo, {opcje z '='}, {flagi}, [wiersze danych jako teksty pól])] pliku CCX."""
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
            out[-1][3].append([x.strip() for x in s.split(",")])
    return out


def kroki_decku(path: Path) -> list:
    kroki = [(set(), {}, [])]
    for s, o, f, w in slowa_kluczowe(path):
        if s == "*STEP":
            kroki.append((f, o, []))
            continue
        kroki[-1][2].append((s, o, f, w))
    return kroki


def amplitudy(path: Path) -> dict:
    out = {}
    for s, o, f, w in slowa_kluczowe(path):
        if s == "*AMPLITUDE":
            v = [float(x) for r in w for x in r]
            out[o["NAME"]] = (v[0::2], v[1::2])
    return out


def dat_bloki(path: Path) -> dict:
    """{('U'|'RF'|'RFT', zbiór): [(czas, {węzeł|'suma': [..]})]}."""
    out, akt = {}, None
    for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        for pref, rodz in (("displacements", "U"), ("forces", "RF"), ("total force", "RFT"), ("stresses", "S"), ("equivalent plastic", "PE")):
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
            elif rodz in ("S", "PE"):
                continue
            else:
                akt = None
    return out


def dat_tekst_RF(path: Path, nset: str) -> list:
    """Ostatni blok 'forces … for set NSET' jako teksty pól (bez konwersji)."""
    bl, akt = [], None
    for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if s.startswith("forces") and f"for set {nset}" in s:
            bl.append([])
            akt = bl[-1]
            continue
        c = s.split()
        if akt is not None and len(c) == 4 and c[0].isdigit():
            akt.append(c)
        elif akt is not None and c:
            akt = None
    return bl[-1]


def sta(path: Path) -> list:
    """Przyrosty przyjęte z .sta: [(krok, przyrost, czas całkowity)]."""
    out = []
    for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        c = ln.split()
        if len(c) == 7 and all(x.isdigit() for x in c[:3]):
            out.append((int(c[0]), int(c[1]), float(c[4])))
    return out


def frd(path: Path) -> list:
    """Klatki .frd: [{t, krok, przyrost, bloki {nazwa: składowe}, DISP {węzeł: [3]}}] — klatka = bloki o tym samym czasie 100CL."""
    out, ps, blk, n = [], None, None, None
    for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("    1PSTEP"):
            c = ln.split()
            ps = (int(c[3]), int(c[2]))                       # (krok, przyrost)
        elif ln.startswith("  100CL"):
            t = float(ln.split()[2])
            if not out or out[-1]["t"] != t:
                out.append({"t": t, "krok": ps[0], "przyrost": ps[1], "bloki": {}, "DISP": {}})
        elif ln.startswith(" -4"):
            blk = ln.split()[1]
            out[-1]["bloki"][blk] = 0
        elif ln.startswith(" -5") and blk:
            if ln.split()[1] != "ALL":
                out[-1]["bloki"][blk] += 1
        elif ln.startswith(" -1") and blk == "DISP":
            out[-1]["DISP"][int(ln[3:13])] = [float(ln[13 + 12 * i:25 + 12 * i]) for i in range(3)]
        elif ln.startswith(" -3"):
            blk = None
    return out


def frd_wg_czasu(D: Path) -> dict:
    """{t: (faza, nr klatki w pliku fazy, klatka)} z faza1.frd i faza2.frd przypadku."""
    out = {}
    for f in (1, 2):
        p = D / f"faza{f}.frd"
        if p.exists():
            for i, k in enumerate(frd(p), 1):
                assert k["t"] not in out, ("czas FRD powtórzony między fazami", k["t"])
                out[k["t"]] = (f, i, k)
    return out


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
    """VTU (ccx2paraview: binary, zlib, nagłówek UInt32): punkty, PointData {nazwa: tablica (n, składowe)}."""
    root = ET.parse(path).getroot()
    assert root.get("header_type") == "UInt32" and root.get("compressor") == "vtkZLibDataCompressor", root.attrib
    pc = root.find("UnstructuredGrid/Piece")
    n = int(pc.get("NumberOfPoints"))
    pts = _tablica(pc.find("Points/DataArray")).astype(float).reshape(n, 3)
    pd = {da.get("Name"): _tablica(da).reshape(n, int(da.get("NumberOfComponents", "1"))) for da in pc.findall("PointData/DataArray")}
    return {"n": n, "n_kom": int(pc.get("NumberOfCells")), "punkty": pts, "PD": pd}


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
                    "klatka": int(w["klatka_frd"]), "plik": w["plik_vtu"], "stan": w["stan_obciazenia"],
                    "u_zad": float(w["u_zadane_m"]) if w["u_zadane_m"] else None, "F_zad": float(w["F_zadana_N"]) if w["F_zadana_N"] else None})
    return out


def u_vtu(D: Path, ix: list) -> tuple[np.ndarray, float]:
    """U w punkcie VTU najbliższym P (każda klatka indeksu); zwraca (U [n, 3], odległość)."""
    U, k, odl = [], None, None
    for w in ix:
        v = vtu(D / w["plik"])
        if k is None:
            d = np.linalg.norm(v["punkty"] - P_XYZ, axis=1)
            o = np.argsort(d)
            k, odl = int(o[0]), float(d[o[0]])
            assert d[o[1]] > 1e-3, "punkt P niejednoznaczny"
        U.append(v["PD"]["U"][k])
    return np.array(U), odl


def okno(ix: list) -> np.ndarray:
    t = np.array([w["t"] for w in ix])
    return t >= t[-1] - WZ["okno"]["t_do_s"] + WZ["okno"]["t_od_s"] - 1e-12


def kody(r: dict, c: str) -> list:
    return wynik(r, c).get("T46", {}).get("mechanika", {}).get("kody", [])


# ---------- W ----------
def test_W0_wzorce_rachunek_reczny():
    assert WZ["E_Pa"] == 2e11 and WZ["sigma_y_Pa"] == 2.5e8 and L == 0.2 and WZ["A0_m2"] == pytest.approx(1.2e-4, rel=1e-12)
    assert WZ["eps_y"] == pytest.approx(1.25e-3, rel=1e-12) and WZ["eps_max"] == pytest.approx(4.6e-3, rel=1e-12)
    assert WZ["eps_res"] == pytest.approx(3.35e-3, rel=1e-12) and WZ["d_eps_el"] == pytest.approx(1.25e-3, rel=1e-12)
    assert S_EPS == pytest.approx(4.6e-3, rel=1e-12) and S_U == 9.2e-4 and F_SK == pytest.approx(30000.0, rel=1e-12)
    assert WZ["cofniecie_m"] == pytest.approx(2.5e-5, rel=1e-12) and WZ["cofn_koniec_amp"] == pytest.approx(8.95e-4 / 9.2e-4, rel=1e-14)
    assert WZ["n_klatek"] == {"P": 170, "X3a": 50, "X3b": 80, "faza1": 50} and WZ["okno"]["n_klatek"] == 21
    assert WZ["t_konca_fazy_s"] == {"1": pytest.approx(2.5e-3, abs=1e-15), "2": pytest.approx(8.5e-3, abs=1e-15)}
    assert WZ["X3b_t_konca_fazy2_s"] == pytest.approx(4.0e-3, abs=1e-15) and WZ["t_konca_rampy_s"] == pytest.approx(4.5e-3, abs=1e-15)
    ch = WZ["chwile"]["P"]
    assert ch[0] == {"t_s": pytest.approx(5e-5, abs=1e-18), "faza": 1, "krok": 1, "przyrost": 5}
    assert ch[50] == {"t_s": pytest.approx(2.55e-3, abs=1e-15), "faza": 2, "krok": 3, "przyrost": 5}
    assert ch[-1]["t_s"] == pytest.approx(8.5e-3, abs=1e-15) and ch[-1]["przyrost"] == 600


def test_W1_wejscia_specyfikacja_wersje(k133_run):
    out, r = k133_run
    assert r["rodzaj"] == "TECH" and r["stage"] == "K13" and r["wariant"] == "V3"
    assert r["spec"]["file"] == "raporty/K13_3_specyfikacja.md" and r["spec"]["sha256"] == shaf(ROOT / r["spec"]["file"])
    for rel, s in r["wejscia_sha256"].items():
        assert shaf(ROOT / rel) == s, rel
    assert {"inputs/fixture_TECH/K13_3/karta_K13_3.json", "inputs/fixture_TECH/K13_2/stal_idealna.json", "tools/wsl/k12_2_ccx.sh",
            "tools/wsl/k13_3_vtu.sh", "tools/wsl/k13_3_vtk.py"} <= set(r["wejscia_sha256"])
    assert len(r["env"]["ccx"]) == 1 and "Version 2.22" in r["env"]["ccx"][0] and r["env"]["numpy"]
    assert len(r["env"]["ccx2paraview"]) == 1 and "ccx2paraview==3.2.0" in r["env"]["ccx2paraview"][0] and "vtk==9.7.2" in r["env"]["ccx2paraview"][0]
    assert r["env"]["vtk_odczyt"] == "9.7.2"
    assert (out / "K13_3_przebieg.png").stat().st_size > 20000


# ---------- B: kompletność biegów (z logu i .sta, nie z kodu wyjścia) ----------
def test_B_kompletnosc_P(k133_run):
    out, r = k133_run
    D = out / "P"
    for f in (1, 2):
        log = (D / f"faza{f}.log").read_text(encoding="utf-8", errors="replace")
        assert "*ERROR" not in log and "Version 2.22" in log
        assert sta(D / f"faza{f}.sta")[-1][2] == pytest.approx(WZ["t_konca_fazy_s"][str(f)], abs=PR["B_t_s"])
    assert [k["kompletny"] for k in r["P"]["kompletnosc"]] == [True, True]


# ---------- H: przekazanie stanu i restart ----------
def test_H_przekazanie_stanu(k133_run):
    out, r = k133_run
    D = out / "P"
    lin = [ln.strip() for ln in (D / "faza2.inp").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lin[0].upper().replace(" ", "") == "*RESTART,READ"
    kr = kroki_decku(D / "faza2.inp")
    assert len(kr) == 2
    sl = {s: (o, w) for s, o, f, w in kr[1][2]}
    rf = dat_tekst_RF(D / "faza1.dat", "KONIEC")
    oczek = {(int(c[0]), k + 1): float(c[k + 1]) for c in rf for k in range(3)}
    cl = {(int(w[0]), int(w[1])): float(w[2]) for w in sl["*CLOAD"][1]}
    assert sl["*CLOAD"][0] == {"AMPLITUDE": "ZWOLN"} and set(cl) == set(oczek) and len(cl) == 12
    for k, v in oczek.items():
        assert cl[k] == pytest.approx(v, rel=PR["H_wzgl"], abs=1e-300), k
    bo = [(o, w) for s, o, f, w in kr[1][2] if s == "*BOUNDARY"]
    assert len(bo) == 1 and bo[0][0] == {"OP": "NEW"} and all(w[0].upper() != "KONIEC" for w in bo[0][1])
    assert shaf(D / "faza2.rin") == shaf(D / "faza1.rout")
    assert r["P"]["przekazanie"]["F0_x_suma_N"] == pytest.approx(sum(v for (n, k), v in oczek.items() if k == 1), rel=1e-12)


# ---------- I: decki ----------
def test_I_decki(k133_run):
    out, r = k133_run
    D = out / "P"
    for f in (1, 2):
        for s, o, fl, w in slowa_kluczowe(D / f"faza{f}.inp"):
            for row in w:
                assert all(len(x) <= PR["pole_znakow"] for x in row), (f, s, row)
    kr1, kr2 = kroki_decku(D / "faza1.inp"), kroki_decku(D / "faza2.inp")
    kroki = kr1[1:] + kr2[1:]
    assert len(kroki) == 3
    for (fl, o, sl), T in zip(kroki, WZ["czasy_krokow_s"]):
        assert "NLGEOM" in fl
        dyn = [(oo, ff, w) for s, oo, ff, w in sl if s == "*DYNAMIC"]
        assert len(dyn) == 1 and "DIRECT" in dyn[0][1]
        assert float(dyn[0][2][0][0]) == WZ["dt_s"] and float(dyn[0][2][0][1]) == pytest.approx(T, rel=1e-12)
    assert [s for s, o, f, w in kroki[1][2]].count("*RESTART") == 1 and [s for s, o, f, w in kroki[0][2]].count("*RESTART") == 0
    A = amplitudy(D / "faza1.inp")
    for nazwa, a0, a1, T in (("NARAST", 0.0, 1.0, WZ["czasy_krokow_s"][0]), ("COFN", 1.0, WZ["cofn_koniec_amp"], WZ["czasy_krokow_s"][1]),
                             ("ZWOLN", 1.0, 0.0, WZ["czas_rampy_s"])):
        t, a = A[nazwa]
        assert len(t) >= 41 and t[0] == 0.0
        for i in range(41):
            assert t[i] == pytest.approx(T * i / 40, abs=PR["I_amp"] * T)
            assert a[i] == pytest.approx(a0 + (a1 - a0) * (1 - math.cos(math.pi * i / 40)) / 2, abs=PR["I_amp"])
    assert A["ZWOLN"][0][-1] >= WZ["czasy_krokow_s"][2] and A["ZWOLN"][1][-1] == 0.0
    mat = [(s, w) for s, o, f, w in slowa_kluczowe(D / "material.inp")]
    assert [w for s, w in mat if s == "*PLASTIC"] == [[["250000000.0", "0.0"]]]
    assert [w for s, w in mat if s == "*ELASTIC"] == [[["200000000000.0", "0.3"]]]
    st = {s: (o, w) for s, o, f, w in kroki[0][2]}
    assert st["*BOUNDARY"][0] == {"AMPLITUDE": "NARAST"} and float(st["*BOUNDARY"][1][0][3]) == WZ["u_max_m"]


# ---------- C: indeks czasu, restart numeracji, PVD ----------
@pytest.mark.parametrize("c", ["P", "X3a", "X3b"])
def test_C1_indeks_czasu(k133_run, c):
    out, r = k133_run
    D = out / KAT[c]
    ix = indeks(D)
    t = np.array([w["t"] for w in ix])
    assert np.all(np.diff(t) > PR["C_dt_min_s"]) and len(set(t.tolist())) == len(t)
    F = frd_wg_czasu(D)
    assert len(ix) == len(F) == WZ["n_klatek"][c]
    pary = [(w["faza"], w["klatka"]) for w in ix]
    assert len(set(pary)) == len(pary)
    for w in ix:
        tf = min(F, key=lambda x: abs(x - w["t"]))
        assert abs(tf - w["t"]) <= PR["C_t_frd_s"] and F[tf][:2] == (w["faza"], w["klatka"]), (w, F[tf][:2])
    for w, z in zip(ix, WZ["chwile"][c]):
        assert abs(w["t"] - z["t_s"]) <= PR["C_siatka_s"] and (w["faza"], w["krok"], w["przyrost"]) == (z["faza"], z["krok"], z["przyrost"]), (w, z)
    assert [w["lp"] for w in ix] == list(range(1, len(ix) + 1))


@pytest.mark.parametrize("c", ["P", "X3b"])
def test_C2_restart_numeracji(k133_run, c):
    out, r = k133_run
    D = out / KAT[c]
    ix = indeks(D)
    F = frd_wg_czasu(D)
    S = {f: sta(D / f"faza{f}.sta") for f in (1, 2)}
    for w in ix:
        k = F[min(F, key=lambda x: abs(x - w["t"]))][2]
        assert (w["krok"], w["przyrost"]) == (k["krok"], k["przyrost"]), w
        s = [x for x in S[w["faza"]] if abs(x[2] - w["t"]) <= 1e-12]
        assert len(s) == 1 and (s[0][0], s[0][1]) == (w["krok"], w["przyrost"]), (w, s)
    f2 = [w for w in ix if w["faza"] == 2]
    p2 = WZ["pierwsza_klatka_fazy2"]
    assert (f2[0]["krok"], f2[0]["przyrost"], f2[0]["klatka"]) == (p2["krok"], p2["przyrost"], p2["klatka_frd"])
    f1 = [w for w in ix if w["faza"] == 1]
    assert f1[0]["klatka"] == 1 and f1[0]["przyrost"] == 5               # obie fazy numerowane od początku: chwila ≠ numer


@pytest.mark.parametrize("c", ["P", "X3a", "X3b", "X4"])
def test_C3_pvd(k133_run, c):
    out, r = k133_run
    D = out / KAT[c]
    ix = indeks(D)
    pv = pvd(D / "przebieg.pvd")
    assert len(pv) == len(ix)
    for (f, t), w in zip(pv, ix):
        assert f == w["plik"] and abs(t - w["t"]) <= PR["C_t_frd_s"] and (D / f).is_file()
        assert ":" not in f and not f.startswith("/") and ".." not in f


# ---------- U: konwersja u FRD ↔ VTU ↔ VTK ----------
@pytest.mark.parametrize("c", Z_CCX)
def test_U1_konwersja_frd_vtu(k133_run, c):
    out, r = k133_run
    D = out / KAT[c]
    ix = indeks(D)
    U, odl = u_vtu(D, ix)
    assert odl <= PR["U_punkt_m"]
    n = wezel_P(D)
    F = frd_wg_czasu(D)
    e = max(float(np.max(np.abs(U[i] - np.array(F[min(F, key=lambda x: abs(x - w["t"]))][2]["DISP"][n])))) for i, w in enumerate(ix)) / S_U
    assert e <= PR["U_konwersja"], e
    assert wynik(r, c)["T46"]["konwersja"]["e_max_skali_u"] == pytest.approx(e, abs=1e-12)


def test_U2_odczyt_vtk(k133_run):
    out, r = k133_run
    D = out / "P"
    ix = indeks(D)
    v = J(D / "vtk_odczyt.json")
    assert v["vtk"] == "9.7.2" and len(v["chwile"]) == len(ix)
    n = wezel_P(D)
    F = frd_wg_czasu(D)
    e = 0.0
    for ch, w in zip(v["chwile"], ix):
        assert ch["plik"] == w["plik"] and abs(float(ch["timestep"]) - w["t"]) <= PR["C_t_frd_s"]
        assert ch["n_punktow"] == 36 and ch["n_komorek"] == 8 and ch["odleglosc_m"] <= PR["U_punkt_m"]
        assert {k: ch["tablice"][k] for k in ch["tablice"]} == {k: s for k, (j, s) in JEDN_POL.items()}
        tf = min(F, key=lambda x: abs(x - float(ch["timestep"])))
        e = max(e, float(np.max(np.abs(np.array(ch["U"]) - np.array(F[tf][2]["DISP"][n])))) / S_U)
    assert e <= PR["U_konwersja"], e


def test_U3_dat_frd(k133_run):
    out, r = k133_run
    D = out / "P"
    n = wezel_P(D)
    F = frd_wg_czasu(D)
    ile = 0
    for f in (1, 2):
        for t, slot in dat_bloki(D / f"faza{f}.dat")[("U", "PUNKT")]:
            tf = min(F, key=lambda x: abs(x - t))
            assert abs(tf - t) <= 1e-12 and F[tf][0] == f
            assert abs(slot[n][0] - F[tf][2]["DISP"][n][0]) <= PR["U_dat"] * S_U, (t, slot[n][0], F[tf][2]["DISP"][n][0])
            ile += 1
    assert ile == WZ["n_klatek"]["P"]


# ---------- K, O, Z: wartość trwała po odciążeniu i uspokojeniu ----------
def _seria_P(out: Path):
    D = out / "P"
    ix = indeks(D)
    U, _ = u_vtu(D, ix)
    return D, ix, U[:, 0] / L, okno(ix)


def test_K1_wartosc_trwala(k133_run):
    out, r = k133_run
    D, ix, eps, W = _seria_P(out)
    assert int(W.sum()) == WZ["okno"]["n_klatek"]
    e_res = float(np.mean(eps[W]))
    e = abs(e_res - WZ["eps_res"]) / S_EPS
    assert e <= PR["K"], (e_res, e)
    m = r["P"]["T46"]["mechanika"]
    assert m["status"] == "OCENIONA" and m["kody"] == []
    assert m["wynik"]["eps_res"] == pytest.approx(e_res, rel=1e-12) and m["wynik"]["e_K1"] == pytest.approx((e_res - WZ["eps_res"]) / S_EPS, abs=1e-12)


def test_K2_powrot_sprezysty(k133_run):
    out, r = k133_run
    D, ix, eps, W = _seria_P(out)
    e_max = float(np.max(eps))
    assert e_max == pytest.approx(WZ["eps_max"], rel=1e-6)
    d_el = e_max - float(np.mean(eps[W]))
    assert abs(d_el - WZ["d_eps_el"]) / S_EPS <= PR["K"], d_el
    assert r["P"]["T46"]["mechanika"]["wynik"]["d_eps_el"] == pytest.approx(d_el, rel=1e-9)


def test_O_odciazenie_z_wynikow(k133_run):
    out, r = k133_run
    D, ix, eps, W = _seria_P(out)
    assert all(w["F_zad"] == 0.0 for w, m in zip(ix, W) if m)
    rf = {t: s["suma"][0] for t, s in dat_bloki(D / "faza2.dat")[("RFT", "PODSTAWA")]}
    sr = float(np.mean([rf[min(rf, key=lambda x: abs(x - w["t"]))] for w, m in zip(ix, W) if m]))
    assert abs(sr) <= PR["O_F"] * F_SK, sr
    assert r["P"]["stan_koncowy"]["RF_podstawy_srednia_N"] == pytest.approx(sr, rel=1e-9, abs=1e-9)


def test_Z_uspokojenie(k133_run):
    out, r = k133_run
    D, ix, eps, W = _seria_P(out)
    assert int(W.sum()) >= PR["Z_min_klatek"]
    rz = float(np.ptp(eps[W]))
    assert rz <= PR["Z_rozrzut"] * S_EPS, rz / S_EPS
    assert r["P"]["stan_koncowy"]["rozrzut_eps"] == pytest.approx(rz, rel=1e-9)


# ---------- J: indeks pól i jednostek ----------
@pytest.mark.parametrize("c", ["P", "X3a"])
def test_J_indeks_pol(k133_run, c):
    out, r = k133_run
    D = out / KAT[c]
    idx = J(D / "indeks.json")
    assert idx["jednostki"] == {"dlugosc": "m", "sila": "N", "naprezenie": "Pa", "czas": "s", "masa": "kg"}
    assert idx["czas"]["jednostka"] == "s" and idx["n_chwil"] == WZ["n_klatek"][c]
    ix = indeks(D)
    for w in [ix[0], ix[-1]]:
        v = vtu(D / w["plik"])
        assert set(v["PD"]) == set(idx["pola"]) == set(JEDN_POL)
        for nazwa, a in v["PD"].items():
            p = idx["pola"][nazwa]
            assert (p["jednostka"], p["skladowe"]) == JEDN_POL[nazwa] and a.shape[1] == p["skladowe"], nazwa
    assert "PEEQ" in idx["pola"]["PEEQ"]["rodzaj"] and "nie tensor" in idx["pola"]["PEEQ"]["rodzaj"]
    assert "ekstrapol" in idx["pola"]["S"]["miejsce"] and "ekstrapol" in idx["pola"]["PEEQ"]["miejsce"]
    assert all("synchroniczny" in k["zapis"] for k in idx["fazy"])
    assert idx["punkt_odczytu"]["node_id"] == wezel_P(D) and idx["punkt_odczytu"]["jednostka"] == "m"


# ---------- S: stan obciążenia klatek ----------
@pytest.mark.parametrize("c", ["P", "X3b", "X4"])
def test_S_stan_obciazenia(k133_run, c):
    out, r = k133_run
    D = out / KAT[c]
    ix = indeks(D)
    A = amplitudy(D / "faza1.inp")
    t_r = A["ZWOLN"][0][A["ZWOLN"][1].index(0.0)]
    if c == "P":
        assert t_r == pytest.approx(WZ["czas_rampy_s"], rel=1e-12)
    F0 = sum(float(w[2]) for s, o, f, ww in slowa_kluczowe(D / "faza2.inp") if s == "*CLOAD" for w in ww if w[1] == "1")
    T1, T2, _ = WZ["czasy_krokow_s"]
    for w in ix:
        if w["krok"] == 1:
            oc = ("obciążanie (u zadane)", WZ["u_max_m"] * np.interp(w["t"], *A["NARAST"]), None)
        elif w["krok"] == 2:
            oc = ("cofnięcie (u zadane)", WZ["u_max_m"] * np.interp(w["t"] - T1, *A["COFN"]), None)
        elif w["t"] - T1 - T2 < t_r - 1e-12:
            oc = ("zwolnienie (F zadana = a(t)·F0)", None, F0 * np.interp(w["t"] - T1 - T2, *A["ZWOLN"]))
        else:
            oc = ("bez obciążenia zewnętrznego (F zadana = 0)", None, 0.0)
        assert w["stan"] == oc[0], (w, oc)
        assert (w["u_zad"] is None) == (oc[1] is None) and (w["F_zad"] is None) == (oc[2] is None)
        if oc[1] is not None:
            assert abs(w["u_zad"] - oc[1]) <= PR["S_wzgl"] * S_U, w
        if oc[2] is not None:
            assert abs(w["F_zad"] - oc[2]) <= PR["S_wzgl"] * F_SK, w


# ---------- P: pik i rekord punktu ----------
@pytest.mark.parametrize("c", ["P", "X3a", "X3b"])
def test_P_pik_opis(k133_run, c):
    out, r = k133_run
    D = out / KAT[c]
    pk = wynik(r, c)["pik"]
    z = WZ["pik"]
    assert (pk["faza"], pk["krok"], pk["przyrost"]) == (z["faza"], z["krok"], z["przyrost"]) and pk["t_s"] == pytest.approx(z["t_s"], abs=1e-12)
    assert abs(pk["eps"] - z["eps"]) <= PR["P_eps"] * S_EPS and pk["stan_obciazenia"] == "obciążanie (u zadane)"
    ix = indeks(D)
    U, _ = u_vtu(D, ix)
    i = int(np.argmax(U[:, 0]))
    assert ix[i]["t"] == pytest.approx(pk["t_s"], abs=1e-12) and pk["wartosc_m"] == pytest.approx(float(U[i, 0]), rel=1e-12)
    d = inp(D / "siatka.inp")
    assert pk["node_id"] == wezel_P(D) and pk["xyz_m"] == [0.2, 0.0, 0.0] and (pk["skladowa"], pk["dof"], pk["jednostka"]) == ("u_x", 1, "m")
    assert pk["mesh_id"] == d["naglowek"] == d["mesh_id_tresci"]


# ---------- X: przypadki błędne ----------
def test_X3a_urwany_po_fazie1(k133_run):
    out, r = k133_run
    v, D = r["bledne"]["X3a"], out / KAT["X3a"]
    assert "E_NIEODCIAZONY" in kody(r, "X3a") and v["T46"]["mechanika"]["status"] == "BLOCKED" and "wynik" not in v["T46"]["mechanika"]
    assert not (D / "faza2.inp").exists() and len(indeks(D)) == WZ["n_klatek"]["X3a"]
    assert indeks(D)[-1]["stan"] == "cofnięcie (u zadane)" and v["koniec"]["stan_obciazenia"] == "cofnięcie (u zadane)"


def test_X3b_urwany_przez_solver(k133_run):
    out, r = k133_run
    v, D = r["bledne"]["X3b"], out / KAT["X3b"]
    assert "E_URWANY" in kody(r, "X3b") and v["T46"]["mechanika"]["status"] == "BLOCKED"
    assert "*ERROR" in (D / "faza2.log").read_text(encoding="utf-8", errors="replace")
    assert sta(D / "faza2.sta")[-1][2] == pytest.approx(WZ["X3b_t_konca_fazy2_s"], abs=1e-12)
    k2 = [k for k in v["kompletnosc"] if k["job"] == "faza2"][0]
    assert k2["kompletny"] is False and k2["kod"] == "E_URWANY"
    assert len(indeks(D)) == WZ["n_klatek"]["X3b"] and indeks(D)[-1]["stan"].startswith("zwolnienie")


def test_X4_zwolnienie_skokowe_nieuspokojone(k133_run):
    out, r = k133_run
    v, D = r["bledne"]["X4"], out / KAT["X4"]
    ix = indeks(D)
    U, _ = u_vtu(D, ix)
    rz = float(np.ptp(U[okno(ix), 0] / L))
    assert rz > PR["Z_rozrzut"] * S_EPS, rz / S_EPS
    assert "E_NIEUSPOKOJONY" in kody(r, "X4") and v["T46"]["mechanika"]["status"] == "BLOCKED" and "wynik" not in v["T46"]["mechanika"]


@pytest.mark.parametrize("c,kod", [("X5", "E_CZAS"), ("X6", "E_CZAS"), ("X7", "E_POLE"), ("X8", "E_JEDNOSTKA")])
def test_X_odmowa(k133_run, c, kod):
    out, r = k133_run
    v, D = r["bledne"][c], out / KAT[c]
    assert v["status"] == "ODMOWA" and v["kody"] == [kod]
    assert not (D / "przebieg.pvd").exists() and not (D / "indeks_czasu.csv").exists() and not (D / "indeks.json").exists()
    if c == "X7":
        assert "PE" in v["bledy"][0]["opis"]
    if c == "X8":
        assert not (D / "faza1.inp").exists()


@pytest.mark.parametrize("c,kod", [("X5", "E_CZAS"), ("X6", "E_CZAS"), ("X7", "E_POLE"), ("X8", "E_JEDNOSTKA")])
def test_X_kod_ponownie(k133_run, c, kod, tmp_path):
    """Kod wołany ponownie na zapisanych wywołaniach (bez CCX): ten sam kod odmowy, PVD i indeks nie powstają."""
    from arcflash import k13_3
    out, r = k133_run
    wyw = J(out / KAT[c] / "wywolanie.json")
    kop = tmp_path / "przebieg"
    for p in ("P/faza1.frd", "P/faza2.frd"):
        (kop / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out / p, kop / p)
    if wyw["karta"].startswith("<przebieg>/"):
        (kop / wyw["karta"][len("<przebieg>/"):]).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out / wyw["karta"][len("<przebieg>/"):], kop / wyw["karta"][len("<przebieg>/"):])
    w = k13_3.wywolaj({**wyw, "ccx": False}, kop)
    assert w["status"] == "ODMOWA" and w["kody"] == [kod]
    D = kop / wyw["katalog"][len("<przebieg>/"):]
    assert not (D / "przebieg.pvd").exists() and not (D / "indeks_czasu.csv").exists()


# ---------- Q, R: raport kodu i odtwarzalność ----------
def test_Q_raport_kodu(k133_run):
    out, r = k133_run
    a = r["P"]["analityka"]
    for k in ("eps_res", "d_eps_el", "skala_eps", "skala_u_m", "F_skala_N", "eps_max", "eps_y"):
        assert a[k] == pytest.approx(WZ[k], rel=PR["Q"]), k
    assert r["P"]["cofniecie_m"] == pytest.approx(WZ["cofniecie_m"], rel=PR["Q"])


def test_R_odtworzenie_deckow(k133_run, tmp_path):
    from arcflash import k13_3, karty_ccx as M13
    out, r = k133_run
    D = out / "P"
    wyw = J(D / "wywolanie.json")
    kop = tmp_path / "przebieg"
    res = k13_3.wywolaj({**wyw, "ccx": False}, kop)
    D2 = kop / "P"
    for f in ("siatka.inp", "material.inp", "faza1.inp"):
        assert (D2 / f).read_bytes() == (D / f).read_bytes(), f
    karta = J(ROOT / "inputs/fixture_TECH/K13_3/karta_K13_3.json")
    przyj = M13.przyjmij_fazy(D / "siatka.inp", karta)
    t, rf = M13.reakcje_konca(D / "faza1.dat")
    assert M13.deck_fazy2(przyj, rf, t, karta["pola"]) == (D / "faza2.inp").read_text(encoding="utf-8")
    assert res["status"] == "PRZYJETY"


# ---------- U: logika stanu końcowego i serii na danych syntetycznych (kod) ----------
def _wiersze(t, F):
    return [{"t_s": float(a), "F_zadana_N": f} for a, f in zip(t, F)]


def test_U_stan_koncowy_syntetyczny():
    from arcflash import eksport_frd as EKS
    ks = {"okno_s": 1e-3, "min_klatek": 10, "tol_rozrzut_skali_eps": 5e-3, "tol_F_skali": 1e-2}
    t = np.arange(1, 171) * 5e-5
    ok = [{"job": "faza1", "kompletny": True}, {"job": "faza2", "kompletny": True}]
    rf0 = {float(a): 0.0 for a in t}
    s = EKS.stan_koncowy(_wiersze(t, [0.0] * 170), [3.35e-3] * 170, rf0, ok, True, ks, 4.6e-3, 3e4)
    assert s["ocenialny"] and s["kody"] == [] and s["okno"]["n_klatek"] == 21
    eps = [3.35e-3 + (1e-5 if i % 2 else -1e-5) for i in range(170)]          # rozrzut 2e-5 = 0,43% s_ε: jeszcze uspokojony
    assert EKS.stan_koncowy(_wiersze(t, [0.0] * 170), eps, rf0, ok, True, ks, 4.6e-3, 3e4)["kody"] == []
    eps = [3.35e-3 + (1.2e-5 if i % 2 else -1.2e-5) for i in range(170)]      # 2,4e-5 = 0,52% s_ε
    assert EKS.stan_koncowy(_wiersze(t, [0.0] * 170), eps, rf0, ok, True, ks, 4.6e-3, 3e4)["kody"] == ["E_NIEUSPOKOJONY"]
    F = [0.0] * 169 + [1.0]
    assert EKS.stan_koncowy(_wiersze(t, F), [3.35e-3] * 170, rf0, ok, True, ks, 4.6e-3, 3e4)["kody"] == ["E_NIEODCIAZONY"]
    rf = {float(a): 301.0 for a in t}
    assert EKS.stan_koncowy(_wiersze(t, [0.0] * 170), [3.35e-3] * 170, rf, ok, True, ks, 4.6e-3, 3e4)["kody"] == ["E_NIEODCIAZONY"]
    zle = [{"job": "faza1", "kompletny": True}, {"job": "faza2", "kompletny": False, "przyczyny": ["x"]}]
    assert EKS.stan_koncowy(_wiersze(t, [0.0] * 170), [3.35e-3] * 170, rf0, zle, True, ks, 4.6e-3, 3e4)["kody"] == ["E_URWANY"]
    assert "E_NIEODCIAZONY" in EKS.stan_koncowy(_wiersze(t, [None] * 170), [3.35e-3] * 170, rf0, ok, False, ks, 4.6e-3, 3e4)["kody"]
    t9 = t[-9:]
    assert EKS.stan_koncowy(_wiersze(t9, [0.0] * 9), [3.35e-3] * 9, rf0, ok, True, ks, 4.6e-3, 3e4)["kody"] == ["E_NIEUSPOKOJONY"]


def test_U_kompletnosc_syntetyczna(tmp_path):
    """Kompletność z logu i .sta niezależnie od kodu wyjścia (druga warstwa kontroli; CCX 2.22 daje 201 przy błędzie decku i limicie)."""
    from arcflash import karty_ccx as M13
    wiersz = lambda i, t: f"     3   {i:8d}     1     2  {t:.6E}  {t - 2.5e-3:.6E}  0.100000E-04"
    sta_ok = ["SUMMARY OF JOB INFORMATION", "  STEP      INC     ATT  ITRS     TOT TIME     STEP TIME      INC TIME",
              wiersz(599, 8.49e-3), wiersz(600, 8.5e-3)]
    for nazwa, log, st, kod, ok in (("a", "koniec\n", sta_ok, 0, True),
                                    ("b", " *ERROR reading *AMPLITUDE\n", sta_ok, 0, False),
                                    ("c", "koniec\n", sta_ok[:-1], 0, False),
                                    ("d", "koniec\n", sta_ok, 201, False)):
        D = tmp_path / nazwa
        D.mkdir()
        (D / "j.log").write_text(log, encoding="utf-8")
        (D / "j.sta").write_text("\n".join(st) + "\n", encoding="utf-8")
        k = M13.kompletnosc(D, "j", 8.5e-3, kod)
        assert k["kompletny"] is ok and k["kod"] == (None if ok else "E_URWANY") and len(k["przyczyny"]) == (0 if ok else 1), (nazwa, k)


def test_U_seria_syntetyczna():
    from arcflash import eksport_frd as EKS
    pola = [{"frd": "DISP", "skladowe": 3}]
    kl = lambda ts: {"klatki": [{"klatka": i + 1, "t_s": x, "bloki": {"DISP": 3}} for i, x in enumerate(ts)]}
    assert EKS.sprawdz_serie([{"faza": 1, "frd": kl([1e-4, 2e-4])}, {"faza": 2, "frd": kl([3e-4])}], pola) == []
    assert [e["kod"] for e in EKS.sprawdz_serie([{"faza": 1, "frd": kl([1e-4, 2e-4])}, {"faza": 2, "frd": kl([2e-4 + 5e-10])}], pola)] == ["E_CZAS"]
    assert [e["kod"] for e in EKS.sprawdz_serie([{"faza": 1, "frd": kl([1e-4, 2e-4])}], [{"frd": "DISP", "skladowe": 6}])] == ["E_POLE"]
