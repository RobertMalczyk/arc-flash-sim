"""K13.4 — panel w CCX (TECH V3): płyta S4 panelu x_max pod obciążeniem T54 z pola ściennego K06.1 (łańcuch K12.3) na siatce
konstrukcyjnej FEA_S; T14 panel (ugięcie środka wobec Naviera ≤2%, f₁ wobec f₁₁ ≤3%), transfer T54 na FEA_S (≤1%), eksport T46 panel
(FRD ↔ VTU ≤0,1% skali), rekord punktu, składowej i czasu; X1–X3.
Kryteria: raporty/K13_4_specyfikacja.md (z uzupełnieniem 1). Wzorce czytane wyłącznie tutaj: tests/fixtures/K13_4_wzorzec.json
(tools/wzorce_K13_4.py, bez importu arcflash). Odczyt niezależny: własne parsery INP, decku, kart, .dat, .sta, .log, .frd, VTU, PVD,
indeksu, `surfaceFieldValue.dat` i `0/p` w tym pliku (bez arcflash). Testy X_kod i R wołają kod (arcflash.k13_4)."""
import base64
import csv
import hashlib
import json
import shutil
import struct
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K13_4_wzorzec.json").read_text(encoding="utf-8"))
PR = WZ["progi"]
W_Q, F11, H, A = WZ["w_na_q_m_Pa"], WZ["f11_Hz"], WZ["h_m"], WZ["A_m2"]
P_XYZ = np.array(WZ["punkt_m"], float)
G = np.array(WZ["siatka_s"], float)
CASE = ROOT / "inputs/fixture_TECH/K12_3/K06_1/cfd/case"
CALKA = CASE / "postProcessing/panel_calka/0/surfaceFieldValue.dat"
KARTA = json.loads((ROOT / "inputs/fixture_TECH/K13_4/karta_K13_4.json").read_text(encoding="utf-8"))
KAT = {"P": "P", "X1": "bledne/X1", "X2a": "bledne/X2a", "X2b": "bledne/X2b", "X3": "bledne/X3"}


def shaf(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def J(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def wynik(r: dict, c: str) -> dict:
    return r["P"] if c == "P" else r["bledne"][c]


# ---------- parsery niezależne ----------
def inp(path: Path) -> dict:
    """INP: nagłówek mesh_id i skrót treści, węzły, elementy (typ), NSET-y."""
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
            blok = "N" if u == "*NODE" else "E" if u.startswith("*ELEMENT") else "S" if u.startswith("*NSET,NSET=") else None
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
    """[(model), krok 1, …]: każdy element to lista słów kluczowych (słowo, opcje, flagi, dane)."""
    kroki = [[]]
    for k in slowa_kluczowe(path):
        if k[0] == "*STEP":
            kroki.append([])
            continue
        kroki[-1].append(k)
    return kroki


def nset_decku(path: Path, nazwa: str) -> list:
    return [int(v) for s, o, f, w in kroki_decku(path)[0] if s == "*NSET" and o.get("NSET", "").upper() == nazwa for r in w for v in r if v]


def karty(D: Path) -> dict:
    """{(węzeł, dof): (t[], F[])} z *AMPLITUDE i *CLOAD (wartość *CLOAD × amplituda)."""
    amp = {}
    for s, o, f, w in slowa_kluczowe(D / "obciazenie_amp.inp"):
        if s == "*AMPLITUDE":
            v = [float(x) for r in w for x in r]
            assert o["TIME"] == "TOTAL TIME"
            amp[o["NAME"]] = (np.array(v[0::2]), np.array(v[1::2]))
    out = {}
    for s, o, f, w in slowa_kluczowe(D / "obciazenie_cload.inp"):
        if s == "*CLOAD":
            for r in w:
                t, F = amp[o["AMPLITUDE"]]
                out[(int(r[0]), int(r[1]))] = (t, F * float(r[2]))
    return out


def suma_kart(K: dict, t: float, dof: int, wezly=None) -> float:
    return float(sum(np.interp(t, tt, F) for (n, k), (tt, F) in K.items() if k == dof and (wezly is None or n in wezly)))


def dat_bloki(path: Path) -> dict:
    """{('U'|'RF'|'RFT', zbiór): [(czas, {węzeł|'suma': [..]})]} (statyka)."""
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


def dat_f(path: Path) -> list:
    """Tabela EIGENVALUE OUTPUT: [(nr, wartość własna, rad/s, Hz)] i postacie U w PUNKT: {nr: [ux, uy, uz]}."""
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


def frd(path: Path) -> dict:
    """Węzły (2C) i klatki .frd: [{t, krok, przyrost, bloki {nazwa: składowe}, DISP {węzeł: [3]}}] (klatka = ten sam czas 100CL)."""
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
                K.append({"t": t, "krok": ps[0] if ps else None, "przyrost": ps[1] if ps else None, "bloki": {}, "DISP": {}})
        elif ln.startswith(" -4"):
            blk = ln.split()[1]
            K[-1]["bloki"][blk] = 0
        elif ln.startswith(" -5") and blk:
            if ln.split()[1] != "ALL":
                K[-1]["bloki"][blk] += 1
        elif ln.startswith(" -1") and blk == "DISP":
            K[-1]["DISP"][int(ln[3:13])] = [float(ln[13 + 12 * i:25 + 12 * i]) for i in range(3)]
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


def cfd() -> dict:
    """Niezależna całka CFD: F(t) = areaIntegrate(p) − p_druga·A (A z nagłówka), t = 0 z `0/p` (internalField uniform)."""
    t, I, A_h = [0.0], [], None
    for ln in CALKA.read_text(encoding="utf-8").splitlines():
        if ln.startswith("# Area"):
            A_h = float(ln.split(":")[1])
        elif ln.strip() and not ln.startswith("#"):
            c = ln.split()
            t.append(float(c[0]))
            I.append(float(c[1]))
    p0 = [float(ln.split()[2].rstrip(";")) for ln in (CASE / "0/p").read_text(encoding="utf-8").splitlines() if ln.startswith("internalField")][0]
    F = np.array([(p0 - WZ["p_druga_Pa"]) * A_h] + [v - WZ["p_druga_Pa"] * A_h for v in I])
    return {"t": np.array(t), "F": F, "A": A_h}


CFD = cfd()


def F_cfd(t: float) -> float:
    i = np.flatnonzero(np.abs(CFD["t"] - t) <= 1e-12)
    assert len(i) == 1, t
    return float(CFD["F"][i[0]])


def wezel_P(D: Path) -> int:
    d = inp(D / "fea.inp")
    k = [n for n, x in d["W"].items() if np.max(np.abs(x - P_XYZ)) <= PR["P_xyz_m"]]
    assert len(k) == 1 and nset_decku(D / "stat.inp", "PUNKT") == k, k
    return k[0]


def u_P(D: Path) -> list:
    """[(t, u [3])] węzła P ze stat.dat (bloki statyki w kolejności)."""
    n = wezel_P(D)
    return [(t, np.array(b[n])) for t, b in dat_bloki(D / "stat.dat")[("U", "PUNKT")]]


def bledy_K1(D: Path) -> tuple[float, float, float]:
    """(e_K1 w 0,1 s, max e_K1t po chwilach, s_u): wzorzec (w/q)·F_CFD(t)/A, zwrot +x (uzupełnienie 1)."""
    s_u = W_Q * F_cfd(G[-1]) / A
    hist = u_P(D)
    e_t = [(u[0] - W_Q * F_cfd(t) / A) / s_u for t, u in hist]
    return e_t[-1], max(abs(e) for e in e_t), s_u


def f1_e(D: Path) -> tuple[float, list]:
    tab, ks = dat_f(D / "freq.dat")
    u = ks[1]
    assert abs(u[0]) >= 10 * max(abs(u[1]), abs(u[2])), u
    return (tab[0][3] - F11) / F11, tab


# ---------- W ----------
def test_W0_wzorce_rachunek_reczny():
    rk = WZ["reczne"]
    assert WZ["E_Pa"] == 2e11 and WZ["nu"] == 0.3 and WZ["rho_kg_m3"] == 7850.0 and H == 0.003 and A == pytest.approx(0.2, rel=1e-12)
    assert WZ["a_m"] == 0.5 and WZ["b_m"] == 0.4 and list(P_XYZ) == [0.5, 0.25, 0.2] and WZ["normalna"] == [1, 0, 0]
    assert WZ["D_Nm"] == pytest.approx(rk["D_Nm"], rel=2e-6)
    assert WZ["w_na_q_pierwszy_wyraz_m_Pa"] == pytest.approx(rk["w_na_q_pierwszy_wyraz_m_Pa"], rel=2e-4)
    assert W_Q == pytest.approx(rk["w_na_q_m_Pa"], rel=2e-4) and F11 == pytest.approx(rk["f11_Hz"], rel=2e-5)
    assert WZ["p_druga_Pa"] == 100000.0 and len(G) == 21 and G[-1] == pytest.approx(0.1, abs=1e-15)
    assert WZ["n_wezlow_S"] == 1353 and WZ["n_elementow_S"] == 1280 and WZ["n_podpor_S"] == 144
    assert PR == {"K1": 0.02, "K1t": 0.02, "K2": 0.03, "Z_F": 0.01, "Z_I": 0.01, "Z_yz_N": 0.4, "R1": 1e-5, "D_u": 1e-4, "D_f": 1e-6,
                  "E_u": 1e-3, "E_t_s": 1e-9, "U": 0.1, "P_xyz_m": 1e-12, "P_t_s": 1e-9, "I_xyz": 1e-12}


def test_W1_wejscia_specyfikacja_wersje(k134_run):
    out, r = k134_run
    assert r["rodzaj"] == "TECH" and r["stage"] == "K13" and r["wariant"] == "V3"
    assert r["spec"]["file"] == "raporty/K13_4_specyfikacja.md" and r["spec"]["sha256"] == shaf(ROOT / r["spec"]["file"])
    for rel, s in r["wejscia_sha256"].items():
        assert shaf(ROOT / rel) == s, rel
    assert {"inputs/fixture_TECH/K13_4/karta_K13_4.json", "inputs/fixture_TECH/K12_3/karta_K12_3.json", "inputs/startowe/models/REF-BOX/case.json",
            "inputs/fixture_TECH/T38/stal.json", "inputs/fixture_TECH/K12_1/T37/FEA/FEA_B.inp", "tools/wsl/k12_2_ccx.sh",
            "tools/wsl/k13_3_vtu.sh", "tools/wsl/k13_3_vtk.py"} <= set(r["wejscia_sha256"])
    assert len(r["env"]["ccx"]) == 1 and "Version 2.22" in r["env"]["ccx"][0] and r["env"]["numpy"]
    assert len(r["env"]["ccx2paraview"]) == 1 and "ccx2paraview==3.2.0" in r["env"]["ccx2paraview"][0] and "vtk==9.7.2" in r["env"]["ccx2paraview"][0]
    assert r["env"]["vtk_odczyt"] == "9.7.2"
    assert (out / "K13_4_przebieg.png").stat().st_size > 20000


# ---------- B: kompletność biegów ----------
@pytest.mark.parametrize("c", ["P", "X1", "X3"])
def test_B_kompletnosc_biegow(k134_run, c):
    out, r = k134_run
    D = out / KAT[c]
    log = (D / "stat.log").read_text(encoding="utf-8", errors="replace")
    assert "*ERROR" not in log and "Version 2.22" in log
    s = sta(D / "stat.sta")
    assert len(s) == 20 and s[-1][:2] == (20, 1) and s[-1][2] == pytest.approx(G[-1], abs=PR["P_t_s"])
    if c != "X1":
        assert "*ERROR" not in (D / "freq.log").read_text(encoding="utf-8", errors="replace")


# ---------- K1, K1t, K2: T14 panel ----------
def test_K1_ugiecie_srodka_wobec_Naviera(k134_run):
    out, r = k134_run
    e, _, s_u = bledy_K1(out / "P")
    assert s_u == pytest.approx(WZ["w_q200_m"], rel=1e-5)
    assert abs(e) <= PR["K1"], e


def test_K1t_historia_ugiecia(k134_run):
    out, r = k134_run
    hist = u_P(out / "P")
    assert [t for t, _ in hist] == pytest.approx(list(G[1:]), abs=PR["P_t_s"])
    _, e_max, _ = bledy_K1(out / "P")
    assert e_max <= PR["K1t"], e_max


def test_K2_pierwsza_czestosc(k134_run):
    out, r = k134_run
    e, tab = f1_e(out / "P")
    assert len(tab) == 4 and abs(e) <= PR["K2"], (e, tab)


def test_RAPORT_kodu_zgodny_z_odczytem_niezaleznym(k134_run):
    out, r = k134_run
    rk = r["P"]["raport_kodu"]
    e1, et, s_u = bledy_K1(out / "P")
    e2, tab = f1_e(out / "P")
    assert rk["e_K1"] == pytest.approx(e1, abs=1e-9) and rk["e_K1t_max"] == pytest.approx(et, abs=1e-9)
    assert rk["e_K2"] == pytest.approx(e2, abs=1e-9) and rk["f1_Hz"] == pytest.approx(tab[0][3], rel=1e-12)
    assert rk["w_ref_T_m"] == pytest.approx(s_u, rel=1e-9) and r["P"]["analityka"]["w_na_q_m_Pa"] == pytest.approx(W_Q, rel=1e-5)
    assert r["P"]["analityka"]["f11_Hz"] == pytest.approx(F11, rel=1e-12)


# ---------- Z: transfer T54 na FEA_S ----------
def test_Z_transfer_T54_na_FEA_S(k134_run):
    out, r = k134_run
    K = karty(out / "P")
    T = G[-1]
    F_T = suma_kart(K, T, 1)
    assert abs(F_T - F_cfd(T)) / abs(F_cfd(T)) <= PR["Z_F"], (F_T, F_cfd(T))
    Fk = [suma_kart(K, t, 1) for t in G]
    m = CFD["t"] <= T + 1e-12
    I_cfd = float(np.trapezoid(CFD["F"][m], CFD["t"][m]))
    I_k = float(np.trapezoid(Fk, G))
    assert abs(I_k - I_cfd) / abs(I_cfd) <= PR["Z_I"], (I_k, I_cfd)
    for dof in (2, 3):
        assert max(abs(suma_kart(K, t, dof)) for t in G) <= PR["Z_yz_N"]
    d = inp(out / "P" / "fea.inp")
    assert {n for n, _ in K} == set(d["W"]) and {k for _, k in K} == {1, 2, 3} and len(K) == 3 * len(d["W"])


# ---------- R1: bilans reakcji ----------
@pytest.mark.parametrize("c", ["P", "X1"])
def test_R1_bilans_reakcji(k134_run, c):
    out, r = k134_run
    D = out / KAT[c]
    K = karty(D)
    pod = set(nset_decku(D / "stat.inp", "PODPORY"))
    wolne = {n for n, _ in K} - pod
    F_T = abs(suma_kart(K, G[-1], 1))
    bl = dat_bloki(D / "stat.dat")[("RFT", "PODPORY")]
    assert [t for t, _ in bl] == pytest.approx(list(G[1:]), abs=PR["P_t_s"])
    for t, b in bl:
        for dof in (1, 2, 3):
            assert abs(b["suma"][dof - 1] + suma_kart(K, t, dof, wolne)) <= PR["R1"] * F_T, (t, dof, b["suma"])


# ---------- P: rekord punktu, składowej i czasu ----------
def test_P_rekord_punktu_skladowej_czasu(k134_run):
    out, r = k134_run
    D = out / "P"
    d = inp(D / "fea.inp")
    n = wezel_P(D)
    rec = r["P"]["rekord"]
    assert rec["node_id"] == n and rec["skladowa"] == "u_x" and rec["dof"] == 1 and rec["jednostka"] == "m"
    assert np.max(np.abs(np.array(rec["xyz_m"]) - P_XYZ)) <= PR["P_xyz_m"]
    assert rec["mesh_id"] == d["naglowek"] == d["mesh_id_tresci"] == r["P"]["mesh_id"]
    t_dat, u = u_P(D)[-1]
    fr = frd(D / "stat.frd")["K"]
    assert rec["t_s"] == pytest.approx(G[-1], abs=PR["P_t_s"]) and t_dat == pytest.approx(rec["t_s"], abs=PR["P_t_s"])
    assert fr[-1]["t"] == pytest.approx(rec["t_s"], abs=PR["P_t_s"])
    assert (rec["krok"], rec["przyrost"]) == sta(D / "stat.sta")[-1][:2] == (20, 1) == (fr[-1]["krok"], fr[-1]["przyrost"])
    assert rec["wartosc_m"] == u[0] and rec["u_m"] == list(u)


# ---------- D: .dat ↔ .frd ----------
def test_D_dat_frd(k134_run):
    out, r = k134_run
    D = out / "P"
    s_u = bledy_K1(D)[2]
    F = frd(D / "stat.frd")
    wP = [n for n, x in F["W"].items() if abs(x[1] - P_XYZ[1]) <= 1e-9 and abs(x[2] - P_XYZ[2]) <= 1e-9 and abs(x[0] - P_XYZ[0]) <= H / 2 + 1e-9]
    assert len(wP) == 2 and sorted(abs(F["W"][n][0] - P_XYZ[0]) for n in wP) == pytest.approx([H / 2, H / 2], abs=1e-9)
    hist = u_P(D)
    assert len(F["K"]) == len(hist) == 20
    for k, (t, u) in zip(F["K"], hist):
        assert k["t"] == pytest.approx(t, abs=PR["P_t_s"])
        for n in wP:
            assert abs(k["DISP"][n][0] - u[0]) <= PR["D_u"] * s_u, (t, n, k["DISP"][n], u)
    ff = frd(D / "freq.frd")["K"]
    tab, _ = dat_f(D / "freq.dat")
    assert len(ff) == len(tab) == 4
    for k, t in zip(ff, tab):
        assert abs(k["t"] - t[3]) / t[3] <= PR["D_f"], (k["t"], t)


# ---------- E: eksport FRD → VTU/PVD z indeksem (T46 panel) ----------
def test_E_eksport_indeks_pvd_vtu_vtk(k134_run):
    out, r = k134_run
    D = out / "P"
    s_u = bledy_K1(D)[2]
    ix = indeks(D)
    K = karty(D)
    F_T = abs(suma_kart(K, G[-1], 1))
    t = [w["t"] for w in ix]
    assert len(ix) == 20 and all(b - a > PR["E_t_s"] for a, b in zip(t, t[1:])) and t == pytest.approx(list(G[1:]), abs=PR["E_t_s"])
    assert [w["lp"] for w in ix] == list(range(1, 21)) and {w["faza"] for w in ix} == {1}
    Fr = frd(D / "stat.frd")
    assert [w["krok"] for w in ix] == list(range(1, 21)) == [k["krok"] for k in Fr["K"]] and {w["przyrost"] for w in ix} == {1}
    assert [w["klatka"] for w in ix] == list(range(1, 21))
    for w in ix:
        assert "statyka" in w["rodzaj"] and "*STATIC" in w["rodzaj"] and w["stan"] and w["u_zad"] == ""
        assert abs(w["F_zad"] - suma_kart(K, w["t"], 1)) <= 1e-9 * F_T, w
        assert set(Fr["K"][w["klatka"] - 1]["bloki"]) >= {"DISP", "STRESS"} and Fr["K"][w["klatka"] - 1]["t"] == pytest.approx(w["t"], abs=PR["E_t_s"])
    assert pvd(D / "przebieg.pvd") == [(w["plik"], pytest.approx(w["t"], abs=1e-15)) for w in ix]
    v0 = vtu(D / ix[0]["plik"])
    d = np.linalg.norm(v0["punkty"] - P_XYZ, axis=1)
    k = int(np.argmin(d))
    assert d[k] == pytest.approx(H / 2, abs=1e-6)
    nf = min(Fr["W"], key=lambda n: np.linalg.norm(Fr["W"][n] - v0["punkty"][k]))
    assert np.linalg.norm(Fr["W"][nf] - v0["punkty"][k]) <= 1e-6
    U = []
    for w in ix:
        v = vtu(D / w["plik"])
        assert v["n"] == len(Fr["W"]) and v["PD"]["U"].shape[1] == 3 and v["PD"]["S"].shape[1] == 6
        u = v["PD"]["U"][k].astype(float)
        U.append(u)
        assert np.max(np.abs(u - np.array(Fr["K"][w["klatka"] - 1]["DISP"][nf]))) <= PR["E_u"] * s_u, (w["t"], u)
    kk = r["P"]["konwersja_kodu"]                    # raport konwersji kodu wobec odczytu niezależnego
    wP = sorted(n for n, x in Fr["W"].items() if abs(x[1] - P_XYZ[1]) <= 1e-9 and abs(x[2] - P_XYZ[2]) <= 1e-9 and abs(x[0] - P_XYZ[0]) <= H / 2 + 1e-9)
    assert kk["id_punktu_vtu"] == k and kk["wezel_frd"] == nf and kk["wezly_P_frd"] == wP and kk["odleglosc_m"] == pytest.approx(d[k], abs=1e-12)
    assert kk["e_max_skali_u"] <= PR["E_u"] and kk["e_dat_frd_skali_u"] <= PR["D_u"]
    vk = J(D / "vtk_odczyt.json")
    assert vk["vtk"] == "9.7.2" and len(vk["chwile"]) == 20
    for c, w, u in zip(vk["chwile"], ix, U):
        assert c["plik"] == w["plik"] and float(c["timestep"]) == pytest.approx(w["t"], abs=1e-15) and c["id_punktu"] == k
        assert np.max(np.abs(np.array(c["U"]) - u)) <= PR["E_u"] * s_u
    idx = J(D / "indeks.json")
    assert idx["pola"]["U"]["jednostka"] == "m" and idx["pola"]["U"]["skladowe"] == 3 and idx["pola"]["S"]["jednostka"] == "Pa"
    assert idx["czas"]["jednostka"] == "s" and "statyka" in idx["czas"]["rodzaj"] and idx["punkt_odczytu"]["node_id"] == wezel_P(D)
    assert idx["jednostki"]["dlugosc"] == "m" and idx["n_chwil"] == 20


# ---------- U: małe u ----------
def test_U_male_u(k134_run):
    out, r = k134_run
    F = frd(out / "P" / "stat.frd")
    u_max = max(abs(v[0]) for v in F["K"][-1]["DISP"].values())
    assert u_max / H <= PR["U"] and max(abs(u[0]) for _, u in u_P(out / "P")) / H <= PR["U"]


# ---------- I: karty i deck ----------
def test_I_karty_deck_siatka(k134_run):
    out, r = k134_run
    D = out / "P"
    m = {s: w for s, o, f, w in slowa_kluczowe(D / "material.inp")}
    assert m["*ELASTIC"] == [["200000000000.0", "0.3"]] and m["*DENSITY"] == [["7850.0"]] and "*PLASTIC" not in m
    d = inp(D / "fea.inp")
    assert len(d["E"]) == WZ["n_elementow_S"] and {t for t, _ in d["E"].values()} == {"S4"} and len(d["W"]) == WZ["n_wezlow_S"]
    sy = {round(float(x[1]) / (WZ["a_m"] / 40), 9) for x in d["W"].values()}
    sz = {round(float(x[2]) / (WZ["b_m"] / 32), 9) for x in d["W"].values()}
    assert sy == {float(i) for i in range(41)} and sz == {float(j) for j in range(33)}
    for x in d["W"].values():
        assert abs(x[0] - 0.5) <= PR["I_xyz"] and abs(x[1] / (WZ["a_m"] / 40) - round(x[1] / (WZ["a_m"] / 40))) <= 1e-9
    kr = kroki_decku(D / "stat.inp")
    mod = {s: (o, w) for s, o, f, w in kr[0]}
    assert mod["*SHELL SECTION"] == ({"ELSET": "panel_x_max", "MATERIAL": "STAL_TECH"}, [["0.003"]])
    brzeg = {n for n, x in d["W"].items() if min(abs(x[1]), abs(x[1] - WZ["a_m"]), abs(x[2]), abs(x[2] - WZ["b_m"])) <= 1e-12}
    pod = nset_decku(D / "stat.inp", "PODPORY")
    assert set(pod) == brzeg and len(pod) == len(set(pod)) == WZ["n_podpor_S"]
    assert len(kr) == 21
    t_kon = 0.0
    for i, k in enumerate(kr[1:], 1):
        sl = [s for s, o, f, w in k]
        st = [w for s, o, f, w in k if s == "*STATIC"][0][0]
        t_kon += float(st[2])
        assert t_kon == pytest.approx(G[i], abs=PR["I_xyz"]), (i, st)
        bo = [w for s, o, f, w in k if s == "*BOUNDARY"]
        assert bo == ([[["PODPORY", "1", "3"]]] if i == 1 else [])
        assert ("*INCLUDE" in sl) == (i == 1) and {"*NODE PRINT", "*NODE FILE", "*EL FILE"} <= set(sl)
    fr = kroki_decku(D / "freq.inp")
    assert [w for s, o, f, w in fr[0] if s == "*BOUNDARY"] == [[["PODPORY", "1", "3"]]] and [w for s, o, f, w in fr[1] if s == "*FREQUENCY"] == [[["4"]]]


# ---------- X ----------
@pytest.mark.parametrize("c", ["X2a", "X2b"])
def test_X2_odmowa_podpor(k134_run, c):
    out, r = k134_run
    v = wynik(r, c)
    D = out / KAT[c]
    assert v["status"] == "ODMOWA" and v["warstwa"] == "M13" and v["kody"] == ["E_PODPORY"]
    assert not any((D / f).exists() for f in ("stat.inp", "freq.inp", "sily.csv", "obciazenie_cload.inp", "stat.dat"))


def test_X1_zly_znak_K1_bez_PASS(k134_run):
    out, r = k134_run
    D = out / KAT["X1"]
    v = wynik(r, "X1")
    assert v["status"] == "PRZYJETY" and "freq" not in v["ccx"]
    e, _, _ = bledy_K1(D)
    t, u = u_P(D)[-1]
    assert u[0] < 0 and abs(e) > PR["K1"] and e == pytest.approx(-2.0, abs=0.05), e
    assert v["raport_kodu"]["e_K1"] == pytest.approx(e, abs=1e-9)
    K = karty(D)
    assert suma_kart(K, G[-1], 1) == pytest.approx(-F_cfd(G[-1]), rel=1e-9)


def test_X3_siatka_transferowa_K1_K2_bez_PASS(k134_run):
    out, r = k134_run
    D = out / KAT["X3"]
    v = wynik(r, "X3")
    assert v["status"] == "PRZYJETY" and J(D / "wywolanie.json")["siatka_FEA"] == "B"
    e1, _, _ = bledy_K1(D)
    e2, _ = f1_e(D)
    assert abs(e1) > PR["K1"] and abs(e2) > PR["K2"], (e1, e2)
    assert inp(D / "fea.inp")["naglowek"] == "T37-REF-BOX:T37_FEA:9a0467ea38ab999b"
    for f, s in KARTA["pochodzenie_K12_3"]["sha256"].items():
        assert shaf(D / f) == s, f


def test_X_kod_odmowy_ponownie(k134_run, tmp_path):
    """X2a, X2b: ponowne wywołanie kodu (arcflash.k13_4.wywolaj) na zapisanym wywołaniu w kopii → te same kody, brak decku."""
    from arcflash import k13_4
    out, r = k134_run
    for c in ("X2a", "X2b"):
        wyw = J(out / KAT[c] / "wywolanie.json")
        kop = tmp_path / c
        (kop / "model").mkdir(parents=True)
        shutil.copyfile(out / "model" / "FEA_S.inp", kop / "model" / "FEA_S.inp")
        v = k13_4.wywolaj(wyw, kop)
        assert v["status"] == "ODMOWA" and v["kody"] == ["E_PODPORY"] and not (kop / KAT[c] / "stat.inp").exists()


# ---------- R: odtwarzalność ----------
def test_R_ponowne_wywolanie_P(k134_run, tmp_path):
    from arcflash import k13_4, panel
    out, r = k134_run
    wyw = J(out / "P" / "wywolanie.json")
    (tmp_path / "model").mkdir()
    rb = J(ROOT / "inputs/startowe/models/REF-BOX/case.json")
    panel.siatka_panelu(KARTA["siatka_konstrukcji"], rb, tmp_path / "model" / "FEA_S.inp")
    assert (tmp_path / "model" / "FEA_S.inp").read_bytes() == (out / "model" / "FEA_S.inp").read_bytes()
    (tmp_path / "P").mkdir()
    for f in ("seria.json", "sciana.json", "druga.json", "para.json"):
        shutil.copyfile(out / "P" / f, tmp_path / "P" / f)
    v = k13_4.wywolaj({**wyw, "ccx": [], "eksport": False}, tmp_path)
    assert v["status"] == "PRZYJETY"
    for f in ("fea.inp", "sily.csv", "obciazenie_amp.inp", "obciazenie_cload.inp", "material.inp", "stat.inp", "freq.inp"):
        assert (tmp_path / "P" / f).read_bytes() == (out / "P" / f).read_bytes(), f
