"""K12.1 — mapowanie przestrzenne obciążenia panelu (TECH V3): T45 V3 i T13 część przestrzenna (M12 F08 → M13 *CLOAD).
Kryteria: raporty/K12_1_specyfikacja.md. Wzorce czytane wyłącznie tutaj: tests/fixtures/K12_1_wzorzec.json (tools/wzorce_K12_1.py,
bez importu arcflash). Odczyt niezależny: własne parsery polyMesh, INP, *CLOAD i tabeli sił w tym pliku (bez arcflash.encje,
bez arcflash.karty_ccx). Przypadki X wołają kod (arcflash.k12_1.wywolaj) na wejściach zapisanych w przebiegu, w kopii katalogu."""
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K12_1_wzorzec.json").read_text(encoding="utf-8"))
PR = WZ["progi"]
O = np.array(WZ["O_m"])
T37 = ROOT / "inputs/fixture_TECH/K12_1/T37"
INP = {"R": T37 / "FEA/FEA_R.inp", "B": T37 / "FEA/FEA_B.inp"}
DODATNIE = ["S_R", "S_B", "L_R", "L_B", "Z_B", "Zs_B"]
X_KODY = {"X1": ["E_NORMALNA"], "X2": ["E_ORIENTACJA"], "X3a": ["E_MESH_ID"], "X3b": ["E_MESH_ID", "E_WEZEL"], "X3c": ["E_WEZEL"],
          "X4": ["E_JEDNOSTKA"], "X5": ["E_MESH_ID"], "X6": ["E_POKRYCIE"], "X7": ["E_ODNIESIENIE"]}
X_WARSTWA = {"X3b": "M13", "X3c": "M13", "X4": "M13"}


def shaf(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------- parsery niezależne ----------
def _foam(path: Path) -> str:
    s = Path(path).read_text(encoding="utf-8", errors="replace")
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.S)
    s = re.sub(r"//[^\n]*", "", s)
    i = s.find("FoamFile")
    return s[s.index("}", i) + 1:] if i >= 0 else s


def plat_cfd(case: Path, nazwa: str = "panel_x_max"):
    pm = case / "constant/polyMesh"
    s = _foam(pm / "points")
    m = re.search(r"(\d+)\s*\(", s)
    P = np.array(re.findall(r"\(\s*([^()\s]+)\s+([^()\s]+)\s+([^()\s]+)\s*\)", s[m.end():]), float)
    assert len(P) == int(m.group(1))
    s = _foam(pm / "faces")
    m = re.search(r"(\d+)\s*\(", s)
    F = [[int(v) for v in b.split()] for b in re.findall(r"\d+\s*\(([^()]*)\)", s[m.end():])]
    assert len(F) == int(m.group(1))
    b = re.search(nazwa + r"\s*\{([^{}]*)\}", _foam(pm / "boundary")).group(1)
    n, st = int(re.search(r"nFaces\s+(\d+)", b).group(1)), int(re.search(r"startFace\s+(\d+)", b).group(1))
    S, C = [], []
    for f in F[st:st + n]:
        X = P[f]
        tri = [(X[0], X[j], X[j + 1]) for j in range(1, len(X) - 1)]
        s3 = [0.5 * np.cross(b_ - a, c - a) for a, b_, c in tri]
        a3 = [np.linalg.norm(v) for v in s3]
        S.append(np.sum(s3, axis=0))
        C.append(sum(w * (a + b_ + c) / 3 for w, (a, b_, c) in zip(a3, tri)) / sum(a3))
    wz = sorted({i for f in F[st:st + n] for i in f})
    return np.array(S), np.array(C), P[wz]


def inp(path: Path) -> dict:
    raw = Path(path).read_bytes()
    nl = raw.find(b"\n")
    nag = raw[:nl].decode("utf-8")
    assert nag.startswith("** mesh_id = ")
    nag = nag[len("** mesh_id = "):].strip()
    pref = nag.rsplit(":", 1)[0]
    W, nset, blok = {}, [], None
    for ln in raw.decode("utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("**"):
            continue
        if s.startswith("*"):
            blok = "N" if s.upper().startswith("*NODE") else "S" if s.upper().replace(" ", "").startswith("*NSET,NSET=PANEL_X_MAX") else None
            continue
        c = [x.strip() for x in s.split(",") if x.strip()]
        if blok == "N":
            W[int(c[0])] = np.array([float(v) for v in c[1:4]])
        elif blok == "S":
            nset += [int(v) for v in c]
    return {"naglowek": nag, "mesh_id_tresci": f"{pref}:{hashlib.sha256(raw[nl + 1:]).hexdigest()[:16]}", "W": W, "nset": nset}


def cload(path: Path) -> dict:
    mid, w, blok = None, [], False
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s.startswith("** mesh_id = "):
            mid = s[len("** mesh_id = "):]
        if not s or s.startswith("**"):
            continue
        if s.startswith("*"):
            blok = s.upper() == "*CLOAD"
            continue
        if blok:
            c = s.split(",")
            w.append((int(c[0]), int(c[1]), float(c[2])))
    return {"mesh_id": mid, "w": w}


def sily(path: Path) -> list[list[str]]:
    L = [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    assert L[0] == "mesh_id,node_id,dof,t_s,F,jednostka"
    return [l.split(",") for l in L[1:]]


def wezly_F(out: Path, case: str, siatka: str):
    """Siły węzłowe z cload.inp i współrzędne z INP celu (odczyt niezależny)."""
    c = cload(out / case / "cload.inp")
    d = inp(INP[siatka])
    F = {}
    for n, k, v in c["w"]:
        F.setdefault(n, np.zeros(3))[k - 1] += v
    X = np.array([d["W"][n] for n in F])
    Fa = np.array(list(F.values()))
    return {"F": Fa.sum(axis=0), "M": np.cross(X - O, Fa).sum(axis=0), "X": X, "Fn": Fa, "ids": list(F), "c": c, "inp": d}


def zrodlo(out: Path, case: str):
    """F i M źródła z polyMesh (kopia T37) i pole.json/druga.json przypadku: F_f = (p_gaz − p_druga)·S_f."""
    S, C, Pw = plat_cfd(T37 / "CFD/case")
    pole = json.loads((out / case / "pole.json").read_text(encoding="utf-8"))
    dr = json.loads((out / case / "druga.json").read_text(encoding="utf-8"))
    assert pole["typ"] == "absolutne" and pole["jednostka"] == "Pa" and dr["typ"] == "absolutne" and dr["jednostka"] == "Pa"
    Ff = (np.asarray(pole["wartosci"]) - dr["wartosc"])[:, None] * S
    return {"F": Ff.sum(axis=0), "M": np.cross(C - O, Ff).sum(axis=0), "skala": float(np.sum(np.linalg.norm(Ff, axis=1))),
            "D": float(np.linalg.norm(np.ptp(Pw, axis=0)))}


def _wzg(a, b) -> float:
    return float(np.linalg.norm(np.subtract(a, b)) / np.linalg.norm(b))


# ---------- W: wzorce, wejścia, specyfikacja ----------
def test_W0_wzorce_rachunek_reczny():
    """Fixture = rachunek ręczny ze specyfikacji."""
    assert WZ["S"]["F_N"] == pytest.approx([2000.0, 0, 0], abs=1e-9) and WZ["S"]["M_Nm"] == pytest.approx([0, 200.0, -200.0], abs=1e-9)
    assert WZ["L"]["M_Nm"] == pytest.approx([0, 200 + 20000 * 0.5 * 0.4 ** 3 / 12, -(200 + 8000 * 0.4 * 0.5 ** 3 / 12)], abs=1e-9)
    assert WZ["L"]["M_Nm"][1] == pytest.approx(253.333, abs=1e-3) and WZ["L"]["M_Nm"][2] == pytest.approx(-233.333, abs=1e-3)
    assert WZ["Z"]["F_N"][0] == pytest.approx(-2000.0, abs=1e-9) and WZ["Z"]["M_Nm"] == pytest.approx([0, -200.0, 200.0], abs=1e-9)
    l = WZ["lokalne_S"]
    assert (l["narożnik_N"], l["krawedz_N"], l["wnetrze_N"]) == pytest.approx((6.25, 12.5, 25.0), abs=1e-12)
    assert l["suma_N"] == pytest.approx(2000.0, abs=1e-9) and l["n_narożnik"] + l["n_krawedz"] + l["n_wnetrze"] == 99


def test_W1_wejscia_specyfikacja_pochodzenie(k121_run):
    out, r = k121_run
    assert r["rodzaj"] == "TECH" and r["stage"] == "K12" and r["wariant"] == "V3"
    assert r["spec"]["file"] == "raporty/K12_1_specyfikacja.md" and len(r["spec"]["sha256"]) == 64
    for rel, s in r["wejscia_sha256"].items():
        assert shaf(ROOT / rel) == s, rel
    poch = json.loads((T37 / "pochodzenie.json").read_text(encoding="utf-8"))
    assert poch["zrodlo_przebieg"] == "runs/K05.3-20261207T135828-e7ec2c8c" and len(poch["pliki"]) == 10
    for rel, s in poch["pliki"].items():
        assert shaf(T37 / rel) == s, rel          # kopia = źródło K05.3 (skrót zapisany przy kopiowaniu)
    assert r["ccx_uruchomiony"] is False


# ---------- T45 V3 i T13 ----------
@pytest.mark.parametrize("case", ["S_R", "S_B"])
def test_T45_V3_sila_i_moment(k121_run, case):
    """Δp = 10 kPa, 0,2 m², ramię 0,1 m: F = 2 000 N (≤1%), M_O = (0; 200; −200) N·m (≤2%), M_y = 200 N·m (≤2%)."""
    out, r = k121_run
    assert r[case]["status"] == "PRZYJETY"
    w = wezly_F(out, case, case[-1])
    assert _wzg(w["F"], WZ["S"]["F_N"]) <= PR["F_wzgl"], w["F"]
    assert _wzg(w["M"], WZ["S"]["M_Nm"]) <= PR["M_wzgl"], w["M"]
    assert abs(w["M"][1] - 200.0) <= PR["M_wzgl"] * 200.0


@pytest.mark.parametrize("case", ["S_R", "S_B", "L_R", "L_B", "Z_B"])
def test_T13_przestrzenne(k121_run, case):
    """Pola stałe i liniowe na dwóch siatkach FEA, zwrot: F ≤1%, M ≤2% wobec wzoru; znak Fₓ = znak Δp."""
    out, r = k121_run
    assert r[case]["status"] == "PRZYJETY"
    wz = WZ[r[case]["pole"]]
    w = wezly_F(out, case, r[case]["siatka_FEA"])
    assert _wzg(w["F"], wz["F_N"]) <= PR["F_wzgl"], w["F"]
    assert _wzg(w["M"], wz["M_Nm"]) <= PR["M_wzgl"], w["M"]
    assert np.sign(w["F"][0]) == np.sign(wz["dp_srodek_Pa"]) and np.all(np.sign(w["Fn"][:, 0]) == np.sign(wz["dp_srodek_Pa"]))


def test_T13_Zs_karta_odwrocona_spojnie(k121_run):
    """Plus = otoczenie, minus = gaz, n = −x: te same siły węzłowe co S_B (≤1e-12)."""
    out, r = k121_run
    a, b = wezly_F(out, "Zs_B", "B"), wezly_F(out, "S_B", "B")
    assert a["ids"] == b["ids"]
    assert np.max(np.abs(a["Fn"] - b["Fn"])) <= PR["Zs"] * np.max(np.abs(b["Fn"]))


# ---------- C, P, Lok, N ----------
@pytest.mark.parametrize("case", DODATNIE)
def test_C_zachowanie_sily_i_momentu(k121_run, case):
    """F i M węzłów (cload.inp) = F i M źródła (ściany CFD z polyMesh) ≤1e-9."""
    out, r = k121_run
    w, z = wezly_F(out, case, r[case]["siatka_FEA"]), zrodlo(out, case)
    assert np.linalg.norm(w["F"] - z["F"]) <= PR["zachowanie"] * z["skala"], (w["F"], z["F"])
    assert np.linalg.norm(w["M"] - z["M"]) <= PR["zachowanie"] * z["skala"] * z["D"], (w["M"], z["M"])


@pytest.mark.parametrize("case", DODATNIE)
def test_P_pokrycie(k121_run, case):
    out, r = k121_run
    p = json.loads((out / case / "raport.json").read_text(encoding="utf-8"))["pokrycie"]
    assert p["max_wzgl_sciany"] <= PR["pokrycie"] and p["max_wzgl_elementy"] <= PR["pokrycie"]
    assert p["pole_kawalkow_m2"] == pytest.approx(0.2, rel=1e-12) and p["n_elementow"] == 80


@pytest.mark.parametrize("case", ["S_R", "S_B"])
def test_Lok_obciazenie_zgodne(k121_run, case):
    """Pole stałe: narożnik 6,25 N, krawędź 12,5 N, wnętrze 25 N (klasa z położenia węzła), ≤1e-9; Fᵧ = F_z = 0."""
    out, r = k121_run
    w = wezly_F(out, case, case[-1])
    l = WZ["lokalne_S"]
    ile = {"n": 0, "k": 0, "w": 0}
    for X, F in zip(w["X"], w["Fn"]):
        brzeg = int(abs(X[1]) < 1e-9 or abs(X[1] - 0.5) < 1e-9) + int(abs(X[2]) < 1e-9 or abs(X[2] - 0.4) < 1e-9)
        klasa = {2: "n", 1: "k", 0: "w"}[brzeg]
        ile[klasa] += 1
        ref = {"n": l["narożnik_N"], "k": l["krawedz_N"], "w": l["wnetrze_N"]}[klasa]
        assert abs(F[0] - ref) <= PR["lokalne"] * ref, (X, F, ref)
        assert abs(F[1]) <= 1e-12 * ref and abs(F[2]) <= 1e-12 * ref
    assert (ile["n"], ile["k"], ile["w"]) == (l["n_narożnik"], l["n_krawedz"], l["n_wnetrze"])


@pytest.mark.parametrize("pole", ["S", "L"])
def test_N_niezaleznosc_od_numeracji(k121_run, pole):
    """FEA_R i FEA_B (przenumerowana): siły w tych samych punktach równe ≤1e-12·max|F|; numery węzłów rozłączne."""
    out, r = k121_run
    a, b = wezly_F(out, f"{pole}_R", "R"), wezly_F(out, f"{pole}_B", "B")
    assert not set(a["ids"]) & set(b["ids"])
    ka = {tuple(np.round(x, 9)): f for x, f in zip(a["X"], a["Fn"])}
    kb = {tuple(np.round(x, 9)): f for x, f in zip(b["X"], b["Fn"])}
    assert set(ka) == set(kb) and len(ka) == 99
    m = max(np.max(np.abs(f)) for f in ka.values())
    assert max(np.max(np.abs(ka[k] - kb[k])) for k in ka) <= PR["numeracja"] * m


# ---------- I: karta *CLOAD, tabela i raport ----------
@pytest.mark.parametrize("case", DODATNIE)
def test_I_karta_cload(k121_run, case):
    out, r = k121_run
    siatka = r[case]["siatka_FEA"]
    w = wezly_F(out, case, siatka)
    c, d = w["c"], w["inp"]
    assert d["naglowek"] == d["mesh_id_tresci"] and c["mesh_id"] == d["mesh_id_tresci"]
    pary = [(n, k) for n, k, _ in c["w"]]
    assert len(pary) == len(set(pary)) == 3 * len(set(d["nset"])) and {n for n, _ in pary} == set(d["nset"])
    assert {k for _, k in pary} == {1, 2, 3}
    tab = sily(out / case / "sily.csv")
    assert all(t[0] == d["mesh_id_tresci"] and t[5] == "N" for t in tab) and len({t[3] for t in tab}) == 1
    assert [(int(t[1]), int(t[2]), float(t[4])) for t in tab] == c["w"]          # wartości bitowo
    txt = (out / case / "cload.inp").read_text(encoding="utf-8")
    assert f"** sily_sha256 = {shaf(out / case / 'sily.csv')}" in txt and "** jednostka = N" in txt
    rp = json.loads((out / case / "raport.json").read_text(encoding="utf-8"))
    sk = np.linalg.norm(w["F"])
    assert np.linalg.norm(np.subtract(rp["wezly"]["F_N"], w["F"])) <= 1e-9 * sk
    assert np.linalg.norm(np.subtract(rp["wezly"]["M_Nm"], w["M"])) <= 1e-9 * sk
    z = zrodlo(out, case)
    assert np.linalg.norm(np.subtract(rp["zrodlo"]["F_N"], z["F"])) <= 1e-9 * z["skala"]
    assert np.linalg.norm(np.subtract(rp["zrodlo"]["M_Nm"], z["M"])) <= 1e-9 * z["skala"] * z["D"]
    assert rp["O_m"] == pytest.approx(list(O), abs=0) and rp["mesh_id_FEA"] == d["mesh_id_tresci"]


@pytest.mark.parametrize("case", DODATNIE)
def test_R_odtworzenie_z_wejsc(k121_run, case, tmp_path):
    """Kod wywołany ponownie na zapisanych wejściach daje bajtowo te same sily.csv i cload.inp."""
    from arcflash.k12_1 import wywolaj
    out, r = k121_run
    shutil.copytree(out / case, tmp_path / case, ignore=shutil.ignore_patterns("sily.csv", "cload.inp", "raport.json"))
    wyw = json.loads((out / case / "wywolanie.json").read_text(encoding="utf-8"))
    v = wywolaj(wyw, tmp_path)
    assert v["status"] == "PRZYJETY"
    for f in ("sily.csv", "cload.inp"):
        assert (tmp_path / case / f).read_bytes() == (out / case / f).read_bytes(), f


# ---------- X: przypadki błędne ----------
@pytest.mark.parametrize("x", list(X_KODY))
def test_X_odmowa_przed_CCX(k121_run, x, tmp_path):
    """Dokładny zbiór kodów w przebiegu i przy ponownym wywołaniu kodu (kopia katalogu); brak tabeli sił i kart."""
    from arcflash.k12_1 import wywolaj
    out, r = k121_run
    v = r["bledne"][x]
    assert v["status"] == "ODMOWA" and v["kody"] == X_KODY[x] and v["warstwa"] == X_WARSTWA.get(x, "M12")
    assert v["pliki_wyjscia"] == [] and not any((out / "bledne" / x / f).exists() for f in ("sily.csv", "cload.inp", "raport.json"))
    shutil.copytree(out / "bledne" / x, tmp_path / "bledne" / x)
    wyw = json.loads((out / "bledne" / x / "wywolanie.json").read_text(encoding="utf-8"))
    v2 = wywolaj(wyw, tmp_path)
    assert v2["status"] == "ODMOWA" and v2["kody"] == X_KODY[x], v2
    assert not any((tmp_path / "bledne" / x / f).exists() for f in ("sily.csv", "cload.inp"))


def test_X_wejscia_usterek(k121_run):
    """Usterki są tam, gdzie mają być (test widzi wielkość, którą psuje przypadek)."""
    out, r = k121_run
    sc = json.loads((out / "bledne/X1/sciana.json").read_text(encoding="utf-8"))
    assert sc["plus"] == "gaz" and sc["normalna"] == [-1.0, 0.0, 0.0]
    d2, dB = inp(out / "bledne/X2/FEA_B_X2.inp"), inp(INP["B"])
    assert d2["naglowek"] == d2["mesh_id_tresci"] != dB["mesh_id_tresci"]
    w3 = json.loads((out / "bledne/X3a/wywolanie.json").read_text(encoding="utf-8"))
    assert w3["inp"].endswith("FEA_R.inp") and json.loads((out / "bledne/X3a/para.json").read_text(encoding="utf-8"))["FEA"]["mesh_id"] == dB["naglowek"]
    t3c = sily(out / "bledne/X3c/sily_wejscie.csv")
    assert {t[0] for t in t3c} == {dB["naglowek"]} and not {int(t[1]) for t in t3c} & set(dB["nset"])
    t4 = sily(out / "bledne/X4/sily_wejscie.csv")
    assert {t[5] for t in t4} == {"Pa"}
    p5 = json.loads((out / "bledne/X5/pole.json").read_text(encoding="utf-8"))
    assert p5["mesh_id"] != json.loads((T37 / "przekazanie/para.json").read_text(encoding="utf-8"))["CFD"]["mesh_id"]
    d6 = inp(out / "bledne/X6/FEA_B_X6.inp")
    assert max(x[1] for x in d6["W"].values()) == pytest.approx(0.49, abs=1e-12)
    p7 = json.loads((out / "bledne/X7/pole.json").read_text(encoding="utf-8"))
    assert p7["typ"] == "przyrost" and p7["odniesienie"] == "GAZ_p0" and max(p7["wartosci"]) == pytest.approx(10000.0, abs=1e-6)


def test_obraz(k121_run):
    out, r = k121_run
    p = out / "K12_1_przebieg.png"
    assert p.is_file() and p.stat().st_size > 50_000 and not (out / "wykres_blad.txt").exists()
