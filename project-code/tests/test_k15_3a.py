"""K15.3a (B3, część 1) — CFD V3 ze scenariuszem mocy, klapa zamknięta: T08. Kryteria: raporty/K15_3a_specyfikacja.md §3 (K1–K11),
§4 (X1–X8), §5. Odczyt niezależny: test sam czyta polyMesh (points, faces, owner, neighbour, boundary, cellZones, faceZones), pole V
i C, serie postProcessing, sondy, logi, fvOptions, controlDict i thermophysicalProperties; sam liczy K2–K9 i porównuje z results.json.
Funkcje modułu wywoływane na danych z dysku (bilans, ΔT_viol, energia źródła, kontrola zszycia, kontrole karty X) i porównywane
z własnym rachunkiem. Test P przygotowuje przypadek od nowa (WSL, bez solvera) i porównuje pliki bajtowo. Brak przebiegu → pytest.fail."""
import copy
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
KARTA = "inputs/przypadki/V3-DEMO/cfd_B3.json"
SPEC = "raporty/K15_3a_specyfikacja.md"
SPEC_WSP = "raporty/K15_3_specyfikacja.md"
KP_CAL = 0.5329397750805427                    # zamrożenie P7 / E3 v3
P0_W, T_LUKU, DT, T_KON, T_D = 5e6, 0.08, 1e-5, 0.1, 0.02
N_KOM, N_SZYCIE, N_KROKOW = 56257, 42, 10000
LIMIT_M, LIMIT_E, DELTA = 0.005, 0.02, 1.0
TOL_IZOL, TOL_SLAD, V_STREFY, TOL_V = 1.0, 0.08, 0.125, 0.05
STREFY = ("przedzial_wylacznika", "przedzial_luku", "otoczenie")
OBUDOWA = ("przedzial_wylacznika", "przedzial_luku")
OTWOR = ("otwor_przegrody_wyl", "otwor_przegrody_luk")
PLATY_B2 = ("panel_y_max", "klapa_luk", "klapa_otoczenie")
RU = 8314.47006650545     # R_u solvera OpenFOAM v2312 (arcflash.cfd.RU_SOLVERA)
X_OCZ = {"X1": "E_JEDNOSTKA", "X2": "E_STREFA", "X3": "E_MOC", "X4": "E_KONFIG", "X5": "E_KP", "X6": "E_WEJSCIE", "X7": "E_ZAKRES",
         "X8": "E_SONDY"}
B_PRIM = {"div(phi,U)": "Gauss limitedLinearV 1", "div(phi,e)": "Gauss upwind"}
B_SCH = {"div(phi,U)": "Gauss limitedLinearV 1", "div(phi,e)": "Gauss limitedLinear 1"}


def shaf(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def blisko(a, b, rel=1e-9, ab=0.0):
    return abs(a - b) <= max(rel * max(abs(a), abs(b)), ab)


# ---------------- własne odczyty ----------------
def _bez_naglowka(p: Path) -> str:
    s = p.read_text(encoding="utf-8")
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.S)
    s = re.sub(r"//[^\n]*", "", s)
    return s[s.index("}", s.index("FoamFile")) + 1:]


def _lista_int(s: str) -> np.ndarray:
    m = re.search(r"(\d+)\s*\(", s)
    a = np.array(s[m.end():s.index(")", m.end())].split(), int)
    assert a.size == int(m.group(1))
    return a


def pm(case: Path) -> dict:
    d = Path(case) / "constant" / "polyMesh"
    s = _bez_naglowka(d / "points")
    m = re.search(r"(\d+)\s*\(", s)
    P = np.array(re.findall(r"\(\s*([^()\s]+)\s+([^()\s]+)\s+([^()\s]+)\s*\)", s[m.end():]), float)
    assert len(P) == int(m.group(1))
    s = _bez_naglowka(d / "faces")
    m = re.search(r"(\d+)\s*\(", s)
    F = [np.array(x.split(), int) for x in re.findall(r"\d+\s*\(([^()]*)\)", s[m.end():])]
    assert len(F) == int(m.group(1))
    B = {m.group(1): {k: int(v) for k, v in re.findall(r"(nFaces|startFace)\s+(\d+);", m.group(2))}
         for m in re.finditer(r"(\w+)\s*\{([^{}]*)\}", _bez_naglowka(d / "boundary")) if "nFaces" in m.group(2)}
    Z = {}
    for m in re.finditer(r"(\w+)\s*\{\s*type\s+cellZone\s*;\s*cellLabels\s+List<label>\s*(\d+)\s*\(([^)]*)\)", _bez_naglowka(d / "cellZones")):
        Z[m.group(1)] = np.array(m.group(3).split(), int)
        assert Z[m.group(1)].size == int(m.group(2))
    FZ = {}
    if (d / "faceZones").exists():
        for m in re.finditer(r"(\w+)\s*\{\s*type\s+faceZone\s*;\s*faceLabels\s+List<label>\s*(\d+)\s*\(([^)]*)\)", _bez_naglowka(d / "faceZones")):
            FZ[m.group(1)] = np.array(m.group(3).split(), int)
            assert FZ[m.group(1)].size == int(m.group(2))
    return {"P": P, "F": F, "own": _lista_int(_bez_naglowka(d / "owner")), "nei": _lista_int(_bez_naglowka(d / "neighbour")), "B": B, "Z": Z,
            "FZ": FZ}


def pole_V(case: Path) -> np.ndarray:
    s = (Path(case) / "0" / "V").read_text(encoding="utf-8")
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(", s)
    return np.array(s[m.end():s.index(")", m.end())].split(), float)[:int(m.group(1))]


def pole_C(case: Path) -> np.ndarray:
    s = (Path(case) / "0" / "C").read_text(encoding="utf-8")
    m = re.search(r"internalField\s+nonuniform\s+List<vector>\s*(\d+)\s*\(", s)
    return np.array(re.findall(r"\(\s*([^()\s]+)\s+([^()\s]+)\s+([^()\s]+)\s*\)", s[m.end():])[:int(m.group(1))], float)


def sciany(P, F):
    S, c = [], []
    for f in F:
        X = P[f]
        S.append(0.5 * sum(np.cross(X[j] - X[0], X[j + 1] - X[0]) for j in range(1, len(f) - 1)))
        c.append(X.mean(axis=0))
    return np.array(S), np.array(c)


def seria(case: Path, nazwa: str) -> dict:
    """postProcessing/<nazwa>/0/*.dat → {kolumna: wektor}; kolumny z nagłówka '# Time ...'."""
    pl = list((Path(case) / "postProcessing" / nazwa).glob("*/*.dat"))
    assert len(pl) == 1, (nazwa, pl)
    kol, rows = None, []
    for ln in pl[0].read_text(encoding="utf-8").splitlines():
        if ln.startswith("#") and ln[1:].split()[:1] == ["Time"]:
            kol = ln[1:].split()
        elif ln.strip() and not ln.startswith("#"):
            rows.append([float(x) for x in ln.split()])
    a = np.array(rows)
    assert kol and a.shape[1] == len(kol)
    return {k: a[:, i] for i, k in enumerate(kol)}


def sondy_plik(case: Path):
    s = (Path(case) / "postProcessing" / "sondy" / "0" / "p").read_text(encoding="utf-8")
    poz = [np.array(m, float) for m in re.findall(r"#\s*Probe\s+\d+\s*\(\s*(\S+)\s+(\S+)\s+(\S+)\s*\)", s)]
    a = np.array([[float(x) for x in ln.split()] for ln in s.splitlines() if ln.strip() and not ln.startswith("#")])
    return poz, a[:, 0], a[:, 1:]


def gaz(case: Path) -> dict:
    s = (Path(case) / "constant" / "thermophysicalProperties").read_text(encoding="utf-8")
    mw = float(re.search(r"molWeight\s+([^;\s]+)\s*;", s).group(1))
    cp = float(re.search(r"Cp\s+([^;\s]+)\s*;", s).group(1))
    u = lambda n: float(re.search(r"internalField\s+uniform\s+([^;\s]+);", (Path(case) / "0" / n).read_text(encoding="utf-8")).group(1))
    R = RU / mw
    return {"T0": u("T"), "p0": u("p"), "R": R, "kappa": R / cp, "gamma": cp / (cp - R)}


def fvoptions(case: Path) -> dict:
    s = (Path(case) / "constant" / "fvOptions").read_text(encoding="utf-8")
    s = re.sub(r"//[^\n]*", "", s)
    tab = re.findall(r"\(\s*([0-9.eE+\-]+)\s+([0-9.eE+\-]+)\s*\)", s[s.index("table"):s.index(";", s.index("table"))])
    return {"t0": float(re.search(r"timeStart\s+([^;\s]+);", s).group(1)), "du": float(re.search(r"duration\s+([^;\s]+);", s).group(1)),
            "strefa": re.search(r"cellZone\s+(\w+);", s).group(1), "tab": [(float(a), float(b)) for a, b in tab],
            "pole": re.search(r"sources\s*\{\s*(\w+)", s).group(1), "tryb": re.search(r"volumeMode\s+(\w+);", s).group(1)}


def log_konca(case: Path):
    s = (Path(case) / "log.rhoPimpleFoam").read_text(encoding="utf-8", errors="replace")
    t = [float(x) for x in re.findall(r"(?m)^Time = (\S+)\s*$", s)]
    return bool(re.search(r"(?m)^End\s*$", s)), len(t), (t[-1] if t else None)


def dTviol(case: Path, strefa: str, t_do=None):
    g = gaz(case)
    s = seria(case, f"{strefa}_min")
    t, p, T = s["Time"], s["min(p)"], s["min(T)"]
    w = np.ones(t.size, bool) if t_do is None else t <= t_do + 1e-12
    d = T[w] - g["T0"] * (p[w] / g["p0"]) ** g["kappa"]
    return float(d.min()), t[w], d


def karta() -> dict:
    return json.loads((ROOT / KARTA).read_text(encoding="utf-8"))


# ---------------- fixtures ----------------
@pytest.fixture(scope="module")
def R(k153a_run):
    return k153a_run


@pytest.fixture(scope="module")
def C(R):
    out, r = R
    c = {"B": out / "cfd" / "Bprim" / "case", "D": out / "cfd" / "D" / "case",
         "B2": ROOT / karta()["wejscia"]["siatka_B2"]["case"]}
    for n, p in c.items():
        if not p.is_dir():
            pytest.fail(f"brak przypadku {n}: {p}")
    return c


@pytest.fixture(scope="module")
def M(C):
    return {"B": pm(C["B"]), "B2": pm(C["B2"]), "V": pole_V(C["B"]), "V2": pole_V(C["B2"]), "C": pole_C(C["B"])}


@pytest.fixture(scope="module")
def Q(C, M):
    """Własna energia źródła Q(t) z fvOptions, V strefy z 0/V i cellZones, Δt z controlDict."""
    f = fvoptions(C["B"])
    cd = (C["B"] / "system" / "controlDict").read_text(encoding="utf-8")
    dts = float(re.search(r"deltaT\s+([^;\s]+);", cd).group(1))
    q = {b for _, b in f["tab"]}
    assert len(q) == 1
    q = q.pop()
    Vz = float(M["V"][M["B"]["Z"][f["strefa"]]].sum())
    t = seria(C["B"], "przedzial_wylacznika_int")["Time"]
    akt = (t >= f["t0"] - 1e-12) & (t <= f["t0"] + f["du"] + 1e-12)
    return {"t": t, "Q": np.cumsum(np.where(akt, q * Vz * dts, 0.0)), "q": q, "Vz": Vz, "dt": dts, "f": f, "n_akt": int(akt.sum())}


# ---------------- K1 ----------------
def test_K1_wejscia(R, C):
    out, r = R
    kb = karta()
    rels = [KARTA, SPEC, SPEC_WSP, "tools/wsl/k15_3.sh"] + [kb["wejscia"][n]["plik"] for n in ("karta_demo", "karta_siatek", "zamrozenie_P7", "zamrozenie_E3_v3")]
    for rel in rels:
        assert r["wejscia_sha256"][rel] == shaf(ROOT / rel), rel
    for n in ("karta_demo", "karta_siatek", "zamrozenie_P7", "zamrozenie_E3_v3"):
        assert shaf(ROOT / kb["wejscia"][n]["plik"]) == kb["wejscia"][n]["sha256"], n
    assert r["spec"]["sha256"] == shaf(ROOT / SPEC) and r["spec_wspolna"]["sha256"] == shaf(ROOT / SPEC_WSP)
    assert r["wejscia_po"] == {"zgodne": True, "zmienione": []}
    st = None
    for ln in (ROOT / "runs" / "INDEX.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip() and json.loads(ln)["run_id"] == kb["wejscia"]["siatka_B2"]["run_id"]:
            st = json.loads(ln)["status"]
    assert st == "ODEBRANY"
    d = C["B2"] / "constant" / "polyMesh"
    sk = "".join(f"{n}={shaf(d / n) if (d / n).exists() else 'brak'};" for n in ("points", "faces", "owner", "neighbour", "boundary", "cellZones"))
    mid = f"V3-DEMO:CFD_h008:{hashlib.sha256(sk.encode()).hexdigest()[:16]}"
    assert mid == kb["wejscia"]["siatka_B2"]["mesh_id"] == r["kontrole"]["K1"]["mesh_id_B2"] == r["przypadek"]["kopia"]["mesh_id_kopii"]
    assert r["kontrole"]["K1"]["status"] == "PASS"


def test_karta_wartosci_spec():
    """Liczby karty = liczby spec. K15.3 / K15.3a (scenariusz, kₚ, B′, Δt, okno, detektor)."""
    kb = karta()
    s = kb["scenariusz_mocy"]
    assert (s["typ"], s["jednostka"], float(s["P_W"]), float(s["t_od_s"]), float(s["t_do_s"])) == ("prostokat", "W", P0_W, 0.0, T_LUKU)
    assert float(kb["kp"]["wartosc"]) == KP_CAL
    c = kb["cfd"]
    assert dict(c["schematy"]) == B_PRIM and dict(c["interpolacja"]) == {"interpolate(rho)": "upwind phi"}
    assert float(c["dt_s"]) == DT and [float(x) for x in c["okno_s"]] == [0.0, T_KON] and float(c["detektor_D"]["okno_s"][1]) == T_D
    assert int(c["zapis_co_krokow"]) == 1000 and int(c["time_precision"]) == 6


# ---------------- K2 ----------------
def test_K2_zszycie(R, C, M):
    _, r = R
    b, b2 = M["B"], M["B2"]
    assert M["V"].size == M["V2"].size == N_KOM
    assert b["nei"].size - b2["nei"].size == N_SZYCIE
    assert b2["B"][OTWOR[0]]["nFaces"] == b2["B"][OTWOR[1]]["nFaces"] == N_SZYCIE
    assert b["B"][OTWOR[0]]["nFaces"] == b["B"][OTWOR[1]]["nFaces"] == 0
    assert len(b["FZ"]) == 1 and next(iter(b["FZ"].values())).size == N_SZYCIE
    fz = next(iter(b["FZ"].values()))
    assert np.all(fz < b["nei"].size)                                   # ściany strefy są wewnętrzne
    o, n = b["own"][fz], b["nei"][fz]
    w, l = set(b["Z"]["przedzial_wylacznika"].tolist()), set(b["Z"]["przedzial_luku"].tolist())
    assert all((x in w and y in l) or (x in l and y in w) for x, y in zip(o, n))   # łączą przedziały
    for z in STREFY:
        assert np.array_equal(b["Z"][z], b2["Z"][z]), z
        assert blisko(float(M["V"][b["Z"][z]].sum()), float(M["V2"][b2["Z"][z]].sum()), 1e-12), z
    log = (C["B"] / "log.checkMesh").read_text(encoding="utf-8", errors="replace")
    assert "Mesh OK." in log and not re.search(r"^\s*\*\*\*", log, re.M) and "Failed" not in log
    for p in PLATY_B2:
        g = {}
        for k, mm in (("B", b), ("B2", b2)):
            bb = mm["B"][p]
            S, c = sciany(mm["P"], mm["F"][bb["startFace"]:bb["startFace"] + bb["nFaces"]])
            o_ = np.lexsort((c[:, 2], c[:, 1], c[:, 0]))
            g[k] = (c[o_], np.linalg.norm(S, axis=1)[o_])
        assert g["B"][0].shape == g["B2"][0].shape, p
        assert np.max(np.abs(g["B"][0] - g["B2"][0])) <= 1e-12 and np.max(np.abs(g["B"][1] - g["B2"][1])) <= 1e-12, p
    k = r["kontrole"]["K2"]
    assert k["n_komorek"] == [N_KOM, N_KOM] and k["n_scian_wewn"] == [b2["nei"].size, b["nei"].size] and k["faceZone"] == {next(iter(b["FZ"])): N_SZYCIE}
    assert k["status"] == "PASS"


def test_K2_kontrola_modulu(R, C):
    """Funkcja modułu na zapisanym przypadku = zapis w results.json."""
    from arcflash import k15_3a as m
    _, r = R
    k = m.kontrola_szycia(C["B"], C["B2"], karta())
    assert k["status"] == r["kontrole"]["K2"]["status"] == "PASS"
    assert k["n_scian_wewn"] == r["kontrole"]["K2"]["n_scian_wewn"] and k["faceZone"] == r["kontrole"]["K2"]["faceZone"]


# ---------------- K3 ----------------
def test_K3_strefa_zrodla(R, C, M, Q):
    _, r = R
    kb = karta()
    z = kb["strefa_zrodla"]
    zs = M["B"]["Z"][z["nazwa"]]
    assert zs.size > 0 and np.all(np.isin(zs, M["B"]["Z"]["przedzial_luku"]))
    c, h = np.asarray(z["srodek_m"], float), float(z["bok_m"]) / 2.0
    assert float(z["bok_m"]) ** 3 == pytest.approx(V_STREFY, rel=1e-12)
    Cc = M["C"]
    wbox = np.all((Cc >= c - h) & (Cc <= c + h), axis=1)
    assert np.array_equal(np.sort(zs), np.flatnonzero(wbox))             # boxToCell = środki w sześcianie
    assert abs(Q["Vz"] / V_STREFY - 1) <= TOL_V
    assert Q["f"]["strefa"] == z["nazwa"] and Q["f"]["pole"] == "e" and Q["f"]["tryb"] == "specific"
    assert abs(Q["q"] * Q["Vz"] / (KP_CAL * P0_W) - 1) <= 1e-9
    demo = json.loads((ROOT / kb["wejscia"]["karta_demo"]["plik"]).read_text(encoding="utf-8"))["pola"]
    W, L, H = demo["geometria.zewnetrzne_m"]["wartosc"]
    pr = demo["przedzialy"]["wartosc"]["przedzial_luku"]
    E = P0_W * T_LUKU
    g = {"E_na_V_przedzialu_kJ_m3": E / (W * (pr["y_do_m"] - pr["y_od_m"]) * H) / 1e3, "E_na_V_strefy_MJ_m3": E / Q["Vz"] / 1e6}
    for kl, v in g.items():
        lo, hi = kb["zakres_sprawdzony_Bprim"][kl]
        assert lo <= v <= hi, kl
        assert blisko(r["kontrole"]["K3"]["gestosci_zmierzone"][kl], v, 1e-9), kl
    assert blisko(r["kontrole"]["K3"]["V_strefy_m3"], Q["Vz"], 1e-12) and r["kontrole"]["K3"]["status"] == "PASS"


# ---------------- K4 ----------------
def test_K4_bieg_i_energia_zrodla(R, C, Q):
    _, r = R
    end, n, tk = log_konca(C["B"])
    assert end and n == N_KROKOW and abs(tk - T_KON) <= 1e-12
    assert Q["dt"] == DT and Q["f"]["t0"] == 0.0 and abs(Q["f"]["du"] - (T_LUKU + 0.5 * DT)) <= 1e-15
    assert Q["t"].size == N_KROKOW and Q["n_akt"] == round(T_LUKU / DT)
    Qo = KP_CAL * P0_W * T_LUKU
    assert abs(Q["Q"][-1] / Qo - 1) <= 1e-9
    k = r["kontrole"]["K4"]
    assert blisko(k["Q_zrodla_J"], Q["Q"][-1], 1e-12) and k["n_krokow_aktywnych"] == Q["n_akt"] and k["status"] == "PASS"
    assert r["biegi"]["Bprim"]["kod"] == 0 and r["biegi"]["D"]["kod"] == 0


def test_K4_energia_modulu(C, Q):
    from arcflash import k15_3a as m
    e = m.energia_zrodla(C["B"], Q["t"], Q["dt"])
    assert np.allclose(e["Q_J"], Q["Q"], rtol=1e-12, atol=0) and e["n_aktywnych"] == Q["n_akt"]


# ---------------- K5 (T08) ----------------
@pytest.fixture(scope="module")
def T08(C, M, Q):
    g = gaz(C["B"])
    rho0 = g["p0"] / (g["R"] * g["T0"])
    V = {z: float(M["V"][M["B"]["Z"][z]].sum()) for z in STREFY}
    s = {z: seria(C["B"], f"{z}_int") for z in STREFY}
    k = {z: seria(C["B"], f"{z}_K") for z in STREFY}
    for z in STREFY:
        assert np.array_equal(s[z]["Time"], Q["t"]) and np.array_equal(k[z]["Time"], Q["t"])
    m = {z: s[z]["volIntegrate(rho)"] for z in STREFY}
    E = {z: s[z]["volIntegrate(p)"] / (g["gamma"] - 1) + k[z]["weightedVolIntegrate(K)"] for z in STREFY}
    Esk = KP_CAL * P0_W * T_LUKU
    out = {}
    for gn, zs in {"obudowa": OBUDOWA, "otoczenie": ("otoczenie",), "domena": STREFY}.items():
        mm, mm0 = sum(m[z] for z in zs), rho0 * sum(V[z] for z in zs)
        EE, EE0 = sum(E[z] for z in zs), g["p0"] * sum(V[z] for z in zs) / (g["gamma"] - 1)
        src = Q["Q"] if "przedzial_luku" in zs else 0.0
        out[gn] = (float(np.max(np.abs(mm - mm0) / mm0)), float(np.max(np.abs(EE - EE0 - src) / Esk)))
    fo = seria(C["B"], "otwor")
    assert np.array_equal(fo["Time"], Q["t"])
    F = np.cumsum(fo["sum(phi)"]) * Q["dt"]
    dw = m["przedzial_wylacznika"] - rho0 * V["przedzial_wylacznika"]
    dl = m["przedzial_luku"] - rho0 * V["przedzial_luku"]
    best = min((max(np.max(np.abs(dw - sg * F)) / (rho0 * V["przedzial_wylacznika"]), np.max(np.abs(dl + sg * F)) / (rho0 * V["przedzial_luku"])), sg)
               for sg in (1.0, -1.0))
    return {"grupy": out, "przedzialy": best, "F_max": float(np.max(np.abs(F))), "dw_koniec": float(dw[-1]), "rho0": rho0, "V": V}


def test_K5_T08(R, T08):
    _, r = R
    k = r["kontrole"]["K5"]
    for gn, (rm, re_) in T08["grupy"].items():
        assert rm <= LIMIT_M and re_ <= LIMIT_E, gn
        assert blisko(k["grupy"][gn]["max_rm"], rm, 1e-6, 1e-12) and blisko(k["grupy"][gn]["max_re"], re_, 1e-6, 1e-12), gn
    rp, sg = T08["przedzialy"]
    assert rp <= LIMIT_M
    assert k["przedzialy"]["znak_s"] == sg and blisko(max(k["przedzialy"]["max_rm_wylacznika"], k["przedzialy"]["max_rm_luku"]), rp, 1e-6, 1e-12)
    assert T08["F_max"] > 0 and abs(T08["dw_koniec"]) > 0          # przepływ przez otwór niezerowy: przedziały połączone
    assert k["T08"]["status"] == k["status"] == "PASS"


def test_K5_bilans_modulu(R, C, T08):
    from arcflash import k15_3a as m
    bl = m.bilans(C["B"], DT)
    for gn, (rm, re_) in T08["grupy"].items():
        assert blisko(bl["grupy"][gn]["max_rm"], rm, 1e-6, 1e-12) and blisko(bl["grupy"][gn]["max_re"], re_, 1e-6, 1e-12), gn
    rp, sg = T08["przedzialy"]
    assert bl["przedzialy"]["znak_s"] == sg
    assert blisko(max(bl["przedzialy"]["max_rm_wylacznika"], bl["przedzialy"]["max_rm_luku"]), rp, 1e-6, 1e-12)
    assert bl["T08"]["status"] == "PASS" and blisko(bl["E_skala_J"], KP_CAL * P0_W * T_LUKU, 1e-9)


def test_K5_wzorzec_0D(R, C, M, Q):
    """Informacyjnie: Δp końca 0D obudowy zamkniętej (spec.: 20 201,6 Pa) i CFD — zapis zgodny z własnym rachunkiem."""
    _, r = R
    g = gaz(C["B"])
    Vob = sum(float(M["V"][M["B"]["Z"][z]].sum()) for z in OBUDOWA)
    dp0 = (g["gamma"] - 1) * Q["Q"][-1] / Vob
    pc = sum(seria(C["B"], f"{z}_int")["volIntegrate(p)"] for z in OBUDOWA) / Vob
    w = r["kontrole"]["K5"]["wzorzec_0D"]
    assert blisko(w["dp_0D_koniec_Pa"], dp0, 1e-9) and blisko(w["dp_CFD_koniec_Pa"], float(pc[-1] - g["p0"]), 1e-9)


# ---------------- K6 / K7 ----------------
def test_K6_kryterium_C(R, C):
    _, r = R
    for z in STREFY:
        d, t, _ = dTviol(C["B"], z)
        assert t.size == N_KROKOW
        assert blisko(r["kontrole"]["K6"]["strefy"][z]["dT_viol_min_K"], d, 1e-9, 1e-12), z
        if z in OBUDOWA:
            assert d >= -DELTA, (z, d)
    assert r["kontrole"]["K6"]["status"] == "PASS"


def test_K7_detektor_D(R, C):
    _, r = R
    end, n, tk = log_konca(C["D"])
    assert end and n == round(T_D / DT) and abs(tk - T_D) <= 1e-12
    dD, tD, _ = dTviol(C["D"], "przedzial_luku")
    dB, tB, _ = dTviol(C["B"], "przedzial_luku", T_D)
    assert tD.size == tB.size == round(T_D / DT)
    assert dD < -DELTA and dB >= -DELTA
    assert blisko(r["kontrole"]["K7"]["B"]["dT_viol_min_K"], dD, 1e-9, 1e-12) and blisko(r["kontrole"]["K7"]["Bprim_okno_D"]["dT_viol_min_K"], dB, 1e-9, 1e-12)
    sD = (C["D"] / "system" / "fvSchemes").read_text(encoding="utf-8")
    sB = (C["B"] / "system" / "fvSchemes").read_text(encoding="utf-8")
    assert "div(phi,e)      Gauss limitedLinear 1;" in sD and "interpolate(rho)" not in sD
    assert "div(phi,e)      Gauss upwind;" in sB and "interpolate(rho) upwind phi;" in sB
    for rel in ("constant/fvOptions", "constant/thermophysicalProperties", "0/p", "0/T", "0/U", "constant/polyMesh/faces"):
        assert shaf(C["D"] / rel) == shaf(C["B"] / rel), rel
    assert r["kontrole"]["K7"]["status"] == "PASS"


def test_K6_dTviol_modulu(C):
    from arcflash import k15_3a as m
    for z in OBUDOWA:
        assert blisko(m.dT_viol(C["B"], z)["dT_viol_min_K"], dTviol(C["B"], z)[0], 1e-12, 1e-12), z
    assert blisko(m.dT_viol(C["D"], "przedzial_luku")["dT_viol_min_K"], dTviol(C["D"], "przedzial_luku")[0], 1e-12, 1e-12)


# ---------------- K8 / K9 ----------------
@pytest.fixture(scope="module")
def SONDY(R, C, M):
    """Własne położenia sond: S1–S3 = środek komórki właściciela najbliższej (po środku) ściany płata z karty; S4 = punkt karty."""
    kb = karta()
    demo = json.loads((ROOT / kb["wejscia"]["karta_demo"]["plik"]).read_text(encoding="utf-8"))["pola"]
    pkt = demo["sondy"]["wartosc"]
    ot = demo["otoczenie"]["wartosc"]
    a = np.array([ot["x_od_m"], ot["y_od_m"], ot["z_od_m"]], float)
    wy = {}
    for sid, s in pkt.items():
        x = np.asarray(s["punkt_m"], float)
        ks = kb["sondy"][sid]
        if ks["metoda"] == "przyscienne_wlasciciel":
            bb = M["B"]["B"][ks["patch"]]
            idx = np.arange(bb["startFace"], bb["startFace"] + bb["nFaces"])
            _, c = sciany(M["B"]["P"], [M["B"]["F"][i] for i in idx])
            j = int(np.argmin(np.linalg.norm(c - x, axis=1)))
            wy[sid] = {"punkt": M["C"][M["B"]["own"][idx[j]]], "d_slad": float(np.linalg.norm(c[j] - x))}
        else:
            assert np.all(x > a) and np.all(x < a + float(ot["bok_m"]))
            wy[sid] = {"punkt": x, "d_slad": 0.0}
    return wy


def test_K8_izolacja_otoczenia(R, C, SONDY):
    _, r = R
    poz, t, P = sondy_plik(C["B"])
    ids = [s["sensor_id"] for s in r["przypadek"]["sondy"]]
    assert sorted(ids) == sorted(SONDY) and len(poz) == len(ids)
    for j, sid in enumerate(ids):
        assert np.max(np.abs(poz[j] - SONDY[sid]["punkt"])) <= 1e-9, sid
    p0 = gaz(C["B"])["p0"]
    d4 = float(np.max(np.abs(P[:, ids.index("S4_otoczenie")] - p0)))
    dot = float(np.max(np.abs(seria(C["B"], "otoczenie_sr")["volAverage(p)"] - p0)))
    assert d4 <= TOL_IZOL and dot <= TOL_IZOL
    k = r["kontrole"]["K8"]
    assert blisko(k["max_dp_S4_Pa"], d4, 1e-9, 1e-12) and blisko(k["max_dp_otoczenia_Pa"], dot, 1e-9, 1e-12) and k["status"] == "PASS"


def test_K9_scena(R, C, SONDY):
    out, r = R
    for sid, s in SONDY.items():
        assert s["d_slad"] <= TOL_SLAD, sid
    L = (out / "scena" / "przebiegi.csv").read_text(encoding="utf-8").splitlines()
    hdr = L[0].split(",")
    a = np.array([[float(x) for x in ln.split(",")] for ln in L[1:]])
    assert a.shape == (N_KROKOW, len(hdr)) and np.all(np.isfinite(a))
    t = seria(C["B"], "przedzial_luku_sr")["Time"]
    assert np.array_equal(a[:, 0], t)
    for z in STREFY:
        assert np.array_equal(a[:, hdr.index(f"p_{z}_Pa")], seria(C["B"], f"{z}_sr")["volAverage(p)"]), z
    assert np.array_equal(a[:, hdr.index("p_panel_Pa")], seria(C["B"], "panel")["areaAverage(p)"])
    _, ts, P = sondy_plik(C["B"])
    ids = [s["sensor_id"] for s in r["przypadek"]["sondy"]]
    for j, sid in enumerate(ids):
        assert np.array_equal(a[:, hdr.index(f"{sid}_Pa")], P[:, j]), sid
    D = (out / "scena" / "dT_viol.csv").read_text(encoding="utf-8").splitlines()
    hd = D[0].split(",")
    b = np.array([[float(x) for x in ln.split(",")] for ln in D[1:]])
    for z in OBUDOWA:
        _, tz, dz = dTviol(C["B"], z)
        assert np.array_equal(b[:, 0], tz) and np.allclose(b[:, hd.index(f"dT_viol_{z}_K")], dz, rtol=0, atol=1e-12), z
    chw = sorted((p.name for p in C["B"].iterdir() if p.is_dir() and re.fullmatch(r"[0-9.]+", p.name) and float(p.name) > 0), key=float)
    assert chw == [f"{0.01 * i:.6g}" for i in range(1, 11)]
    for c in chw:
        assert (C["B"] / c / "p").is_file(), c
    assert r["kontrole"]["K9"]["status"] == "PASS"


# ---------------- X ----------------
def test_X_przypadki_bledne(R):
    out, r = R
    X = json.loads((out / "X" / "X.json").read_text(encoding="utf-8"))
    assert X == r["X"]
    assert sorted(X["przypadki"]) == sorted(X_OCZ)
    for x, kod in X_OCZ.items():
        p = X["przypadki"][x]
        assert p["odmowa"] and p["kod"] == kod and p["starty_solvera"] == 0 and p["status"] == "PASS", x
    assert X["n_ok"] == 8 and X["status"] == "PASS"
    assert not list((out / "X").rglob("log.rhoPimpleFoam"))


def test_X_kontrola_karty_wywolanie():
    """Kontrola karty modułu: karta oryginalna przechodzi, kopie X1, X2, X4, X5, X7 odmawiają właściwym kodem."""
    from arcflash import k15_3a as m
    kb = karta()
    kk = m.kontrola_karty(kb)
    assert kk["kp"] == KP_CAL and kk["schematy"] == B_PRIM
    e3 = json.loads((ROOT / kb["wejscia"]["zamrozenie_E3_v3"]["plik"]).read_text(encoding="utf-8"))

    def mod(f):
        k = copy.deepcopy(kb)
        f(k)
        return k

    zm = {"X1": lambda k: k["scenariusz_mocy"].__setitem__("jednostka", "kW"),
          "X2": lambda k: k["strefa_zrodla"].__setitem__("srodek_m", [0.4572, 1.1, 1.143]),
          "X4": lambda k: k["cfd"].__setitem__("schematy", dict(e3["konfiguracja_B"])),
          "X5": lambda k: k["kp"].__setitem__("wartosc", 0.5),
          "X7": lambda k: k["scenariusz_mocy"].__setitem__("P_W", 5 * P0_W)}
    assert dict(e3["konfiguracja_B"]) == B_SCH
    for x, f in zm.items():
        with pytest.raises(m.K153aError) as ei:
            m.kontrola_karty(mod(f))
        assert ei.value.kod == X_OCZ[x], x


# ---------------- K10 / K11 / pliki ----------------
def test_K10_koszt(R, C):
    _, r = R
    k = r["kontrole"]["K10"]
    for n in ("Bprim", "D"):
        assert k["czas_solvera_s"][n] > 0 and k["us_na_komorke_krok"][n] > 0, n
    assert blisko(k["us_na_komorke_krok"]["Bprim"], r["biegi"]["Bprim"]["czas_s"] / (N_KOM * N_KROKOW) * 1e6, 1e-12)
    assert blisko(k["suma_V3_s"], r["biegi"]["Bprim"]["czas_s"] + r["biegi"]["D"]["czas_s"], 1e-12)


def test_K11_obraz_i_pliki(R):
    out, r = R
    assert r["kontrole"]["K11"]["sha256"] == shaf(out / "K15_3a.png")
    pl = r["pliki_sha256"]
    assert "results.json" not in pl and "scena/przebiegi.csv" in pl and "X/X.json" in pl
    for rel, s in pl.items():
        assert shaf(out / rel) == s, rel


def test_T08(R):
    _, r = R
    k = r["kontrole"]
    assert all(k[c]["status"] == "PASS" for c in ("K1", "K2", "K3", "K4", "K5", "K6", "K7", "K8", "K9"))
    assert r["X"]["status"] == "PASS" and r["T08"] == "PASS"
    assert r["rodzaj"] == "TECH" and "scenariusz zadany" in r["etykieta"]


# ---------------- P: przygotowanie od nowa (WSL, bez solvera) ----------------
def test_P_przygotowanie_od_nowa(R, C, tmp_path):
    from arcflash import k15_3a as m
    from arcflash import cfd
    kb = karta()
    kk = m.kontrola_karty(kb)
    n0 = len(cfd.WYWOLANIA_SOLVERA)
    cB = tmp_path / "Bprim" / "case"
    m.przygotuj(cB, kb, kk)
    cD = tmp_path / "D" / "case"
    m.przypadek_D(cB, cD, kb, kk)
    assert len(cfd.WYWOLANIA_SOLVERA) == n0
    for nowy, zap in ((cB, C["B"]), (cD, C["D"])):
        pl = sorted(p.relative_to(nowy).as_posix() for s in ("system", "0", "constant") for p in (nowy / s).rglob("*") if p.is_file())
        assert "constant/fvOptions" in pl and "system/controlDict" in pl and "constant/polyMesh/faceZones" in pl
        for rel in pl:
            assert (zap / rel).read_bytes() == (nowy / rel).read_bytes(), rel
        zp = sorted(p.relative_to(zap).as_posix() for s in ("system", "0", "constant") for p in (zap / s).rglob("*") if p.is_file())
        assert zp == pl
