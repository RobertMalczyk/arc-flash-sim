"""K14.3b (C2b): klatka statyczna sceny V3 i komplet wykresów. Kryteria: raporty/K14_3b_specyfikacja.md (S1–S8, K1–K12, X1–X12, T48-P).
Odczyt niezależny: test sam parsuje internalField, liczy SHA, skale S1 (zaokrąglenie i reguła przedziałów tablicy), kąt klapy z punktów
potoku, ugięcie panelu z odczytu węzła, wartości w t* ze źródeł; funkcji modułu nie wywołuje. Test P (R27.2): asercje treści przebiegu
(świeży: run(dev=True) bez --k143b-run-dir; odbiorowy: zapisany przebieg)."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
R_POLA = RUNS / "K14.3a-20261217T134353-8084ebee"
R_IDX = RUNS / "K14.2-20261217T101945-0426911c"
R_K153B = RUNS / "K15.3b-20261215T141402-1e058d57"
R_K154A = RUNS / "K15.4a-20261216T114509-f732f38d"
R_K154B = RUNS / "K15.4b-20261216T142607-d2219541"
R_K155B = RUNS / "K15.5b-20261217T105520-882a1a83"
PNG = {"K08.1-20261213T225537-035d5a14/K08_1.png": "7600ba3a3f3c1ef0ef869e71d1b60f627f0680eec0b90cae4ac635b65b0f0c27",
       "K08.4-20261214T183129-aa3cd982/K08_4.png": "b91d674c9029e3de591608f60296a2c9f261e1462200a15a3f1552c1e3779155"}
TS, TOL_T, N_LUT, POW = 0.05, 1e-9, 256, 20.0
X_OCZ = {"X1": ("E_BRAK_CHWILI", True), "X2": ("E_SLAD", True), "X3": ("E_MESH_ID", False), "X4": ("E_ZEGAR", False),
         "X5": ("E_RUN_ID", True), "X6": ("E_WARTOSC", False), "X7": ("E_KLAPA", True), "X8": ("E_SKALA", True),
         "X9": ("E_POLE", True), "X10": ("E_SHA", False), "X11": ("E_ETYKIETA", True), "X12": ("E_PANEL", True)}


def J(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(p, sep=","):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=sep))


def pole(p):
    """internalField: uniform albo nonuniform List<scalar|vector> (własny parser testu)."""
    s = Path(p).read_text(encoding="utf-8", errors="replace")
    i = s.index("internalField")
    e = s.index(";", i) if "nonuniform" not in s[i:i + 80] else None
    if e is not None:
        v = s[i:e].split("uniform", 1)[1].strip().strip("()").split()
        return np.array([float(x) for x in v])
    j = s.index("(", s.index(">", i))
    n = int(s[s.index(">", i) + 1:j].split()[0])
    k = s.index("\n)", j)
    body = s[j + 1:k].replace("(", " ").replace(")", " ").split()
    a = np.array([float(x) for x in body])
    return a.reshape(n, -1) if a.size != n else a


@pytest.fixture(scope="module")
def R(k143b_run):
    out, res = k143b_run
    return out, res, J(out / "scena.json")


# ---------------- K1–K4 ----------------
def test_K1_slad(R):
    out, res, sc = R
    w = [r for r in rows(R_POLA / "scena/klatki_pol.csv") if r["chwila"] == "0.05"]
    assert len(w) == 1 and float(w[0]["t_s"]) == TS
    for f in "pTU":
        assert sha(R_POLA / w[0][f"plik_{f}"]) == w[0][f"sha256_{f}"]
    assert res["kontrole"]["K1"]["t_s"] == TS and sc["chwila"] == "0.05" and sc["run_pola"] == R_POLA.name


def test_K2_K3_K4(R):
    out, res, sc = R
    I = J(R_IDX / "indeks.json")
    mc = J(R_POLA / "results.json")["przypadek"]["mesh_id_B3"]
    mf = J(R_K154A / "scena/indeks.json")["mesh_id"]
    assert all(v["mesh_id_z_plikow"] == (mf if k in ("PANEL_U", "SILY") else mc) for k, v in I["widoki"].items())
    assert sc["mesh_cfd"] == mc and sc["mesh_fea"] == mf and not res["kontrole"]["K2"]["cfd"] and not res["kontrole"]["K2"]["fea"]
    L = (R_POLA / "cfd/P1/ksiega.csv").read_text(encoding="utf-8").splitlines()
    h = L[0].split(",")
    zn = next(float(x.split(",")[h.index("t_od")]) for x in L[1:] if float(x.split(",")[h.index("Q_J")]) > 0)
    assert zn == I["zegar"]["znacznik_s"] == res["kontrole"]["K3"]["znacznik_ksiegi_s"] and not res["kontrole"]["K3"]["bledy"]
    idx = {}
    for x in (RUNS / "INDEX.jsonl").read_text(encoding="utf-8").splitlines():
        if x.strip():
            d = json.loads(x)
            idx.setdefault(d.get("run_id"), []).append(d)
    for rola, v in res["kontrole"]["K4"].items():
        assert v["bledy"] == [] and v["run_id"] in idx, rola
        assert str(idx[v["run_id"]][-1].get("status", "")).startswith("ODEBRANY"), rola


# ---------------- S1, K7, K8 ----------------
def _zaokr(lo, hi, jl, jh, log):
    a, b = math.floor(lo / jl) * jl, math.ceil(hi / jh) * jh
    f = math.log10 if log else (lambda x: x)
    while True:
        w = (f(b) - f(a)) / N_LUT
        ch = False
        if f(lo) - f(a) <= w:
            a, ch = a - jl, True
        if f(b) - f(hi) <= w:
            b, ch = b + jh, True
        if not ch:
            return [a, b]


def test_S1_skale_K7(R):
    out, res, sc = R
    case = R_POLA / "cfd/P1/case"
    p0 = J(ROOT / "inputs/przypadki/V3-DEMO/cfd_B3.json")["fluid"]["initial_p_abs_Pa"]
    T, D, U = [np.inf, -np.inf], [np.inf, -np.inf], 0.0
    ch = [r["chwila"] for r in rows(R_POLA / "scena/klatki_pol.csv")]
    assert len(ch) == 101 and ch[0] == "0"
    for c in ch:
        t, p, u = pole(case / c / "T"), pole(case / c / "p"), pole(case / c / "U")
        T = [min(T[0], t.min()), max(T[1], t.max())]
        D = [min(D[0], (p - p0).min() / 1e3), max(D[1], (p - p0).max() / 1e3)]
        U = max(U, float(np.linalg.norm(np.atleast_2d(u), axis=1).max()))
    sk = sc["skale"]
    assert sk["T"] == _zaokr(T[0], T[1], 10, 1000, True)
    assert sk["dp_kPa"] == _zaokr(D[0], D[1], 1, 1, False)
    assert sk["U"] == [0.0, _zaokr(0.0, U, 10, 10, False)[1]]
    for n, k in (("T", "T"), ("dp", "dp_kPa"), ("U", "U")):
        w = res["kontrole"]["K7"]["widoki"][n]
        assert w["zakres_lut"] == pytest.approx(sk[k], rel=1e-12)
        assert w["barwa_ponizej"] == w["wartosci_ponizej"] and w["barwa_powyzej"] == w["wartosci_powyzej"]


def test_K8_pole(R):
    out, res, sc = R
    z = np.load(out / "pv_pola.npz")
    case = R_POLA / "cfd/P1/case/0.05"
    for f in "pTU":
        a = pole(case / f).astype(np.float32)
        assert np.array_equal(np.asarray(z[f]).astype(np.float32), a.reshape(np.asarray(z[f]).shape)), f
    assert not res["kontrole"]["K8"]["bledy"]
    # K8b (uzupełnienie 1): średnie objętościowe stref z pola = volAverage solvera w t*
    import re, tarfile
    cz = R_POLA / "cfd/P1/case"
    V = pole(cz / "0/V")
    s = (cz / "constant/polyMesh/cellZones").read_text(encoding="utf-8")
    st = {m.group(1): np.array(m.group(3).split(), dtype=int)
          for m in re.finditer(r"(\w+)\s*\{\s*type\s+cellZone;\s*cellLabels\s+List<label>\s*(\d+)\s*\(([^)]*)\)", s)}
    assert sum(st[z].size for z in ("przedzial_luku", "przedzial_wylacznika", "otoczenie")) == V.size
    dat = {}
    with tarfile.open(cz / "postProcessing.tar.gz", mode="r|gz") as tf:
        for m in tf:
            if m.isfile() and m.name.endswith(".dat") and m.name.split("/")[1].endswith("_sr"):
                for ln in tf.extractfile(m).read().decode("utf-8").splitlines():
                    if ln.strip() and not ln.startswith("#") and float(ln.split()[0]) == TS:
                        dat[m.name.split("/")[1]] = [float(x) for x in ln.split()[1:]]
    for z in ("przedzial_luku", "przedzial_wylacznika", "otoczenie"):
        for j, f in enumerate("pT"):
            a = pole(case / f)
            x = float((a[st[z]] * V[st[z]]).sum() / V[st[z]].sum())
            y = dat[f"{z}_sr"][j]
            assert abs(x - y) / y <= 1e-10, (z, f)
            assert res["kontrole"]["K8"]["srednie_stref"][f"{z}|{f}"]["funkcja_obiektu"] == y


# ---------------- K5, K6, K12 ----------------
def _w(t, v, ts=TS):
    j = [i for i, x in enumerate(t) if abs(x - ts) <= TOL_T]
    assert len(j) == 1
    return v[j[0]]


def test_K5_K11_kursor_i_dane(R):
    out, res, sc = R
    D = {}
    for r in rows(out / "wykresy_dane.csv"):
        D.setdefault((r["wykres"], r["seria"]), []).append((float(r["t_s"]), float(r["wartosc"])))
    pr = rows(R_POLA / "scena/przebiegi.csv")
    tp = [float(r["t_s"]) for r in pr]
    p0 = J(ROOT / "inputs/przypadki/V3-DEMO/cfd_B3.json")["fluid"]["initial_p_abs_Pa"]
    for seria, kol in (("p̄ panelu", "p_panel_Pa"), ("p̄ przedziału łuku", "p_przedzial_luku_Pa"), ("sonda S3_panel", "S3_panel_Pa")):
        t, v = zip(*D[("klatka_p", seria)])
        a, b = _w(t, v), (_w(tp, [float(r[kol]) for r in pr]) - p0) / 1e3
        assert abs(a - b) <= 1e-3 * (max(v) - min(v)), seria
    kl = rows(R_POLA / "scena/klapa.csv")
    t, v = zip(*D[("klatka_theta", "θ klapy")])
    assert abs(_w(t, v) - math.degrees(_w([float(r["t_s"]) for r in kl], [float(r["theta_rad"]) for r in kl]))) <= 0.5
    S = (R_IDX / "synchronizacja.csv").read_text(encoding="utf-8").splitlines()[1:]
    S = list(csv.DictReader(S))
    for wid, wyk, seria, sk in (("KLAPA", "klatka_theta", "θ klapy", math.degrees), ("PANEL_U", "klatka_u", "u_c środka panelu",
                                                                                        lambda x: x * 1e3)):
        src = sorted((float(r["t_s"]), sk(float(r["wartosc"]))) for r in S if r["widok"] == wid and r["status"] == "OK")
        assert sorted(D[(wyk, seria)]) == pytest.approx(src, rel=1e-12, abs=1e-15)
    poz = J(R_K154B / "results.json")["kontrole"]["poziomy"]
    for k, p in poz.items():
        assert max(v for _, v in D[("u_T09", k)]) == pytest.approx(p["u_max_m"] * 1e3, rel=1e-9)
    st = J(R_K154A.parent / R_K154A.name / "scena/indeks.json")
    assert st["mesh_id"] == sc["mesh_fea"]
    assert all(v.get("ok", True) for v in res["kontrole"]["K5"]["serie"].values()) and not res["kontrole"]["K5"]["bledy"]
    assert res["kontrole"]["K11"]["n_punktow"] == sum(len(v) for v in D.values())


def test_K6_klapa(R):
    out, res, sc = R
    k = sc["odczyt_potoku"]["klapa"]
    v = np.array(k["point2"]) - np.array(k["origin"])
    kat = math.degrees(math.atan2(v[2], v[1]))
    demo = J(ROOT / "zrodla/karty_V3/DEMO-V3.json")["pola"]["klapa"]["wartosc"]
    assert np.allclose(k["origin"], demo["os_zawiasu"]["punkt_m"], atol=1e-6)
    assert np.allclose(np.array(k["point1"]) - np.array(k["origin"]), np.array(demo["os_zawiasu"]["kierunek"]) * demo["b_m"], atol=1e-6)
    assert np.linalg.norm(v) == pytest.approx(demo["L_m"], rel=1e-9)
    S = list(csv.DictReader((R_IDX / "synchronizacja.csv").read_text(encoding="utf-8").splitlines()[1:]))
    th = [float(r["wartosc"]) for r in S if r["widok"] == "KLAPA" and abs(float(r["t_s"]) - TS) <= TOL_T]
    assert len(th) == 1 and abs(kat - math.degrees(th[0])) <= 0.5 and sc["theta_deg"] == pytest.approx(math.degrees(th[0]), rel=1e-12)


def test_K12_panel(R):
    out, res, sc = R
    p = sc["odczyt_potoku"]["panel"]
    assert p["skala_uzyta"] == POW
    u = (p["xyz_po_warp"][1] - p["xyz_wezla"][1]) / POW
    pu = rows(R_K154A / "przebieg_u.csv")
    uc = _w([float(r["t_s"]) for r in pu], [float(r["u_c_m"]) for r in pu])
    sk = max(float(r["u_c_m"]) for r in pu) - min(float(r["u_c_m"]) for r in pu)
    assert abs(u - uc) <= 1e-3 * sk
    assert p["xyz_wezla"] == pytest.approx(J(R_K154A / "scena/indeks.json")["punkt_odczytu"]["xyz_m"], abs=2e-3)


# ---------------- K9, K10 ----------------
def test_K9_png(R):
    out, res, sc = R
    for rel, s in PNG.items():
        assert sha(RUNS / rel) == s and res["kontrole"]["K9"][rel]["sha256"] == s and not res["kontrole"]["K9"][rel]["bledy"]


def test_K10_etykiety(R):
    out, res, sc = R
    E = sc["etykiety"]
    assert E["T"] == J(R_K153B / "results.json")["kontrole"]["K13"]["etykieta_T"]
    assert E["E"] == J(R_K154B / "results.json")["etykiety"]
    eh = J(ROOT / "raporty/K15_3b_problem_portu/eH_kierunek.json")
    assert f"{eh['e_H']:.3f}".replace(".", ",") in E["e_H"] and f"{eh['szacunek_dp_otoczenia_Pa']:.0f} Pa" in E["e_H"]
    assert "nie granica błędu" in E["pasmo"]
    st = rows(R_K155B / "scena/statusy_V3.csv", sep=";")
    assert {r["wiersz"]: r["werdykt"] for r in st} == {k: v["werdykt"] for k, v in sc["statusy"].items()}
    assert all(v["werdykt"] == "BLOCKED" for v in sc["statusy"].values())
    assert sc["n_chwil_w_etykiecie"] == len(rows(R_POLA / "scena/klatki_pol.csv")) - 1 == 100


# ---------------- X, T48-P ----------------
def test_X(R):
    out, res, sc = R
    X = res["X"]
    assert set(X) == set(X_OCZ)
    for x, (kod, odm) in X_OCZ.items():
        assert kod in X[x]["kody"] and X[x]["status"] == "PASS", (x, X[x])
        if x in ("X1", "X2", "X5", "X9"):
            assert X[x]["odmowa"] and not X[x]["png"], x
        if x in ("X3", "X4", "X6", "X10"):
            assert not X[x]["odmowa"] and X[x]["png"], x
    assert res["X_n_ok"] == "12/12"
    # X10 (uzupełnienie 1 pkt 4): kopia PNG poprawna (dekoduje się), inny SHA, ≤ 5 różnych bajtów, ten sam rozmiar
    import matplotlib.image as mpimg
    rel = "K08.4-20261214T183129-aa3cd982/K08_4.png"
    a, b = (RUNS / rel).read_bytes(), (out / "X/X10/korzen" / rel).read_bytes()
    assert len(a) == len(b) and 1 <= sum(x != y for x, y in zip(a, b)) <= 5 and sha(out / "X/X10/korzen" / rel) != PNG[rel]
    assert mpimg.imread(out / "X/X10/korzen" / rel).shape == mpimg.imread(RUNS / rel).shape


def test_T48_P(R):
    out, res, sc = R
    T = J(out / "tech_T48/T48_P.json")
    assert T == res["T48_P"]
    for c, kat in (("0", 0.0), ("0.01", 5.0), ("0.03", 15.0)):
        assert T["P"][c]["status"] == "PASS" and abs(T["P"][c]["kat_potok_deg"] - kat) <= 0.5, c
        assert (out / "tech_T48" / f"P_{c}" / "widok_dp.png").is_file()
    assert T["X"]["X_20ms"]["kod"] == "E_BRAK_PROBKI" and T["X"]["X_obcy_run_id"]["kod"] == "E_RUN_ID" and T["status"] == "PASS"
    s = rows(out / "tech_T48/seria_theta.csv")
    assert [float(r["theta_rad"]) for r in s] == pytest.approx([0.0, math.radians(5), math.radians(15)], rel=1e-12)


# ---------------- test P: treść przebiegu (R27.2) ----------------
def test_P_tresc(R):
    out, res, sc = R
    import matplotlib.image as mpimg
    assert mpimg.imread(out / "klatka.png").shape[:2] == (1080, 1920)
    for f in ("plansza_V3.png", "plansza_pomiar.png", "widok_T.png", "widok_dp.png", "widok_U.png"):
        assert (out / f).stat().st_size > 10000, f
    for n, s in res["pliki_sha256"].items():
        if n != "results.json":
            assert sha(out / n) == s, n
    assert res["dev"] == ("DEV" in out.name) and res["status_klatki"] == "PASS"
    assert res["spec"]["sha256"] == sha(ROOT / res["spec"]["file"])
    assert sc["sondy_poza_kadrem"] == ["S4_otoczenie"] and sc["u_c_mm"] == pytest.approx(4.60997, rel=1e-6)
    ok = all(not res["kontrole"][k]["bledy"] for k in ("K3", "K5", "K6", "K7", "K8", "K10", "K12"))
    assert res["T17"] == ("PASS" if ok else "FAIL")
    assert res["T48"] == ("PASS" if res["T17"] == "PASS" and res["X_n_ok"] == "12/12" and res["T48_P"]["status"] == "PASS" else "FAIL")
