"""K08.4a (P11a) — zmiana konfiguracji CFD B → B′ (upwind e, gęstość ściany upwind) i detektor niedobić energii, TECH (T08).
Kryteria: raporty/K08_4a_specyfikacja.md §5 (A1–A4, B1, B2, C, D), §9 (X1–X5), §10. Odczyt niezależny: własny parser serii
volFieldValue, sond, logu i seria_S5.csv; własne ΔT_viol, rₑ (własna całka rekordu mocy), rₘ, metryki Li i kolumna S5; własne SHA
i manifesty przypadków Li. Funkcje modułu wywoływane na danych przebiegu (mutacje kodu oceniane na zapisanym przebiegu).
v1.2 (po próbie mutacji na przebiegu roboczym): pole li_B_dT_viol i kopie serii minim Li sprawdzane (Z10), test TECH impulsu
z punktem (0; 0) (Z9). Brak przebiegu źródłowego → pytest.fail."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC_REL = "raporty/K08_4a_specyfikacja.md"
SHA = {   # spec. §8 (uzupełnienie v1.1)
    "inputs/przypadki/TANAKA-E3/karta.json": "d1677a141e0319c4c2d0303e222c02b8bb5612b7846c8dc666fa53dbc3d92c21",
    "inputs/przypadki/TANAKA-E3-0D/case.json": "06f4f4af7563941939edfb0b6335f6b53676c96b0b30f1ece0fc9bb5052f840e",
    "runs/K08.3d-20261214T103458-fac60042/wejscie_P11/P_TANAKA-E3.csv": "4dbcb1f3529a2e33cd6c8ff671f25d26ae4a5b93158ba59175990c8c6b8613e2",
    "runs/K08.3d-20261214T103458-fac60042/wejscie_P11/P_TANAKA-E3.json": "1e52f3c9e5a07194d999a960f7543b3eab7df99f58e8fa52f5cf62e42b9f2da0",
    "inputs/przypadki/TANAKA-E3-CFD/case.json": "6050299307658a00df3aee1b0bcc55fdd8dd11867dc73efd98bab1af06d0eeeb",
}
KOPIE = {"karta_E3.json": "inputs/przypadki/TANAKA-E3/karta.json", "case_0D.json": "inputs/przypadki/TANAKA-E3-0D/case.json",
         "P_TANAKA-E3.csv": "runs/K08.3d-20261214T103458-fac60042/wejscie_P11/P_TANAKA-E3.csv",
         "P_TANAKA-E3.json": "runs/K08.3d-20261214T103458-fac60042/wejscie_P11/P_TANAKA-E3.json",
         "case_CFD.json": "inputs/przypadki/TANAKA-E3-CFD/case.json"}
LI_ZR = {"E1": "runs/K07.2-20261213T211533-0b1d495d/cal/kandydaci/cal-C005-20261213T213004363493-470361fc-b6e0",
         "E2": "runs/K08.1-20261213T225537-035d5a14/E2"}
LI_SHA = {"E1": {"manifest": "8ae26bdfa076a6ab51ec9d87698752a46984c20567ccfaa650b7e213d4cd11c3",
                 "seria_S5": "8e97b1936d12f3a452c30d4157534b66cb56c8cbdba4696a81e98994ed2ec895",
                 "sondy_p": "2db89a85847aca470319f9e14ee5400d1ad99e9aa0d18cdff19dc60dad966aea"},
          "E2": {"manifest": "4dfa58b94c0505463fbe29054d5d51cae570479b24cdd142f1fea849c88b0801",
                 "seria_S5": "8095d361ee33b5da34088dccb9950329d4f6860a0b090c75f01a0ffa1cdeb8ca",
                 "sondy_p": "fa16187b7f7820bbd4f7568688c91a5049ac5b004c79a7118c65a8927c061817"}}
KP_CAL = 0.5329397750805427
SCH_B = {"div(phi,U)": "Gauss limitedLinearV 1", "div(phi,e)": "Gauss limitedLinear 1"}
ROZNICE_B_BPRIM = [("    div(phi,e)      Gauss limitedLinear 1;", "    div(phi,e)      Gauss upwind;"),
                   ("interpolationSchemes { default linear; }", "interpolationSchemes { default linear; interpolate(rho) upwind phi; }")]
DELTA, T_D, T_E3, N_E3 = 1.0, 0.01, 0.1401, 14010
LIMIT_RE, LIMIT_RM, LIMIT_LI = 0.02, 0.005, 0.01
RU = 8314.47006650545     # R_u solvera OpenFOAM (N_A·k z etc/controlDict v2312; arcflash.cfd.RU_SOLVERA)
X_OCZ = {"X1": ("E_SCHEMATY", "blok"), "X2": ("E_SCHEMATY", "już istnieje"), "X3": ("E_SERIA", "czas"), "X4": ("E_SONDA", "kolumna"),
         "X5": ("E_KONFIG", "B′")}


def shaf(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def manifest(case: Path) -> str:
    L = sorted(f"{p.relative_to(case).as_posix()} {shaf(p)}" for s in ("system", "constant", "0") for p in (case / s).rglob("*") if p.is_file())
    return hashlib.sha256(("\n".join(L) + "\n").encode("utf-8")).hexdigest()


def blisko(a, b, rel=1e-9):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-300)


@pytest.fixture(scope="module")
def R(k084a_run):
    return k084a_run


@pytest.fixture(scope="module")
def cases(R):
    out, _ = R
    c = {"E3_Bprim": out / "E3_Bprim" / "cfd" / "bieg" / "case", "E3_B": out / "E3_B" / "cfd" / "bieg" / "case",
         "Li_E1": out / "Li_E1" / "case", "Li_E2": out / "Li_E2" / "case"}
    for n, p in c.items():
        if not p.is_dir():
            pytest.fail(f"brak przypadku {n}: {p}")
    return c


# ---------------- własne odczyty ----------------
def seria(case: Path, nazwa: str):
    pliki = sorted((case / "postProcessing" / nazwa).glob("*/volFieldValue.dat"), key=lambda q: float(q.parent.name))
    rows, V = [], None
    for q in pliki:
        for ln in q.read_text(encoding="utf-8").splitlines():
            m = re.match(r"#\s*Volume\s*:\s*(\S+)", ln)
            if m:
                V = float(m.group(1))
            elif ln.strip() and not ln.startswith("#"):
                rows.append([float(x) for x in ln.split()])
    return np.array(rows), V


def gaz(case: Path) -> dict:
    s = (case / "constant" / "thermophysicalProperties").read_text(encoding="utf-8")
    mw = float(re.search(r"molWeight\s+(\S+?);?\s", s).group(1).rstrip(";"))
    cp = float(re.search(r"Cp\s+(\S+?);?\s", s).group(1).rstrip(";"))
    u = lambda n: float(re.search(r"internalField\s+uniform\s+(\S+);", (case / "0" / n).read_text(encoding="utf-8")).group(1))
    R_ = RU / mw
    return {"T0": u("T"), "p0": u("p"), "kappa": R_ / cp, "gamma": cp / (cp - R_)}


def dTviol(case: Path, t_do=None):
    g = gaz(case)
    a, _ = seria(case, "minim")
    w = np.ones(len(a), bool) if t_do is None else a[:, 0] <= t_do + 1e-12
    d = a[w, 2] - g["T0"] * (a[w, 1] / g["p0"]) ** g["kappa"]
    return float(d.min()), int(w.sum()), float(a[w, 2].min()), float(a[w, 0][-1])


def log_konca(case: Path):
    s = (case / "log.rhoPimpleFoam").read_text(encoding="utf-8", errors="replace")
    t = [float(x) for x in re.findall(r"(?m)^Time = (\S+)\s*$", s)]
    return bool(re.search(r"(?m)^End\s*$", s)), len(t), (t[-1] if t else None)


def rekord(csv: Path):
    L = csv.read_text(encoding="utf-8").splitlines()
    a = np.array([[float(x) for x in r.split(",")[:2]] for r in L[1:] if r.strip()])
    E = np.concatenate([[0.0], np.cumsum((a[1:, 0] - a[:-1, 0]) * (a[1:, 1] + a[:-1, 1]) / 2.0)])
    return a[:, 0], E


def sondy(plik: Path):
    rows = [[float(x) for x in ln.split()] for ln in plik.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    a = np.array(rows)
    return a[:, 0], a[:, 1:]


def s5(csv: Path):
    L = csv.read_text(encoding="utf-8").splitlines()
    assert L[0].split(",")[:2] == ["t_s", "dp_Pa"]
    a = np.array([[float(x) for x in r.split(",")] for r in L[1:] if r.strip()])
    return a[:, 0], a[:, 1]


def li_metryki(out: Path, s: str, caseK: Path):
    ts, ms = s5(out / "wejscia" / f"li_{s}" / "seria_S5.csv")
    t0, P = sondy(out / "wejscia" / f"li_{s}" / "sondy_p")
    t1, Q = sondy(caseK / "postProcessing" / "sondy" / "0" / "p")
    w = ts <= t1[-1] + 1e-12
    ts, ms = ts[w], ms[w]
    p0 = gaz(caseK)["p0"]
    idx = lambda t: np.array([int(np.argmin(np.abs(t - x))) for x in ts])
    i0, i1 = idx(t0), idx(t1)
    assert np.max(np.abs(t0[i0] - ts)) < 1e-12 and np.max(np.abs(t1[i1] - ts)) < 1e-12
    bl = np.max(np.abs(P[i0, :] - p0 - ms[:, None]), axis=0)
    j = int(np.argmin(bl))
    assert bl[j] <= 1e-6, f"{s}: kolumna S5 nie odtwarza serii ({bl[j]})"
    mk = Q[i1, j] - p0
    imp = lambda m: float(np.trapezoid(np.r_[0.0, m], np.r_[0.0, ts]))
    return {"j": j, "dpik": (mk.max() - ms.max()) / ms.max(), "dimp": (imp(mk) - imp(ms)) / imp(ms),
            "NRMSE": float(np.sqrt(np.mean((mk - ms) ** 2)) / (ms.max() - ms.min())), "t_do": float(ts[-1])}


# ---------------- testy ----------------
def test_przebieg_bez_bledu_i_spec(R):
    out, r = R
    assert r["blad"] is None, r.get("blad")
    assert r["tryb"] == "cfd", "odbiór wymaga trybu cfd (krotki = próby kodu)"
    assert r["spec"]["sha256"] == shaf(ROOT / SPEC_REL)
    assert r["etykiety"] == ["zmiana schematu po ujawnieniu danych wejściowych E3, przed odczytem ΔPRE"]


def test_A1_E3_Bprim_do_konca(R, cases):
    _, r = R
    end, n, t = log_konca(cases["E3_Bprim"])
    assert end and n == N_E3 and abs(t - T_E3) < 1e-9
    assert r["biegi"]["E3_Bprim"]["kod"] == 0 and r["kryteria"]["A1"]["status"] == "PASS" and r["kryteria"]["A1"]["n_krokow"] == n


def test_A2_C_E3_granica_izentropowa(R, cases):
    _, r = R
    d, n, Tmin, tk = dTviol(cases["E3_Bprim"])
    g = gaz(cases["E3_Bprim"])
    assert n == N_E3 and abs(tk - T_E3) < 1e-9
    assert Tmin >= 0.5 * g["T0"] and r["kryteria"]["A2"]["status"] == "PASS" and blisko(r["kryteria"]["A2"]["T_min_K"], Tmin)
    assert d >= -DELTA, f"ΔT_viol_min E3 B′ = {d} K < −δ"
    assert blisko(r["kryteria"]["C"]["dT_viol_min_K"]["E3_Bprim"], d) and r["kryteria"]["C"]["delta_K"] == DELTA


def test_A3_A4_bilanse_T08(R, cases):
    out, r = R
    c = cases["E3_Bprim"]
    g = gaz(c)
    t_r, E_r = rekord(out / "wejscia" / "P_TANAKA-E3.csv")
    kp = json.loads((out / "wejscia" / "case_0D.json").read_text(encoding="utf-8"))["source"]["kp"]
    assert kp == KP_CAL
    a, V = seria(c, "srednie")
    dp = (g["gamma"] - 1.0) * kp * np.interp(a[:, 0], t_r, E_r) / V
    m = dp > 0.1 * dp[-1]
    re_ = np.abs((a[m, 1] - g["p0"] - dp[m]) / dp[m])
    assert re_.max() <= LIMIT_RE and blisko(r["kryteria"]["A3"]["r_e_max_abs"], float(re_.max()), 1e-7)
    ms, _ = seria(c, "masa")
    rm = float(np.max(np.abs(ms[:, 1] / ms[0, 1] - 1.0)))
    assert rm <= LIMIT_RM and blisko(r["kryteria"]["A4"]["r_m_max_abs"], rm, 1e-6)
    assert r["kryteria"]["A3"]["status"] == r["kryteria"]["A4"]["status"] == "PASS"


def test_D_detektor_widzi_wade_B(R, cases):
    _, r = R
    end, n, t = log_konca(cases["E3_B"])
    assert end and n == round(T_D / 1e-5) and abs(t - T_D) < 1e-9
    dB, nB, _, _ = dTviol(cases["E3_B"])
    dK, nK, _, _ = dTviol(cases["E3_Bprim"], T_D)
    assert dB < -DELTA, f"detektor nie widzi wady B: {dB} K"
    assert dK >= -DELTA and nK == nB
    assert blisko(r["kryteria"]["D"]["E3_B"]["dT_viol_min_K"], dB) and blisko(r["kryteria"]["D"]["E3_Bprim_okno"]["dT_viol_min_K"], dK)
    assert r["kryteria"]["D"]["status"] == "PASS"


def test_B1_B2_Li(R, cases):
    out, r = R
    for s in ("E1", "E2"):
        c = cases[f"Li_{s}"]
        end, n, t = log_konca(c)
        cd = (out / "wejscia" / f"li_{s}" / "case" / "system" / "controlDict").read_text(encoding="utf-8")
        t_kon, dts = (float(re.search(rf"(?m)^{k}\s+(\S+);", cd).group(1)) for k in ("endTime", "deltaT"))
        assert end and n == round(t_kon / dts) and abs(t - t_kon) < 1e-9, f"Li {s}: {n} kroków do {t}, przypadek B do {t_kon}"
        assert r["biegi"][f"Li_{s}"]["kod"] == 0
        m = li_metryki(out, s, c)
        li = r["li"][s]
        assert m["j"] == li["kolumna_S5"]
        for k, kk in (("dpik", "dpik_wzgl"), ("dimp", "dimpuls_wzgl"), ("NRMSE", "NRMSE")):
            assert blisko(m[k], li[kk], 1e-6), (s, k, m[k], li[kk])
    e1 = li_metryki(out, "E1", cases["Li_E1"])
    assert max(abs(e1["dpik"]), abs(e1["dimp"])) <= LIMIT_LI and r["kryteria"]["B1"]["status"] == "PASS"
    assert r["kryteria"]["B1"]["kp_CAL_bez_zmian"] is True
    sk = r["kryteria"]["B2"]["skladnik_U95_schemat"]
    assert blisko(sk["pik_Pa"], abs(e1["dpik"]), 1e-6) and blisko(sk["impuls_Pa_s"], abs(e1["dimp"]), 1e-6)
    assert blisko(sk["krzywa"], e1["NRMSE"], 1e-6)


def test_C_Li_granica_izentropowa(R, cases):
    _, r = R
    for s in ("E1", "E2"):
        d, _, _, _ = dTviol(cases[f"Li_{s}"])
        assert d >= -DELTA and blisko(r["kryteria"]["C"]["dT_viol_min_K"][f"Li_{s}"], d)
    assert r["kryteria"]["C"]["status"] == "PASS"


def test_Li_B_dokumentacja_wady(R):
    """Pole li_B_dT_viol (zapisane biegi B: C005 i K08.1 E2; raport §6.3) = własny ΔT_viol z kopii serii minim w wejscia/,
    w tym chwila minimum (v1.2: Z10 — minimum Li B wypada w ostatnim kroku). Bez progu: to dokumentacja wady, nie kryterium."""
    out, r = R
    for s in ("E1", "E2"):
        c = out / "wejscia" / f"li_{s}" / "case"
        g = gaz(c)
        a, _ = seria(c, "minim")
        dv = a[:, 2] - g["T0"] * (a[:, 1] / g["p0"]) ** g["kappa"]
        i = int(np.argmin(dv))
        w = r["li_B_dT_viol"][s]
        assert blisko(w["dT_viol_min_K"], float(dv[i])) and abs(w["t_s"] - a[i, 0]) < 1e-12, (s, w["t_s"], a[i, 0])
        assert w["n"] == len(a) and blisko(w["T_min_K"], float(a[:, 2].min())) and abs(w["t_koniec_s"] - a[-1, 0]) < 1e-12, s


def test_TECH_impuls_z_punktem_0():
    """Impuls = trapezy z punktem (0; 0) (spec. §4) na serii syntetycznej z m(t₁) ≠ 0 (v1.2: Z9 — w seriach S5 Li m(t₁) = 0 Pa,
    więc pominięcie punktu (0; 0) jest na danych przebiegu mutacją równoważną)."""
    from arcflash import k08_4a as A
    assert A.metryki_li(np.array([0.5, 1.0]), np.array([1.0, 1.0])) == {"pik_Pa": 1.0, "impuls_Pa_s": 0.75}


def test_fvSchemes_B_i_Bprim(R, cases):
    out, _ = R
    fB = (cases["E3_B"] / "system" / "fvSchemes").read_text(encoding="utf-8")
    assert fB == (out / "wejscia" / "li_E2" / "case" / "system" / "fvSchemes").read_text(encoding="utf-8"), "kontrola B ≠ konfiguracja B"
    for c in (cases["E3_Bprim"], cases["Li_E1"], cases["Li_E2"]):
        fK = (c / "system" / "fvSchemes").read_text(encoding="utf-8")
        assert [(a, b) for a, b in zip(fB.splitlines(), fK.splitlines()) if a != b] == ROZNICE_B_BPRIM, c
        assert len(fB.splitlines()) == len(fK.splitlines())
    a, b = cases["E3_B"], cases["E3_Bprim"]   # v1.2: W3 — kontrola B = ten sam przypadek E3 poza fvSchemes i endTime
    pa = {p.relative_to(a).as_posix() for k in ("system", "constant", "0") for p in (a / k).rglob("*") if p.is_file()}
    pb = {p.relative_to(b).as_posix() for k in ("system", "constant", "0") for p in (b / k).rglob("*") if p.is_file()}
    assert pa == pb and [x for x in sorted(pa) if shaf(a / x) != shaf(b / x)] == ["system/controlDict", "system/fvSchemes"]
    ca, cb = ((c / "system" / "controlDict").read_text(encoding="utf-8").splitlines() for c in (a, b))
    assert [(u, v) for u, v in zip(ca, cb) if u != v] == [("endTime         0.01;", "endTime         0.1401;")] and len(ca) == len(cb)
    for s in ("E1", "E2"):   # Li B′ = kopia przypadku zamrożonego poza system/fvSchemes (i endTime tylko w trybie krotki)
        a, b = out / "wejscia" / f"li_{s}" / "case", cases[f"Li_{s}"]
        pa = {p.relative_to(a).as_posix() for k in ("system", "constant", "0") for p in (a / k).rglob("*") if p.is_file()}
        pb = {p.relative_to(b).as_posix() for k in ("system", "constant", "0") for p in (b / k).rglob("*") if p.is_file()}
        assert pa == pb
        assert [x for x in sorted(pa) if shaf(a / x) != shaf(b / x)] == ["system/fvSchemes"]


def test_wejscia_kopie_i_zrodla(R):
    out, r = R
    for nm, rel in KOPIE.items():
        assert shaf(out / "wejscia" / nm) == shaf(ROOT / rel) == r["wejscia"]["kopie"][nm], nm
        if rel in SHA:
            assert shaf(ROOT / rel) == SHA[rel], rel
    for s in ("E1", "E2"):
        w = out / "wejscia" / f"li_{s}"
        assert manifest(w / "case") == LI_SHA[s]["manifest"] == manifest(ROOT / LI_ZR[s] / "cfd" / "bieg" / "case")
        assert shaf(w / "seria_S5.csv") == LI_SHA[s]["seria_S5"] == shaf(ROOT / LI_ZR[s] / "seria_S5.csv")
        assert shaf(w / "sondy_p") == LI_SHA[s]["sondy_p"] == shaf(ROOT / LI_ZR[s] / "cfd/bieg/case/postProcessing/sondy/0/p")
        mk, mz = w / "case" / "postProcessing" / "minim", ROOT / LI_ZR[s] / "cfd/bieg/case/postProcessing/minim"   # v1.2
        pk = sorted(p.relative_to(mk).as_posix() for p in mk.rglob("*") if p.is_file())
        assert pk and pk == sorted(p.relative_to(mz).as_posix() for p in mz.rglob("*") if p.is_file()), s
        assert all(shaf(mk / x) == shaf(mz / x) for x in pk), s
    assert r["wejscia"]["przed_rowne_po"] is True


def test_karta_Bprim(R):
    out, _ = R
    from arcflash import k08_4a as A
    kc = json.loads((out / "wejscia" / "case_CFD.json").read_text(encoding="utf-8"))
    assert kc["cfd"]["schematy"] == {**SCH_B, "div(phi,e)": "Gauss upwind"}
    assert kc["cfd"]["interpolacja"] == {"interpolate(rho)": "upwind phi"}
    assert A.kontrola_karty(kc) == {"schematy": kc["cfd"]["schematy"], "interpolacja": kc["cfd"]["interpolacja"]}
    kb = A.karta_B(kc)
    assert kb["cfd"]["schematy"] == SCH_B and "interpolacja" not in kb["cfd"]
    assert A.DELTA_K == DELTA and A.T_D == T_D and (A.LIMIT_RE, A.LIMIT_RM, A.LIMIT_LI) == (LIMIT_RE, LIMIT_RM, LIMIT_LI)


def test_TECH_kontrola_karty_odmowy(R):
    """Karta B, karta z samą zmianą div(phi,e) i karta z samą interpolacją → E_KONFIG (v1.1: Z11)."""
    out, _ = R
    from arcflash import k08_4a as A
    kc = json.loads((out / "wejscia" / "case_CFD.json").read_text(encoding="utf-8"))
    tylko_div = json.loads(json.dumps(kc))
    tylko_div["cfd"].pop("interpolacja")
    tylko_int = json.loads(json.dumps(kc))
    tylko_int["cfd"]["schematy"] = dict(SCH_B)
    for k in (A.karta_B(kc), tylko_div, tylko_int):
        with pytest.raises(A.K084aError) as e:
            A.kontrola_karty(k)
        assert e.value.kod == "E_KONFIG"


def test_TECH_seria_czas_niemonotoniczny(tmp_path):
    """Seria volFieldValue z zamienionymi wierszami czasu → E_SERIA (v1.1: Z12)."""
    from arcflash import k08_4a as A
    p = tmp_path / "postProcessing" / "minim" / "0"
    p.mkdir(parents=True)
    (p / "volFieldValue.dat").write_text("# Time min(p) min(T)\n1e-05 101325 293.15\n3e-05 101325 293.15\n2e-05 101325 293.15\n",
                                         encoding="utf-8")
    with pytest.raises(A.K084aError) as e:
        A.seria(tmp_path, "minim")
    assert e.value.kod == "E_SERIA"
    (p / "volFieldValue.dat").write_text("# Time min(p) min(T)\n1e-05 101325 293.15\n2e-05 101325 293.15\n", encoding="utf-8")
    assert A.seria(tmp_path, "minim")[0].shape == (2, 3)


def test_zastosuj_interpolacje_na_kopii(R, cases, tmp_path):
    from arcflash import k08_4a as A
    (tmp_path / "system").mkdir()
    (tmp_path / "system" / "fvSchemes").write_bytes((cases["E3_B"] / "system" / "fvSchemes").read_bytes())
    assert A.zastosuj_interpolacje(tmp_path, A.ZMIANA_INTERP) == {"interpolate(rho)": "upwind phi"}
    fB = (cases["E3_B"] / "system" / "fvSchemes").read_text(encoding="utf-8").splitlines()
    fN = (tmp_path / "system" / "fvSchemes").read_text(encoding="utf-8").splitlines()
    assert [(a, b) for a, b in zip(fB, fN) if a != b] == ROZNICE_B_BPRIM[1:]


def test_bledne_X1_X5(R):
    _, r = R
    b = r["bledne"]
    for x, (kod, fragment) in X_OCZ.items():
        p = b["przypadki"][x]
        assert p["status"] == "ODMOWA" and p["kod"] == kod and fragment in p["opis"], (x, p)
    assert b["przypadki"]["starty_solvera"] == 0 and b["status"] == "PASS"


def test_funkcje_modulu_na_danych_przebiegu(R, cases):
    """Funkcje analizy modułu na plikach przebiegu = liczby w results.json (wykrywa mutacje kodu analizy)."""
    out, r = R
    from arcflash import k08_4a as A
    K = r["kryteria"]
    w = A.wskaznik_izentropowy(cases["E3_Bprim"])
    assert w["dT_viol_min_K"] == K["C"]["dT_viol_min_K"]["E3_Bprim"] and w["n"] == N_E3 and w["T_min_K"] == K["A2"]["T_min_K"]
    assert A.wskaznik_izentropowy(cases["E3_B"])["dT_viol_min_K"] == K["D"]["E3_B"]["dT_viol_min_K"]
    wd = A.wskaznik_izentropowy(cases["E3_Bprim"], A.T_D)
    assert wd["dT_viol_min_K"] == K["D"]["E3_Bprim_okno"]["dT_viol_min_K"] and wd["n"] == K["D"]["E3_B"]["n"]
    t_r, E_r = A.energia_rekordu(out / "wejscia" / "P_TANAKA-E3.csv")
    be = A.bilans_energii(cases["E3_Bprim"], t_r, E_r, KP_CAL)
    assert be["r_e_max_abs"] == K["A3"]["r_e_max_abs"] and be["n_ocenianych"] == K["A3"]["n_ocenianych"]
    assert A.bilans_masy(cases["E3_Bprim"])["r_m_max_abs"] == K["A4"]["r_m_max_abs"]
    kb = A.koniec_biegu(cases["E3_Bprim"])
    assert kb["End"] and kb["n_krokow"] == K["A1"]["n_krokow"] == N_E3
    for s in ("E1", "E2"):
        c = cases[f"Li_{s}"]
        p = A.porownaj_li(out / "wejscia" / f"li_{s}" / "sondy_p", out / "wejscia" / f"li_{s}" / "seria_S5.csv",
                          c / "postProcessing" / "sondy" / "0" / "p", A.gaz(c)["p0_Pa"])
        for k in ("kolumna_S5", "dpik_wzgl", "dimpuls_wzgl", "NRMSE", "n_probek"):
            assert p[k] == r["li"][s][k], (s, k)
        assert A.wskaznik_izentropowy(c)["dT_viol_min_K"] == K["C"]["dT_viol_min_K"][f"Li_{s}"]
        wb = A.wskaznik_izentropowy(out / "wejscia" / f"li_{s}" / "case")   # v1.2: zapisane biegi B (li_B_dT_viol)
        for k in ("dT_viol_min_K", "t_s", "n", "T_min_K", "t_koniec_s"):
            assert wb[k] == r["li_B_dT_viol"][s][k], (s, k)


def test_W6_audyt_obraz_wsl(R):
    out, r = R
    W = r["kryteria"]["W6"]
    assert W["zakazane_otwarcia"] == [] and (out / "K08_4a.png").is_file()
    assert not [p for p in r["audyt_otwarc"]["pliki"] if p.startswith("tests/") or "technical-oracles" in p or "rys2_karta" in p
                or p.startswith("inputs/S07/")]
    assert W["stan_wsl"]["wpisy_arcflash_cfd"] == 0 and W["stan_wsl"]["procesy_rhoPimpleFoam"] == 0 and W["status"] == "PASS"


def test_odbior(R):
    _, r = R
    for k in ("A1", "A2", "A3", "A4", "B1", "C", "D", "W6"):
        assert r["kryteria"][k]["status"] == "PASS", k
    assert r["odbior"]["przebieg"] == "PASS"
