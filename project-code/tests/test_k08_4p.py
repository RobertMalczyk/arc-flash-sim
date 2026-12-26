"""K08.4 etap P (P11) — predykcja E3 Tanaki zamrożonym modelem i manifest predykcji przed ΔPRE.
Kryteria: raporty/K08_4_specyfikacja.md §4 (P1–P10), §9 (X1–X7), §10 (TECH); v1.1: konfiguracja B′ i zamrożenie E3 v3 (K08.4a). Odczyt niezależny: własny parser polyMesh, 0/V i 0/C,
własny wzorzec bicylindra, własne SHA i hash kanoniczny, własny 0D atrapy. Brak przebiegu źródłowego → pytest.fail."""
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC_REL = "raporty/K08_4_specyfikacja.md"
SHA = {   # spec. §3
    "inputs/przypadki/TANAKA-E3/karta.json": "d1677a141e0319c4c2d0303e222c02b8bb5612b7846c8dc666fa53dbc3d92c21",
    "inputs/przypadki/TANAKA-E3-CFD/case.json": "6050299307658a00df3aee1b0bcc55fdd8dd11867dc73efd98bab1af06d0eeeb",   # v1.1: B′ (K08.4a)
    "inputs/przypadki/TANAKA-E3-0D/case.json": "06f4f4af7563941939edfb0b6335f6b53676c96b0b30f1ece0fc9bb5052f840e",
    "runs/K08.3d-20261214T103458-fac60042/wejscie_P11/P_TANAKA-E3.csv": "4dbcb1f3529a2e33cd6c8ff671f25d26ae4a5b93158ba59175990c8c6b8613e2",
    "runs/K08.3d-20261214T103458-fac60042/results.json": "a037561b6918a202820af4b9fbeda1177c49994c7d940f4360a1f666fed66697",
    "runs/K07.2-20261213T211533-0b1d495d/zamrozenie_P7.json": "f916c85556307ecef05f7047bdec25854e1ff7bcb0cc060fe0b2c691fc1c7fd1",
    "runs/ZAMROZENIE-E3-20261214T065508-035d5a14/zamrozenie_E3.json": "a45aaa4af03b5e1719f772dfe501b39dfcbe545fc32d940a6e6aa5315dd5b7f6",
    "runs/ZAMROZENIE-E3-v2-20261214T090642/zamrozenie_E3_v2.json": "44f3875c47056267bc8b44e566b131116aebe7aa10ff662468944d90b754318c",
}
KP_CAL = 0.5329397750805427
MANIFEST_LI_E2 = "4dfa58b94c0505463fbe29054d5d51cae570479b24cdd142f1fea849c88b0801"
C005_CASE = "runs/K07.2-20261213T211533-0b1d495d/cal/kandydaci/cal-C005-20261213T213004363493-470361fc-b6e0/cfd/bieg/case"
T_REK, D = 0.1401, 1e-5
X_OCZ = {"X1": "E_KP", "X2": "E_STREFA", "X3": "E_KONFIG", "X4": "E_WEJSCIE", "X5": "E_SONDA", "X6": "E_STREFA", "X7": "E_KONFIG"}
ROZNICE_B_BPRIM = [("    div(phi,e)      Gauss limitedLinear 1;", "    div(phi,e)      Gauss upwind;"),
                   ("interpolationSchemes { default linear; }", "interpolationSchemes { default linear; interpolate(rho) upwind phi; }")]
ZMIANA_V3 = {"div(phi,e)": "Gauss upwind", "interpolate(rho)": "upwind phi"}
HASH_E3_V2 = "2fbf1afc4491222885c023ae745aad02a7907e999b7178b9545996d8683a6f13"


def shaf(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def kanon(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def jl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def csv2(p):
    rows = Path(p).read_text(encoding="utf-8").splitlines()
    a = np.array([[float(x) for x in r.split(",")] for r in rows[1:] if r.strip()])
    return rows[0], a


@pytest.fixture(scope="module")
def R(k084p_run):
    return k084p_run


@pytest.fixture(scope="module")
def case(R):
    out, _ = R
    c = out / "cfd" / "bieg" / "case"
    if not c.is_dir():
        pytest.fail(f"brak przypadku {c}")
    return c


# ---------------- własny parser OpenFOAM ASCII ----------------
def _lista(txt: str):
    i = txt.index("(", re.search(r"\n\s*\d+\s*\n", txt).start())
    return txt[i + 1:txt.rindex(")")]


def punkty(case):
    t = (case / "constant/polyMesh/points").read_text(encoding="utf-8", errors="replace")
    return np.array([[float(v) for v in m.split()] for m in re.findall(r"\(([^()]+)\)", _lista(t))])


def sciany(case):
    t = (case / "constant/polyMesh/faces").read_text(encoding="utf-8", errors="replace")
    return [[int(v) for v in m.split()] for m in re.findall(r"\d+\(([^()]+)\)", _lista(t))]


def etykiety(case, nazwa):
    t = (case / "constant/polyMesh" / nazwa).read_text(encoding="utf-8", errors="replace")
    return np.array([int(v) for v in _lista(t).split()])


def brzeg(case):
    t = (case / "constant/polyMesh/boundary").read_text(encoding="utf-8", errors="replace")
    out = {}
    for m in re.finditer(r"(\w+)\s*\{([^}]*)\}", t):
        b = m.group(2)
        nf, sf = re.search(r"nFaces\s+(\d+)", b), re.search(r"startFace\s+(\d+)", b)
        if nf and sf:
            out[m.group(1)] = (int(sf.group(1)), int(nf.group(1)))
    return out


def pole_skalarne(p):
    t = Path(p).read_text(encoding="utf-8", errors="replace")
    s = t[t.index("internalField"):]
    n = int(re.search(r"List<scalar>\s*(\d+)", s).group(1))
    body = s[s.index("(") + 1:]
    return np.array([float(v) for v in body.split(")")[0].split()][:n])


def pole_wektor(p):
    t = Path(p).read_text(encoding="utf-8", errors="replace")
    s = t[t.index("internalField"):]
    n = int(re.search(r"List<vector>\s*(\d+)", s).group(1))
    v = re.findall(r"\(([-\d.eE+]+ [-\d.eE+]+ [-\d.eE+]+)\)", s)[:n]
    return np.array([[float(a) for a in x.split()] for x in v])


def S_c(P, F):
    S, c = np.zeros((len(F), 3)), np.zeros((len(F), 3))
    for i, f in enumerate(F):
        q = P[f]
        S[i] = 0.5 * sum(np.cross(q[j] - q[0], q[j + 1] - q[0]) for j in range(1, len(f) - 1))
        c[i] = q.mean(axis=0)
    return S, c


# ======================= P1–P3 =======================
def test_P1_wejscia(R):
    out, r = R
    for rel, s in SHA.items():
        assert shaf(ROOT / rel) == s, rel
    K = r["kontrole"]["P1"]
    assert K["status"] == "PASS" and K["przed_rowne_po"]
    for nm, rel in (("karta_E3.json", "inputs/przypadki/TANAKA-E3/karta.json"), ("case_CFD.json", "inputs/przypadki/TANAKA-E3-CFD/case.json"),
                    ("case_0D.json", "inputs/przypadki/TANAKA-E3-0D/case.json")):
        assert shaf(out / "wejscia" / nm) == SHA[rel]
    assert shaf(out / "wejscia/P_TANAKA-E3.csv") == SHA["runs/K08.3d-20261214T103458-fac60042/wejscie_P11/P_TANAKA-E3.csv"]
    k0 = json.loads((out / "wejscia/case_0D.json").read_text(encoding="utf-8"))
    kc = json.loads((out / "wejscia/case_CFD.json").read_text(encoding="utf-8"))
    assert kc["karta_0D"]["sha256"] == SHA["inputs/przypadki/TANAKA-E3-0D/case.json"]
    assert k0["source"]["rekord_M07"]["sha256_csv"] == SHA["runs/K08.3d-20261214T103458-fac60042/wejscie_P11/P_TANAKA-E3.csv"]


def test_P2_zamrozenia(R):
    _, r = R
    z7 = json.loads((ROOT / "runs/K07.2-20261213T211533-0b1d495d/zamrozenie_P7.json").read_text(encoding="utf-8"))
    assert kanon({k: v for k, v in z7.items() if k != "hash"}) == z7["hash"] and z7["kp_CAL"] == KP_CAL
    m = json.loads((ROOT / "runs/ZAMROZENIE-E3-20261214T065508-035d5a14/zamrozenie_E3.json").read_text(encoding="utf-8"))
    assert kanon({k: v for k, v in m.items() if k != "hash"}) == m["hash"] == "e58d01282e02a6226b1161532912abd6a8e1f5096be33f8ca83675dd5c9f7ea4"
    # R-E3-1 wiąże ścieżkę predykcji (39 plików), nie wszystkie pliki kodu manifestu (poprawka K15.3b: klapa_cfd.py zmieniony poza nią)
    zm = sorted(f for f in m["sciezka_predykcji"] if shaf(ROOT / f) != m["kod_sha256"][f])
    assert len(m["sciezka_predykcji"]) == 39 and zm == ["arcflash/siatka.py"], zm
    m2 = json.loads((ROOT / "runs/ZAMROZENIE-E3-v2-20261214T090642/zamrozenie_E3_v2.json").read_text(encoding="utf-8"))
    assert kanon({k: v for k, v in m2.items() if k != "hash"}) == m2["hash"] == "2fbf1afc4491222885c023ae745aad02a7907e999b7178b9545996d8683a6f13"
    r3 = json.loads((ROOT / "runs/K08.3d-20261214T103458-fac60042/results.json").read_text(encoding="utf-8"))
    K = r["kontrole"]["P2"]
    assert K["status"] == "PASS" and K["kp_CAL"] == K["kp_karty_0D"] == KP_CAL
    assert K["bok_R_E3_4_v2_m"] == r3["strefa_R_E3_4_v2"]["bok_m"] == 0.35
    assert K["E3_v1"]["zmienione"] == ["arcflash/siatka.py"]


def test_P2_zamrozenie_v3(R):
    """v1.1: dokładnie jeden wpis zamrozenie_przed_E3_v3 (K08.4a); hash kanoniczny = pole = wpis; SHA pliku = wpis; pliki przypięte
    bez zmian; poprzednie = v2; zmiana B → B′; karta CFD = §3; kₚ_CAL; składnik „schemat” z przebiegu K08.4a."""
    _, r = R
    wp = [w for w in jl(ROOT / "rejestr/praca_ai.jsonl") if w.get("zadanie") == "K08.4a" and w.get("rodzaj") == "zamrozenie_przed_E3_v3"]
    assert len(wp) == 1
    p = ROOT / wp[0]["plik"]
    m = json.loads(p.read_text(encoding="utf-8"))
    h = kanon({k: v for k, v in m.items() if k != "hash"})
    assert h == m["hash"] == wp[0]["hash_manifestu"] and shaf(p) == wp[0]["sha256"]
    assert all(shaf(ROOT / f) == s for f, s in m["pliki_sha256"].items())
    assert m["pliki_sha256"]["inputs/przypadki/TANAKA-E3-CFD/case.json"] == SHA["inputs/przypadki/TANAKA-E3-CFD/case.json"]
    assert m["zamrozenie_poprzednie"]["hash"] == HASH_E3_V2 and m["zmiana"] == ZMIANA_V3 and m["kp_CAL"] == KP_CAL
    r4a = json.loads((ROOT / "runs" / m["wynik_K08_4a"]["run_id"] / "results.json").read_text(encoding="utf-8"))
    assert shaf(ROOT / "runs" / m["wynik_K08_4a"]["run_id"] / "results.json") == m["wynik_K08_4a"]["sha256_results"]
    assert r4a["odbior"]["przebieg"] == "PASS" and r4a["tryb"] == "cfd"
    sk = r4a["kryteria"]["B2"]["skladnik_U95_schemat"]
    assert all(m["skladnik_U95_schemat"][k] == sk[k] for k in ("pik_Pa", "impuls_Pa_s", "krzywa"))
    v3 = r["kontrole"]["P2"]["E3_v3"]
    assert v3["hash_odtworzony"] == h and v3["zmienione"] == [] and all(v3["zgodne"].values())


def test_P4_schematy_Bprim(R, case):
    """v1.1: fvSchemes przypadku E3 = fvSchemes C005 (B) z dokładnie dwiema zmienionymi liniami B → B′."""
    fB = (ROOT / C005_CASE / "system/fvSchemes").read_text(encoding="utf-8").splitlines()
    fK = (case / "system/fvSchemes").read_text(encoding="utf-8").splitlines()
    assert len(fB) == len(fK) and [(a, b) for a, b in zip(fB, fK) if a != b] == ROZNICE_B_BPRIM


def _manifest(case: Path) -> str:
    L = sorted(f"{p.relative_to(case).as_posix()} {shaf(p)}" for sub in ("system", "constant", "0") for p in (case / sub).rglob("*") if p.is_file())
    return hashlib.sha256(("\n".join(L) + "\n").encode("utf-8")).hexdigest()


def test_P3_dowod_R_E3_1(R):
    out, r = R
    c = out / "dowod_R-E3-1" / "cfd" / "bieg" / "case"
    assert _manifest(c) == MANIFEST_LI_E2 == r["kontrole"]["P3"]["manifest"]
    c5 = ROOT / C005_CASE
    pm = sorted((c5 / "constant/polyMesh").rglob("*"))
    assert len([p for p in pm if p.is_file()]) == 10
    for p in pm:
        if p.is_file():
            assert (c / p.relative_to(c5)).read_bytes() == p.read_bytes(), p.name
    assert r["kontrole"]["P3"]["status"] == "PASS"


# ======================= P4, P5: siatka i sondy E3 =======================
def test_P4_siatka(R, case):
    _, r = R
    ke3 = json.loads((ROOT / "inputs/przypadki/TANAKA-E3/karta.json").read_text(encoding="utf-8"))
    g = ke3["geometria"]
    rr, L1, L2 = g["walec_czujnika"]["D_m"]["wartosc"] / 2, g["walec_czujnika"]["L_m"]["wartosc"], g["walec_elektrod"]["L_m"]["wartosc"]
    V_wz = math.pi * rr * rr * (L1 + L2) - 16 * rr ** 3 / 3
    A_k = math.pi * rr * rr
    A_wz = {"kolnierz_x_max": A_k, "kolnierz_x_min": A_k, "kolnierz_z_max": A_k, "kolnierz_z_min": A_k,
            "plaszcz": 2 * math.pi * rr * (L1 + L2) - 16 * rr * rr}
    V = pole_skalarne(case / "0" / "V")
    assert abs(V.sum() / V_wz - 1) <= 0.01
    assert abs(V.sum() - r["kontrole"]["P4"]["V_siatki_m3"]) <= 1e-12
    P, F, own, C = punkty(case), sciany(case), etykiety(case, "owner"), pole_wektor(case / "0" / "C")
    assert C.shape == (V.size, 3)
    B = brzeg(case)
    assert set(A_wz) <= set(B)
    nd = {"kolnierz_x_max": (1, 0, 0), "kolnierz_x_min": (-1, 0, 0), "kolnierz_z_max": (0, 0, 1), "kolnierz_z_min": (0, 0, -1)}
    for n, (s0, nf) in B.items():
        if n not in A_wz:
            continue
        S, c = S_c(P, F[s0:s0 + nf])
        A = np.linalg.norm(S, axis=1)
        assert abs(A.sum() / A_wz[n] - 1) <= 0.01, n
        assert np.all(np.einsum("ij,ij->i", S, c - C[own[s0:s0 + nf]]) > 0), n
        if n in nd:
            assert np.min(S @ np.array(nd[n], float) / A) >= 1 - 1e-9, n
    st = r["kontrole"]["P4"]["strefa"]
    assert abs(st["V_m3"] / 0.35 ** 3 - 1) <= 1e-9 and r["kontrole"]["P4"]["status"] == "PASS"


def test_P5_sondy(R, case):
    _, r = R
    K = r["kontrole"]["P5"]
    assert K["status"] == "PASS" and K["n_sond"] == 36 and K["ids"][0] == "S_E3"
    P, F, own, C = punkty(case), sciany(case), etykiety(case, "owner"), pole_wektor(case / "0" / "C")
    s0, nf = brzeg(case)["kolnierz_x_max"]
    _, c = S_c(P, F[s0:s0 + nf])
    j = int(np.argmin(np.linalg.norm(c - np.array([0.55, 0.0, 0.0]), axis=1)))
    assert np.allclose(K["S_E3"]["punkt_m"], C[own[s0 + j]], atol=1e-12, rtol=0)
    kc = json.loads((ROOT / "inputs/przypadki/TANAKA-E3-CFD/case.json").read_text(encoding="utf-8"))
    ob = kc["obszar_czujnika"]
    exp = {f"R{round(dy * 100):+03d}_{round(dz * 100):+03d}" for dy in ob["dy_m"] for dz in ob["dz_m"]}
    assert set(K["ids"][1:]) == exp and len(exp) == 35
    assert all(math.hypot(dy, dz) <= 0.25 for dy in ob["dy_m"] for dz in ob["dz_m"])


# ======================= P6–P8: bieg, seria, prognoza, manifest =======================
def test_P6_bieg(R):
    out, r = R
    an = json.loads((out / "analiza.json").read_text(encoding="utf-8"))
    if r["tryb"] != "cfd":
        assert r["kontrole"]["P6"]["status"] == "NIE_DOTYCZY" and an["atrapa"] is True
        return
    assert an["K4"]["status"] == an["K5"]["status"] == "PASS" and r["kontrole"]["P6"]["status"] == "PASS"
    assert an["K4"]["n_krokow"] == an["K4"]["n_krokow_oczekiwane"] == 14010 and an["K5"]["max_e_wz"] <= 0.02
    p = out / "cfd/bieg/case/postProcessing/sondy/0/p"
    if not p.is_file():
        pytest.fail(f"brak {p}")
    wiersze = [ln.split() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    assert len(wiersze) == 14010 and all(len(w) == 37 for w in wiersze)
    t = np.array([float(w[0]) for w in wiersze])
    pS = np.array([float(w[1]) for w in wiersze])
    _, s = csv2(out / "seria_S_E3.csv")
    assert np.max(np.abs(t - s[:, 0])) <= 1e-9 and np.array_equal(pS - an["p0_Pa"], s[:, 1])


def test_P7_seria_i_prognoza(R):
    out, r = R
    h, s = csv2(out / "seria_S_E3.csv")
    assert h == "t_s,dp_Pa" and s.shape == (14010, 2)
    assert np.max(np.abs(s[:, 0] - np.arange(1, 14011) * D)) <= 1e-9 and np.all(np.isfinite(s[:, 1]))
    hs, a = csv2(out / "sondy_E3.csv")
    assert hs.split(",")[1] == "S_E3" and np.array_equal(a[:, 1], s[:, 1]) and a.shape[1] == 37
    hp, p = csv2(out / "prognoza/E3.csv")
    assert hp == "t_s,p_rel_Pa" and p[0, 0] == 0.0 and p[0, 1] == 0.0 and np.array_equal(p[1:], s)
    fr = json.loads((out / "prognoza/freeze.json").read_text(encoding="utf-8"))
    assert kanon({k: v for k, v in fr.items() if k != "hash_freeze"}) == fr["hash_freeze"]
    assert shaf(out / "prognoza/prognoza.json") == fr["sha256_prognozy"] and fr["pliki"]["E3.csv"] == shaf(out / "prognoza/E3.csv")
    pr = json.loads((out / "prognoza/prognoza.json").read_text(encoding="utf-8"))
    kl = pr["obserwacje"][0]["klucz"]
    assert kl["okno_s"] == [0.0, s[-1, 0]] and kl["sensor_id"] == "PRE" and kl["frame_id"] == "rama_E3"
    assert r["kontrole"]["P7"]["status"] == "PASS"


def test_P7_atrapa_0D(R):
    """Tryb atrapa: seria = 0,4·kₚ·E(t)/V z rekordu (własne trapezy); w trybie cfd średnia komory na końcu wobec 0D ≤ 2% (T07)."""
    out, r = R
    t, P = np.loadtxt(out / "wejscia/P_TANAKA-E3.csv", delimiter=",", skiprows=1, unpack=True)
    E = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(t))])
    k0 = json.loads((out / "wejscia/case_0D.json").read_text(encoding="utf-8"))
    _, s = csv2(out / "seria_S_E3.csv")
    wz = 0.4 * KP_CAL * np.interp(s[:, 0], t, E) / k0["objetosc"]["V_m3"]
    if r["tryb"] == "atrapa":
        assert np.max(np.abs(s[:, 1] - wz)) <= 1e-9 * np.max(wz)
    else:
        an = json.loads((out / "analiza.json").read_text(encoding="utf-8"))
        assert abs(an["K5"]["dp_k_wz_Pa"] / wz[-1] - 1) <= 1e-9


def test_P8_bez_strojenia(R):
    _, r = R
    K = r["kontrole"]["P8"]
    assert K["status"] == "PASS" and K["kp_analizy"] == KP_CAL
    assert K["wywolania_solvera"] == (1 if r["tryb"] == "cfd" else 0)


def test_manifest_predykcji(R):
    out, r = R
    m = json.loads((out / "manifest_predykcji.json").read_text(encoding="utf-8"))
    assert kanon({k: v for k, v in m.items() if k != "hash"}) == m["hash"] == r["manifest_predykcji"]["hash"]
    # spec. §4 „Zapis predykcji”: seria, sondy, analiza, pakiet M18 i karty — komplet, nie tylko pliki, które manifest sam wymienia
    assert set(m["pliki"]) == {"seria_S_E3.csv", "sondy_E3.csv", "analiza.json", "prognoza/E3.csv", "prognoza/prognoza.json",
                               "prognoza/freeze.json", "wejscia/case_CFD.json", "wejscia/case_0D.json"}
    assert m["code_sha256"] == r["code_sha256"]
    for p, s in m["pliki"].items():
        assert shaf(out / p) == s, p
    assert m["kod"]["arcflash/k08_4p.py"] == shaf(ROOT / "arcflash/k08_4p.py")
    assert m["kod"]["arcflash/siatka.py"] == shaf(ROOT / "arcflash/siatka.py") and m["kp"] == KP_CAL


# ======================= P9, P10 =======================
def test_P9_higiena(R):
    out, r = R
    pl = r["audyt_otwarc"]["pliki"]
    assert not [p for p in pl if p.startswith("tests/") or "technical-oracles" in p or p.startswith("inputs/S07/")
                or "rys2_karta" in p or "/kanaly/" in p]
    assert (out / "K08_4P.png").is_file() and r["kontrole"]["P9"]["status"] == "PASS" and r["blad"] is None
    if r["tryb"] == "cfd":
        sw = r["bieg"]["stan_wsl"]
        assert sw["wpisy_arcflash_cfd"] == 0 and sw["procesy_rhoPimpleFoam"] == 0


def test_P10_przypadki_bledne(R):
    _, r = R
    X = r["kontrole"]["P10"]["przypadki"]
    for k, kod in X_OCZ.items():
        assert X[k]["status"] == "ODMOWA" and X[k]["kod"] == kod, (k, X[k])
    assert X["starty_solvera"] == 0 and r["kontrole"]["P10"]["status"] == "PASS"


def test_etykiety_spec(R):
    """v1.1: etykiety wyniku = lista „Etykiety” spec. K08.4 (dosłownie, cztery, w tym „zmiana schematu po ujawnieniu danych
    wejściowych E3, przed odczytem ΔPRE”); etykiety czytane z tekstu spec., nie z kodu."""
    _, r = R
    s = (ROOT / SPEC_REL).read_text(encoding="utf-8")
    blok = s[s.index("Etykiety (każdy raport i wiersz macierzy):"):s.index("Po odsłonięciu wyniku")]
    et = re.findall(r"„([^”]+)”", blok)
    assert len(et) == 4 and "zmiana schematu po ujawnieniu danych wejściowych E3, przed odczytem ΔPRE" in et
    assert r["etykiety"] == et


def test_odbior_P(R):
    _, r = R
    wym = {"P1", "P2", "P3", "P4", "P5", "P7", "P8", "P9", "P10"} | ({"P6"} if r["tryb"] == "cfd" else set())
    assert set(r["odbior"]["wymagane"]) == wym
    assert r["odbior"]["przebieg_P"] == "PASS" and all(r["kontrole"][k]["status"] == "PASS" for k in wym)
    assert r["spec"]["sha256"] == shaf(ROOT / SPEC_REL) or r["tryb"] == "atrapa"


# ======================= TECH =======================
def test_TECH_wzorzec_bicylindra():
    """V = πr²(L1 + L2) − 16r³/3 (przecięcie dwóch walców o równych promieniach: 16r³/3); r = 0,25, L1 = 1,1, L2 = 1,0 → 0,32900070."""
    r, L1, L2 = 0.25, 1.1, 1.0
    assert abs(math.pi * r * r * (L1 + L2) - 16 * r ** 3 / 3 - 0.3290007024503270) <= 1e-12


def test_TECH_polozenie_regula():
    from arcflash import k08_4p
    t = np.arange(1, 101) * 1e-3
    f = np.column_stack([np.sin(t * 30) + 1, 1.1 * (np.sin(t * 30) + 1), np.sin(t * 30) + 1])
    w = k08_4p.polozenie(t, f, ["S_E3", "R+00_+05", "R+00_+00"], 0.1)
    assert abs(w["pik_Pa"]["wartosc"] - 0.1) <= 1e-12 and w["pik_Pa"]["punkt"] == "R+00_+05"
    assert abs(w["impuls_Pa_s"]["wartosc"] - 0.1) <= 1e-12
