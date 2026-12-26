"""K15.6c (C5, część 3) — panel plastycznie: T13, T45, T46. Kryteria: raporty/K15_6c_specyfikacja.md.
Odczyt niezależny: .dat, .frd, .inp i seria ciśnienia własnymi parserami; wagi węzłów z geometrii siatki regularnej. Brak przebiegu → pytest.fail."""
import csv
import hashlib
import json
import re

import numpy as np
import pytest
from test_k15_2b import ROOT

RE, P0, A_PANELU, V_LUKU = 235e6, 102100.0, 0.7, 1.46322288
X_KODY = {"X1": "E_NORMALNA", "X2": "E_MESH_ID"}


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _bloki(dat, poczatek, n):
    """[(t, {klucz: wartości})] bloków .dat o nagłówku zaczynającym się od `poczatek`; klucz = węzeł albo (element, punkt)."""
    out, akt = [], None
    for ln in dat.read_text(encoding="utf-8").splitlines():
        if "and time" in ln:
            akt = {} if ln.strip().startswith(poczatek[0]) and f"set {poczatek[1]} " in ln.replace("for set", " set") else None
            if akt is not None:
                out.append((float(ln.split()[-1]), akt))
        elif akt is not None and re.match(r"\s*\d+\s", ln):
            w = ln.split()
            k = int(w[0]) if n == 3 else (int(w[0]), int(w[1]))
            akt[k] = [float(x) for x in (w[1:4] if n == 3 else w[2:2 + n])]
    return out


@pytest.fixture(scope="module")
def R(k156c_run):
    return k156c_run


@pytest.fixture(scope="module")
def D(R):
    """Siatka S4, siły węzłowe, amplituda, wagi pól węzłów z położenia na regularnej siatce."""
    d = R[0] / "ccx/dyn"
    W, tryb = {}, None
    for ln in (d / "fea.inp").read_text(encoding="utf-8").splitlines():
        if ln.startswith("*"):
            tryb = "N" if ln.upper().startswith("*NODE") else None
        elif tryb and ln.strip():
            w = ln.split(",")
            W[int(w[0])] = [float(x) for x in w[1:4]]
    F = {}
    for ln in (d / "obciazenie_cload.inp").read_text(encoding="utf-8").splitlines():
        if ln.strip() and not ln.startswith("*"):
            n, dof, f = ln.split(",")
            assert int(dof) == 2
            F[int(n)] = float(f)
    v = [float(x) for ln in (d / "obciazenie_amp.inp").read_text(encoding="utf-8").splitlines() if not ln.startswith("*") for x in ln.split(",") if x.strip()]
    nr = sorted(W)
    X = np.array([W[n] for n in nr])
    w = np.ones(len(nr))
    for o, n in ((0, 40), (2, 56)):
        w *= np.where(np.isclose(X[:, o], X[:, o].min()) | np.isclose(X[:, o], X[:, o].max()), 0.5, 1.0) * (np.ptp(X[:, o]) / n)
    return {"d": d, "nr": nr, "X": X, "w": w, "F": F, "ta": np.array(v[0::2]), "a": np.array(v[1::2])}


@pytest.fixture(scope="module")
def P(R):
    with open(ROOT / "runs" / R[1]["ocena_run"] / "scena/przebiegi.csv", encoding="utf-8") as f:
        r = [(float(x["t_s"]), float(x["p_panel_Pa"]) - P0) for x in csv.DictReader(f)]
    return np.array([(0.0, 0.0)] + r)


def test_S1_wejscia(R):
    r = R[1]
    assert r["spec"]["sha256"] == _sha(ROOT / "raporty/K15_6c_specyfikacja.md")
    for p, s in r["kontrole"]["S1"]["wejscia_sha256"].items():
        assert _sha(ROOT / p) == s, p
    for n, x in r["kontrole"]["S1"]["przebiegi"].items():
        assert _sha(ROOT / "runs" / x["run_id"] / "results.json") == x["results_sha256"], n
    assert not [p for p, s in r["pliki_sha256"].items() if _sha(R[0] / p) != s]
    if "-DEV" not in r["ocena_run"]:
        assert [r["kontrole"]["S1"]["przebiegi"][n]["INDEX"] for n in ("siatka", "bieg", "ocena")] == ["ODEBRANY", "ODEBRANY_TECH", "ODEBRANY"] and r["okno_s"] == 0.1


def test_material_i_deck(R, D):
    """Plastyczność tylko w biegu dynamicznym; stal, grubość i podpory jak w karcie; dynamika 0,1 ms NLGEOM."""
    m = (D["d"] / "material.inp").read_text(encoding="utf-8")
    assert re.search(r"\*PLASTIC\n235000000\.0, 0\.\n", m) and re.search(r"\*ELASTIC\n210000000000\.0, 0\.3\n", m)
    assert "*PLASTIC" not in (R[0] / "ccx/m1/material.inp").read_text(encoding="utf-8")
    t = (D["d"] / "dyn.inp").read_text(encoding="utf-8")
    assert re.search(r"\*SHELL SECTION[^\n]*\n0\.0025\n", t) and re.search(r"\*STEP, NLGEOM", t) and re.search(r"\*DYNAMIC, ALPHA=-0\.05, DIRECT\n0\.0001, ", t)
    assert "S, PEEQ" in t and "S, PE\n" in t and re.search(r"\*BOUNDARY\n\w+, 1, 6\n", t)


def test_O1_T13_obciazenie(R, D, P):
    """a(t)·ΣF = Δp(t)·A w każdej chwili, impuls i moment; pole panelu 0,7 m²."""
    Fs = sum(D["F"].values())
    assert len(D["ta"]) == len(P) and np.max(np.abs(D["ta"] - P[:, 0])) <= 1e-12 and np.all(np.diff(P[:, 0]) > 0)
    e = np.max(np.abs(D["a"] * Fs - P[:, 1] * A_PANELU)) / np.max(np.abs(P[:, 1] * A_PANELU))
    I = np.trapezoid(P[:, 1], P[:, 0]) * A_PANELU
    assert e <= 0.01 and abs(np.trapezoid(D["a"] * Fs, D["ta"]) - I) <= 0.01 * abs(I)
    iii = R[1]["kontrole"]["T13"]["iii_obciazenie_rzeczywiste"]
    assert iii["F_max_CFD_N"] == pytest.approx(P[:, 1].max() * A_PANELU, rel=1e-6) and iii["I_CFD_Ns"] == pytest.approx(I, rel=1e-6)
    assert R[1]["kontrole"]["O1"]["n"] == len(P) == round(R[1]["okno_s"] / 5e-6) + 1 and P[-1, 0] == pytest.approx(R[1]["okno_s"], abs=1e-9) and R[1]["kontrole"]["O1"]["dlugosc"] == "PASS" and R[1]["wyniki"]["dp_max_Pa"] == pytest.approx(P[:, 1].max(), rel=1e-12)


def test_T45_sily(R, D):
    """ΣF = 7000 N przy 10 kPa; środek sił = środek panelu."""
    F = np.array([D["F"].get(n, 0.0) for n in D["nr"]])
    c = (D["X"] * F[:, None]).sum(axis=0) / F.sum()
    assert F.sum() == pytest.approx(7000.0, rel=0.01) and np.allclose(c, [0.4572, 2.0193, 1.143], atol=0.002)
    k = R[1]["kontrole"]["T45"]["siatki"]
    assert k["FEA_S"]["F_N"][1] == pytest.approx(F.sum(), rel=1e-9) and max(max(v["e_F"], v["e_M"]) for v in k.values()) <= 0.01


def test_O5_ugiecie_i_objetosc(R, D):
    """u_c, szczyt, średnia końcowa i ΔV z .dat, wagami pól węzłów z geometrii."""
    U = _bloki(D["d"] / "dyn.dat", ("displacements", "PANEL_Y_MAX"), 3)
    n = round(R[1]["okno_s"] / 1e-3)
    assert len(U) == n and all(len(b) == len(D["nr"]) for _, b in U) and np.allclose([t for t, _ in U], 1e-3 * np.arange(1, n + 1), atol=1e-9)
    j = int(np.argmin(np.linalg.norm(D["X"] - [0.4572, 2.0193, 1.143], axis=1)))
    uy = np.array([[b[k][1] for k in D["nr"]] for _, b in U])
    w = R[1]["wyniki"]
    assert w["u_max_m"] == pytest.approx(uy[:, j].max(), rel=1e-9) and w["t_u_max_s"] == pytest.approx(U[int(uy[:, j].argmax())][0], abs=1e-9)
    dV = uy @ D["w"]
    assert w["dV_V_max"] == pytest.approx(dV.max() / V_LUKU, rel=0.005) and w["sprzezenie_jednokierunkowe_w_progu_H2"] == (w["dV_V_max"] <= 0.01)
    if n == 100:
        assert w["u_srednie_koncowe_m"] == pytest.approx(uy[79:, j].mean(), rel=1e-9) and w["n_sredniej"] == 21
    brzeg = D["w"] < D["w"].max() * 0.9
    assert np.max(np.abs(uy[:, brzeg])) == 0.0


def test_P1_granica_plastycznosci(R, D):
    S, E = (_bloki(D["d"] / "dyn.dat", (x, "KONTROLA"), n) for x, n in (("stresses", 6), ("equivalent plastic strain", 1)))
    n = round(R[1]["okno_s"] / 1e-3)
    assert len(S) == len(E) == n and len({k[0] for k in S[0][1]}) == 5
    s = np.array([[v for _, v in sorted(b.items())] for _, b in S])
    sr = s[..., :3].mean(axis=2, keepdims=True)
    vm = np.sqrt(1.5 * (((s[..., :3] - sr) ** 2).sum(axis=2) + 2 * (s[..., 3:] ** 2).sum(axis=2)))
    pe = np.array([[v[0] for _, v in sorted(b.items())] for _, b in E])
    k = R[1]["kontrole"]["P1"]
    assert pe.min() >= 0 and R[1]["wyniki"]["PEEQ_max_punkty"] == pytest.approx(pe.max(), rel=1e-9)
    assert vm.max() <= RE * 1.001 and np.all(np.diff(pe, axis=0) >= -1e-9) and k["status"] == "PASS"
    assert k["vM_max_Pa"] == pytest.approx(vm.max(), rel=1e-9) and k["PEEQ_max_punkty"] == pytest.approx(pe.max(), rel=1e-9)
    assert np.all(vm[pe > 1e-5] >= 0) and (pe.max() == 0 or vm[pe > 1e-5].max(initial=RE) >= 0.98 * RE)


def test_P2_pole_plastyczne(R, D):
    """PEEQ ostatniej klatki z .frd na siatkę S4 po (x, z): maksimum i udział pola."""
    t, X, last, blok = (D["d"] / "dyn.frd").read_text(encoding="utf-8").splitlines(), {}, None, None
    n_pe = 0
    for ln in t:
        if ln.startswith("    2C"):
            blok = "X"
        elif ln.startswith(" -4"):
            blok = ln.split()[1]
            if blok == "PE":
                last, n_pe = {}, n_pe + 1
        elif ln.startswith(" -3"):
            blok = None
        elif ln.startswith(" -1") and blok == "X":
            X[int(ln[3:13])] = (float(ln[13:25]), float(ln[37:49]))
        elif ln.startswith(" -1") and blok == "PE":
            last[int(ln[3:13])] = float(ln[13:25])
    m = np.zeros(len(D["nr"]))
    for n, v in last.items():
        j = int(np.argmin((D["X"][:, 0] - X[n][0]) ** 2 + (D["X"][:, 2] - X[n][1]) ** 2))
        m[j] = max(m[j], v)
    k = R[1]["kontrole"]["P2"]
    assert n_pe == round(R[1]["okno_s"] / 1e-3) == k["n_klatek"] and k["status"] == "PASS"
    assert k["PEEQ_max_wezly"] == pytest.approx(m.max(), rel=1e-9) and k["udzial_pola_plastycznego"] == pytest.approx(D["w"][m > 1e-4].sum() / 0.7, abs=0.005)


def test_P2_ostatnia_klatka(R, D, tmp_path):
    """Kopia dyn.frd z PEEQ jednego węzła podmienionym w pierwszej (0,05) i ostatniej klatce (0,01): wynik ma pochodzić z ostatniej."""
    from arcflash import k15_6c as m
    L = (D["d"] / "dyn.frd").read_text(encoding="utf-8").splitlines()
    pocz = [i for i, s in enumerate(L) if s.startswith(" -4  PE ")]
    assert len(pocz) == round(R[1]["okno_s"] / 1e-3)
    for i, v in ((pocz[0], 0.05), (pocz[-1], 0.01)):
        j = next(j for j in range(i, len(L)) if L[j].startswith(" -1"))
        L[j] = L[j][:13] + f"{v:12.5E}" + L[j][25:]
    (tmp_path / "a.frd").write_text("\n".join(L) + "\n", encoding="utf-8")
    r = m.ocena_P2(tmp_path / "a.frd", D["d"] / "fea.inp", {n: 1.0 for n in D["nr"]}, len(pocz), 1e-4)
    assert r["status"] == "PASS" and r["PEEQ_max_wezly"] == pytest.approx(max(0.01, R[1]["wyniki"]["PEEQ_max_wezly"]), rel=1e-6)


def test_M_i_R1(R):
    k = R[1]["kontrole"]
    u = _bloki(R[0] / "ccx/m1/m1.dat", ("displacements", "PUNKT"), 3)[-1][1]
    assert abs(next(iter(u.values()))[1] / 0.0168406 - 1) <= 0.02 and abs(k["M2"]["f1_Hz"] / 35.131 - 1) <= 0.03
    assert k["M1"]["status"] == k["M2"]["status"] == k["R1"]["status"] == "PASS"


def test_T46_eksport(R):
    s = (R[0] / "scena/przebieg.pvd").read_text(encoding="utf-8")
    t = [float(x) for x in re.findall(r'timestep="([^"]+)"', s)]
    f = re.findall(r'file="([^"]+)"', s)
    n = round(R[1]["okno_s"] / 1e-3)
    assert len(t) == n and np.allclose(t, 1e-3 * np.arange(1, n + 1), atol=1e-9) and all((R[0] / "scena" / x).is_file() for x in f) and len(set(f)) == n
    k = R[1]["kontrole"]
    assert k["T46"]["status"] == "PASS" and k["T46"]["e_konwersji_skali_u"] <= 1e-3 and "PEEQ" in k["T46_eksport"]["tablice"]


def test_X(R):
    k = R[1]["kontrole"]
    assert {x: k[x]["kody"][0] for x in X_KODY} == X_KODY and all(not k[x]["pliki"] and not k[x]["ccx_uruchomiony"] for x in X_KODY)
    assert k["X3"]["kompletnosc"]["kod"] == "E_URWANY" and k["X3"]["u_max_okna"]["status"] == "BLOCKED" and k["X3"]["status"] == "PASS"


def test_werdykty(R):
    r = R[1]
    assert r["T13"] == r["T45"] == r["T46"] == r["X"] == "PASS" and "nie walidacja" in r["etykieta"] and (R[0] / "K15_6c.png").stat().st_size > 20000


def test_ocena_powtorzona(R):
    """Ocena zapisanego przebiegu od nowa (bez CalculiX i konwersji) daje te same kontrole i wyniki."""
    from arcflash import k15_6c as m
    k = {n: R[1]["kontrole"][n] for n in ("P1", "P2", "O5", "T45")}
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        kk, _ = m.zloz(ROOT, R[1]["ocena_run"], Path(td))
        o = m.ocen(R[0], ROOT, kk, json.loads((R[0] / "wywolania_ccx.json").read_text(encoding="utf-8")), konwertuj=False)
    nowe = json.loads(json.dumps({n: o["K"][n] for n in k}))
    assert nowe == k and json.loads(json.dumps(m.wyniki(kk, o))) == R[1]["wyniki"]


def test_funkcje_na_danych_blednych(tmp_path):
    from arcflash import k15_6c as m

    def dat(s2, pe2, pe1=0.0):
        w = []
        for t, s, p in ((1e-3, 1e8, pe1), (2e-3, s2, pe2)):
            w += [f" stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz) for set KONTROLA and time  {t:.7E}", "", f"  7   1  {s:.6E} 0. 0. 0. 0. 0. _shell_0000000007",
                  "", f" equivalent plastic strain (elem, integ.pnt.,pe)for set KONTROLA and time  {t:.7E}", "", f"  7   1  {p:.6E}", ""]
        f = tmp_path / "a.dat"
        f.write_text("\n".join(w), encoding="utf-8")
        return m.ocena_P1(f, RE, 2, 1)["status"]
    assert dat(2.35e8, 1e-3) == "PASS" and dat(2.36e8, 1e-3) == "FAIL" and dat(2e8, -1e-3) == "FAIL"
    assert m.kontrola_dlugosci(np.arange(1001) * 1e-5, 0.01, 5e-6)["dlugosc"] == "FAIL"
    assert dat(2e8, 2e-3, 2e-3) == "PASS" and dat(2e8, 1e-3, 2e-3) == "FAIL"      # odkształcenie plastyczne nie maleje
    t = np.arange(1001) * 1e-5
    assert [m.kontrola_dlugosci(x, 0.01, 1e-5)["dlugosc"] for x in (t, t[:-1], np.append(t[:-1], 0.0101))] == ["PASS", "FAIL", "FAIL"]
    with pytest.raises(m.K156cError):
        m.deck_plastyczny("*STEP, NLGEOM\n", {0: 1}, 10)
    r = {"T45": "PASS", "S1": "PASS", "X1": "PASS", "X2": "PASS", "X3": "FAIL", "T13": "PASS", "O1": "PASS"}
    K = {n: {"status": r.get(n, "PASS")} for n in ("T45", "S1", "X1", "X2", "X3", "T13", "O1", "T46", "M1", "M2", "R1", "O5", "P1", "P2", "S2", "S3")}
    assert set(m.werdykty(K).values()) == {"FAIL"}
    K["X3"]["status"], K["P1"]["status"] = "PASS", "FAIL"
    assert m.werdykty(K) == {"X": "PASS", "T45": "PASS", "T13": "PASS", "T46": "FAIL"}
