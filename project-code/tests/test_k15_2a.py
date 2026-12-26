"""K15.2a (B2, część 1) — karta demo V3, geometria OCC, T36. Kryteria: raporty/K15_2a_specyfikacja.md (K1–K8, X1–X7).
Odczyt niezależny: test sam liczy SHA, sam liczy wzorzec V i pól z liczb karty (§3), sam parsuje MSH 2.2 eksportu i sam czyta STEP
w nowej sesji Gmsh, sam liczy transformację Rz(90°) + t, sam sprawdza położenia (§2) i puste katalogi eksportu przypadków błędnych.
Grupy, regiony i normalne przepisane ze spec. §2–§3 (nie importuje kodu przebiegu). Brak przebiegu → pytest.fail."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
KARTA = "zrodla/karty_V3/DEMO-V3.json"
NIST = "zrodla/karty_V3/NIST-2-19.json"
SPEC = "raporty/K15_2a_specyfikacja.md"
# spec. §2 — grupy i ich objętości
GRUPY = {"przedzial_wylacznika": ["otwor_przegrody_wyl", "sciany_wyl"],
         "przedzial_luku": ["otwor_przegrody_luk", "klapa_luk", "panel_y_max", "sciany_luk"],
         "otoczenie": ["klapa_otoczenie", "sciany_otoczenia"]}
# spec. §3 — normalne na zewnątrz bryły
NORMALNE = {"panel_y_max": [0, 1, 0], "klapa_luk": [0, 0, 1], "klapa_otoczenie": [0, 0, -1], "otwor_przegrody_wyl": [0, 1, 0],
            "otwor_przegrody_luk": [0, -1, 0]}
PARY = [("otwor_przegrody_wyl", "otwor_przegrody_luk"), ("klapa_luk", "klapa_otoczenie")]
LIMIT_V, LIMIT_A, TOL_N, TOL_UM = 1e-3, 1e-3, 1e-9, 1e-6
X_KODY = {"X1": "E_JEDNOSTKA", "X2": "E_OS_ZAWIASU", "X3": "E_OS_ZAWIASU", "X4": "E_NAZWA", "X5": "E_GEOMETRIA", "X6": "E_POCHODZENIE",
          "X7": "E_ZRODLO"}
T_SYN = np.array([0.1, 0.0, 0.0])


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _karta() -> dict:
    return json.loads((ROOT / KARTA).read_text(encoding="utf-8"))


def _wymiary(k: dict) -> dict:
    """Spec. §2–§3 z liczb karty: regiony (lo, hi) i płaty (prostokąt, pole)."""
    p = k["pola"]
    W, L, H = p["geometria.zewnetrzne_m"]["wartosc"]
    yp = p["przedzialy"]["wartosc"]["przegroda_y_m"]
    ot = p["otoczenie"]["wartosc"]
    o, b = np.array([ot["x_od_m"], ot["y_od_m"], ot["z_od_m"]]), ot["bok_m"]
    reg = {"przedzial_wylacznika": (np.array([0, 0, 0.0]), np.array([W, yp, H])), "przedzial_luku": (np.array([0, yp, 0.0]), np.array([W, L, H])),
           "otoczenie": (o, o + b)}
    op = p["otwor_przegrody"]["wartosc"]
    kl = p["klapa"]["wartosc"]
    pn = p["panel"]["wartosc"]
    A = {"otwor_przegrody_wyl": op["bok_m"] ** 2, "otwor_przegrody_luk": op["bok_m"] ** 2, "klapa_luk": kl["b_m"] * kl["L_m"],
         "klapa_otoczenie": kl["b_m"] * kl["L_m"], "panel_y_max": (pn["x_do_m"] - pn["x_od_m"]) * (pn["z_do_m"] - pn["z_od_m"])}
    return {"W": W, "L": L, "H": H, "yp": yp, "reg": reg, "A": A, "kl": kl, "pn": pn, "V": {n: float(np.prod(hi - lo)) for n, (lo, hi) in reg.items()}}


def _msh(path: Path) -> dict:
    """Własny parser MSH 2.2 (nazwy fizyczne, węzły, trójkąty)."""
    L = Path(path).read_text(encoding="utf-8").splitlines()
    i, names, nodes, tri = 0, {}, {}, []
    while i < len(L):
        s = L[i].strip()
        if s == "$PhysicalNames":
            n = int(L[i + 1])
            for ln in L[i + 2:i + 2 + n]:
                d, t, nm = ln.split(maxsplit=2)
                names[(int(d), int(t))] = nm.strip('"')
            i += n + 2
        elif s == "$Nodes":
            n = int(L[i + 1])
            for ln in L[i + 2:i + 2 + n]:
                w = ln.split()
                nodes[int(w[0])] = [float(v) for v in w[1:4]]
            i += n + 2
        elif s == "$Elements":
            n = int(L[i + 1])
            for ln in L[i + 2:i + 2 + n]:
                w = [int(v) for v in ln.split()]
                if w[1] == 2:
                    tri.append((w[3], w[3 + w[2]:6 + w[2]]))
            i += n + 2
        else:
            i += 1
    return {"names": names, "nodes": nodes, "tri": tri}


def _regiony(m: dict) -> dict:
    """V z dywergencji, zamkniętość, obwiednia każdej objętości; pole i normalna każdej grupy (zwrot na zewnątrz od środka węzłów)."""
    tag = {n: t for (d, t), n in m["names"].items() if d == 2}
    out = {}
    for rn, gs in GRUPY.items():
        T = [(g, v) for g in gs for (ph, v) in m["tri"] if ph == tag[g]]
        P = {u for _, v in T for u in v}
        c0 = np.mean([m["nodes"][u] for u in P], axis=0)
        V, kr, gr = 0.0, {}, {g: [0.0, np.zeros(3)] for g in gs}
        for g, v in T:
            a, b, c = (np.array(m["nodes"][u]) for u in v)
            cr = np.cross(b - a, c - a)
            tc = (a + b + c) / 3
            if np.dot(cr, tc - c0) < 0:
                cr = -cr
            V += np.dot(tc, cr) / 6
            gr[g][0] += np.linalg.norm(cr) / 2
            gr[g][1] += cr
            for e in ((v[0], v[1]), (v[1], v[2]), (v[2], v[0])):
                kr[tuple(sorted(e))] = kr.get(tuple(sorted(e)), 0) + 1
        X = np.array([m["nodes"][u] for u in P])
        out[rn] = {"V": V, "zamkniety": all(x == 2 for x in kr.values()), "bb": np.concatenate([X.min(0), X.max(0)]),
                   "grupy": {g: {"A": a, "n": s / np.linalg.norm(s)} for g, (a, s) in gr.items()}}
    return out


@pytest.fixture(scope="module")
def R(k152a_run):
    return k152a_run


@pytest.fixture(scope="module")
def M(R):
    out, r = R
    return _regiony(_msh(out / r["eksport"]["msh"]))


def test_wejscia_i_spec(R):
    _, r = R
    k = _karta()
    assert r["wejscia_sha256"] == {KARTA: _sha(ROOT / KARTA), NIST: _sha(ROOT / NIST)}
    assert r["spec"]["sha256"] == _sha(ROOT / SPEC)
    assert k["zrodlo"]["sha256"] == _sha(ROOT / NIST)


def test_eksport_sha(R):
    out, r = R
    for n, rel in (("step", r["eksport"]["step"]), ("msh", r["eksport"]["msh"]), ("mapa", r["eksport"]["mapa"])):
        assert r["eksport"]["sha256"][n] == _sha(out / rel)


def test_K1_pochodzenie(R):
    _, r = R
    k = _karta()
    nist = json.loads((ROOT / NIST).read_text(encoding="utf-8"))["pola"]
    for n in ("geometria.zewnetrzne_m", "p0", "T0"):
        assert k["pola"][n] == nist[n], n
    assert set(k["zrodlo"]["pola_dosłownie"]) == {"geometria.zewnetrzne_m", "p0", "T0"}
    for n, p in k["pola"].items():
        e = p["pochodzenie"]["etykieta"]
        assert e in ("publikacja podaje", "wybór agenta"), n
        if e == "wybór agenta":
            assert p["pochodzenie"]["uzasadnienie"].strip() and p["pochodzenie"]["wplyw"].strip(), n
    assert r["kontrole"]["K1"]["status"] == "PASS"
    assert r["kontrole"]["K1"]["etykiety"] == {"publikacja podaje": 3, "wybór agenta": 8}


def test_K2_V_MSH_wlasny_parser(R, M):
    _, r = R
    wz = _wymiary(_karta())
    for rn, v in M.items():
        assert v["zamkniety"], rn
        assert abs(v["V"] / wz["V"][rn] - 1) <= LIMIT_V, rn
        assert abs(r["kontrole"]["K2"]["objetosci"][rn]["MSH_m3"] / v["V"] - 1) <= 1e-9, rn
        assert abs(r["kontrole"]["K2"]["objetosci"][rn]["wzorzec_m3"] / wz["V"][rn] - 1) <= 1e-12, rn
    assert r["kontrole"]["K2"]["status"] == "PASS"


def test_K2_V_STEP_nowa_sesja(R):
    import gmsh
    out, r = R
    wz = _wymiary(_karta())
    gmsh.initialize(["-noenv"])
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("test_k152a")
        gmsh.model.occ.importShapes(str(out / r["eksport"]["step"]))
        gmsh.model.occ.synchronize()
        vols = gmsh.model.getEntities(3)
        assert len(vols) == 3
        for rn, (lo, hi) in wz["reg"].items():
            m = [v for _, v in vols if np.max(np.abs(np.array(gmsh.model.getBoundingBox(3, v)) - np.concatenate([lo, hi]))) <= 1e-6]
            assert len(m) == 1, rn
            V = gmsh.model.occ.getMass(3, m[0])
            assert abs(V / wz["V"][rn] - 1) <= LIMIT_V, rn
            assert abs(r["kontrole"]["K2"]["objetosci"][rn]["STEP_m3"] / V - 1) <= 1e-9, rn
    finally:
        gmsh.finalize()


def test_K3_pola_i_normalne(R, M):
    _, r = R
    wz = _wymiary(_karta())
    for g, n in NORMALNE.items():
        rn = next(x for x, gs in GRUPY.items() if g in gs)
        e = M[rn]["grupy"][g]
        assert abs(e["A"] / wz["A"][g] - 1) <= LIMIT_A, g
        assert float(np.dot(e["n"], n)) >= 1 - TOL_N, g
        k3 = r["kontrole"]["K3"]["platy"][g]
        assert k3["e_STEP"] <= LIMIT_A and k3["e_MSH"] <= LIMIT_A and k3["cos"] >= 1 - TOL_N, g
    assert r["kontrole"]["K3"]["status"] == "PASS"


def test_K4_nazwy_i_pary(R, M):
    out, r = R
    m = _msh(out / r["eksport"]["msh"])
    nazwy = list(m["names"].values())
    assert len(nazwy) == len(set(nazwy))
    assert sorted(n for (d, _), n in m["names"].items() if d == 2) == sorted(g for gs in GRUPY.values() for g in gs)
    assert sorted(n for (d, _), n in m["names"].items() if d == 3) == sorted(GRUPY)
    for a, b in PARY:
        ra = next(x for x, gs in GRUPY.items() if a in gs)
        rb = next(x for x, gs in GRUPY.items() if b in gs)
        assert ra != rb
        ea, eb = M[ra]["grupy"][a], M[rb]["grupy"][b]
        assert abs(ea["A"] - eb["A"]) / max(ea["A"], eb["A"]) <= 1e-12
        assert float(np.dot(ea["n"], eb["n"])) <= -1 + 1e-12
    k4 = r["kontrole"]["K4"]
    assert k4["status"] == "PASS" and k4["powtorzone"] == [] and k4["grupa_w_jednej_objetosci"]
    assert {g: rn for rn, gs in GRUPY.items() for g in gs} == k4["wlasciciel"]


def test_K5_transformacja(R):
    out, r = R
    wz = _wymiary(_karta())
    Ms = _regiony(_msh(out / "syntetyczny" / Path(r["eksport"]["msh"]).name))
    for rn, (lo, hi) in wz["reg"].items():
        assert np.max(np.abs(Ms[rn]["bb"] - np.concatenate([lo + T_SYN, hi + T_SYN]))) <= TOL_UM, rn
        assert abs(Ms[rn]["V"] / wz["V"][rn] - 1) <= LIMIT_V, rn
    k = _karta()
    kl, s = k["pola"]["klapa"]["wartosc"], k["pola"]["sondy"]["wartosc"]
    oz = kl["os_zawiasu"]
    lok = {"os_zawiasu_p0": oz["punkt_m"], "os_zawiasu_p1": list(np.array(oz["punkt_m"]) + oz["dlugosc_m"] * np.array(oz["kierunek"])),
           **{n: v["punkt_m"] for n, v in s.items()}}
    b = r["kontrole"]["K5"]["b_punkty_Rz90"]
    for n, p in lok.items():
        x, y, z = p
        assert np.max(np.abs(np.array(b[n]["lokalny_m"]) - p)) <= 1e-12, n
        assert np.max(np.abs(np.array(b[n]["macierz_m"]) - [-y + 0.1, x, z])) <= TOL_UM, n
    assert len([n for n in b if n.startswith("panel_naroze_")]) == 4
    assert r["kontrole"]["K5"]["status"] == "PASS" and r["kontrole"]["K5"]["max_odchylka_m"] <= TOL_UM


def test_K6_polozenia(R):
    _, r = R
    wz = _wymiary(_karta())
    W, L, H, yp = wz["W"], wz["L"], wz["H"], wz["yp"]
    s = {n: np.array(v["punkt_m"]) for n, v in _karta()["pola"]["sondy"]["wartosc"].items()}
    assert abs(s["S1_wyl"][0]) <= TOL_UM and 0 < s["S1_wyl"][1] < yp and 0 < s["S1_wyl"][2] < H
    assert abs(s["S2_luk"][0]) <= TOL_UM and yp < s["S2_luk"][1] < L and 0 < s["S2_luk"][2] < H
    pn = wz["pn"]
    assert abs(s["S3_panel"][1] - L) <= TOL_UM and pn["x_od_m"] < s["S3_panel"][0] < pn["x_do_m"] and pn["z_od_m"] < s["S3_panel"][2] < pn["z_do_m"]
    lo, hi = wz["reg"]["otoczenie"]
    assert np.all(s["S4_otoczenie"] > lo) and np.all(s["S4_otoczenie"] < hi)
    kl = wz["kl"]
    cx, cy = kl["srodek_xy_m"]
    oz = kl["os_zawiasu"]
    p0 = np.array(oz["punkt_m"])
    p1 = p0 + oz["dlugosc_m"] * np.array(oz["kierunek"])
    przod = (np.array([cx - kl["b_m"] / 2, cy - kl["L_m"] / 2, H]), np.array([cx + kl["b_m"] / 2, cy - kl["L_m"] / 2, H]))
    assert np.max(np.abs(p0 - przod[0])) <= TOL_UM and np.max(np.abs(p1 - przod[1])) <= TOL_UM
    assert yp < cy - kl["L_m"] / 2 and cy + kl["L_m"] / 2 < L and abs(kl["z_m"] - H) <= TOL_UM
    assert abs(pn["y_m"] - L) <= TOL_UM and 0 < pn["x_od_m"] < pn["x_do_m"] < W and 0 < pn["z_od_m"] < pn["z_do_m"] < H
    assert abs(lo[2] - H) <= TOL_UM
    k6 = r["kontrole"]["K6"]
    assert k6["status"] == "PASS" and all(v["encja_karty"] == v["encja_z_polozenia"] for v in k6["sondy"].values())


def test_K7_wplyw(R):
    _, r = R
    wz = _wymiary(_karta())
    L, yp = wz["L"], wz["yp"]
    for x in (79.0, 79.25, 80.0):
        w = r["kontrole"]["K7"]["dlugosc"][f"{x:g} in"]
        assert abs(w["dV_calosc"] - (x * 0.0254 / L - 1)) <= 1e-12 and abs(w["dV_luk"] - ((x * 0.0254 - yp) / (L - yp) - 1)) <= 1e-12
    W, H, t = wz["W"], wz["H"], 0.0025
    assert abs(r["kontrole"]["K7"]["scianka_2_5mm"]["dV_calosc"] - ((W - 2 * t) * (L - 2 * t) * (H - 2 * t) / (W * L * H) - 1)) <= 1e-12


def test_X_odmowy_bez_eksportu(R):
    out, r = R
    X = r["X"]["przypadki"]
    assert sorted(X) == sorted(X_KODY)
    for x, kod in X_KODY.items():
        assert X[x]["kod"] == kod, x
        d = out / "bledne" / f"{x}_eksport"
        assert d.is_dir() and not any(d.iterdir()), x
        assert X[x]["karta_sha256"] == _sha(out / "bledne" / f"{x}_karta.json"), x
    kb = {x: json.loads((out / "bledne" / f"{x}_karta.json").read_text(encoding="utf-8"))["pola"] for x in X_KODY}
    assert "b" in kb["X1"]["klapa"]["wartosc"] and "b_m" not in kb["X1"]["klapa"]["wartosc"]
    assert "os_zawiasu" not in kb["X2"]["klapa"]["wartosc"]
    assert kb["X4"]["panel"]["wartosc"]["nazwa"] == "klapa_luk"
    assert kb["X7"]["geometria.zewnetrzne_m"] != _karta()["pola"]["geometria.zewnetrzne_m"]
    assert r["X"]["status"] == "PASS" and r["X"]["n_zgodnych"] == 7


def test_K8_widok(R):
    out, r = R
    k8 = r["kontrole"]["K8"]
    assert k8["status"] == "ZAPIS" and k8["sha256"] == _sha(out / k8["plik"])


def test_T36(R):
    _, r = R
    ok = all(r["kontrole"][c]["status"] == "PASS" for c in ("K1", "K2", "K3", "K4", "K5", "K6")) and r["X"]["status"] == "PASS"
    assert ok and r["T36"] == "PASS"
