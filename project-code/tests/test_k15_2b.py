"""K15.2b (B2, część 2) — siatki CFD i FEA V3 z mesh_id: T02, T37. Kryteria: raporty/K15_2b_specyfikacja.md (K1–K8, D1–D4).
Odczyt niezależny: test sam czyta polyMesh (points, faces, owner, boundary, cellZones), pola 0/V i 0/C, log.checkMesh i INP, sam liczy
objętości stref, pola, normalne i zwrot ścian brzegowych, mesh_id (wzór M04: sha256 skrótów plików polyMesh, 16 znaków) i wzorzec
z liczb karty. Listy encji i normalne przepisane ze spec. K15.2a §2–§3. Brak przebiegu → pytest.fail."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
KARTA = "zrodla/karty_V3/DEMO-V3.json"
SIATKI = "inputs/przypadki/V3-DEMO/siatki.json"
SPEC = "raporty/K15_2b_specyfikacja.md"
STREFY = ["otoczenie", "przedzial_luku", "przedzial_wylacznika"]
PATCHE = ["klapa_luk", "klapa_otoczenie", "otwor_przegrody_luk", "otwor_przegrody_wyl", "panel_y_max", "sciany_luk", "sciany_otoczenia", "sciany_wyl"]
NORMALNE = {"panel_y_max": [0, 1, 0], "klapa_luk": [0, 0, 1], "klapa_otoczenie": [0, 0, -1], "otwor_przegrody_wyl": [0, 1, 0],
            "otwor_przegrody_luk": [0, -1, 0]}
PARY = [("otwor_przegrody_wyl", "otwor_przegrody_luk"), ("klapa_luk", "klapa_otoczenie")]
D_KODY = {"D1": {"E_BRAK_ENCJI", "E_POKRYCIE"}, "D2": {"E_MESH_ID"}, "D3": {"E_SIEROTA", "E_BRAK_ENCJI"}, "D4": {"E_ORIENTACJA"}}
LIMIT = 0.01
PLIKI_PM = ("points", "faces", "owner", "neighbour", "boundary", "cellZones")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _bez_naglowka(p: Path) -> str:
    s = p.read_text(encoding="utf-8")
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.S)
    s = re.sub(r"//[^\n]*", "", s)
    return s[s.index("}", s.index("FoamFile")) + 1:]


def _lista(s: str, wzor: str):
    m = re.search(r"(\d+)\s*\(", s)
    return int(m.group(1)), re.findall(wzor, s[m.end():])


def _pm(case: Path) -> dict:
    pm = case / "constant" / "polyMesh"
    n, v = _lista(_bez_naglowka(pm / "points"), r"\(\s*([^()\s]+)\s+([^()\s]+)\s+([^()\s]+)\s*\)")
    P = np.array(v, float)
    assert len(P) == n
    n, v = _lista(_bez_naglowka(pm / "faces"), r"\d+\s*\(([^()]*)\)")
    F = [np.array(x.split(), int) for x in v]
    assert len(F) == n
    s = _bez_naglowka(pm / "owner")
    m = re.search(r"(\d+)\s*\(", s)
    own = np.array(s[m.end():s.index(")", m.end())].split(), int)
    B = {m.group(1): {kk: int(vv) for kk, vv in re.findall(r"(nFaces|startFace)\s+(\d+);", m.group(2))}
         for m in re.finditer(r"(\w+)\s*\{([^{}]*)\}", _bez_naglowka(pm / "boundary")) if "nFaces" in m.group(2)}
    Z = {}
    s = _bez_naglowka(pm / "cellZones")
    for m in re.finditer(r"(\w+)\s*\{\s*type\s+cellZone\s*;\s*cellLabels\s+List<label>\s*(\d+)\s*\(([^)]*)\)", s):
        Z[m.group(1)] = np.array(m.group(3).split(), int)
        assert Z[m.group(1)].size == int(m.group(2))
    return {"P": P, "F": F, "own": own, "B": B, "Z": Z}


def _pole_V(case: Path) -> np.ndarray:
    s = (case / "0" / "V").read_text(encoding="utf-8")
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(", s)
    return np.array(s[m.end():s.index(")", m.end())].split(), float)[:int(m.group(1))]


def _pole_C(case: Path) -> np.ndarray:
    s = (case / "0" / "C").read_text(encoding="utf-8")
    m = re.search(r"internalField\s+nonuniform\s+List<vector>\s*(\d+)\s*\(", s)
    return np.array(re.findall(r"\(\s*([^()\s]+)\s+([^()\s]+)\s+([^()\s]+)\s*\)", s[m.end():])[:int(m.group(1))], float)


def _sciany(P, F):
    S, c = [], []
    for f in F:
        X = P[f]
        acc = sum(np.cross(X[j] - X[0], X[j + 1] - X[0]) for j in range(1, len(f) - 1))
        S.append(0.5 * acc)
        c.append(X.mean(axis=0))
    return np.array(S), np.array(c)


def _inp(p: Path) -> dict:
    raw = p.read_bytes()
    nl = raw.index(b"\n")
    W, E, blok = {}, {}, None
    for ln in raw.decode("utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("**"):
            continue
        if s.startswith("*"):
            blok = s.split(",")[0].upper()
            continue
        w = [int(x) if blok != "*NODE" else x for x in s.split(",")] if blok in ("*NODE", "*ELEMENT") else None
        if blok == "*NODE":
            W[int(w[0])] = np.array([float(x) for x in w[1:4]])
        elif blok == "*ELEMENT":
            E[w[0]] = w[1:]
    return {"naglowek": raw[:nl].decode().split("= ", 1)[1].strip(), "tresc_sha": _sha(raw[nl + 1:]), "W": W, "E": E}


def _wzorzec() -> dict:
    p = json.loads((ROOT / KARTA).read_text(encoding="utf-8"))["pola"]
    W, L, H = p["geometria.zewnetrzne_m"]["wartosc"]
    yp = p["przedzialy"]["wartosc"]["przegroda_y_m"]
    b = p["otoczenie"]["wartosc"]["bok_m"]
    kl, op, pn = p["klapa"]["wartosc"], p["otwor_przegrody"]["wartosc"], p["panel"]["wartosc"]
    return {"V": {"przedzial_wylacznika": W * yp * H, "przedzial_luku": W * (L - yp) * H, "otoczenie": b ** 3},
            "A": {"klapa_luk": kl["b_m"] * kl["L_m"], "klapa_otoczenie": kl["b_m"] * kl["L_m"], "otwor_przegrody_wyl": op["bok_m"] ** 2,
                  "otwor_przegrody_luk": op["bok_m"] ** 2, "panel_y_max": (pn["x_do_m"] - pn["x_od_m"]) * (pn["z_do_m"] - pn["z_od_m"])},
            "panel_obwiednia": [pn["x_od_m"], pn["y_m"], pn["z_od_m"], pn["x_do_m"], pn["y_m"], pn["z_do_m"]]}


@pytest.fixture(scope="module")
def R(k152b_run):
    return k152b_run


@pytest.fixture(scope="module")
def PM(R):
    out, r = R
    case = out / r["CFD"]["case"]
    return {"case": case, **_pm(case), "V": _pole_V(case), "C": _pole_C(case)}


def test_K1_wejscia(R):
    _, r = R
    for rel in (KARTA, SIATKI, "zrodla/karty_V3/NIST-2-19.json", "tools/wsl/t37_siatki.sh"):
        assert r["wejscia_sha256"][rel] == _sha((ROOT / rel).read_bytes()), rel
    assert r["spec"]["sha256"] == _sha((ROOT / SPEC).read_bytes())
    idx = [json.loads(x) for x in (ROOT / "runs" / "INDEX.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(d["run_id"].startswith("K15.2a-") and d["status"].startswith("ODEBRANY") for d in idx)


def test_K2_T02_objetosci(R, PM):
    _, r = R
    wz = _wzorzec()
    assert sorted(PM["Z"]) == STREFY
    for n in STREFY:
        V = float(PM["V"][PM["Z"][n]].sum())
        assert abs(V / wz["V"][n] - 1) <= LIMIT, n
        k = r["kontrole"]["K2"]["strefy"][n]
        assert abs(k["suma_komorek_m3"] / V - 1) <= 1e-9 and k["n_komorek"] == PM["Z"][n].size, n
        assert k["e_checkMesh"] <= LIMIT, n
    assert r["kontrole"]["K2"]["status"] == "PASS"


def test_K3_T02_tagi_i_komorki(R, PM):
    _, r = R
    assert sorted(PM["B"]) == PATCHE
    n_cells = PM["V"].size
    licz = np.zeros(n_cells, int)
    for z in PM["Z"].values():
        licz[z] += 1
    assert np.all(licz == 1)
    log = (PM["case"] / "log.checkMesh").read_text(encoding="utf-8", errors="replace")
    assert "Mesh OK." in log and not re.search(r"^\s*\*\*\*", log, re.M) and "Failed" not in log
    assert r["kontrole"]["K3"]["status"] == "PASS" and r["kontrole"]["K3"]["n_komorek"] == n_cells


def test_K4_T37_pola_normalne_zwrot(R, PM):
    _, r = R
    wz = _wzorzec()
    for n in PATCHE:
        b = PM["B"][n]
        idx = np.arange(b["startFace"], b["startFace"] + b["nFaces"])
        S, c = _sciany(PM["P"], [PM["F"][i] for i in idx])
        out = np.einsum("ij,ij->i", c - PM["C"][PM["own"][idx]], S)
        assert np.all(out > 0), n
        A = np.linalg.norm(S, axis=1)
        if n in NORMALNE:
            assert abs(A.sum() / wz["A"][n] - 1) <= LIMIT, n
            assert np.all((S / A[:, None]) @ np.array(NORMALNE[n], float) >= 1 - 1e-9), n
        assert abs(r["kontrole"]["K4"]["pola"][n]["parser_m2"] / A.sum() - 1) <= 1e-9, n
    assert r["kontrole"]["K4"]["bledy_adaptera"] == [] and r["kontrole"]["K4"]["status"] == "PASS"


def test_K4_mesh_id_CFD(R, PM):
    _, r = R
    pm = PM["case"] / "constant" / "polyMesh"
    sk = "".join(f"{n}={_sha((pm / n).read_bytes()) if (pm / n).exists() else 'brak'};" for n in PLIKI_PM)
    mid = f"V3-DEMO:{json.loads((ROOT / SIATKI).read_text(encoding='utf-8'))['CFD']['id']}:{_sha(sk.encode())[:16]}"
    assert r["CFD"]["mesh_id"] == mid == r["kontrole"]["K4"]["mesh_id"]


def test_K5_pary_portow(R, PM):
    _, r = R
    for a, b in PARY:
        w = {}
        for n in (a, b):
            bb = PM["B"][n]
            S, _ = _sciany(PM["P"], PM["F"][bb["startFace"]:bb["startFace"] + bb["nFaces"]])
            w[n] = (np.linalg.norm(S, axis=1).sum(), S.sum(axis=0) / np.linalg.norm(S, axis=1).sum())
        assert abs(w[a][0] - w[b][0]) / max(w[a][0], w[b][0]) <= 1e-12
        assert float(np.dot(w[a][1], w[b][1])) <= -1 + 1e-12
        assert r["kontrole"]["K5"]["pary"][f"{a}/{b}"]["przyjeta"]


def test_K6_T37_FEA(R):
    out, r = R
    wz = _wzorzec()
    d = {k: _inp(out / "FEA" / f"{k}.inp") for k in ("FEA_R", "FEA_B")}
    sid = json.loads((ROOT / SIATKI).read_text(encoding="utf-8"))["FEA"]["id"]
    for k, x in d.items():
        assert x["naglowek"] == f"V3-DEMO:{sid}:{x['tresc_sha'][:16]}" == r["kontrole"]["K6"][k]["mesh_id"], k
        S = np.array([0.5 * (np.cross(x["W"][e[1]] - x["W"][e[0]], x["W"][e[2]] - x["W"][e[0]])
                             + np.cross(x["W"][e[2]] - x["W"][e[0]], x["W"][e[3]] - x["W"][e[0]])) for e in x["E"].values()])
        A = np.linalg.norm(S, axis=1)
        assert abs(A.sum() / wz["A"]["panel_y_max"] - 1) <= LIMIT, k
        assert np.all(S[:, 1] / A >= 1 - 1e-9), k
        assert r["kontrole"]["K6"][k]["bledy"] == []
    wR = sorted(tuple(v) for v in d["FEA_R"]["W"].values())
    wB = sorted(tuple(v) for v in d["FEA_B"]["W"].values())
    assert np.max(np.abs(np.array(wR) - np.array(wB))) <= 1e-12
    assert set(d["FEA_R"]["W"]) != set(d["FEA_B"]["W"]) and len(d["FEA_B"]["E"]) == len(d["FEA_R"]["E"])
    assert d["FEA_R"]["naglowek"] != d["FEA_B"]["naglowek"]
    assert r["kontrole"]["K6"]["status"] == "PASS"


def test_K7_para_panelu(R, PM):
    out, r = R
    wz = _wzorzec()
    para = json.loads((out / "przekazanie" / "para.json").read_text(encoding="utf-8"))
    assert para["CFD"]["mesh_id"] == r["CFD"]["mesh_id"] and para["FEA"]["mesh_id"] == r["kontrole"]["K6"]["FEA_B"]["mesh_id"]
    b = PM["B"]["panel_y_max"]
    pts = PM["P"][np.unique(np.concatenate(PM["F"][b["startFace"]:b["startFace"] + b["nFaces"]]))]
    fb = _inp(out / "FEA" / "FEA_B.inp")
    pf = np.array(list(fb["W"].values()))
    for X in (pts, pf):
        assert np.max(np.abs(np.concatenate([X.min(0), X.max(0)]) - wz["panel_obwiednia"])) <= 1e-6
    assert r["kontrole"]["K7"]["przyjeta"] and sorted(p.name for p in (out / "przekazanie").iterdir()) == ["para.json"]


def test_D_przypadki_bledne(R):
    out, r = R
    D = r["D"]["przypadki"]
    assert sorted(D) == sorted(D_KODY)
    for x, kody in D_KODY.items():
        assert kody <= set(D[x]["kody"]) and D[x]["odrzucony"], x
    assert "przedzial_luku" not in (out / "bledne/D1_bez_strefy/case/constant/polyMesh/cellZones").read_text(encoding="utf-8")
    assert "klapa_luk_x" in (out / "bledne/D3_przemianowany_patch/case/constant/polyMesh/boundary").read_text(encoding="utf-8")
    m2 = json.loads((out / "bledne/D2_stary_mesh_id/mapa_FEA.json").read_text(encoding="utf-8"))
    assert m2["encje"]["panel_y_max"]["mesh_id"] == r["kontrole"]["K6"]["FEA_R"]["mesh_id"] != m2["mesh_id"]
    d4 = _inp(out / "bledne/D4_odwrocony_element/FEA_B.inp")
    assert d4["naglowek"].endswith(d4["tresc_sha"][:16])
    assert not list(out.glob("bledne/**/para.json"))
    assert r["D"]["status"] == "PASS" and r["D"]["n_zgodnych"] == 4


def test_K8_widok(R):
    out, r = R
    assert r["kontrole"]["K8"]["sha256"] == _sha((out / r["kontrole"]["K8"]["plik"]).read_bytes())


def test_T02_T37(R):
    _, r = R
    k = r["kontrole"]
    assert r["T02"] == ("PASS" if k["K2"]["status"] == k["K3"]["status"] == "PASS" else "FAIL") == "PASS"
    assert r["T37"] == "PASS" and all(k[c]["status"] == "PASS" for c in ("K4", "K5", "K6", "K7")) and r["D"]["status"] == "PASS"
