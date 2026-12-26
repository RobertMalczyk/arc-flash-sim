"""K05.3 — T02 Geometria i grupy + T37 Mesh Manager (M04; F02, F08) + U6 w T18.
Kryteria: raporty/K05_3_specyfikacja.md. Wzorzec czytany wyłącznie tutaj: tests/fixtures/T02_T37_wzorzec.json (rachunek ręczny).
Testy przeliczają encje z plików na dysku własnymi parserami (polyMesh, INP, MSH, logi OpenFOAM), niezależnie od arcflash/encje.py."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from arcflash.manifest import sha256_file

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/T02_T37_wzorzec.json").read_text(encoding="utf-8"))
W2, W37 = WZ["T02"], WZ["T37"]
IDS = W2["siatki"]


def rel(a, b):
    return abs(a - b) / abs(b)


# ---------------- niezależne parsery (test) ----------------
def _body(p: Path) -> str:
    s = re.sub(r"//[^\n]*", "", p.read_text(encoding="utf-8"))
    return s[s.index("}", s.index("FoamFile")) + 1:]


def _points(case):
    s = _body(case / "constant/polyMesh/points")
    n = int(re.search(r"(\d+)\s*\(", s).group(1))
    v = np.array(re.findall(r"\(([-0-9.eE+]+) ([-0-9.eE+]+) ([-0-9.eE+]+)\)", s), float)
    assert len(v) == n
    return v


def _faces(case):
    s = _body(case / "constant/polyMesh/faces")
    return [list(map(int, b.split())) for b in re.findall(r"\d+\(([\d ]+)\)", s)]


def _labels(p: Path):
    s = _body(p)
    m = re.search(r"(\d+)\s*\((.*?)\)", s, re.S)
    return np.array(m.group(2).split(), dtype=np.int64)


def _boundary(case):
    s = _body(case / "constant/polyMesh/boundary")
    return {m.group(1): (int(re.search(r"startFace\s+(\d+)", m.group(2)).group(1)), int(re.search(r"nFaces\s+(\d+)", m.group(2)).group(1)))
            for m in re.finditer(r"(\w+)\s*\{([^{}]*)\}", s) if "nFaces" in m.group(2)}


def _zones(case):
    p = case / "constant/polyMesh/cellZones"
    s = _body(p)
    return {m.group(1): np.array(m.group(3).split(), dtype=np.int64)
            for m in re.finditer(r"(\w+)\s*\{\s*type\s+cellZone;\s*cellLabels\s+List<label>\s*(\d+)\s*\((.*?)\)", s, re.S)}


def _field(p: Path, vec=False):
    s = p.read_text(encoding="utf-8")
    m = re.search(r"internalField\s+nonuniform\s+List<\w+>\s*(\d+)\s*\((.*?)\n\)\s*;", s, re.S)
    if vec:
        return np.array(re.findall(r"\(([-0-9.eE+]+) ([-0-9.eE+]+) ([-0-9.eE+]+)\)", m.group(2)), float)
    return np.array(m.group(2).split(), float)


def _patch_geom(case, name):
    P, F, b = _points(case), _faces(case), _boundary(case)
    st, n = b[name]
    S, c = [], []
    for f in F[st:st + n]:
        X = P[f]
        S.append(0.5 * sum(np.cross(X[i] - X[0], X[i + 1] - X[0]) for i in range(1, len(X) - 1)))
        c.append(X.mean(axis=0))
    return np.array(S), np.array(c), np.arange(st, st + n), sorted({v for f in F[st:st + n] for v in f})


def _checkmesh(case):
    s = (case / "log.checkMesh").read_text(encoding="utf-8")
    pt = {m.group(1): (int(m.group(2)), int(m.group(3))) for m in re.finditer(r"^\s+(\w+)\s+(\d+)\s+(\d+)\s+ok", s, re.M)}
    cz = {m.group(1): (int(m.group(2)), float(m.group(3))) for m in re.finditer(r"^\s+(\w+)\s+(\d+)\s+\d+\s+([0-9.eE+\-]+)\s+\(", s, re.M)}
    return s, pt, cz


def _pint_area(case, name):
    s = (case / f"log.patchIntegrate_{name}").read_text(encoding="utf-8")
    return int(re.search(r"total faces\s*=\s*(\d+)", s).group(1)), float(re.search(r"total area\s*=\s*([0-9.eE+\-]+)", s).group(1))


def _msh_n3d(msh: Path):
    s = msh.read_text(encoding="utf-8")
    blk = s[s.index("$Elements"):s.index("$EndElements")].splitlines()[2:]
    return sum(1 for ln in blk if ln.split()[1] in ("4", "5", "6", "7"))


def _inp(p: Path):
    raw = p.read_bytes()
    first, body = raw.split(b"\n", 1)
    W, E, sets, ns, blk, tgt = {}, {}, {}, {}, None, None
    for ln in raw.decode().splitlines()[1:]:
        if ln.startswith("**") or not ln.strip():
            continue
        if ln.startswith("*"):
            u = ln.upper()
            blk = u.split(",")[0]
            m = re.search(r"(ELSET|NSET)=([^,\s]+)", ln, re.I)
            tgt = m.group(2).lower() if m else None
            if tgt:
                (ns if m.group(1).upper() == "NSET" else sets).setdefault(tgt, [])
            continue
        w = [int(x) if blk != "*NODE" else x for x in ln.replace(" ", "").split(",") if x]
        if blk == "*NODE":
            W[int(w[0])] = np.array(w[1:4], float)
        elif blk == "*ELEMENT":
            E[w[0]] = w[1:]
            sets[tgt].append(w[0])
        elif blk == "*ELSET":
            sets[tgt] += w
        elif blk == "*NSET":
            ns[tgt] += w
    return {"hdr": first.decode().split("=", 1)[1].strip() if first.startswith(b"** mesh_id") else None,
            "sha16": hashlib.sha256(body).hexdigest()[:16], "W": W, "E": E, "ELSET": sets, "NSET": ns}


def _el_S(d, e):
    X = np.array([d["W"][t] for t in d["E"][e]])
    return 0.5 * sum(np.cross(X[i] - X[0], X[i + 1] - X[0]) for i in range(1, len(X) - 1))


def _mesh_id_polymesh(case, case_id, sid):
    pm = case / "constant/polyMesh"
    sk = "".join(f"{n}={hashlib.sha256((pm / n).read_bytes()).hexdigest() if (pm / n).exists() else 'brak'};"
                 for n in ("points", "faces", "owner", "neighbour", "boundary", "cellZones"))
    return f"{case_id}:{sid}:{hashlib.sha256(sk.encode()).hexdigest()[:16]}"


def _t02(run, sid):
    out, res = run
    t = res["T02"][sid]
    assert t.get("status") == "OBLICZONE", f"{sid}: {t.get('status')} {t.get('kod')} {t.get('przyczyna') or t.get('komunikat')}"
    return out, t, out / t["case"]


def _t37(run):
    out, res = run
    t = res["T37"]
    assert t.get("status") == "OBLICZONE", f"T37: {t.get('status')} {t.get('kod')} {t.get('komunikat') or t.get('przyczyna')}"
    return out, t


# ======================= T02 =======================
def _V_case(case):
    V = _field(case / "0/V")
    P, F = _points(case), _faces(case)
    xs = 0.0
    for name, (st, n) in _boundary(case).items():
        for f in F[st:st + n]:
            X = P[f]
            S = 0.5 * sum(np.cross(X[i] - X[0], X[i + 1] - X[0]) for i in range(1, len(X) - 1))
            xs += X.mean(axis=0) @ S
    return V, xs / 3.0


@pytest.mark.parametrize("sid", IDS)
def test_G1_objetosc_trzy_odczyty(k053_run, sid):
    out, t, case = _t02(k053_run, sid)
    V, Vdiv = _V_case(case)
    _, _, cz = _checkmesh(case)
    Vs = float(V.sum())
    assert rel(Vs, Vdiv) <= 1e-6 and rel(Vs, cz[W2["grupa_objetosci"]][1]) <= 1e-6
    assert rel(Vs, W2["V_m3"]) <= W2["limit_V"], f"{sid}: e_V {rel(Vs, W2['V_m3']):.4%}"
    assert abs(t["V"]["e_V"] - rel(Vs, W2["V_m3"])) <= 1e-9 and t["V"]["ocena"] == "PASS"


def test_G2_zbieznosc(k053_run):
    out, res = k053_run
    e = [rel(float(_field(out / res["T02"][i]["case"] / "0/V").sum()), W2["V_m3"]) for i in IDS]
    h = [res["T02"][i]["siatka"]["h_m"] for i in IDS]
    assert h == sorted(h, reverse=True) and all(e[j + 1] < e[j] for j in range(len(e) - 1)), e
    z = res["T02_zbieznosc"]
    assert z["maleje"] and np.allclose(z["e_V"], e, rtol=1e-9)


@pytest.mark.parametrize("sid", IDS)
def test_G3_zero_zlych_komorek(k053_run, sid):
    out, t, case = _t02(k053_run, sid)
    s, _, _ = _checkmesh(case)
    assert "Mesh OK." in s and not re.search(r"^\s*\*\*\*", s, re.M) and "Failed" not in s
    n = int(re.search(r"^\s*cells:\s+(\d+)", s, re.M).group(1))
    assert n == _msh_n3d(out / t["msh"]) == len(_field(case / "0/V"))
    assert _field(case / "0/V").min() > 0


@pytest.mark.parametrize("sid", IDS)
def test_G4_grupy_obecne_bez_sierot(k053_run, sid):
    out, t, case = _t02(k053_run, sid)
    b, z = _boundary(case), _zones(case)
    assert set(b) == set(W2["grupy_scian"]) and all(n > 0 for _, n in b.values())
    assert set(z) == {W2["grupa_objetosci"]} and len(np.unique(z[W2["grupa_objetosci"]])) == len(_field(case / "0/V"))
    _, pt, _ = _checkmesh(case)
    for name in b:
        S, c, idx, pts = _patch_geom(case, name)
        assert pt[name] == (len(idx), len(pts)), name
    assert t["przyjety"] and t["kody"] == [] and t["bledy"] == []


@pytest.mark.parametrize("sid", IDS)
def test_G5_orientacja(k053_run, sid):
    out, t, case = _t02(k053_run, sid)
    C = _field(case / "0/C", vec=True)
    own = _labels(case / "constant/polyMesh/owner")
    tot, Ssum, Atot = 0, np.zeros(3), 0.0
    cx, cy = W2["os_xy_m"]
    for name, nz in W2["grupy_scian"].items():
        S, c, idx, _ = _patch_geom(case, name)
        assert np.all(np.einsum("ij,ij->i", c - C[own[idx]], S) > 0), f"{name}: ściana do wnętrza"
        n = S / np.linalg.norm(S, axis=1)[:, None]
        if nz == "promieniowa":
            r = c[:, :2] - [cx, cy]
            assert np.all(np.einsum("ij,ij->i", n[:, :2], r) > 0)   # trójkąty na zakrzywionej ścianie OCC mają |n_z| do ~0,02
        else:
            assert np.all(n @ np.array(nz, float) >= 1 - 1e-9), name
        tot += len(S)
        Ssum += S.sum(axis=0)
        Atot += np.linalg.norm(S, axis=1).sum()
    assert np.linalg.norm(Ssum) <= 1e-9 * Atot
    assert tot == t["pokrycie"]["sciany_brzegowe"] == t["pokrycie"]["sciany_brzegowe_na_zewnatrz"]


@pytest.mark.parametrize("sid", IDS)
def test_G6_pola_grup(k053_run, sid):
    out, t, case = _t02(k053_run, sid)
    for name in W2["grupy_scian"]:
        S, _, idx, _ = _patch_geom(case, name)
        A = float(np.linalg.norm(S, axis=1).sum())
        assert rel(A, W2[f"A_{name}_m2"]) <= W2["limit_A"], f"{name}: {rel(A, W2[f'A_{name}_m2']):.3%}"
        nf, Ap = _pint_area(case, name)
        assert nf == len(idx) and rel(Ap, A) <= 1e-6
        assert rel(t["pola"][name]["parser_m2"], A) <= 1e-9


def test_GN_siatka_zgrubna_FAIL(k053_run):
    out, t, case = _t02(k053_run, "T02_h150")
    e = rel(float(_field(case / "0/V").sum()), W2["V_m3"])
    assert e > W2["limit_V"] and t["V"]["ocena"] == "FAIL" and abs(t["V"]["e_V"] - e) <= 1e-9


def test_GD_brak_grupy_odrzucony(k053_run):
    out, t, case = _t02(k053_run, "T02_bez_pokrywy")
    b = _boundary(case)
    assert "pokrywa" not in b and "defaultFaces" in b
    assert t["kody"] == W2["GD_kody"] and not t["przyjety"]


# ======================= T37 =======================
def test_H1_eksport_CFD_przyjety(k053_run):
    out, t = _t37(k053_run)
    case = out / t["CFD"]["case"]
    b, z = _boundary(case), _zones(case)
    assert set(b) == {"panel_x_max", "sciany"} and set(z) == {"strefa_luku", "gaz_poza_strefa"}
    nc = len(_field(case / "0/V"))
    allc = np.concatenate(list(z.values()))
    assert len(allc) == len(np.unique(allc)) == nc
    assert t["CFD"]["przyjety"] and t["CFD"]["bledy"] == []
    assert t["CFD"]["mesh_id"] == _mesh_id_polymesh(case, "T37-REF-BOX", "T37_CFD")
    m = json.loads((out / t["mapa"]).read_text(encoding="utf-8"))
    assert m["eksporty"]["CFD"]["mesh_id"] == t["CFD"]["mesh_id"] and all(e["mesh_id"] == t["CFD"]["mesh_id"] for e in m["eksporty"]["CFD"]["encje"].values())


def test_H2_niezalezna_lista_CFD(k053_run):
    out, t = _t37(k053_run)
    case = out / t["CFD"]["case"]
    _, pt, cz = _checkmesh(case)
    for name in ("panel_x_max", "sciany"):
        S, c, idx, pts = _patch_geom(case, name)
        assert pt[name] == (len(idx), len(pts))
        nf, A = _pint_area(case, name)
        assert nf == len(idx) and rel(A, float(np.linalg.norm(S, axis=1).sum())) <= 1e-6
    V, z = _field(case / "0/V"), _zones(case)
    assert rel(float(V[z["strefa_luku"]].sum()), W37["V_strefy_m3"]) <= 1e-6 and rel(float(V.sum()), W37["V_domeny_m3"]) <= 1e-6
    for n in z:
        assert cz[n][0] == len(z[n]) and rel(cz[n][1], float(V[z[n]].sum())) <= 1e-6


def test_H3_pole_plata(k053_run):
    out, t = _t37(k053_run)
    S, *_ = _patch_geom(out / t["CFD"]["case"], "panel_x_max")
    assert rel(float(np.linalg.norm(S, axis=1).sum()), W37["A_panel_m2"]) <= W37["limit_A"]
    assert rel(_pint_area(out / t["CFD"]["case"], "panel_x_max")[1], W37["A_panel_m2"]) <= W37["limit_A"]
    for k in ("FEA_R", "FEA_B"):
        d = _inp(out / t["FEA"][k]["plik"])
        A = sum(np.linalg.norm(_el_S(d, e)) for e in d["E"])
        assert rel(A, W37["A_panel_m2"]) <= W37["limit_A"], k


def test_H4_orientacja(k053_run):
    out, t = _t37(k053_run)
    case = out / t["CFD"]["case"]
    C, own = _field(case / "0/C", vec=True), _labels(case / "constant/polyMesh/owner")
    nz = np.array(W37["normalna"], float)
    for name in ("panel_x_max", "sciany"):
        S, c, idx, _ = _patch_geom(case, name)
        assert np.all(np.einsum("ij,ij->i", c - C[own[idx]], S) > 0), name
        if name == "panel_x_max":
            assert np.all((S / np.linalg.norm(S, axis=1)[:, None]) @ nz >= 1 - 1e-9) and np.all(np.abs(c[:, 0] - W37["x_panel_m"]) < 1e-12)
    for k in ("FEA_R", "FEA_B"):
        d = _inp(out / t["FEA"][k]["plik"])
        for e in d["E"]:
            s = _el_S(d, e)
            assert s @ nz / np.linalg.norm(s) >= 1 - 1e-9, (k, e)


@pytest.mark.parametrize("k", ["FEA_R", "FEA_B"])
def test_H5_eksport_FEA_przyjety(k053_run, k):
    out, t = _t37(k053_run)
    d = _inp(out / t["FEA"][k]["plik"])
    assert set(d["ELSET"]) == {"panel_x_max"} and set(d["NSET"]) == {"panel_x_max"}
    assert sorted(d["ELSET"]["panel_x_max"]) == sorted(d["E"]) and len(d["E"]) == W37["FEA_n_elementow"]
    used = sorted({v for e in d["E"].values() for v in e})
    assert sorted(d["NSET"]["panel_x_max"]) == used == sorted(d["W"]) and len(used) == W37["FEA_n_wezlow"]
    assert d["hdr"] == f"T37-REF-BOX:T37_FEA:{d['sha16']}" == t["FEA"][k]["mesh_id"]
    assert t["FEA"][k]["przyjety"] and t["FEA"][k]["bledy"] == []


def test_H6_tozsamosc_po_przenumerowaniu(k053_run):
    out, t = _t37(k053_run)
    R, B = _inp(out / t["FEA"]["FEA_R"]["plik"]), _inp(out / t["FEA"]["FEA_B"]["plik"])
    srt = lambda W: np.array(sorted(map(tuple, W.values())))
    assert np.max(np.abs(srt(R["W"]) - srt(B["W"]))) <= 1e-12

    def el(d):
        out_ = []
        for e in d["E"].values():
            X = [tuple(d["W"][v]) for v in e]
            j = X.index(min(X))
            out_.append(tuple(X[j:] + X[:j]))
        return np.array(sorted(out_))
    assert np.max(np.abs(el(R) - el(B))) <= 1e-12
    idR = {tuple(v): i for i, v in R["W"].items()}
    assert sum(idR[tuple(v)] == i for i, v in B["W"].items()) <= 0.05 * len(B["W"])
    keyR = {tuple(sorted(tuple(R["W"][v]) for v in e)): i for i, e in R["E"].items()}
    assert sum(keyR[tuple(sorted(tuple(B["W"][v]) for v in e))] == i for i, e in B["E"].items()) <= 0.05 * len(B["E"])
    assert R["hdr"] != B["hdr"]
    m = json.loads((out / t["mapa"]).read_text(encoding="utf-8"))
    assert m["poprzednie"]["FEA"]["mesh_id"] == R["hdr"] and m["eksporty"]["FEA"]["mesh_id"] == B["hdr"]
    assert t["tozsamosc"]["te_same_wezly"] and t["tozsamosc"]["te_same_elementy"]


def test_H7_siatki_niezgodne(k053_run):
    out, t = _t37(k053_run)
    _, _, _, pts = _patch_geom(out / t["CFD"]["case"], "panel_x_max")
    P = _points(out / t["CFD"]["case"])[pts]
    B = _inp(out / t["FEA"]["FEA_B"]["plik"])
    wsp = sum(bool(np.any(np.max(np.abs(P - x), axis=1) <= 1e-9)) for x in B["W"].values())
    assert wsp < len(B["W"]) and wsp == t["niezgodnosc"]["wezly_FEA_wspolne_z_CFD"]


def test_H8_para_przyjeta(k053_run):
    out, t = _t37(k053_run)
    p = out / "T37/przekazanie/para.json"
    assert p.exists() and t["para"]["przyjeta"] and t["para"]["opublikowane"] == ["para.json"]
    para = json.loads(p.read_text(encoding="utf-8"))
    B = _inp(out / t["FEA"]["FEA_B"]["plik"])
    assert para["FEA"]["mesh_id"] == B["hdr"] and para["CFD"]["mesh_id"] == _mesh_id_polymesh(out / t["CFD"]["case"], "T37-REF-BOX", "T37_CFD")
    m = json.loads((out / t["mapa"]).read_text(encoding="utf-8"))
    for s in ("CFD", "FEA"):
        assert all(e["mesh_id"] == m["eksporty"][s]["mesh_id"] for e in m["eksporty"][s]["encje"].values()), s
    assert m["eksporty"]["FEA"]["mesh_id"] == B["hdr"]
    a, b = para["CFD"]["encja"], para["FEA"]["encja"]
    assert np.max(np.abs(np.array(a["obwiednia_m"]) - np.array(b["obwiednia_m"]))) <= 1e-6


@pytest.mark.parametrize("klucz", sorted(W37["D_kody"]))
def test_D_adapter_odrzuca(k053_run, klucz):
    out, t = _t37(k053_run)
    d = t["bledne"][klucz]
    assert d["kody"] == W37["D_kody"][klucz] and d["odrzucony"] and d["przekazane"] == [], (klucz, d["kody"])


def test_D_pliki_przypadkow(k053_run):
    """Usterki są w plikach kopii (nie tylko w opisie wyników)."""
    out, t = _t37(k053_run)
    b = out / "T37/bledne"
    assert set(_zones(b / "D1_bez_strefy_zrodla/case")) == {"gaz_poza_strefa"}
    P0, P3 = _points(out / t["CFD"]["case"]), _points(b / "D3_zmiana_po_mapie/case")
    dif = np.where(np.any(np.abs(P0 - P3) > 0, axis=1))[0]
    assert len(dif) == 1 and abs(np.linalg.norm(P3[dif[0]] - P0[dif[0]]) - 0.001) < 1e-12 and P0[dif[0], 0] == W37["x_panel_m"]
    assert "defaultFaces" in _boundary(b / "D4_bez_scian/case") and "sciany" not in _boundary(b / "D4_bez_scian/case")
    d5 = _inp(b / "D5_zbior_gmsh/FEA_B_surface.inp")
    assert len(d5["ELSET"]) == 2 and d5["hdr"].endswith(d5["sha16"])
    d6 = _inp(b / "D6_odwrocony_element/FEA_B.inp")
    nz = np.array(W37["normalna"], float)
    assert sum(_el_S(d6, e) @ nz < 0 for e in d6["E"]) == 1 and d6["hdr"].endswith(d6["sha16"])
    d7 = _inp(b / "D7_pole/FEA_B.inp")
    assert abs(sum(np.linalg.norm(_el_S(d7, e)) for e in d7["E"]) - 0.98 * W37["A_panel_m2"]) < 1e-9
    m2 = json.loads((b / "D2_stary_mesh_id/mapa_FEA.json").read_text(encoding="utf-8"))
    assert m2["encje"]["panel_x_max"]["mesh_id"] == _inp(out / t["FEA"]["FEA_R"]["plik"])["hdr"] != m2["mesh_id"]


@pytest.mark.parametrize("klucz", sorted(W37["P_kody"]))
def test_P_para_bledna(k053_run, klucz):
    out, t = _t37(k053_run)
    p = t["pary_bledne"][klucz]
    assert p["kody"] == W37["P_kody"][klucz] and p["odrzucona"] and not p["opublikowana"] and p["eksport_FEA_bledy"] == []
    d = _inp(out / "T37" / p["plik"])
    if klucz == "P1":
        assert set(d["ELSET"]) == {"panel"}
    else:
        assert set(d["ELSET"]) == {"panel_x_max"} and all(abs(x[0]) < 1e-12 for x in d["W"].values())


def test_W_warstwa_M10(k053_run):
    out, t = _t37(k053_run)
    w = t["bledne"]["W"]
    assert w["odmowa"] and w["kod"] == W37["W_kod"] and w["starty_solvera"] == 0 and not w["fvOptions_zapisany"]
    assert not (out / "T37/bledne/D1_bez_strefy_zrodla/case/constant/fvOptions").exists()


# ======================= T18 (U6) =======================
def test_T18_osiem_z_osmiu(k053_run):
    out, res = k053_run
    s, b = res["T18"]["podsumowanie"], res["T18"]["biegi"]
    from arcflash.k02_5 import RUNS
    for bid, spec in RUNS.items():
        assert b[bid]["status"] == spec[-1] and b[bid]["kody"] == ([spec[-2]] if spec[-2] else []), bid
    u = b["U6_tagi_siatek"]
    assert u["status"] == WZ["T18"]["U6_status"] and u["kody"] == [WZ["T18"]["U6_kod"]] and u["etap"] == "przed_startem"
    assert not u["start_mapowania_M12"] and u["opublikowane"] == []
    d = out / "T18/biegi/U6_tagi_siatek"
    assert not any((d / "opublikowane").iterdir())
    for n, h in u["manifest"]["wejscia"].items():
        assert sha256_file(d / "wejscia" / n) == h, n
    assert set(_inp(d / "wejscia/FEA.inp")["ELSET"]) == {"panel"}
    assert s["wlasciwe_odrzucenia"] == s["zbudowane"] == WZ["T18"]["wymagane"] and s["kontrola_dodatnia"] and s["kontrola_dodatnia_pary"]
    assert s["ocena_T18"] == "PASS" and res["T18"]["niezbudowane"] == {}


# ======================= manifest, obraz, granica wzorca =======================
def test_manifest_i_obraz(k053_run):
    out, res = k053_run
    for r, h in res["wejscia_sha256"].items():
        assert sha256_file(ROOT / r) == h, r
    assert "inputs/startowe/models/REF-BOX/case.json" in res["wejscia_sha256"]
    assert res["spec"]["sha256"] == sha256_file(ROOT / res["spec"]["file"])
    bad = [p for p, h in res["pliki_sha256"].items() if sha256_file(out / p) != h]
    assert not bad, bad
    assert (out / "K05_3_przebieg.png").stat().st_size > 10_000 and "wykres_blad" not in res


def test_kod_nie_czyta_wzorca(tmp_path):
    """Geometria T37 (karta REF-BOX), eksport i opis INP nie otwierają pliku wzorca (hak audytu)."""
    import sys
    from arcflash import encje, k05_3
    opened, active = [], [True]
    sys.addaudithook(lambda ev, args: opened.append(str(args[0])) if active[0] and ev == "open" and args else None)
    try:
        k = json.loads((ROOT / k05_3.KARTA37_REL).read_text(encoding="utf-8"))
        g = k05_3.geometria37(k)
        X = [[0.5, 0, 0], [0.5, 0.5, 0], [0.5, 0.5, 0.4], [0.5, 0, 0.4]]
        encje.eksport_inp(tmp_path / "a.inp", [1, 2, 3, 4], X, [1], [[1, 2, 3, 4]], "panel_x_max", "S4", g["normalna"], "x", "y")
        o = encje.opisz_inp(tmp_path / "a.inp", "x", "y", k05_3.deklaracje37(k, g, "FEA"))
        assert abs(o["encje"]["panel_x_max"]["pole_m2"] - 0.2) < 1e-12
    finally:
        active[0] = False
    assert any("REF-BOX" in x for x in opened)
    assert not [x for x in opened if "T02_T37_wzorzec" in x or "technical-oracles" in x]
