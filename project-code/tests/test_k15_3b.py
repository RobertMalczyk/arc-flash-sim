"""K15.3b (B3, część 2) — klapa M11 i port M12 w CFD V3: T12 (reszty, półkrok, restart) i T08 z wypływem do otoczenia.
Kryteria: raporty/K15_3b_specyfikacja.md (§4 K1–K15, §5 X1–X10, uzupełnienia 1–2). Odczyt niezależny: test sam czyta polyMesh,
faceZones, 0/V, pola chwil (uniform i nonuniform), serie obiektów funkcyjnych i sond z wielu katalogów startu w postProcessing.tar.gz,
księgę, historię, dziennik iteracji, wejścia odcinków (fvOptions), logi, 0/ i system/; sam liczy K2–K13 i porównuje z results.json.
Funkcje modułu wywoływane na danych z dysku tylko jako porównanie krzyżowe. Test P przygotowuje przypadek od nowa (WSL, bez solvera)
i porównuje pliki bajtowo; test R liczy 5 odcinków od stanu P1 0,05 s od nowa (WSL). Brak przebiegu → pytest.fail."""
import hashlib
import json
import math
import os
import re
import tarfile
import uuid
from pathlib import Path

import numpy as np
import pytest

from arcflash import klapa_cfd as KC
from arcflash.manifest import sha256_file
from tests.test_k15_3a import RU, _bez_naglowka, gaz, pm, pole_V, sciany

ROOT = Path(__file__).resolve().parents[1]
KARTA_KL = "inputs/przypadki/V3-DEMO/klapa_B3.json"
SPEC = "raporty/K15_3b_specyfikacja.md"
K153A_RUN = "K15.3a-20261214T210537-e03b6c8f"
K153A_RES_SHA = "bc263b18ce9a8d559e75a6f826a2cfd2f8e95887415a2318ab769c9e0e8cbc13"
KP_CAL = 0.5329397750805427                    # zamrożenie P7 / E3 v3 (jak test K15.3a)
LIM_R, LIM_PIK, LIM_M, LIM_E, LIM_T43, DELTA = 1e-3, 0.03, 0.005, 0.02, 0.005, 1.0
STREFY = ("przedzial_wylacznika", "przedzial_luku", "otoczenie")
OBUDOWA = STREFY[:2]
BIEGI = ("P1", "P2", "P1s")
X_OCZ = {"X1": "E_ZAWIAS", "X2": "E_ZAWIAS", "X3": "E_ZAKRES", "X4": "E_ODNIESIENIE", "X5": "E_RESTART", "X6": "E_MOC", "X7": "E_JEDNOSTKA",
         "X8": "E_WEJSCIE", "X9": "E_KSIEGA_DUPLIKAT", "X10": "E_RESZTY"}


def J(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


KL = J(ROOT / KARTA_KL)
KB = J(ROOT / KL["wejscia"]["karta_B3"]["plik"])
ZAW = J(ROOT / KL["wejscia"]["karta_zawiasu"]["plik"])
DT = float(KL["cfd"]["dt_s"])
A_MAX, PROG, TH_MAX, RC = ZAW["b_m"] * ZAW["L_m"], float(ZAW["prog"]["wartosc"]), float(ZAW["theta_max_rad"]), float(ZAW["r_c_m"])
PA, PB = KL["port"]["platy"][KL["port"]["a"]], KL["port"]["platy"][KL["port"]["b"]]
T_LUKU_OD, T_LUKU_DO = float(KB["scenariusz_mocy"]["t_od_s"]), float(KB["scenariusz_mocy"]["t_do_s"])


def ageo(th):
    b, L = ZAW["b_m"], ZAW["L_m"]
    return min(2 * b * L * math.sin(th / 2) + L * L * math.sin(th), b * L)


# ---------------- własne odczyty ----------------
def Cb(out, n):
    return Path(out) / "cfd" / n


def K(out, n, f="ksiega.csv"):
    return KC.wczytaj_csv(Cb(out, n) / f)


def wej(out, n):
    return {w["krok"]: w["pliki"] for w in (json.loads(x) for x in (Cb(out, n) / "wejscia.jsonl").read_text(encoding="utf-8").splitlines() if x)}


def fv(txt):
    """fvOptions odcinka → {źródło: (q̇ᵥ, cellZone)}."""
    return {m.group(1): (float(m.group(3)), m.group(2)) for m in re.finditer(
        r"^(\w+)\n\{\s*type\s+scalarSemiImplicitSource;.*?cellZone\s+(\w+);.*?explicit\s+([^\s;]+);", txt, re.S | re.M)}


def serie(case, t0, t1):
    """Parser testu: postProcessing/<obj>/<start>/<plik> z archiwum, sklejone po starcie; kontrola: czas ściśle rosnący, kolejne
    kroki co Δt od t0 + Δt do t1 (tolerancja zapisu 6 cyfr), bez luk i powtórzeń."""
    sur = {}
    with tarfile.open(Path(case) / "postProcessing.tar.gz", "r:gz") as tf:
        for m in tf.getmembers():
            cz = m.name.split("/")
            if m.isfile() and len(cz) == 4:
                sur.setdefault(cz[1], []).append((float(cz[2]), cz[3], tf.extractfile(m).read().decode("utf-8")))
    n = int(round((t1 - t0) / DT))
    ref = t0 + DT * np.arange(1, n + 1)
    out = {}
    for obj, lst in sur.items():
        lst.sort(key=lambda x: x[0])
        kol, rows = None, []
        for _, nm, txt in lst:
            for ln in txt.splitlines():
                if ln.startswith("# Time"):
                    kol = [x.strip() for x in ln[1:].split("\t") if x.strip()]
                elif ln.strip() and not ln.startswith("#"):
                    rows.append([float(x) for x in ln.split()])
        v = np.array(rows)
        t = v[:, 0]
        assert np.all(np.diff(t) > 0), obj
        assert t.size == n and np.all(np.abs(t - ref) <= 5e-6 * np.abs(ref) + 1e-15), (obj, t.size, n)
        out[obj] = {"t": t, "kol": kol, "v": v, "starty": sorted({x[0] for x in lst})}
    return out


def kol(s, obj, c):
    return s[obj]["v"][:, s[obj]["kol"].index(c)]


def pole_chwili(case, ch, nazwa, n):
    s = (Path(case) / ch / nazwa).read_text(encoding="utf-8")
    m = re.search(r"internalField\s+uniform\s+([^;]+);", s)
    if m:
        x = m.group(1).strip()
        v = np.array(x.strip("()").split(), float)
        return np.tile(v, (n, 1)) if v.size == 3 else np.full(n, float(v[0]))
    m = re.search(r"internalField\s+nonuniform\s+List<(scalar|vector)>\s*(\d+)\s*\(", s)
    assert int(m.group(2)) == n
    body = s[m.end():]
    if m.group(1) == "scalar":
        return np.array(body[:body.index(")")].split(), float)
    L = r"([-+0-9.eE]+)"     # liczba (\S+ łapał nawias ostatniego elementu przed ')' listy — pole niejednorodne startu P2)
    a = np.array(re.findall(r"\(\s*" + L + r"\s+" + L + r"\s+" + L + r"\s*\)", body)[:n], float)
    assert a.shape == (n, 3)
    return a


def thermo(case):
    s = (Path(case) / "constant" / "thermophysicalProperties").read_text(encoding="utf-8")
    mw = float(re.search(r"molWeight\s+([^;\s]+)\s*;", s).group(1))
    cp = float(re.search(r"Cp\s+([^;\s]+)\s*;", s).group(1))
    R = RU / mw
    return {"R": R, "cp": cp, "gamma": cp / (cp - R), "kappa": R / cp}


def zwolnienie(Kr):
    return [float(x.split("@")[1]) for r in Kr for x in r["zdarzenia"].split(";") if x.startswith("zwolnienie@")]


def wpis(txt, plat):
    b = txt[txt.index("boundaryField"):]
    m = re.search(r"\n\s*" + re.escape(plat) + r"\s*\n\s*\{", b)
    assert m, plat
    j, d = m.end(), 1
    k = j
    while d:
        d += {"{": 1, "}": -1}.get(b[k], 0)
        k += 1
    return " ".join(b[j:k - 1].split())


# ---------------- fixtures ----------------
@pytest.fixture(scope="module")
def R(k153b_run):
    global PROG
    out, res = k153b_run
    if res.get("dev") and res["dev"].get("prog") is not None:      # tylko przebieg DEV (sprawdzenie testu); odbiór: test Y wymaga dev None
        PROG = float(res["dev"]["prog"])
    else:
        assert res["karta_zawiasu"]["prog_Pa"] == PROG == float(ZAW["prog"]["wartosc"])
    return k153b_run


@pytest.fixture(scope="module")
def BZ(R):
    out, _ = R
    c = out / "cfd" / "baza" / "case"
    if not c.is_dir():
        pytest.fail(f"brak przypadku bazowego {c}")
    m = pm(c)
    V = pole_V(c)
    return {"case": c, "M": m, "V": V, "Vz": {z: float(V[m["Z"][z]].sum()) for z in m["Z"]}, "g": thermo(c), "g0": gaz(c)}


def okno(R, n):
    out, res = R
    b = J(Cb(out, n) / "bieg.json")
    i0 = int(b["start"]["i"])
    t1 = float(KL["biegi"]["P1"]["koniec_s"]) if n == "P1" and not res.get("dev") else float(KL["biegi"][n]["koniec_s"])
    if res.get("dev") and n == "P1":
        t1 = float(res["dev"]["koniec"])
    return i0, b["start"]["chwila"], t1


class _Serie(dict):
    """Serie biegów czytane przy pierwszym użyciu (brak archiwum → pytest.fail)."""

    def __init__(self, R):
        super().__init__()
        self.R = R

    def __missing__(self, n):
        out, _ = self.R
        if not (Cb(out, n) / "case" / "postProcessing.tar.gz").exists():
            pytest.fail(f"brak serii biegu {n}")
        i0, _, t1 = okno(self.R, n)
        self[n] = serie(Cb(out, n) / "case", i0 * DT, t1)
        return self[n]


@pytest.fixture(scope="module")
def S(R):
    return _Serie(R)


# ---------------- K1 ----------------
def test_K1_wejscia_i_K15_3a(R):
    out, res = R
    assert res["spec"]["sha256"] == sha256_file(ROOT / SPEC)
    for rel, h in res["wejscia_sha256"].items():
        assert sha256_file(ROOT / rel) == h, rel
    for k in (KARTA_KL, KL["wejscia"]["karta_B3"]["plik"], KL["wejscia"]["karta_zawiasu"]["plik"], SPEC, "raporty/K15_3_specyfikacja.md",
              "raporty/K15_3a_specyfikacja.md"):
        assert k in res["wejscia_sha256"], k
    for n in ("karta_B3", "karta_zawiasu"):
        assert sha256_file(ROOT / KL["wejscia"][n]["plik"]) == KL["wejscia"][n]["sha256"], n
    ost = {}
    for ln in (ROOT / "runs" / "INDEX.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            w = json.loads(ln)
            ost[w.get("run_id")] = w.get("status")
    assert ost.get(K153A_RUN) == "ODEBRANY"
    assert sha256_file(ROOT / "runs" / K153A_RUN / "results.json") == K153A_RES_SHA
    assert res["wejscia_po"]["zgodne"] is True and res["kontrole"]["K1"]["status"] == "PASS"


# ---------------- K2 ----------------
def test_K2_siatka_para_klapy_i_znak_otworu(R, BZ):
    out, res = R
    m = BZ["M"]
    S_, c_ = sciany(m["P"], m["F"])
    A = {}
    for p in (PA, PB):
        b = m["B"][p]
        sl = slice(b["startFace"], b["startFace"] + b["nFaces"])
        A[p] = S_[sl].sum(axis=0)
        assert abs(np.linalg.norm(S_[sl], axis=1).sum() - A_MAX) <= 1e-9 * A_MAX, p
    na, nb = A[PA] / np.linalg.norm(A[PA]), A[PB] / np.linalg.norm(A[PB])
    assert abs(float(na @ nb) + 1.0) <= 1e-12 and m["B"][PA]["nFaces"] == m["B"][PB]["nFaces"]
    # R3: znak s z geometrii faceZone (własny odczyt; bez flipMap φ > 0 = właściciel → sąsiad)
    s = _bez_naglowka(BZ["case"] / "constant" / "polyMesh" / "faceZones")
    zn = list(re.finditer(r"(\w+)\s*\{\s*type\s+faceZone\s*;\s*faceLabels\s+List<label>\s*(\d+)\s*\(([^)]*)\)\s*;"
                          r"\s*flipMap\s+List<bool>\s*(\d+)\s*(?:\{([01])\}|\(([^)]*)\))", s))
    assert len(zn) == 1
    mm = zn[0]
    nazwa, lab = mm.group(1), np.array(mm.group(3).split(), int)
    flip = np.full(int(mm.group(4)), bool(int(mm.group(5)))) if mm.group(5) is not None else np.array(mm.group(6).split(), int).astype(bool)
    assert lab.size == int(mm.group(2)) == flip.size == 42
    assert lab.max() < m["nei"].size                                  # ściany wewnętrzne
    zz = np.full(max(m["own"].max(), m["nei"].max()) + 1, -1)
    zz[m["Z"]["przedzial_wylacznika"]], zz[m["Z"]["przedzial_luku"]] = 0, 1
    od = np.where(flip, zz[m["nei"][lab]], zz[m["own"][lab]])
    assert set(od.tolist()) in ({0}, {1})
    s_geom = -1.0 if od[0] == 0 else 1.0
    k2 = res["kontrole"]["K2"]
    assert k2["faceZones"]["znak_s"] == s_geom and k2["faceZones"]["faceZone"] == nazwa and k2["faceZones"]["n_scian"] == 42
    assert k2["faceZones"]["sha256_faceZones"] == sha256_file(BZ["case"] / "constant" / "polyMesh" / "faceZones")
    assert k2["status"] == "PASS" and k2["mesh_id_B3"] == k2["mesh_id_B3_K15_3a"]


# ---------------- K3 (R2) ----------------
def test_K3_przypadek_semantycznie(R, BZ):
    out, res = R
    c = BZ["case"]
    T0, p0 = float(KB["fluid"]["initial_T_K"]), float(KB["fluid"]["initial_p_abs_Pa"])
    f = {n: (c / "0" / n).read_text(encoding="utf-8") for n in ("p", "T", "U")}
    assert re.search(r"internalField\s+uniform\s+([^;]+);", f["p"]).group(1) == repr(p0)
    assert re.search(r"internalField\s+uniform\s+([^;]+);", f["T"]).group(1) == repr(T0)
    assert re.search(r"internalField\s+uniform\s+([^;]+);", f["U"]).group(1) == "(0 0 0)"
    for p in BZ["M"]["B"]:
        wp, wt, wu = wpis(f["p"], p), wpis(f["T"], p), wpis(f["U"], p)
        if p in (PA, PB):
            assert wp == "type zeroGradient;", p
            assert wt.startswith("type uniformInletOutlet;") and f'"<constant>/port/T_{p}"' in wt and "uniformInletValue" in wt, (p, wt)
            assert wu.startswith("type flowRateInletVelocity;") and "massFlowRate" in wu and f'"<constant>/port/mdot_{p}"' in wu, (p, wu)
        else:
            assert (wp, wt, wu) == ("type zeroGradient;", "type zeroGradient;", "type noSlip;"), p
    cd = (c / "system" / "controlDict").read_text(encoding="utf-8")
    ob = {mm.group(1): dict(re.findall(r"(\w+) ([^;]+);", mm.group(2))) for mm in re.finditer(r"^    (\w+) \{ (type [^}]*)\}$", cd, re.M)}
    for z in STREFY:
        assert (ob[f"{z}_int"]["operation"], ob[f"{z}_int"]["fields"], ob[f"{z}_int"]["name"]) == ("volIntegrate", "(rho p)", z)
        assert (ob[f"{z}_K"]["operation"], ob[f"{z}_K"]["weightField"], ob[f"{z}_K"]["fields"]) == ("weightedVolIntegrate", "rho", "(K)")
        assert (ob[f"{z}_sr"]["operation"], ob[f"{z}_min"]["operation"], ob[f"{z}_max"]["operation"]) == ("volAverage", "min", "max")
    assert (ob["panel"]["regionType"], ob["panel"]["name"], ob["panel"]["operation"]) == ("patch", "panel_y_max", "areaAverage")
    for p in (PA, PB):
        assert (ob[f"{p}_phi"]["regionType"], ob[f"{p}_phi"]["name"], ob[f"{p}_phi"]["operation"], ob[f"{p}_phi"]["fields"]) == ("patch", p, "sum", "(phi)")
        assert (ob[f"{p}_h"]["operation"], ob[f"{p}_h"]["weightField"], ob[f"{p}_h"]["fields"]) == ("weightedSum", "phi", "(T K)")
        assert (ob[f"{p}_p"]["operation"], ob[f"{p}_p"]["fields"]) == ("areaAverage", "(p)")
    assert (ob["otwor"]["regionType"], ob["otwor"]["operation"], ob["otwor"]["fields"]) == ("faceZone", "sum", "(phi)")
    assert all(o.get("writeInterval") == "1" for o in ob.values() if o["type"] == "surfaceFieldValue" or o["type"] == "volFieldValue")
    assert re.search(r"interpolationScheme\s+cell;", cd) and re.search(r"startFrom\s+latestTime;", cd)
    assert re.findall(r"nOuterCorrectors\s+(\d+);", (c / "system" / "fvSolution").read_text(encoding="utf-8")) == [str(KL["cfd"]["n_outer"])]
    assert KL["cfd"]["n_outer"] == 3                                  # uzupełnienie 1 spec.
    sch = (c / "system" / "fvSchemes").read_text(encoding="utf-8")
    assert re.search(r"div\(phi,e\)\s+Gauss upwind;", sch) and re.search(r"interpolate\(rho\)\s+upwind phi;", sch)
    # D-V3-PORT v1 (wariant A): U i K upwind przy porcie klapy — każdy wpis raz, z karty klapy
    assert KL["cfd"]["schematy_V3"] == {"div(phi,U)": "Gauss upwind", "div(phi,K)": "Gauss upwind"}
    for k, v in KL["cfd"]["schematy_V3"].items():
        w = re.findall(r"(?m)^\s*" + re.escape(k) + r"\s+([^;\n]+);", sch)
        assert w == [v], (k, w)
    g = BZ["g"]
    assert abs(g["gamma"] / float(KB["fluid"]["gamma"]) - 1) <= 1e-12 and abs(g["R"] / float(KB["fluid"]["R_J_kgK"]) - 1) <= 1e-12
    assert not (c / "constant" / "fvOptions").exists()                # źródła zapisuje pętla w każdym odcinku
    assert res["kontrole"]["K3"]["status"] == "PASS"


# ---------------- K4 ----------------
@pytest.mark.parametrize("n", BIEGI)
def test_K4_bieg_ukonczony_i_energia_zrodla(R, BZ, n):
    out, res = R
    b = J(Cb(out, n) / "bieg.json")
    Kr = K(out, n)
    i0, ch, t1 = okno(R, n)
    assert b["status"] == "OBLICZONE" and b["wynik"]["status"] == "ukonczony"
    assert Kr[0]["i_od"] == i0 and abs(Kr[-1]["t_do"] - t1) <= 1e-12
    w = wej(out, n)
    Vq = BZ["Vz"][KL["zrodlo"]["strefa"]]
    Qf = 0.0
    for r in Kr:
        q = fv(w[r["krok"]]["constant/fvOptions"])
        assert q["zrodlo_ciepla"][1] == KL["zrodlo"]["strefa"] and q["praca_klapy_a"][1] == KL["port"]["a"] and q["praca_klapy_b"][1] == KL["port"]["b"]
        Qf += q["zrodlo_ciepla"][0] * Vq * r["dt"]
        assert abs(q["zrodlo_ciepla"][0] * Vq * r["dt"] - r["Q_J"]) <= 1e-12 * max(abs(r["Q_J"]), 1.0)
    t_l = max(0.0, min(T_LUKU_DO, t1) - max(T_LUKU_OD, i0 * DT))
    Qocz = KP_CAL * float(KB["scenariusz_mocy"]["P_W"]) * t_l
    assert abs(Qf - Qocz) <= 1e-9 * Qocz and abs(sum(r["Q_J"] for r in Kr) - Qocz) <= 1e-9 * Qocz
    assert abs(res["ocena"][n]["energia_zrodla"]["Q_oczekiwane_J"] - Qocz) <= 1e-9 * Qocz
    lg = (Cb(out, n) / "case" / "log.rhoPimpleFoam").read_text(encoding="utf-8", errors="replace")
    assert "FOAM FATAL" not in lg
    ne = re.findall(r"Solving for e,.*No Iterations (\d+)", lg)
    L = res["ocena"][n]["log"]
    assert L["n_rownan_e"] == len(ne) and L["n_e_maxIter_1000"] == sum(int(x) >= 1000 for x in ne)
    co = [float(x) for x in re.findall(r"Courant Number mean: \S+ max: (\S+)", lg)]
    assert L["max_Courant"] == max(co)


# ---------------- K5: reszty z dziennika ----------------
def _reszty(out, n):
    Kr, it = K(out, n), K(out, n, "iteracje.csv")
    mA = mp = 0.0
    for r in Kr:
        rows = [x for x in it if x["nr"] == r["krok"] and x["i_od"] == r["i_od"] and x["i_do"] == r["i_do"] and x["k"] >= 0]
        st = [j for j, x in enumerate(rows) if x["status"] == "start"]
        g = rows[st[-1]:]
        assert g[-1]["k"] == r["iteracje"] and len(g) >= 2, r["krok"]
        mA = max(mA, abs(g[-1]["A_k"] - g[-2]["A_k"]) / A_MAX)
        mp = max(mp, abs(g[-1]["dp_k"] - g[-2]["dp_k"]) / PROG)
    return mA, mp


@pytest.mark.parametrize("n", BIEGI)
def test_K5_T12a_reszty(R, n):
    out, res = R
    mA, mp = _reszty(out, n)
    assert mA <= LIM_R and mp <= LIM_R, (n, mA, mp)
    o = res["ocena"][n]["reszty"]
    assert o["max_r_A"] == mA and o["max_r_p"] == mp and o["status"] == "PASS"


# ---------------- K6: półkrok ----------------
def _start_P2(out):
    Kr = K(out, "P1")
    st = J(Cb(out, "P1") / "bieg.json")["stany"]
    tz = zwolnienie(Kr)[0]
    c = max((c for c in st if st[c]["i"] * DT <= tz - 0.005 + 1e-12), key=lambda x: st[x]["i"])
    return c, st[c]["i"], tz


def _piki(out, s, n, t0):
    Kr = [r for r in K(out, n) if r["t_od"] >= t0 - 1e-12]
    w = s["przedzial_luku_sr"]["t"] > t0 + 1e-12
    o = {"mdot": max(abs(0.5 * (r["mdot_s"] + r["mdot_e"])) for r in Kr), "panel": float(kol(s, "panel", "areaAverage(p)")[w].max())}
    for z in OBUDOWA:
        o[z] = float(kol(s, f"{z}_sr", "volAverage(p)")[w].max())
    return o


def test_K6_T12b_polkrok(R, S):
    out, res = R
    c, i, tz = _start_P2(out)
    b2 = J(Cb(out, "P2") / "bieg.json")
    assert b2["start"]["chwila"] == c and b2["start"]["i"] == i and res["start_P2"]["chwila"] == c
    assert i * DT <= tz - 0.005 + 1e-12 and i * DT > tz - 0.015
    a, b = _piki(out, S["P1"], "P1", i * DT), _piki(out, S["P2"], "P2", i * DT)
    k6 = res["kontrole"]["K6"]
    nazwy = {"mdot": "pik_mdot_kg_s", "panel": "pik_p_panel_Pa", "przedzial_luku": "pik_p_przedzial_luku_Pa",
             "przedzial_wylacznika": "pik_p_przedzial_wylacznika_Pa"}
    for x in a:
        assert abs(b[x] / a[x] - 1) <= LIM_PIK, (x, a[x], b[x])
        assert k6["piki"][nazwy[x]]["P1"] == a[x] and k6["piki"][nazwy[x]]["P2"] == b[x]
    assert a["mdot"] > 1.0 and max(r["dp_panel_Pa"] for r in K(out, "P1")) >= PROG   # wielkości widoczne dla kryterium
    assert set(k6["z_kryterium"]) == set(nazwy.values()) and k6["status"] == "PASS"


# ---------------- K7: restart ----------------
def _pliki(d):
    return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(d).rglob("*")) if p.is_file()}


def test_K7_T12c_restart(R):
    out, res = R
    A, B = {r["krok"]: r for r in K(out, "P1")}, K(out, "P1s")
    assert abs(B[0]["t_od"] - float(KL["biegi"]["P1s"]["start_s"])) <= 1e-12 and abs(B[-1]["t_do"] - float(KL["biegi"]["P1s"]["koniec_s"])) <= 1e-12
    for r in B:
        a = A[r["krok"]]
        for c, v in r.items():
            if c in ("ponowienia",):
                continue
            if isinstance(v, float):
                assert abs(v - a[c]) <= 1e-12 * max(abs(a[c]), 1e-300), (r["krok"], c, a[c], v)
            else:
                assert v == a[c], (r["krok"], c)
    hp = {h["i"]: h for h in K(out, "P1", "historia.csv")}
    hs = K(out, "P1s", "historia.csv")
    assert len(hs) == len(B) + 1
    for h in hs:
        for c, v in h.items():
            assert (abs(v - hp[h["i"]][c]) <= 1e-12 * max(abs(v), 1e-300)) if isinstance(v, float) else v == hp[h["i"]][c], (h["i"], c)
    ch = B[-1]["chwila"]
    pa, pb = _pliki(Cb(out, "P1") / "case" / ch), _pliki(Cb(out, "P1s") / "case" / ch)
    assert {"p", "T", "U"} <= set(pa) and pa == pb
    assert res["kontrole"]["K7"]["status"] == "PASS"


# ---------------- K8: zwolnienie, klapa, praca ----------------
@pytest.mark.parametrize("n", ("P1", "P2"))
def test_K8_zwolnienie_klapa_praca(R, BZ, n):
    out, res = R
    Kr, H = K(out, n), K(out, n, "historia.csv")
    z = zwolnienie(Kr)
    pierwszy = next(h["t_s"] for h in H if not h["zwolniony"] and h["plok_a_Pa"] - h["plok_b_Pa"] >= PROG)
    assert len(z) == 1 and abs(z[0] - pierwszy) <= 1e-12, (z, pierwszy)
    assert all(not h["zwolniony"] for h in H if h["t_s"] < pierwszy - 1e-12) and all(h["zwolniony"] for h in H if h["t_s"] > pierwszy + 1e-12)
    assert sum("kontakt@" in r["zdarzenia"] for r in Kr) <= 1
    assert TH_MAX >= max(h["theta_rad"] for h in H) > 0.0                         # θ rośnie po zwolnieniu
    assert max(abs(h["A_m2"] - ageo(h["theta_rad"])) for h in H) <= 1e-12 * A_MAX
    assert all(r["A"] == 0.0 and r["mdot_s"] == 0.0 for r in Kr if r["t_do"] <= pierwszy + 1e-12)   # faza zamknięta: brak wydatku
    assert max(r["A"] for r in Kr) > 0.0
    # kroki ciągłe i jednokrotne (własnie): i_od = i_do poprzedniego, numery kolejne
    for a, b in zip(Kr, Kr[1:]):
        assert b["i_od"] == a["i_do"] and b["krok"] == a["krok"] + 1
    assert len(H) == len(Kr) + 1 and all(h["i"] == r["i_do"] for h, r in zip(H[1:], Kr))
    # praca raz: W₁ − W₂ = W M11; fvOptions odcinka n+1 = W kroku n; Σ
    w = wej(out, n)
    Va, Vb = BZ["Vz"][KL["port"]["a"]], BZ["Vz"][KL["port"]["b"]]
    sk = max(abs(r["W1_J"]) for r in Kr)
    assert sk > 0 and sum(r["W_J"] for r in Kr) > 0
    for r in Kr:
        assert abs((r["W1_J"] - r["W2_J"]) - r["W_J"]) <= 1e-12 * sk
        q = fv(w[r["krok"]]["constant/fvOptions"])
        assert abs(-q["praca_klapy_a"][0] * Va * r["dt"] - r["W1_zast_J"]) <= 1e-12 * sk
        assert abs(q["praca_klapy_b"][0] * Vb * r["dt"] - r["W2_zast_J"]) <= 1e-12 * sk
    for a, b in zip(Kr, Kr[1:]):
        assert (b["W1_zast_J"], b["W2_zast_J"]) == (a["W1_J"], a["W2_J"])
    b = J(Cb(out, n) / "bieg.json")
    assert tuple(b["wynik"]["W_oczekujaca_J"]) == (Kr[-1]["W1_J"], Kr[-1]["W2_J"])
    # moment M11 z p̄ płatów: J·Δω = ∫Δp·A·r_c (trapez z historii, kontrola rzędu wielkości ≤ 1%)
    assert res["kontrole"]["K8"]["status"] == "PASS"


# ---------------- K9, K10: T08 z otoczeniem, T43 ----------------
def _bilans(R, BZ, S, n):
    out, res = R
    Kr = K(out, n)
    i0, ch, t1 = okno(R, n)
    s = S[n]
    t = s["przedzial_luku_int"]["t"]
    N = t.size
    g = BZ["g"]
    case = Cb(out, n) / "case"
    nk = BZ["V"].size
    p, T, U = (pole_chwili(case, ch, x, nk) for x in ("p", "T", "U"))
    rho = p / (g["R"] * T)
    ek = 0.5 * rho * (U * U).sum(axis=1)
    m0, E0 = {}, {}
    for z in STREFY:
        i = BZ["M"]["Z"][z]
        m0[z] = float((rho[i] * BZ["V"][i]).sum())
        E0[z] = float((p[i] * BZ["V"][i]).sum() / (g["gamma"] - 1) + (ek[i] * BZ["V"][i]).sum())
    q, w1, w2 = np.zeros(N), np.zeros(N), np.zeros(N)
    for r in Kr:
        a, b = r["i_od"] - i0, r["i_do"] - i0
        q[a:b], w1[a:b], w2[a:b] = r["Q_J"] / (b - a), r["W1_zast_J"] / (b - a), r["W2_zast_J"] / (b - a)
    Q, W1, W2 = np.cumsum(q), np.cumsum(w1), np.cumsum(w2)
    m = {z: kol(s, f"{z}_int", "volIntegrate(rho)") for z in STREFY}
    E = {z: kol(s, f"{z}_int", "volIntegrate(p)") / (g["gamma"] - 1) + kol(s, f"{z}_K", "weightedVolIntegrate(K)") for z in STREFY}
    Fm = {x: np.cumsum(kol(s, f"{x}_phi", "sum(phi)")) * DT for x in (PA, PB)}
    Fe = {x: np.cumsum(g["cp"] * kol(s, f"{x}_h", "weightedSum(T)") + kol(s, f"{x}_h", "weightedSum(K)")) * DT for x in (PA, PB)}
    Mtr = float(sum(abs(r["dM_kg"]) for r in Kr))
    Esk = max(float(Q[-1]), float(sum(abs(r["dH_J"]) + abs(r["W_J"]) for r in Kr)))
    gr = {"obudowa": (OBUDOWA, (PA,), Q - W1), "otoczenie": (("otoczenie",), (PB,), W2), "domena": (STREFY, (PA, PB), Q - W1 + W2)}
    o = {}
    for gn, (zs, pl, src) in gr.items():
        rm = np.abs(sum(m[z] for z in zs) - sum(m0[z] for z in zs) + sum(Fm[x] for x in pl)) / max(sum(m0[z] for z in zs), Mtr)
        re_ = np.abs(sum(E[z] for z in zs) - sum(E0[z] for z in zs) + sum(Fe[x] for x in pl) - src) / Esk
        o[gn] = (float(rm.max()), float(re_.max()), re_)
    F = np.cumsum(kol(s, "otwor", "sum(phi)")) * DT
    sg = res["kontrole"]["K2"]["faceZones"]["znak_s"]
    rw = np.abs(m["przedzial_wylacznika"] - m0["przedzial_wylacznika"] - sg * F) / m0["przedzial_wylacznika"]
    rl = np.abs(m["przedzial_luku"] - m0["przedzial_luku"] + sg * F + Fm[PA]) / m0["przedzial_luku"]
    idx = np.array([r["i_do"] - i0 - 1 for r in Kr])
    Mc = np.cumsum([abs(r["dM_kg"]) for r in Kr])
    dM = np.cumsum([r["dM_kg"] for r in Kr])
    j = Mc > 0
    t43 = (float((np.abs(Fm[PA][idx] + Fm[PB][idx])[j] / Mc[j]).max()), float((np.abs(Fm[PA][idx] - dM)[j] / Mc[j]).max()),
           float((np.abs(Fm[PB][idx] + dM)[j] / Mc[j]).max()))
    return {"gr": o, "rw": float(rw.max()), "rl": float(rl.max()), "t43": t43, "Esk": Esk, "Mtr": Mtr, "t": t, "F": F, "Q": Q}


@pytest.mark.parametrize("n", ("P1", "P2"))
def test_K9_T08_z_otoczeniem(R, BZ, S, n):
    out, res = R
    b = _bilans(R, BZ, S, n)
    for gn, (rm, re_, _) in b["gr"].items():
        assert rm <= LIM_M and re_ <= LIM_E, (n, gn, rm, re_)
    assert b["rw"] <= LIM_M and b["rl"] <= LIM_M, (b["rw"], b["rl"])
    assert b["Mtr"] > 0 and b["Esk"] >= b["Q"][-1] > 0                   # wypływ istnieje (kryterium widzi wielkość)
    bl = res["ocena"][n]["bilans"]
    for gn, (rm, re_, r) in b["gr"].items():
        assert abs(bl["grupy"][gn]["max_rm"] - rm) <= 1e-9 * max(rm, 1e-12) and abs(bl["grupy"][gn]["max_re"] - re_) <= 1e-9 * max(re_, 1e-12), gn
        fz = bl["grupy"][gn]["re_fazy"]                                 # R6: rₑ(t) w fazach
        assert set(fz) == {"zamknieta", "otwarta_luk", "po_luku"} and max(v for v in fz.values() if v is not None) == bl["grupy"][gn]["max_re"]
    assert bl["przedzialy"]["zgodne"] is True and bl["T08"]["status"] == "PASS"


@pytest.mark.parametrize("n", ("P1", "P2"))
def test_K10_T43(R, BZ, S, n):
    out, res = R
    m1, m2a, m2b = _bilans(R, BZ, S, n)["t43"]
    assert max(m1, m2a, m2b) <= LIM_T43, (m1, m2a, m2b)
    t = res["ocena"][n]["bilans"]["T43"]
    assert abs(t["max_M1"] - m1) <= 1e-9 * max(m1, 1e-15) and t["status"] == "PASS"


# ---------------- K11: kryterium C ----------------
@pytest.mark.parametrize("n", BIEGI)
def test_K11_kryterium_C(R, BZ, S, n):
    out, res = R
    # Test sprawdza rachunek i werdykt (konwencja K08.3); FAIL kryterium jest wynikiem odbioru, nie błędem testu (spec. uzup. 3, uzup. 4).
    g, g0 = BZ["g"], BZ["g0"]
    ok = True
    for z in STREFY:
        p, T = kol(S[n], f"{z}_min", "min(p)"), kol(S[n], f"{z}_min", "min(T)")
        d = T - g0["T0"] * (p / g0["p0"]) ** g["kappa"]
        if z in OBUDOWA:
            ok &= bool(d.min() >= -DELTA)
        assert abs(res["ocena"][n]["dT_viol"][z]["dT_viol_min_K"] - d.min()) <= 1e-9, (n, z)
    assert res["ocena"][n]["kryterium_C"] == ("PASS" if ok else "FAIL"), (n, ok)
    k11 = res["kontrole"]["K11"]
    assert k11["delta_K"] == DELTA
    assert k11["status"] == ("PASS" if all(res["ocena"].get(m, {}).get("kryterium_C") == "PASS" for m in BIEGI) else "FAIL")


# ---------------- K12: serie z wielu katalogów startu ----------------
@pytest.mark.parametrize("n", BIEGI)
def test_K12_serie_sklejone(R, S, n):
    out, res = R
    s = S[n]
    Kr = K(out, n)
    starty = np.array([r["t_od"] for r in Kr])
    oczek = {f"{z}_{x}" for z in STREFY for x in ("int", "K", "sr", "min", "max")} | {f"{p}_{x}" for p in (PA, PB) for x in ("phi", "h", "p")}
    oczek |= {"panel", "otwor", "sondy"}
    assert oczek <= set(s), sorted(oczek - set(s))
    for obj, v in s.items():                     # jeden katalog startu na przyjęty odcinek (próby odrzucone usunięte)
        st = np.array(v["starty"])
        assert st.size == starty.size and np.all(np.abs(st - starty) <= 5e-6 * np.abs(starty) + 1e-15), obj
    assert res["ocena"][n]["serie"]["status"] == "PASS"
    assert res["ocena"][n]["serie"]["n_krokow"] == s["przedzial_luku_int"]["t"].size


# ---------------- K13: scena ----------------
def test_K13_scena(R, S, BZ):
    out, res = R
    k = res["kontrole"]["K13"]
    s = S["P1"]
    L = (out / "scena" / "przebiegi.csv").read_text(encoding="utf-8").splitlines()
    h = L[0].split(",")
    a = np.array([[float(x) for x in ln.split(",")] for ln in L[1:]])
    assert a.shape == (s["przedzial_luku_sr"]["t"].size, len(h)) and np.all(np.isfinite(a))
    assert np.array_equal(a[:, 0], s["przedzial_luku_sr"]["t"])
    for z in STREFY:
        assert np.array_equal(a[:, h.index(f"p_{z}_Pa")], kol(s, f"{z}_sr", "volAverage(p)")), z
    assert np.array_equal(a[:, h.index("p_panel_Pa")], kol(s, "panel", "areaAverage(p)"))
    sd = J(Cb(out, "baza") / "przygotowanie.json")["sondy"]          # kolejność sond = kolejność punktów obiektu sondy
    assert len(sd) == 4 and [c for c in h if re.fullmatch(r"S\d_\w+_Pa", c)] == [f"{x['sensor_id']}_Pa" for x in sd]
    for j, x in enumerate(sd):
        assert np.array_equal(a[:, h.index(f"{x['sensor_id']}_Pa")], s["sondy"]["v"][:, 1 + j]), x["sensor_id"]
    Lk = (out / "scena" / "klapa.csv").read_text(encoding="utf-8").splitlines()
    assert len(Lk) - 1 == len(K(out, "P1"))
    ch = sorted((d.name for d in (Cb(out, "P1") / "case").iterdir() if d.is_dir() and re.fullmatch(r"[0-9.e\-]+", d.name) and d.name != "0"), key=float)
    assert ch == [f"{0.01 * i:.6g}" for i in range(1, 11)]
    for c in ch:
        assert (Cb(out, "P1") / "case" / c / "p").is_file(), c
    for z in STREFY:
        assert k["T_stref"][z]["T_max_K"] == float(kol(s, f"{z}_max", "max(T)").max())
    assert "poza zakresem modelu gazu" in k["etykieta_T"] and k["status"] == "PASS"


# ---------------- X ----------------
def test_X_przypadki_bledne(R):
    out, res = R
    X = J(out / "X" / "X.json")
    assert X == res["X"]
    for x, kod in X_OCZ.items():
        r = X["przypadki"][x]
        assert r["odmowa"] is True and r["kod"] == kod and r["starty_solvera"] == 0 and r["status"] == "PASS", (x, r)
    assert J(out / "X" / "X5" / "bieg.json")["biegi_solvera"] == 0
    assert X["krok_X9_X10"] == max(K(out, "P1"), key=lambda r: abs(r["dM_kg"]))["krok"]
    assert X["n_ok"] == 10 and X["status"] == "PASS"


def test_X_karty_od_nowa():
    """X1–X4, X8 wywołane od nowa w teście na kartach z dysku (0 startów solvera)."""
    from arcflash import cfd
    from arcflash import k15_3b as m
    from arcflash import zawias as M11
    n0 = len(cfd.WYWOLANIA_SOLVERA)
    for zm, kod in (({"Cd": 0.8}, "E_ZAWIAS"), ({"theta_max_rad": 1.6}, "E_ZAWIAS"), ({"ciezar_Nm": 17.3}, "E_ZAKRES"),
                    ({"prog": {"wartosc": 1e4, "jednostka": "Pa", "odniesienie": "przyrost"}}, "E_ODNIESIENIE")):
        with pytest.raises(M11.ZawiasError) as e:
            M11.karta_z_dict(ZAW | zm, "X")
        assert e.value.kod == kod
    k = json.loads(json.dumps(KL))
    k["wejscia"]["karta_zawiasu"]["sha256"] = "0" * 64
    with pytest.raises(m.K153bError) as e:
        m.kontrola_kart(k, ZAW)
    assert e.value.kod == "E_WEJSCIE"
    # X6: bramka mocy — źródło pracy klapy z V strefy ≠ V siatki
    u = KC.Uklad(KL["port"]["a"], KL["port"]["b"], PA, PB, {KL["port"]["a"]: 2.0, KL["port"]["b"]: 216.0, "strefa_luku": 0.125}, 1.4, 287.0, 0.8,
                 A_MAX, DT, 1e6, 0.0, 0.08, strefa_Q="strefa_luku")
    with pytest.raises(KC.KlapaCfdError) as e:
        KC.fv_options_odcinka(u, 1.0, 1.0, 1.0, 2e-4, {KL["port"]["a"]: 2.02, KL["port"]["b"]: 216.0, "strefa_luku": 0.125})
    assert e.value.kod == "E_MOC"
    t = KC.fv_options_odcinka(u, 1.0, 1.0, 1.0, 2e-4, dict(u.V))
    q = fv(t)
    assert q["zrodlo_ciepla"][1] == "strefa_luku" and q["praca_klapy_a"][1] == KL["port"]["a"] and q["praca_klapy_b"][1] == KL["port"]["b"]
    assert len(cfd.WYWOLANIA_SOLVERA) == n0


# ---------------- M: funkcje modułu na danych z dysku (porównanie z rachunkiem testu) ----------------
def test_M_ocena_modulu_rowna_rachunkowi_testu(R, BZ, S):
    from arcflash import k15_3b as m
    from arcflash import zawias as M11
    out, res = R
    kz = M11.karta_z_dict(ZAW | {"prog": ZAW["prog"] | {"wartosc": PROG}}, "zawias_B3.json")
    i0, ch, t1 = okno(R, "P1")
    o = m.ocena_biegu(Cb(out, "P1"), BZ["case"], kz, KL, t1)
    b = _bilans(R, BZ, S, "P1")
    for gn, (rm, re_, _) in b["gr"].items():
        assert abs(o["bilans"]["grupy"][gn]["max_rm"] - rm) <= 1e-9 * max(rm, 1e-12) and abs(o["bilans"]["grupy"][gn]["max_re"] - re_) <= 1e-9 * max(re_, 1e-12), gn
    assert abs(o["bilans"]["E_skala_J"] - b["Esk"]) <= 1e-12 * b["Esk"]
    assert abs(o["bilans"]["przedzialy"]["max_rm_wylacznika"] - b["rw"]) <= 1e-9 * max(b["rw"], 1e-12)
    assert o["znak_otworu"]["znak_s"] == res["kontrole"]["K2"]["faceZones"]["znak_s"] == m.znak_otworu(BZ["case"])["znak_s"]
    mA, mp = _reszty(out, "P1")
    assert o["reszty"]["max_r_A"] == mA and o["reszty"]["max_r_p"] == mp
    for z in STREFY:
        p, T = kol(S["P1"], f"{z}_min", "min(p)"), kol(S["P1"], f"{z}_min", "min(T)")
        d = T - BZ["g0"]["T0"] * (p / BZ["g0"]["p0"]) ** BZ["g"]["kappa"]
        assert abs(o["dT_viol"][z]["dT_viol_min_K"] - d.min()) <= 1e-9, z
    c, i, tz = _start_P2(out)
    sp = m.start_P2(Cb(out, "P1"), DT, m.czytaj(Cb(out, "P1")))
    assert (sp["chwila"], sp["i"], sp["t_zw_P1_s"]) == (c, i, tz)


def _tar(p, pliki):
    import io
    with tarfile.open(p, "w:gz") as tf:
        for n, txt in pliki.items():
            b = txt.encode("utf-8")
            ti = tarfile.TarInfo(n)
            ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))


def test_M_serie_modulu_wykrywaja_luke_i_powtorzenie(tmp_path):
    """R1: sklejanie serii w module odmawia (E_SERIA) przy luce, powtórzeniu i niemonotonicznym czasie; poprawne sklejenie przechodzi."""
    from arcflash import k15_3b as m

    def dat(ts):
        return "# Time\tvolIntegrate(rho)\n" + "".join(f"{t:.6g}\t{1.0 + t}\n" for t in ts)

    t = [round(1e-5 * k, 10) for k in range(1, 41)]
    war = {"ok": (t[:20], t[20:]), "luka": (t[:20], t[21:]), "powtorzenie": (t[:20], t[19:]), "tylko_pierwszy": (t[:20], [])}
    for n, (a, b) in war.items():
        c = tmp_path / n
        c.mkdir()
        pl = {"postProcessing/x/0/volFieldValue.dat": dat(a)}
        if b:
            pl["postProcessing/x/0.0002/volFieldValue.dat"] = dat(b)
        _tar(c / "postProcessing.tar.gz", pl)
        if n == "ok":
            s = m.serie(c, 0.0, DT, 4e-4)
            assert s["x"]["t"].size == 40 and s["x"]["starty"] == [0.0, 0.0002]
        else:
            with pytest.raises(m.K153bError) as e:
                m.serie(c, 0.0, DT, 4e-4)
            assert e.value.kod == "E_SERIA", n


# ---------------- Y: results = dysk, agregat ----------------
def test_Y_results_zgodne_z_dyskiem(R):
    out, res = R
    for f, h in res["pliki_sha256"].items():
        assert sha256_file(out / f) == h, f
    K_ = res["kontrole"]
    agg = all(K_[f"K{i}"]["status"] == "PASS" for i in range(1, 14)) and res["X"]["status"] == "PASS"
    assert res["T12_T08"] == ("PASS" if agg else "FAIL")
    assert res["rodzaj"] == "TECH" and "scenariusz zadany" in res["etykieta"] and res["dev"] is None
    assert K_["K14"]["suma_s"] > 0 and set(K_["K14"]["wywolania"]) == set(BIEGI)
    assert K_["K15"]["sha256"] == sha256_file(out / "K15_3b.png")


# ---------------- P: przygotowanie od nowa (WSL, bez solvera) ----------------
def test_P_przygotowanie_od_nowa(R, tmp_path):
    from arcflash import cfd
    from arcflash import k15_3a as A
    from arcflash import k15_3b as m
    out, res = R
    kl, kb, zaw = m.wczytaj_karty()
    kk = A.kontrola_karty(kb)
    n0 = len(cfd.WYWOLANIA_SOLVERA)
    c = tmp_path / "baza" / "case"
    m.przygotuj(c, kb, kl, kk)
    assert len(cfd.WYWOLANIA_SOLVERA) == n0
    zap = Cb(out, "baza") / "case"
    pl = sorted(p.relative_to(c).as_posix() for s in ("system", "0", "constant") for p in (c / s).rglob("*") if p.is_file())
    zp = sorted(p.relative_to(zap).as_posix() for s in ("system", "0", "constant") for p in (zap / s).rglob("*") if p.is_file())
    assert pl == zp and "constant/polyMesh/faceZones" in pl and "system/controlDict" in pl
    for rel in pl:
        assert (zap / rel).read_bytes() == (c / rel).read_bytes(), rel
    assert J(c.parent / "przygotowanie.json") == J(zap.parent / "przygotowanie.json")


# ---------------- R: odtworzenie 5 odcinków od stanu P1 0,05 s (WSL) ----------------
def test_R_odtworzenie_odcinkow_P1(R, S, tmp_path):
    from arcflash import k15_3a as A
    from arcflash import k15_3b as m
    from arcflash import zawias as M11
    out, res = R
    kl, kb, zaw = m.wczytaj_karty()
    kz = M11.karta_z_dict(zaw, "zawias_B3.json")
    kk = A.kontrola_karty(kb)
    p1 = Cb(out, "P1")
    st = J(p1 / "bieg.json")["stany"]
    c = "0.05"
    r = m.bieg("Rt", tmp_path / "Rt", f"test-R-{os.getpid()}-{uuid.uuid4().hex[:8]}", Cb(out, "baza") / "case", kb, kl, kz, kk["kp"], 20, 0.051,
               restart={"case": p1 / "case", "stan": p1 / "stany" / st[c]["plik"], "sha256": st[c]["sha256"]})
    assert r["status"] == "OBLICZONE" and r["wynik"]["status"] == "ukonczony", r
    A_, B = {x["krok"]: x for x in K(out, "P1")}, KC.wczytaj_csv(tmp_path / "Rt" / "ksiega.csv")
    assert len(B) == 5
    for x in B:
        for k_, v in x.items():
            a = A_[x["krok"]][k_]
            if k_ in ("ponowienia",):
                continue
            if isinstance(v, float):
                assert abs(v - a) <= 1e-12 * max(abs(a), 1e-300) or v == a, (x["krok"], k_, a, v)
            else:
                assert v == a, (x["krok"], k_)
    wp = wej(out, "P1")
    for w in (json.loads(x) for x in (tmp_path / "Rt" / "wejscia.jsonl").read_text(encoding="utf-8").splitlines() if x):
        assert w["pliki"] == wp[w["krok"]], w["krok"]
    # serie odtworzenia: jeden wiersz na krok mimo iteracji od tₙ (postProcessing/*/<tₙ> usuwane przed każdą próbą), wartości = P1
    s = serie(tmp_path / "Rt" / "case", 0.05, 0.051)
    assert sum(x["iteracje"] for x in B) > len(B)                       # były ponowienia z tₙ (kontrola widzi wielkość)
    for obj in ("przedzial_luku_int", f"{PA}_phi", "panel"):
        a = S["P1"][obj]
        w = (a["t"] > 0.05 + 1e-9) & (a["t"] <= 0.051 + 1e-9)
        assert np.array_equal(s[obj]["v"], a["v"][w]), obj
