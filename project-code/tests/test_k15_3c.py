"""K15.3c (B3, część 3) — sondy V3 (T16, T47) na P1 K15.3b i zbieżność sond (T09) z biegami K15.3cs.
Kryteria: raporty/K15_3c_specyfikacja.md (§7 S1–S7 i O1–O11, §8 X, §9 D1–D7, §10) z uzupełnieniem
raporty/K15_3c_specyfikacja_uzupelnienie.md (U1–U10). Odczyt niezależny: test sam czyta polyMesh, cellZones, faceZones, 0/V, 0/C,
pola chwil, serie obiektów funkcyjnych i sond z wielu katalogów startu w postProcessing.tar.gz (z nagłówkami położeń), księgi,
historie, dzienniki iteracji, wejścia odcinków (fvOptions) i controlDict; sam liczy S2–S6 i O1–O11 i porównuje z results.json.
Funkcje modułu wywołuje tylko w testach M (porównanie z rachunkiem testu na danych z dysku), X (przypadki błędne od nowa z plików
wejścia), D (definicje na danych syntetycznych) i P (siatki i przypadki od nowa, WSL, bez solvera). Brak przebiegu → pytest.fail."""
import csv
import json
import math
import re
import tarfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from arcflash.manifest import sha256_file
from tests.test_k15_3a import _bez_naglowka, gaz, pm, pole_C, pole_V, sciany
from tests.test_k15_3b import fv, pole_chwili, wej

ROOT = Path(__file__).resolve().parents[1]
KT_REL = "inputs/przypadki/V3-DEMO/k15_3c_T09.json"
SPEC = "raporty/K15_3c_specyfikacja.md"
SPEC_UZ = "raporty/K15_3c_specyfikacja_uzupelnienie.md"
K153B = "K15.3b-20261215T141402-1e058d57"
K153B_SHA = "38642b904bb82d185f159d8efa36e34cc088540c7f55ec888f8fbad4fe822255"
K153A = "K15.3a-20261214T210537-e03b6c8f"
K152B = "K15.2b-20261214T193740-dae5b225"
KP_CAL = 0.5329397750805427                    # zamrożenie P7 / E3 v3 (jak testy K15.3a i K15.3b)
H_LIT = {"h0113": (0.11313708498984762, 0.7071067811865476), "h008": (0.08, 0.5),
         "h0057": (0.056568542494923796, 0.35355339059327373)}            # spec. §4.2
LIM_H, LIM_T, LIM_PK, PROG_C, LIM_R = 0.05, 0.03, 0.03, -1.0, 1e-3
SONDY = ("S1_wyl", "S2_luk", "S3_panel", "S4_otoczenie")
CH = {"CH_LUK": "przedzial_luku", "CH_WYL": "przedzial_wylacznika", "CH_OT": "otoczenie"}
OBUDOWA = ("przedzial_wylacznika", "przedzial_luku")
GLOWNE, POLKROKI = ("H1", "H3", "T1", "T3"), ("H1p", "H3p")
BIEGI = GLOWNE + POLKROKI
POZIOMY = {"h0113": "H1", "h008": "T1", "h0057": "H3"}
CHWILE_P1 = ("0.01", "0.02", "0.03", "0.04", "0.05", "0.06", "0.07", "0.08", "0.09", "0.1")
PLIKI_S3 = ("system/fvSchemes", "system/fvSolution", "constant/thermophysicalProperties", "constant/turbulenceProperties", "0/p", "0/T", "0/U")
RB = ROOT / "runs" / K153B


def J(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


KT = J(ROOT / KT_REL)
KL = J(ROOT / "inputs/przypadki/V3-DEMO/klapa_B3.json")
KB = J(ROOT / KL["wejscia"]["karta_B3"]["plik"])
ZAW = J(ROOT / KL["wejscia"]["karta_zawiasu"]["plik"])
DEMO = J(ROOT / KB["wejscia"]["karta_demo"]["plik"])
KS = J(ROOT / KT["wejscia"]["karta_siatek"]["plik"])
A_MAX, PROG = ZAW["b_m"] * ZAW["L_m"], float(ZAW["prog"]["wartosc"])
PKT = {s: np.array(DEMO["pola"]["sondy"]["wartosc"][s]["punkt_m"], float) for s in SONDY}
OT = DEMO["pola"]["otoczenie"]["wartosc"]
PA, PB = KL["port"]["platy"][KL["port"]["a"]], KL["port"]["platy"][KL["port"]["b"]]


# ---------------- parametry biegów z karty T09 (własne) ----------------
def par(r):
    b = KT["B"] if r == "B" else KT["biegi"][r]
    if "bazowy" in b:
        p = dict(par(b["bazowy"]), kroki=int(b["kroki_odcinka"]), bazowy=b["bazowy"])
    else:
        p = {"siatka": b["siatka"], "dt": float(b["dt_s"]), "kroki": int(b["kroki_odcinka"])}
    p["dtc"] = p["dt"] * p["kroki"]
    p["co"] = int(round(float(KT["zapis_pol_co_s"]) / p["dt"]))
    return p


def index_status(rid):
    st = None
    for ln in (ROOT / "runs" / "INDEX.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            d = json.loads(ln)
            if d["run_id"] == rid:
                st = d["status"]
    return st


# ---------------- własne odczyty ----------------
TXT = {"chwila", "zdarzenia", "status", "sha_tn"}


def _konw(k, x):
    if k in TXT:
        return x
    if x in ("True", "False"):
        return x == "True"
    if x == "":
        return None
    try:
        return int(x)
    except ValueError:
        return float(x)


def csvr(p):
    """Księga, historia, dziennik iteracji: CSV z nagłówkiem (parser testu)."""
    with open(p, encoding="utf-8", newline="") as f:
        return [{k: _konw(k, v) for k, v in r.items()} for r in csv.DictReader(f)]


def strefy(case):
    s = _bez_naglowka(Path(case) / "constant" / "polyMesh" / "cellZones")
    Z = {}
    for m in re.finditer(r"(\w+)\s*\{\s*type\s+cellZone\s*;\s*cellLabels\s+List<label>\s*(\d+)\s*\(([^)]*)\)", s):
        Z[m.group(1)] = np.array(m.group(3).split(), int)
        assert Z[m.group(1)].size == int(m.group(2))
    return Z


def p0_(case):
    return float(re.search(r"internalField\s+uniform\s+([^;\s]+)\s*;", (Path(case) / "0" / "p").read_text(encoding="utf-8")).group(1))


def cd_val(cd, k):
    return re.search(rf"(?m)^{k}\s+([^;\s]+)\s*;", cd).group(1)


def cd_pkt(cd):
    m = re.search(r"probeLocations\s*\((.*?)\)\s*;", cd, flags=re.S)
    return np.array(re.findall(r"\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)", m.group(1)), float)


def cd_norm(cd):
    for k in ("deltaT", "writeInterval", "endTime"):
        cd = re.sub(rf"(?m)^{k}\s+[^;]+;", f"{k} X;", cd)
    return re.sub(r"probeLocations\s*\([^;]*\)\s*;", "probeLocations X;", cd, flags=re.S)


def serie_t(case, t0, dt, t1):
    """Parser testu: postProcessing/<obj>/<start>/<plik> z archiwum, sklejone po chwili startu; nagłówki położeń sond każdego pliku;
    kontrola: czas ściśle rosnący, kroki co Δt od t0 + Δt do t1 (zapis 6 cyfr), bez luk i powtórzeń."""
    sur = {}
    with tarfile.open(Path(case) / "postProcessing.tar.gz", "r:gz") as tf:
        for m in tf.getmembers():
            cz = m.name.split("/")
            if m.isfile() and len(cz) == 4 and cz[0] == "postProcessing":
                sur.setdefault((cz[1], cz[3]), []).append((float(cz[2]), tf.extractfile(m).read().decode("utf-8")))
    n = int(round((t1 - t0) / dt))
    ref = t0 + dt * np.arange(1, n + 1)
    out = {}
    for (obj, plik), lst in sur.items():
        lst.sort(key=lambda x: x[0])
        kol, rows, hdr = None, [], []
        for _, txt in lst:
            poz = []
            for ln in txt.splitlines():
                mm = re.match(r"#\s*Probe\s+\d+\s*\(\s*(\S+)\s+(\S+)\s+(\S+)\s*\)", ln)
                if mm:
                    poz.append([float(x) for x in mm.groups()])
                elif ln.startswith("#") and ln[1:].split()[:1] == ["Time"]:
                    kol = ln[1:].split()
                elif ln.strip() and not ln.startswith("#"):
                    rows.append([float(x) for x in ln.split()])
            if poz:
                hdr.append(np.array(poz))
        v = np.array(rows)
        t = v[:, 0]
        assert np.all(np.diff(t) > 0), (obj, str(case))
        assert t.size == n and np.all(np.abs(t - ref) <= 5e-6 * np.abs(ref) + 1e-15), (obj, t.size, n, str(case))
        out[obj] = {"t": t, "kol": kol, "v": v, "hdr": hdr, "n_plikow": len(lst)}
    return out


def col(s, obj, c):
    return s[obj]["v"][:, s[obj]["kol"].index(c)]


def sygnal(s, sid):
    if sid in SONDY:
        return s["sondy"]["v"][:, 1 + SONDY.index(sid)]
    if sid == "PANEL":
        return col(s, "panel", "areaAverage(p)")
    return col(s, f"{CH[sid]}_sr", "volAverage(p)")


@lru_cache(maxsize=None)
def PM(case):
    return pm(Path(case))


@lru_cache(maxsize=None)
def CC(case):
    return pole_C(Path(case))


@lru_cache(maxsize=None)
def VV(case):
    return pole_V(Path(case))


@lru_cache(maxsize=None)
def ZZ(case):
    return strefy(Path(case))


@lru_cache(maxsize=None)
def SER(case, t0, dt, t1):
    return serie_t(Path(case), t0, dt, t1)


def plat(M, nazwa):
    b = M["B"][nazwa]
    s0, nf = b["startFace"], b["nFaces"]
    S, c = sciany(M["P"], M["F"][s0:s0 + nf])
    return S, c, np.arange(s0, s0 + nf)


def slad(M, nazwa, x):
    """Ślad karty → ściana płata o najbliższym środku → komórka właściciela."""
    S, c, idx = plat(M, nazwa)
    k = int(np.argmin(np.linalg.norm(c - x, axis=1)))
    return int(idx[k]), int(M["own"][idx[k]]), float(np.linalg.norm(c[k] - x))


def punkty_sond(case):
    """Punkty sond przypadku (spec. §3.1): S1–S3 środek komórki właściciela ściany śladu (0/C), S4 punkt karty."""
    M, C = PM(str(case)), CC(str(case))
    return np.array([PKT[s] if s == "S4_otoczenie" else C[slad(M, KB["sondy"][s]["patch"], PKT[s])[1]] for s in SONDY])


def zawiera(M, cell, x, tol=1e-12):
    """Test zawierania (komórka wypukła, ściany płaskie): (x − środek ściany)·n_zewn ≤ 0 dla każdej ściany komórki."""
    fs = [(int(i), 1.0) for i in np.nonzero(M["own"] == cell)[0]] + [(int(i), -1.0) for i in np.nonzero(M["nei"] == cell)[0]]
    assert len(fs) >= 4, cell
    for i, sg in fs:
        X = M["P"][M["F"][i]]
        S = 0.5 * sum(np.cross(X[j] - X[0], X[j + 1] - X[0]) for j in range(1, len(X) - 1))
        d = x - X.mean(0)
        if float(np.dot(d, sg * S)) > tol * float(np.linalg.norm(S)) * max(1.0, float(np.linalg.norm(d))):
            return False
    return True


def komorka_testu(M, C, x, n=200):
    for c in np.argsort(np.linalg.norm(C - x, axis=1))[:n]:
        if zawiera(M, int(c), x):
            return int(c)
    return None


def metr(t, y, W):
    w = (t > 0) & (t <= W + 1e-9)
    tt, yy = t[w], y[w]
    assert tt.size and tt[-1] >= W - 1e-9
    i = int(np.argmax(yy))
    tc, yc = np.concatenate([[0.0], tt]), np.concatenate([[0.0], np.maximum(yy, 0.0)])
    return {"pik": float(yy[i]), "t_piku": float(tt[i]), "impuls": float(np.sum(0.5 * (yc[1:] + yc[:-1]) * np.diff(tc)))}


def regula(f, lim, szum=1e-4):
    f1, f2, f3 = (float(x) for x in f)
    d12, d23 = f2 - f1, f3 - f2
    eps = abs(d23) / abs(f3)
    upo = (abs(d12) <= szum * abs(f3) and abs(d23) <= szum * abs(f3)) or abs(d23) < abs(d12)
    return ("BLOCKED" if not upo else "FAIL" if eps > lim else "PASS"), eps


def mc(c):
    rng = np.random.default_rng(20261215)
    S = np.abs((rng.uniform(-1.0, 1.0, size=(10 ** 6, len(c))) * np.asarray(c, float)).sum(axis=1))
    return float(np.quantile(S, 0.95))


def zwolnienia(Kr):
    return [float(x.split("@")[1]) for r in Kr for x in (r["zdarzenia"] or "").split(";") if x.startswith("zwolnienie@")]


def zmiana(a, b):
    if a == 0.0 and b == 0.0:
        return 0.0
    return math.inf if a == 0.0 else abs(b / a - 1.0)


def blisko(a, b, rel=1e-9, ab=0.0):
    return abs(a - b) <= max(rel * max(abs(a), abs(b)), ab)


# ---------------- fixtures i ścieżki biegów ----------------
@pytest.fixture(scope="module")
def CS(k153cs_run):
    out, res = k153cs_run
    return out.resolve(), res


@pytest.fixture(scope="module")
def CO(k153c_run, CS):
    out, res = k153c_run
    assert res["K15_3cs"] == CS[0].name, (res["K15_3cs"], CS[0].name)
    return out.resolve(), res


def W_(res):
    return float(res["okno_s"])


def bdir(CS, r):
    """Katalog biegu: B = P1 K15.3b, P2 = P2 K15.3b, pozostałe = biegi K15.3cs."""
    if r == "B":
        return RB / "cfd" / "P1"
    if r == "P2":
        return RB / "cfd" / "P2"
    return CS[0] / "cfd" / r


def bcase(CS, r):
    return bdir(CS, r) / "case"


def bbaza(CS, r):
    if r in ("B", "P2"):
        return RB / "cfd" / "baza" / "case"
    return CS[0] / "cfd" / f"baza_{par(r).get('bazowy', r)}" / "case"


def t_start(CS, r):
    return int(J(bdir(CS, r) / "bieg.json")["start"]["i"]) * par("B" if r == "P2" else r)["dt"]


def seria(CS, r):
    t1 = 0.1 if r in ("B", "P2") else W_(CS[1])
    return SER(str(bcase(CS, r)), t_start(CS, r), par("B" if r == "P2" else r)["dt"], t1)


def ksiega(CS, r, f="ksiega.csv"):
    return csvr(bdir(CS, r) / f)


def praca_bledy(Kr, w, Vz):
    """Kontrola pracy klapy i źródła (S4): W₁ − W₂ = W M11; fvOptions odcinka = W₁, W₂ zastosowane i Q; W zastosowane w odcinku
    n+1 = W kroku n. Zwraca listę naruszeń (pusta = zgodne)."""
    zle = []
    sk = max([abs(x["W1_J"]) for x in Kr] + [1.0])
    for x in Kr:
        q = fv(w[x["krok"]]["constant/fvOptions"])
        if abs((x["W1_J"] - x["W2_J"]) - x["W_J"]) > 1e-12 * sk:
            zle.append((x["krok"], "W"))
        if abs(-q["praca_klapy_a"][0] * Vz[KL["port"]["a"]] * x["dt"] - x["W1_zast_J"]) > 1e-12 * sk:
            zle.append((x["krok"], "W1_zast"))
        if abs(q["praca_klapy_b"][0] * Vz[KL["port"]["b"]] * x["dt"] - x["W2_zast_J"]) > 1e-12 * sk:
            zle.append((x["krok"], "W2_zast"))
        if abs(q["zrodlo_ciepla"][0] * Vz[KL["zrodlo"]["strefa"]] * x["dt"] - x["Q_J"]) > 1e-12 * max(abs(x["Q_J"]), 1.0):
            zle.append((x["krok"], "Q"))
    for x, y in zip(Kr, Kr[1:]):
        if (y["W1_zast_J"], y["W2_zast_J"]) != (x["W1_J"], x["W2_J"]):
            zle.append((y["krok"], "przesuniecie"))
    return zle


def w_od(Kr, V):
    to, td = np.array([r["t_od"] for r in Kr], float), np.array([r["t_do"] for r in Kr], float)
    W1 = np.array([r["W1_zast_J"] for r in Kr], float)
    return lambda tq: (np.clip((np.atleast_1d(tq)[:, None] - to) / (td - to), 0.0, 1.0) * W1).sum(1) / V


# ======================= S1 =======================
def test_S1_wejscia_karta_INDEX(CS):
    out, res = CS
    assert res["rodzaj"] in ("ROBOCZY", "TECH")
    assert W_(res) == (KT["okno_robocze_s"] if res["rodzaj"] == "ROBOCZY" else KT["okno_s"])
    ws = res["wejscia_sha256"]
    for f in (KT_REL, SPEC, SPEC_UZ, f"runs/{K153B}/results.json", KT["wejscia"]["karta_siatek"]["plik"], KT["wejscia"]["karta_klapy"]["plik"],
              KL["wejscia"]["karta_B3"]["plik"], KL["wejscia"]["karta_zawiasu"]["plik"], KB["wejscia"]["karta_demo"]["plik"]):
        assert ws[f] == sha256_file(ROOT / f), f
    assert ws[f"runs/{K153B}/results.json"] == K153B_SHA and res["wejscia_po"] == {"zgodne": True, "zmienione": []}
    for n in ("karta_siatek", "karta_klapy"):
        assert sha256_file(ROOT / KT["wejscia"][n]["plik"]) == KT["wejscia"][n]["sha256"], n
    for k, (ho, hot) in H_LIT.items():
        assert (KT["siatki"][k]["h_obudowa_m"], KT["siatki"][k]["h_otoczenie_m"], KT["siatki"][k]["id"]) == (ho, hot, f"CFD_{k}"), k
    assert (KS["CFD"]["h_obudowa_m"], KS["CFD"]["h_otoczenie_m"], KS["CFD"]["id"]) == (0.08, 0.5, "CFD_h008")
    B = par("B")
    for os_, rr in KT["osie"].items():
        assert rr[1] == "B"
        for r in (rr[0], rr[2]):
            p = par(r)
            zm = (p["siatka"] != B["siatka"], abs(p["dt"] - B["dt"]) > 1e-18 or abs(p["dtc"] - B["dtc"]) > 1e-18)
            assert zm == ((True, False) if os_ == "h" else (False, True)), (os_, r, zm)
            if os_ == "czas":
                f = p["dt"] / B["dt"]
                assert min(abs(f - 2.0), abs(f - 0.5)) <= 1e-12 and abs(p["dtc"] / B["dtc"] - f) <= 1e-12, r
    assert [par(r)["siatka"] for r in KT["osie"]["h"]] == ["h0113", "h008", "h0057"] and par("T1")["dt"] > B["dt"] > par("T3")["dt"]
    assert all(par(r)["kroki"] == 20 for r in ("B",) + GLOWNE) and all(par(r)["kroki"] == 10 for r in POLKROKI)
    for r in ("B",) + BIEGI:
        p = par(r)
        for Wk in (KT["okno_s"], KT["okno_robocze_s"]):
            assert abs(Wk / p["dtc"] - round(Wk / p["dtc"])) <= 1e-9, (r, Wk)
        assert p["co"] % p["kroki"] == 0 and abs(p["co"] * p["dt"] - KT["zapis_pol_co_s"]) <= 1e-15, r
        q = res["parametry_biegow"][r]
        assert (q["siatka"], q["dt_s"], q["kroki"], q["co"]) == (p["siatka"], p["dt"], p["kroki"], p["co"]) and abs(q["dtc_s"] - p["dtc"]) <= 1e-18, r
    assert (index_status(K153B), index_status(K153A), index_status(K152B)) == ("ODEBRANY_WYNIK_FAIL", "ODEBRANY", "ODEBRANY")
    assert res["kontrole"]["S1"]["status"] == "PASS"


# ======================= S2 =======================
@pytest.mark.parametrize("lvl", tuple(POZIOMY))
def test_S2_siatka_poziomu(CS, lvl):
    out, res = CS
    src, case = out / "siatki" / lvl / "CFD" / "case", out / "cfd" / f"baza_{POZIOMY[lvl]}" / "case"
    Ms, Mc = PM(str(src)), PM(str(case))
    a, b = KB["otwor_przegrody"]["platy"]
    N = Ms["B"][a]["nFaces"]
    assert N > 0 and Ms["B"][b]["nFaces"] == N and Mc["B"][a]["nFaces"] == 0 and Mc["B"][b]["nFaces"] == 0, lvl
    assert [len(v) for v in Mc["FZ"].values()] == [N] and len(Mc["nei"]) == len(Ms["nei"]) + N
    nk = VV(str(case)).size
    assert VV(str(src)).size == nk
    Z = ZZ(str(case))
    zr = KB["strefa_zrodla"]["nazwa"]
    assert Z[zr].size > 0
    lg = (case / "log.checkMesh").read_text(encoding="utf-8", errors="replace")
    assert "Mesh OK." in lg and "***" not in lg
    Sa, Sb = plat(Mc, PA)[0], plat(Mc, PB)[0]
    Aa, Ab = float(np.linalg.norm(Sa, axis=1).sum()), float(np.linalg.norm(Sb, axis=1).sum())
    na, nb = Sa.sum(0) / np.linalg.norm(Sa.sum(0)), Sb.sum(0) / np.linalg.norm(Sb.sum(0))
    assert abs(Aa - Ab) <= 1e-12 * Aa and abs(float(na @ nb) + 1.0) <= 1e-12
    q = res["kontrole"]["S2"]["poziomy"][lvl]
    assert blisko(q["para_klapy"]["A_m2"], Aa, 1e-9) and q["para_klapy"]["n_scian"] == [len(Sa), len(Sb)]
    assert blisko(q["para_klapy"]["dA"], abs(Aa - Ab) / max(Aa, Ab), 1e-6, 1e-15)
    h = H_LIT[lvl][0]
    C = CC(str(case))
    sd = {s["sensor_id"]: s for s in q["sondy"]}
    for sid in SONDY[:3]:
        f, cell, d = slad(Mc, KB["sondy"][sid]["patch"], PKT[sid])
        assert d <= h and sd[sid]["komorka"] == cell and abs(sd[sid]["d_slad_sciana_m"] - d) <= 1e-12 and sd[sid]["ok"], (lvl, sid, d)
        assert np.max(np.abs(np.array(sd[sid]["punkt_m"]) - C[cell])) <= 1e-9
    lo = np.array([OT["x_od_m"], OT["y_od_m"], OT["z_od_m"]], float)
    assert np.all(PKT["S4_otoczenie"] > lo) and np.all(PKT["S4_otoczenie"] < lo + OT["bok_m"]) and sd["S4_otoczenie"]["ok"]
    assert (q["N_SZYCIE"], q["n_komorek"], q["n_scian_wewn"], q["platy_otworu_przed"], q["platy_otworu_po"]) == \
        (N, nk, [len(Ms["nei"]), len(Mc["nei"])], [N, N], [0, 0])
    assert q["faceZones"] == {k: len(v) for k, v in Mc["FZ"].items()}
    assert set(q["strefy"]) <= set(Z) and all(Z[z].size == n for z, n in q["strefy"].items())
    assert q["strefa_zrodla"]["n"] == Z[zr].size and blisko(q["strefa_zrodla"]["V_m3"], float(VV(str(case))[Z[zr]].sum()), 1e-9)
    assert q["sondy_tol_m"] == h and q["status"] == "PASS" and q["kontrole_K15_2b_ok"] and q["szycie_ok"]
    assert res["siatki"][lvl]["siatka"] == {"id": f"CFD_{lvl}", "h_obudowa_m": H_LIT[lvl][0], "h_otoczenie_m": H_LIT[lvl][1]}
    assert res["siatki"][lvl]["zgodna_siatka_otworu"] and not res["siatki"][lvl]["bledy"]


def test_S2_osie_r_i_tozsamosc_h008(CS):
    from arcflash import k06_8
    out, res = CS
    s2 = res["kontrole"]["S2"]
    N = [VV(str(out / "cfd" / f"baza_{POZIOMY[lv]}" / "case")).size for lv in ("h0113", "h008", "h0057")]
    r = [(N[1] / N[0]) ** (1.0 / 3.0), (N[2] / N[1]) ** (1.0 / 3.0)]
    assert N[0] < N[1] < N[2] and all(1.25 <= x <= 1.60 for x in r), (N, r)
    assert s2["N"] == N and all(blisko(a, b, 1e-12) for a, b in zip(s2["r_h"], r))
    assert all(blisko(a, b, 1e-12) for a, b in zip(k06_8.r_osi_h(N), r))        # funkcja wywoływana przez ocenę T09 (Z8)
    for f in ("points", "faces", "owner", "neighbour", "boundary"):           # h008 = siatka K15.2b (źródło P1), bajtowo
        assert (out / "siatki/h008/CFD/case/constant/polyMesh" / f).read_bytes() == \
            (ROOT / "runs" / K152B / "CFD/case/constant/polyMesh" / f).read_bytes(), f
    pmP1 = sorted(p for p in (RB / "cfd/baza/case/constant/polyMesh").iterdir() if p.is_file())
    assert len(pmP1) >= 7
    for r_ in ("T1", "T3"):                                                    # oś czasu: siatka = baza P1 (zszyta), bajtowo
        for f in pmP1:
            assert (out / "cfd" / f"baza_{r_}" / "case/constant/polyMesh" / f.name).read_bytes() == f.read_bytes(), (r_, f.name)
    assert s2["tozsamosc_h008_z_P1"]["ok"] and s2["status"] == "PASS"


# ======================= S3 =======================
@pytest.mark.parametrize("r", GLOWNE)
def test_S3_przypadek_bazowy_jak_P1(CS, r):
    out, res = CS
    bz, P1b = out / "cfd" / f"baza_{r}" / "case", RB / "cfd" / "baza" / "case"
    pin = J(RB / "results.json")["pliki_sha256"]
    p = par(r)
    for f in PLIKI_S3:
        assert (bz / f).read_bytes() == (P1b / f).read_bytes(), f
        if f"cfd/baza/case/{f}" in pin:
            assert sha256_file(P1b / f) == pin[f"cfd/baza/case/{f}"], f
    assert not (bz / "system/topoSetDict").exists() and not (P1b / "system/topoSetDict").exists()
    cd, cd0 = (bz / "system/controlDict").read_text(encoding="utf-8"), (P1b / "system/controlDict").read_text(encoding="utf-8")
    assert cd_norm(cd) == cd_norm(cd0) and cd_val(cd, "endTime") == cd_val(cd0, "endTime")
    assert float(cd_val(cd, "deltaT")) == p["dt"] and int(cd_val(cd, "writeInterval")) == p["kroki"]
    assert np.max(np.abs(cd_pkt(cd) - punkty_sond(bz))) <= 1e-9
    if p["siatka"] == "h008":
        for f in sorted(x for x in (P1b / "constant/polyMesh").iterdir() if x.is_file()):
            assert (bz / "constant/polyMesh" / f.name).read_bytes() == f.read_bytes(), f.name
    q = res["kontrole"]["S3"]["biegi"][r]
    assert q["status"] == "PASS" and q["deltaT"] == p["dt"] and q["writeInterval"] == p["kroki"] and not q["pliki_rozne"]


@pytest.mark.parametrize("r", BIEGI)
def test_S3_bieg_schematy_controlDict_naglowki_sond(CS, r):
    """Przypadek biegu (po pętli): schematy i gaz = P1; controlDict = P1 poza osią; nagłówki sond każdego katalogu startu = punkty
    sond siatki biegu (≤ 10⁻⁹ m)."""
    out, res = CS
    c, P1b = out / "cfd" / r / "case", RB / "cfd" / "baza" / "case"
    p = par(r)
    for f in PLIKI_S3[:4]:
        assert (c / f).read_bytes() == (P1b / f).read_bytes(), f
    cd = (c / "system/controlDict").read_text(encoding="utf-8")
    assert cd_norm(cd) == cd_norm((P1b / "system/controlDict").read_text(encoding="utf-8"))
    assert float(cd_val(cd, "deltaT")) == p["dt"] and int(cd_val(cd, "writeInterval")) == p["kroki"]
    pk = punkty_sond(bbaza(CS, r))
    assert np.max(np.abs(cd_pkt(cd) - pk)) <= 1e-9
    s = seria(CS, r)
    h = s["sondy"]["hdr"]
    assert len(h) == s["sondy"]["n_plikow"] > 0 and all(x.shape == (4, 3) and float(np.max(np.abs(x - pk))) <= 1e-9 for x in h)


# ======================= S4 =======================
@pytest.mark.parametrize("r", BIEGI)
def test_S4_bieg_reszty_zwolnienie_praca_energia_serie(CS, r):
    out, res = CS
    W, rob = W_(res), res["rodzaj"] == "ROBOCZY"
    b = J(bdir(CS, r) / "bieg.json")
    assert b["status"] == "OBLICZONE" and b["wynik"]["status"] == "ukonczony", r
    Kr, H, It = ksiega(CS, r), ksiega(CS, r, "historia.csv"), ksiega(CS, r, "iteracje.csv")
    t0 = t_start(CS, r)
    assert abs(Kr[0]["t_od"] - t0) <= 1e-12 and abs(Kr[-1]["t_do"] - W) <= 1e-12
    for x, y in zip(Kr, Kr[1:]):
        assert y["i_od"] == x["i_do"] and y["krok"] == x["krok"] + 1
    assert all(x["i_do"] - x["i_od"] == par(r)["kroki"] and abs(x["dt"] - par(r)["dtc"]) <= 1e-15 for x in Kr)
    # reszty przyjętego kandydata (ostatnia próba kroku: dwa ostatnie wiersze)
    mA = mp = 0.0
    for x in Kr:
        rows = [y for y in It if y["nr"] == x["krok"] and y["i_od"] == x["i_od"] and y["i_do"] == x["i_do"] and y["k"] >= 0]
        st = [j for j, y in enumerate(rows) if y["status"] == "start"]
        g = rows[st[-1]:]
        assert g[-1]["k"] == x["iteracje"] and len(g) >= 2, x["krok"]
        mA, mp = max(mA, abs(g[-1]["A_k"] - g[-2]["A_k"]) / A_MAX), max(mp, abs(g[-1]["dp_k"] - g[-2]["dp_k"]) / PROG)
    assert mA <= LIM_R and mp <= LIM_R, (r, mA, mp)
    ob = res["ocena_biegow"][r]
    assert ob["reszty"]["max_r_A"] == mA and ob["reszty"]["max_r_p"] == mp
    # zwolnienie raz (K8 K15.3b) albo — tylko przebieg roboczy — brak zwolnienia w oknie
    z = zwolnienia(Kr)
    if z:
        pierwszy = next(h["t_s"] for h in H if not h["zwolniony"] and h["plok_a_Pa"] - h["plok_b_Pa"] >= PROG)
        assert len(z) == 1 and abs(z[0] - pierwszy) <= 1e-12, (r, z, pierwszy)
    else:
        assert rob and max(h["theta_rad"] for h in H) == 0.0 and max(h["A_m2"] for h in H) == 0.0, r
    # praca raz: W₁ − W₂ = W M11; zastosowanie w odcinku n+1 = W kroku n; fvOptions odcinka = W₁, W₂ zastosowane
    bz = bbaza(CS, r)
    assert praca_bledy(Kr, wej(out, r), {zz: float(VV(str(bz))[ii].sum()) for zz, ii in ZZ(str(bz)).items()}) == [], r
    # energia źródła: kₚ·P·(czas łuku w [t₀; W])
    sc = KB["scenariusz_mocy"]
    t_l = max(0.0, min(float(sc["t_do_s"]), W) - max(float(sc["t_od_s"]), t0))
    Qocz = KP_CAL * float(sc["P_W"]) * t_l
    assert abs(sum(x["Q_J"] for x in Kr) - Qocz) <= 1e-9 * Qocz
    lg = (bdir(CS, r) / "case" / "log.rhoPimpleFoam").read_text(encoding="utf-8", errors="replace")
    assert "FOAM FATAL" not in lg
    seria(CS, r)                                         # serie wszystkich obiektów co Δt do końca okna (asercje parsera)
    q = res["kontrole"]["S4"]["biegi"][r]
    assert q["status"] == "PASS" and q["max_r_A"] == mA and q["bez_zwolnienia_w_oknie"] == (not z)


# ======================= S5 =======================
@pytest.mark.parametrize("r", POLKROKI)
def test_S5_start_polkroku(CS, r):
    from arcflash import k15_3c as m
    out, res = CS
    W = W_(res)
    rb = par(r)["bazowy"]
    st = J(bdir(CS, rb) / "bieg.json")["stany"]
    dts = par(rb)["dt"]
    c = max((x for x in st if st[x]["i"] * dts <= 0.5 * W + 1e-12), key=lambda x: st[x]["i"])
    i = int(st[c]["i"])
    z = zwolnienia(ksiega(CS, rb))
    if z:
        assert i * dts <= z[0] - KT["polkrok"]["odstep_od_zwolnienia_s"] + 1e-12
    assert m.start_polkroku(st, dts, W, z[0] if z else None, KT["polkrok"]["odstep_od_zwolnienia_s"])["chwila"] == c   # Z3
    b = J(bdir(CS, r) / "bieg.json")
    assert res["starty_polkrokow"][r]["chwila"] == c and b["start"]["i"] == i and b["start"]["chwila"] == c
    if i > 0:
        assert b["restart"]["sha256"] == st[c]["sha256"] == sha256_file(bdir(CS, rb) / "stany" / st[c]["plik"])
        assert b["restart_pliki_zgodne"] is True
        for f in ("p", "T", "U"):
            assert (bcase(CS, r) / c / f).read_bytes() == (bcase(CS, rb) / c / f).read_bytes(), f
    else:
        assert b["restart"] == {} and W < 2 * 0.01               # tylko okno robocze (stan 0); brak restartu = {} (k15_3b.py, jak P1)
    assert res["kontrole"]["S5"]["biegi"][r]["status"] == "PASS"


# ======================= S6 =======================
def test_S6_koszt(CS):
    out, res = CS
    s6 = res["kontrole"]["S6"]
    for r in BIEGI:
        It = ksiega(CS, r, "iteracje.csv")
        k = sum(x["i_do"] - x["i_od"] for x in It if x["status"] == "iteracja")
        n = VV(str(bbaza(CS, r))).size
        assert s6["kroki_solvera"][r] == k > 0 and s6["komorki"][r] == n, r
        cz = float(J(bdir(CS, r) / "bieg.json")["czas_wywolan_s"])
        assert s6["czas_wywolan_s"][r] == cz > 0 and blisko(s6["us_na_komorke_krok"][r], cz / (n * k) * 1e6, 1e-12)
        assert s6["wywolania"][r] == J(bdir(CS, r) / "bieg.json")["biegi_solvera"] > 0
    assert blisko(s6["suma_czasu_wywolan_h"], sum(s6["czas_wywolan_s"].values()) / 3600.0, 1e-12) and s6["status"] == "ZAPIS"


# ======================= S7: przypadki błędne od nowa z plików wejścia =======================
def test_S7_przypadki_bledne_z_plikow(CS):
    from arcflash import k15_3c as m
    out, res = CS
    X = out / "X"
    kx = J(X / "XS1_karta.json")
    assert kx["biegi"]["T1"]["siatka"] == "h0113" and json.dumps(dict(kx, biegi=dict(kx["biegi"], T1=KT["biegi"]["T1"])), sort_keys=True) == \
        json.dumps(KT, sort_keys=True)                                       # jedna zmiana względem karty
    with pytest.raises(m.K153cError) as e:
        m.kontrola_karty_T09(kx, ROOT)
    assert e.value.kod == "E_OS"
    a, b = (X / "XS4_results.json").read_bytes(), (RB / "results.json").read_bytes()
    assert len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1
    with pytest.raises(m.K153cError) as e:
        m.kontrola_wejsc(ROOT, X / "XS4_results.json")
    assert e.value.kod == "E_WEJSCIE"
    with pytest.raises(m.K153cError) as e:
        m.start_polkroku({"0": {"i": 0}, "0.01": {"i": 1000}, "0.02": {"i": 2000}, "0.03": {"i": 3000}}, 1e-5, 0.05, 0.024)
    assert e.value.kod == "E_PARAMETR"
    # XS2: siatka h0057 bez wymuszenia — ściany otworu niezgodne (punkty płata slave bez odpowiednika master ≤ 10⁻⁶ m)
    Mx = PM(str(X / "XS2" / "CFD" / "case"))
    pa, pb = KB["otwor_przegrody"]["platy"]
    Pa = np.unique(np.concatenate([Mx["F"][i] for i in plat(Mx, pa)[2]]))
    Pb = np.unique(np.concatenate([Mx["F"][i] for i in plat(Mx, pb)[2]]))
    d = np.array([np.min(np.linalg.norm(Mx["P"][Pa] - x, axis=1)) for x in Mx["P"][Pb]])
    assert Pa.size != Pb.size or float(d.max()) > 1e-6, (Pa.size, Pb.size, float(d.max()))
    s7 = res["kontrole"]["S7"]
    assert J(X / "X.json") == s7["przypadki"]
    assert {k: v["kod"] for k, v in s7["przypadki"].items()} == {"XS1": "E_OS", "XS2": "E_SIATKA", "XS3": "E_PARAMETR", "XS4": "E_WEJSCIE"}
    assert not list(X.rglob("log.rhoPimpleFoam")) and s7["starty_solvera"] == 0 and s7["n_ok"] == 4 and s7["status"] == "PASS"


# ======================= O1 =======================
def test_O1_wejscia_K15_3b_K15_3cs(CO, CS):
    out, res = CO
    cs, rs = CS
    for f, s in res["wejscia_sha256"].items():
        assert sha256_file(ROOT / f) == s, f
    assert res["wejscia_po"] == {"zgodne": True, "zmienione": []} and res["wejscia_sha256"][f"runs/{K153B}/results.json"] == K153B_SHA
    pin = J(RB / "results.json")["pliki_sha256"]
    for f, s in pin.items():                                   # wszystkie pliki przypięte K15.3b (zbiór szerszy niż czytany)
        assert sha256_file(RB / f) == s, f
    tp = "constant/thermophysicalProperties"
    assert sha256_file(RB / "cfd/baza/case" / tp) == rs["pliki_sha256"][f"cfd/baza_H1/case/{tp}"]
    Cb = CC(str(RB / "cfd/baza/case"))
    for k, n in enumerate("xyz"):
        s = (RB / "cfd/baza/case/0" / f"C{n}").read_text(encoding="utf-8")
        mm = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(", s)
        assert np.array_equal(np.array(s[mm.end():s.index(")", mm.end())].split(), float)[:int(mm.group(1))], Cb[:, k]), n
    for f, s in rs["pliki_sha256"].items():
        assert sha256_file(cs / f) == s, f
    assert rs["S"] == "PASS" and all(rs["kontrole"][k]["status"] in ("PASS", "ZAPIS") for k in ("S1", "S2", "S3", "S4", "S5", "S6", "S7"))
    import datetime as dt
    assert dt.datetime.fromisoformat(res["started"]) > dt.datetime.fromisoformat(rs["finished"])
    assert res["rodzaj"] == rs["rodzaj"] and W_(res) == W_(rs)
    if rs["rodzaj"] == "TECH":
        assert index_status(cs.name) == "ODEBRANY_TECH"
    assert res["kontrole"]["O1"]["status"] == "PASS"


# ======================= O2: T16 =======================
@pytest.fixture(scope="module")
def SB(CO, CS):
    """Seria P1 (0; 0,1] s parserem testu, sensor.json i sondy.csv oceny."""
    out, res = CO
    with open(out / "sondy.csv", encoding="utf-8", newline="") as f:
        rek = list(csv.DictReader(f, delimiter=";"))
    return {"s": seria(CS, "B"), "meta": J(out / "sensor.json"), "rek": rek, "bz": RB / "cfd/baza/case",
            "pola": {c: pole_chwili(RB / "cfd/P1/case", c, "p", VV(str(RB / "cfd/baza/case")).size) for c in CHWILE_P1}}


def test_O2_T16_polozenie_rekordy_wartosci(CO, SB):
    out, res = CO
    bz = SB["bz"]
    M, C = PM(str(bz)), CC(str(bz))
    hdr = SB["s"]["sondy"]["hdr"]
    assert len(hdr) == SB["s"]["sondy"]["n_plikow"] == 500 and all(np.array_equal(h, hdr[0]) for h in hdr)
    meta = SB["meta"]["sondy"]
    cel = {}
    for j, sid in enumerate(SONDY):
        q = meta[sid]
        if sid != "S4_otoczenie":                                            # (a) przyścienne K06.7
            f, cell, d = slad(M, KB["sondy"][sid]["patch"], PKT[sid])
            assert d <= 0.08 and q["sciana_nr"] == f and q["komorka"] == cell and q["plat"] == KB["sondy"][sid]["patch"], sid
            assert np.max(np.abs(hdr[0][j] - C[cell])) <= 1e-9
        else:                                                                # (a′) punktowa: test zawierania
            cell = q["komorka"]
            assert zawiera(M, cell, PKT[sid]) and np.max(np.abs(hdr[0][j] - PKT[sid])) <= 1e-9
            assert komorka_testu(M, C, PKT[sid]) == cell
        assert np.max(np.abs(np.array(q["punkt_m"]) - C[cell])) <= 1e-9 and q["blad_pozycji_m"] <= q["prog_pozycji_m"]
        assert blisko(q["prog_pozycji_m"], 0.008 if sid != "S4_otoczenie" else 0.05, 1e-12)
        cel[sid] = cell
    # (b) rekordy dla każdego ID i kroku, flagi OK; komórka rekordu = komórka sondy
    tk = 1e-5 * np.arange(1, 10001)
    for sid in SONDY:
        rr = [x for x in SB["rek"] if x["sensor_id"] == sid]
        assert len(rr) == 10000 and all(x["flaga"] == "OK" for x in rr), sid
        assert np.max(np.abs(np.array([float(x["t_s"]) for x in rr]) - tk)) <= 1e-12
        assert {int(x["komorka"]) for x in rr} == {cel[sid]}, sid
    # (c) wartość sondy = p komórki z pola w 10 chwilach (≤ 1% rozpiętości pola)
    t = SB["s"]["sondy"]["t"]
    for sid in SONDY:
        v = sygnal(SB["s"], sid)
        for c, p in SB["pola"].items():
            jj = int(np.argmin(np.abs(t - float(c))))
            assert abs(t[jj] - float(c)) <= 1e-9 and abs(v[jj] - p[cel[sid]]) <= 0.01 * (p.max() - p.min()), (sid, c)
    o2 = res["kontrole"]["O2"]
    assert o2["status"] == "PASS" and o2["b"]["n_krokow"] == 10000 and all(o2["a"][s] == "PASS" and o2["c"][s] == "OK" for s in SONDY)


# ======================= O3: T47 =======================
def test_O3_T47_operatory_odniesienie(CO, SB):
    out, res = CO
    bz, s = SB["bz"], SB["s"]
    M = PM(str(bz))
    V, Z = VV(str(bz)), ZZ(str(bz))
    S, _, idx = plat(M, "panel_y_max")
    Af, own = np.linalg.norm(S, axis=1), M["own"][idx]
    t = s["sondy"]["t"]
    mx = {}
    for c, p in SB["pola"].items():
        jj = int(np.argmin(np.abs(t - float(c))))
        ref = {sid: p[SB["meta"]["sondy"][sid]["komorka"]] for sid in SONDY}
        ref["PANEL"] = float(np.sum(p[own] * Af) / np.sum(Af))
        for k, z in CH.items():
            ref[k] = float(np.sum(p[Z[z]] * V[Z[z]]) / np.sum(V[Z[z]]))
        for sid, x in ref.items():
            mx[sid] = max(mx.get(sid, 0.0), abs(sygnal(s, sid)[jj] - x))
    assert all(v <= 1.0 for v in mx.values()), mx                            # (a) ±1 Pa
    p0 = p0_(bz)
    assert float(SB["pola"]["0.05"][Z["przedzial_luku"]].mean()) - p0 > 1e4   # nadciśnienie w chwilach porównania ≫ próg 1 Pa
    # THETA: historia przyjęta = θ księgi (≤ 10⁻¹²); scena/klapa.csv K15.3b = historia (R10)
    H, Kr = csvr(RB / "cfd/P1/historia.csv"), csvr(RB / "cfd/P1/ksiega.csv")
    th = {round(h["t_s"], 12): h["theta_rad"] for h in H}
    assert max(abs(th[round(x["t_do"], 12)] - x["theta"]) for x in Kr) <= 1e-12 and max(th.values()) > 0.1
    kc = csvr(RB / "scena/klapa.csv")
    assert len(kc) > 100 and max(abs(th[round(x["t_s"], 12)] - x["theta_rad"]) for x in kc) <= 1e-12
    rt = [x for x in SB["rek"] if x["sensor_id"] == "THETA"]
    assert len(rt) == len(H) and max(abs(th[round(float(x["t_s"]), 12)] - float(x["wartosc"])) for x in rt) <= 1e-12
    # (b) 100% rekordów: typ, operator, czas, nośnik, źródło, SHA źródła
    sha_tar, sha_h = sha256_file(RB / "cfd/P1/case/postProcessing.tar.gz"), sha256_file(RB / "cfd/P1/historia.csv")
    assert len(SB["rek"]) == 8 * 10000 + len(H)
    for x in SB["rek"]:
        assert all(x[k] for k in ("typ_obserwacji", "operator", "t_s", "nosnik", "zrodlo", "zrodlo_sha256")), x
        assert x["zrodlo_sha256"] == (sha_h if x["sensor_id"] == "THETA" else sha_tar)
    op = {x["sensor_id"]: (x["typ_obserwacji"], x["operator"]) for x in SB["rek"]}
    assert op == {**{sid: ("wartosc_lokalna", "wartosc_komorki") for sid in SONDY}, "PANEL": ("srednia_powierzchniowa", "srednia_wazona_polem"),
                  **{k: ("srednia_komory", "srednia_wazona_objetoscia") for k in CH}, "THETA": ("kat_zawiasu", "historia_przyjeta_M12")}
    # (c) sondy_cisnienia.csv: p_rise i p_gauge z odniesieniem słownym i liczbowym
    pot = float(KB["fluid"]["initial_p_abs_Pa"])
    with open(out / "sondy_cisnienia.csv", encoding="utf-8", newline="") as f:
        sc = list(csv.DictReader(f, delimiter=";"))
    assert len(sc) == 8 * 10000
    for x in sc:
        p = float(x["p_Pa"])
        assert float(x["p_rise_Pa"]) == p - p0 and float(x["p_gauge_Pa"]) == p - pot
        assert repr(p0) in x["odniesienie_rise"] and "0/p" in x["odniesienie_rise"] and repr(pot) in x["odniesienie_gauge"]
    o3 = res["kontrole"]["O3"]
    assert o3["status"] == "PASS" and o3["d"] == "PASS" and all(abs(o3["a_max_roznica_Pa"][k] - v) <= 1e-9 for k, v in mx.items())


# ======================= O4: kryterium C (R4) =======================
def _kryterium_C(CS, r, W):
    bz = bbaza(CS, r)
    g = gaz(bz)
    kap, T0, p0 = g["kappa"], g["T0"], g["p0"]
    Kr = ksiega(CS, r)
    Z, V = ZZ(str(bz)), VV(str(bz))
    Vl = float(V[Z["przedzial_luku"]].sum())
    b = J(bdir(CS, r) / "bieg.json")
    assert blisko(b["uklad"]["V_m3"]["przedzial_luku"], Vl, 1e-12)
    wf = w_od(Kr, Vl)
    s = seria(CS, r)
    out = {"seria": {}, "komorki": {}}
    for z in OBUDOWA:
        t, pz, Tz = s[f"{z}_min"]["t"], col(s, f"{z}_min", "min(p)"), col(s, f"{z}_min", "min(T)")
        dk = Tz - T0 * (pz / p0) ** kap + (kap * wf(t) * Tz / pz if z == "przedzial_luku" else 0.0)
        mm = t <= W + 1e-12
        out["seria"][z] = (float(dk[mm].min()), int((dk[mm] < PROG_C).sum()))
    t0, n = t_start(CS, r), V.size
    for c in sorted((x.name for x in bcase(CS, r).iterdir() if x.is_dir() and re.fullmatch(r"[0-9.]+", x.name) and x.name != "0"), key=float):
        tc = float(c)
        if t0 + 1e-12 < tc <= W + 1e-12 and abs(tc / 0.01 - round(tc / 0.01)) <= 1e-9:
            p, T = pole_chwili(bcase(CS, r), c, "p", n), pole_chwili(bcase(CS, r), c, "T", n)
            w = float(wf(tc)[0])
            out["komorki"][c] = {}
            for z in OBUDOWA:
                i = Z[z]
                dk = T[i] - T0 * (p[i] / p0) ** kap + (kap * w * T[i] / p[i] if z == "przedzial_luku" else 0.0)
                out["komorki"][c][z] = (float(dk.min()), int((dk < PROG_C).sum()))
    return out


@pytest.mark.parametrize("r", BIEGI)
def test_O4_kryterium_C_biegu(CO, CS, r):
    out, res = CO
    W = W_(res)
    k = _kryterium_C(CS, r, W)
    q = res["kontrole"]["O4"]["biegi"][r]
    ok = True
    for z, (mn, nb) in k["seria"].items():
        assert abs(q["seria"][z]["min_K"] - mn) <= 1e-9 and q["seria"][z]["n_ponizej"] == nb, (r, z)
        ok = ok and mn >= PROG_C
    assert sorted(q["komorki"], key=float) == sorted(k["komorki"], key=float) and len(k["komorki"]) >= 1
    for c, zz in k["komorki"].items():
        for z, (mn, nb) in zz.items():
            assert abs(q["komorki"][c][z]["min_K"] - mn) <= 1e-9 and q["komorki"][c][z]["n_ponizej"] == nb, (r, c, z)
            ok = ok and mn >= PROG_C
    assert q["status"] == ("PASS" if ok else "FAIL")


def test_O4_status_i_B_informacyjnie(CO, CS):
    out, res = CO
    o4 = res["kontrole"]["O4"]
    assert o4["status"] == ("PASS" if all(o4["biegi"][r]["status"] == "PASS" for r in BIEGI) else "FAIL")
    k = _kryterium_C(CS, "B", W_(res))
    for z, (mn, nb) in k["seria"].items():
        assert abs(o4["B_informacyjnie"]["seria"][z]["min_K"] - mn) <= 1e-9, z


# ======================= O5: półkrok (R9) =======================
def _piki(CS, r, t_od, W):
    Kr = [x for x in ksiega(CS, r) if x["t_od"] >= t_od - 1e-12 and x["t_do"] <= W + 1e-12]
    s = seria(CS, r)
    t = s["sondy"]["t"]
    w = (t > t_od + 1e-12) & (t <= W + 1e-12)
    p0 = p0_(bcase(CS, r))
    o = {"pik_mdot_kg_s": float(max([abs(0.5 * (x["mdot_s"] + x["mdot_e"])) for x in Kr] + [0.0]))}
    for k in ("CH_LUK", "CH_WYL", "PANEL"):
        o[f"pik_nadcisnienia_{k}_Pa"] = float((sygnal(s, k)[w] - p0).max())
    return o


def test_O5_polkrok_na_nadcisnieniu(CO, CS):
    out, res = CO
    W = W_(res)
    o5 = res["kontrole"]["O5"]
    ok = True
    for a, b in KT["polkroki"]:
        t_od = t_start(CS, b) if b in POLKROKI else 0.0
        pa, pb = _piki(CS, a, t_od, W), _piki(CS, b, t_od, W)
        q = o5["pary"][f"{a}->{b}"]
        assert q["okno_s"] == [t_od, W]
        for k in pa:
            zm = zmiana(pa[k], pb[k])
            assert blisko(q["piki"][k]["krok"], pa[k], 1e-12) and blisko(q["piki"][k]["polkrok"], pb[k], 1e-12), (a, b, k)
            assert (q["piki"][k]["zmiana"] == zm) if math.isinf(zm) else abs(q["piki"][k]["zmiana"] - zm) <= 1e-12, (a, b, k)
            ok = ok and zm <= LIM_PK
        assert pa["pik_nadcisnienia_CH_LUK_Pa"] > 100.0                     # nadciśnienie widoczne dla kryterium
    t_p2 = t_start(CS, "P2")
    if W > t_p2 + 1e-12:
        pa, pb = _piki(CS, "B", t_p2, W), _piki(CS, "P2", t_p2, W)
        for k in pa:
            assert blisko(o5["P1_P2"]["piki"][k]["polkrok"], pb[k], 1e-12)
            ok = ok and zmiana(pa[k], pb[k]) <= LIM_PK
    else:
        assert o5["P1_P2"] is None
    assert o5["status"] == ("PASS" if ok else "FAIL")


# ======================= O6, O7: T09 =======================
@pytest.fixture(scope="module")
def MT(CO, CS):
    """Metryki parserem testu: pik i impuls p − p₀ w (0; W] dla B, H1, H3, T1, T3 i wszystkich sygnałów."""
    W = W_(CO[1])
    out = {}
    for r in ("B",) + GLOWNE:
        s = seria(CS, r)
        p0 = p0_(bcase(CS, r))
        out[r] = {sid: metr(s["sondy"]["t"], sygnal(s, sid) - p0, W) for sid in list(SONDY) + ["PANEL"] + list(CH)}
    return out


def test_O6_O7_T09_regula_osie_waznosc(CO, CS, MT):
    out, res = CO
    T = res["T09"]
    for r, mm in MT.items():                                                 # O9: metryki = wyniki (≤ 10⁻⁹ wzgl.)
        for sid, v in mm.items():
            q = T["metryki"][r][sid]
            assert blisko(q["pik_Pa"], v["pik"], 1e-9, 1e-12) and blisko(q["impuls_Pa_s"], v["impuls"], 1e-9, 1e-15), (r, sid)
            assert abs(q["t_piku_s"] - v["t_piku"]) <= 1e-12
    # spójność osi z plików przypadków; r osi
    N = {r: VV(str(bbaza(CS, r))).size for r in ("B",) + GLOWNE}
    dts = {r: float(cd_val((bcase(CS, r) / "system/controlDict").read_text(encoding="utf-8"), "deltaT")) for r in ("B",) + GLOWNE}
    dtc = {r: ksiega(CS, r)[0]["dt"] for r in ("B",) + GLOWNE}
    own_sha = {r: sha256_file(bcase(CS, r) / "constant/polyMesh/owner") for r in ("B",) + GLOWNE}
    h, c = KT["osie"]["h"], KT["osie"]["czas"]
    assert len({dts[r] for r in h}) == 1 and len({dtc[r] for r in h}) == 1 and N[h[0]] < N[h[1]] < N[h[2]]
    assert len({(N[r], own_sha[r]) for r in c}) == 1 and all(abs(dtc[c[i]] / dtc[c[i + 1]] - dts[c[i]] / dts[c[i + 1]]) <= 1e-12 for i in range(2))
    r_os = {"h": [(N[h[1]] / N[h[0]]) ** (1 / 3), (N[h[2]] / N[h[1]]) ** (1 / 3)], "czas": [dts[c[0]] / dts[c[1]], dts[c[1]] / dts[c[2]]]}
    wazne = T["wazne"]
    o4, o5 = res["kontrole"]["O4"], res["kontrole"]["O5"]
    for r in GLOWNE:                                                         # ważność = kryterium C i półkrok (§4.3)
        pk = [f"{a}->{b}" for a, b in KT["polkroki"] if (b if a == "B" else a) == r]
        pol = [b for a, b in KT["polkroki"] if a == r and b in POLKROKI]
        ok = o4["biegi"][r]["status"] == "PASS" and all(o5["pary"][x]["status"] == "PASS" for x in pk) and \
            all(o4["biegi"][x]["status"] == "PASS" for x in pol)
        assert wazne[r] == ok, r
    assert wazne["B"] == (o4["B_informacyjnie"]["status"] == "PASS" and (o5["P1_P2"] is None or o5["P1_P2"]["status"] == "PASS"))
    wer = {"h": [], "czas": []}
    for os_, lim in (("h", LIM_H), ("czas", LIM_T)):
        rr = KT["osie"][os_]
        for sid in KT["sygnaly_T09"]:
            q = T["reguly"][f"{os_}|{sid}"]
            assert all(blisko(a, b, 1e-12) for a, b in zip((q["r21"], q["r32"]), r_os[os_])), (os_, sid)
            for met in ("pik", "impuls"):
                w, eps = regula([MT[r][sid][met] for r in rr], lim)
                assert q[met]["werdykt"] == w and blisko(q[met]["eps23"], eps, 1e-9, 1e-15), (os_, sid, met)
                ww = "BLOCKED" if not all(wazne[r] for r in rr) else w
                assert T["oceny"][f"{os_}|{sid}|{met}"]["werdykt"] == ww
                wer[os_].append(ww)
    agg = lambda x: "FAIL" if "FAIL" in x else "BLOCKED" if "BLOCKED" in x else "PASS"
    assert res["kontrole"]["O6"]["status"] == agg(wer["h"]) and res["kontrole"]["O7"]["status"] == agg(wer["czas"])
    assert T["werdykt"] == agg(wer["h"] + wer["czas"]) and len(wer["h"] + wer["czas"]) == 16


# ======================= O8: U95 =======================
def test_O8_U95_odtworzone(CO, CS, MT):
    out, res = CO
    W = W_(res)
    U = res["kontrole"]["O8"]["U95"]
    assert set(U) == set(KT["sygnaly_T09"]) and all(set(v) == {"pik", "impuls", "krzywa"} for v in U.values())
    sB, p0B = seria(CS, "B"), p0_(bcase(CS, "B"))
    tB = sB["sondy"]["t"]
    wB = (tB > 0) & (tB <= W + 1e-9)
    for sid in KT["sygnaly_T09"]:
        for met in ("pik", "impuls"):
            b = MT["B"][sid][met]
            c = [abs(MT["H3"][sid][met] - b) / b, abs(MT["T3"][sid][met] - b) / b]
            q = U[sid][met]
            assert blisko(q["c_h"], c[0], 1e-6, 1e-15) and blisko(q["c_czas"], c[1], 1e-6, 1e-15), (sid, met)
            assert abs(q["U95"] - mc([q["c_h"], q["c_czas"]])) <= 1e-12 and q["U95"] >= 0 and math.isfinite(q["U95"])
            assert blisko(q["suma_liniowa"], q["c_h"] + q["c_czas"], 1e-12)
            assert blisko(q["rss_2sigma"], 2.0 * math.sqrt((q["c_h"] ** 2 + q["c_czas"] ** 2) / 3.0), 1e-12)
        fB = sygnal(sB, sid)[wB] - p0B
        cc = []
        for r in ("H3", "T3"):
            s = seria(CS, r)
            ta = s["sondy"]["t"]
            ix = {round(float(x), 9): i for i, x in enumerate(ta)}
            k = np.array([ix[round(float(x), 9)] for x in tB[wB]])
            fa = sygnal(s, sid)[k] - p0_(bcase(CS, r))
            cc.append(float(np.sqrt(np.mean((fa - fB) ** 2)) / (fB.max() - fB.min())))
        q = U[sid]["krzywa"]
        assert blisko(q["c_h"], cc[0], 1e-9, 1e-15) and blisko(q["c_czas"], cc[1], 1e-9, 1e-15), sid
        assert abs(q["U95"] - mc([q["c_h"], q["c_czas"]])) <= 1e-12 and blisko(q["zakres_B_Pa"], float(fB.max() - fB.min()), 1e-12)
    assert res["kontrole"]["O8"]["status"] == "PASS"


def test_O9_drugi_parser_modulu(CO):
    out, res = CO
    o9 = res["kontrole"]["O9"]
    assert o9["n_porownan"] == 5 * 4 * 2 + 4 * 2 and o9["niezgodne"] == [] and o9["status"] == "PASS" and o9["tolerancja_wzgl"] == 1e-9


# ======================= O10: przypadki błędne od nowa z plików =======================
def test_O10_przypadki_bledne_z_plikow(CO, CS, SB):
    from arcflash import k06_8, zbieznosc
    from arcflash import k15_3c as m
    out, res = CO
    W = W_(res)
    P = res["kontrole"]["O10"]["przypadki"]
    bz = SB["bz"]
    M, C = PM(str(bz)), CC(str(bz))
    x4 = PKT["S4_otoczenie"]
    # XO1: najbliższy środek ≠ komórka zawierająca; wartość sondy ≠ p najbliższej komórki (> 1 Pa)
    nb = int(np.argmin(np.linalg.norm(C - x4, axis=1)))
    cell = SB["meta"]["sondy"]["S4_otoczenie"]["komorka"]
    assert nb != cell and not zawiera(M, nb, x4)
    t, v = SB["s"]["sondy"]["t"], sygnal(SB["s"], "S4_otoczenie")
    dmax = max(abs(v[int(np.argmin(np.abs(t - float(c))))] - p[nb]) for c, p in SB["pola"].items())
    assert dmax > 1.0 and P["XO1"]["kod"] == "E_SONDY" and P["XO1_szczegoly"]["komorka_najblizszego_srodka"] == nb
    assert abs(P["XO1_szczegoly"]["max_roznica_Pa"] - dmax) <= 1e-9
    # XO2: punkt poza obrysem siatki
    assert 9.0 > M["P"][:, 2].max()
    from arcflash import encje
    pmm = encje.czytaj_polymesh(bz)
    with pytest.raises(m.K153cError) as e:
        m.komorka_zawierajaca(pmm, C, [x4[0], x4[1], 9.0])
    assert e.value.kod == "E_SONDA_POZA_DOMENA" == P["XO2"]["kod"]
    with pytest.raises(m.K153cError) as e:
        m.operator("wartosc_lokalna", "zerod_serie")
    assert e.value.kod == "E_TYP_OBSERWACJI" == P["XO3"]["kod"]
    # XO4: seria bez wiersza 0,0251 s → dokładnie jeden rekord E_BRAK_PROBKI w tej chwili
    k = int(np.argmin(np.abs(t - 0.0251)))
    r_ = m.rekordy_serii("S1_wyl", "wartosc_lokalna", "openfoam_probes", 1e-5 * np.arange(1, 10001), np.delete(t, k),
                         np.delete(sygnal(SB["s"], "S1_wyl"), k), ["t"] * (t.size - 1), {}, "test", "-")
    zle = [x for x in r_ if x["flaga"] != "OK"]
    assert len(zle) == 1 and abs(zle[0]["t_s"] - 0.0251) <= 1e-12 and zle[0]["flaga"] == "E_BRAK_PROBKI" == P["XO4"]["kod"]
    # XO5: wiersz iteracji nieprzyjętej (ostatnia próba kroku z ≥ 2 iteracjami, nie ostatni wiersz); przyjęty → θ księgi
    Kr, It = csvr(RB / "cfd/P1/ksiega.csv"), csvr(RB / "cfd/P1/iteracje.csv")
    x = next(y for y in Kr if y["iteracje"] >= 2)
    rows = [y for y in It if y["nr"] == x["krok"] and y["i_od"] == x["i_od"] and y["i_do"] == x["i_do"] and y["k"] >= 0]
    g = rows[[j for j, y in enumerate(rows) if y["status"] == "start"][-1]:]
    with pytest.raises(m.K153cError) as e:
        m.theta_z_iteracji(It, g[-2], Kr)
    assert e.value.kod == "E_HISTORIA_NIEPRZYJETA" == P["XO5"]["kod"]
    assert m.theta_z_iteracji(It, g[-1], Kr) == x["theta"]
    w, _ = regula([100.0, 100.5, 102.0], LIM_H)
    o = zbieznosc.ocena_osi([100.0, 100.5, 102.0], LIM_H, 1.4, 1.4)
    assert w == o["werdykt"] == "BLOCKED" and o["kod"] == "E_NIEUPORZADKOWANA" == P["XO6"]["kod"]
    for c in ([float("nan"), 0.01], [-0.01, 0.01]):
        with pytest.raises(k06_8.K068Error) as e:
            m.u95_skladnikow(c)
        assert e.value.kod == "E_SKLADNIK" == P["XO7"]["kod"]
    tt = t[t <= W + 1e-12]
    with pytest.raises(zbieznosc.ZbieznoscError) as e:
        zbieznosc.pik_impuls(tt, sygnal(SB["s"], "S1_wyl")[:tt.size] - p0_(bz), (0.0, W + 0.01))
    assert e.value.kod == "E_OKNO" == P["XO8"]["kod"]
    # XO9: pole innej siatki (H1) w ocenie komórek kryterium C
    cs = CS[0]
    ch = min((y for y in (cs / "cfd/H1/case").iterdir() if y.is_dir() and y.name != "0" and re.fullmatch(r"[0-9.]+", y.name)), key=lambda y: float(y.name))
    assert pole_chwili(cs / "cfd/H1/case", ch.name, "p", VV(str(bbaza(CS, "H1"))).size).size != V_P1(bz)
    g_ = gaz(bz)
    with pytest.raises(m.K153cError) as e:
        m.komorki_C(ch, V_P1(bz), {z: ZZ(str(bz))[z] for z in OBUDOWA}, C, np.zeros((1, 3)), 0.0, g_["kappa"], g_["T0"], g_["p0"])
    assert e.value.kod == "E_POLE" == P["XO9"]["kod"]
    assert all(P[f"XO{i}"]["status"] == "PASS" for i in range(1, 10)) and res["kontrole"]["O10"]["n_ok"] == 9
    assert J(out / "X" / "X.json") == P and res["kontrole"]["O10"]["status"] == "PASS"


def V_P1(bz):
    return VV(str(bz)).size


# ======================= O11: scena =======================
def test_O11_scena_csv_i_obraz(CO, CS):
    out, res = CO
    W = W_(res)
    o11 = res["kontrole"]["O11"]
    kol = list(SONDY) + ["PANEL"] + list(CH)
    for r in ("B",) + GLOWNE:
        f = out / "scena" / f"t09_{r}.csv"
        a = np.loadtxt(f, delimiter=",", skiprows=1, ndmin=2)
        s = seria(CS, r)
        t = s["sondy"]["t"]
        w = (t > 0) & (t <= W + 1e-12)
        assert a.shape == (int(round(W / par(r)["dt"])), 1 + len(kol)) and np.all(np.isfinite(a)), r
        assert np.array_equal(a[:, 0], t[w])
        p0 = p0_(bcase(CS, r))
        for j, k in enumerate(kol):
            assert np.max(np.abs(a[:, 1 + j] - (sygnal(s, k)[w] - p0))) <= 1e-9, (r, k)
        assert o11["pliki"][f.name] == sha256_file(f)
    U = res["kontrole"]["O8"]["U95"]
    with open(out / "scena" / "u95_dyskretyzacji.csv", encoding="utf-8", newline="") as f:
        rr = list(csv.DictReader(f))
    assert len(rr) == 12 and all(float(x["U95"]) == U[x["sygnal"]][x["metryka"]]["U95"] for x in rr)
    assert o11["obraz"]["sha256"] == sha256_file(out / "K15_3c.png") and (out / "K15_3c.png").stat().st_size > 10000
    assert o11["status"] == "PASS" and o11["okno_s"] == W


# ======================= Y: results = dysk, agregaty =======================
def test_Y_results_zgodne_z_dyskiem(CO, CS):
    for out, res in (CS, CO):
        for f, h in res["pliki_sha256"].items():
            assert sha256_file(out / f) == h, f
    cs, rs = CS
    for r in GLOWNE:                                                         # R10: SHA obejmuje thermophysicalProperties
        assert f"cfd/baza_{r}/case/constant/thermophysicalProperties" in rs["pliki_sha256"]
    for r in BIEGI:
        assert f"cfd/{r}/case/constant/thermophysicalProperties" in rs["pliki_sha256"]
        assert f"cfd/{r}/ksiega.csv" in rs["pliki_sha256"] and f"cfd/{r}/case/postProcessing.tar.gz" in rs["pliki_sha256"]
    assert rs["S"] == ("PASS" if all(rs["kontrole"][k]["status"] in ("PASS", "ZAPIS") for k in ("S1", "S2", "S3", "S4", "S5", "S6", "S7")) else "FAIL")
    out, res = CO
    K = res["kontrole"]
    assert res["T16"] == ("PASS" if K["O1"]["status"] == K["O2"]["status"] == "PASS" else "FAIL")
    assert res["T47"] == ("PASS" if K["O1"]["status"] == K["O3"]["status"] == K["O10"]["status"] == "PASS" else "FAIL")
    wiar = all(K[c]["status"] == "PASS" for c in ("O1", "O8", "O9", "O11"))
    assert res["T09_wiersz"] == (res["T09"]["werdykt"] if wiar else "FAIL")
    assert "scenariusz zadany" in res["etykieta"] and res["rodzaj"] == rs["rodzaj"]
    for f in ("sondy.csv", "sensor.json", "sondy_cisnienia.csv", "t09/metryki.csv", "K15_3c.png", "scena/u95_dyskretyzacji.csv"):
        assert f in res["pliki_sha256"], f


# ======================= M: funkcje modułu na danych z dysku =======================
def test_M_komorka_zawierajaca_S4(CO, SB):
    """Z1: komórka S4 z modułu = komórka zawierająca z testu (≠ najbliższy środek)."""
    from arcflash import encje
    from arcflash import k15_3c as m
    bz = SB["bz"]
    M, C = PM(str(bz)), CC(str(bz))
    own = komorka_testu(M, C, PKT["S4_otoczenie"])
    assert own is not None and m.komorka_zawierajaca(encje.czytaj_polymesh(bz), C, PKT["S4_otoczenie"]) == own
    assert own != int(np.argmin(np.linalg.norm(C - PKT["S4_otoczenie"], axis=1)))


def test_M_kryterium_C_komorek_P1_0_05():
    """Z2, Z12: m.komorki_C na polu P1 w 0,05 s (po zwolnieniu, w > 0) = rachunek testu w obu przedziałach."""
    from arcflash import k15_3c as m
    bz, c = RB / "cfd/baza/case", RB / "cfd/P1/case"
    g = gaz(bz)
    Z, V = ZZ(str(bz)), VV(str(bz))
    Kr = csvr(RB / "cfd/P1/ksiega.csv")
    w = float(w_od(Kr, float(V[Z["przedzial_luku"]].sum()))(0.05)[0])
    assert w > 0.0
    n = V.size
    p, T = pole_chwili(c, "0.05", "p", n), pole_chwili(c, "0.05", "T", n)
    M = PM(str(bz))
    cf = plat(M, PA)[1]
    o = m.komorki_C(c / "0.05", n, {z: Z[z] for z in OBUDOWA}, CC(str(bz)), cf, w, g["kappa"], g["T0"], g["p0"])
    for z in OBUDOWA:
        i = Z[z]
        dk = T[i] - g["T0"] * (p[i] / g["p0"]) ** g["kappa"] + (g["kappa"] * w * T[i] / p[i] if z == "przedzial_luku" else 0.0)
        assert abs(o[z]["min_K"] - float(dk.min())) <= 1e-9 and o[z]["n_ponizej"] == int((dk < PROG_C).sum()), z
    pop = g["kappa"] * w * T[Z["przedzial_luku"]] / p[Z["przedzial_luku"]]
    assert pop.max() > 1e-3                                                  # poprawka widoczna dla porównania


def test_M_polkrok_i_metryki_modulu(CO, CS, MT):
    """Z4, Z7: m.polkrok i m.metryki na seriach modułu = rachunek testu."""
    from arcflash import k15_3b as B
    from arcflash import k15_3c as m
    out, res = CO
    W = W_(res)
    se = {r: m.serie_biegu(bcase(CS, r), t_start(CS, r), par(r)["dt"], 0.1 if r == "B" else W) for r in ("T1", "B")}
    dd = {r: B.czytaj(bdir(CS, r)) for r in ("T1", "B")}
    o = m.polkrok(dd["T1"], se["T1"], dd["B"], se["B"], 0.0, W)
    pa, pb = _piki(CS, "T1", 0.0, W), _piki(CS, "B", 0.0, W)
    for k in pa:
        assert blisko(o["piki"][k]["krok"], pa[k], 1e-12) and blisko(o["piki"][k]["polkrok"], pb[k], 1e-12), k
    mm = m.metryki(se["T1"], W)
    for sid, v in MT["T1"].items():
        assert blisko(mm[sid]["pik_Pa"], v["pik"], 1e-9, 1e-12) and blisko(mm[sid]["impuls_Pa_s"], v["impuls"], 1e-9, 1e-15), sid


def test_M_u95_modulu(CO):
    """Z6: m.u95_skladnikow = MC testu (ziarno, N, kwantyl 0,95)."""
    from arcflash import k15_3c as m
    U = CO[1]["kontrole"]["O8"]["U95"]
    for sid, e in U.items():
        for met, q in e.items():
            c = [q["c_h"], q["c_czas"]]
            assert abs(m.u95_skladnikow(c)["U95"] - mc(c)) <= 1e-12, (sid, met)


def test_M_rekordy_THETA_z_historii_przyjetej():
    """Z11: THETA w rekordach modułu = θ historii przyjętej P1 (parser testu)."""
    from arcflash import k15_3c as m
    rv = m.rekordy_v3(ROOT)
    H = csvr(RB / "cfd/P1/historia.csv")
    rt = [x for x in rv["rek"] if x["sensor_id"] == "THETA"]
    assert len(rt) == len(H) and max(h["theta_rad"] for h in H) > 0.1
    assert max(abs(x["wartosc"] - h["theta_rad"]) + abs(x["t_s"] - h["t_s"]) for x, h in zip(rt, H)) <= 1e-12
    assert rv["poz"]["S4_otoczenie"]["komorka"] == komorka_testu(PM(str(RB / "cfd/baza/case")), CC(str(RB / "cfd/baza/case")), PKT["S4_otoczenie"])


# ======================= P: siatki i przypadki od nowa (WSL, bez solvera) =======================
def _pliki(d, podkatalogi):
    return sorted(p.relative_to(d).as_posix() for s in podkatalogi for p in (Path(d) / s).rglob("*") if p.is_file())


def test_P_siatki_i_przypadki_od_nowa(CS, tmp_path):
    from arcflash import cfd
    from arcflash import k15_3a as A
    from arcflash import k15_3b as B
    from arcflash import k15_3c as m
    out, res = CS
    n0 = len(cfd.WYWOLANIA_SOLVERA)
    P = m.kontrola_karty_T09(KT, ROOT)
    kl, kb, _ = B.wczytaj_karty(ROOT)
    kk = A.kontrola_karty(kb, ROOT)
    root_runs = out.parent.parent          # projekt, w którym leży przebieg (w próbie mutacji kodu: projekt oryginalny poza kopią)
    for lvl in H_LIT:
        sp = m.siatka_poziomu(lvl, KT, tmp_path / lvl, ROOT)
        zap = out / "siatki" / lvl / "CFD"
        nowe = tmp_path / lvl / "CFD"
        pl = _pliki(nowe, ("gmsh", "case/constant", "case/system", "case/0"))
        assert pl == _pliki(zap, ("gmsh", "case/constant", "case/system", "case/0")) and "case/constant/polyMesh/faces" in pl, lvl
        for rel in pl:
            assert (nowe / rel).read_bytes() == (zap / rel).read_bytes(), (lvl, rel)
        assert sp["mesh_id"] == res["siatki"][lvl]["mesh_id"] and not sp["bledy"] and sp["zgodna_siatka_otworu"], lvl
        a = KB["otwor_przegrody"]["platy"][0]
        assert PM(str(nowe / "case"))["B"][a]["nFaces"] == res["kontrole"]["S2"]["poziomy"][lvl]["N_SZYCIE"]    # semantycznie
    for r in GLOWNE:
        p = P[r]
        lvl = p["siatka"]
        src_rel = (out / "siatki" / lvl / "CFD" / "case").relative_to(root_runs).as_posix()
        assert src_rel == res["siatki"][lvl]["case_rel"]
        pr = m.przygotuj_bieg(r, p, kb, kl, KT, src_rel, res["siatki"][lvl]["mesh_id"], out.name, tmp_path / "cfd", kk, root_runs)
        c, zap = pr["case"], out / "cfd" / f"baza_{r}" / "case"
        pl = _pliki(c, ("system", "0", "constant"))
        assert pl == _pliki(zap, ("system", "0", "constant")) and "constant/polyMesh/faceZones" in pl and "system/controlDict" in pl, r
        for rel in pl:
            assert (zap / rel).read_bytes() == (c / rel).read_bytes(), (r, rel)
        assert J(c.parent / "przygotowanie.json") == J(zap.parent / "przygotowanie.json"), r
        cd = (c / "system/controlDict").read_text(encoding="utf-8")                                         # semantycznie
        assert float(cd_val(cd, "deltaT")) == par(r)["dt"] and int(cd_val(cd, "writeInterval")) == par(r)["kroki"] == pr["kroki"], r
        assert np.max(np.abs(cd_pkt(cd) - punkty_sond(zap))) <= 1e-9
    assert len(cfd.WYWOLANIA_SOLVERA) == n0


# ======================= D: definicje na danych syntetycznych (TECH) =======================
def _siatka_dwie_komorki():
    """Dwa prostopadłościany: [0; 10] i [10; 11] × [0; 1]²; ściany z normalną na zewnątrz właściciela (wewnętrzna: 0 → 1)."""
    p = lambda ix, iy, iz: ix * 4 + iy * 2 + iz
    xs = (0.0, 10.0, 11.0)
    P = np.array([[xs[ix], iy, iz] for ix in range(3) for iy in range(2) for iz in range(2)], float)
    F = [[p(1, 0, 0), p(1, 1, 0), p(1, 1, 1), p(1, 0, 1)]]                  # wewnętrzna x = 10, +x
    own = [0]
    for c, (a, b) in enumerate(((0, 1), (1, 2))):
        F += [[p(a, 0, 0), p(a, 0, 1), p(a, 1, 1), p(a, 1, 0)]] if c == 0 else []                  # x = 0, −x
        F += [[p(b, 0, 0), p(b, 1, 0), p(b, 1, 1), p(b, 0, 1)]] if c == 1 else []                  # x = 11, +x
        F += [[p(a, 0, 0), p(b, 0, 0), p(b, 0, 1), p(a, 0, 1)], [p(a, 1, 0), p(a, 1, 1), p(b, 1, 1), p(b, 1, 0)],
              [p(a, 0, 0), p(a, 1, 0), p(b, 1, 0), p(b, 0, 0)], [p(a, 0, 1), p(b, 0, 1), p(b, 1, 1), p(a, 1, 1)]]
        own += [c] * 5
    return {"points": P, "faces": [np.array(f) for f in F], "owner": np.array(own), "neighbour": np.array([1])}, \
        np.array([[5.0, 0.5, 0.5], [10.5, 0.5, 0.5]])


def _czworoscian():
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    F = [np.array(f) for f in ([0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3])]
    return {"points": P, "faces": F, "owner": np.zeros(4, int), "neighbour": np.zeros(0, int)}, np.array([[0.25, 0.25, 0.25]])


def test_D1_komorka_zawierajaca():
    from arcflash import k15_3c as m
    for siatka, C in (_siatka_dwie_komorki(), _czworoscian()):               # orientacja ścian: objętość ze ścian > 0 (kontrola testu)
        for c in range(len(C)):
            fs = [(i, 1.0) for i in np.nonzero(siatka["owner"] == c)[0]] + [(i, -1.0) for i in np.nonzero(siatka["neighbour"] == c)[0]]
            vol = sum(sg * np.dot(siatka["points"][siatka["faces"][i]].mean(0),
                                  0.5 * sum(np.cross(siatka["points"][siatka["faces"][i][j]] - siatka["points"][siatka["faces"][i][0]],
                                                     siatka["points"][siatka["faces"][i][j + 1]] - siatka["points"][siatka["faces"][i][0]])
                                            for j in range(1, len(siatka["faces"][i]) - 1))) / 3.0 for i, sg in fs)
            assert vol > 0, c
    s2, C2 = _siatka_dwie_komorki()
    assert m.komorka_zawierajaca(s2, C2, [9.0, 0.5, 0.5]) == 0                 # najbliższy środek: komórka 1
    assert int(np.argmin(np.linalg.norm(C2 - [9.0, 0.5, 0.5], axis=1))) == 1
    assert m.komorka_zawierajaca(s2, C2, [10.6, 0.5, 0.5]) == 1 and m.komorka_zawierajaca(s2, C2, [5.0, 0.5, 1.0]) == 0
    s4, C4 = _czworoscian()
    assert m.komorka_zawierajaca(s4, C4, [0.1, 0.1, 0.1]) == 0 and m.komorka_zawierajaca(s4, C4, [0.3, 0.3, 0.0]) == 0
    for x in ([0.6, 0.6, 0.6], [2.0, 2.0, 2.0]):                             # w obrysie poza komórką; poza obrysem
        with pytest.raises(m.K153cError) as e:
            m.komorka_zawierajaca(s4, C4, x)
        assert e.value.kod == "E_SONDA_POZA_DOMENA", x


def test_D2_poprawka_C_odbior_energii_przy_stalej_V():
    from arcflash import k15_3c as m
    R, cp, T0, p0 = 287.0, 1004.5, 300.0, 1.0e5
    cv, kap = cp - R, R / cp
    for p, w in ((1.5e5, 50.0), (1.2e5, 200.0), (2.0e5, 20.0)):
        T = T0 * (p / p0) ** kap                                             # stan na izentropie: ΔT_viol = 0
        rho = p / (R * T)
        T2 = T - w / (rho * cv)                                              # odbiór energii w [J/m³] przy stałej V
        p2 = rho * R * T2
        dv = T2 - T0 * (p2 / p0) ** kap
        pop = float(m.poprawka_C(T2, p2, w, kap))
        assert abs(dv + kap * w * T / p) <= 2e-3 * kap * w * T / p           # przesunięcie −κ·w·T/p (1. rząd w)
        assert abs(dv + pop) <= 2e-3 * pop and pop > 0, (p, w, dv, pop)
    a = m.poprawka_C(np.array([300.0, 320.0]), np.array([1e5, 1.1e5]), np.array([10.0, 20.0]), kap)
    assert np.allclose(a, kap * np.array([10.0, 20.0]) * np.array([300.0, 320.0]) / np.array([1e5, 1.1e5]), rtol=1e-15)


def test_D3_start_polkroku():
    from arcflash import k15_3c as m
    st = {"0": {"i": 0}, "0.01": {"i": 1000}, "0.02": {"i": 2000}, "0.03": {"i": 3000}}
    assert m.start_polkroku(st, 1e-5, 0.05, None)["chwila"] == "0.02" and m.start_polkroku(st, 1e-5, 0.01, None)["chwila"] == "0"
    assert m.start_polkroku(st, 1e-5, 0.05, 0.0348)["chwila"] == "0.02"
    for a in ((st, 1e-5, 0.05, 0.024), ({"0.03": {"i": 3000}}, 1e-5, 0.05, None)):
        with pytest.raises(m.K153cError) as e:
            m.start_polkroku(*a)
        assert e.value.kod == "E_PARAMETR"


def test_D4_zmiana_polkroku():
    from arcflash import k15_3c as m
    assert m.zmiana_polkroku(0.0, 0.0) == 0.0 and math.isinf(m.zmiana_polkroku(0.0, 1.0))
    assert abs(m.zmiana_polkroku(100.0, 103.0) - 0.03) <= 1e-12 and abs(m.zmiana_polkroku(100.0, 97.0) - 0.03) <= 1e-12


def test_D5_ocena_T09_waznosc():
    from arcflash import k15_3c as m
    osie = KT["osie"]
    oc = {(o, s, k): "PASS" for o in ("h", "czas") for s in KT["sygnaly_T09"] for k in ("pik", "impuls")}
    wz = {"B": True, "H1": True, "H3": False, "T1": True, "T3": True}
    w = m.ocena_T09(oc, wz, osie)
    assert w["werdykt"] == "BLOCKED" and all(v["werdykt"] == ("BLOCKED" if k.startswith("h|") else "PASS") for k, v in w["oceny"].items())
    assert w["oceny"]["h|S1_wyl|pik"]["niewazne"] == ["H3"]
    oc2 = dict(oc)
    oc2[("czas", "PANEL", "impuls")] = "FAIL"
    assert m.ocena_T09(oc2, wz, osie)["werdykt"] == "FAIL"
    assert m.ocena_T09(oc, dict.fromkeys(wz, True), osie)["werdykt"] == "PASS"


def test_D6_operator_i_historia_przyjeta():
    from arcflash import k15_3c as m
    assert m.operator("wartosc_lokalna", "openfoam_probes") == "wartosc_komorki"
    assert m.operator("srednia_powierzchniowa", "openfoam_funkcje") == "srednia_wazona_polem"
    assert m.operator("srednia_komory", "openfoam_funkcje") == "srednia_wazona_objetoscia"
    assert m.operator("kat_zawiasu", "historia_M12") == "historia_przyjeta_M12"
    for a in (("wartosc_lokalna", "zerod_serie"), ("wartosc_lokalna", "openfoam_funkcje"), ("srednia_komory", "openfoam_probes")):
        with pytest.raises(m.K153cError) as e:
            m.operator(*a)
        assert e.value.kod == "E_TYP_OBSERWACJI", a
    w = lambda k, st, th: {"nr": 1, "i_od": 0, "i_do": 20, "k": k, "status": st, "theta": th}
    it = [w(0, "start", 0.0), w(1, "iteracja", 0.11), w(0, "start", 0.0), w(1, "iteracja", 0.12), w(2, "iteracja", 0.125)]
    ks = [{"krok": 1, "i_od": 0, "i_do": 20, "iteracje": 2, "theta": 0.125}]
    assert m.theta_z_iteracji(it, it[4], ks) == 0.125
    for row in (it[1], it[3], {"nr": 2, "i_od": 20, "i_do": 40, "k": 1, "status": "iteracja", "theta": 0.2}):
        with pytest.raises(m.K153cError) as e:
            m.theta_z_iteracji(it + [row] if row["nr"] == 2 else it, row, ks)
        assert e.value.kod == "E_HISTORIA_NIEPRZYJETA", row


def test_D8_kontrola_pracy_klapy_widzi_zmiane_W1():
    """TECH czułości kontroli S4 (praca klapy) na danych z pracą ≠ 0 (P1 K15.3b): bez zmiany — brak naruszeń; W₁ zastosowane
    jednego odcinka × 1,1 — naruszenie (w oknie roboczym 10 ms klapa się nie otwiera, W₁ ≡ 0, więc taka zmiana byłaby tam równoważna)."""
    bz = RB / "cfd/baza/case"
    Kr = csvr(RB / "cfd/P1/ksiega.csv")
    w = wej(RB, "P1")
    Vz = {zz: float(VV(str(bz))[ii].sum()) for zz, ii in ZZ(str(bz)).items()}
    assert praca_bledy(Kr, w, Vz) == []
    j = max(range(len(Kr)), key=lambda i: abs(Kr[i]["W1_zast_J"]))
    assert abs(Kr[j]["W1_zast_J"]) > 1.0
    Km = [dict(x) for x in Kr]
    Km[j]["W1_zast_J"] *= 1.1
    assert (Km[j]["krok"], "W1_zast") in praca_bledy(Km, w, Vz) and (Km[j]["krok"], "przesuniecie") in praca_bledy(Km, w, Vz)


def test_D7_u95_MC_wobec_rozkladu_trapezowego():
    from arcflash import k15_3c as m
    a, b = 0.03, 0.04
    s = a + b - math.sqrt(0.05 * 4.0 * a * b)                               # P(|X₁+X₂| ≤ s) = 1 − (a+b−s)²/(4ab) = 0,95
    assert s >= b - a
    u = m.u95_skladnikow([a, b])
    assert abs(u["U95"] / s - 1.0) <= 0.005 and u["n_probek"] == 10 ** 6 and u["kwantyl"] == 0.95, (u["U95"], s)


def test_D9_waznosc_biegow_osi():
    """TECH (uzupełnienie 2 V4, recenzja R6): mapowanie nieważności na biegi osi (spec. §4.3, §6, U5) na słownikach syntetycznych:
    para półkroku unieważnia bieg nowy (T1 → B: T1, B → T3: T3, H → Hp: H), kryterium C półkroku unieważnia jego bieg bazowy,
    C i półkrok P1 → P2 unieważniają B; B nieważny → BLOCKED obu osi, T3 nieważny → BLOCKED tylko osi czasu."""
    from arcflash import k15_3c as m
    PK = [list(x) for x in KT["polkroki"]]
    biegi = ("H1", "T1", "H1p", "T3", "H3", "H3p")

    def wzn(c_fail=(), p_fail=(), cB="PASS", pB="PASS"):
        kc = {r: {"status": "FAIL" if r in c_fail else "PASS"} for r in biegi}
        pk = {f"{a}->{b}": {"status": "FAIL" if f"{a}->{b}" in p_fail else "PASS"} for a, b in PK}
        return m.waznosc(kc, {"status": cB}, pk, None if pB is None else {"status": pB}, PK)[0]

    wszystkie = {"B": True, "H1": True, "H3": True, "T1": True, "T3": True}
    assert wzn() == wszystkie and wzn(pB=None) == wszystkie
    for kw, niew in ((dict(p_fail=("B->T3",)), "T3"), (dict(p_fail=("T1->B",)), "T1"), (dict(p_fail=("H1->H1p",)), "H1"),
                     (dict(p_fail=("H3->H3p",)), "H3"), (dict(c_fail=("H1p",)), "H1"), (dict(c_fail=("H3p",)), "H3"),
                     (dict(c_fail=("H3",)), "H3"), (dict(c_fail=("T1",)), "T1"), (dict(cB="FAIL"), "B"), (dict(pB="FAIL"), "B")):
        assert wzn(**kw) == wszystkie | {niew: False}, (kw, niew)
    oc = {(o, "S1_wyl", mm): "PASS" for o in ("h", "czas") for mm in ("pik", "impuls")}
    t = m.ocena_T09(oc, wszystkie | {"B": False}, KT["osie"])
    assert t["werdykt"] == "BLOCKED" and all(v["werdykt"] == "BLOCKED" for v in t["oceny"].values())
    t = m.ocena_T09(oc, wszystkie | {"T3": False}, KT["osie"])
    assert {k: v["werdykt"] for k, v in t["oceny"].items()} == {"h|S1_wyl|pik": "PASS", "h|S1_wyl|impuls": "PASS",
                                                                 "czas|S1_wyl|pik": "BLOCKED", "czas|S1_wyl|impuls": "BLOCKED"}
