"""K14.3a (C2a): bieg P1 V3 z polami co 0,2 ms i T19 P1. Kryteria: raporty/K14_3a_specyfikacja.md (A1–A14, §6–§8).
Odczyt niezależny: test sam rozwija karty do liści, liczy hash_wejsc wg §6, listuje katalogi chwil, liczy SHA plików stanów i śladu,
przycina CSV do okna, liczy piki i impulsy, parsuje internalField i porównuje pola; wynik porównuje z results.json. Test P (R27.2):
asercje treści przebiegu (świeży: okno 1 ms bez --k143a-run-dir; odbiorowy: bieg pełny). Funkcje modułu nie są tu wywoływane."""
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = "raporty/K14_3a_specyfikacja.md"
WARIANT = "inputs/przypadki/V3-DEMO/klapa_B3_pola1ms.json"      # co 100 po regule §10 (uzupełnienie 1 spec.)
NARZUT_RUN = ROOT / "runs" / "K14.3a-DEV-20261217T133623"         # formalny przebieg roboczy §10 (karta co 20)
NARZUT_SHA = "b5fd033d380d6ebfb03ea80e85be7f060b12e13f695087b40b0a17466d6c3b0d"
KARTA = "inputs/przypadki/V3-DEMO/klapa_B3.json"
KARTA_SHA = "b606c00997cdbb7382cdb3951466a2861beccec2dbf8a63f9fd8c893b28ef001"
REF = ROOT / "runs" / "K15.3b-20261215T141402-1e058d57"
REF_SHA = "38642b904bb82d185f159d8efa36e34cc088540c7f55ec888f8fbad4fe822255"
WEJ_FIZ = ("inputs/przypadki/V3-DEMO/cfd_B3.json", "inputs/przypadki/V3-DEMO/zawias_B3.json", "zrodla/karty_V3/DEMO-V3.json",
           "inputs/przypadki/V3-DEMO/siatki.json", "runs/K07.2-20261213T211533-0b1d495d/zamrozenie_P7.json",
           "runs/ZAMROZENIE-E3-v3-20261214T151159/zamrozenie_E3_v3.json", "tools/wsl/k15_3.sh")
LIMIT, TOL_OKNA = 0.01, 1e-9
X_OCZ = {"X1": "E_WARIANT", "X2": "E_PARAMETR", "X3": "E_WEJSCIE", "X4": "E_CHWILE", "X5": "E_CHWILE", "X6": "E_SLAD", "X7": "NIEPOROWNYWALNE",
         "X8": "NIEPOROWNYWALNE", "X9": "NIEPOROWNYWALNE", "X10": "E_T19_POLE", "X11": "E_NAN", "X12": "E_ODEBRANY", "X13": "CO_100",
         "X14": "E_NARZUT"}


def J(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def lisc(d, pre=()):
    if isinstance(d, dict):
        r = {}
        for k, v in d.items():
            r.update(lisc(v, pre + (k,)))
        return r
    return {pre: d}


KW, KR = J(ROOT / WARIANT), J(ROOT / KARTA)
KB = J(ROOT / KW["wejscia"]["karta_B3"]["plik"])
DT, PREC, KROKI = float(KW["cfd"]["dt_s"]), int(KW["cfd"]["time_precision"]), int(KW["biegi"]["P1"]["kroki_odcinka"])
CO = KW["cfd"]["zapis_pol_co_krokow"]
P0 = float(KB["fluid"]["initial_p_abs_Pa"])


def nazwa(i):
    return "0" if i == 0 else f"{i * DT:.{PREC}g}"


def chwile_katalogu(case):
    out = []
    for d in Path(case).iterdir():
        try:
            if d.is_dir() and float(d.name) > 0:
                out.append(d.name)
        except ValueError:
            pass
    return sorted(out, key=float)


def pliki_kat(d):
    return {"./" + p.relative_to(d).as_posix(): sha(p) for p in sorted(Path(d).rglob("*")) if p.is_file()}


def okno_csv(p, kol, tk):
    L = Path(p).read_text(encoding="utf-8").splitlines()
    if not L or not L[0]:
        return []
    j = L[0].split(",").index(kol)
    W = [x for x in L[1:] if x and float(x.split(",")[j]) <= tk + TOL_OKNA]
    return [L[0]] + W if W else []


def sha_l(L):
    return hashlib.sha256((("\n".join(L) + "\n") if L else "").encode()).hexdigest()


def wartosci(p):
    s = Path(p).read_text(encoding="utf-8")
    i = s.index("internalField")
    m = re.match(r"internalField\s+nonuniform\s+List<(\w+)>\s*(\d+)\s*\(", s[i:])
    if not m:
        u = re.match(r"internalField\s+uniform\s+([^;]+);", s[i:]).group(1)
        return np.array(u.strip("() ").split(), float)
    a = i + m.end()
    b = s.index("\n)", a)
    v = np.array(re.sub(r"[()]", " ", s[a:b]).split(), float)
    assert v.size == int(m.group(2)) * (3 if m.group(1) == "vector" else 1)
    return v.reshape(-1, 3) if m.group(1) == "vector" else v


def hash_wejsc(kl, sha_pl, mesh_id):
    k = json.loads(json.dumps(kl))
    del k["cfd"]["zapis_pol_co_krokow"]
    D = {"karta_klapy": k, "pliki": {r: sha_pl.get(r) for r in WEJ_FIZ}, "mesh_id_B3": mesh_id}
    return hashlib.sha256(json.dumps(D, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def trapez(t, y):
    return float(sum(0.5 * (y[i] + y[i + 1]) * (t[i + 1] - t[i]) for i in range(len(t) - 1)))


def metryki_wlasne(p1, scena, tk):
    m = {}
    L = okno_csv(Path(scena) / "przebiegi.csv", "t_s", tk)
    h = L[0].split(",")
    R = [[float(v) for v in x.split(",")] for x in L[1:]]
    t = [r[0] for r in R]
    for j, c in enumerate(h[1:], 1):
        y = [r[j] - P0 for r in R]
        m[f"przebiegi:{c}:pik"] = max(y)
        m[f"przebiegi:{c}:impuls"] = trapez(t, y)
    L = okno_csv(Path(p1) / "historia.csv", "t_s", tk)
    h = L[0].split(",")
    R = [x.split(",") for x in L[1:]]
    m["historia:theta_max"] = max(float(r[h.index("theta_rad")]) for r in R)
    m["historia:A_max"] = max(float(r[h.index("A_m2")]) for r in R)
    m["historia:W_konc"] = float(R[-1][h.index("W_J")])
    L = okno_csv(Path(p1) / "zdarzenia.csv", "t_s", tk)
    if L:
        h = L[0].split(",")
        for x in L[1:]:
            r = x.split(",")
            m[f"zdarzenia:{r[h.index('zdarzenie')]}_t"] = float(r[h.index("t_s")])
    L = okno_csv(Path(p1) / "ksiega.csv", "t_do", tk)
    h = L[0].split(",")
    R = [x.split(",") for x in L[1:]]
    m["ksiega:pik_mdot"] = max(abs(0.5 * (float(r[h.index("mdot_s")]) + float(r[h.index("mdot_e")]))) for r in R)
    m["ksiega:suma_dM"] = sum(float(r[h.index("dM_kg")]) for r in R)
    m["ksiega:suma_Q"] = sum(float(r[h.index("Q_J")]) for r in R)
    m["ksiega:n_krokow"] = float(len(R))
    return m


@pytest.fixture(scope="module")
def R(k143a_run):
    out, res = k143a_run
    assert "odmowa" not in res, res.get("odmowa")
    return out, res


@pytest.fixture(scope="module")
def OK(R):
    out, res = R
    kon = res["okno_s"][1]
    i_k = round(kon / DT)
    case = out / "cfd" / "P1" / "case"
    return {"kon": kon, "i_k": i_k, "case": case, "chwile": chwile_katalogu(case), "tk": min(kon, J(REF / "cfd/P1/bieg.json")["koniec_s"])}


# ---------------- A1–A3 ----------------
def test_A1_wariant_jeden_klucz(R):
    out, res = R
    assert sha(ROOT / KARTA) == KARTA_SHA and res["wariant"] == WARIANT
    lw, lr = lisc(KW), lisc(KR)
    assert sorted(k for k in set(lw) | set(lr) if lw.get(k, "brak") != lr.get(k, "brak")) == [("cfd", "zapis_pol_co_krokow")]
    assert lr[("cfd", "zapis_pol_co_krokow")] == 1000 and res["kontrole"]["A1"]["co_wariant"] == CO
    assert res["kontrole"]["A1"]["status"] == "PASS" and res["kontrole"]["A1"]["n_lisci"] == len(lr)


def test_A2_odstep(R, OK):
    out, res = R
    assert CO % KROKI == 0 and OK["i_k"] % CO == 0
    assert res["kontrole"]["A2"] == {"status": "PASS", "co": CO, "kroki_odcinka": KROKI, "i_konca": OK["i_k"], "n_chwil": OK["i_k"] // CO}


def test_A3_wejscia(R):
    out, res = R
    assert res["spec"]["sha256"] == sha(ROOT / SPEC)
    for rel, h in res["wejscia_sha256"].items():
        assert sha(ROOT / rel) == h, rel
    for r in (WARIANT, KARTA, SPEC) + WEJ_FIZ:
        assert r in res["wejscia_sha256"], r
    assert res["wejscia_po"] == {"zgodne": True, "zmienione": []} and res["kontrole"]["A3"]["status"] == "PASS"


# ---------------- A4 ----------------
def test_A4_bieg(R, OK):
    out, res = R
    b = J(out / "cfd/P1/bieg.json")
    assert b["status"] == "OBLICZONE" and b["wynik"]["status"] == "ukonczony" and b["koniec_s"] == OK["kon"]
    K = (out / "cfd/P1/ksiega.csv").read_text(encoding="utf-8").splitlines()
    h = K[0].split(",")
    rows = [x.split(",") for x in K[1:]]
    i_od, i_do = h.index("i_od"), h.index("i_do")
    assert int(rows[0][i_od]) == 0 and int(rows[-1][i_do]) == OK["i_k"]
    assert all(int(a[i_do]) == int(b_[i_od]) for a, b_ in zip(rows, rows[1:]))
    H = (out / "cfd/P1/historia.csv").read_text(encoding="utf-8").splitlines()
    assert len(H) - 1 == len(rows) + 1
    Q = sum(float(r[h.index("Q_J")]) for r in rows)
    Qo = b["uklad"]["Q_W"] * min(0.08, OK["kon"])
    assert abs(Q - Qo) <= 1e-9 * Qo
    log = (OK["case"] / "log.rhoPimpleFoam").read_text(encoding="utf-8", errors="replace")
    assert "FOAM FATAL" not in log
    zd = [x.split(",")[1] for x in (out / "cfd/P1/zdarzenia.csv").read_text(encoding="utf-8").splitlines()[1:] if x]
    if res["dev"]:
        assert zd == []
    else:
        assert zd.count("zwolnienie") == 1 and zd.count("kontakt") <= 1
    assert res["kontrole"]["A4"]["status"] == "PASS"


# ---------------- A5, A6, A12 ----------------
def test_A5_chwile(R, OK):
    out, res = R
    ocz = [nazwa(j * CO) for j in range(1, OK["i_k"] // CO + 1)]
    assert OK["chwile"] == ocz and (OK["case"] / "0").is_dir()
    assert res["kontrole"]["A5"]["status"] == "PASS" and res["kontrole"]["A5"]["n_chwil"] == len(ocz)
    if not res["dev"]:
        assert len(ocz) == 100 and ocz[0] == "0.001" and ocz[-1] == "0.1"


def test_A6_A12_stany_i_slad(R, OK):
    out, res = R
    st = J(out / "cfd/P1/bieg.json")["stany"]
    assert sorted(st, key=lambda c: st[c]["i"]) == ["0"] + OK["chwile"]
    L = (out / "scena/klatki_pol.csv").read_text(encoding="utf-8").splitlines()
    h = L[0].split(",")
    assert h == ["run_id", "chwila", "i", "t_s", "plik_p", "sha256_p", "plik_T", "sha256_T", "plik_U", "sha256_U"]
    assert len(L) - 1 == len(st)
    for x in L[1:]:
        r = dict(zip(h, x.split(",")))
        c = r["chwila"]
        assert r["run_id"] == res["run_id"] and int(r["i"]) == st[c]["i"] and float(r["t_s"]) == int(r["i"]) * DT and nazwa(int(r["i"])) == c
        f = out / "cfd/P1/stany" / st[c]["plik"]
        assert sha(f) == st[c]["sha256"]
        akt = pliki_kat(OK["case"] / c)
        assert J(f)["pliki_sha256"] == akt, c
        for p in ("p", "T", "U"):
            assert r[f"plik_{p}"] == f"cfd/P1/case/{c}/{p}" and r[f"sha256_{p}"] == akt[f"./{p}"]
    assert res["kontrole"]["A12"]["sha256"] == sha(out / "scena/klatki_pol.csv") and res["kontrole"]["A6"]["n_klatek"] == len(st)


# ---------------- A7, A8 ----------------
def test_A7_A8_konfiguracja(R):
    out, res = R
    rr = J(REF / "results.json")
    assert sha(ROOT / KARTA) == rr["wejscia_sha256"][KARTA]
    h_ref = hash_wejsc(KR, rr["wejscia_sha256"], rr["kontrole"]["K2"]["mesh_id_B3"])
    h_new = hash_wejsc(KW, {r: sha(ROOT / r) for r in WEJ_FIZ}, res["przypadek"]["mesh_id_B3"])
    assert res["kontrole"]["A7"]["hash_wejsc_nowy"] == h_new and res["kontrole"]["A7"]["hash_wejsc_odebrany"] == h_ref
    assert (h_new == h_ref) == (res["kontrole"]["A7"]["status"] == "PASS")
    ub, ur = J(out / "cfd/P1/bieg.json")["uklad"], J(REF / "cfd/P1/bieg.json")["uklad"]
    assert (ub == ur) == (res["kontrole"]["A8"]["status"] == "PASS")
    assert J(out / "cfd/P1/bieg.json")["openfoam"] == J(REF / "cfd/P1/bieg.json")["openfoam"] or res["T19"]["status"] == "NIEPOROWNYWALNE"
    for c in (out / "cfd/P1/case", REF / "cfd/P1/case"):
        assert not (c / "system/decomposeParDict").exists() and not list(c.glob("processor*"))


# ---------------- A9, A10, T19 ----------------
def test_T19_sha_metryki_pola(R, OK):
    out, res = R
    tk, T = OK["tk"], res["T19"]
    assert T["okno_wspolne_s"] == [0.0, tk]
    chw_r = ["0"] + chwile_katalogu(REF / "cfd/P1/case")
    wsp = [c for c in ["0"] + OK["chwile"] if c in chw_r]
    assert T["chwile_wspolne"] == wsp and len(wsp) == (11 if not res["dev"] else 1)
    tab = {}
    for f, k in (("cfd/P1/ksiega.csv", "t_do"), ("cfd/P1/historia.csv", "t_s"), ("cfd/P1/zdarzenia.csv", "t_s")):
        tab[f] = sha_l(okno_csv(out / f, k, tk)) == sha_l(okno_csv(REF / f, k, tk))
    for f in ("przebiegi.csv", "klapa.csv", "dT_viol.csv"):
        tab[f"scena/{f}"] = sha_l(okno_csv(out / "scena" / f, "t_s", tk)) == sha_l(okno_csv(REF / "scena" / f, "t_s", tk))
    n = len(okno_csv(out / "cfd/P1/ksiega.csv", "t_do", tk)) - 1
    w = lambda p: (p / "cfd/P1/wejscia.jsonl").read_text(encoding="utf-8").splitlines()[:n]  # noqa: E731
    tab["cfd/P1/wejscia.jsonl"] = sha_l(w(out)) == sha_l(w(REF))
    for c in wsp:
        a, b = pliki_kat(OK["case"] / c), pliki_kat(REF / "cfd/P1/case" / c)
        for f in set(a) | set(b):
            tab[f"cfd/P1/case/{c}/{f[2:]}"] = a.get(f) is not None and a.get(f) == b.get(f)
    assert {k: v["zgodny"] for k, v in res["kontrole"]["A9"]["pliki"].items()} == tab
    if not res["dev"]:
        assert sha_l(okno_csv(REF / "cfd/P1/ksiega.csv", "t_do", tk)) == sha(REF / "cfd/P1/ksiega.csv")
    mr, mn = metryki_wlasne(REF / "cfd/P1", REF / "scena", tk), metryki_wlasne(out / "cfd/P1", out / "scena", tk)
    assert set(mr) == set(mn) == set(T["metryki"])
    ok_m = True
    for k in mr:
        assert math.isfinite(mr[k]) and math.isfinite(mn[k]), k
        r = abs(mr[k] - mn[k]) / abs(mr[k]) if mr[k] != 0 else abs(mn[k])
        assert T["metryki"][k]["a"] == pytest.approx(mr[k], rel=1e-12, abs=1e-12) and T["metryki"][k]["b"] == pytest.approx(mn[k], rel=1e-12, abs=1e-12)
        ok_m &= r <= LIMIT
    ok_p, emax = True, 0.0
    for c in [c for c in wsp if c != "0"]:
        for f in ("p", "T", "U", "phi", "rho"):
            a, b = OK["case"] / c / f, REF / "cfd/P1/case" / c / f
            e = 0.0 if sha(a) == sha(b) else None
            if e is None:
                va, vb = wartosci(a), wartosci(b)
                d = np.linalg.norm(va - vb, axis=1) if va.ndim == 2 else np.abs(va - vb)
                s = np.max(np.linalg.norm(vb, axis=1) if vb.ndim == 2 else np.abs(vb))
                e = float(d.max() / s)
            assert T["pola"]["pola"][f"{c}/{f}"]["e"] == pytest.approx(e, rel=1e-9, abs=1e-15)
            ok_p &= e <= LIMIT
            emax = max(emax, e)
    konf = res["kontrole"]["A7"]["status"] == "PASS" and res["kontrole"]["A8"]["status"] == "PASS"
    ocz = "NIEPOROWNYWALNE" if not konf else ("PASS" if ok_m and ok_p else "FAIL")
    assert T["status"] == ocz and res["kontrole"]["A10"]["status"] == ("PASS" if ocz == "PASS" else "FAIL")
    assert T["max_e_pola"] == pytest.approx(emax, abs=1e-15)


def test_A11_odebrany_bez_zmian(R):
    out, res = R
    assert sha(REF / "results.json") == REF_SHA and res["kontrole"]["A11"]["status"] == "PASS"
    assert res["kontrole"]["A11"]["results_sha256"] == REF_SHA and res["kontrole"]["A11"]["n_plikow"] >= 7
    tk = res["T19"]["okno_wspolne_s"][1]
    for k, v in res["kontrole"]["A9"]["pliki"].items():
        if k.startswith("cfd/P1/case/"):
            assert v["odebrany"] == pliki_kat(REF / Path(k).parent).get("./" + Path(k).name), k
        elif k.endswith(".csv"):
            assert v["odebrany"] == sha_l(okno_csv(REF / k, "t_do" if "ksiega" in k else "t_s", tk)), k


# ---------------- A13, A14 ----------------
def test_A13_narzut(R):
    out, res = R
    a = res["kontrole"]["A13"]
    nz = a["narzut"]
    assert nz["zrodlo_run_id"] == NARZUT_RUN.name and nz["zrodlo_results_sha256"] == NARZUT_SHA == sha(NARZUT_RUN / "results.json")
    zr = J(NARZUT_RUN / "results.json")
    assert {k: v for k, v in nz.items() if not k.startswith("zrodlo_")} == zr["kontrole"]["A13"]["narzut"]
    assert zr["wariant"] if "wariant" in zr else zr["wejscia_sha256"]["inputs/przypadki/V3-DEMO/klapa_B3_pola.json"]
    assert zr["okno_s"] == [0.0, 0.002] and zr["dev"] is True and "odmowa" not in zr
    assert all(math.isfinite(nz[k]) for k in ("c1_s_na_katalog", "B_s_na_odcinek", "narzut"))
    xs = [int(N) for N, v in nz["czasy_cofnij_s"].items() for _ in v]
    ys = [t for v in nz["czasy_cofnij_s"].values() for t in v]
    assert sorted(set(xs)) == [0, 100, 250, 500] and len(ys) == 12
    c1 = float(np.polyfit(xs, ys, 1)[0])
    assert c1 == pytest.approx(nz["c1_s_na_katalog"], rel=1e-9)
    w = [0] * 500
    for x in (REF / "cfd/P1/iteracje.csv").read_text(encoding="utf-8").splitlines()[1:]:
        r = x.split(",")
        if r[7] == "iteracja":
            w[int(r[3]) // 20] += 1
    assert sum(w) == 1200 == nz["wywolania_ref"]
    B = sum(nz["t_pliki_sha_s"]) / 3 + sum(nz["t_zapis_stanu_s"]) / 3
    extra = sum(w[j - 1] * c1 * (j - (1 + (j - 1) // 50)) for j in range(1, 501)) + 500 * B
    zeg = J(REF / "cfd/P1/bieg.json")["zegar_biegu_s"]
    assert nz["narzut"] == pytest.approx(extra / zeg, rel=1e-9)
    co = 100 if extra / zeg > 0.10 else 20
    assert a["co_z_reguly"] == co and (a["status"] == "PASS") == (co == CO)
    if not res["dev"]:
        assert a["status"] == "PASS"


def test_A14_d04(R):
    out, res = R
    d = res["d04"]
    z = J(out / "cfd/P1/bieg.json")["zegar_biegu_s"] / 3600
    assert d["przed_h"] == 20.879 and d["ten_bieg_h"] == pytest.approx(z, rel=1e-12) and d["po_h"] == pytest.approx(20.879 + z, rel=1e-12)
    assert d["przekroczenie_24h"] == (21.812 + z > 24.0)


# ---------------- X ----------------
def test_X(R, OK):
    out, res = R
    X = res["X"]["przypadki"]
    assert set(X) == set(X_OCZ)
    for x, k in X_OCZ.items():
        assert X[x]["odmowa"] and X[x]["kod"] == k and X[x]["starty_solvera"] == 0 and X[x]["status"] == "PASS", (x, X[x])
    x7 = J(out / "X/X7.json")
    assert x7["n"] == len(lisc(KW)) - 1 == x7["n_nieporownywalne"] and x7["zle"] == []
    c6 = OK["chwile"][len(OK["chwile"]) // 2]
    assert sha(out / "X/X6/case" / c6 / "p") != sha(OK["case"] / c6 / "p")
    pa, pb = wartosci(out / "X/X10/case/0.01/p"), wartosci(REF / "cfd/P1/case/0.01/p")
    d = np.nonzero(pa != pb)[0]
    assert d.size == 1 and pa[d[0]] == 2.0 * pb[d[0]]
    assert "nan" in (out / "X/X11/scena/przebiegi.csv").read_text(encoding="utf-8")
    assert res["X"]["n_ok"] == res["X"]["n"] == 14


# ---------------- test P: treść przebiegu (R27.2) ----------------
def test_P_tresc(R, OK):
    out, res = R
    L = (out / "scena/przebiegi.csv").read_text(encoding="utf-8").splitlines()
    assert float(L[1].split(",")[0]) == pytest.approx(DT, rel=1e-12) and float(L[-1].split(",")[0]) == pytest.approx(OK["kon"], rel=1e-12)
    assert len(L) - 1 == OK["i_k"]
    assert all(math.isfinite(float(v)) for x in L[1:] for v in x.split(","))
    nV = wartosci(OK["case"] / "0" / "V").size
    ost = OK["chwile"][-1]
    p, T, U = wartosci(OK["case"] / ost / "p"), wartosci(OK["case"] / ost / "T"), wartosci(OK["case"] / ost / "U")
    assert p.size == T.size == U.shape[0] == nV and np.all(np.isfinite(p)) and np.all(T > 0) and np.all(p > 0)
    if res["dev"]:
        assert ost == nazwa(OK["i_k"]) and len(OK["chwile"]) == OK["i_k"] // CO >= 1
    else:
        assert ost == "0.1" and len(OK["chwile"]) == 100 and J(out / "cfd/P1/bieg.json")["biegi_solvera"] >= 500
    stat = ("PASS" if all(res["kontrole"][a]["status"] == "PASS" for a in ("A1", "A2", "A3", "A4", "A5", "A6", "A11", "A12", "A13"))
            and res["T19"]["status"] == "PASS" and res["X"]["status"] == "PASS" else "FAIL")
    assert res["K14_3a"] == stat
    assert sha(out / "K14_3a.png") == res["obraz"]["sha256"]
