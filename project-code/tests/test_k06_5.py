"""K06.5 — T08 bilans masy i energii przez cały bieg CFD (TECH, V1). Kryteria: raporty/K06_5_specyfikacja.md.
Wzorzec czytany wyłącznie tutaj: tests/fixtures/K06_5_wzorzec.json (moc analitycznie z kart, kroki, przypadki błędne).
Testy mają własne parsery (.dat obiektów funkcyjnych, controlDict, pola i boundaryField OpenFOAM, 0/V). Kod projektu jest
badanym obiektem: bilans_cfd.bilans i k06_5.przypadki_bledne są wywoływane na danych z dysku, więc mutacje kodu wykrywa się
na zapisanym przebiegu."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from arcflash import bilans_cfd, k06_5

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K06_5_wzorzec.json").read_text(encoding="utf-8"))
TOL = WZ["tol"]
G, R, KP = WZ["gaz"]["gamma"], WZ["gaz"]["R"], WZ["gaz"]["kp"]


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------- niezależne parsery ----------------
def dat(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """(czasy, wartości kolumny 1, Volume z nagłówka)."""
    t, v, V = [], [], None
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if ln.startswith("#"):
            m = re.match(r"#\s*Volume\s*:\s*(\S+)", ln)
            if m:
                V = float(m.group(1))
            continue
        if ln.strip():
            k = ln.split()
            t.append(float(k[0]))
            v.append(float(k[1]))
    return np.array(t), np.array(v), V


def czysty(s: str) -> str:
    return re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", s, flags=re.S))


def skalar(path: Path, n: int) -> np.ndarray:
    s = czysty(Path(path).read_text(encoding="utf-8"))
    m = re.search(r"internalField\s+uniform\s+([^\s;]+)\s*;", s)
    if m:
        return np.full(n, float(m.group(1)))
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s+(\d+)\s*\(([^)]*)\)", s)
    a = np.array(m.group(2).split(), float)
    assert a.size == int(m.group(1)) == n
    return a


def wektor(path: Path, n: int) -> np.ndarray:
    s = czysty(Path(path).read_text(encoding="utf-8"))
    m = re.search(r"internalField\s+uniform\s+\(([^)]*)\)\s*;", s)
    if m:
        return np.tile(np.array(m.group(1).split(), float), (n, 1))
    i = s.index("internalField")
    m = re.match(r"internalField\s+nonuniform\s+List<vector>\s+(\d+)\s*\(", s[i:])
    body = s[i + m.end(): s.index("\n)", i + m.end())]
    a = np.array(re.findall(r"\(\s*([^\s()]+)\s+([^\s()]+)\s+([^\s()]+)\s*\)", body), float)
    assert a.shape == (n, 3)
    return a


def objetosci(case: Path) -> np.ndarray:
    s = czysty((case / "0" / "V").read_text(encoding="utf-8"))
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s+(\d+)\s*\(([^)]*)\)", s)
    return np.array(m.group(2).split(), float)


def platy_brzegu(case: Path) -> dict:
    s = czysty((case / "constant/polyMesh/boundary").read_text(encoding="utf-8"))
    return {m.group(1): int(re.search(r"nFaces\s+(\d+)", m.group(2)).group(1))
            for m in re.finditer(r"(\w+)\s*\{([^{}]*)\}", s) if "nFaces" in m.group(2)}


def blok(path: Path, plat: str) -> str:
    s = czysty(Path(path).read_text(encoding="utf-8"))
    s = s[s.index("boundaryField"):]
    return re.search(rf"\b{plat}\s*\{{([^{{}}]*)\}}", s).group(1)


def control(case: Path) -> dict:
    s = czysty((case / "system/controlDict").read_text(encoding="utf-8"))
    g = lambda k: re.search(rf"^\s*{k}\s+([^;\s]+)\s*;", s, re.M).group(1)
    return {"dt": float(g("deltaT")), "t_end": float(g("endTime")), "P": int(g("timePrecision"))}


def zapisy(case: Path) -> list[str]:
    out = []
    for d in case.iterdir():
        if d.is_dir() and re.fullmatch(r"[0-9.eE+\-]+", d.name):
            out.append(d.name)
    return sorted(out, key=float)


def q_analityczne(bid: str, t: np.ndarray) -> np.ndarray:
    if bid == "K06.1":
        m = WZ["moc"]["K06.1"]
        return KP * m["P_W"] * np.clip(t, 0.0, m["okno_s"][1])
    m = WZ["moc"]["K06.2"]
    a, b, P = m["t_szczyt_s"], m["t_koniec_s"], m["P_szczyt_W"]
    t = np.asarray(t, float)
    k = P / a
    E = np.where(t <= a, 0.5 * k * t ** 2, 0.5 * P * a + P * (t - a) - 0.5 * k * (t - a) ** 2)
    E = np.where(t >= b, 0.5 * P * b, E)
    return KP * E


@pytest.fixture(scope="module")
def run(k065_run):
    out, res = k065_run
    biegi = {}
    for b in k06_5.BIEGI:
        src = k06_5.katalog_przebiegu(out, b["przebieg"])
        case = src / b["case"]
        karta = k06_5.karta_biegu(src, b)
        biegi[b["id"]] = {"case": case, "karta": karta, "src": src}
    wiersze = [l.split(",") for l in (out / "bilans.csv").read_text(encoding="utf-8").splitlines()[2:]]
    return {"out": out, "res": res, "biegi": biegi, "csv": wiersze}


@pytest.fixture(scope="module")
def wlasne(run):
    """Niezależne przeliczenie testu: m, E_w, Q_in, rₘ, rₑ co krok; stan pól w chwilach zapisu."""
    out = {}
    for bid, b in run["biegi"].items():
        c = b["case"]
        V = objetosci(c)
        n = V.size
        t_m, m, Vh = dat(c / "postProcessing/masa/0/volFieldValue.dat")
        t_p, pbar, _ = dat(c / "postProcessing/srednie/0/volFieldValue.dat")
        ct = control(c)
        N = WZ["biegi"][bid]["N"]
        tn = ct["dt"] * np.arange(1, N + 1)
        p0, T0 = skalar(c / "0/p", n), skalar(c / "0/T", n)
        m0 = float(np.sum(p0 / (R * T0) * V))
        E0 = float(np.sum(p0 * V)) / (G - 1)
        Ew = pbar * float(np.sum(V)) / (G - 1)
        Q = q_analityczne(bid.split("/")[0], tn)
        Es = float(Q[-1])
        out[bid] = {"V": V, "Vh": Vh, "t_m": t_m, "t_p": t_p, "m": m, "pbar": pbar, "ct": ct, "tn": tn, "m0": m0, "E0": E0,
                    "Ew": Ew, "Q": Q, "rm": np.abs(m - m0) / m0, "re": np.abs(Ew - E0 - Q) / Es}
    return out


@pytest.fixture(scope="module")
def kod(run):
    return {bid: bilans_cfd.bilans(b["case"], b["karta"]) for bid, b in run["biegi"].items()}


# ---------------- A: ciągłość ----------------
def test_A_ciaglosc(run, wlasne):
    for bid, w in wlasne.items():
        N, dt_ = WZ["biegi"][bid]["N"], WZ["biegi"][bid]["dt_s"]
        assert w["ct"]["dt"] == pytest.approx(dt_, rel=1e-12) and w["ct"]["t_end"] == pytest.approx(WZ["biegi"][bid]["t_koniec_s"], rel=1e-12)
        for t in (w["t_m"], w["t_p"]):
            assert t.size == N, bid
            assert np.all(np.abs(t - w["tn"]) <= 0.5 * 10.0 ** (1 - w["ct"]["P"]) * w["tn"] + 1e-15), bid
        assert run["res"]["biegi"][bid]["n_krokow"] == N, bid
        assert abs(w["Vh"] - np.sum(w["V"])) / np.sum(w["V"]) <= TOL["V_wzgl"], bid
        assert np.sum(w["V"]) == pytest.approx(WZ["V_m3"], rel=1e-12)


# ---------------- B: spójność serii z polami ----------------
def test_B_spojnosc(run, wlasne):
    for bid, w in wlasne.items():
        c, V = run["biegi"][bid]["case"], w["V"]
        zap = {z["chwila"]: z for z in run["res"]["biegi"][bid]["chwile_zapisu"]}
        chw = [x for x in zapisy(c) if float(x) > 0]
        assert sorted(zap, key=float) == chw, bid
        for x in chw:
            i = int(round(float(x) / w["ct"]["dt"])) - 1
            mp = float(np.sum(skalar(c / x / "rho", V.size) * V))
            pV = float(np.sum(skalar(c / x / "p", V.size) * V))
            assert abs(mp - w["m"][i]) / mp <= TOL["spojnosc_wzgl"], (bid, x)
            assert abs(pV - w["pbar"][i] * np.sum(V)) / pV <= TOL["spojnosc_wzgl"], (bid, x)
            assert zap[x]["d_m_wzgl"] <= TOL["spojnosc_wzgl"] and zap[x]["d_pV_wzgl"] <= TOL["spojnosc_wzgl"], (bid, x)
            assert zap[x]["m_pole_kg"] == pytest.approx(mp, rel=1e-12), (bid, x)


# ---------------- C, D: kryteria ----------------
def test_C_masa(run):
    for bid, r in run["res"]["biegi"].items():
        assert r["status"] == "PASS", (bid, r.get("powod"))
        assert r["max_rm"] <= WZ["limity"]["rm"], bid


def test_D_energia(run):
    for bid, r in run["res"]["biegi"].items():
        assert r["max_re"] <= WZ["limity"]["re"] and r["max_re_k"] <= WZ["limity"]["re"], bid
        assert r["E_skala_J"] == pytest.approx(WZ["Q_gaz_koniec_J"], rel=1e-12), bid


# ---------------- E: brzeg zamkniętego zbiornika ----------------
def test_E_brzeg(run):
    for bid, b in run["biegi"].items():
        c = b["case"]
        pl = platy_brzegu(c)
        r = run["res"]["biegi"][bid]
        zap = {z["chwila"]: z for z in r["chwile_zapisu"]}
        for x in zapisy(c):
            for p in pl:
                assert re.search(r"type\s+zeroGradient\s*;", blok(c / x / "T", p)), (bid, x, p)
                assert re.search(r"type\s+noSlip\s*;", blok(c / x / "U", p)), (bid, x, p)
                if float(x) > 0:
                    v = re.search(r"value\s+uniform\s+([^;\s]+)\s*;", blok(c / x / "phi", p))
                    assert v and float(v.group(1)) == 0.0, (bid, x, p)
            if float(x) > 0:
                assert zap[x]["suma_phi_b_kg_s"] == 0.0 and all(v == 0.0 for v in zap[x]["phi_b_kg_s"].values()), (bid, x)
        assert r["M_b_calka_kg"] == 0.0 and r["Q_b_calka_J"] == 0.0, bid
        assert set(r["sciany"]) == set(pl), bid


# ---------------- F: przeliczenie ----------------
def test_F_zapisane(run, wlasne):
    wier = {}
    for w in run["csv"]:
        wier.setdefault(w[0], []).append(w)
    for bid, w in wlasne.items():
        r = run["res"]["biegi"][bid]
        assert r["max_rm"] == pytest.approx(float(w["rm"].max()), abs=1e-10), bid
        assert r["max_re"] == pytest.approx(float(w["re"].max()), abs=1e-10), bid
        assert r["m0_kg"] == pytest.approx(w["m0"], rel=1e-12) and r["Q_in_koniec_J"] == pytest.approx(float(w["Q"][-1]), abs=TOL["Q_J"])
        rows = wier[bid]
        assert len(rows) == WZ["biegi"][bid]["N"], bid
        rm = np.array([float(x[5]) for x in rows])
        re_ = np.array([float(x[10]) for x in rows])
        Rm = np.array([float(x[4]) for x in rows])
        Qc = np.array([float(x[7]) for x in rows])
        assert np.max(np.abs(rm - w["rm"])) <= 1e-10 and np.max(np.abs(re_ - w["re"])) <= 1e-10, bid
        assert np.max(np.abs(Rm - (w["m"] - w["m0"]))) <= TOL["przeliczenie_wzgl"] * w["m0"], bid
        assert np.max(np.abs(Qc - w["Q"])) <= TOL["Q_J"], bid


def test_F_kod(run, wlasne, kod):
    for bid, w in wlasne.items():
        r = kod[bid]
        assert r["status"] == "PASS", (bid, r.get("powod"))
        s = r["serie"]
        assert np.max(np.abs(s["m_kg"] - w["m"]) / w["m"]) <= 1e-12, bid
        assert np.max(np.abs(s["Q_in_J"] - w["Q"])) <= TOL["Q_J"], bid
        assert np.max(np.abs(s["E_w_J"] - w["Ew"])) <= 1e-12 * w["E0"], bid
        assert np.max(np.abs(s["rm"] - w["rm"])) <= 1e-10 and np.max(np.abs(s["re"] - w["re"])) <= 1e-10, bid
        assert r["m0_kg"] == pytest.approx(w["m0"], rel=1e-12) and r["E0_J"] == pytest.approx(w["E0"], rel=1e-12), bid
        c, V = run["biegi"][bid]["case"], w["V"]
        for z in r["chwile_zapisu"]:
            x = z["chwila"]
            rho, U = skalar(c / x / "rho", V.size), wektor(c / x / "U", V.size)
            Ek = float(np.sum(0.5 * rho * np.sum(U * U, axis=1) * V))
            assert abs(z["E_kin_J"] - Ek) <= 1e-9 * max(Ek, 1e-12) + 1e-20, (bid, x)


def test_F_ekin_niezerowa_K062(kod):
    """Warstwa danych: w K06.2 pole ma U ≠ 0, więc pominięcie E_kin jest wykrywalne (na K06.1 E_kin ≈ 0)."""
    for bid in kod:
        if bid.startswith("K06.2"):
            assert max(z["E_kin_J"] for z in kod[bid]["chwile_zapisu"]) > 1e-3, bid


# ---------------- X: przypadki błędne ----------------
def _sprawdz_x(wyn: dict) -> None:
    for x, oczek in WZ["X"].items():
        w = wyn[x]
        assert (w["status"], w["kod"]) == (oczek["status"], oczek["kod"]), (x, w["status"], w["kod"], w.get("powod"))
    x1 = wyn["X1"]
    assert x1["tylko_zapisy"]["status"] == WZ["X"]["X1"]["tylko_zapisy"], x1["tylko_zapisy"]
    assert x1["re_w_0_0555"] > WZ["X"]["X1"]["re_min"] and abs(x1["t_max_re_s"] - WZ["X"]["X1"]["t_s"]) < 1e-9
    assert wyn["X3"]["max_rm"] > WZ["limity"]["rm"]


def test_X_zapisane(run):
    _sprawdz_x(run["res"]["bledne"])
    for x in WZ["X"]:
        assert json.loads((run["out"] / "bledne" / x / "wynik.json").read_text(encoding="utf-8"))["status"] == WZ["X"][x]["status"]


def test_X_ciaglosc_warstwa():
    """Warstwa `ciaglosc` osobno (kontrola zgodności kroków obu serii zasłoniłaby jej mutację w X5)."""
    ust = {"dt": 1e-4, "t_end": 0.002, "P": 6}
    t = 1e-4 * np.arange(1, 21)
    assert np.allclose(bilans_cfd.ciaglosc(t, ust, "s"), t, rtol=0, atol=1e-18)
    for zle in (np.delete(t, 7), np.concatenate([t[:8], t[7:19]]), t * (1 + 1e-4)):
        with pytest.raises(bilans_cfd.BilansError) as e:
            bilans_cfd.ciaglosc(zle, ust, "s")
        assert e.value.kod == "E_CIAGLOSC"
    zaokr = np.array([float(f"{x:.6g}") for x in 3.125e-6 * np.arange(1, 3201)])
    assert bilans_cfd.ciaglosc(zaokr, {"dt": 3.125e-6, "t_end": 0.01, "P": 6}, "s")[-1] == pytest.approx(0.01, rel=1e-15)


def test_X_kod(run):
    b = run["biegi"]["K06.1"]
    _sprawdz_x(k06_5.przypadki_bledne(None, b["case"], b["karta"]))


# ---------------- W: pochodzenie ----------------
def test_W_skroty(run):
    out, res = run["out"], run["res"]
    assert res["zrodla_sha256"]
    for k, h in res["zrodla_sha256"].items():
        przeb = k.split("/")[0]
        if przeb in res["przebiegi_zrodlowe"]:
            p = k06_5.katalog_przebiegu(out, przeb) / k[len(przeb) + 1:]
        else:
            p = ROOT / k
        assert sha(p) == h, k
    assert res["manifesty_zrodel"]["rozne"] == [] and res["manifesty_zrodel"]["zgodne"] > 0
    for przeb in res["przebiegi_zrodlowe"]:
        man = json.loads((k06_5.katalog_przebiegu(out, przeb) / "results.json").read_text(encoding="utf-8"))["pliki_sha256"]
        for k, h in res["zrodla_sha256"].items():
            if k.startswith(przeb + "/") and k[len(przeb) + 1:] in man:
                assert man[k[len(przeb) + 1:]] == h, k
    k061 = json.loads((k06_5.katalog_przebiegu(out, k06_5.PRZEBIEG_K061) / "results.json").read_text(encoding="utf-8"))
    for k, h in res["wejscia_sha256"].items():
        assert k061["wejscia_sha256"][k] == h == sha(ROOT / k), k
    for k, h in res["pliki_sha256"].items():
        assert sha(out / k) == h, k
    assert res["spec"]["sha256"] == sha(ROOT / res["spec"]["file"])
