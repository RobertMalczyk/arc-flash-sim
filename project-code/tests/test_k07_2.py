"""K07.2 — kalibracja kₚ na Li E1 (CAL, NUM) w CFD, sonda S5 (T21, T49). Kryteria: raporty/K07_2_specyfikacja.md (K1–K14, X1–X10,
TECH §12). Odczyt niezależny: test sam czyta źródła (CSV krzywej autorów, prądu i mocy, pliki sond K06.8 i kandydatów), sam liczy
funkcję łamanej (konwencja E1), J, kₚ_lin, metryki, X_E (sinus autorów), T09 okna P7 i błędy e. Składniki U95 modelu i referencji
liczy funkcjami odebranymi w K06.8 i K06.9 (nie kodem K07.2), łączenie MC tym samym ziarnem. Stałe ze spec., nie z results.
Przypadki błędne X1–X10 dodatkowo na świeżo (atrapa syntetyczna w tmp). Brak źródła → pytest.fail. Tolerancje ze spec. §10."""
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC_REL, REJ_REL = "raporty/K07_2_specyfikacja.md", "inputs/przypadki/LI-CAL-E1/rejestr_P7.json"
K017, K018, K034 = "runs/K01.7-20261211T080952-2edb5ae8", "runs/K01.8-20261211T100406-61b5eb1b", "runs/K03.4-20261211T131144-877b81b9"
K068, K069 = "runs/K06.8-20261211T214052-a2bfb141", "runs/K06.9-20261213T184835-f6904152"
BIEGI = ("B", "h2", "h3", "dt2", "dt3", "a030")
SHA = {   # spec. §3
    "inputs/przypadki/LI-CYL-CFD-E1/case.json": "6cb1db02a05386ac398027a1e6948f75732d3d04eaa7e87d90416f80355ad0c3",
    "inputs/przypadki/LI-CYL-CFD-E1-U95/warianty.json": "33a80913400fd8f453e6a40ec4b5fb3ab1232c09f33796e992a5a0b2a547ea6c",
    "inputs/przypadki/LI-CYL-0D-E1/case.json": "e8db35fb243c490cd214eaa0d26401d09f127cef0d4e489ddf8127d4b9b36032",
    f"{K034}/moc_LI-E1.csv": "408a7284eec93d6290f7afdd9c3d1e8a61459c7006ce880adb5be4ddcf133d62",
    f"{K034}/moc_LI-E1.json": "682aa1400deafa8c70a66585f16594af3ed19487f8de992449833b710c9c6358",
    f"{K018}/kanaly/LI-E1-dp14-calc_A.csv": "5585950959aaf12119612148700358fc3d61e96ea9feeadef63d0d30cb18526a",
    f"{K018}/kanaly/LI-E1-dp14-calc_B.csv": "f13a116060b74647a0c82ae7feed4235f7846c8c87ca3ad4f2542aa27d282695",
    f"{K018}/results.json": "f168e755f1038d3046ca960dfaf813b63de280a458384cef6d148a166ab7e97d",
    f"{K017}/kanaly/LI-E1-i_A.csv": "62840b958a8501c8c58b803e0bda053cbcb1a426f8529f40ab64a659ef3d0b96",
    f"{K068}/results.json": "449b9c9aa9b9a3cadd9cdf1a4fc560f177220065332259b8b40a77cc8926a361",
    f"{K068}/cfd/B/case/postProcessing/sondy/0/p": "86e795e4329f6d3d7eb332393585c905769e85a03ef7f3ed435ab60d3eef19c2",
    f"{K068}/cfd/h2/case/postProcessing/sondy/0/p": "40657d2978b505afc06a1de469b4e08a2f8110e5347431a57c993f2f3a20a3ab",
    f"{K068}/cfd/h3/case/postProcessing/sondy/0/p": "f67e4686d3897283486577259c1dd76f4f913e028df3cf003df52833fc30fe02",
    f"{K068}/cfd/dt2/case/postProcessing/sondy/0/p": "a75d72db1e88178b00142db7e2a5e94fb8097ac9f2428646e83e2b94d495d3c9",
    f"{K068}/cfd/dt3/case/postProcessing/sondy/0/p": "db9257e90e762b41629b245eac92cf4d1f05ecf434934c0ec0755975844857c2",
    f"{K068}/cfd/a030/case/postProcessing/sondy/0/p": "49611b45e43bb6899c0226b3003a825618a41b5e9e731528e7238c479eec5902",
    f"{K069}/results.json": "b148d94adbf72f49bec0d3c0d42bf05e345932982bf0c7451420e60dac686f45",
    "zrodla/rejestr_rodzin.json": "30688571e6046b3045b0edbf6112342c789618a176e228d0d3ed78e19371bde6",
}
D = 1e-5
MC_POR, MC_MOD = (1_000_000, 20261214, 0.95), (1_000_000, 20261211, 0.95)
LIMIT_NUM, LIMIT_KP, BUDZET, TOL_GR, KP_SYN, KP_AUT, E_PUB = 0.15, 0.01, 20, 1e-3, 0.42, 0.51, 27488.0
SKL_MOD, SKL_REF, MET = ("h", "dt", "polozenie", "strefa"), ("AB", "rozdzielczosc", "zegar", "rozbieznosc"), ("pik_Pa", "impuls_Pa_s", "krzywa")
OCZ_X = {"X1": "E_DOSTEP_ROLA", "X2": "E_TYP_REFERENCJI", "X5": "E_PARAMETR", "X6": "E_WEJSCIE", "X9": "E_ZAMROZONY"}


# ======================= własne odczyty i definicje =======================
def shaf(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def zrodlo(rel):
    p = ROOT / rel
    if not p.is_file():
        pytest.fail(f"brak pliku źródłowego {rel}")
    return p


def csv2(p):
    d = np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2)
    return d[:, 0], d[:, 1]


def jl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def siatka(T):
    return np.arange(1, int(np.floor(T / D + 1e-9)) + 1) * D


def lamana(tv, yv, t):
    """Własna funkcja łamanej (spec. §4, K06.9 §4): średnia odcinków o rosnącym t pokrywających t; konwencja E1."""
    t = np.asarray(t, float)
    s, n = np.zeros(t.size), np.zeros(t.size)
    for i in np.nonzero(np.diff(tv) > 0)[0]:
        a, b = tv[i], tv[i + 1]
        w = (t >= a) & (t <= b)
        s[w] += yv[i] + (yv[i + 1] - yv[i]) * (t[w] - a) / (b - a)
        n[w] += 1
    f = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    f[t <= 0] = 0.0
    lin = (t > 0) & (t < tv[0])
    f[lin] = yv[0] * t[lin] / tv[0]
    return f


def T1():
    return json.loads(zrodlo(f"{K069}/results.json").read_text(encoding="utf-8"))["kontrole"]["K4"]["okna"]["E1"]["T_s"]


def ref_na(t):
    tv, yv = csv2(zrodlo(f"{K018}/kanaly/LI-E1-dp14-calc_A.csv"))
    return lamana(tv, yv, t)


def sondy(case):
    """Własny parser pliku sond: czas, macierz p; p₀ z 0/p (internalField uniform)."""
    rows = [l.split() for l in (Path(case) / "postProcessing/sondy/0/p").read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]
    a = np.array([[float(x) for x in r] for r in rows])
    p0 = float(re.search(r"internalField\s+uniform\s+([0-9.eE+\-]+)", (Path(case) / "0/p").read_text(encoding="utf-8")).group(1))
    return a[:, 0], a[:, 1:], p0


def ids68():
    return json.loads(zrodlo(f"{K068}/results.json").read_text(encoding="utf-8"))["wynik"]["ids"]


def seria(p):
    return csv2(p)


def uporzadkowana(v, szum):
    """Reguła T09 (K06.2): |d23| < |d12| albo obie zmiany w szumie."""
    d12, d23 = v[1] - v[0], v[2] - v[1]
    return (abs(d12) <= szum * abs(v[2]) and abs(d23) <= szum * abs(v[2])) or abs(d23) < abs(d12)


def imp0(t, y):
    g = np.maximum(np.r_[0.0, y], 0.0)
    return float(np.sum(0.5 * (g[1:] + g[:-1]) * np.diff(np.r_[0.0, t])))


def wzgl(a, b, dol=1e-3):
    return abs(a - b) / max(abs(b), dol)


@pytest.fixture(scope="module")
def R(k072_run):
    out, r = k072_run
    if r.get("blad"):
        pytest.fail(f"przebieg z błędem: {r['blad']}")
    return out, r


@pytest.fixture(scope="module")
def U():
    return siatka(T1())


@pytest.fixture(scope="module")
def fref(U):
    return ref_na(U)


def historia(out):
    return jl(out / "cal" / "historia.jsonl")


def kat_kand(out):
    return out / "cal" / "kandydaci"


# ======================= K1 wejścia i kolejność =======================
def test_K1_wejscia_i_spec_przed_seria(R):
    out, r = R
    for rel, s in SHA.items():
        assert shaf(zrodlo(rel)) == s, rel
        assert r["kontrole"]["K1"]["sha_przed"][rel] == s and r["kontrole"]["K1"]["sha_po"][rel] == s, rel
    assert shaf(out / "wejscia" / "case_CFD.json") == SHA["inputs/przypadki/LI-CYL-CFD-E1/case.json"]
    assert shaf(out / "wejscia" / "warianty.json") == SHA["inputs/przypadki/LI-CYL-CFD-E1-U95/warianty.json"]
    assert shaf(out / "wejscia" / "case_0D.json") == SHA["inputs/przypadki/LI-CYL-0D-E1/case.json"]
    assert r["spec"]["sha256"] == shaf(zrodlo(SPEC_REL))
    wp = [x for x in jl(ROOT / "rejestr/praca_ai.jsonl") if x.get("zadanie") == "K07.2" and x.get("rodzaj") == "zamrozenie_przed_odczytem"
          and (x.get("sha256") or {}).get(SPEC_REL) == r["spec"]["sha256"]]
    assert wp and wp[0]["sha256"][REJ_REL] == shaf(zrodlo(REJ_REL))
    starty = [x["czas"] for x in jl(kat_kand(out) / "index.jsonl") if x["status"] == "START"]
    t1 = datetime.fromisoformat(min(starty))
    assert datetime.fromisoformat(wp[0]["czas"]) < t1
    e0 = json.loads((out / "etap0.json").read_text(encoding="utf-8"))
    assert datetime.fromisoformat(e0["zapisano"]) < t1
    assert r["kontrole"]["K1"]["status"] == "PASS"


# ======================= K2 bramka =======================
def test_K2_bramka_i_odmowy(R):
    out, r = R
    from arcflash import partition
    reg = json.loads(zrodlo(REJ_REL).read_text(encoding="utf-8"))
    e = {x["exp_id"]: x for f in reg["rodziny"] for x in f["eksperymenty"]}
    assert (e["E1-NUM"]["rola"], e["E1-NUM"]["typ"]) == ("CAL", "NUM") and e["E2-EXP"]["rola"] == "DEV" and e["E1-EXP"]["typ"] == "EXP"
    assert e["E1-NUM"]["sha256_A"] == SHA[f"{K018}/kanaly/LI-E1-dp14-calc_A.csv"]
    assert partition.check_partition(partition.load_registry(zrodlo(REJ_REL)))["kolizje"] == []
    a = r["atrapa"]
    dz = r["seria"]["wynik"]["cal"]["dziennik"] + (a["X1"]["dziennik"] or []) + (a["X2"]["dziennik"] or []) + \
        sum(((a["X3"][x]["dziennik"] or []) for x in ("E3", "HOLD")), [])
    odcz = [x for x in dz if x["decyzja"] == "ODCZYT"]
    assert len(odcz) == 2 and {x["exp_id"] for x in odcz} == {"E1-NUM"}
    assert a["X1"]["kod"] == "E_DOSTEP_ROLA" and a["X2"]["kod"] == "E_TYP_REFERENCJI"
    assert all(a["X3"][x]["kod"] == "E_DOSTEP" and a["X3"][x]["reads"] == 0 for x in ("E3", "HOLD"))
    assert r["kontrole"]["K2"]["status"] == "PASS"


# ======================= K3 C001 = K06.8 B =======================
def test_K3_C001_rowny_B(R):
    out, r = R
    prot = json.loads((out / "cal" / "protokol.json").read_text(encoding="utf-8"))
    if r["tryb"] != "cfd":
        assert prot["model"] == "atrapa" and r["kontrole"]["K3"]["status"] == "NIE_DOTYCZY"
        return
    assert prot["model"] == "CFD"
    c1 = next(h for h in historia(out) if h["kandydat_id"] == "C001")
    assert c1["theta"]["kp"] == 0.5
    ca, cb = kat_kand(out) / c1["run_id"] / "cfd" / "bieg" / "case", zrodlo(f"{K068}/cfd/B/case/0/p").parent.parent
    for c in ("0.01", "0.02", "0.03", "0.04", "0.05", "0.06"):
        for f in ("p", "T", "U", "rho", "phi"):
            assert (ca / c / f).read_bytes() == (cb / c / f).read_bytes(), f"{c}/{f}"
    for p in (cb / "constant" / "polyMesh").iterdir():
        if p.is_file():
            assert (ca / "constant" / "polyMesh" / p.name).read_bytes() == p.read_bytes(), p.name
    ta, pa, _ = sondy(ca)
    tb, pb, _ = sondy(cb)
    assert pa.shape == pb.shape and pa.shape[1] == 41 and np.array_equal(ta, tb) and np.array_equal(pa, pb)
    assert r["kontrole"]["K3"]["status"] == "PASS"


# ======================= K4 J z plików =======================
def test_K4_J_z_plikow(R, U, fref):
    out, r = R
    h = historia(out)
    assert h
    jS5 = ids68().index("S5")
    for x in h:
        if x["status"] != "DOPUSZCZONY":
            assert x["status"] == "FAIL" and x["kod"], x
            continue
        t, m = seria(kat_kand(out) / x["run_id"] / "seria_S5.csv")
        assert t.size == U.size and np.max(np.abs(t - U)) <= 1e-9
        if r["tryb"] == "cfd":
            ts, P, p0 = sondy(kat_kand(out) / x["run_id"] / "cfd" / "bieg" / "case")
            w = (ts > 0) & (ts <= U[-1] + 1e-9)
            assert np.array_equal(m, P[w, jS5] - p0)
            an = json.loads((kat_kand(out) / x["run_id"] / "analiza.json").read_text(encoding="utf-8"))
            assert an["kp"] == x["theta"]["kp"] and an["atrapa"] is False
        else:                                    # atrapa (spec. §9): m = (kₚ/0,5)·S5 biegu B K06.8
            ts, P, p0 = sondy(zrodlo(f"{K068}/cfd/B/case/0/p").parent.parent)
            w = (ts > 0) & (ts <= U[-1] + 1e-9)
            assert np.allclose(m, x["theta"]["kp"] / 0.5 * (P[w, jS5] - p0), rtol=1e-14, atol=0)
        J = float(np.mean((m - fref) ** 2))
        assert wzgl(x["J_Pa2"], J) <= 1e-12, x["kandydat_id"]
    assert r["kontrole"]["K4"]["status"] == "PASS"


# ======================= K5 liczniki =======================
def test_K5_liczniki(R):
    out, r = R
    h = historia(out)
    idx = jl(kat_kand(out) / "index.jsonl")
    kat = [p for p in kat_kand(out).iterdir() if p.is_dir()]
    prot = json.loads((out / "cal" / "protokol.json").read_text(encoding="utf-8"))
    L = r["seria"]["wynik"]["liczniki"]
    n = len(h)
    assert n == sum(x["status"] == "START" for x in idx) == len(kat) == L["menedzer"]
    opt = r["seria"]["wynik"]["optymalizator"]
    if opt.get("nfev") is not None:
        assert n == opt["nfev"] + 1
    assert n <= prot["budzet_biegow"] and prot["budzet_biegow"] + len(prot["n_rob"]) <= BUDZET
    if r["tryb"] == "cfd":
        assert sum((p / "cfd" / "bieg" / "case" / "log.rhoPimpleFoam").is_file() for p in kat) == n
        wcz = []
        for d in sorted((ROOT / "runs").glob("K07.2-*")):
            if d.name >= out.name:
                continue
            pp = d / "cal" / "protokol.json"
            if pp.exists() and json.loads(pp.read_text(encoding="utf-8")).get("model") == "CFD":
                wcz += [x for x in jl(d / "cal" / "kandydaci" / "index.jsonl") if x["status"] == "START"]
        assert len(wcz) == len(prot["n_rob"])
    assert r["kontrole"]["K5"]["status"] == "PASS"


# ======================= K6 wybór i zamrożenie =======================
def test_K6_wybor(R):
    out, r = R
    dop = [x for x in historia(out) if x["status"] == "DOPUSZCZONY"]
    best = min(dop, key=lambda x: (x["J_Pa2"], x["n"]))
    kp = r["wynik"]["kp_CAL"]
    assert best["theta"]["kp"] == kp and best["kandydat_id"] == r["wynik"]["kandydat"]
    fr = json.loads((out / "cal" / "freeze.json").read_text(encoding="utf-8"))
    assert fr["kandydat_id"] == best["kandydat_id"] and fr["parametry"]["kp"] == kp
    assert r["seria"]["wynik"]["optymalizator"]["success"] is True
    assert min(kp, 1 - kp) > TOL_GR
    assert r["kontrole"]["K6"]["status"] == "PASS"


# ======================= K7 odzysk =======================
def test_K7_odzysk_kp(R):
    out, r = R
    h = jl(out / "atrapa" / "K7" / "historia.jsonl")
    dop = [x for x in h if x["status"] == "DOPUSZCZONY"]
    best = min(dop, key=lambda x: (x["J_Pa2"], x["n"]))
    assert abs(best["theta"]["kp"] - KP_SYN) <= LIMIT_KP and len(h) <= BUDZET
    assert (out / "atrapa" / "K7" / "freeze.json").is_file()
    assert r["kontrole"]["K7"]["status"] == "PASS"


# ======================= K8 rachunek liniowy =======================
def test_K8_kp_lin(R, fref):
    out, r = R
    c1 = next(x for x in historia(out) if x["kandydat_id"] == "C001")
    assert c1["status"] == "DOPUSZCZONY"
    _, m1 = seria(kat_kand(out) / c1["run_id"] / "seria_S5.csv")
    kl = c1["theta"]["kp"] * float(np.sum(m1 * fref) / np.sum(m1 * m1))
    assert wzgl(r["wynik"]["kp_lin"], kl) <= 1e-9
    assert abs(r["wynik"]["kp_CAL"] - kl) <= LIMIT_KP
    assert r["kontrole"]["K8"]["status"] == "PASS"


# ======================= K9 W2 =======================
def test_K9_W2(R):
    out, r = R
    from arcflash import energia, luk
    k0 = json.loads((out / "wejscia" / "case_0D.json").read_text(encoding="utf-8"))
    rm = k0["source"]["rekord_M07"]
    m07 = luk.replay(out / "wejscia" / "P_LI-E1.csv", rm["port"], tuple(rm["okno_s"]))
    qa = energia.rozdziel({**m07, "P_W": (1.06 * np.asarray(m07["P_W"])).tolist()}, 0.5, "s", "t")["Q_gaz_W"]
    qb = energia.rozdziel(m07, 0.53, "s", "t")["Q_gaz_W"]
    assert np.max(np.abs(qa - qb)) <= 1e-15 * np.max(np.abs(qb))
    h = jl(out / "atrapa" / "W2" / "historia.jsonl")
    assert sum(x["kandydat_id"].startswith("S") for x in h) == 4 and not any(x["kandydat_id"].startswith("C") for x in h)
    cz = json.loads((out / "atrapa" / "W2" / "czulosc.json").read_text(encoding="utf-8"))
    assert cz["rzad"] == 1 and cz["decyzja"] == "ODMOWA"
    assert r["atrapa"]["W2"]["blad"]["kod"] == "E_NIEIDENTYFIKOWALNE"
    assert r["kontrole"]["K9"]["status"] == "PASS"


# ======================= K10 przypadki błędne (zapis) =======================
def test_K10_przypadki_zapisane(R):
    out, r = R
    a = r["atrapa"]
    for k, kod in OCZ_X.items():
        assert a[k]["kod"] == kod, k
    for k in ("X5", "X6"):
        assert a[k]["licznik"] == 0 and a[k]["katalogi"] == 0 and not (out / "atrapa" / k / "kandydaci" / "index.jsonl").exists()
    assert len(jl(out / "atrapa" / "X4" / "historia.jsonl")) == 3 and a["X4"]["freeze"]["kod"] == "E_BUDZET"
    assert len([p for p in (out / "atrapa" / "X4" / "kandydaci").iterdir() if p.is_dir()]) == 3
    for k in ("X7", "X7b"):
        h = jl(out / "atrapa" / k / "historia.jsonl")
        zle = [x for x in h if abs(x["theta"]["kp"] - KP_SYN) <= 0.005]
        assert zle and all(x["status"] == "FAIL" and x["kod"] == "E_ANALIZA" for x in zle)
        assert abs(a[k]["wybrany"]["theta"]["kp"] - KP_SYN) > 0.005
    assert a["X8"]["freeze"]["kod"] == "E_NA_GRANICY" and a["X8"]["wybrany"]["theta"]["kp"] > 0.99
    h10 = jl(out / "atrapa" / "X10" / "historia.jsonl")
    assert h10[0]["kandydat_id"] == "C001" and h10[0]["kod"] == "E_SIATKA"
    assert r["kontrole"]["K10"]["status"] == "PASS"


# ======================= K10 przypadki błędne (świeże, atrapa syntetyczna) =======================
@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    from arcflash import kalibracja_cfd as KC
    d = tmp_path_factory.mktemp("k072syn")
    Us = np.arange(1, 201) * D
    mB = 1e4 * (1 - np.exp(-Us / 5e-4)) + 50 * np.sin(Us / 1e-4)
    pl = {}
    for k in ("karta_CFD", "warianty", "moc"):
        pl[k] = d / f"{k}.txt"
        pl[k].write_text(f"{k}\n", encoding="utf-8")
    pl["karta_0D"] = d / "karta_0D.json"
    pl["karta_0D"].write_text(json.dumps({"source": {"kp": 0.5}}), encoding="utf-8")
    sha = {k: shaf(p) for k, p in pl.items()}
    mag = d / "mag"
    mag.mkdir()
    eks = []
    for nm, kp in (("S42", 0.42), ("SG", 1.25)):
        p = mag / f"{nm}.csv"
        p.write_text("t_s,cisnienie_Pa\n" + "".join(f"{float(t)!r},{float(v)!r}\n" for t, v in zip(Us, kp / 0.5 * mB)), encoding="utf-8",
                     newline="\n")
        eks.append({"exp_id": nm, "rola": "CAL", "typ": "NUM", "plik_A": p.name, "sha256_A": shaf(p), "plik_B": p.name, "sha256_B": shaf(p)})
    rej = d / "rej.json"
    rej.write_text(json.dumps({"wersja": 1, "rodziny": [{"family_id": "SYN", "rodzic": None, "publikacje": [], "eksperymenty": eks}]}),
                   encoding="utf-8")
    return {"d": d, "U": Us, "mB": mB, "pl": pl, "sha": sha, "rej": rej, "mag": mag, "KC": KC}


def _men(s, nm, cal, wada=None, budzet=20, pl=None, prot=None):
    KC = s["KC"]
    p = prot or KC.protokol_P7(s["pl"]["karta_0D"], budzet, s["sha"])
    return KC.MenedzerCFD(s["d"] / nm, nm, p, cal, KC.ModelAtrapa(s["U"], s["mB"], pl or s["pl"], wada=wada))


def test_X1_X3_swieze(U):
    from arcflash import kalibracja_cfd as KC
    rej, mag = zrodlo(REJ_REL), ROOT / "runs"
    for e, kod in (("E2-EXP", "E_DOSTEP_ROLA"), ("E1-EXP", "E_TYP_REFERENCJI"), ("E3", "E_DOSTEP"), ("HOLD", "E_DOSTEP")):
        with pytest.raises(KC.KalibracjaError) as x:
            KC.wczytaj_ref(rej, mag, e, "NUM", U)
        assert x.value.kod == kod and x.value.szczegoly["reads"] == 0, e


def test_X4_X5_X6_swieze(syn):
    KC = syn["KC"]
    cal = KC.wczytaj_ref(syn["rej"], syn["mag"], "S42", "NUM", syn["U"])
    m = _men(syn, "X4", cal, budzet=3)
    w = m.kalibruj()
    assert w["liczniki"]["menedzer"] == 3 and w["optymalizator"]["przerwane"] == "E_BUDZET"
    with pytest.raises(KC.KalibracjaError) as x:
        m.zamroz(w)
    assert x.value.kod == "E_BUDZET"
    m5 = _men(syn, "X5", cal)
    with pytest.raises(KC.KalibracjaError) as x:
        m5._bieg({"kp": 1.2}, "C")
    assert x.value.kod == "E_PARAMETR" and m5.licznik == 0 and not any(p.is_dir() for p in m5.mgr.root.iterdir())
    pl6 = dict(syn["pl"])
    pl6["karta_CFD"] = syn["d"] / "karta_inna.txt"
    pl6["karta_CFD"].write_text("karta_CFE\n", encoding="utf-8")
    m6 = _men(syn, "X6", cal, pl=pl6)
    with pytest.raises(KC.KalibracjaError) as x:
        m6._bieg({"kp": 0.5}, "C")
    assert x.value.kod == "E_WEJSCIE" and m6.licznik == 0


def test_X7_X10_swieze(syn):
    KC = syn["KC"]
    cal = KC.wczytaj_ref(syn["rej"], syn["mag"], "S42", "NUM", syn["U"])
    for nm, wada in (("X7", "K4"), ("X7b", "K5")):
        m = _men(syn, nm, cal, wada=lambda th, wada=wada: wada if abs(th["kp"] - KP_SYN) <= 0.005 else None)
        w = m.kalibruj()
        assert abs(w["wybrany"]["theta"]["kp"] - KP_SYN) > 0.005 and w["wybrany"]["J_Pa2"] > 0
        assert any(h["kod"] == "E_ANALIZA" for h in w["historia"])
    m = _men(syn, "X10", cal, wada=lambda th: "SIATKA" if th["kp"] == 0.5 else None)
    w = m.kalibruj()
    assert w["historia"][0]["kod"] == "E_SIATKA" and w["historia"][0]["status"] == "FAIL"


def test_X8_X9_swieze_i_TG(syn):
    """X8/T-G: optimum za granicą → E_NA_GRANICY; przy tolerancji 10⁻⁶ ten sam przypadek zamraża się (spec. §12). X9: drugi zapis."""
    KC = syn["KC"]
    cG = KC.wczytaj_ref(syn["rej"], syn["mag"], "SG", "NUM", syn["U"])
    m = _men(syn, "X8", cG)
    w = m.kalibruj()
    assert 1 - w["wybrany"]["theta"]["kp"] <= TOL_GR
    with pytest.raises(KC.KalibracjaError) as x:
        m.zamroz(w)
    assert x.value.kod == "E_NA_GRANICY"
    p = KC.protokol_P7(syn["pl"]["karta_0D"], 20, syn["sha"])
    p["zamrozenie"]["tol_granica"] = 1e-6
    m2 = _men(syn, "TG", cG, prot=p)
    w2 = m2.kalibruj()
    assert m2.zamroz(w2)["parametry"]["kp"] == w2["wybrany"]["theta"]["kp"]
    c42 = KC.wczytaj_ref(syn["rej"], syn["mag"], "S42", "NUM", syn["U"])
    m9 = _men(syn, "X9", c42)
    w9 = m9.kalibruj()
    fr = m9.zamroz(w9)
    assert abs(fr["parametry"]["kp"] - KP_SYN) <= LIMIT_KP
    with pytest.raises(KC.KalibracjaError) as x:
        m9.zamroz(w9)
    assert x.value.kod == "E_ZAMROZONY"


# ======================= K11 zamrożenie =======================
def test_K11_zamrozenie(R):
    out, r = R
    from arcflash import kalibracja as M16
    assert M16.sprawdz_freeze(out / "cal" / "freeze.json")["ok"]
    z = json.loads((out / "zamrozenie_P7.json").read_text(encoding="utf-8"))
    body = {k: v for k, v in z.items() if k != "hash"}
    assert M16.sha256_obj(body) == z["hash"] == r["wynik"]["zamrozenie"]["hash"]
    fr = json.loads((out / "cal" / "freeze.json").read_text(encoding="utf-8"))
    assert z["freeze"]["hash_freeze"] == fr["hash_freeze"] and z["kp_CAL"] == r["wynik"]["kp_CAL"]
    assert z["okno"]["T1_s"] == T1() and z["spec"]["sha256"] == shaf(zrodlo(SPEC_REL))
    assert r["atrapa"]["X9"]["kod"] == "E_ZAMROZONY"
    assert r["kontrole"]["K11"]["status"] == "PASS"


# ======================= energia i X_E (spec. §5) =======================
def _energia(U):
    tp, P = csv2(zrodlo(f"{K034}/moc_LI-E1.csv"))
    Ec = np.r_[0.0, np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(tp))]
    ti, yi = csv2(zrodlo(f"{K017}/kanaly/LI-E1-i_A.csv"))
    o = np.argsort(ti, kind="stable")
    ti, yi = ti[o], yi[o]
    Pa, Pb = [], []
    for k in range(6):
        w = (tp > 0.01 * k) & (tp < 0.01 * (k + 1))
        Pa.append(P[w].max())
        wi = (ti > 0.01 * k) & (ti < 0.01 * (k + 1))
        Pb.append(np.interp(ti[wi][np.argmax(np.abs(yi[wi]))], tp, P))
    Er = np.interp(U, tp, Ec)
    out = {"E_dol": Ec[-1], "Es": {"a": sum(Pa) * 0.02 / np.pi, "b": sum(Pb) * 0.02 / np.pi}, "xe": {}}
    for wn, Pm in (("a", Pa), ("b", Pb)):
        r = np.zeros(U.size)
        for i, t in enumerate(U):
            k = min(int(t // 0.01), 5)
            r[i] = sum(Pm[:k]) * 0.02 / np.pi + Pm[k] / (100 * np.pi) * (1 - np.cos(100 * np.pi * (t - 0.01 * k)))
        s = np.sum(Er * r) / np.sum(Er * Er)
        d = s * Er - r
        out["xe"][wn] = {"s": s, "pik_Pa": abs((s * Er).max() - r.max()) / r.max(), "impuls_Pa_s": abs(imp0(U, s * Er) - imp0(U, r)) / imp0(U, r),
                         "krzywa": np.sqrt(np.mean(d * d)) / (r.max() - min(r.min(), 0))}
    return out


def test_energia_i_XE(R, U):
    out, r = R
    e0 = json.loads((out / "etap0.json").read_text(encoding="utf-8"))["energia"]
    en = _energia(U)
    assert abs(en["Es"]["b"] - 27537.92) <= 0.01 and abs(en["Es"]["a"] - 27684.31) <= 0.01     # spec. §2
    for w in ("a", "b"):
        assert wzgl(e0["E_sin_J"][w], en["Es"][w]) <= 1e-9
        for q in MET + ("s",):
            assert wzgl(e0["X_E_warianty"][w][q], en["xe"][w][q]) <= 1e-9, (w, q)
    for q in MET:
        assert e0["X_E_NUM"][q] == max(e0["X_E_warianty"]["a"][q], e0["X_E_warianty"]["b"][q])
    assert wzgl(e0["kp_rownowazne"]["E_sin(b)"], KP_AUT * en["Es"]["b"] / en["E_dol"]) <= 1e-9
    assert wzgl(e0["kp_rownowazne"]["E_pub"], KP_AUT * E_PUB / en["E_dol"]) <= 1e-9


# ======================= K12 U95 porównania =======================
def test_K12_U95_porownania(R, U, fref):
    out, r = R
    from arcflash import k06_8, k06_9, zbieznosc
    T = T1()
    ids = ids68()
    met, serie = {}, {}
    for b in BIEGI:
        m = k06_8.metryki_sond(ROOT / f"{K068}/cfd/{b}/case", ids, (0.0, T))
        met[b], serie[b] = m["metryki"], {"t": m["t"], "f": m["f"], "ids": m["ids"]}
    sk = k06_8.skladniki(met, serie, [i for i in ids if i.startswith("R")], (0.0, T), "S5")
    for os_, lst in (("h", ("B", "h2", "h3")), ("dt", ("B", "dt2", "dt3"))):
        for q in ("pik_Pa", "impuls_Pa_s"):
            v = [met[b]["S5"][q] for b in lst]
            if not uporzadkowana(v, zbieznosc.SZUM):
                sk[q][os_] = max(abs(x - v[0]) / v[0] for x in v[1:])
    tv, yv = csv2(zrodlo(f"{K018}/kanaly/LI-E1-dp14-calc_A.csv"))
    tB, yB = csv2(zrodlo(f"{K018}/kanaly/LI-E1-dp14-calc_B.csv"))
    kr = {"A": k06_9.Krzywa(tv, yv, konwencja=True), "B": k06_9.Krzywa(tB, yB, konwencja=True)}
    kal = json.loads(zrodlo(f"{K018}/results.json").read_text(encoding="utf-8"))["kanaly"]["LI-E1-dp14-calc"]
    a = json.loads(zrodlo(f"{K069}/results.json").read_text(encoding="utf-8"))["kontrole"]["K3"]["zegar"]["E1-NUM"]["a_s"]
    Rf = k06_9.referencja("E1-NUM", kr, kal, a, T, D, 100, None)
    Mr = k06_9.metryki(kr["A"], T, D)
    xe = _energia(U)["xe"]
    _, mw = seria(kat_kand(out) / r["wynik"]["run_id_kandydata"] / "seria_S5.csv")
    Mm = {"pik_Pa": mw.max(), "impuls_Pa_s": imp0(U, mw), "krzywa": mw.max() - mw.min()}
    Up = r["wynik"]["U95_por"]
    for q in MET:
        skala = Mm[q] / (Mr["zakres_Pa"] if q == "krzywa" else Mr[q])
        c = [sk[q][s] * skala for s in SKL_MOD] + [Rf["skladniki"][s][q] for s in SKL_REF] + [max(xe["a"][q], xe["b"][q])]
        assert all(np.isfinite(c)) and min(c) >= 0 and len(c) == 9
        for x, y in zip(c, Up[q]["skladniki"]):
            assert wzgl(y, x) <= 1e-9, q
        u = k06_8.u95_mc(c, *MC_POR)["U95"]
        assert abs(u - Up[q]["U95"]) <= 1e-12, q
    assert r["kontrole"]["K12"]["status"] == "PASS"


# ======================= e i werdykt (zapis „kalibracja, nie walidacja”) =======================
def test_e_i_werdykt_T25_podobny(R, U, fref):
    out, r = R
    from arcflash import k06_9
    tv, yv = csv2(zrodlo(f"{K018}/kanaly/LI-E1-dp14-calc_A.csv"))
    Mr = k06_9.metryki(k06_9.Krzywa(tv, yv, konwencja=True), T1(), D)
    _, mw = seria(kat_kand(out) / r["wynik"]["run_id_kandydata"] / "seria_S5.csv")
    e = {"pik_Pa": abs(mw.max() - Mr["pik_Pa"]) / Mr["pik_Pa"], "impuls_Pa_s": abs(imp0(U, mw) - Mr["impuls_Pa_s"]) / Mr["impuls_Pa_s"],
         "krzywa": np.sqrt(np.mean((mw - fref) ** 2)) / Mr["zakres_Pa"]}
    for q in MET:
        dq = r["wynik"]["werdykt_T25_podobny"][q]
        assert wzgl(dq["e"], e[q]) <= 1e-9, q
        U95 = r["wynik"]["U95_por"][q]["U95"]
        ocz = "PASS" if e[q] + U95 <= LIMIT_NUM else ("FAIL" if e[q] - U95 > LIMIT_NUM else "BLOCKED")
        assert dq["werdykt_zapis"] == ocz and dq["etykieta"] == "kalibracja, nie walidacja"


# ======================= K13 T09 okna P7 =======================
def test_K13_T09_okno_P7(R):
    out, r = R
    T = T1()
    j = ids68().index("S5")
    v = {}
    for b in BIEGI:
        t, P, p0 = sondy(zrodlo(f"{K068}/cfd/{b}/case/0/p").parent.parent)
        w = (t > 0) & (t <= T + 1e-9)
        y = P[w, j] - p0
        v[b] = {"pik_Pa": y.max(), "impuls_Pa_s": imp0(t[w], y)}
    T09 = json.loads((out / "etap0.json").read_text(encoding="utf-8"))["T09"]
    for os_, lst in (("h", ("B", "h2", "h3")), ("dt", ("B", "dt2", "dt3"))):
        for q in ("pik_Pa", "impuls_Pa_s"):
            for x, b in zip(T09[os_]["wartosci"][q], lst):
                assert wzgl(x, v[b][q]) <= 1e-9, (os_, q, b)
    from arcflash import zbieznosc
    for os_, lst in (("h", ("B", "h2", "h3")), ("dt", ("B", "dt2", "dt3"))):
        for q, k in (("pik_Pa", "pik"), ("impuls_Pa_s", "impuls")):
            upo = uporzadkowana([v[b][q] for b in lst], zbieznosc.SZUM)
            assert T09[os_][k]["uporzadkowana"] == upo, (os_, q)
            if not upo:
                assert T09[os_][k]["werdykt"] == "BLOCKED"
    assert not uporzadkowana([v[b]["pik_Pa"] for b in ("B", "dt2", "dt3")], zbieznosc.SZUM)     # spec. §2, §6
    assert T09["dt"]["pik"]["werdykt"] == "BLOCKED" and T09["zapis"]["przyczyna"] and T09["zapis"]["warunek_odblokowania"]
    assert r["kontrole"]["K13"]["status"] == "PASS"


# ======================= K14 higiena i obraz =======================
def test_K14_higiena(R):
    out, r = R
    a = r["audyt_otwarc"]
    assert not a["pod_tests"] and not a["oracle"] and not a["pliki_EXP"]
    assert not any(x in p for p in a["pliki"] for x in ("LI-E1-dp14_", "LI-E2-dp11a", "LI-E1-u_"))
    for k in ("python", "numpy", "scipy", "gmsh", "matplotlib"):
        assert r["env"].get(k)
    if r["tryb"] == "cfd":
        assert r["env"].get("openfoam") and r["stan_wsl"]["wpisy_arcflash_cfd"] == 0 and r["stan_wsl"]["procesy_rhoPimpleFoam"] == 0
    assert (out / "K07_2.png").is_file() and (out / "K07_2.png").stat().st_size > 10_000
    assert r["kontrole"]["K14"]["status"] == "PASS"


def test_odbior_wg_spec(R):
    out, r = R
    K = r["kontrole"]
    ok = lambda k: K[k]["status"] in ("PASS", "NIE_DOTYCZY")
    T49 = "PASS" if all(ok(k) for k in ("K1", "K2", "K4", "K5", "K7", "K10", "K11", "K14")) else "FAIL"
    if r["seria"]["wynik"]["optymalizator"].get("przerwane") == "E_BUDZET":
        T21 = "BLOCKED"
    else:
        T21 = "PASS" if T49 == "PASS" and all(ok(k) for k in ("K3", "K6", "K8", "K9", "K12", "K13")) else "FAIL"
    assert r["odbior"]["T49"] == T49 and r["odbior"]["T21"] == T21 and r["status"] == T21


# ======================= TECH warstwy definicji (spec. §12) =======================
def test_TA_J_i_kp_lin(tmp_path):
    from arcflash import kalibracja_cfd as KC
    Us = np.arange(1, 5) * D
    m = np.array([1.0, 2, 3, 4])
    p = tmp_path / "r.csv"
    p.write_text("t_s,cisnienie_Pa\n" + "".join(f"{float(t)!r},{float(v)!r}\n" for t, v in zip(Us, 1.1 * m)), encoding="utf-8", newline="\n")
    rej = tmp_path / "rej.json"
    rej.write_text(json.dumps({"wersja": 1, "rodziny": [{"family_id": "S", "rodzic": None, "publikacje": [], "eksperymenty": [
        {"exp_id": "A", "rola": "CAL", "typ": "NUM", "plik_A": "r.csv", "sha256_A": shaf(p), "plik_B": "r.csv", "sha256_B": shaf(p)}]}]}),
                   encoding="utf-8")
    pl = {k: tmp_path / f"{k}.txt" for k in ("karta_CFD", "warianty", "moc")}
    for q in pl.values():
        q.write_text("x", encoding="utf-8")
    pl["karta_0D"] = tmp_path / "k0.json"
    pl["karta_0D"].write_text(json.dumps({"source": {"kp": 0.5}}), encoding="utf-8")
    cal = KC.wczytaj_ref(rej, tmp_path, "A", "NUM", Us)
    mm = KC.MenedzerCFD(tmp_path / "M", "M", KC.protokol_P7(pl["karta_0D"], 20, {k: shaf(v) for k, v in pl.items()}), cal,
                        KC.ModelAtrapa(Us, m, pl))
    w = mm.kalibruj()
    assert abs(w["historia"][0]["J_Pa2"] - 0.075) <= 1e-12
    assert abs(w["wybrany"]["theta"]["kp"] - 0.55) <= 1e-3 and w["wybrany"]["J_Pa2"] <= 1e-5


def test_TC_TE_proxy_i_metryki():
    from arcflash import k07_2
    t = np.arange(1, 5) * D
    x = k07_2.proxy_xe(t, [1, 2, 3, 4], [2, 2, 3, 4])
    assert abs(x["s"] - 31 / 30) <= 1e-12 and abs(x["pik_Pa"] - 1 / 30) <= 1e-12
    assert abs(x["impuls_Pa_s"] - 0.0814814814814814) <= 1e-12 and abs(x["krzywa"] - 0.12289901003127188) <= 1e-12
    M = k07_2.metryki_modelu(np.arange(1, 4) * D, [1.0, 3.0, 2.0])
    assert M["pik_Pa"] == 3.0 and abs(M["impuls_Pa_s"] - 5e-5) <= 1e-18


def test_TF_MC():
    from arcflash import k06_8
    assert abs(k06_8.u95_mc([0.02], *MC_POR)["U95"] - 0.019) <= 1e-3 * 0.019
    assert abs(k06_8.u95_mc([0.01, 0.01], *MC_POR)["U95"] - 0.02 * (1 - np.sqrt(0.05))) <= 1e-3 * 0.0155279
