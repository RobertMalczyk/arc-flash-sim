"""K08.1 — zamrożony model (kₚ_CAL K07.2) wobec pomiaru Li przez M18: EXP E1 (seria S5 C005) i DEV E2 (bieg CFD B) (T22, T51).
Kryteria: raporty/K08_1_specyfikacja.md (K1–K13, X1–X12, TECH §12). Odczyt niezależny: test sam czyta CSV pomiaru i krzywej autorów,
serie modelu, plik sond biegu E2 i tabele mocy; sam liczy łamaną (konwencja E1, oś E2 od kółka), metryki referencji i modelu, e, NRMSE,
X_E (MNK) i regułę D02. Składniki U95 czyta z plików K07.2 (etap0) i K06.9 (results), łączy MC funkcją odebraną w K06.8 (u95_mc) tym
samym ziarnem; składnik położenia E2 liczy funkcjami odebranymi w K06.8. Stałe ze spec., nie z results. Brak źródła → pytest.fail."""
import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC_REL, REJ_REL = "raporty/K08_1_specyfikacja.md", "inputs/przypadki/LI-CAL-E1/rejestr_P7.json"
E2_0D, E2_CFD = "inputs/przypadki/LI-CYL-0D-E2/case.json", "inputs/przypadki/LI-CYL-CFD-E2/case.json"
K017, K018, K034 = "runs/K01.7-20261211T080952-2edb5ae8", "runs/K01.8-20261211T100406-61b5eb1b", "runs/K03.4-20261211T131144-877b81b9"
K069, K072 = "runs/K06.9-20261213T184835-f6904152", "runs/K07.2-20261213T211533-0b1d495d"
C005 = f"{K072}/cal/kandydaci/cal-C005-20261213T213004363493-470361fc-b6e0"
SHA = {   # spec. §3
    E2_0D: "b2d4d42dc7f6e78ca2a7698fa2a79aa44f57da6bc9b14aa193fea894617f304c",
    E2_CFD: "8a60fd8dcc6c16c26bd8ac1f12dd47cea6a0f13f6ff04716210320615003c243",
    "inputs/przypadki/LI-CYL-CFD-E1-U95/warianty.json": "33a80913400fd8f453e6a40ec4b5fb3ab1232c09f33796e992a5a0b2a547ea6c",
    f"{K034}/wejscie_P5/P_LI-E2.csv": "1877502a1ac3e64197bf4411bfc036133b435ac509edc947fef281197e76b58e",
    f"{K034}/wejscie_P5/P_LI-E2.json": "6fbccc562d686029cd7543c2c261ed9be286d0bce6dce47c960940df36cc64ca",
    f"{K034}/moc_LI-E2.csv": "b62c2ad2a89c8c6f5e534794bf31ef50e17bb198661a6b4f5d613ca029a79dc8",
    f"{K034}/moc_LI-E1.csv": "408a7284eec93d6290f7afdd9c3d1e8a61459c7006ce880adb5be4ddcf133d62",
    f"{K034}/results.json": "b62991ab27292b78ccfc2c9743a6569ad821e72d794bd6d273172839ab066628",
    f"{K072}/zamrozenie_P7.json": "f916c85556307ecef05f7047bdec25854e1ff7bcb0cc060fe0b2c691fc1c7fd1",
    f"{K072}/cal/freeze.json": "1a47ac7548bf8486ea42667b6505b9b8df4c7ee19079fb3e3ddfa00613302e7c",
    f"{K072}/etap0.json": "f8db1c4303793d125e19d8d1bf206d81e3c34726ca91de8a7d8ef4a3cbf0033b",
    f"{K072}/results.json": "876f5620e7990f25915bf36e08c06ee8912e9996ef00221f23478adeddda4171",
    f"{C005}/seria_S5.csv": "8e97b1936d12f3a452c30d4157534b66cb56c8cbdba4696a81e98994ed2ec895",
    f"{C005}/analiza.json": "fd06b418bd1fcda22d1c4a8e8978004f4f98f6e09c505f29c095f4a9fca800b5",
    f"{K069}/results.json": "b148d94adbf72f49bec0d3c0d42bf05e345932982bf0c7451420e60dac686f45",
    f"{K017}/kanaly/LI-E1-dp14_A.csv": "e6096d89750b0e214ed1828368559045dd17d4f8e3490b823033ca32494bc3c6",
    f"{K017}/kanaly/LI-E1-dp14_B.csv": "376d29fcac128497226a278252cdf98f147e62e13483fb736ada8f5b4455ef73",
    f"{K017}/kanaly/LI-E2-dp11a_A.csv": "829a48aeb9bc632695a9e7fa6c10af051f1bfe6f90686348dd65e1f5da990372",
    f"{K017}/kanaly/LI-E2-dp11a_B.csv": "de4813653dbe194449954f211e1e8089facc89a0dcc0f8abfb8c1e40d60b3e75",
    f"{K018}/kanaly/LI-E1-dp14-calc_A.csv": "5585950959aaf12119612148700358fc3d61e96ea9feeadef63d0d30cb18526a",
    REJ_REL: "1ff4c6e5d46a2c2bdca62b4e711621abcd2acde2c0684c284885b77e4279e49b",
}
MANIFEST_C005 = "8ae26bdfa076a6ab51ec9d87698752a46984c20567ccfaa650b7e213d4cd11c3"
ZAM_HASH = "a4a8b05de5c7e85b3e09a4a64a579aaf47685c18456780de2d1b3479c504feaa"
KP_CAL = 0.5329397750805427
T1, T2, ZERO_E2, T_PROSTOKAT = 0.059534706482714146, 0.05825, 0.10474445419626477, 0.10530244410901185
D, LIMIT_PP, E_PUB = 1e-5, 15.0, 27488.0
MC = (1_000_000, 20261215, 0.95)
SKALA_MIN = {"pik_dp": 1000.0, "impuls_dp": 10.0, "nrmse": 1000.0}
SKL_MOD, SKL_REF, MET = ("h", "dt", "polozenie", "strefa"), ("AB", "rozdzielczosc", "zegar", "rozbieznosc"), ("pik_Pa", "impuls_Pa_s", "krzywa")
KANAL = {"E1": f"{K017}/kanaly/LI-E1-dp14_A.csv", "E2": f"{K017}/kanaly/LI-E2-dp11a_A.csv"}
REF_ID = {"E1": "E1-EXP", "E2": "E2-EXP"}
TOL_T = {"E1": T1, "E2": T2}
OCZ_X = {"X1": "E_KP", "X2": "E_ZAMROZENIE", "X3": "E_ZEGAR", "X4": "E_DZIEDZINA", "X5": "E_POKRYCIE", "X6": "E_KARTA", "X7": "E_WEJSCIE",
         "X11": "E_ZAPIS", "X12": "E_DOSTEP_ROLA"}
DOZWOLONE = {"system/controlDict": r"^endTime\s", "constant/fvOptions": r"^\s*(duration|explicit\s+table)\s",
             "constant/thermophysicalProperties": r"^// z karty LI-CYL-CFD-E[12]:"}


# ======================= własne odczyty i definicje =======================
def shaf(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def zrodlo(rel):
    p = ROOT / rel
    if not p.is_file():
        pytest.fail(f"brak pliku źródłowego {rel}")
    return p


def js(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def jl(p):
    return [json.loads(ln) for ln in Path(p).read_text(encoding="utf-8").splitlines() if ln.strip()]


def csv2(p):
    d = np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2)
    return d[:, 0], d[:, 1]


def siatka(T):
    return np.arange(1, int(np.floor(T / D + 1e-9)) + 1) * D


def lamana(tv, yv, t, konw):
    """Własna łamana (K06.9 §4): średnia odcinków o rosnącym t pokrywających t; konwencja E1: 0 dla t ≤ 0, liniowo do 1. wierzchołka."""
    t = np.atleast_1d(np.asarray(t, float))
    s, n = np.zeros(t.size), np.zeros(t.size)
    for i in np.nonzero(np.diff(tv) > 0)[0]:
        a, b = tv[i], tv[i + 1]
        w = (t >= a) & (t <= b)
        s[w] += yv[i] + (yv[i + 1] - yv[i]) * (t[w] - a) / (b - a)
        n[w] += 1
    f = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    if konw:
        f[t <= 0] = 0.0
        lin = (t > 0) & (t < tv[0])
        f[lin] = yv[0] * t[lin] / tv[0]
    return f


def ref(s):
    tv, yv = csv2(zrodlo(KANAL[s]))
    return (tv, yv, True) if s == "E1" else (tv - ZERO_E2, yv, False)


def zbior_G(tv, T):
    return np.union1d(np.union1d(siatka(T), [T]), tv[(tv > 0) & (tv <= T)])


def metryki_ref(tv, yv, konw, T):
    G = zbior_G(tv, T)
    fG, f0 = lamana(tv, yv, G, konw), lamana(tv, yv, [0.0], konw)[0]
    assert np.all(np.isfinite(fG)) and np.isfinite(f0)
    yw = yv[(tv > 0) & (tv <= T)]
    pik = max(fG.max(), yw.max() if yw.size else -np.inf)
    mn = min(fG.min(), yw.min() if yw.size else np.inf)
    g = np.maximum(np.r_[f0, fG], 0.0)
    return {"pik_Pa": pik, "impuls_Pa_s": float(np.sum(0.5 * (g[1:] + g[:-1]) * np.diff(np.r_[0.0, G]))), "zakres_Pa": pik - mn, "min_Pa": mn}


def imp0(t, y):
    g = np.maximum(np.r_[0.0, y], 0.0)
    return float(np.sum(0.5 * (g[1:] + g[:-1]) * np.diff(np.r_[0.0, t])))


def metryki_mod(U, m):
    return {"pik_Pa": float(m.max()), "impuls_Pa_s": imp0(U, m), "zakres_Pa": float(m.max() - m.min())}


def bledy(U, m, s):
    tv, yv, k = ref(s)
    Mr, Mm = metryki_ref(tv, yv, k, TOL_T[s]), metryki_mod(U, m)
    f = lamana(tv, yv, U, k)
    return {"pik_Pa": abs(Mm["pik_Pa"] - Mr["pik_Pa"]) / Mr["pik_Pa"], "impuls_Pa_s": abs(Mm["impuls_Pa_s"] - Mr["impuls_Pa_s"]) / Mr["impuls_Pa_s"],
            "krzywa": float(np.sqrt(np.mean((m - f) ** 2)) / Mr["zakres_Pa"])}, Mm, Mr


def xe_wlasne(s, U):
    tp, P = csv2(zrodlo(f"{K034}/moc_LI-{s}.csv"))
    Ec = np.r_[0.0, np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(tp))]
    m = np.interp(U, tp, Ec)
    st = js(zrodlo(f"{K034}/results.json"))["strzaly"][s]
    prz = st["uciecie"]["przedzialy_A_w_oknie_s"]
    z0, z1 = min(p[0] for p in prz), max(p[1] for p in prz)
    g = np.clip((U - z0) / (z1 - z0), 0.0, 1.0)
    dE = (E_PUB if s == "E1" else float(st["E_gor_J"])) - Ec[-1]
    r = m + dE * g
    a = float(np.sum(m * r) / np.sum(m * m))
    return {"pik_Pa": abs(a * m.max() - r.max()) / r.max(), "impuls_Pa_s": abs(imp0(U, a * m) - imp0(U, r)) / imp0(U, r),
            "krzywa": float(np.sqrt(np.mean((a * m - r) ** 2)) / (r.max() - min(r.min(), 0.0)))}


def d02(e_pp, u_pp):
    if e_pp + u_pp <= LIMIT_PP:
        return "PASS"
    if e_pp - u_pp > LIMIT_PP:
        return "FAIL"
    return "BLOCKED"


def strzal(ws):
    return "FAIL" if "FAIL" in ws else ("PASS" if all(w == "PASS" for w in ws) else "BLOCKED")


def sondy(case):
    rows = [ln.split() for ln in (Path(case) / "postProcessing/sondy/0/p").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")]
    a = np.array([[float(x) for x in r] for r in rows])
    p0 = float(re.search(r"internalField\s+uniform\s+([0-9.eE+\-]+)", (Path(case) / "0/p").read_text(encoding="utf-8")).group(1))
    return a[:, 0], a[:, 1:], p0


def wzgl(a, b):
    return abs(a - b) / abs(b)


@pytest.fixture(scope="module")
def R(k081_run):
    out, r = k081_run
    if r.get("blad"):
        pytest.fail(f"przebieg z błędem: {r['blad']}")
    return out, r


@pytest.fixture(scope="module")
def M(R):
    """Serie modelu na U(W): E1 z pliku C005, E2 z pliku przebiegu."""
    out, _ = R
    o = {}
    for s, p in (("E1", zrodlo(f"{C005}/seria_S5.csv")), ("E2", out / "E2" / "seria_S5.csv")):
        U = siatka(TOL_T[s])
        t, m = csv2(p)
        w = (t > 0) & (t <= U[-1] + 1e-9)
        assert w.sum() == U.size and np.max(np.abs(t[w] - U)) <= 1e-9, s
        o[s] = (U, m[w])
    return o


def poz_E2_wlasne(out, r):
    """Składnik położenia z 35 punktów R biegu E2 funkcjami odebranymi w K06.8 (definicja K06.8, okno E2)."""
    from arcflash import k06_8
    an = js(out / "E2" / "analiza.json")
    case, ids = out / "E2" / "cfd" / "bieg" / "case", an["ids"]
    ms = k06_8.metryki_sond(case, ids, (0.0, T2))
    iR, jS = [i for i in ids if i.startswith("R")], ids.index("S5")
    o = {q: max(abs(ms["metryki"][p][q] - ms["metryki"]["S5"][q]) / ms["metryki"]["S5"][q] for p in iR) for q in ("pik_Pa", "impuls_Pa_s")}
    o["krzywa"] = max(k06_8.przesuniecie(ms["t"], ms["f"][:, ids.index(p)], ms["t"], ms["f"][:, jS], (0.0, T2)) for p in iR)
    return o


def sk_wlasne(out, r):
    e0 = js(zrodlo(f"{K072}/etap0.json"))
    skE1 = {q: {s: e0["skladniki_modelu"][q][s] for s in SKL_MOD} for q in MET}
    poz = poz_E2_wlasne(out, r) if r["tryb"] == "cfd" else None
    skE2 = {q: {**skE1[q], "polozenie": max(skE1[q]["polozenie"], poz[q]) if poz else skE1[q]["polozenie"]} for q in MET}
    return {"E1": skE1, "E2": skE2}, poz


# ======================= K1 wejścia i kolejność =======================
def test_K1_wejscia_i_spec_przed_E2(R):
    out, r = R
    for rel, s in SHA.items():
        assert shaf(zrodlo(rel)) == s, rel
        assert r["kontrole"]["K1"]["sha_przed"][rel] == s and r["kontrole"]["K1"]["sha_po"][rel] == s, rel
        assert shaf(out / "wejscia" / rel) == s, rel
    case = zrodlo(f"{C005}/cfd/bieg/case/system/controlDict").parent.parent
    lines = sorted(f"{p.relative_to(case).as_posix()} {shaf(p)}" for sub in ("system", "constant", "0") for p in (case / sub).rglob("*") if p.is_file())
    assert hashlib.sha256(("\n".join(lines) + "\n").encode("utf-8")).hexdigest() == MANIFEST_C005
    spec = shaf(zrodlo(SPEC_REL))
    assert r["spec"]["sha256"] == spec
    wp = [x for x in jl(ROOT / "rejestr/praca_ai.jsonl") if x.get("zadanie") == "K08.1" and x.get("rodzaj") == "zamrozenie_przed_odczytem"
          and (x.get("sha256") or {}).get(SPEC_REL) == spec and x["sha256"].get(E2_0D) == SHA[E2_0D] and x["sha256"].get(E2_CFD) == SHA[E2_CFD]]
    assert wp
    t_rej, t_start = datetime.fromisoformat(wp[0]["czas"]), datetime.fromisoformat(r["E2"]["start"])
    assert t_rej < t_start
    assert datetime.fromisoformat(js(out / "etap0.json")["zapisano"]) < t_start
    if r["tryb"] == "cfd":
        lg = out / "E2" / "cfd" / "bieg" / "case" / "log.rhoPimpleFoam"
        assert lg.is_file() and datetime.fromtimestamp(os.path.getmtime(lg)).astimezone() > t_rej
    assert r["kontrole"]["K1"]["status"] == "PASS"


# ======================= K2 zamrożenie i kₚ =======================
def test_K2_zamrozenie_i_kp(R):
    out, r = R
    from arcflash import kalibracja as M16
    z = js(zrodlo(f"{K072}/zamrozenie_P7.json"))
    assert M16.sha256_obj({k: v for k, v in z.items() if k != "hash"}) == z["hash"] == ZAM_HASH
    assert z["kp_CAL"] == KP_CAL
    a5 = js(zrodlo(f"{C005}/analiza.json"))
    assert a5["kp"] == KP_CAL and a5["atrapa"] is False and a5["K4"]["status"] == "PASS" and a5["K5"]["status"] == "PASS"
    k0 = js(out / "wejscia" / E2_0D)
    assert k0["source"]["kp"] == KP_CAL and k0["source"]["zamrozenie_P7"]["hash"] == ZAM_HASH
    aE2 = js(out / "E2" / "analiza.json")
    assert aE2["kp"] == KP_CAL and aE2["atrapa"] is (r["tryb"] != "cfd")
    assert M16.sprawdz_freeze(zrodlo(f"{K072}/cal/freeze.json"))["ok"]
    assert r["kontrole"]["K2"]["status"] == "PASS"


# ======================= K3 model E2 =======================
def test_K3_model_E2(R, M):
    out, r = R
    U, m = M["E2"]
    k0 = js(out / "wejscia" / E2_0D)
    if r["tryb"] != "cfd":                       # atrapa (spec. §9): Δp 0D = (γ − 1)·kₚ·E(t)/V
        tp, P = csv2(zrodlo(f"{K034}/moc_LI-E2.csv"))
        E = np.r_[0.0, np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(tp))]
        oc = (k0["fluid"]["gamma"] - 1.0) * KP_CAL * np.interp(U, tp, E) / k0["objetosc"]["V_m3"]
        assert np.allclose(m, oc, rtol=1e-12, atol=0)
        assert r["kontrole"]["K3"]["status"] == "NIE_DOTYCZY"
        return
    ce, c5 = out / "E2" / "cfd" / "bieg" / "case", zrodlo(f"{C005}/cfd/bieg/case/system/controlDict").parent.parent
    pl = lambda c: {p.relative_to(c).as_posix() for sub in ("system", "constant", "0") for p in (c / sub).rglob("*") if p.is_file()}
    assert pl(ce) == pl(c5)
    rozne = []
    for rel in sorted(pl(c5)):
        a, b = (ce / rel).read_bytes(), (c5 / rel).read_bytes()
        if a == b:
            continue
        rozne.append(rel)
        la, lb = a.decode("utf-8").splitlines(), b.decode("utf-8").splitlines()
        assert len(la) == len(lb) and rel in DOZWOLONE, rel
        for x, y in zip(la, lb):
            if x != y:
                assert re.match(DOZWOLONE[rel], x) and re.match(DOZWOLONE[rel], y), (rel, x[:60])
    assert {"system/controlDict", "constant/fvOptions"} <= set(rozne)
    an = js(out / "E2" / "analiza.json")
    assert an["K4"]["status"] == "PASS" and an["K5"]["status"] == "PASS" and an["K4"]["n_krokow"] == 5825
    ts, P, p0 = sondy(ce)
    assert P.shape == (5825, 41)
    w = (ts > 0) & (ts <= U[-1] + 1e-9)
    assert np.array_equal(m, P[w, an["ids"].index("S5")] - p0)
    assert r["kontrole"]["K3"]["status"] == "PASS"


# ======================= K4 referencje i okna =======================
def test_K4_referencje_i_okna(R):
    out, r = R
    r69 = js(zrodlo(f"{K069}/results.json"))
    ok = r69["kontrole"]["K4"]["okna"]
    assert ok["E1"]["T_s"] == T1 and ok["E2"]["T_s"] == T2 and r69["kontrole"]["K3"]["zegar"]["E2-EXP"]["zero_s"] == ZERO_E2
    for s in ("E1", "E2"):
        tv, yv, k = ref(s)
        Mr = metryki_ref(tv, yv, k, TOL_T[s])
        nom = r69["referencje"][REF_ID[s]]["nominal"]
        for q in ("pik_Pa", "impuls_Pa_s", "zakres_Pa", "min_Pa"):
            assert wzgl(Mr[q], nom[q]) <= 1e-12, (s, q)
            assert wzgl(r["wynik"]["strzaly"][s]["metryki_referencji"][q], nom[q]) <= 1e-12, (s, q)
    assert r["kontrole"]["K4"]["status"] == "PASS"


# ======================= K5 metryki i e =======================
def test_K5_metryki_i_bledy(R, M):
    out, r = R
    for s in ("E1", "E2"):
        e, Mm, _ = bledy(*M[s], s)
        w = r["wynik"]["strzaly"][s]
        for q in MET:
            assert wzgl(w["e"][q], e[q]) <= 1e-9, (s, q)
        for q in ("pik_Pa", "impuls_Pa_s", "zakres_Pa"):
            assert wzgl(w["metryki_modelu"][q], Mm[q]) <= 1e-9, (s, q)
    assert r["kontrole"]["K5"]["status"] == "PASS"


# ======================= K6 X_E =======================
def test_K6_X_E(R, M):
    out, r = R
    o7 = js(zrodlo(f"{K072}/results.json"))["wynik"]["obserwacje"]["O7_X_E_EXP"]["E_pub"]
    e0 = js(out / "etap0.json")
    for s in ("E1", "E2"):
        x = xe_wlasne(s, M[s][0])
        for q in MET:
            assert wzgl(e0["X_E"][s]["X_E"][q], x[q]) <= 1e-9, (s, q)
            if s == "E1":
                assert wzgl(x[q], o7[q]) <= 1e-9 and wzgl(e0["X_E"]["E1"]["X_E"][q], o7[q]) <= 1e-12, q
    assert datetime.fromisoformat(e0["zapisano"]) < datetime.fromisoformat(r["E2"]["start"])
    assert r["kontrole"]["K6"]["status"] == "PASS"


# ======================= K7 U95 porównania =======================
def test_K7_U95(R, M):
    out, r = R
    from arcflash import k06_8
    r69 = js(zrodlo(f"{K069}/results.json"))
    sk, _ = sk_wlasne(out, r)
    for s in ("E1", "E2"):
        _, Mm, Mr = bledy(*M[s], s)
        x = xe_wlasne(s, M[s][0])
        for q in MET:
            sc = Mm["zakres_Pa"] / Mr["zakres_Pa"] if q == "krzywa" else Mm[q] / Mr[q]
            c = [sk[s][q][k] * sc for k in SKL_MOD] + [r69["referencje"][REF_ID[s]]["skladniki"][k][q] for k in SKL_REF] + [x[q]]
            u = k06_8.u95_mc(c, *MC)["U95"]
            w = r["wynik"]["strzaly"][s]["U95_por"][q]
            assert len(w["skladniki"]) == 9 and w["ziarno"] == MC[1] and w["n_probek"] == MC[0]
            assert np.allclose(w["skladniki"], c, rtol=1e-9, atol=0), (s, q)
            assert wzgl(w["U95"], u) <= 1e-9, (s, q)
    assert r["kontrole"]["K7"]["status"] == "PASS"


# ======================= K8 werdykty =======================
def test_K8_werdykty(R, M):
    out, r = R
    for s in ("E1", "E2"):
        e, _, _ = bledy(*M[s], s)
        w = r["wynik"]["strzaly"][s]
        ws = []
        for q in MET:
            v = d02(100 * e[q], 100 * w["U95_por"][q]["U95"])
            assert w["decyzje"][q]["werdykt"] == v, (s, q)
            ws.append(v)
        assert w["werdykt_strzalu"] == strzal(ws), s
    assert r["kontrole"]["K8"]["status"] == "PASS"


# ======================= K9 M18 =======================
def test_K9_M18(R, M):
    out, r = R
    from arcflash import ocena
    pd, mag = out / "m18" / "prognoza", out / "m18" / "magazyn"
    fr, prog = js(pd / "freeze.json"), js(pd / "prognoza.json")
    assert shaf(pd / "prognoza.json") == fr["sha256_prognozy"]
    assert ocena.sprawdz_prognoze(pd)["ok"]
    xyz = [0.4, -0.35, 0.0]
    obs = {o["obs_id"]: o for o in prog["obserwacje"]}
    assert set(obs) == {"E1", "E2"}
    for s, o in obs.items():
        U, m = M[s]
        assert shaf(pd / o["plik"]) == o["sha256"] == fr["pliki"][o["plik"]]
        L = (pd / o["plik"]).read_text(encoding="utf-8").splitlines()
        assert L[0] == "t_s,p_rel_Pa" and L[1] == "0.0,0.0"
        d = np.array([[float(v) for v in ln.split(",")] for ln in L[2:]])
        assert np.array_equal(d[:, 0], U) and np.array_equal(d[:, 1], m)
        k = o["klucz"]
        assert (k["rodzina"], k["przypadek"], k["sensor_id"], k["wielkosc"], k["typ_cisnienia"]) == ("Li2017", s, "dp", "p", "wzgledne_p_ref")
        assert k["xyz_rama_m"] == xyz and k["t_zaplonu_s"] == 0.0 and k["okno_s"] == [0.0, float(U[-1])]
        kr = js(mag / f"R_{s}_EXP.json")
        assert kr["klucz"] == k and kr["etykieta"] == "EXP" and shaf(mag / kr["plik"]) == kr["sha256"]
        for mt, q in (("pik_dp", "pik_Pa"), ("impuls_dp", "impuls_Pa_s"), ("nrmse", "krzywa")):
            assert kr["metryki"][mt]["skala_min"] == SKALA_MIN[mt]
            assert kr["metryki"][mt]["U95_pp"] == 100.0 * r["wynik"]["strzaly"][s]["U95_por"][q]["U95"]
        tv, yv, kw = ref(s)
        G = zbior_G(tv, TOL_T[s])
        t_r, v_r = csv2(mag / kr["plik"])
        assert np.array_equal(t_r, np.r_[0.0, G]) and np.allclose(v_r, lamana(tv, yv, np.r_[0.0, G], kw), rtol=1e-12, atol=1e-9)
    kn = js(mag / "R_E1_NUM.json")
    z = js(zrodlo(f"{K072}/zamrozenie_P7.json"))
    assert kn["klucz"] == obs["E1"]["klucz"] and kn["etykieta"] == "NUM" and set(kn["metryki"]) == {"pik_dp"}
    assert kn["metryki"]["pik_dp"]["U95_pp"] == 100.0 * z["U95_por"]["pik_Pa"]
    rp = jl(out / "m18" / "wynik" / "rejestr_porownan.jsonl")
    assert len(rp) == 8
    pol = sorted((x["obs_id"], x["etykieta"], x["metryka"]) for x in rp if x["polaczenie"])
    assert pol == sorted([("E1", "EXP", q) for q in ("pik_dp", "impuls_dp", "nrmse")] + [("E1", "NUM", "pik_dp")]
                         + [("E2", "EXP", q) for q in ("pik_dp", "impuls_dp", "nrmse")])
    assert [x["kod"] for x in rp if x["obs_id"] == "E2" and x["etykieta"] == "NUM"] == ["E_BRAK_REFERENCJI"]
    assert not any(x.get("kod") == "E_NIEZGODNA_OBSERWACJA" for x in rp)
    for x in rp:
        assert x["sha256_serii_prognozy"] == shaf(pd / x["plik_prognozy"]) and x["hash_freeze"] == fr["hash_freeze"]
        if x["polaczenie"]:
            assert x["sha256_serii_ref"] == shaf(mag / js(mag / x["karta_ref"])["plik"])
    for x in rp:                                  # werdykty M18 (obserwacja O1) własną regułą D02 i łączną
        if x["polaczenie"]:
            assert x["e_pp"] == pytest.approx(100 * abs(x["blad_bezwzgl"]) / x["mianownik"], rel=1e-12)
            assert x["werdykt"] == d02(x["e_pp"], x["U95_pp"]), (x["obs_id"], x["etykieta"], x["metryka"])
    tab = js(out / "m18" / "wynik" / "tabela.json")["tabela"]
    for o in ("E1", "E2"):
        for et in ("EXP", "NUM"):
            assert tab[o][et]["werdykt"] == strzal([x["werdykt"] for x in rp if x["obs_id"] == o and x["etykieta"] == et]), (o, et)
    m18 = r["wynik"]["M18"]
    assert m18["tabela"] == tab
    assert datetime.fromisoformat(m18["czas_zamrozenia"]) < datetime.fromisoformat(m18["magazyn_utworzony"])
    assert r["kontrole"]["K9"]["status"] == "PASS"


# ======================= K10 przypadki błędne =======================
def test_K10_przypadki_zapisane(R):
    out, r = R
    X = r["bledne"]["przypadki"]
    for k, kod in OCZ_X.items():
        assert X[k]["kod"] == kod and X[k]["status"] == "ODMOWA", k
    assert X["X1"]["starty_solvera"] == 0 and X["X7"]["starty_solvera"] == 0
    assert set(X["X8"]) == {"sensor_id", "typ_cisnienia", "rodzina", "t_zaplonu_s"}
    assert all(v == ["E_NIEZGODNA_OBSERWACJA"] for v in X["X8"].values())
    assert X["X9"] == ["E_ZAMIENNIK"] and X["X10"] == ["E_PROGNOZA"]
    assert X["X11"]["katalog_powstal"] is False and not (ROOT / "raporty" / "K08_1_X11_wynik").exists()
    assert not any(x.get("decyzja") == "ODCZYT" for x in (X["X12"].get("dziennik") or []))
    assert js(out / "bledne" / "X1_case_0D.json")["source"]["kp"] == 0.5
    assert "initial_p_abs_Pa" not in js(out / "bledne" / "X6_case_0D.json")["fluid"]["pochodzenie"]
    assert js(out / "bledne" / "X7_case_CFD.json")["karta_0D"]["sha256"] != SHA[E2_0D]
    assert X["X3"]["zero_s"] == T_PROSTOKAT
    assert r["kontrole"]["K10"]["status"] == "PASS"


def test_K10_przypadki_swieze(tmp_path):
    from arcflash import k06_9, k08_1
    z = k08_1.wczytaj_zamrozenie(zrodlo(f"{K072}/zamrozenie_P7.json"))
    c0, cc = zrodlo(E2_0D), zrodlo(E2_CFD)
    assert k08_1.bramka_E2(cc, c0, z)[1]["source"]["kp"] == KP_CAL

    def kod(fn):
        with pytest.raises((k08_1.K081Error, k06_9.K069Error)) as ei:
            fn()
        return ei.value.kod
    k = js(c0)
    k["source"]["kp"] = 0.5
    (tmp_path / "x1.json").write_text(json.dumps(k), encoding="utf-8")
    assert kod(lambda: k08_1.bramka_E2(cc, tmp_path / "x1.json", z)) == "E_KP"
    k = js(c0)
    del k["fluid"]["pochodzenie"]["initial_p_abs_Pa"]
    (tmp_path / "x6.json").write_text(json.dumps(k), encoding="utf-8")
    assert kod(lambda: k08_1.bramka_E2(cc, tmp_path / "x6.json", z)) == "E_KARTA"
    k = js(cc)
    k["karta_0D"]["sha256"] = "f" * 64
    (tmp_path / "x7.json").write_text(json.dumps(k), encoding="utf-8")
    assert kod(lambda: k08_1.bramka_E2(tmp_path / "x7.json", c0, z)) == "E_WEJSCIE"
    b = zrodlo(f"{K072}/zamrozenie_P7.json").read_text(encoding="utf-8").replace(ZAM_HASH, ZAM_HASH[:-1] + ("0" if ZAM_HASH[-1] != "0" else "1"))
    (tmp_path / "x2.json").write_text(b, encoding="utf-8")
    assert kod(lambda: k08_1.wczytaj_zamrozenie(tmp_path / "x2.json")) == "E_ZAMROZENIE"
    r69 = js(zrodlo(f"{K069}/results.json"))
    assert kod(lambda: k08_1.okno_strzalu(r69, "E2", T_PROSTOKAT)) == "E_ZEGAR"
    assert k08_1.okno_strzalu(r69, "E2", ZERO_E2)["zero_s"] == ZERO_E2
    U = siatka(T2)
    assert kod(lambda: k08_1.seria_na_U(U[:-10], np.ones(U.size - 10), U)) == "E_POKRYCIE"
    tv, yv = csv2(zrodlo(KANAL["E1"]))
    assert kod(lambda: k06_9.metryki(k06_9.Krzywa(tv, yv, konwencja=True), 0.0601, D)) == "E_DZIEDZINA"


# ======================= K11 składniki E2 i T09 =======================
def test_K11_skladniki_E2_i_T09(R):
    out, r = R
    sk, poz = sk_wlasne(out, r)
    for q in MET:
        for k in SKL_MOD:
            assert r["wynik"]["strzaly"]["E2"]["skladniki_modelu"][q][k] == pytest.approx(sk["E2"][q][k], rel=1e-12, abs=0), (q, k)
            assert r["wynik"]["strzaly"]["E1"]["skladniki_modelu"][q][k] == sk["E1"][q][k], (q, k)
    if poz:
        o7 = r["wynik"]["obserwacje"]["O7_polozenie_E2"]["bieg_E2"]
        assert all(wzgl(o7[q]["wartosc"], poz[q]) <= 1e-12 for q in MET)
    t09 = js(zrodlo(f"{K072}/etap0.json"))["T09"]
    e0 = js(out / "etap0.json")["T09"]
    for q in ("pik", "impuls"):
        assert e0["E1"][q] == {"h": t09["h"][q]["werdykt"], "dt": t09["dt"][q]["werdykt"]}
        assert e0["E2"][q] == "BLOCKED"
    assert e0["E1"]["pik"]["dt"] == "BLOCKED" and e0["E2"]["przyczyna"] and e0["E2"]["warunek_odblokowania"]
    assert r["kontrole"]["K11"]["status"] == "PASS"


# ======================= K12 higiena =======================
def test_K12_higiena(R):
    out, r = R
    a = r["audyt_otwarc"]
    assert not a["pod_tests"] and not a["oracle"]
    assert not any(p.startswith("tests/") or "technical-oracles" in p for p in a["pliki"])
    wer = ("python", "numpy", "scipy", "gmsh", "matplotlib") + (("openfoam",) if r["tryb"] == "cfd" else ())
    assert all(r["env"].get(k) for k in wer)
    png = out / "K08_1.png"
    assert png.is_file() and png.stat().st_size > 20_000
    if r["tryb"] == "cfd":
        sw = r["kontrole"]["K12"]["stan_wsl"]
        assert sw["wpisy_arcflash_cfd"] == 0 and sw["procesy_rhoPimpleFoam"] == 0
    assert r["kontrole"]["K12"]["status"] == "PASS"


# ======================= K13 bez strojenia =======================
def test_K13_bez_strojenia(R):
    out, r = R
    n = 0
    for d in sorted((ROOT / "runs").glob("K07.2-*")):
        p = d / "cal" / "protokol.json"
        if p.exists() and js(p).get("model") == "CFD" and (d / "cal" / "kandydaci" / "index.jsonl").exists():
            n += sum(x["status"] == "START" for x in jl(d / "cal" / "kandydaci" / "index.jsonl"))
    assert n == 8
    assert r["E2"]["wywolania_solvera"] == (1 if r["tryb"] == "cfd" else 0)
    assert js(out / "E2" / "analiza.json")["kp"] == KP_CAL and not (out / "cal").exists()
    assert r["kontrole"]["K13"]["status"] == "PASS"


# ======================= odbiór =======================
def test_odbior(R, M):
    out, r = R
    K = r["kontrole"]
    wsz = all(K[f"K{i}"]["status"] in ("PASS", "NIE_DOTYCZY") for i in range(1, 14))
    for s in ("E1", "E2"):
        e, _, _ = bledy(*M[s], s)
        v = strzal([d02(100 * e[q], 100 * r["wynik"]["strzaly"][s]["U95_por"][q]["U95"]) for q in MET])
        assert r["odbior"][f"T22_{s}"] == (v if wsz else "FAIL"), s
    assert r["odbior"]["T51"] == ("PASS" if all(K[k]["status"] == "PASS" for k in ("K1", "K9", "K10", "K12")) else "FAIL")
    assert r["odbior"]["warianty"] == {"E1": "Li E1 EXP (K08.1)", "E2": "Li E2 DEV (K08.1)", "T51": "Li E1/E2 M18 (K08.1)"}


# ======================= TECH (spec. §12) =======================
def test_TECH_A_nrmse():
    from arcflash import k06_9, k08_1
    m, f = np.array([1.0, 2, 3, 4]), np.array([1.0, 1, 3, 5])
    assert np.sqrt(np.mean((m - f) ** 2)) / 10.0 == pytest.approx(0.0707107, abs=5e-8)
    U = np.array([1.0, 2, 3, 4]) * 1e-5
    kr = k06_9.Krzywa(U, f, konwencja=True)                                        # f(0) = 0 (dziedzina K06.9)
    w = k08_1.metryki_strzalu(U, m, kr, 4e-5)
    assert w["e"]["krzywa"] == pytest.approx(np.sqrt(0.5) / 4.0, rel=1e-12)       # zakres_r = 5 − 1 (min na G i wierzchołkach)


def test_TECH_F_impuls_modelu_z_zerem():
    """Spec. §4: impuls modelu = trapezy max(m, 0) na {0} ∪ U(W) z m(0) = 0. Na danych Li m(10 µs) ≤ 0, więc pominięcie punktu (0; 0)
    jest tam niewidoczne (mutacja Z12 równoważna na danych) — sprawdzenie na danych syntetycznych."""
    from arcflash import k06_9, k08_1
    U, m = np.array([1.0, 2, 3, 4]) * 1e-5, np.array([1.0, 2, 3, 4])
    w = k08_1.metryki_strzalu(U, m, k06_9.Krzywa(U, np.array([1.0, 1, 3, 5]), konwencja=True), 4e-5)
    assert w["Mm"]["impuls_Pa_s"] == pytest.approx(1e-5 * (0.5 + 1.5 + 2.5 + 3.5), rel=1e-12)


def test_TECH_B_werdykt():
    from arcflash import ocena
    for (e, u), ocz in (((19.64, 10.26), "BLOCKED"), ((1.99, 3.44), "PASS"), ((30.0, 10.0), "FAIL"), ((15.0, 0.0), "PASS")):
        assert ocena.decyzja(*ocena.przedzial(e, u), 15.0)[0] == ocz == d02(e, u)


def test_TECH_C_werdykt_strzalu():
    from arcflash import k08_1
    assert k08_1.werdykt_strzalu(["PASS", "BLOCKED", "PASS"]) == "BLOCKED"
    assert k08_1.werdykt_strzalu(["PASS", "FAIL", "BLOCKED"]) == "FAIL"
    assert k08_1.werdykt_strzalu(["PASS", "PASS", "PASS"]) == "PASS"


def test_TECH_D_X_E_przedzial_poza_zerem():
    from arcflash import k07_2, k08_1
    t, m = np.array([1.0, 2, 3, 4]) * 1e-5, np.array([1.0, 2, 3, 4])
    g = k08_1.rampa(t, 1.5e-5, 2.5e-5)
    assert np.allclose(g, [0.0, 0.5, 1.0, 1.0], rtol=0, atol=1e-12)
    x = k07_2.proxy_xe(t, m, m + 1.0 * g)
    assert x["s"] == pytest.approx(38 / 30, rel=1e-12)
    assert x["pik_Pa"] == pytest.approx(0.0133333, abs=5e-8) and x["impuls_Pa_s"] == pytest.approx(0.0133333, abs=5e-8)
    assert x["krzywa"] == pytest.approx(0.0341565, abs=5e-8)


def test_TECH_E_regula_polozenia():
    from arcflash import k08_1
    assert k08_1.polozenie_regula(0.0012, 0.0020) == 0.0020
    assert k08_1.polozenie_regula(0.0012, None) == 0.0012
    assert k08_1.polozenie_regula(0.0020, 0.0012) == 0.0020
