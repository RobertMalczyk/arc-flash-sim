"""K06.9 — składniki U95 referencji ciśnienia Li (E1 NUM, E1 EXP, E2 EXP). Kryteria: raporty/K06_9_specyfikacja.md (K1–K10, X1–X6,
T1–T7). Odczyt niezależny: test sam czyta CSV kanałów z przebiegów K01.7/K01.8 (źródła, nie kopie), kalibracje z ich results.json,
bbox kółka z PDF, sam liczy funkcję łamanej (inny algorytm: rozgłaszanie po odcinkach), okna, metryki, wygładzenie (splot),
σ_n, ρ, półszerokości zegara, składniki i Monte Carlo (to samo ziarno). Stałe — ze spec. §3–§6, nie z results ani karty.
Brak źródła → pytest.fail. Tolerancje: ≤10⁻⁹ względnie (dla wartości ≈0 skala dolna 10⁻³, bo składniki są ułamkami)."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC_REL, CARD_REL = "raporty/K06_9_specyfikacja.md", "inputs/przypadki/LI-REF-U95/karta.json"
K017, K018 = "runs/K01.7-20261211T080952-2edb5ae8", "runs/K01.8-20261211T100406-61b5eb1b"
K034, K068 = "runs/K03.4-20261211T131144-877b81b9", "runs/K06.8-20261211T214052-a2bfb141"
PDF_REL = "inputs/energies-10-00294.pdf"
# spec. §3
SHA = {f"{K017}/results.json": "d359e207ba9ded5b2eb71d838d85a8aa14d47653e7c58e33bc3b8120a7e6b42c",
       f"{K017}/kanaly/LI-E1-dp14_A.csv": "e6096d89750b0e214ed1828368559045dd17d4f8e3490b823033ca32494bc3c6",
       f"{K017}/kanaly/LI-E1-dp14_B.csv": "376d29fcac128497226a278252cdf98f147e62e13483fb736ada8f5b4455ef73",
       f"{K017}/kanaly/LI-E1-dp11b_A.csv": "daded99f9d57a1bf666fdf569521c6100bf66a022ac9c749ac5ce540a27d2ac8",
       f"{K017}/kanaly/LI-E2-dp11a_A.csv": "829a48aeb9bc632695a9e7fa6c10af051f1bfe6f90686348dd65e1f5da990372",
       f"{K017}/kanaly/LI-E2-dp11a_B.csv": "de4813653dbe194449954f211e1e8089facc89a0dcc0f8abfb8c1e40d60b3e75",
       f"{K018}/results.json": "f168e755f1038d3046ca960dfaf813b63de280a458384cef6d148a166ab7e97d",
       f"{K018}/kanaly/LI-E1-dp14-calc_A.csv": "5585950959aaf12119612148700358fc3d61e96ea9feeadef63d0d30cb18526a",
       f"{K018}/kanaly/LI-E1-dp14-calc_B.csv": "f13a116060b74647a0c82ae7feed4235f7846c8c87ca3ad4f2542aa27d282695",
       f"{K034}/moc_LI-E1.json": "682aa1400deafa8c70a66585f16594af3ed19487f8de992449833b710c9c6358",
       f"{K034}/moc_LI-E2.json": "40f708408baef293f6c3e2b766f289e84b10622e6163188ef7477de8c11ef613",
       f"{K068}/results.json": "449b9c9aa9b9a3cadd9cdf1a4fc560f177220065332259b8b40a77cc8926a361",
       PDF_REL: "449d7ae126071b2b308be1c6c9c0600018668b71bd3bf1d1dddd58de064460a1"}
INDEX_OCZ = {K017[5:]: "ODEBRANY_WYNIK_FAIL", K018[5:]: "ODEBRANY", K034[5:]: "ODEBRANY", K068[5:]: "ODEBRANY"}
D, W_S, F_S = 1e-5, 2e-3, 5000.0                           # spec. §5, §6
M = int(round(W_S / (2 * D)))
MC_N, MC_SEED, MC_Q = 1_000_000, 20261213, 0.95
SKL = ("AB", "rozdzielczosc", "zegar", "rozbieznosc")
MET = ("pik_Pa", "impuls_Pa_s", "krzywa")
ZAPAD_E1 = (0.0, 0.002)
POLOKNO_E2, PROG_SIG = 0.005, 4.0
FIOLET = (0.749, 0.0, 0.749)
BLEDNE = {"X1": "E_DZIEDZINA", "X2": "E_ZNACZNIK", "X3": "E_WEJSCIE", "X5": "E_ZEGAR", "X6": "E_MODEL"}


# ======================= własne odczyty i definicje =======================
def shaf(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def zrodlo(rel):
    p = ROOT / rel
    if not p.is_file():
        pytest.fail(f"brak pliku źródłowego {rel}")
    return p


def csv2(rel):
    d = np.loadtxt(zrodlo(rel), delimiter=",", skiprows=1, ndmin=2)
    return d[:, 0], d[:, 1]


def zamrozone():
    sha = {}
    for ln in (ROOT / "rejestr/praca_ai.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            e = json.loads(ln)
            if e.get("zadanie") == "K06.9" and "sha256" in e:
                sha.update(e["sha256"])
    return sha


def index_status(run_id):
    st = None
    for ln in (ROOT / "runs/INDEX.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            d = json.loads(ln)
            if d["run_id"] == run_id:
                st = d["status"]
    return st


def fval(tv, yv, t, zero=None):
    """Średnia odcinków o rosnącym t pokrywających t (rozgłaszanie bloków); konwencja E1 (zero)."""
    tv, yv, t = np.asarray(tv, float), np.asarray(yv, float), np.asarray(t, float)
    k = tv[1:] > tv[:-1]
    t0, t1, y0, y1 = tv[:-1][k], tv[1:][k], yv[:-1][k], yv[1:][k]
    out = np.full(t.size, np.nan)
    for s in range(0, t.size, 300):
        tt = t[s:s + 300, None]
        Mk = (tt >= t0) & (tt <= t1)
        V = np.where(Mk, y0 + (y1 - y0) * (tt - t0) / (t1 - t0), 0.0)
        n = Mk.sum(axis=1)
        out[s:s + 300] = np.where(n > 0, V.sum(axis=1) / np.maximum(n, 1), np.nan)
    if zero is not None:
        out[t <= zero] = 0.0
        L = (t > zero) & (t < tv[0])
        out[L] = yv[0] * (t[L] - zero) / (tv[0] - zero)
    return out


class Kr:
    def __init__(self, tv, yv, przes=0.0, konw=False):
        self.tv, self.yv = np.asarray(tv, float) + przes, np.asarray(yv, float)
        self.zero = przes if konw else None

    def sh(self, tau):
        k = Kr(self.tv + tau, self.yv)
        k.zero = None if self.zero is None else self.zero + tau
        return k

    def f(self, t):
        return fval(self.tv, self.yv, t, self.zero)


def siatka(T):
    return np.arange(1, int(np.floor(T / D + 1e-9)) + 1) * D


def met(k, T):
    G = np.union1d(np.union1d(siatka(T), [T]), k.tv[(k.tv > 0) & (k.tv <= T)])
    fG = k.f(G)
    f0 = k.f(np.array([0.0]))[0]
    assert np.all(np.isfinite(fG)) and np.isfinite(f0), "krzywa poza dziedziną w oknie"
    yw = k.yv[(k.tv > 0) & (k.tv <= T)]
    pik = max(float(fG.max()), float(yw.max()) if yw.size else -math.inf)
    mn = min(float(fG.min()), float(yw.min()) if yw.size else math.inf)
    tc = np.concatenate([[0.0], G])
    fc = np.maximum(np.concatenate([[f0], fG]), 0.0)
    imp = math.fsum(0.5 * (fc[i] + fc[i + 1]) * (tc[i + 1] - tc[i]) for i in range(tc.size - 1))
    return {"pik_Pa": pik, "impuls_Pa_s": imp, "zakres_Pa": pik - mn, "G": G, "fG": fG}


def wyg(k, T):
    K = int(np.floor(T / D + 1e-9))
    f = k.f(np.arange(1 - M, K + M + 1) * D)
    ok = np.isfinite(f)
    w = np.ones(2 * M + 1)
    return np.convolve(np.where(ok, f, 0.0), w, "valid") / np.convolve(ok.astype(float), w, "valid")


def sig(k, T):
    return float(np.sqrt(np.mean((k.f(siatka(T)) - wyg(k, T)) ** 2)))


def skl(k1, k0, m0, T):
    m1 = met(k1, T)
    dS = wyg(k1, T) - wyg(k0, T)
    U = siatka(T)
    r = k1.f(U) - k0.f(U)
    return {"pik_Pa": abs(m1["pik_Pa"] - m0["pik_Pa"]) / m0["pik_Pa"], "impuls_Pa_s": abs(m1["impuls_Pa_s"] - m0["impuls_Pa_s"]) / m0["impuls_Pa_s"],
            "krzywa": (math.sqrt(np.mean(dS * dS)) + abs(sig(k1, T) - sig(k0, T))) / m0["zakres_Pa"],
            "krzywa_surowa": math.sqrt(np.mean(r * r)) / m0["zakres_Pa"], "m": m1}


def blisko(a, b, rel=1e-9, skala=1e-3):
    return abs(a - b) <= rel * max(abs(b), skala)


def u95(c):
    rng = np.random.default_rng(MC_SEED)
    X = rng.uniform(-1.0, 1.0, size=(MC_N, len(c))) * np.asarray(c, float)
    return float(np.quantile(np.abs(X.sum(axis=1)), MC_Q))


def dx(kal):
    return max(kal["kalibracja"]["A"]["x"]["reszta_max_pp"], kal["kalibracja"]["B"]["x"]["reszta_max_pp"]) / 100 * kal["rozpietosc_SI"]["x"]


def mediana_odst(tv, lo, hi):
    u = np.unique(tv[(tv >= lo) & (tv <= hi)])
    return float(np.median(np.diff(u)))


def dy(kal):
    o = kal["os"]
    r = max(kal["kalibracja"]["A"][o]["reszta_max_pp"], kal["kalibracja"]["B"][o]["reszta_max_pp"])
    q = kal["kwant"]["y"]["q_SI"]
    return r / 100 * kal["rozpietosc_SI"]["y"] + 0.5 * kal["szerokosc_pt"] * abs(kal["kalibracja"]["A"][o]["b"]) * kal["jednostki_SI"]["mnoznik_y"] \
        + (0.5 * q if q is not None else 0.0)


def kolka_pdf():
    import fitz
    with fitz.open(zrodlo(PDF_REL)) as doc:
        out = []
        for dr in doc[10].get_drawings():
            c = dr.get("color")
            if c and max(abs(a - b) for a, b in zip(c, FIOLET)) < 2e-3 and [it[0] for it in dr["items"]] == ["c"] * 4:
                out.append([dr["rect"].x0, dr["rect"].y0, dr["rect"].x1, dr["rect"].y1])
    return out


# ======================= fixtures =======================
@pytest.fixture(scope="module")
def run(k069_run):
    out, r = k069_run
    assert r.get("blad") is None, r.get("blad")
    return out, r


@pytest.fixture(scope="module")
def wl():
    """Wszystko policzone przez test ze źródeł."""
    r17 = json.loads(zrodlo(f"{K017}/results.json").read_text(encoding="utf-8"))
    r18 = json.loads(zrodlo(f"{K018}/results.json").read_text(encoding="utf-8"))
    k17, k18 = r17["kanaly"], r18["kanaly"]
    karta = json.loads(zrodlo(CARD_REL).read_text(encoding="utf-8"))
    c = {"calc_A": csv2(f"{K018}/kanaly/LI-E1-dp14-calc_A.csv"), "calc_B": csv2(f"{K018}/kanaly/LI-E1-dp14-calc_B.csv"),
         "m14_A": csv2(f"{K017}/kanaly/LI-E1-dp14_A.csv"), "m14_B": csv2(f"{K017}/kanaly/LI-E1-dp14_B.csv"),
         "d11b_A": csv2(f"{K017}/kanaly/LI-E1-dp11b_A.csv"), "d11a_A": csv2(f"{K017}/kanaly/LI-E2-dp11a_A.csv"),
         "d11a_B": csv2(f"{K017}/kanaly/LI-E2-dp11a_B.csv")}
    tk = {e: json.loads(zrodlo(f"{K034}/moc_LI-{e}.json").read_text(encoding="utf-8"))["okno_s"][1] for e in ("E1", "E2")}
    # zegar
    z = {}
    for ref, kal, tA in (("E1-NUM", k18["LI-E1-dp14-calc"], c["calc_A"][0]), ("E1-EXP", k17["LI-E1-dp14"], c["m14_A"][0])):
        z[ref] = dx(kal) + dx(k17["LI-E1-u"]) + max(1 / F_S, mediana_odst(tA, 1e-12, ZAPAD_E1[1]))
    tA, yA = c["m14_A"]
    w = (tA > ZAPAD_E1[0]) & (tA <= ZAPAD_E1[1])
    t_zap14 = float(tA[w][np.argmin(yA[w])])
    przedz = k17["LI-E1-u"]["przedzialy_uciete"]["A"]
    zap = (min(p[0] for p in przedz), max(p[1] for p in przedz))
    bb = karta["referencje"]["E2-EXP"]["zero"]["kolko"]["bbox_pt"]
    kx = k17["LI-E2-p11a"]["kalibracja"]["A"]["x"]
    t_k = (kx["a"] + kx["b"] * 0.5 * (bb[0] + bb[2])) * 1e-3
    t_pr = k17["LI-E2-dp11a"]["t_s_s"]
    tA, yA = c["d11a_A"]
    w = (tA >= t_k - POLOKNO_E2) & (tA <= t_k + POLOKNO_E2)
    t_zap2, y_zap2 = float(tA[w][np.argmin(yA[w])]), float(yA[w].min())
    ob = k17["LI-E2-dp11a"]["okno_bazy_s"]
    s_tlo = float(np.std(yA[(tA >= ob[0]) & (tA <= ob[1])]))
    wazny = y_zap2 < -PROG_SIG * s_tlo
    m_zn = max(abs(t_pr - t_k), abs(t_zap2 - t_k) if wazny else 0.0)
    z["E2-EXP"] = dx(k17["LI-E2-p11a"]) + dx(k17["LI-E2-u"]) + max(1 / F_S, mediana_odst(tA, t_k - POLOKNO_E2, t_k + POLOKNO_E2)) + m_zn
    t0 = r17["kontrole"]["C3"]["t0_s"]
    kr = {"E1-NUM": {"A": Kr(*c["calc_A"], konw=True), "B": Kr(*c["calc_B"], konw=True)},
          "E1-EXP": {"A": Kr(*c["m14_A"], konw=True), "B": Kr(*c["m14_B"], konw=True), "r11": Kr(*c["d11b_A"], przes=-t0)},
          "E2-EXP": {"A": Kr(*c["d11a_A"], przes=-t_k), "B": Kr(*c["d11a_B"], przes=-t_k)}}
    tkon1 = min(float(kr[r][m].tv.max()) for r in ("E1-NUM", "E1-EXP") for m in ("A", "B"))
    T1 = min(tk["E1"], tkon1 - max(z["E1-NUM"], z["E1-EXP"]))
    tkon2 = min(float(kr["E2-EXP"][m].tv.max()) for m in ("A", "B"))
    T2 = min(tk["E2"], tkon2 - z["E2-EXP"])
    T = {"E1-NUM": T1, "E1-EXP": T1, "E2-EXP": T2}
    kal = {"E1-NUM": k18["LI-E1-dp14-calc"], "E1-EXP": k17["LI-E1-dp14"], "E2-EXP": k17["LI-E2-p11a"]}
    R = {}
    for ref in ("E1-NUM", "E1-EXP", "E2-EXP"):
        A, Tr = kr[ref]["A"], T[ref]
        m0 = met(A, Tr)
        s = {"AB": skl(kr[ref]["B"], A, m0, Tr)}
        d_ = dy(kal[ref])
        s["rozdzielczosc"] = {"pik_Pa": d_ / m0["pik_Pa"], "impuls_Pa_s": d_ * Tr / m0["impuls_Pa_s"], "krzywa": d_ / m0["zakres_Pa"],
                              "krzywa_surowa": d_ / m0["zakres_Pa"], "dy": d_}
        zm, zp = skl(A.sh(-z[ref]), A, m0, Tr), skl(A.sh(z[ref]), A, m0, Tr)
        s["zegar"] = {k: max(zm[k], zp[k]) for k in ("pik_Pa", "impuls_Pa_s", "krzywa", "krzywa_surowa")}
        s["zegar"]["mm"], s["zegar"]["mp"] = zm["m"], zp["m"]
        if ref == "E1-NUM":
            s["rozbieznosc"] = {k: 0.0 for k in ("pik_Pa", "impuls_Pa_s", "krzywa", "krzywa_surowa")}
        elif ref == "E1-EXP":
            s["rozbieznosc"] = skl(kr[ref]["r11"], A, m0, Tr)
        else:
            s["rozbieznosc"] = {k: R["E1-EXP"]["s"]["rozbieznosc"][k] for k in ("pik_Pa", "impuls_Pa_s", "krzywa", "krzywa_surowa")}
        R[ref] = {"m0": m0, "s": s, "sig": sig(A, Tr), "T": Tr, "a": z[ref]}
    return {"r17": r17, "karta": karta, "z": z, "T": T, "R": R, "kr": kr, "t_k": t_k, "t_pr": t_pr, "t_zap2": t_zap2, "wazny": wazny,
            "t_zap14": t_zap14, "zap": zap, "tkon1": tkon1, "bb": bb}


# ======================= K1–K10 =======================
def test_K1_wejscia(run):
    out, r = run
    for rel, s in SHA.items():
        assert shaf(zrodlo(rel)) == s, rel
        if not rel.endswith(".pdf"):
            assert shaf(out / "wejscia" / rel.replace("/", "__")) == s, f"kopia {rel}"
    assert r["wejscia_sha256"] == r["wejscia_sha256_po"] == SHA
    zam = zamrozone()
    assert r["spec"]["sha256"] == shaf(ROOT / SPEC_REL) == zam[SPEC_REL], "spec. inna niż zarejestrowana przed przebiegiem"
    assert r["karta_sha256"] == shaf(zrodlo(CARD_REL)) == zam[CARD_REL] == shaf(out / "wejscia" / "karta.json")
    for rid, st in INDEX_OCZ.items():
        assert index_status(rid) == st, rid
    assert r["kontrole"]["K1"]["status"] == "PASS"


def test_K2_karta(run, wl):
    out, r = run
    k = json.loads((out / "wejscia" / "karta.json").read_text(encoding="utf-8"))
    assert (k["siatka_s"], k["wygladzanie_s"], k["probkowanie_Hz"]) == (D, W_S, F_S)
    assert k["mc"] == {"N": MC_N, "ziarno": MC_SEED, "kwantyl": MC_Q}
    assert set(k["referencje"]) == {"E1-NUM", "E1-EXP", "E2-EXP"} and k["referencje"]["E1-NUM"]["rozbieznosc"] is None
    assert [k["referencje"][x]["kanal"] for x in ("E1-NUM", "E1-EXP", "E2-EXP")] == ["LI-E1-dp14-calc", "LI-E1-dp14", "LI-E2-dp11a"]
    bb = k["referencje"]["E2-EXP"]["zero"]["kolko"]["bbox_pt"]
    pdf = kolka_pdf()
    assert any(max(abs(p - q) for p, q in zip(bb, x)) <= 1e-3 for x in pdf), f"bbox {bb} poza kółkami PDF {pdf}"
    assert bb[1] > 520.0, "kółko początku łuku (dolne), nie końca"
    assert r["kontrole"]["K2"]["status"] == "PASS"


def test_K3_zegar(run, wl):
    out, r = run
    z = r["kontrole"]["K3"]["zegar"]
    for ref in ("E1-NUM", "E1-EXP", "E2-EXP"):
        assert abs(z[ref]["a_s"] - wl["z"][ref]) <= 1e-12, (ref, z[ref]["a_s"], wl["z"][ref])
        assert abs(r["referencje"][ref]["a_s"] - wl["z"][ref]) <= 1e-12
    zn = z["E2-EXP"]["znaczniki"]
    assert abs(zn["t_kolko_s"] - wl["t_k"]) <= 1e-12 and abs(z["E2-EXP"]["zero_s"] - wl["t_k"]) <= 1e-12
    assert abs(zn["t_prostokat_s"] - wl["t_pr"]) <= 1e-12 and abs(zn["t_zapad_s"] - wl["t_zap2"]) <= 1e-12 and zn["zapad_wazny"] == wl["wazny"]
    kz = z["E1-EXP"]["kontrola_zapadu"]
    assert abs(kz["t_zapad_s"] - wl["t_zap14"]) <= 1e-15
    ok = wl["zap"][0] - wl["z"]["E1-EXP"] <= wl["t_zap14"] <= wl["zap"][1] + wl["z"]["E1-EXP"]
    assert kz["status"] == ("PASS" if ok else "BLOCKED") and r["referencje"]["E1-EXP"]["status"] == kz["status"]
    assert r["kontrole"]["K3"]["status"] == "PASS"


def test_K4_okna(run, wl):
    out, r = run
    o = r["kontrole"]["K4"]["okna"]
    assert abs(o["E1"]["T_s"] - wl["T"]["E1-NUM"]) <= 1e-15 and abs(o["E2"]["T_s"] - wl["T"]["E2-EXP"]) <= 1e-15
    assert abs(o["E1"]["t_kon_ref_s"] - wl["tkon1"]) <= 1e-15
    assert wl["T"]["E1-NUM"] < 0.0601 and wl["T"]["E2-EXP"] <= 0.05825 + 1e-15
    for ref in ("E1-NUM", "E1-EXP", "E2-EXP"):
        assert r["referencje"][ref]["okno_s"] == [0.0, wl["T"][ref]]
        a, T = wl["z"][ref], wl["T"][ref]
        for k in [wl["kr"][ref][m] for m in wl["kr"][ref]] + [wl["kr"][ref]["A"].sh(-a), wl["kr"][ref]["A"].sh(a)]:
            assert np.all(np.isfinite(k.f(siatka(T)))), ref
    assert r["kontrole"]["K4"]["status"] == "PASS"


def test_K5_metryki(run, wl):
    out, r = run
    for ref, v in wl["R"].items():
        n = r["referencje"][ref]["nominal"]
        for k in ("pik_Pa", "impuls_Pa_s", "zakres_Pa"):
            assert blisko(n[k], v["m0"][k]), (ref, k, n[k], v["m0"][k])
        assert blisko(n["sigma_n_Pa"], v["sig"]), (ref, n["sigma_n_Pa"], v["sig"])
        m0 = v["m0"]
        assert any(abs(t - n["t_piku_s"]) <= 1e-15 and abs(f - n["pik_Pa"]) <= 1e-9 * n["pik_Pa"] for t, f in zip(m0["G"], m0["fG"])) or \
            any(abs(t - n["t_piku_s"]) <= 1e-15 and y == n["pik_Pa"] for t, y in zip(wl["kr"][ref]["A"].tv, wl["kr"][ref]["A"].yv)), ref
        zg = r["referencje"][ref]["skladniki"]["zegar"]
        for strona, mm in (("metryki_minus", "mm"), ("metryki_plus", "mp")):
            for k in ("pik_Pa", "impuls_Pa_s", "zakres_Pa"):
                assert blisko(zg[strona][k], v["s"]["zegar"][mm][k]), (ref, strona, k)
    assert r["kontrole"]["K5"]["status"] == "PASS"


def test_K6_skladniki(run, wl):
    out, r = run
    for ref, v in wl["R"].items():
        for s in SKL:
            for k in MET + ("krzywa_surowa",):
                got, ocz = r["referencje"][ref]["skladniki"][s][k], v["s"][s][k]
                assert np.isfinite(got) and got >= 0 and blisko(got, ocz), (ref, s, k, got, ocz)
    assert all(r["referencje"]["E1-NUM"]["skladniki"]["rozbieznosc"][k] == 0.0 for k in MET)
    assert blisko(r["referencje"]["E1-EXP"]["skladniki"]["rozdzielczosc"]["dy_Pa"], wl["R"]["E1-EXP"]["s"]["rozdzielczosc"]["dy"])
    assert r["kontrole"]["K6"]["status"] == "PASS"


def test_K7_U95(run, wl):
    out, r = run
    for ref, v in wl["R"].items():
        for k in MET:
            c = [v["s"][s][k] for s in SKL]
            u = r["referencje"][ref]["U95"][k]
            assert abs(u["U95"] - u95(c)) <= 1e-12, (ref, k)
            assert all(blisko(a, b) for a, b in zip(u["skladniki"], c)) and (u["n_probek"], u["ziarno"], u["kwantyl"]) == (MC_N, MC_SEED, MC_Q)
        cg = [v["s"][s]["krzywa_surowa"] for s in SKL]
        assert abs(r["referencje"][ref]["U95"]["krzywa_gorna"]["U95"] - u95(cg)) <= 1e-12
    assert r["kontrole"]["K7"]["status"] == "PASS"


def test_K8_E2_z_E1(run):
    out, r = run
    e1, e2 = r["referencje"]["E1-EXP"]["skladniki"]["rozbieznosc"], r["referencje"]["E2-EXP"]["skladniki"]["rozbieznosc"]
    assert all(e2[k] == e1[k] for k in MET + ("krzywa_surowa",))
    assert e2["uwaga"] == "oszacowanie z E1 (D-DIGIT v2)" and e2["z_referencji"] == "E1-EXP"
    assert r["kontrole"]["K8"]["status"] == "PASS"


def test_K9_bledne(run):
    out, r = run
    X = r["bledne"]
    for k, kod in BLEDNE.items():
        assert X[k]["odmowa"] is True and X[k]["kod"] == kod == X[k]["oczekiwany"], (k, X[k])
    assert X["X5"]["status"] == "BLOCKED"
    for s in ("nan", "ujemny"):
        assert X["X4"][s]["odmowa"] is True and X["X4"][s]["kod"] == "E_SKLADNIK"
    a, b = (ROOT / f"{K017}/kanaly/LI-E1-dp14_A.csv").read_bytes(), (out / "bledne" / "X3_LI-E1-dp14_A.csv").read_bytes()
    assert len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1
    assert not any("postProcessing" in p for p in r["audyt_otwarc"]["pliki"]), "X6 otworzył plik modelu"
    assert r["kontrole"]["K9"]["status"] == "PASS"


def test_K10_higiena(run):
    out, r = run
    a = r["audyt_otwarc"]
    assert not a["pod_tests"] and not a["oracle"] and not a["model"]
    for p in a["pliki"]:
        q = p.replace("\\", "/")
        assert not q.startswith("tests/") and "technical-oracles" not in q
        assert not any(w in q.lower() for w in ("/cfd/", "postprocessing", "/0d/")), p
        assert not q.startswith(("runs/K04.4", "runs/K06.7")), p
        assert not q.startswith("runs/K06.8") or q.endswith("results.json"), p
    assert all(r["env"].get(k) for k in ("python", "numpy", "pymupdf", "matplotlib"))
    assert r["kontrole"]["K10"]["status"] == "PASS"


def test_status_i_wiersz(run):
    out, r = run
    K = r["kontrole"]
    tech = all(K[f"K{i}"]["status"] == "PASS" for i in range(1, 11))
    blok = any(v["status"] == "BLOCKED" for v in r["referencje"].values())
    assert r["status"] == ("FAIL" if not tech else "BLOCKED" if blok else "PASS")
    assert r["wiersz_macierzy"].startswith("K01/T35")


def test_csv_i_wykres(run):
    out, r = run
    L = (out / "skladniki_U95_ref.csv").read_text(encoding="utf-8").splitlines()
    assert L[0] == "referencja,typ,metryka," + ",".join(SKL) + ",U95,suma_liniowa,rss_2sigma" and len(L) == 10
    for ln in L[1:]:
        w = ln.split(",")
        v = r["referencje"][w[0]]
        assert [float(x) for x in w[3:7]] == [v["skladniki"][s][w[2]] for s in SKL] and float(w[7]) == v["U95"][w[2]]["U95"]
    p = out / "K06_9_referencje.png"
    assert p.is_file() and p.stat().st_size > 50_000 and not (out / "wykres_blad.txt").exists()


# ======================= TECH warstwy definicji (dane syntetyczne) =======================
def test_T1_wartosc():
    from arcflash import k06_9
    f = k06_9.wartosc([0, 1, 2, 1.5, 3], [0, 10, 20, 30, 30], [0.5, 1.75, 2.5])
    assert np.allclose(f, [5.0, 23.75, 30.0], rtol=0, atol=1e-12)


def test_T2_metryki():
    from arcflash import k06_9
    k = k06_9.Krzywa([0.0, 1e-3, 1e-3, 1e-3, 2e-3], [0.0, 10.0, 50.0, 10.0, 0.0])
    m = k06_9.metryki(k, 2e-3, D)
    assert m["pik_Pa"] == 50.0 and abs(m["t_piku_s"] - 1e-3) <= 1e-15 and abs(m["impuls_Pa_s"] - 0.01) <= 1e-12


def test_T3_wygladz_szum():
    from arcflash import k06_9
    kk = np.arange(-500, 1501)
    t = kk * D
    A, s = 1e5, 50.0
    k = k06_9.Krzywa(t, A * t + s * (-1.0) ** kk)
    assert abs(k06_9.szum(k, 0.01, D, M) / (s * 200 / 201) - 1) <= 1e-9


def test_T4_rho():
    from arcflash import k06_9
    tv = np.arange(-5, 21) * 1e-3
    A = 1e5
    k = k06_9.Krzywa(tv, A * tv)
    m0 = k06_9.metryki(k, 0.01, D)
    assert abs(m0["zakres_Pa"] - A * (0.01 - 1e-5)) <= 1e-6
    assert abs(k06_9.rho(k.przesun(3e-4), k, 0.01, D, M, m0["zakres_Pa"]) / (0.3 / 9.99) - 1) <= 1e-9


def test_T5_polszerokosc():
    from arcflash import k06_9
    a = k06_9.polszerokosc_zegara(0.002 * 60e-3, 0.0025 * 80e-3, 0.2e-3, 0.5e-3, max(abs(105.5e-3 - 105e-3), abs(106.2e-3 - 105e-3)))
    assert abs(a - 2.02e-3) <= 1e-15


def test_T6_konwencja_E1():
    from arcflash import k06_9
    k = k06_9.Krzywa([1e-4, 2e-4], [2000.0, 2000.0], konwencja=True)
    assert np.allclose(k.f([-1e-3, 0.0, 5e-5, 1.5e-4]), [0.0, 0.0, 1000.0, 2000.0], rtol=0, atol=1e-9)


def test_T7_rozdzielczosc():
    from arcflash import k06_9
    kal = {"os": "lewa", "kalibracja": {"A": {"lewa": {"reszta_max_pp": 0.2, "b": 0.25}}, "B": {"lewa": {"reszta_max_pp": 0.25, "b": 0.01}}},
           "rozpietosc_SI": {"y": 30000.0}, "szerokosc_pt": 1.0, "jednostki_SI": {"mnoznik_y": 1000.0}, "kwant": {"y": {"q_SI": None}}}
    w = k06_9.rozdzielczosc(kal, {"pik_Pa": 20000.0, "impuls_Pa_s": 600.0, "zakres_Pa": 20000.0}, 0.06)
    assert abs(w["dy_Pa"] - 200.0) <= 1e-9
    assert abs(w["pik_Pa"] - 0.01) <= 1e-12 and abs(w["impuls_Pa_s"] - 0.02) <= 1e-12 and abs(w["krzywa"] - 0.01) <= 1e-12
