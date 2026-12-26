"""K01.6 — T35 TECH: rozszerzenia narzędzia digitalizacji (R1–R9) dla struktury rysunków Li, sprawdzone na wzorcu syntetycznym L1/L2.
Kryteria: raporty/K01_6_specyfikacja.md (C1–C11). Wzorzec czytany wyłącznie tutaj: tests/fixtures/K01_6_wzorzec.json (tools/gen_K01_6.py,
bez importu arcflash). Odczyt niezależny: test czyta CSV kanałów, przelicza wzorzec do SI własnymi mnożnikami, liczy odległości, całki
w oknach i położenia w pt własnymi procedurami (NumPy). results.json służy do lokalizacji plików i opisu kart."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K01_6_wzorzec.json").read_text(encoding="utf-8"))
FIX = ROOT / "inputs/fixture_TECH/K01_6"
PDF_REL = "inputs/fixture_TECH/K01_6/K01_6_rysunki.pdf"
PDF = ROOT / PDF_REL
PRZYJETE = WZ["oczekiwane"]["przyjete"]
KWAR = WZ["oczekiwane"]["kwarantanna"]
PROG = WZ["progi_pp"]
MNOZNIK = {"ms": 1e-3, "kA": 1e3, "V": 1.0, "kPa": 1e3}                 # własne mnożniki testu
JEDN = {"L1": {"x": "ms", "lewa": "kA", "prawa": "V"}, "L2": {"x": "ms", "lewa": "kPa"}}
NAGLOWEK = {"i": "t_s,prad_A", "u": "t_s,napiecie_V", "p": "t_s,cisnienie_Pa"}
DPI = {"L1": 600, "L2": 1200}
N_ETYKIET_L1 = {"x": 7, "lewa": 7, "prawa": 9}     # podziałki generatora: 0..60 co 10 ms, −5..7 co 2 kA, −400..400 co 100 V
PDF_SHA = hashlib.sha256(PDF.read_bytes()).hexdigest()


def shaf(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def plik(out: Path, s: str) -> Path:
    return out / s[len("<przebieg>/"):] if s.startswith("<przebieg>/") else ROOT / s


def csv(p: Path):
    L = Path(p).read_text(encoding="utf-8").splitlines()
    a = np.array([[float(x) for x in ln.split(",")] for ln in L[1:] if ln.strip()])
    return L[0], a[:, 0], a[:, 1]


def odl(px, py, lx, ly, sx, sy):
    """Własna miara testu: odległość punktów od łamanej w osiach znormalizowanych rozpiętościami (wynik w ułamku)."""
    P = np.column_stack([np.asarray(px, float) / sx, np.asarray(py, float) / sy])
    L = np.column_stack([np.asarray(lx, float) / sx, np.asarray(ly, float) / sy])
    if len(L) == 1:
        return np.linalg.norm(P - L[0], axis=1)
    out = np.full(len(P), np.inf)
    for a, b in zip(L[:-1], L[1:]):
        d = b - a
        dd = float(d @ d)
        s = np.zeros(len(P)) if dd == 0 else np.clip(((P - a) @ d) / dd, 0.0, 1.0)
        out = np.minimum(out, np.linalg.norm(P - (a + s[:, None] * d), axis=1))
    return out


def odl_dzielona(px, py, lx, ly, ciecia, sx, sy):
    """Odległość od łamanej podzielonej w miejscach `ciecia` (indeksy początków części) — bez łączenia przez przerwę."""
    gr = [0] + sorted(ciecia) + [len(lx)]
    out = np.full(len(px), np.inf)
    for a, b in zip(gr[:-1], gr[1:]):
        if b > a:
            out = np.minimum(out, odl(px, py, lx[a:b], ly[a:b], sx, sy))
    return out


def wzorzec(kanal: str):
    """Krzywa wzorca kanału w SI: (rysunek, opis krzywej, t_SI, y_SI, Sx_SI, Sy_SI, ft, fy)."""
    rys, kid = WZ["kanaly"][kanal]
    d = WZ["rysunki"][rys]
    r = next(c for c in d["krzywe"] if c["id"] == kid)
    j = JEDN[rys]
    fx, fy = MNOZNIK[j["x"]], MNOZNIK[j[r["os"]]]
    sx = (d["osie"]["x"]["lim"][1] - d["osie"]["x"]["lim"][0]) * fx
    sy = (d["osie"][r["os"]]["lim"][1] - d["osie"][r["os"]]["lim"][0]) * fy
    return rys, r, np.array(r["t"]) * fx, np.array(r["y"]) * fy, sx, sy, fx, fy


def do_pt(rys: str, os_: str, t_si, y_si):
    """Własne przeliczenie SI → pt strony z ramy i granic osi wzorca (y w dół)."""
    d = WZ["rysunki"][rys]
    x0, y0, x1, y1 = d["rama_pt"]
    j = JEDN[rys]
    lx, ly = d["osie"]["x"]["lim"], d["osie"][os_]["lim"]
    t = np.asarray(t_si) / MNOZNIK[j["x"]]
    y = np.asarray(y_si) / MNOZNIK[j[os_]]
    return x0 + (t - lx[0]) / (lx[1] - lx[0]) * (x1 - x0), y1 - (y - ly[0]) / (ly[1] - ly[0]) * (y1 - y0)


def gestwo(t, y, pt, sx, sy, krok=0.0005):
    """Łamana wzorca zagęszczona co 0,05% rozpiętości (SI i pt strony)."""
    T, Y, P = [], [], []
    pt = np.asarray(pt)
    for i in range(len(t) - 1):
        n = max(1, int(np.ceil(np.hypot((t[i + 1] - t[i]) / sx, (y[i + 1] - y[i]) / sy) / krok)))
        s = np.arange(n) / n
        T.append(t[i] + s * (t[i + 1] - t[i]))
        Y.append(y[i] + s * (y[i + 1] - y[i]))
        P.append(pt[i] + s[:, None] * (pt[i + 1] - pt[i]))
    return np.concatenate(T + [[t[-1]]]), np.concatenate(Y + [[y[-1]]]), np.vstack(P + [pt[-1:]])


def strefa(rys: str, r: dict, P: np.ndarray) -> np.ndarray:
    """Punkty wzorca w strefie przesłonięcia (≤ 1,5 szerokości linii krzywej przesłaniającej od niej, rysowanej później) albo w prostokącie
    tekstu lub legendy."""
    d = WZ["rysunki"][rys]
    m = np.zeros(len(P), bool)
    for c in d["krzywe"]:
        if c["kolejnosc"] > r["kolejnosc"]:
            L = np.array(c["lamana_pt"])
            m |= odl(P[:, 0], P[:, 1], L[:, 0], L[:, 1], 1.0, 1.0) <= 1.5 * c["szerokosc_pt"]
    for q in d["teksty_pt"] + ([d["legenda_pt"]] if "legenda_pt" in d else []):
        m |= (P[:, 0] >= q[0]) & (P[:, 0] <= q[2]) & (P[:, 1] >= q[1]) & (P[:, 1] <= q[3])
    return m


def w_przedziale(t, przedzialy, tol=0.0, otwarty=False):
    t = np.asarray(t)
    m = np.zeros(len(t), bool)
    for a, b, *_ in przedzialy:
        m |= ((t > a + tol) & (t < b - tol)) if otwarty else ((t >= a - tol) & (t <= b + tol))
    return m


def calka(t, y, a, b):
    """Własna całka łamanej od a do b: suma trapezów części wspólnych odcinków o t[i] < t[i+1] (odcinki pionowe bez wagi)."""
    t0, t1, y0, y1 = t[:-1], t[1:], y[:-1], y[1:]
    m = t1 > t0
    t0, t1, y0, y1 = t0[m], t1[m], y0[m], y1[m]
    lo, hi = np.maximum(t0, a), np.minimum(t1, b)
    k = hi > lo
    t0, t1, y0, y1, lo, hi = t0[k], t1[k], y0[k], y1[k], lo[k], hi[k]
    ylo = y0 + (y1 - y0) * (lo - t0) / (t1 - t0)
    yhi = y0 + (y1 - y0) * (hi - t0) / (t1 - t0)
    return float(np.sum(0.5 * (ylo + yhi) * (hi - lo)))


@pytest.fixture(scope="module")
def run(k016_run):
    out, r = k016_run
    return out, r


def kp(run, kanal):
    out, r = run
    assert kanal in r["kanaly"], f"brak kanału {kanal} w wynikach"
    v = r["kanaly"][kanal]
    assert v["status"] == "przyjety", f"{kanal}: {v['status']} {v.get('kody')}"
    return v


# ---------- C11 (część): środowisko i higiena ----------
def test_W_srodowisko_i_higiena(run):
    out, r = run
    assert r["env"]["pymupdf"] == "1.27.2.3" and r["env"]["matplotlib"] == "3.10.8", r["env"]
    assert r["spec"]["file"] == "raporty/K01_6_specyfikacja.md"
    assert r["spec"]["sha256"] == shaf(ROOT / r["spec"]["file"]), "specyfikacja zmieniona po przebiegu"
    assert r["wejscia_sha256"] == r["wejscia_sha256_po"], "wejścia zmienione w trakcie przebiegu"
    assert r["wejscia_sha256"][PDF_REL] == WZ["pdf_sha256"] == PDF_SHA
    for k in ("L1", "L2"):
        rel = f"inputs/fixture_TECH/K01_6/karty/{k}.json"
        assert r["wejscia_sha256"][rel] == shaf(ROOT / rel), rel
    assert r["audyt_otwarc"]["pod_tests"] == [], r["audyt_otwarc"]["pod_tests"]
    assert PDF_REL in r["audyt_otwarc"]["pliki"]
    for k, v in r["rysunki"].items():
        assert "blad" not in v, (k, v.get("blad"))


# ---------- C1: ścieżka A ----------
@pytest.mark.parametrize("kanal", PRZYJETE)
def test_C1_A_wobec_wzorca(run, kanal):
    out, r = run
    v = kp(run, kanal)
    rys, ref, t, y, sx, sy, _, _ = wzorzec(kanal)
    nag, tA, yA = csv(plik(out, v["pliki"]["A"]["plik"]))
    assert nag == NAGLOWEK[ref["id"]], nag
    pA = v["przedzialy_uciete"]["A"]
    wew = w_przedziale(tA, pA, tol=1e-9 * sx, otwarty=True)
    assert not wew.any(), f"{kanal}: {int(wew.sum())} pkt A wewnątrz przedziału ucięcia A {pA}"
    for a, b, _ in pA:                                           # wierzchołki A po obu stronach przedziału (gdy przedział nie na brzegu)
        if a > tA.min() + 1e-9 * sx:
            assert np.any(np.abs(tA - a) <= 1e-9 * sx), (kanal, "brak wierzchołka A na początku przedziału", a)
        if b < tA.max() - 1e-9 * sx:
            assert np.any(np.abs(tA - b) <= 1e-9 * sx), (kanal, "brak wierzchołka A na końcu przedziału", b)
    ciecia = [i + 1 for i in range(len(tA) - 1) if any(abs(tA[i] - a) <= 1e-9 * sx and abs(tA[i + 1] - b) <= 1e-9 * sx for a, b, _ in pA)]
    T, Y, _ = gestwo(t, y, ref["lamana_pt"], sx, sy)
    poza = ~w_przedziale(T, pA, tol=PROG["A"] / 100 * sx)                  # granice przedziału z tolerancją progu A (spec. C4)
    d1 = odl(tA, yA, t, y, sx, sy).max() * 100
    d2 = odl_dzielona(T[poza], Y[poza], tA, yA, ciecia, sx, sy).max() * 100
    assert max(d1, d2) <= PROG["A"], f"{kanal}: Hausdorff A↔wzorzec poza przedziałami {d1:.4g}/{d2:.4g}% > {PROG['A']}%"


# ---------- C2: ścieżka B ----------
@pytest.mark.parametrize("kanal", PRZYJETE)
def test_C2_B_wobec_wzorca_i_luki(run, kanal):
    out, r = run
    v = kp(run, kanal)
    rys, ref, t, y, sx, sy, _, _ = wzorzec(kanal)
    nag, tB, yB = csv(plik(out, v["pliki"]["B"]["plik"]))
    assert nag == NAGLOWEK[ref["id"]], nag
    dB = odl(tB, yB, t, y, sx, sy) * 100
    assert dB.max() <= PROG["B"], f"{kanal}: max B→wzorzec {dB.max():.4g}% przy t = {tB[np.argmax(dB)]:.6g} s"
    T, Y, P = gestwo(t, y, ref["lamana_pt"], sx, sy)
    luki = v["luki_B_s"]
    pB = v["przedzialy_uciete"]["B"]
    d = WZ["rysunki"][rys]
    kol = sx * (72.0 / DPI[rys]) / (d["rama_pt"][2] - d["rama_pt"][0])          # szerokość kolumny rastra w s (z wzorca)
    for i in np.flatnonzero(np.diff(tB) > 4.5 * kol):
        assert any(abs(a - tB[i]) <= 1e-9 * sx and abs(b - tB[i + 1]) <= 1e-9 * sx for a, b in luki), (
            f"{kanal}: przerwa B {tB[i]:.6g}–{tB[i + 1]:.6g} s ({(tB[i + 1] - tB[i]) / kol:.1f} kolumn) bez wpisu luki")
    for a, b in luki:
        assert not np.any((tB > a + 1e-12) & (tB < b - 1e-12)), f"{kanal}: punkty B w luce {a}–{b}"
    if ref["id"] == "p":
        # zygzak: każda kolumna luki ma w odległości ≤ 1 kolumny punkt wzorca w strefie przesłonięcia, wykluczenia albo w przedziale B
        T, Y, P = gestwo(t, y, ref["lamana_pt"], sx, sy, krok=0.0001)
        Ts = T[strefa(rys, ref, P) | w_przedziale(T, pB, tol=1e-9 * sx)]
        for a, b in luki:
            kols = np.arange(a + kol, b - 0.5 * kol, kol)
            if len(kols) == 0:
                continue
            bez = [tc for tc in kols if not np.any(np.abs(Ts - tc) <= 1.0 * kol)]
            assert not bez, (f"{kanal}: luka B {a:.6g}–{b:.6g} s: {len(bez)} z {len(kols)} kolumn bez strefy, "
                             f"np. t = {bez[0]:.6g} s")
        return
    ciecia = [0] + [i + 1 for i in range(len(tB) - 1) if any(abs(a - tB[i]) <= 1e-9 * sx for a, _ in luki)] + [len(tB)]
    dr = np.full(len(T), np.inf)
    for a, b in zip(ciecia[:-1], ciecia[1:]):           # łamana B dzielona w lukach (bez łączenia przez lukę)
        dr = np.minimum(dr, odl(T, Y, tB[a:b], yB[a:b], sx, sy) * 100)
    zle = (dr > PROG["B"]) & ~strefa(rys, ref, P) & ~w_przedziale(T, pB, tol=1e-9 * sx)
    assert not zle.any(), (f"{kanal}: {int(zle.sum())} pkt wzorca bez pokrycia B poza strefami i przedziałami, max {dr[zle].max():.4g}% "
                           f"przy t = {T[zle][np.argmax(dr[zle])]:.6g} s")


# ---------- C3: rozrzut A–B i okienkowy ----------
@pytest.mark.parametrize("kanal", PRZYJETE)
def test_C3_rozrzut_AB_i_okna(run, kanal):
    out, r = run
    v = kp(run, kanal)
    rys, ref, t, y, sx, sy, _, _ = wzorzec(kanal)
    sx_k, sy_k = v["rozpietosc_SI"]["x"], v["rozpietosc_SI"]["y"]
    assert abs(sx_k - sx) <= 1e-6 * sx and abs(sy_k - sy) <= 1e-6 * sy, (sx_k, sx, sy_k, sy)
    _, tA, yA = csv(plik(out, v["pliki"]["A"]["plik"]))
    _, tB, yB = csv(plik(out, v["pliki"]["B"]["plik"]))
    d = odl(tB, yB, tA, yA, sx_k, sy_k) * 100
    rz = v["rozrzut_AB"]
    assert abs(rz["max_pp"] - d.max()) <= 1e-9 and abs(rz["p95_pp"] - np.percentile(d, 95)) <= 1e-9, (rz, d.max(), np.percentile(d, 95))
    assert rz["n_B"] == len(tB)
    assert d.max() <= PROG["AB"], f"{kanal}: rozrzut A–B {d.max():.4g}%"
    # R8: okna 1% rozpiętości x w części wspólnej; pomijane przy przecięciu przedziału ucięcia albo przerwie B > 4,5 kolumny
    d_ = WZ["rysunki"][rys]
    kol = sx * (72.0 / DPI[rys]) / (d_["rama_pt"][2] - d_["rama_pt"][0])
    kol_k = abs(v["kalibracja"]["B"]["x"]["b"]) * MNOZNIK["ms"]
    assert abs(kol_k - kol) <= 1e-3 * kol, (kol_k, kol)
    prz = [p[:2] for p in v["przedzialy_uciete"]["A"] + v["przedzialy_uciete"]["B"]]
    w = 0.01 * sx_k
    a0, a1 = max(tA[0], tB[0]), min(tA[-1], tB[-1])
    roz = []
    for j in range(int(np.floor((a1 - a0) / w))):
        a, b = a0 + j * w, a0 + (j + 1) * w
        if any(p0 <= b and p1 >= a for p0, p1 in prz):
            continue
        tb = np.concatenate([[a], tB[(tB >= a) & (tB <= b)], [b]])
        if np.diff(tb).max() > 4.5 * kol_k:
            continue
        roz.append(abs(calka(tA, yA, a, b) - calka(tB, yB, a, b)) / w)
    ro = v["rozrzut_okna"]
    assert ro["n_okien"] == len(roz) and ro["n_okien"] >= 50, (ro["n_okien"], len(roz))
    roz = np.array(roz)
    tol = 1e-9 * sy_k
    assert abs(ro["max_abs_SI"] - roz.max()) <= tol and abs(ro["p95_abs_SI"] - np.percentile(roz, 95)) <= tol, (ro, roz.max())
    assert abs(ro["max_pp"] - roz.max() / sy_k * 100) <= 1e-7, ro


# ---------- C4: przedziały ucięcia (R4) ----------
@pytest.mark.parametrize("kanal", ["SYN6-u", "SYN6-p"])
def test_C4_przedzialy_uciecia(run, kanal):
    out, r = run
    v = kp(run, kanal)
    rys, ref, t, y, sx, sy, fx, fy = wzorzec(kanal)
    d = WZ["rysunki"][rys]
    (p0, p1, kraw), = d["przedzialy_prawdziwe"][ref["id"]]
    p0, p1 = p0 * fx, p1 * fx
    tol = PROG["przedzial_pp_x"] / 100 * sx
    pu = v["przedzialy_uciete"]
    for m in ("A", "B"):
        assert len(pu[m]) == 1, (kanal, m, pu[m])
        a, b, e = pu[m][0]
        assert e == kraw, (kanal, m, e)
        assert abs(a - p0) <= tol and abs(b - p1) <= tol, f"{kanal} {m}: przedział [{a:.6g}; {b:.6g}] s, prawdziwy [{p0:.6g}; {p1:.6g}] ± {tol:.3g}"
    a, b, _ = pu["A"][0]
    tA_ = PROG["A"] / 100 * sx
    assert a <= p0 + tA_ and b >= p1 - tA_, f"{kanal}: przedział A [{a}; {b}] nie zawiera prawdziwego [{p0}; {p1}] (tol. {tA_:.3g} s)"
    gr = d["granica"][ref["id"]] * fy
    assert list(v["wartosc_graniczna_SI"]) == [kraw], v["wartosc_graniczna_SI"]
    assert abs(v["wartosc_graniczna_SI"][kraw] - gr) <= PROG["A"] / 100 * sy, (v["wartosc_graniczna_SI"], gr)
    _, tB, _ = csv(plik(out, v["pliki"]["B"]["plik"]))
    assert not w_przedziale(tB, pu["B"]).any(), f"{kanal}: punkty B w przedziale ucięcia B"


def test_C4_bez_uciecia_puste(run):
    for k in ("SYN6-i", "SYN6-N1-i"):
        v = kp(run, k)
        assert v["przedzialy_uciete"]["A"] == [] and v["przedzialy_uciete"]["B"] == [], (k, v["przedzialy_uciete"])


# ---------- C5, C6: ramka, widoczność, kalibracja barwnych osi ----------
def test_C5_C6_ramka_i_kalibracja_L1(run):
    out, r = run
    rama = np.array(WZ["rysunki"]["L1"]["rama_pt"])
    dA = r["rysunki"]["L1"]["A"]
    dB = r["rysunki"]["L1"]["B"]
    assert np.abs(np.array(dA["rama_pt"]) - rama).max() <= PROG["rama_A_pt"], (dA["rama_pt"], rama.tolist())
    assert np.abs(np.array(dB["rama_pt"]) - rama).max() <= 72.0 / DPI["L1"], (dB["rama_pt"], rama.tolist())
    assert dA["n_sciezek_niewidocznych"] >= WZ["n_sciezek_ukrytych"], dA["n_sciezek_niewidocznych"]
    for m, dm in (("A", dA), ("B", dB)):
        for o, n in N_ETYKIET_L1.items():
            k = dm["kalibracja"][o]
            assert k["n_podzialek"] == n, f"L1 {m} oś {o}: sparowane {k['n_podzialek']} z {n} etykiet"
    # kalibracja A wobec ramy wzorca: górna krawędź = górna granica osi
    for o in ("lewa", "prawa"):
        k = dA["kalibracja"][o]
        lim = WZ["rysunki"]["L1"]["osie"][o]["lim"]
        for ypt, val in ((rama[1], lim[1]), (rama[3], lim[0])):
            assert abs(k["a"] + k["b"] * ypt - val) <= PROG["A"] / 100 * (lim[1] - lim[0]), (o, ypt, val, k)


def test_C5_L2_bez_niewidocznych(run):
    out, r = run
    assert r["rysunki"]["L2"]["A"]["n_sciezek_niewidocznych"] == 0
    rama = np.array(WZ["rysunki"]["L2"]["rama_pt"])
    assert np.abs(np.array(r["rysunki"]["L2"]["A"]["rama_pt"]) - rama).max() <= PROG["rama_A_pt"]


# ---------- C7: strefa wykluczenia z karty (R6) ----------
def test_C7_legenda_wykluczona(run):
    out, r = run
    v = kp(run, "SYN6-p")
    q = WZ["rysunki"]["L2"]["legenda_pt"]
    for m in ("A", "B"):
        _, tt, yy = csv(plik(out, v["pliki"][m]["plik"]))
        x, yp = do_pt("L2", "lewa", tt, yy)
        w = (x >= q[0]) & (x <= q[2]) & (yp >= q[1]) & (yp <= q[3])
        assert not w.any(), f"SYN6-p {m}: {int(w.sum())} pkt w prostokącie legendy"
    assert v["wykluczenia"]["A_karta"] >= 1, v["wykluczenia"]
    assert [s["obszar"] for s in v["wykluczenia"]["strefy_karty"]] == [[round(c, 1) for c in q]], v["wykluczenia"]["strefy_karty"]


# ---------- C8: kwant (R7) ----------
def test_C8_kwant(run):
    out, r = run
    tol = PROG["kwant_wzgl"]
    v = kp(run, "SYN6-p")
    d = WZ["rysunki"]["L2"]
    q = d["kwant_pt"]
    skala = {"x": (d["osie"]["x"]["lim"][1] - d["osie"]["x"]["lim"][0]) * MNOZNIK["ms"] / (d["rama_pt"][2] - d["rama_pt"][0]),
             "y": (d["osie"]["lewa"]["lim"][1] - d["osie"]["lewa"]["lim"][0]) * MNOZNIK["kPa"] / (d["rama_pt"][3] - d["rama_pt"][1])}
    for o in ("x", "y"):
        k = v["kwant"][o]
        assert k["q_pt"] is not None and abs(k["q_pt"] - q) <= tol * q, (o, k)
        assert abs(k["q_SI"] - k["q_pt"] * skala[o]) <= 1e-6 * k["q_SI"], (o, k, skala[o])
    d1 = WZ["rysunki"]["L1"]
    qx = 0.1 * (d1["rama_pt"][2] - d1["rama_pt"][0]) / (d1["osie"]["x"]["lim"][1] - d1["osie"]["x"]["lim"][0])
    for kanal in ("SYN6-i", "SYN6-u"):
        k = kp(run, kanal)["kwant"]
        assert k["y"]["q_pt"] is None, (kanal, k["y"])
        assert k["x"]["q_pt"] is not None and abs(k["x"]["q_pt"] - qx) <= tol * qx, (kanal, k["x"], qx)


# ---------- C9, C11: kwarantanna N1, karta pochodzenia, rejestr ----------
def test_C9_kwarantanna_N1(run):
    out, r = run
    kw = {x["kanal_id"]: x for x in json.loads((out / "kwarantanna.json").read_text(encoding="utf-8"))}
    assert sorted(kw) == sorted(KWAR), sorted(kw)
    for k, o in KWAR.items():
        assert o["kod"] in kw[k]["kody"], (k, kw[k])
        if o["obie_sciezki"]:
            assert o["kod"] in kw[k]["kody_A"] and o["kod"] in kw[k]["kody_B"], (k, kw[k]["kody_A"], kw[k]["kody_B"])
        assert not list((out / "kanaly").glob(f"{k}_*.csv")), k
    assert sorted(r["przyjete"]) == sorted(PRZYJETE)
    for k in PRZYJETE:
        assert r["kanaly"][k]["kody"] == [], (k, r["kanaly"][k]["kody"])


POLA_KARTY = ("pdf", "sha256_pdf", "strona", "rysunek", "obszar_pt", "osie", "kalibracja", "kolor", "os", "metoda", "rozdzielczosc",
              "n_A", "n_B", "luki_B_s", "kolumny_niejednoznaczne_B", "wykluczenia", "rozrzut_AB", "pliki", "rozpietosc_SI",
              "przedzialy_uciete", "kwant", "rozrzut_okna")


@pytest.mark.parametrize("kanal", PRZYJETE)
def test_C11_karta_pochodzenia(run, kanal):
    out, r = run
    v = kp(run, kanal)
    braki = [f for f in POLA_KARTY if f not in v]
    assert not braki, braki
    assert v["sha256_pdf"] == PDF_SHA and v["pdf"] == PDF_REL
    rys = WZ["kanaly"][kanal][0]
    assert v["strona"] == WZ["rysunki"][rys]["strona"]
    for m in ("A", "B"):
        assert shaf(plik(out, v["pliki"][m]["plik"])) == v["pliki"][m]["sha256"], m
        for o in ("x", v["os"]):
            assert v["kalibracja"][m][o]["n_podzialek"] >= 3
    assert v["rozdzielczosc"]["B_dpi"] == DPI[rys] and abs(v["rozdzielczosc"]["B_piksel_pt"] - 72.0 / DPI[rys]) <= 1e-12
    for o in ("x", v["os"]):
        assert v["osie"][o]["jednostka_rysunek"] == JEDN[rys][o], (o, v["osie"][o])
    if v["przedzialy_uciete"]["A"]:
        assert "wartosc_graniczna_SI" in v and v["przedzialy_uciete"].get("powod_karty"), kanal
    if v["wielkosc"] == "cisnienie":
        assert v["typ_cisnienia"] == "przyrost" and v["rejestr"]["typ_cisnienia"] == "przyrost"
    assert v["rejestr"]["pochodzenie"] == {"plik": v["pdf"], "sha256": PDF_SHA}


def test_C11_rejestr_M02(run):
    out, r = run
    rej = json.loads((out / "rejestr.json").read_text(encoding="utf-8"))
    assert (rej["n_kanalow"], rej["n_przyjetych"], rej["n_kwarantanna"]) == (4, 4, 0), rej
    assert rej["udzial_z_pochodzeniem"] == 1.0 and rej["udzial_cisnienia_z_typem"] == 1.0
    assert sorted(c["kanal_id"] for c in rej["przyjete"]) == sorted(PRZYJETE)
    kp_ = json.loads((out / "karty_pochodzenia.json").read_text(encoding="utf-8"))
    assert sorted(c["kanal_id"] for c in kp_) == sorted(PRZYJETE)


def test_C11_obraz(run):
    out, r = run
    from PIL import Image
    p = out / "K01_6_nakladka.png"
    assert p.is_file(), "brak obrazu"
    w, h = Image.open(p).size
    assert w >= 900 and h >= 2 * 400, (w, h)


# ---------- testy jednostkowe reguł R3, R4, R7 ----------
def test_U_R3_uciety():
    from arcflash import digit_wektor as A
    assert A.uciety(100.1, 100.0, 200.0) and A.uciety(99.0, 100.0, 200.0) and A.uciety(199.9, 100.0, 200.0)
    assert not A.uciety(100.2, 100.0, 200.0) and not A.uciety(199.8, 100.0, 200.0)


def test_U_R4_wytnij_serie():
    from arcflash import digit_wektor as A
    pts = [(0.0, 150.0), (1.0, 120.0), (2.0, 100.0), (3.0, 90.0), (4.0, 100.05), (5.0, 130.0), (6.0, 201.0)]
    zost, prz = A.wytnij_serie(pts, 100.0, 200.0)
    assert [p[0] for p in zost] == [0.0, 1.0, 5.0]
    assert prz == [[1.0, 5.0, "gora"], [5.0, 6.0, "dol"]]


def test_U_R7_kwant():
    from arcflash import digit_wektor as A
    rng = np.random.default_rng(1)
    u = 3.17 + 0.25 * rng.integers(0, 400, 300)
    k = A.kwant(u)
    assert k["udzial"] == 1.0 and abs(k["q_pt"] - 0.25) <= 1e-9, k
    k = A.kwant(rng.uniform(0, 100, 300))
    assert k["q_pt"] is None and k["udzial"] < 0.9, k
