"""K01.7 — T35: kanały Li 2017 E1/E2 z PDF publikacji (narzędzie K01.6). Kryteria: raporty/K01_7_specyfikacja.md (C1–C7).
Odczyt niezależny: test czyta CSV kanałów i karty rysunków, sam liczy rozrzut A–B, zera prądu i napięcia, kalibrację osi x z par
(podziałka, wartość), bazę i t_s, okna C3 z dopasowaniem t₀, średnią C4. Sprawdza, że statusy w results.json wynikają z tych liczb
(test nie wymaga, by C3 wyszło PASS — wymaga, by wynik był policzony zgodnie ze spec.). Karty = SHA256 z rejestru pracy sprzed przebiegu."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PDF_REL = "inputs/energies-10-00294.pdf"
PDF_SHA = "449d7ae126071b2b308be1c6c9c0600018668b71bd3bf1d1dddd58de064460a1"
SPEC_REL = "raporty/K01_7_specyfikacja.md"
KARTY = ("LI-9b", "LI-9c", "LI-11a", "LI-11b", "LI-13", "LI-14")
SUROWE = {"LI-E2-i": ("LI-9b", "E2", "prad_A"), "LI-E2-u": ("LI-9b", "E2", "napiecie_V"), "LI-E2-p11a": ("LI-11a", "E2", "cisnienie_Pa"),
          "LI-E1-i": ("LI-9c", "E1", "prad_A"), "LI-E1-u": ("LI-9c", "E1", "napiecie_V"), "LI-E1-p11b": ("LI-11b", "E1", "cisnienie_Pa"),
          "LI-E1-P": ("LI-13", "E1", "moc_W"), "LI-E1-dp14": ("LI-14", "E1", "cisnienie_Pa")}
POCHODNE = {"LI-E2-dp11a": ("LI-E2-p11a", "LI-11a"), "LI-E1-dp11b": ("LI-E1-p11b", "LI-11b")}
TYP = {"LI-E2-p11a": "wzgledem_otoczenia", "LI-E1-p11b": "wzgledem_otoczenia", "LI-E1-dp14": "przyrost",
       "LI-E2-dp11a": "przyrost", "LI-E1-dp11b": "przyrost"}
NAPIECIE_KV = {"E1": 6.0, "E2": 4.35}
PROG_AB_PP = 0.5
ZEGAR = (("LI-9b", "LI-E2-i", "LI-E2-u"), ("LI-9c", "LI-E1-i", "LI-E1-u"))
CYTATY = ("charging voltages are 4.35 and 6 kV (g = 10 cm)", "Omega PX409-100G-5 V",
          "the average pressure rise obtained by measurement and calculation are about 18.37 and 17.89 kPa")
CHI2_095 = {7: 14.067, 8: 15.507, 9: 16.919, 10: 18.307, 11: 19.675}   # tablica χ²₀,₉₅(ν), ν = n − 1 dla n = 8..12 okien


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
    out = np.full(len(P), np.inf)
    for a, b in zip(L[:-1], L[1:]):
        d = b - a
        dd = float(d @ d)
        s = np.zeros(len(P)) if dd == 0 else np.clip(((P - a) @ d) / dd, 0.0, 1.0)
        out = np.minimum(out, np.linalg.norm(P - (a + s[:, None] * d), axis=1))
    return out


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


def zera(t, y, przedzialy=()):
    """Własne zmiany znaku (iloczyn sąsiednich wartości < 0), interpolacja liniowa; pary przez przedział ucięcia pomijane."""
    out = []
    for i in np.nonzero(y[:-1] * y[1:] < 0)[0]:
        if any(t[i] <= p[1] and t[i + 1] >= p[0] for p in przedzialy):
            continue
        out.append(t[i] - y[i] * (t[i + 1] - t[i]) / (y[i + 1] - y[i]))
    return out


def przecina(a, b, przedzialy):
    return any(p[0] <= b and p[1] >= a for p in przedzialy)


def kal_x(rys: dict) -> tuple[float, float]:
    """Własne dopasowanie kalibracji osi x ścieżki A z par (pt, wartość) — najmniejsze kwadraty."""
    P = np.array(rys["A"]["kalibracja"]["x"]["pary"], float)
    b, a = np.polyfit(P[:, 0], P[:, 1], 1)
    return a, b


def zamrozone() -> dict:
    """SHA256 plików zarejestrowanych przed odczytem (ostatni wpis K01.7 'zamrozenie_przed_odczytem' dla każdego pliku)."""
    sha = {}
    for ln in (ROOT / "rejestr/praca_ai.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            e = json.loads(ln)
            if e.get("zadanie") == "K01.7" and e.get("rodzaj") == "zamrozenie_przed_odczytem":
                sha.update(e["sha256"])
    return sha


@pytest.fixture(scope="module")
def run(k017_run):
    return k017_run


def kp(run, kanal):
    out, r = run
    assert kanal in r["kanaly"], f"brak kanału {kanal} w wynikach"
    v = r["kanaly"][kanal]
    assert v["status"] == "przyjety", f"{kanal}: {v['status']} {v.get('kody')}"
    return v


# ---------- C7: środowisko i higiena; karty sprzed odczytu ----------
def test_W_srodowisko_higiena_karty(run):
    out, r = run
    assert r["env"]["pymupdf"] == "1.27.2.3" and r["env"]["matplotlib"] == "3.10.8", r["env"]
    assert r["env"].get("scipy"), "brak wersji SciPy"
    zam = zamrozone()
    assert r["spec"]["file"] == SPEC_REL and r["spec"]["sha256"] == shaf(ROOT / SPEC_REL) == zam[SPEC_REL], "spec. inna niż zamrożona"
    assert r["wejscia_sha256"] == r["wejscia_sha256_po"], "wejścia zmienione w trakcie przebiegu"
    assert r["wejscia_sha256"][PDF_REL] == PDF_SHA == shaf(ROOT / PDF_REL)
    for k in KARTY:
        rel = f"zrodla/karty_rysunkow/LI2017/{k}.json"
        assert r["wejscia_sha256"][rel] == zam[rel] == shaf(ROOT / rel), f"karta {k} inna niż zarejestrowana przed ekstrakcją"
    assert r["audyt_otwarc"]["pod_tests"] == [], r["audyt_otwarc"]["pod_tests"]
    assert PDF_REL in r["audyt_otwarc"]["pliki"]
    for k in KARTY:
        assert k in r["rysunki"] and "blad" not in r["rysunki"][k], (k, r["rysunki"].get(k, {}).get("blad"))


def test_C7_obrazy(run):
    out, r = run
    from PIL import Image
    for n, (wmin, hmin) in (("K01_7_nakladka.png", (1000, 1000)), ("K01_7_C3.png", (600, 500))):
        p = out / n
        assert p.is_file(), f"brak obrazu {n}"
        w, h = Image.open(p).size
        assert w >= wmin and h >= hmin, (n, w, h)


# ---------- C1: dwie ekstrakcje ----------
@pytest.mark.parametrize("kanal", list(SUROWE))
def test_C1_dwie_ekstrakcje(run, kanal):
    out, r = run
    v = kp(run, kanal)
    sx, sy = v["rozpietosc_SI"]["x"], v["rozpietosc_SI"]["y"]
    _, tA, yA = csv(plik(out, v["pliki"]["A"]["plik"]))
    _, tB, yB = csv(plik(out, v["pliki"]["B"]["plik"]))
    d = odl(tB, yB, tA, yA, sx, sy) * 100
    assert abs(v["rozrzut_AB"]["max_pp"] - d.max()) <= 1e-9, (v["rozrzut_AB"]["max_pp"], d.max())
    assert d.max() <= PROG_AB_PP, f"{kanal}: rozrzut A–B {d.max():.4g}% > {PROG_AB_PP}%"
    for m in ("A", "B"):
        for o in ("x", v["os"]):
            assert v["kalibracja"][m][o]["n_podzialek"] >= 3, (m, o)
    pA, pB = v["przedzialy_uciete"]["A"], v["przedzialy_uciete"]["B"]
    assert all(przecina(p[0], p[1], pB) for p in pA) and all(przecina(p[0], p[1], pA) for p in pB), (pA, pB)


def test_C1_zestaw(run):
    out, r = run
    c = r["kontrole"]["C1"]
    ok = all(r["kanaly"].get(k, {}).get("status") == "przyjety" for k in SUROWE)
    assert (c["n_kanalow"], c["n_przyjetych"]) == (8, sum(r["kanaly"].get(k, {}).get("status") == "przyjety" for k in SUROWE))
    assert c["status"] == ("PASS" if ok else "FAIL")
    assert set(r["kanaly"]) == set(SUROWE) | set(POCHODNE), sorted(r["kanaly"])


# ---------- C2: zegar U–I ----------
@pytest.mark.parametrize("kk,ki,ku", ZEGAR)
def test_C2_zegar(run, kk, ki, ku):
    out, r = run
    vi, vu = kp(run, ki), kp(run, ku)
    _, ti, yi = csv(plik(out, vi["pliki"]["A"]["plik"]))
    _, tu, yu = csv(plik(out, vu["pliki"]["A"]["plik"]))
    zi = [z for z in zera(ti, yi) if z >= 1e-3]
    zu = zera(tu, yu, vu["przedzialy_uciete"]["A"])
    pary, pop = [], 1e-3
    for z in zi:
        m = (ti >= pop) & (ti <= z)
        if m.any() and np.abs(yi[m]).max() > 500.0:
            pary.append(min(zu, key=lambda u: abs(u - z)) - z)
        pop = z
    c = r["kontrole"][f"C2 {kk}"]
    assert c["n_zer_pradu"] == len(pary), (c["n_zer_pradu"], len(pary))
    for p, d in zip(c["pary"], pary):
        assert abs(p["dt_s"] - d) <= 1e-12, (p, d)
    ok = len(pary) >= 4 and all(abs(d) <= 1e-3 for d in pary)
    assert c["status"] == ("PASS" if ok else "FAIL"), (c["status"], pary)


# ---------- C5: baza, t_s i kanały pochodne ----------
@pytest.mark.parametrize("nowy", list(POCHODNE))
def test_C5_kanal_pochodny_baza(run, nowy):
    out, r = run
    surowy, kk = POCHODNE[nowy]
    v, vp = kp(run, surowy), kp(run, nowy)
    karta = json.loads((ROOT / f"zrodla/karty_rysunkow/LI2017/{kk}.json").read_text(encoding="utf-8"))
    a, b = kal_x(r["rysunki"][kk])
    t_s = (a + b * karta["adnotacja_luku"]["x_lewa_pt"]) * 1e-3
    assert abs(vp["t_s_s"] - t_s) <= 1e-6, (vp["t_s_s"], t_s)
    _, tA, yA = csv(plik(out, v["pliki"]["A"]["plik"]))
    baza = calka(tA, yA, 5e-3, t_s - 10e-3) / (t_s - 15e-3)
    assert abs(vp["baza_SI"] - baza) <= 1e-6 * v["rozpietosc_SI"]["y"], (vp["baza_SI"], baza)
    for m in ("A", "B"):
        h0, t0, y0 = csv(plik(out, v["pliki"][m]["plik"]))
        h1, t1, y1 = csv(plik(out, vp["pliki"][m]["plik"]))
        assert h0 == h1 and np.array_equal(t0, t1), m
        assert np.max(np.abs(y1 - (y0 - vp["baza_SI"]))) <= 1e-6, m
        assert shaf(plik(out, vp["pliki"][m]["plik"])) == vp["pliki"][m]["sha256"], m
    assert vp["typ_cisnienia"] == "przyrost" and vp["rejestr"]["typ_cisnienia"] == "przyrost" and vp["pochodny_z"] == surowy


# ---------- C3: powtórzenie rys. 14 a 11b ----------
def _u2(tA, yA, tB, yB, a, b, q):
    mA, mB = calka(tA, yA, a, b) / (b - a), calka(tB, yB, a, b) / (b - a)
    w = (tA >= a) & (tA <= b)
    s = float(np.std(yA[w])) if w.sum() > 1 else 0.0
    n = (b - a) / q if q else float(len(set(tA[w].tolist())))
    return mA, (mA - mB) ** 2 + s * s / max(n, 1.0)


def test_C3_powtorzenie(run):
    out, r = run
    v14, v11, vp = kp(run, "LI-E1-dp14"), kp(run, "LI-E1-p11b"), kp(run, "LI-E1-dp11b")
    c = r["kontrole"]["C3"]
    _, tA14, yA14 = csv(plik(out, v14["pliki"]["A"]["plik"]))
    _, tB14, yB14 = csv(plik(out, v14["pliki"]["B"]["plik"]))
    _, tA11, yA11 = csv(plik(out, v11["pliki"]["A"]["plik"]))
    _, tB11, yB11 = csv(plik(out, v11["pliki"]["B"]["plik"]))
    q14, q11 = v14["kwant"]["x"]["q_SI"], v11["kwant"]["x"]["q_SI"]
    p14 = v14["przedzialy_uciete"]["A"] + v14["przedzialy_uciete"]["B"]
    p11 = v11["przedzialy_uciete"]["A"] + v11["przedzialy_uciete"]["B"]
    b11, t_s = vp["baza_SI"], vp["t_s_s"]
    assert abs(c["baza_11b_SI"] - b11) <= 1e-9 and abs(c["t_s_s"] - t_s) <= 1e-12, (c["baza_11b_SI"], b11)
    okna = [(k * 5e-3, (k + 1) * 5e-3) for k in range(12)]
    w14 = {k: _u2(tA14, yA14, tB14, yB14, a, b, q14) for k, (a, b) in enumerate(okna) if not przecina(a, b, p14)}

    def ocena(t0):
        zs = []
        for k, (a, b) in enumerate(okna):
            if k in w14 and not przecina(t0 + a, t0 + b, p11):
                m11, u11 = _u2(tA11, yA11, tB11, yB11, t0 + a, t0 + b, q11)
                zs.append((w14[k][0] - (m11 - b11)) / np.sqrt(w14[k][1] + u11))
        return zs
    siatka = [t_s + j * 5e-5 for j in range(-200, 201)]
    sumy = [(sum(z * z for z in zs) if len(zs) >= 8 else np.inf) for zs in map(ocena, siatka)]
    i = int(np.argmin(sumy))
    zs = ocena(siatka[i])
    n, s = len(zs), float(sum(z * z for z in zs))
    assert abs(c["t0_s"] - siatka[i]) <= 1e-9, (c["t0_s"], siatka[i])
    assert c["n_okien"] == n and abs(c["suma_z2"] - s) <= 1e-9 * max(s, 1.0), (c["n_okien"], n, c["suma_z2"], s)
    for x, z in zip(c["okna"], zs):
        assert abs(x["z"] - z) <= 1e-9 * max(abs(z), 1.0), (x["okno_s"], x["z"], z)
    if n < 8 or not np.isfinite(sumy[i]):
        exp = "BLOCKED"
    elif i in (0, len(siatka) - 1):
        exp = "BLOCKED"
    else:
        assert abs(c["prog_chi2_095"] - CHI2_095[n - 1]) <= 5e-4, (c["prog_chi2_095"], n)
        exp = "PASS" if s <= c["prog_chi2_095"] else "FAIL"
    assert c["status"] == exp, (c["status"], exp, s, n)


# ---------- C4: wartość cytowana ----------
def test_C4_wartosc_cytowana(run):
    out, r = run
    v14 = kp(run, "LI-E1-dp14")
    _, tA, yA = csv(plik(out, v14["pliki"]["A"]["plik"]))
    m = calka(tA, yA, 55e-3, 60e-3) / 5e-3
    c = r["kontrole"]["C4"]
    assert c["okno_s"] == [55e-3, 60e-3] and c["cytat_SI"] == 18370.0
    assert abs(c["srednia_SI"] - m) <= 1e-6, (c["srednia_SI"], m)
    assert c["status"] == ("PASS" if abs(m - 18370.0) <= 0.10 * 18370.0 else "FAIL"), (c["status"], m)
    assert "diagnostyka_11b" in c and abs(c["diagnostyka_11b"]["t0_s"] - r["kontrole"]["C3"]["t0_s"]) <= 1e-12


def test_status_kontroli(run):
    out, r = run
    st = [c["status"] for c in r["kontrole"].values()]
    assert set(r["kontrole"]) == {"C1", "C2 LI-9b", "C2 LI-9c", "C3", "C4"}, sorted(r["kontrole"])
    assert r["status_kontroli_przebiegu"] == ("FAIL" if "FAIL" in st else "BLOCKED" if "BLOCKED" in st else "PASS")


# ---------- C5: karta M02 i rejestr ----------
POLA = ("pdf", "sha256_pdf", "strona", "rysunek", "obszar_pt", "osie", "kalibracja", "kolor", "os", "metoda", "rozdzielczosc", "kwant",
        "przedzialy_uciete", "wykluczenia", "rozrzut_AB", "rozrzut_okna", "pliki", "rejestr", "strzal", "podpis", "cytaty")


@pytest.fixture(scope="module")
def tekst_pdf():
    import fitz
    doc = fitz.open(ROOT / PDF_REL)
    t = {i + 1: re.sub(r"\s+", " ", doc[i].get_text()) for i in range(doc.page_count)}
    doc.close()
    return t


@pytest.mark.parametrize("kanal", list(SUROWE))
def test_C5_karta_pochodzenia(run, kanal, tekst_pdf):
    out, r = run
    v = kp(run, kanal)
    kk, strzal, kol = SUROWE[kanal]
    karta = json.loads((ROOT / f"zrodla/karty_rysunkow/LI2017/{kk}.json").read_text(encoding="utf-8"))
    braki = [f for f in POLA if f not in v]
    assert not braki, braki
    assert v["pdf"] == PDF_REL and v["sha256_pdf"] == PDF_SHA and v["karta"] == kk and v["strona"] == karta["strona"]
    assert v["strzal"]["strzal"] == strzal and v["strzal"]["napiecie_ladowania_kV"] == NAPIECIE_KV[strzal] and v["strzal"]["szczelina_cm"] == 10
    assert v["rejestr"]["strzal"] == strzal and v["rejestr"]["pochodzenie"] == {"plik": PDF_REL, "sha256": PDF_SHA}
    assert v["rejestr"]["charakter"].startswith("pomiar (digitalizacja rysunku publikacji")
    for m in ("A", "B"):
        assert v["pliki"][m]["naglowek"] == f"t_s,{kol}", v["pliki"][m]["naglowek"]
        assert shaf(plik(out, v["pliki"][m]["plik"])) == v["pliki"][m]["sha256"], m
    pod = v["podpis"]["tekst"].split(" ... ")
    assert all(re.sub(r"\s+", " ", p.strip()) in tekst_pdf[v["podpis"]["strona"]] for p in pod if p.strip()), v["podpis"]
    for cyt in v["cytaty"].values():
        assert cyt["tekst"] in tekst_pdf[cyt["strona"]] and cyt["tekst"] in CYTATY, cyt
    assert "strzaly" in v["cytaty"]
    if kol == "cisnienie_Pa":
        assert v["typ_cisnienia"] == TYP[kanal] and v["rejestr"]["typ_cisnienia"] == TYP[kanal], (v.get("typ_cisnienia"), TYP[kanal])
        assert "czujnik" in v["cytaty"]
    if v["przedzialy_uciete"]["A"]:
        assert v["przedzialy_uciete"].get("powod_karty"), kanal


def test_C5_rejestr(run):
    out, r = run
    rej = json.loads((out / "rejestr.json").read_text(encoding="utf-8"))
    wsz = set(SUROWE) | set(POCHODNE)
    assert (rej["n_kanalow"], rej["n_przyjetych"], rej["n_kwarantanna"]) == (10, 10, 0), rej
    assert rej["udzial_z_pochodzeniem"] == 1.0 and rej["udzial_cisnienia_z_typem"] == 1.0
    assert {c["kanal_id"] for c in rej["przyjete"]} == wsz
    for c in rej["przyjete"]:
        if c["wielkosc"] == "cisnienie":
            assert c["typ_cisnienia"] == TYP[c["kanal_id"]], c
    kp_ = json.loads((out / "karty_pochodzenia.json").read_text(encoding="utf-8"))
    assert {c["kanal_id"] for c in kp_} == wsz
    for c in kp_:
        if c.get("wielkosc") == "cisnienie" or c["kanal_id"] in TYP:
            assert c["typ_cisnienia"] == TYP[c["kanal_id"]], (c["kanal_id"], c.get("typ_cisnienia"))
    assert json.loads((out / "kwarantanna.json").read_text(encoding="utf-8")) == []


# ---------- C6: składniki U95 'digitalizacja' ----------
@pytest.mark.parametrize("kanal", list(SUROWE))
def test_C6_skladniki(run, kanal):
    out, r = run
    v = kp(run, kanal)
    s = json.loads((out / "skladniki_U95.json").read_text(encoding="utf-8"))
    assert kanal in s, f"brak składników {kanal}"
    k = s[kanal]
    for z in ("rozrzut_AB", "rozrzut_okienkowy", "reszta_kalibracji_pp", "kwant_SI", "przedzialy_uciete"):
        assert z in k, (kanal, z)
    assert k["rozrzut_AB"]["max_pp"] == v["rozrzut_AB"]["max_pp"] and k["rozrzut_AB"]["p95_pp"] == v["rozrzut_AB"]["p95_pp"]
    dy = v["rozrzut_AB"]["max_abs_dy_SI"]
    if dy is None or not np.isfinite(dy):
        assert k["rozrzut_AB"]["max_abs_dy_SI"] is None and k["rozrzut_AB"].get("powod_braku"), k["rozrzut_AB"]
    else:
        assert k["rozrzut_AB"]["max_abs_dy_SI"] == dy
    for z in ("szer_okna_s", "n_okien", "max_abs_SI", "p95_abs_SI", "max_pp", "p95_pp"):
        assert z in k["rozrzut_okienkowy"] and k["rozrzut_okienkowy"][z] == v["rozrzut_okna"][z], (z, k["rozrzut_okienkowy"].get(z))
    if v["rozrzut_okna"]["max_abs_SI"] is None:
        assert k["rozrzut_okienkowy"].get("powod_braku"), k["rozrzut_okienkowy"]
    for m in ("A", "B"):
        for o in ("x", v["os"]):
            assert k["reszta_kalibracji_pp"][m][o] == v["kalibracja"][m][o]["reszta_max_pp"]
    assert k["kwant_SI"] == {o: v["kwant"][o]["q_SI"] for o in ("x", "y")}
    if kanal in ("LI-E1-p11b", "LI-E1-dp14"):
        c3 = r["kontrole"]["C3"]
        assert k["C3_powtorzenie_14_11b"]["suma_z2"] == c3["suma_z2"] and k["C3_powtorzenie_14_11b"]["status"] == c3["status"]
