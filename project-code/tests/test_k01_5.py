"""K01.5 — T35 TECH: narzędzie digitalizacji krzywych z PDF (A wektor, B raster) na syntetycznym rysunku o znanych krzywych.
Kryteria: raporty/K01_5_specyfikacja.md. Wzorzec czytany wyłącznie tutaj: tests/fixtures/K01_5_wzorzec.json (tools/gen_K01_5.py, bez importu
arcflash). Odczyt niezależny: test czyta pliki CSV kanałów, przelicza wzorzec do SI własnymi mnożnikami i liczy odległości własną procedurą
(NumPy); strefy przesłonięcia liczy z łamanych wzorca w pt strony. results.json służy do lokalizacji plików i opisu kart."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K01_5_wzorzec.json").read_text(encoding="utf-8"))
FIX = ROOT / "inputs/fixture_TECH/K01_5"
PDF = FIX / "K01_5_rysunki.pdf"
PRZYJETE = WZ["oczekiwane"]["przyjete"]
KWAR = WZ["oczekiwane"]["kwarantanna"]
PROG = WZ["progi_pp"]
MNOZNIK = {"ms": 1e-3, "kA": 1e3, "V": 1.0, "kPa": 1e3}                 # własne mnożniki testu (kryterium K4)
JEDN = {"F1": {"x": "ms", "lewa": "kA", "prawa": "V"}, "X1": {"x": "ms", "lewa": "kA", "prawa": "V"},
        "F2": {"x": "ms", "lewa": "kPa"}, "X4": {"x": "ms", "lewa": "kPa"}, "X5": {"x": "ms", "lewa": "kPa"}}
NAGLOWEK = {"i": "t_s,prad_A", "u": "t_s,napiecie_V", "p6": "t_s,cisnienie_Pa", "p4": "t_s,cisnienie_Pa", "b": "t_s,cisnienie_Pa"}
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
    out = np.full(len(P), np.inf)
    for a, b in zip(L[:-1], L[1:]):
        d = b - a
        dd = float(d @ d)
        s = np.zeros(len(P)) if dd == 0 else np.clip(((P - a) @ d) / dd, 0.0, 1.0)
        out = np.minimum(out, np.linalg.norm(P - (a + s[:, None] * d), axis=1))
    return out


def wzorzec(kanal: str):
    """Krzywa wzorca kanału w SI: (rysunek, opis krzywej, t_SI, y_SI, Sx_SI, Sy_SI)."""
    rys, kid = WZ["kanaly"][kanal]
    d = WZ["rysunki"][rys]
    r = next(c for c in d["krzywe"] if c["id"] == kid)
    j = JEDN[rys]
    fx, fy = MNOZNIK[j["x"]], MNOZNIK[j[r["os"]]]
    sx = (d["osie"]["x"]["lim"][1] - d["osie"]["x"]["lim"][0]) * fx
    sy = (d["osie"][r["os"]]["lim"][1] - d["osie"][r["os"]]["lim"][0]) * fy
    return rys, r, np.array(r["t"]) * fx, np.array(r["y"]) * fy, sx, sy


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
    """Punkty wzorca w strefie przesłonięcia: ≤ 1,5 szerokości linii od krzywej rysowanej później albo w prostokącie tekstu."""
    d = WZ["rysunki"][rys]
    m = np.zeros(len(P), bool)
    for c in d["krzywe"]:
        if c["kolejnosc"] > r["kolejnosc"]:
            L = np.array(c["lamana_pt"])
            m |= odl(P[:, 0], P[:, 1], L[:, 0], L[:, 1], 1.0, 1.0) <= 1.5 * r["szerokosc_pt"]
    for q in d["teksty_pt"]:
        m |= (P[:, 0] >= q[0]) & (P[:, 0] <= q[2]) & (P[:, 1] >= q[1]) & (P[:, 1] <= q[3])
    return m


@pytest.fixture(scope="module")
def run(k015_run):
    out, r = k015_run
    return out, r


def kp(run, kanal):
    out, r = run
    assert kanal in r["kanaly"], f"brak kanału {kanal} w wynikach"
    v = r["kanaly"][kanal]
    assert v["status"] == "przyjety", f"{kanal}: {v['status']} {v.get('kody')}"
    return v


# ---------- W, K7: środowisko i higiena ----------
def test_W_srodowisko_i_higiena(run):
    out, r = run
    assert r["env"]["pymupdf"] == "1.27.2.3" and r["env"]["matplotlib"] == "3.10.8", r["env"]
    assert r["spec"]["sha256"] == shaf(ROOT / r["spec"]["file"]), "specyfikacja zmieniona po przebiegu"
    assert r["wejscia_sha256"] == r["wejscia_sha256_po"], "wejścia zmienione w trakcie przebiegu"
    assert r["wejscia_sha256"]["inputs/fixture_TECH/K01_5/K01_5_rysunki.pdf"] == WZ["pdf_sha256"] == PDF_SHA
    assert r["audyt_otwarc"]["pod_tests"] == [], r["audyt_otwarc"]["pod_tests"]
    assert "inputs/fixture_TECH/K01_5/K01_5_rysunki.pdf" in r["audyt_otwarc"]["pliki"]
    for k in ("X2", "X3"):
        p = plik(out, r["karty"][k])
        assert p.is_file() and str(r["karty"][k]).startswith("<przebieg>/"), r["karty"][k]
    for k, v in r["rysunki"].items():
        assert "blad" not in v, (k, v.get("blad"))


# ---------- K1: ścieżka A ----------
@pytest.mark.parametrize("kanal", PRZYJETE)
def test_K1_A_wobec_wzorca(run, kanal):
    out, r = run
    v = kp(run, kanal)
    rys, ref, t, y, sx, sy = wzorzec(kanal)
    nag, tA, yA = csv(plik(out, v["pliki"]["A"]["plik"]))
    assert nag == NAGLOWEK[ref["id"]], nag
    d1 = odl(tA, yA, t, y, sx, sy).max() * 100
    d2 = odl(t, y, tA, yA, sx, sy).max() * 100
    assert max(d1, d2) <= PROG["A"], f"{kanal}: Hausdorff A↔wzorzec {d1:.4g}/{d2:.4g}% > {PROG['A']}%"


# ---------- K2: ścieżka B ----------
@pytest.mark.parametrize("kanal", PRZYJETE)
def test_K2_B_wobec_wzorca_i_luki(run, kanal):
    out, r = run
    v = kp(run, kanal)
    rys, ref, t, y, sx, sy = wzorzec(kanal)
    nag, tB, yB = csv(plik(out, v["pliki"]["B"]["plik"]))
    assert nag == NAGLOWEK[ref["id"]], nag
    dB = odl(tB, yB, t, y, sx, sy) * 100
    assert dB.max() <= PROG["B"], f"{kanal}: max B→wzorzec {dB.max():.4g}% przy t = {tB[np.argmax(dB)]:.6g} s"
    T, Y, P = gestwo(t, y, ref["lamana_pt"], sx, sy)
    luki = v["luki_B_s"]
    ciecia = [0] + [i + 1 for i in range(len(tB) - 1) if any(abs(a - tB[i]) <= 1e-9 * sx for a, _ in luki)] + [len(tB)]
    dr = np.full(len(T), np.inf)
    for a, b in zip(ciecia[:-1], ciecia[1:]):           # łamana B dzielona w lukach (bez łączenia przez lukę)
        dr = np.minimum(dr, odl(T, Y, tB[a:b], yB[a:b], sx, sy) * 100)
    niepokryte = dr > PROG["B"]
    zle = niepokryte & ~strefa(rys, ref, P)
    assert not zle.any(), (f"{kanal}: {int(zle.sum())} pkt wzorca bez pokrycia B poza strefą przesłonięcia, max {dr[zle].max():.4g}% "
                           f"przy t = {T[zle][np.argmax(dr[zle])]:.6g} s")
    # 0 ukrytych luk: przerwa > 3 kolumny = luka w karcie; w luce brak punktów
    d = WZ["rysunki"][rys]
    kol = sx * (72.0 / v["rozdzielczosc"]["B_dpi"]) / (d["rama_pt"][2] - d["rama_pt"][0])      # szerokość kolumny rastra w s
    for i in np.flatnonzero(np.diff(tB) > 4.5 * kol):
        assert any(abs(a - tB[i]) <= 1e-9 * sx and abs(b - tB[i + 1]) <= 1e-9 * sx for a, b in luki), (
            f"{kanal}: przerwa B {tB[i]:.6g}–{tB[i + 1]:.6g} s ({(tB[i + 1] - tB[i]) / kol:.1f} kolumn) bez wpisu luki")
    for a, b in luki:
        assert not np.any((tB > a + 1e-12) & (tB < b - 1e-12)), f"{kanal}: punkty B w luce {a}–{b}"


def test_K2_ogon_i_poczatek_przesloniete(run):
    """Raster nie widzi krzywej pod inną: SYN-i w B kończy się przy ok. 23,2 ms, SYN-p6 zaczyna przy ok. 0 ms; A obejmuje pełny zakres."""
    out, r = run
    for kanal, koniec, a_zakres in (("SYN-i", ("max", 0.0232), (0.0, 0.030)), ("SYN-p6", ("min", 0.0), (-0.010, 0.125))):
        v = kp(run, kanal)
        _, tB, _ = csv(plik(out, v["pliki"]["B"]["plik"]))
        _, tA, _ = csv(plik(out, v["pliki"]["A"]["plik"]))
        b = tB.max() if koniec[0] == "max" else tB.min()
        assert abs(b - koniec[1]) <= 0.0005, (kanal, b)
        assert abs(tA.min() - a_zakres[0]) <= 1e-6 and abs(tA.max() - a_zakres[1]) <= 1e-6, (kanal, tA.min(), tA.max())


# ---------- K3: rozrzut A–B ----------
@pytest.mark.parametrize("kanal", PRZYJETE)
def test_K3_rozrzut_AB(run, kanal):
    out, r = run
    v = kp(run, kanal)
    rys, ref, t, y, sx, sy = wzorzec(kanal)
    sx_k, sy_k = v["rozpietosc_SI"]["x"], v["rozpietosc_SI"]["y"]
    assert abs(sx_k - sx) <= 1e-6 * sx and abs(sy_k - sy) <= 1e-6 * sy, (sx_k, sx, sy_k, sy)
    _, tA, yA = csv(plik(out, v["pliki"]["A"]["plik"]))
    _, tB, yB = csv(plik(out, v["pliki"]["B"]["plik"]))
    d = odl(tB, yB, tA, yA, sx_k, sy_k) * 100
    rz = v["rozrzut_AB"]
    assert abs(rz["max_pp"] - d.max()) <= 1e-9 and abs(rz["p95_pp"] - np.percentile(d, 95)) <= 1e-9, (rz, d.max(), np.percentile(d, 95))
    assert rz["n_B"] == len(tB)
    assert d.max() <= PROG["AB"], f"{kanal}: rozrzut A–B {d.max():.4g}%"


# ---------- K4: SI ----------
def test_K4_punkt_T35(run):
    out, r = run
    p = WZ["punkt_T35"]
    v = kp(run, p["kanal"])
    _, tA, yA = csv(plik(out, v["pliki"]["A"]["plik"]))
    assert p["t_ms"] * MNOZNIK["ms"] == p["t_s"] and p["p_kPa"] * MNOZNIK["kPa"] == p["p_Pa"]
    i = int(np.argmin(np.hypot((tA - p["t_s"]) / 0.135, (yA - p["p_Pa"]) / 12e3)))
    assert abs(tA[i] - p["t_s"]) <= PROG["A"] / 100 * 0.135 and abs(yA[i] - p["p_Pa"]) <= PROG["A"] / 100 * 12e3, (tA[i], yA[i])


# ---------- K5: karta pochodzenia M02 ----------
POLA_KARTY = ("pdf", "sha256_pdf", "strona", "rysunek", "obszar_pt", "osie", "kalibracja", "kolor", "os", "metoda", "rozdzielczosc",
              "n_A", "n_B", "luki_B_s", "kolumny_niejednoznaczne_B", "wykluczenia", "rozrzut_AB", "pliki", "rozpietosc_SI")


@pytest.mark.parametrize("kanal", PRZYJETE)
def test_K5_karta_pochodzenia(run, kanal):
    out, r = run
    v = kp(run, kanal)
    braki = [f for f in POLA_KARTY if f not in v]
    assert not braki, braki
    assert v["sha256_pdf"] == PDF_SHA and v["pdf"] == "inputs/fixture_TECH/K01_5/K01_5_rysunki.pdf"
    rys = WZ["kanaly"][kanal][0]
    karta = json.loads(plik(out, r["karty"][v["karta"]]).read_text(encoding="utf-8"))
    assert v["strona"] == WZ["rysunki"][rys]["strona"] == karta["strona"] and v["rysunek"] == karta["rysunek"]
    for m in ("A", "B"):
        assert shaf(plik(out, v["pliki"][m]["plik"])) == v["pliki"][m]["sha256"], m
        for o in ("x", v["os"]):
            assert v["kalibracja"][m][o]["n_podzialek"] >= 3
    assert v["rozdzielczosc"]["B_dpi"] == 600 and abs(v["rozdzielczosc"]["B_piksel_pt"] - 0.12) <= 1e-12
    for o in ("x", v["os"]):
        assert v["osie"][o]["jednostka_rysunek"] == JEDN[rys][o], (o, v["osie"][o])
    if v["wielkosc"] == "cisnienie":
        assert v["typ_cisnienia"] == "przyrost" and v["rejestr"]["typ_cisnienia"] == "przyrost"
    assert v["rejestr"]["pochodzenie"] == {"plik": v["pdf"], "sha256": PDF_SHA}


def test_K5_rejestr_M02(run):
    out, r = run
    rej = json.loads((out / "rejestr.json").read_text(encoding="utf-8"))
    assert (rej["n_kanalow"], rej["n_przyjetych"], rej["n_kwarantanna"]) == (7, 7, 0), rej
    assert rej["udzial_z_pochodzeniem"] == 1.0 and rej["udzial_cisnienia_z_typem"] == 1.0
    assert sorted(c["kanal_id"] for c in rej["przyjete"]) == sorted(PRZYJETE)
    kp_ = json.loads((out / "karty_pochodzenia.json").read_text(encoding="utf-8"))
    assert sorted(c["kanal_id"] for c in kp_) == sorted(PRZYJETE)


# ---------- K6: przypadki błędne ----------
def test_K6_kwarantanna(run):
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


# ---------- K9: obraz ----------
def test_K9_obraz(run):
    out, r = run
    from PIL import Image
    p = out / "K01_5_nakladka.png"
    assert p.is_file(), "brak obrazu"
    w, h = Image.open(p).size
    assert w >= 900 and h >= 5 * 400, (w, h)


# ---------- K8: testy jednostkowe ----------
def test_U_liczba_i_jednostka():
    from arcflash import digit_wspolne as W
    assert W.liczba("−0.5") == -0.5 and W.liczba("1,5") == 1.5 and W.liczba("Time") is None
    assert W.jednostka("Pressure (kPa)") == "kPa" and W.jednostka("Current") is None and W.jednostka("Time [ms]") == "ms"


@pytest.mark.parametrize("sciezka", ["A", "B"])
def test_U_kalibracja(sciezka):
    from arcflash import digit_raster as B
    from arcflash import digit_wektor as A

    def kal(wart, poz):
        e = [{"wartosc": v, "srodek": p} for v, p in zip(wart, poz)]
        if sciezka == "A":
            return A.kalibracja(e, list(poz), 300.0)
        return B.kalibracja(e, list(poz), 0.0, 1.0, 300.0)
    Odm = A.Odmowa if sciezka == "A" else B.Odmowa
    with pytest.raises(Odm) as ei:
        kal([0.1, 1, 10, 100], [300, 200, 100, 0])
    assert ei.value.kod == "E_SKALA_LOG"
    k = kal([1, 2, 3, 4], [300, 200, 100, 0])
    assert abs(k["b"] + 0.01) <= 1e-12 and abs(k["a"] - 4.0) <= 1e-12 and k["reszta_max_pp"] <= 1e-9
    with pytest.raises(Odm) as ei:
        kal([1, 2], [300, 200])
    assert ei.value.kod == "E_KALIBRACJA"


def test_U_miara_w_wierzcholku():
    from arcflash import digit_wspolne as W
    assert W.odl_norm([2.0], [5.0], [0.0, 2.0, 3.0], [0.0, 5.0, 1.0], 10.0, 7.0)[0] == 0.0
    assert abs(W.odl_norm([0.0], [1.0], [0.0, 2.0], [0.0, 0.0], 10.0, 4.0)[0] - 0.25) <= 1e-15
