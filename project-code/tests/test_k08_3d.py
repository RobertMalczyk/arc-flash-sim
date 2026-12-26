"""K08.3d (P10b′) — kreski linii zera a ślad krzywej przy zerze w ekstrakcji B rys. 2 Tanaki, rekord na pełnym oknie (T35).
Kryteria: raporty/K08_3d_specyfikacja.md (K1–K11 jak K08.3, K12 i K9v2 jak K08.3b, K13 pełne okno; TECH (i), (j), (k)).
K1–K11: funkcje testów K08.3, K5/K12/K9v2: funkcje testów K08.3b (odczyt niezależny z CSV, obrazu i manifestu) na przebiegu K08.3d.
Brak źródła → pytest.fail."""
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

import test_k08_3 as T3
import test_k08_3b as TB

ROOT = Path(__file__).resolve().parents[1]
SPEC_REL = "raporty/K08_3d_specyfikacja.md"
K083B_REL = "runs/K08.3b-20261214T092248-a8d6446f"
H_S = 1e-5
zrodlo, shaf, jl, wczytaj = T3.zrodlo, T3.shaf, T3.jl, T3.wczytaj


@pytest.fixture(scope="module")
def R(k083d_run):
    return k083d_run


@pytest.fixture(scope="module")
def kan(R):
    out, r = R
    d = {}
    for k in T3.KANALY:
        for m in ("A", "B"):
            p = out / "kanaly" / f"{k}_{m}.csv"
            if not p.is_file():
                pytest.fail(f"brak {p}")
            d[k, m] = wczytaj(p)
    return d


# ======================= K1–K11, K12, K9v2: testy K08.3 i K08.3b na przebiegu K08.3d =======================
def test_K1_zamrozenie(R, request):
    T3.test_K1_zamrozenie(R, request)


def test_K2_wejscia(R):
    T3.test_K2_wejscia(R)


def test_K3_zakaz_PRE(R):
    T3.test_K3_zakaz_PRE(R)


def test_K4_kalibracje(R):
    T3.test_K4_kalibracje(R)


def test_K5_rozrzut_AB(R, kan):
    """K5 bez zmian: progi 2,5 / 1,0 px i pokrycie n_B > 1,5·n_A w statusie (test K08.3b)."""
    TB.test_K5_rozrzut_AB(R, kan)


def test_K6_zegar(R, kan):
    T3.test_K6_zegar(R, kan)


def test_K7_energia(R, kan):
    T3.test_K7_energia(R, kan)


def test_K8_replay(R, kan):
    T3.test_K8_replay(R, kan)


def test_K9_regula_strefy_v1(R):
    T3.test_K9_regula_strefy(R)


def test_K10_bledne(R):
    T3.test_K10_bledne(R)


def test_K11_higiena(R):
    T3.test_K11_higiena(R)


def test_K12_zamrozenie_v2(R):
    TB.test_K12_zamrozenie_v2(R)


def test_K9v2_regula_strefy(R):
    TB.test_K9v2_regula_strefy(R)


# ======================= własne =======================
def test_K13_pelne_okno(R, kan):
    """K13: T z obu ekstrakcji = T z samej A (własne końce ścieżek z CSV), B kanałów U, I od t ≤ 0, rekord T/h + 1 punktów."""
    out, r = R
    kon = {(k, m): float(np.max(kan[k, m][1])) for k in ("TANAKA-E3-u", "TANAKA-E3-i") for m in ("A", "B")}
    T_A = round(math.floor(min(kon["TANAKA-E3-u", "A"], kon["TANAKA-E3-i", "A"]) / H_S + 1e-9)) * H_S
    T_AB = round(math.floor(min(kon.values()) / H_S + 1e-9)) * H_S
    pocz = [float(np.min(kan[k, "B"][1])) for k in ("TANAKA-E3-u", "TANAKA-E3-i")]
    ok = abs(T_AB - T_A) <= 1e-12 and all(v <= 0.0 for v in pocz)
    K13 = r["kontrole"]["K13"]
    assert K13["status"] == ("PASS" if ok else "FAIL") and abs(K13["T_s"] - T_AB) <= 1e-12 and abs(K13["T_A_s"] - T_A) <= 1e-12
    _, t, P = wczytaj(out / "moc_TANAKA-E3.csv")
    assert t.size == int(round(T_AB / H_S)) + 1 == K13["n_rekordu"] and abs(t[-1] - T_AB) <= 1e-12
    assert r["kontrole"]["K8"]["okno_s"] == [0.0, K13["T_s"]]


def test_ciagi_B(R):
    """Zapis reguły §2: kolumny śladu = suma długości ciągów > w_max; ciągi śladu tylko w kanale I (pomiary §0)."""
    out, r = R
    for k, v in r["kontrole"]["K5"]["kanaly"].items():
        c = v["B"]["ciagi_pasma"]
        assert c["w_max_px_B"] == 10 and c["h_max_px_B"] == 5, k
        dl = c["dlugosci_kolumn"]
        assert len(dl) == c["n"] and c["n_sladu"] == sum(L > c["w_max_px_B"] for L in dl), k
        assert v["B"]["kolumny_sladu_zera"] == sum(L for L in dl if L > c["w_max_px_B"]), k
        if k == "TANAKA-E3-i":
            assert c["n_sladu"] >= 1 and min(L for L in dl if L > 10) >= 100, dl
        else:
            assert c["n_sladu"] == 0, (k, dl)


def test_porownanie_K083b(R):
    out, r = R
    for pole, rel in (("porownanie_K083b", K083B_REL), ("porownanie_K083", TB.K083_REL)):
        pc = r[pole]
        rp = json.loads(zrodlo(rel + "/results.json").read_text(encoding="utf-8"))
        Ep, En = rp["kontrole"]["K7"]["E_dol_J"], r["kontrole"]["K7"]["E_dol_J"]
        assert pc["przebieg"] == rel and pc["E_dol_poprz_J"] == Ep and pc["E_dol_J"] == En
        assert abs(pc["dE_dol_wzgl"] - (En - Ep) / Ep) <= 1e-12
        _, tp, Pp = wczytaj(zrodlo(rel + "/moc_TANAKA-E3.csv"))
        _, tn, Pn = wczytaj(out / "moc_TANAKA-E3.csv")
        n = min(tp.size, tn.size)
        assert np.max(np.abs(tp[:n] - tn[:n])) <= 1e-12 and pc["n_wspolnych"] == n and pc["n_rek_poprz"] == tp.size
        assert pc["n_rek"] == tn.size and abs(pc["max_abs_dP_W"] - float(np.max(np.abs(Pn[:n] - Pp[:n])))) <= 1e-6
        for k in T3.KANALY:
            assert pc["K5"][k]["poprzedni"]["max_px"] == rp["kontrole"]["K5"]["kanaly"][k]["rozrzut_AB"]["max_px"], k
            assert pc["K5"][k]["biezacy"]["n_B"] == r["kontrole"]["K5"]["kanaly"][k]["rozrzut_AB"]["n_B"], k


def test_spec_i_odbior(R):
    out, r = R
    s = shaf(zrodlo(SPEC_REL))
    assert r["spec"]["sha256"] == s
    w = [x for x in jl(zrodlo("rejestr/praca_ai.jsonl")) if x.get("zadanie") == "K08.3d" and x.get("rodzaj") == "specyfikacja"
         and x.get("sha256") == s]
    assert w and datetime.fromisoformat(w[0]["czas"]) < datetime.fromisoformat(r["started"]), "spec. bez wpisu SHA przed przebiegiem"
    K = r["kontrole"]
    ok = r["blad"] is None and all(K[x]["status"] == "PASS" for x in ("K1", "K2", "K3", "K4", "K5", "K6", "K7", "K8", "K10", "K11",
                                                                        "K12", "K13"))
    assert r["odbior"]["T35"] == r["odbior"]["przebieg"] == ("PASS" if ok else "FAIL")
    assert r["run_id"].startswith("K08.3d-")


# ======================= TECH (i): syntetyk PDF z cienkim śladem przy zerze =======================
def _przejscia(okres: int) -> np.ndarray:
    """Granice odcinków: 330 i 700 (koniec / początek śladu) oraz pionowe przejścia przez zero, których prawa krawędź (x + 2,5) jest
    początkiem kreski linii zera (kreska przylega do pionowej kreski krzywej, jak w kanale U rys. 2) — spec. Uzupełnienie 1."""
    xs = [170 + okres * n - 2.5 for n in range(20, 90, 10)]
    return np.array([330.0] + [x for x in xs if 335 <= x <= 690] + [700.0])


def _krzywa_u_dla(okres: int):
    e = _przejscia(okres)

    def f(X):
        """Cienki ślad przy zerze na [170; 330) i [700; 862); prostokąt ±60 px z pionowymi przejściami przez zero w e."""
        y = np.full_like(X, 300.5)
        for i in range(len(e) - 1):
            m = (X >= e[i]) & (X < e[i + 1])
            y[m] = 300.0 + (60.0 if i % 2 else -60.0)
        return y
    return f


def _krzywa_P(X):
    y = np.full_like(X, 1100.5)
    m = (X >= 330) & (X < 700)
    y[m] = 1100.0 - 100.0 * np.sin(np.pi * (X[m] - 330.0) / 370.0)
    return y


def _lamana(f, X):
    Y = f(X)
    xs, ys = [X[0]], [Y[0]]
    for i in range(1, len(X)):
        if abs(Y[i] - Y[i - 1]) > 5:
            xs.append(X[i])
            ys.append(Y[i - 1])
        xs.append(X[i])
        ys.append(Y[i])
    return np.array(xs), np.array(ys)


def _syntetyk_slad(tmp, okres: int, szer: int):
    """Układ syntetyku K08.3 (osie, siatka, podziałki, kreski zera okres/szerokość); krzywe: ślad 3 px przy zerze, linia 5 px poza nim."""
    import fitz
    W, Hh = T3.SYN["W"], T3.SYN["H"]
    img = np.full((Hh, W), 255, np.uint8)
    for c in T3.SYN["siatka"]:
        img[40:1120, c] = 107
    img[40:1120, 132:135] = 0
    for rc in (59, 299, 539, 619, 859, 1099):
        img[rc:rc + 2, 128:146] = 0
    for rz in (299, 1099):
        for c in range(170, 870, okres):
            img[rz:rz + 2, c:c + szer] = 0
    rr, cc = np.mgrid[0:Hh, 0:W]
    for f, (r0, r1) in ((_krzywa_u_dla(okres), (200, 400)), (_krzywa_P, (960, 1110))):
        Xd, Yd = _lamana(f, np.arange(170.0, 862.0, 0.1))
        pts = []
        for i in range(len(Xd) - 1):
            n = max(1, int(math.hypot(Xd[i + 1] - Xd[i], Yd[i + 1] - Yd[i]) / 0.1))
            pts += [(Xd[i] + s * (Xd[i + 1] - Xd[i]), Yd[i] + s * (Yd[i + 1] - Yd[i])) for s in np.arange(n) / n]
        sub_r, sub_c = rr[r0:r1, 165:870] + 0.5, cc[r0:r1, 165:870] + 0.5
        d = np.full(sub_r.shape, 1e9)
        for x, y in pts:
            j = int(x) - 165
            sl = slice(max(0, j - 4), j + 5)
            rad = 2.5 if 330.0 <= x < 700.0 else 1.0
            d[:, sl] = np.minimum(d[:, sl], np.hypot(sub_c[:, sl] - x, sub_r[:, sl] - y) - rad)
        img[r0:r1, 165:870][d <= 0] = 0
    doc = fitz.open()
    wpt, hpt = W * 72.0 / 350.0, Hh * 72.0 / 350.0
    page = doc.new_page(width=wpt + 100, height=hpt + 100)
    page.insert_image(fitz.Rect(50, 50, 50 + wpt, 50 + hpt), pixmap=fitz.Pixmap(fitz.csGRAY, W, Hh, img.tobytes(), 0))
    pdf = Path(tmp) / "syn_slad.pdf"
    doc.save(pdf)
    doc = fitz.open(pdf)
    xr = doc[0].get_images()[0][0]
    bb = doc[0].get_image_info(xrefs=True)[0]["bbox"]
    sha = hashlib.sha256(doc.xref_stream_raw(xr)).hexdigest()
    os_x = {"jednostka": "s", "etykiety": [{"wartosc": 0.0, "kol_px": 300.5}, {"wartosc": 0.05, "kol_px": 500.5}, {"wartosc": 0.1, "kol_px": 700.5}],
            "szarosc_A": [95, 120], "szarosc_B": [150, 245], "udzial_min": 0.2}
    pan = [{"kanal_id": "SYN-u", "wielkosc": "napiecie", "jednostka": "kV", "etykieta_osi": "U [kV]", "wiersze_px": [40, 560],
            "kolumny_px": [165, 870], "szerokosc_linii_px": 5,
            "etykiety_y": [{"wartosc": 0.5, "wiersz_px": 60.0}, {"wartosc": 0.0, "wiersz_px": 300.0}, {"wartosc": -0.5, "wiersz_px": 540.0}],
            "strefy_px": []},
           {"kanal_id": "SYN-P", "wielkosc": "moc", "jednostka": "MW", "etykieta_osi": "P [MW]", "wiersze_px": [600, 1120],
            "kolumny_px": [165, 870], "szerokosc_linii_px": 5,
            "etykiety_y": [{"wartosc": 2.0, "wiersz_px": 620.0}, {"wartosc": 1.0, "wiersz_px": 860.0}, {"wartosc": 0.0, "wiersz_px": 1100.0}],
            "strefy_px": []}]
    k = {"zrodlo": {"xref": xr, "sha256_strumienia_xref": sha, "bbox_pt": list(bb), "obraz_px": [W, Hh], "strona_pdf": 1},
         "zakaz": {"wiersz_od_px": Hh}, "os_x": os_x, "kolumna_sondy_y_px": 140, "prog_czerni_A": 60, "prog_maski_B": 128, "dpi_B": 600,
         "panele": pan}
    return doc, k


@pytest.mark.parametrize("okres,szer", [(6, 3), (8, 4)], ids=["kreski_K083_6_3", "kreski_rys2_8_4"])
def test_TECH_i_slad_przy_zerze(tmp_path, okres, szer):
    """TECH (i): B nie gubi cienkiego śladu przy zerze (pokrycie ≥ 95%, błąd ≤ 1,0 px) i poza pasem ±3 px od pionowych przejść
    ma błąd ≤ 1,0 px; warunek testu: ślad SYN-u ma w B serie ≤ h_max w ciągach > w_max (przypadek odrzucany przez regułę K08.3b)."""
    from arcflash import k08_3 as K
    doc, k = _syntetyk_slad(tmp_path, okres, szer)
    Rb = K.render_B(doc[0], k)
    kalB = K.kalibracja_B(Rb, k)
    for p, f, y0, bref in ((k["panele"][0], _krzywa_u_dla(okres), 300.0, -0.5 / 240.0), (k["panele"][1], _krzywa_P, 1100.0, -1.0 / 240.0)):
        b = K.ekstrakcja_B(Rb, k, p, kalB)
        if p["kanal_id"] == "SYN-u":
            assert b["ciagi_pasma"]["n_sladu"] >= 1 and b["kolumny_sladu_zera"] > 0, b["ciagi_pasma"]
        X = 300.5 + np.asarray(b["t"]) / T3.SYN["b_t"]
        Y = y0 + np.asarray(b["y"]) / K.wspolczynnik_si(p) / bref
        LX, LY = _lamana(f, np.arange(170.0, 862.0, 0.05))
        m = (X >= 175) & (X <= 857)
        d = T3.odl_lamana(X[m], Y[m], LX, LY)
        Xm = X[m]
        cien = (Xm < 325) | (Xm >= 705)
        pokr = cien.sum() / ((325 - 175 + 857 - 705) * Rb["f"])
        assert pokr >= 0.95 and d[cien].max() <= 1.0, (p["kanal_id"], pokr, float(d[cien].max()) if cien.any() else None)
        dal = np.min(np.abs(Xm[:, None] - _przejscia(okres)[None, :]), axis=1) > 3.0
        assert d[dal].max() <= 1.0, (p["kanal_id"], float(d[dal].max()))


# ======================= TECH (j): maska o geometrii renderu B =======================
@pytest.mark.parametrize("okres,szer", [(6, 3), (8, 4)], ids=["kreski_K083_6_3", "kreski_rys2_8_4"])
def test_TECH_j_kreski_a_slad(okres, szer):
    """TECH (j): ślad 5 wierszy przez pasmo na > w_max kolumnach → ślad; kreska przy pionowej kresce krzywej i kreski izolowane →
    nie ślad; wybor_serii_B po pionowej kresce wybiera plateau, nie kreskę; w kolumnie śladu wybiera ślad (reguła K08.3b: brak)."""
    from arcflash import k08_3 as K
    f = 600.0 / 350.0
    h, w = math.ceil(2 * f) + 1, math.ceil(5 * f) + 1
    wd, okr = round(szer * f), round(okres * f)
    m = np.zeros((60, 170), bool)
    pas = (28, 31)
    m[27:32, 0:40] = True                                   # ślad przy zerze (5 wierszy), kreski w jego wierszach
    m[5:56, 60:69] = True                                   # pionowa kreska krzywej
    m[27:32, 69:69 + wd] = True                             # kreska przylegająca (5 wierszy w renderze)
    m[50:56, 69:130] = True                                 # plateau za przejściem
    iso = list(range(90, 160 - wd, okr))
    for c in iso:
        m[28:31, c:c + wd] = True                           # kreski izolowane (3 wiersze)
    slad, dl = K.slad_zera_B(m, pas, h, w)
    assert all((27, 31) in slad.get(j, ()) for j in range(40)), "ślad zgubiony"
    assert not any(j in slad for j in range(69, 69 + wd)), "kreska przy pionowej kresce uznana za ślad"
    assert not any(j in slad for c in iso for j in range(c, c + wd)), "kreska izolowana uznana za ślad"
    assert sorted(dl) == sorted([40, wd] + [wd] * len(iso)), dl
    s69 = K._pasma(m[:, 69])
    assert K.wybor_serii_B(s69, 30.5, pas, h, slad.get(69, ())) == (53.0, 6)
    assert K.wybor_serii_B(s69, 30.5, None, h) == (29.5, 5)                # bez pasma: kreska (błąd K08.3)
    assert K.wybor_serii_B([(27, 31)], 29.5, pas, h, slad.get(10, ())) == (29.5, 5)
    assert K.wybor_serii_B([(27, 31)], 29.5, pas, h) is None               # reguła K08.3b gubi ślad


# ======================= TECH (k): pełne okno =======================
def test_TECH_k_pelne_okno():
    from arcflash import k08_3d as KD
    A_U = {"t": np.linspace(-0.032, 0.14036, 700)}
    A_I = {"t": np.linspace(-0.032, 0.140108, 700)}
    B = {"t": np.linspace(-0.032, 0.1405, 1200)}
    ok = KD.pelne_okno(A_U, A_I, B, B)
    assert ok["status"] == "PASS" and abs(ok["T_s"] - 0.1401) <= 1e-12 and ok["n_rekordu"] == 14011
    kr = KD.pelne_okno(A_U, A_I, B, {"t": np.linspace(-0.0005, 0.10097, 700)})
    assert kr["status"] == "FAIL" and abs(kr["T_s"] - 0.10097) <= 1e-12
    po = KD.pelne_okno(A_U, A_I, B, {"t": np.linspace(0.001, 0.1405, 1200)})
    assert po["status"] == "FAIL"
