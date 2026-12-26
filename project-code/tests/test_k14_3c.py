"""K14.3d (C2d): film końcowy V3 (moduł K14.3c zmieniony w miejscu). Kryteria: raporty/K14_3d_specyfikacja.md (S1–S16, K0–K19,
X1–X23, T48-P, listy T17/T48 §8; uzupełnienie raporty/K14_3d_spec_zmiany_przed_odbiorem.md) i spec. C2c tam, gdzie C2d nie zmienia.
Odczyt niezależny: test sam parsuje internalField, cellZones i postProcessing, liczy SHA, skale S1, kąt klapy z punktów potoku, ugięcie
z węzła, A1–A4 z pól (własny parser), liczby plansz z plików źródłowych i PDF NIST (własny odczyt słów PyMuPDF), napisy z reguły
§4/§6 (teksty angielskie wpisane w test), dekoduje MP4 (ffmpeg Windows, rgb24) i porównuje z klatkami bazowymi poza pasem napisu,
parsuje VTU/PVD/PVSM jako XML. Funkcje modułu wywołuje tylko przypadek rozdzielający K5b (jak C2c) i K19 (spec. §9: dwa wywołania
przygotuj_case). Test P (R27.2): bez --k143c-run-dir świeży run(dev=True, test=True) (okno 0,049–0,051 s, wszystkie ujęcia, plansze
0,2 s), z opcją zapisany przebieg (pełny film)."""
import csv
import hashlib
import json
import math
import re
import subprocess
import tarfile
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
R_POLA = RUNS / "K14.3a-20261217T134353-8084ebee"
R_IDX = RUNS / "K14.2-20261217T101945-0426911c"
R_K153B = RUNS / "K15.3b-20261215T141402-1e058d57"
R_K154A = RUNS / "K15.4a-20261216T114509-f732f38d"
R_K154B = RUNS / "K15.4b-20261216T142607-d2219541"
R_K155B = RUNS / "K15.5b-20261217T105520-882a1a83"
R_K143C_C2C = RUNS / "K14.3c-20261218T073925-63272b71"   # odebrany przebieg C2c (tekst dopisku statusów, tabela §6 statusy_sufiks)
CASE = R_POLA / "cfd/P1/case"
KONF = ROOT / "inputs/przypadki/V3-DEMO/film_C2d.json"
TEKSTY = ROOT / "inputs/przypadki/V3-DEMO/teksty_EN_C2d.json"
TOL_T, N_LUT, POW, PAS, H_PL = 1e-9, 256, 20.0, 30, 1050
STREFY = ("przedzial_luku", "przedzial_wylacznika", "otoczenie")
X_OCZ = {"X1": ("E_BRAK_CHWILI", "blokada"), "X2": ("E_SLAD", "odmowa"), "X3": ("E_MESH_ID", "blokada"),
         "X4": ("E_ZEGAR", "blokada"), "X5": ("E_RUN_ID", "odmowa"), "X6": ("E_WARTOSC", "blokada"), "X7": ("E_KLAPA", "odmowa"),
         "X8": ("E_SKALA", "odmowa"), "X9": ("E_POLE", "odmowa"), "X10": ("E_SHA", "plansza"), "X11": ("E_ETYKIETA", "odmowa"),
         "X12": ("E_PANEL", "odmowa"), "X13": ("E_KONFIG", "odmowa"), "X14": ("E_KONFIG", "odmowa"), "X15": ("E_MP4", None),
         "X16": ("E_MP4_TRESC", None), "X17": ("E_EKSPORT", None), "X18": ("E_WARTOSC", "odmowa"), "X19": ("E_MP4_TRESC", None),
         "X20": ("E_WARTOSC", "plansza"), "X21": ("E_ETYKIETA", "odmowa"), "X22": ("E_ETYKIETA", "odmowa"),
         "X23": ("E_ETYKIETA", "odmowa")}                                                                   # spec. §9–§10
T17 = {"K1", "K2", "K3", "K4", "K5", "K5b", "K11", "K6", "K7", "K16", "K8", "K10", "K12", "K17", "K18"}      # spec. §8
T48 = {"K1", "K2", "K3", "K4", "K6", "K5", "K11", "K13", "K14", "K15", "K9", "X", "T48_P", "K19"}           # spec. §8
FILMY = {"combined": "arc_flash_combined.mp4", "temperature": "arc_flash_temperature.mp4", "pressure": "arc_flash_pressure.mp4"}
UJ = {"combined": ["przekroj", "ukos", "gora"], "temperature": ["przekroj", "ukos"], "pressure": ["przekroj", "gora"]}   # spec. §4
WF = {("combined", "przekroj"): ("T", "dp", "U"), ("combined", "ukos"): ("T_ukos", "dp_ukos"), ("combined", "gora"): ("T_gora", "dp_gora"),
      ("temperature", "przekroj"): ("T_duzy",), ("temperature", "ukos"): ("T_ukos",), ("pressure", "przekroj"): ("dp_duzy",),
      ("pressure", "gora"): ("dp_gora",)}                                                                  # spec. §4 tabela widoków
UJ_WIDOKU = {"T": "przekroj", "dp": "przekroj", "U": "przekroj", "T_duzy": "przekroj", "dp_duzy": "przekroj", "T_ukos": "ukos",
             "dp_ukos": "ukos", "T_gora": "gora", "dp_gora": "gora"}
PRZEKROJE = {"przekroj": ["x"], "ukos": ["x", "z"], "gora": ["z"]}                                       # spec. §4 „co widać”
POLE_WIDOKU = {"T": "T", "T_duzy": "T", "T_ukos": "T", "T_gora": "T", "dp": "dp_kPa", "dp_duzy": "dp_kPa", "dp_ukos": "dp_kPa",
               "dp_gora": "dp_kPa", "U": "magU"}
SKALA_WIDOKU = {"T": "T", "dp_kPa": "dp_kPa", "magU": "U"}
TEMPO = "pace: 1 ms of the event = 5 frames = 0.167 s of video (slow-motion 166.7×); fields every 1 ms, no interpolation"   # §6
TYTULY = ("Calibration: what the model was tuned on", "Check on other data: Tanaka et al. 2008, test E3",
          "The V3 scenario: what it is based on", "Is it credible? What this demo can and cannot claim")
# spec. §3: SHA-256 plików plansz (początek…koniec, jak w tabeli spec.)
SHA_SPEC = {"runs/K07.2-20261213T211533-0b1d495d/results.json": ("876f5620", "4171"),
            "runs/K07.2-20261213T211533-0b1d495d/cal/kandydaci/cal-C005-20261213T213004363493-470361fc-b6e0/seria_S5.csv": ("8e97b193", "c895"),
            "runs/K01.8-20261211T100406-61b5eb1b/kanaly/LI-E1-dp14-calc_A.csv": ("55859509", "526a"),
            "runs/K08.1-20261213T225537-035d5a14/results.json": ("4ab88660", "11f9"),
            "runs/K08.4-20261214T183129-aa3cd982/results.json": ("736a85b8", "c0b"),
            "runs/K08.4-20261214T183129-aa3cd982/kanaly/TANAKA-E3-dPRE_A.csv": ("62756e00", "fea8"),   # spec. §3 po U6
            "runs/K08.4p-20261214T170758-1889b731/seria_S_E3.csv": ("bf00870c", "dccde"),
            "runs/K08.3d-20261214T103458-fac60042/results.json": ("a037561b", "6697"),
            "inputs/przypadki/V3-DEMO/cfd_B3.json": ("38712c98", "bd55"),
            "zrodla/karty_V3/DEMO-V3.json": ("1871fb9a", "2de7"),
            "inputs/S08/NIST.TN.2188.pdf": ("a7f04b4d", "efae"),
            "raporty/K15_3b_problem_portu/eH_kierunek.json": ("fbdbd98c", "71a5"),
            "runs/K15.4a-20261216T114509-f732f38d/results.json": ("267c59c8", "54ab"),
            "raporty/K14_3c_pochodzenie/wiarygodnosc_V3_synteza.md": ("cad50eed", "0f73")}
KRZYWE = {1: ("runs/K01.8-20261211T100406-61b5eb1b/kanaly/LI-E1-dp14-calc_A.csv",
              "runs/K07.2-20261213T211533-0b1d495d/cal/kandydaci/cal-C005-20261213T213004363493-470361fc-b6e0/seria_S5.csv"),
          2: ("runs/K08.4-20261214T183129-aa3cd982/kanaly/TANAKA-E3-dPRE_A.csv", "runs/K08.4p-20261214T170758-1889b731/seria_S_E3.csv")}
PL_LITERY = set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")
PL_RDZENIE = ("_luk", "_wyl", "otoczeni", "przedzia", "klap", "sond", "brak ", "zapis", "chwil", "skal", "poza ", "ugięci", "ugieci",
              "średni", "sredni", "źródł", "zrodl", "nowy ", "oraz", "wykres", "ciśnieni", "cisnieni", "pole ", "pola ")   # spec. §7 K10


def J(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(p, sep=","):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=sep))


def pole(p):
    """internalField: uniform albo nonuniform List<scalar|vector> (własny parser testu)."""
    s = Path(p).read_text(encoding="utf-8", errors="replace")
    i = s.index("internalField")
    if "nonuniform" not in s[i:i + 80]:
        v = s[i:s.index(";", i)].split("uniform", 1)[1].strip().strip("()").split()
        return np.array([float(x) for x in v])
    j = s.index("(", s.index(">", i))
    n = int(s[s.index(">", i) + 1:j].split()[0])
    k = s.index("\n)", j)
    a = np.array(s[j + 1:k].replace("(", " ").replace(")", " ").split(), dtype=float)
    return a.reshape(n, -1) if a.size != n else a


def ms(t):
    return f"{t * 1e3:.1f}"


def bez_bialych(s):
    return "".join(str(s).split())


def strefy_testu():
    s = (CASE / "constant/polyMesh/cellZones").read_text(encoding="utf-8")
    return {m.group(1): np.array(m.group(3).split(), dtype=int)
            for m in re.finditer(r"(\w+)\s*\{\s*type\s+cellZone;\s*cellLabels\s+List<label>\s*(\d+)\s*\(([^)]*)\)", s)}


@pytest.fixture(scope="module")
def R(k143c_run):
    out, res = k143c_run
    return out, res, rows(out / "indeks_klatek.csv")


@pytest.fixture(scope="module")
def PP():
    """postProcessing K14.3a: {funkcja: {t: {kolumna: wartość}}} (katalogi restartu scalone, późniejszy nadpisuje)."""
    d = {}
    with tarfile.open(CASE / "postProcessing.tar.gz", mode="r:gz") as tf:
        ms_ = sorted((m for m in tf.getmembers() if m.isfile() and m.name.endswith(".dat")), key=lambda m: float(m.name.split("/")[2]))
        for m in ms_:
            fn = m.name.split("/")[1]
            if not (fn.endswith("_sr") or fn.endswith("_max") or fn == "panel"):
                continue
            L = tf.extractfile(m).read().decode("utf-8").splitlines()
            h = [x for x in L if x.startswith("#")][-1].lstrip("#").split()
            for ln in L:
                if ln.strip() and not ln.startswith("#"):
                    v = ln.split()
                    d.setdefault(fn, {})[float(v[0])] = {h[i]: float(v[i]) for i in range(1, len(h))}
    return d


def _pp(PP, fn, kol, t):
    k = [x for x in PP[fn] if abs(x - t) <= TOL_T]
    return PP[fn][k[0]][kol] if len(k) == 1 else None


def _pola(I):
    """Chwile z polami (bez planszy i luk), kolejność indeksu, z katalogiem renderu (jeden wiersz na katalog)."""
    seen, out = set(), []
    for r in I:
        if r["rodzaj"] == "pola" and r["katalog"] not in seen:
            seen.add(r["katalog"])
            out.append(r)
    return out


def _sync():
    return list(csv.DictReader((R_IDX / "synchronizacja.csv").read_text(encoding="utf-8").splitlines()[1:]))


def _filmy(res):
    return list(res["tempo"]["n_klatek"])


# ---------------- K1–K4 ----------------
def test_K1_slad_kazda_chwila(R):
    out, res, I = R
    sl = {r["chwila"]: r for r in rows(R_POLA / "scena/klatki_pol.csv")}
    ts_idx = {float(r["t_s"]) for r in _sync()}
    P = _pola(I)
    assert P
    for r in P:
        w = sl[r["chwila"]]
        assert float(w["t_s"]) == float(r["t_s"]) and w["run_id"] == R_POLA.name
        for f in "pTU":
            assert sha(R_POLA / w[f"plik_{f}"]) == w[f"sha256_{f}"] == r[f"sha256_{f}"], (r["chwila"], f)
        assert any(abs(t - float(r["t_s"])) <= TOL_T for t in ts_idx), r["chwila"]
    for r in I:   # każda klatka wideo ma ślad: chwila pól z SHA, luka z kodem albo plansza
        assert (r["rodzaj"] == "pola" and r["sha256_p"]) or (r["rodzaj"] == "luka" and "E_BRAK_CHWILI" in r["blokady"]) \
            or r["rodzaj"] == "plansza", r["nr"]
    for r in I:   # wiersze pól każdego ujęcia mają tę samą chwilę i SHA śladu co jej katalog renderu
        if r["rodzaj"] == "pola":
            w = sl[r["chwila"]]
            assert all(r[f"sha256_{f}"] == w[f"sha256_{f}"] for f in "pTU"), (r["film"], r["ujecie"], r["nr"])
    assert all(v["K1"] == "PASS" for v in res["kontrole"]["chwile"].values())


def test_K2_K3_K4(R):
    out, res, I = R
    K = res["kontrole"]
    Ix = J(R_IDX / "indeks.json")
    mc = J(R_POLA / "results.json")["przypadek"]["mesh_id_B3"]
    mf = J(R_K154A / "scena/indeks.json")["mesh_id"]
    assert all(v["mesh_id_z_plikow"] == (mf if k in ("PANEL_U", "SILY") else mc) for k, v in Ix["widoki"].items())
    assert K["sc"]["mesh_cfd"] == mc and K["sc"]["mesh_fea"] == mf and not K["K2"]["cfd"] and not K["K2"]["fea"]
    L = (R_POLA / "cfd/P1/ksiega.csv").read_text(encoding="utf-8").splitlines()
    h = L[0].split(",")
    zn = next(float(x.split(",")[h.index("t_od")]) for x in L[1:] if float(x.split(",")[h.index("Q_J")]) > 0)
    assert zn == Ix["zegar"]["znacznik_s"] == K["K3"]["znacznik_ksiegi_s"] and not K["K3"]["bledy"]
    idx = {}
    for x in (RUNS / "INDEX.jsonl").read_text(encoding="utf-8").splitlines():
        if x.strip():
            d = json.loads(x)
            idx.setdefault(d.get("run_id"), []).append(d)
    assert "plansze" not in K["K4"]   # plansze C2b wypadają z filmu (spec. §1)
    for rola, v in K["K4"].items():
        assert v["bledy"] == [] and v["run_id"] in idx, rola
        assert str(idx[v["run_id"]][-1].get("status", "")).startswith("ODEBRANY"), rola
    # przebiegi plansz (spec. §3): odebrane w INDEX, ta sama lista co pliki §3
    pl = {p.split("/")[1] for p in SHA_SPEC if p.startswith("runs/")}
    assert set(res["przebiegi_wejscia"]["plansze"]) == pl
    for rid in pl:
        assert rid in idx and str(idx[rid][-1].get("status", "")).startswith("ODEBRANY"), rid


# ---------------- S1, K7, K16, K8 (kamera, reprezentacje) ----------------
def _zaokr(lo, hi, jl, jh, log):
    a, b = math.floor(lo / jl) * jl, math.ceil(hi / jh) * jh
    f = math.log10 if log else (lambda x: x)
    while True:
        w = (f(b) - f(a)) / N_LUT
        ch = False
        if f(lo) - f(a) <= w:
            a, ch = a - jl, True
        if f(b) - f(hi) <= w:
            b, ch = b + jh, True
        if not ch:
            return [a, b]


def test_S1_K7_K16_K8_skale_kamery_kazdej_klatki(R):
    out, res, I = R
    p0 = J(ROOT / "inputs/przypadki/V3-DEMO/cfd_B3.json")["fluid"]["initial_p_abs_Pa"]
    T, D, U = [np.inf, -np.inf], [np.inf, -np.inf], 0.0
    ch = [r["chwila"] for r in rows(R_POLA / "scena/klatki_pol.csv")]
    assert len(ch) == 101 and ch[0] == "0"
    for c in ch:
        t, p, u = pole(CASE / c / "T"), pole(CASE / c / "p"), pole(CASE / c / "U")
        T = [min(T[0], t.min()), max(T[1], t.max())]
        D = [min(D[0], (p - p0).min() / 1e3), max(D[1], (p - p0).max() / 1e3)]
        U = max(U, float(np.linalg.norm(np.atleast_2d(u), axis=1).max()))
    S1 = {"T": _zaokr(T[0], T[1], 10, 1000, True), "dp_kPa": _zaokr(D[0], D[1], 1, 1, False), "U": [0.0, _zaokr(0.0, U, 10, 10, False)[1]]}
    sk = res["kontrole"]["plan"]["skale"]
    assert all(sk[k] == S1[k] for k in S1)
    wid = res["kontrole"]["plan"]["widoki"]
    assert set(wid) == set(UJ_WIDOKU)   # 9 widoków: przekrój (3 + 2 duże), ukos (2), góra (2) — spec. §4
    assert set(res["tempo"]["n_klatek"]) == set(FILMY)
    kam = J(KONF)["kamery"]
    for r in _pola(I):
        od = J(out / r["render"] / "odczyt.json")
        for n in wid:
            w = od[f"widok_{n}"]
            pl = POLE_WIDOKU[n]
            assert w["zakres_lut"] == pytest.approx(S1[SKALA_WIDOKU[pl]], rel=1e-9), (r["chwila"], n)
            assert w["auto_skala"].strip("'\"") == "Never"
            assert w["barwa_ponizej"] == w["wartosci_ponizej"] and w["barwa_powyzej"] == w["wartosci_powyzej"], (r["chwila"], n)
            assert (out / r["render"] / f"widok_{n}.png").stat().st_size > 5000
            # [K8] czas renderu = t; zakres danych każdej reprezentacji = przekrój chwili (float32); kamera = konfiguracja ujęcia
            assert all(w["czas_renderu"][k] == pytest.approx(float(r["t_s"]), abs=TOL_T) for k in ("ViewTime", "TimeKeeper", "AnimationTime"))
            u = UJ_WIDOKU[n]
            assert w["ujecie"] == u and w["przekroje"] == PRZEKROJE[u], (r["chwila"], n)
            assert [x["przekroj"] for x in w["reprezentacje"]] == PRZEKROJE[u], (r["chwila"], n)
            for x in w["reprezentacje"]:
                src = od if x["przekroj"] == "x" else od["przekroj_z"]
                assert [np.float32(v) for v in x["zakres"]] == [np.float32(src[f"{pl}_min"]), np.float32(src[f"{pl}_max"])], \
                    (r["chwila"], n, x["przekroj"])
            for k in ("pozycja", "cel", "gora"):
                assert np.max(np.abs(np.array(w["kamera"][k], dtype=float) - np.array(kam[u][k], dtype=float))) <= 1e-9, (n, k)
            assert abs(float(w["kamera"]["skala"]) - float(kam[u]["skala"])) <= 1e-9, n
        # przekrój z = wysokość środka strefy łuku (spec. §4): komórki przekroju z istnieją w każdej chwili
        assert od["przekroj_z"]["n_komorek"] > 500, r["chwila"]
    # [K8] przekrój z niezależnie (recenzja T3): wejście potoku = środek strefy źródła z cfd_B3.json, normalna +z; T_min/T_max
    # odczytu przekroju z (float32) są wartościami pola tej chwili w komórkach o |Cz − z₀| ≤ 0,1 m (parser testu)
    z0 = J(ROOT / "inputs/przypadki/V3-DEMO/cfd_B3.json")["strefa_zrodla"]["srodek_m"][2]
    assert z0 == pytest.approx(1.143, abs=1e-12)
    Cz = pole(CASE / "0/Cz")
    n_kom = pole(CASE / "0/V").size
    Cz = np.broadcast_to(Cz, (n_kom,))
    blisko = np.abs(Cz - z0) <= 0.1
    for kat in sorted({r["render"] for r in _pola(I)}):
        we = J(out / "render/wejscie.json")
        assert we["przekroj_z"]["origin"][2] == z0 and we["przekroj_z"]["normal"] == [0, 0, 1]
        od = J(out / kat / "odczyt.json")
        chw = next(r["chwila"] for r in _pola(I) if r["render"] == kat)
        t32 = np.broadcast_to(pole(CASE / chw / "T"), (n_kom,)).astype(np.float32)
        for k in ("T_min", "T_max"):
            trafione = t32 == np.float32(od["przekroj_z"][k])
            assert trafione.any() and (trafione & blisko).any(), (kat, k, od["przekroj_z"][k])


# ---------------- K8 (pola), K5b ----------------
def test_K8_K5b_pola_i_maksima(R, PP, monkeypatch):
    out, res, I = R
    V = pole(CASE / "0/V")
    st = strefy_testu()
    assert sum(st[z].size for z in STREFY) == V.size
    karta = J(ROOT / "inputs/przypadki/V3-DEMO/cfd_B3.json")["fluid"]
    pocz = {"p": karta["initial_p_abs_Pa"], "T": karta["initial_T_K"]}
    for r in _pola(I):
        c, t = r["chwila"], float(r["t_s"])
        z = np.load(out / r["render"] / "pv_pola.npz")
        for f in "pTU":
            a = pole(CASE / c / f)
            b = np.asarray(z[f])
            if a.size in (1, 3):   # pole jednorodne (t = 0)
                a = np.broadcast_to(a, b.shape)
            assert np.array_equal(b.astype(np.float32), a.reshape(b.shape).astype(np.float32)), (c, f)
        for f, kmax, ksr in (("p", "max(p)", "volAverage(p)"), ("T", "max(T)", "volAverage(T)")):
            a = pole(CASE / c / f)
            a = np.broadcast_to(a, V.shape) if a.size == 1 else a
            for zn in STREFY:
                i = st[zn]
                y = _pp(PP, f"{zn}_max", kmax, t)
                y = pocz[f] if y is None and t == 0.0 else y
                assert abs(float(a[i].max()) - y) <= 1e-10 * abs(y), (c, zn, kmax)
                y = _pp(PP, f"{zn}_sr", ksr, t)
                y = pocz[f] if y is None and t == 0.0 else y
                assert abs(float((a[i] * V[i]).sum() / V[i].sum()) - y) <= 1e-10 * abs(y), (c, zn, ksr)
        kc = res["kontrole"]["chwile"][r["katalog"]]
        assert not kc["K8"]["bledy"] and not kc["K5b"]["bledy"]
    # Przypadek rozdzielający K5b (jak C2c): funkcja kontroli modułu na polu 0,05 s z T × 2 w komórce maksimum przedziału
    # wyłącznika → dokładnie E_WARTOSC „przedzial_wylacznika|max(T)”; pole bez zmiany → brak błędów.
    from arcflash import k14_3c as M
    ch = "0.05"
    ppm = M.B.postprocessing(CASE, [f"{zn}_max" for zn in STREFY])
    K = M.kontrola_maksimow(CASE, ch, ppm, st, V.size, pocz)
    assert K["bledy"] == [] and len(K["maksima"]) == 2 * len(STREFY)
    iz = st["przedzial_wylacznika"]
    i = int(iz[int(np.argmax(pole(CASE / ch / "T")[iz]))])
    czytaj = M.A.internal

    def internal_x(p):
        a = czytaj(p)
        if Path(p) == CASE / ch / "T":
            a = np.array(a, dtype=float)
            a[i] *= 2.0
        return a
    monkeypatch.setattr(M.A, "internal", internal_x)
    K = M.kontrola_maksimow(CASE, ch, ppm, st, V.size, pocz)
    assert [(b["kod"], b["kontrola"]) for b in K["bledy"]] == [("E_WARTOSC", "przedzial_wylacznika|max(T)")]


# ---------------- K6, K12 ----------------
def test_K6_klapa_kazda_chwila(R):
    out, res, I = R
    demo = J(ROOT / "zrodla/karty_V3/DEMO-V3.json")["pola"]["klapa"]["wartosc"]
    S = _sync()
    for r in _pola(I):
        k = J(out / r["render"] / "odczyt.json")["klapa"]
        v = np.array(k["point2"]) - np.array(k["origin"])
        kat = math.degrees(math.atan2(v[2], v[1]))
        assert np.allclose(k["origin"], demo["os_zawiasu"]["punkt_m"], atol=1e-6)
        assert np.allclose(np.array(k["point1"]) - np.array(k["origin"]), np.array(demo["os_zawiasu"]["kierunek"]) * demo["b_m"], atol=1e-6)
        assert np.linalg.norm(v) == pytest.approx(demo["L_m"], rel=1e-9)
        th = [float(x["wartosc"]) for x in S if x["widok"] == "KLAPA" and abs(float(x["t_s"]) - float(r["t_s"])) <= TOL_T]
        assert len(th) == 1 and abs(kat - math.degrees(th[0])) <= 0.5, r["chwila"]


def test_K12_panel_kazda_chwila(R):
    out, res, I = R
    pu = rows(R_K154A / "przebieg_u.csv")
    tu = [float(x["t_s"]) for x in pu]
    sk = max(float(x["u_c_m"]) for x in pu) - min(float(x["u_c_m"]) for x in pu)
    n = 0
    for r in _pola(I):
        od = J(out / r["render"] / "odczyt.json")
        t = float(r["t_s"])
        j = [i for i, x in enumerate(tu) if abs(x - t) <= TOL_T]
        if t == 0.0:   # S6: brak VTU w t = 0 → bez linii panelu, bez uzupełniania
            assert "panel" not in od and not j and res["kontrole"]["dane_chwil"][r["katalog"]]["u_c_mm"] is None
            continue
        p = od["panel"]
        assert p["skala_uzyta"] == POW and len(j) == 1
        u = (p["xyz_po_warp"][1] - p["xyz_wezla"][1]) / POW
        assert abs(u - float(pu[j[0]]["u_c_m"])) <= 1e-3 * sk, r["chwila"]
        n += 1
    assert n >= 1


# ---------------- K5, K11 ----------------
def test_K5_K11_kursory_i_dane(R, PP):
    out, res, I = R
    p0 = J(ROOT / "inputs/przypadki/V3-DEMO/cfd_B3.json")["fluid"]["initial_p_abs_Pa"]
    D = {}
    for r in rows(out / "wykresy_dane.csv"):
        D.setdefault(r["seria"], []).append((float(r["t_s"]), float(r["wartosc"])))
    assert res["kontrole"]["K11"]["n_punktow"] == sum(len(v) for v in D.values())
    skala = {k: max(v for _, v in s) - min(v for _, v in s) for k, s in D.items()}
    pr = rows(R_POLA / "scena/przebiegi.csv")
    kl = rows(R_POLA / "scena/klapa.csv")
    kol_p = {"p̄ przedziału łuku": "p_przedzial_luku_Pa", "p̄ przedziału wyłącznika": "p_przedzial_wylacznika_Pa",
             "p̄ otoczenia": "p_otoczenie_Pa", "p̄ panelu": "p_panel_Pa", "sonda S1_wyl": "S1_wyl_Pa", "sonda S2_luk": "S2_luk_Pa",
             "sonda S3_panel": "S3_panel_Pa", "sonda S4_otoczenie": "S4_otoczenie_Pa"}
    V = pole(CASE / "0/V")
    st = strefy_testu()
    tsr = {"T̄ łuk": "przedzial_luku", "T̄ wyłącznik": "przedzial_wylacznika", "T̄ otoczenie": "otoczenie"}
    th0 = math.degrees(J(ROOT / "inputs/przypadki/V3-DEMO/zawias_B3.json")["theta0_rad"])
    pu = rows(R_K154A / "przebieg_u.csv")
    sl = {round(float(r["t_s"]) * 1e9): r["chwila"] for r in rows(R_POLA / "scena/klatki_pol.csv")}
    Tch = {}
    n_por = {}
    mx = {"Δp_max łuk": ("przedzial_luku_max", "max(p)", 1), "Δp_max wyłącznik": ("przedzial_wylacznika_max", "max(p)", 1),
          "Δp_max otoczenie": ("otoczenie_max", "max(p)", 1), "T_max łuk": ("przedzial_luku_max", "max(T)", 0),
          "T_max wyłącznik": ("przedzial_wylacznika_max", "max(T)", 0), "T_max otoczenie": ("otoczenie_max", "max(T)", 0)}
    K = rows(out / "kursory.csv")
    assert K and {(r["film"], r["ujecie"]) for r in K} == {(f, u) for f in _filmy(res) for u in UJ[f]}
    for r in K:
        t = float(r["t_s"])
        y = None if r["kursor"] == "None" else float(r["kursor"])
        yn = None if r["kursor_narysowany_y"] == "None" else float(r["kursor_narysowany_y"])
        assert float(r["kursor_narysowany_x_ms"]) == t * 1e3, r
        assert yn == y, r   # kursor narysowany = kursor chwili (dokładnie)
        s = r["seria"]
        if y is None:   # brak kursora tylko wtedy, gdy dane wykresu nie mają próbki w t
            assert not any(abs(tt - t) <= TOL_T for tt, _ in D.get(s, [])), r
            continue
        n_por[s] = n_por.get(s, 0) + 1
        if s in kol_p:
            w = [float(x[kol_p[s]]) for x in pr if abs(float(x["t_s"]) - t) <= TOL_T]
            assert len(w) == 1 and abs(y - (w[0] - p0) / 1e3) <= 1e-3 * skala[s], r
        elif s == "θ klapy":
            w = [float(x["theta_rad"]) for x in kl if abs(float(x["t_s"]) - t) <= TOL_T]
            if not w and t == 0.0:   # klapa.csv od 0,2 ms
                assert abs(y - th0) <= 0.5, r
            else:
                assert len(w) == 1 and abs(y - math.degrees(w[0])) <= 0.5, r
        elif s in tsr:
            c = sl[round(t * 1e9)]
            if c not in Tch:
                a = pole(CASE / c / "T")
                Tch[c] = np.broadcast_to(a, V.shape) if a.size == 1 else a
            i = st[tsr[s]]
            assert abs(y - float((Tch[c][i] * V[i]).sum() / V[i].sum())) <= 1e-3 * skala[s], r
        elif s == "u_c środka panelu":
            w = [float(x["u_c_m"]) * 1e3 for x in pu if abs(float(x["t_s"]) - t) <= TOL_T]
            if not w and t == 0.0:
                assert abs(y) <= 1e-3 * skala[s], r
            else:
                assert len(w) == 1 and abs(y - w[0]) <= 1e-3 * skala[s], r
        elif s in mx:
            fn, kol, dp = mx[s]
            v = _pp(PP, fn, kol, t)
            assert v is not None, r
            assert y == pytest.approx((v - p0) / 1e3 if dp else v, rel=1e-12), r
        else:
            raise AssertionError(f"seria bez drugiego źródła w teście: {s}")
        if s in D:   # wartość kursora = punkt serii z danych wykresu w t chwili
            w = [v for tt, v in D[s] if abs(tt - t) <= TOL_T]
            assert len(w) == 1 and w[0] == pytest.approx(y, rel=1e-12, abs=1e-15), r
    # kompletność: każdy film × ujęcie × chwila pól ma ten sam zestaw serii filmu; każda seria danych wykresu porównana
    ch_pola = {float(r["t_s"]) for r in _pola(I)}
    for f in _filmy(res):
        zs = {}
        for r in K:
            if r["film"] == f:
                zs.setdefault((r["ujecie"], float(r["t_s"])), set()).add(r["seria"])
        assert set(zs) == {(u, t) for u in UJ[f] for t in ch_pola} and len({frozenset(v) for v in zs.values()}) == 1, f
    assert set(D) <= set(n_por), set(D) - set(n_por)
    assert all(not v["K5"]["bledy"] for v in res["kontrole"]["chwile"].values()) and not res["kontrole"]["K11"]["bledy"]


# ---------------- K13: sekwencja z planszami i ujęciami, napisy (reguła §4/§6 odtworzona w teście) ----------------
def test_K13_sekwencja_napisy(R):
    out, res, I = R
    tp = res["tempo"]
    k_f, fps = tp["klatek_na_chwile"], tp["fps"]
    assert (k_f, fps) == (5, 30) and tp["dt_zapisu_s"] == pytest.approx(0.001, abs=1e-12)
    assert tp["napis"] == TEMPO
    test = res["test"]
    t_od, t_do = (0.049, 0.051) if test else (0.0, 0.1)
    n_ch = int(round((t_do - t_od) / 0.001)) + 1
    n_pl = int(round((0.2 if test else J(KONF)["plansze_poczatkowe_s"]) * fps))
    assert J(KONF)["ujecia"] == UJ and J(KONF)["plansze_poczatkowe_s"] == 8.0
    sl = {round(float(r["t_s"]) * 1e9): r for r in rows(R_POLA / "scena/klatki_pol.csv")}
    for f in FILMY:
        W = [r for r in I if r["film"] == f]
        assert [int(r["nr"]) for r in W] == list(range(len(W)))
        n0 = 4 * n_pl if f == "combined" else 0
        assert len(W) == n0 + len(UJ[f]) * n_ch * k_f == tp["n_klatek"][f], f
        assert tp["czas_s"][f] == pytest.approx(len(W) / fps, rel=1e-12)
        if f == "combined":   # S12′: 4 plansze na początku, poza osią czasu
            for k in range(1, 5):
                psha = sha(out / "plansze" / f"plansza_{k}.png")
                for r in W[(k - 1) * n_pl:k * n_pl]:
                    assert r["rodzaj"] == "plansza" and r["katalog"] == f"plansza_{k}" and r["ujecie"] == "", r["nr"]
                    assert r["klatka_bazowa"] == f"klatki/combined/plansza_{k}.png"
                    assert r["napis"] == (f"static board {k}/4: {TYTULY[k - 1]}; outside the film time axis; plansza_{k}.png, "
                                          f"SHA {psha[:16]}… | {TEMPO}"), r["nr"]
        for ui, u in enumerate(UJ[f]):
            for j in range(n_ch):
                t = t_od + j * 0.001
                g = W[n0 + (ui * n_ch + j) * k_f:n0 + (ui * n_ch + j + 1) * k_f]
                w = sl[round(t * 1e9)]
                for i, r in enumerate(g, 1):
                    assert r["rodzaj"] == "pola" and r["ujecie"] == u and r["chwila"] == w["chwila"] and float(r["t_s"]) == float(w["t_s"]), \
                        (f, u, j)
                    assert int(r["i_w_chwili"]) == i and int(r["nowy_zapis"]) == (i == 1)
                    assert r["klatka_bazowa"] == f"klatki/{f}/{u}/k_{r['katalog']}.png"
                    ocz = f"new field record (frame 1/{k_f})" if i == 1 else \
                        f"no new record — repeated record t = {ms(float(w['t_s']))} ms (frame {i}/{k_f})"
                    assert r["napis"] == f"{ocz} | {TEMPO}", (f, u, r["nr"])
    # nagłówki klatek: chwila po angielsku, ujęcie w nagłówku (S13), każda (film, ujęcie, chwila)
    N = res["kontrole"]["naglowki"]
    kat = {r["katalog"]: float(r["t_s"]) for r in _pola(I)}
    assert set(N) == {f"{f}|{u}|{k}" for f in FILMY for u in UJ[f] for k in kat}
    for key, h in N.items():
        f, u, k = key.split("|")
        assert f"| t = {ms(kat[k])} ms after ignition |" in h, key
    # druga linia nagłówka (teksty figur): film i ujęcie (camera) — jedna kamera na ujęcie, trzy różne
    kam_txt = {}
    for key, tx in J(out / "teksty_figur.json").items():
        f, u = key.split("|")
        h2 = [s for s in tx if s.startswith("fields: ") and f"film: {out.name} ({f})" in s and "| camera: " in s]
        assert h2, key
        kam_txt.setdefault(u, set()).update(s.split("| camera: ")[1] for s in h2)
    assert all(len(v) == 1 for v in kam_txt.values()) and len({next(iter(v)) for v in kam_txt.values()}) == 3, kam_txt
    nu = J(TEKSTY)["nazwy"]["ujecia"]   # S13: opis kamery = tabela §6 dla właściwego ujęcia (recenzja T5)
    assert all(kam_txt[u] == {nu[u]} for u in kam_txt), kam_txt
    assert not res["kontrole"]["K13"]["bledy"]


# ---------------- K9: plansze (liczby z plików, krzywe, piksele) ----------------
def _nist_energie():
    """Energia łuku prób NIST z PDF: słowa strony (PyMuPDF words), „Arc energy” → pierwsza liczba po „MJ” (własny odczyt testu)."""
    import fitz
    doc = fitz.open(ROOT / "inputs/S08/NIST.TN.2188.pdf")
    out = {}
    for s in (236, 241, 246, 251):
        w = [x[4] for x in doc[s - 1].get_text("words")]
        i = next(i for i in range(len(w) - 1) if w[i] == "Arc" and w[i + 1] == "energy")
        j = w.index("MJ", i)
        out[s] = next(x for x in w[j + 1:] if re.fullmatch(r"\d+(?:[.,]\d+)?", x)).replace(",", ".")
    nm = "arc energy was not measured" in " ".join(doc[139].get_text().split()).lower()
    doc.close()
    return out, nm


def test_K9_plansze(R):
    out, res, I = R
    from PIL import Image
    K9 = res["kontrole"]["K9"]
    assert K9["zablokowane"] == [] and not K9["bledy"]
    lp = J(out / "plansze/liczby_plansz.json")
    for rel, (a, b) in SHA_SPEC.items():   # (a) SHA plików §3 = tabela spec. (liczone tu) = zapis przebiegu
        s = sha(ROOT / rel)
        assert s.startswith(a) and s.endswith(b), rel
        assert K9["zrodla"][rel]["sha256"] == s and K9["zrodla"][rel]["ok"], rel
        assert res["pliki_zrodel_sha256"][rel] == s, rel
    for n, v in lp["liczby"].items():   # każda liczba z plikiem i SHA tego pliku (wejście C3)
        if v["plik"] != "zastrzezenia.json":
            assert v["sha256"] == sha(ROOT / v["plik"]), n
    # liczby plansz z plików źródłowych (własny odczyt) → teksty w liczby_plansz.json i na figurach plansz
    TP = {int(k): bez_bialych(" ".join(v)) for k, v in J(out / "plansze/teksty_plansz.json").items()}
    L = lp["liczby"]
    k072 = J(RUNS / "K07.2-20261213T211533-0b1d495d/results.json")["wynik"]
    d081 = J(RUNS / "K08.1-20261213T225537-035d5a14/results.json")["wynik"]["strzaly"]["E1"]["decyzje"]
    w084 = J(RUNS / "K08.4-20261214T183129-aa3cd982/results.json")["wynik"]
    e3 = J(RUNS / "K08.3d-20261214T103458-fac60042/results.json")["kontrole"]["K8"]["E_J"]
    c = J(ROOT / "inputs/przypadki/V3-DEMO/cfd_B3.json")
    g = J(ROOT / "zrodla/karty_V3/DEMO-V3.json")["pola"]
    w15 = J(R_K154A / "results.json")["wyniki"]
    Z = J(out / "zastrzezenia.json")
    pc = lambda x: f"{x * 100:.2f}"
    E_J = c["scenariusz_mocy"]["P_W"] * (c["scenariusz_mocy"]["t_do_s"] - c["scenariusz_mocy"]["t_od_s"])
    ob = g["geometria.zewnetrzne_m"]["wartosc"]
    pz = g["przedzialy"]["wartosc"]["przedzial_luku"]
    Vl = ob[0] * (pz["y_do_m"] - pz["y_od_m"]) * ob[2]
    nist, nm = _nist_energie()
    assert nm and set(nist.values()) == {"21.0", "21.1", "49.38", "39.97"}
    En = {s: float(v) for s, v in nist.items()}
    ocz = {1: {"kp_CAL": f"{k072['kp_CAL']:.4f}", "e_pik_cal": pc(k072["e"]["pik_Pa"]), "e_imp_cal": pc(k072["e"]["impuls_Pa_s"]),
               "e_nrmse_cal": pc(k072["e"]["krzywa"]), "e_imp_li": pc(d081["impuls_Pa_s"]["e"]),
               "u_imp_li": pc(d081["impuls_Pa_s"]["U95_por"]), "w_imp_li": d081["impuls_Pa_s"]["werdykt"],
               "e_pik_li": pc(d081["pik_Pa"]["e"]), "u_pik_li": pc(d081["pik_Pa"]["U95_por"]), "w_pik_li": d081["pik_Pa"]["werdykt"]},
           2: {"e_pik_E3": pc(w084["decyzje"]["pik_Pa"]["e"]), "u_pik_E3": pc(w084["decyzje"]["pik_Pa"]["U95_por"]),
               "e_imp_E3": pc(w084["decyzje"]["impuls_Pa_s"]["e"]), "u_imp_E3": pc(w084["decyzje"]["impuls_Pa_s"]["U95_por"]),
               "e_nrmse_E3": pc(w084["decyzje"]["krzywa"]["e"]), "u_nrmse_E3": pc(w084["decyzje"]["krzywa"]["U95_por"]),
               "w_E3": w084["werdykt_strzalu"], "E_E3_kJ": f"{e3 / 1e3:.1f}", "run_K084p": w084["run_P"]},
           3: {"Lx": f"{ob[0]:g}", "Ly": f"{ob[1]:g}", "Lz": f"{ob[2]:g}", "L_in": f"{g['geometria.dlugosc_wybor']['wartosc']['zapis_zrodla_in']:g}",
               "E_kJ": f"{E_J / 1e3:g}", "V_luk": f"{Vl:.3f}", "EV": f"{E_J / 1e3 / Vl:.1f}",
               "EV_min": f"{c['zakres_sprawdzony_Bprim']['E_na_V_przedzialu_kJ_m3'][0]:g}",
               "EV_max": f"{c['zakres_sprawdzony_Bprim']['E_na_V_przedzialu_kJ_m3'][1]:g}"},
           4: {"E_MJ": f"{E_J / 1e6:g}", "E_NIST_min": min(nist.values(), key=float), "E_NIST_max": max(nist.values(), key=float),
               "r_min": f"{math.floor(min(En.values()) / (E_J / 1e6))}", "r_max": f"{math.floor(max(En.values()) / (E_J / 1e6))}",
               "u_max_mm": f"{w15['u_max_m'] * 1e3:.2f}", "t_u_ms": f"{w15['t_u_max_s'] * 1e3:.0f}",
               "T_max": Z["A4"]["teksty"]["T_max"], "U_max": Z["A1"]["teksty"]["U_max"]}}
    ocz[4].update({f"E_NIST_s{s}": v for s, v in nist.items()})
    # pozostałe liczby (recenzja T2): run_id z nazw katalogów, parametry geometrii i scenariusza z kart (własny odczyt)
    sm = c["scenariusz_mocy"]
    gw = lambda pole_, kl_: f"{g[pole_]['wartosc'][kl_]:g}"
    ocz[1].update({"run_K072": "K07.2-20261213T211533-0b1d495d", "run_K081": "K08.1-20261213T225537-035d5a14"})
    ocz[2].update({"run_K084": "K08.4-20261214T183129-aa3cd982"})
    ocz[3].update({"P_MW": f"{sm['P_W'] / 1e6:g}", "t_luk_ms": f"{(sm['t_do_s'] - sm['t_od_s']) * 1e3:g}",
                   "y_przegr": gw("przedzialy", "przegroda_y_m"), "bok_otw": gw("otwor_przegrody", "bok_m"),
                   "b_kl": gw("klapa", "b_m"), "L_kl": gw("klapa", "L_m")})
    ocz[4].update({"not_measured_s140": "arc energy was not measured"})
    assert (RUNS / ocz[1]["run_K072"]).is_dir() and (RUNS / ocz[1]["run_K081"]).is_dir() and (RUNS / ocz[2]["run_K084"]).is_dir()
    assert set(L) == {n for d in ocz.values() for n in d}, set(L) ^ {n for d in ocz.values() for n in d}   # każda liczba sprawdzona
    assert (ocz[4]["r_min"], ocz[4]["r_max"]) == ("52", "123")   # spec. §5 S12′: 52–123×
    assert c["zakres_sprawdzony_Bprim"]["E_na_V_przedzialu_kJ_m3"][0] <= E_J / 1e3 / Vl <= c["zakres_sprawdzony_Bprim"]["E_na_V_przedzialu_kJ_m3"][1]
    for k, d in ocz.items():
        for n, tx in d.items():
            assert L[n]["tekst"] == tx, (k, n, L[n]["tekst"], tx)
    # teksty plansz = szablony tabeli §6 wypełnione liczbami odczytanymi przez test (liczba przy właściwej wielkości — recenzja T2)
    TPL = J(TEKSTY)["plansze"]
    wsz_ocz = {n: tx for d in ocz.values() for n, tx in d.items()}
    for klucz, k in (("p1", 1), ("p1_legenda", 1), ("p2", 2), ("p2_legenda", 2), ("p3", 3), ("p3_legenda", 3), ("p3_szkic", 3),
                     ("p4_moze", 4), ("p4_nie_moze", 4)):
        v_ = TPL[klucz]
        sz_ = v_ if isinstance(v_, list) else list(v_.values()) if isinstance(v_, dict) else [v_]
        for s_ in sz_:
            assert bez_bialych(s_.format(**wsz_ocz)) in TP[k], (klucz, s_[:60])
    assert all(bez_bialych(t) in TP[k] for k, t in enumerate(TYTULY, 1))
    assert "NUM" in TP[1] and "notameasurement" in TP[1]   # G2: kalibracja na krzywej obliczonej przez autorów, nie pomiar
    assert "Laptopcomputation:reproducingphenomena,notaccuracy." in TP[4]
    # (b) krzywe plansz 1–2 = pliki §3 (każdy punkt; t [ms], Δp [kPa])
    KR = {}
    for r in rows(out / "plansze/krzywe_plansz.csv"):
        KR.setdefault((int(r["plansza"]), r["plik"]), []).append((int(r["i"]), float(r["t_ms"]), float(r["dp_kPa"])))
    assert set(KR) == {(k, rel) for k, v in KRZYWE.items() for rel in v}
    for (k, rel), pk in KR.items():
        src = rows(ROOT / rel)
        kol = [c_ for c_ in src[0] if c_ != "t_s"][0]
        assert [i for i, _, _ in pk] == list(range(len(src))), rel
        assert np.array_equal(np.array([t for _, t, _ in pk]), np.array([float(x["t_s"]) for x in src]) * 1e3), rel
        assert np.array_equal(np.array([v for _, _, v in pk]), np.array([float(x[kol]) for x in src]) / 1e3), rel
        assert K9["krzywe"][f"{k}|{rel}"]["n_punktow_figury"] == len(src) and K9["krzywe"][f"{k}|{rel}"]["ok"], rel
    # (c) piksele: klatka bazowa planszy = PNG planszy u góry, biały pas napisu u dołu; plansza 1920 × 1050
    for k in range(1, 5):
        a = np.asarray(Image.open(out / "plansze" / f"plansza_{k}.png").convert("RGB"))
        b = np.asarray(Image.open(out / f"klatki/combined/plansza_{k}.png").convert("RGB"))
        assert a.shape == (H_PL, 1920, 3) and b.shape == (1080, 1920, 3), k
        assert np.array_equal(b[:H_PL], a) and np.all(b[H_PL:] == 255), k
        assert res["pliki_sha256"][f"plansze/plansza_{k}.png"] == sha(out / "plansze" / f"plansza_{k}.png")


# ---------------- K10: tabela §6, język, etykiety ----------------
def _jezyk(teksty):
    bez = lambda s: re.sub(r"\bE_[A-Z0-9_]+", "", s)   # kody błędów to identyfikatory (spec. §5 S14)
    return [s for s in teksty if (set(bez(s)) & PL_LITERY) or any(r in bez(s).lower() for r in PL_RDZENIE)]


def _liczby(s):
    return [re.sub(r"[  ]", "", x).replace(",", ".") for x in re.findall(r"\d+(?:[  ]\d{3})*(?:[.,]\d+)?", s)]


def test_K10_tabela_i_jezyk(R):
    out, res, I = R
    T = J(TEKSTY)
    norm = lambda s: " ".join(str(s).split())
    eh = J(ROOT / "raporty/K15_3b_problem_portu/eH_kierunek.json")
    k154b = J(R_K154B / "results.json")
    # (a) tekst źródła odczytany teraz (własny odczyt testu) = tekst_zrodla tabeli
    zr = {"T": J(R_K153B / "results.json")["kontrole"]["K13"]["etykieta_T"], "E1": k154b["etykiety"]["E1"],
          "znany_blad": next(r for r in rows(R_K155B / "scena/statusy_V3.csv", sep=";") if r["wiersz"] == "74")["przyczyna_1_znany_blad"]}
    E = {e["id"]: e for e in T["etykiety"]}
    assert set(E) == {"T", "E1", "e_H", "zakres_u", "model_zastepczy", "znany_blad", "statusy_sufiks"}
    for i, s in zr.items():
        assert norm(E[i]["tekst_zrodla"]) == norm(s), i
    assert f"{eh['e_H']:.3f}".replace(".", ",") in E["e_H"]["tekst_zrodla"]
    assert f"{eh['szacunek_dp_otoczenia_Pa']:.0f}" in E["e_H"]["tekst_zrodla"]
    assert f"{eh['wzrost_p_otoczenia_koniec_Pa']:.0f}" in E["e_H"]["tekst_zrodla"]
    assert f"{k154b['wyniki']['t_u_max_s'] * 1e3:.0f} ms" in E["zakres_u"]["tekst_zrodla"]
    assert norm(E["model_zastepczy"]["tekst_zrodla"]) in norm((ROOT / "arcflash/k14_3b.py").read_text(encoding="utf-8"))
    assert norm(J(R_K143C_C2C / "results.json")["kontrole"]["sc"]["statusy_krotko"]).endswith(norm(E["statusy_sufiks"]["tekst_zrodla"]))
    # (b) ciąg liczb tekst_en = ciąg liczb tekst_zrodla; (c) tekst_en na figurach filmu, który go pokazuje
    TF = J(out / "teksty_figur.json")
    assert set(TF) == {f"{f}|{u}" for f in _filmy(res) for u in UJ[f]}
    po_filmie = {}
    for k, v in TF.items():
        po_filmie.setdefault(k.split("|")[0], []).extend(v)
    for i, e in E.items():
        assert _liczby(e["tekst_en"]) == _liczby(e["tekst_zrodla"]), i
        for f in e["filmy"]:
            assert bez_bialych(e["tekst_en"]) in bez_bialych("".join(po_filmie[f])), (i, f)
    # język: teksty figur filmów, plansz, pasa (indeks) i nagłówków po angielsku
    TPl = J(out / "plansze/teksty_plansz.json")
    wsz = [s for v in TF.values() for s in v] + [s for v in TPl.values() for s in v] + sorted({r["napis"] for r in I}) + \
        list(res["kontrole"]["naglowki"].values())
    pl = _jezyk(wsz)
    assert not pl, pl[:5]
    assert len(wsz) > 300
    # nazwy sond na figurach z tabeli (krótkie w ujęciach, pełne w legendzie p), identyfikatory danych tylko w CSV/JSON
    assert all(bez_bialych(v) in bez_bialych("".join(TF["combined|przekroj"])) for v in T["nazwy"]["sondy_krotko"].values() if v != "S4")
    assert not any(re.search(r"S\d_(luk|wyl|panel|otoczenie)", s) for s in wsz)
    # S16 osie z jednostkami i krótkie nazwy sond jako osobne teksty widoków (recenzja T4)
    S = T["szablony"]
    kr = T["nazwy"]["sondy_krotko"]
    for key, tx in TF.items():
        u = key.split("|")[1]
        osie = {"przekroj": {"os_y", "os_z"}, "gora": {"os_y", "os_x"}}.get(u, set())
        for o in osie:   # obecność (spec. S16 nie zakazuje osi gdzie indziej — test nie ostrzejszy niż spec.)
            assert S[o] in tx, (key, o)
        if u in ("przekroj", "gora"):
            jest = lambda v: any(s == v or s.startswith(v + " (x = ") for s in tx)   # etykieta sondy jako osobny tekst widoku
            assert all(jest(v) for v in kr.values() if v != "S4"), (key, [v for v in kr.values() if v != "S4" and not jest(v)])
    # statusy wierszy 74–78 z pliku źródłowego, szablon §6 (recenzja T1): na figurach filmów combined i temperature
    st = rows(R_K155B / "scena/statusy_V3.csv", sep=";")
    assert [r["wiersz"] for r in st] == ["74", "75", "76", "77", "78"]
    for f in ("combined", "temperature"):
        for r in st:
            s_ = S["status_wiersz"].format(wiersz=r["wiersz"], test=r["test"], wariant=T["nazwy"]["warianty_statusow"][r["wariant"]],
                                           werdykt=r["werdykt"])
            assert bez_bialych(s_) in bez_bialych("".join(po_filmie[f])), (f, s_)
    sc = res["kontrole"]["sc"]
    n_sl = len(rows(R_POLA / "scena/klatki_pol.csv"))
    assert n_sl == 101 and sc["n_chwil_w_etykiecie"] == n_sl   # spec. K10: liczba chwil wykresu T = wiersze śladu
    K10 = res["kontrole"]["K10"]
    assert not K10["bledy"] and not K10["tabela"]["bledy"] and not K10["teksty_en"]["bledy"] and K10["teksty_en"]["n_polskich"] == 0


# ---------------- K18: zastrzeżenia A1–A4 przeliczone własnym parserem pól ----------------
def test_K18_zastrzezenia(R, PP):
    out, res, I = R
    Z = J(out / "zastrzezenia.json")
    kl = J(ROOT / "zrodla/karty_V3/DEMO-V3.json")["pola"]["klapa"]["wartosc"]
    eh = J(ROOT / "raporty/K15_3b_problem_portu/eH_kierunek.json")
    V = pole(CASE / "0/V")
    n = V.size
    Cx, Cy, Cz = (np.broadcast_to(pole(CASE / f"0/C{a}"), (n,)) for a in "xyz")
    rz = (np.abs(Cx - kl["srodek_xy_m"][0]) <= kl["b_m"] / 2) & (np.abs(Cy - kl["srodek_xy_m"][1]) <= kl["L_m"] / 2)
    war = rz & (Cz >= kl["z_m"] - 0.10) & (Cz <= kl["z_m"])          # spec. §5 A1: 2,186 m ≤ z ≤ 2,286 m
    nad = rz & (Cz > kl["z_m"]) & (Cz <= kl["z_m"] + 0.30)            # 2,286 m < z ≤ 2,586 m
    il = strefy_testu()["przedzial_luku"]
    sl = rows(R_POLA / "scena/klatki_pol.csv")
    assert len(sl) == 101 and Z["n_chwil"] == 101
    n_pow = n_war = 0
    t_war, Umax, Ujet, Tv, Tm = [], (-1, None), (-1, None), [], []
    for r in sl:
        t = float(r["t_s"])
        for f in "pTU":
            assert sha(R_POLA / r[f"plik_{f}"]) == r[f"sha256_{f}"]   # liczby z plików ze śladu (K18)
        u = pole(CASE / r["chwila"] / "U")
        mU = np.linalg.norm(np.broadcast_to(np.atleast_2d(u), (n, 3)), axis=1)
        pw = mU > 100.0
        n_pow += int(pw.sum())
        k = int((pw & war).sum())
        n_war += k
        if k:
            t_war.append(t)
        Umax = max(Umax, (float(mU.max()), t), key=lambda x: x[0])
        Ujet = max(Ujet, (float(mU[nad].max()), t), key=lambda x: x[0])
        T = np.broadcast_to(pole(CASE / r["chwila"] / "T"), (n,))
        p = np.broadcast_to(pole(CASE / r["chwila"] / "p"), (n,))
        Tv.append((float((T[il] * V[il]).sum() / V[il].sum()), t))
        Tm.append((float((p[il] * V[il]).sum() / (p[il] * V[il] / T[il]).sum()), t))   # Σρ V T / Σρ V, ρ = p/(R T)
    amb = max(((v["max(T)"], t) for t, v in PP["otoczenie_max"].items()), key=lambda x: x[0])
    luk = max(((v["max(T)"], t) for t, v in PP["przedzial_luku_max"].items()), key=lambda x: x[0])
    f0 = lambda t: f"{t * 1e3:.0f}"
    tv, tm = max(Tv), max(Tm)
    ocz = {"A1": {"U_max": f"{Umax[0]:.0f}", "t_U_max": f0(Umax[1]), "frac": f"{100.0 * n_war / n_pow:.1f}", "t1": f0(min(t_war)),
                  "t2": f0(max(t_war)), "U_jet": f"{Ujet[0]:.0f}"},
           "A2": {"T_amb": f"{amb[0]:.0f}", "t_T_amb": f0(amb[1]), "e_H": f"{eh['e_H']:.3f}", "dE_kJ": f"{eh['nadwyzka_energii_otoczenia_J'] / 1e3:.1f}"},
           "A3": {"T_vol": f"{tv[0]:.0f}", "t_T_vol": f0(tv[1]), "T_mass": f"{tm[0]:.0f}", "t_T_mass": f0(tm[1])},
           "A4": {"T_max": f"{luk[0]:.0f}", "t_T_max": f0(luk[1])}}
    for a in ocz:
        assert Z[a]["teksty"] == ocz[a], (a, Z[a]["teksty"], ocz[a])
    assert Z["A1"]["n_wartosci_powyzej"] == n_pow and Z["A1"]["n_w_warstwie"] == n_war and Z["A1"]["n_komorek_warstwy"] == int(war.sum())
    # teksty A1–A4 na figurach (spec. §5 S15): A1 pod widokiem |U| przekroju (combined), A3/A4 przy wykresie T, A2 wszędzie
    S = J(TEKSTY)["szablony"]
    txt = {a: bez_bialych(S[a].format(**ocz[a])) for a in ocz}
    TF = {k: bez_bialych("".join(v)) for k, v in J(out / "teksty_figur.json").items()}
    for key, cal in TF.items():
        f, u = key.split("|")
        maj = {"A2"} | ({"A3", "A4"} if f != "pressure" else set()) | ({"A1"} if (f, u) == ("combined", "przekroj") else set())
        for a in maj:   # implikacja: spec. S15 mówi, gdzie zastrzeżenie ma być, nie zakazuje innych miejsc (recenzja T6)
            assert txt[a] in cal, (key, a)
    K18 = res["kontrole"]["K18"]
    assert not K18["bledy"] and not K18["przed_renderem"] and K18["n_sprawdzonych"] > 0


# ---------------- K19: katalog WSL (ln -sT, znacznik z PID i uuid) ----------------
def test_K19_wsl(R):
    out, res, I = R
    K = res["kontrole"]["K19"]
    rid = out.name.replace(".", "_")
    assert re.fullmatch(re.escape(rid) + r"_\d+_[0-9a-f]{8}", K["znacznik"]), K["znacznik"]
    assert K["katalog"].endswith("/k14_3c_scena/" + K["znacznik"])
    assert K["n_dowiazan"] == K["n_oczekiwanych"] == 2 + 101   # case/constant, system + 101 chwil (spec. K19)
    # U8 (recenzja P1): w źródle żadne nowe dowiązanie i 0 pętli; źródło odbioru (case K15.3b) nie ma dowiązań wcale
    assert K["dowiazania_zrodla_przed"] == K["dowiazania_zrodla_po"] == 0 and K["petle_zrodla_przed"] == K["petle_zrodla_po"] == 0
    assert not K["bledy"]
    # spec. §9: dwa wywołania z tym samym run_id → dwa różne katalogi, 0 dowiązań w źródle
    from arcflash import k14_3c as M
    tag = f"K14_3c-TEST-{uuid.uuid4().hex[:6]}"
    ch = [r["chwila"] for r in rows(R_POLA / "scena/klatki_pol.csv")][:3]
    a, Ka = M.przygotuj_case(CASE, tag, ch)
    b, Kb = M.przygotuj_case(CASE, tag, ch)
    assert a != b and Ka["katalog"] != Kb["katalog"] and Ka["znacznik"].startswith(tag) and Kb["znacznik"].startswith(tag)
    for k_ in (Ka, Kb):
        assert not k_["bledy"] and k_["n_dowiazan"] == k_["n_oczekiwanych"] == 2 + 3
    wc = subprocess.run(["wsl", "wslpath", "-a", str(CASE).replace("\\", "/")], capture_output=True, text=True).stdout.strip()
    n = subprocess.run(["wsl", "bash", "-c", f"find '{wc}' -mindepth 1 -maxdepth 2 -type l | wc -l"], capture_output=True, text=True)
    assert n.stdout.strip() == "0", n.stdout


# ---------------- K14, K15: MP4 ----------------
def _ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _dekoduj(mp4):
    p = subprocess.Popen([_ffmpeg(), "-v", "error", "-i", str(mp4), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    n = 1920 * 1080 * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, dtype=np.uint8).reshape(1080, 1920, 3)
    p.wait()


def test_K14_K15_mp4(R):
    out, res, I = R
    from PIL import Image
    for f, plik in FILMY.items():
        mp = out / "film" / plik
        k14 = res["kontrole"]["K14"][f]
        assert sha(mp) == k14["sha256"] == k14["sha256_powtorki"] == res["pliki_sha256"][f"film/{plik}"]
        fp = J(out / "film" / f"ffprobe_{f}.json")
        s = fp["streams"][0]
        W = [r for r in I if r["film"] == f]
        assert (s["codec_name"], s["pix_fmt"], s["width"], s["height"], s["r_frame_rate"]) == ("h264", "yuv420p", 1920, 1080, "30/1")
        assert int(s["nb_read_frames"]) == len(W) and abs(float(fp["format"]["duration"]) - len(W) / 30) <= 1 / 30 + 1e-9
        baz = {}

        def B(r):
            k = r["klatka_bazowa"]
            if k not in baz:
                baz[k] = np.asarray(Image.open(out / k).convert("RGB"))[:1080 - PAS].astype(np.int32)
            return baz[k]

        grupy = []
        for r in W:
            if not grupy or grupy[-1] != r["klatka_bazowa"]:
                grupy.append(r["klatka_bazowa"])
        gi = {k: i for i, k in reversed(list(enumerate(grupy)))}
        pierwszy = {}
        for r in W:
            pierwszy.setdefault(r["klatka_bazowa"], r)
        n = 0
        for fr, r in zip(_dekoduj(mp), W):
            n += 1
            a = fr[:1080 - PAS].astype(np.int32)   # int32: kwadrat różnicy > 181 przepełnia int16
            own = float(np.mean((a - B(r)) ** 2))
            assert 10 * math.log10(255 ** 2 / max(own, 1e-12)) >= 30.0, (f, r["nr"])
            i = gi[r["klatka_bazowa"]]
            for k in (i - 1, i + 1):
                if 0 <= k < len(grupy):
                    assert own < float(np.mean((a - B(pierwszy[grupy[k]])) ** 2)), (f, r["nr"], grupy[k])
            if len(baz) > 8:
                baz.clear()
        assert n == len(W), f
        assert not res["kontrole"]["K15"][f]["bledy"]
    # widoki wczytane do klatki każdego filmu i ujęcia = pliki renderu tej chwili (SHA liczone tu od zera z render/<katalog>/)
    n_spr = 0
    for r in I:
        if r["rodzaj"] == "pola" and r["render"]:
            h = {n: hashlib.sha256((out / r["render"] / f"widok_{n}.png").read_bytes()).hexdigest() for n in WF[(r["film"], r["ujecie"])]}
            assert r["sha256_widokow"] == hashlib.sha256("".join(f"{n}:{h[n]};" for n in sorted(h)).encode()).hexdigest(), \
                (r["film"], r["ujecie"], r["nr"])
            n_spr += 1
    assert n_spr == sum(1 for r in I if r["rodzaj"] == "pola") > 0
    assert not res["kontrole"]["K15"]["_widoki_wspolne"]["bledy"]


# ---------------- K17: eksport ----------------
def _vtu(p):
    r = ET.parse(p).getroot()
    d = {da.get("Name"): np.array(da.text.split(), dtype=float) for da in r.iter("DataArray") if da.get("Name") and da.get("format") == "ascii"}
    return int(next(r.iter("Piece")).get("NumberOfCells")), d


def test_K17_eksport(R):
    out, res, I = R
    P = _pola(I)
    ds = list(ET.parse(out / "eksport/przekroj.pvd").getroot().iter("DataSet"))
    assert len(ds) == len(P)
    for d, r in zip(ds, P):
        assert float(d.get("timestep")) == pytest.approx(float(r["t_s"]), abs=1e-12) and d.get("file") == f"przekroj_{r['katalog']}.vtu"
        assert d.get("sha256") == sha(out / "eksport" / d.get("file")), d.get("file")
        n, V = _vtu(out / "eksport" / d.get("file"))
        od = J(out / r["render"] / "odczyt.json")
        assert n == od["n_komorek_przekroju"] > 1000
        for f in "pT":
            zb = set(np.unique(pole(CASE / r["chwila"] / f).astype(np.float32)).tolist())
            assert all(x in zb for x in V[f].astype(np.float32).tolist()), (r["chwila"], f)
        f32 = np.float32
        assert f32(V["T"].min()) == f32(od["T_min"]) and f32(V["T"].max()) == f32(od["T_max"])
        assert f32(V["dp_kPa"].min()) == f32(od["dp_kPa_min"]) and f32(V["dp_kPa"].max()) == f32(od["dp_kPa_max"])
    x = ET.parse(out / "eksport/scena.pvsm").getroot()
    pliki = [e.get("value") for p in x.iter("Proxy") if p.get("type") == "OpenFOAMReader" for pr in p.iter("Property")
             if pr.get("name") == "FileName" for e in pr.iter("Element")]
    assert len(pliki) == 1 and "k14_3c_scena" in pliki[0] and pliki[0].endswith("case.foam")
    assert res["kontrole"]["K19"]["znacznik"] in pliki[0]   # stan wskazuje katalog WSL tego przebiegu (K19)
    nazwy = {it.get("id"): it.get("name") for pc in x.iter("ProxyCollection") for it in pc.iter("Item")}
    zak, czas = {}, {}
    for p in x.iter("Proxy"):
        el = {pr.get("name"): [e.get("value") for e in pr.iter("Element")] for pr in p.iter("Property")}
        if p.get("group") == "lookup_tables" and len(el.get("RGBPoints", [])) >= 8:
            pts = [float(v) for v in el["RGBPoints"]]
            zak[nazwy[p.get("id")].split(".")[0]] = [pts[0], pts[-4]]
        if p.get("type") == "TimeKeeper":
            czas["TimeKeeper"] = float(el["Time"][0])
        if p.get("type") == "AnimationScene":
            czas["AnimationTime"] = float(el["AnimationTime"][0])
    sk0 = res["kontrole"]["plan"]["skale"]
    for pole_, k in (("T", "T"), ("dp_kPa", "dp_kPa"), ("magU", "U")):
        assert zak[pole_] == pytest.approx(sk0[k], rel=1e-9), pole_
    t_st = min((float(r["t_s"]) for r in P), key=lambda t: abs(t - 0.05))
    assert czas["TimeKeeper"] == pytest.approx(t_st, abs=TOL_T) and czas["AnimationTime"] == pytest.approx(t_st, abs=TOL_T)
    st = J(out / "eksport/stan_odczyt.json")
    assert st["czytniki"][0]["n_chwil"] == 101
    for pole_, k in (("T", "T"), ("dp_kPa", "dp_kPa"), ("magU", "U")):
        assert st["tablice"][pole_]["zakres"] == pytest.approx(sk0[k], rel=1e-9), pole_
    assert not res["kontrole"]["K17"]["bledy"]


# ---------------- X, T48-P, listy ----------------
def test_X(R):
    out, res, I = R
    X = res["X"]
    assert set(X) == set(X_OCZ) | {"baza"} and X["baza"]["status"] == "PASS"
    for x, (kod, forma) in X_OCZ.items():
        assert kod in X[x]["kody"] and X[x]["status"] == "PASS", (x, X[x])
        assert J(out / "X" / x / "X.json")["status"] == "PASS"
        if forma == "odmowa":   # 0 klatek: pliki PNG w wyjściu przypadku liczone tu (korzen/ = dowiązania do danych wejściowych)
            assert X[x]["odmowa"] and not [p for p in (out / "X" / x).rglob("*.png") if "korzen" not in p.parts], x
            assert not list((out / "X" / x).rglob("*.mp4")), x
        elif forma == "blokada":   # ramka widoczna i obraz ukryty / seria bez linii i punktu (z obiektów figury)
            fb = X[x]["forma_blokady"]
            assert not X[x]["odmowa"] and X[x]["n_klatek_png"] > 0 and fb["n_sprawdzonych"] > 0 and not fb["bledy"], x
        elif forma == "plansza":   # K9: kod przy planszy 1, plansze 2–4 bez blokady, 4 klatki plansz w filmie
            assert not X[x]["odmowa"] and kod in X[x]["blokady_plansza_1"] and not X[x]["blokady_plansz_2_4"], x
            assert X[x]["n_klatek_png"] == 4, x
    assert res["X_n_ok"] == f"{len(X_OCZ)}/{len(X_OCZ)}"
    x19 = J(out / "X/X19/X.json")   # X19: wykrycie wyłącznie kryterium sąsiedztwa (PSNR ≥ 30 dB)
    assert x19["psnr_min_dB"] >= 30.0 and x19["tylko_kryterium_sasiedztwa"] and x19["n_bledow"] > 0
    assert J(out / "X/X15/X.json")["ffprobe"]["nb_read_frames"] == 14   # 3 chwile × 5 − 1 (konfiguracja X: przekrój, bez plansz)
    # X10: kopia seria_S5.csv formalnie poprawna, jedna wartość zmieniona; plansza 1 zablokowana, bez krzywych, z ramką
    rel = "K07.2-20261213T211533-0b1d495d/cal/kandydaci/cal-C005-20261213T213004363493-470361fc-b6e0/seria_S5.csv"
    a, b = rows(RUNS / rel), rows(out / "X/X10/korzen" / rel)
    assert len(a) == len(b) and [x["t_s"] for x in a] == [x["t_s"] for x in b]
    assert sum(float(x["dp_Pa"]) != float(y["dp_Pa"]) for x, y in zip(a, b)) == 1
    x10 = J(out / "X/X10/X.json")
    assert x10["zablokowane"] == [1] and x10["n_punktow_krzywych_planszy_1"] == 0
    assert any("BLOCKED E_SHA" in t for t in J(out / "X/X10/film/plansze/teksty_plansz.json")["1"])
    # X20: krzywa przesunięta → E_WARTOSC (K9 b), plansza bez ramki SHA
    assert J(out / "X/X20/X.json")["zablokowane"] == []
    # X21, X22: kopie tabeli z mutacją (ułamek E1; nazwa sondy S2 = identyfikator polski)
    t21, t22 = J(out / "X/X21/teksty_EN.json"), J(out / "X/X22/teksty_EN.json")
    T = J(TEKSTY)
    e21 = next(e for e in t21["etykiety"] if e["id"] == "E1")
    assert e21["tekst_en"] != next(e for e in T["etykiety"] if e["id"] == "E1")["tekst_en"] and "1.35%" in e21["tekst_en"]
    assert t22["nazwy"]["sondy"]["S2_luk"] == "S2_luk" and T["nazwy"]["sondy"]["S2_luk"] != "S2_luk"


def test_T48_P(R):
    out, res, I = R
    T = J(out / "tech_T48/T48_P.json")
    assert T == res["T48_P"]
    for c, kat in (("0", 0.0), ("0.01", 5.0), ("0.03", 15.0)):
        assert T["P"][c]["status"] == "PASS" and abs(T["P"][c]["kat_potok_deg"] - kat) <= 0.5, c
        assert T["P"][c]["sonda"] == "S3_panel"
        assert T["P"][c]["skala_dp_kPa"] == pytest.approx(res["kontrole"]["plan"]["skale"]["dp_kPa"], rel=1e-9)
        kd = f"c{round(float(c) * 1e6):06d}"
        assert (out / "tech_T48/P/render" / kd / "widok_dp.png").is_file()
        k = J(out / "tech_T48/P/render" / kd / "odczyt.json")["klapa"]   # kąt z punktów potoku (niezależnie od modułu)
        v = np.array(k["point2"]) - np.array(k["origin"])
        assert abs(math.degrees(math.atan2(v[2], v[1])) - kat) <= 0.5, c
        assert (out / "tech_T48/P/klatki/combined/przekroj" / f"k_{kd}.png").is_file()   # klatka filmu z napisem t
        assert f"| t = {ms(float(c))} ms after ignition |" in T["P"][c]["naglowek_klatki"], c
    assert T["X"]["X_20ms"]["kod"] == "E_BRAK_PROBKI" and T["X"]["X_obcy_run_id"]["kod"] == "E_RUN_ID" and T["status"] == "PASS"
    s = rows(out / "tech_T48/seria_theta.csv")
    assert [float(r["theta_rad"]) for r in s] == pytest.approx([0.0, math.radians(5), math.radians(15)], rel=1e-12)
    assert {r["run_id"] for r in s} == {out.name}
    assert {r["run_id"] for r in rows(out / "tech_T48/seria_theta_obcy_run_id.csv")} != {out.name}


def test_listy_T17_T48(R):
    out, res, I = R
    assert set(res["T17_kontrole"]) == T17 and set(res["T48_kontrole"]) == T48
    for t, L in (("T17", "T17_kontrole"), ("T48", "T48_kontrole")):
        assert res[t] == ("PASS" if res["status_filmu"] == "PASS" and all(v == "PASS" for v in res[L].values()) else "FAIL")


# ---------------- test P: treść przebiegu (R27.2) ----------------
def test_P_tresc(R):
    out, res, I = R
    from PIL import Image
    for n, s in res["pliki_sha256"].items():
        if n != "results.json":
            assert sha(out / n) == s, n
    assert res["dev"] == ("DEV" in out.name) and res["status_filmu"] == "PASS"
    assert res["increment"].startswith("K14.3d (C2d)")
    assert res["spec"]["sha256"] == sha(ROOT / res["spec"]["file"]) and res["spec"]["file"] == "raporty/K14_3d_specyfikacja.md"
    assert res["konfiguracja"]["sha256"] == sha(KONF)
    assert res["wejscia_sha256"]["inputs/przypadki/V3-DEMO/teksty_EN_C2d.json"] == sha(TEKSTY)
    assert res["kontrole"]["pamiec_pp"]["zgodne"] is True
    assert "F5" in res["ref_box"]
    n_ch = 3 if res["test"] else 101
    assert res["tempo"]["n_klatek"] == ({"combined": 69, "temperature": 30, "pressure": 30} if res["test"]
                                        else {"combined": 2475, "temperature": 1010, "pressure": 1010})
    for f, plik in FILMY.items():
        assert (out / "film" / plik).stat().st_size > 50_000, f
        for u in UJ[f]:
            kl = sorted((out / "klatki" / f / u).glob("k_*.png"))
            assert len(kl) == n_ch and Image.open(kl[0]).size == (1920, 1080), (f, u)
    assert sorted(p.name for p in (out / "plansze").glob("plansza_*.png")) == [f"plansza_{k}.png" for k in range(1, 5)]
    for n in ("plansze/liczby_plansz.json", "plansze/teksty_plansz.json", "plansze/krzywe_plansz.csv", "zastrzezenia.json",
              "teksty_figur.json"):
        assert n in res["pliki_sha256"], n
    assert len(list((out / "eksport").glob("przekroj_*.vtu"))) == n_ch
    m = J(out / "manifest_wejsc.json")
    assert m["moduly_sha256"]["k14_3c.py"] == sha(ROOT / "arcflash/k14_3c.py")
    assert m["moduly_sha256"]["pv_k14_3c.py"] == sha(ROOT / "arcflash/pv_k14_3c.py")
    assert res["T17"] == "PASS" and res["T48"] == "PASS"
