"""Testy K14.4 (C3): raport wyników, zamknięcia wierszy, T52 i T28. Spec. raporty/K14_4_specyfikacja.md.

Opcja --k144-run-dir: zapisany przebieg; bez opcji świeży w katalogu tymczasowym (ok. 5 s). Test ma własną tabelę oczekiwań
(typy, statusy, klasy, kluczowe liczby przepisane z odebranych raportów), własny odczyt macierzy, pól i JUnit XML.
"""
import collections
import copy
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import openpyxl
import pytest

from arcflash import k14_4 as M

ROOT = Path(__file__).resolve().parents[1]
MACIERZ = "macierz/Macierz-odbioru.v086-K14.xlsx"
MACIERZ_SHA = "6f51c19f425b1b46069404ff52f08fded1dcdcb092a5c2c66545a9f3fcb01879"
SCENA = "K14.3c-20261218T190444-f715b530"
KONF = json.loads((ROOT / "inputs/przypadki/C3/raport_C3.json").read_text(encoding="utf-8"))

# Kluczowe liczby przepisane z odebranych raportów i macierzy (nie z pól czytanych przez moduł): (wartość, U95, tolerancja zapisu)
LICZBY = {"kp_cal": (0.53294, None, 5e-6), "cal_pik": (0.474, None, 5e-4), "cal_imp": (0.242, None, 5e-4), "cal_krz": (0.845, None, 5.1e-4),
          "e3_pik": (3.097, 2.883, 5.1e-4), "e3_imp": (6.438, 4.216, 5.1e-4), "e3_krz": (4.514, 2.929, 5.1e-4),
          "li1_pik": (19.64, 10.26, 5.1e-3), "li1_imp": (1.99, 3.44, 5.1e-3), "li1_krz": (6.22, 9.79, 5.1e-3),
          "li2_pik": (18.77, 15.34, 5.1e-3), "li2_imp": (1.32, 9.96, 5.1e-3), "li2_krz": (4.95, 14.54, 5.1e-3),
          "li_cfd_wz": (0.589, None, 5.1e-4), "plyta": (-0.093, None, 5.1e-4), "t_zwol": (34.8, None, 1e-9), "u_max": (6.44275, None, 5e-6),
          "t_u": (47.0, None, 1e-9), "dV": (0.0794, None, 5.1e-5), "eps_S3": (0.279, None, 1e-12), "eps_S1": (0.401, None, 1e-12),
          "dT_viol": (-3.446, None, 5.1e-4), "wplyw_klapy": (8.94, None, 1e-12), "iloraz_v3": (1.02, None, 5.1e-3),
          "iloraz_min": (4 / 28, None, 1e-12), "iloraz_max": (5.4 / 28.3, None, 1e-12), "port_dp": (84.85, None, 5.1e-3),
          "port_udzial": (18.1, None, 5.1e-2), "port_E": (45.8, None, 5.1e-2), "T_vol": (954.88, None, 5.1e-3), "T_mass": (388.33, None, 5.1e-3),
          "T_max": (12069.496, None, 5.1e-4), "U_max": (220.969, None, 5.1e-4), "h_solver": (23.891, None, 5.1e-4), "h_solver_gorny": (24.824, None, 5.1e-4),
          "usd": (43.97, None, 5.1e-3), "dp_luk": (11.238, None, 5.1e-4), "dp_wyl": (11.517, None, 5.1e-4), "P_MW": (5, None, 1e-12),
          "t_luk": (80, None, 1e-9), "E_MJ": (0.4, None, 1e-12), "EV": (187.7, None, 5.1e-2), "EV_min": (84, None, 0), "EV_max": (813, None, 0),
          "okno_kl_od": (30, None, 0), "okno_kl_do": (100, None, 0), "prog_C": (1, None, 0), "okno_T09": (50, None, 1e-9),
          "u_podatna": (77.9, None, 1e-9), "li_rys": (10.60, None, 1e-9)}
TYP = {"EXP": {"e3_pik", "e3_imp", "e3_krz", "li1_pik", "li1_imp", "li1_krz", "li2_pik", "li2_imp", "li2_krz"},
       "CAL": {"kp_cal", "cal_pik", "cal_imp", "cal_krz"}, "WYBOR": {"P_MW", "t_luk", "E_MJ", "EV"},
       "ZRODLO": {"n19_luk", "n19_wyl", "n22_luk", "n22_wyl", "iloraz_min", "iloraz_max", "r_min", "r_max", "li_rys"},
       "KOSZT": {"h_solver", "h_solver_gorny", "h_limit", "usd"}}
STATUS_EXP = {"e3_pik": "PASS", "e3_imp": "PASS", "e3_krz": "PASS", "li1_pik": "BLOCKED", "li1_imp": "PASS", "li1_krz": "BLOCKED",
              "li2_pik": "BLOCKED", "li2_imp": "PASS", "li2_krz": "BLOCKED"}
# spec. §5: status po C3 (T28/T52 = wynik przebiegu)
ZAMKNIECIA = {9: "BLOCKED", 42: "PASS", 43: "PASS", 45: "T28", 46: "PASS", 47: "T52", 57: "BLOCKED", 58: "BLOCKED", 59: "PASS", 68: "PASS", 70: "T28",
              71: "PASS", 73: "T52", 79: "BLOCKED", 80: "PASS", 81: "BLOCKED", 83: "BLOCKED", 84: "BLOCKED", 85: "BLOCKED", 86: "BLOCKED"}
KLASY = {"decyzja": {8, 9, 41, 44, 81, 82, 83, 84, 85, 86, 88, 93, 94, 162}, "brak_danych": {12, 57, 58, 74, 75, 76, 77, 78, 79, 141, 142},
         "warunek_techniczny": {101}}
PROBKI = {"poprawny wynik": ("PASS", None), "różnica bilansu": ("FAIL", "E_BILANS"), "brak wyniku": ("BLOCKED", "E_BRAK_DANYCH"),
          "awaria solvera": ("FAIL", "E_SOLVER"), "błąd z niepewnością poniżej progu": ("PASS", None),
          "błąd z niepewnością powyżej progu": ("FAIL", None), "przedział obejmuje próg": ("BLOCKED", "E_PRZEDZIAL"),
          "brak wyroczni EXP, jest tylko NUM": ("BLOCKED", "E_ZAMIENNIK"), "brak wyroczni NUM": ("BLOCKED", "E_BRAK_REFERENCJI")}
X_KODY = {"X1": "E_RUN_ID", "X2": "E_STARA_SCENA", "X3": "E_BRAK_FILMU", "X4": "E_WARTOSC", "X5": "E_POLE", "X6": "E_STATUS", "X7": "E_KLASA",
          "X8": "E_DOWOD", "X9": "E_LICZBA", "X12": "E_STATUS", "X13": "E_RUN_ID", "X14": "E_RAPORT"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(scope="session")
def mac():
    assert sha(ROOT / MACIERZ) == MACIERZ_SHA
    ws = openpyxl.load_workbook(ROOT / MACIERZ)["Odbiory"]
    return {r: {k: ws.cell(r, c).value for k, c in dict(etap=2, test=3, wariant=4, status=6, wynik=7, run=10).items()}
            for r in range(6, ws.max_row + 1) if ws.cell(r, 2).value}


@pytest.fixture(scope="session")
def rap(k144_run):
    return json.loads((k144_run[0] / "raport.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def index():
    out = {}
    for ln in (ROOT / "runs/INDEX.jsonl").read_text(encoding="utf-8").splitlines():
        d = json.loads(ln)
        out[d["run_id"]] = d["status"]
    return out


def W(rap):
    return {w["id"]: w for w in rap["wielkosci"]}


def test_zapis_przebiegu(k144_run):
    out, r = k144_run
    assert r["spec"]["sha256"] == sha(ROOT / "raporty/K14_4_specyfikacja.md")
    assert r["macierz"] == {"file": MACIERZ, "sha256": MACIERZ_SHA}
    assert {n: sha(out / n) for n in r["pliki_sha256"]} == r["pliki_sha256"] and len(r["pliki_sha256"]) == 7
    assert r["niezgodnosci_wydania"] == [] and r["niezgodnosci_robocze"] == []
    assert r["kontrole"] == {k: True for k in ("K1", "K2", "K3", "K4", "K5", "K7")}
    assert r["T52"]["status"] == "PASS" and r["T52"]["wizualizacja"] == "PASS"


def test_K1_wszystkie_wiersze_macierzy(rap, mac):
    assert len(mac) == 170 and [w["nr"] for w in rap["wiersze"]] == list(mac)
    for w in rap["wiersze"]:
        m = mac[w["nr"]]
        assert (w["etap"], w["test"], w["wariant"], w["status_macierz"]) == (m["etap"], m["test"], m["wariant"], m["status"])
        if w["nr"] not in ZAMKNIECIA:
            assert w["status"] == m["status"], w["nr"]
        if m["run"]:
            assert m["run"].startswith(w["run_id"]) and w["run_id"]


def test_K2_liczby_z_odebranych_raportow(rap):
    wl = W(rap)
    for i, (v, u, tol) in LICZBY.items():
        assert abs(wl[i]["wartosc"] - v) <= tol + 1e-12, (i, wl[i]["wartosc"], v)
        assert (wl[i]["U95"] is None) == (u is None)
        if u is not None:
            assert abs(wl[i]["U95"] - u) <= tol + 1e-12, (i, wl[i]["U95"], u)
            assert wl[i]["limit"] == pytest.approx(15.0, abs=1e-12)


def test_K2_pochodzenie_kazdej_wielkosci(rap, index, mac):
    """Typ, jednostka, zakres, plik z SHA, miejsce; run_id odebrany i zgodny z wierszem; pole JSON odczytane tu niezależnie."""
    assert len(rap["wielkosci"]) == len(KONF["wielkosci"]) >= 50
    typ = {i: t for t, s in TYP.items() for i in s}
    for w in rap["wielkosci"]:
        assert w["typ"] == typ.get(w["id"], "TECH"), w["id"]
        assert w["jednostka"] and w["zakres"] and w["pliki"], w["id"]
        for p in w["pliki"]:
            assert sha(ROOT / p["plik"]) == p["sha256"] and p["pole"], (w["id"], p)
            cz = p["plik"].split("/")
            assert p["run_id"] == (cz[1] if cz[0] == "runs" else None)
            if p["run_id"]:
                assert index[p["run_id"]].startswith("ODEBRANY"), p
        if w["wiersz"]:
            assert mac[w["wiersz"]]["run"].startswith(w["run_id"] + " "), w["id"]
    # pola JSON bez działań poza mnożnikiem
    n = 0
    for d in KONF["wielkosci"]:
        if "pole" in d and "minus" not in d:
            x = json.loads((ROOT / KONF["zrodla"][d["zrodlo"]]).read_text(encoding="utf-8"))
            for k in d["pole"].split("."):
                x = x[int(k)] if isinstance(x, list) else x[k]
            assert math.isclose(W(rap)[d["id"]]["wartosc"], x * d.get("mnoznik", 1), rel_tol=1e-12), d["id"]
            n += 1
    assert n >= 35


def test_status_wielkosci(rap, mac):
    wl = W(rap)
    for i, s in STATUS_EXP.items():
        w = wl[i]
        e, u, L = w["wartosc"], w["U95"], w["limit"]
        regula = "PASS" if e + u <= L else "FAIL" if e - u > L else "BLOCKED"
        assert w["status"] == s == regula, i
    for w in rap["wielkosci"]:
        if w["wiersz"] and w["U95"] is None:
            assert w["status"] == mac[w["wiersz"]]["status"], w["id"]
        if not w["wiersz"]:
            assert w["status"] is None, w["id"]
    assert {wl[i]["status"] for i in ("dp_luk", "dp_wyl", "t_zwol", "theta", "dT_viol")} == {"FAIL"}   # bieg K15.3b z FAIL K11


def test_K3_klasy_blokad(rap, k144_run):
    kl = {w["nr"]: w["klasa"] for w in rap["wiersze"] if w["status"] == "BLOCKED"}
    ocz = {n: k for k, s in KLASY.items() for n in s}
    if k144_run[1]["T28"]["status"] == "BLOCKED":
        ocz.update({45: "warunek_techniczny", 70: "warunek_techniczny"})
    assert kl == ocz
    for w in rap["wiersze"]:
        assert bool(w["przyczyna"] and w["odblokowanie"]) == (w["status"] == "BLOCKED"), w["nr"]


def test_K4_zamkniecia(rap, mac, k144_run):
    r = k144_run[1]
    T = {"T28": r["T28"]["status"], "T52": r["T52"]["status"]}
    assert {z["wiersz"]: z["status"] for z in rap["zamkniecia"]} == {n: T.get(s, s) for n, s in ZAMKNIECIA.items()}
    assert {n for n, m in mac.items() if m["status"] == "PLAN"} - set(ZAMKNIECIA) == {87, 89, 90, 91, 92}
    n_dow = 0
    for z in rap["zamkniecia"]:
        if z["status"] == "PASS" and not z["test_przebiegu"]:
            assert z["zakres"] and len({d["kryterium"] for d in z["dowody"]}) == len(z["dowody"]) >= 3, z["wiersz"]
            for d in z["dowody"]:
                m = mac[d["nr"]]
                zam = mac[z["wiersz"]]
                assert m["status"] == "PASS" and (m["test"] == zam["test"] or m["etap"] == zam["etap"]), (z["wiersz"], d["nr"])
                assert d["cytat"] in m["wynik"], (z["wiersz"], d["cytat"])
                n_dow += 1
    assert n_dow == 34
    zakres = {z["wiersz"]: z["zakres"] for z in rap["zamkniecia"]}
    assert all("bez odizolowanego środowiska oceny i powiernika" in zakres[n] for n in (46, 59, 80))
    assert all("wiersz 78 BLOCKED" in zakres[n] for n in (47, 73)) and "21,6 cm" in zakres[68] and "nie na pomiarze" in zakres[42]
    assert all(w["przyczyna"] for w in rap["wiersze"] if w["status"] == "FAIL")
    fail = {w["nr"]: w["obowiazuje"] for w in rap["wiersze"] if w["status"] == "FAIL"}
    assert set(fail) == {130, 146, 147, 158, 159} and {n for n, o in fail.items() if o == "obowiązujący"} == {158, 159}
    if T == {"T28": "PASS", "T52": "PASS"}:
        assert rap["bilans"]["po"] == {"PASS": 134, "FAIL": 5, "BLOCKED": 26, "PLAN": 5}
    assert rap["bilans"]["przed"] == {"PASS": 123, "FAIL": 5, "BLOCKED": 18, "PLAN": 24}


def test_K5_przypadki_bledne_T52(k144_run, rap):
    X = json.loads((k144_run[0] / "X.json").read_text(encoding="utf-8"))
    po = {k.split()[0]: v for k, v in X.items()}
    assert set(po) == set(X_KODY) | {"X10", "X11"}
    for n, kod in X_KODY.items():
        assert po[n]["kody"] == [kod] and po[n]["status"] == "PASS", n
    x3 = po["X3"]
    assert x3["wizualizacja"] == x3["bramka"] == "BLOCKED" and x3["status_cisnienia"] == "PASS"
    assert x3["wielkosci_zgodne"] == x3["n_wielkosci"] == len(rap["wielkosci"])


def wlasna_regresja():
    kat = ROOT / KONF["regresja"]["katalog"]
    if not (kat / "kod.json").is_file():
        return None
    stan, pliki = collections.Counter(), collections.Counter()
    for p in kat.glob("czesc_*.xml"):
        s = set()
        for tc in ET.parse(p).iter("testcase"):
            s.add(tc.attrib["classname"].split(".")[1] + ".py")
            stan[next((c.tag for c in tc if c.tag in ("failure", "error", "skipped")), "passed")] += 1
        pliki.update(s)
    return stan, pliki, json.loads((kat / "kod.json").read_text(encoding="utf-8"))


def test_K6_T28(k144_run):
    out, r = k144_run
    pr = {p["probka"]: (p["status"], p["kod"]) for p in json.loads((out / "t28_probki.json").read_text(encoding="utf-8"))}
    assert pr == PROBKI
    t = r["T28"]
    assert t["falszywe_PASS"] == [] and t["probki_zgodne"] == t["n_probek"] == 9
    X = {k.split()[0]: v for k, v in json.loads((out / "X.json").read_text(encoding="utf-8")).items()}
    w = wlasna_regresja()
    if w is None:
        assert t["status"] == t["regresja"]["status"] == "BLOCKED" and t["regresja"]["kod"] == "E_BRAK_REGRESJI"
        return
    stan, pliki, kod = w
    assert X["X10"]["wynik"] == ["FAIL", "E_REGRESJA"] and X["X11"]["wynik"] == ["BLOCKED", "E_KOD"]
    reg = t["regresja"]
    assert (reg["testy"], reg["passed"], reg["failed"], reg["error"], reg["skipped"]) == (
        sum(stan.values()), stan["passed"], stan["failure"], stan["error"], stan["skipped"])
    assert set(stan) == {"passed"} and stan["passed"] >= 1852 and max(pliki.values()) == 1
    # pliki z chwili regresji (kod.json); równość z obecnymi plikami jest częścią „testy_zgodne” niżej
    assert set(pliki) == {n for n in kod["testy_sha256"] if n.startswith("test_")} - {"test_k14_4.py"}
    assert kod["kody_wyjscia"] == [0] * len(kod["grupy"]) and kod["dodatkowe"] == []
    zgodny = kod["code_sha256"] == r["code_sha256"]
    assert reg["kod_zgodny"] == zgodny
    if zgodny and reg["testy_zgodne"]:
        assert t["status"] == reg["status"] == "PASS" and reg["kod"] is None
    else:
        assert t["status"] == reg["status"] == "BLOCKED" and reg["kod"] == "E_KOD"


def test_przebieg_odbiorowy_ma_PASS(k144_run):
    """Zapisany przebieg bez etykiety DEV musi mieć T28 i T52 PASS; świeży (dev) nie jest podstawą odbioru."""
    r = k144_run[1]
    if not r["dev"]:
        assert (r["T28"]["status"], r["T52"]["status"]) == ("PASS", "PASS")


def test_K7_tekst_tylko_z_wielkosci(k144_run, rap):
    """Każda liczba w akapitach raport.md występuje wśród wartości wielkości; statusy zgodne z wielkościami i wierszami."""
    md = (k144_run[0] / "raport.md").read_text(encoding="utf-8")
    czesc = md.split("## Stan prób")[0]
    akap = [ln for ln in czesc.splitlines() if ln and not ln.startswith(("|", "#", "!"))]
    assert akap[1:] == [a for s in rap["sekcje"] for a in s["akapity"]]                    # md = raport.json, akapit po akapicie
    dozw = set()
    for w in rap["wielkosci"]:
        for v in (w["wartosc"], w["U95"]):
            if v is not None:
                v = math.floor(v * 10 ** w["miejsca"]) / 10 ** w["miejsca"] if w["w_dol"] else v
                dozw.add(f"{abs(v):.{w['miejsca']}f}".replace(".", ","))
    dozw.add("15")                                                     # próg D02
    ident = re.compile(r"D-V3-[A-Z0-9]+|\b[A-Z]{1,3}\d+(?:\.\d+)?\b|\bv\d\b")
    n = 0
    for a in akap:
        t = re.sub(r"(?<=\d)[  ](?=\d{3}\b)", "", ident.sub("", a))
        for x in re.findall(r"\d+(?:,\d+)?", t):
            assert x in dozw, (x, a)
            n += 1
    assert n >= 40
    glowne = akap[1:4]
    assert "Wyniki: PASS, PASS, PASS" in glowne[1] and "ma status BLOCKED" in glowne[2]
    poch = " ".join(akap)
    assert "obliczonej przez autorów" in poch and "nie z pomiarem" in poch and "odwzorowanie zjawisk, nie dokładność" in poch   # G2, D-WIARYGODNOSC
    assert "biegu o statusie FAIL" in poch
    # obowiązkowe zastrzeżenia: D03 v3/v4 (jawne), D-V3-PORT (wpływ ≠ błąd), T09 E3, sztywna rama
    for z in ("Porównanie jest jawne, bez niezależnego sędziego", "a nie błąd względem rzeczywistości; tego błędu nie zmierzono",
              "zmieniono rozmiar strefy łuku i schemat obliczeń", "Zbieżności siatki dla tej próby nie sprawdzono", "dolnym oszacowaniem"):
        assert z in poch, z


def test_md_i_html_te_same_dane(k144_run, rap):
    out = k144_run[0]
    md, ht = ((out / n).read_text(encoding="utf-8") for n in ("raport.md", "raport.html"))
    assert ht.count("<table>") == len(re.findall(r"(?m)^\|(?:---\|)+$", md)) == 14        # 7 grup wielkości + 7 tabel stałych
    assert ht.count("<tr>") == len(re.findall(r"(?m)^\| ", md))
    assert ht.count("data:image/png;base64,") == 4
    bez = re.sub(r'src="data:image/png;base64,[^"]*"', "", ht)                             # obrazy usunięte: base64 zawiera dowolne ciągi
    assert "http" not in bez and "src=" not in bez, "raport ma być samodzielny (bez zasobów zewnętrznych)"
    for w in rap["wielkosci"]:
        assert w["nazwa"] in md and w["tekst"] in ht, w["id"]
        rz = [ln for ln in md.splitlines() if ln.startswith(f"| {w['nazwa']} | {w['tekst']}") and f" | {w['zakres']} | " in ln]
        assert len(rz) == 1, (w["id"], rz)
        kom = [k.strip() for k in rz[0].strip("|").split(" | ")]
        assert ("±" in kom[1]) == (w["U95"] is not None), w["id"]
        if w["U95"] is not None:
            u = float(kom[1].split("±")[1].strip(" %").replace(",", "."))
            assert abs(u - w["U95"]) <= 0.5 * 10 ** -w["miejsca"] + 1e-9, w["id"]
        assert kom[2:6] == [w["typ"], w["status"] or "—", str(w["wiersz"] or "—"), w["run_id"] or "—"], w["id"]
    for w in rap["wiersze"]:
        wiersz = f"| {w['nr']} | {w['etap']} | {w['test']} | {w['wariant']} | {w['typ']} | {w['status']} | {w['run_id'] or '—'} |"
        assert wiersz in md, w["nr"]


def test_P_powtorzenie_bajtowe(k144_run, k144_swiezy):
    """Te same wejścia → bajtowo ten sam raport (bez run_id i czasu). Świeży po zmianie kodu albo regresji może różnić się statusem T28."""
    a, b = k144_run, k144_swiezy
    if a[1]["T28"]["status"] == b[1]["T28"]["status"]:
        for n in ("raport.json", "raport.md", "raport.html", "wiersze.csv", "wielkosci.csv", "t28_probki.json"):
            assert (a[0] / n).read_bytes() == (b[0] / n).read_bytes(), n
    else:
        A, B = (json.loads((x[0] / "raport.json").read_text(encoding="utf-8"))["wielkosci"] for x in (a, b))
        assert A == B
    assert b[1]["T52"]["status"] == "PASS"


# ---------------------------------------------------------------- definicje (bez przebiegu)
@pytest.mark.parametrize("e,u,L,ocz", [(8, 2, 15, "PASS"), (13, 2, 15, "PASS"), (13.001, 2, 15, "BLOCKED"), (17, 2, 15, "BLOCKED"), (17.001, 2, 15, "FAIL"),
                                       (20, 2, 15, "FAIL"), (float("nan"), 2, 15, "BLOCKED"), (5, float("inf"), 15, "BLOCKED"), (5, None, 15, "BLOCKED")])
def test_regula_U95(e, u, L, ocz):
    assert M.decyzja_u95(e, u, L) == ocz


def _regr(kat, czesci, kod="k", testy=None, **pola):
    kat.mkdir()
    for i, tc in enumerate(czesci, 1):
        ET.ElementTree(_suite(tc)).write(kat / f"czesc_{i}.xml", encoding="utf-8")
    k = {"code_sha256": kod, "testy_sha256": testy or TESTY, "kody_wyjscia": [0] * len(czesci), "grupy": [["x"]] * len(czesci), "dodatkowe": []}
    k.update(pola)
    (kat / "kod.json").write_text(json.dumps({n: v for n, v in k.items() if v is not None}), encoding="utf-8")
    return kat


def _suite(tc):
    s = ET.Element("testsuite")
    for plik, nazwa, stan in tc:
        e = ET.SubElement(s, "testcase", {"classname": f"tests.{plik}", "name": nazwa})
        if stan:
            ET.SubElement(e, stan)
    return s


TESTY = {"test_a.py": "1", "test_b.py": "2", "test_c.py": "3", "conftest.py": "4"}
KR = {"wylaczone": ["test_c.py"], "dozwolone_pominiecia": [], "min_testow": 3}
OK = [[("test_a", "t1", None), ("test_a", "t2", None)], [("test_b", "t1", None)]]


@pytest.mark.parametrize("nazwa,czesci,kod,testy,ocz", [
    ("dobra", OK, "k", None, ("PASS", None)),
    ("porażka", [OK[0], [("test_b", "t1", "failure")]], "k", None, ("FAIL", "E_REGRESJA")),
    ("błąd", [OK[0], [("test_b", "t1", "error")]], "k", None, ("FAIL", "E_REGRESJA")),
    ("pominięty", [OK[0], [("test_b", "t1", None), ("test_b", "t2", "skipped")]], "k", None, ("FAIL", "E_REGRESJA")),
    ("brak pliku", [OK[0] + [("test_a", "t3", None)]], "k", None, ("FAIL", "E_REGRESJA")),
    ("plik dwa razy", [OK[0], OK[1], OK[1]], "k", None, ("FAIL", "E_REGRESJA")),
    ("plik w dwóch częściach, różne testy", [OK[0], OK[1], [("test_b", "t2", None)]], "k", None, ("FAIL", "E_REGRESJA")),
    ("za mało testów",[OK[0][:1], OK[1]], "k", None, ("FAIL", "E_REGRESJA")),
    ("inny kod", OK, "x", None, ("BLOCKED", "E_KOD")),
    ("inny test", OK, "k", {**TESTY, "test_b.py": "9"}, ("BLOCKED", "E_KOD")),
    ("inny conftest", OK, "k", {**TESTY, "conftest.py": "9"}, ("BLOCKED", "E_KOD")),
    ("inny wyłączony test", OK, "k", {**TESTY, "test_c.py": "9"}, ("PASS", None))])
def test_ocena_regresji(tmp_path, nazwa, czesci, kod, testy, ocz):
    r = M.ocena_regresji(_regr(tmp_path / "r", czesci, kod, testy), KR, "k", TESTY)
    assert (r["status"], r["kod"]) == ocz


@pytest.mark.parametrize("pola", [{"kody_wyjscia": [0, 3221225477]}, {"kody_wyjscia": None}, {"grupy": [["x"]] * 3, "kody_wyjscia": [0] * 3},
                                  {"dodatkowe": ["-k", "x"]}, {"dodatkowe": None}],
                         ids=["awaria procesu", "brak kodów", "część bez XML", "filtr testów", "filtry niezapisane"])
def test_regresja_proces_i_filtry(tmp_path, pola):
    r = M.ocena_regresji(_regr(tmp_path / "r", OK, **pola), KR, "k", TESTY)
    assert (r["status"], r["kod"]) == ("FAIL", "E_REGRESJA")


def test_regresja_powtorzony_test_i_zly_xml(tmp_path):
    r = M.ocena_regresji(_regr(tmp_path / "a", [OK[0] + [("test_a", "t1", None)], OK[1]]), KR, "k", TESTY)
    assert (r["status"], r["kod"], r["powtorzone_testy"]) == ("FAIL", "E_REGRESJA", ["tests.test_a::t1"])
    k = _regr(tmp_path / "b", OK)
    (k / "czesc_2.xml").write_text("<testsuite><testcase", encoding="utf-8")
    r = M.ocena_regresji(k, KR, "k", TESTY)
    assert (r["status"], r["kod"]) == ("FAIL", "E_REGRESJA")


def test_sha_testow_obejmuje_wzorce():
    s = M.sha_testow()
    assert {"conftest.py", "pytest.ini", "test_k14_4.py", "fixtures/K01_5_wzorzec.json"} <= set(s)
    assert s["pytest.ini"] == sha(ROOT / "pytest.ini")


def test_brak_regresji(tmp_path):
    assert M.ocena_regresji(tmp_path / "nie_ma", KR, "k", TESTY)["kod"] == "E_BRAK_REGRESJI"


def test_dozwolone_pominiecie_tylko_z_listy(tmp_path):
    cz = [OK[0], [("test_b", "t1", "skipped")]]
    k = {**KR, "dozwolone_pominiecia": ["test_b.py::t1"]}
    assert M.ocena_regresji(_regr(tmp_path / "a", cz), k, "k", TESTY)["status"] == "PASS"
    k = {**KR, "dozwolone_pominiecia": ["test_b.py::t2"]}
    assert M.ocena_regresji(_regr(tmp_path / "b", cz), k, "k", TESTY)["status"] == "FAIL"


@pytest.fixture(scope="module")
def srodowisko():
    konf = copy.deepcopy(KONF)
    m = M.czytaj_macierz(ROOT / konf["macierz"])
    i = M.czytaj_index(ROOT / konf["index"])
    return konf, m, i, M.buduj(konf, m, {"T28": "PASS", "T52": "PASS"})


def kody(srodowisko, r=None, m=None, i=None, scena=None):
    konf, m0, i0, r0 = srodowisko
    return sorted({b["kod"] for b in M.weryfikuj(r or r0, konf, m or m0, i or i0, scena=scena)})


def test_czysty_raport_bez_niezgodnosci(srodowisko):
    assert kody(srodowisko) == []


def _wl(r, i):
    return next(x for x in r["wielkosci"] if x["id"] == i)


def _ww(r, n):
    return next(x for x in r["wiersze"] if x["nr"] == n)


ZMIANY = {  # recenzja R1, R2: każda pojedyncza zmiana gotowego raportu musi dać odmowę
    "run_id bez wiersza": (lambda r: _wl(r, "T_vol").update(run_id="K08.1-20261213T225537-035d5a14"), "E_RUN_ID"),
    "run_id None": (lambda r: _wl(r, "T_vol").update(run_id=None), "E_RUN_ID"),
    "run_id przy pliku spoza runs": (lambda r: _wl(r, "n19_luk").update(run_id="K08.1-20261213T225537-035d5a14"), "E_RUN_ID"),
    "typ": (lambda r: _wl(r, "cal_pik").update(typ="EXP"), "E_RAPORT"),
    "jednostka": (lambda r: _wl(r, "dp_luk").update(jednostka="MPa"), "E_RAPORT"),
    "zakres": (lambda r: _wl(r, "e3_pik").update(zakres="wszystkie rozdzielnice"), "E_RAPORT"),
    "liczba w tabeli": (lambda r: _wl(r, "u_max").update(tekst="3,00 mm"), "E_RAPORT"),
    "miejsce w pliku": (lambda r: _wl(r, "u_max")["pliki"][0].update(pole="inne"), "E_RAPORT"),
    "klasa blokady": (lambda r: _ww(r, 57).update(klasa="decyzja"), "E_RAPORT"),
    "FAIL jako zastąpiony": (lambda r: _ww(r, 158).update(obowiazuje="zastąpiony"), "E_RAPORT"),
    "bilans": (lambda r: r["bilans"].update(po={"PASS": 170}), "E_RAPORT"),
    "SHA macierzy": (lambda r: r.update(macierz_sha256="0" * 64), "E_RAPORT"),
    "dowody obcięte": (lambda r: next(z for z in r["zamkniecia"] if z["wiersz"] == 43).update(dowody=next(
        z for z in r["zamkniecia"] if z["wiersz"] == 43)["dowody"][:1]), "E_RAPORT"),
    "sekcje usunięte": (lambda r: r.update(sekcje=[]), "E_RAPORT"),
    "akapit bez szablonu": (lambda r: r["sekcje"][0]["akapity"].append("Błąd 1,5% PASS"), "E_RAPORT"),
    "nagłówek z liczbą": (lambda r: r["sekcje"][0].update(naglowek="Błąd 1,5%"), "E_RAPORT"),
    "FAIL bez przyczyny": (lambda r: _ww(r, 158).update(przyczyna=None), "E_STATUS")}


@pytest.mark.parametrize("n", list(ZMIANY))
def test_kazda_zmiana_raportu_odrzucona(srodowisko, n):
    r = copy.deepcopy(srodowisko[3])
    f, kod = ZMIANY[n]
    f(r)
    assert kody(srodowisko, r) == [kod]


def test_T28_z_przebiegu_nie_z_raportu(srodowisko):
    """Raport zbudowany z T28 = PASS przy T28 = BLOCKED w przebiegu jest odrzucony."""
    konf, m, i, r = srodowisko
    b = M.weryfikuj(r, konf, m, i, T={"T28": "BLOCKED", "T52": "PASS"})
    assert {x["kod"] for x in b} == {"E_STATUS"} and {x["id"] for x in b} == {45, 70}


def test_dowod_innego_testu_i_krotki_cytat(srodowisko):
    _, m, _, _ = srodowisko
    wiersze = {w["klucz"]: w for w in m}
    d = {"kryterium": "k", "wiersz": ["K07", "T21", "TECH syntetyczny (K07.1)"], "cytat": "TECH, dane syntetyczne"}
    assert M.sprawdz_dowody({"wiersz": ["K15", "T32", "x"], "dowody": [d]}, wiersze) == ["k: wiersz 114 innego testu i etapu"]
    assert M.sprawdz_dowody({"wiersz": ["K07", "T49", "x"], "dowody": [d]}, wiersze) == []
    assert M.sprawdz_dowody({"wiersz": ["K07", "T49", "x"], "dowody": [{**d, "cytat": "a"}]}, wiersze) == ["k: cytat za krótki"]


def test_status_wielkosci_bez_U95(srodowisko):
    """Status wielkości bez U95 pochodzi z wiersza macierzy; podmiana w raporcie daje E_STATUS (reguła e ± U95 jej nie widzi)."""
    r = copy.deepcopy(srodowisko[3])
    w = next(x for x in r["wielkosci"] if x["id"] == "dp_luk")
    assert w["U95"] is None and w["status"] == "FAIL"
    w["status"] = "PASS"
    assert kody(srodowisko, r) == ["E_STATUS"]


def test_zakaz_nieodebranego_przebiegu(srodowisko):
    i = {**srodowisko[2], "K07.2-20261213T211533-0b1d495d": "DEV_DIAGNOZA"}
    assert "E_RUN_ID" in kody(srodowisko, i=i)


def test_nowsza_odebrana_scena(srodowisko):
    assert kody(srodowisko, i={**srodowisko[2], "K14.3c-29990101T000000-aaaaaaaa": "ODEBRANY"}) == ["E_STARA_SCENA"]


def test_film_podmieniony(srodowisko, tmp_path):
    (tmp_path / "film").mkdir()
    src = ROOT / "runs" / SCENA
    (tmp_path / "results.json").write_bytes((src / "results.json").read_bytes())
    for f in ("combined", "temperature", "pressure"):
        (tmp_path / f"film/arc_flash_{f}.mp4").write_bytes((src / f"film/arc_flash_{f}.mp4").read_bytes())
    assert M.bramka_filmu(tmp_path)["status"] == "PASS"
    with open(tmp_path / "film/arc_flash_pressure.mp4", "ab") as f:
        f.write(b"\0")
    b = M.bramka_filmu(tmp_path)
    assert (b["status"], b["kod"], b["pliki"]["film/arc_flash_pressure.mp4"]) == ("BLOCKED", "E_BRAK_FILMU", "inny")
    assert kody(srodowisko, scena=tmp_path) == ["E_BRAK_FILMU"]


def test_macierz_po_zamknieciu(srodowisko):
    """Wydanie C4: ta sama konfiguracja na macierzy po close (zamknięcia zapisane) jest zgodna; sprzeczny status jest wykryty."""
    konf, m0, i0, r0 = srodowisko
    m = copy.deepcopy(m0)
    zam = {z["klucz"]: z["status"] for z in r0["zamkniecia"]}
    for w in m:
        w["status"] = zam.get(w["klucz"], w["status"])
    r = M.buduj(konf, m, {"T28": "PASS", "T52": "PASS"})
    assert kody(srodowisko, r, m) == [] and r["bilans"]["po"] == r0["bilans"]["po"]
    next(w for w in m if w["klucz"] == "K11|T23|EXP pierwsze otwarcie")["status"] = "PASS"
    assert kody(srodowisko, M.buduj(konf, m, {"T28": "PASS", "T52": "PASS"}), m) == ["E_STATUS"]


def test_dowod_wymaga_wiersza_PASS(srodowisko):
    konf, m0, _, _ = srodowisko
    m = copy.deepcopy(m0)
    next(w for w in m if w["klucz"] == "K11|T51|TECH syntetyczny (K11.1)")["status"] = "FAIL"
    st = {z["wiersz"]: z["status"] for z in M.zamkniecia(konf, m, {"T28": "PASS", "T52": "PASS"})}
    assert st[46] == st[59] == "BLOCKED" and st[42] == "PASS"
    assert M.sprawdz_dowody({"dowody": []}, {}) == ["brak dowodów"]


@pytest.mark.parametrize("t,ocz", [("Błąd {e3_pik} ± {e3_pik.U95} (D-V3-T09, K07.2, E1, 0D, v3)", 0), ("Błąd 3,1%", 1), ("Moc 5 MW", 1), ("52× większa", 1), ("Błąd E3.097 i A500 oraz K1.5", 3), ("Koniec w C4.", 0),
                                   ("Wiersz {wiersz:K15|T22|EXP E5}", 0)])
def test_liczby_w_tekscie(t, ocz):
    assert len(M.liczby_w_tekscie(t)) == ocz


def test_format_liczb():
    w = {"miejsca": 2, "jednostka": "%", "w_dol": False}
    assert M.fmt(w, 3.0969) == "3,10%" and M.fmt({**w, "jednostka": "K", "miejsca": 0}, 12069.4962) == "12 069 K"
    assert M.fmt({**w, "jednostka": "×", "miejsca": 0, "w_dol": True}, 123.9) == "123×" and M.fmt({**w, "jednostka": "1"}, -0.5) == "−0,50"


def test_wartosc_nieskonczona_odrzucona(srodowisko):
    konf, m, _, _ = srodowisko
    zr = M.Zrodla(konf, m)
    d = next(x for x in konf["wielkosci"] if x["id"] == "kp_cal")
    rel = zr.plik("K072")
    zr._json[rel] = {"wynik": {"kp_CAL": float("nan")}}
    with pytest.raises(M.RaportError, match="E_WARTOSC"):
        M.wielkosc(d, zr, {})
