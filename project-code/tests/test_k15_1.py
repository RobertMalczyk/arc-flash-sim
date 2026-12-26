"""K15.1 (B1) — kwalifikacja źródeł V3: S08 NIST TN 2188 (E5), S04 Togay (E8, N3) (T35, A03).
Kryteria: raporty/K15_1_specyfikacja.md (K1–K9, X1–X8, TECH §9). Odczyt niezależny: test sam liczy SHA, sam wyciąga tekst PDF
(PyMuPDF) i sprawdza każdy cytat i liczbę własną normalizacją N, sam przechodzi karty i przelicza statusy W1–W9, klasę geometrii
i R-MECH ze stałych przepisanych ze spec. §1–§3 (nie importuje reguły z kodu). Brak źródła → pytest.fail."""
import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC_REL = "raporty/K15_1_specyfikacja.md"
SRC = {"S08": ("inputs/S08/NIST.TN.2188.pdf", "inputs/S08/zrodlo.json", "zrodla/NIST_TN2188_wyciag.json", "zrodla/karty_V3/NIST-2-19.json",
               "pobranie_S08", "a7f04b4ddead132c3bd58f8d9ecb7feecb9fc2896a51b146b4dfb2bbc93fefae"),
       "S04": ("inputs/S04/electrica-2026-25213.pdf", "inputs/S04/zrodlo.json", "zrodla/Togay2026_wyciag.json", "zrodla/karty_V3/TOGAY.json",
               "pobranie_S04", "3084f875b55a5640779cb23486f5419c2e679a7a009e95b4d33ea52d5e67e8ea")}
REJ1 = ("zrodla/rejestr_rodzin.json", "30688571e6046b3045b0edbf6112342c789618a176e228d0d3ed78e19371bde6")
REJ2 = ("zrodla/rejestr_rodzin_v2.json", "c0cd710a8662b9e878c3a142001fda1cc76dd59fe7085c650088a7aaa1ba1d58")
REJ3 = "zrodla/rejestr_rodzin_v3.json"
# spec. §4 — tabela jednostek
JEDN = {"in": 0.0254, "ft": 0.3048, "mm": 0.001, "cm": 0.01, "m": 1.0, "kA": 1000.0, "kV": 1000.0, "MJ": 1e6, "kJ": 1000.0, "s": 1.0,
        "ms": 0.001, "psi": 6894.757293168361, "kPa": 1000.0}
# spec. §1 — pola istotne, założenia dopuszczalne, źródła, zależności
TAB = {
    "W1": (["S08"], ["geometria.przedzialy", "czujniki_p", "rysunek_p", "zegar_t0", "okno.zmiana_geometrii"], ["p0", "T0", "pasmo_czujnika"], ["W2"]),
    "W2": (["S08"], ["rysunek_P", "port_pomiaru"], ["E_calk"], []),
    "W3": (["S08", "S04"], ["odciazenie.mechanizm", "odciazenie.polozenie", "odciazenie.wymiary_lub_pole"], ["odciazenie.chwila_otwarcia"], []),
    "W4": (["S04"], ["panel", "panel.wymiary", "panel.grubosc", "material", "podpory", "u_res", "pomiar_u.metoda_dokladnosc", "proba",
                     "wejscie_energii_proby", "geometria.przedzialy", "odciazenie.w_probie"], [], []),
    "W5": (["S04"], ["panel.wymiary", "panel.grubosc", "material_modelu", "podpory_modelu", "obciazenie_modelu", "u_FEA", "stan_klap"], [], []),
    "W6": (["S04"], ["rysunek_p_CFD", "wejscie_mocy_modelu", "geometria.przedzialy", "odciazenie_modelu"], ["p0", "T0"], []),
    "W7": (["S08", "S04"], ["czujnik_T_gazu"], [], []),
    "W8": (["S04", "S08"], ["pomiar_u_t"], [], []),
    "W9": (["S04", "S08"], ["klapa.wymiary", "klapa.os_zawiasu"], ["klapa.masa_lub_J", "klapa.prog_zwolnienia"], []),
}
GEOM = {"geometria.przedzialy", "czujniki_p", "odciazenie.polozenie", "odciazenie.wymiary_lub_pole", "panel.wymiary", "panel.grubosc",
        "klapa.wymiary", "klapa.os_zawiasu"}
PODAJE = {"publikacja podaje", "publikacja podaje (render)"}
X_KODY = {"X1": "E_PDF", "X2": "E_CYTAT", "X3": "E_WARTOSC", "X4": "E_POCHODZENIE", "X5": "E_ETYKIETA", "X6": "E_ZRODLO", "X7": "S_BLOCKED",
          "X8": "E_REJESTR"}


def zrodlo(rel: str) -> Path:
    p = ROOT / rel
    if not p.exists():
        pytest.fail(f"brak pliku źródłowego {rel}")
    return p


def shaf(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def js(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def n_(s: str) -> str:                       # spec. §4 N
    return " ".join(unicodedata.normalize("NFKC", s).replace("­", "").split())


def bez_p(s: str) -> str:
    return re.sub(r"(?<=[^\W\d_])- (?=[^\W\d_])", "", s)


def znajdz(c: str, strona: str) -> bool:
    return n_(c) in strona or bez_p(n_(c)) in bez_p(strona)


_STRONY: dict = {}


def strony(s: str) -> list[str]:
    if s not in _STRONY:
        import fitz
        with fitz.open(str(zrodlo(SRC[s][0]))) as d:
            _STRONY[s] = [n_(p.get_text()) for p in d]
    return _STRONY[s]


def et(k, f):
    p = k["pola"].get(f)
    return None if p is None else p["pochodzenie"].get("etykieta")


def status_niezalezny(karty: dict) -> dict:
    glob, out = {}, {}
    for w in ("W2", "W1", "W3", "W4", "W5", "W6", "W7", "W8", "W9"):
        zr, ist, zal, dep = TAB[w]
        per = {}
        for s in zr:
            k = karty[s]
            br = [f for f in ist if et(k, f) not in PODAJE] + [f for f in zal if et(k, f) is None] + [d for d in dep if glob.get(d) != "ocenialna"]
            st = "ocenialna" if not br else ("tylko E — scenariusz zadany" if w == "W2" and et(k, "E_calk") in PODAJE else "BLOCKED")
            per[s] = (st, br)
        sts = [v[0] for v in per.values()]
        glob[w] = "ocenialna" if "ocenialna" in sts else ("tylko E — scenariusz zadany" if "tylko E — scenariusz zadany" in sts else "BLOCKED")
        out[w] = (glob[w], per)
    return out


@pytest.fixture(scope="module")
def R(k151_run):
    return k151_run


@pytest.fixture(scope="module")
def W():
    return {s: js(zrodlo(v[2])) for s, v in SRC.items()}


@pytest.fixture(scope="module")
def KR():
    return {s: js(zrodlo(v[3])) for s, v in SRC.items()}


def test_K1_pdf(R, W):
    out, r = R
    assert r["kontrole"]["K1"]["status"] == "PASS"
    wp = [json.loads(x) for x in zrodlo("rejestr/praca_ai.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    for s, (pdf, zr, *_r, rodz, sha) in SRC.items():
        b = zrodlo(pdf).read_bytes()
        assert b.startswith(b"%PDF") and hashlib.sha256(b).hexdigest() == sha == js(zrodlo(zr))["sha256"] == W[s]["sha256"]
        assert len(b) == js(zrodlo(zr))["rozmiar_B"]
        pob = [w for w in wp if w.get("zadanie") == "K15.1" and w.get("rodzaj") == rodz]
        assert pob and all(w["sha256"] == sha for w in pob)
        assert r["kontrole"]["K1"][s]["sha_pliku"] == sha
        assert shaf(out / "wejscia" / pdf) == sha                        # kopia wejścia w przebiegu


def test_K2_cytaty(R, W):
    out, r = R
    assert r["kontrole"]["K2"]["status"] == "PASS"
    for s in SRC:
        S = strony(s)
        tekst = {k: c for k, c in W[s]["cytaty"].items() if not c.get("render")}
        for k, c in tekst.items():
            assert znajdz(c["tekst"], S[c["strona_pdf"] - 1]), f"{s}:{k}"
        assert r["kontrole"]["K2"][s]["n_tekstowych"] == len(tekst)
        assert r["kontrole"]["K2"][s]["n_render"] == len(W[s]["cytaty"]) - len(tekst)


def test_K3_liczby(R, W):
    out, r = R
    assert r["kontrole"]["K3"]["status"] == "PASS"
    for s in SRC:
        for k, w in W[s]["wielkosci"].items():
            assert n_(w["zapis"]) in n_(W[s]["cytaty"][w["cytat"]]["tekst"]), f"{s}:{k}"
            assert float(w["zapis"].replace(",", "")) == w["wartosc_zrodla"]
            assert w["jednostka_zrodla"] in JEDN
            assert r["kontrole"]["K3"][s]["wielkosci"][k]["SI"] == pytest.approx(w["wartosc_zrodla"] * JEDN[w["jednostka_zrodla"]], rel=1e-15)


def test_K4_karty(R, W, KR):
    out, r = R
    assert r["kontrole"]["K4"]["status"] == "PASS"
    for s in SRC:
        k, wy = KR[s], W[s]
        assert k["zrodlo"]["sha256_pdf"] == SRC[s][5]
        ety = {}
        for nazwa, p in k["pola"].items():
            po = p["pochodzenie"]
            e = po["etykieta"]
            ety[e] = ety.get(e, 0) + 1
            if e in PODAJE:
                assert po.get("cytat"), nazwa
            elif e == "wybór agenta":
                assert po.get("uzasadnienie") and po.get("wplyw"), nazwa
            else:
                assert e == "publikacja nie podaje" and po.get("wplyw") and (po.get("brak") or po.get("zalozenie")), nazwa
            for c in ([po["cytat"]] if isinstance(po.get("cytat"), str) else po.get("cytat") or []):
                assert c in wy["cytaty"], (nazwa, c)
            kl = p.get("klucze_wyciagu") or ([p["klucz_wyciagu"]] if "klucz_wyciagu" in p else [])
            vals = p["wartosc"] if len(kl) > 1 else ([p["wartosc"]] if kl else [])
            for kk, v in zip(kl, vals, strict=True):
                si = wy["wielkosci"][kk]["wartosc_zrodla"] * JEDN[wy["wielkosci"][kk]["jednostka_zrodla"]]
                assert v == pytest.approx(si, rel=1e-12), (nazwa, kk)
        assert r["kontrole"]["K4"][s]["n_pol"] == len(k["pola"])
        assert {a: b for a, b in r["kontrole"]["K4"][s]["etykiety"].items() if b} == ety


def test_K5_statusy(R, KR):
    out, r = R
    K5 = r["kontrole"]["K5"]
    assert K5["status"] == "PASS"
    nz = status_niezalezny(KR)
    assert set(K5["wielkosci"]) == set(TAB)
    for w, (g, per) in nz.items():
        assert K5["wielkosci"][w]["status"] == g, w
        for s, (st, br) in per.items():
            z = K5["wielkosci"][w]["zrodla"][s]
            assert z["status"] == st, (w, s)
            assert [b["pole"] for b in z["braki"]] == br, (w, s)
            if st != "ocenialna":
                assert z["braki"] and all(b["brak"] and b["odblokowanie"] for b in z["braki"])
    assert r["odbior"]["statusy"] == {w: v[0] for w, v in nz.items()}
    with open(out / "wielkosci_V3.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(x["ID"], x["status"]) for x in rows] == [(w, nz[w][0]) for w in sorted(nz)]


def test_K6_klasy_rmech(R, KR):
    out, r = R
    K6 = r["kontrole"]["K6"]
    assert K6["status"] == "PASS"
    for s, k in KR.items():
        pola = {f for w, (zr, ist, _z, _d) in TAB.items() if s in zr for f in ist if f in GEOM and f in k["pola"]}
        kl = "benchmark" if pola and all(et(k, f) in PODAJE for f in pola) else "demo"
        assert K6["klasy"][s]["klasa"] == kl and set(K6["klasy"][s]["pola_geometrii"]) == pola
    nz = status_niezalezny(KR)
    m8 = KR["S08"]["pola"]["odciazenie.mechanizm"]
    mech = m8["wartosc"] if m8["pochodzenie"]["etykieta"] in PODAJE else None
    jedna = nz["W1"][1]["S08"][0] == "ocenialna" and mech == "zawias" and K6["klasy"]["S08"]["klasa"] == "benchmark"
    assert K6["R_MECH"]["jedna_geometria"] is jedna == r["odbior"]["jedna_geometria"]
    assert K6["R_MECH"]["decyzja"] == (None if jedna else "wymagana decyzja D01 v2 (zakres V3)")


def test_K7_rejestr(R):
    out, r = R
    assert r["kontrole"]["K7"]["status"] == "PASS"
    assert shaf(zrodlo(REJ1[0])) == REJ1[1] and shaf(zrodlo(REJ2[0])) == REJ2[1]
    reg = js(zrodlo(REJ3))
    assert reg["wersja"] == 3 and reg["poprzednia"]["sha256"] == REJ2[1]
    role = {e["exp_id"]: (f["family_id"], e["rola"]) for f in reg["rodziny"] for e in f["eksperymenty"]}
    assert role["E5"] == ("NIST-TN2188", "TEST") and role["E8"] == ("Togay", "TEST") and role["N3"] == ("Togay", "TEST")
    assert role["E1"] == ("Li2017", "CAL") and role["E3"] == ("Tanaka", "TEST")
    fam = {f["family_id"]: f for f in reg["rodziny"]}
    for f, s in (("NIST-TN2188", "S08"), ("Togay", "S04")):
        assert [p["sha256"] for p in fam[f]["publikacje"]] == [SRC[s][5]]
    assert not any(f.startswith("NIEUSTALONA-E5") or f.startswith("NIEUSTALONA-E8") or f.startswith("NIEUSTALONA-N3") for f in fam)
    from arcflash.partition import check_partition
    assert check_partition(reg)["n_kolizji"] == 0
    assert r["kontrole"]["K7"]["odczyty_bramki"] == 0 and all(r["kontrole"]["K7"]["odmowy"].values())


def test_K8_zakazy(R):
    out, r = R
    A = r["audyt_otwarc"]
    assert not [p for p in A["pliki"] if p.startswith("inputs/S07") or p.startswith("tests/") or "technical-oracles" in p]
    pliki = [p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()]
    assert [p for p in pliki if p.endswith(".csv")] == ["wielkosci_V3.csv"]
    render = sorted(f"render/{s}_{k}.png" for s in SRC for k, c in js(zrodlo(SRC[s][2]))["cytaty"].items() if c.get("render"))
    assert sorted(p for p in pliki if p.endswith(".png")) == render
    assert r["kontrole"]["K8"]["status"] == "PASS" and r["blad"] is None


def test_K9_bledne(R, KR):
    out, r = R
    K9 = r["kontrole"]["K9"]
    assert K9["status"] == "PASS" and K9["n_ok"] == K9["n"] == 8
    for x, kod in X_KODY.items():
        assert K9["przypadki"][x]["status"] == "ODMOWA" and K9["przypadki"][x]["kod"] == kod, x
    d = out / "bledne"
    a, b = zrodlo(SRC["S08"][0]).read_bytes(), (d / "X1.pdf").read_bytes()
    assert len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1
    w2 = js(d / "X2_wyciag_S04.json")
    c = w2["cytaty"][K9["zmienione"]["X2"]]
    assert not znajdz(c["tekst"], strony("S04")[c["strona_pdf"] - 1])
    w3 = js(d / "X3_wyciag_S08.json")
    q = w3["wielkosci"][K9["zmienione"]["X3"]]
    assert n_(q["zapis"]) not in n_(w3["cytaty"][q["cytat"]]["tekst"])
    k7 = js(d / "X7_karta.json")
    p7 = K9["zmienione"]["X7"]
    assert et(KR["S08"], p7) in PODAJE and et(k7, p7) == "publikacja nie podaje"
    st = status_niezalezny({"S08": k7, "S04": KR["S04"]})["W1"]
    assert st[0] == "BLOCKED" and p7 in st[1]["S08"][1]
    r8 = js(d / "X8_rejestr.json")
    assert any(e["exp_id"] == "E5" and e["rola"] == "CAL" for f in r8["rodziny"] for e in f["eksperymenty"])


def test_odbior_i_wejscia(R):
    out, r = R
    assert r["odbior"]["T35"] == "PASS" and all(r["kontrole"][f"K{i}"]["status"] == "PASS" for i in range(1, 10))
    assert r["spec"]["sha256"] == shaf(zrodlo(SPEC_REL))
    for rel, sha in r["wejscia_sha256"].items():
        assert shaf(zrodlo(rel)) == sha == shaf(out / "wejscia" / rel), rel


# ---------------- TECH: warstwa definicji (syntetyczne) ----------------
def test_TECH_regula_statusu():
    from arcflash.k15_1 import status_zrodla
    pol = lambda e: {"wartosc": 1, "pochodzenie": {"etykieta": e, "cytat": "x", "brak": "b", "wplyw": "w"}}   # noqa: E731
    k = {"pola": {f: pol("publikacja podaje") for f in TAB["W1"][1] + TAB["W1"][2]}}
    assert status_zrodla("W1", k, {"W2": "ocenialna"})["status"] == "ocenialna"
    k["pola"]["zegar_t0"] = pol("publikacja nie podaje")
    s = status_zrodla("W1", k, {"W2": "ocenialna"})
    assert s["status"] == "BLOCKED" and [b["pole"] for b in s["braki"]] == ["zegar_t0"]
    k["pola"]["zegar_t0"] = pol("publikacja podaje")
    assert [b["pole"] for b in status_zrodla("W1", k, {"W2": "tylko E — scenariusz zadany"})["braki"]] == ["W2"]
    k2 = {"pola": {"rysunek_P": pol("publikacja nie podaje"), "port_pomiaru": pol("publikacja podaje"), "E_calk": pol("publikacja podaje")}}
    assert status_zrodla("W2", k2, {})["status"] == "tylko E — scenariusz zadany"


def test_TECH_normalizacja_N():
    from arcflash.k15_1 import cytat_w_tekscie, norm
    strona = norm("The pressure meas-\nurement was made with a transducer.")
    assert cytat_w_tekscie("pressure measurement was made", strona) == "N2"
    assert cytat_w_tekscie("The pressure meas- urement", strona) == "N1"
    assert cytat_w_tekscie("pressure measurenent was made", strona) is None
