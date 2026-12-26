"""K01.8 — T35: krzywa „Calculated” rys. 14 Li (symulacja autorów, D-DIGIT v3). Kryteria: raporty/K01_8_specyfikacja.md (C1–C6).
Odczyt niezależny: test czyta CSV i kartę, sam liczy rozrzut A–B, średnią ważoną pokryciem (spec. C2, uzupełnienie) i dₖ C3.
Karta i spec. = SHA256 z rejestru pracy sprzed przebiegu."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from tests.test_k01_7 import PDF_REL, PDF_SHA, csv, odl, plik, shaf

ROOT = Path(__file__).resolve().parents[1]
SPEC_REL = "raporty/K01_8_specyfikacja.md"
KARTA_REL = "zrodla/karty_rysunkow/LI2017/LI-14c.json"
KANAL = "LI-E1-dp14-calc"
CHARAKTER = "symulacja (model autorów Li 2017, digitalizacja rysunku publikacji)"
CYTAT_C2 = "the average pressure rise obtained by measurement and calculation are about 18.37 and 17.89 kPa"


def sr_pokrycia(t, y, a, b):
    """Własna średnia testu: po odcinkach o t[i] < t[i+1], pole części wspólnej z [a, b] / suma szerokości tych części."""
    pole = szer = 0.0
    for i in range(len(t) - 1):
        if t[i + 1] <= t[i]:
            continue
        lo, hi = max(t[i], a), min(t[i + 1], b)
        if hi <= lo:
            continue
        f = lambda x: y[i] + (y[i + 1] - y[i]) * (x - t[i]) / (t[i + 1] - t[i])
        pole += 0.5 * (f(lo) + f(hi)) * (hi - lo)
        szer += hi - lo
    return pole / szer


def zamrozone() -> dict:
    sha = {}
    for ln in (ROOT / "rejestr/praca_ai.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            e = json.loads(ln)
            if e.get("zadanie") == "K01.8" and "sha256" in e:
                sha.update(e["sha256"])
    return sha


@pytest.fixture(scope="module")
def run(k018_run):
    return k018_run


def kanal(run):
    out, r = run
    assert KANAL in r["kanaly"], "brak kanału"
    v = r["kanaly"][KANAL]
    assert v["status"] == "przyjety", (v["status"], v.get("kody"))
    return v


def test_W_srodowisko_higiena_karta(run):
    out, r = run
    assert r["env"]["pymupdf"] == "1.27.2.3" and r["env"]["matplotlib"] == "3.10.8" and r["env"].get("scipy")
    zam = zamrozone()
    assert r["spec"]["sha256"] == shaf(ROOT / SPEC_REL) == zam[SPEC_REL], "spec. inna niż zarejestrowana"
    assert r["wejscia_sha256"][KARTA_REL] == zam[KARTA_REL] == shaf(ROOT / KARTA_REL), "karta inna niż zarejestrowana"
    assert r["wejscia_sha256"] == r["wejscia_sha256_po"] and r["wejscia_sha256"][PDF_REL] == PDF_SHA
    assert r["audyt_otwarc"]["pod_tests"] == [] and PDF_REL in r["audyt_otwarc"]["pliki"]
    assert "blad" not in r["rysunki"]["LI-14c"], r["rysunki"]["LI-14c"].get("blad")
    from PIL import Image
    p = out / "K01_8_nakladka.png"
    assert p.is_file() and Image.open(p).size[0] >= 1000


def test_C1_dwie_ekstrakcje(run):
    out, r = run
    v = kanal(run)
    _, tA, yA = csv(plik(out, v["pliki"]["A"]["plik"]))
    _, tB, yB = csv(plik(out, v["pliki"]["B"]["plik"]))
    d = odl(tB, yB, tA, yA, v["rozpietosc_SI"]["x"], v["rozpietosc_SI"]["y"]) * 100
    assert abs(v["rozrzut_AB"]["max_pp"] - d.max()) <= 1e-9 and d.max() <= 0.5, d.max()
    for m in ("A", "B"):
        for o in ("x", "lewa"):
            assert v["kalibracja"][m][o]["n_podzialek"] >= 3, (m, o)
    assert r["kontrole"]["C1"] == {"n_kanalow": 1, "n_przyjetych": 1, "status": "PASS"}


def test_C2_wartosc_cytowana(run):
    out, r = run
    v = kanal(run)
    _, tA, yA = csv(plik(out, v["pliki"]["A"]["plik"]))
    m = sr_pokrycia(tA, yA, 55e-3, 60e-3)
    c = r["kontrole"]["C2"]
    assert c["okno_s"] == [55e-3, 60e-3] and c["cytat_SI"] == 17890.0 and c["cytat"]["tekst"] == CYTAT_C2
    assert abs(c["srednia_SI"] - m) <= 1e-6, (c["srednia_SI"], m)
    assert c["status"] == ("PASS" if abs(m - 17890.0) <= 0.10 * 17890.0 else "FAIL"), (c["status"], m)
    assert r["status_kontroli_przebiegu"] == ("PASS" if c["status"] == "PASS" else "FAIL")


def test_C3_roznica_z_pomiarem(run):
    out, r = run
    v = kanal(run)
    c = r["kontrole"]["C3"]
    p = ROOT / c["pomiar"]["plik"]
    assert c["pomiar"]["kanal"] == "LI-E1-dp14" and c["pomiar"]["sha256"] == shaf(p) == r["wejscia_sha256"][c["pomiar"]["plik"]]
    _, tc, yc = csv(plik(out, v["pliki"]["A"]["plik"]))
    _, tm, ym = csv(p)
    assert len(c["okna"]) == 12
    for k, x in enumerate(c["okna"]):
        a, b = k * 5e-3, (k + 1) * 5e-3
        d = sr_pokrycia(tc, yc, a, b) - sr_pokrycia(tm, ym, a, b)
        assert x["okno_s"] == [a, b] and abs(x["d_SI"] - d) <= 1e-6, (k, x["d_SI"], d)
    assert abs(c["max_abs_d_SI"] - max(abs(x["d_SI"]) for x in c["okna"])) <= 1e-9


def test_C4_karta_i_rejestr(run):
    out, r = run
    v = kanal(run)
    import fitz
    doc = fitz.open(ROOT / PDF_REL)
    tekst = {i + 1: re.sub(r"\s+", " ", doc[i].get_text()) for i in range(doc.page_count)}
    doc.close()
    assert v["pdf"] == PDF_REL and v["sha256_pdf"] == PDF_SHA and v["strona"] == 13 and v["karta"] == "LI-14c"
    assert v["strzal"]["strzal"] == "E1" and v["strzal"]["napiecie_ladowania_kV"] == 6.0 and v["rejestr"]["strzal"] == "E1"
    assert v["charakter"] == CHARAKTER and v["rejestr"]["charakter"] == CHARAKTER, (v.get("charakter"), v["rejestr"].get("charakter"))
    assert v["typ_cisnienia"] == "przyrost" and v["rejestr"]["typ_cisnienia"] == "przyrost"
    for cyt in v["cytaty"].values():
        assert cyt["tekst"] in tekst[cyt["strona"]], cyt
    assert v["podpis"]["tekst"] in tekst[13]
    for m in ("A", "B"):
        assert v["pliki"][m]["naglowek"] == "t_s,cisnienie_Pa" and shaf(plik(out, v["pliki"][m]["plik"])) == v["pliki"][m]["sha256"]
    rej = json.loads((out / "rejestr.json").read_text(encoding="utf-8"))
    assert (rej["n_kanalow"], rej["n_przyjetych"], rej["n_kwarantanna"]) == (1, 1, 0), rej
    assert rej["udzial_z_pochodzeniem"] == 1.0 and rej["udzial_cisnienia_z_typem"] == 1.0
    assert [c["kanal_id"] for c in rej["przyjete"]] == [KANAL] and rej["przyjete"][0]["charakter"] == CHARAKTER
    kp_ = json.loads((out / "karty_pochodzenia.json").read_text(encoding="utf-8"))
    assert [c["kanal_id"] for c in kp_] == [KANAL] and kp_[0]["charakter"] == CHARAKTER


def test_C6_skladniki(run):
    out, r = run
    v = kanal(run)
    s = json.loads((out / "skladniki_U95.json").read_text(encoding="utf-8"))[KANAL]
    assert s["rozrzut_AB"]["max_pp"] == v["rozrzut_AB"]["max_pp"]
    if v["rozrzut_AB"]["max_abs_dy_SI"] is None or not np.isfinite(v["rozrzut_AB"]["max_abs_dy_SI"]):
        assert s["rozrzut_AB"]["max_abs_dy_SI"] is None and s["rozrzut_AB"].get("powod_braku")
    if v["rozrzut_okna"]["max_abs_SI"] is None:
        assert s["rozrzut_okienkowy"].get("powod_braku")
    for m in ("A", "B"):
        for o in ("x", "lewa"):
            assert s["reszta_kalibracji_pp"][m][o] == v["kalibracja"][m][o]["reszta_max_pp"]
