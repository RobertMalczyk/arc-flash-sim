"""K01.4 (T35 Dataset Manager, TECH). Kryteria: raporty/K01_4_specyfikacja.md (D1–D7).

Wzorzec D1 z Katalogu T35 (rewizja 2): „Punkt (1 ms, 2 kPa) daje (0,001 s, 2 000 Pa) ze wskazaniem typu ciśnienia”.
"""
import json
import shutil
from pathlib import Path

import pytest

from arcflash.dataset import PRESSURE_TYPES, UnitError, build_registry, check_card, convert_point, load_cards
from arcflash.manifest import read_sums, sha256_file

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "inputs" / "energies-10-00294.pdf"
T_REF, P_REF, REL = 0.001, 2000.0, 1e-12


def _norm(t):
    return " ".join(t.replace("ﬁ", "fi").replace("ﬂ", "fl").split())


def _quotes(obj):
    if isinstance(obj, dict):
        if "cytat" in obj and isinstance(obj["cytat"], list):
            yield from obj["cytat"]
        for v in obj.values():
            yield from _quotes(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _quotes(v)


def _real_sources():
    reg = json.loads((ROOT / "zrodla" / "kanaly.json").read_text(encoding="utf-8"))
    cards = load_cards(ROOT / "zrodla" / "karty_prob")
    return reg, cards


# ---- D1 ----
def test_D1_point_to_SI_keeps_type(k014_run):
    d1 = k014_run[1]["points"]["D1"]
    assert sorted(d1) == sorted(PRESSURE_TYPES) and len(d1) == 3
    for typ, r in d1.items():
        assert abs(r["t_s"] - T_REF) / T_REF <= REL
        assert abs(r["p_Pa"] - P_REF) / P_REF <= REL
        assert r["typ_cisnienia"] == typ


def test_D1_direct_call():
    r = convert_point(1, "ms", 2, "kPa", "wzgledem_otoczenia")
    assert r == {"t_s": 0.001, "p_Pa": 2000.0, "typ_cisnienia": "wzgledem_otoczenia"}


# ---- D2 ----
def test_D2_bad_conversions_refused(k014_run):
    d2 = k014_run[1]["points"]["D2"]
    assert len(d2) == 5 and all(v["decyzja"] == "ODMOWA" for v in d2.values()), d2


@pytest.mark.parametrize("args", [(1, "ms", 2, "kPa", None), (1, "ms", 2, "kPa", ""), (1, "ms", 2, "kpa", "absolutne"),
                                  (1, "ms", 2, "ms", "absolutne"), (1, "kPa", 2, "kPa", "absolutne")])
def test_D2_direct_refusal(args):
    with pytest.raises(UnitError):
        convert_point(*args)


# ---- D3 ----
def test_D3_cards_all_fields_sourced(k014_run):
    d3 = k014_run[1]["D3_cards"]
    assert set(d3) == {"LI2017", "REF-BOX"}
    for k, c in d3.items():
        assert c["ok"] and c["problemy"] == {} and c["n_ze_zrodlem"] == c["n_pol"] > 0, (k, c)
    assert set(d3["LI2017"]["niepodane"]) >= {"cisnienie_otoczenia_wartosc", "polozenie_czujnika_wspolrzedne"}


def test_D3_quotes_verbatim_in_pdf():
    import fitz
    reg, cards = _real_sources()
    assert sha256_file(PDF) == cards["LI2017"]["publikacja"]["sha256"]
    doc = fitz.open(PDF)
    qs = list(_quotes(cards)) + list(_quotes(reg))
    missing = [q for q in qs if _norm(q["tekst"]) not in _norm(doc[q["strona"] - 1].get_text())]
    assert missing == [] and len(qs) >= 15


def test_D3_altered_quote_detected():
    import fitz
    page = _norm(fitz.open(PDF)[10].get_text())
    assert _norm("Time (ms) Pressure (kPa) Relative pressure") in page
    assert _norm("Time (ms) Pressure (kPa) Absolute pressure") not in page


def test_D3_pressure_type_from_source():
    _, cards = _real_sources()
    f = cards["LI2017"]["pola"]["typ_cisnienia"]
    assert f["wartosc"] == "przyrost"
    assert any("pressure rise" in q["tekst"] for q in f["zrodlo"]["cytat"])
    assert any("Relative pressure" in q["tekst"] for q in f["zrodlo"]["cytat"])


def test_D3_card_defects_detected(tmp_path):
    _, cards = _real_sources()
    c = json.loads(json.dumps(cards["REF-BOX"]))
    c["pola"]["przebieg_mocy"]["zrodlo"]["sha256"] = "0" * 64
    c["pola"]["nowe_pole"] = {"wartosc": 1}
    r = check_card(c, ROOT)
    assert not r["ok"] and set(r["problemy"]) == {"przebieg_mocy", "nowe_pole"}


# ---- D4 ----
def test_D4_real_registry_complete(k014_run):
    d4 = k014_run[1]["D4_registry"]
    assert d4["n_kwarantanna"] == 0 and d4["kwarantanna"] == []
    assert d4["n_przyjetych"] == d4["n_kanalow"] == 4
    assert d4["udzial_z_pochodzeniem"] == 1.0 and d4["udzial_cisnienia_z_typem"] == 1.0
    assert sorted(d4["przyjete_id"]) == ["LI-dp", "LI-i", "LI-u", "REFBOX-P"]


def test_D4_cards_and_registry_consistent():
    reg, cards = _real_sources()
    ids = {c["kanal_id"] for c in reg["kanaly"]}
    assert ids == {k for c in cards.values() for k in c["kanaly"]}
    dp = next(c for c in reg["kanaly"] if c["kanal_id"] == "LI-dp")
    assert dp["typ_cisnienia"] == cards["LI2017"]["pola"]["typ_cisnienia"]["wartosc"] == "przyrost"


def test_D4_power_channel_matches_start_data():
    sums = read_sums(ROOT / "inputs" / "startowe" / "SHA256SUMS")
    reg, _ = _real_sources()
    p = next(c for c in reg["kanaly"] if c["kanal_id"] == "REFBOX-P")
    assert p["pochodzenie"]["sha256"] == sums["models/REF-BOX/power.csv"]
    head = (ROOT / p["dane"]).read_text(encoding="utf-8").splitlines()[0].strip()
    assert head == "t_s,P_W" and p["jednostka"] == "W" and p["jednostka_czasu"] == "s"


# ---- D5 ----
def test_D5_fixtures_quarantined(k014_run):
    d5 = k014_run[1]["D5_fixtures"]
    bad = {k: v for k, v in d5["ocena"].items() if not v["zgodne"]}
    assert bad == {}, bad
    defects = [k for k, v in d5["ocena"].items() if v["wynik"] == "KWARANTANNA"]
    assert len(defects) == 5 and d5["n_kwarantanna"] == 6  # F4: oba wystąpienia
    assert sorted(d5["przyjete_id"]) == ["FIX-F0-poprawny", "LI-dp", "LI-i", "LI-u", "REFBOX-P"]


def test_D5_quarantine_file_only_technical(k014_run):
    q = json.loads((k014_run[0] / "kwarantanna_fixture_TECH.json").read_text(encoding="utf-8"))
    assert len(q) == 6 and all(x["kanal"].get("techniczny") is True for x in q)


def test_D5_missing_provenance_quarantined():
    reg, cards = _real_sources()
    chans = json.loads(json.dumps(reg["kanaly"]))
    chans[0]["pochodzenie"] = {}
    r = build_registry(chans, cards, ROOT)
    assert r["n_kwarantanna"] == 1 and r["kwarantanna"][0]["kanal"]["kanal_id"] == chans[0]["kanal_id"]


# ---- D6 ----
def _numeric_lists(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _numeric_lists(v, f"{path}/{k}")
    elif isinstance(obj, list):
        if sum(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj) >= 2:
            yield path
        for i, v in enumerate(obj):
            yield from _numeric_lists(v, f"{path}[{i}]")


def test_D6_no_curve_data_and_no_technical_entries():
    reg, cards = _real_sources()
    assert list(_numeric_lists(reg)) == [] and list(_numeric_lists(cards)) == []
    blob = json.dumps([reg, cards], ensure_ascii=False)
    assert '"techniczny"' not in blob and "TECH fixture" not in blob
    for k in ("punkty", "krzywa", "wartosci", "data", "samples"):
        assert f'"{k}"' not in blob
    for c in reg["kanaly"]:
        if c["charakter"] == "pomiar":
            assert c["dane"].startswith("brak w projekcie")


# ---- przebieg ----
def test_run_record(k014_run):
    out, r = k014_run
    assert r["spec"]["sha256"] == sha256_file(ROOT / r["spec"]["file"])
    assert r["registry"]["sha256"] == sha256_file(out / "kanaly.snapshot.json")
    for k, c in r["cards"].items():
        assert c["sha256"] == sha256_file(out / "karty_prob" / f"{k}.json")
    assert len(r["code_sha256"]) == 64 and "arcflash.k01_4" in r["command"]
    assert "D03 v2" in r["poza_zakresem"]["T35_0_kolizji_TEST_HOLD"]
    assert (out / "rejestr_kanalow.md").exists()
