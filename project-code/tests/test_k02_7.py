"""K02.7 (T27, część kosztowa: jawne założenie ceny D-KOSZT v1). Kryteria: raporty/K02_7_specyfikacja.md (C1–C5)."""
import datetime as dt
import json
from pathlib import Path

import pytest

from arcflash.koszt import session_cost
from arcflash.manifest import sha256_file

ROOT = Path(__file__).resolve().parent.parent
FX = ROOT / "tests/fixtures/T27/sesja_TECH.jsonl"
TAR = ROOT / "zrodla/taryfy/API-claude-opus-5-5-v1.json"
RATE = {"input": 4.0, "cache_write_5m": 5.0, "cache_write_1h": 8.0, "cache_read": 0.20, "output": 20.0}  # USD/MTok, ze strony cennika


def _variant(tmp_path, fn):
    rows = [json.loads(l) for l in FX.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        if r["type"] == "assistant":
            fn(r["message"]["usage"])
    p = tmp_path / "s.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return p


def test_tariff_matches_public_price_list():
    t = json.loads(TAR.read_text(encoding="utf-8"))
    assert t["stawki"] == RATE and t["waluta"] == "USD" and "ZAŁOŻENIE" in t["status"]


def test_C1_fixture_cost():
    """m3 jest z innego modelu (Sonnet) → suma nieustalona; część znana = m1 + m2 (uzupełnienie specyfikacji)."""
    c = session_cost(FX, TAR)
    assert c["tokeny"] == {"input": 6, "cache_write_5m": 100, "cache_write_1h": 1000, "cache_read": 4000, "output": 350}
    assert c["koszt_razem"] == "nieustalony" and c["wywolania_nieustalone"] == 1
    assert abs(c["koszt_czesc_znana"] - 0.011412) / 0.011412 <= 0.01
    assert any("claude-sonnet-5-5" in b["przyczyna"] for b in c["braki"])


def test_C1b_fixture_all_opus(tmp_path):
    rows = [json.loads(l) for l in FX.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        if r["type"] == "assistant":
            r["message"]["model"] = "claude-opus-5-5"
    p = tmp_path / "s.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    c = session_cost(p, TAR)
    assert abs(c["koszt_razem"] - 0.016324) / 0.016324 <= 0.01 and c["braki"] == []


def test_C2_missing_ttl_split_is_unknown(tmp_path):
    p = _variant(tmp_path, lambda u: u.pop("cache_creation", None) if u["cache_creation_input_tokens"] else None)
    c = session_cost(p, TAR)
    assert c["koszt_razem"] == "nieustalony" and c["wywolania_nieustalone"] == 2
    assert any("TTL" in b["przyczyna"] for b in c["braki"]) and any(b["pole"] == "koszt.razem" for b in c["braki"])


def test_C3_fast_mode_is_unknown(tmp_path):
    p = _variant(tmp_path, lambda u: u.update(speed="fast"))
    c = session_cost(p, TAR)
    assert c["koszt_razem"] == "nieustalony" and c["koszt_czesc_znana"] == 0 and c["wywolania_nieustalone"] == 3


def test_C4_real_sessions_independent(k027_run):
    """Niezależnie: suma po kategoriach z pliku sesji (pierwszy wpis każdego id), potem mnożenie przez stawki."""
    out, r = k027_run
    cut = dt.datetime.fromisoformat(r["cutoff_utc"])
    for sid, s in r["sesje"].items():
        seen, tok = set(), dict.fromkeys(RATE, 0)
        for l in Path(s["plik"]).read_text(encoding="utf-8").splitlines():
            x = json.loads(l) if l.strip() else {}
            if x.get("type") != "assistant":
                continue
            if dt.datetime.fromisoformat(x["timestamp"].replace("Z", "+00:00")) > cut or x["message"]["id"] in seen:
                continue
            seen.add(x["message"]["id"])
            u = x["message"]["usage"]
            tok["input"] += u["input_tokens"]; tok["output"] += u["output_tokens"]; tok["cache_read"] += u["cache_read_input_tokens"]
            tok["cache_write_5m"] += u["cache_creation"]["ephemeral_5m_input_tokens"]
            tok["cache_write_1h"] += u["cache_creation"]["ephemeral_1h_input_tokens"]
        exp = sum(tok[k] * RATE[k] / 1e6 for k in RATE)
        assert s["tokeny"] == tok, sid
        assert s["koszt_razem"] != "nieustalony" and abs(s["koszt_razem"] - exp) <= 0.01 * exp, sid


def test_C5_provenance(k027_run):
    out, r = k027_run
    for s in r["sesje"].values():
        assert s["taryfa"]["sha256"] == sha256_file(TAR) and s["taryfa"]["wersja"] == "v1" and "ZAŁOŻENIE" in s["taryfa"]["status"]
    assert "założenie" in r["razem"]["status"] and (out / "koszt.md").exists()
    assert r["spec"]["sha256"] == sha256_file(ROOT / r["spec"]["file"])
