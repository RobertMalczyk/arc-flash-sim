"""Koszt pracy AI według taryfy (K02.7, T27): jawne założenie ceny (D-KOSZT v1), nie faktyczny koszt.

Wywołanie spoza warunków taryfy lub bez podziału zapisu cache na TTL dostaje koszt "nieustalony" z wpisem w braki.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from .audyt import ts
from .manifest import sha256_file
from .monitor import NIEUSTALONY

KAT = ("input", "cache_write_5m", "cache_write_1h", "cache_read", "output")


def calls(path: Path, cutoff: dt.datetime | None = None) -> dict[str, dict]:
    """Unikalne wywołania modelu (po message.id) z sesji Claude Code."""
    out: dict[str, dict] = {}
    for l in Path(path).read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get("type") != "assistant" or not r.get("timestamp") or (cutoff and ts(r["timestamp"]) > cutoff):
            continue
        m = r["message"]
        out.setdefault(m["id"], {"model": m.get("model"), "usage": m.get("usage", {}), "czas": r["timestamp"]})
    return out


def call_tokens(u: dict) -> tuple[dict, list[str]]:
    problems = []
    cc = u.get("cache_creation")
    total_cc = u.get("cache_creation_input_tokens", 0) or 0
    if cc is None or (cc.get("ephemeral_5m_input_tokens", 0) + cc.get("ephemeral_1h_input_tokens", 0)) != total_cc:
        problems.append("zapis cache bez zgodnego podziału na TTL")
        cc = {}
    tok = {"input": u.get("input_tokens", 0) or 0, "cache_write_5m": cc.get("ephemeral_5m_input_tokens", 0),
           "cache_write_1h": cc.get("ephemeral_1h_input_tokens", 0), "cache_read": u.get("cache_read_input_tokens", 0) or 0,
           "output": u.get("output_tokens", 0) or 0}
    return tok, problems


def session_cost(path: Path, tariff_path: Path, cutoff: dt.datetime | None = None) -> dict:
    tariff = json.loads(Path(tariff_path).read_text(encoding="utf-8"))
    st, war = tariff["stawki"], tariff["warunki"]
    known = {k: 0.0 for k in KAT}
    tokens = {k: 0 for k in KAT}
    braki, n_unknown = [], 0
    cs = calls(path, cutoff)
    for cid, c in cs.items():
        u = c["usage"]
        tok, probs = call_tokens(u)
        if c["model"] != tariff["model"]:
            probs.append(f"model {c['model']} spoza taryfy")
        if (u.get("speed") or "standard") != war["speed"]:
            probs.append(f"speed={u.get('speed')}")
        if (u.get("inference_geo") or "global") != war["inference_geo"]:
            probs.append(f"inference_geo={u.get('inference_geo')}")
        stu = u.get("server_tool_use") or {}
        if (stu.get("web_search_requests") or 0) > 0:
            probs.append("płatne wyszukiwanie w sieci")
        for k in KAT:
            tokens[k] += tok[k]
        if probs:
            n_unknown += 1
            braki.append({"pole": f"koszt.wywolanie.{cid}", "przyczyna": "; ".join(probs)})
            continue
        for k in KAT:
            known[k] += tok[k] * st[k] / 1e6
    part = sum(known.values())
    razem = NIEUSTALONY if n_unknown else part
    if n_unknown:
        braki.append({"pole": "koszt.razem", "przyczyna": f"{n_unknown} wywołań bez ustalonej ceny; część znana podana osobno"})
    return {"sesja": Path(path).stem, "wywolania": len(cs), "wywolania_nieustalone": n_unknown, "tokeny": tokens,
            "koszt_kategorie": known, "koszt_razem": razem, "koszt_czesc_znana": part, "waluta": tariff["waluta"],
            "taryfa": {"id": tariff["taryfa_id"], "wersja": tariff["wersja"], "sha256": sha256_file(tariff_path),
                       "status": tariff["status"]},
            "braki": braki}
