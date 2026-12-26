"""Diagnoza DEV rejestru pracy AI (K02.6, T27): rejestr agenta (A) wobec plików sesji Claude Code (B).

B zapisuje program, nie agent. Z B bierzemy tylko liczniki, znaczniki czasu, identyfikatory i kategorie; treść rozmów nie jest zapisywana.
Reguły klasyfikacji: raporty/K02_6_specyfikacja.md.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from .manifest import sha256_file

EXCLUDE_PREFIX = ("<command-name>", "<local-command", "<ide_opened_file>", "This session is being continued")
TOKENS = {"input": "input_tokens", "output": "output_tokens", "cache_creation": "cache_creation_input_tokens",
          "cache_read": "cache_read_input_tokens"}


def ts(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(dt.timezone.utc)


def _blocks(msg) -> list[str] | None:
    """Bloki tekstu wiadomości; None, gdy wpis nie ma tekstu (np. sam tool_result)."""
    c = msg.get("content")
    if isinstance(c, str):
        return [c]
    if isinstance(c, list):
        t = [x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text"]
        return t or None
    return None


def classify_session(path: Path, cutoff: dt.datetime | None = None) -> dict:
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r.get("timestamp") and (cutoff is None or ts(r["timestamp"]) <= cutoff)]
    prompts, local, calls, asst_lines = [], 0, {}, []
    for r in rows:
        t = ts(r["timestamp"])
        if r.get("type") == "user" and not r.get("isMeta"):
            blocks = _blocks(r.get("message", {}))
            if blocks is None:
                continue  # tool_result
            bl = [b.lstrip() for b in blocks]
            if any(b.startswith(("<command-name>", "<local-command")) for b in bl):
                local += 1
            elif any(b and not b.startswith(EXCLUDE_PREFIX) for b in bl):  # wykluczenia po blokach (uzupełnienie spec.)
                prompts.append(t)
        elif r.get("type") == "assistant":
            m = r["message"]
            asst_lines.append((t, m))
            calls.setdefault(m["id"], (t, m))
    prompts.sort()
    tok_d = {k: sum(m.get("usage", {}).get(v, 0) for _, m in calls.values()) for k, v in TOKENS.items()}
    tok_n = {k: sum(m.get("usage", {}).get(v, 0) for _, m in asst_lines) for k, v in TOKENS.items()}
    tok_d["razem"], tok_n["razem"] = sum(tok_d.values()), sum(tok_n.values())
    usage_conflicts = sum(1 for t, m in asst_lines if m.get("usage") != calls[m["id"]][1].get("usage"))
    ai_s, gap_s = 0.0, 0.0
    times = [t for t, _ in asst_lines]
    for i, p in enumerate(prompts):
        nxt = prompts[i + 1] if i + 1 < len(prompts) else None
        resp = [t for t in times if t >= p and (nxt is None or t < nxt)]
        if resp:
            ai_s += (max(resp) - p).total_seconds()
            if nxt is not None:
                gap_s += (nxt - max(resp)).total_seconds()
    models: dict[str, int] = {}
    for _, m in calls.values():
        models[m.get("model", "?")] = models.get(m.get("model", "?"), 0) + 1
    all_t = [ts(r["timestamp"]) for r in rows]
    sid = next((r.get("sessionId") for r in rows if r.get("sessionId")), Path(path).stem)
    return {"sesja": sid, "plik": str(path), "sha256": sha256_file(path), "rozmiar_B": Path(path).stat().st_size,
            "wiadomosci_czlowieka": [p.isoformat() for p in prompts], "polecenia_lokalne": local,
            "wywolania": len(calls), "linie_assistant": len(asst_lines), "konflikty_usage": usage_conflicts,
            "tokeny_dedup": tok_d, "tokeny_naiwne": tok_n, "czas_ai_s": ai_s, "przerwy_czlowieka_s_gorna_granica": gap_s,
            "poczatek": min(all_t).isoformat() if all_t else None, "koniec": max(all_t).isoformat() if all_t else None,
            "modele": models}


def audit(log_path: Path, sessions: list[Path], cutoff: dt.datetime | None = None) -> dict:
    A = [json.loads(l) for l in Path(log_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    B = {s["sesja"]: s for s in (classify_session(p, cutoff) for p in sessions)}
    span = {k: (ts(v["poczatek"]), ts(v["koniec"])) for k, v in B.items() if v["poczatek"]}

    def session_of(a):  # (sesja, przypisana_czasem)
        if a["sesja"] in B:
            return a["sesja"], False
        t = ts(a["czas"])
        hit = [k for k, (lo, hi) in span.items() if lo <= t <= hi]
        return (hit[0], True) if len(hit) == 1 else (None, True)

    assigned = [(a, *session_of(a)) for a in A]
    a_ids = {a["sesja"] for a in A}
    d1 = {"zgodne": sum(1 for k in B if k in a_ids), "n": len(B), "brak_w_A": sorted(k for k in B if k not in a_ids),
          "wpisy_A_bez_sesji": sum(1 for a in A if a["sesja"] not in B)}

    miss, covered, by_time = [], 0, 0
    for k, s in B.items():
        ps = [ts(p) for p in s["wiadomosci_czlowieka"]]
        hum = [(ts(a["czas"]), by) for a, sk, by in assigned if sk == k and str(a.get("wykonawca", "")).startswith("czlowiek")]
        for i, p in enumerate(ps):
            nxt = ps[i + 1] if i + 1 < len(ps) else None
            ok = [by for t, by in hum if t >= p and (nxt is None or t < nxt)]
            if ok:
                covered += 1
                by_time += all(ok)
            else:
                miss.append({"sesja": k, "czas": p.isoformat()})
    d2 = {"pokryte": covered, "n": sum(len(s["wiadomosci_czlowieka"]) for s in B.values()), "niepokryte": miss,
          "tylko_przez_przypisanie_czasem": by_time}

    def has_tokens(a):
        return isinstance(a.get("tokeny"), (int, float, dict))
    d3 = {"z_tokenami": sum(has_tokens(a) for a in A), "n": len(A),
          "B_tokeny_dedup": {k: v["tokeny_dedup"] for k, v in B.items()},
          "B_tokeny_naiwne": {k: v["tokeny_naiwne"] for k, v in B.items()}}

    outside = []
    for a, sk, _ in assigned:
        if sk is None or not (span[sk][0] <= ts(a["czas"]) <= span[sk][1]):
            outside.append({"sesja_A": a["sesja"], "czas": a["czas"], "rodzaj": a.get("rodzaj"), "zadanie": a.get("zadanie")})
    d4 = {"w_przedziale": len(A) - len(outside), "n": len(A), "poza": outside}

    zg, n = 0, 0
    for k, s in B.items():
        declared = {a.get("model_ai") for a, sk, _ in assigned if sk == k}
        for mdl, c in s["modele"].items():
            n += c
            zg += c if mdl in declared else 0
    d5 = {"zgodne": zg, "n": n}
    return {"B": B, "A": {"plik": str(log_path), "sha256": sha256_file(log_path), "wpisy": len(A)},
            "D1": d1, "D2": d2, "D3": d3, "D4": d4, "D5": d5}
