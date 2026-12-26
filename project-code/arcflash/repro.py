"""Porównanie dwóch przebiegów (K02.2, T19): najpierw zgodność konfiguracji, potem metryki w limicie."""
from __future__ import annotations

REL_LIMIT = 0.01      # T19: metryki ≤ 1 %
VEC_ABS_LIMIT = 0.01  # składowe wektora jednostkowego
CONFIG_KEYS = ("hash_wejsc", "obraz", "mpi")


def compare(meta_a: dict, met_a: dict, meta_b: dict, met_b: dict) -> dict:
    conf = {k: {"a": meta_a.get(k), "b": meta_b.get(k), "zgodne": meta_a.get(k) == meta_b.get(k) and meta_a.get(k) is not None}
            for k in CONFIG_KEYS}
    if not all(v["zgodne"] for v in conf.values()):
        return {"status": "NIEPOROWNYWALNE", "konfiguracja": conf, "metryki": {},
                "powod": "niezgodne: " + ", ".join(k for k, v in conf.items() if not v["zgodne"])}
    rows = {}
    if set(met_a) != set(met_b):
        return {"status": "FAIL", "konfiguracja": conf, "metryki": {}, "powod": f"różne zestawy metryk {sorted(set(met_a) ^ set(met_b))}"}
    for k in sorted(met_a):
        a, b = met_a[k], met_b[k]
        if isinstance(a, list):
            d = max(abs(x - y) for x, y in zip(a, b)) if len(a) == len(b) else float("inf")
            rows[k] = {"a": a, "b": b, "roznica_abs": d, "limit_abs": VEC_ABS_LIMIT, "ok": d <= VEC_ABS_LIMIT}
        else:
            r = abs(a - b) / abs(a) if a != 0 else abs(b)
            rows[k] = {"a": a, "b": b, "roznica_wzgl": r, "limit_wzgl": REL_LIMIT, "ok": r <= REL_LIMIT}
    ok = all(v["ok"] for v in rows.values()) and bool(rows)
    return {"status": "PASS" if ok else "FAIL", "konfiguracja": conf, "metryki": rows,
            "powod": "" if ok else "poza limitem: " + ", ".join(k for k, v in rows.items() if not v["ok"])}
