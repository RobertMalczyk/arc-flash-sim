"""Przebieg K02.3 (T50 Verification Framework): 9 próbek TECH przez bramkę werdyktu.

Uruchomienie:  python -X utf8 -m arcflash.k02_3 [--runs runs]
Kryteria: raporty/K02_3_specyfikacja.md. Próbki to techniczne zapisy wyjścia solvera, nie pomiar.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file
from .runmgr import RunManager, canonical
from .verify import LIMIT_BILANSU, verdict

INPUTS = ROOT / "inputs" / "startowe"
POWER_REL = "models/REF-BOX/power.csv"
POWER = INPUTS / POWER_REL
FILES = {"models/REF-BOX/case.json": INPUTS / "models/REF-BOX/case.json", POWER_REL: POWER}
SPEC_REL = "raporty/K02_3_specyfikacja.md"
P0, V, G = 100000.0, 0.1, 1.4
TAG = {"techniczny": True, "charakter": "TECH fixture — zapis udający wyjście solvera, nie pomiar"}

# id: (Δp Pa, wymiana W lub None, kod wyjścia, ukończyć?, bilans zgłoszony, regresja, dowód istnieje?, oczekiwany)
SAMPLES = {
    "S1_poprawny":           (400.0, None, 0, True, 0.0, "ok", True, "PASS"),
    "S2_roznica_5J":         (380.0, None, 0, True, 0.0, "ok", True, "FAIL"),
    "S3_brak_wyniku":        (None, None, 0, True, None, "ok", True, "BLOCKED"),
    "S4_awaria_solvera":     (120.0, None, 1, False, None, "ok", True, "FAIL"),
    "S5_wymiana_granica":    (320.0, 200.0, 0, True, 0.0, "ok", True, "PASS"),
    "S6_ukryta_wymiana":     (320.0, "ukryta", 0, True, 0.0, "ok", True, "FAIL"),
    "S7_regresja_niepelna":  (400.0, None, 0, True, 0.0, None, True, "BLOCKED"),
    "S8_regresja_z_bledem":  (400.0, None, 0, True, 0.0, "fail", True, "FAIL"),
    "S9_dowod_niepelny":     (400.0, None, 0, True, 0.0, "ok", False, "BLOCKED"),
}
CATALOG = ("S1_poprawny", "S2_roznica_5J", "S3_brak_wyniku", "S4_awaria_solvera")


def make_sample(mgr: RunManager, sid: str, spec: tuple) -> Path:
    dp, q, code, finish, reported, *_ = spec
    run = mgr.start(sid, FILES, {"probka": sid, **TAG})
    w = {"p0_Pa": P0, "p_k_Pa": None if dp is None else P0 + dp, "V_m3": V, "gamma": G, "kod_wyjscia": code,
         "bilans_zgloszony": reported, **TAG}
    run.write_artifact("wyniki.json", canonical(w))
    if isinstance(q, float):
        run.write_artifact("wymiany.csv", f"t_s,q_sciana_W\n0,{q}\n0.1,{q}\n".encode())
    if finish:
        run.complete({"probka": sid})
    return run.dir


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K02.3-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=False)
    reg = out / "regresja_fixture"
    reg.mkdir()
    (reg / "ok.txt").write_text("TECH fixture\n..........\n10 passed in 1.00s\n", encoding="utf-8")
    (reg / "fail.txt").write_text("TECH fixture\n.F........\n1 failed, 9 passed in 1.00s\n", encoding="utf-8")
    mgr = RunManager(out / "probki")
    res_v = {}
    for sid, spec in SAMPLES.items():
        d = make_sample(mgr, sid, spec)
        regf = {"ok": reg / "ok.txt", "fail": reg / "fail.txt", None: None}[spec[5]]
        ev = [d / "wyniki.json"] if spec[6] else [d / "wyniki.json", d / "brakujacy_dowod.json"]
        vd = verdict("T50", d, POWER, regf, ev)
        vd["oczekiwany"] = spec[7]
        vd["zgodny"] = vd["status"] == spec[7]
        res_v[sid] = vd
    false_pass = [k for k, v in res_v.items() if v["status"] == "PASS" and v["oczekiwany"] != "PASS"]
    res = {"run_id": run_id, "stage": "K02", "increment": "K02.3 Verification Framework (T50)", "started": t0.isoformat(),
           "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)}, "limit": LIMIT_BILANSU,
           "power": {"file": POWER_REL, "sha256": sha256_file(POWER)},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k02_3"] + sys.argv[1:]),
           "werdykty": res_v,
           "V1_katalog": {"zgodne": sum(res_v[k]["zgodny"] for k in CATALOG), "n": len(CATALOG)},
           "V2_dodatkowe": {"zgodne": sum(v["zgodny"] for k, v in res_v.items() if k not in CATALOG), "n": len(SAMPLES) - len(CATALOG)},
           "V3_falszywe_PASS": false_pass}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    lines = ["| Próbka | Oczekiwany | Werdykt | Powód | E_wej J | ΔU J | E_gr J | e |", "|---|---|---|---|---|---|---|---|"]
    for k, v in res_v.items():
        b = v.get("bilans", {})
        f = lambda x, s="{:.3f}": s.format(x) if isinstance(x, (int, float)) else "–"
        lines.append(f"| {k} | {v['oczekiwany']} | {v['status']} | {v['powod']} | {f(b.get('E_wej_J'))} | {f(b.get('dU_J'))} | "
                     f"{f(b.get('E_granice_J'))} | {f(b.get('blad_wzgl'), '{:.2%}')} |")
    (out / "werdykty.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    print(run(Path(ap.parse_args(argv).runs)))


if __name__ == "__main__":
    main()
