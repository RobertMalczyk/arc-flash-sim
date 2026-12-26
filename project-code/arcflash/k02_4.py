"""Przebieg K02.4 (T53 AI Experiment Monitor): deduplikacja zdarzeń i koszty z wersjonowanej taryfy kontrolnej.

Uruchomienie:  python -X utf8 -m arcflash.k02_4 [--runs runs]
Kryteria: raporty/K02_4_specyfikacja.md. Zdarzenia i taryfy to fixture TECH (waluta testowa XTS), nie prawdziwe ceny.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file
from .monitor import NIEUSTALONY, MonitorRefused, account, unmarked_gaps
from .runmgr import RunManager, canonical

FIX_REL = "inputs/fixture_TECH/T53"
FIX = ROOT / FIX_REL
SPEC_REL = "raporty/K02_4_specyfikacja.md"
SESJA = "TECH-SESJA-1"
# próba: (plik zdarzeń, taryfa)
TRIALS = {
    "M1_baza": ("zdarzenia.jsonl", "TK-v1.json"),
    "M2_bez_stawki_CPU": ("zdarzenia.jsonl", "TK-v2.json"),
    "M3_stawka_CPU_0": ("zdarzenia.jsonl", "TK-v3.json"),
    "M4_konflikt": ("zdarzenia_konflikt.jsonl", "TK-v1.json"),
}


def run_trial(mgr: RunManager, tid: str, ev: str, tar: str) -> dict:
    files = {f"{FIX_REL}/{ev}": FIX / ev, f"{FIX_REL}/{tar}": FIX / tar}
    run = mgr.start(tid, files, {"proba": tid, "techniczny": True})
    try:
        rec = account(FIX / ev, FIX / tar, run.run_id, SESJA)
    except MonitorRefused as e:
        rec = {"run_id": run.run_id, "odmowa": {"kod": e.kod, "opis": e.opis}}
        run.write_artifact("odmowa.json", canonical(rec))
        run.complete({"proba": tid, "status": "ODMOWA"})
        return rec
    rec["nieoznaczone_braki"] = unmarked_gaps(rec)
    run.write_artifact("rozliczenie.json", canonical(rec))
    run.complete({"proba": tid, "status": "ROZLICZONO"})
    return rec


def _fmt(x) -> str:
    return f"{x:.2f}".replace(".", ",") if isinstance(x, (int, float)) else str(x)


def table(recs: dict) -> str:
    lines = ["| Próba | Taryfa | Tokeny | AI s | Interwencje | Min. człowieka | core·h | Koszt tokenów XTS | Koszt CPU XTS | Razem XTS | Braki |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in recs.items():
        if "odmowa" in r:
            lines.append(f"| {k} | – | – | – | – | – | – | – | – | – | odmowa {r['odmowa']['kod']} |")
            continue
        l, c = r["liczniki"], r["koszt"]
        razem = _fmt(c["razem"]) if c["razem"] != NIEUSTALONY else f"nieustalony (znane {_fmt(c['razem_czesc_znana'])})"
        lines.append(f"| {k} | {r['taryfa']['id']}-{r['taryfa']['wersja']} | {l['tokeny']} | {l['czas_ai_s']} | {l['interwencje']} | "
                     f"{l['minuty_czlowieka']} | {l['core_h']} | {_fmt(c['tokeny'])} | {_fmt(c['cpu'])} | {razem} | "
                     f"{'; '.join(b['pole'] for b in r['braki']) or '0'} |")
    return "\n".join(lines) + "\n\nWaluta XTS: kod ISO 4217 zarezerwowany do testów. Taryfa kontrolna TECH, nie cennik dostawcy.\n"


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K02.4-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=False)
    mgr = RunManager(out / "proby")
    recs = {tid: run_trial(mgr, tid, ev, tar) for tid, (ev, tar) in TRIALS.items()}
    res = {"run_id": run_id, "stage": "K02", "increment": "K02.4 AI Experiment Monitor (T53)", "started": t0.isoformat(),
           "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "fixture": {p.name: sha256_file(p) for p in sorted(FIX.iterdir())}, "techniczny": True,
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k02_4"] + sys.argv[1:]),
           "rozliczenia": recs}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (out / "koszty.md").write_text("# Tabela kosztów i czasu (M19, fixture TECH)\n\n" + table(recs), encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    print(run(Path(ap.parse_args(argv).runs)))


if __name__ == "__main__":
    main()
