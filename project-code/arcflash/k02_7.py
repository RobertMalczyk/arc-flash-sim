"""Przebieg K02.7 (T27, część kosztowa): koszt sesji wg jawnego założenia ceny (D-KOSZT v1).

Uruchomienie:  python -X utf8 -m arcflash.k02_7 [--runs runs]
Specyfikacja: raporty/K02_7_specyfikacja.md. Koszt = szacunek z publicznego cennika, nie faktyczny koszt właściciela.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from .k00 import ROOT, code_hash, env_versions
from .k02_6 import SESJE
from .koszt import KAT, session_cost
from .manifest import sha256_file
from .monitor import NIEUSTALONY

SPEC_REL = "raporty/K02_7_specyfikacja.md"
TARYFA_REL = "zrodla/taryfy/API-claude-opus-5-5-v1.json"
ETAPY = {"72d9eae2": "K00", "fb93037e": "K01.1–K01.3", "033a87f7": "K01.4–K02.3", "f03cca0e": "K02.4–K02.7 (bieżąca)"}


def run(runs: Path, sesje: Path = SESJE, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    cutoff = t0.astimezone(dt.timezone.utc)
    run_id = run_id or f"K02.7-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=False)
    files = sorted(Path(sesje).glob("*.jsonl"))
    S = {p.stem: {**session_cost(p, ROOT / TARYFA_REL, cutoff), "plik": str(p), "sha256_odczyt": sha256_file(p)} for p in files}
    known = sum(s["koszt_czesc_znana"] for s in S.values())
    unk = sum(s["wywolania_nieustalone"] for s in S.values())
    res = {"run_id": run_id, "stage": "K02", "increment": "K02.7 Koszt wg jawnego założenia ceny (T27, część kosztowa)",
           "started": t0.isoformat(), "cutoff_utc": cutoff.isoformat(), "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "decyzja": "D-KOSZT v1 (decyzje/D-KOSZT.md)", "taryfa_plik": TARYFA_REL,
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k02_7"] + sys.argv[1:]),
           "sesje": S, "razem": {"koszt": NIEUSTALONY if unk else known, "czesc_znana": known, "wywolania_nieustalone": unk,
                                  "waluta": "USD", "status": "jawne założenie ceny, nie faktyczny koszt"}}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    L = ["# Koszt pracy AI — JAWNE ZAŁOŻENIE CENY (D-KOSZT v1), nie faktyczny koszt", "",
         f"Taryfa {TARYFA_REL} (cennik publiczny API, odczyt 2026-12-06), USD.", "",
         "| Sesja | Etapy | Wywołania | Wejście | Zapis cache 5m | Zapis cache 1h | Odczyt cache | Wyjście | Koszt USD |",
         "|---|---|---|---|---|---|---|---|---|"]
    for k, s in S.items():
        t = s["tokeny"]
        c = s["koszt_razem"]
        L.append(f"| {k[:8]} | {ETAPY.get(k[:8], '?')} | {s['wywolania']} | " + " | ".join(f"{t[x]:,}".replace(",", " ") for x in KAT)
                 + f" | {c:.2f} |" if c != NIEUSTALONY else f" | nieustalony (znane {s['koszt_czesc_znana']:.2f}) |")
    r = res["razem"]
    L += ["", f"**Razem: {r['koszt'] if r['koszt'] == NIEUSTALONY else format(r['koszt'], '.2f')} USD** "
              f"(wywołania bez ustalonej ceny: {unk})."]
    (out / "koszt.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--sesje", default=str(SESJE))
    a = ap.parse_args(argv)
    print(run(Path(a.runs), Path(a.sesje)))


if __name__ == "__main__":
    main()
