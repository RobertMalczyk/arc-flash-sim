"""Przebieg K02.6 (T27, diagnoza DEV): rejestr pracy AI wobec plików sesji Claude Code.

Uruchomienie:  python -X utf8 -m arcflash.k02_6 [--runs runs] [--sesje KATALOG]
Specyfikacja: raporty/K02_6_specyfikacja.md. To nie jest odbiór T27 (brak dziennika operatora i rozliczenia dostawcy).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from .audyt import audit
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

SPEC_REL = "raporty/K02_6_specyfikacja.md"
LOG_REL = "rejestr/praca_ai.jsonl"
SESJE = Path.home() / ".claude" / "projects" / "PROJECT-SESSIONS"


def run(runs: Path, sesje: Path = SESJE, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K02.6-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=False)
    snap = out / "praca_ai_migawka.jsonl"
    snap.write_bytes((ROOT / LOG_REL).read_bytes())  # migawka A bajt w bajt
    files = sorted(Path(sesje).glob("*.jsonl"))
    a = audit(snap, files, cutoff=t0.astimezone(dt.timezone.utc))
    res = {"run_id": run_id, "stage": "K02", "increment": "K02.6 Rzetelność zapisu AI (T27) — diagnoza DEV",
           "rola": "DEV", "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k02_6"] + sys.argv[1:]),
           "uwaga": "B = pliki sesji Claude Code (zapis programu), nie dziennik operatora ani rozliczenie dostawcy; treść rozmów nie jest kopiowana",
           **a}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    L = ["| Sesja | Wiadomości człowieka | Polecenia lokalne | Wywołania modelu | Tokeny (dedup) | Tokeny (naiwnie) | AI s | Przerwy s (górna granica) |",
         "|---|---|---|---|---|---|---|---|"]
    for k, s in a["B"].items():
        L.append(f"| {k[:8]} | {len(s['wiadomosci_czlowieka'])} | {s['polecenia_lokalne']} | {s['wywolania']} | "
                 f"{s['tokeny_dedup']['razem']:,} | {s['tokeny_naiwne']['razem']:,} | {s['czas_ai_s']:.0f} | "
                 f"{s['przerwy_czlowieka_s_gorna_granica']:.0f} |".replace(",", " "))
    d = a
    L += ["", f"D1 sesje z dokładnym id w A: {d['D1']['zgodne']}/{d['D1']['n']} (wpisy A bez rozpoznanej sesji: {d['D1']['wpisy_A_bez_sesji']})",
          f"D2 wiadomości człowieka z wpisem w A: {d['D2']['pokryte']}/{d['D2']['n']} (w tym tylko przez przypisanie czasem: {d['D2']['tylko_przez_przypisanie_czasem']})",
          f"D3 wpisy A z tokenami: {d['D3']['z_tokenami']}/{d['D3']['n']}",
          f"D4 wpisy A w przedziale czasu swojej sesji: {d['D4']['w_przedziale']}/{d['D4']['n']}",
          f"D5 wywołania z modelem zgodnym z A: {d['D5']['zgodne']}/{d['D5']['n']}"]
    (out / "diagnoza.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--sesje", default=str(SESJE))
    a = ap.parse_args(argv)
    print(run(Path(a.runs), Path(a.sesje)))


if __name__ == "__main__":
    main()
