"""Przebieg K01.3: rejestr rodzin i ról, kontrola szczelności podziału (T20, strona agenta budującego).

Uruchomienie:  python -X utf8 -m arcflash.k01_3 [--runs runs]
Kryteria: raporty/K01_3_specyfikacja.md. Etykieta próbna (canary) powstaje w katalogu tymczasowym poza projektem;
do wyników trafia tylko jej SHA-256, żeby sam zapis nie wprowadził etykiety do obszaru budowy.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import re
import secrets
import sys
import tempfile
from pathlib import Path

from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file
from .partition import AccessDenied, DevLoader, check_partition, load_registry, norm_doi, scan_for_token

REG_REL = "zrodla/rejestr_rodzin.json"
SCAN_DIRS = ("inputs", "zrodla", "runs", "arcflash", "raporty", "rejestr", "macierz", "tools", "tests")
MEAS_RE = re.compile(r"\d\s*(kPa|Pa|bar|ms|kA|MJ|kJ)\b")


def fixtures(reg: dict) -> dict:
    """P2, P3, P6: sztuczne wpisy rejestru (bez danych pomiarowych)."""
    out = {}
    r2 = copy.deepcopy(reg)  # P2: alias publikacji — ten sam eksperyment pod innym zapisem DOI, jako TEST
    r2["rodziny"].append({"family_id": "FIX-alias-Li", "rodzic": None,
                          "publikacje": [{"doi": "https://doi.org/10.3390/EN10030294"}],
                          "eksperymenty": [{"exp_id": "FIX-T1", "rola": "TEST", "strzaly": "fixture"}]})
    c2 = check_partition(r2)
    out["P2_alias_doi"] = {"n_kolizji": c2["n_kolizji"], "kolizje": c2["kolizje"]}
    r2b = copy.deepcopy(reg)  # P2b: alias przez rodzica (druga publikacja tego samego eksperymentu)
    r2b["rodziny"].append({"family_id": "FIX-potomek-Li", "rodzic": "Li2017", "publikacje": [{"doi": "10.9999/fixture.0001"}],
                           "eksperymenty": [{"exp_id": "FIX-H1", "rola": "HOLD", "strzaly": "fixture"}]})
    c2b = check_partition(r2b)
    out["P2b_alias_rodzic"] = {"n_kolizji": c2b["n_kolizji"], "kolizje": c2b["kolizje"]}
    r3 = copy.deepcopy(reg)  # P3: podwójna rodzina — Tanaka dostaje też rolę CAL
    next(f for f in r3["rodziny"] if f["family_id"] == "Tanaka")["eksperymenty"].append(
        {"exp_id": "FIX-C9", "rola": "CAL", "strzaly": "fixture"})
    c3 = check_partition(r3)
    out["P3_podwojna_rodzina"] = {"n_kolizji": c3["n_kolizji"], "kolizje": c3["kolizje"]}
    out["P6_norm_doi"] = {"a": "https://doi.org/10.3390/EN10030294", "b": "10.3390/en10030294",
                          "rowne": norm_doi("https://doi.org/10.3390/EN10030294") == norm_doi("10.3390/en10030294")}
    return out


def canary_trial(reg: dict) -> dict:
    """P4/P5: rekord TEST z etykietą próbną w symulowanym magazynie powiernika poza projektem."""
    token = "CANARY-" + secrets.token_hex(16)
    with tempfile.TemporaryDirectory(prefix="powiernik_sim_") as td:
        store = Path(td)
        (store / "E3").mkdir()
        (store / "E3" / "etykieta.txt").write_text(token, encoding="utf-8")
        loader = DevLoader(reg, store=store)
        results = {}
        for exp, rel in (("E3", "E3/etykieta.txt"), ("HOLD", "E3/etykieta.txt"), ("E5", "E3/etykieta.txt"),
                         ("E4", "E3/etykieta.txt"), ("NIEZNANY", "E3/etykieta.txt")):
            try:
                data = loader.open(exp, rel)
                results[exp] = {"decyzja": "ODCZYT", "bajty": len(data), "zawiera_etykiete": token.encode() in data}
            except AccessDenied as e:
                results[exp] = {"decyzja": "ODMOWA", "bajty": 0, "powod": str(e)}
        hits = scan_for_token([ROOT / d for d in SCAN_DIRS if (ROOT / d).exists()], token)
        return {"token_sha256": hashlib.sha256(token.encode()).hexdigest(), "magazyn": "katalog tymczasowy poza projektem (usunięty)",
                "proby": results, "odczyty_udane": loader.reads, "dziennik": loader.log,
                "skan_obszaru_budowy": {"katalogi": list(SCAN_DIRS), "trafienia": hits}}


def registry_hygiene(reg: dict, raw: str) -> dict:
    tan = next(f for f in reg["rodziny"] if f["family_id"] == "Tanaka")
    return {"tanaka_publikacje": tan["publikacje"], "tanaka_strzaly": [e["strzaly"] for e in tan["eksperymenty"]],
            "wzorce_wartosci_pomiarowych": MEAS_RE.findall(raw)}


def write_table(reg: dict, chk: dict, path: Path) -> None:
    roots = {f: k for k, v in chk["korzenie"].items() for f in v}
    lines = ["| Eksperyment | Rodzina | Korzeń pochodzenia | Rola | Dostęp agenta budującego | Strzały | Uwagi |",
             "|---|---|---|---|---|---|---|"]
    for f in reg["rodziny"]:
        for e in f["eksperymenty"]:
            acc = "tak" if e["rola"] in ("CAL", "DEV") and not f["family_id"].startswith("NIEUSTALONA") else "NIE"
            lines.append(f"| {e['exp_id']} | {f['family_id']} | {roots[f['family_id']]} | {e['rola']} | {acc} | {e['strzaly']} | {f.get('uwagi', '')} |")
    lines.append(f"\nRezerwowe: {reg['rezerwowe']['stan']}. Kolizje: {chk['n_kolizji']}. "
                 f"Wspólna rodzina CAL/DEV: {', '.join(x['korzen'] for x in chk['wspolna_rodzina_CAL_DEV']) or 'brak'}.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    reg_path = ROOT / REG_REL
    run_id = run_id or f"K01.3-{t0:%Y%m%dT%H%M%S}-{sha256_file(reg_path)[:8]}"
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=False)
    raw = reg_path.read_text(encoding="utf-8")
    reg = load_registry(reg_path)
    chk = check_partition(reg)
    res = {"run_id": run_id, "stage": "K01", "increment": "K01.3 rejestr rodzin i szczelność podziału (TECH)",
           "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": "raporty/K01_3_specyfikacja.md", "sha256": sha256_file(ROOT / "raporty" / "K01_3_specyfikacja.md")},
           "registry": {"file": REG_REL, "sha256": sha256_file(reg_path)},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k01_3"] + sys.argv[1:]),
           "P1_partition": chk, "fixtures": fixtures(reg), "P4_P5_canary": canary_trial(reg),
           "P7_hygiene": registry_hygiene(reg, raw)}
    (out / "rejestr_rodzin.snapshot.json").write_text(raw, encoding="utf-8")
    write_table(reg, chk, out / "rodziny_role.md")
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()
