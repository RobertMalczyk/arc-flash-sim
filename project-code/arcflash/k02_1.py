"""Przebieg K02.1 (T34 Case & Run Manager): dwa czyste starty, bieg przerwany twardo, ponowienie z rodzicem.

Uruchomienie próby:   python -X utf8 -m arcflash.k02_1 [--runs runs]
Jedno zadanie (wywoływane przez próbę w osobnym procesie):
    python -X utf8 -m arcflash.k02_1 zadanie --root KATALOG [--rodzic RUN_ID] [--pauza-po-kroku 1]
Kryteria: raporty/K02_1_specyfikacja.md.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file
from .power import energy_J, load_power_csv
from .runmgr import RunManager, RunRefused, canonical, input_hash

INPUTS = ROOT / "inputs" / "startowe"
FILES = {"models/REF-BOX/case.json": INPUTS / "models/REF-BOX/case.json",
         "models/REF-BOX/power.csv": INPUTS / "models/REF-BOX/power.csv"}
CONFIG = {"zadanie": "energia REF-BOX", "t0_s": 0.0, "t1_s": 0.1}
SPEC_REL = "raporty/K02_1_specyfikacja.md"


def job(root: Path, parent: str | None = None, pause_after: int | None = None, config: dict | None = None) -> str:
    cfg = config or CONFIG
    mgr = RunManager(root)
    run = mgr.start("REF-BOX", FILES, cfg, parent=parent, extra={"code_sha256": code_hash()})
    print(run.run_id, flush=True)
    t, p = load_power_csv(FILES["models/REF-BOX/power.csv"])
    E = energy_J(t, p, cfg["t0_s"], cfg["t1_s"])
    run.write_artifact("energia.json", canonical({"E_J": E, "przedzial_s": [cfg["t0_s"], cfg["t1_s"]]}))
    if pause_after == 1:
        print("KROK1", flush=True)
        time.sleep(300)  # próba zabija proces w tym miejscu
    run.write_artifact("podsumowanie.json", canonical({"E_J": E, "artefakty": dict(run.artifacts)}))
    run.complete({"E_J": E})
    return run.run_id


def _spawn(root: Path, *args: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-X", "utf8", "-m", "arcflash.k02_1", "zadanie", "--root", str(root), *args],
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")


def _clean(root: Path, *args: str) -> dict:
    p = _spawn(root, *args)
    out, err = p.communicate(timeout=300)
    return {"run_id": out.split()[0] if out.split() else None, "kod_wyjscia": p.returncode, "stderr": err[-500:]}


def _killed(root: Path) -> dict:
    p = _spawn(root, "--pauza-po-kroku", "1")
    run_id = p.stdout.readline().strip()
    marker = p.stdout.readline().strip()
    files_before = sorted(x.name for x in (root / run_id).iterdir())
    p.kill()  # Windows: TerminateProcess, bez obsługi wyjątków w zadaniu
    p.wait(timeout=60)
    return {"run_id": run_id, "znacznik": marker, "kod_wyjscia": p.returncode, "pliki_przed_zabiciem": files_before,
            "pliki_po": sorted(x.name for x in (root / run_id).iterdir())}


def negatives(root: Path, done_id: str, work: Path) -> dict:
    """R6 na kopii katalogu prób (oryginał zostaje nietknięty)."""
    cp = work / "kopia_R6"
    shutil.copytree(root, cp)
    m = RunManager(cp)
    out = {}
    a = cp / done_id / "energia.json"
    b = bytearray(a.read_bytes()); i = b.index(b"1"); b[i] = ord("2"); a.write_bytes(bytes(b))
    try:
        m.open_for_report(done_id); out["zmieniony_bajt"] = {"decyzja": "PRZYJETO"}
    except RunRefused as e:
        out["zmieniony_bajt"] = {"decyzja": "ODMOWA", "powod": str(e)}
    other = [r for r in m.completed()][0]
    (cp / other / "dopisany.txt").write_text("x", encoding="utf-8")
    try:
        m.open_for_report(other); out["plik_dopisany"] = {"decyzja": "PRZYJETO"}
    except RunRefused as e:
        out["plik_dopisany"] = {"decyzja": "ODMOWA", "powod": str(e), "run_id": other}
    h1, _ = input_hash(FILES, CONFIG)
    h2, _ = input_hash(FILES, {**CONFIG, "t1_s": 0.05})
    out["zmieniona_konfiguracja"] = {"hash_bazowy": h1, "hash_zmieniony": h2, "rozne": h1 != h2}
    shutil.rmtree(cp)
    return out


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    h_in, _ = input_hash(FILES, CONFIG)
    run_id = run_id or f"K02.1-{t0:%Y%m%dT%H%M%S}-{h_in[:8]}"
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=False)
    root = out / "proby"
    b1 = _clean(root)
    b2 = _clean(root)
    b3 = _killed(root)
    b4 = _clean(root, "--rodzic", b3["run_id"])
    mgr = RunManager(root)
    ids = [b1["run_id"], b2["run_id"], b3["run_id"], b4["run_id"]]
    metas = {i: json.loads((root / i / "run.json").read_text(encoding="utf-8")) for i in ids}
    rep = {}
    for i in ids:
        try:
            rep[i] = {"decyzja": "PRZYJETO", "E_J": mgr.open_for_report(i)["complete"]["podsumowanie"]["E_J"]}
        except RunRefused as e:
            rep[i] = {"decyzja": "ODMOWA", "powod": str(e)}
    hist = mgr.history()
    res = {"run_id": run_id, "stage": "K02", "increment": "K02.1 Case & Run Manager (T34)", "started": t0.isoformat(),
           "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "inputs": {k: sha256_file(v) for k, v in FILES.items()}, "config": CONFIG,
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k02_1"] + sys.argv[1:]),
           "biegi": {"b1": b1, "b2": b2, "b3_przerwany": b3, "b4_ponowienie": b4},
           "run_ids": ids, "hash_wejsc": {i: metas[i]["hash_wejsc"] for i in ids}, "rodzic": {i: metas[i]["rodzic"] for i in ids},
           "ukonczone": mgr.completed(), "weryfikacja": {i: mgr.verify(i) for i in ids}, "bramka_raportu": rep,
           "indeks": hist, "R6": negatives(root, b1["run_id"], out)}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    z = sub.add_parser("zadanie")
    z.add_argument("--root", required=True)
    z.add_argument("--rodzic", default=None)
    z.add_argument("--pauza-po-kroku", type=int, default=None)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    if a.cmd == "zadanie":
        job(Path(a.root), a.rodzic, a.pauza_po_kroku)
    else:
        print(run(Path(a.runs)))


if __name__ == "__main__":
    main()
