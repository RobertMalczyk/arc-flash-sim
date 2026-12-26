"""Przebieg K02.2 (T19 Powtarzalny przebieg, wersja P1): dwa czyste starty K00 przez Case & Run Manager.

Uruchomienie próby:  python -X utf8 -m arcflash.k02_2 [--runs runs]
Jeden bieg K00 (wywoływany przez próbę w osobnym procesie z -B):
    python -B -X utf8 -m arcflash.k02_2 bieg --root KATALOG
Kryteria: raporty/K02_2_specyfikacja.md.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

from . import k00
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file
from .repro import compare
from .runmgr import RunManager, canonical

INPUTS = ROOT / "inputs" / "startowe"
CASE_REL = "models/REF-BOX/case.json"
FILES = {CASE_REL: INPUTS / CASE_REL, "models/REF-BOX/power.csv": INPUTS / "models/REF-BOX/power.csv"}
CONFIG = {"model": "arcflash.k00.run", "przypadek": CASE_REL}
SPEC_REL = "raporty/K02_2_specyfikacja.md"
MPI = {"mpi": "brak", "procesy": 1}


def image() -> dict:
    return {"env": env_versions(), "requirements_lock_sha256": sha256_file(ROOT / "requirements-lock.txt"),
            "code_sha256": code_hash(), "python_exe": sys.executable}


def metrics(res: dict) -> dict:
    a, b = res["readback_A_step"], res["readback_B_msh"]
    return {"V_step_m3": a["V_m3"], "A_step_m2": a["A_panel_m2"], "V_msh_m3": b["V_m3"], "A_msh_m2": b["A_panel_m2"],
            "n_panel": b["n_panel"], "n_tri_total": b["n_tri_total"], "E_J": res["energy"]["E_J"]}


def one_run(root: Path) -> str:
    mgr = RunManager(root)
    run = mgr.start("K00-REF-BOX", FILES, CONFIG, extra={"obraz": image(), "mpi": MPI})
    print(run.run_id, flush=True)
    k00.run(INPUTS, CASE_REL, run.dir, run_id="k00")
    res = json.loads((run.dir / "k00" / "results.json").read_text(encoding="utf-8"))
    run.adopt_tree("k00")
    m = metrics(res)
    run.write_artifact("metryki.json", canonical(m))
    run.complete({"metryki": m, "wall_time_s": res["wall_time_s"]})
    return run.run_id


def _clean_start(root: Path) -> dict:
    p = subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "arcflash.k02_2", "bieg", "--root", str(root)],
                       cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=600)
    return {"run_id": p.stdout.split()[0] if p.stdout.split() else None, "kod_wyjscia": p.returncode, "stderr": p.stderr[-800:]}


def negatives(meta: dict, met: dict) -> dict:
    """P5: fixture TECH na kopiach metadanych i metryk (bez nowych danych)."""
    out = {}
    m2 = copy.deepcopy(meta); m2["hash_wejsc"] = "0" * 64
    out["inny_hash_wejsc"] = compare(meta, met, m2, met)
    m3 = copy.deepcopy(meta); m3["obraz"]["env"]["numpy"] = "0.0.0-fixture"
    out["inne_srodowisko"] = compare(meta, met, m3, met)
    x = copy.deepcopy(met); x["E_J"] = met["E_J"] * 1.02
    out["metryka_2proc"] = compare(meta, met, meta, x)
    y = copy.deepcopy(met); y["V_msh_m3"] = met["V_msh_m3"] * 1.005
    out["metryka_0_5proc"] = compare(meta, met, meta, y)
    return {k: {"status": v["status"], "powod": v["powod"]} for k, v in out.items()} | {"techniczne": True}


def byte_identity(root: Path, a: str, b: str) -> dict:
    da, db = json.loads((root / a / "COMPLETE.json").read_text(encoding="utf-8"))["artefakty"], \
             json.loads((root / b / "COMPLETE.json").read_text(encoding="utf-8"))["artefakty"]
    return {k: da[k] == db.get(k) for k in sorted(da)}


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K02.2-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=False)
    root = out / "biegi"
    s1, s2 = _clean_start(root), _clean_start(root)
    mgr = RunManager(root)
    rep = {s["run_id"]: mgr.open_for_report(s["run_id"]) for s in (s1, s2)}
    (ra, rb) = (rep[s1["run_id"]], rep[s2["run_id"]])
    cmp = compare(ra["meta"], ra["complete"]["podsumowanie"]["metryki"], rb["meta"], rb["complete"]["podsumowanie"]["metryki"])
    res = {"run_id": run_id, "stage": "K02", "increment": "K02.2 Powtarzalny przebieg (T19, wersja P1)", "started": t0.isoformat(),
           "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k02_2"] + sys.argv[1:]),
           "starty": {"s1": s1, "s2": s2}, "porownanie": cmp,
           "czas_s": {s["run_id"]: rep[s["run_id"]]["complete"]["podsumowanie"]["wall_time_s"] for s in (s1, s2)},
           "bajt_w_bajt_informacyjnie": byte_identity(root, s1["run_id"], s2["run_id"]),
           "P5": negatives(ra["meta"], ra["complete"]["podsumowanie"]["metryki"]),
           "zakres": "P1: metryki K00 (V, A, n, n_tri, E). Pik i impuls: powtórzyć T19 w K04 (V1); u: później."}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("bieg")
    b.add_argument("--root", required=True)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    if a.cmd == "bieg":
        one_run(Path(a.root))
    else:
        print(run(Path(a.runs)))


if __name__ == "__main__":
    main()
