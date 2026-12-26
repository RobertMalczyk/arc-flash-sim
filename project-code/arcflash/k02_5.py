"""Przebieg K02.5 (T18 Odrzucenie złych danych, wersja P1): po jednej usterce na bieg + kontrola dodatnia.

Uruchomienie:  python -X utf8 -m arcflash.k02_5 [--runs runs]
Kryteria: raporty/K02_5_specyfikacja.md. Wyjścia solvera po starcie to fixture TECH (solvera 0D jeszcze nie ma).
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file
from .preflight import check_case
from .runmgr import RunManager, canonical
from .verify import verdict

INPUTS = ROOT / "inputs" / "startowe"
CASE_REL, POWER_REL = "models/REF-BOX/case.json", "models/REF-BOX/power.csv"
SPEC_REL = "raporty/K02_5_specyfikacja.md"
TAG = {"techniczny": True, "charakter": "TECH fixture — zapis udający wyjście solvera, nie pomiar"}
PROBE_IN = {"sensor_id": "S1", "xyz_m": [0.25, 0.25, 0.2], "frame_id": "REF-BOX"}


def _probe_out(c):
    c["probes"] = [{**PROBE_IN, "xyz_m": [0.6, 0.25, 0.2]}]


def _no_material(c):
    for k in ("model", "gamma", "R_J_kgK"):
        c["fluid"].pop(k)


# bieg: (opis, zmiana karty, zmiana P(t): None | "ms" | "usun", Δp Pa po starcie, kod wyjścia, oczekiwany kod, oczekiwany status)
RUNS = {
    "K0_kontrola":     ("brak usterki, sonda S1 wewnątrz", lambda c: c.update(probes=[PROBE_IN]), None, 200.0, 0, None, "PASS"),
    "U1_jednostka":    ("P(t) w ms: nagłówek t_ms,P_W", None, "ms", None, None, "E_JEDNOSTKA", "BLOCKED"),
    "U2_material":     ("usunięte fluid.model, gamma, R_J_kgK", _no_material, None, None, None, "E_MATERIAL", "BLOCKED"),
    "U3_BC":           ("faces_bc x_max: outlet_fixed_p przy closed_rigid_adiabatic",
                        lambda c: c.update(faces_bc={"x_max": "outlet_fixed_p"}), None, None, None, "E_BC_SPRZECZNE", "BLOCKED"),
    "U4_brak_Pt":      ("usunięty plik power.csv", None, "usun", None, None, "E_BRAK_PT", "BLOCKED"),
    "U5_energia":      ("wyjście Δp=240 Pa (ΔU=60 J przy E_gr=50 J)", None, None, 240.0, 0, "E_BILANS", "FAIL"),
    "U7_sonda":        ("sonda S1 w (0,6; 0,25; 0,2) m", _probe_out, None, None, None, "E_SONDA_POZA_DOMENA", "BLOCKED"),
    "U8_solver":       ("proces solvera zakończony kodem 1", None, None, 200.0, 1, "E_SOLVER", "FAIL"),
}
NOT_BUILT = {"U6_tagi_siatek": {
    "usterka": "rozłączne tagi siatek (ściany gazu CFD ↔ powierzchnia panelu FEA)",
    "status": "BLOCKED", "zbudowana": False,
    "przyczyna": "brak siatki CFD i siatki FEA w projekcie; siatka K00 (Gmsh) ma tylko grupy fizyczne geometrii",
    "odblokowanie": "siatka gazu z tagami ścian (K05, po instalacji OpenFOAM w T29) i siatka panelu FEA (K12, CCX)"}}


def _write_inputs(dst: Path, case_mut, pt_mut) -> str:
    dst.mkdir(parents=True)
    case = json.loads((INPUTS / CASE_REL).read_text(encoding="utf-8"))
    c = copy.deepcopy(case)
    if case_mut:
        case_mut(c)
    (dst / "case.json").write_text(json.dumps(c, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if pt_mut is None:
        shutil.copyfile(INPUTS / POWER_REL, dst / "power.csv")
    elif pt_mut == "ms":
        (dst / "power.csv").write_text("t_ms,P_W\n0,1000\n100,1000\n", encoding="utf-8")
    return "usun" if pt_mut == "usun" else "ok"


def _solver_tech(mgr: RunManager, bid: str, inp: Path, dp: float, code: int) -> Path:
    case = json.loads((inp / "case.json").read_text(encoding="utf-8"))
    fl, kp = case["fluid"], case["source"]["kp"]
    run = mgr.start(bid, {"case.json": inp / "case.json", "power.csv": inp / "power.csv"}, {"bieg": bid, **TAG})
    w = {"p0_Pa": fl["initial_p_abs_Pa"], "p_k_Pa": fl["initial_p_abs_Pa"] + dp, "V_m3": case["dimensions_m"]["x"] * case["dimensions_m"]["y"] * case["dimensions_m"]["z"],
         "gamma": fl["gamma"], "kod_wyjscia": code, "bilans_zgloszony": 0.0, **TAG}
    run.write_artifact("wyniki.json", canonical(w))
    # energia poza gazem (1 − kₚ)·P(t) z karty, w tych samych chwilach co P(t)
    rows = (inp / "power.csv").read_text(encoding="utf-8").split()[1:]
    body = "t_s,nie_do_gazu_kp_W\n" + "".join(f"{r.split(',')[0]},{(1 - kp) * float(r.split(',')[1])}\n" for r in rows)
    run.write_artifact("wymiany.csv", body.encode())
    if code == 0:
        run.complete({"bieg": bid})
    return run.dir


def one_run(base: Path, bid: str, spec: tuple, regression: Path) -> dict:
    opis, case_mut, pt_mut, dp, code, exp_code, exp_status = spec
    d = base / bid
    inp = d / "wejscia"
    _write_inputs(inp, case_mut, pt_mut)
    pub = d / "opublikowane"
    pub.mkdir()
    rec = {"bieg": bid, "usterka": opis, "oczekiwany_kod": exp_code, "oczekiwany_status": exp_status,
           "manifest": {"oryginaly": {CASE_REL: sha256_file(INPUTS / CASE_REL), POWER_REL: sha256_file(INPUTS / POWER_REL)},
                        "wejscia": {p.name: sha256_file(p) for p in sorted(inp.iterdir())},
                        "brak_pliku": ["power.csv"] if pt_mut == "usun" else []}}
    errs = check_case(inp / "case.json")
    rec["preflight"] = errs
    if errs:
        rec.update(status="BLOCKED", kody=sorted({e["kod"] for e in errs}), etap="przed_startem", start_solvera=False)
    else:
        rd = _solver_tech(RunManager(d / "przebieg"), bid, inp, dp, code)
        v = verdict("T18", rd, inp / "power.csv", regression, [rd / "wyniki.json"])
        rec.update(status=v["status"], kody=[v["kod"]] if v["kod"] else [], etap="po_starcie", start_solvera=True, werdykt=v)
        if v["status"] == "PASS":
            shutil.copyfile(rd / "wyniki.json", pub / "wyniki.json")
    rec["opublikowane"] = sorted(p.name for p in pub.iterdir())
    rec["zgodny"] = (rec["status"] == exp_status and rec["kody"] == ([exp_code] if exp_code else []))
    (d / "odrzucenie.json" if rec["status"] != "PASS" else d / "werdykt.json").write_text(
        json.dumps(rec, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return rec


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K02.5-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=False)
    reg = out / "regresja_fixture"
    reg.mkdir()
    (reg / "ok.txt").write_text("TECH fixture\n..........\n10 passed in 1.00s\n", encoding="utf-8")
    biegi = {bid: one_run(out / "biegi", bid, spec, reg / "ok.txt") for bid, spec in RUNS.items()}
    built = [k for k in biegi if k != "K0_kontrola"]
    ok = sum(biegi[k]["zgodny"] and not biegi[k]["opublikowane"] for k in built)
    res = {"run_id": run_id, "stage": "K02", "increment": "K02.5 Odrzucenie złych danych (T18, P1)", "started": t0.isoformat(),
           "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k02_5"] + sys.argv[1:]),
           "biegi": biegi, "niezbudowane": NOT_BUILT,
           "podsumowanie": {"wlasciwe_odrzucenia": ok, "zbudowane": len(built), "wymagane": 8,
                            "kontrola_dodatnia": biegi["K0_kontrola"]["zgodny"] and biegi["K0_kontrola"]["opublikowane"] == ["wyniki.json"]}}
    s = res["podsumowanie"]
    s["ocena_T18"] = ("FAIL" if s["wlasciwe_odrzucenia"] < s["zbudowane"] or not s["kontrola_dodatnia"]
                      else "PASS" if s["wlasciwe_odrzucenia"] == s["wymagane"] else "BLOCKED")
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    lines = ["| Bieg | Usterka | Etap | Kod oczekiwany | Kod | Status | Opublikowane |", "|---|---|---|---|---|---|---|"]
    for k, r in biegi.items():
        lines.append(f"| {k} | {r['usterka']} | {r['etap']} | {r['oczekiwany_kod'] or '–'} | {', '.join(r['kody']) or '–'} | "
                     f"{r['status']} | {', '.join(r['opublikowane']) or 'nic'} |")
    for k, r in NOT_BUILT.items():
        lines.append(f"| {k} | {r['usterka']} | – | – | – | niebudowana ({r['status']}) | – |")
    (out / "odrzucenia.md").write_text("\n".join(lines) + f"\n\nWłaściwe odrzucenia {ok}/{len(built)} zbudowanych, "
                                       f"wymagane 8/8. Ocena T18: {s['ocena_T18']}.\n", encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    print(run(Path(ap.parse_args(argv).runs)))


if __name__ == "__main__":
    main()
