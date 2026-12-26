"""Przebieg K17.2 (C4): końcowe wydanie raportu wyników na macierzy bez wierszy PLAN.

Raport tworzy odebrany moduł k14_4 (bez zmian), dwa razy; oba wydania muszą być bajtowo równe. Zmieniane są tylko nagłówki i zdania, które
w k14_4 opisują krok C3. Spec.: raporty/K17_1_specyfikacja.md §8.
Uruchomienie: python -X utf8 -m arcflash.k17_2 [--konfiguracja PLIK] [--dev]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

from . import k14_4
from .k00 import ROOT, code_hash, env_versions

SPEC_REL = "raporty/K17_1_specyfikacja.md"
KONF_REL = "inputs/przypadki/C4/raport_C4.json"
PLIKI = ("raport.json", "raport.md", "raport.html", "wiersze.csv", "wielkosci.csv", "t28_probki.json")
STATUSY = ("PASS", "FAIL", "BLOCKED", "PLAN")
_tabele_c3 = k14_4.tabele


def tabele(rap: dict, konf: dict) -> list[tuple]:
    """Dokument z k14_4 z podmienionymi czterema elementami opisującymi krok C3; każdy musi wystąpić dokładnie raz."""
    po = rap["bilans"]["po"]
    hist = sum(1 for w in rap["wiersze"] if w["status"] == "BLOCKED" and w["obowiazuje"])
    out, zm = [], []
    for el in _tabele_c3(rap, konf):
        if el[0] == "tab" and el[1] == ["Status", "Przed C3", "Po C3"]:
            el = ("tab", ["Status", "Liczba wierszy"], [[s, str(po.get(s, 0))] for s in STATUSY])
            zm.append("bilans")
        elif el[0] == "p" and el[1].startswith("PLAN: praca przed próbą"):
            el = ("p", f"PLAN oznacza pracę przed próbą; takich wierszy jest {po.get('PLAN', 0)}. BLOCKED obejmuje też wiersze historyczne, już "
                       f"zastąpione innymi (liczba: {hist}).")
            zm.append("plan")
        elif el == ("h2", "Wiersze zamknięte w tym kroku"):
            el = ("h2", "Wiersze zakresowe zamknięte raportem wyników")
            zm.append("naglowek")
        elif el[0] == "tab" and el[1] == ["Wiersz", "Etap / test / wariant", "Było", "Jest", "Podstawa i zakres"]:
            el = ("tab", ["Wiersz", "Etap / test / wariant", "Status", "Podstawa i zakres"], [[r[0], r[1], r[3], r[4]] for r in el[2]])
            zm.append("zamkniecia")
        out.append(el)
    if sorted(zm) != ["bilans", "naglowek", "plan", "zamkniecia"]:
        raise k14_4.RaportError("E_WEJSCIE", f"elementy kroku C3: {zm}")
    return out


def run(runs: Path = ROOT / "runs", konf_rel: str = KONF_REL, dev: bool = False) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = f"K17.2-{'DEV-' if dev else ''}{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True)
    k14_4.tabele = tabele
    try:
        W = [k14_4.run(out / f"wydanie_{i}", konf_rel, dev=True) for i in (1, 2)]
    finally:
        k14_4.tabele = _tabele_c3
    r = [json.loads((w / "results.json").read_text(encoding="utf-8")) for w in W]
    rowne = {n: (W[0] / n).read_bytes() == (W[1] / n).read_bytes() for n in PLIKI}
    for n in PLIKI:
        shutil.copyfile(W[0] / n, out / n)
    konf = json.loads((ROOT / konf_rel).read_text(encoding="utf-8"))
    bilans = r[0]["bilans"]["po"]
    kontrole = {"T52": [x["T52"]["status"] for x in r] == ["PASS"] * 2, "T28": [x["T28"]["status"] for x in r] == ["PASS"] * 2, "rowne_bajtowo": all(rowne.values()),
                "bilans": bilans == konf["bilans_po"], "bez_PLAN": not bilans.get("PLAN")}
    res = {"run_id": run_id, "stage": "K17", "increment": "K17.2 (C4) końcowe wydanie raportu wyników", "rodzaj": "TECH", "dev": dev,
           "started": t0.isoformat(), "code_sha256": kod, "env": env_versions(),
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k17_2", *sys.argv[1:]]),
           "spec": {"file": SPEC_REL, "sha256": k14_4._sha(ROOT / SPEC_REL)}, "konfiguracja": r[0]["konfiguracja"], "macierz": r[0]["macierz"],
           "wydania": [w.relative_to(out).as_posix() for w in W], "rowne": rowne, "kontrole": kontrole, "bilans": bilans,
           "status": "PASS" if all(kontrole.values()) else "FAIL", "T28_regresja": r[0]["T28"]["regresja"], "X": r[0]["X"],
           "niezgodnosci": r[0]["niezgodnosci_robocze"] + r[0]["niezgodnosci_wydania"],
           "pliki_sha256": {n: k14_4._sha(out / n) for n in PLIKI}, "finished": dt.datetime.now().astimezone().isoformat()}
    k14_4._wjson(out / "results.json", res)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--konfiguracja", default=KONF_REL)
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args(argv)
    out = run(Path(a.runs), a.konfiguracja, a.dev)
    r = json.loads((out / "results.json").read_text(encoding="utf-8"))
    print(out)
    print(r["status"], r["kontrole"], r["bilans"], r["T28_regresja"]["powod"], r["niezgodnosci"][:5], [k for k, v in r["X"].items() if v != "PASS"])


if __name__ == "__main__":
    main()
