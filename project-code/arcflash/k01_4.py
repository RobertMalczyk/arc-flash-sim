"""Przebieg K01.4 (T35 Dataset Manager, TECH): karta próby, przeliczenie punktu z typem ciśnienia, rejestr kanałów z kwarantanną.

Uruchomienie:  python -X utf8 -m arcflash.k01_4 [--runs runs]
Kryteria: raporty/K01_4_specyfikacja.md. Fixture kanałów są techniczne (bez liczb pomiarowych).
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

from .dataset import PRESSURE_TYPES, UnitError, build_registry, check_card, convert_point, load_cards
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

REG_REL = "zrodla/kanaly.json"
CARDS_REL = "zrodla/karty_prob"
SPEC_REL = "raporty/K01_4_specyfikacja.md"
FIX_TAG = {"techniczny": True, "charakter": "TECH fixture — nie pomiar"}


def point_trials() -> dict:
    ok = {t: convert_point(1, "ms", 2, "kPa", t) for t in PRESSURE_TYPES}
    bad_inputs = {
        "brak_typu": (1, "ms", 2, "kPa", None),
        "typ_spoza_listy": (1, "ms", 2, "kPa", "nadcisnienie"),
        "jednostka_kpa": (1, "ms", 2, "kpa", "przyrost"),
        "cisnienie_w_ms": (1, "ms", 2, "ms", "przyrost"),
        "czas_nieznany": (1, "msec", 2, "kPa", "przyrost"),
    }
    bad = {}
    for k, args in bad_inputs.items():
        try:
            bad[k] = {"decyzja": "PRZYJETO", "wynik": convert_point(*args)}
        except UnitError as e:
            bad[k] = {"decyzja": "ODMOWA", "powod": str(e)}
    return {"wejscie": {"t": 1, "t_unit": "ms", "p": 2, "p_unit": "kPa"}, "D1": ok, "D2": bad}


def fixtures() -> tuple[list[dict], dict, dict]:
    """D5: opisy kanałów TECH. Zwraca (kanały, karta fixture, oczekiwany powód dla każdego id)."""
    base = {"karta": "TECH-FIX", "wielkosc": "cisnienie", "jednostka": "kPa", "jednostka_czasu": "ms",
            "typ_cisnienia": "absolutne", "pochodzenie": {"niepodane": "TECH fixture — nie pomiar"}, **FIX_TAG}
    chans = [
        {**base, "kanal_id": "FIX-F0-poprawny"},
        {"kanal_id": "FIX-F1-bez-opisu", "karta": "TECH-FIX", **FIX_TAG},
        {k: v for k, v in {**base, "kanal_id": "FIX-F2-bez-typu"}.items() if k != "typ_cisnienia"},
        {**base, "kanal_id": "FIX-F3-jednostka", "jednostka": "kpa"},
        {**base, "kanal_id": "FIX-F4-dubel"},
        {**base, "kanal_id": "FIX-F4-dubel", "wielkosc": "prad", "jednostka": "kA", "typ_cisnienia": None},
        {**base, "kanal_id": "FIX-F5-karta", "karta": "NIEZNANA"},
    ]
    chans[5].pop("typ_cisnienia")
    card = {"karta_id": "TECH-FIX", "kanaly": [c["kanal_id"] for c in chans], **FIX_TAG}
    expect = {"FIX-F0-poprawny": None, "FIX-F1-bez-opisu": "brak pola", "FIX-F2-bez-typu": "ciśnienie bez typu",
              "FIX-F3-jednostka": "nie pasuje", "FIX-F4-dubel": "zdublowany", "FIX-F5-karta": "nieznana karta"}
    return chans, card, expect


def write_table(reg: dict, cards: dict, path: Path) -> None:
    lines = ["| Kanał | Karta próby | Wielkość | Jednostka (czas) | Typ ciśnienia | Charakter | Pochodzenie | Dane |",
             "|---|---|---|---|---|---|---|---|"]
    for c in reg["przyjete"]:
        p = c["pochodzenie"]
        src = (", ".join(f"PDF s.{q['strona']}" for q in p["cytat"]) if "cytat" in p else
               f"{p['plik']} (sha256 {p['sha256'][:8]}…)" if "plik" in p else f"niepodane: {p['niepodane']}")
        lines.append(f"| {c['kanal_id']} | {c['karta']} | {c['wielkosc']} | {c['jednostka']} ({c['jednostka_czasu']}) | "
                     f"{c.get('typ_cisnienia', 'nie dotyczy')} | {c['charakter']} | {src} | {c['dane']} |")
    lines.append(f"\nPrzyjęte {reg['n_przyjetych']}/{reg['n_kanalow']}, kwarantanna {reg['n_kwarantanna']}. "
                 f"Karty: {', '.join(cards)}.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    reg_path = ROOT / REG_REL
    run_id = run_id or f"K01.4-{t0:%Y%m%dT%H%M%S}-{sha256_file(reg_path)[:8]}"
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=False)
    raw = json.loads(reg_path.read_text(encoding="utf-8"))
    cards = load_cards(ROOT / CARDS_REL)
    reg = build_registry(raw["kanaly"], cards, ROOT)

    fx, fx_card, expect = fixtures()
    mixed = build_registry(copy.deepcopy(raw["kanaly"]) + fx, {**cards, "TECH-FIX": fx_card}, ROOT)
    q_by_id = {}
    for q in mixed["kwarantanna"]:
        q_by_id.setdefault(q["kanal"]["kanal_id"], []).append(q["powody"])
    fx_eval = {}
    for fid, want in expect.items():
        got = q_by_id.get(fid)
        fx_eval[fid] = {"oczekiwane": "PRZYJETY" if want is None else f"KWARANTANNA ({want})",
                        "wynik": "PRZYJETY" if got is None else "KWARANTANNA", "powody": got,
                        "zgodne": (got is None) if want is None else (got is not None and all(any(want in r for r in g) for g in got))}

    res = {"run_id": run_id, "stage": "K01", "increment": "K01.4 Dataset Manager (T35, TECH)", "started": t0.isoformat(),
           "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "registry": {"file": REG_REL, "sha256": sha256_file(reg_path)},
           "cards": {k: {"file": f"{CARDS_REL}/{k}.json", "sha256": sha256_file(ROOT / CARDS_REL / f"{k}.json")} for k in cards},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k01_4"] + sys.argv[1:]),
           "points": point_trials(),
           "D3_cards": {k: check_card(c, ROOT) for k, c in cards.items()},
           "D4_registry": {k: v for k, v in reg.items() if k != "przyjete"} | {"przyjete_id": [c["kanal_id"] for c in reg["przyjete"]]},
           "D5_fixtures": {"ocena": fx_eval, "przyjete_id": [c["kanal_id"] for c in mixed["przyjete"]],
                           "n_kwarantanna": mixed["n_kwarantanna"]},
           "poza_zakresem": {"T35_0_kolizji_TEST_HOLD": "odłożone decyzją D03 v2",
                             "T35_krzywa_kopia_inny_strzal": "brak zmierzonych krzywych w projekcie (karta LI-CYL: 'No measured channels are bundled'); bez digitalizacji"}}
    shutil.copyfile(reg_path, out / "kanaly.snapshot.json")
    (out / "karty_prob").mkdir()
    for k in cards:
        shutil.copyfile(ROOT / CARDS_REL / f"{k}.json", out / "karty_prob" / f"{k}.json")
    (out / "kwarantanna_fixture_TECH.json").write_text(json.dumps(mixed["kwarantanna"], indent=2, ensure_ascii=False), encoding="utf-8")
    write_table(reg, cards, out / "rejestr_kanalow.md")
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
