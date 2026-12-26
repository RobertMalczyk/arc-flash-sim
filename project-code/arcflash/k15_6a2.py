"""K15.6a2 (C5) — geometria i siatka S2 (gęstsza obudowa, krok 5 µs) przypadku V3-C5: T02, T37. Decyzja: decyzje/D-C5-SIATKA.md,
reguły: raporty/K15_6b_specyfikacja_uzupelnienie_2.md. Kontrole i przebieg to odebrany `k15_6a.run` na kartach S2; moduł k15_6a bez zmian.

Uruchomienie: python -X utf8 -m arcflash.k15_6a2 [--run-id ID]
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from contextlib import contextmanager
from pathlib import Path

from . import k15_6a as G
from .k00 import ROOT, code_hash

D, KARTA_REL, ETYKIETA = G.D, G.KARTA_REL, G.ETYKIETA
SIATKI_REL, CFD_REL, KLAPA_REL, FEA_REL = D + "siatki_S2.json", D + "cfd_S2.json", D + "klapa_S2.json", D + "fea.json"
UZUP_REL = "raporty/K15_6b_specyfikacja_uzupelnienie_2.md"
ROZNICE = {**G.ROZNICE, "cfd": G.ROZNICE["cfd"] | {"cfd/dt_s"}, "klapa": {"cfd/dt_s", "cfd/zapis_pol_co_krokow", "biegi/P1/kroki_odcinka"}}


@contextmanager
def karty_S2():
    """Na czas przebiegu k15_6a czyta karty S2; potem wraca do swoich."""
    nowe = {"SIATKI_REL": SIATKI_REL, "CFD_REL": CFD_REL, "KLAPA_REL": KLAPA_REL, "ROZNICE": ROZNICE}
    stare = {n: getattr(G, n) for n in nowe}
    try:
        for n, v in nowe.items():
            setattr(G, n, v)
        yield
    finally:
        for n, v in stare.items():
            setattr(G, n, v)


def run(runs: Path, run_id: str | None = None, root: Path = ROOT) -> Path:
    with karty_S2():
        return G.run(Path(runs), run_id or f"K15.6a2-{dt.datetime.now().astimezone():%Y%m%dT%H%M%S}-{code_hash()[:8]}", root)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--run-id", default=None)
    a = ap.parse_args(argv)
    print(run(Path(a.runs), a.run_id))
    return 0


if __name__ == "__main__":
    sys.exit(main())
