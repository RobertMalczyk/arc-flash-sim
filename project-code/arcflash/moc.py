"""Moc czynna łuku z synchronicznych u(t), i(t) (T05, K03.2; A01, F04a). Kryteria: raporty/K03_2_specyfikacja.md.

Konwencja odbiornikowa na porcie łuku: p(t) = Σₖ uₖ(t)·iₖ(t), uₖ względem wspólnego odniesienia topologii, iₖ do portu.
P > 0 = energia dostarczona do łuku. Łuk jest pasywny: E ≤ 0 w oknie → odmowa E_ZNAK (odwrócony prąd lub zły port).
Iloczyn wartości skutecznych ani U znamionowe nie wyznaczają mocy łuku — liczona jest wyłącznie suma chwilowych uₖiₖ.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .czas import CzasError, Seria, calka_okna, znajdz_luki

TOPOLOGIE = {"1f": ["L1"], "3f-gwiazda-N": ["L1", "L2", "L3"]}
KIERUNKI = {"do_portu": 1.0, "od_portu": -1.0}


def wczytaj_ui(csv_path: Path, port_luku: str, meta_path: Path | None = None) -> dict:
    """Waliduje port, topologię, fazy, jednostki i konwencję; zwraca serie p(t) całkowitą i fazowe w t_s."""
    csv_path = Path(csv_path)
    meta = json.loads(Path(meta_path or csv_path.with_suffix(".json")).read_text(encoding="utf-8"))
    if meta.get("port") != port_luku:
        raise CzasError("E_PORT", f"{csv_path.name}: rejestracja z portu {meta.get('port')!r}, port łuku to {port_luku!r}")
    topo = meta.get("topologia")
    if topo not in TOPOLOGIE or list(meta.get("fazy", [])) != TOPOLOGIE.get(topo):
        raise CzasError("E_FAZY", f"{csv_path.name}: topologia {topo!r} / fazy {meta.get('fazy')} nieudokumentowane")
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.reader(f) if r]
    head = [c.strip() for c in rows[0]]
    if head[0] != "t_lok_s":
        raise CzasError("E_FORMAT", f"{csv_path.name}: pierwsza kolumna {head[0]!r}, oczekiwano 't_lok_s'")
    for c in head[1:]:
        unit = c.rsplit("_", 1)[-1]
        if (c.startswith("u_") and unit != "V") or (c.startswith("i_") and unit != "A") or not c.startswith(("u_", "i_")):
            raise CzasError("E_JEDNOSTKA", f"{csv_path.name}: kanał {c!r} — wymagane u_<faza>_V i i_<faza>_A (SI)")
    brak = [c for f in TOPOLOGIE[topo] for c in (f"u_{f}_V", f"i_{f}_A") if c not in head]
    if brak:
        raise CzasError("E_FAZY", f"{csv_path.name}: brak kanałów {brak} dla topologii {topo}")
    if meta.get("kierunek_pradu") not in KIERUNKI:
        raise CzasError("E_KONWENCJA", f"{csv_path.name}: kierunek_pradu {meta.get('kierunek_pradu')!r} — wymagane {list(KIERUNKI)}")
    sgn = KIERUNKI[meta["kierunek_pradu"]]
    data = np.array([[float(x) for x in r] for r in rows[1:]], dtype=float)
    t_lok = data[:, 0]
    if not np.all(np.isfinite(t_lok)) or np.any(np.diff(t_lok) <= 0):
        raise CzasError("E_CZAS", f"{csv_path.name}: czas lokalny musi być skończony i ściśle rosnący")
    t_s = t_lok - float(meta["t_znacznik_lok_s"])
    col = {c: data[:, k] for k, c in enumerate(head)}
    pk = {f: col[f"u_{f}_V"] * sgn * col[f"i_{f}_A"] for f in TOPOLOGIE[topo]}
    p = np.sum(list(pk.values()), axis=0)
    ok = np.isfinite(p)
    luki = znajdz_luki(t_s, ok)
    mk = lambda v, kan: Seria(t_s[ok], v[ok], kan, "W", meta.get("zegar", "?"), meta["port"], luki, csv_path.name)
    return {"P": mk(p, "P_W"), "fazy": {f: mk(v, f"P_{f}_W") for f, v in pk.items()},
            "meta": {"port": meta["port"], "tryb": "Replay", "topologia": topo, "fazy": TOPOLOGIE[topo],
                     "odniesienie_napiecia": meta.get("odniesienie_napiecia"), "konwencja": "odbiornikowa, P>0 do łuku",
                     "kierunek_pradu_w_pliku": meta["kierunek_pradu"], "prad_odwrocony": sgn < 0}}


def energia(rec: dict, a: float, b: float) -> dict:
    """E i P = E/T w oknie (bez uzupełniania luk). E ≤ 0 → E_ZNAK. Moce faz informacyjnie (mogą być ujemne, Blondel)."""
    c = calka_okna(rec["P"], a, b)
    E = c["calka_okno"]
    if E is not None and E <= 0:
        raise CzasError("E_ZNAK", f"E = {E:.6g} J ≤ 0 na porcie łuku — odwrócony prąd bez deklaracji lub zły port")
    fz = {f: calka_okna(s, a, b)["calka_okno"] for f, s in rec["fazy"].items()}
    return {"okno_s": [a, b], "E_J": E, "status_okna": c["status_okna"], "E_pokryte_J": c["calka_pokryta"],
            "pokrycie": c["pokrycie"], "P_sr_W": None if E is None else E / (b - a),
            "fazy": {f: {"E_J": e, "P_sr_W": None if e is None else e / (b - a)} for f, e in fz.items()}}
