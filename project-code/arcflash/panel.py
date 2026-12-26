"""Siatka konstrukcyjna panelu x_max (K13.4): płat S4 n_y × n_z na ścianie x = x_max karty REF-BOX, zapis przez M04 `encje.eksport_inp`
(normalna z karty, nagłówek mesh_id, tylko zbiór płata). Kryteria: raporty/K13_4_specyfikacja.md."""
from __future__ import annotations

from pathlib import Path

from . import encje

ZBIOR = "panel_x_max"


def siatka_panelu(karta_siatki: dict, rb: dict, path: Path) -> dict:
    """Węzły (x_max; y0 + a·i/n_y; z0 + b·j/n_z), elementy S4 (i, j) → (i+1, j) → (i+1, j+1) → (i, j+1), numery od karty."""
    o, d = [float(v) for v in rb["origin_m"]], rb["dimensions_m"]
    x, a, b = o[0] + float(d["x"]), float(d["y"]), float(d["z"])
    ny, nz = int(karta_siatki["n_y"]), int(karta_siatki["n_z"])
    w0, e0 = int(karta_siatki["wezly_od"]), int(karta_siatki["elementy_od"])
    nid = lambda i, j: w0 + j * (ny + 1) + i
    ids, xyz = [], []
    for j in range(nz + 1):
        for i in range(ny + 1):
            ids.append(nid(i, j))
            xyz.append([x, o[1] + a * i / ny, o[2] + b * j / nz])
    eids, conn = [], []
    for j in range(nz):
        for i in range(ny):
            eids.append(e0 + j * ny + i)
            conn.append([nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)])
    r = encje.eksport_inp(path, ids, xyz, eids, conn, ZBIOR, str(karta_siatki["typ"]), [float(v) for v in rb["panel"]["normal"]],
                          str(karta_siatki["case_id"]), str(karta_siatki["id"]))
    return {k: v for k, v in r.items() if k != "numery_elementow_inp"}


def punkt_srodka(rb: dict) -> list[float]:
    """Środek panelu x_max z wymiarów i początku karty REF-BOX."""
    o, d = [float(v) for v in rb["origin_m"]], rb["dimensions_m"]
    return [o[0] + float(d["x"]), o[1] + float(d["y"]) / 2, o[2] + float(d["z"]) / 2]
