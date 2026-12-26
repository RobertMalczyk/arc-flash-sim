"""K13.2 (T15): model pręta z karty — siatka strukturalna C3D8, INP z nagłówkiem mesh_id.

Kryteria: raporty/K13_2_specyfikacja.md. Oś x (podparcie x = 0, koniec x = L), przekrój y ∈ [0; b], z ∈ [0; h];
węzły w x: x_i = L·(i/n_x)^gradacja. Zbiory: ELSET PRET, NSET PODSTAWA (x = 0), O (0; 0; 0), OY (0; b; 0), OZ (0; 0; h),
KONIEC (x = L), PUNKT (L; 0; 0). Podparcie 3-2-1 (statycznie wyznaczalne) daje jednoosiowy stan naprężenia.
"""
from __future__ import annotations

from pathlib import Path

from . import encje

ELSET = "PRET"


class PretError(ValueError):
    pass


def siatka(karta: dict) -> dict:
    g, s = karta["geometria"], karta["siatka"]
    L, b, h = float(g["L_m"]), float(g["b_m"]), float(g["h_m"])
    nx, ny, nz, gr = int(s["n_x"]), int(s["n_y"]), int(s["n_z"]), float(s["gradacja_x"])
    if s["typ"] != "C3D8":
        raise PretError(f"typ elementu {s['typ']!r}: K13.2 obsługuje C3D8")
    if not (L > 0 and b > 0 and h > 0 and nx >= 1 and ny >= 1 and nz >= 1):
        raise PretError("geometria i podział muszą być dodatnie")
    x = [L * (i / nx) ** gr for i in range(nx + 1)]
    y = [b * j / ny for j in range(ny + 1)]
    z = [h * k / nz for k in range(nz + 1)]

    def nid(i, j, k):
        return 1 + i * (ny + 1) * (nz + 1) + j * (nz + 1) + k

    wezly = [(nid(i, j, k), x[i], y[j], z[k]) for i in range(nx + 1) for j in range(ny + 1) for k in range(nz + 1)]
    el = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                el.append([nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                           nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)])
    zb = {"PODSTAWA": [nid(0, j, k) for j in range(ny + 1) for k in range(nz + 1)],
          "O": [nid(0, 0, 0)], "OY": [nid(0, ny, 0)], "OZ": [nid(0, 0, nz)],
          "KONIEC": [nid(nx, j, k) for j in range(ny + 1) for k in range(nz + 1)],
          "PUNKT": [nid(nx, 0, 0)]}
    return {"wezly": wezly, "elementy": el, "zbiory": zb, "x": x, "L": L, "A0": b * h, "siatka_id": f"{s['typ']}_{nx}x{ny}x{nz}"}


def tekst_inp(karta: dict, m: dict) -> tuple[str, str]:
    """(mesh_id, pełny tekst INP z nagłówkiem). mesh_id = case_id:siatka_id:skrót treści (jak M04)."""
    lin = [f"** K13.2 arcflash/pret.py: pręt {karta['case_id']} (m); oś x, podparcie x = 0", "*NODE"]
    lin += [f"{n}, {x!r}, {y!r}, {z!r}" for n, x, y, z in m["wezly"]]
    lin.append(f"*ELEMENT, TYPE={karta['siatka']['typ']}, ELSET={ELSET}")
    lin += [", ".join(str(v) for v in [e] + w) for e, w in enumerate(m["elementy"], 1)]
    for nazwa, ns in m["zbiory"].items():
        lin.append(f"*NSET, NSET={nazwa}")
        lin += [", ".join(str(v) for v in ns[i:i + 8]) for i in range(0, len(ns), 8)]
    tresc = ("\n".join(lin) + "\n").encode("utf-8")
    mid = encje.mesh_id_inp_tresci(tresc, karta["case_id"], m["siatka_id"])
    return mid, f"{encje.NAGLOWEK_INP}{mid}\n" + tresc.decode("utf-8")


def zapisz_model(karta: dict, d: Path) -> dict:
    m = siatka(karta)
    mid, inp = tekst_inp(karta, m)
    d.mkdir(parents=True, exist_ok=True)
    (d / "siatka.inp").write_text(inp, encoding="utf-8", newline="\n")
    return {"mesh_id": mid, "n_wezlow": len(m["wezly"]), "n_elementow": len(m["elementy"]),
            "zbiory": {k: len(v) for k, v in m["zbiory"].items()}, "siatka": m}
