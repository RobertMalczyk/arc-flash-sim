"""K13.1 (T14): model wspornika z karty — siatka strukturalna C3D8I, INP z nagłówkiem mesh_id i tabela sił końca (format F08).

Kryteria: raporty/K13_1_specyfikacja.md. Oś x (utwierdzenie x = 0, koniec x = L), przekrój y ∈ [−b/2; b/2], z ∈ [−h/2; h/2];
węzły w x: x_i = L·(i/n_x)^gradacja. Zbiory: ELSET BELKA, NSET UTWIERDZENIE (x = 0), KONIEC (x = L), PUNKT (L; 0; 0), OS (y = z = 0).
"""
from __future__ import annotations

from pathlib import Path

from . import encje
from .mapowanie import NAGLOWEK_SIL

RAMA = "WSPORNIK-globalna"


class WspornikError(ValueError):
    pass


def siatka(karta: dict) -> dict:
    g, s = karta["geometria"], karta["siatka"]
    L, b, h = float(g["L_m"]), float(g["b_m"]), float(g["h_m"])
    nx, ny, nz, gr = int(s["n_x"]), int(s["n_y"]), int(s["n_z"]), float(s["gradacja_x"])
    if s["typ"] != "C3D8I":
        raise WspornikError(f"typ elementu {s['typ']!r}: K13.1 obsługuje C3D8I")
    if ny % 2 or nz % 2:
        raise WspornikError("n_y i n_z muszą być parzyste (węzeł P na osi końca)")
    x = [L * (i / nx) ** gr for i in range(nx + 1)]
    y = [-b / 2 + b * j / ny for j in range(ny + 1)]
    z = [-h / 2 + h * k / nz for k in range(nz + 1)]

    def nid(i, j, k):
        return 1 + i * (ny + 1) * (nz + 1) + j * (nz + 1) + k

    wezly = [(nid(i, j, k), x[i], y[j], z[k]) for i in range(nx + 1) for j in range(ny + 1) for k in range(nz + 1)]
    el = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                el.append([nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                           nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)])
    zb = {"UTWIERDZENIE": [nid(0, j, k) for j in range(ny + 1) for k in range(nz + 1)],
          "KONIEC": [nid(nx, j, k) for j in range(ny + 1) for k in range(nz + 1)],
          "PUNKT": [nid(nx, ny // 2, nz // 2)],
          "OS": [nid(i, ny // 2, nz // 2) for i in range(nx + 1)]}
    return {"wezly": wezly, "elementy": el, "zbiory": zb, "x": x, "L": L, "siatka_id": f"{s['typ']}_{nx}x{ny}x{nz}"}


def tekst_inp(karta: dict, m: dict) -> tuple[str, str]:
    """(mesh_id, pełny tekst INP z nagłówkiem). mesh_id = case_id:siatka_id:skrót treści (jak M04)."""
    lin = [f"** K13.1 arcflash/wspornik.py: wspornik {karta['case_id']} (m); oś x, utwierdzenie x = 0", "*NODE"]
    lin += [f"{n}, {x!r}, {y!r}, {z!r}" for n, x, y, z in m["wezly"]]
    lin.append(f"*ELEMENT, TYPE={karta['siatka']['typ']}, ELSET=BELKA")
    lin += [", ".join(str(v) for v in [e] + w) for e, w in enumerate(m["elementy"], 1)]
    for nazwa, ns in m["zbiory"].items():
        lin.append(f"*NSET, NSET={nazwa}")
        lin += [", ".join(str(v) for v in ns[i:i + 8]) for i in range(0, len(ns), 8)]
    tresc = ("\n".join(lin) + "\n").encode("utf-8")
    mid = encje.mesh_id_inp_tresci(tresc, karta["case_id"], m["siatka_id"])
    return mid, f"{encje.NAGLOWEK_INP}{mid}\n" + tresc.decode("utf-8")


def tekst_sil(karta: dict, m: dict, mid: str) -> str:
    """Tabela sił F08: siła końca rozdzielona równo na węzły NSET obciążenia, jedna chwila t_s (koniec kroku statycznego)."""
    o = karta["obciazenie"]
    ns = m["zbiory"].get(o["nset"])
    if not ns:
        raise WspornikError(f"brak NSET obciążenia {o['nset']!r}")
    F = float(o["znak"]) * float(o["F_N"]) / len(ns)
    lin = [f"# rama={RAMA}", f"# zrodlo=K13.1 karta obciazenia (F = {float(o['F_N'])!r} N, DOF {o['dof']}, znak {o['znak']})",
           ",".join(NAGLOWEK_SIL)]
    lin += [f"{mid},{n},{int(o['dof'])},{float(o['t_s'])!r},{F!r},N" for n in ns]
    return "\n".join(lin) + "\n"


def zapisz_model(karta: dict, d: Path) -> dict:
    m = siatka(karta)
    mid, inp = tekst_inp(karta, m)
    d.mkdir(parents=True, exist_ok=True)
    (d / "siatka.inp").write_text(inp, encoding="utf-8", newline="\n")
    (d / "sily.csv").write_text(tekst_sil(karta, m, mid), encoding="utf-8", newline="\n")
    return {"mesh_id": mid, "n_wezlow": len(m["wezly"]), "n_elementow": len(m["elementy"]),
            "zbiory": {k: len(v) for k, v in m["zbiory"].items()}, "siatka": m}
