"""Niezależny odczyt eksportu geometrii.

A: ponowny import STEP w nowej sesji Gmsh/OCC, odczyt getMass.
B: własny parser MSH 2.2 (bez Gmsh); V z twierdzenia o dywergencji, A i normalna z trójkątów.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


# ---------------- A: STEP przez OCC ----------------
def read_step_occ(step: Path, panel_axis: int = 0, panel_side: str = "max") -> dict:
    import gmsh

    gmsh.initialize(["-noenv"])
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("readback")
        gmsh.model.occ.importShapes(str(step))
        gmsh.model.occ.synchronize()
        vols = gmsh.model.getEntities(3)
        V = sum(gmsh.model.occ.getMass(3, t) for _, t in vols)
        surfs = gmsh.model.getEntities(2)
        bbs = {t: gmsh.model.getBoundingBox(2, t) for _, t in surfs}
        k = panel_axis
        ext = max(bb[3 + k] for bb in bbs.values()) if panel_side == "max" else min(bb[k] for bb in bbs.values())
        tol = 1e-6  # m; OCC poszerza obwiednie o ~1e-7 m
        panel = [t for t, bb in bbs.items() if abs(bb[k] - ext) < tol and abs(bb[3 + k] - ext) < tol]
        A = sum(gmsh.model.occ.getMass(2, t) for t in panel)
        return {"V_m3": V, "A_panel_m2": A, "n_volumes": len(vols), "n_surfaces": len(surfs),
                "panel_surface_tags": panel}
    finally:
        gmsh.finalize()


# ---------------- B: parser MSH 2.2 ----------------
def parse_msh22(path: Path) -> dict:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    i, names, nodes, tris = 0, {}, {}, []
    if not any(l.startswith("2.2") for l in lines[:3]):
        raise ValueError(f"{path}: oczekiwano MSH 2.2")
    while i < len(lines):
        s = lines[i].strip()
        if s == "$PhysicalNames":
            n = int(lines[i + 1])
            for l in lines[i + 2:i + 2 + n]:
                dim, tag, name = l.split(maxsplit=2)
                names[(int(dim), int(tag))] = name.strip('"')
            i += 2 + n
        elif s == "$Nodes":
            n = int(lines[i + 1])
            for l in lines[i + 2:i + 2 + n]:
                p = l.split()
                nodes[int(p[0])] = (float(p[1]), float(p[2]), float(p[3]))
            i += 2 + n
        elif s == "$Elements":
            n = int(lines[i + 1])
            for l in lines[i + 2:i + 2 + n]:
                p = [int(v) for v in l.split()]
                etype, ntags = p[1], p[2]
                if etype == 2:  # trójkąt liniowy
                    tris.append((p[3], tuple(p[3 + ntags:3 + ntags + 3])))
            i += 2 + n
        else:
            i += 1
    ids = sorted(nodes)
    idx = {k: j for j, k in enumerate(ids)}
    X = np.array([nodes[k] for k in ids])
    phys = np.array([t[0] for t in tris])
    conn = np.array([[idx[v] for v in t[1]] for t in tris])
    return {"names": names, "X": X, "phys": phys, "tri": conn}


def surface_metrics(mesh: dict, panel_name: str) -> dict:
    X, tri, phys = mesh["X"], mesh["tri"], mesh["phys"]
    a, b, c = X[tri[:, 0]], X[tri[:, 1]], X[tri[:, 2]]
    cr = np.cross(b - a, c - a)  # 2·pole·n
    centroid_body = X[np.unique(tri)].mean(axis=0)
    tri_c = (a + b + c) / 3.0
    outward = np.einsum("ij,ij->i", cr, tri_c - centroid_body) >= 0
    flipped = int((~outward).sum())
    cr_out = np.where(outward[:, None], cr, -cr)
    # V = (1/3)∮ x·n dA = Σ (a·(b×c))/6 po zorientowanych trójkątach — liczone na cr_out
    V = float(np.sum(np.einsum("ij,ij->i", tri_c, cr_out)) / 6.0)
    name_to_tag = {n: t for (d, t), n in mesh["names"].items() if d == 2}
    if panel_name not in name_to_tag:
        raise KeyError(f"brak grupy {panel_name!r} w eksporcie; są {sorted(name_to_tag)}")
    m = phys == name_to_tag[panel_name]
    A = float(np.linalg.norm(cr[m], axis=1).sum() / 2.0)
    nsum = cr_out[m].sum(axis=0)
    n = nsum / np.linalg.norm(nsum)
    return {"V_m3": V, "A_panel_m2": A, "n_panel": n.tolist(), "n_tri_total": int(len(tri)),
            "n_tri_panel": int(m.sum()), "n_tri_flipped_to_outward": flipped,
            "groups_2d": sorted(name_to_tag), "groups_3d": sorted(n_ for (d, _), n_ in mesh["names"].items() if d == 3)}


def group_metrics(mesh: dict) -> dict:
    """Pole i średnia (ważona polem) normalna na zewnątrz dla każdej grupy 2D; V z dywergencji.

    Zwrot „na zewnątrz” względem środka węzłów — poprawne dla brył wypukłych (prostopadłościan, walec).
    """
    X, tri, phys = mesh["X"], mesh["tri"], mesh["phys"]
    a, b, c = X[tri[:, 0]], X[tri[:, 1]], X[tri[:, 2]]
    cr = np.cross(b - a, c - a)
    centroid_body = X[np.unique(tri)].mean(axis=0)
    tri_c = (a + b + c) / 3.0
    outward = np.einsum("ij,ij->i", cr, tri_c - centroid_body) >= 0
    cr_out = np.where(outward[:, None], cr, -cr)
    V = float(np.sum(np.einsum("ij,ij->i", tri_c, cr_out)) / 6.0)
    groups = {}
    for (d, tag), name in mesh["names"].items():
        if d != 2:
            continue
        m = phys == tag
        A = float(np.linalg.norm(cr[m], axis=1).sum() / 2.0)
        nsum = cr_out[m].sum(axis=0)
        nn = float(np.linalg.norm(nsum))
        groups[name] = {"A_m2": A, "n_tri": int(m.sum()),
                        "n_mean": (nsum / nn).tolist() if nn > 1e-12 * max(A, 1e-30) else [0.0, 0.0, 0.0],
                        "n_mean_norm_over_A": nn / 2.0 / A if A > 0 else 0.0}
    return {"V_m3": V, "groups": groups, "n_tri_total": int(len(tri)),
            "n_tri_flipped_to_outward": int((~outward).sum()),
            "groups_3d": sorted(n_ for (d, _), n_ in mesh["names"].items() if d == 3)}
