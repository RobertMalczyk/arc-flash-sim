"""Geometry Manager (M03) dla K00: prostopadłościan z karty, nazwane encje, eksport STEP i MSH."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .case import BoxCase

# Nazwy encji. Panel to ściana wskazana w karcie, pozostałe ściany są sztywne.
GAS = "gaz"


def face_name(face: str, panel_face: str) -> str:
    return f"panel_{face}" if face == panel_face else f"sciana_{face}"


def rigid_transform(points_local: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """p_glob = R p_lok + t przez macierz jednorodną 4×4."""
    R = np.asarray(R, float)
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-12) or not np.isclose(np.linalg.det(R), 1.0):
        raise ValueError("R nie jest obrotem właściwym")
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.asarray(t, float)
    P = np.c_[np.asarray(points_local, float), np.ones(len(points_local))]
    return (P @ T.T)[:, :3]


def _classify_face(bb, lo, hi, tol):
    """Zwraca nazwę ściany (x_min…z_max) po jej obwiedni."""
    xmin, ymin, zmin, xmax, ymax, zmax = bb
    mins, maxs = (xmin, ymin, zmin), (xmax, ymax, zmax)
    for i, ax in enumerate("xyz"):
        if abs(maxs[i] - mins[i]) < tol:
            if abs(mins[i] - lo[i]) < tol:
                return f"{ax}_min"
            if abs(mins[i] - hi[i]) < tol:
                return f"{ax}_max"
    raise RuntimeError(f"nie rozpoznano ściany o obwiedni {bb}")


def build_and_export(case: BoxCase, out_dir: Path, mesh_size_m: float = 0.1,
                     frame_shift_m=(0.0, 0.0, 0.0)) -> dict:
    """Buduje bryłę w Gmsh/OCC, nadaje grupy fizyczne i eksportuje STEP oraz siatkę powierzchni MSH 2.2.

    Położenie globalne: narożnik = R·origin_m + t, z R = I, t = frame_shift_m.
    """
    import gmsh

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    corner = rigid_transform(np.array([case.origin_m]), np.eye(3), np.array(frame_shift_m))[0]
    lo = corner
    hi = corner + np.array(case.dims_m)
    tol = 1e-6  # m; OCC poszerza obwiednie o ~1e-7 m

    gmsh.initialize(["-noenv"])
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(case.case_id)
        vol = gmsh.model.occ.addBox(*lo, *case.dims_m)
        gmsh.model.occ.synchronize()
        faces = gmsh.model.getBoundary([(3, vol)], oriented=False)
        names = {}
        for dim, tag in faces:
            f = _classify_face(gmsh.model.getBoundingBox(dim, tag), lo, hi, tol)
            names[face_name(f, case.panel_face)] = tag
        if len(names) != 6:
            raise RuntimeError(f"oczekiwano 6 unikalnych ścian, jest {sorted(names)}")
        gmsh.model.addPhysicalGroup(3, [vol], name=GAS)
        for n, tag in sorted(names.items()):
            gmsh.model.addPhysicalGroup(2, [tag], name=n)
        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size_m)
        gmsh.model.mesh.generate(2)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.SaveAll", 0)
        step = out_dir / f"{case.case_id}.step"
        msh = out_dir / f"{case.case_id}_surf.msh"
        geo = out_dir / f"{case.case_id}.geo_unrolled"
        gmsh.write(str(step))
        gmsh.write(str(msh))
        gmsh.write(str(geo))
        versions = {"gmsh": gmsh.__version__}
    finally:
        gmsh.finalize()
    return {"step": step, "msh": msh, "geo_unrolled": geo, "face_tags": names,
            "corner_lo_m": lo.tolist(), "corner_hi_m": hi.tolist(), "versions": versions}
