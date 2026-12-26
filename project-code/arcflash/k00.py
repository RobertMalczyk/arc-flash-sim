"""Przebieg K00: manifest → karta → geometria i eksport → niezależne odczyty → energia → przypadek błędny → obraz.

Uruchomienie:  python -m arcflash.k00 [--inputs inputs/startowe] [--case models/REF-BOX/case.json] [--runs runs]
Model nie czyta reference/technical-oracles.json (to plik warstwy testowej).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import shutil
import sys
from pathlib import Path

import numpy as np

from . import __version__
from .case import load_box_case
from .geometry import GAS, build_and_export, face_name
from .manifest import read_sums, sha256_file, verify
from .power import energy_J, load_power_csv
from .readback import parse_msh22, read_step_occ, surface_metrics

ROOT = Path(__file__).resolve().parent.parent


def code_hash() -> str:
    import hashlib
    h = hashlib.sha256()
    for p in sorted((ROOT / "arcflash").glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def env_versions() -> dict:
    import gmsh, matplotlib
    return {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
            "gmsh": gmsh.__version__, "matplotlib": matplotlib.__version__, "arcflash": __version__}


def mutate_one_byte(src: Path, dst: Path, old: bytes, new: bytes) -> dict:
    data = src.read_bytes()
    if len(old) != len(new) or data.count(old) != 1:
        raise ValueError("zmiana musi dotyczyć jednego, jednoznacznego miejsca o tej samej długości")
    pos = data.index(old)
    diff = [pos + k for k in range(len(old)) if old[k] != new[k]]
    if len(diff) != 1:
        raise ValueError("zmiana musi dotyczyć dokładnie jednego bajtu")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data.replace(old, new))
    return {"offset": diff[0], "byte_before": data[diff[0]:diff[0] + 1].decode(), "byte_after": new[diff[0] - pos:diff[0] - pos + 1].decode()}


def render_view(mesh: dict, panel_name: str, res: dict, out_png: Path, run_id: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    X, tri, phys = mesh["X"], mesh["tri"], mesh["phys"]
    name_to_tag = {n: t for (d, t), n in mesh["names"].items() if d == 2}
    fig = plt.figure(figsize=(9, 7.5), dpi=130)
    ax = fig.add_subplot(111, projection="3d")
    for n, tag in name_to_tag.items():
        m = phys == tag
        is_panel = n == panel_name
        pc = Poly3DCollection(X[tri[m]], facecolor="#d9480f" if is_panel else "#adb5bd",
                              alpha=0.85 if is_panel else 0.12, edgecolor="#555" if is_panel else "#999", linewidth=0.3)
        ax.add_collection3d(pc)
    lo, hi = X.min(axis=0), X.max(axis=0)
    L = hi - lo
    # normalna panelu z eksportu
    m = phys == name_to_tag[panel_name]
    pc_center = X[np.unique(tri[m])].mean(axis=0)
    n = np.array(res["readback_B_msh"]["n_panel"])
    ax.quiver(*pc_center, *(n * 0.3), color="#d9480f", linewidth=2.5, arrow_length_ratio=0.25)
    ax.text(*(pc_center + n * 0.34), f"n = ({n[0]:+.0f}, {n[1]:+.0f}, {n[2]:+.0f})", color="#d9480f", fontsize=10)
    top = np.array([pc_center[0] + 0.05, pc_center[1], hi[2] + 0.10])
    ax.text(*top, f"{panel_name}  (A = {res['readback_B_msh']['A_panel_m2']:.3f} m²)", color="#d9480f",
            fontsize=10, weight="bold", ha="left")
    # wymiary
    ax.text(lo[0] + L[0] / 2, lo[1] - 0.08, lo[2], f"x: {L[0]:.3f} m", ha="center", fontsize=9)
    ax.text(hi[0] + 0.05, lo[1] + L[1] / 2, lo[2], f"y: {L[1]:.3f} m", fontsize=9)
    ax.text(lo[0] - 0.05, lo[1], lo[2] + L[2] / 2, f"z: {L[2]:.3f} m", ha="right", fontsize=9)
    ax.text(*(lo + L / 2 - np.array([0.1, 0, 0])), GAS, color="#495057", fontsize=10, style="italic")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]", labelpad=8)
    pad = 0.15
    ax.set_xlim(lo[0] - pad, hi[0] + 0.45); ax.set_ylim(lo[1] - pad, hi[1] + pad); ax.set_zlim(lo[2] - pad, hi[2] + pad)
    ax.set_box_aspect((hi[0] + 0.45 - lo[0] + pad, L[1] + 2 * pad, L[2] + 2 * pad))
    ax.view_init(elev=22, azim=-58)
    rb = res["readback_B_msh"]; ra = res["readback_A_step"]
    txt = (f"Odczyt z eksportu (MSH, własny parser):  V = {rb['V_m3']:.9f} m³   A_panel = {rb['A_panel_m2']:.9f} m²\n"
           f"Odczyt z eksportu (STEP → OCC):           V = {ra['V_m3']:.9f} m³   A_panel = {ra['A_panel_m2']:.9f} m²\n"
           f"E = ∫P dt [0; 0,1 s] = {res['energy']['E_J']:.6f} J      run_id: {run_id}")
    fig.text(0.02, 0.02, txt, family="monospace", fontsize=8)
    fig.suptitle(f"K00 / {res['case_id']} — bryła, nazwane ściany i panel", fontsize=12)
    fig.subplots_adjust(left=0.0, right=0.92)
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


def run(inputs: Path, case_rel: str, runs: Path, run_id: str | None = None) -> Path:
    t_start = dt.datetime.now().astimezone()
    sums_file = inputs / "SHA256SUMS"
    sums = read_sums(sums_file)
    input_digest = sha256_file(sums_file)[:8]
    run_id = run_id or f"K00-{t_start:%Y%m%dT%H%M%S}-{input_digest}"
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=False)
    res: dict = {"run_id": run_id, "stage": "K00", "started": t_start.isoformat(), "code_sha256": code_hash(),
                 "env": env_versions(), "inputs_dir": str(inputs), "SHA256SUMS_sha256": sha256_file(sums_file),
                 "command": " ".join([Path(sys.executable).name, "-m", "arcflash.k00"] + sys.argv[1:])}

    # 1. Manifest: tylko pliki zużywane przez model (wzorce testowe nie są otwierane przez model)
    case_path = inputs / case_rel
    case_rel = case_rel.replace("\\", "/")
    if case_rel not in sums:
        raise SystemExit(f"{case_rel} nie występuje w SHA256SUMS")
    case_check = verify(inputs, {case_rel: sums[case_rel]})
    if not case_check[0].ok:
        raise SystemExit(f"Manifest niezgodny: {case_rel}")
    case = load_box_case(case_path)
    rel = str(Path(case_rel).parent / case.power_csv).replace("\\", "/")
    used = {k: sums[k] for k in (case_rel, rel)}
    checks = verify(inputs, used)
    res["manifest"] = {"scope": "pliki wejściowe modelu", "files": [c.as_dict() for c in checks],
                       "n_ok": sum(c.ok for c in checks), "n": len(checks), "n_in_SHA256SUMS": len(sums)}
    if not all(c.ok for c in checks):
        raise SystemExit(f"Manifest niezgodny: {[c.file for c in checks if not c.ok]}")

    # 2. Karta i moc (model czyta tylko case.json i power.csv)
    t, p = load_power_csv(case_path.parent / case.power_csv)
    res["case_id"] = case.case_id
    res["case"] = {"dims_m": case.dims_m, "origin_m": case.origin_m, "panel_face": case.panel_face,
                   "panel_normal_card": case.panel_normal_card, "files_read": [case_rel, str(Path(case_rel).parent / case.power_csv)]}

    # 3. Geometria i eksport
    exp = build_and_export(case, out / "model")
    res["export"] = {k: (str(v.relative_to(out)) if isinstance(v, Path) else v) for k, v in exp.items()}
    res["export"]["sha256"] = {k: sha256_file(exp[k]) for k in ("step", "msh", "geo_unrolled")}

    # 4. Niezależne odczyty eksportu
    panel = face_name(case.panel_face, case.panel_face)
    axis = "xyz".index(case.panel_face[0]); side = case.panel_face[2:]
    res["readback_A_step"] = read_step_occ(exp["step"], axis, side)
    mesh = parse_msh22(exp["msh"])
    res["readback_B_msh"] = surface_metrics(mesh, panel)

    # 5. Energia
    E = energy_J(t, p, 0.0, 0.1)
    res["energy"] = {"E_J": E, "window_s": [0.0, 0.1], "method": "trapez na przebiegu odcinkowo liniowym, bez ekstrapolacji",
                     "n_samples": int(len(t))}

    # 6. Przypadek błędny: kopia power.csv z jednym zmienionym bajtem
    bad = out / "bledny" / Path(rel).name
    mut = mutate_one_byte(inputs / rel, bad, b"0,1000", b"0,1001")
    bad_checks = verify(inputs, used, overrides={rel: bad})
    orig_after = verify(inputs, used)
    tb, pb = load_power_csv(bad)
    res["bad_case"] = {"file": rel, "copy": str(bad.relative_to(out)), "mutation": mut,
                       "flagged": [c.file for c in bad_checks if not c.ok],
                       "copy_sha256": sha256_file(bad),
                       "original_still_ok": all(c.ok for c in orig_after),
                       "E_J_from_bad_copy": energy_J(tb, pb, 0.0, 0.1)}

    # 7. Obraz
    render_view(mesh, panel, res, out / "K00_widok.png", run_id)
    res["image"] = "K00_widok.png"
    res["image_sha256"] = sha256_file(out / "K00_widok.png")
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    res["wall_time_s"] = (dt.datetime.fromisoformat(res["finished"]) - t_start).total_seconds()

    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=list), encoding="utf-8")
    write_table(res, out / "odczyty.csv")
    return out


def write_table(res: dict, path: Path) -> None:
    ra, rb = res["readback_A_step"], res["readback_B_msh"]
    rows = [("wielkosc", "jednostka", "eksport_STEP_OCC", "eksport_MSH_parser", "karta_rachunek"),
            ("V_gaz", "m3", f"{ra['V_m3']:.12g}", f"{rb['V_m3']:.12g}", f"{np.prod(res['case']['dims_m']):.12g}"),
            ("A_panel_x_max", "m2", f"{ra['A_panel_m2']:.12g}", f"{rb['A_panel_m2']:.12g}",
             f"{res['case']['dims_m'][1] * res['case']['dims_m'][2]:.12g}"),
            ("n_panel", "-", "", " ".join(f"{v:+.12g}" for v in rb["n_panel"]),
             " ".join(f"{v:+g}" for v in res["case"]["panel_normal_card"])),
            ("E_0_0.1s", "J", "", "", f"{res['energy']['E_J']:.12g}")]
    path.write_text("\n".join(",".join(r) for r in rows) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", default=str(ROOT / "inputs" / "startowe"))
    ap.add_argument("--case", default="models/REF-BOX/case.json")
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    out = run(Path(a.inputs), a.case, Path(a.runs))
    print(out)


if __name__ == "__main__":
    main()
