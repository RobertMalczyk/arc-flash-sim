"""Przebieg K01 / przyrost 1: geometria LI-CYL.

manifest → karta + envelope.geo (spójność) → własny model OCC, nazwy, eksport STEP/MSH → niezależne odczyty
→ tabela pochodzenia wymiarów → ocena rozbieżności z V publikowaną → przypadki błędne → widok.

Uruchomienie:  python -X utf8 -m arcflash.k01 [--inputs inputs/startowe] [--runs runs]
Model czyta tylko models/LI-CYL/case.json i envelope.geo. Kryteria: raporty/K01_specyfikacja.md.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

from .case import CaseError
from .cylcase import check_consistency, load_cyl_case, parse_cyl_case, parse_envelope_geo
from .k00 import ROOT, code_hash, env_versions, mutate_one_byte
from .manifest import read_sums, sha256_file, verify
from .readback import group_metrics, parse_msh22
from .source import card_vs_source, load_excerpt, quantities

CASE_REL = "models/LI-CYL/case.json"
GEO_REL = "models/LI-CYL/envelope.geo"
GAS, LAT, END0, END1 = "gaz", "plaszcz", "dno_x_min", "dno_x_max"
MESH_H = (0.04, 0.02)
EXCERPT_REL = "zrodla/Li2017_wyciag.json"


def build_and_export(case, out_dir: Path, mesh_sizes=MESH_H) -> dict:
    """Walec o osi +x od (0,0,0): r = D/2, L. Grupy: gaz, plaszcz, dno_x_min, dno_x_max."""
    import gmsh

    out_dir.mkdir(parents=True, exist_ok=True)
    r, L = case.diameter_m / 2, case.length_m
    tol = 1e-6
    gmsh.initialize(["-noenv"])
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(case.case_id)
        vol = gmsh.model.occ.addCylinder(0, 0, 0, L, 0, 0, r)
        gmsh.model.occ.synchronize()
        names = {}
        for d, t in gmsh.model.getBoundary([(3, vol)], oriented=False):
            x0, _, _, x1, _, _ = gmsh.model.getBoundingBox(d, t)
            if abs(x1 - x0) < tol and abs(x0) < tol:
                n = END0
            elif abs(x1 - x0) < tol and abs(x0 - L) < tol:
                n = END1
            elif abs(x0) < tol and abs(x1 - L) < tol:
                n = LAT
            else:
                raise RuntimeError(f"nie rozpoznano powierzchni {t}: x∈[{x0}, {x1}]")
            if n in names:
                raise RuntimeError(f"powierzchnia {n} niejednoznaczna")
            names[n] = t
        if set(names) != {LAT, END0, END1}:
            raise RuntimeError(f"oczekiwano 3 powierzchni, jest {sorted(names)}")
        gmsh.model.addPhysicalGroup(3, [vol], name=GAS)
        for n, t in sorted(names.items()):
            gmsh.model.addPhysicalGroup(2, [t], name=n)
        step = out_dir / f"{case.case_id}.step"
        geo = out_dir / f"{case.case_id}.geo_unrolled"
        gmsh.write(str(step))
        gmsh.write(str(geo))
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.SaveAll", 0)
        msh = {}
        for h in mesh_sizes:
            gmsh.model.mesh.clear()
            gmsh.option.setNumber("Mesh.MeshSizeMax", h)
            gmsh.option.setNumber("Mesh.MeshSizeMin", 0)
            gmsh.model.mesh.generate(2)
            p = out_dir / f"{case.case_id}_surf_h{h:g}.msh"
            gmsh.write(str(p))
            msh[h] = p
    finally:
        gmsh.finalize()
    return {"step": step, "geo_unrolled": geo, "msh": msh, "face_tags": names}


def occ_volume_and_areas(path: Path, L: float, open_geo: bool = False) -> dict:
    """Odczyt w nowej sesji Gmsh/OCC: import STEP (lub otwarcie .geo) → V i pola powierzchni wg położenia x."""
    import gmsh

    gmsh.initialize(["-noenv"])
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        if open_geo:
            gmsh.open(str(path))
        else:
            gmsh.model.add("readback")
            gmsh.model.occ.importShapes(str(path))
        gmsh.model.occ.synchronize()
        vols = gmsh.model.getEntities(3)
        V = sum(gmsh.model.occ.getMass(3, t) for _, t in vols)
        areas = {}
        tol = 1e-6
        for _, t in gmsh.model.getEntities(2):
            x0, _, _, x1, _, _ = gmsh.model.getBoundingBox(2, t)
            n = END0 if abs(x1 - x0) < tol and abs(x0) < tol else END1 if abs(x1 - x0) < tol and abs(x0 - L) < tol \
                else LAT if abs(x0) < tol and abs(x1 - L) < tol else f"inna_{t}"
            areas[n] = areas.get(n, 0.0) + gmsh.model.occ.getMass(2, t)
        return {"V_m3": V, "areas_m2": areas, "n_volumes": len(vols), "n_surfaces": len(gmsh.model.getEntities(2))}
    finally:
        gmsh.finalize()


def provenance(case, geo: dict, V: float, ex: dict, q: dict) -> list[dict]:
    """C8/S3: dla każdego wymiaru: wartość ze źródła (cytat ze stroną lub „niepodane”), wybór, wpływ na V."""
    D, L = case.diameter_m, case.length_m
    Vp = q["V_about_m3"]
    D_eq = 2 * math.sqrt(Vp / (math.pi * L))
    L_eq = Vp / (math.pi * (D / 2) ** 2)
    c = ex["cytaty"]

    def cit(*keys):
        return "; ".join(f"Li 2017 s.{c[k]['strona']}: \"{c[k]['tekst']}\"" for k in keys)

    NP = "publikacja: niepodane"
    rod = math.pi * (q["electrode_d_m"] / 2) ** 2
    g = case.selected_gap_m
    t = 0.005
    V_outer5 = math.pi * (D / 2 - t) ** 2 * (L - 2 * t)
    cw, ch = q["cover_m"]
    h_cover = (Vp - V) / (cw * ch)
    return [
        {"wymiar": "D (średnica)", "status_publikacji": "podane",
         "zrodlo": f"{cit('D_L')} → {q['D_m']} m (zapis w pełnych cm: ±{q['D_res_halfwidth_m'] * 1e3:.0f} mm); karta diameter_m={D}; envelope.geo r={geo['radius_m']}",
         "wybor": f"D = {D} m; wewn./zewn. niepodane — przyjęto wewnętrzną",
         "wplyw_V": f"∂V/V = 2·∂D/D: 1 mm → {2e-3 / D * 100:.3f}%; {Vp} m³ wymagałoby D = {D_eq:.5f} m ({(D_eq - D) * 1e3:+.2f} mm, w granicy zapisu ±5 mm)"},
        {"wymiar": "L (długość)", "status_publikacji": "podane",
         "zrodlo": f"{cit('D_L')} → {q['L_m']} m (±{q['L_res_halfwidth_m'] * 1e3:.0f} mm); karta length_m={L}; envelope.geo |oś|={geo['length_m']}",
         "wybor": f"L = {L} m; przyjęto wewnętrzną",
         "wplyw_V": f"∂V/V = ∂L/L: 1 mm → {1e-3 / L * 100:.3f}%; {Vp} m³ wymagałoby L = {L_eq:.5f} m ({(L_eq - L) * 1e3:+.2f} mm, poza granicą zapisu ±5 mm)"},
        {"wymiar": "oś i początek układu", "status_publikacji": "podane (jakościowo)",
         "zrodlo": f"rys. 8 s.8: walec poziomy, elektrody A–B wzdłuż osi; {cit('elektrody_mocowanie')}; karta 'axis chosen x'",
         "wybor": "oś +x, x∈[0; L], A przy x=0, B przy x=L", "wplyw_V": "0 (sztywne położenie nie zmienia V)"},
        {"wymiar": "kształt den / dachu, pokrywa odciążająca", "status_publikacji": "podane częściowo",
         "zrodlo": f"{cit('pokrywa')}; wysokość i osadzenie pokrywy: {NP}",
         "wybor": "dna płaskie, pokrywa pominięta (brak wysokości; nie uzupełniono)",
         "wplyw_V": f"hipoteza H1: gdyby cała różnica {Vp - V:.5f} m³ była pod pokrywą {cw:.2f}×{ch:.2f} m, odpowiadałoby to wysokości {h_cover * 100:.1f} cm — nieweryfikowalne ze źródła"},
        {"wymiar": "ścianki: wymiar wewn./zewn., grubość", "status_publikacji": "niepodane",
         "zrodlo": f"{cit('D_L')} (materiał); grubość: {NP}; {cit('scianka_CFD')} (w CFD autorów)",
         "wybor": "wymiary wewnętrzne, ścianka pominięta jak w CFD autorów",
         "wplyw_V": f"gdyby zewnętrzne przy ściance 5 mm: V = {V_outer5:.5f} m³ ({(V_outer5 / V - 1) * 100:+.2f}%) — oddala od {Vp}"},
        {"wymiar": "elektrody (Ø, układ)", "status_publikacji": "podane",
         "zrodlo": f"{cit('elektrody', 'elektrody_mocowanie')} → Ø {q['electrode_d_m']} m, osiowe; karta electrode_diameter_m={case.electrode_diameter_m}",
         "wybor": f"obwiednia bez elektrod (C1); wariant S5: gaz = obwiednia − 2 pręty o łącznej długości L − g",
         "wplyw_V": f"−{rod * (L - g) / V * 100:.4f}% przy g = {g} m ({rod * (L - g):.3e} m³); tulejki epoksydowe: {NP}"},
        {"wymiar": "szczelina łuku", "status_publikacji": "podane",
         "zrodlo": f"{cit('szczelina', 'szczeliny_badane')} → {q['gaps_m']} m; karta selected_gap_m={g}",
         "wybor": f"g = {g} m (karta), łuk w środku", "wplyw_V": "0 dla obwiedni; w wariancie S5 przez długość prętów"},
        {"wymiar": "położenie czujnika ciśnienia", "status_publikacji": "podane jakościowo",
         "zrodlo": f"{cit('czujnik', 'czujnik_typ', 'probkowanie')}; współrzędne: {NP}",
         "wybor": "poza przyrostem; bez wartości syntetycznej (wymaga kwalifikacji)", "wplyw_V": "0"},
        {"wymiar": "V publikowana", "status_publikacji": "podane",
         "zrodlo": f"{cit('V')}; czy zmierzona czy policzona: {NP}; karta published_approx_volume_m3={case.published_approx_volume_m3}",
         "wybor": "wielkość porównawcza, nie wejście modelu", "wplyw_V": "—"},
        {"wymiar": "gaz wypełniający", "status_publikacji": "podane",
         "zrodlo": cit("gaz"), "wybor": "powietrze, ciśnienie otoczenia (dla kolejnych etapów)", "wplyw_V": "0"},
    ]


def discrepancy(V: float, D: float, L: float, V_pub: float, rD: float, rL: float, rV: float) -> dict:
    """Reguła zamrożona w K01_specyfikacja.md: |δ| ≤ U95 wymiarów (k=2, rozkład jednostajny ±r)."""
    delta = V_pub / V - 1
    lo, hi = (V_pub - rV) / V - 1, (V_pub + rV) / V - 1
    uD, uL = rD / math.sqrt(3), rL / math.sqrt(3)
    u_rel = math.sqrt((2 * uD / D) ** 2 + (uL / L) ** 2)
    U95 = 2 * u_rel
    verdict = ("mieści się w niepewności wymiarów (|δ| ≤ U95)" if abs(delta) <= U95
               else "przekracza niepewność wymiarów — wymaga wyjaśnienia ze źródła")
    return {"V_cyl_m3": V, "V_pub_m3": V_pub, "delta_rel": delta, "delta_rel_range_rounding_V": [lo, hi],
            "rounding_explains": lo <= 0 <= hi, "dim_resolution_halfwidth_m": {"D": rD, "L": rL},
            "u_rel_V_dims": u_rel, "U95_rel_V_dims": U95, "k": 2, "ocena": verdict,
            "zalozenie": "rozdzielczość = pół jednostki ostatniej cyfry zapisu w źródle (70 cm, 80 cm → ±5 mm), rozkład jednostajny",
            "propozycja_V_model_m3": V, "wariant_V_m3": V_pub,
            "wplyw_na_dp_izochoryczne_rel": V / V_pub - 1}


def electrode_variant(case, gaps, de: float) -> list[dict]:
    """S5: obwiednia minus dwa osiowe pręty (A od x=0, B od x=L) z przerwą g w środku; V z OCC (cut) i analitycznie."""
    import gmsh

    r, L, re_ = case.diameter_m / 2, case.length_m, de / 2
    out = []
    for g in gaps:
        lr = (L - g) / 2
        gmsh.initialize(["-noenv"])
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add(f"elek_g{g:g}")
            cyl = gmsh.model.occ.addCylinder(0, 0, 0, L, 0, 0, r)
            a = gmsh.model.occ.addCylinder(0, 0, 0, lr, 0, 0, re_)
            b = gmsh.model.occ.addCylinder(L - lr, 0, 0, lr, 0, 0, re_)
            res, _ = gmsh.model.occ.cut([(3, cyl)], [(3, a), (3, b)])
            gmsh.model.occ.synchronize()
            V_occ = sum(gmsh.model.occ.getMass(3, t) for d, t in res if d == 3)
        finally:
            gmsh.finalize()
        V_an = math.pi * r * r * L - math.pi * re_ * re_ * (L - g)
        out.append({"g_m": g, "rod_len_each_m": lr, "V_gas_occ_m3": V_occ, "V_gas_analytic_m3": V_an,
                    "rel_err": abs(V_occ / V_an - 1), "dV_rel_vs_envelope": V_an / (math.pi * r * r * L) - 1})
    return out


def bad_cases(inputs: Path, out: Path, used: dict) -> dict:
    res = {}
    bad = out / "bledne"
    bad.mkdir(parents=True, exist_ok=True)
    orig = json.loads((inputs / CASE_REL).read_text(encoding="utf-8"))
    # B1: brak jednostki
    d = dict(orig); d["diameter"] = d.pop("diameter_m")
    (bad / "B1_case_bez_jednostki.json").write_text(json.dumps(d, indent=2), encoding="utf-8")
    try:
        parse_cyl_case(d); res["B1"] = {"blocked": False}
    except CaseError as e:
        res["B1"] = {"blocked": True, "error": str(e)}
    # B2: jeden bajt w kopii case.json
    p2 = bad / "B2_case.json"
    mut = mutate_one_byte(inputs / CASE_REL, p2, b'"diameter_m": 0.7', b'"diameter_m": 0.8')
    flagged = [c.file for c in verify(inputs, used, overrides={CASE_REL: p2}) if not c.ok]
    c2 = load_cyl_case(p2)
    res["B2"] = {"mutation": mut, "flagged": flagged, "original_still_ok": all(c.ok for c in verify(inputs, used)),
                 "copy_sha256": sha256_file(p2),
                 "V_if_used_m3": math.pi * (c2.diameter_m / 2) ** 2 * c2.length_m}
    # B3: envelope.geo z innym promieniem
    p3 = bad / "B3_envelope_r036.geo"
    txt = (inputs / GEO_REL).read_text(encoding="utf-8")
    assert txt.count("0.35}") == 1
    p3.write_text(txt.replace("0.35}", "0.36}"), encoding="utf-8")
    try:
        check_consistency(load_cyl_case(inputs / CASE_REL), parse_envelope_geo(p3)); res["B3"] = {"blocked": False}
    except CaseError as e:
        res["B3"] = {"blocked": True, "error": str(e)}
    # B4: D <= 0
    d = dict(orig); d["diameter_m"] = 0
    try:
        parse_cyl_case(d); res["B4"] = {"blocked": False}
    except CaseError as e:
        res["B4"] = {"blocked": True, "error": str(e)}
    return res


def render_view(mesh: dict, res: dict, out_png: Path, run_id: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    X, tri, phys = mesh["X"], mesh["tri"], mesh["phys"]
    tags = {n: t for (d, t), n in mesh["names"].items() if d == 2}
    style = {LAT: ("#adb5bd", 0.13), END0: ("#1c7ed6", 0.55), END1: ("#d9480f", 0.55)}
    fig = plt.figure(figsize=(10, 7.5), dpi=130)
    ax = fig.add_subplot(111, projection="3d")
    for n, t in tags.items():
        col, a = style[n]
        ax.add_collection3d(Poly3DCollection(X[tri[phys == t]], facecolor=col, alpha=a, edgecolor="#777", linewidth=0.15))
    D, L = res["case"]["diameter_m"], res["case"]["length_m"]
    r = D / 2
    g = res["readback_B_msh"][str(MESH_H[-1])]["groups"]
    for n, x in ((END0, 0.0), (END1, L)):
        nv = np.array(g[n]["n_mean"])
        ax.quiver(x, 0, 0, *(nv * 0.3), color=style[n][0], linewidth=2.5, arrow_length_ratio=0.25)
        ax.text(x + nv[0] * 0.36, 0, 0.04, f"{n}\nn=({nv[0]:+.0f},{nv[1]:+.0f},{nv[2]:+.0f})", color=style[n][0],
                fontsize=9, ha="center")
    ax.plot([0, L], [0, 0], [-r - 0.06] * 2, color="k", lw=1)
    ax.text(L / 2, 0, -r - 0.13, f"L = {L:.3f} m (oś +x)", ha="center", fontsize=9)
    ax.plot([L] * 2, [-r, r], [-r - 0.06] * 2, color="k", lw=1)
    ax.text(L + 0.06, r * 0.5, -r - 0.14, f"D = {D:.3f} m", fontsize=9)
    ax.text(L / 2, -r * 0.3, r + 0.08, f"{LAT}  (A = {g[LAT]['A_m2']:.4f} m²)", color="#495057", fontsize=9, ha="center")
    ax.text(L / 2, 0, 0, GAS, color="#495057", fontsize=10, style="italic")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    pad = 0.15
    ax.set_xlim(-0.4, L + 0.4); ax.set_ylim(-r - pad, r + pad); ax.set_zlim(-r - pad, r + pad)
    ax.set_box_aspect((L + 0.8, D + 2 * pad, D + 2 * pad))
    ax.view_init(elev=20, azim=-60)
    ra, rg, dc = res["readback_A_step"], res["readback_C_envelope_geo"], res["discrepancy"]
    rb = res["readback_B_msh"][str(MESH_H[-1])]
    txt = (f"V = πr²L (rachunek)                = {res['reference']['V_m3']:.9f} m³\n"
           f"V z eksportu STEP → OCC           = {ra['V_m3']:.9f} m³\n"
           f"V z dostarczonego envelope.geo    = {rg['V_m3']:.9f} m³\n"
           f"V z siatki MSH h={MESH_H[-1]:g} m (parser) = {rb['V_m3']:.9f} m³  (błąd dyskretyzacji {rb['V_m3'] / res['reference']['V_m3'] - 1:+.2e})\n"
           f"V publikowana (karta, 'około')    = {dc['V_pub_m3']:.3f} m³  →  δ = {dc['delta_rel'] * 100:+.3f}%   U95 wymiarów = {dc['U95_rel_V_dims'] * 100:.2f}% (źródło: pełne cm)\n"
           f"run_id: {run_id}")
    fig.text(0.02, 0.01, txt, family="monospace", fontsize=7.5)
    fig.suptitle(f"K01 / {res['case_id']} — obwiednia walca Li 2017, nazwane powierzchnie i normalne den", fontsize=11)
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


def run(inputs: Path, runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    sums_file = inputs / "SHA256SUMS"
    sums = read_sums(sums_file)
    run_id = run_id or f"K01-{t0:%Y%m%dT%H%M%S}-{sha256_file(sums_file)[:8]}"
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=False)
    res: dict = {"run_id": run_id, "stage": "K01", "increment": "K01.1 geometria LI-CYL + K01.2 pochodzenie z publikacji", "started": t0.isoformat(),
                 "code_sha256": code_hash(), "env": env_versions(),
                 "spec": {"file": "raporty/K01_specyfikacja.md", "sha256": sha256_file(ROOT / "raporty" / "K01_specyfikacja.md")},
                 "SHA256SUMS_sha256": sha256_file(sums_file),
                 "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k01"] + sys.argv[1:])}
    # 1. Manifest plików zużywanych przez model
    used = {k: sums[k] for k in (CASE_REL, GEO_REL)}
    checks = verify(inputs, used)
    res["manifest"] = {"scope": "pliki wejściowe modelu", "files": [c.as_dict() for c in checks],
                       "n_ok": sum(c.ok for c in checks), "n": len(checks)}
    if not all(c.ok for c in checks):
        raise SystemExit(f"Manifest niezgodny: {[c.file for c in checks if not c.ok]}")
    # 2. Karta, obwiednia, spójność (C7)
    case = load_cyl_case(inputs / CASE_REL)
    geo = parse_envelope_geo(inputs / GEO_REL)
    res["case_id"] = case.case_id
    res["case"] = {"family_id": case.family_id, "role": case.role, "diameter_m": case.diameter_m,
                   "length_m": case.length_m, "electrode_diameter_m": case.electrode_diameter_m,
                   "selected_gap_m": case.selected_gap_m, "published_approx_volume_m3": case.published_approx_volume_m3,
                   "source": case.source, "section": case.section, "scope": case.scope, "files_read": [CASE_REL, GEO_REL]}
    res["envelope_geo"] = geo
    res["consistency_C7"] = check_consistency(case, geo)
    r, L = case.diameter_m / 2, case.length_m
    res["reference"] = {"V_m3": math.pi * r * r * L, "A_lateral_m2": 2 * math.pi * r * L, "A_end_m2": math.pi * r * r,
                        "formula": "V = π r² L; A_pł = 2π r L; A_dna = π r²"}
    # 3. Własny model i eksport
    exp = build_and_export(case, out / "model")
    res["export"] = {"step": str(exp["step"].relative_to(out)), "geo_unrolled": str(exp["geo_unrolled"].relative_to(out)),
                     "msh": {str(h): str(p.relative_to(out)) for h, p in exp["msh"].items()}, "face_tags": exp["face_tags"]}
    res["export"]["sha256"] = {"step": sha256_file(exp["step"]), "geo_unrolled": sha256_file(exp["geo_unrolled"]),
                               **{f"msh_h{h:g}": sha256_file(p) for h, p in exp["msh"].items()}}
    # 4. Odczyty niezależne
    res["readback_A_step"] = occ_volume_and_areas(exp["step"], L)
    res["readback_C_envelope_geo"] = occ_volume_and_areas(inputs / GEO_REL, L, open_geo=True)
    meshes = {h: parse_msh22(p) for h, p in exp["msh"].items()}
    res["readback_B_msh"] = {str(h): group_metrics(m) for h, m in meshes.items()}
    Vref = res["reference"]["V_m3"]
    e = {h: abs(res["readback_B_msh"][str(h)]["V_m3"] / Vref - 1) for h in MESH_H}
    res["mesh_convergence"] = {"err_rel": {str(h): e[h] for h in MESH_H},
                               "order_p": math.log(e[MESH_H[0]] / e[MESH_H[1]]) / math.log(MESH_H[0] / MESH_H[1])}
    # 5. Pochodzenie i rozbieżność
    ex = load_excerpt(ROOT / EXCERPT_REL, ROOT)
    q = quantities(ex)
    res["source"] = {"excerpt": EXCERPT_REL, "excerpt_sha256": sha256_file(ROOT / EXCERPT_REL), "pdf": ex["plik"],
                     "pdf_sha256": ex["sha256"], "pdf_sha256_ok": ex["_pdf_sha256_ok"], "quantities": q,
                     "niepodane": ex["niepodane"]}
    res["card_vs_source_S2"] = card_vs_source(case, q)
    res["electrode_variant_S5"] = electrode_variant(case, q["gaps_m"], q["electrode_d_m"])
    prov = provenance(case, geo, Vref, ex, q)
    res["provenance"] = prov
    with open(out / "pochodzenie_wymiarow.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(prov[0]))
        w.writeheader(); w.writerows(prov)
    res["discrepancy"] = discrepancy(Vref, case.diameter_m, L, case.published_approx_volume_m3,
                                     q["D_res_halfwidth_m"], q["L_res_halfwidth_m"], q["V_res_halfwidth_m3"])
    # 6. Przypadki błędne
    res["bad_cases"] = bad_cases(inputs, out, used)
    # 7. Widok
    render_view(meshes[MESH_H[-1]], res, out / "K01_widok.png", run_id)
    res["image"] = "K01_widok.png"
    res["image_sha256"] = sha256_file(out / "K01_widok.png")
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    res["wall_time_s"] = (dt.datetime.fromisoformat(res["finished"]) - t0).total_seconds()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    write_table(res, out / "odczyty.csv")
    return out


def write_table(res: dict, path: Path) -> None:
    ref, ra, rc = res["reference"], res["readback_A_step"], res["readback_C_envelope_geo"]
    rb = res["readback_B_msh"][str(MESH_H[-1])]
    rows = [("wielkosc", "jednostka", "rachunek", "STEP_OCC", "envelope_geo_OCC", f"MSH_h{MESH_H[-1]:g}_parser"),
            ("V_gaz", "m3", ref["V_m3"], ra["V_m3"], rc["V_m3"], rb["V_m3"]),
            ("A_plaszcz", "m2", ref["A_lateral_m2"], ra["areas_m2"].get(LAT), rc["areas_m2"].get(LAT), rb["groups"][LAT]["A_m2"]),
            ("A_dno_x_min", "m2", ref["A_end_m2"], ra["areas_m2"].get(END0), rc["areas_m2"].get(END0), rb["groups"][END0]["A_m2"]),
            ("A_dno_x_max", "m2", ref["A_end_m2"], ra["areas_m2"].get(END1), rc["areas_m2"].get(END1), rb["groups"][END1]["A_m2"]),
            ("V_publikowana", "m3", res["discrepancy"]["V_pub_m3"], "", "", "")]
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([[f"{v:.12g}" if isinstance(v, float) else v for v in r] for r in rows])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", default=str(ROOT / "inputs" / "startowe"))
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.inputs), Path(a.runs)))


if __name__ == "__main__":
    main()
