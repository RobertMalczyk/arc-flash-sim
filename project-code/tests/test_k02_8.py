"""K02.8 (T29): Środowisko i importy OSS. Kryteria: raporty/K02_8_specyfikacja.md (P1–P3, R1–R2, C1–C2, V1–V4, S2).

Testy przeliczają wyniki z surowych wyjść solverów zapisanych w przebiegu (oss/) i porównują z results.json.
Stałe wzorców są tu wpisane ponownie z tutoriala/b31.inp, a nie importowane z arcflash.k02_8.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from arcflash import oss

ROOT = Path(__file__).resolve().parent.parent
K, H, NU, NUM, LAM = 5.0, 1.0, 0.1, 1.0, 5.0          # planarPoiseuille v2312: fvOptions, transportProperties, MaxwellCoeffs
P0, T0 = 101325.0, 300.0
L, E, B = 10.0, 1.0e7, 0.25                             # b31.inp


def _res(k028_run):
    return k028_run[1]["przypadki"]


# ------------------------------------------------------------------ wzorce analityczne (bez przebiegu)

def test_newton_series_initial_and_steady():
    eta = np.linspace(0, 1, 21)
    assert np.max(np.abs(oss.poiseuille_newton(eta, 0.0, K, H, NU))) < 1e-5 * K * H * H / (2 * NU)
    steady = K * H * H / (2 * NU) * (1 - eta ** 2)
    assert np.max(np.abs(oss.poiseuille_newton(eta, 1e3, K, H, NU) - steady)) < 1e-9


def test_waters_king_limits():
    eta = np.linspace(0, 1, 11)
    # λ → 0: płyn newtonowski o lepkości ν_s + ν_p
    assert oss.e_rel(oss.waters_king(eta, 0.7, K, H, NU, NUM, 1e-4), oss.poiseuille_newton(eta, 0.7, K, H, NU + NUM)) < 1e-3
    # t → ∞: profil ustalony 1,5·U_inf·(1 − η²), U_inf = K h²/(3 ν0)
    steady = 1.5 * K * H * H / (3 * (NU + NUM)) * (1 - eta ** 2)
    assert np.max(np.abs(oss.waters_king(eta, 500.0, K, H, NU, NUM, LAM) - steady)) < 1e-6
    assert np.max(np.abs(oss.waters_king(eta, 0.0, K, H, NU, NUM, LAM))) < 1e-4


def test_cantilever_formula():
    assert oss.cantilever_tip(1.0, L, E, B) == pytest.approx(1.0 * L ** 3 / (3 * E * B ** 4 / 12), rel=1e-12)
    assert oss.cantilever_tip(1.0, L, E, B) == pytest.approx(0.1024, rel=1e-12)


def test_comparator_detects_3_percent():
    ref = oss.waters_king(np.linspace(0, 1, 40), 2.0, K, H, NU, NUM, LAM)
    assert oss.ocena(oss.e_rel(ref * 1.03, ref), 0.02) == "FAIL"
    assert oss.ocena(oss.e_rel(ref * 1.01, ref), 0.02) == "PASS"
    assert oss.ocena(float("nan"), 0.02) == "FAIL"


# ------------------------------------------------------------------ środowisko

def test_environment_pinned(k028_run):
    out, r = k028_run
    w = r["wersje_oss"]
    assert w["openfoam_api"].startswith("v2312") and "2312" in w["openfoam_pakiet"]
    assert "Version 2.22" in w["ccx"] and len(w["ccx_sha256"]) == 64
    assert "ccx2paraview==3.2.0" in w["ccx2paraview"] and "vtk==" in w["ccx2paraview"]
    assert w["ccx_test_tar_sha256"] == "804c1ab099f5694b67955ddd72ad4708061019298c5d1d1788bf404d900b86fc"
    assert r["status_sekcji"] and all(v == 0 for v in r["status_sekcji"].values())
    assert (out / "oss/tutorial_sha256.txt").read_text(encoding="utf-8").count("\n") >= 10
    for rel, sha in r["wejscia"].items():
        assert len(sha) == 64, rel


# ------------------------------------------------------------------ P: Poiseuille

def test_P0_reference_implementation(k028_run):
    out, r = k028_run
    M = out / "oss/poiseuille/Maxwell"
    par = oss.read_watersking_log(M / "log.WatersKing")
    assert par["E"] == pytest.approx(LAM * (NU + NUM) / H ** 2, rel=1e-6) and par["K"] == K
    eta = (H - oss.read_foam_scalar_field(M / "Cy")[-1]) / H
    tw, uw = oss.read_watersking_dat(M / "WatersKing.dat")
    e = oss.e_rel(oss.waters_king(eta, tw, K, H, NU, NUM, LAM), uw)
    assert e <= 1e-3 and _res(k028_run)["P0"]["status"] == "PASS"


def test_P1_centreline_history(k028_run):
    out, r = k028_run
    M = out / "oss/poiseuille/Maxwell"
    t, u = oss.read_probe_vector(M / "probe_U")
    assert t.size == 400 and t[-1] == pytest.approx(2.0)
    eta = (H - oss.read_foam_scalar_field(M / "Cy")[-1]) / H
    e = oss.e_rel(u[:, 0], oss.waters_king(eta, t, K, H, NU, NUM, LAM))
    c = _res(k028_run)["P1"]
    assert c["e"] == pytest.approx(e, rel=1e-9) and e <= 0.02 and c["status"] == "PASS"


@pytest.mark.parametrize("case,key", [("Maxwell", "P2"), ("Stokes", "P3")])
def test_P2_P3_profiles(k028_run, case, key):
    out, r = k028_run
    D = out / "oss/poiseuille" / case
    ref = (lambda eta, t: oss.waters_king(eta, t, K, H, NU, NUM, LAM)) if case == "Maxwell" else (lambda eta, t: oss.poiseuille_newton(eta, t, K, H, NU))
    num, wz, per_t = [], [], {}
    for tt in (1, 2):
        a = oss.read_xy(D / f"line_U_t{tt}.xy")
        assert a.shape == (40, 4)
        n_, w_ = a[:, 1], ref((H - a[:, 0]) / H, float(tt))
        num.append(n_), wz.append(w_)
        per_t[tt] = oss.e_rel(n_, w_)
    e = oss.e_rel(np.concatenate(num), np.concatenate(wz))
    c = _res(k028_run)[key]
    assert c["e"] == pytest.approx(e, rel=1e-9) and c["e_t1"] == pytest.approx(per_t[1], rel=1e-9)
    assert max(per_t.values()) <= 0.02 and c["status"] == "PASS"   # także osobno dla każdej chwili


# ------------------------------------------------------------------ R: stan jednorodny

def _drift_fields(case: Path):
    dirs = [d for d in case.iterdir() if d.is_dir()]
    dp = max(np.max(np.abs(oss.read_foam_scalar_field(d / "p") - P0)) for d in dirs) / P0
    dT = max(np.max(np.abs(oss.read_foam_scalar_field(d / "T") - T0)) for d in dirs) / T0
    return float(dp), float(dT), len(dirs)


def test_R1_uniform_state(k028_run):
    out, r = k028_run
    dp, dT, n = _drift_fields(out / "oss/rho_jednorodny")
    mm = oss.read_field_minmax(out / "oss/rho_jednorodny/fieldMinMax.dat")
    assert n == 4 and mm["Time"].size == 100 and mm["Time"][-1] == pytest.approx(0.01)
    dpm = max(np.max(np.abs(mm["min(p)"] - P0)), np.max(np.abs(mm["max(p)"] - P0))) / P0
    dTm = max(np.max(np.abs(mm["min(T)"] - T0)), np.max(np.abs(mm["max(T)"] - T0))) / T0
    c = _res(k028_run)["R1"]
    assert max(dp, dpm) <= 1e-4 and max(dT, dTm) <= 1e-4
    assert c["dryf_p"] == pytest.approx(max(dp, dpm), abs=1e-15) and c["dryf_T"] == pytest.approx(max(dT, dTm), abs=1e-15)
    assert c["status"] == "PASS"
    log = (out / "oss/rho_jednorodny/log.rhoPimpleFoam").read_text(encoding="utf-8")
    assert log.rstrip().endswith("End")


def test_R2_heating_detected_and_consistent(k028_run):
    out, r = k028_run
    dp, dT, _ = _drift_fields(out / "oss/rho_grzanie")
    c = _res(k028_run)["R2"]
    assert dp > 1e-4 and dT > 1e-4 and c["wykryto_dryf"] and c["status"] == "PASS"
    # spójność fizyczna (informacyjnie w raporcie): ΔT = Q/(m c_v), Δp = p0 ΔT/T0 w stałej objętości
    R = 8314.462618 / 28.96
    m = P0 * 0.1 / (R * T0)
    dT_a = 1e4 * 0.01 / (m * (1005 - R))
    T = oss.read_foam_scalar_field(out / "oss/rho_grzanie/0.01/T")
    assert np.mean(T) - T0 == pytest.approx(dT_a, rel=0.01)


# ------------------------------------------------------------------ C: CalculiX

def test_C1_b31_against_package_reference(k028_run):
    out, r = k028_run
    C = out / "oss/ccx"
    d, dr = oss.read_dat_stresses(C / "b31.dat"), oss.read_dat_stresses(C / "b31.dat.ref")
    assert len(d) == len(dr) == 1 and d[0][1].shape == dr[0][1].shape == (80, 8)
    e_dat = oss.e_rel(d[0][1][:, 2:], dr[0][1][:, 2:])
    f, fr = oss.read_frd(C / "b31.frd"), oss.read_frd(C / "b31.frd.ref")
    e_u = oss.e_rel([f["klatki"][0]["pola"]["DISP"][k] for k in sorted(fr["klatki"][0]["pola"]["DISP"])],
                    [fr["klatki"][0]["pola"]["DISP"][k] for k in sorted(fr["klatki"][0]["pola"]["DISP"])])
    c = _res(k028_run)["C1"]
    assert max(e_dat, e_u) <= 0.02 and c["e"] >= max(e_dat, e_u) - 1e-15 and c["status"] == "PASS"
    sums = (out / "oss/ccx_test_sha256.txt").read_text(encoding="utf-8")
    from arcflash.manifest import sha256_file
    assert sha256_file(C / "b31.dat.ref") in sums and sha256_file(C / "b31.frd.ref") in sums


def test_C2_b31_frames_vs_euler_bernoulli(k028_run):
    out, r = k028_run
    f = oss.read_frd(out / "oss/ccx/b31_kroki.frd")
    tip = [n for n, xyz in f["wezly"].items() if abs(xyz[2] - L) < 1e-6]
    assert len(tip) == 4 and [k["czas"] for k in f["klatki"]] == [1.0, 2.0, 3.0, 4.0]
    e = 0.0
    for k, Fk in zip(f["klatki"], (0.25, 0.5, 0.75, 1.0)):
        d = np.mean([k["pola"]["DISP"][n][0] for n in tip])
        e = max(e, abs(d - Fk * L ** 3 / (3 * E * B ** 4 / 12)) / (Fk * L ** 3 / (3 * E * B ** 4 / 12)))
    c = _res(k028_run)["C2"]
    assert e <= 0.02 and c["e"] == pytest.approx(e, rel=1e-9) and c["status"] == "PASS"


# ------------------------------------------------------------------ V: FRD → VTU

def test_V1_time_axis(k028_run):
    out, r = k028_run
    d = out / "oss/ccx/vtu_b31_kroki"
    pv = oss.read_pvd(d / "b31_kroki.pvd")
    assert [t for _, t in pv] == [1.0, 2.0, 3.0, 4.0] and all((d / fn).exists() for fn, _ in pv)
    assert len(list(d.glob("*.vtu"))) == 4 and len(list((out / "oss/ccx/vtu_b31").glob("*.vtu"))) == 1
    assert _res(k028_run)["V1"]["status"] == "PASS"


def test_V2_V3_no_empty_fields_and_values(k028_run):
    out, r = k028_run
    C = out / "oss/ccx"
    n_empty, e = 0, 0.0
    for frd, files in (("b31.frd", [C / "vtu_b31/b31.vtu"]), ("b31_kroki.frd", [C / f"vtu_b31_kroki/b31_kroki.{i}.vtu" for i in range(1, 5)])):
        f = oss.read_frd(C / frd)
        for p, k in zip(files, f["klatki"]):
            v = oss.read_vtu(p)
            n_empty += len(v["puste"]) + sum(n not in v["PointData"] for n in ("U", "S"))
            assert v["n_punktow"] == len(f["wezly"]) == 44 and v["n_komorek"] == 10
            disp = k["pola"]["DISP"]
            ids = sorted(disp)
            xyz = np.array([f["wezly"][i] for i in ids])
            umax = max(abs(x) for i in ids for x in disp[i][:3])
            for p_xyz, u in zip(v["punkty"], v["PointData"]["U"]):
                j = int(np.argmin(np.sum((xyz - p_xyz) ** 2, axis=1)))
                assert np.linalg.norm(xyz[j] - p_xyz) < 1e-5
                e = max(e, float(np.max(np.abs(u - np.array(disp[ids[j]][:3])))) / umax)
    assert n_empty == 0 and _res(k028_run)["V2"]["puste_pola"] == 0 and _res(k028_run)["V2"]["status"] == "PASS"
    assert e <= 1e-6 and _res(k028_run)["V3"]["status"] == "PASS"


def test_V4_empty_field_detected(k028_run, tmp_path):
    out, r = k028_run
    v = oss.read_vtu(out / "oss/ccx/V4_kopia_pusta_U.vtu")
    assert [x["pole"] for x in v["puste"]] == ["U"] and _res(k028_run)["V4"]["status"] == "PASS"
    # dodatkowo: NaN i zła liczba krotek też są puste
    s = (out / "oss/ccx/vtu_b31/b31.vtu").read_text(encoding="utf-8")
    i0 = s.index('Name="S_Mises"')
    a0, a1 = s.rindex("<DataArray", 0, i0), s.index(">", i0) + 1
    e_end = s.index("</DataArray>", a1)
    for txt, why in ((" ".join(["nan"] * 44), "NaN"), (" ".join(["1.0"] * 43), "krotek")):
        p = tmp_path / f"{why}.vtu"
        p.write_text(s[:a0] + s[a0:a1].replace('format="binary"', 'format="ascii"') + txt + s[e_end:], encoding="utf-8")
        assert [x["pole"] for x in oss.read_vtu(p)["puste"]] == ["S_Mises"], why


# ------------------------------------------------------------------ podsumowanie i S2

def test_summary_pass(k028_run):
    s = k028_run[1]["podsumowanie"]
    assert s["ocena_przypadkow"] == "PASS" and s["pass"] == s["z"] == 11 and s["blokady"] == {}
    assert (k028_run[0] / "T29_wykresy.png").stat().st_size > 10_000


def test_summarize_priority():
    from arcflash.k02_8 import KRYTERIA, summarize
    ok = {k: {"status": "PASS"} for k in KRYTERIA}
    assert summarize(ok)["ocena_przypadkow"] == "PASS"
    assert summarize({**ok, "R1": {"status": "BLOCKED", "przyczyna": "x", "warunek_odblokowania": "y"}})["ocena_przypadkow"] == "BLOCKED"
    assert summarize({**ok, "R1": {"status": "BLOCKED", "przyczyna": "x", "warunek_odblokowania": "y"}, "C2": {"status": "FAIL"}})["ocena_przypadkow"] == "FAIL"
    assert summarize({k: v for k, v in ok.items() if k != "V3"})["ocena_przypadkow"] == "BLOCKED"


def test_section_failure_blocks_only_its_cases(k028_run):
    from arcflash.k02_8 import eval_ccx
    out, r = k028_run
    rc = {**r["status_sekcji"], "C_b31": 1}
    c = eval_ccx(out / "oss", rc)
    assert c["C1"]["status"] == "BLOCKED" and "warunek_odblokowania" in c["C1"] and "e" not in c["C1"]
    assert c["C2"]["status"] == "PASS"


def test_S2_missing_environment_blocks(tmp_path):
    from arcflash.k02_8 import KRYTERIA, main
    code = main(["--runs", str(tmp_path), "--wsl-distro", "Brak-Dystrybucji-T29"])
    out = next(tmp_path.iterdir())
    r = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert code == 2 and r["podsumowanie"]["ocena_przypadkow"] == "BLOCKED"
    for k in KRYTERIA:
        c = r["przypadki"][k]
        assert c["status"] == "BLOCKED" and c["warunek_odblokowania"] and not ({"e", "dryf_p", "klatki"} & set(c))
