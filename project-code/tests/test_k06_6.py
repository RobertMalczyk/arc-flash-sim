"""K06.6 — porządki po K06.5 (TECH, V1): spójna stała gazowa solvera i verify.energia_pol poza oknem karty.
Kryteria: raporty/K06_6_specyfikacja.md. Wzorzec czytany wyłącznie tutaj: tests/fixtures/K06_6_wzorzec.json.
Testy mają własne parsery (.dat, pola jednorodne, molWeight, stałe z plików instalacji, karta mocy) i przeliczają wszystko
z plików przebiegu; results.json jest tylko porównywany z przeliczeniem. Kod projektu (cfd.stala_solvera, cfd.zapisz_gaz,
material.eksport_openfoam, verify.calka_karty, verify.energia_pol) jest wywoływany ponownie — mutacje kodu wykrywa się na
zapisanym przebiegu."""
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from arcflash import cfd, material, verify

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K06_6_wzorzec.json").read_text(encoding="utf-8"))
RR = 1e3 * float(WZ["NA_tekst"]) * float(WZ["k_tekst"])          # J/(kmol K) wg OpenFOAM v2312
RU_SI = 1e3 * WZ["NA_SI_2019"] * WZ["k_SI_2019"]
PRZEW = RR / RU_SI - 1.0
OWNER = json.loads((ROOT / "inputs/startowe/models/REF-BOX/case.json").read_text(encoding="utf-8"))


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def src_run(out: Path, nazwa: str) -> Path:
    for d in (Path(out).parent / nazwa, ROOT / "runs" / nazwa):
        if d.is_dir():
            return d
    pytest.fail(f"brak przebiegu źródłowego {nazwa} (obok przebiegu ani w runs/) — test nie może się pominąć")


# ---------------- niezależne parsery ----------------
def dat(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    t, v, V = [], [], None
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if ln.startswith("#"):
            m = re.match(r"#\s*Volume\s*:\s*(\S+)", ln)
            V = float(m.group(1)) if m else V
            continue
        if ln.strip():
            k = ln.split()
            t.append(float(k[0]))
            v.append(float(k[1]))
    return np.array(t), np.array(v), V


def jednorodne(path: Path) -> float:
    m = re.search(r"internalField\s+uniform\s+(\S+?);", Path(path).read_text(encoding="utf-8"))
    return float(m.group(1))


def mw(path: Path) -> float:
    return float(re.search(r"molWeight\s+(\S+?);", Path(path).read_text(encoding="utf-8")).group(1))


def R_przypadku(case: Path) -> tuple[np.ndarray, np.ndarray, Path]:
    """R = p₀ΣV/(T₀m) w każdym kroku serii masy solvera."""
    t, m, V = dat(case / "postProcessing/masa/0/volFieldValue.dat")
    p0, T0 = jednorodne(case / "0/p"), jednorodne(case / "0/T")
    return t, p0 * V / (T0 * m), case


def karta_mocy() -> tuple[np.ndarray, np.ndarray]:
    t, P = [], []
    for ln in (ROOT / "inputs/startowe/models/REF-BOX/power.csv").read_text(encoding="utf-8").splitlines():
        k = ln.replace(";", ",").split(",")
        try:
            t.append(float(k[0]))
            P.append(float(k[1]))
        except (ValueError, IndexError):
            continue
    return np.array(t), np.array(P)


def calka_test(tp, P, t, kp) -> float:
    """kₚ∫₀ᵗP dt, P liniowe między węzłami karty, 0 poza kartą — gęsta siatka na odcinkach + trapezy (dokładne dla liniowego P)."""
    tp, P = np.asarray(tp, float), np.asarray(P, float)
    if t <= tp[0]:
        return 0.0
    te = min(t, tp[-1])
    g = np.concatenate([tp[tp < te], [te]])
    Pg = np.interp(g, tp, P)
    return kp * float(sum(0.5 * (Pg[i] + Pg[i + 1]) * (g[i + 1] - g[i]) for i in range(len(g) - 1)))


# ---------------- S0: stała z instalacji ----------------
def test_S0_stala_z_instalacji(k066_run):
    out, res = k066_run
    d = out / "instalacja"
    etc, fc = (d / "etc_controlDict").read_text(encoding="utf-8"), (d / "fundamentalConstants.C").read_text(encoding="utf-8")
    assert "v2312" in (d / "wersja_openfoam.txt").read_text(encoding="utf-8")
    si = etc[etc.index("SICoeffs"):etc.index("USCSCoeffs")]
    assert re.search(r"\bk\s+k\s+\[1 2 -2 -1 0 0 0\]\s+" + re.escape(WZ["k_tekst"]) + ";", si)
    assert not re.search(r"\bNA\s+NA\s+\[", si)
    assert re.search(r'"NA",\s*\n\s*dimensionSet\(0, 0, 0, 0, -1\),[^\n]*\n\s*' + re.escape(WZ["NA_tekst"]), fc)
    assert cfd.RU_SOLVERA == RR and cfd.RU_SI == RU_SI
    assert abs(material.R_U_SOLVERA * 1e3 / RR - 1.0) <= 1e-15
    r = cfd.stala_solvera(etc, fc, (out / "S2/spojna/case/system/controlDict").read_text(encoding="utf-8"))
    assert r["RR_J_kmolK"] == RR
    assert res["S0"]["status"] == "PASS" and res["S0"]["RR_J_kmolK"] == RR


# ---------------- S1: zapisany bieg K06.1 ----------------
def test_S1_RR_z_zapisanego_K061(k066_run):
    out, res = k066_run
    case = src_run(out, WZ["K061"]) / "cfd/case"
    t, R, _ = R_przypadku(case)
    RRz = R * mw(case / "constant/thermophysicalProperties")
    e = np.abs(RRz / RR - 1.0)
    assert t.size == 1500 and e.max() <= WZ["limit_S1"]
    assert abs(res["S1"]["RR_zmierzone_pierwszy"] / RRz[0] - 1.0) <= 1e-14 and res["S1"]["n_krokow"] == t.size
    assert abs(R[0] / WZ["R_karty"] - 1.0 - PRZEW) <= 1e-12          # w K06.1 (konwencja historyczna) R solvera ≠ R karty o 9e-7


# ---------------- S2: dwa krótkie biegi ----------------
@pytest.mark.parametrize("nazwa,ocz", [("spojna", 0.0), ("historyczna", PRZEW)])
def test_S2ab_R_solvera(k066_run, nazwa, ocz):
    out, res = k066_run
    case = out / "S2" / nazwa / "case"
    t, R, _ = R_przypadku(case)
    assert np.allclose(t, WZ["dt_S2"] * np.arange(1, WZ["kroki_S2"] + 1), rtol=0, atol=1e-12)
    dev = R / WZ["R_karty"] - 1.0
    assert np.abs(dev - ocz).max() <= WZ["limit_S2"], (nazwa, dev)
    log = (case / "log.rhoPimpleFoam").read_text(encoding="utf-8", errors="replace")
    assert re.search(r"^End\s*$", log, re.M) and len(re.findall(r"^Time = ", log, re.M)) == WZ["kroki_S2"]
    k = "S2a" if nazwa == "spojna" else "S2b"
    assert res["S2"][k]["status"] == "PASS" and abs(res["S2"][k]["odchylenie_R_pierwsze"] - dev[0]) <= 1e-15


def test_S2c_pliki_i_konwencje(k066_run, tmp_path):
    out, res = k066_run
    a, b = out / "S2/spojna/case", out / "S2/historyczna/case"
    wej = lambda c: {p.relative_to(c).as_posix() for p in c.rglob("*") if p.is_file()
                     and p.relative_to(c).parts[0] in ("0", "system", "constant")}
    pa, pb = wej(a), wej(b)
    assert pa == pb and len(pa) >= 10
    rozne = sorted(p for p in pa if (a / p).read_bytes() != (b / p).read_bytes())
    assert rozne == ["constant/thermophysicalProperties"]
    k061 = src_run(out, WZ["K061"]) / "cfd/case"
    assert (b / "constant/thermophysicalProperties").read_bytes() == (k061 / "constant/thermophysicalProperties").read_bytes()
    assert mw(a / "constant/thermophysicalProperties") == RR / WZ["R_karty"]
    for p in pa - {"constant/thermophysicalProperties", "system/controlDict", "constant/turbulenceProperties"}:
        assert (a / p).read_bytes() == (k061 / p).read_bytes(), p
    cd_a, cd_k = (a / "system/controlDict").read_text(encoding="utf-8"), (k061 / "system/controlDict").read_text(encoding="utf-8")
    assert re.sub(r"endTime\s+\S+;", "", cd_a) == re.sub(r"endTime\s+\S+;", "", cd_k) and re.search(r"endTime\s+0\.001;", cd_a)
    # badany kod: domyślna konwencja = plik `spojna`, RU_SI = plik K06.1 (bajtowo)
    cfd.zapisz_gaz(tmp_path / "dom", OWNER)
    cfd.zapisz_gaz(tmp_path / "hist", OWNER, ru=cfd.RU_SI)
    assert (tmp_path / "dom/constant/thermophysicalProperties").read_bytes() == (a / "constant/thermophysicalProperties").read_bytes()
    assert (tmp_path / "hist/constant/thermophysicalProperties").read_bytes() == (k061 / "constant/thermophysicalProperties").read_bytes()
    assert res["S2"]["S2c"]["status"] == "PASS"


# ---------------- S3: eksport M05 ----------------
def test_S3_eksport_M05(k066_run, tmp_path):
    out, res = k066_run
    karta = json.loads((src_run(out, WZ["K054_run"]) / "T04/karta_gazu.json").read_text(encoding="utf-8"))
    R_k = float(karta["R_J_kgK"])
    gaz, _ = material.wczytaj_gaz(karta)
    for plik in (out / "S3/constant/thermophysicalProperties", tmp_path / "c/constant/thermophysicalProperties"):
        if not plik.exists():
            material.eksport_openfoam(gaz, 300.0, plik)
        assert abs(RR / mw(plik) / R_k - 1.0) <= WZ["limit_S3"], plik
    h = material.eksport_openfoam(gaz, 300.0, tmp_path / "h/constant/thermophysicalProperties", r_u=None)
    assert mw(tmp_path / "h/constant/thermophysicalProperties") == float(karta["M_g_mol"]) and h["konwencja"] == "M_karty"
    assert abs(RR / float(karta["M_g_mol"]) / R_k - 1.0 - PRZEW) <= 1e-9   # kontrakt K05.4 dawałby R solvera ≠ R karty
    assert res["S3"]["status"] == "PASS"


# ---------------- E: energia_pol ----------------
def test_E1_w_oknie_bitowo(k066_run):
    out, res = k066_run
    k061 = src_run(out, WZ["K061"])
    z = json.loads((k061 / "results.json").read_text(encoding="utf-8"))["cfd"]["energia_pol"]
    n = verify.energia_pol(k061 / "cfd/case", 1.4, WZ["R_karty"], ROOT / "inputs/startowe/models/REF-BOX/power.csv", WZ["kp"],
                           [f"{c['t_s']:g}" for c in z["chwile"]])
    assert n["chwile"] == z["chwile"] and n["e_max"] == z["e_max"]
    k051 = src_run(out, WZ["K051_run"])
    r51 = json.loads((k051 / "results.json").read_text(encoding="utf-8"))["cfd"]
    for c, karta_rel in WZ["K051"].items():
        k = json.loads((ROOT / karta_rel).read_text(encoding="utf-8"))
        z = r51[c]["energia_pol"]
        n = verify.energia_pol(k051 / "cfd" / c / "case", float(k["fluid"]["gamma"]), float(k["fluid"]["R_J_kgK"]),
                               (ROOT / karta_rel).parent / k["source"]["csv"], float(k["source"]["kp"]), [f"{x['t_s']:g}" for x in z["chwile"]])
        assert n["chwile"] == z["chwile"] and n["e_max"] == z["e_max"], c
    assert res["E1"]["status"] == "PASS"


def test_E2_za_oknem_karty(k066_run):
    out, res = k066_run
    case = src_run(out, WZ["K061"]) / "cfd/case"
    chw = sorted((p.name for p in case.iterdir() if p.is_dir() and re.fullmatch(r"[0-9.]+", p.name) and float(p.name) > 0), key=float)
    assert len(chw) == 15
    n = verify.energia_pol(case, 1.4, WZ["R_karty"], ROOT / "inputs/startowe/models/REF-BOX/power.csv", WZ["kp"], chw)
    tp, P = karta_mocy()
    assert tp[-1] == WZ["koniec_karty_s"]
    za = 0
    for w in n["chwile"]:
        assert abs(w["dE_ref_J"] - calka_test(tp, P, w["t_s"], WZ["kp"])) <= WZ["limit_E2_J"], w["t_s"]
        if w["t_s"] > tp[-1]:
            za += 1
            assert abs(w["dE_ref_J"] - WZ["Q_karty_J"]) <= WZ["limit_E2_J"]
    assert za == 5 and n["status"] == "PASS" and n["e_max"] <= WZ["limit_energia_pol"]
    assert [w["dE_ref_J"] for w in res["E2"]["wiersze"]] == [w["dE_ref_J"] for w in n["chwile"]]
    assert res["E2"]["status"] == "PASS"


@pytest.mark.parametrize("i", range(len(WZ["E3"])))
def test_E3_calka_karty_analitycznie(i):
    c = WZ["E3"][i]
    assert abs(verify.calka_karty(c["t_p"], c["P"], c["t"], c["kp"]) - c["J"]) <= WZ["limit_E3_J"], c


# ---------------- X: przypadki błędne ----------------
def test_X_przypadki_bledne(k066_run):
    out, res = k066_run
    b = res["bledne"]
    for x, (st, kod) in WZ["X"].items():
        assert b[x]["status"] == st and b[x]["kod"] == kod, (x, b[x])
    inst = out / "instalacja"
    with pytest.raises(cfd.CfdError) as e:                           # X1 ponownie na kopii z dysku
        cfd.stala_solvera((out / "bledne/X1/etc_controlDict").read_text(encoding="utf-8"),
                          (out / "bledne/X1/fundamentalConstants.C").read_text(encoding="utf-8"))
    assert e.value.kod == "E_STALA_SOLVERA" and "k =" in str(e.value)
    with pytest.raises(cfd.CfdError) as e:                           # X2
        cfd.stala_solvera((inst / "etc_controlDict").read_text(encoding="utf-8"), (inst / "fundamentalConstants.C").read_text(encoding="utf-8"),
                          (out / "bledne/X2/controlDict").read_text(encoding="utf-8"))
    assert e.value.kod == "E_STALA_SOLVERA" and "DimensionedConstants" in str(e.value)
    _, R, _ = R_przypadku(out / "S2/historyczna/case")                # X3: odchylenie widoczne w kryterium S2a
    assert np.abs(R / WZ["R_karty"] - 1.0).min() > 1e3 * WZ["limit_S2"]
    tp, P = karta_mocy()                                             # X4: stara konwencja (P trzymane za oknem) a nowa
    stara = WZ["kp"] * (float(np.trapezoid(P, tp)) + P[-1] * (0.15 - tp[-1]))
    assert abs(b["X4"]["stara_J"] - stara) <= 1e-9 and abs(b["X4"]["nowa_J"] - WZ["Q_karty_J"]) <= 1e-9
    assert abs(verify.calka_karty(tp, P, 0.15, WZ["kp"]) - WZ["Q_karty_J"]) <= 1e-9
    assert b["X4"]["e_stara"] > WZ["limit_energia_pol"] >= b["X4"]["e_nowa"]


# ---------------- W: pochodzenie ----------------
def test_W_pochodzenie(k066_run):
    out, res = k066_run
    for rel, h in res["pliki_sha256"].items():
        assert sha(out / rel) == h, rel
    for rel, h in res["wejscia_sha256"].items():
        assert sha(ROOT / rel) == h, rel
    assert sha(ROOT / res["spec"]["file"]) == res["spec"]["sha256"]
    assert res["ocena"] == "PASS" and res["rodzaj"] == "TECH" and res["run_id"] == out.name
