"""K09.2 — dwie komory w CFD, port jako para ścian: T43 V2 (M1–M6), T31 CFD, T08 CFD; testy jednostkowe M12/M10 (U1–U4),
odtworzenie pierwszych odcinków bieżącym kodem (R), przypadki błędne X i metody błędne N.
Kryteria: raporty/K09_2_specyfikacja.md. Wzorce wyłącznie z tests/fixtures/K09_2_wzorzec.json (tools/wzorce_K09_2.py, bez importu
arcflash) i inputs/startowe/reference/technical-oracles.json (REF-PAIR 110 kPa). Kryteria liczone tutaj z plików na dysku (archiwum
serii solvera, księga, pola) własnym parserem; results.json tylko do lokalizacji i porównań krzyżowych."""
import io
import json
import re
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pytest

from arcflash import bilans_pary as BP
from arcflash import k09_2, port, port_cfd
from arcflash import przypadek_pary as PP
from arcflash import sprzezenie as S
from arcflash.manifest import sha256_file

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K09_2_wzorzec.json").read_text(encoding="utf-8"))
OR = json.loads((ROOT / "inputs/startowe/reference/technical-oracles.json").read_text(encoding="utf-8"))["REF-PAIR"]
PG = WZ["progi"]
G, R, CP = WZ["gaz"]["gamma"], WZ["gaz"]["R_J_kgK"], WZ["gaz"]["cp"]
DT = 5e-05
OTWARTE = ("A", "R", "B")
PLATY = {"komora_1": "port_1", "komora_2": "port_2"}
N_REPLAY = 8


def rel(a, b):
    return abs(a - b) / abs(b)


# ---------------------------------------------------------------- niezależne odczyty (bez arcflash.bilans_pary)
def _tar(case: Path) -> dict:
    """obiekt → lista (t₀ odcinka, tekst) z archiwum postProcessing."""
    out = {}
    with tarfile.open(Path(case) / "postProcessing.tar.gz", "r:gz") as tf:
        for m in tf.getmembers():
            c = m.name.split("/")
            if m.isfile() and len(c) == 4:
                out.setdefault(c[1], []).append((c[2], tf.extractfile(m).read().decode("utf-8")))
    return out


def _seria(arch: dict, obj: str) -> tuple[list[str], np.ndarray]:
    rows, kol = [], None
    for _, txt in sorted(arch[obj], key=lambda x: float(x[0])):
        for ln in txt.splitlines():
            if ln.startswith("# Time"):
                kol = [x.strip() for x in ln[1:].split("\t") if x.strip()]
            elif ln.strip() and not ln.startswith("#"):
                rows.append([float(x) for x in ln.split()])
    return kol, np.array(rows)


def _kol(arch, obj, nazwa) -> tuple[np.ndarray, np.ndarray]:
    kol, v = _seria(arch, obj)
    return v[:, 0], v[:, kol.index(nazwa)]


def _ksiega(path: Path) -> dict:
    L = Path(path).read_text(encoding="utf-8").splitlines()
    kol = L[1].split(",")
    d = {k: [] for k in kol}
    for ln in L[2:]:
        for k, v in zip(kol, ln.split(",")):
            d[k].append(v)
    num = {k: np.array([float(x) for x in v]) for k, v in d.items() if k not in ("rezim", "dawca")}
    return {"meta": dict(x.split("=", 1) for x in L[0][2:].split(";") if "=" in x), **num, "rezim": d["rezim"], "dawca": d["dawca"]}


def _pole0(case: Path, nazwa: str) -> np.ndarray:
    s = (Path(case) / "0" / nazwa).read_text(encoding="utf-8")
    j = s.index("(", s.index("internalField"))
    return np.array(s[j + 1:s.index(")", j)].split(), float)


def _strefy(case: Path) -> dict:
    s = (Path(case) / "constant" / "polyMesh" / "cellZones").read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"(komora_\d)\s*\{\s*type\s+cellZone;\s*cellLabels\s+List<label>\s*(\d+)\s*\(([^)]*)\)", s):
        out[m.group(1)] = np.array(m.group(3).split(), int)
    return out


def _cd(out, i):
    return out / "cfd" / i


def _idx(t, t_do):
    return np.array([int(np.argmin(np.abs(t - x))) for x in t_do])


@pytest.fixture(scope="module")
def dane(k092_run):
    out, r = k092_run
    d = {}
    for i in ("A", "R", "B", "D"):
        c = _cd(out, i)
        if not (c / "case" / "postProcessing.tar.gz").exists():
            pytest.fail(f"brak przebiegu {i} w {out}")
        d[i] = {"arch": _tar(c / "case"), "ks": _ksiega(c / "ksiega_port_12.csv")}
    return d


# ======================= U: testy jednostkowe M12 / M10 (dane nierówne z fixture) =======================
def test_U1_wydatek_stanow_dawca_po_pt_i_cd_raz():
    for nazwa, s in WZ["wydatek_stanow"].items():
        w = port.wydatek_stanow(s["a"], s["b"], 0.8, 0.001, G, R)
        assert rel(w["mdot"], s["mdot"]) <= 1e-9, (nazwa, w["mdot"], s["mdot"])
        assert w["dawca"] == s["dawca"], nazwa
        assert rel(w["h_t"], s["h_t"]) <= 1e-12 and rel(w["Hdot"], s["mdot"] * s["h_t"]) <= 1e-9, nazwa
    s = WZ["wydatek_stanow"]["S1_p_rowne_pt"]       # p = p_t → bitowo jak prawo 0D (K09.1)
    w0 = port.wydatek(120000.0, 300.0, 100000.0, 300.0, 0.8, 0.001, G, R)
    assert port.wydatek_stanow(s["a"], s["b"], 0.8, 0.001, G, R) == w0
    assert port.wydatek_stanow(s["b"], s["a"], 0.5, 0.001, G, R)["mdot"] / port.wydatek_stanow(s["b"], s["a"], 1.0, 0.001, G, R)["mdot"] \
        == pytest.approx(0.5, rel=1e-12)
    assert WZ["wydatek_stanow"]["S4_dlawienie"]["mdot"] == pytest.approx(
        port.wydatek_stanow(**{k: WZ["wydatek_stanow"]["S4_dlawienie"][k] for k in ("a", "b")}, Cd=0.8, A_m2=0.001, gamma=G, R=R)["mdot"], rel=1e-9)
    assert port.wydatek_stanow(WZ["wydatek_stanow"]["S4_dlawienie"]["a"], WZ["wydatek_stanow"]["S4_dlawienie"]["b"], 0.8, 0.001, G, R)["rezim"] == "krytyczny"


def test_U2_stan_komory_z_pol_i_EOS():
    c = WZ["stan_komory"]["wejscie"]
    w = WZ["stan_komory"]["wynik"]
    st = port_cfd.stan_komory(np.array(c["p"]), np.array(c["T"]), np.array(c["U"]), np.array(c["V"]), np.arange(3), G, R)
    for k in ("p_t", "T_t", "p", "m_kg"):
        assert rel(st[k], w[k]) <= 1e-12, (k, st[k], w[k])
    assert abs(st["T_t"] - w["T_t_wazone_objetoscia"]) > 1.0 and abs(st["p_t"] - w["p_t_bez_ruchu"]) > 100.0   # dane rozróżniają wagi


def test_U3_warunki_pary_scian():
    t = WZ["t_doplywu"]
    h = CP * t["T_t"]
    with pytest.raises(port_cfd.PortCfdError) as e:
        port_cfd.rekord({"mdot": t["mdot"], "h_t": h}, "m3/s")
    assert e.value.kod == "E_JEDNOSTKA"
    rek = port_cfd.rekord({"mdot": t["mdot"], "h_t": h})
    w = port_cfd.warunki(rek, "port_1", "port_2", 123456.0, t["p_odb"], t["A_platu"], G, R)
    assert w["massFlowRate"] == {"port_1": -t["mdot"], "port_2": t["mdot"]}            # Cd nie stosowane drugi raz; znaki stron
    assert rel(w["T_in"], t["T_in"]) <= 1e-9 and rel(w["U_in"], t["U_in"]) <= 1e-9
    assert abs(CP * w["T_in"] + 0.5 * w["U_in"] ** 2 - h) <= 1e-9 * h
    wr = port_cfd.warunki(port_cfd.rekord({"mdot": -t["mdot"], "h_t": h}), "port_1", "port_2", t["p_odb"], 123456.0, t["A_platu"], G, R)
    assert wr["massFlowRate"] == {"port_1": t["mdot"], "port_2": -t["mdot"]} and rel(wr["T_in"], t["T_in"]) <= 1e-9   # ρ_in z p strony a


def test_U4_wpisy_brzegowe():
    o = port_cfd.wpisy_brzegowe(["port_1", "port_2"], False, {"port_1": 300.0, "port_2": 300.0})
    z = port_cfd.wpisy_brzegowe(["port_1", "port_2"], True, {"port_1": 300.0, "port_2": 300.0})
    assert all("massFlowRate" in v and "volumetricFlowRate" not in v and "flowRateInletVelocity" in v for v in o["U"].values())
    assert all("uniformInletOutlet" in v for v in o["T"].values())
    assert all(v == "type noSlip;" for v in z["U"].values()) and all(v == "type zeroGradient;" for v in z["T"].values())


# ======================= P / S: wejścia, determinizm, kontrole przed startem =======================
def test_P1_wejscia_i_pliki_przypadku_deterministyczne(k092_run, tmp_path):
    out, r = k092_run
    for rel_, h in r["wejscia_sha256"].items():
        assert sha256_file(ROOT / rel_) == h, rel_
    for i in ("A", "R", "B", "D"):
        k = PP.karta(ROOT / k09_2.PRZYPADKI[i])
        case = _cd(out, i) / "case"
        assert (case / "system" / "blockMeshDict").read_text(encoding="utf-8") == PP.blockmesh_dict(k), i
        assert (case / "system" / "fvSolution").read_text(encoding="utf-8") == PP.fv_solution(k), i
        t_end = float(k["tech"]["cfd"]["okno_s"][1])
        assert (case / "system" / "controlDict").read_text(encoding="utf-8") == PP.control_dict(k, t_end), i
        d = tmp_path / i
        (d / "0").mkdir(parents=True)
        PP.zapisz_pola(d, k, _strefy(case), int(_pole0(case, "V").size))
        for f in ("p", "T", "U"):
            assert (d / "0" / f).read_bytes() == (case / "0" / f).read_bytes(), (i, f)
        assert "nOuterCorrectors 10;" in PP.fv_solution(k)


def test_S1_S2_objetosci_i_para_scian(k092_run, tmp_path):
    out, _ = k092_run
    for i in ("A", "R", "B", "D"):
        case = _cd(out, i) / "case"
        V, z = _pole0(case, "V"), _strefy(case)
        for j, kk in enumerate(("komora_1", "komora_2")):
            assert rel(float(V[z[kk]].sum()), WZ["V_m3"][i][j]) <= 1e-9, (i, kk)
        p = port_cfd.sprawdz_pare(case, "port_1", "port_2")
        assert rel(p["A_m2"], WZ["A_platu_m2"]) <= 1e-12 and p["n_a"] == pytest.approx([1, 0, 0], abs=1e-12) \
            and p["n_b"] == pytest.approx([-1, 0, 0], abs=1e-12)
    A = _cd(out, "A") / "case"           # X1, X2 na kopiach: kod odmawia
    d = tmp_path / "x"
    shutil.copytree(A / "constant" / "polyMesh", d / "constant" / "polyMesh")
    V = _pole0(A, "V") * (1 + 1e-6)
    with pytest.raises(port_cfd.PortCfdError) as e:
        port_cfd.sprawdz_objetosci(V, _strefy(A), {"komora_1": 0.1, "komora_2": 0.1})
    assert e.value.kod == "E_OBJETOSC"
    f = d / "constant" / "polyMesh" / "faces"
    b = re.search(r"port_2\s*\{[^}]*nFaces\s+(\d+);\s*startFace\s+(\d+);", (d / "constant/polyMesh/boundary").read_text(encoding="utf-8"))
    L = f.read_text(encoding="utf-8").split("\n")
    j0 = next(i for i, ln in enumerate(L) if ln.strip() == "(") + 1
    for j in range(j0 + int(b.group(2)), j0 + int(b.group(2)) + int(b.group(1))):
        n, rest = L[j].split("(", 1)
        L[j] = f"{n}({' '.join(reversed(rest.rstrip(')').split()))})"
    f.write_text("\n".join(L), encoding="utf-8", newline="\n")
    with pytest.raises(port_cfd.PortCfdError) as e:
        port_cfd.sprawdz_pare(d, "port_1", "port_2")
    assert e.value.kod == "E_PARA_SCIAN"
    with pytest.raises(port_cfd.PortCfdError) as e:
        port_cfd.sprawdz_pare(d, "port_1", "port_3")
    assert e.value.kod == "E_BRAK_ENCJI"


def test_S3_X1_X3_odmowa_bez_startu_solvera(k092_run):
    _, r = k092_run
    X = r["X"]
    assert (X["X1"]["status"], X["X1"]["kod"], X["X1"]["starty_solvera"]) == ("ODMOWA", "E_OBJETOSC", 0)
    assert (X["X2"]["status"], X["X2"]["kod"], X["X2"]["starty_solvera"]) == ("ODMOWA", "E_PARA_SCIAN", 0)
    assert (X["X3"]["status"], X["X3"]["kod"], X["X3"]["starty_solvera"]) == ("ODMOWA", "E_JEDNOSTKA", 0)


# ======================= ciągłość i przyjęte kroki =======================
def test_C1_ciaglosc_serii_i_ksiega_przyjetych_krokow(k092_run, dane):
    out, r = k092_run
    for i, d in dane.items():
        ks = d["ks"]
        n = len(ks["n"])
        k = PP.karta(ROOT / k09_2.PRZYPADKI[i])
        t0, t1 = k["tech"]["cfd"]["okno_s"]
        assert n == round((t1 - t0) / (DT * 5)) == r["biegi"][i]["n_odcinkow"], i
        assert np.all(ks["proby"] == 1) and np.all(ks["przyjety"] == 1)
        assert np.allclose(ks["t_do_s"], (np.arange(n) + 1) * DT * 5, rtol=0, atol=1e-15)
        for obj in d["arch"]:
            t, _ = _kol(d["arch"], obj, _seria(d["arch"], obj)[0][1])
            ref = DT * np.arange(1, 5 * n + 1)
            assert t.size == ref.size and np.all(np.abs(t - ref) <= 0.5e-5 * ref + 1e-15), (i, obj)


# ======================= T43 V2 =======================
def _m1m2(d):
    ks, arch = d["ks"], d["arch"]
    t, fa = _kol(arch, "port_1", "sum(phi)")
    _, fb = _kol(arch, "port_2", "sum(phi)")
    j = _idx(t, ks["t_do_s"])
    Ca, Cb = np.cumsum(fa)[j] * DT, np.cumsum(fb)[j] * DT
    dtc = ks["t_do_s"] - ks["t_od_s"]
    M, Ms = np.cumsum(np.abs(ks["mdot_kg_s"]) * dtc), np.cumsum(ks["mdot_kg_s"] * dtc)
    return np.abs(Ca + Cb) / M, np.abs(Ca - Ms) / M, np.abs(Cb + Ms) / M, M


@pytest.mark.parametrize("i", OTWARTE)
def test_T43_M1_M2_roznica_stron_i_zgodnosc_z_ksiega(dane, i):
    m1, m2a, m2b, M = _m1m2(dane[i])
    assert M[-1] > 0.008
    assert m1.max() <= PG["T43"], (i, m1.max())                     # katalog
    assert max(m2a.max(), m2b.max()) <= PG["T43"], (i, m2a.max(), m2b.max())


def test_T43_M3_kierunek_pedu_na_obu_plat(k092_run, dane):
    out, _ = k092_run
    for i in OTWARTE:
        case = _cd(out, i) / "case"
        ks = dane[i]["ks"]
        ch = sorted((x.name for x in case.iterdir() if x.is_dir() and re.fullmatch(r"[0-9.e\-]+", x.name) and float(x.name) > 0), key=float)
        assert len(ch) >= 5, i
        n_spr = 0
        for c in ch:
            m = ks["mdot_kg_s"][int(np.argmin(np.abs(ks["t_do_s"] - float(c))))]
            s = (case / c / "U").read_text(encoding="utf-8")
            b = s[s.index("boundaryField"):]
            for pl, nx in (("port_1", 1.0), ("port_2", -1.0)):
                i0 = b.index("{", b.index(pl)) + 1
                g, i1 = 1, i0
                while g:                                    # koniec wpisu płatu (nawiasy zagnieżdżone)
                    g += {"{": 1, "}": -1}.get(b[i1], 0)
                    i1 += 1
                val = re.search(r"value\s+(.*?);", b[i0:i1], re.S).group(1)
                u = np.array([x.split() for x in re.findall(r"\(([-0-9.eE+ ]+)\)", val)], float)
                assert u.size, (i, c, pl)
                if m != 0.0:
                    assert np.all(np.sign(u[:, 0]) == np.sign(m)), (i, c, pl)                 # pęd w kierunku osi portu ze znakiem ṁ
                    un = u[:, 0] * nx
                    odbiorca = (pl == "port_2") == (m > 0)
                    assert np.all(un < 0) if odbiorca else np.all(un > 0), (i, c, pl)         # dopływ / odpływ
                    n_spr += 1
        assert n_spr >= 8, i


def test_T43_M4_zamkniety_port_zerowy_strumien(dane):
    d = dane["D"]
    for pl in ("port_1", "port_2"):
        t, f = _kol(d["arch"], pl, "sum(phi)")
        assert f.size == 5 * len(d["ks"]["n"]) and np.all(f == 0.0), pl
    assert np.all(d["ks"]["mdot_kg_s"] == 0.0) and np.all(d["ks"]["Hdot_W"] == 0.0)
    assert set(d["ks"]["rezim"]) == {"zamkniety"}


def test_T43_M5_eksport_bez_wpisu_platu(k092_run, tmp_path):
    out, _ = k092_run
    A = _cd(out, "A") / "case"
    ch = sorted((x.name for x in A.iterdir() if x.is_dir() and re.fullmatch(r"[0-9.e\-]+", x.name) and float(x.name) > 0), key=float)[2]
    n = {"port_1": 4, "port_2": 4}
    pelny = port_cfd.eksport_strumieni(A, ch, ["port_1", "port_2"], n)
    arch = _tar(A)
    t, f1 = _kol(arch, "port_1", "sum(phi)")
    j = int(np.argmin(np.abs(t - float(ch))))
    assert pelny["port_1"]["status"] == "OK" and rel(pelny["port_1"]["suma_phi_kg_s"], f1[j]) <= 1e-9
    d = tmp_path / "c"
    shutil.copytree(A / ch, d / ch)
    s = (d / ch / "phi").read_text(encoding="utf-8")
    i0 = s.index("port_2", s.index("boundaryField"))
    (d / ch / "phi").write_text(s[:i0] + s[s.index("}", i0) + 1:], encoding="utf-8", newline="\n")
    e = port_cfd.eksport_strumieni(d, ch, ["port_1", "port_2"], n)
    assert e["port_2"]["status"] == "ODMOWA" and e["port_2"]["kod"] == "E_BRAK_POLA_SCIANY"
    assert e["port_1"]["status"] == "OK" and e["port_1"]["suma_phi_kg_s"] == pelny["port_1"]["suma_phi_kg_s"]


def test_T43_M6_N1_objetosciowy_bez_rho_i_N3_odrzucone(k092_run):
    out, r = k092_run
    for n, kryt in (("N1", "M2"), ("N3", "M1")):
        c = out / "N" / n
        if not (c / "case" / "postProcessing.tar.gz").exists():
            pytest.fail(f"brak biegu {n}")
        d = {"arch": _tar(c / "case"), "ks": _ksiega(c / "ksiega_port_12.csv")}
        m1, m2a, m2b, _ = _m1m2(d)
        w = max(m2a.max(), m2b.max()) if kryt == "M2" else m1.max()
        assert w > PG["T43"], (n, w)
    assert "volumetricFlowRate" in (out / "N" / "N1" / "case" / "0" / "U").read_text(encoding="utf-8")
    assert "nOuterCorrectors 1;" in (out / "N" / "N3" / "case" / "system" / "fvSolution").read_text(encoding="utf-8")


# ======================= T31 CFD =======================
@pytest.mark.parametrize("i", OTWARTE)
def test_T31_p_final_wyrownanie_i_znak(dane, i):
    arch, ks = dane[i]["arch"], dane[i]["ks"]
    pf = OR["p_final_each_abs_Pa"] if i == "A" else WZ["p_final_Pa"][i]      # A: wyrocznia właściciela
    p = []
    for j, kk in enumerate(("komora_1", "komora_2")):
        _, ip = _kol(arch, kk, "volIntegrate(p)")
        p.append(ip[-1] / WZ["V_m3"][i][j])
        assert rel(p[-1], pf) <= PG["T31"], (i, kk, p[-1], pf)
    assert abs(p[0] - p[1]) / pf <= PG["T31"]
    poza = np.abs(ks["pt_1_Pa"] - ks["pt_2_Pa"]) > 10.0
    assert poza.sum() > 50
    assert np.all(np.sign(ks["mdot_kg_s"][poza]) == WZ["znak_mdot"][i]), i
    assert ks["meta"]["port"] == "port_12" and ks["meta"]["plat_a"] == "port_1" and ks["meta"]["plat_b"] == "port_2"


def test_T31_B_dlawienie_na_starcie(dane):
    ks = dane["B"]["ks"]
    assert ks["rezim"][0] == "krytyczny" and ks["pi"][0] < (2 / (G + 1)) ** (G / (G - 1))
    assert "podkrytyczny" in ks["rezim"]


def test_T31_wyrocznia_wlasciciela_a_wzorzec():
    assert WZ["p_final_Pa"]["A"] == OR["p_final_each_abs_Pa"] == WZ["p_final_Pa"]["R"]


# ======================= T08 CFD =======================
def _t08(d, i):
    arch, ks = d["arch"], d["ks"]
    t, _ = _kol(arch, "komora_1", "volIntegrate(rho)")
    j = _idx(t, ks["t_do_s"])
    dtc = ks["t_do_s"] - ks["t_od_s"]
    M, H = float(np.sum(np.abs(ks["mdot_kg_s"]) * dtc)), float(np.sum(np.abs(ks["Hdot_W"]) * dtc))
    return t, j, M, H


@pytest.mark.parametrize("i", OTWARTE)
def test_T08_bilans_komor_i_domeny_w_kazdej_przyjetej_chwili(k092_run, dane, i):
    out, _ = k092_run
    case = _cd(out, i) / "case"
    arch = dane[i]["arch"]
    t, j, M, H = _t08(dane[i], i)
    V, z = _pole0(case, "V"), _strefy(case)
    p0, T0 = _pole0(case, "p"), WZ["T0_K"]
    tot_m = tot_e = tot_Fm = tot_Fe = 0.0
    m0t = E0t = 0.0
    for kk, pl in PLATY.items():
        c = z[kk]
        m0, E0 = float(np.sum(p0[c] * V[c]) / (R * T0)), float(np.sum(p0[c] * V[c]) / (G - 1))
        m = _kol(arch, kk, "volIntegrate(rho)")[1][j]
        E = (_kol(arch, kk, "volIntegrate(p)")[1] / (G - 1) + _kol(arch, f"{kk}_K", "weightedVolIntegrate(K)")[1])[j]
        Fm = np.cumsum(_kol(arch, pl, "sum(phi)")[1])[j] * DT
        Fe = np.cumsum(CP * _kol(arch, f"{pl}_h", "weightedSum(T)")[1] + _kol(arch, f"{pl}_h", "weightedSum(K)")[1])[j] * DT
        rm = np.abs(m - m0 + Fm) / max(m0, M)
        re_ = np.abs(E - E0 + Fe) / H
        assert rm.max() <= PG["T08_m"], (i, kk, rm.max())
        assert re_.max() <= PG["T08_e"], (i, kk, re_.max())
        tot_m, tot_e, tot_Fm, tot_Fe = tot_m + m, tot_e + E, tot_Fm + Fm, tot_Fe + Fe
        m0t, E0t = m0t + m0, E0t + E0
    assert (np.abs(tot_m - m0t + tot_Fm) / max(m0t, M)).max() <= PG["T08_m"]
    assert (np.abs(tot_e - E0t + tot_Fe) / H).max() <= PG["T08_e"]
    if i in WZ["m0_kg"]:
        assert rel(float(np.sum(p0[z["komora_1"]] * V[z["komora_1"]]) / (R * T0)), WZ["m0_kg"][i][0]) <= 1e-9


def test_T08_D_stalosc_przy_zamknietym_porcie(k092_run, dane):
    arch = dane["D"]["arch"]
    for j, kk in enumerate(("komora_1", "komora_2")):
        p = _kol(arch, kk, "volIntegrate(p)")[1] / WZ["V_m3"]["D"][j]
        T = _kol(arch, f"{kk}_T", "volAverage(T)")[1]
        m = _kol(arch, kk, "volIntegrate(rho)")[1]
        m0 = WZ["p0_D_Pa"][j] * WZ["V_m3"]["D"][j] / (R * WZ["T0_K"])
        assert np.max(np.abs(p - WZ["p0_D_Pa"][j])) <= PG["stalosc_p_Pa"], kk
        assert np.max(np.abs(T - WZ["T0_K"])) <= PG["stalosc_T_K"], kk
        assert np.max(np.abs(m - m0)) / m0 <= PG["T08_m"], kk


# ======================= kod oceny na przypadkach błędnych (tmp) =======================
def _kopia(src: Path, dst: Path) -> Path:
    return k09_2._kopia_oceny(src, dst)


def test_X5_X8_X6_X7_werdykty_kodu_oceny(k092_run, tmp_path):
    out, r = k092_run
    A, D = _cd(out, "A"), _cd(out, "D")
    t_pol = float(_ksiega(A / "ksiega_port_12.csv")["t_do_s"][-1]) / 2
    d5 = _kopia(A, tmp_path / "X5")
    BP.zmien_archiwum(d5 / "case", lambda o, od, t: BP.skaluj_kolumne(t, 0.0, 1, 1.01) if o == "port_2" else t)
    o5 = k09_2.ocena(d5, k09_2.PRZYPADKI["A"])["t43"]
    assert (o5["status"], o5["kod"]) == ("FAIL", "E_ROZNICA_STRON") and o5["max_M1"] > 0.009
    d9 = _kopia(A, tmp_path / "X9")             # X9: oba płaty z wypływem (znak φ port_2 odwrócony) — podwójny strumień
    BP.zmien_archiwum(d9 / "case", lambda o, od, t: BP.skaluj_kolumne(t, 0.0, 1, -1.0) if o == "port_2" else t)
    o9 = k09_2.ocena(d9, k09_2.PRZYPADKI["A"])["t43"]
    assert (o9["status"], o9["kod"]) == ("FAIL", "E_ROZNICA_STRON") and o9["max_M1"] > 1.9
    d8 = _kopia(A, tmp_path / "X8")
    od = sorted({x[0] for x in _tar(A / "case")["port_1"]}, key=float)[7]
    BP.zmien_archiwum(d8 / "case", lambda o, o2, t: None if (o == "port_1" and o2 == od) else t)
    o8 = k09_2.ocena(d8, k09_2.PRZYPADKI["A"])
    assert (o8["status"], o8["kod"]) == ("BLOCKED", "E_CIAGLOSC")
    d6 = _kopia(A, tmp_path / "X6")
    BP.zmien_archiwum(d6 / "case", lambda o, od, t: BP.skaluj_kolumne(t, t_pol, 1, 1.01) if o == "komora_1" else t)
    o6 = k09_2.ocena(d6, k09_2.PRZYPADKI["A"])["t08"]
    assert (o6["status"], o6["kod"]) == ("FAIL", "E_BILANS_MASY")
    d10 = _kopia(A, tmp_path / "X10")
    L = (d10 / "ksiega_port_12.csv").read_text(encoding="utf-8").splitlines()
    im = L[1].split(",").index("mdot_kg_s")
    L = L[:2] + [",".join(repr(float(v) * 2) if j == im else v for j, v in enumerate(ln.split(","))) for ln in L[2:]]
    (d10 / "ksiega_port_12.csv").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    o10 = k09_2.ocena(d10, k09_2.PRZYPADKI["A"])
    assert (o10["t43"]["status"], o10["t43"]["kod"]) == ("FAIL", "E_KSIEGA_STRUMIEN") and o10["t43"]["max_M1"] <= PG["T43"]
    d7 = _kopia(D, tmp_path / "X7")
    od7 = sorted({x[0] for x in _tar(D / "case")["port_1"]}, key=float)[3]

    def f7(o, o2, t):
        if o != "port_1" or o2 != od7:
            return t
        L = t.splitlines()
        j = next(i for i, ln in enumerate(L) if ln.strip() and not ln.startswith("#"))
        w = L[j].split()
        w[1] = repr(1e-9)
        L[j] = "\t".join(w)
        return "\n".join(L) + "\n"
    BP.zmien_archiwum(d7 / "case", f7)
    o7 = k09_2.ocena(d7, k09_2.PRZYPADKI["D"])["t43"]
    assert (o7["status"], o7["kod"]) == ("FAIL", "E_ZAMKNIETY")
    # poprawne przebiegi: kod oceny daje PASS (spójność z kryteriami liczonymi wyżej)
    for i in ("A", "R", "B", "D"):
        o = k09_2.ocena(_cd(out, i), k09_2.PRZYPADKI[i])
        assert o["t43"]["status"] == "PASS" and o["t08"]["status"] == "PASS", (i, o["t43"].get("kod"), o["t08"].get("kod"))


def test_Y_zgodnosc_results_z_dyskiem(k092_run, dane):
    out, r = k092_run
    for i in ("A", "R", "B", "D"):
        o = k09_2.ocena(_cd(out, i), k09_2.PRZYPADKI[i])
        zap = r["biegi"][i]["ocena"]
        for kk in ("komora_1", "komora_2"):
            assert zap["koncowe_p_Pa"][kk] == pytest.approx(o["koncowe_p_Pa"][kk], rel=1e-12), (i, kk)
        assert zap["t43"]["status"] == o["t43"]["status"] and zap["t08"]["status"] == o["t08"]["status"], i
    X = r["X"]
    assert X["X5"]["status"] == "FAIL" and X["X6"]["status"] == "FAIL" and X["X7"]["status"] == "FAIL" and X["X8"]["kod"] == "E_CIAGLOSC"
    assert X["X6"]["kod"] == "E_BILANS_MASY" and X["X10"]["kod"] == "E_KSIEGA_STRUMIEN"
    assert X["X4"]["eksport"]["port_2"]["kod"] == "E_BRAK_POLA_SCIANY"


# ======================= R: odtworzenie pierwszych odcinków bieżącym kodem =======================
def test_R_odtworzenie_pierwszych_odcinkow(k092_run, tmp_path):
    out, r = k092_run
    for i, n in (("A", N_REPLAY), ("D", 4)):
        w = S.bieg(ROOT / k09_2.PRZYPADKI[i], tmp_path / i, f"TEST-R-{tmp_path.name}", i, n_odcinkow=n)
        assert w["status"] == "OBLICZONE", w
        a, b = _ksiega(tmp_path / i / "ksiega_port_12.csv"), _ksiega(_cd(out, i) / "ksiega_port_12.csv")
        for k in a:
            if k == "meta":
                assert a[k] == b[k]
            elif k in ("rezim", "dawca"):
                assert a[k] == b[k][:n], (i, k)
            else:
                x, y = a[k], b[k][:n]
                assert np.array_equal(np.isnan(x), np.isnan(y)), (i, k)
                assert np.allclose(x[~np.isnan(x)], y[~np.isnan(y)], rtol=1e-12, atol=0), (i, k)
        for f in ("system/blockMeshDict", "system/fvSolution", "0/p", "0/T", "0/U", "constant/thermophysicalProperties"):
            assert (tmp_path / i / "case" / f).read_bytes() == (_cd(out, i) / "case" / f).read_bytes(), (i, f)
