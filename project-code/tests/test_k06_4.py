"""K06.4 — T16 + T47 sondy wirtualne M14 (TECH, V1). Kryteria: raporty/K06_4_specyfikacja.md.
Wzorzec czytany wyłącznie tutaj: tests/fixtures/K06_4_wzorzec.json (rachunek ręczny pola liniowego, ram i średnich płatów).
Testy czytają pliki przebiegu własnymi parserami (CSV, XML VTU, probes, seria 0D, pola OpenFOAM). Kod projektu jest badanym
obiektem: sondy.rekordy, sondy.do_siatki/do_ramy i k06_4.przypadki_bledne wywoływane na kopiach wejść zapisanych w przebiegu,
więc mutacje kodu wykrywa się na zapisanym przebiegu."""
import copy
import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from arcflash import dataset, k06_4, sondy

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K06_4_wzorzec.json").read_text(encoding="utf-8"))
TOL = WZ["tol"]
POLE = WZ["pole"]
CHWILE = POLE["chwile_s"]


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def csv_rek(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def f_(r: dict, k: str):
    return None if r[k] == "" else float(r[k])


def xyz(r: dict, k: str):
    return None if r[k] == "" else np.array(r[k].split(), float)


def rek_sondy(R: list[dict], sid: str) -> list[dict]:
    return [r for r in R if r["sensor_id"] == sid]


def w_chwili(R: list[dict], sid: str, t: float) -> dict:
    h = [r for r in R if r["sensor_id"] == sid and r["t_s"] != "" and abs(float(r["t_s"]) - t) < 1e-15]
    assert len(h) == 1, (sid, t, len(h))
    return h[0]


@pytest.fixture(scope="module")
def run(k064_run):
    out, res = k064_run
    return {"out": out, "res": res, "R": csv_rek(out / "sondy.csv"), "karta": json.loads((out / "wejscia/sondy_T47.json").read_text(encoding="utf-8")),
            "kat": {k: out / v for k, v in res["katalogi"].items()}, "meta": json.loads((out / "sensor.json").read_text(encoding="utf-8"))}


# ---------------- niezależne parsery ----------------
def vtu_test(path: Path) -> tuple[np.ndarray, np.ndarray]:
    root = ET.parse(path).getroot()
    pc = root.find("UnstructuredGrid/Piece")
    P = np.array(pc.find("Points/DataArray").text.split(), float).reshape(-1, 3)
    p = np.array(next(d for d in pc.find("PointData") if d.get("Name") == "p").text.split(), float)
    return P, p


def probes_test(path: Path) -> tuple[list, np.ndarray, np.ndarray]:
    poz, t, v = [], [], []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if ln.startswith("# Probe"):
            poz.append([float(x) for x in ln[ln.index("(") + 1:ln.index(")")].split()])
        elif ln.strip() and not ln.startswith("#"):
            a = [float(x) for x in re.findall(r"[^\s()]+", ln)]
            t.append(a[0])
            v.append(a[1:])
    return poz, np.array(t), np.array(v)


def skalar_foam(path: Path) -> np.ndarray:
    s = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", Path(path).read_text(encoding="utf-8"), flags=re.S))
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(", s)
    body = s[m.end():]
    v = np.array(body[:body.index(")")].split(), float)
    assert v.size == int(m.group(1))
    return v


def wzor_pola(x, t):
    return POLE["p0_Pa"] + POLE["dp_dx_Pa_m"] * np.asarray(x) + POLE["dp_dt_Pa_s"] * t


# ---------------- A, B: wartości ----------------
def test_A_rdzen_T47(run):
    R = run["R"]
    p01 = w_chwili(R, "P-01", 0.0)
    w01 = w_chwili(R, "WALL-01", 0.0)
    assert p01["flaga"] == "OK" and w01["flaga"] == "OK"
    assert abs(float(p01["wartosc"]) - WZ["rdzen_T47"]["P-01_t0_Pa"]) <= TOL["T47_Pa"]
    assert abs(float(w01["wartosc"]) - WZ["rdzen_T47"]["WALL-01_t0_Pa"]) <= TOL["T47_Pa"]
    assert p01["typ_obserwacji"] == "wartosc_lokalna" and w01["typ_obserwacji"] == "srednia_powierzchniowa"


def _sprawdz_wartosci(R):
    n = 0
    for sid, wz in WZ["sondy_pole"].items():
        for t, v in zip(CHWILE, wz["wartosci_Pa"]):
            r = w_chwili(R, sid, t)
            assert r["flaga"] == "OK", (sid, t, r["flaga"])
            e = abs(float(r["wartosc"]) - v)
            assert e <= TOL["T47_Pa"], (sid, t, e)
            assert e <= TOL["rozpietosc_ulamek"] * POLE["rozpietosc_Pa"], (sid, t, e)
            assert r["typ_cisnienia"] == wz["typ_cisnienia"]
            if "A_m2" in wz:
                assert abs(float(r["A_plat_m2"]) - wz["A_m2"]) <= 1e-9 and r["plat"] == wz["plat"]
            n += 1
    return n


def test_B_wartosci_pola_csv(run):
    assert _sprawdz_wartosci(run["R"]) == 15


def test_B_wartosci_pola_kod(run):
    """To samo na rekordach wyliczonych ponownie przez kod z kopii wejść przebiegu."""
    rek = sondy.rekordy(run["karta"], run["kat"])
    R = [{k: ("" if r.get(k) is None else (str(r[k]) if not isinstance(r[k], (float, int)) or isinstance(r[k], bool) else repr(float(r[k]))))
          for k in sondy.KOLUMNY} for r in rek]
    assert _sprawdz_wartosci(R) == 15


# ---------------- C: ramy i pozycja ----------------
def test_C_ramy_pozycja(run):
    h = POLE["h_min_m"] * TOL["pozycja_h"]
    karta = run["karta"]
    meta = {s["sensor_id"]: s for s in run["meta"]["sondy"]}
    for sid, wz in WZ["sondy_pole"].items():
        if wz["typ"] != "wartosc_lokalna":
            continue
        x_wz = np.array(wz["xyz_siatki_m"])
        s = next(s for s in karta["sondy"] if s["sensor_id"] == sid)
        rama = sondy._rama(karta, s["frame_id"])
        x_kod = sondy.do_siatki(rama, s["xyz_m"])
        assert np.linalg.norm(x_kod - x_wz) <= h, (sid, x_kod)
        assert np.linalg.norm(sondy.do_ramy(rama, x_kod) - np.array(s["xyz_m"])) <= TOL["powrot_m"]
        for r in rek_sondy(run["R"], sid):
            assert np.linalg.norm(xyz(r, "xyz_siatki_m") - x_wz) <= h, (sid, r["xyz_siatki_m"])
            assert np.allclose(xyz(r, "xyz_rama_m"), s["xyz_m"], atol=0, rtol=0) and r["frame_id"] == s["frame_id"]
            assert float(r["blad_pozycji_m"]) <= TOL["blad_pozycji_vtk_m"]
        m = meta[sid]
        assert np.linalg.norm(np.array(m["xyz_siatki_m"]) - x_wz) <= h, (sid, m["xyz_siatki_m"])
        assert m["xyz_rama_m"] == s["xyz_m"] and m["frame_id"] == s["frame_id"]
        assert m["blad_powrotu_m"] <= TOL["powrot_m"] and m["blad_pozycji_max_m"] <= TOL["blad_pozycji_vtk_m"]
    assert {s["frame_id"] for s in karta["sondy"] if s["nosnik"] == "pole_vtk" and s["typ_obserwacji"] == "wartosc_lokalna"} == {"vessel_local", "rama_panelu"}


# ---------------- D: CSV i metadane ----------------
def test_D_kompletnosc_csv(run):
    R, out = run["R"], run["out"]
    assert {sid: len(rek_sondy(R, sid)) for sid in WZ["liczby_rekordow"]} == WZ["liczby_rekordow"]
    assert len(R) == sum(WZ["liczby_rekordow"].values())
    for sid in ("P-01", "P-02", "P-03", "WALL-01", "WALL-02", "ANG-01"):
        assert sorted(float(r["t_s"]) for r in rek_sondy(R, sid)) == CHWILE
    shas = {}
    for r in R:
        assert r["run_id"] == out.name
        assert r["typ_obserwacji"] == WZ["typy"][r["sensor_id"]], r["sensor_id"]
        for k in ("operator", "jednostka", "t_s", "nosnik", "flaga"):
            assert r[k] != "", (r["sensor_id"], k)
        if r["sensor_id"] != "ANG-01":
            assert r["zrodlo"] and re.fullmatch(r"[0-9a-f]{64}", r["zrodlo_sha256"]), r["sensor_id"]
        if r["jednostka"] == "Pa":
            assert r["typ_cisnienia"] in dataset.PRESSURE_TYPES
        if r["typ_obserwacji"] == "wartosc_lokalna":
            assert r["frame_id"] and r["xyz_rama_m"] and r["xyz_siatki_m"] and r["blad_pozycji_m"] != ""
        if r["typ_obserwacji"] == "srednia_powierzchniowa":
            assert r["plat"] and r["A_plat_m2"] != "" and r["xyz_siatki_m"] == ""
        if r["typ_obserwacji"] == "srednia_komory":
            assert r["region"] and r["xyz_siatki_m"] == "" and r["plat"] == ""
        shas.setdefault(r["zrodlo"], set()).add(r["zrodlo_sha256"])
    assert all(len(v) == 1 for v in shas.values())
    ops = {(r["typ_obserwacji"], r["operator"]) for r in R}
    assert ops == {("wartosc_lokalna", "interpolacja_liniowa_P1"), ("wartosc_lokalna", "wartosc_komorki"),
                   ("srednia_powierzchniowa", "srednia_wazona_polem"), ("srednia_komory", "srednia_komory"),
                   ("kat_zawiasu", "historia_przyjeta_M12")}
    meta = {s["sensor_id"]: s for s in run["meta"]["sondy"]}
    assert set(meta) == set(WZ["typy"])
    for sid, m in meta.items():
        assert m["typ_obserwacji"] == WZ["typy"][sid]
        if m["typ_obserwacji"] == "wartosc_lokalna":
            for k in ("frame_id", "xyz_rama_m", "xyz_siatki_m", "blad_powrotu_m", "blad_pozycji_max_m"):
                assert m.get(k) is not None, (sid, k)


# ---------------- E: niezależny odczyt VTK ----------------
def test_E_odczyt_vtk(run):
    v = run["res"]["vtk"]
    assert v["kod"] == 0 and v["plik"] == "vtk_odczyt.json", v.get("wyjscie")
    d = json.loads((run["out"] / "vtk_odczyt.json").read_text(encoding="utf-8"))
    assert d["vtk"] == "9.7.2"
    assert [c["t_s"] for c in d["chwile"]] == CHWILE
    n = 0
    for c in d["chwile"]:
        assert c["n_punktow"] == POLE["n_punktow"] and c["n_komorek"] == POLE["n_komorek"]
        for sid, s in c["sondy"].items():
            assert s["wazny"] == 1
            r = w_chwili(run["R"], sid, c["t_s"])
            m14 = float(r["wartosc"])
            if WZ["sondy_pole"][sid]["typ_cisnienia"] == "przyrost":   # VTK: p(t) − p(t₀) tej samej sondy
                s0 = d["chwile"][0]["sondy"][sid]["p"]
                assert abs((s["p"] - s0) - m14) <= TOL["vtk_Pa"], (sid, c["t_s"])
            else:
                assert abs(s["p"] - m14) <= TOL["vtk_Pa"], (sid, c["t_s"], s["p"], m14)
            n += 1
    assert n == 9


# ---------------- F: sondy CFD K06.3 ----------------
def _sprawdz_probes(R, kat):
    poz, t, v = probes_test(kat / "postProcessing/sondy/0/p")
    C = np.column_stack([skalar_foam(kat / "0" / f"C{k}") for k in "xyz"])
    for sid in ("S_A", "S_B"):
        x = np.array(WZ["probes"][sid])
        j = int(np.argmin([np.linalg.norm(np.array(p) - x) for p in poz]))
        assert np.linalg.norm(np.array(poz[j]) - x) <= 1e-9
        rr = rek_sondy(R, sid)
        assert len(rr) == t.size == WZ["liczby_rekordow"][sid]
        tr = np.array([float(r["t_s"]) for r in rr])
        vr = np.array([float(r["wartosc"]) for r in rr])
        assert np.array_equal(tr, t)
        assert np.max(np.abs(vr - v[:, j]) / v[:, j]) <= TOL["probes"], sid
        k = int(np.argmin(np.linalg.norm(C - x, axis=1)))
        for r in rr:
            assert r["operator"] == WZ["probes"]["operator"] and r["flaga"] == "OK"
            assert float(r["blad_pozycji_m"]) <= TOL["pozycja_h"] * WZ["probes"]["h_m"]
        chw = sorted((d for d in kat.iterdir() if re.fullmatch(r"[0-9.e\-]+", d.name) and float(d.name) > 0), key=lambda d: float(d.name))
        assert len(chw) == 13
        for d in chw:
            tt = float(d.name)
            i = int(np.argmin(np.abs(tr - tt)))
            assert abs(tr[i] - tt) <= 1e-12
            pc = skalar_foam(d / "p")[k]
            assert abs(vr[i] - pc) / pc <= TOL["pole_wzgl"], (sid, d.name)


def test_F_sondy_cfd_csv(run):
    _sprawdz_probes(run["R"], run["kat"]["probes_K063"])


def test_F_sondy_cfd_kod(run):
    k = copy.deepcopy(run["karta"])
    k["sondy"] = [s for s in k["sondy"] if s["nosnik"] == "probes_K063"]
    rek = sondy.rekordy(k, run["kat"])
    R = [{kk: ("" if r.get(kk) is None else (repr(float(r[kk])) if isinstance(r[kk], float) else str(r[kk]))) for kk in sondy.KOLUMNY} for r in rek]
    _sprawdz_probes(R, run["kat"]["probes_K063"])


# ---------------- G: średnia komory 0D ----------------
def test_G_srednia_komory_0D(run):
    f = run["kat"]["zerod_K042"] / "serie_gaz.csv"
    lin = f.read_text(encoding="utf-8").splitlines()
    assert "typ=srednia_komory" in lin[0] and "nosnik=region:gaz" in lin[0]
    head = lin[1].split(",")
    dane = np.array([[float(x) for x in ln.split(",")] for ln in lin[2:] if ln.strip()])
    t, p = dane[:, head.index("t_s")], dane[:, head.index("p_abs_Pa")]
    rr = rek_sondy(run["R"], "CH-01")
    assert len(rr) == len(t) == WZ["liczby_rekordow"]["CH-01"]
    zw = WZ["zerod"]
    for r, ti, pi in zip(rr, t, p):
        assert r["typ_obserwacji"] == zw["typ"] and r["region"] == zw["nosnik"] and r["flaga"] == "OK" and r["operator"] == zw["typ"]
        assert r["xyz_siatki_m"] == "" and r["frame_id"] == ""
        assert abs(float(r["t_s"]) - ti) <= 1e-15
        assert abs(float(r["wartosc"]) - pi) <= TOL["zerod_plik"] * pi
        wz = zw["p0_Pa"] + zw["dp_dt_Pa_s"] * ti
        assert abs(float(r["wartosc"]) - wz) / wz <= TOL["zerod_wzor_wzgl"]


# ---------------- H: kąt zawiasu w V1 ----------------
def test_H_kat_zawiasu_V1(run):
    rr = rek_sondy(run["R"], "ANG-01")
    assert len(rr) == 3
    for r in rr:
        assert r["flaga"] == "E_BRAK_HISTORII_M12" and r["wartosc"] == "" and r["jednostka"] == "rad" and r["typ_cisnienia"] == ""


# ---------------- W: pochodzenie ----------------
def test_Wa_ponowne_probkowanie(run):
    rek = sondy.rekordy(run["karta"], run["kat"])
    R = run["R"]
    assert len(rek) == len(R)
    for a, b in zip(rek, R):
        assert a["sensor_id"] == b["sensor_id"] and a["flaga"] == b["flaga"] and a["operator"] == b["operator"]
        assert a["typ_obserwacji"] == b["typ_obserwacji"] and (a["zrodlo_sha256"] or "") == b["zrodlo_sha256"]
        if a["t_s"] is not None:
            assert abs(a["t_s"] - float(b["t_s"])) <= 1e-15
        if a["wartosc"] is None:
            assert b["wartosc"] == ""
        else:
            assert abs(a["wartosc"] - float(b["wartosc"])) <= TOL["W_Pa"], (a["sensor_id"], a["t_s"])


def test_Wb_wezly_vtu_wzor(run):
    d = run["kat"]["pole_vtk"]
    for k, t in enumerate(CHWILE):
        P, p = vtu_test(d / f"pole_{k:04d}.vtu")
        assert P.shape == (POLE["n_punktow"], 3)
        assert np.max(np.abs(p - wzor_pola(P[:, 0], t))) <= TOL["wezly_Pa"], t
    assert min(np.diff(np.unique(P[:, 0]))) >= POLE["h_min_m"] - 1e-12


def test_Wc_skroty(run):
    out, res = run["out"], run["res"]
    assert sha(out / "wejscia/sondy_T47.json") == res["wejscia_sha256"][k06_4.TECH_REL]
    assert sha(ROOT / k06_4.TECH_REL) == res["wejscia_sha256"][k06_4.TECH_REL]
    for nid, pliki in res["zrodla_sha256"].items():
        n = run["karta"]["nosniki"][nid]
        assert pliki, nid
        for rel, h in pliki.items():
            kopia = run["kat"][nid] / Path(rel).relative_to(n["zrodlo"])
            assert sha(kopia) == h, rel
    for r in run["R"]:
        if r["zrodlo"]:
            n = next(v for k, v in run["karta"]["nosniki"].items() if r["nosnik"].startswith(k + ":"))
            nid = next(k for k in run["karta"]["nosniki"] if r["nosnik"].startswith(k + ":"))
            assert sha(run["kat"][nid] / Path(r["zrodlo"]).relative_to(n["zrodlo"])) == r["zrodlo_sha256"]


# ---------------- X: przypadki błędne ----------------
def _ocen_x(bl: dict, R: list[dict], katalog_x) -> None:
    R0 = {(r["sensor_id"], r["t_s"]): r for r in R}
    x = {k: (csv_rek(katalog_x / k / "sondy.csv") if not bl[k]["odmowa"] else None) for k in bl}
    # X1
    p = rek_sondy(x["X1"], "P-01")
    assert len(p) == 3 and all(r["flaga"] == "E_SONDA_POZA_DOMENA" and r["wartosc"] == "" for r in p)
    assert abs(xyz(p[0], "xyz_siatki_m")[0] - 1.2) <= 1e-12
    for r in x["X1"]:
        if r["sensor_id"] != "P-01":
            assert r["wartosc"] == R0[(r["sensor_id"], r["t_s"])]["wartosc"] and r["flaga"] == R0[(r["sensor_id"], r["t_s"])]["flaga"]
    # X2
    p = rek_sondy(x["X2"], "P-01")
    assert p and all(r["flaga"] == "E_TYP_OBSERWACJI" and r["wartosc"] == "" for r in p)
    # X3
    pole = ("P-01", "P-02", "P-03", "WALL-01", "WALL-02")
    for sid in pole:
        for t in CHWILE:
            r = w_chwili(x["X3"], sid, t)
            if t == 0.001:
                assert r["flaga"] == "E_BRAK_PROBKI" and r["wartosc"] == "", (sid, r["flaga"])
            else:
                assert r["flaga"] == "OK" and r["wartosc"] == w_chwili(R, sid, t)["wartosc"], (sid, t)
    assert sum(1 for r in x["X3"] if r["flaga"] == "E_BRAK_PROBKI") == 5
    # X4
    assert all(r["flaga"] == "E_ODNIESIENIE" and r["wartosc"] == "" for r in rek_sondy(x["X4"], "P-02")) and len(rek_sondy(x["X4"], "P-02")) == 3
    assert w_chwili(x["X4"], "P-01", 0.0)["flaga"] == "E_BRAK_PROBKI"
    for t in CHWILE[1:]:
        assert w_chwili(x["X4"], "P-01", t)["wartosc"] == w_chwili(R, "P-01", t)["wartosc"]
    # X5
    assert bl["X5"]["odmowa"] and bl["X5"]["kod"] == "E_RAMA" and bl["X5"]["n_rekordow"] == 0
    assert not any(bl[k]["odmowa"] for k in ("X1", "X2", "X3", "X4"))


def test_X_bledne_zapisane(run):
    bl = run["res"]["bledne"]
    assert sorted(bl) == ["X1", "X2", "X3", "X4", "X5"]
    _ocen_x(bl, run["R"], run["out"] / "bledne")


def test_X_bledne_kod(run, tmp_path):
    """Przypadki błędne odtworzone przez kod na kopiach wejść przebiegu."""
    bl = k06_4.przypadki_bledne(tmp_path, run["karta"], run["kat"], run["out"].name)
    _ocen_x(bl, run["R"], tmp_path / "bledne")


def test_karta_odmowy_definicji(run):
    """Błędy definicji przed próbkowaniem (0 rekordów): nośnik, płat, typ, typ ciśnienia, przyrost bez t₀."""
    for zmiana, kod in ((lambda k: k["sondy"][0].update(nosnik="brak"), "E_NOSNIK"),
                        (lambda k: k["sondy"][3].update(plat="plat_z9"), "E_PLAT"),
                        (lambda k: k["sondy"][0].update(typ_obserwacji="maksimum"), "E_TYP"),
                        (lambda k: k["sondy"][0].update(typ_cisnienia="gauge"), "E_ODNIESIENIE"),
                        (lambda k: k["nosniki"]["pole_vtk"].pop("t_zaplonu_s"), "E_ODNIESIENIE"),
                        (lambda k: k["ramy"]["rama_panelu"].update(osie=[[0, 1, 0], [1, 0, 0], [0, 0, 1]]), "E_RAMA")):
        k = copy.deepcopy(run["karta"])
        zmiana(k)
        with pytest.raises(sondy.SondyError) as e:
            sondy.rekordy(k, run["kat"])
        assert e.value.kod == kod
