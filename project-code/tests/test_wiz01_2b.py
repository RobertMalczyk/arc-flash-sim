"""WIZ-01.2b — gęsty zapis pól biegu K06.2 h3_dt3 (co 0,05 ms). Kryteria: raporty/WIZ01_2b_specyfikacja.md.
Wzorzec czytany wyłącznie tutaj: tests/fixtures/WIZ01_2b_wzorzec.json (lista chwil z karty, metryki K06.2 i bilans K06.5).
Testy mają własne odczyty (bajty plików, tokeny liczbowe, uniform/time, log, INDEX) i dodatkowo wywołują funkcje runnera
(konfiguracja_rowna, zgodnosc, ciaglosc, zrodlo, wejscia) oraz bilans_cfd na danych z dysku — mutacje kodu wykrywa się
na zapisanym przebiegu."""
import difflib
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from arcflash import bilans_cfd, wiz01_2b as w

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/WIZ01_2b_wzorzec.json").read_text(encoding="utf-8"))
RUNS = Path(os.environ.get("ARCFLASH_RUNS") or (ROOT / "runs"))
REF = RUNS / WZ["zrodlo"] / WZ["case_rel"]
LICZBA = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def czysty(s: str) -> str:
    return re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", s, flags=re.S))


def wewnetrzne(path: Path) -> np.ndarray:
    """Własny odczyt internalField (skalar lub wektor) jako płaska tablica liczb."""
    s = czysty(Path(path).read_text(encoding="utf-8"))
    i = s.index("internalField")
    m = re.match(r"internalField\s+uniform\s+(\([^)]*\)|[^\s;]+)\s*;", s[i:])
    if m:
        return np.array(LICZBA.findall(m.group(1)), float)
    m = re.match(r"internalField\s+nonuniform\s+List<\w+>\s*(\d+)\s*\(", s[i:])
    j = i + m.end()
    k = s.index("\n)", j)
    return np.array(LICZBA.findall(s[j:k]), float)


def stan(rd: Path) -> dict:
    return json.loads((rd / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def run(wiz012b_run):
    out, res = wiz012b_run
    assert res.get("status") == "OBLICZONE", res.get("komunikat")
    return out, res, out / WZ["case_rel"]


def chwile_dysku(case: Path) -> list[str]:
    out = []
    for d in case.iterdir():
        try:
            if d.is_dir():
                float(d.name)
                out.append(d.name)
        except ValueError:
            pass
    return sorted(out, key=float)


# ---------------- źródło ----------------
def test_zrodlo_odebrane(run):
    out, res, _ = run
    assert res["zrodlo"]["bieg"] == WZ["bieg"] and Path(res["zrodlo"]["run_dir"]).name == WZ["zrodlo"]
    st = [json.loads(ln)["status"] for ln in (RUNS / "INDEX.jsonl").read_text(encoding="utf-8").splitlines()
          if ln.strip() and json.loads(ln)["run_id"] == WZ["zrodlo"]]
    assert st and st[-1].startswith("ODEBRANY")
    assert stan(RUNS / WZ["zrodlo"])["run_id"] == WZ["zrodlo"]
    assert res["zrodlo"]["results_sha256"] == sha(RUNS / WZ["zrodlo"] / "results.json")
    # wejścia = zapis źródła (własne SHA256)
    zap = stan(RUNS / WZ["zrodlo"])["wejscia_sha256"]
    for rel, h in zap.items():
        assert sha(ROOT / rel) == h, rel
        assert res["wejscia"][rel]["sha256"] == h


# ---------------- G: ta sama konfiguracja ----------------
def test_G_konfiguracja(run):
    out, res, case = run
    rel = [p.relative_to(REF).as_posix() for d in ("constant/polyMesh", "0") for p in sorted((REF / d).rglob("*")) if p.is_file()]
    rel += ["constant/fvOptions", "constant/thermophysicalProperties", "constant/turbulenceProperties", "system/fvSchemes", "system/fvSolution"]
    for r in rel:
        assert (case / r).read_bytes() == (REF / r).read_bytes(), r
    nadm = {p.relative_to(case).as_posix() for d in ("constant/polyMesh", "0") for p in (case / d).rglob("*") if p.is_file()} - set(rel)
    assert not nadm
    assert (out / "cfd/siatki/h3/h3.msh").read_bytes() == (RUNS / WZ["zrodlo"] / "cfd/siatki/h3/h3.msh").read_bytes()
    a = (REF / "system/controlDict").read_text(encoding="utf-8").splitlines()
    b = (case / "system/controlDict").read_text(encoding="utf-8").splitlines()
    d = [ln for ln in difflib.ndiff(a, b) if ln[:2] in ("- ", "+ ")]
    assert [" ".join(x[2:].split()) for x in d] == [f"writeInterval {WZ['co_krokow_wzorca']};", f"writeInterval {WZ['co_krokow']};"]
    assert res["G"]["status"] == "PASS"
    g = w.konfiguracja_rowna(case, REF, out / "cfd/siatki/h3/h3.msh", RUNS / WZ["zrodlo"] / "cfd/siatki/h3/h3.msh", WZ["co_krokow_wzorca"], WZ["co_krokow"])
    assert g["status"] == "PASS" and not g["rozne"]


def _kopia_konfiguracji(dst: Path) -> Path:
    for d in ("constant", "0", "system"):
        shutil.copytree(REF / d, dst / d)
    return dst


def test_G_warstwa(tmp_path):
    """Warstwa konfiguracja_rowna: kopia wzorca z samym writeInterval 8 → PASS; z innym deltaT → FAIL (controlDict)."""
    c = _kopia_konfiguracji(tmp_path / "a")
    f = c / "system/controlDict"
    s = f.read_text(encoding="utf-8")
    f.write_text(re.sub(r"^writeInterval\s+\d+;", "writeInterval   8;", s, flags=re.M), encoding="utf-8", newline="\n")
    assert w.konfiguracja_rowna(c, REF, None, None, WZ["co_krokow_wzorca"], WZ["co_krokow"])["status"] == "PASS"
    s2 = f.read_text(encoding="utf-8")
    f.write_text(re.sub(r"^deltaT\s+[^;]+;", "deltaT          3.125e-06;", s2, flags=re.M), encoding="utf-8", newline="\n")
    g = w.konfiguracja_rowna(c, REF, None, None, WZ["co_krokow_wzorca"], WZ["co_krokow"])
    assert g["status"] == "FAIL" and g["kod"] == "E_KONFIGURACJA" and "system/controlDict" in g["rozne"]
    f.write_text(s2, encoding="utf-8", newline="\n")
    (c / "constant/fvOptions").write_text((c / "constant/fvOptions").read_text(encoding="utf-8") + "\n", encoding="utf-8", newline="\n")
    g = w.konfiguracja_rowna(c, REF, None, None, WZ["co_krokow_wzorca"], WZ["co_krokow"])
    assert g["status"] == "FAIL" and "constant/fvOptions" in g["rozne"]


# ---------------- Z: zgodność w chwilach wspólnych ----------------
def test_Z_zgodnosc_pol(run):
    out, res, case = run
    wspolne = [c for c in chwile_dysku(REF) if c != "0"]
    assert len(wspolne) == 10 and wspolne == res["Z"]["chwile"]
    n_bajt = 0
    for c in wspolne:
        for f in WZ["pola"]:
            a, b = (case / c / f), (REF / c / f)
            if a.read_bytes() == b.read_bytes():
                n_bajt += 1
                continue
            va, vb = wewnetrzne(a), wewnetrzne(b)
            tol = WZ["prog_z"] * float(np.max(np.abs(vb)))
            ta, tb = LICZBA.findall(a.read_text(encoding="utf-8")), LICZBA.findall(b.read_text(encoding="utf-8"))
            assert len(ta) == len(tb), (c, f)
            assert float(np.max(np.abs(np.array(ta, float) - np.array(tb, float)))) <= tol, (c, f)
            assert va.shape == vb.shape
    print(f"pliki bajtowo równe: {n_bajt}/{len(wspolne) * len(WZ['pola'])}")
    assert res["Z"]["status"] == "PASS"
    z = w.zgodnosc(case, REF, wspolne, WZ["prog_z"])
    assert z["status"] == "PASS" and len(z["pola"]) == len(wspolne) * len(WZ["pola"]) and len(z["serie"]) == len(w.SERIE)


def test_Z_serie_i_metryki(run):
    out, res, case = run
    for r in w.SERIE:
        a = np.loadtxt(case / r, comments="#")
        b = np.loadtxt(REF / r, comments="#")
        assert a.shape == b.shape and a.shape[0] == WZ["n_krokow"], r
        skala = np.max(np.abs(b), axis=0)
        assert np.all(np.abs(a - b) <= WZ["prog_z"] * skala), r
    for k, v in WZ["metryki_K06_2"].items():
        assert abs(res["Z"]["metryki"][k]["nowy"] - v) <= WZ["prog_metryk"] * abs(v), k
    from arcflash import zbieznosc
    m = zbieznosc.metryki_biegu(case, [0.0, 0.01])
    for k, v in WZ["metryki_K06_2"].items():
        assert abs(m[k] - v) <= WZ["prog_metryk"] * abs(v), k
    assert res["Z"]["manifest_wzorca"]["rozne"] == []


def test_Z_warstwa_wszystkie_pola(tmp_path):
    """Warstwa zgodnosc: zmiana U jednej komórki w chwili wspólnej (×(1+1e-9)) przy domyślnej liście pól → E_ROZBIEZNOSC."""
    c = w.kopia_chwili(REF, tmp_path / "c", "0.003", tuple(WZ["pola"]))
    f = c / "0.003" / "U"
    s = f.read_text(encoding="utf-8")
    m = re.search(r"internalField\s+nonuniform\s+List<vector>\s*\d+\s*\(\n", s)
    lines = s[m.end():].split("\n")
    i = 12345
    x = lines[i].strip("()").split()
    lines[i] = "(" + " ".join([repr(float(x[0]) * (1 + 1e-9) + 1e-12)] + x[1:]) + ")"
    f.write_bytes((s[:m.end()] + "\n".join(lines)).encode("utf-8"))
    z = w.zgodnosc(c, REF, ["0.003"], WZ["prog_z"], serie=())
    assert z["status"] == "FAIL" and z["kod"] == "E_ROZBIEZNOSC"
    assert [(x["plik"], x["indeks_max"]) for x in z["niezgodne"]] == [("U", i)]


# ---------------- C: ciągłość zapisu ----------------
def test_C_ciaglosc(run):
    out, res, case = run
    ch = chwile_dysku(case)
    assert len(ch) == WZ["n_chwil"] and ch[0] == "0"
    for k, c in enumerate(ch[1:], start=1):
        tk = k * WZ["co_krokow"] * WZ["dt_s"]
        assert abs(k * WZ["zapis_s"] - tk) <= 1e-15
        assert c == f"{tk:.6g}", (k, c)
        s = (case / c / "uniform/time").read_text(encoding="utf-8")
        v = float(re.search(r"^\s*value\s+([^\s;]+);", s, re.M).group(1))
        idx = int(re.search(r"^\s*index\s+(\d+);", s, re.M).group(1))
        assert abs(v - tk) <= 1e-12 and idx == k * WZ["co_krokow"], c
        for f in WZ["pola"]:
            assert (case / c / f).is_file(), f"{c}/{f}"
    log = (case / "log.rhoPimpleFoam").read_text(encoding="utf-8", errors="replace")
    assert len(re.findall(r"^Time = ", log, re.M)) == WZ["n_krokow"] and re.search(r"^End\s*$", log, re.M)
    assert res["C"]["status"] == "PASS" and res["C"]["n_zapisow"] == WZ["n_chwil"]
    c = w.ciaglosc(case, WZ["dt_s"], WZ["co_krokow"], WZ["n_chwil"] - 1)
    assert c["status"] == "PASS" and not c["brakujace"] and not c["nadmiarowe"] and not c["bledy_czasu"]


# ---------------- B: bilans T08 ----------------
def test_B_bilans(run):
    out, res, case = run
    r = bilans_cfd.bilans(case, bilans_cfd.karta_gazu(out / "karta_mocy" / "case.json"))
    assert r["status"] == "PASS", r.get("powod")
    assert r["max_rm"] <= WZ["limity"]["rm"] and r["max_re"] <= WZ["limity"]["re"] and r["max_re_k"] <= WZ["limity"]["re"]
    assert len(r["chwile_zapisu"]) == WZ["n_chwil"] - 1
    for k in ("max_rm", "max_re"):
        assert abs(r[k] - WZ["bilans_K06_5"][k]) <= WZ["prog_bilansu"] * WZ["bilans_K06_5"][k], k
        assert abs(res["B"][k] - r[k]) <= 1e-12 * r[k], k
    assert res["B"]["status"] == "PASS" and res["B"]["zgodny_z_K06.5"] is True
    assert res["B"]["max_re_k"] == pytest.approx(r["max_re_k"], rel=1e-12)


# ---------------- R: rozmiar, solver ----------------
def test_R_rozmiar_i_solver(run):
    out, res, case = run
    rozm = sum(p.stat().st_size for p in case.rglob("*") if p.is_file())
    assert rozm == res["R"]["rozmiar_case_B"] and rozm <= WZ["rozmiar_max_B"]
    assert res["solver"]["kod"] == 0 and res["solver"]["zakonczony"] and res["solver"]["n_krokow"] == WZ["n_krokow"]
    assert res["zapis"]["co_krokow"] == WZ["co_krokow"] and res["zapis"]["n_chwil_po_zero"] == WZ["n_chwil"] - 1


# ---------------- X: przypadki błędne ----------------
def test_X_zapisane(run):
    out, res, case = run
    for k, kod in WZ["X"].items():
        x = res["bledne"][k]
        assert x["odmowa"] is True and x["kod"] == kod, (k, x)
    assert res["bledne"]["X3"]["niezgodne"][0]["indeks_max"] == res["bledne"]["X3"]["komorka"]
    assert res["bledne"]["X4"]["brakujace"] == [WZ["X4_brak"]] and not res["bledne"]["X4"]["nadmiarowe"]
    assert [b["chwila"] for b in res["bledne"]["X5"]["bledy_czasu"]] == [WZ["X5_chwila"]]


def test_X_wywolane(run, tmp_path):
    """Przypadki błędne wywołane ponownie przez test na kopiach z dysku (kod runnera jest badanym obiektem)."""
    out, res, case = run
    konf = json.loads((out / "konfiguracja.json").read_text(encoding="utf-8"))
    with pytest.raises(w.Wiz2bError) as e:
        w.zrodlo(dict(konf, zrodlo=dict(konf["zrodlo"], run_id=WZ["zrodlo_nieodebrane"])), RUNS)
    assert e.value.kod == "E_RUN_ID"
    t = json.loads((ROOT / konf["karta_tech"]).read_text(encoding="utf-8"))
    t["strefa"]["dims_m"][2] = 0.21
    x2 = tmp_path / "karta.json"
    x2.write_text(json.dumps(t), encoding="utf-8")
    with pytest.raises(w.Wiz2bError) as e:
        w.wejscia(dict(konf, karta_tech=str(x2)), stan(RUNS / WZ["zrodlo"]))
    assert e.value.kod == "E_KONFIGURACJA" and str(e.value).count("inputs/") == 1 and "case_REFBOX_PULS.json" in str(e.value)
    z = w.zgodnosc(out / "bledne/X3/case", REF, [WZ["X3_chwila"]], WZ["prog_z"], pola=("p",), serie=())
    assert z["kod"] == "E_ROZBIEZNOSC" and z["niezgodne"][0]["indeks_max"] == res["bledne"]["X3"]["komorka"]
    c4 = w.ciaglosc(out / "bledne/X4/case", WZ["dt_s"], WZ["co_krokow"], WZ["n_chwil"] - 1, pliki=(), log=False)
    assert c4["kod"] == "E_CIAGLOSC" and c4["brakujace"] == [WZ["X4_brak"]]
    c5 = w.ciaglosc(out / "bledne/X5/case", WZ["dt_s"], WZ["co_krokow"], WZ["n_chwil"] - 1, pliki=(), log=False)
    assert c5["kod"] == "E_CZAS" and [b["chwila"] for b in c5["bledy_czasu"]] == [WZ["X5_chwila"]]


# ---------------- integralność ----------------
DOPISANE = {"results.json", "pytest_run.txt", "pytest_fresh.txt", "pytest_mutacja.txt", "regresja.txt"}   # dopisywane po przebiegu


def test_manifest(run):
    out, res, case = run
    man = res["pliki_sha256"]
    na_dysku = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p.name not in DOPISANE}
    assert set(man) == na_dysku
    for rel, h in man.items():
        assert sha(out / rel) == h, rel
    assert res["konfiguracja_sha256"] == sha(out / "konfiguracja.json")
