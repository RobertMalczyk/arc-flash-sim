"""K02.2 (T19 Powtarzalny przebieg, wersja P1). Kryteria: raporty/K02_2_specyfikacja.md (P1–P6).

Próg T19 (Katalog): hash identyczny, metryki ≤ 1 %.
"""
import json
from pathlib import Path

from arcflash.manifest import sha256_file
from arcflash.repro import compare
from arcflash.runmgr import RunManager

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-6


def _ids(r):
    return r["starty"]["s1"]["run_id"], r["starty"]["s2"]["run_id"]


def test_P1_two_clean_starts(k022_run):
    out, r = k022_run
    s1, s2 = r["starty"]["s1"], r["starty"]["s2"]
    assert s1["kod_wyjscia"] == s2["kod_wyjscia"] == 0 and s1["run_id"] != s2["run_id"]
    m = RunManager(out / "biegi")
    assert sorted(m.completed()) == sorted(_ids(r))


def _locki() -> set[str]:
    """Zarejestrowane wersje requirements-lock (srodowisko/locki/HISTORIA.jsonl, append-only; v2 dodała scipy w K04.2)."""
    h = [json.loads(l) for l in (ROOT / "srodowisko/locki/HISTORIA.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    h = [x for x in h if "narzedzia" not in x]                     # wpisy narzędzi WSL (WIZ-01.0) sprawdza tests/test_wiz01_0.py::W1
    kopie = {x["poprzednia"]["wersja"]: x["poprzednia"] for x in h if x.get("poprzednia")}   # wersja zastąpiona → migawka
    for x in h:
        k = kopie.get(x["wersja"])
        plik = k["kopia"] if k else x["plik"]
        assert sha256_file(ROOT / plik) == x["sha256"], x["wersja"]        # migawki locków nienaruszone
        assert not k or k["sha256"] == x["sha256"], x["wersja"]
    return {x["sha256"] for x in h}


def test_P2_same_configuration(k022_run, request):
    out, r = k022_run
    c = r["porownanie"]["konfiguracja"]
    assert all(v["zgodne"] for v in c.values()) and set(c) == {"hash_wejsc", "obraz", "mpi"}
    a, b = (json.loads((out / "biegi" / i / "run.json").read_text(encoding="utf-8")) for i in _ids(r))  # niezależnie z dysku
    assert a["hash_wejsc"] == b["hash_wejsc"] and a["obraz"] == b["obraz"] and a["mpi"] == b["mpi"] == {"mpi": "brak", "procesy": 1}
    if request.config.getoption("--k022-run-dir"):   # zapisany przebieg: lock z jego chwili, zarejestrowany w historii
        assert a["obraz"]["requirements_lock_sha256"] in _locki()
    else:                                              # świeży przebieg: bieżący lock
        assert a["obraz"]["requirements_lock_sha256"] == sha256_file(ROOT / "requirements-lock.txt") in _locki()


def test_P3_metrics_within_1pct(k022_run):
    out, r = k022_run
    p = r["porownanie"]
    assert p["status"] == "PASS"
    assert set(p["metryki"]) == {"V_step_m3", "A_step_m2", "V_msh_m3", "A_msh_m2", "n_panel", "n_tri_total", "E_J"}
    assert all(v["ok"] for v in p["metryki"].values())
    # niezależne przeliczenie z plików metryki.json obu biegów
    ma, mb = (json.loads((out / "biegi" / i / "metryki.json").read_text(encoding="utf-8")) for i in _ids(r))
    for k, a in ma.items():
        b = mb[k]
        if isinstance(a, list):
            assert max(abs(x - y) for x, y in zip(a, b)) <= 0.01
        else:
            assert abs(a - b) / abs(a) <= 0.01


def test_P4_against_reference(k022_run, oracles):
    out, r = k022_run
    o = oracles["REF-BOX"]
    for i in _ids(r):
        m = json.loads((out / "biegi" / i / "metryki.json").read_text(encoding="utf-8"))
        assert abs(m["E_J"] - o["E_arc_J"]) / o["E_arc_J"] <= TOL
        for k in ("V_step_m3", "V_msh_m3"):
            assert abs(m[k] - o["V_m3"]) / o["V_m3"] <= TOL
        for k in ("A_step_m2", "A_msh_m2"):
            assert abs(m[k] - o["A_m2"]) / o["A_m2"] <= TOL
        assert m["n_panel"] == [1.0, 0.0, 0.0]


def test_P5_negative_fixtures(k022_run):
    n = k022_run[1]["P5"]
    assert n["techniczne"] is True
    assert n["inny_hash_wejsc"]["status"] == "NIEPOROWNYWALNE" and "hash_wejsc" in n["inny_hash_wejsc"]["powod"]
    assert n["inne_srodowisko"]["status"] == "NIEPOROWNYWALNE" and "obraz" in n["inne_srodowisko"]["powod"]
    assert n["metryka_2proc"]["status"] == "FAIL" and "E_J" in n["metryka_2proc"]["powod"]
    assert n["metryka_0_5proc"]["status"] == "PASS"


def test_P5_compare_unit():
    meta = {"hash_wejsc": "h", "obraz": {"x": 1}, "mpi": {"mpi": "brak"}}
    assert compare(meta, {"a": 1.0}, meta, {"a": 1.0099})["status"] == "PASS"
    assert compare(meta, {"a": 1.0}, meta, {"a": 1.0101})["status"] == "FAIL"
    assert compare(meta, {"a": 1.0}, meta, {"b": 1.0})["status"] == "FAIL"
    assert compare(meta, {"a": 1.0}, {**meta, "mpi": None}, {"a": 1.0})["status"] == "NIEPOROWNYWALNE"
    assert compare(meta, {"v": [1, 0, 0]}, meta, {"v": [1, 0.02, 0]})["status"] == "FAIL"


def test_run_record(k022_run):
    out, r = k022_run
    assert r["spec"]["sha256"] == sha256_file(ROOT / r["spec"]["file"])
    assert "K04" in r["zakres"] and len(r["code_sha256"]) == 64
    assert all(RunManager(out / "biegi").verify(i)["ok"] for i in _ids(r))
