"""K07.1 — menedżer kalibracji M16 na syntetycznym CAL (TECH): T21 i T49.
Kryteria: raporty/K07_1_specyfikacja.md. Wzorce czytane wyłącznie tutaj: tests/fixtures/K07_1_wzorzec.json (tools/wzorce_K07_1.py,
bez importu arcflash). Wartości liczone z plików na dysku (historia.jsonl, indeks i katalogi kandydatów, serie, czulosc.json,
freeze.json); results.json służy do lokalizacji i porównań krzyżowych. Kanoniczny JSON i skróty liczone tu niezależnie."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K07_1_wzorzec.json").read_text(encoding="utf-8"))
FIX = ROOT / "inputs/fixture_TECH/K07_1"
KARTA = ROOT / "inputs/startowe/models/REF-BOX/case.json"
LIM_KP = 0.01            # Katalog T21/T49: |błąd kₚ| ≤ 0,01 bezwzgl.
BUDZET = 20              # Katalog T49
TAU = 1e-3               # spec: próg rzędu
KP_TRUE = WZ["cal_syn"]["kp_prawdziwe"]


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def shaf(p: Path) -> str:
    return sha(Path(p).read_bytes())


def kanon(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def hist(out: Path, w: str) -> list[dict]:
    return [json.loads(l) for l in (out / w / "historia.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def indeks(out: Path, w: str) -> list[dict]:
    p = out / w / "kandydaci" / "index.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def katalogi(out: Path, w: str) -> list[Path]:
    k = out / w / "kandydaci"
    return sorted(p for p in k.iterdir() if p.is_dir()) if k.exists() else []


def cal(nazwa: str):
    L = (FIX / f"{nazwa}.csv").read_text(encoding="utf-8").splitlines()
    assert L[0] == "t_s,p_abs_Pa"
    d = np.array([[float(x) for x in l.split(",")] for l in L[1:] if l.strip()])
    return d[:, 0], d[:, 1]


def seria(d: Path) -> dict:
    L = (d / "serie_gaz.csv").read_text(encoding="utf-8").splitlines()
    body = L[1:] if L[0].startswith("#") else L
    h = body[0].split(",")
    a = np.array([[float(x) for x in l.split(",")] for l in body[1:] if l.strip()])
    return {k: a[:, i] for i, k in enumerate(h)}


def kompletny(d: Path) -> bool:
    """Własna kontrola COMPLETE.json: każdy artefakt istnieje i ma zapisany skrót."""
    c = d / "COMPLETE.json"
    if not c.exists():
        return False
    art = json.loads(c.read_text(encoding="utf-8"))["artefakty"]
    return all((d / n).exists() and shaf(d / n) == s for n, s in art.items())


def wybor_niezalezny(h: list[dict]) -> dict:
    dop = [q for q in h if q["status"] == "DOPUSZCZONY" and q["kandydat_id"].startswith("C")]
    return min(dop, key=lambda q: (q["J_Pa2"], q["n"]))


# ---------- W: wzorce, wejścia, specyfikacja ----------
def test_W0_wzorce_rachunek_reczny():
    """Fixture zgodne z kontrolą ręczną ze specyfikacji (nachylenie 4 000 Pa/s, Δp 168 Pa, J(0,5) ≈ 259, cos ≈ 0,80)."""
    assert WZ["nachylenie_Pa_na_kp_s"] == pytest.approx(4000.0, rel=1e-12)
    assert WZ["cal_syn"]["dp_0_1s_bez_szumu_Pa"] == pytest.approx(168.0, rel=1e-12)
    assert WZ["cal_syn"]["J_start_0_5"] == pytest.approx(259.0, rel=0.05)
    assert WZ["czulosc"]["cos_kp_p0"] == pytest.approx(0.80, abs=0.01)
    assert abs(WZ["cal_syn"]["kp_LS"] - 0.42) <= 1e-3 and abs(WZ["cal_G"]["kp_LS"] - 1.2) <= 1e-3
    t, p = cal("cal_syn")
    assert len(t) == 150 and np.all(np.diff(t) > 0) and np.ptp(np.diff(t)) > 1e-4     # chwile nierównomierne
    s = 4000.0 * t
    assert float(np.sum(s * (p - 1e5)) / np.sum(s * s)) == pytest.approx(WZ["cal_syn"]["kp_LS"], abs=1e-12)


def test_W1_wejscia_i_specyfikacja(k071_run):
    out, r = k071_run
    assert r["rodzaj"] == "TECH" and r["stage"] == "K07"
    for rel, s in r["wejscia_sha256"].items():
        assert shaf(ROOT / rel) == s, rel
    assert {"inputs/fixture_TECH/K07_1/cal_syn.csv", "inputs/fixture_TECH/K07_1/cal_G.csv", "inputs/fixture_TECH/K07_1/rejestr_syn.json",
            "zrodla/rejestr_rodzin.json"} <= set(r["wejscia_sha256"])
    assert r["spec"]["file"] == "raporty/K07_1_specyfikacja.md" and len(r["spec"]["sha256"]) == 64
    pr = json.loads((out / "W1" / "protokol.json").read_text(encoding="utf-8"))
    assert r["env"].get("scipy") and pr["optymalizator"]["wersja_scipy"] == r["env"]["scipy"]   # krok gradientu zależy od wersji


# ---------- T21 ----------
def test_T21_W1_odzysk_kp(k071_run):
    """Wybór z historii na dysku (niezależnie), zgodny z results i freeze; |kₚ − 0,42| ≤ 0,01."""
    out, r = k071_run
    h = hist(out, "W1")
    w = wybor_niezalezny(h)
    assert w["kandydat_id"] == r["W1"]["wybrany"]["kandydat_id"]
    fr = json.loads((out / "W1" / "freeze.json").read_text(encoding="utf-8"))
    assert fr["kandydat_id"] == w["kandydat_id"] and fr["parametry"]["kp"] == w["theta"]["kp"]
    blad = abs(w["theta"]["kp"] - KP_TRUE)
    print(f"W1: kₚ = {w['theta']['kp']:.7f} ({w['kandydat_id']}), błąd {blad:.2e} (limit {LIM_KP}), k̂_LS {WZ['cal_syn']['kp_LS']:.7f}")
    assert blad <= LIM_KP
    assert abs(0.5 - KP_TRUE) > LIM_KP          # kryterium widzi wielkość: sam start nie przechodzi


def _kolumny(out: Path, w: str, nazwy: list[str], t_cal) -> np.ndarray:
    """Kolumny czułości z plików biegów S (różnice centralne), niezależnie od M16."""
    h = [q for q in hist(out, w) if q["kandydat_id"].startswith("S")]
    assert len(h) == 2 * len(nazwy) and all(q["status"] == "DOPUSZCZONY" for q in h)
    th0 = json.loads((out / w / "czulosc.json").read_text(encoding="utf-8"))["punkt"]
    kol = []
    for j, n in enumerate(nazwy):
        qp, qm = h[2 * j], h[2 * j + 1]
        dh = qp["theta"][n] - qm["theta"][n]
        assert qp["theta"][n] > th0[n] > qm["theta"][n]
        pp, pm = (np.interp(t_cal, s["t_s"], s["p_abs_Pa"]) for s in (seria(out / w / "kandydaci" / q["run_id"]) for q in (qp, qm)))
        kol.append((pp - pm) / dh)
    S = np.column_stack(kol)
    return S / np.linalg.norm(S, axis=0)


def test_T21_W2_odmowa_wspolliniowych(k071_run):
    """kₚ + f_P: rząd 1 (z plików i z czulosc.json), E_NIEIDENTYFIKOWALNE, 4 biegi S, 0 biegów strojenia, brak freeze."""
    out, r = k071_run
    t, _ = cal("cal_syn")
    sv = np.linalg.svd(_kolumny(out, "W2", ["kp", "f_P"], t), compute_uv=False)
    assert sv[1] / sv[0] <= TAU
    cz = json.loads((out / "W2" / "czulosc.json").read_text(encoding="utf-8"))
    assert cz["rzad"] == 1 and cz["decyzja"] == "ODMOWA" and cz["sigma_wzgl"][1] <= TAU
    assert [(q["a"], q["b"]) for q in cz["pary_wspolliniowe"]] == [("kp", "f_P")]
    assert r["W2"]["blad"]["kod"] == "E_NIEIDENTYFIKOWALNE"
    h = hist(out, "W2")
    assert len(h) == 4 and not [q for q in h if q["kandydat_id"].startswith("C")]
    assert len(indeks(out, "W2")) == 4 * 2 and len(katalogi(out, "W2")) == 4      # START + UKONCZONY na bieg
    assert not (out / "W2" / "freeze.json").exists()


def test_T21_W2k_kontrola_rzad_pelny(k071_run):
    """kₚ + p₀: rząd 2, σ₂/σ₁ zgodne ze wzorcem (≤1e-3 bezwzgl.) — kontrola nie odmawia zawsze."""
    out, r = k071_run
    t, _ = cal("cal_syn")
    sv = np.linalg.svd(_kolumny(out, "W2k", ["kp", "p0_abs_Pa"], t), compute_uv=False)
    wz = WZ["czulosc"]["sigma2_do_sigma1_kp_p0"]
    assert abs(sv[1] / sv[0] - wz) <= 1e-3
    cz = json.loads((out / "W2k" / "czulosc.json").read_text(encoding="utf-8"))
    assert cz["rzad"] == 2 and cz["decyzja"] == "DOPUSZCZONE" and abs(cz["sigma_wzgl"][1] - wz) <= 1e-3
    assert not r["W2k"].get("blad")


# ---------- T49 ----------
def test_T49_liczniki_i_ID(k071_run):
    """≤20 biegów; licznik menedżera = START w indeksie = katalogi = historia = nfev SciPy; ID i run_id unikalne i spójne z run.json."""
    out, r = k071_run
    h, idx, kat = hist(out, "W1"), indeks(out, "W1"), katalogi(out, "W1")
    n_start = sum(q["status"] == "START" for q in idx)
    li = r["W1"]["liczniki"]
    print(f"W1: biegi {len(h)}, START {n_start}, katalogi {len(kat)}, nfev {li['scipy_nfev']}, menedżer {li['menedzer']}")
    assert len(h) == n_start == len(kat) == li["menedzer"] == li["scipy_nfev"] == li["wywolania_celu"] <= BUDZET
    assert sum(q["status"] == "UKONCZONY" for q in idx) == n_start
    assert len({q["kandydat_id"] for q in h}) == len(h) and len({q["run_id"] for q in h}) == len(h)
    assert [q["n"] for q in h] == list(range(1, len(h) + 1))
    for q in h:
        assert q["run_id"].startswith(f"W1-{q['kandydat_id']}-")
        meta = json.loads((out / "W1" / "kandydaci" / q["run_id"] / "run.json").read_text(encoding="utf-8"))
        assert meta["konfiguracja"]["kandydat_id"] == q["kandydat_id"] and meta["konfiguracja"]["theta"] == q["theta"]
    assert not r["W1"]["odmowy"]


def test_T49_liczniki_wszystkie_warianty(k071_run):
    """W każdym wariancie (także biegi czułości S): licznik menedżera = historia = START w indeksie = katalogi; ID unikalne."""
    out, r = k071_run
    for w in ("W1", "W2", "W2k", "W3", "B", "G"):
        h = hist(out, w)
        assert r[w]["liczniki"]["menedzer"] == len(h) == sum(q["status"] == "START" for q in indeks(out, w)) == len(katalogi(out, w)), w
        assert len({q["kandydat_id"] for q in h}) == len(h) and [q["n"] for q in h] == list(range(1, len(h) + 1)), w
        assert len(h) <= r[w]["liczniki"]["budzet"], w


def test_T49_start_granice_krok(k071_run):
    """Start = karta (source.kp, M01), granice [0,1] we wszystkich wariantach z kₚ, krok gradientu 1e-4·|x| przy starcie."""
    out, r = k071_run
    kp0 = json.loads(KARTA.read_text(encoding="utf-8"))["source"]["kp"]
    pr = json.loads((out / "W1" / "protokol.json").read_text(encoding="utf-8"))
    assert pr["parametry"] == [{"nazwa": "kp", "start": kp0, "granice": [0.0, 1.0]}] and pr["budzet_biegow"] == BUDZET
    for w in ("W1", "W3", "B", "G"):
        h = hist(out, w)
        assert h[0]["theta"]["kp"] == kp0, w
        assert all(0.0 <= q["theta"]["kp"] <= 1.0 for q in h), w
    h = hist(out, "W1")
    assert sorted(abs(q["theta"]["kp"] - kp0) for q in h[1:3]) == pytest.approx([1e-4 * kp0] * 2, rel=1e-6)


def test_T49_J_tylko_z_dopuszczonych_plikow(k071_run):
    """Każde J w historii W1 = MSE z pliku serii kompletnego biegu (własny odczyt COMPLETE, CAL i interpolacja)."""
    out, r = k071_run
    t, p = cal("cal_syn")
    E = 1000.0 * 0.1
    for q in hist(out, "W1"):
        d = out / "W1" / "kandydaci" / q["run_id"]
        assert q["status"] == "DOPUSZCZONY" and kompletny(d), q["kandydat_id"]
        s = seria(d)
        J = float(np.mean((np.interp(t, s["t_s"], s["p_abs_Pa"]) - p) ** 2))
        assert q["J_Pa2"] == pytest.approx(J, rel=1e-9), q["kandydat_id"]
        assert abs(s["U_J"][-1] - s["U_J"][0] - q["theta"]["kp"] * E) <= 1e-6 * E


def test_T49_freeze_hash_i_jednokrotnosc(k071_run):
    """freeze.json: hash odtworzony niezależnie, skróty plików z dysku, protokół = protokol.json; druga próba E_ZAMROZONY bez zmiany
    pliku; inny protokół (budżet 21) → inny hash protokołu i freeze."""
    out, r = k071_run
    raw = (out / "W1" / "freeze.json").read_bytes()
    fr = json.loads(raw)
    body = {k: v for k, v in fr.items() if k != "hash_freeze"}
    assert sha(kanon(body)) == fr["hash_freeze"] == r["W1"]["freeze"]["hash_freeze"]
    pr = json.loads((out / "W1" / "protokol.json").read_text(encoding="utf-8"))
    assert fr["protokol"] == pr and fr["sha256"]["protokol"] == sha(kanon(pr))
    for k, v in fr["pliki"].items():
        p = Path(v["sciezka"]) if Path(v["sciezka"]).is_absolute() else ROOT / v["sciezka"]
        assert shaf(p) == v["sha256"], k
    assert fr["pliki"]["seria_kandydata"]["sciezka"].endswith(f"{fr['run_id']}/serie_gaz.csv")
    assert fr["sha256"]["kod_arcflash"] == r["code_sha256"] and fr["budzet_biegow"] == BUDZET and fr["biegi"] == len(hist(out, "W1"))
    F = r["F"]
    assert F["druga_proba"] == {"status": "ODMOWA", "kod": "E_ZAMROZONY"}
    assert F["sha256_freeze_przed"] == F["sha256_freeze_po"] == sha(raw)
    assert F["inny_protokol"]["sha256_protokolu"] not in (None, fr["sha256"]["protokol"])
    assert F["inny_protokol"]["hash_freeze"] not in (None, fr["hash_freeze"])
    assert F["sprawdz_freeze"]["ok"] is True


def test_T49_W3_kandydat_FAIL_nie_wygrywa(k071_run):
    """Kandydaci przy optimum z uszkodzoną serią: FAIL (skrót), bez J; wybrany dopuszczony, spoza FAIL, = argmin J dopuszczonych."""
    out, r = k071_run
    h = hist(out, "W3")
    fail = [q for q in h if q["status"] == "FAIL"]
    assert fail, "W3 nie wywołał kandydata FAIL — przypadek nic nie sprawdza"
    for q in fail:
        assert q["J_Pa2"] is None and q["kod"] == "E_PRZEBIEG" and abs(q["theta"]["kp"] - KP_TRUE) <= 0.005
        assert not kompletny(out / "W3" / "kandydaci" / q["run_id"])
    w = wybor_niezalezny(h)
    assert r["W3"]["wybrany"]["kandydat_id"] == w["kandydat_id"] not in {q["kandydat_id"] for q in fail}
    assert kompletny(out / "W3" / "kandydaci" / w["run_id"])
    assert sum(q["status"] == "START" for q in indeks(out, "W3")) == len(h) <= BUDZET


def test_T49_B_budzet(k071_run):
    """Budżet 5: dokładnie 5 biegów i katalogów, 6. odmówiony E_BUDZET bez katalogu, freeze odmówiony E_BUDZET."""
    out, r = k071_run
    h = hist(out, "B")
    assert len(h) == 5 == len(katalogi(out, "B")) == sum(q["status"] == "START" for q in indeks(out, "B"))
    assert [o["kod"] for o in r["B"]["odmowy"]] == ["E_BUDZET"] and r["B"]["odmowy"][0]["po_biegach"] == 5
    assert r["B"]["liczniki"]["wywolania_celu"] == 6
    assert r["B"]["freeze"]["kod"] == "E_BUDZET" and not (out / "B" / "freeze.json").exists()


def test_T49_G_granica(k071_run):
    """CAL kₚ = 1,2: wybrany kₚ = 1,0, żaden kandydat > 1, freeze odmówiony E_NA_GRANICY."""
    out, r = k071_run
    h = hist(out, "G")
    w = wybor_niezalezny(h)
    assert abs(w["theta"]["kp"] - 1.0) <= 1e-6 and max(q["theta"]["kp"] for q in h) <= 1.0
    assert w["J_Pa2"] == pytest.approx(WZ["cal_G"]["J_granica_1_0"], rel=1e-6)
    assert r["G"]["freeze"]["kod"] == "E_NA_GRANICY" and not (out / "G" / "freeze.json").exists()


def test_T49_D_odmowa_dostepu(k071_run):
    """E3 (TEST) i HOLD: E_DOSTEP, 0 odczytów, ODMOWA w dzienniku bramki; E2 (DEV): E_DOSTEP_ROLA; kody ≠ E_NIEIDENTYFIKOWALNE.
    Dodatkowo bramka wywołana na żywo na rejestrze projektu."""
    out, r = k071_run
    D = r["D"]
    for e in ("E3", "HOLD"):
        assert D[e]["status"] == "ODMOWA" and D[e]["kod"] == "E_DOSTEP" and D[e]["reads"] == 0, e
        assert [z["decyzja"] for z in D[e]["dziennik"]] == ["ODMOWA"] and D[e]["rola"] in ("TEST", "HOLD"), e
    assert D["E2"]["kod"] == "E_DOSTEP_ROLA" and D["E2"]["reads"] == 0
    assert {D[e]["kod"] for e in ("E3", "HOLD", "E2")}.isdisjoint({"E_NIEIDENTYFIKOWALNE", r["W2"]["blad"]["kod"]})
    from arcflash import kalibracja as M16
    for e in ("E3", "HOLD"):
        with pytest.raises(M16.KalibracjaError) as x:
            M16.wczytaj_cal(ROOT / "zrodla/rejestr_rodzin.json", FIX, e)
        assert x.value.kod == "E_DOSTEP" and x.value.szczegoly["reads"] == 0
    assert r["W1"]["cal"]["reads"] == 1 and r["W1"]["cal"]["rola"] == "CAL"


def test_T49_A_audyt_plikow(k071_run):
    """Pliki otwarte podczas W1 (poza kodem i bibliotekami) wyłącznie w katalogu przebiegu, fixture K07_1 i katalogu REF-BOX."""
    out, r = k071_run
    dozw = [out.resolve(), FIX.resolve(), KARTA.parent.resolve()]
    pl = r["A"]["pliki"]
    assert "inputs/fixture_TECH/K07_1/cal_syn.csv" in pl          # audyt widzi odczyt CAL
    assert sum(s.startswith("<przebieg>/W1/kandydaci/") for s in pl) >= 4 * len(hist(out, "W1"))   # i zapisy biegów
    obce = []
    for s in pl:
        p = (out / s[len("<przebieg>/"):] if s.startswith("<przebieg>/") else Path(s) if Path(s).is_absolute() else ROOT / s).resolve()
        if not any(p == d or d in p.parents for d in dozw):
            obce.append(s)
    assert not obce, obce


def test_obraz(k071_run):
    out, r = k071_run
    p = out / "K07_1_przebieg.png"
    assert p.is_file() and p.stat().st_size > 50_000 and not (out / "wykres_blad.txt").exists()
