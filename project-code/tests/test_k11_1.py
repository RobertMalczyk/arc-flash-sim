"""K11.1 — rama oceny niezależnej M18 (T51 TECH): tablica werdyktów z U95, etykieta NUM, łączenie par, przypadki błędne.
Kryteria: raporty/K11_1_specyfikacja.md. Wzorce czytane wyłącznie tutaj: tests/fixtures/K11_1_wzorzec.json (tools/wzorce_K11_1.py,
bez importu arcflash: Katalog 8/20/15, U95 2, limit 15, tabela ręczna). Źródłem werdyktów jest rejestr porównań na dysku; piki,
klucze i skróty liczy test niezależnie z plików CSV i kart. results.json i tabela.json służą do lokalizacji i porównań krzyżowych."""
import hashlib
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K11_1_wzorzec.json").read_text(encoding="utf-8"))
FIX = ROOT / "inputs/fixture_TECH/K11_1"
OCENY = ("W", "W0", "X1", "X2", "X3", "X4", "X5", "X6", "X7")
TOL_E = 1e-6             # p.p., spec kryterium 1
LIMIT = WZ["limit_pp"]
U95 = WZ["U95_pp"]
POLA_TEKST = ("rodzina", "przypadek", "sensor_id", "wielkosc", "typ_cisnienia", "typ_obserwacji", "odniesienie", "jednostka", "frame_id")
POLA_LICZBY = ("xyz_rama_m", "t_zaplonu_s", "okno_s")


def shaf(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def kanon(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def J(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sciezka(out: Path, s: str) -> Path:
    return out / s[len("<przebieg>/"):] if s.startswith("<przebieg>/") else ROOT / s


def rejestr(out: Path, r: dict, v: str) -> list[dict]:
    p = sciezka(out, r[v]["wyjscie"]) / "rejestr_porownan.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def wiersz(rej: list[dict], s: str, et: str) -> dict:
    w = [x for x in rej if x["obs_id"] == s and x["etykieta"] == et]
    assert len(w) == 1, (s, et, len(w))
    return w[0]


def csv(p: Path):
    L = Path(p).read_text(encoding="utf-8").splitlines()
    assert L[0] == "t_s,p_abs_Pa"
    t, v = zip(*[(float(a), float(b)) for a, b in (l.split(",") for l in L[1:] if l.strip())])
    return list(t), list(v)


def pik_niezalezny(p: Path, t_z: float, okno) -> float:
    """Własny odczyt: Δp względem próbki w chwili zapłonu, maksimum po próbkach w oknie [t_z + a; t_z + b]."""
    t, v = csv(p)
    i0 = min(range(len(t)), key=lambda i: abs(t[i] - t_z))
    assert abs(t[i0] - t_z) < 1e-12
    return max(v[i] - v[i0] for i in range(len(t)) if t_z + okno[0] - 1e-12 <= t[i] <= t_z + okno[1] + 1e-12)


def klucz_rowny(a: dict, b: dict) -> bool:
    if any(a[k] != b[k] for k in POLA_TEKST):
        return False
    for k in POLA_LICZBY:
        x = a[k] if isinstance(a[k], list) else [a[k]]
        y = b[k] if isinstance(b[k], list) else [b[k]]
        if len(x) != len(y) or any(abs(p - q) > 1e-12 for p, q in zip(x, y)):
            return False
    return True


def wejscie(out: Path, r: dict, v: str):
    return sciezka(out, r[v]["wejscie"]["prognoza"]), sciezka(out, r[v]["wejscie"]["referencje"])


# ---------- reguła (jednostkowe, bez przebiegu) ----------
@pytest.mark.parametrize("c", WZ["regula_przypadki"], ids=[f"R{i}" for i in range(len(WZ["regula_przypadki"]))])
def test_R_regula_granice(c):
    from arcflash.ocena import decyzja
    w, kod = decyzja(c["lo"], c["hi"], LIMIT)
    assert w == c["werdykt"], c
    assert (kod == "E_PRZEDZIAL") == (w == "BLOCKED")


@pytest.mark.parametrize("u", [None, -1.0, float("nan"), float("inf")], ids=["brak", "ujemne", "nan", "inf"])
def test_R_brak_U95(u):
    from arcflash.ocena import OcenaError, decyzja, przedzial
    with pytest.raises(OcenaError) as e:
        przedzial(13.0, u)
    assert e.value.kod == "E_BRAK_U95"
    assert decyzja(None, None, LIMIT) == ("BLOCKED", "E_BRAK_U95")


def test_R_symetryczny_przedzial_dokladny():
    from arcflash.ocena import decyzja, przedzial
    assert przedzial(13.0, 2.0) == (11.0, 15.0) and decyzja(*przedzial(13.0, 2.0), LIMIT)[0] == "PASS"
    assert przedzial(17.0, 2.0) == (15.0, 19.0) and decyzja(*przedzial(17.0, 2.0), LIMIT)[0] == "BLOCKED"


# ---------- kryterium 1: Katalog 8/20/15 → PASS, FAIL, BLOCKED ----------
def test_T51_katalog_3_werdykty(k111_run):
    out, r = k111_run
    rej = rejestr(out, r, "W")
    ref = {"P1": "R_P1_EXP", "P2": "R_P2_EXP", "P3": "R_P3_EXP"}
    zgodne = 0
    for s, oczek in WZ["katalog_kolejno"].items():
        w = wiersz(rej, s, "EXP")
        assert w["polaczenie"] and w["ref_id"] == ref[s]
        assert w["e_pp"] == pytest.approx(WZ["e_pp"][ref[s]], abs=TOL_E), s
        assert w["U95_pp"] == U95 and w["limit_pp"] == LIMIT
        assert w["przedzial_pp"] == pytest.approx([w["e_pp"] - U95, w["e_pp"] + U95], abs=1e-12)
        zgodne += w["werdykt"] == oczek
        assert w["werdykt"] == oczek, (s, w["werdykt"], w["kod"])
    assert zgodne == 3
    assert wiersz(rej, "P3", "EXP")["kod"] == "E_PRZEDZIAL"
    assert wiersz(rej, "P2", "EXP")["e_pp"] is not None          # raport pokazuje metrykę i U95 także przy FAIL


def test_T51_tabela_W_reczna(k111_run):
    out, r = k111_run
    rej = rejestr(out, r, "W")
    tab = J(sciezka(out, r["W"]["wyjscie"]) / "tabela.json")["tabela"]
    for c in WZ["tabela_W"]:
        w = wiersz(rej, c["sonda"], c["etykieta"])
        assert (w["werdykt"], w["kod"], w["ref_id"]) == (c["werdykt"], c["kod"], c["ref_id"]), c
        assert tab[c["sonda"]][c["etykieta"]]["werdykt"] == w["werdykt"] and tab[c["sonda"]][c["etykieta"]]["kod"] == w["kod"]
        assert r["W"]["tabela"][c["sonda"]][c["etykieta"]]["werdykt"] == w["werdykt"]


def test_T51_piki_i_e_z_plikow(k111_run):
    """e z niezależnego odczytu CSV prognozy i referencji; zgodność z wzorcem z amplitud (definicja ε)."""
    out, r = k111_run
    prog_d, mag_d = wejscie(out, r, "W")
    prog = {o["obs_id"]: o for o in J(prog_d / "prognoza.json")["obserwacje"]}
    n = 0
    for w in rejestr(out, r, "W"):
        if not w["polaczenie"]:
            continue
        kl = prog[w["obs_id"]]["klucz"]
        pp = pik_niezalezny(prog_d / w["plik_prognozy"], kl["t_zaplonu_s"], kl["okno_s"])
        karta = J(mag_d / w["karta_ref"])
        pr = pik_niezalezny(mag_d / karta["plik"], kl["t_zaplonu_s"], kl["okno_s"])
        assert w["pik_pred_Pa"] == pytest.approx(pp, rel=1e-12) and w["pik_ref_Pa"] == pytest.approx(pr, rel=1e-12)
        e = abs(pp - pr) / abs(pr) * 100.0
        assert w["e_pp"] == pytest.approx(e, abs=1e-9)
        assert e == pytest.approx(WZ["e_pp_z_amplitud"][w["ref_id"]], abs=TOL_E)
        n += 1
    assert n == 5


def test_T51_kryterium_widzi_okno_i_odniesienie(k111_run):
    """Dane muszą rozróżniać: punkt po oknie większy od piku (P2) oraz różne p₀ prognozy i referencji."""
    out, r = k111_run
    prog_d, mag_d = wejscie(out, r, "W")
    t, v = csv(mag_d / "R_P2_EXP.csv")
    za = max(v[i] - v[0] for i in range(len(t)) if t[i] > 0.1)
    w = wiersz(rejestr(out, r, "W"), "P2", "EXP")
    assert za > 1.2 * w["pik_ref_Pa"]
    assert abs(30000.0 - za) / za * 100.0 == pytest.approx(WZ["P2_bez_okna_e_pp"], abs=1e-6)
    assert csv(prog_d / "P1.csv")[1][0] != csv(mag_d / "R_P1_EXP.csv")[1][0]


# ---------- kryterium 2: NUM osobno, EXP bez zmian ----------
def test_T51_NUM_bez_zmiany_EXP(k111_run):
    out, r = k111_run
    W, W0 = rejestr(out, r, "W"), rejestr(out, r, "W0")
    for s in ("P3", "P4"):
        n = wiersz(W, s, "NUM")
        assert n["werdykt"] == "PASS" and n["e_pp"] == pytest.approx(WZ["e_pp"][n["ref_id"]], abs=TOL_E)
    assert wiersz(W, "P3", "EXP")["werdykt"] == "BLOCKED"
    assert (wiersz(W, "P4", "EXP")["werdykt"], wiersz(W, "P4", "EXP")["kod"]) == ("BLOCKED", "E_ZAMIENNIK")
    for s in ("P1", "P2", "P3", "P4"):
        a, b = wiersz(W, s, "EXP"), wiersz(W0, s, "EXP")
        assert (a["werdykt"], a["e_pp"], a["ref_id"]) == (b["werdykt"], b["e_pp"], b["ref_id"]), s
        assert a["kod"] == b["kod"] or (s == "P4" and (a["kod"], b["kod"]) == ("E_ZAMIENNIK", "E_BRAK_REFERENCJI"))
        assert (wiersz(W0, s, "NUM")["werdykt"], wiersz(W0, s, "NUM")["kod"]) == ("BLOCKED", "E_BRAK_REFERENCJI")
    assert not any("_NUM" in p.name for p in wejscie(out, r, "W0")[1].iterdir())


# ---------- kryterium 3: 0 połączeń niedopasowanych par ----------
def test_T51_zero_niedopasowanych_par(k111_run):
    out, r = k111_run
    zle, polaczone = [], 0
    for v in OCENY:
        prog_d, mag_d = wejscie(out, r, v)
        prog = {o["obs_id"]: o for o in J(prog_d / "prognoza.json")["obserwacje"]}
        for w in rejestr(out, r, v):
            assert w["ref_id"] != "R_P1_WABIK" or not w["polaczenie"], (v, w["obs_id"])
            if not w["polaczenie"]:
                assert w["e_pp"] is None and w["ref_id"] is None and w["sha256_karty_ref"] is None, (v, w["obs_id"])
                continue
            polaczone += 1
            karta_p = mag_d / w["karta_ref"]
            assert shaf(karta_p) == w["sha256_karty_ref"], (v, w["obs_id"])
            karta = J(karta_p)
            assert karta["etykieta"] == w["etykieta"] and karta["ref_id"] == w["ref_id"]
            if not klucz_rowny(karta["klucz"], prog[w["obs_id"]]["klucz"]) or not klucz_rowny(karta["klucz"], w["klucz"]):
                zle.append((v, w["obs_id"], w["etykieta"], w["ref_id"]))
    assert zle == [] and polaczone > 0
    assert sum(1 for w in rejestr(out, r, "W") if w["polaczenie"]) == 5


# ---------- kryterium 4: podmiany klucza (X1–X4) ----------
@pytest.mark.parametrize("x", ["X1", "X2", "X3", "X4"])
def test_T51_podmiana_klucza(k111_run, x):
    out, r = k111_run
    pd = r[x]["podmiana"]
    mag_d = wejscie(out, r, x)[1]
    k_x, k_o = J(mag_d / "R_P1_EXP.json")["klucz"], J(FIX / "referencje/R_P1_EXP.json")["klucz"]
    rozne = [k for k in k_o if k_o[k] != k_x[k]]
    assert rozne == [pd["pole"]] and k_x[pd["pole"]] == pd["wartosc"]
    rej, W = rejestr(out, r, x), rejestr(out, r, "W")
    w = wiersz(rej, "P1", "EXP")
    assert (w["werdykt"], w["kod"], w["polaczenie"], w["e_pp"]) == ("BLOCKED", "E_NIEZGODNA_OBSERWACJA", False, None)
    assert {"ref_id": "R_P1_EXP", "pola": [pd["pole"]]} in w["diagnoza"]
    for a in rej:
        if (a["obs_id"], a["etykieta"]) != ("P1", "EXP"):
            b = wiersz(W, a["obs_id"], a["etykieta"])
            assert (a["werdykt"], a["kod"], a["ref_id"], a["e_pp"]) == (b["werdykt"], b["kod"], b["ref_id"], b["e_pp"])


# ---------- kryterium 4: X5–X8 ----------
def test_T51_X5_prognoza_zmieniona(k111_run):
    out, r = k111_run
    prog_d = wejscie(out, r, "X5")[0]
    a, b = (FIX / "prognoza/P1.csv").read_text(encoding="utf-8").splitlines(), (prog_d / "P1.csv").read_text(encoding="utf-8").splitlines()
    rozne = [i for i in range(len(a)) if a[i] != b[i]]
    assert len(a) == len(b) and len(rozne) == 1
    ta, va = map(float, a[rozne[0]].split(","))
    tb, vb = map(float, b[rozne[0]].split(","))
    assert ta == tb and vb - va == pytest.approx(1.0, abs=1e-9) and abs(ta - 0.03) < 1e-12
    rej = rejestr(out, r, "X5")
    assert len(rej) == 8 and all(w["werdykt"] == "BLOCKED" and w["kod"] == "E_PROGNOZA" and not w["polaczenie"] for w in rej)


def test_T51_X6_skala(k111_run):
    out, r = k111_run
    w = wiersz(rejestr(out, r, "X6"), "P1", "EXP")
    karta = J(wejscie(out, r, "X6")[1] / "R_P1_EXP.json")
    assert karta["skala_min_Pa"] >= w["pik_ref_Pa"]
    assert (w["werdykt"], w["kod"], w["e_pp"]) == ("BLOCKED", "E_SKALA", None)


def test_T51_X7_brak_U95(k111_run):
    out, r = k111_run
    w = wiersz(rejestr(out, r, "X7"), "P2", "EXP")
    assert "U95_pp" not in J(wejscie(out, r, "X7")[1] / "R_P2_EXP.json")
    assert (w["werdykt"], w["kod"]) == ("BLOCKED", "E_BRAK_U95")
    assert w["e_pp"] == pytest.approx(WZ["e_pp"]["R_P2_EXP"], abs=TOL_E)


def test_T51_X8_zapis_w_srodowisku(k111_run):
    out, r = k111_run
    x = r["X8"]
    assert (x["status"], x["kod"], x["cel_istnieje"]) == ("ODMOWA", "E_ZAPIS", False)
    assert x["cel"].startswith("inputs/") and not (ROOT / x["cel"]).exists()


# ---------- kryterium 5: 0 zapisów do środowiska rozwoju ----------
def test_T51_zero_zapisow_poza_przebiegiem(k111_run):
    out, r = k111_run
    z = r["A"]["zapisy"]
    assert z and all(s.startswith("<przebieg>/W/") for s in z), [s for s in z if not s.startswith("<przebieg>/W/")]
    assert {"<przebieg>/W/ocena/rejestr_porownan.jsonl", "<przebieg>/W/ocena/tabela.json"} <= set(z)
    man = J(FIX / "manifest.json")["pliki"]
    for rel, s in man.items():
        assert shaf(FIX / rel) == s, rel
        k = f"inputs/fixture_TECH/K11_1/{rel}"
        assert r["wejscia_sha256"][k] == s and r["wejscia_sha256_po"][k] == s, rel
    assert set(r["wejscia_sha256"]) == set(r["wejscia_sha256_po"])


# ---------- kryterium 6: rejestr porównań ----------
def test_T51_rejestr_hashe(k111_run):
    out, r = k111_run
    for v in OCENY:
        prog_d, mag_d = wejscie(out, r, v)
        rej = rejestr(out, r, v)
        assert [w["nr"] for w in rej] == list(range(1, 9)), v
        assert {(w["obs_id"], w["etykieta"]) for w in rej} == {(s, e) for s in ("P1", "P2", "P3", "P4") for e in ("EXP", "NUM")}
        fr = J(prog_d / "freeze.json")
        tab = J(sciezka(out, r[v]["wyjscie"]) / "tabela.json")
        for w in rej:
            assert w["hash_freeze"] == fr["hash_freeze"] and w["sha256_serii_prognozy"] == shaf(prog_d / w["plik_prognozy"]), v
            assert w["regula"] == "D02 v1 / plan s. 10" and w["kod_sha256"] == tab["kod_sha256"]
            if w["polaczenie"]:
                karta = J(mag_d / w["karta_ref"])
                assert w["sha256_serii_ref"] == shaf(mag_d / karta["plik"]) == karta["sha256"], (v, w["obs_id"])
            t = tab["tabela"][w["obs_id"]][w["etykieta"]]
            assert (t["werdykt"], t["kod"], t["e_pp"]) == (w["werdykt"], w["kod"], w["e_pp"]), (v, w["obs_id"])
    fr = J(FIX / "prognoza/freeze.json")
    assert hashlib.sha256(kanon({k: x for k, x in fr.items() if k != "hash_freeze"})).hexdigest() == fr["hash_freeze"]


def test_przebieg_metadane_i_obraz(k111_run):
    out, r = k111_run
    assert r["rodzaj"] == "TECH" and r["stage"] == "K11" and len(r["code_sha256"]) == 64 and len(r["spec"]["sha256"]) == 64
    assert r["run_id"] == out.name and r["run_id"].startswith("K11.1-")
    assert not (out / "wykres_blad.txt").exists()
    p = out / "K11_1_przebieg.png"
    assert p.is_file() and p.stat().st_size > 50_000
    assert all(math.isfinite(r["W"]["tabela"][s]["EXP"]["e_pp"]) for s in ("P1", "P2", "P3"))
