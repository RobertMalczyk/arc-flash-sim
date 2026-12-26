"""K03.4 — T35 (diagnoza T05/T33): moc i energia łuku Li E1/E2 z kanałów K01.7. Kryteria: raporty/K03_4_specyfikacja.md (K1–K9).
Odczyt niezależny: test czyta kopie CSV z przebiegu, sam buduje funkcję ścieżki (pętla po odcinkach) i całkuje trapezami
(każdy odcinek podziału na 50 części); stałe (27 488 J, 10%, U₀, h) wpisane z tekstu spec./PDF, nie z results.
Brak przebiegu źródłowego K01.7 → pytest.fail. Spec. = SHA256 z rejestru pracy sprzed przebiegu."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from tests.test_k01_8 import sr_pokrycia

ROOT = Path(__file__).resolve().parents[1]
SPEC_REL = "raporty/K03_4_specyfikacja.md"
PDF_REL = "inputs/energies-10-00294.pdf"
PDF_SHA = "449d7ae126071b2b308be1c6c9c0600018668b71bd3bf1d1dddd58de064460a1"
K017 = "runs/K01.7-20261211T080952-2edb5ae8"
H = 1e-5
E_REF, PROG = 27488.0, 0.10
U0 = {"E1": 6000.0, "E2": 4350.0}                       # s. 10: „charging voltages are 4.35 and 6 kV”
ROLA = {"E1": "CAL", "E2": "DEV"}
KAN = {"E1": ("LI-E1-u", "LI-E1-i"), "E2": ("LI-E2-u", "LI-E2-i")}
KANALY = ["LI-E1-u", "LI-E1-i", "LI-E2-u", "LI-E2-i", "LI-E1-P"]
N_POD = 50
TOL = 1e-4


# ---------- własna funkcja ścieżki i kwadratura ----------
def wczytaj(p):
    rows = Path(p).read_text(encoding="utf-8").splitlines()[1:]
    d = np.array([[float(x) for x in r.split(",")] for r in rows if r.strip()])
    return d[:, 0], d[:, 1]


def odc(t, y):
    """Lista odcinków (lo, hi, y(lo), y(hi)) z pominięciem krawędzi pionowych."""
    out = []
    for k in range(len(t) - 1):
        if t[k + 1] == t[k]:
            continue
        if t[k + 1] > t[k]:
            out.append((t[k], t[k + 1], y[k], y[k + 1]))
        else:
            out.append((t[k + 1], t[k], y[k + 1], y[k]))
    return np.array(out)


def f_pkt(S, x):
    """u*(x): średnia odcinków zawierających x (domknięte) — dla węzłów serii."""
    lo, hi, y0, y1 = S.T
    out = np.empty(len(x))
    for k, xx in enumerate(x):
        m = (lo <= xx) & (hi >= xx)
        assert m.any(), f"brak danych w {xx}"
        out[k] = np.mean(y0[m] + (y1[m] - y0[m]) * (xx - lo[m]) / (hi[m] - lo[m]))
    return out


def calka_test(sciezki, a, b, wyklucz=(), tylko=None, f=None):
    """Trapezy: każdy odcinek podziału (wierzchołki + granice przedziałów) na N_POD części; przejścia pokrywające cały odcinek."""
    pts = {a, b}
    for S in sciezki:
        pts |= {float(x) for x in np.concatenate([S[:, 0], S[:, 1]]) if a < x < b}
    for g0, g1 in list(wyklucz) + list(tylko or []):
        pts |= {float(g) for g in (g0, g1) if a < g < b}
    pts = sorted(pts)
    E = 0.0
    for x0, x1 in zip(pts[:-1], pts[1:]):
        m = 0.5 * (x0 + x1)
        if any(g0 < m < g1 for g0, g1 in wyklucz):
            continue
        if tylko is not None and not any(g0 < m < g1 for g0, g1 in tylko):
            continue
        xs = np.linspace(x0, x1, N_POD + 1)
        vals = []
        for S in sciezki:
            lo, hi, y0, y1 = S.T
            c = (lo <= x0) & (hi >= x1)
            assert c.any(), f"brak przejścia na [{x0}, {x1}]"
            vals.append(np.mean(y0[c][None, :] + (y1[c] - y0[c])[None, :] * (xs[:, None] - lo[c][None, :]) / (hi[c] - lo[c])[None, :], axis=1))
        p = f(*vals) if f else np.prod(vals, axis=0)
        E += float(np.sum(0.5 * (p[1:] + p[:-1]) * np.diff(xs)))
    return E


def shaf(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def zamrozone() -> dict:
    sha = {}
    for ln in (ROOT / "rejestr/praca_ai.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            e = json.loads(ln)
            if e.get("zadanie") == "K03.4" and "sha256" in e:
                sha.update(e["sha256"])
    return sha


# ---------- fikstury ----------
@pytest.fixture(scope="module")
def run(k034_run):
    out, r = k034_run
    assert r.get("blad") is None, r.get("blad")
    return out, r


@pytest.fixture(scope="module")
def dane(run):
    out, r = run
    w = out / "wejscia"
    d = {f"{k}_{m}": wczytaj(w / f"{k}_{m}.csv") for k in KANALY for m in ("A", "B")}
    k17 = json.loads((w / "K01.7_results.json").read_text(encoding="utf-8"))
    return d, k17


def okno_T(d, n):
    u, i = KAN[n]
    return np.floor(min(d[f"{k}_{m}"][0].max() for k in (u, i) for m in ("A", "B")) / H + 1e-9) * H


def E_wlasne(dane, n):
    d, _ = dane
    u, i = KAN[n]
    T = okno_T(d, n)
    return calka_test([odc(*d[f"{u}_A"]), odc(*d[f"{i}_A"])], 0.0, T), T


# ---------- testy ----------
def test_W_srodowisko_higiena(run):
    out, r = run
    assert r["env"]["pymupdf"] == "1.27.2.3" and r["env"]["numpy"] and r["env"]["scipy"] and r["env"]["matplotlib"]
    zam = zamrozone()
    assert r["spec"]["sha256"] == shaf(ROOT / SPEC_REL) == zam[SPEC_REL], "spec. inna niż zarejestrowana przed przebiegiem"
    assert r["wejscia_sha256"] == r["wejscia_sha256_po"] and r["wejscia_sha256"][PDF_REL] == PDF_SHA
    assert r["audyt_otwarc"]["pod_tests"] == [] and PDF_REL in r["audyt_otwarc"]["pliki"]
    assert r["kontrole"]["K9"]["status"] == "PASS"
    from PIL import Image
    p = out / "K03_4_moc.png"
    assert p.is_file() and Image.open(p).size[0] >= 1200, "brak obrazu"


def test_K1_wejscia_kopie_i_zrodlo(run):
    out, r = run
    src = ROOT / K017
    if not (src / "results.json").is_file():
        pytest.fail(f"brak przebiegu źródłowego {K017}")
    k17 = json.loads((src / "results.json").read_text(encoding="utf-8"))
    assert shaf(out / "wejscia/K01.7_results.json") == shaf(src / "results.json") == r["wejscia_sha256"][f"{K017}/results.json"]
    for k in KANALY:
        for m in ("A", "B"):
            c, o = out / "wejscia" / f"{k}_{m}.csv", src / "kanaly" / f"{k}_{m}.csv"
            assert shaf(c) == shaf(o) == k17["kanaly"][k]["pliki"][m]["sha256"], f"kopia {k}_{m} niezgodna ze źródłem"
            assert k17["kanaly"][k]["status"] == "przyjety"
    idx = [json.loads(x) for x in (ROOT / "runs/INDEX.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    st = [d["status"] for d in idx if d["run_id"] == src.name]
    assert st and st[-1].startswith("ODEBRANY"), st
    assert k17["kontrole"]["C2 LI-9b"]["status"] == k17["kontrole"]["C2 LI-9c"]["status"] == "PASS"
    assert r["kontrole"]["K1"]["status"] == "PASS"


def test_K2_cytaty_i_referencja_E2(run):
    out, r = run
    import fitz
    doc = fitz.open(ROOT / PDF_REL)
    tx = {i + 1: re.sub(r"\s+", " ", doc[i].get_text()) for i in range(doc.page_count)}
    doc.close()
    assert "The arc energy is about 27.488 kJ" in tx[12]
    assert "charging voltages are 4.35 and 6 kV (g = 10 cm)" in tx[10]
    for s, c in ((11, "5.982 kJ"), (12, "33.326 kJ"), (8, "at different arc energy values are shown in Figure 9")):
        assert c in tx[s], (s, c)
    assert "kJ" not in tx[9]
    k2 = r["kontrole"]["K2"]
    assert k2["status"] == "PASS" and k2["E1_ref_J"] == E_REF and k2["E2_ref"]["wartosc_J"] is None
    for c in k2["cytaty"].values():
        assert c["tekst"] in tx[c["strona"]], c


def test_K3_energia_E1(run, dane):
    out, r = run
    E, T = E_wlasne(dane, "E1")
    s = r["strzaly"]["E1"]
    assert s["okno_s"] == [0.0, pytest.approx(T, abs=1e-12)], (s["okno_s"], T)
    assert abs(s["E_dol_J"] - E) <= TOL * E, (s["E_dol_J"], E)
    k3 = r["kontrole"]["K3"]
    e = (E - E_REF) / E_REF
    assert k3["E_ref_J"] == E_REF and k3["prog"] == PROG and abs(k3["e_wzgl"] - e) <= TOL
    assert k3["status"] == ("PASS" if abs(e) <= PROG else "FAIL"), (k3["status"], e)
    assert r["status_kontroli_przebiegu"] == ("PASS" if abs(e) <= PROG else "FAIL")


def _warunek(S_i, ti, yi, przedzialy, q):
    ok = True
    for a, b in przedzialy:
        s = [f_pkt(S_i, [a])[0]] + [y for t_, y in zip(ti, yi) if a < t_ < b] + [f_pkt(S_i, [b])[0]]
        ok &= min(s) >= -q and all(y1 - y0 >= -q for y0, y1 in zip(s[:-1], s[1:]))
    return ok


@pytest.mark.parametrize("n", ["E1", "E2"])
def test_K4_uciecie(run, dane, n):
    out, r = run
    d, k17 = dane
    u, i = KAN[n]
    s = r["strzaly"][n]
    T = okno_T(d, n)
    pu = k17["kanaly"][u]["przedzialy_uciete"]["A"]
    uc = [[max(0.0, a), min(T, b)] for a, b, *_ in pu if min(T, b) > max(0.0, a)]
    assert s["uciecie"]["przedzialy_A_w_oknie_s"] == uc and s["uciecie"]["U0_V"] == U0[n]
    Si = odc(*d[f"{i}_A"])
    q = k17["kanaly"][i]["kwant"]["y"]["q_SI"]
    war = _warunek(Si, *d[f"{i}_A"], uc, q)
    assert s["uciecie"]["warunek_pradu"]["spelniony"] == war
    if not war:
        assert s["E_gor_J"] is None and s["uciecie"]["E_gor_powod_braku"]
        return
    Su = odc(*d[f"{u}_A"])
    dE = calka_test([Su, Si], 0.0, T, tylko=uc, f=lambda uu, ii: U0[n] * np.maximum(ii, 0.0) - uu * ii)
    E, _ = E_wlasne(dane, n)
    assert dE > 0 and abs(s["E_gor_J"] - (E + dE)) <= TOL * (E + dE), (s["E_gor_J"], E + dE)
    if n == "E1":
        k3 = r["kontrole"]["K3"]
        ud = r["strzaly"]["E1"]["digitalizacja"]["u_dig_J"]
        assert k3["ref_w_przedziale"] == bool(E - ud <= E_REF <= E + dE + ud)


@pytest.mark.parametrize("n", ["E1", "E2"])
def test_K5_digitalizacja(run, dane, n):
    out, r = run
    d, k17 = dane
    u, i = KAN[n]
    T = okno_T(d, n)
    vu, vi = k17["kanaly"][u], k17["kanaly"][i]
    wyk = [g[:2] for g in vu["luki_B_s"] + vi["luki_B_s"] + vu["przedzialy_uciete"]["A"] + vu["przedzialy_uciete"]["B"]]
    g = r["strzaly"][n]["digitalizacja"]
    assert g["wykluczenia_s"] == wyk, "D_wsp: wyłączenia ≠ luki B napięcia i prądu ∪ przedziały ucięcia A i B napięcia"
    EA =calka_test([odc(*d[f"{u}_A"]), odc(*d[f"{i}_A"])], 0.0, T, wyklucz=wyk)
    EB = calka_test([odc(*d[f"{u}_B"]), odc(*d[f"{i}_B"])], 0.0, T, wyklucz=wyk)
    assert abs(g["E_A_wsp_J"] - EA) <= TOL * EA and abs(g["E_B_wsp_J"] - EB) <= TOL * EB, (g, EA, EB)
    dl = abs(EA - EB) / EA
    assert abs(g["delta_wzgl"] - dl) <= 0.05 * dl + 1e-5, (g["delta_wzgl"], dl)
    E = r["strzaly"][n]["E_dol_J"]
    assert abs(g["u_dig_J"] - g["delta_wzgl"] * E) <= 1e-9 * E
    sk = json.loads((out / "skladniki_U95_energii.json").read_text(encoding="utf-8"))[n]
    assert sk["digitalizacja"]["delta_wzgl"] == g["delta_wzgl"] and sk["uciecie"]["E_dol_J"] == E


def test_K6_rys13(run, dane):
    out, r = run
    d, k17 = dane
    _, T = E_wlasne(dane, "E1")
    S13 = odc(*d["LI-E1-P_A"])
    E13 = calka_test([S13], 0.0, T)
    r13 = r["rys13"]
    assert r13["okno_s"] == [0.0, pytest.approx(T, abs=1e-12)] and abs(r13["E13_dol_J"] - E13) <= TOL * E13
    Su, Si = odc(*d["LI-E1-u_A"]), odc(*d["LI-E1-i_A"])
    tA, yA = d["LI-E1-P_A"]
    assert len(r13["okna"]) == 13
    for k, o in enumerate(r13["okna"]):
        a, b = (k * 5e-3, (k + 1) * 5e-3) if k < 12 else (60e-3, T)
        p9 = calka_test([Su, Si], a, b) / (b - a)
        p13 = sr_pokrycia(tA, yA, a, b)
        assert o["okno_s"] == [a, pytest.approx(b, abs=1e-12)], (k, o["okno_s"])
        assert abs(o["P_9c_W"] - p9) <= TOL * abs(p9) + 1.0 and abs(o["P_13_W"] - p13) <= 1e-6 * abs(p13) + 1e-6, (k, o, p9, p13)
    E1 = r["strzaly"]["E1"]["E_dol_J"]
    we = r13["wejscie_energii"]
    assert abs(we["e13"] - (E1 - E13) / E13) <= TOL and we["E1_J"] == E1
    sk = json.loads((out / "skladniki_U95_energii.json").read_text(encoding="utf-8"))["E1"]["wejscie_energii"]
    assert sk["ref_J"] == E_REF and abs(sk["roznica_ref_J"] - (E1 - E_REF)) <= 1e-6 and sk["e13"] == we["e13"]


def test_K7_E2(run, dane):
    out, r = run
    E, T = E_wlasne(dane, "E2")
    s = r["strzaly"]["E2"]
    assert s["okno_s"] == [0.0, pytest.approx(T, abs=1e-12)] and abs(s["E_dol_J"] - E) <= TOL * E, (s["E_dol_J"], E)
    assert s["rysunek"] == "9b" and s["kanaly"] == {"u": "LI-E2-u", "i": "LI-E2-i"}
    assert r["kontrole"]["K7"]["referencja"] == "brak"
    sk = json.loads((out / "skladniki_U95_energii.json").read_text(encoding="utf-8"))["E2"]
    assert sk["wejscie_energii"]["status"].startswith("bez referencji")


@pytest.mark.parametrize("n", ["E1", "E2"])
def test_K8_replay(run, dane, n):
    out, r = run
    d, _ = dane
    u, i = KAN[n]
    T = okno_T(d, n)
    t, P = wczytaj(out / f"moc_LI-{n}.csv")
    k = np.arange(t.size)
    assert t[0] == 0.0 and np.max(np.abs(t - k * H)) <= 1e-12 and abs(t[-1] - T) <= 1e-12, "siatka serii ≠ k·h na [0; T]"
    sel = np.linspace(0, t.size - 1, 400).astype(int)
    Pw = f_pkt(odc(*d[f"{u}_A"]), t[sel]) * f_pkt(odc(*d[f"{i}_A"]), t[sel])
    assert np.max(np.abs(P[sel] - Pw)) <= 1e-9 * np.max(np.abs(Pw)), "P serii ≠ u*·i* w węzłach"
    m = json.loads((out / f"moc_LI-{n}.json").read_text(encoding="utf-8"))
    Et = float(np.sum(0.5 * (P[1:] + P[:-1]) * np.diff(t)))
    assert abs(m["E_J"] - Et) <= 1e-9 * Et, (m["E_J"], Et)
    E, _ = E_wlasne(dane, n)
    assert abs(Et - E) <= 0.005 * E
    assert m["schemat"] == "M07-moc-v1" and m["tryb"] == "Replay" and m["port"] == f"LI2017/{n}/luk" and m["luki_s"] == []
    assert m["jakosc"] == "ok" and m["okno_s"] == [0.0, pytest.approx(T, abs=1e-12)] and m["konwencja"] == "odbiornikowa, P>0 do łuku"
    j = json.loads((out / "wejscie_P5" / f"P_LI-{n}.json").read_text(encoding="utf-8"))
    p = j["pochodzenie"]
    assert p["sha256_pdf"] == PDF_SHA and p["rola"] == ROLA[n] and p["strzal"] == n and "bez powiernika" in p["etykieta"]
    assert p["charakter"].startswith("pomiar") and p["E_dol_J"] == r["strzaly"][n]["E_dol_J"] and p["U0_V"] == U0[n]
    for kk in (u, i):
        for mm in ("A", "B"):
            assert p["kanaly"][kk][mm]["sha256"] == shaf(out / "wejscia" / f"{kk}_{mm}.csv"), (kk, mm)
    from arcflash import luk
    rek = dict(m)
    rek["t_s"], rek["P_W"] = t.tolist(), P.tolist()
    luk.sprawdz_schemat(rek)
    assert r["kontrole"]["K8"]["rekordy"][n]["kontrola_bilansu"] == "zgodny"


def test_T_wzorzec_analityczny():
    """Spec. TECH (a)–(c): kod arcflash na łamanych o znanej całce (rachunek sprawdzony skryptem sympy)."""
    from arcflash import k03_4 as K
    s, c = K.odcinki([0, 1, 1, 2], [0, 1, 3, 3]), K.odcinki([0, 2], [2, 2])
    assert abs(K.calka([s, c], 0.0, 2.0) - 7.0) <= 1e-12
    s, c = K.odcinki([0, 2, 1, 2], [0, 2, 2, 4]), K.odcinki([0, 2], [1, 1])
    assert abs(K.calka([s, c], 0.0, 2.0) - 8.0 / 3.0) <= 1e-12
    u, i = K.odcinki([0, 1, 2, 3], [0, 0, 1, 1]), K.odcinki([0, 3], [0, 3])
    dol = K.calka([u, i], 0.0, 3.0)
    gor = dol + K.calka([u, i], 0.0, 3.0, tylko=[[1.0, 2.0]], fun=lambda uu, ii: 10.0 * np.maximum(ii, 0.0) - uu * ii)
    assert abs(dol - 10.0 / 3.0) <= 1e-12 and abs(gor - 17.5) <= 1e-12
    ti, yi = np.array([0.0, 1.5, 3.0]), np.array([3.0, 1.0, 0.0])
    assert not K.warunek_pradu(K.odcinki(ti, yi), ti, yi, [[1.0, 2.0]], 0.1)["spelniony"]
    ti, yi = np.array([0.0, 3.0]), np.array([0.0, 3.0])
    assert K.warunek_pradu(K.odcinki(ti, yi), ti, yi, [[1.0, 2.0]], 0.1)["spelniony"]


def test_T_okno_od_zera(tmp_path):
    """Spec. uzupełnienie 1, TECH (d): energia przed zerem osi nie wchodzi do E (warstwa definicji okna; na Li Q2 równoważna)."""
    from arcflash import k03_4 as K
    kan = {}
    for k, y in (("LI-E1-u", 100.0), ("LI-E1-i", 10.0)):
        for m in ("A", "B"):
            p = tmp_path / f"{k}_{m}.csv"
            p.write_text("t_s,y\n" + "".join(f"{t!r},{y!r}\n" for t in (-2e-3, 0.0, 5e-3, 10e-3)), encoding="utf-8")
            kan[(k, m)] = p
    k17 = {"kanaly": {"LI-E1-u": {"strzal": {"napiecie_ladowania_kV": 6.0}, "przedzialy_uciete": {"A": [], "B": []},
                                  "wartosc_graniczna_SI": {"gora": 400.0}, "luki_B_s": []},
                      "LI-E1-i": {"kwant": {"y": {"q_SI": 1.0}}, "luki_B_s": []}}}
    st = K.strzal("E1", kan, k17)
    assert st["okno_s"] == [0.0, pytest.approx(0.01, abs=1e-15)], st["okno_s"]
    assert abs(st["E_dol_J"] - 10.0) <= 1e-9 and abs(st["E_gor_J"] - 10.0) <= 1e-9, (st["E_dol_J"], st["E_gor_J"])
    t, P = st["_seria"]
    assert t[0] == 0.0 and np.all(np.abs(P - 1000.0) <= 1e-9)
