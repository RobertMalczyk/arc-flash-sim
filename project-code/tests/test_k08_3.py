"""K08.3 — rekord mocy E3 (Tanaka 2008, rys. 2) i reguła strefy R-E3-4 (T35).
Kryteria: raporty/K08_3_specyfikacja.md (K1–K11, X1–X5, TECH §12, Uzupełnienie 1). Odczyt niezależny: test sam liczy skrót kanoniczny
manifestu i SHA ścieżki predykcji, wyodrębnia obraz xref z PDF, przelicza kalibracje MNK z par, odległości A–B z CSV, zera prądu,
całki (trapezy z podpodziałem), rekord Replay i regułę strefy wzorem zamkniętym. Zakaz ΔPRE: test nie czyta wierszy obrazu ≥ zakazu.
Brak źródła → pytest.fail."""
import copy
import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC_REL = "raporty/K08_3_specyfikacja.md"
KARTA_REL = "inputs/przypadki/TANAKA-E3/rys2_karta.json"
WYC_REL = "zrodla/Tanaka2008_wyciag_P10.json"
KARTA_E3_REL = "inputs/przypadki/TANAKA-E3/karta.json"
MAN_REL = "runs/ZAMROZENIE-E3-20261214T065508-035d5a14/zamrozenie_E3.json"
MAN_HASH = "e58d01282e02a6226b1161532912abd6a8e1f5096be33f8ca83675dd5c9f7ea4"   # K08.2
PDF_REL, PDF_SHA = "inputs/S07/ieejpes-128-12-1561.pdf", "ac94110904d05551e179b81b46aea214afcea7ce0228d649b53c813029252f74"
KP_CAL = 0.5329397750805427
ZAKAZ_PX = 990                                   # spec. §2
KANALY = {"TANAKA-E3-u": ("napiecie", 1e3), "TANAKA-E3-i": ("prad", 1e3), "TANAKA-E3-P": ("moc", 1e6), "TANAKA-E3-ENG": ("energia", 1e3)}
PROG_MAX, PROG_P95, PROG_K7, PROG_ZEGAR = 2.5, 1.0, 0.10, 1e-3
MARG = 5.0
H = 1e-5
BOKI = (0.10, 0.20, 0.25, 0.27, 0.30, 0.35, 0.40, 0.45, 0.50)
X_KODY = {"X1": "E_ZAKAZ_PRE", "X2": "E_BRAK_JEDNOSTKI", "X3": "E_ZAMIENIONE_OSIE", "X4": "E_KALIBRACJA", "X5": "E_POZA_RAMKA"}


def zrodlo(rel: str) -> Path:
    p = ROOT / rel
    if not p.exists():
        pytest.fail(f"brak pliku źródłowego {rel}")
    return p


def shaf(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def kanon(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def wczytaj(p: Path):
    rows = Path(p).read_text(encoding="utf-8").splitlines()
    d = np.array([[float(x) for x in r.split(",")] for r in rows[1:] if r.strip()])
    return rows[0], d[:, 0], d[:, 1]


def karta() -> dict:
    return json.loads(zrodlo(KARTA_REL).read_text(encoding="utf-8"))


def panel(k: str) -> dict:
    return next(p for p in karta()["panele"] if p["kanal_id"] == k)


@pytest.fixture(scope="module")
def R(k083_run):
    return k083_run


@pytest.fixture(scope="module")
def kan(R):
    out, r = R
    d = {}
    for k in KANALY:
        for m in ("A", "B"):
            p = out / "kanaly" / f"{k}_{m}.csv"
            if not p.is_file():
                pytest.fail(f"brak {p}")
            d[k, m] = wczytaj(p)
    return d


def mnk(pary):
    x, y = np.array([p[0] for p in pary], float), np.array([p[1] for p in pary], float)
    b = float(np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2))
    return float(y.mean() - b * x.mean()), b


def odl_lamana(px, py, ax, ay):
    """Odległość każdego punktu (px, py) od łamanej (ax, ay) — własny rachunek odcinkowy."""
    x0, y0, x1, y1 = ax[:-1], ay[:-1], ax[1:], ay[1:]
    dx, dy = x1 - x0, y1 - y0
    L2 = np.maximum(dx * dx + dy * dy, 1e-30)
    out = np.empty(len(px))
    for j in range(len(px)):
        s = np.clip(((px[j] - x0) * dx + (py[j] - y0) * dy) / L2, 0.0, 1.0)
        out[j] = float(np.min(np.hypot(x0 + s * dx - px[j], y0 + s * dy - py[j])))
    return out


def calka_trapez(fun, t_pod, n=50):
    """Trapezy z n podpodziałami między kolejnymi punktami podziału (spec. §12)."""
    E = 0.0
    for a, b in zip(t_pod[:-1], t_pod[1:]):
        if b <= a:
            continue
        x = np.linspace(a, b, n + 1)
        f = fun(x)
        E += float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(x)))
    return E


# ======================= K1–K3 =======================
def test_K1_zamrozenie(R, request):
    out, r = R
    m = json.loads(zrodlo(MAN_REL).read_text(encoding="utf-8"))
    assert kanon({k: v for k, v in m.items() if k != "hash"}) == m["hash"] == MAN_HASH
    assert len(m["sciezka_predykcji"]) == 39
    zm = [f for f in m["sciezka_predykcji"] if shaf(zrodlo(f)) != m["kod_sha256"][f]]   # R-E3-1: ścieżka predykcji bez zmian w P10
    assert set(zm) <= {"arcflash/siatka.py"}, zm         # wyjątek R-E3-1 tylko dla gałęzi siatki (K08.4: dwa_walce) …
    if zm:                                               # … i tylko z dowodem odtworzenia przypadku Li (conftest.dowod_R_E3_1)
        d = request.getfixturevalue("dowod_R_E3_1")
        assert d["ok"], d
    assert "arcflash/k08_3.py" not in m["sciezka_predykcji"]
    K1 = r["kontrole"]["K1"]
    if K1["status"] == "PASS":                           # przebieg sprzed zmiany siatka.py (zapisany)
        assert K1["hash_odtworzony"] == MAN_HASH and K1["kp_CAL"] == KP_CAL and K1["zmienione_sciezka"] == [], K1
    else:   # świeży przebieg po zmianie R-E3-1: kontrola K08.2 nie zna wyjątku — dopuszczalna tylko odmowa z dokładnie tą zmianą (sesja e5e66d4b)
        o = K1["odczyty"]
        assert zm and K1["kod"] == "E_ZAMROZENIE" and o["zmienione_sciezka"] == zm and o["dokumenty_zmienione"] == [], K1
        assert o["hash_odtworzony"] == MAN_HASH and o["kp_CAL"] == KP_CAL and o["n_wpisow"] == 1, K1


def test_K2_wejscia(R):
    out, r = R
    import fitz
    k = karta()
    assert shaf(zrodlo(PDF_REL)) == PDF_SHA == k["zrodlo"]["sha256_pdf"] == r["kontrole"]["K2"]["sha_pdf"]
    doc = fitz.open(zrodlo(PDF_REL))
    z = k["zrodlo"]
    assert hashlib.sha256(doc.xref_stream_raw(int(z["xref"]))).hexdigest() == z["sha256_strumienia_xref"]
    info = [i for i in doc[z["strona_pdf"] - 1].get_image_info(xrefs=True) if i["xref"] == int(z["xref"])]
    assert len(info) == 1 and [info[0]["width"], info[0]["height"]] == z["obraz_px"]
    assert np.allclose(info[0]["bbox"], z["bbox_pt"], atol=1e-6)
    # wpis karty przed przebiegiem
    w = [x for x in jl(zrodlo("rejestr/praca_ai.jsonl")) if x.get("zadanie") == "K08.3" and x.get("rodzaj") == "karta_rys2"]
    zg = [x for x in w if x["pliki"].get(KARTA_REL) == shaf(zrodlo(KARTA_REL)) and x["pliki"].get(WYC_REL) == shaf(zrodlo(WYC_REL))]
    assert zg and datetime.fromisoformat(zg[0]["czas"]) < datetime.fromisoformat(r["started"])
    for rel in (KARTA_REL, WYC_REL, KARTA_E3_REL):                 # kopie = projekt = results
        kop = out / "wejscia" / rel.replace("/", "__")
        assert shaf(kop) == shaf(zrodlo(rel)) == r["wejscia"][rel]["sha256"], rel
    wyc = json.loads(zrodlo(WYC_REL).read_text(encoding="utf-8"))
    n = 0
    for nm, c in wyc["cytaty"].items():
        if c["warstwa"] != "tekst":
            continue
        tekst = re.sub(r"\s+", "", doc[c["strona"] - 1560].get_text())
        assert re.sub(r"\s+", "", c["tekst"]) in tekst, nm
        n += 1
    assert n >= 5 and r["kontrole"]["K2"]["status"] == "PASS"


def test_K3_zakaz_PRE(R):
    out, r = R
    K3 = r["kontrole"]["K3"]
    k = karta()
    assert k["zakaz"]["wiersz_od_px"] == ZAKAZ_PX == K3["zakaz_od_px"]
    assert K3["wiersze_obrazu_odczytane"] <= ZAKAZ_PX
    for p in k["panele"]:
        assert p["wiersze_px"][1] <= ZAKAZ_PX and all(z["obszar"][3] <= ZAKAZ_PX for z in p.get("strefy_px", [])), p["kanal_id"]
        assert K3["wycinki_A"][p["kanal_id"]]["wiersze_px"] == p["wiersze_px"]
    z = k["zrodlo"]
    y_zak = z["bbox_pt"][1] + ZAKAZ_PX * (z["bbox_pt"][3] - z["bbox_pt"][1]) / z["obraz_px"][1]
    assert K3["clip_B_pt"][3] <= y_zak + 1e-9
    assert sorted(K3["kanaly"]) == sorted(KANALY) == sorted(r["kontrole"]["K5"]["kanaly"]) == sorted(p["kanal_id"] for p in k["panele"])
    # żaden plik wyjściowy: nazwa, nagłówek CSV ani klucz kanału z ΔPRE
    for f in out.rglob("*"):
        if f.is_file():
            assert "PRE" not in f.name.upper(), f
            if f.suffix == ".csv":
                assert "PRE" not in f.read_text(encoding="utf-8").splitlines()[0].upper(), f
    assert not any("PRE" in kk.upper() for kk in r["kontrole"]["K5"]["kanaly"])
    assert K3["status"] == "PASS"


# ======================= K4–K6 =======================
def test_K4_kalibracje(R):
    out, r = R
    K4 = r["kontrole"]["K4"]
    for tor in ("A", "B"):
        for nm, c in K4[tor].items():
            a, b = mnk(c["pary_px"])
            assert abs(a - c["a"]) <= 1e-9 * max(1.0, abs(a)) and abs(b - c["b"]) <= 1e-9 * abs(b), (tor, nm)
            dl = abs(c["pary_px"][-1][0] - c["pary_px"][0][0])
            res = max(abs(v - (a + b * x)) for x, v in c["pary_px"]) / (abs(b) * dl) * 100
            assert res <= 1.0 + 1e-9 and c["n_podzialek"] >= 3, (tor, nm, res)
    k = karta()
    for p in k["panele"]:            # etykiety karty ↔ pary (wartości z karty, bez ΔPRE)
        assert {e["wartosc"] for e in p["etykiety_y"]} >= {v for _, v in K4["A"][p["kanal_id"]]["pary_px"]}
        assert K4["jednostki"][p["kanal_id"]] == p["jednostka"] and f"[{p['jednostka']}]" in p["etykieta_osi"]
    ax = K4["A"]["x"]
    assert ax["b"] > 0 and abs(ax["a"] + ax["b"] * 293.5) <= 2 * ax["b"]       # zero osi czasu przy linii siatki „0”
    assert K4["status"] == "PASS"


def test_K5_rozrzut_AB(R, kan):
    out, r = R
    K5 = r["kontrole"]["K5"]
    kalA = r["kontrole"]["K4"]["A"]
    stat = {}
    for k, (q, fsi) in KANALY.items():
        p = panel(k)
        nagA, tA, yA = kan[k, "A"]
        nagB, tB, yB = kan[k, "B"]
        si = {"napiecie": "V", "prad": "A", "moc": "W", "energia": "J"}[q]
        assert nagA == nagB == f"t_s,{q}_{si}", (k, nagA)
        assert shaf(out / "kanaly" / f"{k}_A.csv") == K5["kanaly"][k]["A"]["sha256"]
        assert len(tB) > 1.5 * len(tA), k                                 # B ≠ A
        kx, ky = kalA["x"], kalA[k]
        ax_, ay_ = (tA - kx["a"]) / kx["b"], (yA / fsi - ky["a"]) / ky["b"]
        bx, by = (tB - kx["a"]) / kx["b"], (yB / fsi - ky["a"]) / ky["b"]
        m = (bx >= ax_.min()) & (bx <= ax_.max())
        for z in p.get("strefy_px", []):
            c0, r0, c1, r1 = z["obszar"]
            m &= ~((bx >= c0) & (bx <= c1) & (by >= r0) & (by <= r1))
        for g in K5["kanaly"][k]["A"]["luki_s"] + K5["kanaly"][k]["B"]["luki_s"]:
            m &= ~((bx >= (g[0] - kx["a"]) / kx["b"] - MARG) & (bx <= (g[1] - kx["a"]) / kx["b"] + MARG))
        d = odl_lamana(bx[m], by[m], ax_, ay_)
        mx, p95 = float(d.max()), float(np.percentile(d, 95))
        ab = K5["kanaly"][k]["rozrzut_AB"]
        assert abs(mx - ab["max_px"]) <= 1e-6 and abs(p95 - ab["p95_px"]) <= 1e-6, (k, mx, ab["max_px"], p95, ab["p95_px"])
        stat[k] = "PASS" if (mx <= PROG_MAX and p95 <= PROG_P95) else "FAIL"
        assert ab["status"] == stat[k], k
        # zakres wartości SI wobec etykiet osi (Uzupełnienie 1)
        emax = max(abs(e["wartosc"]) for e in p["etykiety_y"]) * fsi
        assert np.max(np.abs(yA)) <= 1.2 * emax and np.max(np.abs(yA)) >= 0.1 * emax, k
    assert K5["prog_max_px"] == PROG_MAX and K5["prog_p95_px"] == PROG_P95
    assert K5["status"] == ("PASS" if all(v == "PASS" for v in stat.values()) else "FAIL")


def zera_wl(t, y, a, b):
    out = []
    for k in range(len(t) - 1):
        if a <= t[k] <= b:
            if y[k] != 0 and y[k] * y[k + 1] < 0:
                out.append(t[k] + (t[k + 1] - t[k]) * y[k] / (y[k] - y[k + 1]))
            elif y[k] == 0 and k > 0 and y[k - 1] * y[k + 1] < 0:
                out.append(t[k])
    return np.array(out)


def test_K6_zegar(R, kan):
    out, r = R
    K6 = r["kontrole"]["K6"]
    _, tu, yu = kan["TANAKA-E3-u", "A"]
    _, ti, yi = kan["TANAKA-E3-i", "A"]
    zi = zera_wl(ti, yi, 2e-3, 95e-3)
    zu = zera_wl(tu, yu, -3e-3, 100e-3)
    assert np.allclose(zi, K6["zera_I_s"], rtol=0, atol=1e-12)
    assert np.all(np.diff(zi) >= 5e-3), "fałszywe przejścia prądu przez zero (odstęp < 5 ms)"
    assert 4 <= len(zi) <= 12                                            # ok. 50 Hz w ~90 ms
    dt_ = np.array([zu[np.argmin(np.abs(zu - z))] - z for z in zi])
    mx = float(np.max(np.abs(dt_)))
    assert abs(mx - K6["max_abs_dt_s"]) <= 1e-12
    assert K6["status"] == ("PASS" if mx <= PROG_ZEGAR else "FAIL") and K6["prog_s"] == PROG_ZEGAR


# ======================= K7–K8 =======================
def test_K7_energia(R, kan):
    out, r = R
    K7 = r["kontrole"]["K7"]
    T = K7["okno_s"][1]
    assert K7["okno_s"][0] == 0.0 and K7["h_s"] == H
    _, tu, yu = kan["TANAKA-E3-u", "A"]
    _, ti, yi = kan["TANAKA-E3-i", "A"]
    _, tp, yp = kan["TANAKA-E3-P", "A"]
    _, te, ye = kan["TANAKA-E3-ENG", "A"]
    assert min(tu[0], ti[0]) <= 0.0 and max(tu[-1], ti[-1]) >= T
    pod = np.unique(np.concatenate([[0.0, T], tu[(tu > 0) & (tu < T)], ti[(ti > 0) & (ti < T)]]))
    E = calka_trapez(lambda x: np.interp(x, tu, yu) * np.interp(x, ti, yi), pod)
    assert abs(E - K7["E_dol_J"]) <= 1e-4 * E, (E, K7["E_dol_J"])
    podp = np.unique(np.concatenate([[0.0, T], tp[(tp > 0) & (tp < T)]]))
    Ep = calka_trapez(lambda x: np.interp(x, tp, yp), podp, n=1)
    assert abs(Ep - K7["E_PWR_A_J"]) <= 1e-4 * Ep
    a, b = panel("TANAKA-E3-ENG")["plateau_s"]
    pode = np.unique(np.concatenate([[a, b], te[(te > a) & (te < b)]]))
    Ee = calka_trapez(lambda x: np.interp(x, te, ye), pode, n=1) / (b - a)
    assert abs(Ee - K7["E_ENG_J"]) <= 1e-6 * Ee
    assert K7["uciecie"]["przedzialy_s"] == [] and K7["E_gor_J"] == K7["E_dol_J"]
    e = (E - Ee) / Ee
    assert abs(e - K7["e"]) <= 2e-4 and K7["prog"] == PROG_K7
    assert K7["status"] == ("PASS" if abs(e) <= PROG_K7 else "FAIL")
    R8 = r["R_E3_8"]
    assert R8["E_pub_J"] == K7["E_ENG_J"] and abs(R8["dE_J"] - (R8["E_pub_J"] - R8["E_rek_T_J"])) <= 1e-9 * R8["E_pub_J"]


def test_K8_replay(R, kan):
    out, r = R
    K8 = r["kontrole"]["K8"]
    T = r["kontrole"]["K7"]["okno_s"][1]
    nag, t, P = wczytaj(out / "wejscie_P11" / "P_TANAKA-E3.csv")
    assert nag == "t_lok_s,P_W"
    k = np.arange(t.size)
    assert t[0] == 0.0 and np.max(np.abs(t - k * H)) <= 1e-12 and abs(t[-1] - T) <= 1e-12
    _, tu, yu = kan["TANAKA-E3-u", "A"]
    _, ti, yi = kan["TANAKA-E3-i", "A"]
    Pw = np.interp(t, tu, yu) * np.interp(t, ti, yi)
    assert np.max(np.abs(P - Pw)) <= 1e-9 * np.max(np.abs(Pw)), "P ≠ u*·i* w węzłach"
    _, t2, P2 = wczytaj(out / "moc_TANAKA-E3.csv")
    assert np.array_equal(t2, t) and np.array_equal(P2, P)
    m = json.loads((out / "moc_TANAKA-E3.json").read_text(encoding="utf-8"))
    Et = float(np.sum(0.5 * (P[1:] + P[:-1]) * np.diff(t)))
    assert abs(m["E_J"] - Et) <= 1e-9 * Et and abs(Et - r["kontrole"]["K7"]["E_dol_J"]) <= 0.005 * Et
    assert m["schemat"] == "M07-moc-v1" and m["tryb"] == "Replay" and m["port"] == "TANAKA2008/E3/luk" and m["luki_s"] == []
    assert m["okno_s"] == [0.0, pytest.approx(T, abs=1e-12)] and m["konwencja"] == "odbiornikowa, P>0 do łuku"
    j = json.loads((out / "wejscie_P11" / "P_TANAKA-E3.json").read_text(encoding="utf-8"))
    p = j["pochodzenie"]
    assert j["port"] == "TANAKA2008/E3/luk" and j["t_znacznik_lok_s"] == 0.0 and "początek przepływu prądu" in j["zegar"]
    assert p["sha256_pdf"] == PDF_SHA and p["sha256_karty"] == shaf(zrodlo(KARTA_REL)) and "bez powiernika" in p["etykieta"]
    assert p["charakter"].startswith("digitalizacja") and p["rola"] == "E3 jawne (D03 v4)" and p["E_dol_J"] == r["kontrole"]["K7"]["E_dol_J"]
    for kk in ("TANAKA-E3-u", "TANAKA-E3-i"):
        assert p["kanaly"][kk]["A"] == shaf(out / "kanaly" / f"{kk}_A.csv")
    from arcflash import luk
    rek = dict(m)
    rek["t_s"], rek["P_W"] = t.tolist(), P.tolist()
    luk.sprawdz_schemat(rek)
    assert K8["kontrola_bilansu"]["status"] == "zgodny" and K8["status"] == "PASS"


# ======================= K9 reguła strefy =======================
def T_zamk(E, Vz, V, g, p0, T0, kp):
    pk = 1.0 + (g - 1.0) * kp * E / (V * p0)
    return T0 * pk ** ((g - 1.0 + V / Vz) / g)


def test_K9_regula_strefy(R):
    out, r = R
    s = r["strefa_R_E3_4"]
    ke3 = json.loads(zrodlo(KARTA_E3_REL).read_text(encoding="utf-8"))
    w = lambda x: x["wartosc"] if isinstance(x, dict) else x
    g, p0, T0 = float(w(ke3["gamma"])), float(w(ke3["p0_Pa"])), float(w(ke3["T0_K"]))
    assert (g, p0, T0) == (s["gamma"], s["p0_Pa"], s["T0_K"]) and s["kp"] == KP_CAL
    rr = 0.25
    V = math.pi * rr ** 2 * (1.1 + 1.0) - 16 * rr ** 3 / 3
    assert abs(s["V_m3"] - V) <= 1e-12 and abs(s["a_max_m"] - rr * math.sqrt(2)) <= 1e-12
    _, t, P = wczytaj(out / "wejscie_P11" / "P_TANAKA-E3.csv")
    E = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(t))])
    assert abs(E[-1] - s["E_rek_T_J"]) <= 1e-9 * E[-1]
    Emax = float(np.max(E))                         # P < 0 w części przebiegu → T_max przy max E (monotoniczność w E)
    ok = []
    for a in BOKI:
        b = s["boki"][f"{a:g}"]
        Tm = T_zamk(Emax, a ** 3, V, g, p0, T0, KP_CAL)
        assert abs(b["T_max_K"] - Tm) <= 1e-6 * Tm, (a, b["T_max_K"], Tm)
        assert b["miesci_sie"] == (a <= rr * math.sqrt(2) + 1e-12), a
        if b["miesci_sie"] and Tm <= 2000.0:
            ok.append(a)
    assert s["status"] == (f"bok {min(ok):g}" if ok else "BLOCKED") == r["odbior"]["R_E3_4"] == r["kontrole"]["K9"]["wynik"]
    dg = s["diagnostyka"]
    assert abs(dg["T_k_przeciecie_K"] - T_zamk(E[-1], 16 * rr ** 3 / 3, V, g, p0, T0, KP_CAL)) <= 1e-6 * dg["T_k_przeciecie_K"]
    for key, Vz in (("0.27", 0.27 ** 3), ("0.3", 0.30 ** 3), ("0.35", 0.35 ** 3), ("przeciecie", 16 * rr ** 3 / 3)):
        assert abs(T_zamk(dg["E_gw_J"][key], Vz, V, g, p0, T0, KP_CAL) - 2000.0) <= 1e-6, key


# ======================= K10–K11, spec., odbiór =======================
def test_K10_bledne(R):
    out, r = R
    import fitz
    from arcflash import k08_3 as K
    X = r["kontrole"]["K10"]["przypadki"]
    assert set(X) == set(X_KODY)
    for x, kod in X_KODY.items():
        assert X[x]["kod"] == kod and X[x]["status"] == "PASS", (x, X[x])
    assert X["X1"]["nowe_odczyty_obrazu"] == 0
    # wywołanie kodu w teście na kartach X przebiegu (bez obrazu dla X1–X3: odmowa przed pikselami)
    for x in ("X1", "X2", "X3"):
        kx = json.loads((out / "przypadki_X" / f"{x}.json").read_text(encoding="utf-8"))
        n0 = K.ODCZYTY["wywolania_obraz"]
        with pytest.raises(K.K083Error) as e:
            K.waliduj_karte(kx)
        assert e.value.kod == X_KODY[x] and K.ODCZYTY["wywolania_obraz"] == n0
    k = karta()
    doc = fitz.open(zrodlo(PDF_REL))
    img = K.obraz(doc, k)
    assert img.shape[0] == ZAKAZ_PX
    for x, etap in (("X4", None), ("X5", "TANAKA-E3-u")):
        kx = json.loads((out / "przypadki_X" / f"{x}.json").read_text(encoding="utf-8"))
        with pytest.raises(K.K083Error) as e:
            K.waliduj_karte(kx)
            kal = K.kalibracja_A(img, kx)
            if etap:
                K.ekstrakcja_A(img, kx, next(p for p in kx["panele"] if p["kanal_id"] == etap), kal)
        assert e.value.kod == X_KODY[x], (x, e.value.kod)
    # karta zgodna przechodzi walidację
    assert K.waliduj_karte(copy.deepcopy(k))["zakaz_od_px"] == ZAKAZ_PX
    assert r["kontrole"]["K10"]["status"] == "PASS"


def test_K11_higiena(R):
    out, r = R
    a = r["audyt_otwarc"]
    assert a["pod_tests"] == [] and a["oracle"] == [] and r["blad"] is None
    assert not any("technical-oracles" in p for p in a["pliki"])
    assert (out / "K08_3.png").is_file() and (out / "K08_3.png").stat().st_size > 20000
    assert {"python", "numpy", "scipy", "pymupdf", "matplotlib"} <= set(r["env"])
    assert r["kontrole"]["K11"]["status"] == "PASS"


def test_spec_i_odbior(R):
    out, r = R
    s = shaf(zrodlo(SPEC_REL))
    assert r["spec"]["sha256"] == s
    w = [x for x in jl(zrodlo("rejestr/praca_ai.jsonl")) if x.get("zadanie") == "K08.3" and x.get("rodzaj") == "specyfikacja"
         and x.get("sha256") == s]
    assert w and datetime.fromisoformat(w[0]["czas"]) < datetime.fromisoformat(r["started"]), "spec. bez wpisu SHA przed przebiegiem"
    K = r["kontrole"]
    ok = r["blad"] is None and all(K[x]["status"] == "PASS" for x in ("K1", "K2", "K3", "K4", "K5", "K6", "K7", "K8", "K10", "K11"))
    assert r["odbior"]["T35"] == r["odbior"]["przebieg"] == ("PASS" if ok else "FAIL")


# ======================= TECH (spec. §12, Uzupełnienie 1) =======================
SYN = {"W": 900, "H": 1160, "siatka": (300, 500, 700), "b_t": 0.05 / 200.0}


def _krzywa_u(X):      # sinus, nachylenie ≤ 0,95 (bez klinów i kresek pionowych)
    return 300.0 - 60.0 * np.sin(2 * np.pi * (X - 300.5) / 400.0)


def _krzywa_P(X):      # impuls Gaussa nad poziomem 0,375 MW, nachylenie ≤ 0,86
    return 1070.0 - 100.0 * np.exp(-((X - 500.0) / 100.0) ** 2)


def _syntetyczny(tmp_path, okres: int = 6, szer: int = 3):
    """Okres i szerokość kresek linii zera: domyślnie K08.3; K08.3b TECH (a′): geometria rys. 2 (8, 4)."""
    import fitz
    W, Hh = SYN["W"], SYN["H"]
    img = np.full((Hh, W), 255, np.uint8)
    for c in SYN["siatka"]:
        img[40:1120, c] = 107                                           # siatka szara 1 px
    img[40:1120, 132:135] = 0                                           # oś Y
    for rc in (59, 299, 539, 619, 859, 1099):                          # podziałki (środki 60, 300, 540, 620, 860, 1100); rozpiętość 480 px
        img[rc:rc + 2, 128:146] = 0
    for rz in (299, 1099):                                              # przerywana linia zera 3×2
        for c in range(170, 870, okres):
            img[rz:rz + 2, c:c + szer] = 0
    img[642:658, 700:712] = 0                                          # „napis” w strefie
    img[642:658, 716:722] = 0
    img[642:658, 726:740] = 0
    rr, cc = np.mgrid[0:Hh, 0:W]
    for f, (r0, r1) in ((_krzywa_u, (230, 370)), (_krzywa_P, (960, 1080))):
        Xd = np.arange(170.0, 862.0, 0.1)
        Yd = f(Xd)
        sub_r, sub_c = rr[r0:r1, 165:870] + 0.5, cc[r0:r1, 165:870] + 0.5
        d = np.full(sub_r.shape, 1e9)
        for x, y in zip(Xd, Yd):
            j = int(x) - 165
            sl = slice(max(0, j - 4), j + 5)
            d[:, sl] = np.minimum(d[:, sl], np.hypot(sub_c[:, sl] - x, sub_r[:, sl] - y))
        blk = d <= 2.5
        img[r0:r1, 165:870][blk] = 0
    doc = fitz.open()
    wpt, hpt = W * 72.0 / 350.0, Hh * 72.0 / 350.0
    page = doc.new_page(width=wpt + 100, height=hpt + 100)
    rect = fitz.Rect(50, 50, 50 + wpt, 50 + hpt)
    page.insert_image(rect, pixmap=fitz.Pixmap(fitz.csGRAY, W, Hh, img.tobytes(), 0))
    pdf = tmp_path / "syn.pdf"
    doc.save(pdf)
    doc = fitz.open(pdf)
    xr = doc[0].get_images()[0][0]
    bb = doc[0].get_image_info(xrefs=True)[0]["bbox"]
    sha = hashlib.sha256(doc.xref_stream_raw(xr)).hexdigest()
    os_x = {"jednostka": "s", "etykiety": [{"wartosc": 0.0, "kol_px": 300.5}, {"wartosc": 0.05, "kol_px": 500.5}, {"wartosc": 0.1, "kol_px": 700.5}],
            "szarosc_A": [95, 120], "szarosc_B": [150, 245], "udzial_min": 0.2}
    pan = [{"kanal_id": "SYN-u", "wielkosc": "napiecie", "jednostka": "kV", "etykieta_osi": "U [kV]", "wiersze_px": [40, 560],
            "kolumny_px": [165, 870], "szerokosc_linii_px": 5,
            "etykiety_y": [{"wartosc": 0.5, "wiersz_px": 60.0}, {"wartosc": 0.0, "wiersz_px": 300.0}, {"wartosc": -0.5, "wiersz_px": 540.0}],
            "strefy_px": []},
           {"kanal_id": "SYN-P", "wielkosc": "moc", "jednostka": "MW", "etykieta_osi": "P [MW]", "wiersze_px": [600, 1120],
            "kolumny_px": [165, 870], "szerokosc_linii_px": 5,
            "etykiety_y": [{"wartosc": 2.0, "wiersz_px": 620.0}, {"wartosc": 1.0, "wiersz_px": 860.0}, {"wartosc": 0.0, "wiersz_px": 1100.0}],
            "strefy_px": [{"opis": "napis", "obszar": [690, 635, 750, 665]}]}]
    k = {"zrodlo": {"xref": xr, "sha256_strumienia_xref": sha, "bbox_pt": list(bb), "obraz_px": [W, Hh], "strona_pdf": 1},
         "zakaz": {"wiersz_od_px": Hh}, "os_x": os_x, "kolumna_sondy_y_px": 140, "prog_czerni_A": 60, "prog_maski_B": 128, "dpi_B": 600,
         "panele": pan}
    return doc, k


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    from arcflash import k08_3 as K
    doc, k = _syntetyczny(tmp_path_factory.mktemp("syn"))
    img = K.obraz(doc, k)
    Rb = K.render_B(doc[0], k)
    return doc, k, img, Rb, K.kalibracja_A(img, k), K.kalibracja_B(Rb, k)


B_REF = {"SYN-u": -0.5 / 240.0, "SYN-P": -1.0 / 240.0}


def _blad_syn(syn, tor):
    from arcflash import k08_3 as K
    doc, k, img, Rb, kalA, kalB = syn
    out = {}
    for p in k["panele"]:
        nm = p["kanal_id"]
        f = _krzywa_u if nm == "SYN-u" else _krzywa_P
        y0 = 300.0 if nm == "SYN-u" else 1100.0
        Xd = np.arange(170.0, 862.0, 0.05)
        ex = K.ekstrakcja_A(img, k, p, kalA) if tor == "A" else K.ekstrakcja_B(Rb, k, p, kalB)
        X = 300.5 + np.asarray(ex["t"]) / SYN["b_t"]
        Y = y0 + np.asarray(ex["y"]) / K.wspolczynnik_si(p) / B_REF[nm]
        m = (X >= 175) & (X <= 857)
        assert m.sum() > 500, (nm, tor)
        out[nm] = float(odl_lamana(X[m], Y[m], Xd, f(Xd)).max())
    return out


def test_TECH_a_kalibracja(syn):
    """Spec. §12 TECH (a): kalibracja b A i B do 10⁻³ względnie (syntetyczne osie o rozpiętości 480 px, Uzupełnienie 2)."""
    doc, k, img, Rb, kalA, kalB = syn
    assert abs(kalA["x"]["b"] / SYN["b_t"] - 1) <= 1e-3 and abs(kalB["x"]["b"] / (SYN["b_t"] / Rb["f"]) - 1) <= 1e-3
    for nm, b in B_REF.items():
        assert abs(kalA[nm]["b"] / b - 1) <= 1e-3, (nm, kalA[nm]["b"])
        assert abs(kalB[nm]["b"] / (b / Rb["f"]) - 1) <= 1e-3, (nm, kalB[nm]["b"])


def test_TECH_a_ekstrakcja_B(syn):
    """Spec. §12 TECH (a) + Uzupełnienie 1: B odtwarza gładkie krzywe ≤ 1,0 px natywnego (linia zera przecina krzywe)."""
    d = _blad_syn(syn, "B")
    assert all(v <= 1.0 for v in d.values()), d


def test_TECH_a_ekstrakcja_A(syn):
    """Spec. §12 TECH (a) + Uzupełnienie 1: A odtwarza gładkie krzywe ≤ 1,0 px natywnego (linia zera przecina krzywe).
    Wada A (Uzupełnienie 2, xfail strict w K08.3) naprawiona w K08.3b (spec. K08_3b §2 A1, A2); xfail zdjęty po przejściu testu."""
    d = _blad_syn(syn, "A")
    assert all(v <= 1.0 for v in d.values()), d


def test_TECH_a_ekstrakcja_A_bez_przejsc_zera(syn):
    """Zakres wady A (Uzupełnienie 2): impuls Gaussa bez przecięcia linii zera — A ≤ 1,0 px."""
    d = _blad_syn(syn, "A")
    assert d["SYN-P"] <= 1.0, d


def test_TECH_b_okno_od_zera():
    """Spec. §12 TECH (b): U ≡ 100 V, I ≡ 10 A na [−2; 10] ms → E = 10 J (okno od −1 ms dałoby 11 J)."""
    from arcflash import k08_3 as K
    t = np.linspace(-2e-3, 10e-3, 121)
    e = K.energia({"t": t, "y": np.full(t.size, 100.0)}, {"t": t, "y": np.full(t.size, 10.0)}, 10e-3)
    assert abs(e["E_J"] - 10.0) <= 1e-9


def test_TECH_c_strefa_wzor_zamkniety():
    """Spec. §12 TECH (c): P ≡ 1 MW przez 0,1 s → T_max funkcją k08_3 = wzór zamknięty (10⁻⁶)."""
    from arcflash import k08_3 as K
    ke3 = json.loads(zrodlo(KARTA_E3_REL).read_text(encoding="utf-8"))
    t = np.arange(10001) * 1e-5
    s = K.regula_strefy(t, np.full(t.size, 1e6), ke3)
    for a in BOKI:
        Tm = T_zamk(1e5, a ** 3, s["V_m3"], 1.4, 101325.0, 293.15, KP_CAL)
        assert abs(s["boki"][f"{a:g}"]["T_max_K"] - Tm) <= 1e-6 * Tm, a
