"""K15.6d (C5, część 4) — film drugiego przypadku: T17, T48. Kryteria: raporty/K15_6d_specyfikacja.md.
Odczyt niezależny: pola, serie, indeks, MP4 i liczby plansz własnymi parserami. Brak przebiegu → pytest.fail."""
import csv
import hashlib
import json
import math
import subprocess

import numpy as np
import pytest
from PIL import Image
from test_k15_2b import ROOT

P0, T0 = 102100.0, 291.15
ETYKIETA = "scenario variant, not validation"
UJECIA = {"przekroj": ("T", "dp", "U"), "ukos": ("T_ukos", "dp_ukos"), "gora": ("T_gora", "dp_gora")}
X_KODY = {"X1": "E_RUN_ID", "X2": "E_SLAD", "X3": "E_BRAK_CHWILI", "X4": "E_KLAPA", "X5": "E_ETYKIETA", "X6": "E_MP4_TRESC", "X7": "E_WARTOSC", "X8": "E_SKALA"}


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _csv(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _pole(p, n):
    """internalField pliku OpenFOAM → tablica n (albo n × 3)."""
    s = p.read_text(encoding="utf-8")
    s = s[s.index("internalField"):]
    if s.split()[1] == "uniform":
        v = np.array(s[s.index("uniform") + 7:s.index(";")].replace("(", " ").replace(")", " ").split(), float)
        return np.repeat(v[None, :], n, axis=0).squeeze()
    a = s.index("(") + 1
    kon = s.index("\n)", a)
    v = np.array(s[a:kon].replace("(", " ").replace(")", " ").split(), float)
    return v if v.size == n else v.reshape(n, 3)


@pytest.fixture(scope="module")
def R(k156d_run):
    return k156d_run


@pytest.fixture(scope="module")
def D(R):
    we = R[1]["wejscia"]
    runs = ROOT / "runs"
    case = runs / we["bieg"] / "cfd/P1/case"
    slad = _csv(runs / we["ocena"] / "scena/klatki_pol.csv")
    n = int((case / "0/V").read_text(encoding="utf-8").split("nonuniform List<scalar>")[1].split()[0])
    odcz = {r["chwila"]: json.loads((R[0] / f"render/c{round(1e6 * float(r['t_s'])):06d}/odczyt.json").read_text(encoding="utf-8")) for r in slad}
    return {"case": case, "slad": slad, "n": n, "ocena": runs / we["ocena"], "panel": runs / we["panel"], "odczyt": odcz, "indeks": _csv(R[0] / "indeks_klatek.csv"),
            "teksty": json.loads((R[0] / "teksty_figur.json").read_text(encoding="utf-8")), "liczby": json.loads((R[0] / "plansze/liczby.json").read_text(encoding="utf-8"))}


def test_F0_wejscia(R, D):
    we = R[1]["wejscia"]
    ro, rc = (json.loads((D[x] / "results.json").read_text(encoding="utf-8")) for x in ("ocena", "panel"))
    assert ro["bieg_run"] == we["bieg"] and rc["ocena_run"] == we["ocena"]
    for x, s in we["results_sha256"].items():
        assert _sha(ROOT / "runs" / x / "results.json") == s
    for p, s in we["karty_sha256"].items():
        assert _sha(ROOT / p) == s, p
    for r in (D["slad"][0], D["slad"][len(D["slad"]) // 2], D["slad"][-1]):
        for f in "pTU":
            assert _sha(D["case"] / r["chwila"] / f) == r[f"sha256_{f}"]
    assert R[1]["kontrole"]["F0"]["n_plikow_pol"] == 3 * len(D["slad"])
    dev = any("-DEV" in we[x] for x in ("bieg", "ocena", "panel"))
    assert R[1]["rodzaj"] == ("DEV" if dev else "TECH")
    if not dev:                                                             # film odbiorowy: pełne okno i odebrane wejścia (U6)
        assert R[1]["kontrole"]["F0"]["INDEX"] == {we["bieg"]: "ODEBRANY_TECH", we["ocena"]: "ODEBRANY", we["panel"]: "ODEBRANY"}
        assert [round(1e6 * float(r["t_s"])) for r in D["slad"]] == [1000 * i for i in range(101)]


def test_F1_sekwencja(R, D):
    I, ch = D["indeks"], [r["chwila"] for r in D["slad"]]
    ocz = ["P1"] * 360 + [f"{u}|{c}" for u in UJECIA for c in ch for _ in range(5)] + ["P2"] * 360
    jest = [{"klatki/plansza_1.png": "P1", "klatki/plansza_2.png": "P2"}.get(w["klatka_bazowa"], f"{w['ujecie']}|{w['chwila']}") for w in I]
    assert jest == ocz and len(I) == R[1]["kontrole"]["F1"]["n_klatek"] and [int(w["nr"]) for w in I] == list(range(len(I)))
    if len(ch) == 101:
        assert len(I) == 2235
    sl = {r["chwila"]: r for r in D["slad"]}
    for w in I:
        assert _SHA(R[0], w["klatka_bazowa"]) == w["sha256_klatki"]
        if w["chwila"]:
            assert w["klatka_bazowa"] == f"klatki/{w['ujecie']}/k_c{round(1e6 * float(w['t_s'])):06d}.png" and all(w[f"sha256_{f}"] == sl[w["chwila"]][f"sha256_{f}"] for f in "pTU")
            assert ("new field record" in w["napis"]) == (w["i_w_chwili"] == "1") and "no interpolation" in w["napis"]


_PAM = {}


def _SHA(d, rel):
    if (d, rel) not in _PAM:
        _PAM[(d, rel)] = _sha(d / rel)
    return _PAM[(d, rel)]


def test_F2_pola_i_skale(R, D):
    """Pola czytnika = pliki solvera w 4 chwilach; skale wspólne dla wszystkich chwil i obejmują skrajne wartości."""
    sk = R[1]["kontrole"]["F2"]["skale"]
    for r in [D["slad"][i] for i in (0, len(D["slad"]) // 3, 2 * len(D["slad"]) // 3, -1)]:
        z = np.load(R[0] / f"render/c{round(1e6 * float(r['t_s'])):06d}/pv_pola.npz")
        for f in "pTU":
            a = _pole(D["case"] / r["chwila"] / f, D["n"])
            assert np.array_equal(z[f].astype(np.float32), a.astype(np.float32)), (r["chwila"], f)
        assert sk["T"][0] <= z["T"].min() and z["T"].max() <= sk["T"][1] and sk["dp_kPa"][0] <= (z["p"].min() - P0) / 1e3 and (z["p"].max() - P0) / 1e3 <= sk["dp_kPa"][1]
    kam = json.loads((ROOT / "inputs/przypadki/V3-C5/film.json").read_text(encoding="utf-8"))["kamery"]
    for r in D["slad"]:
        od = D["odczyt"][r["chwila"]]
        assert od["czas_danych"] == pytest.approx(float(r["t_s"]), abs=1e-9)
        for u, wid in UJECIA.items():
            for n in wid:
                w = od[f"widok_{n}"]
                assert w["zakres_lut"] == pytest.approx(sk[{"T": "T", "d": "dp_kPa", "U": "U"}[n[0]]], rel=1e-9) and w["kamera"]["pozycja"] == pytest.approx(kam[u]["pozycja"], abs=1e-9)
                assert w["ujecie"] == u and w["czas_renderu"]["ViewTime"] == pytest.approx(float(r["t_s"]), abs=1e-9)


def test_F2_geometria(R):
    """Obrysy sceny wobec wymiarów z reguły K15.6 §3 (nie z karty)."""
    W = json.loads((R[0] / "render/wejscie.json").read_text(encoding="utf-8"))
    box = [o["bbox"] for o in W["obrysy"] if o["typ"] == "box"]
    y = 2.0193 - 0.7
    ocz = [[0, 0.9144, 0, 2.0193, 0, 2.286], [0.2072, 0.7072, 1.4193, 1.9193, 0.893, 1.393], [0, 0.9144, y, y, 0, 2.286], [0.4072, 0.5072, y, y, 1.093, 1.193]]
    assert all(any(np.allclose(b, o, atol=1e-9) for b in box) for o in ocz) and len(box) == 4
    assert {s["nazwa"]: s["punkt_m"][1:] for s in W["sondy"]} == {"S1_wyl": [0.65965, 1.143], "S2_luk": [1.6693, 1.143], "S3_panel": [2.0193, 1.143]}
    assert W["przekroj"]["origin"][0] == 0.4572 and W["przekroj_z"]["origin"][2] == 1.143


def test_F3_kat_klapy(R, D):
    th = {round(1e9 * float(r["t_s"])): math.degrees(float(r["theta_rad"])) for r in _csv(D["ocena"] / "scena/klapa.csv")}
    th[0] = 0.0
    for r in D["slad"]:
        k = D["odczyt"][r["chwila"]]["klapa"]
        kat = math.degrees(math.atan2(k["point2"][2] - k["origin"][2], k["point2"][1] - k["origin"][1]))
        assert abs(kat - th[round(1e9 * float(r["t_s"]))]) <= 0.5 and k["origin"] == pytest.approx([0.1572, 1.4193, 2.286], abs=1e-6)
        assert np.hypot(k["point2"][1] - k["origin"][1], k["point2"][2] - k["origin"][2]) == pytest.approx(0.5, abs=1e-6)


def test_F4_panel(R, D):
    u = {round(1e9 * float(r["t_s"])): float(r["u_c_m"]) for r in _csv(D["panel"] / "przebieg_u.csv")}
    sk, n = max(u.values()) - min(u.values()), 0
    for r in D["slad"]:
        od, t = D["odczyt"][r["chwila"]], round(1e9 * float(r["t_s"]))
        assert ("panel" in od) == (t in u)
        if t in u:
            p, n = od["panel"], n + 1
            assert p["xyz_wezla"] == pytest.approx([0.4572, 2.0193, 1.143], abs=0.00125 + 1e-5) and p["skala_uzyta"] == 20      # węzeł na powierzchni blachy 2,5 mm
            assert abs((p["xyz_po_warp"][1] - p["xyz_wezla"][1]) / 20 - u[t]) <= 1e-3 * sk
    assert n == len(D["slad"]) - 1


def test_F5_kursory(R, D):
    """Kursory narysowane wobec CSV ocen; T̄ i T_max przedziałów z pól i stref w 3 chwilach."""
    pr = {round(1e9 * float(r["t_s"])): r for r in _csv(D["ocena"] / "scena/przebiegi.csv")}
    u = {round(1e9 * float(r["t_s"])): 1e3 * float(r["u_c_m"]) for r in _csv(D["panel"] / "przebieg_u.csv")}
    K = {}
    for r in _csv(R[0] / "kursory.csv"):
        K[(r["ujecie"], r["chwila"], r["seria"])] = r
    assert len(K) == 3 * len(D["slad"]) * 12
    kol = {"p_luk": "p_przedzial_luku_Pa", "p_wyl": "p_przedzial_wylacznika_Pa", "p_panel": "p_panel_Pa", "S1_wyl": "S1_wyl_Pa", "S2_luk": "S2_luk_Pa", "S3_panel": "S3_panel_Pa"}
    for (uj, c, s), r in K.items():
        t = round(1e9 * float(r["t_s"]))
        assert float(r["x_ms"]) == pytest.approx(t / 1e6, abs=1e-9)
        if s in kol:
            assert float(r["y"]) == pytest.approx(0.0 if t == 0 else (float(pr[t][kol[s]]) - P0) / 1e3, abs=1e-9)
        if s == "u":
            assert (r["y"] == "None") == (t not in u) and (t not in u or float(r["y"]) == pytest.approx(u[t], abs=1e-9))
    V = _pole(D["case"] / "0/V", D["n"])
    cz = (D["case"] / "constant/polyMesh/cellZones").read_text(encoding="utf-8")
    for st, z in (("luk", "przedzial_luku"), ("wyl", "przedzial_wylacznika")):
        s = cz[cz.index(f"{z}\n{{"):]
        i = np.array(s[s.index("(") + 1:s.index(")")].split(), int)
        for r in (D["slad"][1], D["slad"][len(D["slad"]) // 2], D["slad"][-1]):
            T = _pole(D["case"] / r["chwila"] / "T", D["n"])[i]
            assert float(K[("ukos", r["chwila"], f"T_{st}")]["y"]) == pytest.approx(float(T @ V[i] / V[i].sum()), rel=1e-6)
            assert float(K[("ukos", r["chwila"], f"Tmax_{st}")]["y"]) == pytest.approx(float(T.max()), rel=1e-6)


def test_F6_teksty(R, D):
    T, we = D["teksty"], R[1]["wejscia"]
    assert set(T) == {"plansza_1", "plansza_2", *UJECIA}
    for n, tx in T.items():
        cal = " ".join(tx)
        assert ETYKIETA[1:] in cal and not set(cal) & set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ"), n
        if n in UJECIA:
            assert all(x in cal for x in (R[1]["run_id"], we["bieg"], we["ocena"], we["panel"], "C5 was not compared with any measurement", "It is not the arc temperature", "t [ms]"))
    assert R[1]["kontrole"]["F6"]["n_klatek"] == 3 * len(D["slad"])
    z = json.loads((R[0] / "zastrzezenia.json").read_text(encoding="utf-8"))
    m = [(r["chwila"], np.linalg.norm(_pole(D["case"] / r["chwila"] / "U", D["n"]), axis=1)) for r in D["slad"]]
    c, u = max(m, key=lambda x: x[1].max())
    x = np.array([_pole(D["case"] / f"0/C{a}", D["n"])[int(np.argmax(u))] for a in "xyz"])
    assert z["A1"]["U_max"] == pytest.approx(u.max(), rel=1e-9) and float(c) == pytest.approx(z["A1"]["t_U_max_s"], abs=1e-9) and z["A1"]["xyz_U_max_m"] == pytest.approx(x, abs=1e-9)
    # U1: miejsce z wymiarów reguły K15.6 §3 (środek otworu przegrody; prostokąt klapy 0,6 × 0,5 m w z = 2,286 m)
    do = np.linalg.norm(x - [0.4572, 1.3193, 1.143])
    dk = np.linalg.norm([max(abs(x[0] - 0.4572) - 0.3, 0), max(abs(x[1] - 1.6693) - 0.25, 0), x[2] - 2.286])
    zdanie = "away from both openings" if min(do, dk) > 0.5 else "at the opening in the partition" if do < dk else "at the flap opening"
    assert all(f"up to {u.max():.0f} m/s ({1e3 * float(c):.0f}" in " ".join(T[n]) and f"ms), {zdanie}." in " ".join(T[n]) for n in UJECIA)
    # U7: zdanie o niedobiciu temperatury dokładnie wtedy, gdy ocena biegu ma kryterium C niespełnione
    ro = json.loads((D["ocena"] / "results.json").read_text(encoding="utf-8"))
    k10 = ro["kontrole"]["L10"]
    dT = max(-v["min_K"] for gr in (k10["seria"], *k10["komorki"].values()) for v in gr.values())     # najgorsza komórka albo seria
    assert all((f"falls up to {dT:.1f} K below" in " ".join(T[n])) == (ro["kryterium_C"] != "PASS") for n in UJECIA) and ("C" in z) == (ro["kryterium_C"] != "PASS")


def test_F7_F8_mp4(R, D):
    """Własne dekodowanie: liczba klatek i co 25. klatka wobec swojej klatki źródłowej (bez pasa napisu)."""
    import imageio_ffmpeg
    I, H, W = D["indeks"], 1080, 1920
    p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(R[0] / "film/arc_flash_C5.mp4"), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    n, rozm = 0, H * W * 3
    while len(b := p.stdout.read(rozm)) == rozm:
        if n < len(I) and n % 25 == 0:
            a = np.frombuffer(b, np.uint8).reshape(H, W, 3)[:1050].astype(float)
            z = np.asarray(Image.open(R[0] / I[n]["klatka_bazowa"]).convert("RGB"))[:1050].astype(float)
            assert 10 * math.log10(255 ** 2 / max(((a - z) ** 2).mean(), 1e-9)) >= 30, n
        n += 1
    p.wait()
    k = R[1]["kontrole"]["F7"]
    assert n == len(I) == k["ffprobe"]["nb_read_frames"] and k["ffprobe"]["width"] == W and k["ffprobe"]["r_frame_rate"] == "30/1"
    assert _sha(R[0] / "film/arc_flash_C5.mp4") == k["sha256"] == k["sha256_powtorki"] and R[1]["kontrole"]["F8"]["psnr_min_dB"] >= 30


def test_F9_liczby(R, D):
    """Liczby plansz: parametry z reguły K15.6 §3, wyniki policzone z CSV; na planszy ten sam zapis."""
    L = {n: x["wartosc"] for n, x in D["liczby"].items()}
    ocz = {"P_V3": 5e6, "P_C5": 21e6 / 2.05, "E_kema": 21e6, "t_kema": 2.05, "t_V3": 0.08, "t_C5": 0.075, "d_V3": 1.0193, "d_C5": 0.7, "o_V3": 0.3, "o_C5": 0.1, "nist_szczyt": 28, "nist_min": 0.14, "nist_max": 0.19}
    for n, x in ocz.items():
        assert L[n] == pytest.approx(x, rel=1e-6), n
    v3 = ROOT / "runs/K14.3a-20261217T134353-8084ebee/scena"
    for c, kat in (("V3", v3), ("C5", D["ocena"] / "scena")):
        pr = _csv(kat / "przebiegi.csv")
        pl, pw = (max(float(r[f"p_{z}_Pa"]) for r in pr) - P0 for z in ("przedzial_luku", "przedzial_wylacznika"))
        assert L[f"pl_{c}"] == pytest.approx(pl, rel=1e-9) and L[f"pw_{c}"] == pytest.approx(pw, rel=1e-9) and L[f"r_{c}"] == pytest.approx(pw / pl, rel=1e-9)
        ruch = min(float(r["t_s"]) for r in _csv(kat / "klapa.csv") if float(r["theta_rad"]) > 0)
        assert 0 <= ruch - L[f"z_{c}"] <= 1e-3, c                            # U4: zwolnienie poprzedza pierwszy zapis z θ > 0
    zw = json.loads((D["ocena"] / "results.json").read_text(encoding="utf-8"))["kontrole"]["L4"]["zwolnienie"]["zwolnienie_s"]
    assert L["z_V3"] == pytest.approx(0.0348, abs=5e-5) and L["z_C5"] == zw[0]
    assert L["u_C5"] == pytest.approx(max(float(r["u_c_m"]) for r in _csv(D["panel"] / "przebieg_u.csv")), rel=1e-9)
    p1, p2 = (" ".join(D["teksty"][f"plansza_{i}"]) for i in (1, 2))
    assert all(s in p1 for s in ("5 MW", "10.24 MW", "21.0 MJ in 2.05 s", "80 ms", "75 ms", "1.02 m", "0.70 m", "0.3 × 0.3 m", "0.1 × 0.1 m", "0.14–0.19", "28 kPa"))
    assert all(f"{L[a] * m:{f}}{j}" in p2 for a, m, f, j in (("pl_V3", 1e-3, ".1f", " kPa"), ("pl_C5", 1e-3, ".1f", " kPa"), ("pw_C5", 1e-3, ".1f", " kPa"), ("r_C5", 1, ".2f", ""), ("z_C5", 1e3, ".1f", " ms"),
                                                              ("z_V3", 1e3, ".1f", " ms"), ("u_V3", 1e3, ".1f", " mm"), ("u_C5", 1e3, ".1f", " mm")))
    for x in D["liczby"].values():
        assert _sha(ROOT / x["plik"]) == x["sha256"]


def test_T48_P_i_X(R, D):
    k = R[1]["kontrole"]["T48_P"]["klatki"]
    assert [x["theta_deg"] for x in k] == [0.0, 5.0, 15.0]
    if len(D["slad"]) == 101:
        assert [x["t_s"] for x in k] == pytest.approx([0.0, 0.01, 0.03], abs=1e-9)
    for i, x in enumerate(k):
        od = json.loads((R[0] / f"render/T48_{i}/odczyt.json").read_text(encoding="utf-8"))
        p = od["klapa"]
        assert math.degrees(math.atan2(p["point2"][2] - p["origin"][2], p["point2"][1] - p["origin"][1])) == pytest.approx(x["theta_deg"], abs=0.5)
        assert od["chwila_s"] == pytest.approx(x["t_s"], abs=1e-9)
    X = R[1]["X"]
    assert {n: x["kod"] for n, x in X["przypadki"].items()} == X_KODY and X["status"] == "PASS"
    x8 = json.loads((R[0] / "render/X8/odczyt.json").read_text(encoding="utf-8"))["widok_T"]["zakres_lut"]
    assert x8 != pytest.approx(R[1]["kontrole"]["F2"]["skale"]["T"], rel=1e-9)


def test_werdykty_i_pliki(R):
    r, K = R[1], R[1]["kontrole"]
    assert set(K) == {"F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "T48_P"} and all(v["status"] == "PASS" and not v["bledy"] and v["n_bledow"] == 0 for v in K.values())
    assert r["T17"] == r["T48"] == "PASS" and r["etykieta"].startswith("wariant scenariusza, nie walidacja") and "podglad" not in r
    for n, s in r["pliki_sha256"].items():
        if not n.startswith("render/") or n.endswith("odczyt.json"):
            assert _sha(R[0] / n) == s, n


def test_reguly_werdyktu():
    """Spec. §3: każda kontrola i przypadki X zmieniają właściwy werdykt."""
    from arcflash import k15_6d as M
    T17, T48 = {"F0", "F2", "F3", "F4", "F5", "F6", "F9"}, {"F0", "F1", "F3", "F5", "F7", "F8", "T48_P"}
    st = lambda zle: {n: {"status": "FAIL" if n == zle else "PASS"} for n in T17 | T48}
    assert M.werdykty(st(None), {"status": "PASS"}) == {"T17": "PASS", "T48": "PASS"} and M.werdykty(st(None), {"status": "FAIL"}) == {"T17": "PASS", "T48": "FAIL"}
    for n in T17 | T48:
        assert M.werdykty(st(n), {"status": "PASS"}) == {"T17": "FAIL" if n in T17 else "PASS", "T48": "FAIL" if n in T48 else "PASS"}, n


def test_najgorsza_komorka_kryterium_C():
    """U9: komórka gorsza od serii i seria gorsza od komórek."""
    from arcflash import k15_6d as M
    k = lambda s, c: {"seria": {"a": {"min_K": 0.0}, "b": {"min_K": s}}, "komorki": {"0.01": {"a": {"min_K": 0.1}, "b": {"min_K": -0.2}}, "0.03": {"a": {"min_K": c}, "b": {"min_K": 0.3}}}}
    assert M.min_C(k(-6.2, -11.0)) == -11.0 and M.min_C(k(-6.2, -1.0)) == -6.2


def test_kontrole_wykrywaja():
    """Reguły F1, F5 i F6 na małych danych: zamiana ujęć, kursor poza tolerancją, polska litera, brak napisu."""
    from arcflash import k15_6d as M
    cfg = {"klatek_na_chwile": 2, "fps": 30, "plansza_s": 0.1, "t_od_s": 0.0, "ujecia": ["przekroj", "ukos"]}
    slad = [{"chwila": c, "t_s": c} for c in ("0", "0.001")]
    pl = {"dt_z": 0.001, "chwile": [{"t": float(c), "chwila": c, "katalog": c} for c in ("0", "0.001")]}
    tx = {"plansza_napis": "{k}{tytul}{run_id}", "plansza_1": {"tytul": "a"}, "plansza_2": {"tytul": "b"}}
    w = M.sekwencja(cfg, pl, tx, "r")
    assert len(w) == 3 + 8 + 3 and not M.kontrola_sekwencji(w, cfg, slad, 0.001)["bledy"]
    assert M.kontrola_sekwencji(w[:3] + w[7:11] + w[3:7] + w[11:], cfg, slad, 0.001)["bledy"] and M.kontrola_sekwencji(w[:-1], cfg, slad, 0.001)["bledy"]
    ser = {"p": {"p_luk": {"t": np.array([0.0, 1.0]), "v": np.array([0.0, 10.0])}}, "_pp": {}}
    k = lambda x, y: {"p_luk": {"x_ms": x, "y": y}}
    assert not M.kontrola_kursorow(k(1000.0, 10.0), 1.0, ser, {"p_luk": 10.005})
    assert M.kontrola_kursorow(k(1000.0, 10.02), 1.0, ser, {}) and M.kontrola_kursorow(k(1000.0, 10.0), 1.0, ser, {"p_luk": 10.02}) and M.kontrola_kursorow(k(1000.0, None), 1.0, ser, {})
    assert M.kontrola_kursorow(k(999.0, 10.0), 1.0, ser, {})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for x, y, zle in ((0.1, 0.5, False), (0.97, 0.5, True), (0.1, 0.01, True), (0.1, 0.995, True), (-0.01, 0.5, True)):
        fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
        fig.text(x, y, "caption of the board", fontsize=17)
        assert bool(M.poza_kadrem(fig)) == zle, (x, y)
        plt.close(fig)
    tx = {"gdzie_U_max": {"otwor": "TU", "klapa": "TAM"}, "zastrzezenia": {**{a: a for a in ("A2", "A3", "A4")}, "A1": "{gdzie}", "C": "{dT} K"}, "podstawa": "p"}
    Z = {"A1": {"gdzie": "otwor", "teksty": {}}, **{a: {"teksty": {}} for a in ("A2", "A3", "A4")}}
    assert M.zdania(tx, Z) == ["TU", "A2", "A3", "A4", "p"] and M.zdania(tx, {**Z, "C": {"teksty": {"dT": "1.5"}}}) == ["TU", "A2", "A3", "A4", "1.5 K", "p"]
    assert not M.kontrola_tekstow(["ab c"], ["abc"]) and M.kontrola_tekstow(["ab"], ["abc"]) and M.kontrola_tekstow(["łuk abc"], ["abc"])
