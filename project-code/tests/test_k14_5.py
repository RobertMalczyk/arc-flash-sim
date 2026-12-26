"""K14.5 — filmy 3D V3 i C5: T17, T48. Kryteria: raporty/K14_5_specyfikacja.md z uzupełnieniami.
Odczyt niezależny: pola, serie, kamera, rzut podpisów i MP4 własnymi funkcjami. Brak przebiegu → pytest.fail."""
import hashlib
import json
import math
import subprocess

import numpy as np
import pytest
from PIL import Image
from test_k15_2b import ROOT
from test_k15_6d import _csv, _pole

P0, T0 = 102100.0, 291.15
WE = {"V3": {"film": "K14.3c-20261218T190444-f715b530", "pola": "K14.3a-20261217T134353-8084ebee", "ocena": "K14.3a-20261217T134353-8084ebee", "panel": "K15.4a-20261216T114509-f732f38d"},
      "C5": {"film": "K15.6d-20261223T020704-ee728ced", "pola": "K15.6bs-20261222T115559-fb0fd206", "ocena": "K15.6b-20261222T215829-02801fcd", "panel": "K15.6c-20261223T012235-466e90c5"}}
# geometria z reguł K15.6 §3 i karty V3, nie z karty filmu: y przegrody, bok otworu, y osi klapy, y strefy łuku, koniec łuku [ms]
GEO = {"V3": (1.0, 0.3, 1.25965, 1.25965, 80), "C5": (1.3193, 0.1, 1.4193, 1.4193, 75)}
ETYKIETA = {"V3": "technical demonstration, not validation", "C5": "scenario variant, not validation"}
X_KODY = {"X1": "E_SLAD", "X2": "E_BRAK_CHWILI", "X3": "E_KLAPA", "X4": "E_IZO", "X5": "E_MP4_TRESC", "X6": "E_ETYKIETA"}
CEL, PROMIEN, WYS, KAT, AZ = np.array([0.4572, 1.01, 1.55]), 8.2, 3.7, 26.0, (-40.0, 65.0)
SKROT = [0, 20, 40, 41, 45, 60, 61, 88]


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pytest_generate_tests(metafunc):
    """Jeden podany przebieg, oba filmy z regresji albo świeży skrót."""
    if "k145_run" in metafunc.fixturenames:
        o = metafunc.config.getoption
        kat = [o("--k145-run-dir")] if o("--k145-run-dir") else [x for x in (o("--k145-V3-run-dir"), o("--k145-C5-run-dir")) if x]
        metafunc.parametrize("k145_run", kat or ["swiezy"], indirect=True, scope="session", ids=lambda x: x.replace("\\", "/").split("/")[-1][:12])


@pytest.fixture(scope="module")
def R(k145_run):
    return k145_run


@pytest.fixture(scope="module")
def D(R):
    d, r = R
    przyp = r["przyp"]
    we, runs = WE[przyp], ROOT / "runs"
    case = runs / we["pola"] / "cfd/P1/case"
    skrot = r["rodzaj"] == "DEV"
    ms = SKROT if skrot else list(range(101))
    k, post = (2, 4) if skrot else (8, 360)
    sek = [(m, p) for m in ms for p, n in ((0, k), (1, post if m == 60 else 0)) for _ in range(n)]
    slad = {round(1e3 * float(x["t_s"])): x for x in _csv(runs / we["ocena"] / "scena/klatki_pol.csv")}
    n = int((case / "0/V").read_text(encoding="utf-8").split("nonuniform List<scalar>")[1].split()[0])
    return {"przyp": przyp, "we": we, "case": case, "ms": ms, "sek": sek, "k": k, "slad": slad, "n": n, "ocena": runs / we["ocena"] / "scena", "panel": runs / we["panel"],
            "odczyt": {m: json.loads((d / f"render/c{m:03d}/odczyt.json").read_text(encoding="utf-8")) for m in ms},
            "kursory": json.loads((d / "kursory.json").read_text(encoding="utf-8")), "teksty": json.loads((d / "teksty.json").read_text(encoding="utf-8"))}


def _azymuty(D):
    """Własny wzór kamery: ruch jednostajny po klatkach ruchu, w postoju pełny obrót z miękkim startem i końcem."""
    ruch, n_post = sum(p == 0 for _, p in D["sek"]), sum(p for _, p in D["sek"])
    out, i, q = [], 0, 0
    for _, p in D["sek"]:
        if p:
            q += 1
            out.append(AZ[0] + (AZ[1] - AZ[0]) * (i - 1) / (ruch - 1) + 360 * (3 * (q / n_post) ** 2 - 2 * (q / n_post) ** 3))
        else:
            out.append(AZ[0] + (AZ[1] - AZ[0]) * i / (ruch - 1))
            i += 1
    return out


def _poz(az):
    return CEL * [1, 1, 0] + np.array([PROMIEN * math.cos(math.radians(az)), PROMIEN * math.sin(math.radians(az)), WYS])


def _rzut(X, poz):
    """Rzut perspektywiczny na obraz 1300 × 930 (macierz widoku)."""
    z = (poz - CEL) / np.linalg.norm(poz - CEL)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    q = np.array([x, np.cross(z, x), z]) @ (np.asarray(X, float) - poz)
    f = 465 / math.tan(math.radians(KAT / 2))
    return 650 + f * q[0] / -q[2], 465 - f * q[1] / -q[2]


def test_D0_wejscia(R, D):
    r = R[1]
    assert {x: r["przypadek"][x] for x in D["we"]} == D["we"] and r["kontrole"]["D0"]["n_plikow_pol"] == 303
    ind = {}
    for li in (ROOT / "runs/INDEX.jsonl").read_text(encoding="utf-8").splitlines():
        if li.strip():
            q = json.loads(li)
            ind[q["run_id"]] = q["status"]
    assert all(ind[x].startswith("ODEBRANY") for x in D["we"].values())
    for m in (D["ms"][0], 45, D["ms"][-1]):
        assert all(_sha(D["case"] / D["slad"][m]["chwila"] / f) == D["slad"][m][f"sha256_{f}"] for f in "pTU")
    for p, s in r["kontrole"]["D0"]["sha256"].items():
        assert _sha(ROOT / "runs" / p) == s, p
    assert _sha(ROOT / "inputs/przypadki/film_3D.json") == r["karta"]["sha256"] and _sha(ROOT / "raporty/K14_5_specyfikacja.md") == r["spec"]["sha256"]
    assert _sha(ROOT / "raporty/K14_5_specyfikacja_uzupelnienie_1.md") == r["spec"]["uzupelnienie_1_sha256"]
    assert _sha(ROOT / "raporty/K14_5_specyfikacja_uzupelnienie_2.md") == r["spec"]["uzupelnienie_2_sha256"]


def test_D1_D7_sekwencja_i_kamera(R, D):
    """Każda klatka renderu: numer, chwila i kamera z potoku wobec własnego wzoru."""
    az, nr = _azymuty(D), 0
    for m in D["ms"]:
        od = D["odczyt"][m]
        assert od["t_s"] == pytest.approx(m / 1e3, abs=1e-9) and len(od["kamery"]) == sum(x == m for x, _ in D["sek"])
        for k in od["kamery"]:
            assert k["nr"] == nr and D["sek"][nr][0] == m and (R[0] / f"render/c{m:03d}/f{nr:04d}.png").is_file()
            assert k["pozycja"] == pytest.approx(_poz(az[nr]), abs=1e-6) and k["cel"] == pytest.approx(CEL, abs=1e-9) and k["kat"] == KAT
            nr += 1
    assert nr == len(D["sek"]) == R[1]["kontrole"]["D1"]["n_klatek"] and (R[1]["rodzaj"] == "DEV" or nr == 1168)


def test_D2_pola(R, D):
    for m in (0, 20, 45, 60, 88):
        z = np.load(R[0] / f"render/c{m:03d}/pv_pola.npz")
        for f in "pTU":
            assert np.array_equal(z[f].astype(np.float32), _pole(D["case"] / D["slad"][m]["chwila"] / f, D["n"]).astype(np.float32)), (m, f)


def test_D3_powierzchnie(R, D):
    """Punkty powierzchni między komórkami gorętszą i chłodniejszą od poziomu (≤ 2 krawędzie czworościanu)."""
    from scipy.spatial import cKDTree
    C = np.stack([_pole(D["case"] / f"0/C{a}", D["n"]) for a in "xyz"], axis=1)
    h = (6 * math.sqrt(2) * _pole(D["case"] / "0/V", D["n"])) ** (1 / 3)
    widziane, bez = set(), 0
    for m in D["ms"] if R[1]["rodzaj"] == "DEV" else D["ms"][::4]:
        T, P = _pole(D["case"] / D["slad"][m]["chwila"] / "T", D["n"]), np.load(R[0] / f"render/c{m:03d}/izo.npz")
        for e, L in zip(D["odczyt"][m]["izo"], (600.0, 2000.0, 6000.0), strict=True):
            assert e["wartosc"] == [L]
            if not e["n_punktow"]:
                bez += bool((T > L).any())
                assert (T > L).sum() <= 50, (m, L)
                continue
            assert abs(e["T_min"] - L) <= 1e-3 * L and abs(e["T_max"] - L) <= 1e-3 * L
            widziane.add(L)
            for war in (T > L, T <= L):
                d, i = cKDTree(C[war]).query(P[f"izo_{L:.0f}"])
                assert (d <= 2 * h[war][i]).all(), (m, L)
    assert widziane == {600.0, 2000.0, 6000.0} and bez <= R[1]["kontrole"]["D3"]["bez_powierzchni"]


def test_D4_klapa(D):
    th = {round(1e9 * float(r["t_s"])): math.degrees(float(r["theta_rad"])) for r in _csv(D["ocena"] / "klapa.csv")} | {0: 0.0}
    y = GEO[D["przyp"]][2]
    for m in D["ms"]:
        k = D["odczyt"][m]["klapa"]
        v = np.subtract(k["point2"], k["origin"])
        assert abs(math.degrees(math.atan2(v[2], v[1])) - th[round(1e6 * m)]) <= 0.5 and np.linalg.norm(v) == pytest.approx(0.5, abs=1e-6)
        assert k["origin"] == pytest.approx([0.1572, y, 2.286], abs=1e-6) and k["point1"] == pytest.approx([0.7572, y, 2.286], abs=1e-6)
    assert max(th.values()) > 60


def test_D5_panel(D):
    u = {round(1e9 * float(r["t_s"])): float(r["u_c_m"]) for r in _csv(D["panel"] / "przebieg_u.csv")}
    um = max(abs(x) for x in u.values())
    for m in D["ms"]:
        od, t = D["odczyt"][m], round(1e6 * m)
        assert ("panel" in od) == (t in u)
        if t in u:
            p = od["panel"]
            assert p["skala"] == 20 and p["xyz_wezla"] == pytest.approx([0.4572, 2.0193, 1.143], abs=0.00126)
            assert abs((p["xyz_po_warp"][1] - p["xyz_wezla"][1]) / 20 - u[t]) <= 1e-3 * um


def test_D6_kursory(R, D):
    """Kursory wobec CSV ocen, średnie temperatury i ciśnienia przedziałów wobec pól i stref."""
    pr = {round(1e9 * float(r["t_s"])): r for r in _csv(D["ocena"] / "przebiegi.csv")}
    th = {round(1e9 * float(r["t_s"])): math.degrees(float(r["theta_rad"])) for r in _csv(D["ocena"] / "klapa.csv")} | {0: 0.0}
    u = {round(1e9 * float(r["t_s"])): 1e3 * float(r["u_c_m"]) for r in _csv(D["panel"] / "przebieg_u.csv")}
    V = _pole(D["case"] / "0/V", D["n"])
    cz = (D["case"] / "constant/polyMesh/cellZones").read_text(encoding="utf-8")
    st = {}
    for s, z in (("luk", "przedzial_luku"), ("wyl", "przedzial_wylacznika")):
        q = cz[cz.index(f"{z}\n{{"):]
        st[s] = (z, np.array(q[q.index("(") + 1:q.index(")")].split(), int))
    assert set(D["kursory"]) == {f"{m}_0" for m in D["ms"]} | {"60_1"}
    for kl, K in D["kursory"].items():
        m = int(kl.split("_")[0])
        t = round(1e6 * m)
        assert set(K) == {"p/p_luk", "p/p_wyl", "T/p_luk", "T/p_wyl", "theta/theta", "u/u"} and all(v["x_ms"] == pytest.approx(m, abs=1e-9) for v in K.values())
        assert K["theta/theta"]["y"] == pytest.approx(th[t], abs=1e-9)
        assert (K["u/u"]["y"] is None) == (t not in u) and (t not in u or K["u/u"]["y"] == pytest.approx(u[t], abs=1e-9))
        pole = {f: _pole(D["case"] / D["slad"][m]["chwila"] / f, D["n"]) for f in "pT"} if m in SKROT else None
        for s, (z, i) in st.items():
            assert K[f"p/p_{s}"]["y"] == pytest.approx(0.0 if m == 0 else (float(pr[t][f"p_{z}_Pa"]) - P0) / 1e3, abs=1e-9)
            if pole and m:
                w = V[i] / V[i].sum()
                assert K[f"T/p_{s}"]["y"] == pytest.approx(float(pole["T"][i] @ w), rel=1e-5) and K[f"p/p_{s}"]["y"] == pytest.approx((float(pole["p"][i] @ w) - P0) / 1e3, abs=0.02)


def test_D7_linie(R, D):
    """U4: przy strumieniu w otworze (własny odczyt U z pliku) linie są pokazane i sięgają jego prędkości; nic wolniejszego niż 5 m/s."""
    C = np.stack([_pole(D["case"] / f"0/C{a}", D["n"]) for a in "xyz"], axis=1)
    yp, bok = GEO[D["przyp"]][:2]
    otw = (np.abs(C - [0.4572, yp, 1.143]) <= [bok / 2, 0.08, bok / 2]).all(axis=1)
    assert otw.sum() >= 10
    n = 0
    for m in D["ms"]:
        q = D["odczyt"][m]["linie"]
        if q["n_punktow"]:
            assert q["U_min"] >= 5 and q["U_max"] == pytest.approx(q["przed"]["U_max"], rel=1e-3) and q["n_szybkich"] >= q["przed"]["n_szybkich"] > 0 and q["skala"] == [0.0, 150.0]
        if m and (R[1]["rodzaj"] == "DEV" or m % 4 == 0):
            u = np.linalg.norm(_pole(D["case"] / D["slad"][m]["chwila"] / "U", D["n"])[otw], axis=1)
            if np.median(u) >= 10:
                n += 1
                assert q["n_punktow"] and q["U_max"] >= 0.5 * np.median(u), (m, np.median(u), q)
    assert n >= 3


def test_D8_teksty(R, D):
    luk = GEO[D["przyp"]][4]
    assert set(D["teksty"]) == set(D["kursory"])
    for kl, tx in D["teksty"].items():
        m, p = map(int, kl.split("_"))
        cal = "\n".join(tx)
        assert not set(cal) & set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ") and f"t = {m} ms" in tx and ("TIME PAUSED" in tx) == bool(p) and ("ARC ON" if m <= luk else "ARC OFF") in tx
        for x in (ETYKIETA[D["przyp"]], R[1]["run_id"], D["we"]["pola"], D["we"]["panel"], "not for accuracy", "not compared with measurements", "are not the arc temperature", "600 K (red), 2000 K (orange), 6000 K (yellow)",
                  "deflection drawn ×20", "none interpolated in time", "faster gas has the last colour"):
            assert x in cal, x


def test_D8_podpisy_obiektow_w_kadrze(D):
    """Podpisy klapy, panelu i otworu leżą na obrazie 3D przy każdej kamerze (własny rzut)."""
    yp, bok, yk = GEO[D["przyp"]][:3]
    for az, (m, _) in zip(_azymuty(D), D["sek"], strict=True):
        k = D["odczyt"][m]["klapa"]
        for X in ([0.4572, k["point2"][1], k["point2"][2]], [0.4572, 2.0193, 0.643], [0.4572, yp, 1.143 + bok / 2]):
            x, y = _rzut(X, _poz(az))
            assert 60 <= x <= 1240 and 26 <= y <= 900, (m, az, X)


def test_geometria_sceny(R, D):
    yp, bok, _, ys, _ = GEO[D["przyp"]]
    for p in sorted((R[0] / "render").glob("czesc_*/wejscie.json")):
        W = json.loads(p.read_text(encoding="utf-8"))
        ocz = [[0, 0.9144, 0, 2.0193, 0, 2.286], [0, 0.9144, yp, yp, 0, 2.286], [0.4572 - bok / 2, 0.4572 + bok / 2, yp, yp, 1.143 - bok / 2, 1.143 + bok / 2]]
        assert np.allclose([b[0] for b in W["bryly"]], ocz, atol=1e-9) and np.allclose(W["strefa_luku"], [0.2072, 0.7072, ys, ys + 0.5, 0.893, 1.393], atol=1e-9)
        assert [z["T_K"] for z in W["izo"]] == [600, 2000, 6000] and W["linie"]["U_min_m_s"] == 5
        assert all(k["luk"] == (k["ms"] <= GEO[D["przyp"]][4]) for k in W["chwile"])


def test_D8_D9_D10_mp4(R, D):
    """Własne dekodowanie: liczba klatek; co 7. klatka bliższa swojemu obrazowi 3D niż obrazowi innej chwili; „TIME PAUSED” widać tylko w postoju."""
    import imageio_ffmpeg
    mp4 = R[0] / f"film/arc_flash_{D['przyp']}_3D.mp4"
    p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(mp4), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    n, rozm, S, pauza = 0, 1920 * 1080 * 3, D["sek"], []
    png = lambda i: np.asarray(Image.open(R[0] / f"render/c{S[i][0]:03d}/f{i:04d}.png").convert("RGB"))[150:].astype(float)
    while len(b := p.stdout.read(rozm)) == rozm:
        a = np.frombuffer(b, np.uint8).reshape(1080, 1920, 3)
        if n < len(S):
            pauza.append(int((a[38:69, 690:850].min(axis=2) > 110).sum()))      # jasnoszary napis między tytułem a czasem
            if n % (1 if R[1]["rodzaj"] == "DEV" else 7) == 0:
                x = a[220:1000, :1300].astype(float)
                mse = ((x - png(n)) ** 2).mean()
                assert 10 * math.log10(255 ** 2 / mse) >= 22, n                 # obraz 3D bez podpisów obiektów; próg 30 dB dotyczy pełnej klatki (D10)
                if S[n][0]:
                    assert all(mse < ((x - png(j)) ** 2).mean() for j in (n - D["k"], n + D["k"]) if 0 <= j < len(S)), n
        n += 1
    p.wait()
    assert min(q for q, s in zip(pauza, S) if s[1]) > 5 * max(max(q for q, s in zip(pauza, S) if not s[1]), 20)
    k = R[1]["kontrole"]
    f = k["D9"]["ffprobe"]
    assert n == len(S) == f["nb_read_frames"] == k["D10"]["n"] and (f["codec_name"], f["pix_fmt"], f["width"], f["height"], f["r_frame_rate"]) == ("h264", "yuv420p", 1920, 1080, "30/1")
    assert _sha(mp4) == k["D9"]["sha256"] == k["D9"]["sha256_powtorzenia"] and k["D10"]["psnr_min_dB"] >= 30


def test_werdykty_X_i_pliki(R):
    r = R[1]
    assert set(r["kontrole"]) == {f"D{i}" for i in range(11)} and all(v["status"] == "PASS" and not v["bledy"] for v in r["kontrole"].values())
    assert {n: x["kod"] for n, x in r["X"].items()} == X_KODY and all(x["zgodny"] for x in r["X"].values())
    assert r["T17"] == r["T48"] == "PASS" and r["etykieta"] == ETYKIETA[r["przyp"]] and not r["podglad"]
    assert {"kursory.json", "teksty.json", f"film/arc_flash_{r['przyp']}_3D.mp4"} <= set(r["pliki_sha256"])
    for n, s in r["pliki_sha256"].items():
        assert _sha(R[0] / n) == s, n


# ------------------ reguły bez przebiegu ------------------
def test_reguly_werdyktu():
    from arcflash import k14_5 as M
    T17, T48 = {"D0", "D2", "D3", "D4", "D5", "D6", "D7", "D8"}, {"D0", "D1", "D4", "D5", "D6", "D7", "D9", "D10"}
    K = lambda zle: {f"D{i}": {"status": "FAIL" if f"D{i}" == zle else "PASS"} for i in range(11)}
    dobre, zle = {"X1": {"zgodny": True}}, {"X1": {"zgodny": True}, "X2": {"zgodny": False}}
    assert M.werdykty(K(None), dobre) == {"T17": "PASS", "T48": "PASS"} and M.werdykty(K(None), zle)["T48"] == "FAIL" and M.werdykty(K(None), {})["T48"] == "FAIL"
    for n in K(None):
        assert M.werdykty(K(n), dobre) == {"T17": "FAIL" if n in T17 else "PASS", "T48": "FAIL" if n in T48 else "PASS"}, n


def test_kontrola_powierzchni_wykrywa():
    """D3 na siatce regularnej: dobra powierzchnia przechodzi; przesunięta, zły poziom, NaN i zła temperatura nie."""
    from arcflash import k14_5 as M
    g = np.arange(12) / 10
    C = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)
    S = {"C": C, "h": np.full(len(C), 0.1)}
    T = np.where(C[:, 0] < 0.55, 1000.0, 300.0)
    poz = [{"T_K": 600}]
    od = lambda **z: {"izo": [{"wartosc": [600.0], "n_punktow": 4, "T_min": 600.0, "T_max": 600.0} | z]}
    X = lambda x: {"izo_600": np.array([[x, a, b] for a in (0.2, 0.7) for b in (0.3, 0.8)])}
    f = lambda o, p, t=T: M.kontrola_izo(o, p, t, S, poz)["bledy"]
    assert not f(od(), X(0.55)) and f(od(), X(0.95)) and f(od(), X(0.1))
    assert f(od(wartosc=[700.0]), X(0.55)) and f(od(T_max=602.0), X(0.55)) and f(od(T_max=float("nan")), X(0.55)) and f(od(), X(0.55), np.full(len(C), 300.0))


def test_kontrole_uzupelnienia_2():
    """U4–U9: zgubione linie, NaN, pusta powierzchnia, napisy chwili, nachodzące podpisy, wspólna kontrola kąta."""
    from arcflash import k14_5 as M
    nan = float("nan")
    L = {"U_min_m_s": 5.0, "U_skala_m_s": [0.0, 150.0]}
    otw = np.array(M.ziarna_otworu(1.0))
    q = lambda **z: {"n_punktow": 50, "U_min": 5.1, "U_max": 60.0, "skala": [0.0, 150.0], "n_szybkich": 40, "przed": {"n_szybkich": 40, "U_max": 60.0}} | z
    f = lambda d, u=20.0: M.kontrola_linii(d, L, np.tile([0.0, -u, 0.0], (len(otw), 1)), otw, otw, "t")
    pusto = {"n_punktow": 0, "przed": {"n_szybkich": 0, "U_max": None}}
    assert not f(q()) and not f(pusto, 3.0) and f(pusto) and f(pusto, nan)
    for z in ({"n_punktow": 0}, {"n_szybkich": 39}, {"U_max": 23.0}, {"U_min": 4.99}, {"U_min": nan}, {"U_max": nan}, {"skala": [0.0, 300.0]}, {"skala": [0.0, nan]}):
        assert f(q(**z)), z
    cfg = {"kamera": {"cel": [0, 0, 1.0], "kat_deg": 26.0}}
    k = lambda **z: [{"nr": 3, "pozycja": [1.0, 2.0, 3.0], "cel": [0, 0, 1.0], "kat": 26.0} | z]
    kl = [{"nr": 3, "pozycja": [1.0, 2.0, 3.0]}]
    assert not M.kontrola_kamery(k(), kl, cfg)
    for z in ({"nr": 4}, {"pozycja": [1.0, 2.0, 3.001]}, {"pozycja": [nan, 2.0, 3.0]}, {"cel": [0, 0, 1.1]}, {"kat": 27.0}, {"kat": nan}):
        assert M.kontrola_kamery(k(**z), kl, cfg), z
    S = {"C": np.random.default_rng(1).random((200, 3)), "h": np.full(200, 0.1)}
    g = lambda n: M.kontrola_izo({"izo": [{"wartosc": [600.0], "n_punktow": 0}]}, {}, np.where(np.arange(200) < n, 900.0, 300.0), S, [{"T_K": 600}])["bledy"]
    assert not g(0) and not g(50) and g(51)
    tx = json.loads((ROOT / "inputs/przypadki/film_3D.json").read_text(encoding="utf-8"))["teksty"]
    c = lambda t, ms, p: M.kontrola_czasu(t, tx, ms, p, [0, 75])
    assert not c(["t = 60 ms", "ARC ON", "TIME PAUSED"], 60, 1) and not c(["t = 75 ms", "ARC ON"], 75, 0) and not c(["t = 76 ms", "ARC OFF"], 76, 0)
    assert c(["ARC ON"], 60, 0) and c(["t = 61 ms", "ARC ON"], 60, 0) and c(["t = 60 ms", "ARC OFF"], 60, 0) and c(["t = 60 ms", "ARC ON"], 60, 1) and c(["t = 60 ms", "ARC ON", "TIME PAUSED"], 60, 0) and c(["t = 60 ms"], 60, 0)
    d = lambda *b: M.kontrola_podpisow(list(zip("abc", b)), (100, 80))
    assert not d((0, 0, 20, 10), (30, 0, 50, 10), (0, 20, 20, 80)) and d((0, 0, 20, 10), (19, 5, 50, 15)) and d((-1, 0, 20, 10)) and d((0, 0, 101, 10)) and d((0, 71, 20, 81))
    th = {"t": np.array([0.045]), "v": np.array([30.0])}
    pl = lambda a: {"origin": [0, 0, 0], "point1": [1, 0, 0], "point2": [0, math.cos(math.radians(a)), math.sin(math.radians(a))]}
    assert not M.kontrola_klapy(pl(30.4), th, 0.045, "t")["bledy"] and M.kontrola_klapy(pl(30.6), th, 0.045, "t")["bledy"]


def test_sekwencja_wykrywa():
    from arcflash import k14_5 as M
    cfg = json.loads((ROOT / "inputs/przypadki/film_3D.json").read_text(encoding="utf-8"))
    w = M.sekwencja(cfg)
    assert len(w) == 1168 and not M.kontrola_sekwencji(w, cfg) and M.kontrola_sekwencji(w[:-1], cfg)
    z = [dict(x) for x in w]
    z[10]["ms"], z[20]["ms"] = z[20]["ms"], z[10]["ms"]
    assert M.kontrola_sekwencji(z, cfg)


def test_teksty_i_zaslonieta_plansza():
    """D8: brak etykiety, polska litera, napis poza klatką i napis pod obrazem 3D (dawny układ „TIME PAUSED”)."""
    from arcflash import k14_5 as M
    w = M.wejscia(ROOT, "C5")
    p = M.Plansza(w, "proba")
    k = {"ms": 60, "t": 0.06, "luk": True}
    p.tlo(k, 1)
    assert not M.kontrola_tekstow(p.teksty(), w, "proba") and not p.poza_kadrem()
    assert {b["kod"] for b in M.kontrola_tekstow([x for x in p.teksty() if "not validation" not in x], w, "proba")} == {"E_ETYKIETA"}
    assert {b["kod"] for b in M.kontrola_tekstow([*p.teksty(), "łuk"], w, "proba")} == {"E_JEZYK"}
    p.post.set_position((0.665, 0.925))
    assert {b["kod"] for b in p.poza_kadrem()} == {"E_ZASLONIETY"}
    p.post.set_position((0.01, 0.958))
    assert "E_KADR" in {b["kod"] for b in p.poza_kadrem()}
