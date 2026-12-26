"""K08.2 — zamrożenie przed E3, pobranie S07, karta E3 Tanaka i model geometryczny (T35, T02).
Kryteria: raporty/K08_2_specyfikacja.md (K1–K11, X1–X7, TECH §9). Odczyt niezależny: test sam liczy skrót kanoniczny manifestu,
SHA plików, kolejność wpisów w praca_ai, przechodzi kartę własnym kodem, liczy wzorzec analityczny (stałe ze spec.), ponownie
otwiera STEP przebiegu w nowej sesji Gmsh i liczy pola trójkątów siatki własnym parserem. Brak źródła → pytest.fail."""
import hashlib
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC_REL = "raporty/K08_2_specyfikacja.md"
MAN_REL = "runs/ZAMROZENIE-E3-20261214T065508-035d5a14/zamrozenie_E3.json"
MAN_HASH = "e58d01282e02a6226b1161532912abd6a8e1f5096be33f8ca83675dd5c9f7ea4"   # spec. §1
MAN_SHA = "a45aaa4af03b5e1719f772dfe501b39dfcbe545fc32d940a6e6aa5315dd5b7f6"
PDF_REL, PDF_SHA = "inputs/S07/ieejpes-128-12-1561.pdf", "ac94110904d05551e179b81b46aea214afcea7ce0228d649b53c813029252f74"
REJ1_SHA = "30688571e6046b3045b0edbf6112342c789618a176e228d0d3ed78e19371bde6"
P7_HASH, KP_CAL = "a4a8b05de5c7e85b3e09a4a64a579aaf47685c18456780de2d1b3479c504feaa", 0.5329397750805427
WZ = {"V_m3": 0.32900070245032703, "plaszcz_x": 1.2278759594743864, "plaszcz_z": 1.0707963267948966,   # spec. §5 (skrypt)
      "kolnierz": 0.19634954084936207}
ETYK = {"publikacja podaje": ("cytat",), "wybór agenta": ("uzasadnienie", "wplyw"), "publikacja nie podaje": ("zalozenie", "wplyw")}
X_KODY = {"X1": "E_KOLEJNOSC", "X2": "E_PDF", "X3": "E_POCHODZENIE", "X4": "E_ETYKIETA", "X5": "E_ZRODLO", "X6": "E_CZUJNIK",
          "X7": "E_ZAMROZENIE"}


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


def wpisy(rodzaj: str) -> list[dict]:
    return [w for w in jl(zrodlo("rejestr/praca_ai.jsonl")) if w.get("zadanie") == "K08.2" and w.get("rodzaj") == rodzaj]


def pola(k, s=""):
    out = []
    if isinstance(k, dict):
        if s and ("wartosc" in k or "regula" in k or s == "rama"):
            out.append((s, k))
        for a, v in k.items():
            if a != "pochodzenie":
                out += pola(v, f"{s}.{a}" if s else a)
    return out


@pytest.fixture(scope="module")
def R(k082_run):
    out, r = k082_run
    return out, r


def test_K1_zamrozenie(R, request):
    out, r = R
    m = json.loads(zrodlo(MAN_REL).read_text(encoding="utf-8"))
    assert kanon({k: v for k, v in m.items() if k != "hash"}) == m["hash"] == MAN_HASH
    assert shaf(zrodlo(MAN_REL)) == MAN_SHA
    w = wpisy("zamrozenie_przed_E3")
    assert len(w) == 1 and w[0]["hash_manifestu"] == MAN_HASH and w[0]["sha256"] == MAN_SHA
    assert w[0]["reguly_sha256"] == m["reguly"]["sha256"] == shaf(zrodlo(m["reguly"]["plik"]))
    assert len(m["sciezka_predykcji"]) == 39
    zm = [f for f in m["sciezka_predykcji"] if shaf(zrodlo(f)) != m["kod_sha256"][f]]   # ścieżka predykcji bez zmian (R-E3-1)
    assert set(zm) <= {"arcflash/siatka.py"}, zm         # R-E3-1: wyjątek tylko dla gałęzi siatki (K08.4: dwa_walce) …
    if zm:                                               # … i tylko z dowodem odtworzenia przypadku Li (conftest.dowod_R_E3_1)
        d = request.getfixturevalue("dowod_R_E3_1")
        assert d["ok"], d
    z7 = json.loads(zrodlo(m["zamrozenie_P7"]["plik"]).read_text(encoding="utf-8"))
    assert kanon({k: v for k, v in z7.items() if k != "hash"}) == P7_HASH and z7["kp_CAL"] == KP_CAL
    K1 = r["kontrole"]["K1"]
    if K1["status"] == "PASS":                           # przebieg sprzed zmiany siatka.py (zapisany K08.2)
        assert K1["hash_odtworzony"] == MAN_HASH and K1["zmienione_sciezka"] == [], K1
    else:   # świeży przebieg po zmianie R-E3-1: runner K08.2 nie zna wyjątku — dopuszczalna tylko odmowa z dokładnie tą zmianą (sesja e5e66d4b)
        o = K1["odczyty"]
        assert zm and K1["kod"] == "E_ZAMROZENIE" and o["zmienione_sciezka"] == zm and o["dokumenty_zmienione"] == [], K1
        assert o["hash_odtworzony"] == MAN_HASH and o["hash_P7"] == P7_HASH and o["kp_CAL"] == KP_CAL and o["n_wpisow"] == 1, K1


def test_K2_kolejnosc(R):
    out, r = R
    zam, pob = wpisy("zamrozenie_przed_E3"), wpisy("pobranie_S07")
    zr = json.loads(zrodlo("inputs/S07/zrodlo.json").read_text(encoding="utf-8"))
    t = datetime.fromisoformat
    assert len(zam) == 1 and pob
    assert t(zam[0]["czas"]) < t(zr["pobrano"]["start"]) < min(t(w["czas"]) for w in pob)
    assert zr["zamrozenie"]["wpis_praca_ai"] == zam[0]["czas"]
    assert r["kontrole"]["K2"]["zamrozenia"] == [zam[0]["czas"]] and r["kontrole"]["K2"]["pobrania"] == [w["czas"] for w in pob]
    # żaden wpis K08.2 przed zamrożeniem nie dotyczy pobrania lub odczytu S07
    przed = [w for w in jl(zrodlo("rejestr/praca_ai.jsonl")) if w.get("zadanie") == "K08.2" and t(w["czas"]) < t(zam[0]["czas"])]
    assert all(w["rodzaj"] == "start_sesji" for w in przed)
    assert r["kontrole"]["K2"]["status"] == "PASS"


def test_K3_pdf(R):
    out, r = R
    b = zrodlo(PDF_REL).read_bytes()
    assert b[:4] == b"%PDF" and hashlib.sha256(b).hexdigest() == PDF_SHA
    zr = json.loads(zrodlo("inputs/S07/zrodlo.json").read_text(encoding="utf-8"))
    wy = json.loads(zrodlo("zrodla/Tanaka2008_wyciag.json").read_text(encoding="utf-8"))
    assert zr["sha256"] == wy["sha256"] == PDF_SHA and zr["rozmiar_B"] == len(b)
    assert all(w["sha256"] == PDF_SHA for w in wpisy("pobranie_S07"))
    assert shaf(out / "wejscia" / PDF_REL) == PDF_SHA and r["kontrole"]["K3"]["status"] == "PASS"


def test_K4_karta(R):
    out, r = R
    k = json.loads((out / "wejscia/inputs/przypadki/TANAKA-E3/karta.json").read_text(encoding="utf-8"))
    assert shaf(out / "wejscia/inputs/przypadki/TANAKA-E3/karta.json") == shaf(zrodlo("inputs/przypadki/TANAKA-E3/karta.json"))
    wy = json.loads(zrodlo("zrodla/Tanaka2008_wyciag.json").read_text(encoding="utf-8"))
    P = pola(k)
    for s, p in P:
        po = p.get("pochodzenie")
        assert isinstance(po, dict), s
        assert po.get("etykieta") in ETYK and all(po.get(x) for x in ETYK[po["etykieta"]]), s
        if po.get("cytat"):
            c = wy["cytaty"][po["cytat"]]
            assert c["strona"] in (1561, 1562) and c["tekst"], s
        if "klucz_wyciagu" in p:
            assert p["wartosc"] == wy["wielkosci"][p["klucz_wyciagu"]], s
    K4 = r["kontrole"]["K4"]
    assert K4["status"] == "PASS" and K4["n_pol"] == len(P) and K4["braki_istotne"] == []
    assert sum(K4["etykiety"].values()) == len(P)


def test_K5_geometria_T02(R):
    out, r = R
    import gmsh
    K5 = r["kontrole"]["K5"]
    assert K5["status"] == "PASS"
    step = out / "geometria/TANAKA-E3.step"
    assert shaf(step) == K5["pliki"]["step"]
    gmsh.initialize(["-noenv"])
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("t")
        gmsh.model.occ.importShapes(str(step))
        gmsh.model.occ.synchronize()
        V = sum(gmsh.model.occ.getMass(3, t) for _, t in gmsh.model.getEntities(3))
        A = sorted(gmsh.model.occ.getMass(2, t) for _, t in gmsh.model.getEntities(2))
    finally:
        gmsh.finalize()
    assert abs(V / WZ["V_m3"] - 1) <= 1e-6
    assert abs(sum(A) / (WZ["plaszcz_x"] + WZ["plaszcz_z"] + 4 * WZ["kolnierz"]) - 1) <= 1e-6
    assert sum(abs(a / WZ["kolnierz"] - 1) <= 1e-6 for a in A) == 4
    assert abs(K5["step"]["V_m3"] / WZ["V_m3"] - 1) <= 1e-6 and K5["porownanie_step"]["cos_n_x"] >= 0.999
    # siatka: własny parser MSH 2.2, pola trójkątów grup
    L = (out / "geometria/TANAKA-E3_surf_h0.04.msh").read_text(encoding="utf-8").splitlines()
    i = L.index("$PhysicalNames"); n = int(L[i + 1])
    names = {int(x.split()[1]): x.split()[2].strip('"') for x in L[i + 2:i + 2 + n] if x.split()[0] == "2"}
    i = L.index("$Nodes"); n = int(L[i + 1])
    X = {int(x.split()[0]): np.array([float(v) for v in x.split()[1:4]]) for x in L[i + 2:i + 2 + n]}
    i = L.index("$Elements"); n = int(L[i + 1])
    pol, nx = {}, np.zeros(3)
    for x in L[i + 2:i + 2 + n]:
        p = [int(v) for v in x.split()]
        if p[1] != 2:
            continue
        a, b, c = (X[v] for v in p[3 + p[2]:6 + p[2]])
        cr = np.cross(b - a, c - a)
        nm = names[p[3]]
        pol[nm] = pol.get(nm, 0.0) + np.linalg.norm(cr) / 2
        if nm == "kolnierz_x_max":
            nx += cr if np.dot(cr, (a + b + c) / 3) >= 0 else -cr
    assert abs(pol["plaszcz_x"] / WZ["plaszcz_x"] - 1) <= 0.01 and abs(pol["plaszcz_z"] / WZ["plaszcz_z"] - 1) <= 0.01
    assert all(abs(pol[f"kolnierz_{a}_{s}"] / WZ["kolnierz"] - 1) <= 0.01 for a in "xz" for s in ("min", "max"))
    assert nx[0] / np.linalg.norm(nx) >= 0.999
    assert K5["porownanie_siatka"]["status"] == "PASS"
    assert all(abs(K5["siatka"]["pola_m2"][g] / pol[g] - 1) <= 1e-9 for g in pol)


def test_K6_czujnik(R):
    out, r = R
    k = json.loads((out / "wejscia/inputs/przypadki/TANAKA-E3/karta.json").read_text(encoding="utf-8"))
    L1 = k["geometria"]["walec_czujnika"]["L_m"]["wartosc"]; rr = k["geometria"]["walec_czujnika"]["D_m"]["wartosc"] / 2
    c = k["czujnik"]["punkt_m"]["wartosc"]
    assert k["czujnik"]["kolnierz"]["wartosc"] == "kolnierz_x_max" and abs(c[0] - L1 / 2) <= 1e-9 and math.hypot(c[1], c[2]) <= rr
    K6 = r["kontrole"]["K6"]
    assert K6["status"] == "PASS" and abs(K6["bok_max_szescianu_m"] - 2 * rr / math.sqrt(2)) <= 1e-12
    assert abs(K6["odl_czujnik_luk_m"] - 0.55) <= 1e-12


def test_K7_rozbieznosc_V(R):
    out, r = R
    K7 = r["kontrole"]["K7"]
    V = r["kontrole"]["K5"]["step"]["V_m3"]
    assert abs(K7["delta_rel"] - (0.32 / V - 1)) <= 1e-12 and abs(K7["wplyw_dp_izochoryczne_rel"] - (V / 0.32 - 1)) <= 1e-12
    f = lambda rr, a, b: math.pi * rr * rr * (a + b) - 16 * rr ** 3 / 3   # noqa: E731
    assert abs(K7["wariant_zewnetrzne_scianka_5mm"]["V_m3"] - f(0.245, 1.09, 0.99)) <= 1e-12
    assert K7["zaokraglenie_wyjasnia"] is False and K7["rozdzielczosc_wymiarow"]["±0,005 m"]["wyjasnia"] is False


def test_K8_rejestr(R):
    out, r = R
    assert shaf(zrodlo("zrodla/rejestr_rodzin.json")) == REJ1_SHA
    reg = json.loads(zrodlo("zrodla/rejestr_rodzin_v2.json").read_text(encoding="utf-8"))
    tan = [f for f in reg["rodziny"] if f["family_id"] == "Tanaka"][0]
    assert reg["wersja"] == 2 and tan["publikacje"][0]["sha256"] == PDF_SHA
    assert [e["rola"] for e in tan["eksperymenty"] if e["exp_id"] == "E3"] == ["TEST"]
    K8 = r["kontrole"]["K8"]
    assert K8["status"] == "PASS" and K8["odmowa_bramki_E3"] is True and K8["odczyty_bramki"] == 0 and K8["n_kolizji"] == 0
    assert K8["dziennik_bramki"] and K8["dziennik_bramki"][0]["decyzja"] == "ODMOWA" and K8["rola_E3"] == "TEST"


def test_wejscia_kopie(R):
    """Kopie wejść w przebiegu = SHA w results = pliki projektu (spec. §3)."""
    out, r = R
    W = r["wejscia_sha256"]
    assert len(W) == 7 and W["inputs/S07/ieejpes-128-12-1561.pdf"] == PDF_SHA and W["zrodla/rejestr_rodzin.json"] == REJ1_SHA
    for rel, s in W.items():
        assert shaf(out / "wejscia" / rel) == s == shaf(zrodlo(rel)), rel


def test_K9_warunek_kp(R):
    out, r = R
    K9 = r["kontrole"]["K9"]
    w = K9["warunki"]
    assert K9["status"] == "PASS" and set(w) == {"material", "gaz", "p0"}
    assert w["material"]["wartosc"] == "Cu" and w["gaz"]["wartosc"] == "powietrze" and 0.5 * 101325 <= w["p0"]["wartosc"] <= 2 * 101325
    assert K9["status_warunku"] == "spełniony" and all(v["spelniony"] and v["cytat"]["tekst"] for v in w.values())


def test_K10_bledne(R):
    out, r = R
    X = r["kontrole"]["K10"]["przypadki"]
    assert set(X) == set(X_KODY)
    for x, kod in X_KODY.items():
        assert X[x]["status"] == "ODMOWA" and X[x]["kod"] == kod, (x, X[x].get("status"), X[x].get("kod"))
        assert X[x]["odczyty"], x
    zam = [json.loads(l) for l in (out / "bledne/X1_praca_ai.jsonl").read_text(encoding="utf-8").splitlines()
           if '"zamrozenie_przed_E3"' in l]
    assert datetime.fromisoformat(zam[0]["czas"]) - datetime.fromisoformat(wpisy("zamrozenie_przed_E3")[0]["czas"]) == timedelta(hours=1)
    assert shaf(out / "bledne/X2.pdf") != PDF_SHA


def test_K11_higiena(R):
    out, r = R
    a = r["audyt_otwarc"]
    assert a["pod_tests"] == [] and a["oracle"] == [] and r["blad"] is None
    assert (out / "K08_2.png").is_file() and (out / "K08_2.png").stat().st_size > 20000
    assert {"python", "numpy", "gmsh", "matplotlib", "pypdf"} <= set(r["env"])
    assert r["kontrole"]["K11"]["status"] == "PASS"


def test_spec_i_odbior(R):
    out, r = R
    s = shaf(zrodlo(SPEC_REL))
    assert r["spec"]["sha256"] == s
    w = [x for x in wpisy("specyfikacja") if x.get("sha256") == s]
    assert w, "spec. bez wpisu SHA w praca_ai"
    K = r["kontrole"]
    ok = all(K[x]["status"] == "PASS" for x in ("K1", "K2", "K3", "K4", "K5", "K6", "K8", "K9", "K10", "K11"))
    assert r["odbior"]["T35"] == ("PASS" if ok and not K["K4"]["braki_istotne"] else "BLOCKED" if ok else "FAIL")
    assert r["odbior"]["T02"] == ("PASS" if K["K5"]["status"] == "PASS" else "FAIL")


# ======================= TECH (spec. §9) =======================
def test_TECH_A_wzorzec():
    from arcflash.k08_2 import wzorzec
    import gmsh
    assert wzorzec(0.25, 1.1, 1.0)["V_m3"] == pytest.approx(0.32900070245032703, rel=1e-15)
    assert wzorzec(0.5, 1.0, 1.0)["V_m3"] == pytest.approx(0.9041296601282299, rel=1e-15)
    gmsh.initialize(["-noenv"])
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        a = gmsh.model.occ.addCylinder(-0.5, 0, 0, 1.0, 0, 0, 0.5)
        b = gmsh.model.occ.addCylinder(0, 0, -0.5, 0, 0, 1.0, 0.5)
        o, _ = gmsh.model.occ.fuse([(3, a)], [(3, b)])
        gmsh.model.occ.synchronize()
        V = sum(gmsh.model.occ.getMass(3, t) for d, t in o if d == 3)
    finally:
        gmsh.finalize()
    assert abs(V / 0.9041296601282299 - 1) <= 1e-6


def test_TECH_B_kolejnosc(tmp_path):
    from arcflash.k08_2 import K082Error, sprawdz_kolejnosc
    def plik(tz, tp):
        p = tmp_path / f"p_{tz[11:13]}_{tp[11:13]}.jsonl"
        p.write_text("\n".join(json.dumps({"zadanie": "K08.2", "rodzaj": r, "czas": c}) for r, c in
                               (("zamrozenie_przed_E3", tz), ("pobranie_S07", tp))) + "\n", encoding="utf-8")
        return p
    zr = lambda s: {"pobrano": {"start": s}}   # noqa: E731
    assert sprawdz_kolejnosc(plik("2026-01-01T06:00:00+01:00", "2026-01-01T07:00:00+01:00"), zr("2026-01-01T06:30:00+01:00"))
    for tz, tp, ts in (("2026-01-01T07:00:00+01:00", "2026-01-01T06:00:00+01:00", "2026-01-01T06:30:00+01:00"),
                       ("2026-01-01T06:00:00+01:00", "2026-01-01T07:00:00+01:00", "2026-01-01T06:00:00+01:00")):
        with pytest.raises(K082Error) as e:
            sprawdz_kolejnosc(plik(tz, tp), zr(ts))
        assert e.value.kod == "E_KOLEJNOSC"


def test_TECH_C_etykiety():
    from arcflash.k08_2 import K082Error, sprawdz_karte
    wy = {"cytaty": {"c": {"strona": 1, "tekst": "t"}}, "wielkosci": {"L": 1.0}}
    ok = {"a": {"wartosc": 1.0, "klucz_wyciagu": "L", "pochodzenie": {"etykieta": "publikacja podaje", "cytat": "c"}},
          "b": {"wartosc": 2, "pochodzenie": {"etykieta": "wybór agenta", "uzasadnienie": "u", "wplyw": "w"}},
          "c": {"wartosc": 3, "pochodzenie": {"etykieta": "publikacja nie podaje", "zalozenie": "z", "wplyw": "w"}}}
    assert sprawdz_karte(ok, wy)["n_pol"] == 3
    zle = [({"a": {"wartosc": 1.0}}, "E_POCHODZENIE"),
           ({"b": {"wartosc": 2, "pochodzenie": {"etykieta": "wybór agenta", "uzasadnienie": "u"}}}, "E_ETYKIETA"),
           ({"c": {"wartosc": 3, "pochodzenie": {"etykieta": "publikacja nie podaje", "wplyw": "w"}}}, "E_ETYKIETA"),
           ({"d": {"wartosc": 3, "pochodzenie": {"etykieta": "inna"}}}, "E_ETYKIETA"),
           ({"a": {"wartosc": 1.1, "klucz_wyciagu": "L", "pochodzenie": {"etykieta": "publikacja podaje", "cytat": "c"}}}, "E_ZRODLO")]
    for k, kod in zle:
        with pytest.raises(K082Error) as e:
            sprawdz_karte(k, wy)
        assert e.value.kod == kod, k
