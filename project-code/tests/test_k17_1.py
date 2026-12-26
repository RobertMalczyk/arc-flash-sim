"""Testy K17.1 (C4): T19, T28, T53, T27 i raport pracy AI. Spec. raporty/K17_1_specyfikacja.md.

Opcja --k171-run-dir: zapisany przebieg; bez opcji świeży (dev) w katalogu tymczasowym. Test ma własne rachunki: porównanie liczb
z results.json startów, JUnit XML regresji, tokeny z transkryptów i ceny przepisane z publicznego cennika.
"""
import collections
import copy
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from arcflash import k17_1 as M

ROOT = Path(__file__).resolve().parents[1]
SESJE = Path.home() / ".claude/projects/PROJECT-SESSIONS"
KONF = json.loads((ROOT / "inputs/przypadki/C4/odtworzenie.json").read_text(encoding="utf-8"))
LS = json.loads((ROOT / KONF["lista_startow"]).read_text(encoding="utf-8"))
KL = json.loads((ROOT / KONF["klasyfikacja"]).read_text(encoding="utf-8"))
REJ = [json.loads(x) for x in (ROOT / "rejestr/praca_ai.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
# publiczny cennik API, odczyt 2026-12-22 (USD za milion tokenów): wejście, zapis 5 min, zapis 1 h, odczyt pamięci, wyjście
CENY = {"claude-opus-5-5": (4, 5, 8, 0.2, 20), "claude-opus-5-6": (4, 5, 8, 0.2, 20), "claude-fable-5-2": (8, 10, 16, 0.2, 40)}


def j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(scope="session")
def r(k171_run):
    return k171_run[1]


@pytest.fixture(scope="session")
def praca(k171_run):
    return j(k171_run[0] / "praca_ai.json")


def test_zapis_przebiegu(k171_run):
    out, r = k171_run
    assert r["spec"]["sha256"] == sha(ROOT / "raporty/K17_1_specyfikacja.md")
    assert {p: sha(ROOT / p) for p in r["wejscia_sha256"]} == r["wejscia_sha256"] and len(r["wejscia_sha256"]) == 13
    assert {n: sha(out / n) for n in r["pliki_sha256"]} == r["pliki_sha256"] and len(r["pliki_sha256"]) == 4
    assert r["etykieta"] == "pełne biegi V3 poza P1 nie były powtarzane"


def test_werdykty(r):
    assert (r["T19"]["status"], r["T28"]["status"], r["T53"]["status"], r["T27"]["status"]) == ("PASS", "PASS", "PASS", "BLOCKED")
    assert {k for k, v in r["T19"].items() if isinstance(v, dict)} == {"A1", "A2", "A3", "A4", "B", "C", "D"}
    assert all(v["status"] == "PASS" for v in r["T19"].values() if isinstance(v, dict))
    assert r["T27"]["klasa"] == "brak_danych" and r["T27"]["odblokowanie"]


def test_X(r):
    ocz = ["NIEPOROWNYWALNE", "FAIL", "PASS", "FAIL", "FAIL", "FAIL", "FAIL", "FAIL", "E_CYTAT", "E_KLASA", "E_KLASA", ["nieustalony", True], 0.0,
           "PASS", "FAIL", False, "FAIL"]
    assert [k.split()[0] for k in r["X"]] == [f"X{i}" for i in range(1, 18)]
    assert [v["wynik"] for v in r["X"].values()] == ocz and all(v["status"] == "PASS" for v in r["X"].values())


# ---------------- T19 ----------------
CZASY = {"wall_time_s", "czas_przebiegu_s", "vtk.czas_s", "czas_s", "audyt.n_otwarc", "audyt_otwarc.n"}


def plaskie(o, p=()):
    """Liczby wyniku; run_id w nazwie pola (np. REF-BOX-20261222T0424…) zastąpiony pozycją pola w słowniku."""
    if isinstance(o, dict):
        for i, (k, v) in enumerate(o.items()):
            yield from plaskie(v, p + (f"przebieg_{i}" if re.search(r"-2026\d{4}T\d{6}", str(k)) else str(k),))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from plaskie(v, p + (str(i),))
    elif type(o) in (int, float):
        yield ".".join(p), o


def test_starty_wlasny_rachunek(r):
    """Logi pytest i liczby obu startów czytane tu niezależnie; odmowy tylko tam, gdzie zapowiedziane, z kodem E_ZAMROZENIE."""
    K = [ROOT / k for k in KONF["starty"]]
    S = [j(k / "start.json") for k in K]
    assert K[0] != K[1] and S[0]["do"] < S[1]["od"]
    assert S[0]["hash_wejsc"] == S[1]["hash_wejsc"] and S[0]["code_sha256"] == S[1]["code_sha256"] == r["code_sha256"]
    assert S[0]["testy_sha256"] == S[1]["testy_sha256"] and S[0]["env"] == S[1]["env"]
    odmowy = {"k082", "k083", "k083b", "k083d"}
    n_liczb, naj, n_testow = 0, 0.0, [0, 0]
    for e, d in LS["swieze"].items():
        wart = []
        for i, k in enumerate(K):
            log = (k / f"{e}.txt").read_text(encoding="utf-8")
            pad = re.findall(r"(?m)^FAILED \S+::(\w+)", log)
            assert pad == (["test_K1_zamrozenie"] if e in odmowy else []), (e, pad)
            assert "E_ZAMROZENIE" in log or e not in odmowy
            assert not re.search(r"\d+ (error|skipped)", log.splitlines()[-1]), e
            n_testow[i] += int(re.search(r"(\d+) passed", log.splitlines()[-1]).group(1))
            p = next(x["przebieg"] for x in S[i]["etapy"] if x["etap"] == e)
            wart.append(dict(plaskie(j(k / p / "results.json"))))
        if e in ("k026", "k027"):
            continue
        a, b = wart
        assert set(a) == set(b), e
        for x in a:
            if x in CZASY or x.startswith("czas_s."):
                continue
            n_liczb += 1
            if a[x] != b[x] and not (math.isnan(a[x]) and math.isnan(b[x])):
                naj = max(naj, abs(a[x] - b[x]) / max(abs(a[x]), abs(b[x])))
    assert naj <= 0.01
    assert n_liczb == r["T19"]["A3"]["n_liczb"] and naj == pytest.approx(r["T19"]["A3"]["max_roznica"], abs=1e-15)
    assert n_testow == [s["testy_passed"] for s in r["T19"]["A1"]["starty"]]


def test_starty_wobec_odebranych(r):
    """A4 własnym rachunkiem: start 1 wobec ostatnich odebranych przebiegów z INDEX, pola wspólne."""
    ost = {}
    for ln in (ROOT / "runs/INDEX.jsonl").read_text(encoding="utf-8").splitlines():
        d = json.loads(ln)
        if d["status"].startswith("ODEBRANY") or d["status"] == "DEV_DIAGNOZA":
            ost["k" + d["run_id"].rsplit("-", 2)[0][1:].replace(".", "").lower()] = d["run_id"]
    k = ROOT / KONF["starty"][0]
    prz = {e["etap"]: e["przebieg"] for e in j(k / "start.json")["etapy"]}
    n, naj, etapy = 0, 0.0, 0
    for e in set(prz) - {"k026", "k027", "k072", "k081", "k083", "k083b"}:
        a, b = (dict(plaskie(j(p / "results.json"))) for p in (k / prz[e], ROOT / "runs" / ost[e]))
        wsp = [x for x in set(a) & set(b) if x not in CZASY and not x.startswith("czas_s.")]
        assert wsp, e
        n, etapy = n + len(wsp), etapy + 1
        naj = max([naj, *(abs(a[x] - b[x]) / max(abs(a[x]), abs(b[x])) for x in wsp if a[x] != b[x] and not (math.isnan(a[x]) and math.isnan(b[x])))])
    A4 = r["T19"]["A4"]
    assert naj <= 0.01 and naj == pytest.approx(A4["max_roznica"], abs=1e-15) and (n, etapy) == (A4["n_liczb"], A4["etapy"])


def test_swieze_przebiegi_sa_swieze(r):
    """Świeży przebieg powstał w czasie startu i nie jest kopią odebranego."""
    for k in KONF["starty"]:
        s = j(ROOT / k / "start.json")
        for e in s["etapy"]:
            q = j(ROOT / k / e["przebieg"] / "results.json")
            if "started" in q:
                assert s["od"][:19] <= q["started"][:19] <= s["do"][:19], e["etap"]
            assert e["przebieg"].split("/")[-1] not in {p.name for p in (ROOT / "runs").iterdir()}


def test_wyjatki_ograniczone():
    """Wyjątki nie rosną po cichu: dokładnie te ze specyfikacji."""
    w = lambda k: {e for e, d in LS["swieze"].items() if k in d}
    assert w("oczekiwane_odmowy") == {"k082", "k083", "k083b", "k083d"} and w("pominiete") == {"k027"}
    assert w("bez_porownania") == {"k026", "k027"} and w("porownanie_z_odebranym") == {"k072", "k081", "k083", "k083b"}
    assert set(LS["pola_bez_porownania"]) == CZASY | {"czas_s.*"}
    assert {e: d["inne_werdykty_niz_odebrany"] for e, d in LS["swieze"].items() if "inne_werdykty_niz_odebrany" in d} == dict.fromkeys(
        ("k082", "k083d"), ["kontrole.K1.status", "odbior.T35", "odbior.przebieg"])


def test_scena(r):
    n, o = ROOT / KONF["scena_ponowna"], ROOT / "runs/K14.3c-20261218T190444-f715b530"
    pl = ["film/arc_flash_combined.mp4", "film/arc_flash_pressure.mp4", "film/arc_flash_temperature.mp4", "indeks_klatek.csv", "wykresy_dane.csv"] + \
         [f"plansze/plansza_{i}.png" for i in range(1, 5)]
    assert [sha(n / f) for f in pl] == [sha(o / f) for f in pl]
    q = j(n / "results.json")
    h = hashlib.sha256()
    for p in sorted((ROOT / "arcflash").glob("*.py")):
        if p.name not in ("k17_1.py", "k17_2.py"):
            h.update(p.name.encode() + b"\0" + p.read_bytes())
    assert n != o and q["kod_filmu_sha256"] == h.hexdigest() and q["test"] is False and q["started"] > "2026-12-22" and q["podpis_run_id"] == o.name
    assert q["status_filmu"] == "PASS" and set(q["kontrole_status"].values()) == {"PASS"} and len(q["kontrole_status"]) >= 12
    # klatki powstały od nowa: czas plików w oknie ponownego przebiegu
    kl = list((n / "klatki").rglob("*.png"))
    od = __import__("datetime").datetime.fromisoformat(q["started"]).timestamp()
    assert len(kl) > 100 and min(p.stat().st_mtime for p in kl) >= od - 1
    assert r["T19"]["B"]["n_zgodnych"] == len(pl)


def test_panel(r):
    a, b = ROOT / "runs/K15.4a-20261216T114509-f732f38d/ccx/dyn", ROOT / "runs/K15.4b-20261216T142607-d2219541/T09/h2"
    for f in ("fea.inp", "material.inp", "obciazenie_amp.inp", "obciazenie_cload.inp"):
        assert (a / f).read_bytes() == (b / f).read_bytes()

    def u(p):
        t = p.read_text(encoding="utf-8")
        return {float(x): float(y) for x, y in re.findall(r"set PUNKT and time\s+(\S+)\s+\d+\s+\S+\s+(\S+)", t)}
    ua, ub = u(a / "dyn.dat"), u(b / "t09_h2.dat")
    assert len(ua) == r["T19"]["D"]["chwile_wspolne"] == 100 and all(ua[t] == ub[t] for t in ua)
    assert max(map(abs, ub.values())) * 1e3 == pytest.approx(6.44275, abs=5e-6)


def test_P1(r):
    c = r["T19"]["C"]
    n, o = ROOT / "runs/K14.3a-20261217T134353-8084ebee/cfd/P1/case", ROOT / "runs/K15.3b-20261215T141402-1e058d57/cfd/P1/case"
    for f in ("0.05/p", "0.1/T", "0.1/U"):
        assert sha(n / f) == sha(o / f)
    assert c["n_plikow_pol"] == 89 and c["niezgodne"] == [] and c["max_roznica"] == 0 and c["chwile"] == 11


# ---------------- T28 ----------------
def test_regresje_wlasny_odczyt(r):
    kat = [ROOT / k for k in KONF["regresje"]]
    assert kat[0] != kat[1]
    zest = []
    for k in kat:
        kod = j(k / "kod.json")
        assert kod["code_sha256"] == r["code_sha256"] and not any(kod["kody_wyjscia"]) and kod["dodatkowe"] == []
        licz, nazwy, pliki = collections.Counter(), set(), set()
        for p in sorted(k.glob("czesc_*.xml")):
            for tc in ET.parse(p).getroot().iter("testcase"):
                licz["zle" if len([c for c in tc if c.tag in ("failure", "error", "skipped")]) else "ok"] += 1
                nazwy.add((tc.get("classname"), tc.get("name")))
                pliki.add(tc.get("classname").split(".")[1] + ".py")
        assert licz["zle"] == 0 and licz["ok"] == len(nazwy) >= 1852
        assert pliki == {p.name for p in (ROOT / "tests").glob("test_*.py")} - {"test_k14_4.py", "test_k17_1.py", "test_k17_2.py"}
        zest.append(nazwy)
    assert zest[0] == zest[1]
    assert [x["passed"] for x in r["T28"]["regresje"]] == [len(z) for z in zest]
    pocz = [min(t.get("timestamp") for p in k.glob("czesc_*.xml") for t in ET.parse(p).getroot().iter("testsuite")) for k in kat]
    czas = j(kat[0] / "kod.json")["czas_s"]
    D = __import__("datetime").datetime.fromisoformat
    assert (D(pocz[1]) - D(pocz[0])).total_seconds() >= czas - 10             # druga regresja zaczęła się po pierwszej


def test_kopia_regresji_odrzucona(tmp_path):
    """Kopia pierwszej regresji z innymi bajtami, podana jako druga, daje FAIL; prawdziwa para PASS."""
    import shutil
    k = tmp_path / "kopia"
    shutil.copytree(ROOT / KONF["regresje"][0], k)
    with open(k / "czesc_1.xml", "a", encoding="utf-8") as f:
        f.write("\n")
    a = M.regresje(KONF, {}, tmp_path / "a")
    b = M.regresje({**KONF, "regresje": [KONF["regresje"][0], str(k)]}, {}, tmp_path / "b")
    assert (a["status"], a["osobne"]) == ("PASS", True) and (b["status"], b["osobne"]) == ("FAIL", False)
    assert [x["status"] for x in b["regresje"]] == ["PASS", "PASS"]


def test_aktywne_etapy(r):
    """Każdy odebrany etap INDEX (ostatni wpis, bez zastąpionych) jest w regresji i ma przydział w zakresie odtworzenia."""
    st, ost = {}, {}
    for ln in (ROOT / "runs/INDEX.jsonl").read_text(encoding="utf-8").splitlines():
        d = json.loads(ln)
        st[d["run_id"]] = d["status"]
    for x, s in st.items():
        if s.startswith("ODEBRANY") or s == "DEV_DIAGNOZA":
            ost[x.rsplit("-", 2)[0]] = x
    ost = {k: v for k, v in ost.items() if k not in ("K17.1", "K17.2")}
    assert r["T28"]["aktywne_etapy"] == len(ost) == sum(r["zakres"].values()) and r["T28"]["etapy_bez_testu"] == {}
    assert r["T28"]["probki_zgodne"] == 9 and r["T28"]["falszywe_PASS"] == [] and list(r["T28"]["X"].values()) == ["PASS", "PASS"]


# ---------------- T53 i raport pracy AI ----------------
@pytest.fixture(scope="session")
def wlasne_tokeny():
    """Niezależny odczyt transkryptów do długości zapisanej w tabeli: message.id raz w projekcie; kompaktowanie osobno."""
    T = j(ROOT / KONF["tabela_sesji"])
    tok, ids = collections.defaultdict(lambda: [0] * 5), {}
    for s in T["sesje"]:
        for q in [{"plik": None, **s}] + s["pliki_agentow"]:
            p = SESJE / f"{s['sesja']}.jsonl" if q["plik"] is None else SESJE / s["sesja"] / q["plik"]
            b = p.read_bytes()[:q["bajty"]]
            assert hashlib.sha256(b).hexdigest() == q["sha256"], p
            L = [json.loads(x) for x in b.decode("utf-8").splitlines() if x.strip()]
            po = {x.get("uuid"): x for x in L}
            for x in L:
                if q["plik"] and q["plik"].endswith(".record"):
                    a = x.get("attachment")
                    if not (isinstance(a, dict) and a.get("type") == "model_call" and "came" in a):
                        continue
                    y = x
                    while "sent" not in (y.get("attachment") or {}):
                        y = po[y["parentUuid"]]
                    i, m, u = "k" + x["uuid"], y["attachment"]["sent"]["model"], a["came"]["usage"]
                elif x.get("type") == "assistant":
                    i, m, u = x["message"]["id"], x["message"]["model"], x["message"]["usage"]
                else:
                    continue
                if i in ids:
                    continue
                ids[i] = m
                c = u.get("cache_creation") or {}
                for n, v in enumerate((u.get("input_tokens"), c.get("ephemeral_5m_input_tokens"), c.get("ephemeral_1h_input_tokens"),
                                       u.get("cache_read_input_tokens"), u.get("output_tokens"))):
                    tok[m][n] += v or 0
    return tok, ids


def test_T53_koszt_niezalezny(r, praca, wlasne_tokeny):
    tok, ids = wlasne_tokeny
    k = praca["koszt"]
    for m, v in k["modele"].items():
        assert v["wywolania"] == sum(x == m for x in ids.values()), m
        assert list(v["tokeny"].values()) == tok[m], m
        if m in CENY:
            assert v["koszt"] == pytest.approx(sum(a * b for a, b in zip(tok[m], CENY[m])) / 1e6, rel=0.01)
        else:
            assert v["koszt"] == "nieustalony" and v["taryfa"] is None and v["koszt_znany"] == 0
    assert set(k["modele"]) == set(tok) - {"<synthetic>"} and sum(tok["<synthetic>"]) == 0
    assert r["T53"]["deduplikacja"]["unikalne_wywolania"] == len(ids) == r["T53"]["wywolania_w_tabeli"]
    assert k["razem_czesc_znana"] == pytest.approx(sum(v["koszt_znany"] for v in k["modele"].values()))
    assert k["razem"] == ("nieustalony" if k["wywolania_nieustalone"] else k["razem_czesc_znana"])


def test_T53_braki_oznaczone(praca):
    k = praca["koszt"]
    pola = {b["pole"] for b in k["braki"]}
    assert k["cpu"] == "nieustalony" and k["czas_czlowieka_h"] is None and k["rozliczenie_dostawcy"] is None
    assert {"cpu", "czas_czlowieka_h", "rozliczenie_dostawcy"} <= pola and all(b["przyczyna"] for b in k["braki"])
    if k["wywolania_nieustalone"]:
        assert "razem" in pola


def test_bledy_ai(praca):
    b = praca["bledy"]
    n = KL["rejestr_do_wpisu"]
    rodz = {"blad_ai", "blad_AI", "wykryty_blad_AI", "blad_AI_wykryty", "blad_procesu"}
    wpisy = [i for i, x in enumerate(REJ[:n], 1) if x["rodzaj"] in rodz]
    assert sorted(x["wpis"] for x in b["lista"]) == sorted([*wpisy, 531]) and b["razem"] == len(wpisy) + 1 == sum(b["wykryl"].values())
    assert all(x["cytat"] in REJ[x["wpis"] - 1]["opis"] for x in b["lista"])
    assert {x["wpis"] for x in b["lista"] if x["wykryl"] == "czlowiek"} == {380, 531}
    assert b["procesowe"] + sum(b["techniczne"].values()) == b["razem"]
    inne = KL["inne_wpisy_o_bledach"]
    assert b["inne_wpisy"] == len(set(inne)) == 67 and not set(inne) & {x["wpis"] for x in b["lista"]} and b["inne_recenzent"] == 9
    assert all(REJ[i - 1]["wykonawca"].startswith("agent_blad") or re.search(r"(?i)b[łl][ęąea]d", REJ[i - 1]["opis"]) for i in inne)


def test_interwencje(praca):
    n = KL["rejestr_do_wpisu"]
    assert praca["interwencje"]["razem"] == sum(x["wykonawca"] in ("wlasciciel", "czlowiek", "czlowiek_decyzja", "czlowiek_dane") for x in REJ[:n])
    k = praca["interwencje"]["kategorie"]
    assert sum(k.values()) == praca["interwencje"]["razem"] and k["implementacyjna"] == 0 and k["zatrzymanie"] == 1
    assert praca["interwencje"]["polecenia_we_wpisach_AI"] == 11 and all(re.search("(?i)w[łl]a[śs]ciciel", REJ[i - 1]["opis"]) for i in KL["polecenia_we_wpisach_AI"])


def test_wskazniki_i_czas(praca):
    w = praca["wskazniki"]
    assert (w["pierwszy_raz"], w["ostrzej"], w["bez_interwencji"]) == ({"licznik": 65, "mianownik": 87, "surowo": 62}, {"licznik": 64, "mianownik": 87, "surowo": 61},
                                                                     {"licznik": 87, "mianownik": 87})
    c = praca["czas"]
    assert c["solver_V3_h"] == pytest.approx(23.891, abs=5e-4) and c["solver_V3_gorne_h"] == pytest.approx(24.824, abs=5e-4)
    assert c["solver_odebrane"]["bez_czasu"] == ["k054"] and 0 < c["agent_h"] < c["zegar_h"]


def test_przyklad(praca):
    e = praca["przyklad"]
    assert e["wykryty"] and e["stara_K"] < -1 <= e["nowa_K"] and e["prog_K"] == -1
    assert e["stara_K"] == pytest.approx(-52.11, abs=0.01) and e["nowa_K"] == pytest.approx(-0.032, abs=1e-3)


def test_raport_md_html(k171_run, praca, r):
    out = k171_run[0]
    md, html = ((out / f"praca_ai.{x}").read_text(encoding="utf-8") for x in ("md", "html"))
    for t in (md, html):
        assert "Arc Flash: raport pracy AI" in t and "raport wyników" not in t[:3000] and "None" not in t and "nan" not in t.lower().split()
        assert "pełne biegi V3 poza P1 nie były powtarzane" in t and "brak danych" in t and "To nie jest rachunek dostawcy" in t
        assert f"Jako błędy AI oznaczono w rejestrze {praca['bledy']['razem']} wpisów. To nie są wszystkie błędy" in t and "co najmniej 67 innych wpisów" in t
        assert "Przyczyny nie ustalono" in t and "Najostrzej, obie korekty razem" in t and "61/87 (70%)" in t
        assert f"{praca['koszt']['razem_czesc_znana']:,.2f}".replace(",", " ").replace(".", ",") in t
        assert t.count("65/87 (75%)") == 2 and "87/87 (100%)" in t


def test_P_powtorzenie(k171_run, tmp_path):
    """Ten sam kod i wejścia: raport bajtowo równy (bez run_id i czasu)."""
    if k171_run[1]["dev"]:
        pytest.fail("test P wymaga zapisanego przebiegu odbiorowego (--k171-run-dir)")
    b = M.run(tmp_path, dev=True)
    for f in ("praca_ai.json", "praca_ai.md", "praca_ai.html", "metryki_startow.csv"):
        assert (b / f).read_bytes() == (k171_run[0] / f).read_bytes(), f


# ---------------- reguły modułu na małych danych ----------------
@pytest.mark.parametrize("a,b,ocz", [(1.0, 1.0, 0.0), (100.0, 99.0, 0.01), (-100.0, 100.0, 2.0), (0.0, 1e-9, 1.0), (math.nan, math.nan, 0.0),
                                     (math.inf, math.inf, 0.0), (1.0, math.nan, math.inf), (1.0, math.inf, math.inf)])
def test_roznica(a, b, ocz):
    assert M.roznica(a, b) == pytest.approx(ocz)


def test_porownaj_metryki():
    p = M.porownaj_metryki
    assert p({"a": 1.0}, {"a": 1.0, "b": 2.0}, [], True)["status"] == "FAIL" and p({"a": 1.0}, {"a": 1.0, "b": 2.0}, [], False)["status"] == "PASS"
    assert p({"a": 1.0, "t": 1.0}, {"a": 1.0, "t": 9.0}, ["t"], True)["status"] == "PASS"
    assert p({}, {}, [], True)["status"] == "FAIL" and p({"a": 1.0}, {"b": 1.0}, [], False)["status"] == "FAIL"
    assert p({"a": 100.0}, {"a": 98.9}, [], True)["status"] == "FAIL" and p({"a": 100.0}, {"a": 99.1}, [], True)["status"] == "PASS"
    assert p({"a": 1.0}, {"a": math.nan}, [], True)["status"] == "FAIL"
    s = lambda x: {"a": 1.0, "s": x}
    assert p(s("PASS"), s("PASS"), [], True)["status"] == "PASS" and p(s("PASS"), s("BLOCKED"), [], False)["status"] == "FAIL"
    assert p(s("PASS"), s("FAIL"), [], False, ["s"])["status"] == "PASS" and p(s("PASS"), s("PASS"), [], False, ["s"])["status"] == "FAIL"
    assert p({"a": 1.0, "t": {"x": 1.0}}, {"a": 1.0, "t": {"y": 9.0}}, ["t.*"], True)["status"] == "PASS"


def test_run_id_w_nazwie_pola():
    a, b = ({"g": {f"K-2026122{d}T04240515405{i}-eb4fac35-af9{i}": float(i) for i in (1, 2)}} for d in (1, 2))
    assert M.liczby(a) == M.liczby(b) == {"g.K-<przebieg>#1": 1.0, "g.K-<przebieg>#2": 2.0}


def test_rozlaczne_okna():
    r = M.rozlaczne
    assert r((0, 1), (1, 2)) and r((5, 6), (1, 2)) and not r((0, 2), (1, 3)) and not r((0, 1), (0, 1)) and not r((0, 9), (2, 3))


@pytest.mark.parametrize("pole", ["code_sha256", "testy_sha256"])
def test_wersja_biezaca(pole):
    s = {"code_sha256": "a", "testy_sha256": {"t": "b"}}
    assert M.wersja_biezaca(s, "a", {"t": "b"}) and not M.wersja_biezaca({**s, pole: "x"}, "a", {"t": "b"})


def test_proba_k024_w_obu_startach():
    s = lambda k, n=20: {"etapy": [{"etap": "k024", "kod": k, "wynik": {"passed": n}}]}
    assert M.proba_k024([s(0), s(0)])["status"] == "PASS"
    assert {M.proba_k024(x)["status"] for x in ([s(0), s(1)], [s(1), s(0)], [s(0), s(0, 0)], [s(0)], [s(0), {"etapy": []}])} == {"FAIL"}


def test_scena_odmowy(tmp_path):
    """Zmiana jednego warunku ponownego filmu (status, podpis, kod, tryb testowy, konfiguracja) daje FAIL."""
    o = tmp_path / "ODEBRANY"
    n = tmp_path / "NOWY"
    for d in (o, n):
        for f in M.PLIKI_FILMU:
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_text(f, encoding="utf-8")
    (o / "results.json").write_text(json.dumps({"pliki_sha256": {f: sha(o / f) for f in M.PLIKI_FILMU}, "konfiguracja": {"sha256": "k"}}), encoding="utf-8")
    baza = {"konfiguracja": {"sha256": "k"}, "kod_filmu_sha256": M.kod_filmu(), "podpis_run_id": "ODEBRANY", "test": False, "status_filmu": "PASS", "kontrole_status": {"K1": "PASS"}}

    def st(**zm):
        (n / "results.json").write_text(json.dumps({**baza, **zm}), encoding="utf-8")
        return M.scena(n, o)["status"]
    assert st() == "PASS"
    assert {st(**z) for z in ({"konfiguracja": {"sha256": "x"}}, {"kod_filmu_sha256": "x"}, {"podpis_run_id": "x"}, {"test": True}, {"status_filmu": "FAIL"},
                              {"kontrole_status": {}}, {"kontrole_status": {"K1": "FAIL"}})} == {"FAIL"}
    assert M.scena(o, o)["status"] == "FAIL" if (o / "results.json").write_text(json.dumps({**baza, **j(o / "results.json")}), encoding="utf-8") else False
    (n / M.PLIKI_FILMU[3]).write_text("inny", encoding="utf-8")
    assert st() == "FAIL"


L1 = {"a": {"test": "t"}, "b": {"test": "t", "oczekiwane_odmowy": {"test_z": "E_Z"}}, "c": {"test": "t", "pominiete": {"x": "powód"}}}
S1 = {"etapy": [{"etap": "a", "kod": 0, "wynik": {"passed": 3}, "niezaliczone": [], "przebieg": "x"},
                {"etap": "b", "kod": 1, "wynik": {"passed": 3, "failed": 1}, "niezaliczone": ["test_z"], "przebieg": "x"},
                {"etap": "c", "kod": 0, "wynik": {"passed": 3, "deselected": 1}, "niezaliczone": [], "przebieg": "x"}]}


@pytest.mark.parametrize("i,zm", [(0, {"kod": 1}), (0, {"wynik": {}}), (0, {"wynik": {"passed": 3, "skipped": 1}}), (0, {"wynik": {"passed": 3, "error": 1}}),
                                  (0, {"przebieg": None}), (1, {"niezaliczone": ["test_y"]}), (1, {"niezaliczone": []}), (1, {"wynik": {"passed": 3, "failed": 2}}),
                                  (2, {"wynik": {"passed": 3}}), (0, {"wynik": {"passed": 3, "deselected": 1}}), (0, {"etap": "z"})])
def test_ocena_startu(i, zm):
    assert M.ocena_startu(S1, L1)["status"] == "PASS"
    s = copy.deepcopy(S1)
    s["etapy"][i].update(zm)
    assert M.ocena_startu(s, L1)["status"] == "FAIL"


def test_odmowa_wymaga_kodu(tmp_path):
    (tmp_path / "b.txt").write_text("AssertionError: inny błąd", encoding="utf-8")
    assert M.odmowy_z_kodem(tmp_path, L1) == ["b: brak E_Z"]
    (tmp_path / "b.txt").write_text("E_Z", encoding="utf-8")
    assert M.odmowy_z_kodem(tmp_path, L1) == []


@pytest.mark.parametrize("pole", ["hash_wejsc", "env", "code_sha256"])
def test_wejscia(pole):
    a = {"hash_wejsc": "1", "env": {"n": "1"}, "code_sha256": "2"}
    assert M.zgodnosc_wejsc(a, dict(a)) == "ZGODNE" and M.zgodnosc_wejsc(a, {**a, pole: "x"}) == "NIEPOROWNYWALNE"


def _fea(d, job, u, inp="*STEP\n*NODE PRINT, NSET=PUNKT\nU\n*END STEP\n", wej="x"):
    d.mkdir()
    for f in M.FEA_WEJ:
        (d / f).write_text(wej, encoding="utf-8")
    (d / f"{job}.inp").write_text(inp, encoding="utf-8")
    (d / f"{job}.dat").write_text("".join(f"\n displacements (vx,vy,vz) for set {z} and time  {t}\n\n   1 9.0 {v} 0.0\n" for z, t, v in u), encoding="utf-8")
    return d, job


def test_para_fea_na_malych_danych(tmp_path):
    A = _fea(tmp_path / "a", "a", [("PUNKT", 0.1, 1.0), ("INNY", 0.1, 5.0), ("PUNKT", 0.2, -2.0), ("PUNKT", 0.3, 0.5)])
    ok = [("PUNKT", 0.1, 1.0), ("PUNKT", 0.15, 1.5), ("PUNKT", 0.2, -2.0), ("PUNKT", 0.3, 0.5)]
    przyp = {"b": (dict(u=ok, inp="*STEP\n*NODE PRINT, NSET=PUNKT, FREQUENCY=9\nU\n*EL FILE\nS\n*END STEP\n"), "PASS"),
             "c": (dict(u=[ok[0], ("PUNKT", 0.2, -2.03), ok[3]]), "FAIL"), "d": (dict(u=ok, wej="y"), "FAIL"),
             "e": (dict(u=ok, inp="*STEP\n*DYNAMIC\n*NODE PRINT, NSET=PUNKT\nU\n*END STEP\n"), "FAIL"), "f": (dict(u=ok[:3]), "FAIL"),
             "g": (dict(u=[ok[0], ("PUNKT", 0.15, math.nan), *ok[2:]]), "FAIL")}
    for n, (kw, ocz) in przyp.items():
        assert M.para_fea(A, _fea(tmp_path / n, n, **kw))["status"] == ocz, n


def test_zdanie_odtworzenia_zalezy_od_werdyktu(r):
    t = copy.deepcopy(r["T19"])
    assert M.zdanie_odtworzenia({**t, "status": "PASS"}).startswith("Tak, w opisanym zakresie. Etapy")
    t.update(status="FAIL")
    t["B"]["status"] = "FAIL"
    z = M.zdanie_odtworzenia(t)
    assert z.startswith("Nie potwierdzono.") and "film końcowy" in z and "identyczne" not in z
    assert [M.proc(x) for x in (0.0, 1e-9, 0.0123)] == ["0%", "mniej niż 0,0001%", "1,2300%"]


def _ses(model="m", uwagi="", tok=1_000_000):
    return {"sesje": [{"sesja": "s", "grupy": [{"model": model, "uwagi": uwagi, "rodzaj": "sesja", "wywolania": 2, "tokeny": dict.fromkeys(M.KAT, tok)}]}]}


TAR = [{"model": "m", "taryfa_id": "T", "wersja": "v1", "stawki": dict(zip(M.KAT, (1, 2, 3, 4, 5)))}]


def test_koszt_grup():
    k = M.koszt_grup(_ses(), TAR)
    assert k["razem"] == k["modele"]["m"]["koszt"] == pytest.approx(15) and M.nieoznaczone(k) == []
    assert M.nieoznaczone({**k, "braki": []}) == ["koszt.cpu", "koszt.czas_czlowieka_h", "koszt.rozliczenie_dostawcy"]
    for s in (_ses(uwagi="speed=fast"), _ses(model="inny")):
        k = M.koszt_grup(s, TAR)
        assert k["razem"] == "nieustalony" and k["razem_czesc_znana"] == 0 and k["wywolania_nieustalone"] == 2 and M.nieoznaczone(k) == []
        assert next(iter(k["modele"].values()))["tokeny"]["output"] == 1_000_000
    assert M.koszt_grup(_ses("<synthetic>", tok=0), TAR)["wywolania"] == 0
    with pytest.raises(M.K171Error, match="E_TOKENY"):
        M.koszt_grup(_ses("<synthetic>"), TAR)


def test_zlicz_deduplikacja():
    """Dwa zdarzenia po 100 tokenów i kopia pierwszego, także w innym pliku: razem 200."""
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import sesje
    t = {**dict.fromkeys(M.KAT, 0), "output": 100}
    g, n = sesje.zlicz([("s1", "sesja", {"wyw": [["E1", "m", t, []], ["E1", "m", t, []]]}), ("s2", "sesja", {"wyw": [["E1", "m", t, []], ["E2", "m", t, []]]})])
    assert sum(x["tokeny"]["output"] for v in g.values() for x in v) == 200 and sum(x["wywolania"] for v in g.values() for x in v) == 2
    assert n == {"linie_z_usage": 4, "unikalne_wywolania": 2, "powtorzone_linie": 2, "konflikty_usage": 0, "powtorzenia_miedzy_plikami": 1}
    assert sesje.zlicz([("s", "sesja", {"wyw": [["E1", "m", t, []], ["E1", "m", {**t, "output": 9}, []]]})])[1]["konflikty_usage"] == 1


def test_wskazniki_odmowa():
    t = "za pierwszym razem 1/2 (surowo 1/2); w wariancie ostrzejszym 1/2 (0/2); bez interwencji implementacyjnej 2/2"
    assert M.wskazniki(t)["ostrzej"] == {"licznik": 1, "mianownik": 2, "surowo": 0}
    with pytest.raises(M.K171Error, match="E_WSKAZNIK"):
        M.wskazniki(t + t)


def _mini():
    R = [{"rodzaj": "blad_ai", "opis": "wykryte testem X1", "czas": "c", "zadanie": "z", "wykonawca": "agent"},
         {"rodzaj": "decyzja", "opis": "d", "czas": "c", "zadanie": "z", "wykonawca": "wlasciciel"}]
    k = {**KL, "rejestr_do_wpisu": 2, "inne_wpisy_o_bledach": [], "inne_wskazane_przez_recenzenta": [], "bledy": {"1": ["test", "techniczny", "wykryte testem"]}, "bledy_dodatkowe": {},
         "interwencje": {**{c: [] for c in KL["kategorie_interwencji"]}, "strategiczna": [2]}}
    return R, k


@pytest.mark.parametrize("bledy,kod", [({"1": ["test", "techniczny", "wykryte"]}, "E_CYTAT"), ({"1": ["nikt", "techniczny", "wykryte testem"]}, "E_CYTAT"),
                                       ({}, "E_KLASA"), ({"1": ["test", "techniczny", "wykryte testem"], "2": ["test", "techniczny", "wykryte testem"]}, "E_KLASA")])
def test_klasyfikacja_odmowy(bledy, kod):
    R, k = _mini()
    assert M.bledy_ai(R, k)["razem"] == 1 and M.interwencje(R, k)["razem"] == 1
    with pytest.raises(M.K171Error, match=kod):
        M.bledy_ai(R, {**k, "bledy": bledy})


def test_inne_wpisy_odmowy():
    """Inny wpis o błędzie: nie może być już policzony ani nie mówić o błędzie AI."""
    R, k = _mini()
    R[1]["opis"] = "Błąd AI w teście"
    assert M.bledy_ai(R, {**k, "inne_wpisy_o_bledach": [2]})["inne_wpisy"] == 1
    for inne in ([1], [2, 2], [3]):
        with pytest.raises(M.K171Error, match="E_KLASA"):
            M.bledy_ai(R, {**k, "inne_wpisy_o_bledach": inne})
    R[1]["opis"] = "zwykły wpis"
    with pytest.raises(M.K171Error, match="E_KLASA"):
        M.bledy_ai(R, {**k, "inne_wpisy_o_bledach": [2]})


def test_interwencja_podwojna():
    R, k = _mini()
    with pytest.raises(M.K171Error, match="E_KLASA"):
        M.interwencje(R, {**k, "interwencje": {**k["interwencje"], "dane": [2]}})


def test_przydzial_etapow():
    """Każdy aktywny etap ma dokładnie jeden przydział: świeży, tylko zapisany albo z solverem."""
    z = [set(LS[x]) for x in ("swieze", "tylko_zapisane", "solver")]
    a = set(M.aktywne_etapy())
    assert set.union(*z) == a and sum(map(len, z)) == len(a)
