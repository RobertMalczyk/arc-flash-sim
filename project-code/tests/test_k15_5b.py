"""Testy K15.5b (bramka C2): plik blokad v2, klasyfikacja pól kart (R25.2), wpływ z karty (U3), dane sceny (U4), audyt i długi
K15.5 (U5). Spec. raporty/K15_5b_specyfikacja.md, część A (A6–A8).

Opcja --k155b-run-dir: zapisany przebieg; bez opcji świeży przebieg w katalogu tymczasowym poza projektem (ok. 30 s).
Test ma własną kopię tabeli wejść, kluczy i etykiet ze spec. oraz własne parsery (serie z wejść, rejestry JSONL, karty, K15.1, CSV).
Klasyfikację pól przelicza niezależnie z kart i K15.1. Ponowna ocena M18 na zapisanych wejściach X do katalogu tymczasowego.
"""
import csv
import datetime as dt
import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

from arcflash import ocena
from arcflash import k15_5 as M5
from arcflash import k15_5b as M
from arcflash.k00 import ROOT

SPEC = "raporty/K15_5b_specyfikacja.md"
SPEC_SHA = "26d5477ec221d0abe848bbb9b7b794ad5db7cf1d1afd88ad2313183ca1050299"   # praca_ai 2026-12-17T07:33:36 (R6: przypięty)
K151, K153C = "K15.1-20261214T113432-985fad8d", "K15.3c-20261216T074758-02280148"
K154A, K154B = "K15.4a-20261216T114509-f732f38d", "K15.4b-20261216T142607-d2219541"
BLOK = "inputs/przypadki/V3-DEMO/k15_5b_blokady.json"
WEJSCIA_SPEC = {   # spec. A2 (własna kopia)
    f"runs/{K153C}/sondy_cisnienia.csv": "66a2f70f3294d9ca59f863027f7d8600d4e59896cfc322ba8a703fd074a1860a",
    f"runs/{K153C}/sensor.json": "ee35d17b40105a1023bbf52106f293ea91621ba1df6ca866e6c381f94dde0765",
    f"runs/{K153C}/results.json": "6a542788a136010dceba97a5278ebae84c1ea15b55d19c34ade93b32205fbfea",
    f"runs/{K154A}/przebieg_u.csv": "9716f80645d428764970610dd8ea9abe22b9af00b01636e43b95bd15f503da54",
    f"runs/{K154A}/results.json": "267c59c85247178bee9942975aa9f9e3f8f50cb2ad0a013d36a0e0b3a7ed54ab",
    f"runs/{K154B}/results.json": "f361a3a7e858d65dd785de14f7528ba6c315faa2fdc403755dbd589500719a48",
    f"runs/{K151}/results.json": "e07cf73a3c307da4811ee0dd6e874abee0de64e89422b26553a3a1d952c64931",
    f"runs/{K151}/wielkosci_V3.csv": "75d37bfe78aea5b9f5ad1f983405f4368c43ecb7cf49b42a46cd8cc68308dd1e",
    BLOK: "3f29f50f01e899a80792f9686d4df9d1a98d1c5d265f289a66564ce433011ce8",
    "zrodla/karty_V3/DEMO-V3.json": "1871fb9ac7022200ae0dd7dbbc0ef18c17ab4fdb239161cd79631454aa022de7",
    "zrodla/karty_V3/NIST-2-19.json": "6381a1523ab9abd5d5a54aa9d7f02c1a316d55b20d2e3b374e620118b4cc8f35",
    "zrodla/karty_V3/TOGAY.json": "b99d7b7c6d49767615e547338682ec88afaba1f8933662921d6d07ae956297c3",
    "arcflash/ocena.py": "a34f2cb261112a8051008c5bf799c869bb5f788915c91b270bcfca435abade6e",
    "runs/ZAMROZENIE-E3-20261214T065508-035d5a14/zamrozenie_E3.json": "a45aaa4af03b5e1719f772dfe501b39dfcbe545fc32d940a6e6aa5315dd5b7f6",
}
KARTY = {"S08": "zrodla/karty_V3/NIST-2-19.json", "S04": "zrodla/karty_V3/TOGAY.json"}
SONDY = ("S1_wyl", "S2_luk", "S3_panel")
PRZYPISANIE = {74: ("p", "EXP", ("pik_dp", "impuls_dp", "nrmse"), 9), 77: ("p", "NUM", ("pik_dp",), 3),
               76: ("u", "EXP", ("u_dyn",), 1), 75: ("u", "EXP", ("u_res",), 1), 78: ("u", "NUM", ("u_max",), 1)}
KAT = ("znany_blad", "decyzja_zakresu", "brak_danych", "warunek_techniczny")
ETYK = {"EXP": "pokaz techniczny, EXP BLOCKED", "NUM": "NUM BLOCKED: brak wartości CFD/FEA autorów"}   # spec. A4
KOL = ["wiersz", "etap", "test", "wariant", "etykieta", "wielkosc", "W", "cel", "obserwacje", "metryki", "n_rekordow", "werdykt",
       "kod_M18", "przyczyna_1_znany_blad", "przyczyny_pozostale", "n_przyczyn", "odblokowanie_dane", "odblokowanie_od_kogo",
       "etykieta_sceny", "zastrzezenie_T09"]
T51_OCZ = {"S1_wyl|EXP": ("PASS", None), "S2_luk|EXP": ("FAIL", None), "S3_panel|EXP": ("BLOCKED", "E_PRZEDZIAL"),
           "S2_luk|NUM": ("PASS", None)}
PODMIANY = {"X1": "sensor_id", "X2": "typ_cisnienia", "X3": "rodzina", "X4": "t_zaplonu_s"}
X_OK = ("X5", "X6", "X7", "X8", "X9", "X10", "X11", "X12", "X13", "X14", "X15", "X16", "X17", "X18", "X19", "X20", "X21")
UZUP1 = "raporty/K15_5b_specyfikacja_uzupelnienie_1.md"
UZUP1_SHA = "cf7f9cdaba9c7c36f62cf3c9d3383df553a33787cbc82f6b9341fd2ac20245cd"   # praca_ai 2026-12-17 (decyzja po recenzji faza 1)


def _sha(p: Path) -> str | None:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def _j(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _rej(p: Path) -> list:
    return [json.loads(ln) for ln in Path(p).read_text(encoding="utf-8").splitlines() if ln.strip()]


def _kanon(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _czas(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s)


def _seria_p_spec(s: str) -> str:
    p0 = float(_j(ROOT / f"runs/{K153C}/sensor.json")["p0_Pa"])
    wiersze = []
    with open(ROOT / f"runs/{K153C}/sondy_cisnienia.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter=";"):
            if row["sensor_id"] == s:
                wiersze.append(f"{row['t_s']},{row['p_Pa']}")
    return "t_s,p_abs_Pa\n" + f"0.0,{p0!r}\n" + "".join(w + "\n" for w in wiersze)


def _seria_u_spec() -> str:
    L = (ROOT / f"runs/{K154A}/przebieg_u.csv").read_text(encoding="utf-8").splitlines()
    h = L[0].split(",")
    i_t, i_u = h.index("t_s"), h.index("u_c_m")
    return "t_s,u_y_m\n0.0,0.0\n" + "".join(f"{r.split(',')[i_t]},{r.split(',')[i_u]}\n" for r in L[1:] if r.strip())


def _klucze_spec() -> dict:
    sensor = _j(ROOT / f"runs/{K153C}/sensor.json")
    r4a = _j(ROOT / f"runs/{K154A}/results.json")
    rodzina = _j(ROOT / "zrodla/karty_V3/DEMO-V3.json")["case_id"]
    kl = {s: {"rodzina": rodzina, "przypadek": "P1", "sensor_id": s, "wielkosc": "p", "typ_cisnienia": "wzrost_od_zaplonu",
              "typ_obserwacji": "wartosc_lokalna", "odniesienie": "p_abs(t_zapłonu) = p₀ = 102100.0 Pa (internalField 0/p K15.3b)",
              "jednostka": "Pa", "frame_id": "V3-rama-1", "xyz_rama_m": sensor["sondy"][s]["xyz_rama_m"], "t_zaplonu_s": 0.0,
              "okno_s": [0.0, 0.1]} for s in SONDY}
    kl["U_C"] = {"rodzina": rodzina, "przypadek": "P1", "sensor_id": "U_C", "wielkosc": "u", "typ_cisnienia": "nie_dotyczy",
                 "typ_obserwacji": "przebieg_u_t",
                 "odniesienie": "u_y węzła 1265 (środek panelu) względem położenia początkowego (spoczynek w t = 0)",
                 "jednostka": "m", "frame_id": "V3-rama-1", "xyz_rama_m": r4a["punkt"]["xyz_m"], "t_zaplonu_s": 0.0, "okno_s": [0.0, 0.1]}
    return kl


def _klucz_rowny(a: dict, b: dict) -> bool:
    if set(a) != set(b):
        return False
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, list):
            if len(x) != len(y) or any(abs(float(p) - float(q)) > 1e-9 for p, q in zip(x, y)):
                return False
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            if abs(float(x) - float(y)) > 1e-9:
                return False
        elif x != y:
            return False
    return True


# ---- niezależne przeliczenie klasyfikacji (spec. A3) ----
def _karty() -> dict:
    return {s: _j(ROOT / rel) for s, rel in KARTY.items()}


def _wymagane(karta: dict, s: str) -> list:
    out = []
    for f, v in karta["pola"].items():
        po = v.get("pochodzenie") or {}
        b, w = po.get("brak"), po.get("wplyw")
        if v.get("wartosc") is None or (isinstance(b, str) and b.strip() not in ("", "—")) or (isinstance(w, str) and w.strip() not in ("", "—")):
            out.append(f"{s}:{f}")
    return out


def _k151() -> dict:
    """{(W, S, pole): brak} z results.json K15.1."""
    wk = _j(ROOT / f"runs/{K151}/results.json")["kontrole"]["K5"]["wielkosci"]
    return {(W, s, b["pole"]): b for W, v in wk.items() for s, z in v["zrodla"].items() for b in z["braki"]}


def _braki_csv() -> dict:
    with open(ROOT / f"runs/{K151}/wielkosci_V3.csv", encoding="utf-8", newline="") as f:
        return {r["ID"]: [x.strip() for x in r["braki"].split(";") if x.strip()] for r in csv.DictReader(f)}


def _rozwin(bc: dict, Ws: list) -> list:
    out = []
    for W in Ws:
        for b in bc[W]:
            out.append(b)
            s, pole = b.split(":", 1)
            if pole in bc:
                out += [x for x in bc[pole] if x.startswith(s + ":")]
    return out


def _oczekiwane_przyczyny(wb: dict, blok: dict, karty: dict, k151: dict, bc: dict) -> list:
    """Identyfikatory przyczyn w kolejności spec. A3 (kategorie; brak danych: K15.1 wielkości W, pozostałe K15_1, karta)."""
    spoza = [(k, (blok["wspolne"].get(k) or wb.get("przyczyny_wlasne", {}).get(k))["kategoria"]) for k in wb["przyczyny_spoza_K15_1"]]
    wlasne = _rozwin(bc, wb["W"])
    inne = [p for g in wb["klasyfikacja_pol"] if g["klasa"] == "K15_1" for p in g["pola"] if p not in wlasne]
    karta = [p for g in wb["klasyfikacja_pol"] if g["klasa"] == "karta" for p in g["pola"]]
    lst = spoza + [(p, "brak_danych") for p in wlasne + inne + karta]
    return [k for k, _ in sorted(lst, key=lambda x: KAT.index(x[1]))]


# =========================== S1 ===========================
def test_S1_wejscia(k155b_run):
    out, r = k155b_run
    S1 = r["kontrole"]["S1"]
    assert S1["status"] == "PASS" and S1["kod"] is None
    assert M.WEJSCIA == WEJSCIA_SPEC, "tabela wejść modułu ≠ spec. A2"
    for rel, sha in WEJSCIA_SPEC.items():
        assert S1["wejscia"]["pliki"][rel]["faktyczny"] == sha == r["wejscia_po"]["pliki"][rel]["faktyczny"], rel
        assert _sha(ROOT / rel) == sha, f"plik wejścia zmieniony po przebiegu: {rel}"
    idx = {}
    for ln in (ROOT / "runs/INDEX.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            w = json.loads(ln)
            idx[w["run_id"]] = w["status"]
    for rid in (K151, K153C, K154A, K154B):
        assert str(idx.get(rid)).startswith("ODEBRANY") and S1["zrodla"]["INDEX"][rid] == idx[rid], rid
    man = _j(ROOT / "runs/ZAMROZENIE-E3-20261214T065508-035d5a14/zamrozenie_E3.json")
    assert man["kod_sha256"]["arcflash/ocena.py"] == WEJSCIA_SPEC["arcflash/ocena.py"] == _sha(ROOT / "arcflash/ocena.py")
    assert r["spec"] == {"file": SPEC, "sha256": SPEC_SHA, "uzupelnienie_1": {"file": UZUP1, "sha256": UZUP1_SHA}}, r["spec"]
    assert _sha(ROOT / SPEC) == SPEC_SHA and _sha(ROOT / UZUP1) == UZUP1_SHA, "spec. albo uzupełnienie ≠ wersja przypięta (R6)"
    assert _j(ROOT / BLOK)["schemat"] == "K15.5b-blokady-v2" and _j(ROOT / BLOK)["karty"] == KARTY
    assert r["run_id"].startswith("K15.5b-") and r["run_id"].endswith(r["code_sha256"][:8])


# =========================== S2 ===========================
def test_S2_pakiety(k155b_run):
    out, r = k155b_run
    S2 = r["kontrole"]["S2"]
    assert S2["status"] == "PASS" and S2["klucze_z_wejsc"] is True and S2["seria_z_wejsc"] == {s: True for s in SONDY + ("U_C",)}
    kl = _klucze_spec()
    for pak, obs, wz in (("p", SONDY, {s: _seria_p_spec(s) for s in SONDY}), ("u", ("U_C",), {"U_C": _seria_u_spec()})):
        d = out / "m18" / f"prognoza_{pak}"
        prog_b = (d / "prognoza.json").read_bytes()
        prog = json.loads(prog_b.decode("utf-8"))
        fr = _j(d / "freeze.json")
        assert hashlib.sha256(_kanon({k: v for k, v in fr.items() if k != "hash_freeze"})).hexdigest() == fr["hash_freeze"]
        assert hashlib.sha256(prog_b).hexdigest() == fr["sha256_prognozy"] and fr["zamrozil"] == "arcflash/k15_5b.py"
        assert [o["obs_id"] for o in prog["obserwacje"]] == list(obs)
        for o in prog["obserwacje"]:
            assert (d / o["plik"]).read_text(encoding="utf-8") == wz[o["obs_id"]], f"seria {pak}/{o['obs_id']} ≠ wyprowadzenie"
            assert o["sha256"] == fr["pliki"][o["plik"]] == _sha(d / o["plik"])
            assert _klucz_rowny(o["klucz"], kl[o["obs_id"]]), o["obs_id"]
        assert ocena.sprawdz_prognoze(d)["ok"]
    assert S2["n_wierszy_p"] == {s: 10001 for s in SONDY} and S2["n_wierszy_u"] == 101
    assert {s: len((out / "m18/prognoza_p" / f"{s}.csv").read_text(encoding="utf-8").splitlines()) - 1 for s in SONDY} == S2["n_wierszy_p"]


# =========================== S3 ===========================
def test_S3_kolejnosc(k155b_run):
    out, r = k155b_run
    assert r["kontrole"]["S3"]["status"] == "PASS"
    tz = {k: _czas(_j(out / "m18" / f"prognoza_{k}" / "freeze.json")["czas_zamrozenia"]) for k in ("p", "u")}
    man = _j(out / "m18" / "magazyn.json")
    assert _czas(man["czas_utworzenia"]) > tz["p"] and _czas(man["czas_utworzenia"]) > tz["u"], "magazyn nie ściśle po zamrożeniach"
    assert list((out / "m18" / "magazyn").iterdir()) == [] and man["karty"] == [] and man["pliki"] == []
    for mf in sorted((out / "t51").glob("*magazyn*.json")):
        assert _czas(_j(mf)["czas_utworzenia"]) > tz["p"], mf.name
    assert len(list((out / "t51").glob("*magazyn*.json"))) == 6
    assert _czas(_j(out / "X/X7/magazyn.json")["czas_utworzenia"]) > tz["p"]
    assert _czas(_j(out / "X/X8/magazyn.json")["czas_utworzenia"]) > tz["u"]


# =========================== S4 ===========================
def test_S4_rekordy(k155b_run):
    out, r = k155b_run
    assert r["kontrole"]["S4"]["status"] == "PASS"
    rek = {pak: _rej(out / "m18" / f"ocena_{pak}" / "rejestr_porownan.jsonl") for pak in ("p", "u")}
    assert (len(rek["p"]), len(rek["u"])) == (12, 3)
    licz = {}
    for pak, L in rek.items():
        for x in L:
            assert x["werdykt"] == "BLOCKED" and x["kod"] == "E_BRAK_REFERENCJI" and x["polaczenie"] is False, x["nr"]
            hit = [w for w, (pk, et, mt, _) in PRZYPISANIE.items() if pk == pak and et == x["etykieta"] and x["metryka"] in mt]
            assert len(hit) == 1
            licz[hit[0]] = licz.get(hit[0], 0) + 1
    assert licz == {w: v[3] for w, v in PRZYPISANIE.items()}
    W = {w["wiersz"]: w for w in r["wiersze"]}
    for w, (pk, et, mt, n) in PRZYPISANIE.items():
        assert W[w]["werdykt"] == "BLOCKED" and W[w]["kody"] == ["E_BRAK_REFERENCJI"] and W[w]["n_rekordow"] == n, w
        assert W[w]["pakiet"] == pk and W[w]["etykieta"] == et and tuple(W[w]["metryki"]) == mt
    assert r["odbior"]["wiersze"] == {str(w): "BLOCKED" for w in PRZYPISANIE} and r["odbior"]["przebieg"] == "PASS"


# =========================== S5: przyczyny, klasyfikacja, wpływ ===========================
def test_S5_klasyfikacja_niezalezna():
    """Plik blokad v2: każde pole wymagające klasyfikacji raz; K15_1 istnieje w K15.1 pod W/S; braki wielkości W wiersza = K15_1."""
    blok, karty, k151, bc = _j(ROOT / BLOK), _karty(), _k151(), _braki_csv()
    n = {}
    for wb in blok["wiersze"]:
        req = [p for s in wb["zrodla_kart"] for p in _wymagane(karty[s], s)]
        kl = [p for g in wb["klasyfikacja_pol"] for p in g["pola"]]
        assert sorted(kl) == sorted(req) and len(kl) == len(set(kl)), wb["wiersz"]
        for g in wb["klasyfikacja_pol"]:
            assert g["klasa"] in ("K15_1", "karta", "nie_dotyczy", "pomijalny")
            if g["klasa"] in ("nie_dotyczy", "pomijalny"):
                assert g["uzasadnienie"].strip(), (wb["wiersz"], g["pola"])
            if g["klasa"] == "K15_1":
                for p in g["pola"]:
                    s, f = p.split(":", 1)
                    assert (g["W"], s, f) in k151, (wb["wiersz"], g["W"], p)
            if g["klasa"] == "karta":
                for p in g["pola"]:
                    s, f = p.split(":", 1)
                    assert not any((W, s, f) in k151 for W in {k[0] for k in k151}), f"{p} jest w K15.1: klasa K15_1"
        k15 = {p for g in wb["klasyfikacja_pol"] if g["klasa"] == "K15_1" for p in g["pola"]}
        assert {b for b in _rozwin(bc, wb["W"]) if b in req} <= k15, wb["wiersz"]
        n[wb["wiersz"]] = len(req)
    assert n == {74: 14, 75: 24, 76: 38, 77: 24, 78: 24}
    w74 = next(w for w in blok["wiersze"] if w["wiersz"] == 74)
    assert {"klasa": "K15_1", "W": "W3"} == {k: v for k, v in w74["klasyfikacja_pol"][2].items() if k in ("klasa", "W")} and \
        w74["klasyfikacja_pol"][2]["pola"] == ["S08:odciazenie.wymiary_lub_pole"], "U2: brak W3/S08 w wierszu 74"


def test_S5_przyczyny(k155b_run):
    out, r = k155b_run
    S5 = r["kontrole"]["S5"]
    assert S5["status"] == "PASS" and S5["kod"] is None
    blok, karty, k151, bc = _j(ROOT / BLOK), _karty(), _k151(), _braki_csv()
    W = {w["wiersz"]: w for w in r["wiersze"]}
    for wb in blok["wiersze"]:
        w = W[wb["wiersz"]]
        assert set(wb["braki_K15_1"]) == set(_rozwin(bc, wb["W"])), wb["wiersz"]
        ids = [p["id"] for p in w["przyczyny"]]
        assert ids == _oczekiwane_przyczyny(wb, blok, karty, k151, bc), wb["wiersz"]
        assert w["przyczyny"][0]["kategoria"] == "znany_blad"
        kat = [KAT.index(p["kategoria"]) for p in w["przyczyny"]]
        assert kat == sorted(kat)
        grupy = {p: g for g in wb["klasyfikacja_pol"] for p in g["pola"]}
        for p in w["przyczyny"]:
            if p["kategoria"] != "brak_danych":
                continue
            s, f = p["id"].split(":", 1)
            if f in karty[s]["pola"]:                      # U3: wpływ z karty dosłownie, ze ścieżką
                po = karty[s]["pola"][f].get("pochodzenie") or {}
                assert p["wplyw"] == po.get("wplyw") and p["wplyw_dowod"] == f"{KARTY[s]} pola.{f}.pochodzenie.wplyw", p["id"]
            else:
                assert p["wplyw"] is None and "odwołanie do wielkości" in p["wplyw_uwaga"], p["id"]
            if grupy.get(p["id"], {}).get("klasa") == "karta":
                po = karty[s]["pola"][f]["pochodzenie"]
                assert p["klasa"] == "karta" and p["tekst"] == po["brak"] and p["odblokowanie"] == po.get("odblokowanie")
            else:
                Wk = grupy[p["id"]]["W"] if p["id"] in grupy and p["id"] not in _rozwin(bc, wb["W"]) else None
                cand = [b for (WW, ss, ff), b in k151.items() if ss == s and ff == f and (Wk is None or WW == Wk)]
                assert p["klasa"] == "K15_1" and p["tekst"] in [b["brak"] for b in cand], p["id"]
        for k in ("dane", "od_kogo", "wielkosc", "zakres", "dalej"):
            assert w["odblokowanie"][k].strip(), (wb["wiersz"], k)
        assert w["odblokowanie"] == wb["odblokowanie"]
        assert w["klasyfikacja_pol"] == wb["klasyfikacja_pol"], f"klasyfikacja w results ≠ plik blokad: {wb['wiersz']}"
        req = [p for s in wb["zrodla_kart"] for p in _wymagane(karty[s], s)]
        assert sorted(p for g in w["klasyfikacja_pol"] for p in g["pola"]) == sorted(req), wb["wiersz"]
    # asercje semantyczne (spec. A3 i U2)
    assert "S08:odciazenie.wymiary_lub_pole" in [p["id"] for p in W[74]["przyczyny"]]
    assert {len(W[n]["przyczyny"]) for n in W} and len(W[74]["przyczyny"]) == 3 + 5 + 3


# =========================== S6 (T51) ===========================
def _tab(w: dict) -> dict:
    return {f"{o}|{et}": (v["werdykt"], v["kod"]) for o, d in w["tabela"].items() for et, v in d.items()}


def test_S6_T51(k155b_run, tmp_path):
    out, r = k155b_run
    assert r["kontrole"]["S6"]["status"] == "PASS"
    prog = out / "m18" / "prognoza_p"
    tA = _tab(ocena.ocen(prog, out / "t51" / "magazyn_A", tmp_path / "A", ocena.METRYKI_K11_1))
    for k, v in T51_OCZ.items():
        assert tA[k] == v == (r["T51"]["A"][k]["werdykt"], r["T51"]["A"][k]["kod"]), k
    tA0 = _tab(ocena.ocen(prog, out / "t51" / "magazyn_A0", tmp_path / "A0", ocena.METRYKI_K11_1))
    assert {k: v for k, v in tA.items() if k.endswith("|EXP")} == {k: v for k, v in tA0.items() if k.endswith("|EXP")}
    for x, pole in PODMIANY.items():
        wx = ocena.ocen(prog, out / "t51" / f"{x}_magazyn", tmp_path / x, ocena.METRYKI_K11_1)
        r1 = [q for q in wx["rekordy"] if q["obs_id"] == "S1_wyl" and q["etykieta"] == "EXP"]
        assert len(r1) == 1 and r1[0]["kod"] == "E_NIEZGODNA_OBSERWACJA" and r1[0]["diagnoza"] == [{"ref_id": "R_S1_EXP", "pola": [pole]}]
    oceny = ([(out / "m18/ocena_p", out / "m18/magazyn", out / "m18/prognoza_p"), (out / "m18/ocena_u", out / "m18/magazyn", out / "m18/prognoza_u")]
             + [(out / "t51" / o, out / "t51" / m, prog) for o, m in (("ocena_A", "magazyn_A"), ("ocena_A0", "magazyn_A0"))]
             + [(out / "t51" / f"{x}_ocena", out / "t51" / f"{x}_magazyn", prog) for x in PODMIANY]
             + [(out / "X/X5/ocena", out / "t51/magazyn_A", out / "X/X5/prognoza_p"), (out / "X/X7/ocena", out / "X/X7/magazyn", prog),
                (out / "X/X8/ocena", out / "X/X8/magazyn", out / "m18/prognoza_u")])
    n_pol = 0
    for wyj, mag, pr in oceny:
        for q in _rej(wyj / "rejestr_porownan.jsonl"):
            assert q["hash_freeze"] and q["kod_sha256"] == WEJSCIA_SPEC["arcflash/ocena.py"]
            assert q["sha256_serii_prognozy"] == _sha(pr / q["plik_prognozy"])
            if q["polaczenie"]:
                n_pol += 1
                assert q["karta_ref"] and (mag / q["karta_ref"]).is_file(), (wyj.name, q["nr"])      # R6: asercja karta_ref
                k = _j(mag / q["karta_ref"])
                assert k["etykieta"] == q["etykieta"] and _klucz_rowny(k["klucz"], q["klucz"]), (wyj.name, q["nr"])
                assert q["sha256_karty_ref"] == _sha(mag / q["karta_ref"]) and q["sha256_serii_ref"] == _sha(mag / k["plik"])
    assert n_pol > 0


# =========================== S7 ===========================
def test_S7_audyt(k155b_run):
    out, r = k155b_run
    a, S7 = r["audyt"], r["kontrole"]["S7"]
    assert S7["status"] == "PASS" and S7["wyjatki_haka"] == 0 and a["wyjatki_haka"] == 0 and a["wyjatki_opis"] == []
    assert a["zapisy"] and all(s == "<przebieg>" or s.startswith("<przebieg>/") for s in a["zapisy"])
    assert a["zapisy_poza"] == [] and a["otwarcia_zakazane"] == [] and a["procesy"] == []
    assert a["kontrola_dodatnia"] == {"cel": "<przebieg>/audyt_kontrola/k15_5b_blokady.json", "zapisana": True}
    assert "<przebieg>/audyt_kontrola/k15_5b_blokady.json" in a["zapisy"]
    assert _sha(out / "audyt_kontrola/k15_5b_blokady.json") == WEJSCIA_SPEC[BLOK]
    assert "_winapi.CopyFile2" in a["uwaga"] and "wyjatki_haka" in a["uwaga"]
    assert not (ROOT / "raporty" / "K15_5_X6_wynik").exists()


def test_def_audyt_kompletnosc(tmp_path):
    """R3: każde wywołanie zapisu w audycie daje wpis celu (open w, copy2, copyfile, copytree, replace, mkdir)."""
    src = tmp_path / "zrodlo.txt"
    src.write_text("x", encoding="utf-8")
    (tmp_path / "kat").mkdir()
    (tmp_path / "kat" / "a.txt").write_text("y", encoding="utf-8")
    cele = {"open": tmp_path / "o.txt", "copy2": tmp_path / "c2.txt", "copyfile": tmp_path / "cf.txt", "copytree": tmp_path / "ct",
            "replace": tmp_path / "rp.txt", "mkdir": tmp_path / "md"}
    with M.audyt() as a:
        with open(cele["open"], "w", encoding="utf-8") as f:
            f.write("z")
        shutil.copy2(src, cele["copy2"])
        shutil.copyfile(src, cele["copyfile"])
        shutil.copytree(tmp_path / "kat", cele["copytree"])
        shutil.copyfile(src, tmp_path / "tmp.txt")
        os.replace(tmp_path / "tmp.txt", cele["replace"])
        os.mkdir(cele["mkdir"])
    brak = [k for k, p in cele.items() if os.path.abspath(p) not in a["zapisy"]]
    assert brak == [] and a["wyjatki_haka"] == 0, brak


def test_def_x14():
    """X14 bezpośrednio: zniekształcone argumenty zdarzenia 'open' → licznik wyjątków haka 1 (S7 wymaga 0 w audycie głównym)."""
    x = M.przypadek_x14()
    assert x["wyjatki_haka"] == 1 and len(x["opis"]) == 1 and x["opis"][0].startswith("open: ValueError"), x


def test_def_zapisy_poza(tmp_path):
    o = tmp_path / "przebieg"
    lst = [str(o), str(o / "m18" / "a.csv"), str(ROOT / "raporty" / "x.txt")]
    assert M.zapisy_poza(lst, o) == [str(ROOT / "raporty" / "x.txt")]


# =========================== S8 ===========================
def test_S8_przypadki_bledne(k155b_run, tmp_path):
    out, r = k155b_run
    X, ok = r["X"]["przypadki"], r["X"]["ok"]
    assert r["kontrole"]["S8"]["status"] == "PASS" and sorted(ok) == sorted(X_OK) and all(ok.values())
    w5 = ocena.ocen(out / "X/X5/prognoza_p", out / "t51/magazyn_A", tmp_path / "X5", ocena.METRYKI_K11_1)
    assert len(w5["rekordy"]) == 6 and {q["kod"] for q in w5["rekordy"]} == {"E_PROGNOZA"}
    assert (X["X5"]["n"], X["X5"]["kody"]) == (len(w5["rekordy"]), sorted({q["kod"] for q in w5["rekordy"]}))
    assert X["X6"]["kod"] == "E_ZAPIS" and X["X6"]["katalog_powstal"] is False
    w7 = ocena.ocen(out / "m18/prognoza_p", out / "X/X7/magazyn", tmp_path / "X7", ocena.METRYKI_K11_1)
    k7 = [q["kod"] for q in w7["rekordy"] if q["obs_id"] == "S1_wyl" and q["etykieta"] == "EXP"]
    assert k7 == ["E_ZAMIENNIK"] == X["X7"]["kody"], (k7, X["X7"])
    w8 = ocena.ocen(out / "m18/prognoza_u", out / "X/X8/magazyn", tmp_path / "X8", M5.METRYKI_U)
    k8 = {f"{q['etykieta']}/{q['metryka']}": q["kod"] for q in w8["rekordy"]}
    assert k8 == {"EXP/u_dyn": "E_METRYKA", "EXP/u_res": "E_METRYKA", "NUM/u_max": "E_BRAK_REFERENCJI"}
    assert {k: v["kod"] for k, v in X["X8"].items()} == k8
    assert X["X9"]["status"] == "FAIL" and X["X9"]["kod"] == "E_WEJSCIE" and X["X9"]["wyjatek"] is None
    r151, bc, karty = _j(ROOT / f"runs/{K151}/results.json"), M5.braki_csv(ROOT / f"runs/{K151}/wielkosci_V3.csv"), _karty()
    oczek = {"X11": ("E_PRZYCZYNY", "74", None), "X12": ("E_KLASYFIKACJA", "74", ["bez klasy: S08:odciazenie.wymiary_lub_pole"]),
             "X13": ("E_KLASYFIKACJA", "75", ["brak w K15.1 W7/S04: panel.wymiary"]),
             "X18": ("E_KLASYFIKACJA", "74", ["karta, a brak w K15.1 W7/S08: czujnik_T_gazu"]),
             "X19": ("E_KLASYFIKACJA", "74", ["pomijalny bez cytatu wpływu karty: S08:pasmo_czujnika"])}
    # przesłanki X18, X19 z własnych parserów (uzupełnienie 1, U2): wejście narusza regułę A3
    k151 = _k151()
    g18 = [g for g in next(w for w in _j(out / "X/X18/blokady.json")["wiersze"] if w["wiersz"] == 74)["klasyfikacja_pol"]
           if "S08:czujnik_T_gazu" in g["pola"]]
    assert [g["klasa"] for g in g18] == ["karta"] and ("W7", "S08", "czujnik_T_gazu") in k151
    g19 = [g for g in next(w for w in _j(out / "X/X19/blokady.json")["wiersze"] if w["wiersz"] == 74)["klasyfikacja_pol"]
           if "S08:pasmo_czujnika" in g["pola"]]
    wp19 = karty["S08"]["pola"]["pasmo_czujnika"]["pochodzenie"]["wplyw"]
    assert [g["klasa"] for g in g19] == ["pomijalny"] and wp19 and wp19 not in g19[0]["uzasadnienie"]
    for x, (kod, nr, uw) in oczek.items():
        k = M.kontrola_przyczyn(_j(out / "X" / x / "blokady.json"), r151, bc, karty)
        zle = [n for n, v in k["wiersze"].items() if v["status"] != "PASS"]
        assert k["status"] == "FAIL" and k["kod"] == kod == X[x]["kod"] and zle == [nr], (x, k["kod"], zle)
        if uw is not None:
            assert k["wiersze"][nr]["klasyfikacja"]["uwagi"] == uw, (x, k["wiersze"][nr]["klasyfikacja"]["uwagi"])
    assert X["X14"]["wyjatki_haka"] == 1 and "ValueError" in X["X14"]["opis"][0]
    blok = _j(ROOT / BLOK)
    for x, uw in (("X15", ["etykieta:77"]), ("X16", ["od_kogo:78"]), ("X17", ["znany_blad:74"]), ("X20", ["od_kogo:78"]),
                  ("X21", ["znany_blad:74"])):
        k = M.kontrola_sceny(_j(out / "X" / x / "wiersze_sceny.json"), blok)
        assert k["status"] == "FAIL" and k["kod"] == "E_SCENA" and k["uwagi"] == uw == X[x]["uwagi"], (x, k)
    # przesłanki X20, X21 (U2): „od kogo” z m18_u bez opisu rozszerzenia M18; nr 1 = znany błąd innego pakietu
    w20 = next(w for w in _j(out / "X/X20/wiersze_sceny.json") if w["wiersz"] == 78)
    assert "m18_u" in w20["odblokowanie"]["od_kogo"] and "rozszerzenie M18" not in w20["odblokowanie"]["od_kogo"]
    w21 = next(w for w in _j(out / "X/X21/wiersze_sceny.json") if w["wiersz"] == 74)
    assert w21["pakiet"] == "p" and w21["przyczyny"][0]["id"] == "znany_blad_u" and w21["przyczyny"][0]["kategoria"] == "znany_blad"
    assert M.kontrola_sceny(r["wiersze"], blok)["status"] == "PASS"


# =========================== S9 ===========================
def test_S9_scena(k155b_run):
    out, r = k155b_run
    S9 = r["kontrole"]["S9"]
    assert S9["status"] == "PASS" and S9["komorki_poza_ramka"] == [] and S9["uwagi_sceny"] == []
    blok = _j(ROOT / BLOK)
    with open(out / "scena/statusy_V3.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f, delimiter=";"))
    assert rows[0] == KOL
    W = {w["wiersz"]: w for w in r["wiersze"]}
    for row in rows[1:]:
        d = dict(zip(KOL, row))
        w, wb = W[int(d["wiersz"])], next(x for x in blok["wiersze"] if x["wiersz"] == int(d["wiersz"]))
        assert d["etykieta_sceny"] == ETYK[wb["etykieta"]], d["wiersz"]
        assert d["przyczyna_1_znany_blad"] == blok["wspolne"][wb["przyczyny_spoza_K15_1"][0]]["tekst"]
        assert wb["przyczyny_spoza_K15_1"][0].startswith("znany_blad")
        assert d["przyczyny_pozostale"].split() == [p["id"] for p in w["przyczyny"][1:]]
        assert int(d["n_przyczyn"]) == len(w["przyczyny"]) == 1 + len(d["przyczyny_pozostale"].split())
        assert d["odblokowanie_dane"] == wb["odblokowanie"]["dane"] and d["odblokowanie_od_kogo"] == wb["odblokowanie"]["od_kogo"]
        if "m18_u" in wb["przyczyny_spoza_K15_1"]:
            assert "m18_u" in d["odblokowanie_od_kogo"], d["wiersz"]
        assert d["zastrzezenie_T09"] == blok["zastrzezenia_sceny"][wb["pakiet"]]["tekst"]
        assert (d["werdykt"], d["kod_M18"], int(d["n_rekordow"])) == ("BLOCKED", "E_BRAK_REFERENCJI", PRZYPISANIE[int(d["wiersz"])][3])
    assert [int(x[0]) for x in rows[1:]] == [74, 75, 76, 77, 78]
    pj = _j(out / "scena/przyczyny_V3.json")
    for n, w in W.items():
        assert pj[str(n)]["przyczyny"] == w["przyczyny"] and pj[str(n)]["klasyfikacja_pol"] == \
            next(x for x in blok["wiersze"] if x["wiersz"] == n)["klasyfikacja_pol"]
        assert pj[str(n)]["etykieta_sceny"] == ETYK[w["etykieta"]]
    pliki = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p.name != "results.json")
    assert sorted(r["pliki_sha256"]) == pliki and "K15_5b.png" in pliki
    for rel, sha in r["pliki_sha256"].items():
        assert _sha(out / rel) == sha, rel


def test_S9_obraz_ponowny(k155b_run, tmp_path):
    """Obraz z serii pakietów i wierszy przebiegu: tekst tabeli w ramkach komórek (0 poza), zawinięty bez obcinania."""
    out, r = k155b_run
    o = M._plot(tmp_path, r["run_id"], out / "m18/prognoza_p", out / "m18/prognoza_u", r["wiersze"], _j(ROOT / BLOK))
    assert o == r["obraz"] and o["poza_ramka"] == [] and o["komorki"] == 8 * 6
    nag, kom = M.komorki_tabeli(r["wiersze"])
    for row, w in zip(kom, r["wiersze"]):
        assert row[-1].replace("\n", " ") == " ".join(w["odblokowanie"]["od_kogo"].split()), w["wiersz"]   # bez obcinania
    assert (tmp_path / "K15_5b.png").read_bytes() == (out / "K15_5b.png").read_bytes()


# =========================== definicje (TECH) ===========================
def test_def_index_status(tmp_path):
    """R6: status inny niż ODEBRANY* w kopii tekstu INDEX → FAIL (mutacja „INDEX zawsze ODEBRANY”)."""
    tekst = (ROOT / "runs/INDEX.jsonl").read_text(encoding="utf-8")
    runy = (K151, K153C, K154A, K154B)
    assert M.index_odebrany(M.statusy_index(tekst, runy)) is True
    kopia = tekst + json.dumps({"run_id": K154A, "status": "ODRZUCONY"}) + "\n"
    assert M.statusy_index(kopia, runy)[K154A] == "ODRZUCONY" and M.index_odebrany(M.statusy_index(kopia, runy)) is False
    assert M.index_odebrany(M.statusy_index("", runy)) is False


def test_def_niedopasowane(tmp_path):
    """R6: rekord połączony z kartą o innym sensor_id → 1 wpis; zgodny → 0."""
    mag, wyj = tmp_path / "mag", tmp_path / "wyj"
    mag.mkdir()
    wyj.mkdir()
    kl = _klucze_spec()["S1_wyl"]
    (mag / "R.json").write_text(json.dumps({"etykieta": "EXP", "klucz": {**kl, "sensor_id": "S2_luk"}}), encoding="utf-8")
    (mag / "Q.json").write_text(json.dumps({"etykieta": "EXP", "klucz": kl}), encoding="utf-8")
    rej = [{"nr": 1, "obs_id": "S1_wyl", "etykieta": "EXP", "klucz": kl, "polaczenie": True, "karta_ref": "R.json"},
           {"nr": 2, "obs_id": "S1_wyl", "etykieta": "EXP", "klucz": kl, "polaczenie": True, "karta_ref": "Q.json"},
           {"nr": 3, "obs_id": "S1_wyl", "etykieta": "EXP", "klucz": kl, "polaczenie": False, "karta_ref": None}]
    (wyj / "rejestr_porownan.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rej), encoding="utf-8")
    zle = M.niedopasowane(wyj, mag)
    assert [z["nr"] for z in zle] == [1]


def test_def_kolejnosc_scisle():
    t = "2026-01-01T00:00:00.000000+01:00"
    assert M.kolejnosc([t], t)["status"] == "FAIL"
    assert M.kolejnosc([t], "2026-01-01T00:00:00.000001+01:00")["status"] == "PASS"


def test_def_wejscia_brak_pliku(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "jest.txt").write_text("x", encoding="utf-8")
    w = M.sprawdz_wejscia({"a/jest.txt": hashlib.sha256(b"x").hexdigest(), "a/brak.csv": "0" * 64}, tmp_path)
    assert w["status"] == "FAIL" and w["kod"] == "E_WEJSCIE" and w["niezgodne"] == ["a/brak.csv"]


# =========================== test P: świeży a zapisany ===========================
def _semantyka(out: Path, r: dict) -> None:
    """Uzupełnienie 1, U3: asercje semantyczne S5/S9 na przebiegu (w teście P: na świeżym, wykonanym badanym kodem)."""
    blok, karty, k151, bc = _j(ROOT / BLOK), _karty(), _k151(), _braki_csv()
    W = {w["wiersz"]: w for w in r["wiersze"]}
    assert sorted(W) == [74, 75, 76, 77, 78]
    for wb in blok["wiersze"]:
        w, nr = W[wb["wiersz"]], wb["wiersz"]
        assert [p["id"] for p in w["przyczyny"]] == _oczekiwane_przyczyny(wb, blok, karty, k151, bc), f"identyfikatory/kolejność przyczyn {nr}"
        for p in w["przyczyny"]:
            if p["kategoria"] == "brak_danych":
                s, f = p["id"].split(":", 1)
                wk = (karty[s]["pola"][f].get("pochodzenie") or {}).get("wplyw") if f in karty[s]["pola"] else None
                assert p["wplyw"] == wk, f"wplyw ≠ karta: {nr} {p['id']}"
        assert w["etykieta_sceny"] == ETYK[wb["etykieta"]], f"etykieta sceny {nr}"
        assert w["przyczyny"][0]["id"] == f"znany_blad_{wb['pakiet']}", f"przyczyna nr 1 {nr}"
        assert w["klasyfikacja_pol"] == wb["klasyfikacja_pol"], f"klasyfikacja {nr}"
    with open(out / "scena/statusy_V3.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f, delimiter=";"))
    assert rows[0] == KOL
    for row in rows[1:]:
        d = dict(zip(KOL, row))
        wb = next(x for x in blok["wiersze"] if x["wiersz"] == int(d["wiersz"]))
        ids = _oczekiwane_przyczyny(wb, blok, karty, k151, bc)
        assert d["etykieta_sceny"] == ETYK[wb["etykieta"]], f"CSV etykieta sceny {d['wiersz']}"
        assert d["przyczyna_1_znany_blad"] == blok["wspolne"][f"znany_blad_{wb['pakiet']}"]["tekst"], f"CSV nr 1 {d['wiersz']}"
        assert d["przyczyny_pozostale"].split() == ids[1:] and int(d["n_przyczyn"]) == len(ids), f"CSV przyczyny {d['wiersz']}"


def test_P_swiezy_a_zapisany(k155b_run, k155b_swiezy):
    (a, ra), (b, rb) = k155b_run, k155b_swiezy
    _semantyka(b, rb)   # najpierw semantyka świeżego przebiegu (U3), potem porównanie bajtowe z zapisanym
    assert rb["odbior"]["przebieg"] == "PASS" and rb["blad"] is None
    assert {k: v["status"] for k, v in ra["kontrole"].items()} == {k: v["status"] for k, v in rb["kontrole"].items()}
    for pak in ("p", "u"):
        da, db = a / "m18" / f"prognoza_{pak}", b / "m18" / f"prognoza_{pak}"
        for p in da.iterdir():
            if p.name != "freeze.json":
                assert p.read_bytes() == (db / p.name).read_bytes(), f"{pak}/{p.name}"
        ka = [{k: v for k, v in q.items() if k != "hash_freeze"} for q in _rej(a / "m18" / f"ocena_{pak}" / "rejestr_porownan.jsonl")]
        kb = [{k: v for k, v in q.items() if k != "hash_freeze"} for q in _rej(b / "m18" / f"ocena_{pak}" / "rejestr_porownan.jsonl")]
        assert ka == kb, pak
    pola = ("wiersz", "werdykt", "kody", "n_rekordow", "przyczyny", "odblokowanie", "rekordy", "etykieta_sceny", "zastrzezenie_T09")
    assert [{k: w[k] for k in pola} for w in ra["wiersze"]] == [{k: w[k] for k in pola} for w in rb["wiersze"]]
    assert ra["T51"]["A"] == rb["T51"]["A"] and ra["X"]["ok"] == rb["X"]["ok"]
    assert (a / "scena/statusy_V3.csv").read_bytes() == (b / "scena/statusy_V3.csv").read_bytes()
    assert _j(a / "scena/przyczyny_V3.json") == _j(b / "scena/przyczyny_V3.json")
    # asercje semantyczne
    assert all(w["werdykt"] == "BLOCKED" for w in rb["wiersze"]) and rb["kontrole"]["S4"]["polaczone"] == 0
    assert sum(len(w["rekordy"]) for w in rb["wiersze"]) == 15 and rb["audyt"]["zapisy_poza"] == []
    blok, karty, k151, bc = _j(ROOT / BLOK), _karty(), _k151(), _braki_csv()
    w74 = next(w for w in blok["wiersze"] if w["wiersz"] == 74)
    assert len(rb["wiersze"][0]["przyczyny"]) == len(_oczekiwane_przyczyny(w74, blok, karty, k151, bc))
