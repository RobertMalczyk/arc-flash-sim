"""Testy K15.5 (B5): ocena EXP/NUM V3 przez M18 (T22, T24, T25) i T51 V3. Spec. raporty/K15_5_specyfikacja.md §6–§9.

Opcja --k155-run-dir: zapisany przebieg; bez opcji świeży przebieg w katalogu tymczasowym poza projektem (ok. 5 s).
Test ma własną kopię tabeli wejść i kluczy ze spec. oraz własne parsery (serie z wejść, rejestry JSONL, karty, CSV K15.1).
Ponowna ocena M18 na zapisanych wejściach T51 i X do katalogu tymczasowego. Test P: świeży przebieg a zapisany.
"""
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path

import pytest

from arcflash import ocena
from arcflash import k15_5 as M
from arcflash.k00 import ROOT

# ---- spec. §2 (własna kopia; zmiana tabeli w module wykrywa test_S1) ----
K151, K153C = "K15.1-20261214T113432-985fad8d", "K15.3c-20261216T074758-02280148"
K154A, K154B = "K15.4a-20261216T114509-f732f38d", "K15.4b-20261216T142607-d2219541"
WEJSCIA_SPEC = {
    f"runs/{K153C}/sondy_cisnienia.csv": "66a2f70f3294d9ca59f863027f7d8600d4e59896cfc322ba8a703fd074a1860a",
    f"runs/{K153C}/sensor.json": "ee35d17b40105a1023bbf52106f293ea91621ba1df6ca866e6c381f94dde0765",
    f"runs/{K153C}/results.json": "6a542788a136010dceba97a5278ebae84c1ea15b55d19c34ade93b32205fbfea",
    f"runs/{K154A}/przebieg_u.csv": "9716f80645d428764970610dd8ea9abe22b9af00b01636e43b95bd15f503da54",
    f"runs/{K154A}/results.json": "267c59c85247178bee9942975aa9f9e3f8f50cb2ad0a013d36a0e0b3a7ed54ab",
    f"runs/{K154B}/results.json": "f361a3a7e858d65dd785de14f7528ba6c315faa2fdc403755dbd589500719a48",
    f"runs/{K151}/results.json": "e07cf73a3c307da4811ee0dd6e874abee0de64e89422b26553a3a1d952c64931",
    f"runs/{K151}/wielkosci_V3.csv": "75d37bfe78aea5b9f5ad1f983405f4368c43ecb7cf49b42a46cd8cc68308dd1e",
    "inputs/przypadki/V3-DEMO/k15_5_blokady.json": "f6773748a878b6d56002216d97e073cdd52f8ac0e6f9d99f2546bcc5b34139b8",
    "zrodla/karty_V3/DEMO-V3.json": "1871fb9ac7022200ae0dd7dbbc0ef18c17ab4fdb239161cd79631454aa022de7",
    "arcflash/ocena.py": "a34f2cb261112a8051008c5bf799c869bb5f788915c91b270bcfca435abade6e",
    "runs/ZAMROZENIE-E3-20261214T065508-035d5a14/zamrozenie_E3.json": "a45aaa4af03b5e1719f772dfe501b39dfcbe545fc32d940a6e6aa5315dd5b7f6",
}
SONDY = ("S1_wyl", "S2_luk", "S3_panel")
# spec. §4.4: wiersz → (pakiet, etykieta, metryki, liczba rekordów)
PRZYPISANIE = {74: ("p", "EXP", ("pik_dp", "impuls_dp", "nrmse"), 9), 77: ("p", "NUM", ("pik_dp",), 3),
               76: ("u", "EXP", ("u_dyn",), 1), 75: ("u", "EXP", ("u_res",), 1), 78: ("u", "NUM", ("u_max",), 1)}
KAT = ("znany_blad", "decyzja_zakresu", "brak_danych", "warunek_techniczny")
T51_E = {"R_S1_EXP": 0.08, "R_S2_EXP": 0.20, "R_S3_EXP": 0.15, "R_S2_NUM": 0.04}
T51_OCZ = {"S1_wyl|EXP": ("PASS", None), "S2_luk|EXP": ("FAIL", None), "S3_panel|EXP": ("BLOCKED", "E_PRZEDZIAL"),
           "S2_luk|NUM": ("PASS", None)}
PODMIANY = {"X1": "sensor_id", "X2": "typ_cisnienia", "X3": "rodzina", "X4": "t_zaplonu_s"}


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


def _seria(p: Path) -> tuple:
    L = Path(p).read_text(encoding="utf-8").splitlines()
    t, v = [], []
    for ln in L[1:]:
        a, b = ln.split(",")
        t.append(float(a))
        v.append(float(b))
    return L[0], t, v


def _klucz_rowny(a: dict, b: dict) -> bool:
    if set(a) != set(b):
        return False
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            if not isinstance(y, (int, float)) or abs(float(x) - float(y)) > 1e-9:
                return False
        elif isinstance(x, list):
            if not isinstance(y, list) or len(x) != len(y) or any(abs(float(p) - float(q)) > 1e-9 for p, q in zip(x, y)):
                return False
        elif x != y:
            return False
    return True


# ---- własne wyprowadzenia (spec. §4) ----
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
    assert rodzina == "V3-DEMO"
    kl = {s: {"rodzina": rodzina, "przypadek": "P1", "sensor_id": s, "wielkosc": "p", "typ_cisnienia": "wzrost_od_zaplonu",
              "typ_obserwacji": "wartosc_lokalna", "odniesienie": "p_abs(t_zapłonu) = p₀ = 102100.0 Pa (internalField 0/p K15.3b)",
              "jednostka": "Pa", "frame_id": "V3-rama-1", "xyz_rama_m": sensor["sondy"][s]["xyz_rama_m"], "t_zaplonu_s": 0.0,
              "okno_s": [0.0, 0.1]} for s in SONDY}
    kl["U_C"] = {"rodzina": rodzina, "przypadek": "P1", "sensor_id": "U_C", "wielkosc": "u", "typ_cisnienia": "nie_dotyczy",
                 "typ_obserwacji": "przebieg_u_t",
                 "odniesienie": "u_y węzła 1265 (środek panelu) względem położenia początkowego (spoczynek w t = 0)",
                 "jednostka": "m", "frame_id": "V3-rama-1", "xyz_rama_m": r4a["punkt"]["xyz_m"], "t_zaplonu_s": 0.0, "okno_s": [0.0, 0.1]}
    assert r4a["punkt"]["wezel"] == 1265 and r4a["strony"]["sciana"]["normalna"] == [0.0, 1.0, 0.0]
    return kl


def _braki_csv() -> dict:
    with open(ROOT / f"runs/{K151}/wielkosci_V3.csv", encoding="utf-8", newline="") as f:
        return {r["ID"]: [x.strip() for x in r["braki"].split(";") if x.strip()] for r in csv.DictReader(f)}


def _rozwin(bc: dict, Ws: list) -> set:
    out = set()
    for W in Ws:
        for b in bc[W]:
            out.add(b)
            s, pole = b.split(":", 1)
            if pole in bc:
                out |= {x for x in bc[pole] if x.startswith(s + ":")}
    return out


# =========================== S1 ===========================
def test_S1_wejscia(k155_run):
    out, r = k155_run
    S1 = r["kontrole"]["S1"]
    assert S1["status"] == "PASS" and S1["kod"] is None
    assert M.WEJSCIA == WEJSCIA_SPEC, "tabela wejść modułu ≠ spec. §2"
    assert set(S1["wejscia"]["pliki"]) == set(WEJSCIA_SPEC)
    for rel, sha in WEJSCIA_SPEC.items():
        assert S1["wejscia"]["pliki"][rel]["faktyczny"] == sha, rel
        assert r["wejscia_po"]["pliki"][rel]["faktyczny"] == sha, rel
        assert _sha(ROOT / rel) == sha, f"plik wejścia zmieniony po przebiegu: {rel}"
    idx = {}
    for ln in (ROOT / "runs/INDEX.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            w = json.loads(ln)
            idx[w["run_id"]] = w["status"]
    for rid in (K151, K153C, K154A, K154B):
        assert str(idx.get(rid)).startswith("ODEBRANY"), rid
    man = _j(ROOT / "runs/ZAMROZENIE-E3-20261214T065508-035d5a14/zamrozenie_E3.json")
    assert man["kod_sha256"]["arcflash/ocena.py"] == WEJSCIA_SPEC["arcflash/ocena.py"] == _sha(ROOT / "arcflash/ocena.py")
    r3c, r4a = _j(ROOT / f"runs/{K153C}/results.json"), _j(ROOT / f"runs/{K154A}/results.json")
    assert r3c["pliki_sha256"]["sondy_cisnienia.csv"] == WEJSCIA_SPEC[f"runs/{K153C}/sondy_cisnienia.csv"]
    assert r3c["pliki_sha256"]["sensor.json"] == WEJSCIA_SPEC[f"runs/{K153C}/sensor.json"]
    assert r4a["pliki_sha256"]["przebieg_u.csv"] == WEJSCIA_SPEC[f"runs/{K154A}/przebieg_u.csv"]
    assert r["spec"]["file"] == "raporty/K15_5_specyfikacja.md" and len(r["spec"]["sha256"]) == 64


# =========================== S2 ===========================
def test_S2_pakiety(k155_run):
    out, r = k155_run
    assert r["kontrole"]["S2"]["status"] == "PASS"
    kl = _klucze_spec()
    for pak, obs, wz in (("p", SONDY, {s: _seria_p_spec(s) for s in SONDY}), ("u", ("U_C",), {"U_C": _seria_u_spec()})):
        d = out / "m18" / f"prognoza_{pak}"
        prog_b = (d / "prognoza.json").read_bytes()
        prog = json.loads(prog_b.decode("utf-8"))
        fr = _j(d / "freeze.json")
        body = {k: v for k, v in fr.items() if k != "hash_freeze"}
        assert hashlib.sha256(_kanon(body)).hexdigest() == fr["hash_freeze"]
        assert hashlib.sha256(prog_b).hexdigest() == fr["sha256_prognozy"]
        assert [o["obs_id"] for o in prog["obserwacje"]] == list(obs)
        for o in prog["obserwacje"]:
            tekst = (d / o["plik"]).read_text(encoding="utf-8")
            assert tekst == wz[o["obs_id"]], f"seria {pak}/{o['obs_id']} ≠ wyprowadzenie z wejść (spec. §4)"
            assert o["sha256"] == fr["pliki"][o["plik"]] == _sha(d / o["plik"])
            assert _klucz_rowny(o["klucz"], kl[o["obs_id"]]), f"klucz {o['obs_id']} ≠ spec. §4"
        assert ocena.sprawdz_prognoze(d)["ok"]
    n_p = {s: len((out / "m18/prognoza_p" / f"{s}.csv").read_text(encoding="utf-8").splitlines()) - 1 for s in SONDY}
    assert n_p == {s: 10001 for s in SONDY}
    assert len((out / "m18/prognoza_u/U_C.csv").read_text(encoding="utf-8").splitlines()) - 1 == 101


# =========================== S3 ===========================
def test_S3_kolejnosc(k155_run):
    out, r = k155_run
    assert r["kontrole"]["S3"]["status"] == "PASS"
    tz = {k: _czas(_j(out / "m18" / f"prognoza_{k}" / "freeze.json")["czas_zamrozenia"]) for k in ("p", "u")}
    man = _j(out / "m18" / "magazyn.json")
    assert _czas(man["czas_utworzenia"]) > max(tz.values()), "magazyn nie jest ściśle po zamrożeniu (R19.2)"
    assert (out / "m18" / "magazyn").is_dir() and list((out / "m18" / "magazyn").iterdir()) == []
    assert man["karty"] == [] and man["pliki"] == []
    for mf in sorted((out / "t51").glob("*magazyn*.json")):
        assert _czas(_j(mf)["czas_utworzenia"]) > tz["p"], mf.name
    assert len(list((out / "t51").glob("*magazyn*.json"))) == 6
    assert _czas(_j(out / "X/X7/magazyn.json")["czas_utworzenia"]) > tz["p"]
    assert _czas(_j(out / "X/X8/magazyn.json")["czas_utworzenia"]) > tz["u"]


# =========================== S4 ===========================
def test_S4_rekordy(k155_run):
    out, r = k155_run
    assert r["kontrole"]["S4"]["status"] == "PASS"
    rek = {pak: _rej(out / "m18" / f"ocena_{pak}" / "rejestr_porownan.jsonl") for pak in ("p", "u")}
    assert (len(rek["p"]), len(rek["u"])) == (12, 3)
    licz = {}
    for pak, L in rek.items():
        for x in L:
            assert x["werdykt"] == "BLOCKED" and x["kod"] == "E_BRAK_REFERENCJI" and x["polaczenie"] is False, x["nr"]
            hit = [w for w, (pk, et, mt, _) in PRZYPISANIE.items() if pk == pak and et == x["etykieta"] and x["metryka"] in mt]
            assert len(hit) == 1, (pak, x["obs_id"], x["etykieta"], x["metryka"])
            licz[hit[0]] = licz.get(hit[0], 0) + 1
    assert licz == {w: v[3] for w, v in PRZYPISANIE.items()}
    W = {w["wiersz"]: w for w in r["wiersze"]}
    assert sorted(W) == [74, 75, 76, 77, 78]
    for w, (pk, et, mt, n) in PRZYPISANIE.items():
        assert W[w]["werdykt"] == "BLOCKED" and W[w]["kody"] == ["E_BRAK_REFERENCJI"] and W[w]["n_rekordow"] == n, w
        assert W[w]["pakiet"] == pk and W[w]["etykieta"] == et and tuple(W[w]["metryki"]) == mt
    # asercja semantyczna: ocena główna bez żadnego połączenia
    assert sum(x["polaczenie"] for L in rek.values() for x in L) == 0
    assert r["odbior"]["wiersze"] == {str(w): "BLOCKED" for w in PRZYPISANIE}


# =========================== S5 ===========================
def test_S5_przyczyny(k155_run):
    out, r = k155_run
    assert r["kontrole"]["S5"]["status"] == "PASS"
    blok = _j(ROOT / "inputs/przypadki/V3-DEMO/k15_5_blokady.json")
    bc = _braki_csv()
    r151 = _j(ROOT / f"runs/{K151}/results.json")["kontrole"]["K5"]["wielkosci"]
    teksty = {}
    for W, v in r151.items():
        for s, z in v["zrodla"].items():
            for b in z["braki"]:
                teksty[f"{s}:{b['pole']}"] = b["brak"]
    W = {w["wiersz"]: w for w in r["wiersze"]}
    for wb in blok["wiersze"]:
        w = W[wb["wiersz"]]
        oczek = _rozwin(bc, wb["W"])
        assert set(wb["braki_K15_1"]) == oczek, wb["wiersz"]
        ids = [p["id"] for p in w["przyczyny"] if p["kategoria"] == "brak_danych"]
        assert set(ids) == oczek and len(ids) == len(oczek), wb["wiersz"]
        for p in w["przyczyny"]:
            if p["kategoria"] == "brak_danych":
                assert p["tekst"] == teksty[p["id"]], p["id"]
        kat = [KAT.index(p["kategoria"]) for p in w["przyczyny"]]
        assert kat == sorted(kat) and w["przyczyny"][0]["kategoria"] == "znany_blad", wb["wiersz"]
        assert [p["id"] for p in w["przyczyny"] if p["kategoria"] != "brak_danych"] == wb["przyczyny_spoza_K15_1"]
        for k in ("dane", "od_kogo", "wielkosc", "zakres", "dalej"):
            assert isinstance(w["odblokowanie"][k], str) and w["odblokowanie"][k].strip(), (wb["wiersz"], k)
        assert w["odblokowanie"] == wb["odblokowanie"]


# =========================== S6 (T51) ===========================
def _tab(w: dict) -> dict:
    return {f"{o}|{et}": (v["werdykt"], v["kod"]) for o, d in w["tabela"].items() for et, v in d.items()}


def test_S6_T51(k155_run, tmp_path):
    out, r = k155_run
    assert r["kontrole"]["S6"]["status"] == "PASS"
    prog = out / "m18" / "prognoza_p"
    wA = ocena.ocen(prog, out / "t51" / "magazyn_A", tmp_path / "A", ocena.METRYKI_K11_1)
    tA = _tab(wA)
    for k, v in T51_OCZ.items():
        assert tA[k] == v, k
        assert (r["T51"]["A"][k]["werdykt"], r["T51"]["A"][k]["kod"]) == v, k
    # e = 8, 20, 15 (EXP) i 4 (NUM) z serii kart i prognozy, liczone niezależnie od M18
    for rid, e in T51_E.items():
        k = _j(out / "t51" / "magazyn_A" / f"{rid}.json")
        _, tp, pp = _seria(prog / f"{k['klucz']['sensor_id']}.csv")
        _, tr, pr = _seria(out / "t51" / "magazyn_A" / k["plik"])
        assert tp == tr
        dp_p, dp_r = max(v - pp[0] for v in pp), max(v - pr[0] for v in pr)
        assert abs(abs(dp_p - dp_r) / dp_r * 100.0 - 100.0 * e) <= 1e-9, rid
        assert k["metryki"] == {"pik_dp": {"U95_pp": 2.0, "skala_min": 1000.0}} and k["sha256"] == _sha(out / "t51" / "magazyn_A" / k["plik"])
    wA0 = ocena.ocen(prog, out / "t51" / "magazyn_A0", tmp_path / "A0", ocena.METRYKI_K11_1)
    tA0 = _tab(wA0)
    assert {k: v for k, v in tA.items() if k.endswith("|EXP")} == {k: v for k, v in tA0.items() if k.endswith("|EXP")}
    for x, pole in PODMIANY.items():
        wx = ocena.ocen(prog, out / "t51" / f"{x}_magazyn", tmp_path / x, ocena.METRYKI_K11_1)
        r1 = [q for q in wx["rekordy"] if q["obs_id"] == "S1_wyl" and q["etykieta"] == "EXP"]
        assert len(r1) == 1 and r1[0]["kod"] == "E_NIEZGODNA_OBSERWACJA" and r1[0]["polaczenie"] is False, x
        assert r1[0]["diagnoza"] == [{"ref_id": "R_S1_EXP", "pola": [pole]}], x
        assert r["T51"]["podmiany"][x]["ok"] is True
    # 0 połączeń niedopasowanych par (pliki kart) i rejestr z hashami (pliki) we wszystkich ocenach przebiegu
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
                k = _j(mag / q["karta_ref"])
                assert k["etykieta"] == q["etykieta"] and _klucz_rowny(k["klucz"], q["klucz"]), (wyj.name, q["nr"])
                assert q["sha256_karty_ref"] == _sha(mag / q["karta_ref"]) and q["sha256_serii_ref"] == _sha(mag / k["plik"])
    assert n_pol > 0, "brak połączeń: test par niedopasowanych nie ma czego sprawdzać"


# =========================== S7 ===========================
def test_S7_audyt(k155_run):
    out, r = k155_run
    a = r["audyt"]
    assert r["kontrole"]["S7"]["status"] == "PASS"
    assert a["zapisy"] and all(s == "<przebieg>" or s.startswith("<przebieg>/") for s in a["zapisy"]), \
        [s for s in a["zapisy"] if not s.startswith("<przebieg>")]
    assert a["zapisy_poza"] == [] and a["otwarcia_zakazane"] == [] and a["procesy"] == []
    assert any(s.startswith("<przebieg>/m18/ocena_p") for s in a["zapisy"])   # audyt widzi zapisy M18
    assert not (ROOT / "raporty" / "K15_5_X6_wynik").exists()


# =========================== S8 ===========================
def test_S8_przypadki_bledne(k155_run, tmp_path):
    out, r = k155_run
    X = r["X"]["przypadki"]
    assert r["kontrole"]["S8"]["status"] == "PASS" and all(r["X"]["ok"].values())
    w5 = ocena.ocen(out / "X/X5/prognoza_p", out / "t51/magazyn_A", tmp_path / "X5", ocena.METRYKI_K11_1)
    assert len(w5["rekordy"]) == 6 and {q["kod"] for q in w5["rekordy"]} == {"E_PROGNOZA"} and X["X5"]["kody"] == ["E_PROGNOZA"]
    a, b = (out / "m18/prognoza_p/S1_wyl.csv").read_text(encoding="utf-8").splitlines(), \
        (out / "X/X5/prognoza_p/S1_wyl.csv").read_text(encoding="utf-8").splitlines()
    rozne = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    assert len(a) == len(b) and len(rozne) == 1 and float(b[rozne[0]].split(",")[1]) - float(a[rozne[0]].split(",")[1]) == 1.0
    assert X["X6"]["status"] == "ODMOWA" and X["X6"]["kod"] == "E_ZAPIS" and X["X6"]["katalog_powstal"] is False
    w7 = ocena.ocen(out / "m18/prognoza_p", out / "X/X7/magazyn", tmp_path / "X7", ocena.METRYKI_K11_1)
    k7 = [q["kod"] for q in w7["rekordy"] if q["obs_id"] == "S1_wyl" and q["etykieta"] == "EXP"]
    assert k7 == ["E_ZAMIENNIK"] and X["X7"]["kody"] == k7
    w8 = ocena.ocen(out / "m18/prognoza_u", out / "X/X8/magazyn", tmp_path / "X8", M.METRYKI_U)
    k8 = {f"{q['etykieta']}/{q['metryka']}": {"kod": q["kod"], "polaczenie": q["polaczenie"]} for q in w8["rekordy"]}
    assert k8 == {"EXP/u_dyn": {"kod": "E_METRYKA", "polaczenie": True}, "EXP/u_res": {"kod": "E_METRYKA", "polaczenie": True},
                  "NUM/u_max": {"kod": "E_BRAK_REFERENCJI", "polaczenie": False}} == X["X8"]
    assert X["X9"]["status"] == "FAIL" and X["X9"]["kod"] == "E_WEJSCIE" and X["X9"]["wyjatek"] is None
    assert X["X10"]["rowny"]["status"] == "FAIL" and X["X10"]["wczesniejszy"]["status"] == "FAIL"
    x11 = M.kontrola_przyczyn(_j(out / "X/X11/blokady.json"), _j(ROOT / f"runs/{K151}/results.json"), M.braki_csv(ROOT / f"runs/{K151}/wielkosci_V3.csv"))
    assert x11["status"] == "FAIL" and x11["kod"] == "E_PRZYCZYNY" and X["X11"]["kod"] == "E_PRZYCZYNY"


# =========================== S9 ===========================
def test_S9_scena(k155_run):
    out, r = k155_run
    assert r["kontrole"]["S9"]["status"] == "PASS"
    with open(out / "scena/statusy_V3.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    assert [(int(x["wiersz"]), x["werdykt"], x["kod_M18"]) for x in rows] == \
        [(w["wiersz"], w["werdykt"], "+".join(w["kody"])) for w in r["wiersze"]]
    assert {x["etykieta_sceny"] for x in rows} == {"pokaz techniczny, EXP BLOCKED"}
    assert all(x["werdykt"] == "BLOCKED" for x in rows)
    pliki = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p.name != "results.json")
    assert sorted(r["pliki_sha256"]) == pliki
    for rel, sha in r["pliki_sha256"].items():
        assert _sha(out / rel) == sha, rel
    assert "K15_5.png" in r["pliki_sha256"]


# =========================== definicje (TECH) ===========================
def test_def_kolejnosc_scisle():
    t = "2026-01-01T00:00:00.000000+01:00"
    assert M.kolejnosc([t], t)["status"] == "FAIL" and M.kolejnosc([t], t)["kod"] == "E_KOLEJNOSC"
    assert M.kolejnosc([t], "2026-01-01T00:00:00.000001+01:00")["status"] == "PASS"
    assert M.kolejnosc([t, "2026-01-01T00:00:00.000002+01:00"], "2026-01-01T00:00:00.000001+01:00")["status"] == "FAIL"


@pytest.mark.parametrize("e", [0.08, 0.20, 0.15, 0.04])
def test_def_karta_t51(tmp_path, e):
    p0 = 102100.0
    t, p = [0.0, 0.01, 0.02, 0.03], [p0, p0 + 1000.0, p0 + 2500.0, p0 + 500.0]
    M.karta_t51(tmp_path, "R", "EXP", {"a": 1}, t, p, p0, e)
    _, tr, pr = _seria(tmp_path / "R.csv")
    assert tr == t and pr[0] == p0
    pik_r = max(v - pr[0] for v in pr)
    assert abs((2500.0 - pik_r) / pik_r * 100.0 - 100.0 * e) <= 1e-9


def test_def_wejscia_brak_pliku(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "jest.txt").write_text("x", encoding="utf-8")
    w = M.sprawdz_wejscia({"a/jest.txt": hashlib.sha256(b"x").hexdigest(), "a/brak.csv": "0" * 64}, tmp_path)
    assert w["status"] == "FAIL" and w["kod"] == "E_WEJSCIE" and w["niezgodne"] == ["a/brak.csv"]
    assert w["pliki"]["a/brak.csv"]["faktyczny"] is None and w["pliki"]["a/jest.txt"]["zgodny"] is True


def test_def_rozwiniecie_W2():
    r151 = _j(ROOT / f"runs/{K151}/results.json")
    ids = [b["id"] for b in M.braki_wiersza(r151, ["W1"])]
    assert "S08:W2" in ids and "S08:port_pomiaru" in ids and len(ids) == len(set(ids)) == 5


def test_def_zapisy_poza(tmp_path):
    o = tmp_path / "przebieg"
    lst = [str(o), str(o / "m18" / "a.csv"), str(ROOT / "raporty" / "x.txt"), str(tmp_path / "przebieg2" / "b")]
    assert M.zapisy_poza(lst, o) == [str(ROOT / "raporty" / "x.txt"), str(tmp_path / "przebieg2" / "b")]


def test_def_przyczyny_kolejnosc():
    blok = _j(ROOT / "inputs/przypadki/V3-DEMO/k15_5_blokady.json")
    r151 = _j(ROOT / f"runs/{K151}/results.json")
    for w in blok["wiersze"]:
        pr = M.przyczyny_wiersza(w, blok, M.braki_wiersza(r151, w["W"]))
        kat = [KAT.index(p["kategoria"]) for p in pr]
        assert kat == sorted(kat) and pr[0]["id"].startswith("znany_blad"), w["wiersz"]


# =========================== test P: świeży a zapisany ===========================
def _bez_czasu(q: dict) -> dict:
    return {k: v for k, v in q.items() if k not in ("hash_freeze",)}


def test_P_swiezy_a_zapisany(k155_run, k155_swiezy):
    (a, ra), (b, rb) = k155_run, k155_swiezy
    assert rb["odbior"]["przebieg"] == "PASS" and rb["blad"] is None
    assert {k: v["status"] for k, v in ra["kontrole"].items()} == {k: v["status"] for k, v in rb["kontrole"].items()}
    for pak in ("p", "u"):
        da, db = a / "m18" / f"prognoza_{pak}", b / "m18" / f"prognoza_{pak}"
        assert sorted(p.name for p in da.iterdir()) == sorted(p.name for p in db.iterdir())
        for p in da.iterdir():
            if p.name != "freeze.json":                       # freeze.json ma znacznik czasu
                assert p.read_bytes() == (db / p.name).read_bytes(), f"{pak}/{p.name}"
        fa, fb = _j(da / "freeze.json"), _j(db / "freeze.json")
        assert {k: v for k, v in fa.items() if k not in ("czas_zamrozenia", "hash_freeze")} == \
            {k: v for k, v in fb.items() if k not in ("czas_zamrozenia", "hash_freeze")}
        ka = [_bez_czasu(q) for q in _rej(a / "m18" / f"ocena_{pak}" / "rejestr_porownan.jsonl")]
        kb = [_bez_czasu(q) for q in _rej(b / "m18" / f"ocena_{pak}" / "rejestr_porownan.jsonl")]
        assert ka == kb, pak
    pola = ("wiersz", "werdykt", "kody", "n_rekordow", "przyczyny", "odblokowanie", "rekordy")
    assert [{k: w[k] for k in pola} for w in ra["wiersze"]] == [{k: w[k] for k in pola} for w in rb["wiersze"]]
    assert ra["T51"]["A"] == rb["T51"]["A"] and ra["T51"]["A0"] == rb["T51"]["A0"]
    assert {k: v["ok"] for k, v in ra["T51"]["podmiany"].items()} == {k: v["ok"] for k, v in rb["T51"]["podmiany"].items()}
    assert ra["X"]["ok"] == rb["X"]["ok"]
    assert (a / "scena/statusy_V3.csv").read_bytes() == (b / "scena/statusy_V3.csv").read_bytes()
    assert _j(a / "scena/przyczyny_V3.json") == _j(b / "scena/przyczyny_V3.json")
    # asercje semantyczne obok porównania bajtowego
    assert all(w["werdykt"] == "BLOCKED" for w in rb["wiersze"]) and rb["kontrole"]["S4"]["polaczone"] == 0
    assert rb["T51"]["n_zgodnych_EXP"] == 3 and rb["audyt"]["zapisy_poza"] == []
