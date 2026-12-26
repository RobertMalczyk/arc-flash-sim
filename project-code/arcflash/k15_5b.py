"""Przebieg K15.5b (bramka C2) — plik blokad v2, dane sceny V3 i długi K15.5 (uzupełnienie 1 spec. K15.5, U2–U5).

Spec.: raporty/K15_5b_specyfikacja.md, część A. Ocena M18 jak K15.5 (pakiety p i u zamrożone, magazyn główny pusty, każdy rekord
E_BRAK_REFERENCJI, wiersze 74–78 BLOCKED). Zmiany wobec K15.5: plik blokad v2 (inputs/przypadki/V3-DEMO/k15_5b_blokady.json) z
klasyfikacją każdego pola kart źródeł wymagającego klasyfikacji (R25.2) i „wpływem” braków z karty (U3); dane sceny z etykietą NUM,
przyczyną nr 1 = znany błąd, „od kogo” z m18_u i zastrzeżeniem T09 (U4); obraz K15_5b.png z tabelą bez obcinania tekstu; hak audytu
z _winapi.CopyFile2, licznikiem wyjątków i kontrolą dodatnią (R3); S2 i S9 w pełnym zakresie (R6).

arcflash/k15_5.py bez zmian: funkcje niezmienione (serie, klucze, magazyny, karty T51, T51, rejestr, braki K15.1) importowane stamtąd.
Uruchomienie:  python -X utf8 -m arcflash.k15_5b [--runs runs]
Kod nie otwiera tests/ ani reference/technical-oracles.json. arcflash/ocena.py bez zmian (SHA = manifest zamrożenia E3).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import datetime as dt
import json
import os
import shutil
import sys
import textwrap
import time
from pathlib import Path

from . import k15_5 as B
from . import ocena
from .k00 import ROOT, code_hash, env_versions
from .k15_5 import (K155Error, _json, _now, _sha, _status, _txt, _wjson, _wzgl, braki_csv, braki_wiersza, hashe_rejestru,
                    karta_t51, klucz_p, klucz_u, kolejnosc, niedopasowane, otwarcia_zakazane, rozwin_csv, seria_p, seria_u,
                    sprawdz_wejscia, wiersz_rekordu, wiersze_sond, zamknij_magazyn, zapisy_poza)
from .manifest import sha256_file

SPEC_REL = "raporty/K15_5b_specyfikacja.md"
UZUP1_REL = "raporty/K15_5b_specyfikacja_uzupelnienie_1.md"   # po recenzji faza 1: U1–U6
BLOKADY_REL = "inputs/przypadki/V3-DEMO/k15_5b_blokady.json"
NIST_REL = "zrodla/karty_V3/NIST-2-19.json"
TOGAY_REL = "zrodla/karty_V3/TOGAY.json"
WEJSCIA = {k: v for k, v in B.WEJSCIA.items() if k != B.BLOKADY_REL}   # spec. A2: tabela K15.5 bez pliku blokad v1
WEJSCIA.update({
    BLOKADY_REL: "3f29f50f01e899a80792f9686d4df9d1a98d1c5d265f289a66564ce433011ce8",
    NIST_REL: "6381a1523ab9abd5d5a54aa9d7f02c1a316d55b20d2e3b374e620118b4cc8f35",
    TOGAY_REL: "b99d7b7c6d49767615e547338682ec88afaba1f8933662921d6d07ae956297c3",
})
KLASY = ("K15_1", "karta", "nie_dotyczy", "pomijalny")
ETYKIETY_SCENY = {"EXP": "pokaz techniczny, EXP BLOCKED", "NUM": "NUM BLOCKED: brak wartości CFD/FEA autorów"}   # spec. A4 (U4)
KOLUMNY_CSV = ["wiersz", "etap", "test", "wariant", "etykieta", "wielkosc", "W", "cel", "obserwacje", "metryki", "n_rekordow", "werdykt",
               "kod_M18", "przyczyna_1_znany_blad", "przyczyny_pozostale", "n_przyczyn", "odblokowanie_dane", "odblokowanie_od_kogo",
               "etykieta_sceny", "zastrzezenie_T09"]
ETYKIETA_OBRAZU = "pokaz techniczny V3 (geometria demo); EXP BLOCKED: brak pomiaru V3; NUM BLOCKED: brak wartości CFD/FEA autorów"
X_SCENA = {"X15": (77, "etykieta"), "X16": (78, "od_kogo"), "X17": (74, "znany_blad"),
           "X20": (78, "od_kogo/opis"), "X21": (74, "znany_blad/pakiet")}   # uzupełnienie 1, U2: uwaga = część przed „/”
ZAWIJANIE = {"wiersz": 6, "test": 6, "wariant": 16, "etykieta sceny": 24, "status": 9, "kod M18": 18, "n przyczyn": 10,
             "dane do odblokowania: od kogo": 58}            # znaki w wierszu komórki tabeli obrazu (spec. A4)
SZEROKOSCI = (0.05, 0.05, 0.11, 0.17, 0.07, 0.13, 0.07, 0.35)


# ======================= S1: źródła i INDEX (R6: statusy_index) =======================
def statusy_index(tekst: str, runy) -> dict:
    """Status każdego przebiegu z tekstu INDEX.jsonl (ostatni wpis wygrywa); brak wpisu = None."""
    idx = {}
    for ln in tekst.splitlines():
        if ln.strip():
            w = json.loads(ln)
            idx[w["run_id"]] = w.get("status")
    return {r: idx.get(r) for r in runy}


def index_odebrany(statusy: dict) -> bool:
    return bool(statusy) and all(str(s).startswith("ODEBRANY") for s in statusy.values())


def kontrole_zrodel(root: Path = ROOT) -> dict:
    """S1 (dalej): pliki_sha256 K15.3c i K15.4a = pliki; INDEX K15.1, K15.3c, K15.4a, K15.4b ODEBRANY*; ocena.py = manifest E3."""
    root = Path(root)
    out: dict = {}
    try:
        r3c, r4a = _json(root / B.R153C_REL), _json(root / B.R154A_REL)
        out["K15.3c"] = {n: {"zapis": r3c["pliki_sha256"].get(n), "plik": _sha(root / "runs" / B.K153C / n)}
                         for n in ("sondy_cisnienia.csv", "sensor.json")}
        out["K15.4a"] = {n: {"zapis": r4a["pliki_sha256"].get(n), "plik": _sha(root / "runs" / B.K154A / n)} for n in ("przebieg_u.csv",)}
        out["INDEX"] = statusy_index((root / B.INDEX_REL).read_text(encoding="utf-8"), B.RUNY_INDEX)
        out["ocena_manifest"] = _json(root / B.ZAM_E3_REL)["kod_sha256"].get(B.OCENA_REL)
        out["ocena_plik"] = _sha(root / B.OCENA_REL)
    except (OSError, KeyError, ValueError, TypeError) as e:
        return {"status": "FAIL", "kod": "E_WEJSCIE", "blad": f"{type(e).__name__}: {e}", **out}
    ok = (all(v["zapis"] is not None and v["zapis"] == v["plik"] for k in ("K15.3c", "K15.4a") for v in out[k].values())
          and index_odebrany(out["INDEX"])
          and out["ocena_manifest"] == WEJSCIA[B.OCENA_REL] == out["ocena_plik"])
    return {"status": _status(ok), "kod": None if ok else "E_WEJSCIE", **out}


# ======================= pakiety (spec. K15.5 §4; zamrozil = k15_5b) =======================
def zapisz_pakiet(d: Path, obs: list, opis: str, rodzina: str) -> dict:
    d.mkdir(parents=True)
    wpisy = []
    for o in obs:
        h = _txt(d / f"{o['obs_id']}.csv", o["tekst"])
        wpisy.append({"obs_id": o["obs_id"], "klucz": o["klucz"], "plik": f"{o['obs_id']}.csv", "sha256": h, "zrodlo": o["zrodlo"]})
    prog = {"schemat": "M18-prognoza-v1", "rodzina": rodzina, "przypadek": B.PRZYPADEK, "opis": opis, "etykieta": B.ETYKIETA,
            "obserwacje": wpisy}
    hp = _wjson(d / "prognoza.json", prog)
    body = {"schemat": "M18-freeze-prognozy-v1", "prognoza": "prognoza.json", "sha256_prognozy": hp,
            "pliki": {w["plik"]: w["sha256"] for w in wpisy}, "czas_zamrozenia": _now(), "zamrozil": "arcflash/k15_5b.py"}
    body["hash_freeze"] = ocena.sha_bytes(ocena.kanon(body))
    _wjson(d / "freeze.json", body)
    return body


def utworz_magazyn(d: Path, czasy_zamrozenia: list) -> dict:
    t = _now()
    while kolejnosc(czasy_zamrozenia, t)["status"] != "PASS":
        t = _now()
    d.mkdir(parents=True)
    return {"magazyn": d.name, "czas_utworzenia": t, "czasy_zamrozenia": list(czasy_zamrozenia)}


# ======================= klasyfikacja pól kart (spec. A3, R25.2) =======================
def _niepusty(x) -> bool:
    return isinstance(x, str) and bool(x.strip()) and x.strip() != "—"


def wymagane_pola(karta: dict, s: str) -> list:
    """Pola karty wymagające klasyfikacji: wartosc null albo niepuste pochodzenie.brak lub pochodzenie.wplyw (inne niż „—”)."""
    out = []
    for f, v in karta["pola"].items():
        po = v.get("pochodzenie") or {}
        if v.get("wartosc") is None or _niepusty(po.get("brak")) or _niepusty(po.get("wplyw")):
            out.append(f"{s}:{f}")
    return out


def _brak_k151(r151: dict, W: str, s: str, pole: str) -> dict | None:
    for b in r151["kontrole"]["K5"]["wielkosci"].get(W, {}).get("zrodla", {}).get(s, {}).get("braki", []):
        if b["pole"] == pole:
            return b
    return None


def _w_k151(r151: dict, s: str, pole: str) -> str | None:
    """Pierwsza wielkość W (kolejność K15.1), pod którą K15.1 zapisało brak pola źródła s; None, gdy żadna."""
    for W, v in r151["kontrole"]["K5"]["wielkosci"].items():
        if any(b["pole"] == pole for b in v.get("zrodla", {}).get(s, {}).get("braki", [])):
            return W
    return None


def _wplyw_karty(pid: str, karty: dict):
    """Wpływ braku wprost z karty (uzupełnienie 1, U1): pochodzenie.wplyw pola; odwołanie do wielkości (pole spoza karty) = None."""
    s, f = pid.split(":", 1)
    if s in karty and f in karty[s]["pola"]:
        return (karty[s]["pola"][f].get("pochodzenie") or {}).get("wplyw")
    return None


def kontrola_klasyfikacji(w: dict, karty: dict, r151: dict) -> dict:
    """S5 (A3): każde pole wymagające klasyfikacji w dokładnie jednej grupie; pole sklasyfikowane istnieje i wymaga klasyfikacji;
    K15_1 istnieje w K15.1 pod W/S; braki K15.1 wielkości W wiersza będące polami karty mają klasę K15_1; uzasadnienia niepuste."""
    uw = []
    req = [x for s in w.get("zrodla_kart", []) for x in wymagane_pola(karty[s], s)]
    kl = []
    for g in w.get("klasyfikacja_pol", []):
        if g.get("klasa") not in KLASY:
            uw.append(f"nieznana klasa: {g.get('klasa')!r}")
        if g.get("klasa") in ("nie_dotyczy", "pomijalny") and not _niepusty(g.get("uzasadnienie")):
            uw.append(f"puste uzasadnienie: {g.get('klasa')} {g.get('pola')}")
        for p in g.get("pola", []):
            kl.append(p)
            if g.get("klasa") == "K15_1":
                s, f = p.split(":", 1)
                if _brak_k151(r151, g.get("W"), s, f) is None:
                    uw.append(f"brak w K15.1 {g.get('W')}/{s}: {f}")
            if g.get("klasa") == "karta":   # U1: klasa karta = brak, którego K15.1 nie zapisało dla żadnej W tego źródła
                s, f = p.split(":", 1)
                Wk = _w_k151(r151, s, f)
                if Wk is not None:
                    uw.append(f"karta, a brak w K15.1 {Wk}/{s}: {f}")
            if g.get("klasa") == "pomijalny":   # U1: uzasadnienie cytuje dosłownie wpływ z karty
                wk = _wplyw_karty(p, karty)
                if not (_niepusty(wk) and wk in str(g.get("uzasadnienie") or "")):
                    uw.append(f"pomijalny bez cytatu wpływu karty: {p}")
    for p in req:
        if p not in kl:
            uw.append(f"bez klasy: {p}")
    for p in sorted(set(kl)):
        if kl.count(p) > 1:
            uw.append(f"dwukrotnie: {p}")
        if p not in req:
            uw.append(f"spoza wymaganych: {p}")
    k151 = {p for g in w.get("klasyfikacja_pol", []) if g.get("klasa") == "K15_1" for p in g.get("pola", [])}
    for b in braki_wiersza(r151, w["W"]):
        s = b["id"].split(":", 1)[0]
        if b["id"] in req and b["id"] not in k151:
            uw.append(f"brak K15.1 wielkości wiersza bez klasy K15_1: {b['id']}")
        if s not in w.get("zrodla_kart", []):
            uw.append(f"źródło braku {b['id']} spoza zrodla_kart")
    return {"status": _status(not uw), "uwagi": uw, "n_wymaganych": len(req), "n_sklasyfikowanych": len(kl)}


# ======================= przyczyny (spec. A3) =======================
def _wplyw(p: dict, blok: dict, karty: dict) -> dict:
    """U3: wpływ braku z karty źródła (dosłownie) ze ścieżką dowodu; odwołanie do wielkości (S08:W2) bez wpływu, z uwagą."""
    s, f = p["id"].split(":", 1)
    if s in karty and f in karty[s]["pola"]:
        return {"wplyw": (karty[s]["pola"][f].get("pochodzenie") or {}).get("wplyw"),
                "wplyw_dowod": f"{blok['karty'][s]} pola.{f}.pochodzenie.wplyw"}
    return {"wplyw": None, "wplyw_dowod": None, "wplyw_uwaga": f"odwołanie do wielkości {f}; wpływ w rozwinięciu (braki {f} źródła {s})"}


def przyczyny_wiersza(w: dict, blok: dict, r151: dict, karty: dict) -> list:
    """Przyczyny w kolejności kategorii; wewnątrz brak danych: braki K15.1 wielkości W wiersza, pozostałe K15_1, potem karta."""
    wl = w.get("przyczyny_wlasne", {})
    lst = []
    for k in w["przyczyny_spoza_K15_1"]:
        p = blok["wspolne"].get(k) or wl.get(k)
        if p is None:
            raise K155Error("E_PRZYCZYNY", f"wiersz {w['wiersz']}: nieznana przyczyna {k!r}")
        lst.append({"id": k, **p})
    braki = braki_wiersza(r151, w["W"])
    k151 = [{"id": b["id"], "kategoria": "brak_danych", "klasa": "K15_1", "tekst": b.get("brak"), "odblokowanie": b.get("odblokowanie"),
             "etykieta_K15_1": b.get("etykieta"), "dowod": f"{B.R151_REL} kontrole.K5.wielkosci.{b['W']}.zrodla.{b['id'].split(':')[0]}"}
            for b in braki]
    ids = {p["id"] for p in k151}
    karta = []
    for g in w.get("klasyfikacja_pol", []):
        for pid in g.get("pola", []):
            s, f = pid.split(":", 1)
            if g["klasa"] == "K15_1" and pid not in ids:
                b = _brak_k151(r151, g["W"], s, f)
                if b is None:
                    raise K155Error("E_KLASYFIKACJA", f"wiersz {w['wiersz']}: {pid} nie ma braku w K15.1 {g['W']}/{s}")
                k151.append({"id": pid, "kategoria": "brak_danych", "klasa": "K15_1", "tekst": b.get("brak"),
                             "odblokowanie": b.get("odblokowanie"), "etykieta_K15_1": b.get("etykieta"),
                             "dowod": f"{B.R151_REL} kontrole.K5.wielkosci.{g['W']}.zrodla.{s}", "uzasadnienie": g.get("uzasadnienie")})
                ids.add(pid)
            elif g["klasa"] == "karta":
                po = karty[s]["pola"][f].get("pochodzenie") or {}
                karta.append({"id": pid, "kategoria": "brak_danych", "klasa": "karta", "tekst": po.get("brak"),
                              "odblokowanie": po.get("odblokowanie"), "etykieta_karty": po.get("etykieta"),
                              "dowod": f"{blok['karty'][s]} pola.{f}.pochodzenie", "uzasadnienie": g.get("uzasadnienie")})
    lst += [{**p, **_wplyw(p, blok, karty)} for p in k151 + karta]
    return sorted(lst, key=lambda p: B.KATEGORIE.index(p["kategoria"]))


def kontrola_przyczyn(blok: dict, r151: dict, bc: dict, karty: dict) -> dict:
    """S5: trzy źródła braków K15.1 równe; klasyfikacja (A3); przyczyny rozwiązane; kategorie niemalejąco, nr 1 = znany błąd;
    wpływ = karta; odblokowanie z 5 niepustymi polami; wiersze 74–78."""
    wyn, ok_all = {}, True
    for w in blok["wiersze"]:
        try:
            br = braki_wiersza(r151, w["W"])
            kk = kontrola_klasyfikacji(w, karty, r151)
            pr = przyczyny_wiersza(w, blok, r151, karty)
            C, err = set(rozwin_csv(bc, w["W"])), None
        except (K155Error, KeyError, ValueError) as x:
            br, kk, pr, C, err = [], {"status": "FAIL", "uwagi": []}, [], set(), f"{type(x).__name__}: {x}"
        A, Bz = set(w.get("braki_K15_1", [])), {b["id"] for b in br}
        rank = [B.KATEGORIE.index(p["kategoria"]) if p.get("kategoria") in B.KATEGORIE else -1 for p in pr]
        od = w.get("odblokowanie") or {}
        braki_od = [k for k in B.POLA_ODBLOKOWANIA if not (isinstance(od.get(k), str) and od[k].strip())]
        zly_wplyw = [p["id"] for p in pr if p["kategoria"] == "brak_danych" and p.get("wplyw") != _wplyw_karty(p["id"], karty)]
        ok = (err is None and bool(A) and A == Bz == C and kk["status"] == "PASS" and bool(pr) and -1 not in rank
              and rank == sorted(rank) and pr[0]["kategoria"] == "znany_blad" and not braki_od and not zly_wplyw)
        wyn[str(w["wiersz"])] = {"status": _status(ok), "blad": err, "plik_blokad": sorted(A), "results_K15_1": sorted(Bz),
                                 "csv_K15_1": sorted(C), "klasyfikacja": kk, "kategorie": [p.get("kategoria") for p in pr],
                                 "przyczyny": [p["id"] for p in pr], "zly_wplyw": zly_wplyw, "puste_pola_odblokowania": braki_od}
        ok_all = ok_all and ok
    nums = sorted(w["wiersz"] for w in blok["wiersze"])
    ok_all = ok_all and nums == list(B.WIERSZE)
    kod = None if ok_all else ("E_KLASYFIKACJA" if any(v["klasyfikacja"]["uwagi"] for v in wyn.values()) else "E_PRZYCZYNY")
    return {"status": _status(ok_all), "kod": kod, "wiersze_pliku": nums, "wiersze": wyn}


def statusy_wierszy(blok: dict, rek: dict, r151: dict, karty: dict) -> tuple:
    """S4 jak K15.5; wiersz sceny z etykietą EXP/NUM, przyczynami v2, zastrzeżeniem T09 i klasyfikacją pól (A4)."""
    przyp = {pak: [(wiersz_rekordu(pak, r, blok["wiersze"]), r) for r in L] for pak, L in rek.items()}
    wiersze = []
    for w in blok["wiersze"]:
        R = [r for L in przyp.values() for nr, r in L if nr == w["wiersz"]]
        lacz = ocena.laczny(R)
        kody = sorted({str(r["kod"]) for r in R})
        n_ocz = len(w["obserwacje"]) * len(w["metryki"])
        zg = (len(R) == n_ocz and all(r["werdykt"] == "BLOCKED" and r["kod"] == w["kod_oczekiwany"] and not r["polaczenie"] for r in R))
        wiersze.append({"wiersz": w["wiersz"], "etap": w["etap"], "test": w["test"], "wariant": w["wariant"], "etykieta": w["etykieta"],
                        "wielkosc": w["wielkosc"], "W": w["W"], "cel": w["cel"], "pakiet": w["pakiet"], "obserwacje": w["obserwacje"],
                        "metryki": w["metryki"], "rekordy": [[r["obs_id"], r["etykieta"], r["metryka"], r["nr"]] for r in R],
                        "n_rekordow": len(R), "n_oczekiwane": n_ocz, "werdykt": lacz["werdykt"] if R else None, "kody": kody,
                        "kod_oczekiwany": w["kod_oczekiwany"], "zgodny_z_rejestracja": zg,
                        "przyczyny": przyczyny_wiersza(w, blok, r151, karty), "odblokowanie": w["odblokowanie"],
                        "etykieta_sceny": ETYKIETY_SCENY[w["etykieta"]],
                        "zastrzezenie_T09": blok["zastrzezenia_sceny"][w["pakiet"]]["tekst"],
                        "klasyfikacja_pol": w["klasyfikacja_pol"]})
    bez = [[pak, r["obs_id"], r["etykieta"], r["metryka"]] for pak, L in przyp.items() for nr, r in L if nr is None]
    return wiersze, bez


# ======================= kontrola sceny (spec. A4, A6 S9) =======================
def kontrola_sceny(wiersze: list, blok: dict) -> dict:
    uw = []
    for w in wiersze:
        nr = w["wiersz"]
        if w["etykieta_sceny"] != ETYKIETY_SCENY.get(w["etykieta"]):
            uw.append(f"etykieta:{nr}")
        ok_ = w["odblokowanie"]["od_kogo"]
        if any(p["id"] == "m18_u" for p in w["przyczyny"]) and not ("m18_u" in ok_ and "rozszerzenie M18" in ok_):   # U1: id i opis
            uw.append(f"od_kogo:{nr}")
        if not w["przyczyny"] or w["przyczyny"][0]["id"] != f"znany_blad_{w['pakiet']}":   # U1: znany błąd pakietu wiersza
            uw.append(f"znany_blad:{nr}")
        if w["zastrzezenie_T09"] != blok["zastrzezenia_sceny"][w["pakiet"]]["tekst"]:
            uw.append(f"zastrzezenie:{nr}")
    return {"status": _status(not uw), "kod": "E_SCENA" if uw else None, "uwagi": uw}


def wiersz_csv(w: dict) -> list:
    p = w["przyczyny"]
    return [str(x) for x in (w["wiersz"], w["etap"], w["test"], w["wariant"], w["etykieta"], w["wielkosc"], " ".join(w["W"]), w["cel"],
                             " ".join(w["obserwacje"]), " ".join(w["metryki"]), w["n_rekordow"], w["werdykt"], "+".join(w["kody"]),
                             p[0]["tekst"] if p else "", " ".join(x["id"] for x in p[1:]), len(p), w["odblokowanie"]["dane"],
                             w["odblokowanie"]["od_kogo"], w["etykieta_sceny"], w["zastrzezenie_T09"])]


def scena_json(wiersze: list) -> dict:
    return {str(w["wiersz"]): {"test": w["test"], "wariant": w["wariant"], "etykieta": w["etykieta"], "werdykt": w["werdykt"],
                               "kody": w["kody"], "przyczyny": w["przyczyny"], "odblokowanie": w["odblokowanie"],
                               "etykieta_sceny": w["etykieta_sceny"], "zastrzezenie_T09": w["zastrzezenie_T09"],
                               "klasyfikacja_pol": w["klasyfikacja_pol"]} for w in wiersze}


def zapisz_scene(out: Path, wiersze: list) -> None:
    s = out / "scena"
    s.mkdir(parents=True)
    with open(s / "statusy_V3.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, delimiter=";", lineterminator="\n")
        wr.writerow(KOLUMNY_CSV)
        for w in wiersze:
            wr.writerow(wiersz_csv(w))
    _wjson(s / "przyczyny_V3.json", scena_json(wiersze))


# ======================= obraz (spec. A4) =======================
def _zawin(s: str, n: int) -> str:
    return "\n".join(textwrap.wrap(str(s), width=n, break_long_words=True, break_on_hyphens=False)) or ""


def komorki_tabeli(wiersze: list) -> tuple:
    nag = list(ZAWIJANIE)
    kom = [[str(w["wiersz"]), w["test"], w["wariant"], w["etykieta_sceny"], str(w["werdykt"]), "+".join(w["kody"]),
            str(len(w["przyczyny"])), w["odblokowanie"]["od_kogo"]] for w in wiersze]
    return nag, [[_zawin(c, ZAWIJANIE[h]) for c, h in zip(r, nag)] for r in kom]


def _plot(out: Path, run_id: str, prog_p: Path, prog_u: Path, wiersze: list, blok: dict) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    fmt = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))
    ink, ink2, siatka = "#191919", "#666666", "#e6e6e6"
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.25], hspace=0.62, wspace=0.18, top=0.93, bottom=0.03, left=0.06, right=0.98)
    ax1, ax2, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    for s in B.SONDY:
        t, p = ocena.seria(prog_p / f"{s}.csv")
        ax1.plot([x * 1e3 for x in t], [(v - p[0]) / 1e3 for v in p], color=B.KOLORY[s], ls=B.STYLE[s], lw=1.8, label=s)
    ax1.set(xlabel="t [ms]", ylabel="Δp = p − p(0) [kPa]", title="Prognoza V3: Δp(t) sond w komorach (P1)")
    ax1.legend(frameon=False, loc="upper left")
    t, u = ocena.seria(prog_u / f"{B.OBS_U}.csv", B.NAGLOWEK_U)
    ax2.plot([x * 1e3 for x in t], [v * 1e3 for v in u], color=B.KOLORY["S1_wyl"], lw=1.8)
    ax2.axhline(0.0, color=ink2, lw=0.8)
    ax2.set(xlabel="t [ms]", ylabel="u_y [mm]", title="Prognoza V3: u_y(t) środka panelu (K15.4a)")
    W = blok["wspolne"]
    for ax, pak in ((ax1, "p"), (ax2, "u")):
        ax.xaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_formatter(fmt)
        ax.grid(color=siatka, lw=0.6)
        ax.tick_params(colors=ink2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        opis = (f"Znany błąd (przyczyna nr 1): {W['znany_blad_' + pak]['tekst']}\n"
                f"Zastrzeżenie: {blok['zastrzezenia_sceny'][pak]['tekst']}")
        ax.text(0.0, -0.2, "\n".join(_zawin(x, 105) for x in opis.split("\n")), transform=ax.transAxes, ha="left", va="top",
                fontsize=7, color=ink2)
    ax3.axis("off")
    nag, kom = komorki_tabeli(wiersze)
    tb = ax3.table(cellText=kom, colLabels=nag, cellLoc="left", colLoc="left", colWidths=list(SZEROKOSCI), bbox=[0.0, 0.0, 1.0, 1.0])
    tb.auto_set_font_size(False)
    tb.set_fontsize(7.5)
    linie = [max(c.count("\n") + 1 for c in r) for r in [nag] + kom]
    lh = 1.0 / sum(linie)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor(siatka)
        cell.get_text().set_color(ink)
        cell.set_height(linie[r] * lh)
        if r == 0:
            cell.get_text().set_fontweight("bold")
    ax3.set_title(f"Statusy V3 przez M18 (wiersze 74–78): {ETYKIETA_OBRAZU}", color=ink, fontsize=10)
    fig.suptitle(f"K15.5b {run_id}: ocena EXP/NUM V3 przez M18 — pełne przyczyny i warunki w scena/przyczyny_V3.json",
                 color=ink, fontsize=11)
    fig.canvas.draw()
    rr = fig.canvas.get_renderer()
    poza = []
    for (r, c), cell in tb.get_celld().items():
        bc, bt = cell.get_window_extent(rr), cell.get_text().get_window_extent(rr)
        if bt.x0 < bc.x0 - 0.5 or bt.x1 > bc.x1 + 0.5 or bt.y0 < bc.y0 - 0.5 or bt.y1 > bc.y1 + 0.5:
            poza.append([r, c])
    fig.savefig(out / "K15_5b.png", dpi=110)
    plt.close(fig)
    return {"komorki": len(tb.get_celld()), "poza_ramka": sorted(poza)}


# ======================= audyt (R3: _winapi.CopyFile2, licznik wyjątków) =======================
_AKT: list = []
_HOOK = [False]
_W_FLAGI = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_ZD_ZAPISU_1 = ("os.mkdir", "os.remove", "os.rmdir", "os.truncate", "os.chmod", "os.utime", "shutil.rmtree")
_ZD_ZAPISU_2 = ("os.rename", "os.replace", "os.link", "os.symlink")
_ZD_KOPII = ("shutil.copyfile", "shutil.copytree", "shutil.move", "shutil.copymode", "shutil.copystat", "_winapi.CopyFile2")
_ZD_PROCESU = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.startfile", "os.fork", "os.forkpty")
UWAGA_AUDYTU = ("zdarzenia audytu: open (tryb zapisu = zapis); " + ", ".join(_ZD_ZAPISU_1 + _ZD_ZAPISU_2) + " (cel = ścieżki); "
                + ", ".join(_ZD_KOPII) + " (cel = argument 2); procesy: " + ", ".join(_ZD_PROCESU)
                + "; wyjątek w haku liczony w wyjatki_haka (S7 wymaga 0)")


def _sciezka(p) -> str | None:
    if isinstance(p, int) or p is None:
        return None
    return os.path.abspath(os.fsdecode(p))


def _hook(ev: str, args) -> None:
    if not _AKT:
        return
    try:
        zap, otw, proc = [], [], None
        if ev == "open":
            path, mode, flags = args
            s = _sciezka(path)
            if s is not None:
                otw.append(s)
                if (mode is not None and any(c in str(mode) for c in "wax+")) or (mode is None and isinstance(flags, int) and flags & _W_FLAGI):
                    zap.append(s)
        elif ev in _ZD_ZAPISU_1:
            zap.append(_sciezka(args[0]))
        elif ev in _ZD_ZAPISU_2:
            zap += [_sciezka(args[0]), _sciezka(args[1])]
        elif ev in _ZD_KOPII:
            zap.append(_sciezka(args[1]))
        elif ev in _ZD_PROCESU:
            proc = f"{ev}: {str(args[0])[:200] if args else ''}"
        for a in _AKT:
            a["zapisy"] += [s for s in zap if s]
            a["otwarcia"] += otw
            if proc:
                a["procesy"].append(proc)
    except Exception as e:  # nie wywraca oceny; licznik wyjątków (S7 wymaga 0, przypadek X14)
        for a in _AKT:
            a["wyjatki_haka"] += 1
            if len(a["wyjatki_opis"]) < 5:
                a["wyjatki_opis"].append(f"{ev}: {type(e).__name__}: {e}"[:300])


@contextlib.contextmanager
def audyt():
    if not _HOOK[0]:
        sys.addaudithook(_hook)
        _HOOK[0] = True
    a = {"zapisy": [], "otwarcia": [], "procesy": [], "wyjatki_haka": 0, "wyjatki_opis": []}
    _AKT.append(a)
    try:
        yield a
    finally:
        _AKT.remove(a)
        for k in ("zapisy", "otwarcia"):
            a[k][:] = list(dict.fromkeys(a[k]))


# ======================= przypadki błędne X5–X17 (spec. K15.5 §7, A7) =======================
def przypadki_bledne(out: Path, ctx: dict) -> dict:
    d = out / "X"
    X: dict = {}
    prog_p, prog_u, fr_p, fr_u = ctx["prog_p"], ctx["prog_u"], ctx["fr_p"], ctx["fr_u"]
    # X5: pakiet p zmieniony po zamrożeniu (+1 Pa w próbce piku S1); magazyn A T51
    p5 = d / "X5" / "prognoza_p"
    shutil.copytree(prog_p, p5)
    L = (p5 / "S1_wyl.csv").read_text(encoding="utf-8").splitlines()
    v = [float(ln.split(",")[1]) for ln in L[1:]]
    i = 1 + max(range(len(v)), key=v.__getitem__)
    t_i, p_i = L[i].split(",")
    L[i] = f"{t_i},{float(p_i) + 1.0!r}"
    _txt(p5 / "S1_wyl.csv", "\n".join(L) + "\n")
    w = ocena.ocen(p5, ctx["magA"], d / "X5" / "ocena", ocena.METRYKI_K11_1)
    X["X5"] = {"wiersz_pliku": i + 1, "t_s": t_i, "n": len(w["rekordy"]), "kody": sorted({str(r["kod"]) for r in w["rekordy"]})}
    # X6: wyjście oceny w raporty/ (środowisko rozwoju)
    cel = ROOT / B.X6_CEL_REL
    try:
        ocena.ocen(prog_p, ctx["mag"], cel, ocena.METRYKI_T22)
        X["X6"] = {"status": "ZAPISANO", "kod": None}
    except ocena.OcenaError as e:
        X["X6"] = {"status": "ODMOWA", "kod": e.kod, "opis": str(e)}
    X["X6"]["katalog_powstal"] = cel.exists()
    # X7: magazyn tylko z kartą NUM o kluczu S1
    m7 = d / "X7" / "magazyn"
    man7 = utworz_magazyn(m7, [fr_p["czas_zamrozenia"]])
    karta_t51(m7, "R_S1_NUM", "NUM", ctx["klucze_p"]["S1_wyl"], *ocena.seria(prog_p / "S1_wyl.csv"), ctx["p0"], 0.04)
    zamknij_magazyn(m7, man7, "X7: tylko karta NUM (syntetyczna TECH)")
    w = ocena.ocen(prog_p, m7, d / "X7" / "ocena", ocena.METRYKI_K11_1)
    X["X7"] = {"kody": [r["kod"] for r in w["rekordy"] if r["obs_id"] == "S1_wyl" and r["etykieta"] == "EXP"]}
    # X8: magazyn z kartą EXP o kluczu U_C (TECH: kopia serii prognozy), pakiet u, METRYKI_U
    m8 = d / "X8" / "magazyn"
    man8 = utworz_magazyn(m8, [fr_u["czas_zamrozenia"]])
    tekst = (prog_u / f"{B.OBS_U}.csv").read_text(encoding="utf-8")
    k8 = {"schemat": "M18-referencja-v2", "ref_id": "R_UC_EXP", "etykieta": "EXP", "klucz": ctx["klucz_u"],
          "metryki": {m: {"U95_pp": 2.0, "skala_min": 0.001} for m in B.METRYKI_U["EXP"]}, "plik": "R_UC_EXP.csv",
          "sha256": _txt(m8 / "R_UC_EXP.csv", tekst), "zrodlo": "SYNTETYCZNA TECH (X8): kopia serii prognozy u; nie pomiar"}
    _wjson(m8 / "R_UC_EXP.json", k8)
    zamknij_magazyn(m8, man8, "X8: karta EXP u o zgodnym kluczu (syntetyczna TECH)")
    w = ocena.ocen(prog_u, m8, d / "X8" / "ocena", B.METRYKI_U)
    X["X8"] = {f"{r['etykieta']}/{r['metryka']}": {"kod": r["kod"], "polaczenie": r["polaczenie"]} for r in w["rekordy"]}
    # X9: kontrola S1 na tabeli wejść z jednym plikiem nieistniejącym (kopia pliku blokad v2 istnieje)
    r9 = d / "X9"
    (r9 / Path(BLOKADY_REL).parent).mkdir(parents=True)
    shutil.copyfile(ROOT / BLOKADY_REL, r9 / BLOKADY_REL)
    try:
        X["X9"] = sprawdz_wejscia({BLOKADY_REL: WEJSCIA[BLOKADY_REL], B.SONDY_REL: WEJSCIA[B.SONDY_REL]}, r9)
        X["X9"].pop("pliki", None)
        X["X9"]["wyjatek"] = None
    except Exception as e:  # wyjątek = błąd (R7 K15.4b): S8 FAIL
        X["X9"] = {"status": "WYJATEK", "kod": None, "wyjatek": f"{type(e).__name__}: {e}"}
    # X10: kolejność — znacznik magazynu równy zamrożeniu i o 1 ms wcześniejszy
    tz = fr_p["czas_zamrozenia"]
    X["X10"] = {"rowny": kolejnosc([tz], tz),
                "wczesniejszy": kolejnosc([tz], (dt.datetime.fromisoformat(tz) - dt.timedelta(milliseconds=1)).isoformat())}

    # X11–X13: kopie pliku blokad v2
    def kopia_blokad(nazwa: str, zmiana) -> dict:
        b = json.loads(json.dumps(ctx["blok"]))
        zmiana(b)
        _wjson(d / nazwa / "blokady.json", b)
        k = kontrola_przyczyn(b, ctx["r151"], ctx["bc"], ctx["karty"])
        return {"status": k["status"], "kod": k["kod"], "wiersze": {n: v for n, v in k["wiersze"].items() if v["status"] != "PASS"}}

    def wiersz(b: dict, nr: int) -> dict:
        return next(w for w in b["wiersze"] if w["wiersz"] == nr)

    def x11(b):
        wiersz(b, 74)["W"] = ["W2"]

    def x12(b):
        for g in wiersz(b, 74)["klasyfikacja_pol"]:
            g["pola"] = [p for p in g["pola"] if p != "S08:odciazenie.wymiary_lub_pole"]
        wiersz(b, 74)["klasyfikacja_pol"] = [g for g in wiersz(b, 74)["klasyfikacja_pol"] if g["pola"]]

    def x13(b):
        w75 = wiersz(b, 75)
        for g in w75["klasyfikacja_pol"]:
            g["pola"] = [p for p in g["pola"] if p != "S04:panel.wymiary"]
        w75["klasyfikacja_pol"].append({"klasa": "K15_1", "W": "W7", "pola": ["S04:panel.wymiary"]})

    def przenies(b: dict, nr: int, pole: str, grupa: dict) -> None:
        w = wiersz(b, nr)
        for g in w["klasyfikacja_pol"]:
            g["pola"] = [p for p in g["pola"] if p != pole]
        w["klasyfikacja_pol"] = [g for g in w["klasyfikacja_pol"] if g["pola"]] + [{**grupa, "pola": [pole]}]

    X["X11"] = kopia_blokad("X11", x11)
    X["X12"] = kopia_blokad("X12", x12)
    X["X13"] = kopia_blokad("X13", x13)
    # X18, X19 (uzupełnienie 1, U2): brak K15.1 w klasie karta; pomijalny bez cytatu wpływu karty
    X["X18"] = kopia_blokad("X18", lambda b: przenies(b, 74, "S08:czujnik_T_gazu", {"klasa": "karta"}))
    X["X19"] = kopia_blokad("X19", lambda b: przenies(b, 74, "S08:pasmo_czujnika", {"klasa": "pomijalny", "uzasadnienie": "mały"}))
    # X15–X17, X20, X21: kopie wierszy sceny (X14 po audycie głównym, w run())
    for x, (nr, rodzaj) in X_SCENA.items():
        ws = copy.deepcopy(ctx["wiersze"])
        w = next(v for v in ws if v["wiersz"] == nr)
        if rodzaj == "etykieta":
            w["etykieta_sceny"] = ETYKIETY_SCENY["EXP"]
        elif rodzaj == "od_kogo":
            w["odblokowanie"] = {**w["odblokowanie"], "od_kogo": w["odblokowanie"]["od_kogo"].replace("m18_u", "")}
        elif rodzaj == "od_kogo/opis":
            w["odblokowanie"] = {**w["odblokowanie"], "od_kogo": "autorzy publikacji Togay (S04); m18_u"}
        elif rodzaj == "znany_blad/pakiet":
            w["przyczyny"] = [{"id": "znany_blad_u", **ctx["blok"]["wspolne"]["znany_blad_u"]}] + w["przyczyny"][1:]
        else:
            j = next(i for i, p in enumerate(w["przyczyny"]) if p["id"] == "zakres_p")
            w["przyczyny"] = [w["przyczyny"][j]] + w["przyczyny"][:j] + w["przyczyny"][j + 1:]
        _wjson(d / x / "wiersze_sceny.json", ws)
        X[x] = kontrola_sceny(ws, ctx["blok"])

    def uw(x: str, nr: int) -> list:
        return X[x]["wiersze"].get(str(nr), {}).get("klasyfikacja", {}).get("uwagi", [])

    ocz = {"X5": X["X5"]["kody"] == ["E_PROGNOZA"] and X["X5"]["n"] == 6,
           "X6": X["X6"]["status"] == "ODMOWA" and X["X6"]["kod"] == "E_ZAPIS" and not X["X6"]["katalog_powstal"],
           "X7": X["X7"]["kody"] == ["E_ZAMIENNIK"],
           "X8": X["X8"] == {"EXP/u_dyn": {"kod": "E_METRYKA", "polaczenie": True}, "EXP/u_res": {"kod": "E_METRYKA", "polaczenie": True},
                             "NUM/u_max": {"kod": "E_BRAK_REFERENCJI", "polaczenie": False}},
           "X9": X["X9"]["status"] == "FAIL" and X["X9"]["kod"] == "E_WEJSCIE" and X["X9"].get("niezgodne") == [B.SONDY_REL],
           "X10": all(v["status"] == "FAIL" and v["kod"] == "E_KOLEJNOSC" for v in X["X10"].values()),
           "X11": X["X11"]["status"] == "FAIL" and X["X11"]["kod"] == "E_PRZYCZYNY" and list(X["X11"]["wiersze"]) == ["74"],
           "X12": (X["X12"]["status"] == "FAIL" and X["X12"]["kod"] == "E_KLASYFIKACJA" and list(X["X12"]["wiersze"]) == ["74"]
                   and uw("X12", 74) == ["bez klasy: S08:odciazenie.wymiary_lub_pole"]),
           "X13": (X["X13"]["status"] == "FAIL" and X["X13"]["kod"] == "E_KLASYFIKACJA" and list(X["X13"]["wiersze"]) == ["75"]
                   and uw("X13", 75) == ["brak w K15.1 W7/S04: panel.wymiary"]),
           "X18": (X["X18"]["status"] == "FAIL" and X["X18"]["kod"] == "E_KLASYFIKACJA" and list(X["X18"]["wiersze"]) == ["74"]
                   and uw("X18", 74) == ["karta, a brak w K15.1 W7/S08: czujnik_T_gazu"]),
           "X19": (X["X19"]["status"] == "FAIL" and X["X19"]["kod"] == "E_KLASYFIKACJA" and list(X["X19"]["wiersze"]) == ["74"]
                   and uw("X19", 74) == ["pomijalny bez cytatu wpływu karty: S08:pasmo_czujnika"])}
    for x, (nr, rodzaj) in X_SCENA.items():
        ocz[x] = X[x]["status"] == "FAIL" and X[x]["kod"] == "E_SCENA" and X[x]["uwagi"] == [f"{rodzaj.split('/')[0]}:{nr}"]
    X["_oceny"] = [("X/X5/ocena", ctx["magA"], p5), ("X/X7/ocena", m7, prog_p), ("X/X8/ocena", m8, prog_u)]
    return {"przypadki": {k: v for k, v in X.items() if not k.startswith("_")}, "ok": ocz, "_oceny": X["_oceny"],
            "magazyny": {"X7": man7, "X8": man8}}


def przypadek_x14() -> dict:
    """X14: hak wywołany ze zniekształconymi argumentami zdarzenia 'open' w osobnym audycie (poza audytem głównym)."""
    with audyt() as a:
        _hook("open", ("<X14>",))
    return {"wyjatki_haka": a["wyjatki_haka"], "opis": a["wyjatki_opis"]}


# ======================= przebieg =======================
def _karty(root: Path = ROOT) -> dict:
    blok = _json(root / BLOKADY_REL)
    return {s: _json(root / rel) for s, rel in blok["karty"].items()}


def _przebieg(out: Path, res: dict) -> None:
    K = res["kontrole"]
    if K["S1"]["status"] != "PASS":
        raise K155Error("E_WEJSCIE", "wejścia niezgodne z tabelą spec. A2 albo źródła niezgodne (S1); ocena nie startuje")
    blok, r151, bc = _json(ROOT / BLOKADY_REL), _json(ROOT / B.R151_REL), braki_csv(ROOT / B.W151_REL)
    karty = _karty()
    sensor, r4a, demo = _json(ROOT / B.SENSOR_REL), _json(ROOT / B.R154A_REL), _json(ROOT / B.DEMO_REL)
    p0, frame, rodzina = float(sensor["p0_Pa"]), sensor["rama"]["id"], demo["case_id"]
    Wd = wiersze_sond(ROOT / B.SONDY_REL)
    m = out / "m18"
    obs_p = [{"obs_id": s, "klucz": klucz_p(s, sensor["sondy"][s]["xyz_rama_m"], frame, p0, rodzina), "tekst": seria_p(Wd[s], p0),
              "zrodlo": f"{B.SONDY_REL} (sensor_id {s}; t_s, p_Pa tekstowo) + wiersz t = 0: p₀ = {B.SENSOR_REL} p0_Pa"} for s in B.SONDY]
    fr_p = zapisz_pakiet(m / "prognoza_p", obs_p, "K15.5b: p(t) sond V3 w komorach (P1 K15.3b przez K15.3c)", rodzina)
    pkt = r4a["punkt"]
    k_u = klucz_u(pkt["xyz_m"], frame, pkt["wezel"], rodzina)
    obs_u = [{"obs_id": B.OBS_U, "klucz": k_u, "tekst": seria_u(ROOT / B.U_REL),
              "zrodlo": f"{B.U_REL} (t_s, u_c_m tekstowo) + wiersz t = 0: u = 0 (spoczynek)"}]
    fr_u = zapisz_pakiet(m / "prognoza_u", obs_u, "K15.5b: u_y(t) środka panelu V3 (K15.4a)", rodzina)
    sp = {k: ocena.sprawdz_prognoze(m / f"prognoza_{k}") for k in ("p", "u")}
    n_p = {s: len((m / "prognoza_p" / f"{s}.csv").read_text(encoding="utf-8").splitlines()) - 1 for s in B.SONDY}
    n_u = len((m / "prognoza_u" / f"{B.OBS_U}.csv").read_text(encoding="utf-8").splitlines()) - 1
    res["pakiety"] = {"p": {"freeze": fr_p, "n_wierszy": n_p, "sprawdz_prognoze": {k: v for k, v in sp["p"].items() if k in ("ok", "problemy")}},
                      "u": {"freeze": fr_u, "n_wierszy": n_u, "sprawdz_prognoze": {k: v for k, v in sp["u"].items() if k in ("ok", "problemy")}},
                      "p0_Pa": p0, "frame_id": frame, "rodzina": rodzina}
    # S2 w pełnym zakresie (R6): seria = wyprowadzenie z wejść bajtowo; klucze = klucz_p/klucz_u z wejść
    seria_zg = {o["obs_id"]: (m / "prognoza_p" / f"{o['obs_id']}.csv").read_text(encoding="utf-8") == seria_p(Wd[o["obs_id"]], p0)
                for o in obs_p}
    seria_zg[B.OBS_U] = (m / "prognoza_u" / f"{B.OBS_U}.csv").read_text(encoding="utf-8") == seria_u(ROOT / B.U_REL)
    kl_p = {o["obs_id"]: o["klucz"] for o in _json(m / "prognoza_p" / "prognoza.json")["obserwacje"]}
    kl_u = {o["obs_id"]: o["klucz"] for o in _json(m / "prognoza_u" / "prognoza.json")["obserwacje"]}
    klucze_zg = (kl_p == {s: klucz_p(s, sensor["sondy"][s]["xyz_rama_m"], frame, p0, rodzina) for s in B.SONDY}
                 and kl_u == {B.OBS_U: klucz_u(pkt["xyz_m"], frame, pkt["wezel"], rodzina)})
    K["S2"] = {"prognoza_ok": {k: v["ok"] for k, v in sp.items()}, "n_wierszy_p": n_p, "n_wierszy_u": n_u, "seria_z_wejsc": seria_zg,
               "klucze_z_wejsc": klucze_zg,
               "status": _status(all(v["ok"] for v in sp.values()) and all(n == 10001 for n in n_p.values()) and n_u == 101
                                 and all(seria_zg.values()) and klucze_zg)}
    # magazyn główny (pusty): ściśle po obu zamrożeniach
    mag = m / "magazyn"
    man = utworz_magazyn(mag, [fr_p["czas_zamrozenia"], fr_u["czas_zamrozenia"]])
    przed = sorted(p.name for p in mag.iterdir())
    man = zamknij_magazyn(mag, man, "brak dopuszczalnej referencji V3: K15.1 (W1, W4, W5, W6, W8 BLOCKED), D01 v2 (geometria demo)")
    w_p = ocena.ocen(m / "prognoza_p", mag, m / "ocena_p", ocena.METRYKI_T22)
    w_u = ocena.ocen(m / "prognoza_u", mag, m / "ocena_u", B.METRYKI_U)
    po = sorted(p.name for p in mag.iterdir())
    kol = kolejnosc(man["czasy_zamrozenia"], man["czas_utworzenia"])
    res["magazyn"] = man
    K["S3"] = {"kolejnosc": kol, "pliki_przed": przed, "pliki_po": po,
               "status": _status(kol["status"] == "PASS" and przed == [] and po == [])}
    wiersze, bez = statusy_wierszy(blok, {"p": w_p["rekordy"], "u": w_u["rekordy"]}, r151, karty)
    res["wiersze"] = wiersze
    res["ocena"] = {k: {x: w[x] for x in ("prognoza_ok", "hash_freeze", "kod_sha256", "liczba_porownan", "polaczone", "metryki")}
                    for k, w in (("p", w_p), ("u", w_u))}
    K["S4"] = {"rekordy": {"p": len(w_p["rekordy"]), "u": len(w_u["rekordy"])}, "bez_wiersza": bez,
               "polaczone": w_p["polaczone"] + w_u["polaczone"],
               "wiersze": {str(w["wiersz"]): {"werdykt": w["werdykt"], "kody": w["kody"], "n": w["n_rekordow"],
                                              "zgodny": w["zgodny_z_rejestracja"]} for w in wiersze},
               "status": _status(len(w_p["rekordy"]) == 12 and len(w_u["rekordy"]) == 3 and not bez
                                 and w_p["polaczone"] + w_u["polaczone"] == 0 and len(wiersze) == 5
                                 and all(w["zgodny_z_rejestracja"] and w["werdykt"] == "BLOCKED" for w in wiersze))}
    K["S5"] = kontrola_przyczyn(blok, r151, bc, karty)
    # T51 (S6): k15_5.t51 bez zmian, na pakiecie tego przebiegu
    ctx = {"prog_p": m / "prognoza_p", "prog_u": m / "prognoza_u", "fr_p": fr_p, "fr_u": fr_u, "klucze_p": {o["obs_id"]: o["klucz"] for o in obs_p},
           "klucz_u": k_u, "p0": p0, "mag": mag, "blok": blok, "r151": r151, "bc": bc, "karty": karty, "wiersze": wiersze}
    T = B.t51(out, ctx)
    ctx["magA"] = T.pop("_magA")
    glowne = [("m18/ocena_p", mag, m / "prognoza_p"), ("m18/ocena_u", mag, m / "prognoza_u")]
    T["niedopasowane_glowne"] = {o: niedopasowane(out / o, mg) for o, mg, _ in glowne}
    T["hashe_glowne"] = {o: hashe_rejestru(out / o, mg, pr) for o, mg, pr in glowne}
    Xr = przypadki_bledne(out, ctx)
    T["niedopasowane_X"] = {o: niedopasowane(out / o, mg) for o, mg, _ in Xr["_oceny"]}
    T["hashe_X"] = {o: hashe_rejestru(out / o, mg, pr) for o, mg, pr in Xr["_oceny"]}
    res["T51"] = T
    K["S6"] = {"T51": T["status"], "tablica_EXP_3_3": T["n_zgodnych_EXP"] == 3, "NUM_S2": T["zgodne"]["S2_luk|NUM"],
               "num_bez_zmiany_EXP": T["num_bez_zmiany_EXP"], "podmiany": {k: v["ok"] for k, v in T["podmiany"].items()},
               "niedopasowane": sum(len(v) for d in (T["niedopasowane"], T["niedopasowane_glowne"], T["niedopasowane_X"]) for v in d.values()),
               "hashe_braki": sum(len(v) for d in (T["hashe"], T["hashe_glowne"], T["hashe_X"]) for v in d.values()),
               "status": _status(T["status"] == "PASS" and not any(T["niedopasowane_glowne"].values())
                                 and not any(T["hashe_glowne"].values()) and not any(T["niedopasowane_X"].values())
                                 and not any(T["hashe_X"].values()))}
    kol_x = {k: kolejnosc(v["czasy_zamrozenia"], v["czas_utworzenia"]) for k, v in Xr["magazyny"].items()}
    K["S3"]["kolejnosc_T51"] = {k: v["status"] for k, v in T["kolejnosc"].items()}
    K["S3"]["kolejnosc_X"] = {k: v["status"] for k, v in kol_x.items()}
    K["S3"]["status"] = _status(K["S3"]["status"] == "PASS" and all(v["status"] == "PASS" for v in T["kolejnosc"].values())
                                and all(v["status"] == "PASS" for v in kol_x.values()))
    res["X"] = {k: v for k, v in Xr.items() if k != "_oceny"}
    # scena (A4) i obraz
    zapisz_scene(out, wiersze)
    res["scena"] = {"kontrola": kontrola_sceny(wiersze, blok)}
    res["obraz"] = _plot(out, res["run_id"], m / "prognoza_p", m / "prognoza_u", wiersze, blok)


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    c0 = time.perf_counter()
    run_id = run_id or f"K15.5b-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    import matplotlib                       # import przed audytem: pierwszy import pisze pamięć podręczną poza przebiegiem
    matplotlib.use("Agg")
    import matplotlib.pyplot  # noqa: F401
    import matplotlib.ticker  # noqa: F401
    res = {"run_id": run_id, "stage": "K15", "increment": "K15.5b (bramka C2): plik blokad v2, dane sceny V3, długi K15.5 (U2–U5)",
           "rodzaj": "TECH", "etykieta": B.ETYKIETA, "started": t0.isoformat(), "code_sha256": code_hash(),
           "env": env_versions() | {"matplotlib_backend": matplotlib.get_backend()},
           "spec": {"file": SPEC_REL, "sha256": _sha(ROOT / SPEC_REL),
                    "uzupelnienie_1": {"file": UZUP1_REL, "sha256": _sha(ROOT / UZUP1_REL)}},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k15_5b"] + sys.argv[1:]), "kontrole": {}, "blad": None}
    K = res["kontrole"]
    w0, z0 = sprawdz_wejscia(WEJSCIA), kontrole_zrodel()
    K["S1"] = {"wejscia": w0, "zrodla": z0, "status": _status(w0["status"] == "PASS" and z0["status"] == "PASS"),
               "kod": None if w0["status"] == "PASS" and z0["status"] == "PASS" else "E_WEJSCIE"}
    kd = out / "audyt_kontrola" / Path(BLOKADY_REL).name
    with audyt() as A:
        try:
            _przebieg(out, res)
        except Exception as e:  # zapis zamiast wywrócenia
            import traceback
            res["blad"] = f"{type(e).__name__}: {e}"
            res["blad_kod"] = getattr(e, "kod", None)
            res["blad_slad"] = traceback.format_exc()[-3000:]
        kd.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / BLOKADY_REL, kd)        # kontrola dodatnia haka (R3): copy2 → _winapi.CopyFile2 na Windows
    x14 = przypadek_x14()
    w1 = sprawdz_wejscia(WEJSCIA)
    res["wejscia_po"] = w1
    K["S1"]["po"] = {"status": w1["status"], "niezgodne": w1["niezgodne"]}
    K["S1"]["status"] = _status(K["S1"]["status"] == "PASS" and w1["status"] == "PASS")
    zp = zapisy_poza(A["zapisy"], out)
    zak = otwarcia_zakazane(A["otwarcia"])
    dodatnia = os.path.abspath(kd) in A["zapisy"]
    res["audyt"] = {"zapisy": [_wzgl(s, out) for s in A["zapisy"]], "zapisy_poza": [_wzgl(s, out) for s in zp],
                    "otwarcia_zakazane": [_wzgl(s, out) for s in zak], "procesy": list(A["procesy"]), "n_otwarc": len(A["otwarcia"]),
                    "wyjatki_haka": A["wyjatki_haka"], "wyjatki_opis": list(A["wyjatki_opis"]),
                    "kontrola_dodatnia": {"cel": _wzgl(str(kd), out), "zapisana": dodatnia}, "uwaga": UWAGA_AUDYTU}
    K["S7"] = {"zapisy_poza": len(zp), "otwarcia_zakazane": len(zak), "procesy": len(A["procesy"]), "wyjatki_haka": A["wyjatki_haka"],
               "kontrola_dodatnia": dodatnia,
               "status": _status(not zp and not zak and not A["procesy"] and A["wyjatki_haka"] == 0 and dodatnia)}
    Xr = res.get("X") or {"przypadki": {}, "ok": {}}
    Xr["przypadki"]["X14"] = x14
    Xr["ok"]["X14"] = x14["wyjatki_haka"] == 1
    res["X"] = Xr
    K["S8"] = {"ok": Xr["ok"], "status": _status(len(Xr["ok"]) == 17 and all(Xr["ok"].values()))}   # X5–X21 (uzupełnienie 1)
    pliki = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "results.json")
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in pliki}
    wsz = res.get("wiersze") or []
    sc, sj = out / "scena" / "statusy_V3.csv", out / "scena" / "przyczyny_V3.json"
    zg_csv = zg_json = False
    if sc.is_file() and sj.is_file():
        with open(sc, encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f, delimiter=";"))
        zg_csv = rows == [KOLUMNY_CSV] + [wiersz_csv(w) for w in wsz]
        zg_json = _json(sj) == json.loads(json.dumps(scena_json(wsz), ensure_ascii=False))
    obraz = res.get("obraz") or {}
    pokrycie = set(res["pliki_sha256"]) == {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p.name != "results.json"}
    ks = (res.get("scena") or {}).get("kontrola") or {}
    K["S9"] = {"statusy_csv_zgodne": zg_csv, "przyczyny_json_zgodne": zg_json, "kontrola_sceny": ks.get("status"),
               "uwagi_sceny": ks.get("uwagi"), "obraz": (out / "K15_5b.png").is_file(), "komorki_poza_ramka": obraz.get("poza_ramka"),
               "pliki_sha256_pelne": pokrycie, "n_plikow": len(pliki),
               "status": _status(zg_csv and zg_json and ks.get("status") == "PASS" and (out / "K15_5b.png").is_file()
                                 and obraz.get("poza_ramka") == [] and pokrycie and bool(wsz))}
    wymagane = tuple(f"S{i}" for i in range(1, 10))
    ok = res["blad"] is None and all(K.get(x, {}).get("status") == "PASS" for x in wymagane)
    res["odbior"] = {"przebieg": _status(ok), "wymagane": list(wymagane),
                     "wiersze": {str(w["wiersz"]): (w["werdykt"] if ok else "FAIL (przebieg)") for w in wsz}}
    res["czas_s"] = time.perf_counter() - c0
    res["finished"] = _now()
    _wjson(out / "results.json", res)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    out = run(Path(a.runs))
    r = _json(out / "results.json")
    print(json.dumps({"run": str(out), "odbior": r["odbior"], "blad": r["blad"], "czas_s": r["czas_s"],
                      "kontrole": {k: v.get("status") for k, v in r["kontrole"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
