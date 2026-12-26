"""Przebieg K17.1 (C4): ocena dwóch czystych odtworzeń (T19), dwóch regresji (T28), monitora pracy AI (T53) i raport pracy AI.

Spec.: raporty/K17_1_specyfikacja.md. Bez solvera. Moduł czyta wyniki tools/starty.py, tools/regresja.py, tools/sesje.py i ponownego filmu.
Uruchomienie: python -X utf8 -m arcflash.k17_1 [--konfiguracja PLIK] [--dev]
Przykład błędu AI: python -X utf8 -m arcflash.k17_1 --przyklad
"""
from __future__ import annotations

import argparse
import collections
import copy
import csv
import datetime as dt
import hashlib
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from . import k08_4a, k14_4
from .k00 import ROOT, code_hash, env_versions
from .koszt import KAT
from .monitor import NIEUSTALONY, unmarked_gaps
from .repro import REL_LIMIT

SPEC_REL = "raporty/K17_1_specyfikacja.md"
KONF_REL = "inputs/przypadki/C4/odtworzenie.json"
P1_NOWY = "runs/K14.3a-20261217T134353-8084ebee"
P1_ODEBRANY = "runs/K15.3b-20261215T141402-1e058d57"
FEA_A = ("runs/K15.4a-20261216T114509-f732f38d/ccx/dyn", "dyn")
FEA_B = ("runs/K15.4b-20261216T142607-d2219541/T09/h2", "t09_h2")
FEA_WEJ = ("fea.inp", "material.inp", "obciazenie_amp.inp", "obciazenie_cload.inp")
E3_STARA = "runs/K08.4a-20261214T150005-e9455ab2/E3_B/cfd/bieg/case"
E3_NOWA = "runs/K08.4a-20261214T150005-e9455ab2/E3_Bprim/cfd/bieg/case"
PLIKI_FILMU = ("film/arc_flash_combined.mp4", "film/arc_flash_pressure.mp4", "film/arc_flash_temperature.mp4", "indeks_klatek.csv", "wykresy_dane.csv",
               "plansze/plansza_1.png", "plansze/plansza_2.png", "plansze/plansza_3.png", "plansze/plansza_4.png")
ETYKIETA = "pełne biegi V3 poza P1 nie były powtarzane"


class K171Error(ValueError):
    def __init__(self, kod: str, opis: str):
        super().__init__(f"{kod}: {opis}")
        self.kod = kod


def _json(p) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _st(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


# ======================= T19: starty i metryki =======================
RE_RUN = re.compile(r"-\d{8}T\d{6,}-[0-9a-f]{8}(?:-[0-9a-f]{4})?")
WERDYKTY = ("PASS", "FAIL", "BLOCKED")


def _klucze(o) -> list[tuple]:
    """Pary (klucz, wartość); run_id w nazwie pola zastąpiony numerem kolejnym, bo każdy przebieg nadaje inny."""
    if isinstance(o, list):
        return [(str(i), v) for i, v in enumerate(o)]
    out, n = [], collections.Counter()
    for k, v in o.items():
        k2 = RE_RUN.sub("-<przebieg>", str(k))
        if k2 != str(k):
            n[k2] += 1
            k2 += f"#{n[k2]}"
        out.append((k2, v))
    return out


def liczby(o, p: str = "") -> dict:
    """Wszystkie liczby wyniku (bez logicznych): ścieżka → wartość."""
    if isinstance(o, (dict, list)):
        return {k2: v2 for k, v in _klucze(o) for k2, v2 in liczby(v, f"{p}.{k}" if p else k).items()}
    return {p: float(o)} if isinstance(o, (int, float)) and not isinstance(o, bool) else {}


def werdykty(o, p: str = "") -> dict:
    """Wszystkie pola o wartości PASS, FAIL albo BLOCKED: ścieżka → werdykt."""
    if isinstance(o, (dict, list)):
        return {k2: v2 for k, v in _klucze(o) for k2, v2 in werdykty(v, f"{p}.{k}" if p else k).items()}
    return {p: o} if isinstance(o, str) and o in WERDYKTY else {}


def roznica(a: float, b: float) -> float:
    """Względna wobec większej wartości; równe (także NaN z NaN i ta sama nieskończoność) = 0; jedna nieskończona = inf."""
    if a == b or (math.isnan(a) and math.isnan(b)):
        return 0.0
    if not (math.isfinite(a) and math.isfinite(b)):
        return math.inf
    return abs(a - b) / max(abs(a), abs(b))


def porownaj_metryki(a: dict, b: dict, bez: list[str], pelne: bool, zapowiedziane: tuple = ()) -> dict:
    """a, b: całe wyniki. pelne: zestaw pól musi być ten sam (S1–S2); inaczej liczone są pola wspólne (S1–odebrany), a liczba pól bez pary
    jest zapisana. bez: pola wyłączone; „x.*” wyłącza wszystko pod x. Werdykty na wspólnych polach muszą być równe, poza dokładnie tymi z listy zapowiedziane."""
    pom = lambda k: k in bez or any(w.endswith(".*") and k.startswith(w[:-1]) for w in bez)
    A, B = ({k: v for k, v in liczby(x).items() if not pom(k)} for x in (a, b))
    WA, WB = werdykty(a), werdykty(b)
    wsp = sorted(set(A) & set(B))
    r = {k: roznica(A[k], B[k]) for k in wsp}
    zle = sorted((k for k in wsp if not r[k] <= REL_LIMIT), key=lambda k: -r[k])
    brak = sorted((set(A) ^ set(B)) | (set(WA) ^ set(WB)))
    inne = sorted(k for k in set(WA) & set(WB) if WA[k] != WB[k])
    ok = bool(wsp) and not zle and inne == sorted(zapowiedziane) and not (pelne and brak)
    return {"status": _st(ok), "n": len(wsp), "max_roznica": max(r.values(), default=0.0), "przekroczone": zle[:5], "n_przekroczonych": len(zle),
            "pola_bez_pary": len(brak), "n_identycznych": sum(v == 0 for v in r.values()), "n_werdyktow": len(set(WA) & set(WB)), "inne_werdykty": inne[:5]}


def ocena_startu(s: dict, lista: dict) -> dict:
    """A1: każdy etap z listy, wszystkie testy passed; niezaliczone dokładnie = oczekiwane odmowy."""
    w = {e["etap"]: e for e in s["etapy"]}
    zle = []
    if set(w) != set(lista):
        zle.append(f"inny zestaw etapów: {sorted(set(w) ^ set(lista))}")
    for e, d in lista.items():
        x = w.get(e)
        if x is None:
            continue
        ocz = sorted(d.get("oczekiwane_odmowy", {}))
        if x["niezaliczone"] != ocz or x["kod"] != (1 if ocz else 0) or x["wynik"].get("failed", 0) != len(ocz) or not x["wynik"].get("passed") \
                or x["wynik"].get("skipped") or x["wynik"].get("error") or x["wynik"].get("errors") \
                or x["wynik"].get("deselected", 0) != len(d.get("pominiete", {})):
            zle.append(f"{e}: kod {x['kod']}, {x['wynik']}, niezaliczone {x['niezaliczone']}, oczekiwane {ocz}")
        if not x["przebieg"]:
            zle.append(f"{e}: brak świeżego przebiegu")
    return {"status": _st(not zle), "niezgodnosci": zle, "etapy": len(w), "testy_passed": sum(x["wynik"].get("passed", 0) for x in w.values()),
            "oczekiwane_odmowy": sum(len(d.get("oczekiwane_odmowy", {})) for d in lista.values())}


def zgodnosc_wejsc(a: dict, b: dict) -> str:
    return "ZGODNE" if a["hash_wejsc"] == b["hash_wejsc"] and a["env"] == b["env"] and a["code_sha256"] == b["code_sha256"] else "NIEPOROWNYWALNE"


def rozlaczne(a: tuple, b: tuple) -> bool:
    """Dwa okna czasu (od, do) bez części wspólnej."""
    return a[0] <= a[1] and b[0] <= b[1] and (a[1] <= b[0] or b[1] <= a[0])


def wersja_biezaca(s: dict, kod: str, testy: dict) -> bool:
    return s["code_sha256"] == kod and s["testy_sha256"] == testy


def proba_k024(starty_: list[dict]) -> dict:
    """T53: próba Katalogu (K02.4) zaliczona w każdym starcie."""
    w = [next((e for e in s["etapy"] if e["etap"] == "k024"), None) for s in starty_]
    return {"status": _st(len(w) == 2 and all(e and e["kod"] == 0 and e["wynik"].get("passed") for e in w)), "wyniki": [e and e["wynik"] for e in w]}


def odmowy_z_kodem(kat: Path, lista: dict) -> list[str]:
    """Oczekiwana odmowa musi mieć w logu swój kod (np. E_ZAMROZENIE), nie dowolny błąd."""
    return [f"{e}: brak {k}" for e, d in lista.items() for k in d.get("oczekiwane_odmowy", {}).values()
            if k not in (kat / f"{e}.txt").read_text(encoding="utf-8", errors="replace")]


def starty(konf: dict, lista: dict, bez: list[str], opcje_odebrane: dict) -> tuple[dict, list]:
    kat = [ROOT / k for k in konf["starty"]]
    S = [_json(k / "start.json") for k in kat]
    A1 = [ocena_startu(s, lista) for s in S]
    odm = [x for k in kat for x in odmowy_z_kodem(k, lista)]
    wej = zgodnosc_wejsc(*S)
    wiersze, a3, a4 = [], {}, {}
    prz = [{e["etap"]: e["przebieg"] for e in s["etapy"]} for s in S]
    for e, d in lista.items():
        if d.get("bez_porownania"):
            continue
        m = [_json(k / p[e] / "results.json") for k, p in zip(kat, prz)]
        a3[e] = porownaj_metryki(m[0], m[1], bez, True)
        if not d.get("porownanie_z_odebranym"):
            a4[e] = porownaj_metryki(m[0], _json(ROOT / opcje_odebrane[e] / "results.json"), bez, False, d.get("inne_werdykty_niz_odebrany", ()))
        wiersze.append([e, prz[0][e], prz[1][e], a3[e]["n"], a3[e]["max_roznica"],
                        *([opcje_odebrane[e], a4[e]["n"], a4[e]["max_roznica"], a4[e]["pola_bez_pary"]] if e in a4 else [""] * 4)])
    osobne = kat[0] != kat[1] and rozlaczne(*((dt.datetime.fromisoformat(s["od"]), dt.datetime.fromisoformat(s["do"])) for s in S))
    kod_ok = all(wersja_biezaca(s, code_hash(), k14_4.sha_testow()) for s in S)
    zb = lambda x: {"status": _st(bool(x) and all(v["status"] == "PASS" for v in x.values())), "etapy": len(x), "n_liczb": sum(v["n"] for v in x.values()),
                    "max_roznica": max((v["max_roznica"] for v in x.values()), default=None), "n_identycznych": sum(v["n_identycznych"] for v in x.values()),
                    "n_werdyktow": sum(v["n_werdyktow"] for v in x.values()), "pola_bez_pary": sum(v["pola_bez_pary"] for v in x.values()),
                    "zle": {k: v for k, v in x.items() if v["status"] != "PASS"}}
    return {"A1": {"status": _st(all(a["status"] == "PASS" for a in A1) and not odm and osobne), "starty": A1, "odmowy_bez_kodu": odm, "osobne_w_czasie": osobne},
            "A2": {"status": _st(wej == "ZGODNE" and kod_ok), "wejscia": wej, "hash_wejsc": [s["hash_wejsc"] for s in S], "kod_biezacy": kod_ok,
                   "zakres": S[0]["hash_wejsc_zakres"]},
            "A3": zb(a3), "A4": zb(a4), "czas_s": [s["czas_s"] for s in S]}, wiersze


# ======================= T19: scena, P1, panel =======================
def kod_filmu() -> str:
    """Skrót plików arcflash poza modułami K17 (jak w tools/film_ponownie.py; film ich nie używa)."""
    h = hashlib.sha256()
    for p in sorted((ROOT / "arcflash").glob("*.py")):
        if not p.name.startswith("k17_"):
            h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def scena(nowa: Path, odebrana: Path, sha=None) -> dict:
    """B: pliki filmu policzonego ponownie (tools/film_ponownie.py); SHA liczone z dysku po obu stronach, zapis w results.json odebranego
    przebiegu zgodny z dyskiem. Stopka plansz zawiera run_id, dlatego ponowny film ma podpis odebranego przebiegu jako parametr."""
    sha = sha or {}
    s = lambda k, f: sha.get((k, f)) or (k14_4._sha(k / f) if (k / f).is_file() else None)
    zap = _json(odebrana / "results.json")
    t = {f: [s(nowa, f), s(odebrana, f)] for f in PLIKI_FILMU}
    rn = _json(nowa / "results.json")
    ok = all(a and a == b == zap["pliki_sha256"].get(f) for f, (a, b) in t.items()) and rn["konfiguracja"]["sha256"] == zap["konfiguracja"]["sha256"] \
        and rn["kod_filmu_sha256"] == kod_filmu() and rn["podpis_run_id"] == odebrana.name and not rn["test"] and rn["status_filmu"] == "PASS" \
        and bool(rn["kontrole_status"]) and set(rn["kontrole_status"].values()) == {"PASS"} and nowa.resolve() != odebrana.resolve()
    return {"status": _st(ok), "przebieg": nowa.name, "odebrany": odebrana.name, "n_plikow": len(t), "n_zgodnych": sum(a is not None and a == b for a, b in t.values()),
            "rozne": [f for f, (a, b) in t.items() if a != b or a is None]}


def para_p1() -> dict:
    """C: SHA plików wspólnych chwil obu biegów P1 odczytane od nowa; metryki z zapisanego porównania i ich limit."""
    n, o = ROOT / P1_NOWY, ROOT / P1_ODEBRANY
    T = _json(n / "results.json")["T19"]
    zle, ile = [], 0
    for c in T["chwile_wspolne"]:
        for q in sorted(p for p in (o / "cfd/P1/case" / c).rglob("*") if p.is_file()):
            r = n / "cfd/P1/case" / c / q.relative_to(o / "cfd/P1/case" / c)
            ile += 1
            if not r.is_file() or k14_4._sha(q) != k14_4._sha(r):
                zle.append(f"{c}/{q.name}")
    e = max(roznica(m["a"], m["b"]) for m in T["metryki"].values())
    return {"status": _st(ile > 0 and not zle and e <= REL_LIMIT and T["status"] == "PASS"), "n_plikow_pol": ile, "niezgodne": zle[:10],
            "n_metryk": len(T["metryki"]), "max_roznica": e, "chwile": len(T["chwile_wspolne"]), "zapis_K14_3a": [T["n_zgodnych_sha"], T["n_plikow_sha"]]}


def u_punktu(dat: Path) -> dict:
    """Przemieszczenie u_y zbioru PUNKT z pliku .dat CalculiX: czas → u [m]."""
    out, t = {}, None
    for ln in dat.read_text(encoding="utf-8").splitlines():
        m = re.search(r"for set (\S+) and time\s+(\S+)", ln)
        if m:
            t = float(m.group(2)) if m.group(1) == "PUNKT" else None
        elif t is not None and ln.strip():
            out[t] = float(ln.split()[2])
            t = None
    return out


def deck_bez_zapisu(p: Path) -> list[str]:
    """Linie decku bez kart wydruku (*NODE PRINT/FILE, *EL PRINT/FILE) i ich wierszy danych."""
    out, zapis = [], False
    for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.startswith("*") and not ln.startswith("**"):
            zapis = bool(re.match(r"\*(NODE|EL) (PRINT|FILE)", ln, re.I))
        if not zapis:
            out.append(ln)
    return out


def para_fea(a=None, b=None) -> dict:
    a, b = a or (ROOT / FEA_A[0], FEA_A[1]), b or (ROOT / FEA_B[0], FEA_B[1])
    wej = {f: k14_4._sha(a[0] / f) == k14_4._sha(b[0] / f) for f in FEA_WEJ}
    deck = deck_bez_zapisu(a[0] / f"{a[1]}.inp") == deck_bez_zapisu(b[0] / f"{b[1]}.inp")
    ua, ub = u_punktu(a[0] / f"{a[1]}.dat"), u_punktu(b[0] / f"{b[1]}.dat")
    wsp = sorted(set(ua) & set(ub))
    szczyt = max((abs(v) for v in ub.values()), default=math.nan)
    e = max((abs(ua[t] - ub[t]) for t in wsp), default=math.inf) / szczyt
    skoncz = all(math.isfinite(v) for v in (*ua.values(), *ub.values()))
    ok = skoncz and all(wej.values()) and deck and len(wsp) == len(ua) and len(wsp) > 1 and e <= REL_LIMIT
    return {"status": _st(ok), "wejscia_rowne": sum(wej.values()), "n_wejsc": len(wej), "deck_rozni_sie_tylko_zapisem": deck, "chwile_wspolne": len(wsp),
            "max_roznica_wobec_szczytu": e, "u_max_mm": [max(map(abs, ua.values())) * 1e3, szczyt * 1e3]}


# ======================= T28 =======================
def okno_regresji(kat: Path) -> tuple:
    """Początek i koniec regresji ze znaczników JUnit XML wszystkich części."""
    w = [(dt.datetime.fromisoformat(t.get("timestamp")), float(t.get("time"))) for p in sorted(kat.glob("czesc_*.xml")) for t in ET.parse(p).getroot().iter("testsuite")]
    return min(a for a, _ in w), max(a + dt.timedelta(seconds=s) for a, s in w)


def regresje(konf: dict, aktywne: dict, kat_X: Path) -> dict:
    kod, testy = code_hash(), k14_4.sha_testow()
    kat = [ROOT / k for k in konf["regresje"]]
    r = [k14_4.ocena_regresji(k, konf["regresja"], kod, testy) for k in kat]
    pliki = {p for k in kat for g in _json(k / "kod.json")["grupy"] for p in g}
    bez = {e: a["test"] for e, a in aktywne.items() if f"tests/{a['test']}" not in pliki and a["test"] not in konf["regresja"]["wylaczone"]}
    probki = k14_4.probki_t28(kat_X / "t28")
    fal = [p["probka"] for p in probki if p["status"] == "PASS" and p["oczekiwany"] != "PASS"]
    X = k14_4.przypadki_regresji(kat_X, kat[0], {"regresja": konf["regresja"]}, kod, testy)
    okna = [okno_regresji(k) for k in kat]
    osobne = kat[0] != kat[1] and rozlaczne(*okna)
    ok = all(x["status"] == "PASS" for x in r) and osobne and not bez and all(p["zgodna"] for p in probki) and not fal and all(x["status"] == "PASS" for x in X.values())
    return {"status": _st(ok), "regresje": [{"katalog": k, "status": x["status"], "passed": x.get("passed"), "testy": x.get("testy"), "kod": x["kod"], "powod": x["powod"],
                                             "czas_s": _json(ROOT / k / "kod.json")["czas_s"]} for k, x in zip(konf["regresje"], r)],
            "osobne": osobne, "okna": [[t.isoformat() for t in o] for o in okna], "aktywne_etapy": len(aktywne), "etapy_bez_testu": bez, "probki_zgodne": sum(p["zgodna"] for p in probki), "n_probek": len(probki),
            "falszywe_PASS": fal, "X": {k: v["status"] for k, v in X.items()}}


def aktywne_etapy() -> dict:
    """Odebrane etapy z INDEX (ostatni przebieg, bez zastąpionych), z opcją i plikiem testów."""
    sys.path.insert(0, str(ROOT / "tools"))
    from regresja import opcje
    out = {}
    for o in opcje():
        n, run = o.split("=")
        e = "k00" if n == "--run-dir" else n[2:].removesuffix("-run-dir")
        if e in ("k171", "k172"):                    # oceniający krok nie ocenia sam siebie
            continue
        if e in ("k153cs", "k084p", "k152a", "k152b"):
            t = {"k153cs": "test_k15_3c.py", "k084p": "test_k08_4p.py", "k152a": "test_k15_2a.py", "k152b": "test_k15_2b.py"}[e]
        elif e.startswith("wiz"):
            t = f"test_wiz{e[3:5]}_{e[5:]}.py"
        else:
            t = "test_k00.py" if e == "k00" else f"test_k{e[1:3]}{'_' + e[3:] if e[3:] else ''}.py"
        if not (ROOT / "tests" / t).is_file():
            raise K171Error("E_WEJSCIE", f"{o}: brak pliku testów {t}")
        out[e] = {"run": run, "test": t}
    return out


# ======================= T53: koszt i praca AI =======================
def koszt_grup(sesje: dict, taryfy: list[dict]) -> dict:
    """Tokeny × taryfa modelu. Bez taryfy albo poza jej warunkami: koszt „nieustalony” z przyczyną, zużycie zostaje."""
    T = {t["model"]: t for t in taryfy}
    modele: dict = {}
    braki = []
    na_sesje = {}
    for s in sesje["sesje"]:
        k_s, nie = 0.0, 0
        for g in s["grupy"]:
            if g["model"] == "<synthetic>":
                if any(g["tokeny"].values()):
                    raise K171Error("E_TOKENY", f"{s['sesja']}: komunikat programu z tokenami")
                continue
            t = T.get(g["model"])
            m = modele.setdefault(g["model"], {"wywolania": 0, "tokeny": dict.fromkeys(KAT, 0), "koszt_znany": 0.0, "nieustalone": 0,
                                               "taryfa": f"{t['taryfa_id']}-{t['wersja']}" if t else None})
            m["wywolania"] += g["wywolania"]
            for k in KAT:
                m["tokeny"][k] += g["tokeny"][k]
            if t is None or g["uwagi"]:
                m["nieustalone"] += g["wywolania"]
                nie += g["wywolania"]
                continue
            k = sum(g["tokeny"][x] * t["stawki"][x] / 1e6 for x in KAT)
            m["koszt_znany"] += k
            k_s += k
        na_sesje[s["sesja"]] = {"koszt_znany": k_s, "nieustalone": nie}
    for n, m in modele.items():
        if m["nieustalone"]:
            m["koszt"] = NIEUSTALONY
            braki.append({"pole": f"modele.{n}.koszt", "przyczyna": f"{m['nieustalone']} wywołań bez taryfy tego modelu albo poza jej warunkami"})
            if m["taryfa"] is None:
                braki.append({"pole": f"modele.{n}.taryfa", "przyczyna": "cena zależy od długości zapytania; bez osobnej taryfy"})
        else:
            m["koszt"] = m["koszt_znany"]
    braki += [{"pole": "cpu", "przyczyna": "brak stawki za czas procesora; zużycie podane w godzinach"},
              {"pole": "czas_czlowieka_h", "przyczyna": "właściciel nie mierzył swojego czasu"},
              {"pole": "rozliczenie_dostawcy", "przyczyna": "dostawca nie przekazał rozliczenia"}]
    n_nie = sum(m["nieustalone"] for m in modele.values())
    if n_nie:
        braki.append({"pole": "razem", "przyczyna": f"{n_nie} wywołań bez ustalonej ceny; część znana podana osobno"})
    zn = sum(m["koszt_znany"] for m in modele.values())
    return {"modele": modele, "sesje": na_sesje, "razem": NIEUSTALONY if n_nie else zn, "razem_czesc_znana": zn, "wywolania": sum(m["wywolania"] for m in modele.values()),
            "wywolania_nieustalone": n_nie, "waluta": "USD", "cpu": NIEUSTALONY, "czas_czlowieka_h": None, "rozliczenie_dostawcy": None, "braki": braki}


def nieoznaczone(K: dict) -> list[str]:
    """Pola kosztu bez wartości i bez przyczyny (reguła monitora K02.4)."""
    return unmarked_gaps({"liczniki": {}, "koszt": K, "braki": [{"pole": f"koszt.{b['pole']}"} for b in K["braki"] if b["przyczyna"]]})


RE_BLAD_AI = re.compile(r"(?i)b[łl][ęąea]d\w*[^.;]{0,60}?\b(?:AI|agenta?)\b")


def bledy_ai(rejestr: list[dict], kl: dict) -> dict:
    """Jeden wpis = jeden błąd; klasa i dosłowny cytat z wpisu; wpis bez klasy, klasa bez wpisu albo zły cytat → odmowa."""
    n = kl["rejestr_do_wpisu"]
    ocz = {i for i, r in enumerate(rejestr[:n], 1) if r["rodzaj"] in kl["rodzaje_bledow"]}
    if ocz != {int(i) for i in kl["bledy"]}:
        raise K171Error("E_KLASA", f"wpisy bez klasy albo klasy bez wpisu: {sorted(ocz ^ {int(i) for i in kl['bledy']})}")
    lista = []
    for i, d in sorted([*kl["bledy"].items(), *kl["bledy_dodatkowe"].items()], key=lambda x: int(x[0])):
        r = rejestr[int(i) - 1]
        if d[0] not in kl["wykrywajacy"] or d[1] not in kl["rodzaj_bledu"] or len(d[2]) < 8 or d[2] not in r["opis"]:
            raise K171Error("E_CYTAT", f"wpis {i}: klasa {d[:2]} albo cytat spoza wpisu")
        lista.append({"wpis": int(i), "czas": r["czas"], "zadanie": r["zadanie"], "wykryl": d[0], "rodzaj": d[1], "cytat": d[2], "uwaga": d[3] if len(d) > 3 else None})
    if len({x["wpis"] for x in lista}) != len(lista):
        raise K171Error("E_KLASA", "wpis policzony dwa razy")
    # inne wpisy, które same mówią o błędzie AI (awarie, poprawki, recenzje): policzone, bez podziału na wykrywających
    inne, rec = kl["inne_wpisy_o_bledach"], kl["inne_wskazane_przez_recenzenta"]
    zle = [i for i in inne if i > n or not (RE_BLAD_AI.search(rejestr[i - 1]["opis"]) or rejestr[i - 1]["wykonawca"].startswith("agent_blad"))]
    if zle or len(set(inne)) != len(inne) or set(inne) & {x["wpis"] for x in lista} or not set(rec) <= set(inne):
        raise K171Error("E_KLASA", f"inne wpisy o błędach: powtórzone, już policzone albo bez słów o błędzie AI: {zle}")
    return {"razem": len(lista), "inne_wpisy": len(inne), "inne_recenzent": len(rec), "wykryl": {k: sum(x["wykryl"] == k for x in lista) for k in kl["wykrywajacy"]},
            "techniczne": {k: sum(x["wykryl"] == k and x["rodzaj"] == "techniczny" for x in lista) for k in kl["wykrywajacy"]},
            "procesowe": sum(x["rodzaj"] == "proces" for x in lista), "do_wpisu": n, "lista": lista}


def interwencje(rejestr: list[dict], kl: dict) -> dict:
    ocz = {i for i, r in enumerate(rejestr[:kl["rejestr_do_wpisu"]], 1) if r["wykonawca"].startswith(("wlasciciel", "czlowiek"))}
    m = [i for v in kl["interwencje"].values() for i in v]
    if set(m) != ocz or len(m) != len(ocz) or set(kl["interwencje"]) != set(kl["kategorie_interwencji"]):
        raise K171Error("E_KLASA", f"interwencje bez kategorii albo podwójne: {sorted(set(m) ^ ocz)}")
    return {"razem": len(ocz), "polecenia_we_wpisach_AI": len(kl["polecenia_we_wpisach_AI"]), "kategorie": {k: len(v) for k, v in kl["interwencje"].items()}}


def wskazniki(tekst: str) -> dict:
    """Wskaźniki narastające z raportu ostatniego odebranego przyrostu; każdy wzorzec dokładnie raz."""
    wz = {"pierwszy_raz": r"za pierwszym razem (\d+)/(\d+) \(surowo (\d+)/\d+\)", "ostrzej": r"w wariancie ostrzejszym (\d+)/(\d+) \((\d+)/\d+\)",
          "bez_interwencji": r"bez interwencji implementacyjnej (\d+)/(\d+)"}
    out = {}
    for k, w in wz.items():
        m = re.findall(w, tekst)
        if len(m) != 1:
            raise K171Error("E_WSKAZNIK", f"{k}: {len(m)} trafień")
        out[k] = {"licznik": int(m[0][0]), "mianownik": int(m[0][1]), **({"surowo": int(m[0][2])} if len(m[0]) > 2 else {})}
    return out


def czas_solverow(lista: list[str], aktywne: dict) -> dict:
    """Czas zegarowy odebranych przebiegów z solverem (z przygotowaniem i oceną, więc górna granica czasu solvera)."""
    out = {}
    for e in lista:
        r = _json(ROOT / aktywne[e]["run"] / "results.json")
        out[e] = (dt.datetime.fromisoformat(r["finished"]) - dt.datetime.fromisoformat(r["started"])).total_seconds() / 3600 if "finished" in r else None
    return {"h": sum(v for v in out.values() if v is not None), "etapy": len(out), "bez_czasu": [k for k, v in out.items() if v is None]}


def przyklad_e3() -> dict:
    """Błąd schematu obliczeń: gaz chłodniejszy niż dopuszcza rozprężanie bez strat (ΔT_viol < −1 K) na zapisanych biegach E3."""
    a, b = (k08_4a.wskaznik_izentropowy(ROOT / p) for p in (E3_STARA, E3_NOWA))
    return {"stara_K": a["dT_viol_min_K"], "stara_t_s": a["t_s"], "stara_koniec_s": a["t_koniec_s"], "nowa_K": b["dT_viol_min_K"], "nowa_koniec_s": b["t_koniec_s"],
            "prog_K": -k08_4a.DELTA_K, "wykryty": a["dT_viol_min_K"] < -k08_4a.DELTA_K <= b["dT_viol_min_K"],
            "polecenie": "python -X utf8 -m arcflash.k17_1 --przyklad"}


# ======================= przypadki błędne =======================
def przypadki_x(konf: dict, lista: dict, kl: dict, rejestr: list[dict], sesje: dict, taryfy: list[dict]) -> dict:
    s1, s2 = (_json(ROOT / k / "start.json") for k in konf["starty"])
    m = {"a.pik": 200.0, "a.impuls": 10.0}
    X = {}

    def x(n, ocz, wyn):
        X[n] = {"oczekiwany": ocz, "wynik": wyn, "status": _st(ocz == wyn)}

    def kod(f):
        try:
            f()
        except K171Error as e:
            return e.kod
        return "BRAK_ODMOWY"
    x("X1 inny hash wejść", "NIEPOROWNYWALNE", zgodnosc_wejsc(s1, {**s2, "hash_wejsc": "0" * 64}))
    x("X2 metryka +2%", "FAIL", porownaj_metryki(m, {**m, "a.pik": 204.0}, [], True)["status"])
    x("X3 metryka +0,5%", "PASS", porownaj_metryki(m, {**m, "a.pik": 201.0}, [], True)["status"])
    x("X4 brak pola", "FAIL", porownaj_metryki(m, {"a.pik": 200.0}, [], True)["status"])
    x("X5 wartość nieskończona", "FAIL", porownaj_metryki(m, {**m, "a.pik": math.inf}, [], True)["status"])
    z = copy.deepcopy(s1)
    e = next(w for w in z["etapy"] if not lista[w["etap"]].get("oczekiwane_odmowy"))
    e.update(kod=1, niezaliczone=["test_x"], wynik={**e["wynik"], "failed": 1})
    x("X6 niezaliczony test", "FAIL", ocena_startu(z, lista)["status"])
    z = copy.deepcopy(s1)
    e = next(w for w in z["etapy"] if lista[w["etap"]].get("oczekiwane_odmowy"))
    e.update(kod=0, niezaliczone=[], wynik={"passed": 16})
    x("X7 brak oczekiwanej odmowy", "FAIL", ocena_startu(z, lista)["status"])
    n, o = ROOT / konf["scena_ponowna"], ROOT / konf["scena"]
    x("X8 zmieniony film", "FAIL", scena(n, o, {(n, PLIKI_FILMU[0]): "0" * 64})["status"])
    i = next(iter(kl["bledy"]))
    x("X9 cytat spoza wpisu", "E_CYTAT", kod(lambda: bledy_ai(rejestr, {**kl, "bledy": {**kl["bledy"], i: ["test", "techniczny", "zdanie spoza wpisu"]}})))
    x("X10 błąd bez klasy", "E_KLASA", kod(lambda: bledy_ai(rejestr, {**kl, "bledy": {k: v for k, v in kl["bledy"].items() if k != i}})))
    x("X11 interwencja bez kategorii", "E_KLASA", kod(lambda: interwencje(rejestr, {**kl, "interwencje": {**kl["interwencje"], "dane": []}})))
    k = koszt_grup(sesje, [t for t in taryfy if t["model"] != "claude-opus-5-6"])
    x("X12 brak taryfy modelu", [NIEUSTALONY, True], [k["modele"]["claude-opus-5-6"]["koszt"], sum(k["modele"]["claude-opus-5-6"]["tokeny"].values()) > 0])
    zero = [{**t, "stawki": dict.fromkeys(KAT, 0)} for t in taryfy]
    x("X13 stawka zero", 0.0, koszt_grup(sesje, zero)["modele"]["claude-opus-5-6"]["koszt"])
    a, b = ({"bramka": {f"REF-BOX-20261222T0420{i}-eb4fac35.E_J": 100.0}, "status": "PASS"} for i in (10, 59))
    x("X14 inny run_id w nazwie pola", "PASS", porownaj_metryki(a, b, [], True)["status"])
    x("X15 inny werdykt, te same liczby", "FAIL", porownaj_metryki(a, {**a, "status": "FAIL"}, [], True)["status"])
    o1 = okno_regresji(ROOT / konf["regresje"][0])
    x("X16 kopia regresji jako druga", False, rozlaczne(o1, o1))
    z = copy.deepcopy(s2)
    next(w for w in z["etapy"] if w["etap"] == "k024").update(kod=1)
    x("X17 K02.4 niezaliczone w drugim starcie", "FAIL", proba_k024([s1, z])["status"])
    return X


# ======================= raport pracy AI =======================
def pl(x: float, n: int = 2) -> str:
    return f"{x:,.{n}f}".replace(",", " ").replace(".", ",").replace("-", "−")


def proc(x: float) -> str:
    """Różnica w procentach; niezerowa, ale mała, nie jest zapisywana jako zero."""
    return "0%" if x == 0 else "mniej niż 0,0001%" if x < 1e-6 else f"{pl(100 * x, 4)}%"


KONTROLE_T19 = {"A1": "świeże testy w dwóch startach", "A2": "wejścia i środowisko", "A3": "liczby z dwóch startów", "A4": "liczby wobec odebranych przebiegów",
                "B": "film końcowy", "C": "symulacja przepływu", "D": "ugięcie panelu"}


def zdanie_odtworzenia(t19: dict) -> str:
    """Ocena słowna wynika z werdyktu T19; bez PASS zdanie wymienia niezaliczone kontrole."""
    if t19["status"] != "PASS":
        return "Nie potwierdzono. Niezaliczone kontrole: " + (", ".join(KONTROLE_T19[k] for k, v in t19.items() if isinstance(v, dict) and v["status"] != "PASS")
                                                             or "przypadki błędne") + "."
    return (f"Tak, w opisanym zakresie. Etapy bez solverów policzone od nowa dwa razy: {t19['A3']['etapy']}. Porównano {pl(t19['A3']['n_liczb'], 0)} liczb; "
            f"największa różnica to {proc(t19['A3']['max_roznica'])} przy progu 1%. Film końcowy policzono ponownie w całości i pliki są identyczne co do bajtu. "
            f"Główny bieg przepływu V3 i bieg ugięcia panelu mają po dwa zgodne wykonania. Zastrzeżenie: {ETYKIETA}.")


def dokument(P: dict, R: dict, kl: dict) -> list[tuple]:
    k, b, i, w, c, e = P["koszt"], P["bledy"], P["interwencje"], P["wskazniki"], P["czas"], P["przyklad"]
    t19 = R["T19"]
    wyk, n = b["wykryl"], b["razem"]
    pr = lambda a, m: f"{a}/{m} ({pl(100 * a / m, 0)}%)"
    D: list[tuple] = [
        ("h2", "Najważniejsze"),
        ("p", f"Liczba sesji pracy AI: {c['sesje']}. AI pracowała {pl(c['agent_h'], 1)} h. Odjęto przerwy dłuższe niż 10 minut; krótsze czekanie jest w tej liczbie, "
              f"a czasu równoległych agentów pomocniczych w niej nie ma. Szacunkowy koszt według publicznego cennika to {pl(k['razem_czesc_znana'])} USD "
              f"(bez {pl(k['wywolania_nieustalone'], 0)} z {pl(k['wywolania'], 0)} wywołań, których ceny nie ustalono). To nie jest rachunek dostawcy."),
        ("p", f"Za pierwszym razem odebrano {pr(w['pierwszy_raz']['licznik'], w['pierwszy_raz']['mianownik'])} przyrostów. Bez poprawek człowieka w kodzie i danych "
              f"powstało {pr(w['bez_interwencji']['licznik'], w['bez_interwencji']['mianownik'])}. Człowiek zatrzymał jednak zalecenie AI, które zostawiłoby w projekcie "
              f"ukryty błąd schematu obliczeń (opis niżej)."),
        ("p", f"Jako błędy AI oznaczono w rejestrze {n} wpisów. To nie są wszystkie błędy: co najmniej {b['inne_wpisy']} innych wpisów, zapisanych jako awaria, "
              f"poprawka, próba albo recenzja, też mówi wprost o błędzie AI, a jeden wpis może opisywać kilka błędów."),
        ("h2", "Czy wynik da się odtworzyć"),
        ("p", zdanie_odtworzenia(t19)),
        ("tab", ["Co powtórzono", "Wynik", "Status"], [
            ["Świeże testy w dwóch osobnych startach", f"{t19['A1']['starty'][0]['testy_passed']} i {t19['A1']['starty'][1]['testy_passed']} testów zaliczonych; "
             f"w każdym {t19['A1']['starty'][0]['oczekiwane_odmowy']} testy celowo odmówiły, bo plik zmienił się po zamrożeniu (tak miało być)", t19["A1"]["status"]],
            ["Wejścia i środowisko", "ten sam skrót w obu startach" if t19["A2"]["status"] == "PASS" else "różne", t19["A2"]["status"]],
            ["Liczby: start 1 i start 2", f"{pl(t19['A3']['n_liczb'], 0)} liczb, największa różnica {proc(t19['A3']['max_roznica'])}", t19["A3"]["status"]],
            ["Liczby: start 1 i odebrane przebiegi", f"etapy: {t19['A4']['etapy']}; {pl(t19['A4']['n_liczb'], 0)} liczb, największa różnica "
             f"{proc(t19['A4']['max_roznica'])}", t19["A4"]["status"]],
            ["Film końcowy", f"{t19['B']['n_zgodnych']}/{t19['B']['n_plikow']} plików identycznych", t19["B"]["status"]],
            ["Główna symulacja przepływu w rozdzielnicy (bieg P1)", f"{t19['C']['n_plikow_pol']} plików pól identycznych, {t19['C']['n_metryk']} wielkości", t19["C"]["status"]],
            ["Ugięcie panelu", f"{t19['D']['chwile_wspolne']} wspólnych chwil, różnica wobec szczytu {proc(t19['D']['max_roznica_wobec_szczytu'])}", t19["D"]["status"]],
            ["Testy projektu (regresja), uruchomione dwa razy"," i ".join(f"{x['passed']}/{x['testy']}" for x in R["T28"]["regresje"]) + " testów", R["T28"]["status"]]]),
        ("h2", "Czas"),
        ("tab", ["Czyj czas", "Wartość", "Jak liczony"], [
            ["AI, praca", f"{pl(c['agent_h'], 1)} h", "czas sesji bez przerw dłuższych niż 10 min; bez osobnego czasu agentów pomocniczych"],
            ["AI, zegar sesji", f"{pl(c['zegar_h'], 1)} h", "od pierwszego do ostatniego zdarzenia, z czekaniem"],
            ["Solvery, przypadek V3", f"{pl(c['solver_V3_h'], 3)} h", "wszystkie biegi V3, także próby; limit 24 h ustalony przez właściciela"],
            ["Solvery, przypadek V3, górne oszacowanie", f"{pl(c['solver_V3_gorne_h'], 3)} h", "przekroczenie dopuściła decyzja D04 v3"],
            ["Solvery, tylko przebiegi odebrane, wszystkie etapy", f"{pl(c['solver_odebrane']['h'], 1)} h",
             f"liczba etapów: {c['solver_odebrane']['etapy']}, z przygotowaniem i oceną; mniej niż V3, bo tu nie ma prób; "
             f"brak czasu dla: {', '.join(c['solver_odebrane']['bez_czasu']) or '—'}"],
            ["Człowiek", "brak danych", "właściciel nie mierzył swojego czasu; pojedyncze sesje mają tylko szacunki"]]),
        ("h2", "Koszt"),
        ("p", "Koszt to liczba tokenów razy cena z publicznego cennika (decyzja D-KOSZT v1). Każde wywołanie liczone jest raz, także gdy zapis powtarza się w kilku plikach. "
              "Token to kawałek tekstu, zwykle krótszy niż słowo."),
        ("tab", ["Model", "Wywołania", "Tokeny wyjścia", "Tokeny z pamięci podręcznej", "Koszt [USD]", "Taryfa"],
         [[m, pl(v["wywolania"], 0), pl(v["tokeny"]["output"], 0), pl(v["tokeny"]["cache_read"], 0),
           v["koszt"] if v["koszt"] == NIEUSTALONY else pl(v["koszt"]), v["taryfa"] or "brak"] for m, v in sorted(k["modele"].items(), key=lambda x: -x[1]["koszt_znany"])]),
        ("p", "Czego nie wiadomo: " + "; ".join(x["przyczyna"] for x in k["braki"] if x["pole"] in ("cpu", "czas_czlowieka_h", "rozliczenie_dostawcy", "razem")) + "."),
        ("h2", "Udział człowieka"),
        ("p", f"Wpisy rejestru, w których wykonawcą jest właściciel: {i['razem']}. Co najmniej {i['polecenia_we_wpisach_AI']} dalszych poleceń zapisano we wpisach AI, a poleceń "
              "otwierających sesje na ogół nie zapisywano osobno. Decyzje strategiczne liczone są osobno od poprawek w kodzie i danych."),
        ("tab", ["Rodzaj", "Liczba", "Znaczenie"], [[a, str(v), kl["kategorie_interwencji"][a]] for a, v in i["kategorie"].items()]),
        ("h2", "Odbiór przyrostów"),
        ("tab", ["Wskaźnik", "Wartość", "Znaczenie"], [
            ["Za pierwszym razem", pr(w["pierwszy_raz"]["licznik"], w["pierwszy_raz"]["mianownik"]), "odebrane bez powtarzania przebiegu odbiorowego i bez uzupełniania testu po nim; "
             "przyrosty z wynikiem FAIL nie są tu zaliczone"],
            ["Surowo", pr(w["pierwszy_raz"]["surowo"], w["pierwszy_raz"]["mianownik"]), "bez trzech przyrostów, w których wcześniej powtarzano przebieg albo poprawiano kryterium "
             "lub testy (K03.3, K13.2, K08.3d)"],
            ["Ostrzej", pr(w["ostrzej"]["licznik"], w["ostrzej"]["mianownik"]), "bez K15.5, którego opis uzupełniono po odbiorze"],
            ["Najostrzej, obie korekty razem", pr(w["ostrzej"]["surowo"], w["ostrzej"]["mianownik"]), "bez wszystkich czterech"],
            ["Bez poprawek człowieka w kodzie i danych", pr(w["bez_interwencji"]["licznik"], w["bez_interwencji"]["mianownik"]),
             "człowiek dostarczał pliki, decyzje i pytania (tabela wyżej); według rejestru prowadzonego przez AI"]]),
        ("p", f"Stan po przyroście {P['wskazniki_zrodlo']}, bez tego kroku. Odebranie przyrostu nie oznacza, że wynik był pozytywny: część odebrano z wynikiem negatywnym (FAIL) "
              "albo nierozstrzygniętym z braku danych lub dowodu (BLOCKED)."),
        ("h2", "Błędy AI: kto je wykrył"),
        ("tab", ["Wykrywający", "Wszystkie", "W tym techniczne"],
         [[opis, f"{wyk[a]}/{n}", str(b["techniczne"][a])] for a, opis in kl["wykrywajacy"].items()]),
        ("p", f"Tabela obejmuje tylko {n} wpisów oznaczonych jako błąd (stan do wpisu {b['do_wpisu']}). Zaniża udział recenzenta AI, bo jego ustalenia zapisywano zwykle jako "
              f"recenzje: spośród {b['inne_wpisy']} innych wpisów o błędach AI co najmniej {b['inne_recenzent']} mówi o błędach wskazanych w recenzji."),
        ("p", f"Złamane reguły pracy: {b['procesowe']} z {n}, głównie edycja plików niedozwolonym sposobem. Rejestr prowadził sam agent, więc nie musi być pełny. "
              "Gdy wpis nie podaje wprost, kto wykrył błąd, wykrywający jest wywnioskowany z treści."),
        ("h2", "Przykład błędu, który można odtworzyć"),
        ("p", f"Symulacja próby Tanaki przerwała się w połowie. AI uznała, że winny jest model źródła energii, i zaleciła zamknąć próbę. Właściciel nie zgodził się i kazał znaleźć "
              f"przyczynę. AI znalazła ją w następnej sesji: dwie wady schematu obliczeń, które sztucznie wychładzały gaz. Polecenie `{e['polecenie']}` liczy na zapisanych biegach, "
              f"o ile gaz jest chłodniejszy, niż dopuszcza fizyka: stara wersja {pl(e['stara_K'], 1)} K (bieg do {pl(1e3 * e['stara_koniec_s'], 0)} ms), poprawiona "
              f"{pl(e['nowa_K'], 2)} K (bieg do {pl(1e3 * e['nowa_koniec_s'], 0)} ms), próg {pl(e['prog_K'], 0)} K. Opis epizodu: `raporty/K08_4a_moment_krytyczny.md`."),
        ("h2", "Znane słabości, których nie naprawiano"),
        ("tab", ["Miejsce", "Opis"], P["dlugi"]),
        ("h2", "Załącznik: lista błędów"),
        ("tab", ["Wpis rejestru", "Data", "Zadanie", "Wykrył", "Rodzaj", "Cytat z wpisu"],
         [[str(x["wpis"]), x["czas"][:10], x["zadanie"], kl["wykrywajacy"][x["wykryl"]], x["rodzaj"], x["cytat"] + (f" — {x['uwaga']}" if x["uwaga"] else "")] for x in b["lista"]]),
        ("h2", "Załącznik: sesje"),
        ("p", f"Migawka z {P['sesje_utworzono']}. SHA-256 obejmuje transkrypt do ostatniej pełnej linii; ostatnia sesja jeszcze trwała."),
        ("tab", ["Sesja", "SHA-256 transkryptu", "Początek (UTC)", "Praca AI [h]", "Koszt [USD]", "Bez ceny"],
         [[s["sesja"][:8], s["sha256"][:16], (s["od"] or "—")[:16], pl(s["praca_agenta_h"]), pl(k["sesje"][s["sesja"]]["koszt_znany"]),
           str(k["sesje"][s["sesja"]]["nieustalone"])] for s in P["_sesje"]])]
    return D


def zapisz_raport(D: list[tuple], out: Path) -> None:
    tyt, pod = "Arc Flash: raport pracy AI", "Ile pracy wykonała AI, ile to kosztowało, co poprawiał człowiek i kto wykrył błędy. Liczby pochodzą z rejestru i zapisów sesji."
    for n, t in (("md", k14_4.do_md(D, "")), ("html", k14_4.do_html(D, out))):
        for a, b in ((k14_4.TYTUL, tyt), (k14_4.PODTYTUL, pod)):
            assert a in t
            t = t.replace(a, b)
        (out / f"praca_ai.{n}").write_text(t, encoding="utf-8", newline="\n")


# ======================= przebieg =======================
def run(runs: Path = ROOT / "runs", konf_rel: str = KONF_REL, dev: bool = False) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = f"K17.1-{'DEV-' if dev else ''}{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True)
    konf = _json(ROOT / konf_rel)
    ls, kl, ses = (_json(ROOT / konf[n]) for n in ("lista_startow", "klasyfikacja", "tabela_sesji"))
    taryfy = [_json(ROOT / t) for t in konf["taryfy"]]
    rejestr = [json.loads(x) for x in (ROOT / konf["rejestr"]).read_text(encoding="utf-8").splitlines() if x.strip()]
    akt = aktywne_etapy()
    pokryte = {*ls["swieze"], *ls["tylko_zapisane"], *ls["solver"]}
    if pokryte != set(akt) or len(pokryte) != sum(len(ls[x]) for x in ("swieze", "tylko_zapisane", "solver")):
        raise K171Error("E_ZAKRES", f"etapy bez przydziału albo podwójne: {sorted(pokryte ^ set(akt))}")

    T19, wiersze = starty(konf, ls["swieze"], ls["pola_bez_porownania"], {e: a["run"] for e, a in akt.items()})
    T19.update(B=scena(ROOT / konf["scena_ponowna"], ROOT / konf["scena"]), C=para_p1(), D=para_fea())
    X = przypadki_x(konf, ls["swieze"], kl, rejestr, ses, taryfy)
    T19["status"] = _st(all(T19[x]["status"] == "PASS" for x in ("A1", "A2", "A3", "A4", "B", "C", "D")) and all(v["status"] == "PASS" for v in X.values()))
    T28 = regresje(konf, akt, out / "X")

    K = koszt_grup(ses, taryfy)
    znane = {s["sesja"] for s in ses["sesje"]}
    bez_tr = sorted({r["sesja"] for r in rejestr} - znane)
    dd = ses["deduplikacja"]
    luki = nieoznaczone(K)
    k024 = proba_k024([_json(ROOT / k / "start.json") for k in konf["starty"]])
    n_wyw = sum(g["wywolania"] for s in ses["sesje"] for g in s["grupy"])
    T53 = {"proba_katalogu": k024, "deduplikacja": dd, "wywolania_w_tabeli": n_wyw, "nieoznaczone_braki": luki, "koszt_znany_USD": K["razem_czesc_znana"],
           "sesje": len(znane), "sesje_rejestru_bez_transkryptu": bez_tr, "wpisy_bez_transkryptu": sum(r["sesja"] in bez_tr for r in rejestr)}
    T53["status"] = _st(k024["status"] == "PASS" and not luki and n_wyw == dd["unikalne_wywolania"] and dd["konflikty_usage"] == 0
                        and bez_tr == sorted(konf["sesje_bez_transkryptu"]) and K["razem_czesc_znana"] > 0)

    d04 = _json(ROOT / P1_NOWY / "results.json")["d04"]
    P = {"koszt": K, "bledy": bledy_ai(rejestr, kl), "interwencje": interwencje(rejestr, kl), "wskazniki": wskazniki((ROOT / konf["wskazniki"]).read_text(encoding="utf-8")),
         "wskazniki_zrodlo": konf["wskazniki_przyrost"], "przyklad": przyklad_e3(), "dlugi": konf["dlugi"], "sesje_utworzono": ses["utworzono"],
         "czas": {"sesje": len(znane), "zegar_h": sum(s["zegar_h"] for s in ses["sesje"]), "agent_h": sum(s["praca_agenta_h"] for s in ses["sesje"]),
                  "solver_V3_h": d04["po_h"], "solver_V3_gorne_h": d04["po_gorne_h"], "solver_odebrane": czas_solverow(ls["solver"], akt)}}
    R = {"T19": T19, "T28": T28, "T53": T53, "T27": {"status": "BLOCKED", "klasa": "brak_danych", "przyczyna": "brak rozliczenia dostawcy modelu AI i dziennika operatora",
                                                     "odblokowanie": "rozliczenie dostawcy i kontrolowana sesja z dziennikiem operatora"}}
    k14_4._wjson(out / "praca_ai.json", P)
    zapisz_raport(dokument({**P, "_sesje": ses["sesje"]}, R, kl), out)
    with open(out / "metryki_startow.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["etap", "start_1", "start_2", "n_liczb", "max_roznica_wzgl", "odebrany", "n_wspolnych", "max_roznica_wobec_odebranego", "pola_bez_pary_z_odebranym"])
        w.writerows(wiersze)
    wej = [konf_rel, konf["lista_startow"], konf["klasyfikacja"], konf["tabela_sesji"], *konf["taryfy"], *(f"{k}/start.json" for k in konf["starty"]),
           *(f"{k}/kod.json" for k in konf["regresje"]), f"{konf['scena_ponowna']}/results.json", konf["wskazniki"]]
    res = {"run_id": run_id, "stage": "K17", "increment": "K17.1 (C4) dwa czyste odtworzenia, regresja, raport pracy AI", "rodzaj": "TECH", "dev": dev,
           "started": t0.isoformat(), "code_sha256": kod, "env": env_versions(), "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k17_1", *sys.argv[1:]]),
           "spec": {"file": SPEC_REL, "sha256": k14_4._sha(ROOT / SPEC_REL)}, "etykieta": ETYKIETA, "wejscia_sha256": {p: k14_4._sha(ROOT / p) for p in wej},
           "T19": T19, "T28": T28, "T53": T53, "T27": R["T27"], "X": X,
           "zakres": {x: len(ls[x]) for x in ("swieze", "tylko_zapisane", "solver")},
           "pliki_sha256": {n: k14_4._sha(out / n) for n in ("praca_ai.json", "praca_ai.md", "praca_ai.html", "metryki_startow.csv")},
           "finished": dt.datetime.now().astimezone().isoformat()}
    k14_4._wjson(out / "results.json", res)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--konfiguracja", default=KONF_REL)
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--przyklad", action="store_true", help="tylko przykład błędu AI na zapisanych biegach E3")
    a = ap.parse_args(argv)
    if a.przyklad:
        print(json.dumps(przyklad_e3(), ensure_ascii=False, indent=1))
        return
    out = run(Path(a.runs), a.konfiguracja, a.dev)
    r = _json(out / "results.json")
    print(out)
    print({t: r[t]["status"] for t in ("T19", "T28", "T53", "T27")}, {k: v["status"] for k, v in r["T19"].items() if isinstance(v, dict)},
          [k for k, v in r["X"].items() if v["status"] != "PASS"])


if __name__ == "__main__":
    main()
