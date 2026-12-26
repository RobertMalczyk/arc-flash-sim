"""Przebieg K14.4 (C3): raport wyników z macierzy, INDEX i zapisanych przebiegów; zamknięcia wierszy; T52 i T28.

Spec.: raporty/K14_4_specyfikacja.md. Bez solvera. Generator niczego nie liczy od nowa: dozwolone są tylko zmiana jednostki,
różnica i iloraz odczytanych pól, zapisane przy wielkości. Kontrola publikacji `weryfikuj` czyta gotowy raport i pliki od nowa.
Uruchomienie: python -X utf8 -m arcflash.k14_4 [--konfiguracja PLIK] [--macierz PLIK] [--runs KATALOG] [--dev]
Kod nie otwiera tests/ (poza SHA plików testów w kontroli regresji) ani reference/technical-oracles.json.
"""
from __future__ import annotations

import argparse
import base64
import collections
import copy
import csv
import datetime as dt
import hashlib
import html
import json
import math
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from .k00 import ROOT, code_hash, env_versions

SPEC_REL = "raporty/K14_4_specyfikacja.md"
KONF_REL = "inputs/przypadki/C3/raport_C3.json"
TYPY = ("EXP", "NUM", "CAL", "TECH", "ZRODLO", "WYBOR", "KOSZT")
KLASY = {"decyzja": "poza zakresem decyzją", "brak_danych": "brak danych", "warunek_techniczny": "warunek techniczny"}
POLA = ("typ", "jednostka", "zakres", "pliki")
FILMY = ("film/arc_flash_combined.mp4", "film/arc_flash_temperature.mp4", "film/arc_flash_pressure.mp4")
# jedyne cyfry dozwolone w tekście poza wielkościami: V3, E1, C4, D04, D-V3-T09, K07.2, 0D, v3; „E3.097” zostaje liczbą
RE_ID = re.compile(r"(?<![\w.,-])(?:D-V3-[A-Z0-9]+|D\d\d|[VEC]\d|K\d\d(?:\.\d)?|\dD|v\d)(?![\w-]|[.,]\d)")
RE_POLE = re.compile(r"\{([a-zA-Z0-9_]+)(?:\.(U95|limit|status))?\}")
RE_WIERSZ = re.compile(r"\{wiersz:([^}]+)\}")          # status wiersza macierzy w tekście
RE_STATUS = re.compile(r"\b(?:PASS|FAIL|BLOCKED|PLAN|(?:nie)?zaliczon\w*|passed|failed)\b")


class RaportError(ValueError):
    def __init__(self, kod: str, opis: str):
        super().__init__(f"{kod}: {opis}")
        self.kod = kod


# ======================= odczyt =======================
def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _klucz(w) -> str:
    return "|".join(w)


def czytaj_macierz(p: Path) -> list[dict]:
    import openpyxl
    wb = openpyxl.load_workbook(p, read_only=True)
    out = []
    for r, row in enumerate(wb["Odbiory"].iter_rows(min_row=6, max_col=10, values_only=True), 6):
        if row[1] is None:
            continue
        run = (row[9] or "").split(" / ")[0].strip()
        out.append({"nr": r, "etap": row[1], "test": row[2], "wariant": row[3], "proba": row[4], "status": row[5],
                    "wynik": row[6] or "", "dowod": row[7] or "", "weryfikujacy": row[8] or "", "run": run,
                    "klucz": _klucz((row[1], row[2], row[3]))})
    wb.close()
    if len({w["klucz"] for w in out}) != len(out):
        raise RaportError("E_WEJSCIE", "powtórzony klucz (etap, test, wariant) w macierzy")
    return out


def czytaj_index(p: Path) -> dict:
    """run_id → ostatni status, w kolejności pierwszego wpisu."""
    out: dict = {}
    for ln in Path(p).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            d = json.loads(ln)
            out[d["run_id"]] = d["status"]
    return out


def odebrany(status) -> bool:
    return str(status).startswith("ODEBRANY")


def run_z_pliku(rel: str) -> str | None:
    cz = rel.split("/")
    return cz[1] if cz[0] == "runs" and len(cz) > 2 else None


def pole(d, sciezka: str):
    for k in sciezka.split("."):
        d = d[int(k)] if isinstance(d, list) else d[k]
    return d


def _num(s: str) -> float:
    return float(s.replace(" ", "").replace(",", "."))


class Zrodla:
    """Pliki źródłowe z pamięcią treści i SHA-256; każda wielkość wskazuje plik i miejsce."""

    def __init__(self, konf: dict, macierz: list[dict], root: Path = ROOT):
        self.root, self.konf = Path(root), konf
        self.wiersze = {w["klucz"]: w for w in macierz}
        self._json: dict = {}
        self._tekst: dict = {}
        self.sha: dict = {}

    def plik(self, nazwa: str) -> str:
        rel = self.konf["zrodla"][nazwa]
        if rel not in self.sha:
            p = self.root / rel
            if not p.is_file():
                raise RaportError("E_WEJSCIE", f"brak pliku {rel}")
            self.sha[rel] = _sha(p)
        return rel

    def odczyt(self, d: dict) -> tuple[float, str, str]:
        """(wartość, plik, miejsce) jednego odczytu: pole JSON, wyrażenie w tekście/PDF albo wyrażenie w wierszu macierzy."""
        if "z_wiersza" in d:
            w = self.wiersze[_klucz(d["wiersz"])]
            m = re.findall(d["z_wiersza"], w["wynik"])
            miejsce = f"wiersz {w['nr']}, kolumna wyniku"
            rel = self.konf["macierz"]
        elif "regex" in d:
            rel = self.plik(d["zrodlo"])
            m = re.findall(d["regex"], self.tekst(rel, d.get("strona")))
            miejsce = f"s. {d['strona']}" if "strona" in d else "tekst"
        else:
            rel = self.plik(d["zrodlo"])
            if rel not in self._json:
                self._json[rel] = json.loads((self.root / rel).read_text(encoding="utf-8"))
            return pole(self._json[rel], d["pole"]), rel, d["pole"]
        if len(m) != 1:
            raise RaportError("E_WEJSCIE", f"{d['id']}: {len(m)} trafień zamiast 1 w {rel}")
        return _num(m[0]), rel, miejsce

    def tekst(self, rel: str, strona: int | None) -> str:
        if (rel, strona) not in self._tekst:
            p = self.root / rel
            if strona is None:
                t = p.read_text(encoding="utf-8")
            else:
                import fitz
                with fitz.open(p) as doc:
                    t = doc[strona - 1].get_text()
            self._tekst[(rel, strona)] = " ".join(t.split())
        return self._tekst[(rel, strona)]


# ======================= wielkości =======================
def decyzja_u95(e: float, u: float, limit: float) -> str:
    """D02 v1 / CLAUDE.md: PASS gdy e+U95 ≤ limit, FAIL gdy e−U95 > limit, inaczej BLOCKED."""
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (e, u, limit)):
        return "BLOCKED"
    return "PASS" if e + u <= limit else "FAIL" if e - u > limit else "BLOCKED"


def wielkosc(d: dict, zr: Zrodla, gotowe: dict) -> dict:
    mn = d.get("mnoznik", 1)
    w = {"id": d["id"], "grupa": d["grupa"], "nazwa": d["nazwa"], "typ": d["typ"], "jednostka": d["jednostka"], "zakres": d["zakres"],
         "miejsca": d["miejsca"], "w_dol": d.get("w_dol", False)}
    if "iloraz" in d:
        a, b = (gotowe[i] for i in d["iloraz"])
        surowa = a["wartosc"] / b["wartosc"]
        w["dzialanie"] = f"{a['id']} / {b['id']}"
        w["pliki"] = [{**p, "skladnik": s["id"]} for s in (a, b) for p in s["pliki"]]
    else:
        surowa, rel, miejsce = zr.odczyt(d)
        w["dzialanie"] = None
        w["pliki"] = [{"plik": rel, "pole": miejsce, "run_id": run_z_pliku(rel)}]
        if "minus" in d:
            v2, rel2, m2 = zr.odczyt(d["minus"])
            surowa -= v2
            w["dzialanie"] = "różnica pól"
            w["pliki"].append({"plik": rel2, "pole": m2, "run_id": run_z_pliku(rel2)})
    if isinstance(surowa, bool) or not isinstance(surowa, (int, float)) or not math.isfinite(surowa):
        raise RaportError("E_WARTOSC", f"{d['id']}: wartość nie jest liczbą skończoną: {surowa!r}")
    if mn != 1:
        w["dzialanie"] = (w["dzialanie"] + ", " if w["dzialanie"] else "") + f"× {mn:g}"
    w["wartosc"] = surowa * mn
    for k in ("U95", "limit"):
        w[k] = zr.odczyt({**d, "pole": d[k]})[0] * mn if k in d else None
    w["werdykt"] = zr.odczyt({**d, "pole": d["werdykt"]})[0] if "werdykt" in d else None
    if "wiersz" in d:
        m = zr.wiersze[_klucz(d["wiersz"])]
        w.update(wiersz=m["nr"], klucz=m["klucz"], status=w["werdykt"] or m["status"], run_id=m["run"])
    else:
        w.update(wiersz=None, klucz=None, status=None, run_id=w["pliki"][0]["run_id"])
    for p in w["pliki"]:
        p["sha256"] = zr.konf["macierz_sha256"] if p["plik"] == zr.konf["macierz"] else zr.sha[p["plik"]]
    w["tekst"] = fmt(w, w["wartosc"])
    return w


def fmt(w: dict, v: float) -> str:
    n = w["miejsca"]
    if w["w_dol"]:
        v = math.floor(v * 10 ** n) / 10 ** n
    s = f"{v:,.{n}f}".replace(",", " ").replace(".", ",").replace("-", "−")
    return s if w["jednostka"] == "1" else f"{s}{'' if w['jednostka'] in ('×', '%') else ' '}{w['jednostka']}"


# ======================= statusy, zamknięcia =======================
def sprawdz_dowody(z: dict, wiersze: dict) -> list[str]:
    """R-ZAKRES: każde kryterium ma wiersz PASS tego samego testu albo etapu i dosłowny cytat (≥ 8 znaków) z kolumny wyniku."""
    out = [] if z.get("dowody") else ["brak dowodów"]
    for d in z.get("dowody") or []:
        w = wiersze.get(_klucz(d["wiersz"]))
        if w is None:
            out.append(f"{d['kryterium']}: brak wiersza")
        elif w["test"] != z["wiersz"][1] and w["etap"] != z["wiersz"][0]:
            out.append(f"{d['kryterium']}: wiersz {w['nr']} innego testu i etapu")
        elif len(d["cytat"]) < 8:
            out.append(f"{d['kryterium']}: cytat za krótki")
        elif w["status"] != "PASS":
            out.append(f"{d['kryterium']}: wiersz {w['nr']} ma status {w['status']}")
        elif d["cytat"] not in w["wynik"]:
            out.append(f"{d['kryterium']}: cytat spoza wiersza {w['nr']}")
    return out


def zamkniecia(konf: dict, macierz: list[dict], T: dict) -> list[dict]:
    wiersze = {w["klucz"]: w for w in macierz}
    out = []
    for z in konf["zamkniecia"]:
        w = wiersze[_klucz(z["wiersz"])]
        st = T[z["status"]] if z["status"] in T else z["status"]
        r = {"wiersz": w["nr"], "klucz": w["klucz"], "przed": w["status"], "status": st, "test_przebiegu": z["status"] if z["status"] in T else None,
             "aktualizacja": z.get("aktualizacja", False)}
        if r["test_przebiegu"]:
            r.update(zakres=z["zakres"], dowody=[], problemy=[])
            if st == "BLOCKED":
                r.update(klasa="warunek_techniczny", przyczyna=f"{z['status']}: brak ważnego wyniku regresji tej wersji kodu",
                         odblokowanie="pełna regresja tej wersji kodu")
        elif st == "PASS":
            r.update(zakres=z["zakres"], dowody=[{**d, "nr": wiersze[_klucz(d["wiersz"])]["nr"], "run_id": wiersze[_klucz(d["wiersz"])]["run"]}
                                                 for d in z["dowody"]], problemy=sprawdz_dowody(z, wiersze))
            if r["problemy"]:
                r["status"] = "BLOCKED"
        else:
            r.update(zakres=None, dowody=[], problemy=[], klasa=z["klasa"], przyczyna=z["przyczyna"], odblokowanie=z["odblokowanie"])
        out.append(r)
    return out


def stan_wierszy(konf: dict, macierz: list[dict], zam: list[dict]) -> list[dict]:
    z = {x["klucz"]: x for x in zam}
    fail_ob = set(konf["fail_obowiazujace"])
    out = []
    for w in macierz:
        k = w["klucz"]
        st = z[k]["status"] if k in z else w["status"]
        kl = z[k] if k in z and st == "BLOCKED" else konf["klasy"].get(k) if st == "BLOCKED" else None
        ob = konf["obowiazujace"].get(k)
        out.append({"nr": w["nr"], "etap": w["etap"], "test": w["test"], "wariant": w["wariant"], "klucz": k, "status_macierz": w["status"],
                    "status": st, "zamkniete_w_C3": k in z, "run_id": w["run"],
                    "klasa": (kl or {}).get("klasa"),
                    "przyczyna": konf["fail_przyczyny"].get(k) if st == "FAIL" else (kl or {}).get("przyczyna"), "odblokowanie": (kl or {}).get("odblokowanie"),
                    "obowiazuje": ob or ("obowiązujący" if k in fail_ob or (k in z and st == "FAIL") else None),
                    "typ": "EXP" if (w["wynik"].startswith("EXP") or re.search(r"\bEXP\b", w["wariant"])) else
                           "NUM" if re.search(r"\bNUM\b", w["wariant"]) and "CAL" not in w["wariant"] else
                           "CAL" if "CAL" in w["wariant"] else "TECH"})
    return out


# ======================= T28 =======================
def probki_t28(kat: Path) -> list[dict]:
    """Próbki liczone na świeżo istniejącymi modułami werdyktu: verify.verdict (K02.3) i ocena.ocen (K11.1)."""
    from . import k02_3, k11_1
    a = json.loads((k02_3.run(kat / "verify") / "results.json").read_text(encoding="utf-8"))["werdykty"]
    b = json.loads((k11_1.run(kat / "ocena") / "results.json").read_text(encoding="utf-8"))["W"]["tabela"]
    zest = [("poprawny wynik", a["S1_poprawny"], "PASS", None), ("różnica bilansu", a["S2_roznica_5J"], "FAIL", "E_BILANS"),
            ("brak wyniku", a["S3_brak_wyniku"], "BLOCKED", "E_BRAK_DANYCH"), ("awaria solvera", a["S4_awaria_solvera"], "FAIL", "E_SOLVER"),
            ("błąd z niepewnością poniżej progu", b["P1"]["EXP"], "PASS", None), ("błąd z niepewnością powyżej progu", b["P2"]["EXP"], "FAIL", None),
            ("przedział obejmuje próg", b["P3"]["EXP"], "BLOCKED", "E_PRZEDZIAL"),
            ("brak wyroczni EXP, jest tylko NUM", b["P4"]["EXP"], "BLOCKED", "E_ZAMIENNIK"),
            ("brak wyroczni NUM", b["P1"]["NUM"], "BLOCKED", "E_BRAK_REFERENCJI")]
    return [{"probka": n, "status": v.get("status", v.get("werdykt")), "kod": v.get("kod"), "oczekiwany": o, "oczekiwany_kod": k,
             "zgodna": (v.get("status", v.get("werdykt")), v.get("kod")) == (o, k)} for n, v, o, k in zest]


def ocena_regresji(kat: Path, konf: dict, kod: str, testy: dict[str, str]) -> dict:
    """Regresja całości z JUnit XML części. testy: {nazwa pliku: SHA-256} obecnych plików tests/test_*.py i conftest.py."""
    kat = Path(kat)
    xml = sorted(kat.glob("czesc_*.xml"))
    r: dict = {"status": "BLOCKED", "kod": "E_BRAK_REGRESJI", "powod": "brak wyniku regresji", "czesci": len(xml)}
    if not (kat / "kod.json").is_file() or not xml:
        return r
    k = json.loads((kat / "kod.json").read_text(encoding="utf-8"))
    licz = collections.Counter()
    pliki: collections.Counter = collections.Counter()
    zle = []
    nazwy: collections.Counter = collections.Counter()
    for p in xml:
        w_czesci = set()
        try:
            drzewo = ET.parse(p).getroot()
        except ET.ParseError as e:
            zle.append(f"error {p.name}: uszkodzony XML ({e})")
            continue
        for tc in drzewo.iter("testcase"):
            plik = tc.get("classname", "").split(".")[1] + ".py" if tc.get("classname", "").startswith("tests.") else tc.get("classname") or "?"
            w_czesci.add(plik)
            stan = next((c.tag for c in tc if c.tag in ("failure", "error", "skipped")), "passed")
            licz[stan] += 1
            nazwa = f"{plik}::{tc.get('name')}"
            nazwy[f"{tc.get('classname')}::{tc.get('name')}"] += 1
            if stan != "passed" and not (stan == "skipped" and nazwa in konf["dozwolone_pominiecia"]):
                zle.append(f"{stan} {nazwa}")
        pliki.update(w_czesci)
    ocz = {n for n in testy if n.startswith("test_")} - set(konf["wylaczone"])
    r.update(testy=sum(licz.values()), passed=licz["passed"], failed=licz["failure"], error=licz["error"], skipped=licz["skipped"],
             pliki_testow=len(pliki), brakujace=sorted(ocz - set(pliki)), powtorzone=sorted(n for n, c in pliki.items() if c > 1),
             niezaliczone=zle[:20], code_sha256=k["code_sha256"], kod_zgodny=k["code_sha256"] == kod,
             testy_zgodne={n: s for n, s in k["testy_sha256"].items() if n not in konf["wylaczone"]}
             == {n: s for n, s in testy.items() if n not in konf["wylaczone"]},
             sha256={p.name: _sha(p) for p in [*xml, kat / "kod.json"]})
    kw, gr = k.get("kody_wyjscia"), k.get("grupy")
    r.update(kody_wyjscia=kw, filtry=k.get("dodatkowe"), powtorzone_testy=sorted(n for n, c in nazwy.items() if c > 1)[:20])
    if zle:
        r.update(status="FAIL", kod="E_REGRESJA", powod=f"{len(zle)} testów bez wyniku passed")
    elif not kw or not gr or not len(kw) == len(gr) == len(xml) or any(kw):
        r.update(status="FAIL", kod="E_REGRESJA", powod=f"proces pytest zakończony błędem albo brak części (kody {kw})")
    elif r["filtry"] != []:
        r.update(status="FAIL", kod="E_REGRESJA", powod=f"regresja z dodatkowymi opcjami pytest: {r['filtry']}")
    elif r["brakujace"] or r["powtorzone"] or r["powtorzone_testy"] or r["testy"] < konf["min_testow"]:
        r.update(status="FAIL", kod="E_REGRESJA", powod="niepełny zakres regresji")
    elif not (r["kod_zgodny"] and r["testy_zgodne"]):
        r.update(status="BLOCKED", kod="E_KOD", powod="regresja innego kodu albo innych testów")
    else:
        r.update(status="PASS", kod=None, powod=f"{r['passed']} testów, wszystkie passed")
    return r


def sha_testow(root: Path = ROOT) -> dict:
    """SHA testów, wzorców tests/fixtures, conftest.py i pytest.ini. Jedna funkcja dla regresji (tools/regresja.py) i jej oceny."""
    t = Path(root) / "tests"
    pl = [*sorted(t.glob("test_*.py")), *sorted(p for p in (t / "fixtures").rglob("*") if p.is_file() and p.suffix != ".pyc")]
    return {**{p.relative_to(t).as_posix(): _sha(p) for p in pl}, **{n: _sha(Path(root) / n) for n in ("conftest.py", "pytest.ini")}}


# ======================= raport =======================
def bramka_filmu(scena: Path) -> dict:
    """Film obowiązkowy dla bramki wizualizacji V3: trzy MP4 z SHA zapisanym w results.json sceny."""
    scena = Path(scena)
    zap = json.loads((scena / "results.json").read_text(encoding="utf-8"))["pliki_sha256"]
    stan = {f: ("brak" if not (scena / f).is_file() else "zgodny" if _sha(scena / f) == zap.get(f) else "inny") for f in FILMY}
    ok = all(v == "zgodny" for v in stan.values())
    return {"status": "PASS" if ok else "BLOCKED", "kod": None if ok else "E_BRAK_FILMU", "pliki": stan, "sha256": {f: zap.get(f) for f in FILMY}}


def buduj(konf: dict, macierz: list[dict], T: dict, root: Path = ROOT) -> dict:
    root = Path(root)
    zr = Zrodla(konf, macierz, root)
    wl: dict = {}
    for d in konf["wielkosci"]:
        if d["id"] in wl:
            raise RaportError("E_WEJSCIE", f"powtórzone id {d['id']}")
        wl[d["id"]] = wielkosc(d, zr, wl)
    zam = zamkniecia(konf, macierz, T)
    st = stan_wierszy(konf, macierz, zam)
    sekcje = [{"naglowek": s["naglowek"], "szablony": s["akapity"], "grupy": s["grupy"],
               "akapity": [wypelnij(a, wl, st) for a in s["akapity"]]} for s in konf["tekst"]]
    return {"schemat": "raport-wynikow-v1", "macierz": konf["macierz"], "macierz_sha256": konf["macierz_sha256"],
            "scena": {"run_id": Path(konf["scena"]).name, "bramka": bramka_filmu(root / konf["scena"])},
            "testy": T, "wielkosci": list(wl.values()), "wiersze": st, "zamkniecia": zam, "sekcje": sekcje,
            "bilans": {"przed": dict(collections.Counter(w["status_macierz"] for w in st)),
                       "po": dict(collections.Counter(w["status"] for w in st))},
            "pliki_sha256": dict(sorted(zr.sha.items()))}


def wypelnij(szablon: str, wl: dict, stan: list[dict]) -> str:
    st = {w["klucz"]: w["status"] for w in stan}

    def f(m):
        w = wl[m.group(1)]
        if m.group(2) == "status":
            if not w["status"]:
                raise RaportError("E_STATUS", f"{m.group(0)}: wielkość bez statusu")
            return w["status"]
        v = w["wartosc"] if m.group(2) is None else w[m.group(2)]
        if v is None:
            raise RaportError("E_WARTOSC", f"{m.group(0)}: brak wartości")
        return fmt({**w, "miejsca": 0} if m.group(2) == "limit" else w, v)
    return RE_POLE.sub(f, RE_WIERSZ.sub(lambda m: st[m.group(1)], szablon))


# ======================= T52: kontrola publikacji =======================
def liczby_w_tekscie(szablon: str) -> list[str]:
    return re.findall(r"\S*\d\S*", RE_ID.sub("", RE_POLE.sub("", RE_WIERSZ.sub("", szablon))))


def weryfikuj(rap: dict, konf: dict, macierz: list[dict], index: dict, root: Path = ROOT, scena: Path | None = None,
              T: dict | None = None) -> list[dict]:
    """Sprawdza gotowy raport wobec plików od nowa. Lista niezgodności {kod, id, opis}; pusta = publikacja dozwolona.
    T: statusy T28 i T52 z przebiegu (niezależne od raportu). Gdy brak kodów szczegółowych, cały raport musi być równy
    zbudowanemu od nowa (E_RAPORT): typ, jednostka, tekst, bilans, klasy, zamknięcia, nagłówki, liczba akapitów."""
    root = Path(root)
    B: list[dict] = []

    def zle(kod, i, opis):
        B.append({"kod": kod, "id": i, "opis": opis})
    zr = Zrodla(konf, macierz, root)
    defs = {d["id"]: d for d in konf["wielkosci"]}
    wiersze = {w["klucz"]: w for w in macierz}
    if [w["id"] for w in rap["wielkosci"]] != list(defs):
        zle("E_POLE", "wielkosci", "inny zestaw wielkości niż w konfiguracji")
    od_nowa: dict = {}
    for w in rap["wielkosci"]:
        i = w["id"]
        if i not in defs:
            continue
        od_nowa[i] = n = wielkosc(defs[i], zr, od_nowa)
        brak = [k for k in POLA if not w.get(k)]
        if brak or w["typ"] not in TYPY:
            zle("E_POLE", i, f"brak albo zły: {brak or w['typ']}")
        runy = {p["run_id"] for p in w["pliki"] if p["plik"].startswith("runs/")}
        zly_run = [p["run_id"] for p in w["pliki"] if p["run_id"] != run_z_pliku(p["plik"])]
        zly_run += [r for r in runy | ({w["run_id"]} - {None}) if not odebrany(index.get(r))]
        if w["run_id"] != n["run_id"]:                  # n: z wiersza macierzy albo ze ścieżki pliku, także bez wiersza
            zly_run.append(w["run_id"])
        if w["klucz"] and runy and w["run_id"] not in runy:
            zly_run.append(w["run_id"])
        if zly_run:
            zle("E_RUN_ID", i, f"obcy albo nieodebrany run_id: {sorted(set(map(str, zly_run)))}")
            continue
        if [p.get("sha256") for p in w["pliki"]] != [p["sha256"] for p in n["pliki"]]:
            zle("E_SHA", i, "inny plik niż przy budowie")
        for k in ("wartosc", "U95", "limit"):
            a, b = w[k], n[k]
            if (a is None) != (b is None) or (a is not None and not abs(a - b) <= 1e-12 * max(abs(b), 1e-300)):
                zle("E_WARTOSC", i, f"{k}: {a!r} zamiast {b!r}")
        if w["U95"] is not None and w["status"] != decyzja_u95(n["wartosc"], n["U95"], n["limit"]):
            zle("E_STATUS", i, f"status {w['status']} sprzeczny z regułą e ± U95")
        if w["status"] != n["status"]:
            zle("E_STATUS", i, f"status {w['status']} zamiast {n['status']}")
    # wiersze i zamknięcia
    zam = {z["klucz"]: z for z in rap["zamkniecia"]}
    if [w["klucz"] for w in rap["wiersze"]] != [w["klucz"] for w in macierz]:
        zle("E_POLE", "wiersze", "inny zestaw wierszy niż w macierzy")
    for w in rap["wiersze"]:
        m = wiersze.get(w["klucz"])
        z = zam.get(w["klucz"])
        if m is None:
            continue
        ocz = z["status"] if z else m["status"]
        if w["status"] != ocz or w["status_macierz"] != m["status"]:
            zle("E_STATUS", w["nr"], f"status {w['status']} zamiast {ocz}")
        if z and m["status"] != "PLAN" and m["status"] != z["status"]:
            zle("E_STATUS", w["nr"], f"zamknięcie {z['status']} sprzeczne z macierzą {m['status']}")
        if w["status"] == "BLOCKED" and (w["klasa"] not in KLASY or not w["przyczyna"] or not w["odblokowanie"]):
            zle("E_KLASA", w["nr"], "BLOCKED bez klasy, przyczyny albo warunku")
        if w["status"] == "FAIL" and not (w["obowiazuje"] and w["przyczyna"]):
            zle("E_STATUS", w["nr"], "FAIL bez przyczyny albo opisu, czy obowiązuje")
    for z in rap["zamkniecia"]:
        if z["test_przebiegu"]:
            if z["status"] != (T or rap["testy"])[z["test_przebiegu"]]:
                zle("E_STATUS", z["wiersz"], "zamknięcie niezgodne z wynikiem testu przebiegu")
        elif z["status"] == "PASS":
            for p in sprawdz_dowody({"dowody": z["dowody"], "wiersz": z["klucz"].split("|")}, wiersze):
                zle("E_DOWOD", z["wiersz"], p)
    # scena i film
    ost = [r for r, s in index.items() if r.startswith("K14.3c-") and odebrany(s)][-1]
    sc = {wiersze[k]["run"] for k in ("K14|T17|Zakres etapu", "K14|T48|Zakres etapu")}
    if rap["scena"]["run_id"] != ost or sc != {rap["scena"]["run_id"]}:
        zle("E_STARA_SCENA", "scena", f"{rap['scena']['run_id']} zamiast {ost}")
    elif bramka_filmu(scena or root / "runs" / rap["scena"]["run_id"])["status"] != "PASS":
        zle("E_BRAK_FILMU", "scena", "brak filmu albo inny SHA: bramka wizualizacji zablokowana")
    # tekst (statusy z macierzy albo z zamknięć, nie z pola raportu)
    stan_mac = [{"klucz": m["klucz"], "status": zam[m["klucz"]]["status"] if m["klucz"] in zam else m["status"]} for m in macierz]
    for s in rap["sekcje"]:
        for a, t in zip(s["szablony"], s["akapity"]):
            x = liczby_w_tekscie(a)
            if x:
                zle("E_LICZBA", s["naglowek"], f"liczba spoza wielkości: {x}")
            elif RE_STATUS.search(RE_WIERSZ.sub("", a)):
                zle("E_STATUS", s["naglowek"], "status wpisany w tekst zamiast odczytany")
            elif wypelnij(a, od_nowa, stan_mac) != t:
                zle("E_WARTOSC", s["naglowek"], "tekst inny niż szablon z wartościami z plików")
    if not B:
        wz, r = (json.loads(json.dumps(x)) for x in (buduj(konf, macierz, T or rap["testy"], root), rap))
        for k in sorted({*wz, *r}):
            if wz.get(k) != r.get(k):
                zle("E_RAPORT", k, "inna treść niż w raporcie zbudowanym od nowa z tych samych plików")
    return B


def wizualizacja(bledy: list[dict]) -> str:
    return "BLOCKED" if any(b["kod"] in ("E_BRAK_FILMU", "E_STARA_SCENA") for b in bledy) else "PASS"


# ======================= przypadki błędne =======================
def przypadki_x(rap: dict, konf: dict, macierz: list[dict], index: dict, kat: Path, root: Path = ROOT) -> dict:
    X: dict = {}

    def spr(n, ocz, r, scena=None):
        b = weryfikuj(r, konf, macierz, index, root, scena)
        kody = sorted({x["kod"] for x in b})
        X[n] = {"oczekiwany": ocz, "kody": kody, "niezgodnosci": b[:5], "status": "PASS" if kody == [ocz] else "FAIL"}
        return b

    def w(r, i):
        return next(x for x in r["wielkosci"] if x["id"] == i)
    r = copy.deepcopy(rap)
    w(r, "e3_pik")["run_id"] = w(r, "li1_pik")["run_id"]
    spr("X1 obcy run_id", "E_RUN_ID", r)
    r = copy.deepcopy(rap)
    r["scena"]["run_id"] = Path(konf["scena_poprzednia"]).name
    spr("X2 stara scena", "E_STARA_SCENA", r)
    # X3: kopia sceny bez filmu; wielkości i statusy muszą zostać
    sc = Path(kat) / "scena_bez_filmu"
    sc.mkdir(parents=True)
    shutil.copyfile(Path(root) / konf["scena"] / "results.json", sc / "results.json")
    b = spr("X3 usunięty film", "E_BRAK_FILMU", copy.deepcopy(rap), sc)
    X["X3 usunięty film"].update(wizualizacja=wizualizacja(b), bramka=bramka_filmu(sc)["status"],
                                 wielkosci_zgodne=len(rap["wielkosci"]) - len({x["id"] for x in b if x["id"] != "scena"}), n_wielkosci=len(rap["wielkosci"]),
                                 status_cisnienia=w(rap, "e3_pik")["status"])
    r = copy.deepcopy(rap)
    w(r, "u_max")["wartosc"] *= 1.01
    spr("X4 zmieniona wartość", "E_WARTOSC", r)
    r = copy.deepcopy(rap)
    w(r, "dp_luk")["jednostka"] = ""
    spr("X5 brak jednostki", "E_POLE", r)
    r = copy.deepcopy(rap)
    w(r, "li1_pik")["status"] = "PASS"
    spr("X6 BLOCKED jako PASS", "E_STATUS", r)
    r = copy.deepcopy(rap)
    next(x for x in r["wiersze"] if x["status"] == "BLOCKED")["klasa"] = None
    spr("X7 BLOCKED bez klasy", "E_KLASA", r)
    r = copy.deepcopy(rap)
    next(z for z in r["zamkniecia"] if z["dowody"])["dowody"][0]["cytat"] = "zdanie, którego nie ma w wierszu"
    spr("X8 cytat spoza wiersza", "E_DOWOD", r)
    r = copy.deepcopy(rap)
    r["sekcje"][0]["szablony"][0] += " Błąd wynosi 1,5%."
    r["sekcje"][0]["akapity"][0] += " Błąd wynosi 1,5%."
    spr("X9 liczba wpisana w tekst", "E_LICZBA", r)
    r = copy.deepcopy(rap)
    r["sekcje"][0]["szablony"][0] += " Wynik: PASS."
    r["sekcje"][0]["akapity"][0] += " Wynik: PASS."
    spr("X12 status wpisany w tekst", "E_STATUS", r)
    r = copy.deepcopy(rap)
    w(r, "T_vol")["run_id"] = w(r, "li1_pik")["run_id"]
    spr("X13 obcy run_id wielkości bez wiersza macierzy", "E_RUN_ID", r)
    r = copy.deepcopy(rap)
    w(r, "cal_pik")["typ"] = "EXP"
    spr("X14 kalibracja opisana jako pomiar", "E_RAPORT", r)
    return X


def przypadki_regresji(kat: Path, regr: Path, konf: dict, kod: str, testy: dict) -> dict:
    """X10, X11: kopie regresji (pominięty test; inny kod)."""
    X: dict = {}
    for n, ocz in (("X10 regresja z pominiętym testem", ("FAIL", "E_REGRESJA")), ("X11 regresja innego kodu", ("BLOCKED", "E_KOD"))):
        if not (Path(regr) / "kod.json").is_file():
            X[n] = {"oczekiwany": list(ocz), "wynik": None, "status": "BLOCKED"}
            continue
        d = Path(kat) / n.split()[0]
        shutil.copytree(regr, d)
        k = json.loads((d / "kod.json").read_text(encoding="utf-8"))
        k["code_sha256"] = kod if n.startswith("X10") else "0" * 64
        (d / "kod.json").write_text(json.dumps(k), encoding="utf-8")
        if n.startswith("X10"):
            p = sorted(d.glob("czesc_*.xml"))[0]
            t = ET.parse(p)
            ET.SubElement(next(t.getroot().iter("testcase")), "skipped", {"message": "podłożone"})
            t.write(p, encoding="utf-8")
        o = ocena_regresji(d, konf["regresja"], kod, testy)
        X[n] = {"oczekiwany": list(ocz), "wynik": [o["status"], o["kod"]], "status": "PASS" if (o["status"], o["kod"]) == ocz else "FAIL"}
    return X


# ======================= zapis md / html =======================
GRUPY = {"kalibracja": "Kalibracja", "exp": "Porównanie z pomiarem", "weryfikacja": "Kontrola rachunku", "v3_wejscie": "Scenariusz V3",
         "v3": "Wyniki V3 (symulacja)", "ograniczenia": "Liczby ograniczeń", "koszt": "Koszt"}
OPIS_TYPOW = {"EXP": "porównanie z pomiarem", "NUM": "porównanie z obliczeniami innych autorów", "CAL": "dane użyte do strojenia",
              "TECH": "weryfikacja rachunku albo wynik symulacji bez odniesienia", "ZRODLO": "liczba z publikacji",
              "WYBOR": "wartość wybrana przez agenta", "KOSZT": "koszt albo czas"}


def tabele(rap: dict, konf: dict) -> list[tuple]:
    """Dokument jako lista elementów: ('h2'|'h3'|'p'|'tab'|'img', ...). Jedno źródło dla md i html."""
    D: list[tuple] = [("h2", "Słowa używane w raporcie"), ("tab", ["Słowo", "Znaczenie"], [list(x) for x in konf["slownik"]])]
    for s in rap["sekcje"]:
        D.append(("h2", s["naglowek"]))
        D += [("p", a) for a in s["akapity"]]
        if s["naglowek"].startswith("Pochodzenie"):
            D += [("img", f"plansze/plansza_{i}.png", f"Plansza {i} z filmu V3 (teksty po angielsku)") for i in (1, 2, 3, 4)]
        for g in s["grupy"]:
            D.append(("h3", GRUPY[g]))
            rows = []
            for w in (x for x in rap["wielkosci"] if x["grupa"] == g):
                wart = w["tekst"] + (f" ± {fmt(w, w['U95'])}" if w["U95"] is not None else "")
                src = "; ".join(dict.fromkeys(f"`{p['plik']}` ({p['pole']})" for p in w["pliki"]))
                rows.append([w["nazwa"], wart, w["typ"], w["status"] or "—", str(w["wiersz"] or "—"), w["run_id"] or "—", w["zakres"], src])
            D.append(("tab", ["Wielkość", "Wartość", "Typ dowodu", "Status próby", "Wiersz", "Przebieg (run_id)", "Zakres", "Plik i miejsce"], rows))
    b, a = rap["bilans"]["po"], rap["bilans"]["przed"]
    D.append(("h2", "Stan prób i blokady"))
    D.append(("tab", ["Status", "Przed C3", "Po C3"], [[s, str(a.get(s, 0)), str(b.get(s, 0))] for s in ("PASS", "FAIL", "BLOCKED", "PLAN")]))
    n_hist = sum(1 for w in rap["wiersze"] if w["status"] == "BLOCKED" and w["obowiazuje"])
    D.append(("p", f"PLAN: praca przed próbą; te wiersze należą do ostatniego kroku (C4). BLOCKED obejmuje też wiersze historyczne, już "
                   f"zastąpione innymi (liczba: {n_hist})."))
    D.append(("h3", "FAIL"))
    D.append(("tab", ["Wiersz", "Etap / test", "Wariant", "Czy obowiązuje", "Przyczyna"],
              [[str(w["nr"]), f"{w['etap']} / {w['test']}", w["wariant"], w["obowiazuje"], w["przyczyna"]] for w in rap["wiersze"] if w["status"] == "FAIL"]))
    D.append(("p", "Arkusz „Etapy” w macierzy pokazuje FAIL także dla etapów, w których porażka jest już zastąpiona lub rozstrzygnięta, bo jego "
                   "formuła liczy wszystkie wiersze, także historyczne."))
    D.append(("h3", "BLOCKED"))
    D.append(("tab", ["Wiersz", "Etap / test", "Wariant", "Rodzaj", "Przyczyna", "Co by odblokowało"],
              [[str(w["nr"]), f"{w['etap']} / {w['test']}", w["wariant"], KLASY.get(w["klasa"], "—"), w["przyczyna"], w["odblokowanie"]]
               for w in rap["wiersze"] if w["status"] == "BLOCKED"]))
    D.append(("h2", "Wiersze zamknięte w tym kroku"))
    rows = []
    for z in rap["zamkniecia"]:
        if z["test_przebiegu"]:
            t = f"wynik testu {z['test_przebiegu']} tego przebiegu. {z['zakres']}"
        elif z["status"] == "PASS":
            t = f"{z['zakres']}. Dowody: " + "; ".join(f"{d['kryterium']} — wiersz {d['nr']}" for d in z["dowody"])
        else:
            t = z.get("przyczyna") or "; ".join(z["problemy"])
        rows.append([str(z["wiersz"]), z["klucz"].replace("|", " / "), z["przed"], z["status"], t])
    D.append(("tab", ["Wiersz", "Etap / test / wariant", "Było", "Jest", "Podstawa i zakres"], rows))
    D.append(("h2", "Załącznik: typy dowodu i wszystkie wiersze macierzy"))
    D.append(("tab", ["Typ", "Znaczenie"], [[k, v] for k, v in OPIS_TYPOW.items()]))
    D.append(("p", f"Macierz `{rap['macierz']}`, SHA-256 `{rap['macierz_sha256']}`. Film: przebieg `{rap['scena']['run_id']}`, bramka wizualizacji "
                   f"{rap['scena']['bramka']['status']}."))
    D.append(("tab", ["Wiersz", "Etap", "Test", "Wariant", "Typ", "Status", "Przebieg (run_id) albo decyzja"],
              [[str(w["nr"]), w["etap"], w["test"], w["wariant"], w["typ"], w["status"], w["run_id"] or "—"] for w in rap["wiersze"]]))
    return D


TYTUL = "Arc Flash: raport wyników"
PODTYTUL = ("Każda liczba ma typ dowodu, przebieg, zakres i plik. Raport tworzy jedno polecenie z zapisanych wyników; niczego nie liczy od nowa.")


def do_md(D: list[tuple], scena_rel: str) -> str:
    c = lambda x: str(x).replace("|", "\\|").replace("\n", " ")
    L = [f"# {TYTUL}", "", PODTYTUL, ""]
    for e in D:
        if e[0] in ("h2", "h3"):
            L += ["#" * int(e[0][1]) + " " + e[1], ""]
        elif e[0] == "p":
            L += [e[1], ""]
        elif e[0] == "img":
            L += [f"![{e[2]}](../../{scena_rel}/{e[1]})", ""]
        else:
            L += ["| " + " | ".join(e[1]) + " |", "|" + "---|" * len(e[1])] + ["| " + " | ".join(map(c, r)) + " |" for r in e[2]] + [""]
    return "\n".join(L)


CSS = ("body{font:16px/1.55 system-ui,sans-serif;max-width:1180px;margin:2rem auto;padding:0 1rem;color:#1b1f24;background:#fff}"
       "h1{font-size:1.9rem;margin-bottom:.2rem}h2{margin-top:2.4rem;border-bottom:1px solid #d5dae0;padding-bottom:.25rem}"
       "p{max-width:75ch}.t{overflow-x:auto}table{border-collapse:collapse;font-size:.82rem;margin:.6rem 0 1.2rem}"
       "th,td{border:1px solid #d5dae0;padding:.3rem .5rem;text-align:left;vertical-align:top}th{background:#f2f4f7}"
       "td.PASS{color:#11672f;font-weight:600}td.FAIL{color:#a11616;font-weight:600}td.BLOCKED{color:#8a5a00;font-weight:600}"
       "img{max-width:100%;border:1px solid #d5dae0}figure{margin:1rem 0}figcaption{font-size:.85rem;color:#57606a}code{font-size:.92em;overflow-wrap:anywhere}")


def do_html(D: list[tuple], scena: Path) -> str:
    def t(x):
        x = html.escape(str(x), quote=False)
        x = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", x)
        return re.sub(r"`(.+?)`", r"<code>\1</code>", x)
    L = [f'<!DOCTYPE html>\n<html lang="pl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
         f"<title>{TYTUL}</title><style>{CSS}</style></head><body><h1>{TYTUL}</h1><p>{PODTYTUL}</p>"]
    for e in D:
        if e[0] in ("h2", "h3", "p"):
            L.append(f"<{e[0]}>{t(e[1])}</{e[0]}>")
        elif e[0] == "img":
            d = base64.b64encode((Path(scena) / e[1]).read_bytes()).decode()
            L.append(f'<figure><img alt="{html.escape(e[2])}" src="data:image/png;base64,{d}"><figcaption>{t(e[2])}</figcaption></figure>')
        else:
            kl = lambda c: f' class="{c}"' if c in ("PASS", "FAIL", "BLOCKED") else ""
            L.append('<div class="t"><table><tr>' + "".join(f"<th>{t(h)}</th>" for h in e[1]) + "</tr>"
                     + "\n".join("<tr>" + "".join(f"<td{kl(c)}>{t(c)}</td>" for c in r) + "</tr>" for r in e[2]) + "</table></div>")
    return "\n".join(L) + "\n</body></html>\n"


def _csv(p: Path, kol: list[str], rows) -> None:
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(kol)
        w.writerows(rows)


def _wjson(p: Path, o) -> None:
    p.write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")


def zapisz(rap: dict, konf: dict, out: Path, root: Path = ROOT) -> None:
    D = tabele(rap, konf)
    _wjson(out / "raport.json", rap)
    (out / "raport.md").write_text(do_md(D, konf["scena"]), encoding="utf-8", newline="\n")
    (out / "raport.html").write_text(do_html(D, Path(root) / konf["scena"]), encoding="utf-8", newline="\n")
    kw = ["nr", "etap", "test", "wariant", "typ", "status_macierz", "status", "klasa", "przyczyna", "odblokowanie", "obowiazuje", "run_id"]
    _csv(out / "wiersze.csv", kw, ([w[k] for k in kw] for w in rap["wiersze"]))
    ku = ["id", "nazwa", "typ", "wartosc", "U95", "limit", "jednostka", "status", "wiersz", "run_id", "zakres", "dzialanie"]
    _csv(out / "wielkosci.csv", ku + ["pliki"], ([w[k] for k in ku] + ["; ".join(p["plik"] for p in w["pliki"])] for w in rap["wielkosci"]))


# ======================= przebieg =======================
def run(runs: Path = ROOT / "runs", konf_rel: str = KONF_REL, macierz: str | None = None, dev: bool = False) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = f"K14.4-{'DEV-' if dev else ''}{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True)
    konf = json.loads((ROOT / konf_rel).read_text(encoding="utf-8"))
    if macierz:                                   # wydanie na innej wersji macierzy (C4): SHA z pliku, zapisany w wyniku
        konf.update(macierz=macierz, macierz_sha256=_sha(ROOT / macierz))
    if _sha(ROOT / konf["macierz"]) != konf["macierz_sha256"]:
        raise RaportError("E_SHA", f"{konf['macierz']}: inny SHA niż w konfiguracji")
    M = czytaj_macierz(ROOT / konf["macierz"])
    index = czytaj_index(ROOT / konf["index"])
    testy = sha_testow()
    regr = ROOT / konf["regresja"]["katalog"]

    probki = probki_t28(out / "t28")
    reg = ocena_regresji(regr, konf["regresja"], kod, testy)
    falszywe = [p["probka"] for p in probki if p["status"] == "PASS" and p["oczekiwany"] != "PASS"]

    X = przypadki_regresji(out / "X", regr, konf, kod, testy)
    x_ok = lambda ns: all(v["status"] == "PASS" for k, v in X.items() if int(k.split()[0][1:]) in ns)
    T28 = ("PASS" if all(p["zgodna"] for p in probki) and not falszywe and reg["status"] == "PASS" and x_ok({10, 11})
           else "BLOCKED" if all(p["zgodna"] for p in probki) and reg["status"] == "BLOCKED" else "FAIL")

    # T52: pierwsze wydanie z T52 = PASS sprawdza kontrola publikacji; przy jakiejkolwiek niezgodności wynik i raport dostają FAIL
    rap = buduj(konf, M, {"T28": T28, "T52": "PASS"})
    X.update(przypadki_x(rap, konf, M, index, out / "X"))
    x3 = X["X3 usunięty film"]
    x3_ok = x3["wizualizacja"] == x3["bramka"] == "BLOCKED" and x3["wielkosci_zgodne"] == x3["n_wielkosci"] and x3["status_cisnienia"] == "PASS"

    def kontrole(r: dict) -> dict:
        b = weryfikuj(r, konf, M, index, T={"T28": T28, "T52": "PASS"})
        blok = [w for w in r["wiersze"] if w["status"] == "BLOCKED"]
        return {"niezgodnosci": b,
                "K1": len(r["wiersze"]) == len(M) and not any(x["id"] == "wiersze" for x in b),
                "K2": not b and all(all(w.get(k) for k in POLA) for w in r["wielkosci"]),
                "K3": bool(blok) and all(w["klasa"] in KLASY and w["przyczyna"] and w["odblokowanie"] for w in blok),
                "K4": all(not z["problemy"] for z in r["zamkniecia"]) and
                      {w["klucz"] for w in r["wiersze"] if w["status"] == "FAIL"} - set(konf["obowiazujace"]) == set(konf["fail_obowiazujace"]) and
                      (T28 != "PASS" or r["bilans"]["po"] == konf["bilans_po"]),       # bilans §5 liczony dla T28 = T52 = PASS
                "K5": x_ok({*range(1, 10), 12, 13, 14}) and x3_ok, "K7": not any(x["kod"] == "E_LICZBA" for x in b)}
    k = kontrole(rap)
    T52 = "PASS" if all(k[n] for n in ("K1", "K2", "K3", "K4", "K5", "K7")) else "FAIL"
    T = {"T28": T28, "T52": T52}
    rap = buduj(konf, M, T)
    zapisz(rap, konf, out)
    koniec = weryfikuj(json.loads((out / "raport.json").read_text(encoding="utf-8")), konf, M, index, T=T)
    if koniec and T52 == "PASS":                                   # zapisany raport nie może mówić PASS, gdy kontrola wydania odmówiła
        T52 = T["T52"] = "FAIL"
        rap = buduj(konf, M, T)
        zapisz(rap, konf, out)
    _wjson(out / "t28_probki.json", probki)
    _wjson(out / "X.json", X)
    res = {"run_id": run_id, "stage": "K14", "increment": "K14.4 (C3) raport wyników, T52, T28", "rodzaj": "TECH", "dev": dev,
           "started": t0.isoformat(), "code_sha256": kod, "env": env_versions(),
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k14_4", *sys.argv[1:]]),
           "spec": {"file": SPEC_REL, "sha256": _sha(ROOT / SPEC_REL)}, "konfiguracja": {"file": konf_rel, "sha256": _sha(ROOT / konf_rel)},
           "macierz": {"file": konf["macierz"], "sha256": konf["macierz_sha256"]}, "index_sha256": _sha(ROOT / konf["index"]),
           "kontrole": {n: v for n, v in k.items() if n != "niezgodnosci"}, "niezgodnosci_robocze": k["niezgodnosci"], "niezgodnosci_wydania": koniec,
           "T28": {"status": T28, "probki_zgodne": sum(p["zgodna"] for p in probki), "n_probek": len(probki), "falszywe_PASS": falszywe, "regresja": reg},
           "T52": {"status": T52,"n_wielkosci": len(rap["wielkosci"]), "n_wierszy": len(rap["wiersze"]),
                   "wizualizacja": rap["scena"]["bramka"]["status"]},
           "X": {n: v["status"] for n, v in X.items()}, "bilans": rap["bilans"],
           "pliki_sha256": {n: _sha(out / n) for n in ("raport.json", "raport.md", "raport.html", "wiersze.csv", "wielkosci.csv", "t28_probki.json", "X.json")},
           "finished": dt.datetime.now().astimezone().isoformat()}
    _wjson(out / "results.json", res)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--konfiguracja", default=KONF_REL)
    ap.add_argument("--macierz", default=None)
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args(argv)
    out = run(Path(a.runs), a.konfiguracja, a.macierz, a.dev)
    r = json.loads((out / "results.json").read_text(encoding="utf-8"))
    print(out)
    print(f"T52 {r['T52']['status']}; T28 {r['T28']['status']} ({r['T28']['regresja']['powod']}); X {r['X']}; bilans po {r['bilans']['po']}")


if __name__ == "__main__":
    main()
