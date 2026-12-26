"""K14.3d (C2d): film końcowy V3 — plansze pochodzenia, ujęcia z kilku kątów, teksty po angielsku, zastrzeżenia A1–A4 (spec.
raporty/K14_3d_specyfikacja.md; C2c: raporty/K14_3c_specyfikacja.md z uzupełnieniem 1). Moduł zmieniony w miejscu (precedens
K14.2 → K14.2b): prefiks run_id K14.3c.

Polecenie: python -X utf8 -m arcflash.k14_3c [--konfiguracja inputs/przypadki/V3-DEMO/film_C2d.json] [--dev] [--test] [--tylko-film]
Wyjście runs/K14.3c-<czas>-<kod[:8]>/: film/arc_flash_{combined,temperature,pressure}.mp4, klatki/<film>/<ujęcie>/, render/,
plansze/ (plansza_1–4.png, liczby_plansz.json, teksty_plansz.json, krzywe_plansz.csv), eksport/ (przekroj_*.vtu, przekroj.pvd,
scena.pvsm), indeks_klatek.csv, kursory.csv, wykresy_dane.csv, zastrzezenia.json, teksty_figur.json, manifest_wejsc.json,
results.json, X/ (przypadki błędne), tech_T48/ (T48-P). Bez solvera.

Kontrole K0–K19 i reguły S1–S16: spec. K14.3d §5–§7 (znaczniki [Sk]/[Kk] w kodzie). Kontrole K1–K12 i skale S1 z arcflash/k14_3b.py
(odebrany C2b, bez zmian; import). Widoki: pv_k14_3c.py (jeden proces pvbatch w WSL dla wszystkich chwil i ujęć).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import datetime as dt
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import k14_3a as A
from . import k14_3b as B
from .k00 import ROOT, code_hash, env_versions

SPEC_REL = "raporty/K14_3d_specyfikacja.md"
KONF_REL = "inputs/przypadki/V3-DEMO/film_C2d.json"
TEKSTY_REL = "inputs/przypadki/V3-DEMO/teksty_EN_C2d.json"
INCREMENT = "K14.3d (C2d) film końcowy V3"
WSL_BAZA = "k14_3c_scena"
KLUCZE = ("przypadek", "zrodlo_pol", "t_od_s", "t_do_s", "krok_s", "klatek_na_chwile", "fps", "rozdzielczosc", "kamery", "ujecia",
          "skale", "plansze_poczatkowe_s", "filmy", "kodek")
FILMY = ("combined", "temperature", "pressure")
UJECIA = ("przekroj", "ukos", "gora")
N_PLANSZ = 4
Z_PRZEKROJU = 1.143      # [S13] przekrój poziomy: wysokość środka strefy łuku (cfd_B3.json strefa_zrodla.srodek_m[2]; sprawdzane)
PLIK_FILMU = {"combined": "arc_flash_combined.mp4", "temperature": "arc_flash_temperature.mp4", "pressure": "arc_flash_pressure.mp4"}
WIDOKI_UJECIA = {("combined", "przekroj"): ("T", "dp", "U"), ("combined", "ukos"): ("T_ukos", "dp_ukos"),
                 ("combined", "gora"): ("T_gora", "dp_gora"), ("temperature", "przekroj"): ("T_duzy",),
                 ("temperature", "ukos"): ("T_ukos",), ("temperature", "gora"): ("T_gora",), ("pressure", "przekroj"): ("dp_duzy",),
                 ("pressure", "ukos"): ("dp_ukos",), ("pressure", "gora"): ("dp_gora",)}
POLSKIE_LITERY = set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")
POLSKIE_RDZENIE = ("_luk", "_wyl", "otoczeni", "przedzia", "klap", "sond", "brak ", "zapis", "chwil", "skal", "poza ", "ugięci", "ugieci",
                   "średni", "sredni", "źródł", "zrodl", "nowy ", "oraz", "wykres", "ciśnieni", "cisnieni", "pole ", "pola ")   # [K10] spec. §7
RE_LICZBA = re.compile(r"\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?")   # [K10 b] spec. §6
STATUSY_SUFIKS_PL = "(K15.5b; T09 sond V3 BLOCKED, D-V3-T09 v1; znany FAIL K15.3b, wiersze 158–159)"   # tekst C2c (odebrany)
# [K9] źródła plansz (spec. §3): ścieżka → SHA-256; runs/... względem korzenia przebiegów, reszta względem ROOT
ZRODLA_PLANSZ = {
    "runs/K07.2-20261213T211533-0b1d495d/results.json": "876f5620e7990f25915bf36e08c06ee8912e9996ef00221f23478adeddda4171",
    "runs/K07.2-20261213T211533-0b1d495d/cal/kandydaci/cal-C005-20261213T213004363493-470361fc-b6e0/seria_S5.csv":
        "8e97b1936d12f3a452c30d4157534b66cb56c8cbdba4696a81e98994ed2ec895",
    "runs/K01.8-20261211T100406-61b5eb1b/kanaly/LI-E1-dp14-calc_A.csv": "5585950959aaf12119612148700358fc3d61e96ea9feeadef63d0d30cb18526a",
    "runs/K08.1-20261213T225537-035d5a14/results.json": "4ab88660b95a0552eb99b1176b332532c04abff982cd476ff8c2ca7ec0c611f9",
    "runs/K08.4-20261214T183129-aa3cd982/results.json": "736a85b8c5fcfa5d2ab5c4acb5fc65356c26c3668567e6bd56eab01c26b72c0b",
    "runs/K08.4-20261214T183129-aa3cd982/kanaly/TANAKA-E3-dPRE_A.csv": "62756e002119b6bb36f38fe801cfad24df1488dbaeb98448dca0163df758fea8",
    "runs/K08.4p-20261214T170758-1889b731/seria_S_E3.csv": "bf00870c2fcf8aca1be9ab1ae475079a51fdc91dd0086588f697931e545dccde",
    "runs/K08.3d-20261214T103458-fac60042/results.json": "a037561b6918a202820af4b9fbeda1177c49994c7d940f4360a1f666fed66697",
    "inputs/przypadki/V3-DEMO/cfd_B3.json": "38712c986e702953eeb1abbfdf806398f5053dd96b6493babc9e7929c0adbd55",
    "zrodla/karty_V3/DEMO-V3.json": "1871fb9ac7022200ae0dd7dbbc0ef18c17ab4fdb239161cd79631454aa022de7",
    "inputs/S08/NIST.TN.2188.pdf": "a7f04b4ddead132c3bd58f8d9ecb7feecb9fc2896a51b146b4dfb2bbc93fefae",
    "raporty/K15_3b_problem_portu/eH_kierunek.json": "fbdbd98c740fba645f6b07cf68c4955f31f1e31b41b53c028b445868055f71a5",
    "runs/K15.4a-20261216T114509-f732f38d/results.json": "267c59c85247178bee9942975aa9f9e3f8f50cb2ad0a013d36a0e0b3a7ed54ab",
    "raporty/K14_3c_pochodzenie/wiarygodnosc_V3_synteza.md": "cad50eedea3ceb75c471f504d1bb8e26d5a2a1f2d04ba7dd87d9f98d36860f73",
}
PRZEBIEGI_PLANSZ = tuple(sorted({p.split("/")[1] for p in ZRODLA_PLANSZ if p.startswith("runs/")}))
A1_PROG_MS = 100.0       # [S15] próg |U| A1 [m/s] — ustalony przed odczytem (spec. §5)
A1_WARSTWA_M = 0.10      # [S15] warstwa pod otworem klapy [m]
A1_NAD_M = 0.30          # [S15] strefa nad klapą [m]
FUNKCJE_PP = ["przedzial_luku_sr", "przedzial_wylacznika_sr", "otoczenie_sr", "panel", "przedzial_luku_max",
              "przedzial_wylacznika_max", "otoczenie_max"]
PSNR_MIN = 30.0          # [K15] dB (pomiar przed spec.: 37,0 dB przy crf 16 na klatce C2b)
TOL_SKALI = 1e-9         # [K16]
TOL_T = 1e-9
PAS = 30                 # [S9] pas napisu tempa u dołu klatki [px]
W_PX, H_PX = 1920, 1080
KONF_TEST = {"t_od_s": 0.049, "t_do_s": 0.051, "plansze_poczatkowe_s": 0.2}        # test P (świeży przebieg, wszystkie ujęcia)
KONF_X = {"t_od_s": 0.049, "t_do_s": 0.051, "plansze_poczatkowe_s": 0.0, "filmy": ["combined"], "ujecia": {"combined": ["przekroj"]}}
_DUZY = {"czcionka": 22, "grubosc_paska": 26}
WIDOKI = [{"nazwa": "T", "pole": "T", "skala": "T", "paleta": "Turbo", "log": True, "ponizej": True, "plik": "widok_T.png",
           "kolor_opisu": [1.0, 1.0, 1.0], "rozmiar": [640, 600], "kamera": "przekroj"},
          {"nazwa": "dp", "pole": "dp_kPa", "skala": "dp_kPa", "paleta": "Cool to Warm", "log": False, "ponizej": True,
           "plik": "widok_dp.png", "kolor_opisu": [0.0, 0.0, 0.0], "rozmiar": [640, 600], "kamera": "przekroj"},
          {"nazwa": "U", "pole": "magU", "skala": "U", "paleta": "Viridis", "log": False, "ponizej": False, "plik": "widok_U.png",
           "kolor_opisu": [1.0, 1.0, 1.0], "wektory": True, "rozmiar": [640, 600], "kamera": "przekroj"},
          {"nazwa": "T_duzy", "pole": "T", "skala": "T", "paleta": "Turbo", "log": True, "ponizej": True, "plik": "widok_T_duzy.png",
           "kolor_opisu": [1.0, 1.0, 1.0], "rozmiar": [960, 900], "kamera": "przekroj", **_DUZY},
          {"nazwa": "dp_duzy", "pole": "dp_kPa", "skala": "dp_kPa", "paleta": "Cool to Warm", "log": False, "ponizej": True,
           "plik": "widok_dp_duzy.png", "kolor_opisu": [0.0, 0.0, 0.0], "rozmiar": [960, 900], "kamera": "przekroj", **_DUZY},
          {"nazwa": "T_ukos", "pole": "T", "skala": "T", "paleta": "Turbo", "log": True, "ponizej": True, "plik": "widok_T_ukos.png",
           "kolor_opisu": [0.0, 0.0, 0.0], "rozmiar": [960, 600], "kamera": "ukos", **_DUZY},
          {"nazwa": "dp_ukos", "pole": "dp_kPa", "skala": "dp_kPa", "paleta": "Cool to Warm", "log": False, "ponizej": True,
           "plik": "widok_dp_ukos.png", "kolor_opisu": [0.0, 0.0, 0.0], "rozmiar": [960, 600], "kamera": "ukos", **_DUZY},
          {"nazwa": "T_gora", "pole": "T", "skala": "T", "paleta": "Turbo", "log": True, "ponizej": True, "plik": "widok_T_gora.png",
           "kolor_opisu": [0.0, 0.0, 0.0], "rozmiar": [960, 600], "kamera": "gora", **_DUZY},
          {"nazwa": "dp_gora", "pole": "dp_kPa", "skala": "dp_kPa", "paleta": "Cool to Warm", "log": False, "ponizej": True,
           "plik": "widok_dp_gora.png", "kolor_opisu": [0.0, 0.0, 0.0], "rozmiar": [960, 600], "kamera": "gora", **_DUZY}]
T17_KONTROLE = ["K1", "K2", "K3", "K4", "K5", "K5b", "K6", "K7", "K8", "K10", "K11", "K12", "K16", "K17", "K18"]    # spec. K14.3d §8
T48_KONTROLE = ["K1", "K2", "K3", "K4", "K5", "K6", "K9", "K11", "K13", "K14", "K15", "K19", "X", "T48_P"]          # spec. K14.3d §8
REF_BOX = ("pominięty z powodem (F5): potok C2c/C2d wymaga śladu klatki_pol.csv, indeksu K14.2, klapy, panelu FEA i karty DEMO-V3; "
           "REF-BOX nie ma klapy, panelu ani indeksu, więc nie wychodzi z tego samego polecenia drugą konfiguracją (nowy potok; "
           "D01 v1: niekonieczne do celu)")


class K143cError(RuntimeError):
    def __init__(self, kod, msg, kody=None):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod
        self.kody = sorted(set(kody or [kod]))


def _J(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _k(kod, kontrola, msg) -> dict:
    return {"kod": kod, "kontrola": kontrola, "komunikat": msg}


def _ms(t: float) -> str:
    """[S7] [S14] liczba z danych w ms, kropka dziesiętna (napisy po angielsku)."""
    return f"{t * 1e3:.1f}"


_TAB = {"plik": None, "dane": None}


def tab() -> dict:
    """[S14] tabela „tekst angielski ↔ źródło” (spec. §6); plik podmieniany tylko w przypadkach X21/X22 (`tabela_tekstow`)."""
    p = Path(_TAB["plik"] or ROOT / TEKSTY_REL)
    if _TAB["dane"] is None or _TAB["dane"][0] != (str(p), p.stat().st_mtime_ns):
        _TAB["dane"] = ((str(p), p.stat().st_mtime_ns), _J(p))
    return _TAB["dane"][1]


@contextlib.contextmanager
def tabela_tekstow(p: Path | None):
    """Podmiana pliku tabeli tekstów na czas przypadku X (kopia z mutacją)."""
    stary = _TAB["plik"]
    _TAB["plik"] = p
    try:
        yield
    finally:
        _TAB["plik"] = stary


def S_(_klucz: str, **kw) -> str:
    """[S14] szablon tabeli wypełniony liczbami z danych."""
    return tab()["szablony"][_klucz].format(**kw)


def nazwa_en(grupa: str, n: str) -> str:
    """[S14] nazwa angielska identyfikatora (sonda, seria, wariant statusu, napis geometrii, ujęcie); brak → E_ETYKIETA."""
    m = tab()["nazwy"][grupa]
    if n not in m:
        raise K143cError("E_ETYKIETA", f"brak tłumaczenia „{n}” w tabeli tekstów ({grupa})")
    return m[n]


def ffmpeg_exe() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


# ======================= konfiguracja i plan klatek [K0] [K13] [S9] [S10] =======================
def konfiguracja(sciezka: Path, nadpis: dict | None = None, usun: tuple = ()) -> dict:
    """[K0] klucze wymagane (brak → E_KONFIG z nazwą klucza)."""
    cfg = _J(sciezka)
    cfg.update(copy.deepcopy(nadpis or {}))
    for k in usun:
        cfg.pop(k, None)
    for k in KLUCZE:
        if k not in cfg:
            raise K143cError("E_KONFIG", f"brak klucza „{k}” w konfiguracji {Path(sciezka).name}")
    for f in cfg["filmy"]:   # [K0] ujęcia filmu ∈ UJECIA, każde z kamerą
        if f not in cfg["ujecia"] or not cfg["ujecia"][f]:
            raise K143cError("E_KONFIG", f"brak klucza „ujecia.{f}” w konfiguracji")
        for u in cfg["ujecia"][f]:
            if u not in UJECIA:
                raise K143cError("E_KONFIG", f"ujęcie „{u}” spoza {UJECIA}")
            if u not in cfg["kamery"]:
                raise K143cError("E_KONFIG", f"brak klucza „kamery.{u}” w konfiguracji")
            for k in ("pozycja", "cel", "gora", "skala"):
                if k not in cfg["kamery"][u]:
                    raise K143cError("E_KONFIG", f"brak klucza „kamery.{u}.{k}” w konfiguracji")
    if "przekroj" not in cfg["kamery"]:
        raise K143cError("E_KONFIG", "brak klucza „kamery.przekroj” w konfiguracji")
    for k in ("crf", "preset", "threads"):
        if k not in cfg["kodek"]:
            raise K143cError("E_KONFIG", f"brak klucza „kodek.{k}” w konfiguracji")
    if not set(cfg["filmy"]) <= set(FILMY):
        raise K143cError("E_KONFIG", f"nieznany film w {cfg['filmy']}")
    if list(cfg["rozdzielczosc"]) != [W_PX, H_PX]:
        raise K143cError("E_KONFIG", f"rozdzielczość {cfg['rozdzielczosc']} ≠ {W_PX}×{H_PX}")
    if int(cfg["klatek_na_chwile"]) < 1 or int(cfg["fps"]) < 1:
        raise K143cError("E_KONFIG", "klatek_na_chwile i fps muszą być ≥ 1")
    return cfg


def plan_klatek(cfg: dict, slad: list[dict]) -> dict:
    """[K0] krok = całkowita wielokrotność odstępu śladu, granice = chwile śladu (interpolacja zabroniona); [S10] chwila siatki bez
    wiersza śladu = luka (ramka BRAK ZAPISU, bez skoku)."""
    ts = sorted(float(r["t_s"]) for r in slad)
    dt_z = float(np.min(np.diff(ts)))
    po_t = {round(float(r["t_s"]) * 1e9): r for r in slad}

    def wiersz(t):
        return po_t.get(round(t * 1e9))

    if "chwile_s" in cfg:   # lista jawna (T48-P: 0, 10, 30 ms)
        siatka = [float(x) for x in cfg["chwile_s"]]
    else:
        m = float(cfg["krok_s"]) / dt_z
        if abs(m - round(m)) > 1e-6 or round(m) < 1:
            raise K143cError("E_KONFIG", f"krok {cfg['krok_s']} s nie jest całkowitą wielokrotnością zapisu pól {dt_z:g} s "
                                         "(interpolacja w czasie zabroniona)")
        for k in ("t_od_s", "t_do_s"):
            if not any(abs(float(cfg[k]) - x) <= TOL_T for x in ts):
                raise K143cError("E_KONFIG", f"{k} = {cfg[k]} nie jest chwilą śladu (interpolacja zabroniona)")
        q = (float(cfg["t_do_s"]) - float(cfg["t_od_s"])) / float(cfg["krok_s"])
        n = int(round(q))
        if abs(q - n) > 1e-6 or n < 0:   # t_do na siatce kroku (recenzja KONTROLE-8)
            raise K143cError("E_KONFIG", f"t_do_s − t_od_s nie jest wielokrotnością krok_s ({q:g} kroków)")
        siatka = [float(cfg["t_od_s"]) + j * float(cfg["krok_s"]) for j in range(n + 1)]
    chwile = []
    for j, t in enumerate(siatka):
        w = wiersz(t)
        tt = float(w["t_s"]) if w else t
        chwile.append({"j": j, "t": tt, "chwila": w["chwila"] if w else None, "katalog": f"c{round(tt * 1e6):06d}",
                       "luka": w is None})
    return {"dt_z": dt_z, "chwile": chwile}


def napis_tempa(k_f: int, fps: int, dt_z: float) -> str:
    """[S9] [S14] stały napis tempa (relacja czasu fizycznego i odtwarzania), szablon tabeli."""
    return S_("tempo", dt_ms=f"{dt_z * 1e3:g}", kf=k_f, sek=f"{k_f / fps:.3f}", N=f"{k_f / (fps * dt_z):.1f}")


def napis_klatki(rodzaj: str, t: float, i: int, k_f: int, tempo: str, plansza: dict | None = None) -> str:
    """[S9] [S10] [S12′] napis pasa: nowy zapis / bez nowego zapisu / brak zapisu / plansza (szablony tabeli)."""
    if rodzaj == "plansza":   # [S12′] plansza początkowa: numer, tytuł, plik i SHA
        return f"{S_('klatka_plansza', **plansza)} | {tempo}"
    if rodzaj == "luka":
        s = S_("klatka_luka", t_ms=_ms(t), i=i, kf=k_f)
    elif i == 1:
        s = S_("klatka_nowa", kf=k_f)
    else:
        s = S_("klatka_powt", t_ms=_ms(t), i=i, kf=k_f)
    return f"{s} | {tempo}"


def opis_planszy(k: int, sha_plansz: dict) -> dict:
    """[S12′] pola napisu klatki planszy k (1…N_PLANSZ)."""
    return {"k": k, "n": N_PLANSZ, "tytul": tab()["plansze"]["tytuly"][k - 1], "plik": f"plansza_{k}.png",
            "sha16": sha_plansz.get(k, "?" * 16)[:16]}


def wiersze_indeksu(cfg: dict, plan: dict, filmy: list[str], tempo_kf_napis: int | None = None,
                    sha_plansz: dict | None = None) -> list[dict]:
    """Wiersze indeksu klatek wideo każdego filmu (przed renderem; SHA uzupełniane po składzie): [S12′] plansze na początku filmu
    combined, potem [S13] ujęcia filmu w kolejności konfiguracji, w każdym ujęciu wszystkie chwile planu."""
    sha_plansz = sha_plansz or {}
    k_f, fps = int(cfg["klatek_na_chwile"]), int(cfg["fps"])
    tempo = napis_tempa(tempo_kf_napis or k_f, fps, plan["dt_z"])
    out = []
    for f in filmy:
        nr = 0
        n_p = int(round(float(cfg["plansze_poczatkowe_s"]) * fps)) if f == "combined" else 0
        for pi in range(N_PLANSZ if n_p > 0 else 0):
            for i in range(1, n_p + 1):
                out.append({"film": f, "nr": nr, "ujecie": "", "j": pi - N_PLANSZ, "chwila": "", "t_s": float("nan"),
                            "rodzaj": "plansza", "i_w_chwili": i, "k_f": n_p, "nowy_zapis": 0,
                            "napis": napis_klatki("plansza", 0.0, i, n_p, tempo, opis_planszy(pi + 1, sha_plansz)),
                            "katalog": f"plansza_{pi + 1}"})
                nr += 1
        for u in cfg["ujecia"][f]:
            for ch in plan["chwile"]:
                for i in range(1, k_f + 1):
                    rodz = "luka" if ch["luka"] else "pola"
                    out.append({"film": f, "nr": nr, "ujecie": u, "j": ch["j"], "chwila": ch["chwila"] or "", "t_s": ch["t"],
                                "rodzaj": rodz, "i_w_chwili": i, "k_f": k_f, "nowy_zapis": int(i == 1 and rodz == "pola"),
                                "napis": napis_klatki(rodz, ch["t"], i, k_f, tempo), "katalog": ch["katalog"]})
                    nr += 1
    return out


def kontrola_sekwencji(wiersze: list[dict], cfg: dict, plan: dict, filmy: list[str], sha_plansz: dict | None = None) -> dict:
    """[K13] liczba klatek (plansze + ujęcia × chwile × k_f), plansze na początku combined, ujęcia w kolejności konfiguracji, w każdym
    ujęciu każda chwila w k_f kolejnych klatkach, t rosnące, bez pominięć, pierwsza chwila = t_od, 0 klatek interpolowanych,
    „nowy zapis” tylko na 1. klatce chwili, napis = szablon S9 z faktycznym k_f."""
    k_f, fps = int(cfg["klatek_na_chwile"]), int(cfg["fps"])
    tempo = napis_tempa(k_f, fps, plan["dt_z"])
    n_ch = len(plan["chwile"])
    bl, n = [], {}
    sz = tab()["szablony"]
    for f in filmy:
        W = [w for w in wiersze if w["film"] == f]
        n[f] = len(W)
        uj = list(cfg["ujecia"][f])
        n_p = int(round(float(cfg["plansze_poczatkowe_s"]) * fps)) if f == "combined" else 0
        n_pl = N_PLANSZ * n_p if n_p > 0 else 0
        ocz = n_pl + len(uj) * n_ch * k_f
        if len(W) != ocz or [w["nr"] for w in W] != list(range(len(W))):
            bl.append(_k("E_SEKWENCJA", f, f"{f}: {len(W)} klatek (oczekiwane {ocz}) albo numeracja nieciągła"))
            continue
        pl_ = W[:n_pl]
        if any(w["rodzaj"] != "plansza" for w in pl_) or [w["katalog"] for w in pl_] != \
                [f"plansza_{k}" for k in range(1, N_PLANSZ + 1) for _ in range(n_p)] or any(w["rodzaj"] == "plansza" for w in W[n_pl:]):
            bl.append(_k("E_SEKWENCJA", f, f"{f}: plansze nie zajmują początku filmu w kolejności 1…{N_PLANSZ}"))
        else:   # [S12′] napis klatki planszy: funkcja i literały szablonu (recenzja SPEC-1/P3)
            tyt = tab()["plansze"]["tytuly"]
            pocz = sz["klatka_plansza"].split("{")[0]
            for w in pl_:
                k = int(w["katalog"].split("_")[1])
                if w["napis"] != napis_klatki("plansza", 0.0, w["i_w_chwili"], n_p, tempo, opis_planszy(k, sha_plansz or {})) \
                        or not (w["napis"].startswith(pocz) and f"{k}/{N_PLANSZ}: {tyt[k - 1]};" in w["napis"]
                                and w["napis"].endswith(" | " + tempo)) \
                        or w["nowy_zapis"] != 0 or w["k_f"] != n_p:
                    bl.append(_k("E_ETYKIETA", f, f"{f}: klatka {w['nr']} planszy {k}: napis „{w['napis'][:60]}…” ≠ reguła S12′"))
            if [w["i_w_chwili"] for w in pl_] != [i for _ in range(N_PLANSZ) for i in range(1, n_p + 1)]:
                bl.append(_k("E_SEKWENCJA", f, f"{f}: numeracja klatek w planszach ≠ 1…{n_p}"))
        for si, u in enumerate(uj):
            pola = W[n_pl + si * n_ch * k_f:n_pl + (si + 1) * n_ch * k_f]
            if any(w["ujecie"] != u for w in pola):
                bl.append(_k("E_SEKWENCJA", f, f"{f}: ujęcie {si + 1} ≠ {u} (kolejność konfiguracji)"))
                continue
            for j in range(n_ch):
                g = pola[j * k_f:(j + 1) * k_f]
                ch = plan["chwile"][j]
                if [w["j"] for w in g] != [j] * k_f or [w["i_w_chwili"] for w in g] != list(range(1, k_f + 1)):
                    bl.append(_k("E_SEKWENCJA", f, f"{f}/{u}: chwila j = {j} nie zajmuje {k_f} kolejnych klatek"))
                    break
                if any(abs(w["t_s"] - ch["t"]) > TOL_T for w in g):
                    bl.append(_k("E_SEKWENCJA", f, f"{f}/{u}: t klatek chwili j = {j} ≠ {ch['t']}"))
                    break
                for w in g:
                    if w["rodzaj"] == "pola" and (w["chwila"] != ch["chwila"] or ch["luka"]):
                        bl.append(_k("E_SEKWENCJA", f, f"{f}/{u}: klatka {w['nr']} bez chwili śladu (interpolacja?)"))
                    if w["nowy_zapis"] != int(w["i_w_chwili"] == 1 and w["rodzaj"] == "pola"):
                        bl.append(_k("E_ETYKIETA", f, f"{f}/{u}: klatka {w['nr']}: znacznik „nowy zapis” niezgodny z regułą S9"))
                    if w["napis"] != napis_klatki(w["rodzaj"], w["t_s"], w["i_w_chwili"], k_f, tempo):
                        bl.append(_k("E_ETYKIETA", f, f"{f}/{u}: klatka {w['nr']}: napis „{w['napis'][:60]}…” ≠ reguła S9"))
                for w in g:   # napis wobec literałów szablonów §6 (niezależnie od napis_klatki — recenzja XMUT-4)
                    szab = sz["klatka_luka"] if w["rodzaj"] == "luka" else sz["klatka_nowa"] if w["i_w_chwili"] == 1 else sz["klatka_powt"]
                    pocz = szab.split("{")[0]
                    if not (w["napis"].startswith(pocz) and f"frame {w['i_w_chwili']}/{k_f})" in w["napis"]
                            and w["napis"].endswith(" | " + tempo)):
                        bl.append(_k("E_ETYKIETA", f, f"{f}/{u}: klatka {w['nr']}: napis „{w['napis'][:60]}…” ≠ literał szablonu §6"))
            ts = [w["t_s"] for w in pola]
            if ts != sorted(ts):
                bl.append(_k("E_SEKWENCJA", f, f"{f}/{u}: t nierosnące"))
            # chwile wobec konfiguracji, niezależnie od planu: liczba, krok, pierwsza i ostatnia (żadna chwila pominięta — XMUT-4)
            if "chwile_s" in cfg:
                t_ocz = [float(x) for x in cfg["chwile_s"]]
            else:
                n_ocz = int(round((float(cfg["t_do_s"]) - float(cfg["t_od_s"])) / float(cfg["krok_s"]))) + 1
                t_ocz = [float(cfg["t_od_s"]) + j * float(cfg["krok_s"]) for j in range(n_ocz)]
            t_ch = [pola[j * k_f]["t_s"] for j in range(len(pola) // k_f)]
            if len(t_ch) != len(t_ocz) or any(abs(a - b) > TOL_T for a, b in zip(t_ch, t_ocz)):
                bl.append(_k("E_SEKWENCJA", f, f"{f}/{u}: {len(t_ch)} chwil ≠ {len(t_ocz)} z konfiguracji (pominięta chwila albo zły krok)"))
            if "chwile_s" not in cfg and (not pola or abs(pola[0]["t_s"] - float(cfg["t_od_s"])) > TOL_T):
                bl.append(_k("E_SEKWENCJA", f, f"{f}/{u}: pierwsza chwila ≠ t_od"))
    return {"n_klatek": n, "bledy": bl[:50], "n_bledow": len(bl)}


# ======================= pamięć odczytu postProcessing (jeden przebieg archiwum na przebieg) =======================
@contextlib.contextmanager
def pamiec_pp():
    """Podstawienie k14_3b.postprocessing na czas przebiegu: archiwum czytane raz (zbiór FUNKCJE_PP), wynik identyczny."""
    org = B.postprocessing
    pam = {}

    def pp(case, funkcje):
        k = str(Path(case).resolve())
        if k not in pam or not set(funkcje) <= set(pam[k]):
            pam[k] = org(case, sorted(set(FUNKCJE_PP) | set(funkcje) | set(pam.get(k, {}))))
        return {f: pam[k][f] for f in funkcje}

    B.postprocessing = pp
    try:
        yield org
    finally:
        B.postprocessing = org


# ======================= geometria sceny (jak k14_3b.render_3d) =======================
def geometria_sceny(demo: dict, cfdk: dict) -> dict:
    """Obrysy, napisy i sondy — wartości z karty DEMO-V3 i cfd_B3 (jak k14_3b.render_3d); [S13] obrysy z listą ujęć, napisy ujęć
    przekroj (y, z) i gora (x, y), sondy przekroju (rzut na x = 0,4572 m) i 3D (położenie z karty); [S14] teksty z tabeli."""
    X = B.PRZEKROJ_X
    S, S3 = [], []
    for n, s in demo["pola"]["sondy"]["wartosc"].items():
        p = s["punkt_m"] if isinstance(s, dict) else s
        nazwa_en("sondy", n)   # pełna nazwa musi istnieć w tabeli (legenda wykresu p)
        kr = nazwa_en("sondy_krotko", n)
        opis = f"{kr} (x = {p[0]:.3f} m)" if abs(p[0] - X) > 0.01 else kr   # przekrój: nazwa krótka (pełna w legendzie wykresu p)
        S.append({"nazwa": n, "punkt_m": [X + 0.05, p[1], p[2]], "opis": opis, "przesuniecie_opisu_m": B.OPISY_SOND.get(n, [0.05, 0.1]),
                  "poza_kadrem": not (-1.0 <= p[1] <= 3.0 and 0.0 <= p[2] <= 3.0)})
        if p[2] <= 3.0:   # 3D: sondy w obudowie (S4 nad dachem poza kadrem)
            S3.append({"nazwa": n, "punkt_3d_m": [max(p[0], 0.02), min(p[1], 2.0193 - 0.02), p[2]], "opis": kr})   # krótko: pełna nazwa w legendzie
    poza = [s["nazwa"] for s in S if s["poza_kadrem"]]
    S = [s for s in S if not s["poza_kadrem"]]
    g = demo["pola"]
    ob = g["geometria.zewnetrzne_m"]["wartosc"]
    py = g["przedzialy"]["wartosc"]["przegroda_y_m"]
    ot = g["otwor_przegrody"]["wartosc"]
    pn = g["panel"]["wartosc"]
    sz = cfdk["strefa_zrodla"]
    if abs(sz["srodek_m"][2] - Z_PRZEKROJU) > 1e-9:   # [S13] przekrój z = wysokość środka strefy łuku
        raise K143cError("E_KONFIG", f"Z_PRZEKROJU {Z_PRZEKROJU} ≠ strefa_zrodla.srodek_m[2] {sz['srodek_m'][2]}")
    xm = X + 0.02
    zb = [sz["srodek_m"][i] + d * sz["bok_m"] / 2 for i in range(3) for d in (-1, 1)]
    o_xz = [ot["srodek_xz_m"][0] - ot["bok_m"] / 2, ot["srodek_xz_m"][0] + ot["bok_m"] / 2,
            ot["srodek_xz_m"][1] - ot["bok_m"] / 2, ot["srodek_xz_m"][1] + ot["bok_m"] / 2]
    P, U3, G = ["przekroj"], ["ukos"], ["gora"]
    obrysy = [{"typ": "box", "bbox": [0.0, ob[0], 0.0, ob[1], 0.0, ob[2]], "kolor": [0, 0, 0], "szer": 2.5, "kamery": P + U3 + G},
              {"typ": "linia", "p1": [xm, py, 0.0], "p2": [xm, py, ob[2]], "kolor": [0.35, 0.35, 0.35], "szer": 2.0, "kamery": P},
              {"typ": "linia", "p1": [xm + 0.01, py, o_xz[2]], "p2": [xm + 0.01, py, o_xz[3]], "kolor": [1.0, 0.55, 0.0], "szer": 6.0,
               "kamery": P},
              {"typ": "box", "bbox": zb, "kolor": [1.0, 0.55, 0.0], "szer": 1.5, "kamery": P + U3 + G},
              {"typ": "linia", "p1": [xm, pn["y_m"], pn["z_od_m"]], "p2": [xm, pn["y_m"], pn["z_do_m"]], "kolor": [0.1, 0.3, 1.0],
               "szer": 2.0, "kamery": P},
              # [S13] ujęcia ukos i gora: przegroda (prostokąt y = przegroda) i otwór (kwadrat) jako obrysy 3D
              {"typ": "box", "bbox": [0.0, ob[0], py, py, 0.0, ob[2]], "kolor": [0.35, 0.35, 0.35], "szer": 2.0, "kamery": U3 + G},
              {"typ": "box", "bbox": [o_xz[0], o_xz[1], py, py, o_xz[2], o_xz[3]], "kolor": [1.0, 0.55, 0.0], "szer": 5.0,
               "kamery": U3 + G}]
    ng = lambda t: nazwa_en("napisy_geometrii", t)
    napisy = {"przekroj": [{"tekst": ng("otoczenie (domena CFD)"), "pos": [xm, -0.9, 2.75]},
                           {"tekst": ng("poza domeną CFD"), "pos": [xm, -0.95, 1.2], "kolor": [0.4, 0.4, 0.4]},
                           {"tekst": ng("poza domeną CFD"), "pos": [xm, 2.15, 0.25], "kolor": [0.4, 0.4, 0.4]},
                           {"tekst": ng("wyłącznik"), "pos": [xm, 0.05, 0.12]}, {"tekst": ng("przedział łuku"), "pos": [xm, 1.05, 0.12]},
                           {"tekst": ng("strefa łuku"), "pos": [xm, sz["srodek_m"][1] - 0.24, sz["srodek_m"][2] - 0.33],
                            "kolor": [1.0, 0.45, 0.0]},
                           {"tekst": ng("otwór"), "pos": [xm, py + 0.03, ot["srodek_xz_m"][1] + 0.2], "kolor": [1.0, 0.45, 0.0]},
                           {"tekst": ng("klapa"), "pos": [xm, 1.3, 2.36], "kolor": [0.0, 0.5, 0.0]},
                           {"tekst": ng(f"panel (ugięcie ×{B.POWIEKSZENIE_U:g})"), "pos": [xm, 2.06, 0.5], "kolor": [0.75, 0.0, 0.75]}],
              # ujęcie gora: pos = (x, y, z) w przekroju z; rzut (y poziomo, x w dół)
              "gora": [{"tekst": ng("wyłącznik"), "pos": [ob[0] - 0.12, 0.04, Z_PRZEKROJU]},
                       {"tekst": ng("przedział łuku"), "pos": [ob[0] - 0.12, py + 0.04, Z_PRZEKROJU]},
                       {"tekst": ng("strefa łuku"), "pos": [zb[0] - 0.02, zb[2], Z_PRZEKROJU], "kolor": [1.0, 0.45, 0.0]},
                       {"tekst": ng("otwór"), "pos": [o_xz[1] + 0.07, py - 0.2, Z_PRZEKROJU], "kolor": [1.0, 0.45, 0.0]},
                       {"tekst": ng("klapa (nad przekrojem)"), "pos": [ob[0] + 0.05, 0.75, Z_PRZEKROJU], "kolor": [0.0, 0.5, 0.0]},
                       {"tekst": ng(f"panel (ugięcie ×{B.POWIEKSZENIE_U:g})"), "pos": [ob[0] + 0.05, 1.45, Z_PRZEKROJU],
                        "kolor": [0.75, 0.0, 0.75]}]}
    return {"obrysy": obrysy, "napisy": napisy, "sondy": S, "sondy_3d": S3, "sondy_poza_kadrem": poza}


def rzut(kam: dict, rozmiar, y: float, z: float) -> tuple[float, float]:
    """Piksel obrazu widoku (rozmiar w px) dla punktu (y, z) przekroju: kamera równoległa wzdłuż −x (jak k14_3b.rzut)."""
    wpx, hpx = rozmiar
    s = kam["skala_rownolegla"]
    return wpx / 2 + (y - kam["cel"][1]) * (hpx / 2) / s, hpx / 2 - (z - kam["cel"][2]) * (hpx / 2) / s


def rzut_gora(kam: dict, rozmiar, x: float, y: float) -> tuple[float, float]:
    """[S16] piksel widoku z góry dla punktu (x, y): kamera równoległa wzdłuż −z, góra obrazu = −x (y poziomo jak w przekroju)."""
    wpx, hpx = rozmiar
    s = kam["skala"]
    return wpx / 2 + (y - kam["cel"][1]) * (hpx / 2) / s, hpx / 2 + (x - kam["cel"][0]) * (hpx / 2) / s


def plan_renderu(ch: dict, th_deg: float, demo: dict, L: float, pc: list[dict], k154a: Path, pvd_fea: dict, powiekszenie: float,
                 theta_stopnie: bool, blok_fea: bool) -> dict:
    """[S3] [K6] klapa z karty pod θ(t) tej chwili (radiany; X7: stopnie); [S6] [K12] VTU panelu K15.4a w t tej chwili (t = 0: brak)."""
    th_rys = th_deg if theta_stopnie else math.radians(th_deg)
    vtu = [r["plik_vtu"] for r in pc if abs(float(r["t_s"]) - ch["t"]) <= TOL_T]
    return {"chwila": ch["chwila"], "t": ch["t"], "katalog": ch["katalog"], "klapa": B.klapa_punkty(th_rys, demo, L),
            "panel": ({"vtu": B.wsl_path(k154a / "scena" / vtu[0]), "pole_u": "U", "skala": powiekszenie,
                       "punkt_odczytu": pvd_fea["punkt_odczytu"]["xyz_m"]} if vtu and not blok_fea else None)}


def kursory_csv(path: Path, narysowane: dict, dane: dict) -> int:
    """[K11] kursory.csv: dla filmu, chwili i serii — wartość kursora chwili i kursor narysowany (x linii, y punktu)."""
    n = 0
    with open(path, "w", encoding="utf-8", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["film", "ujecie", "chwila", "t_s", "seria", "kursor", "kursor_narysowany_x_ms", "kursor_narysowany_y"])
        for (f, u, kat), n_ in sorted(narysowane.items()):
            d = dane.get(kat)
            if d is None:
                continue
            for nazwa, a in n_.items():
                ocz = None if nazwa in d["blokady_serii"] else d["kursory"].get(nazwa)
                wr.writerow([f, u, d["ch"]["chwila"], repr(d["ch"]["t"]), nazwa, repr(ocz), repr(a["x_ms"]), repr(a["y"])])
                n += 1
    return n


# ======================= WSL i pvbatch =======================
def wsl(cmd: str, timeout=600) -> subprocess.CompletedProcess:
    from .wiz01_1 import DISTRO
    return subprocess.run(["wsl", "-d", DISTRO, "--", "bash", "-lc", cmd], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)


def _dowiazania_zrodla(wc: str) -> tuple[int, int]:
    """[K19] (liczba dowiązań, liczba pętli) w katalogu źródłowym case (głębokość ≤ 2: tam powstawała pętla `ln -s` bez -T, R33.1).
    Pętla = dowiązanie, którego cel (readlink -f) leży w katalogu case albo jest nim samym lub jego przodkiem. Kopie pól przypadków X
    (k14_3b._kopia_pol) mają junctiony chwil spoza okna do odebranego K14.3a — to dowiązania wejścia, nie pętle (recenzja P1, U8)."""
    r = wsl(f"cd {wc} && w=$(pwd -P) && find . -mindepth 1 -maxdepth 2 -type l -print0 | xargs -0 -r readlink -f | "
            f"awk -v w=\"$w\" '{{n++; if ($0 == w || index($0, w \"/\") == 1 || index(w, $0 \"/\") == 1) p++}} END {{print n + 0, p + 0}}'")
    if r.returncode:
        raise K143cError("E_WSL", f"find dowiązań źródła: {r.stderr[-300:]}")
    n, p = r.stdout.strip().splitlines()[-1].split()
    return int(n), int(p)


def przygotuj_case(case: Path, tag: str, chwile: list[str]) -> tuple[str, dict]:
    """[K19] katalog przypadku w WSL ~/k14_3c_scena/<tag>_<PID>_<uuid8> (unikalny: dwa przebiegi z tym samym run_id nie dzielą
    katalogu — R33.1), dowiązania `ln -sT` do constant, system i chwil; po utworzeniu każde dowiązanie wskazuje oczekiwany cel,
    liczba dowiązań = 2 + liczba chwil (z dodaną chwilą 0), a w katalogu źródłowym case liczba dowiązań po = przed i 0 pętli
    (U8, recenzja P1). Zwraca (ścieżka case.foam, odczyt K19)."""
    import os
    import uuid
    znacznik = f"{tag}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    wcase = f"~/{WSL_BAZA}/{znacznik}"
    wc = B.wsl_path(case)
    przed = _dowiazania_zrodla(wc)
    cele = {"constant": f"{wc}/constant", "system": f"{wc}/system"}
    cele |= {c: f"{wc}/{c}" for c in sorted(set(["0"] + list(chwile)), key=float)}
    lin = [f"ln -sT {v} {wcase}/{k}" for k, v in cele.items()]
    r = wsl(f"test ! -e {wcase} && mkdir -p {wcase} && " + " && ".join(lin) + f" && touch {wcase}/case.foam && readlink -f {wcase} && "
            f"find {wcase} -mindepth 1 -maxdepth 1 -type l -printf '%f\\t%l\\n'")
    if r.returncode:
        raise K143cError("E_WSL", f"katalog {wcase}: {r.stderr[-400:]}")
    L = r.stdout.strip().splitlines()
    sciezka = L[0]
    linki = dict(x.split("\t", 1) for x in L[1:])
    po = _dowiazania_zrodla(wc)
    bl = []
    if len(linki) != len(cele):
        bl.append(_k("E_WSL", "liczba", f"{len(linki)} dowiązań ≠ 2 + {len(cele) - 2} chwil"))
    zle = sorted(k for k, v in cele.items() if linki.get(k) != v)
    if zle:
        bl.append(_k("E_WSL", "cele", f"dowiązania {zle[:5]} ≠ oczekiwany cel"))
    if przed[0] != po[0] or po[1]:   # [K19] U8: żadne nowe dowiązanie w źródle i żadna pętla (cel w katalogu case)
        bl.append(_k("E_WSL", "zrodlo", f"katalog źródłowy case: dowiązania przed {przed[0]}, po {po[0]} (oczekiwane bez zmian), "
                                        f"pętle po {po[1]} (oczekiwane 0)"))
    K19 = {"znacznik": znacznik, "katalog": sciezka, "n_dowiazan": len(linki), "n_oczekiwanych": len(cele),
           "n_chwil": len(cele) - 2, "chwila_0_dodana": "0" not in chwile,
           "dowiazania_zrodla_przed": przed[0], "dowiazania_zrodla_po": po[0], "petle_zrodla_przed": przed[1],
           "petle_zrodla_po": po[1], "bledy": bl}
    if bl:
        raise K143cError("E_WSL", bl[0]["komunikat"])
    return sciezka + "/case.foam", K19


def pvbatch(wej: Path, log: Path, timeout=4 * 3600) -> int:
    from .wiz01_1 import DISTRO, SKRYPT_REL
    pv = B.wsl_path(Path(__file__).with_name("pv_k14_3c.py"))
    r = subprocess.run(["wsl", "-d", DISTRO, "--", "bash", B.wsl_path(ROOT / SKRYPT_REL), B.PVBATCH, pv, B.wsl_path(wej)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    log.write_text(r.stdout + "\n--- stderr ---\n" + r.stderr, encoding="utf-8")
    return r.returncode


# ======================= kontrole klatki =======================
def kontrola_stalych_skal(od: dict, widoki: list[str], sk: dict) -> dict:
    """[K16] zakres tablicy barw każdego widoku odczytany z potoku po renderze = S1 (względnie ≤ 1e-9)."""
    bl, out = [], {}
    for n in widoki:
        w = od[f"widok_{n}"]
        lo, hi = sk[next(v["skala"] for v in WIDOKI if v["nazwa"] == n)]
        z = [float(x) for x in w["zakres_lut"]]
        out[n] = z
        if not (abs(z[0] - lo) <= TOL_SKALI * abs(lo) + 1e-12 and abs(z[1] - hi) <= TOL_SKALI * abs(hi) + 1e-12):
            bl.append(_k("E_SKALA", n, f"zakres tablicy {z} ≠ S1 [{lo}, {hi}]"))
        if str(w["auto_skala"]).strip("'\"") != "Never":
            bl.append(_k("E_SKALA", n, f"automatyczne skalowanie {w['auto_skala']}"))
    return {"zakresy": out, "bledy": bl}


PRZEKROJE_UJECIA = {"przekroj": ["x"], "ukos": ["x", "z"], "gora": ["z"]}   # [S13] przekroje widoczne w ujęciu (spec. §4)


def kontrola_renderu_chwili(od: dict, widoki: list[str], t: float, kamery: dict) -> dict:
    """[K8] obraz = dane chwili: czas widoku/sceny po renderze = t klatki; zakres pola danych wyrenderowanych każdej reprezentacji
    (przekrój x, przekrój z) = min/max tego przekroju pobranego z potoku w t (float32; recenzja PVBATCH-2); przekroje widoku = ujęcie;
    [S2] [S13] kamera widoku po renderze = konfiguracja ujęcia (≤ 1e-9)."""
    bl, out = [], {}
    f32 = np.float32
    for n in widoki:
        w = od[f"widok_{n}"]
        v = next(x for x in WIDOKI if x["nazwa"] == n)
        u = v["kamera"]
        pole = w["pole"]
        cz = w.get("czas_renderu") or {}
        reps = w.get("reprezentacje") or []
        out[n] = {"czas_renderu": cz, "reprezentacje": reps, "kamera": w.get("kamera")}
        zle_t = [k for k in ("ViewTime", "TimeKeeper", "AnimationTime") if not (isinstance(cz.get(k), float) and abs(cz[k] - t) <= TOL_T)]
        if zle_t:
            bl.append(_k("E_POLE", n, f"czas renderu {cz} ≠ t klatki {t} ({zle_t})"))
        if [r["przekroj"] for r in reps] != PRZEKROJE_UJECIA[u] or w.get("ujecie") != u:
            bl.append(_k("E_POLE", n, f"przekroje widoku {[r['przekroj'] for r in reps]} / ujęcie {w.get('ujecie')} ≠ {PRZEKROJE_UJECIA[u]} / {u}"))
        for r in reps:
            src = od if r["przekroj"] == "x" else od.get("przekroj_z", {})
            lo, hi = src.get(f"{pole}_min"), src.get(f"{pole}_max")
            zr = r["zakres"]
            if zr is None or lo is None or not (f32(zr[0]) == f32(lo) and f32(zr[1]) == f32(hi)):
                bl.append(_k("E_POLE", n, f"zakres danych wyrenderowanych ({r['przekroj']}) {zr} ≠ przekrój chwili [{lo}, {hi}]"))
        kam_o, kam_c = w.get("kamera") or {}, kamery[u]
        zle_k = [k for k in ("pozycja", "cel", "gora") if not (kam_o.get(k) is not None and len(kam_o[k]) == 3 and
                                                             all(abs(float(a) - float(b)) <= 1e-9 for a, b in zip(kam_o[k], kam_c[k])))]
        if not (isinstance(kam_o.get("skala"), float) and abs(kam_o["skala"] - float(kam_c["skala"])) <= 1e-9):
            zle_k.append("skala")
        if zle_k:   # [S2] mutacja Z16 (kamera przekroju w ujęciu ukos)
            bl.append(_k("E_POLE", n, f"kamera widoku po renderze ≠ konfiguracja ujęcia {u} ({zle_k})"))
    return {"widoki": out, "bledy": bl}


def kontrola_kursora_uzup(K5: dict, sc_: dict, case: Path, chwila: str, ts: float, strefy: dict, V: np.ndarray, n_kom: int,
                          theta0_deg: float) -> dict:
    """[K5] uzupełnienie C2c (recenzja C2AB-2): każda seria z kursorem w t* ma drugie źródło. Seria, której K5 z C2b nie porównał
    (drugie None): T̄ strefy = Σ T·V / Σ V z pola chwili (cellZones, V); θ i u_c w t = 0 = warunek początkowy (θ₀ z zawias_B3.json,
    panel bez obciążenia); T_max stref porównuje K5b. Inaczej E_WARTOSC (seria bez drugiego źródła)."""
    wyn, bl = {}, []
    Tp = None
    for gr, D in sc_.items():
        for nazwa, s in D.items():
            x1 = s.get("kursor")
            if x1 is None or (nazwa in K5["serie"] and K5["serie"][nazwa].get("drugie") is not None):
                continue
            skala = float(np.nanmax(s["v"]) - np.nanmin(s["v"]))
            if nazwa.startswith("T_max "):
                wyn[nazwa] = {"kursor": x1, "drugie": "K5b"}
                continue
            if nazwa.startswith("T̄ "):
                z = {"T̄ łuk": "przedzial_luku", "T̄ wyłącznik": "przedzial_wylacznika", "T̄ otoczenie": "otoczenie"}[nazwa]
                if Tp is None:
                    Tp = B._rozwin(A.internal(case / chwila / "T"), "T", n_kom)
                i = strefy[z]
                x2, z2, tol = float(np.sum(Tp[i] * V[i]) / np.sum(V[i])), f"pole {chwila}/T ważone V (cellZones {z})", B.TOL_WYKRES * skala
            elif nazwa in ("θ klapy", "u_c środka panelu") and ts == 0.0:
                x2 = theta0_deg if nazwa == "θ klapy" else 0.0
                z2 = "warunek początkowy t = 0 (θ₀ zawias_B3.json)" if nazwa == "θ klapy" else "warunek początkowy t = 0 (panel bez obciążenia)"
                tol = B.TOL_THETA_DEG if nazwa == "θ klapy" else B.TOL_WYKRES * skala
            else:
                bl.append(_k("E_WARTOSC", nazwa, f"{nazwa}: kursor w t* = {ts} bez drugiego źródła"))
                continue
            ok = abs(x1 - x2) <= tol
            wyn[nazwa] = {"kursor": x1, "drugie": x2, "zrodlo_drugie": z2, "tol": tol, "ok": ok}
            if not ok:
                s["blokada"] = "E_WARTOSC"
                bl.append(_k("E_WARTOSC", nazwa, f"{nazwa}: w t* {x1!r} ≠ {x2!r} ({z2}), tol {tol:.3g}"))
    return {"serie": wyn, "bledy": bl}


def strefy_komorek(case: Path) -> dict:
    s = (case / "constant" / "polyMesh" / "cellZones").read_text(encoding="utf-8")
    return {m.group(1): np.array(m.group(3).split(), dtype=int) for m in re.finditer(
        r"(\w+)\s*\{\s*type\s+cellZone;\s*cellLabels\s+List<label>\s*(\d+)\s*\(([^)]*)\)", s)}


def kontrola_maksimow(case: Path, chwila: str, pp: dict, strefy: dict, n_kom: int, pocz: dict) -> dict:
    """[K5b] max(T), max(p) stref z pola (parser, cellZones) = funkcje *_max solvera w t chwili (e ≤ 1e-10; t = 0: stan
    początkowy karty)."""
    bl, out = [], {}
    for f, kol in (("T", "max(T)"), ("p", "max(p)")):
        a = B._rozwin(A.internal(case / chwila / f), f, n_kom)
        for z in B.STREFY_SR:
            x = float(a[strefy[z]].max())
            t, v = B.kolumna(pp, f"{z}_max", kol)
            y = B.wartosc_w(t, v, float(chwila))
            if y is None and float(chwila) == 0.0:
                y = pocz[f]
            e = abs(x - y) / abs(y) if y is not None else float("nan")
            out[f"{z}|{f}"] = {"z_pola": x, "funkcja_obiektu": y, "e_wzgl": e}
            if not e <= B.TOL_SR:   # NaN (brak próbki) też blokuje
                bl.append(_k("E_WARTOSC", f"{z}|{kol}", f"{kol} strefy {z} z pola {x!r} ≠ solver {y!r} (e {e:.2e})"))
    return {"maksima": out, "bledy": bl}


# ======================= plansze początkowe [S12′] [K9] =======================
PLANSZE_ZRODLA = {   # [K9] plansza → pliki §3, od których zależy (inny SHA = plansza z ramką BLOKADA)
    1: ("runs/K07.2-20261213T211533-0b1d495d/results.json",
        "runs/K07.2-20261213T211533-0b1d495d/cal/kandydaci/cal-C005-20261213T213004363493-470361fc-b6e0/seria_S5.csv",
        "runs/K01.8-20261211T100406-61b5eb1b/kanaly/LI-E1-dp14-calc_A.csv", "runs/K08.1-20261213T225537-035d5a14/results.json"),
    2: ("runs/K08.4-20261214T183129-aa3cd982/results.json", "runs/K08.4-20261214T183129-aa3cd982/kanaly/TANAKA-E3-dPRE_A.csv",
        "runs/K08.4p-20261214T170758-1889b731/seria_S_E3.csv", "runs/K08.3d-20261214T103458-fac60042/results.json"),
    3: ("inputs/przypadki/V3-DEMO/cfd_B3.json", "zrodla/karty_V3/DEMO-V3.json"),
    4: ("inputs/S08/NIST.TN.2188.pdf", "raporty/K15_3b_problem_portu/eH_kierunek.json", "runs/K15.4a-20261216T114509-f732f38d/results.json",
        "raporty/K14_3c_pochodzenie/wiarygodnosc_V3_synteza.md", "inputs/przypadki/V3-DEMO/cfd_B3.json"),
}
KRZYWE_PLANSZ = {1: ("runs/K01.8-20261211T100406-61b5eb1b/kanaly/LI-E1-dp14-calc_A.csv",
                     "runs/K07.2-20261213T211533-0b1d495d/cal/kandydaci/cal-C005-20261213T213004363493-470361fc-b6e0/seria_S5.csv"),
                 2: ("runs/K08.4-20261214T183129-aa3cd982/kanaly/TANAKA-E3-dPRE_A.csv", "runs/K08.4p-20261214T170758-1889b731/seria_S_E3.csv")}
NIST_STRONY = (236, 241, 246, 251)   # [S12′] s. PDF (1 = pierwsza) z tabelą „Arc energy MJ” prób NIST (spec. §3)
NIST_STRONA_NOT_MEASURED = 140
H_PLANSZY = H_PX - PAS                # 1050 px


def _plik_zrodla(runs: Path, rel: str) -> Path:
    """Ścieżka pliku źródłowego plansz: runs/… względem korzenia przebiegów (przypadki X: kopia korzenia), reszta względem ROOT."""
    return Path(runs) / rel[len("runs/"):] if rel.startswith("runs/") else ROOT / rel


def _krzywa(p: Path) -> tuple[np.ndarray, np.ndarray]:
    """Krzywa (t [s], Δp [Pa]) z CSV o dwóch kolumnach (nagłówek: t_s i cisnienie_Pa albo dp_Pa)."""
    w = B.czytaj_csv(p)
    k = [c for c in w[0] if c != "t_s"][0]
    return np.array([float(r["t_s"]) for r in w]), np.array([float(r[k]) for r in w])


def energie_nist(pdf: Path) -> dict:
    """[S12′] energia łuku prób NIST z PDF (s. NIST_STRONY, wzorzec „Arc energy / MJ / liczba”) i zdanie „not measured” (s. 140)."""
    import fitz
    doc = fitz.open(pdf)
    out = {}
    for s in NIST_STRONY:
        m = re.search(r"Arc energy\s*\nMJ\s*\n([\d.,]+)", doc[s - 1].get_text())
        out[s] = m.group(1).replace(",", ".") if m else None
    nm = "arc energy was not measured" in " ".join(doc[NIST_STRONA_NOT_MEASURED - 1].get_text().split()).lower()
    doc.close()
    return {"strony": out, "not_measured_s140": nm}


def liczby_plansz(runs: Path, zastrz: dict) -> dict:
    """[S12′] [K9 a] wszystkie liczby plansz z pliku, pola i SHA-256 pliku (plik liczby_plansz.json — wejście C3). SHA pliku ≠
    ZRODLA_PLANSZ → błąd E_SHA dla plansz zależnych od pliku (plansza z ramką, bez liczb)."""
    zr, bl = {}, []
    for rel, sha_ocz in ZRODLA_PLANSZ.items():
        p = _plik_zrodla(runs, rel)
        x = _sha(p) if p.is_file() else None
        zr[rel] = {"sha256": x, "oczekiwany": sha_ocz, "ok": x == sha_ocz}
        if x != sha_ocz:
            bl.append(_k("E_SHA", rel, f"{rel}: SHA {x} ≠ {sha_ocz}"))
    zle = {rel for rel, v in zr.items() if not v["ok"]}
    zablokowane = sorted(k for k, pl in PLANSZE_ZRODLA.items() if zle & set(pl))
    L = {}

    def lic(nazwa, wartosc, rel, pole, tekst):
        L[nazwa] = {"wartosc": wartosc, "tekst": tekst, "plik": rel, "pole": pole, "sha256": zr.get(rel, {}).get("sha256")}

    pc = lambda x: f"{x * 100:.2f}"
    if 1 not in zablokowane:
        r = "runs/K07.2-20261213T211533-0b1d495d/results.json"
        w = _J(_plik_zrodla(runs, r))["wynik"]
        lic("kp_CAL", w["kp_CAL"], r, "wynik.kp_CAL", f"{w['kp_CAL']:.4f}")
        lic("run_K072", "K07.2-20261213T211533-0b1d495d", r, "run_id (katalog)", "K07.2-20261213T211533-0b1d495d")
        for n, k in (("e_pik_cal", "pik_Pa"), ("e_imp_cal", "impuls_Pa_s"), ("e_nrmse_cal", "krzywa")):
            lic(n, w["e"][k], r, f"wynik.e.{k}", pc(w["e"][k]))
        r = "runs/K08.1-20261213T225537-035d5a14/results.json"
        d = _J(_plik_zrodla(runs, r))["wynik"]["strzaly"]["E1"]["decyzje"]
        lic("run_K081", "K08.1-20261213T225537-035d5a14", r, "run_id (katalog)", "K08.1-20261213T225537-035d5a14")
        for n, k in (("imp_li", "impuls_Pa_s"), ("pik_li", "pik_Pa")):
            lic(f"e_{n}", d[k]["e"], r, f"wynik.strzaly.E1.decyzje.{k}.e", pc(d[k]["e"]))
            lic(f"u_{n}", d[k]["U95_por"], r, f"wynik.strzaly.E1.decyzje.{k}.U95_por", pc(d[k]["U95_por"]))
            lic(f"w_{n}", d[k]["werdykt"], r, f"wynik.strzaly.E1.decyzje.{k}.werdykt", d[k]["werdykt"])
    if 2 not in zablokowane:
        r = "runs/K08.4-20261214T183129-aa3cd982/results.json"
        w = _J(_plik_zrodla(runs, r))["wynik"]
        lic("run_K084", "K08.4-20261214T183129-aa3cd982", r, "run_id (katalog)", "K08.4-20261214T183129-aa3cd982")
        lic("run_K084p", w["run_P"], r, "wynik.run_P", w["run_P"])
        for n, k in (("pik_E3", "pik_Pa"), ("imp_E3", "impuls_Pa_s"), ("nrmse_E3", "krzywa")):
            lic(f"e_{n}", w["decyzje"][k]["e"], r, f"wynik.decyzje.{k}.e", pc(w["decyzje"][k]["e"]))
            lic(f"u_{n}", w["decyzje"][k]["U95_por"], r, f"wynik.decyzje.{k}.U95_por", pc(w["decyzje"][k]["U95_por"]))
        lic("w_E3", w["werdykt_strzalu"], r, "wynik.werdykt_strzalu", w["werdykt_strzalu"])
        r = "runs/K08.3d-20261214T103458-fac60042/results.json"
        e = _J(_plik_zrodla(runs, r))["kontrole"]["K8"]["E_J"]
        lic("E_E3_kJ", e / 1e3, r, "kontrole.K8.E_J / 1000", f"{e / 1e3:.1f}")
    if 3 not in zablokowane or 4 not in zablokowane:
        rc, rd = "inputs/przypadki/V3-DEMO/cfd_B3.json", "zrodla/karty_V3/DEMO-V3.json"
        c = _J(ROOT / rc)
        sm_ = c["scenariusz_mocy"]
        E_J = float(sm_["P_W"]) * (float(sm_["t_do_s"]) - float(sm_["t_od_s"]))
        lic("E_kJ", E_J / 1e3, rc, "scenariusz_mocy.P_W × (t_do_s − t_od_s) / 1000", f"{E_J / 1e3:g}")
        lic("E_MJ", E_J / 1e6, rc, "scenariusz_mocy.P_W × (t_do_s − t_od_s) / 1e6", f"{E_J / 1e6:g}")
        if 3 not in zablokowane:
            g = _J(ROOT / rd)["pola"]
            ob = g["geometria.zewnetrzne_m"]["wartosc"]
            for n, i in (("Lx", 0), ("Ly", 1), ("Lz", 2)):
                lic(n, ob[i], rd, f"pola.geometria.zewnetrzne_m.wartosc[{i}]", f"{ob[i]:g}")
            lw = g["geometria.dlugosc_wybor"]["wartosc"]["zapis_zrodla_in"]
            lic("L_in", lw, rd, "pola.geometria.dlugosc_wybor.wartosc.zapis_zrodla_in", f"{lw:g}")
            pz = g["przedzialy"]["wartosc"]
            lic("y_przegr", pz["przegroda_y_m"], rd, "pola.przedzialy.wartosc.przegroda_y_m", f"{pz['przegroda_y_m']:g}")
            lic("bok_otw", g["otwor_przegrody"]["wartosc"]["bok_m"], rd, "pola.otwor_przegrody.wartosc.bok_m", f"{g['otwor_przegrody']['wartosc']['bok_m']:g}")
            kl = g["klapa"]["wartosc"]
            lic("b_kl", kl["b_m"], rd, "pola.klapa.wartosc.b_m", f"{kl['b_m']:g}")
            lic("L_kl", kl["L_m"], rd, "pola.klapa.wartosc.L_m", f"{kl['L_m']:g}")
            lic("P_MW", sm_["P_W"] / 1e6, rc, "scenariusz_mocy.P_W / 1e6", f"{sm_['P_W'] / 1e6:g}")
            t_l = (float(sm_["t_do_s"]) - float(sm_["t_od_s"])) * 1e3
            lic("t_luk_ms", t_l, rc, "scenariusz_mocy (t_do_s − t_od_s) × 1000", f"{t_l:g}")
            pl_ = pz["przedzial_luku"]
            V = ob[0] * (pl_["y_do_m"] - pl_["y_od_m"]) * ob[2]
            lic("V_luk", V, rd, "Lx × (przedzial_luku.y_do_m − y_od_m) × Lz", f"{V:.3f}")
            lic("EV", E_J / 1e3 / V, rc, "E_kJ / V_luk", f"{E_J / 1e3 / V:.1f}")
            zb = c["zakres_sprawdzony_Bprim"]["E_na_V_przedzialu_kJ_m3"]
            lic("EV_min", zb[0], rc, "zakres_sprawdzony_Bprim.E_na_V_przedzialu_kJ_m3[0]", f"{zb[0]:g}")
            lic("EV_max", zb[1], rc, "zakres_sprawdzony_Bprim.E_na_V_przedzialu_kJ_m3[1]", f"{zb[1]:g}")
            if not zb[0] <= E_J / 1e3 / V <= zb[1]:
                bl.append(_k("E_WARTOSC", "EV", f"E/V przedziału łuku {E_J / 1e3 / V:.1f} kJ/m³ poza zakresem B′ {zb}"))
    if 4 not in zablokowane:
        rp = "inputs/S08/NIST.TN.2188.pdf"
        en = energie_nist(ROOT / rp)
        if any(v is None for v in en["strony"].values()) or not en["not_measured_s140"]:
            bl.append(_k("E_WARTOSC", "NIST", f"PDF NIST: energie {en['strony']}, „not measured” s. 140: {en['not_measured_s140']}"))
            zablokowane = sorted(set(zablokowane) | {4})   # [K9 a] plansza 4 bez liczb NIST = ramka E_WARTOSC (recenzja P4)
        else:
            for s, v in en["strony"].items():
                lic(f"E_NIST_s{s}", float(v), rp, f"s. {s} „Arc energy MJ”", v)
            smin = min(en["strony"], key=lambda s: float(en["strony"][s]))
            smax = max(en["strony"], key=lambda s: float(en["strony"][s]))
            lic("E_NIST_min", float(en["strony"][smin]), rp, f"min s. {NIST_STRONY}", en["strony"][smin])
            lic("E_NIST_max", float(en["strony"][smax]), rp, f"max s. {NIST_STRONY}", en["strony"][smax])
            em = L["E_MJ"]["wartosc"]
            lic("r_min", float(en["strony"][smin]) / em, rp, "E_NIST_min / E_MJ (w dół do całości)", f"{math.floor(float(en['strony'][smin]) / em)}")
            lic("r_max", float(en["strony"][smax]) / em, rp, "E_NIST_max / E_MJ (w dół do całości)", f"{math.floor(float(en['strony'][smax]) / em)}")
            lic("not_measured_s140", True, rp, f"s. {NIST_STRONA_NOT_MEASURED} „arc energy was not measured”", "arc energy was not measured")
        r = "runs/K15.4a-20261216T114509-f732f38d/results.json"
        w = _J(_plik_zrodla(runs, r))["wyniki"]
        lic("u_max_mm", w["u_max_m"] * 1e3, r, "wyniki.u_max_m × 1000", f"{w['u_max_m'] * 1e3:.2f}")
        lic("t_u_ms", w["t_u_max_s"] * 1e3, r, "wyniki.t_u_max_s × 1000", f"{w['t_u_max_s'] * 1e3:.0f}")
        lic("T_max", zastrz["A4"]["T_max"], "zastrzezenia.json", "A4.T_max", zastrz["A4"]["teksty"]["T_max"])
        lic("U_max", zastrz["A1"]["U_max"], "zastrzezenia.json", "A1.U_max", zastrz["A1"]["teksty"]["U_max"])
    return {"zrodla": zr, "zablokowane": zablokowane, "liczby": L, "bledy": bl}


def _wypelnij(s: str, L: dict) -> str:
    """Szablon planszy wypełniony tekstami liczb (`liczby_plansz.json`, pole „tekst”)."""
    return s.format(**{k: v["tekst"] for k, v in L.items()})


def rysuj_plansze(runs: Path, dst: Path, lp: dict, run_id: str, przesun_krzywa: bool = False) -> dict:
    """[S12′] plansze 1–4 (1920 × 1050) z tabeli tekstów i liczb `lp`; krzywe plansz 1–2 wprost z plików §3 (t [ms], Δp [kPa]);
    plansza zablokowana (K9 a) = ramka BLOKADA bez wykresu i liczb. Zwraca teksty i krzywe odczytane z obiektów figur."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T = tab()["plansze"]
    sz = tab()["szablony"]
    L = lp["liczby"]
    dst.mkdir(parents=True, exist_ok=True)
    teksty, krzywe = {}, {}
    for k in range(1, N_PLANSZ + 1):
        fig = plt.figure(figsize=(W_PX / 100, H_PLANSZY / 100), dpi=100)
        fig.text(0.02, 0.955, T["tytuly"][k - 1], fontsize=26, weight="bold", va="top")
        fig.text(0.02, 0.02, T["stopka"].format(k=k, run_id=run_id), fontsize=11, color="#444444")
        if k in lp["zablokowane"]:   # [K9 a] [S8] ramka bez wykresu i liczb
            bl = [b for b in lp["bledy"] if b["kontrola"] in PLANSZE_ZRODLA[k] or (k == 4 and b["kontrola"] == "NIST")]
            ax = fig.add_axes([0.05, 0.12, 0.9, 0.7])
            B._ramka_blokady(ax, S_("ramka_blokady", kod=bl[0]["kod"] if bl else "E_SHA") + "\n" + (bl[0]["kontrola"] if bl else ""))
            for s in ax.spines.values():
                s.set_color("darkred"), s.set_linewidth(3)
        elif k in (1, 2):
            pkt = T["p1"] if k == 1 else T["p2"]
            leg = T["p1_legenda"] if k == 1 else T["p2_legenda"]
            fig.text(0.02, 0.87, "\n".join("• " + B._zawin(_wypelnij(s, L), 78).replace("\n", "\n   ") for s in pkt), fontsize=15,
                     va="top", linespacing=1.45)
            ax = fig.add_axes([0.53, 0.14, 0.44, 0.72])
            krzywe[k] = {}
            for i, (rel, kol, styl) in enumerate(zip(KRZYWE_PLANSZ[k], ("#222222", "#c0392b"), ("-", "-"))):
                t, v = _krzywa(_plik_zrodla(runs, rel))
                x, y = t * 1e3, v / 1e3
                if przesun_krzywa and k == 1 and i == 0:   # X20: krzywa przesunięta o jeden punkt (parametr testowy)
                    x, y = x[:-1], y[1:]
                (ln,) = ax.plot(x, y, styl, color=kol, lw=2.2 if i == 0 else 1.6, label=_wypelnij(leg[i], L))   # mutacja Z17: co drugi punkt
                krzywe[k][rel] = ln
            ax.set_xlabel(sz["os_t"], fontsize=14), ax.set_ylabel(sz["os_p"], fontsize=14)
            ax.tick_params(labelsize=12)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=12, loc="best")
        elif k == 3:
            fig.text(0.02, 0.87, "\n".join("• " + B._zawin(_wypelnij(s, L), 80).replace("\n", "\n   ") for s in T["p3"]), fontsize=15,
                     va="top", linespacing=1.45)
            _szkic_v3(fig, T, L)
        else:
            _plansza_4(fig, T, L)
        p = dst / f"plansza_{k}.png"
        fig.canvas.draw()
        teksty[k] = _teksty_figury(fig)
        krzywe[k] = {rel: {"x": [float(a) for a in ln.get_xdata()], "y": [float(a) for a in ln.get_ydata()]}
                     for rel, ln in krzywe.get(k, {}).items()}
        fig.savefig(p, dpi=100)
        plt.close(fig)
    return {"teksty": teksty, "krzywe": krzywe}


def _szkic_v3(fig, T: dict, L: dict) -> None:
    """[S12′] plansza 3: rzut y–z geometrii z karty DEMO-V3 i cfd_B3; barwa = pochodzenie wymiaru w karcie (pochodzenie.etykieta)."""
    import matplotlib.patches as mp
    g = _J(ROOT / B.KARTA_DEMO)["pola"]
    c = _J(ROOT / B.KARTA_CFD)
    S = T["p3_szkic"]
    bar = lambda pole: "#111111" if g[pole]["pochodzenie"]["etykieta"] == "publikacja podaje" else "#e67e22"
    ax = fig.add_axes([0.56, 0.12, 0.40, 0.74])
    ob = g["geometria.zewnetrzne_m"]["wartosc"]
    py = g["przedzialy"]["wartosc"]["przegroda_y_m"]
    ot = g["otwor_przegrody"]["wartosc"]
    kl = g["klapa"]["wartosc"]
    pn = g["panel"]["wartosc"]
    sz = c["strefa_zrodla"]
    ax.add_patch(mp.Rectangle((0, 0), ob[1], ob[2], fill=False, ec=bar("geometria.zewnetrzne_m"), lw=3.5))
    ax.plot([py, py], [0, ob[2]], color=bar("przedzialy"), lw=2.5)
    zo = ot["srodek_xz_m"][1]
    ax.plot([py, py], [zo - ot["bok_m"] / 2, zo + ot["bok_m"] / 2], color="white", lw=4)
    ax.plot([py, py], [zo - ot["bok_m"] / 2, zo + ot["bok_m"] / 2], color=bar("otwor_przegrody"), lw=2, ls=":")
    yk = kl["srodek_xy_m"][1]
    ax.plot([yk - kl["L_m"] / 2, yk + kl["L_m"] / 2], [kl["z_m"], kl["z_m"]], color=bar("klapa"), lw=7)
    ax.plot([pn["y_m"], pn["y_m"]], [pn["z_od_m"], pn["z_do_m"]], color=bar("panel"), lw=7)
    ax.add_patch(mp.Rectangle((sz["srodek_m"][1] - sz["bok_m"] / 2, sz["srodek_m"][2] - sz["bok_m"] / 2), sz["bok_m"], sz["bok_m"],
                              fill=False, ec="#e67e22", lw=2, ls="--"))
    for tx, (y, z), kw in ((S["obudowa"].format(Ly=L["Ly"]["tekst"], Lz=L["Lz"]["tekst"]), (0.02, ob[2] + 0.06), {}),
                           (S["wylacznik"], (0.08, 0.12), {}), (S["luk"], (py + 0.08, 0.12), {}),
                           (S["przegroda"], (py - 0.04, 1.75), {"ha": "right"}), (S["otwor"], (py - 0.04, zo), {"ha": "right"}),
                           (S["klapa"], (yk, kl["z_m"] + 0.07), {"ha": "center"}),
                           (S["panel"], (pn["y_m"] - 0.05, (pn["z_od_m"] + pn["z_do_m"]) / 2), {"ha": "right"}),
                           (S["strefa"], (sz["srodek_m"][1], sz["srodek_m"][2] - sz["bok_m"] / 2 - 0.1), {"ha": "center"})):
        ax.text(y, z, tx, fontsize=13, va="center", **kw)
    ax.set_xlim(-0.25, ob[1] + 0.25), ax.set_ylim(-0.15, ob[2] + 0.25)
    ax.set_aspect("equal")
    ax.set_xlabel(tab()["szablony"]["os_y"], fontsize=13), ax.set_ylabel(tab()["szablony"]["os_z"], fontsize=13)
    ax.set_title(S["tytul"], fontsize=13)
    ax.plot([], [], color="#111111", lw=4, label=T["p3_legenda"][0])
    ax.plot([], [], color="#e67e22", lw=4, label=T["p3_legenda"][1])
    ax.legend(fontsize=12, loc="upper right", bbox_to_anchor=(1.0, -0.08), ncol=2)


def _plansza_4(fig, T: dict, L: dict) -> None:
    """[S12′] plansza 4: „can / cannot claim” (synteza §3), energia V3 wobec prób NIST (wykres log), autorstwo oceny, baner."""
    for i, (nag, kl, x) in enumerate(((T["p4_naglowki"][0], "p4_moze", 0.02), (T["p4_naglowki"][1], "p4_nie_moze", 0.35))):
        fig.text(x, 0.86, nag, fontsize=20, weight="bold", color="#1e7b34" if i == 0 else "#a93226", va="top")
        fig.text(x, 0.80, "\n".join("• " + B._zawin(_wypelnij(s, L), 46).replace("\n", "\n   ") for s in T[kl]), fontsize=13.5,
                 va="top", linespacing=1.4)
    W_ = T["p4_wykres"]
    ax = fig.add_axes([0.70, 0.26, 0.27, 0.58])
    et = [W_["v3"]] + [W_["nist"].format(s=s) for s in NIST_STRONY]
    va = [L["E_MJ"]["wartosc"]] + [L[f"E_NIST_s{s}"]["wartosc"] for s in NIST_STRONY]
    ax.barh(range(len(va)), va, color=["#e67e22"] + ["#555555"] * len(NIST_STRONY))
    for j, (v, s) in enumerate(zip(va, [L["E_MJ"]["tekst"]] + [L[f"E_NIST_s{s}"]["tekst"] for s in NIST_STRONY])):
        ax.text(v * 1.08, j, s, va="center", fontsize=12)
    ax.set_yticks(range(len(va)), et, fontsize=12)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 300)
    ax.invert_yaxis()
    ax.set_title(W_["tytul"], fontsize=14)
    fig.text(0.02, 0.13, T["p4_autor"], fontsize=12.5, style="italic", color="#333333")
    fig.text(0.5, 0.065, T["p4_baner"], fontsize=24, weight="bold", ha="center", color="#1a5276")


def _teksty_figury(fig) -> list[str]:
    """[K10] wszystkie teksty figury: napisy figury, tytuły i opisy osi, podziałki, napisy w osiach, legendy."""
    out = [t.get_text() for t in fig.texts]
    for a in fig.axes:
        out += [a.get_title(), a.xaxis.get_label().get_text(), a.yaxis.get_label().get_text()]
        out += [t.get_text() for t in a.texts]
        out += [t.get_text() for t in a.get_xticklabels() + a.get_yticklabels()]
        lg = a.get_legend()
        if lg is not None:
            out += [t.get_text() for t in lg.get_texts()]
    return [s for s in out if s]


def kontrola_plansz(runs: Path, lp: dict, rys: dict, dst: Path, bazy: dict | None = None) -> dict:
    """[K9] (a) SHA plików §3 = ZRODLA_PLANSZ (E_SHA; plansza z ramką); (b) krzywe plansz 1–2 odczytane z obiektów figury = tablice
    plików §3, każdy punkt (E_WARTOSC); (c) piksele klatki bazowej planszy = PNG planszy (E_WARTOSC)."""
    bl = [dict(b) for b in lp["bledy"]]
    kb = {}
    for k, kr in rys["krzywe"].items():
        for rel, d in kr.items():
            t, v = _krzywa(_plik_zrodla(runs, rel))
            ok = len(d["x"]) == t.size and np.array_equal(np.array(d["x"]), t * 1e3) and np.array_equal(np.array(d["y"]), v / 1e3)
            kb[f"{k}|{rel}"] = {"n_punktow_figury": len(d["x"]), "n_punktow_pliku": int(t.size), "ok": ok}
            if not ok:   # [K9 b] mutacja Z17 (co drugi punkt), X20 (przesunięcie)
                bl.append(_k("E_WARTOSC", f"plansza_{k}", f"plansza {k}: krzywa {Path(rel).name} na figurze ({len(d['x'])} pkt) ≠ plik ({t.size} pkt)"))
    kc = {}
    for k, pb in (bazy or {}).items():
        a, b = _wczytaj(pb), _wczytaj(dst / f"plansza_{k}.png")
        ok = a.shape[0] == H_PX and np.array_equal(a[:H_PLANSZY], b)
        kc[k] = ok
        if not ok:
            bl.append(_k("E_WARTOSC", f"plansza_{k}", f"klatka bazowa planszy {k} ≠ plansza_{k}.png (piksele)"))
    return {"zrodla": lp["zrodla"], "zablokowane": lp["zablokowane"], "krzywe": kb, "piksele": kc, "bledy": bl,
            "n_bledow": len(bl)}


def klatka_bazowa_planszy(src: Path, dst: Path) -> None:
    """[S12′] klatka bazowa planszy: PNG 1920 × 1050 na białym tle 1920 × 1080 (pas napisu u dołu)."""
    from PIL import Image
    can = Image.new("RGB", (W_PX, H_PX), (255, 255, 255))
    can.paste(Image.open(src).convert("RGB"), (0, 0))
    can.save(dst)


# ======================= zastrzeżenia A1–A4 [S15] [K18] =======================
_ZASTRZ = {}


def zastrzezenia(case: Path, slad: list[dict], pp: dict, strefy: dict, demo: dict, eh: dict) -> dict:
    """[S15] liczby A1–A4 z pól K14.3a (pliki ze śladu: SHA p, T, U = ślad — sprawdzone przed wywołaniem przez S1) i z funkcji
    solvera. A1: |U| > A1_PROG_MS w warstwie A1_WARSTWA_M pod otworem klapy (środek komórki w rzucie klapy); A3: średnia objętościowa
    Σ T V / Σ V i masowa Σ ρ V T / Σ ρ V przedziału łuku z ρ = p/(R T) (R stałe, gaz doskonały: Σ p V / Σ (p V / T)); A2, A4: maksima
    funkcji otoczenie_max i przedzial_luku_max. Wynik w pamięci (klucz: chwile i SHA pól śladu)."""
    klucz = (str(case), tuple((r["chwila"], r["sha256_p"], r["sha256_T"], r["sha256_U"]) for r in slad))
    if klucz in _ZASTRZ:
        return copy.deepcopy(_ZASTRZ[klucz])
    kl = demo["pola"]["klapa"]["wartosc"]
    n = int(A.internal(case / "0" / "V").size)
    V = B._rozwin(A.internal(case / "0" / "V"), "V", n)
    C = [B._rozwin(A.internal(case / "0" / f"C{a}"), f"C{a}", n) for a in "xyz"]
    w_rzucie = (np.abs(C[0] - kl["srodek_xy_m"][0]) <= kl["b_m"] / 2) & (np.abs(C[1] - kl["srodek_xy_m"][1]) <= kl["L_m"] / 2)
    warstwa = w_rzucie & (C[2] >= kl["z_m"] - A1_WARSTWA_M) & (C[2] <= kl["z_m"])   # mutacja Z20: A1 w całej domenie
    nad = w_rzucie & (C[2] > kl["z_m"]) & (C[2] <= kl["z_m"] + A1_NAD_M)
    il = strefy["przedzial_luku"]
    n_pow = n_war = 0
    t_war, U_max, t_U, U_jet, t_jet = [], -1.0, None, -1.0, None
    T_vol, T_mas = [], []
    for r in slad:
        c = r["chwila"]
        t = float(r["t_s"])
        U = B._rozwin(A.internal(case / c / "U"), "U", n)
        mU = np.linalg.norm(U.reshape(n, 3), axis=1)
        pow_ = mU > A1_PROG_MS
        n_pow += int(pow_.sum())
        nw = int((pow_ & warstwa).sum())
        n_war += nw
        if nw:
            t_war.append(t)
        if mU.max() > U_max:
            U_max, t_U = float(mU.max()), t
        if nad.any() and mU[nad].max() > U_jet:
            U_jet, t_jet = float(mU[nad].max()), t
        T = B._rozwin(A.internal(case / c / "T"), "T", n)
        p = B._rozwin(A.internal(case / c / "p"), "p", n)
        T_vol.append((float(np.sum(T[il] * V[il]) / np.sum(V[il])), t))
        T_mas.append((float(np.sum(p[il] * V[il]) / np.sum(p[il] * V[il] / T[il])), t))
    tA, vA = B.kolumna(pp, "otoczenie_max", "max(T)")
    tL, vL = B.kolumna(pp, "przedzial_luku_max", "max(T)")
    iA, iL = int(np.nanargmax(vA)), int(np.nanargmax(vL))
    tv, tm = max(T_vol), max(T_mas)
    frac = 100.0 * n_war / n_pow if n_pow else float("nan")
    ms = lambda t: f"{t * 1e3:.0f}"
    Z = {"A1": {"prog_m_s": A1_PROG_MS, "warstwa_m": A1_WARSTWA_M, "nad_m": A1_NAD_M, "n_wartosci_powyzej": n_pow, "n_w_warstwie": n_war,
                "frac_proc": frac, "t1_s": min(t_war) if t_war else None, "t2_s": max(t_war) if t_war else None, "U_max": U_max,
                "t_U_max_s": t_U, "U_jet": U_jet, "t_U_jet_s": t_jet, "n_komorek_warstwy": int(warstwa.sum()), "n_komorek_nad": int(nad.sum())},
         "A2": {"T_amb": float(vA[iA]), "t_T_amb_s": float(tA[iA]), "e_H": float(eh["e_H"]), "dE_J": float(eh["nadwyzka_energii_otoczenia_J"])},
         "A3": {"T_vol": tv[0], "t_T_vol_s": tv[1], "T_mass": tm[0], "t_T_mass_s": tm[1],
                "metoda_masowa": "Σ p V / Σ (p V / T) (ρ = p/(R T), R stałe)"},
         "A4": {"T_max": float(vL[iL]), "t_T_max_s": float(tL[iL])},
         "n_chwil": len(slad)}
    Z["A1"]["teksty"] = {"U_max": f"{U_max:.0f}", "t_U_max": ms(t_U), "frac": f"{frac:.1f}",
                         "t1": ms(Z["A1"]["t1_s"]) if t_war else "—", "t2": ms(Z["A1"]["t2_s"]) if t_war else "—", "U_jet": f"{U_jet:.0f}"}
    Z["A2"]["teksty"] = {"T_amb": f"{Z['A2']['T_amb']:.0f}", "t_T_amb": ms(Z["A2"]["t_T_amb_s"]), "e_H": f"{Z['A2']['e_H']:.3f}",
                         "dE_kJ": f"{Z['A2']['dE_J'] / 1e3:.1f}"}
    Z["A3"]["teksty"] = {"T_vol": f"{tv[0]:.0f}", "t_T_vol": ms(tv[1]), "T_mass": f"{tm[0]:.0f}", "t_T_mass": ms(tm[1])}
    Z["A4"]["teksty"] = {"T_max": f"{Z['A4']['T_max']:.0f}", "t_T_max": ms(Z["A4"]["t_T_max_s"])}
    _ZASTRZ[klucz] = copy.deepcopy(Z)
    return Z


def teksty_zastrzezen(Z: dict) -> dict:
    """[S15] teksty A1–A4 = szablony tabeli wypełnione tekstami liczb `zastrzezenia.json`."""
    return {a: S_(a, **Z[a]["teksty"]) for a in ("A1", "A2", "A3", "A4")}


ZASTRZ_FIGUR = {("combined", "przekroj"): ("A1", "A2", "A3", "A4"), ("combined", "ukos"): ("A2", "A3", "A4"),
                ("combined", "gora"): ("A2", "A3", "A4"), ("temperature", "przekroj"): ("A2", "A3", "A4"),
                ("temperature", "ukos"): ("A2", "A3", "A4"), ("temperature", "gora"): ("A2", "A3", "A4"),
                ("pressure", "przekroj"): ("A2",), ("pressure", "ukos"): ("A2",), ("pressure", "gora"): ("A2",)}   # [S15]


def kontrola_zastrzezen(Z_obl: dict, plik: Path, teksty_fig: dict) -> dict:
    """[K18] (a) `zastrzezenia.json` odczytany z dysku = liczby policzone z pól przed renderem; (b) teksty A1–A4 na figurach każdego
    filmu i ujęcia (ZASTRZ_FIGUR) = szablony §6 wypełnione wartościami z pliku (bez białych znaków)."""
    bl = []
    Zp = _J(plik)
    for a in ("A1", "A2", "A3", "A4"):
        if Zp.get(a, {}).get("teksty") != Z_obl[a]["teksty"]:
            bl.append(_k("E_ETYKIETA", a, f"zastrzezenia.json {a} {Zp.get(a, {}).get('teksty')} ≠ obliczone z pól {Z_obl[a]['teksty']}"))
    tz = teksty_zastrzezen(Zp)
    n = 0
    for (f, u), tx in teksty_fig.items():
        cal = "".join("".join(tx).split())
        for a in ZASTRZ_FIGUR.get((f, u), ()):
            n += 1
            if "".join(tz[a].split()) not in cal:
                bl.append(_k("E_ETYKIETA", f"{f}|{u}|{a}", f"film {f}, ujęcie {u}: brak tekstu {a} z zastrzezenia.json"))
    return {"n_sprawdzonych": n, "bledy": bl, "n_bledow": len(bl)}


# ======================= teksty po angielsku [S14] [K10] =======================
def _liczby(s: str) -> list[str]:
    """[K10 b] ciąg liczb tekstu: przecinek → kropka, spacje tysięcy usunięte."""
    return [re.sub(r"[ \u00a0\u202f]", "", x).replace(",", ".") for x in RE_LICZBA.findall(s)]


def teksty_zrodel_etykiet(runs: Path) -> dict:
    """[K10 a] teksty źródeł etykiet tabeli odczytane teraz (te same funkcje co C2c: k14_3b.etykiety, statusy_V3.csv)."""
    E0 = B.etykiety(runs)
    st = {r["wiersz"]: r for r in B.czytaj_csv(runs / B.R_K155B / "scena" / "statusy_V3.csv", sep=";")}
    return {"T": E0["T"], "E1": E0["E"]["E1"], "e_H": E0["e_H"], "zakres_u": E0["zakres_u"], "model_zastepczy": B.MODEL_ZASTEPCZY,
            "znany_blad": st["74"]["przyczyna_1_znany_blad"], "statusy_sufiks": STATUSY_SUFIKS_PL}


def jezyk(teksty: list[str]) -> list[str]:
    """[K10] teksty z polską literą albo rdzeniem z POLSKIE_RDZENIE (małe litery); kody błędów E_… to identyfikatory (jak `S2_luk`
    w CSV), pomijane przed sprawdzeniem."""
    bez = lambda s: re.sub(r"\{[^{}]*\}", "", re.sub(r"\bE_[A-Z0-9_]+", "", s))   # pola szablonu {…} to nazwy zmiennych
    return [s for s in teksty if (set(bez(s)) & POLSKIE_LITERY) or any(r in bez(s).lower() for r in POLSKIE_RDZENIE)]   # mutacja Z18


def kontrola_tekstow_en(runs: Path, teksty_filmow: dict, teksty_plansz: dict, napisy_pasa: list[str]) -> dict:
    """[K10] tabela §6: (a) tekst źródła teraz = tekst_zrodla; (b) ciąg liczb tekst_en = ciąg liczb tekst_zrodla; (c) tekst_en na
    figurach filmów z listy `filmy`; język: żaden tekst figur filmów, plansz i pasa bez polskich liter i rdzeni."""
    bl = []
    zr = teksty_zrodel_etykiet(runs)
    norm = lambda s: " ".join(str(s).split())
    po_filmie = {}
    for (f, u), tx in teksty_filmow.items():
        po_filmie.setdefault(f, []).extend(tx)
    for e in tab()["etykiety"]:
        i = e["id"]
        if norm(zr.get(i)) != norm(e["tekst_zrodla"]):
            bl.append(_k("E_ETYKIETA", i, f"{i}: tekst źródła ≠ tekst_zrodla tabeli"))
        if _liczby(e["tekst_en"]) != _liczby(e["tekst_zrodla"]):   # mutacja Z19
            bl.append(_k("E_ETYKIETA", i, f"{i}: liczby tekst_en {_liczby(e['tekst_en'])} ≠ źródło {_liczby(e['tekst_zrodla'])}"))
        for f in e["filmy"]:
            if f in po_filmie and "".join(e["tekst_en"].split()) not in "".join("".join(po_filmie[f]).split()):
                bl.append(_k("E_ETYKIETA", f"{i}|{f}", f"{i}: tekst_en nieobecny na figurach filmu {f}"))
    wsz = [s for tx in teksty_filmow.values() for s in tx] + [s for tx in teksty_plansz.values() for s in tx] + list(set(napisy_pasa))
    pl = jezyk(wsz)
    for s in pl[:10]:
        bl.append(_k("E_ETYKIETA", "jezyk", f"tekst po polsku: „{s[:80]}”"))
    return {"n_etykiet": len(tab()["etykiety"]), "n_tekstow": len(wsz), "n_polskich": len(pl), "bledy": bl, "n_bledow": len(bl)}


# ======================= skład klatek (matplotlib, figura trwała) =======================
def _osie_widoku(ax, ujecie: str, kam: dict, rozmiar, fs: float) -> None:
    """[S16] podziałka osi widoku w metrach z rzutu kamery równoległej (co 0,5 m): przekroj — y, z; gora — y (poziomo), x (w dół);
    ukos — bez podziałki (triada osi ParaView)."""
    wpx, hpx = rozmiar
    if ujecie == "ukos":
        ax.set_xticks([]), ax.set_yticks([])
        return
    siatka = np.arange(-3.0, 6.01, 0.5)
    if ujecie == "przekroj":
        kr = {"cel": kam["cel"], "skala_rownolegla": kam["skala"]}
        px = [(rzut(kr, rozmiar, y, 0.0)[0], y) for y in siatka]
        py = [(rzut(kr, rozmiar, 0.0, z)[1], z) for z in siatka]
        ox, oy = S_("os_y"), S_("os_z")
    else:
        px = [(rzut_gora(kam, rozmiar, 0.0, y)[0], y) for y in siatka]
        py = [(rzut_gora(kam, rozmiar, x, 0.0)[1], x) for x in siatka]
        ox, oy = S_("os_y"), S_("os_x")
    px = [(p, v) for p, v in px if 0 <= p <= wpx]
    py = [(p, v) for p, v in py if 0 <= p <= hpx]
    ax.set_xticks([p for p, _ in px], [f"{v:g}" for _, v in px])
    ax.set_yticks([p for p, _ in py], [f"{v:g}" for _, v in py])
    ax.tick_params(labelsize=fs, length=2, pad=1)
    ax.set_xlabel(ox, fontsize=fs, labelpad=1), ax.set_ylabel(oy, fontsize=fs, labelpad=1)


class Sklad:
    """Figura jednego filmu budowana raz; dla każdej chwili wymiana obrazów widoków, napisów i kursorów; kursory narysowane
    odczytywane z obiektów figury [K11]."""

    def __init__(self, film: str, ujecie: str, sc: dict, ser: dict, ser_max: dict, kamery: dict, geo: dict, blok: dict, A: dict):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.patheffects as pe
        import matplotlib.pyplot as plt
        self.plt, self.film, self.ujecie, self.sc = plt, film, ujecie, sc
        self.zebrane = set()
        self.fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
        fig = self.fig
        self.h1 = fig.text(0.005, 0.992, "", fontsize=12, va="top", weight="bold")
        self.h2 = fig.text(0.005, 0.966, "", fontsize=7.3, va="top")
        self.widoki, self.osie = {}, {}
        obw = [pe.withStroke(linewidth=2.5, foreground="w")]
        tyt = {"T": S_("tytul_T"), "dp_kPa": S_("tytul_dp", p0_kPa=f"{sc['p0_Pa'] / 1e3:.1f}"), "magU": S_("tytul_U")}
        comb = film == "combined"
        wid = WIDOKI_UJECIA[(film, ujecie)]
        if comb:   # [S13] przekroj: trzy widoki (jak C2c); ukos, gora: dwa duże widoki T i Δp
            szer = 1 / len(wid)
            pol = {n: [i * szer + 0.002, 0.46, szer - 0.004, 0.47] for i, n in enumerate(wid)}
            fs = 7.5 if len(wid) == 3 else 9
        else:   # [S11] film pojedynczy: duży widok tego samego przebiegu pvbatch i wykres z kursorem
            pol = {wid[0]: [0.022, 0.07, 0.515, 0.85]}
            fs = 10
        fs_t = 6 if comb and len(wid) == 3 else 8
        for n, box in pol.items():
            v = next(w for w in WIDOKI if w["nazwa"] == n)
            ax = fig.add_axes(box)
            ax.set_title(tyt[v["pole"]], fontsize=10 if comb else 12, pad=3)
            wp, hp = v["rozmiar"]
            im = ax.imshow(np.ones((hp, wp, 3)), interpolation="antialiased")
            kam = kamery[ujecie]
            _osie_widoku(ax, ujecie, kam, v["rozmiar"], fs_t)   # [S16]
            nak = []
            if ujecie == "przekroj":
                kr = {"cel": kam["cel"], "skala_rownolegla": kam["skala"]}
                for t_ in geo["napisy"]["przekroj"]:
                    nak.append(ax.text(*rzut(kr, v["rozmiar"], t_["pos"][1], t_["pos"][2]), t_["tekst"], fontsize=fs,
                                       color=t_.get("kolor", [0, 0, 0]), path_effects=obw, va="bottom"))
                for s in geo["sondy"]:
                    (y, z), (dy, dz) = s["punkt_m"][1:], s["przesuniecie_opisu_m"]
                    x0, y0 = rzut(kr, v["rozmiar"], y, z)
                    x1, y1 = rzut(kr, v["rozmiar"], y + dy, z + dz)
                    nak += ax.plot([x0, x1], [y0, y1], color="k", lw=0.6)
                    nak.append(ax.text(x1, y1, s["opis"], fontsize=fs, color="k", path_effects=obw,
                                       ha="right" if dy < 0 else "left", va="center"))
            elif ujecie == "gora":
                for t_ in geo["napisy"]["gora"]:
                    nak.append(ax.text(*rzut_gora(kam, v["rozmiar"], t_["pos"][0], t_["pos"][1]), t_["tekst"], fontsize=fs,
                                       color=t_.get("kolor", [0, 0, 0]), path_effects=obw, va="top"))
                for s in geo["sondy_3d"]:
                    x0, y0 = rzut_gora(kam, v["rozmiar"], s["punkt_3d_m"][0], s["punkt_3d_m"][1])
                    nak.append(ax.text(x0 + (-10 if s["punkt_3d_m"][1] > 1.5 else 10), y0 + 18, s["opis"], fontsize=fs, color="k",
                                       path_effects=obw, ha="right" if s["punkt_3d_m"][1] > 1.5 else "left", va="top"))
            barwy = ax.text(0.01, 0.01, "", transform=ax.transAxes, fontsize=fs, va="bottom", color="k", backgroundcolor="w")
            ramka = ax.text(0.5, 0.5, "", ha="center", va="center", fontsize=12, color="darkred", wrap=True, transform=ax.transAxes,
                            visible=False)
            self.widoki[n] = {"ax": ax, "im": im, "nak": nak, "barwy": barwy, "ramka": ramka}
        TA = teksty_zastrzezen(A)
        nch = sc["n_chwil_w_etykiecie"]
        if comb:
            self.info = fig.text(0.005, 0.418, "", fontsize=8.5, va="top")
            if "U" in pol:   # [S15] A1 pod widokiem |U| ujęcia przekroj
                fig.text(2 / 3 + 0.004, 0.418, B._zawin(TA["A1"], 108), fontsize=7.2, va="top", color="#5b2c00")
            sz_ = 0.205
            osie = [("p", S_("os_p"), S_("wykres_p"), [0.035, 0.215, sz_, 0.125]),
                    ("T", S_("os_T"), S_("wykres_T", n=nch), [0.035 + 0.247, 0.215, sz_, 0.125]),
                    ("theta", S_("os_theta"), S_("wykres_theta"), [0.035 + 2 * 0.247, 0.215, sz_, 0.125]),
                    ("u", S_("os_u"), S_("wykres_u"), [0.035 + 3 * 0.247, 0.215, sz_, 0.125])]
        elif film == "temperature":
            self.info = fig.text(0.585, 0.40, "", fontsize=10, va="top")
            osie = [("T", S_("os_T"), S_("wykres_T_film", n=nch), [0.59, 0.53, 0.39, 0.37])]
        else:
            self.info = fig.text(0.585, 0.40, "", fontsize=10, va="top")
            osie = [("pf", S_("os_p"), S_("wykres_pf_film"), [0.59, 0.53, 0.39, 0.37])]
        grupy = {"p": ser["p"], "T": ser["T"], "theta": ser["theta"], "u": ser["u"]}
        grupy["pf"] = {**{k: v for k, v in ser["p"].items() if not k.startswith("p̄ panelu")}, **ser_max}
        for k, yl, tt, box in osie:
            a = fig.add_axes(box)
            a.set_title(tt, fontsize=8.5 if comb else 11)
            o = {"ax": a, "serie": {}, "blok": a.text(0.02, 0.98, "", transform=a.transAxes, color="darkred", fontsize=8, va="top")}
            if k == "u" and blok.get("fea"):
                B._ramka_blokady(a, S_("ramka_blokady", kod=blok["fea"].split(":")[0]))
                self.osie[k] = o
                continue
            for nazwa, s in grupy[k].items():
                kol = next((c for z, c in B.KOLOR_STREFY.items() if z in nazwa), "#1f77b4")
                if nazwa.startswith("sonda"):
                    styl = dict(lw=0.7, ls=":" if film == "pressure" else "--")
                elif nazwa.startswith("T_max") or nazwa.startswith("Δp_max"):
                    styl = dict(lw=0.9, ls="--")
                else:
                    styl = dict(lw=1.4)
                (ln,) = a.plot(s["t"] * 1e3, s["v"], label=nazwa_en("serie", nazwa), color=kol, **styl)   # [S14] legenda z tabeli
                (kp,) = a.plot([], [], "ko", ms=3 if comb else 5)
                o["serie"][nazwa] = {"linia": ln, "punkt": kp}
            if k == "T":
                a.set_yscale("log")
            o["kursor"] = a.axvline(0.0, color="k", lw=1.2)
            a.set_xlabel(S_("os_t"), fontsize=8 if comb else 10), a.set_ylabel(yl, fontsize=8 if comb else 10)
            a.tick_params(labelsize=7 if comb else 9)
            a.grid(alpha=0.3)
            if comb:
                a.legend(fontsize=5.8, ncol=2 if k == "p" else 1, loc="best")
            else:   # film pojedynczy: legenda pod wykresem (nie zasłania krzywych)
                a.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13))
            self.osie[k] = o
        E = sc["etykiety_en"]
        st_T, st_E1, st_eH = S_("stopka_T", T=E["T"]), S_("stopka_E1", E1=E["E1"]), S_("stopka_eH", e_H=E["e_H"])
        st_u, st_s, st_b = S_("stopka_u", zakres_u=E["zakres_u"]), S_("stopka_status", statusy=sc["statusy_en"]), \
            S_("stopka_blad", znany_blad=E["znany_blad"])
        if comb:   # [S15] A3, A4 pod wykresem T; [S16] stopka w dwóch kolumnach (A2 w prawej)
            fig.text(0.035 + 0.247, 0.172, TA["A3"], fontsize=7.2, va="top", color="#5b2c00")
            fig.text(0.035 + 0.247, 0.155, TA["A4"], fontsize=7.2, va="top", color="#5b2c00")
            fig.text(0.005, 0.135, "\n".join(B._zawin(s, 172) for s in (st_T, st_E1, st_eH)), fontsize=6.6, va="top")
            fig.text(0.502, 0.135, "\n".join(B._zawin(s, 172) for s in (st_u, TA["A2"], st_s, st_b)), fontsize=6.6, va="top")
        elif film == "temperature":
            fig.text(0.585, 0.31, "\n".join(B._zawin(s, 120) for s in (st_T, TA["A3"], TA["A4"], TA["A2"], st_s, st_b)), fontsize=8,
                     va="top")
        else:
            fig.text(0.585, 0.31, "\n".join(B._zawin(s, 120) for s in (st_E1, st_eH, TA["A2"], st_b)), fontsize=8, va="top")
        self.blok_cfd = blok.get("cfd")
        # legendy: położenie „best” wyznaczone raz (bez punktów kursora) i zamrożone — bez skakania między klatkami filmu
        fig.canvas.draw()
        for o in self.osie.values():
            leg = o["ax"].get_legend()
            if leg is not None and comb:
                bb = leg.get_window_extent().transformed(o["ax"].transAxes.inverted())
                leg.set_loc((bb.x0, bb.y0))

    def klatka(self, plik: Path, ch: dict, d: dict | None) -> dict:
        """Skład klatki bazowej chwili ch (d: dane chwili po kontrolach; None = luka S10). Zwraca kursory narysowane [K11]."""
        sc = self.sc
        ts = ch["t"]
        self.wczytane = {}
        zr = sc["zrodlo_mocy"]
        akt = zr["t_od_s"] <= ts <= zr["t_do_s"]
        self.h1.set_text(S_("h1", t_ms=_ms(ts), P_MW=f"{zr['P_W'] / 1e6:.0f}", t_od_ms=f"{zr['t_od_s'] * 1e3:.0f}",
                            t_do_ms=f"{zr['t_do_s'] * 1e3:.0f}", kp=f"{sc['kp']:.4f}", stan=S_("stan_on" if akt else "stan_off")))
        self.h2.set_text(S_("h2", run_pola=sc["run_pola"], chwila=ch["chwila"] or "—", mesh_cfd=sc["mesh_cfd"], run_indeksu=sc["run_indeksu"],
                            zegar=sc["zegar"], run_fea=sc["run_fea"], run_id=sc["run_id"], film=self.film,
                            kamera=nazwa_en("ujecia", self.ujecie)) + (S_("skala_konf") if sc.get("skala_konf") else ""))
        for n, v in self.widoki.items():
            blok = S_("ramka_blokady", kod=self.blok_cfd.split(":")[0]) if self.blok_cfd else \
                (None if d is not None else S_("ramka_luki", t_ms=_ms(ts)))
            if blok:
                v["im"].set_visible(False)
                for a in v["nak"]:
                    a.set_visible(False)
                v["barwy"].set_text("")
                v["ramka"].set_text(blok)
                v["ramka"].set_visible(True)
                for s in v["ax"].spines.values():
                    s.set_color("darkred"), s.set_linewidth(2)
                continue
            import matplotlib.image as mpimg
            pw = d["render"] / next(w["plik"] for w in WIDOKI if w["nazwa"] == n)
            self.wczytane[n] = _sha(pw)   # [K15] SHA pliku widoku faktycznie wczytanego do tej klatki
            v["im"].set_data(mpimg.imread(pw))
            v["im"].set_visible(True)
            for a in v["nak"]:
                a.set_visible(True)
            v["ramka"].set_visible(False)
            for s in v["ax"].spines.values():
                s.set_color("k"), s.set_linewidth(0.8)
            w = d["barwy"][n]
            v["barwy"].set_text(S_("poza_skala", nb=w["barwa_ponizej"], na=w["barwa_powyzej"]))
        E = sc["etykiety_en"]
        if d is not None:
            uc = d["u_c_mm"]
            u_txt = S_("u_txt", uc=f"{uc:.3f}", pow=f"{B.POWIEKSZENIE_U:g}") if uc is not None else S_("u_txt_t0")
            if self.ujecie == "przekroj":
                info = S_("info", theta=f"{d['theta_deg']:.1f}", model_zastepczy=E["model_zastepczy"], u_txt=u_txt, mesh_fea=sc["mesh_fea"],
                          poza=", ".join(nazwa_en("sondy", s) for s in sc["sondy_poza_kadrem"]))
            else:
                info = S_("info_ukos" if self.ujecie == "ukos" else "info_gora", theta=f"{d['theta_deg']:.1f}",
                          model_zastepczy=E["model_zastepczy"], u_txt=u_txt)   # recenzja P6: góra = obrys klapy
        else:
            info = S_("info_luka", t_ms=_ms(ts))
        info = B._zawin(info, 205 if self.film == "combined" else 92)
        self.info.set_text(info)
        for k, o in self.osie.items():
            if "kursor" not in o:
                continue
            x_kur = ts * 1e3   # [K11] [S5] kursor w t chwili (mutacja Z2: chwila poprzednia)
            o["kursor"].set_xdata([x_kur, x_kur])
            blokady = []
            for nazwa, a in o["serie"].items():
                y = None if d is None else d["kursory"].get(nazwa)
                if d is not None and nazwa in d["blokady_serii"]:
                    blokady.append(nazwa)
                    y = None
                a["linia"].set_visible(not (d is not None and nazwa in d["blokady_serii"]))
                if y is None or not math.isfinite(y):
                    a["punkt"].set_data([], [])
                else:
                    a["punkt"].set_data([x_kur], [y])
            o["blok"].set_text("\n".join(S_("blokada_serii", seria=nazwa_en("serie", b)) for b in blokady))
        # [S8] [S10] stan blokad odczytany z obiektów figury (forma „blokada” przypadków X — recenzja XMUT-7)
        self.stan = {"widoki": {n: {"ramka": v["ramka"].get_text() if v["ramka"].get_visible() else None, "obraz": bool(v["im"].get_visible())}
                                for n, v in self.widoki.items()},
                     "serie": {nazwa: {"ramka": S_("blokada_serii", seria=nazwa_en("serie", nazwa)) in o["blok"].get_text(),
                                       "linia": bool(a["linia"].get_visible()), "punkt": len(a["punkt"].get_xdata()) > 0}
                               for o in self.osie.values() if "kursor" in o for nazwa, a in o["serie"].items()}}
        self.fig.savefig(plik, dpi=100)
        self.zebrane |= set(_teksty_figury(self.fig))   # [K10] teksty figury po składzie tej klatki
        return self.kursory_narysowane()

    def kursory_narysowane(self) -> dict:
        """[K11] kursor narysowany odczytany z obiektów figury po składzie: x linii kursora osi i (x, y) punktu każdej serii."""
        narys = {}
        for o in self.osie.values():
            if "kursor" not in o:
                continue
            x_lin = float(o["kursor"].get_xdata()[0])
            for nazwa, a in o["serie"].items():
                xs, ys = a["punkt"].get_xdata(), a["punkt"].get_ydata()
                narys[nazwa] = {"x_ms": x_lin, "y": float(ys[0]) if len(ys) else None, "x_punktu_ms": float(xs[0]) if len(xs) else None}
        return narys

    def teksty(self) -> list[str]:
        """[K10] teksty odczytane z obiektów figury po wszystkich klatkach ujęcia (zbiór; recenzja C2AB-3)."""
        return sorted(self.zebrane)

    def zamknij(self):
        self.plt.close(self.fig)


_FONT = {}


def _czcionka(rozm: int):
    from PIL import ImageFont
    if rozm not in _FONT:
        from matplotlib import font_manager
        _FONT[rozm] = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), rozm)
    return _FONT[rozm]


def klatka_wideo(baza: np.ndarray, napis: str) -> np.ndarray:
    """[S9] klatka wideo = klatka bazowa + pas napisu (biały pas PAS px u dołu, tekst DejaVu Sans 17 px)."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(baza[:, :, :3].copy())
    d = ImageDraw.Draw(im)
    d.rectangle([0, H_PX - PAS, W_PX - 1, H_PX - 1], fill=(255, 255, 255))
    d.text((8, H_PX - PAS + 5), napis, fill=(0, 0, 0), font=_czcionka(17))
    return np.asarray(im, dtype=np.uint8)


def _wczytaj(p: Path) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)


def zrodla_klatek(out: Path, wiersze: list[dict]):
    """Generator klatek wideo filmu (kolejność indeksu): klatka bazowa (wczytana raz na chwilę) + napis."""
    ost = (None, None)
    for w in wiersze:
        p = out / w["klatka_bazowa"]
        if ost[0] != p:
            ost = (p, _wczytaj(p))
        yield klatka_wideo(ost[1], w["napis"])


# ======================= MP4 [K14] [K15] =======================
def koduj(klatki, mp4: Path, cfg: dict) -> int:
    """H.264 libx264 yuv420p, bitexact, wejście RGB z potoku. Zwraca liczbę podanych klatek."""
    kd = cfg["kodek"]
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W_PX}x{H_PX}",
           "-framerate", str(int(cfg["fps"])), "-i", "-", "-c:v", "libx264", "-preset", str(kd["preset"]), "-crf", str(kd["crf"]),
           "-pix_fmt", "yuv420p", "-threads", str(kd["threads"]), "-fflags", "+bitexact", "-flags:v", "+bitexact",
           "-map_metadata", "-1", "-r", str(int(cfg["fps"])), str(mp4)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    n = 0
    for fr in klatki:
        p.stdin.write(fr.tobytes())
        n += 1
    p.stdin.close()
    err = p.stderr.read().decode("utf-8", "replace")
    if p.wait() != 0:
        raise K143cError("E_MP4", f"ffmpeg: {err[-300:]}")
    return n


def kontrola_mp4(mp4: Path, n_ocz: int, fps: int, zapis: Path | None = None) -> dict:
    """[K14] ffprobe w WSL (niezależny od kodera Windows): h264, yuv420p, 1920 × 1080, 30/1, liczba klatek, czas trwania."""
    from .wiz01_1 import DISTRO
    r = subprocess.run(["wsl", "-d", DISTRO, "--", "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,r_frame_rate,nb_read_frames,codec_name,pix_fmt", "-show_entries", "format=duration",
                        "-of", "json", B.wsl_path(mp4)], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    if r.returncode:
        return {"bledy": [_k("E_MP4", "ffprobe", f"ffprobe kod {r.returncode}: {r.stderr[-200:]}")]}
    j = json.loads(r.stdout)
    if zapis:
        zapis.write_text(r.stdout, encoding="utf-8")
    s, fm = j["streams"][0], j["format"]
    bl = []
    ocz = {"codec_name": "h264", "pix_fmt": "yuv420p", "width": W_PX, "height": H_PX, "r_frame_rate": "30/1"}   # spec. K14 / WIZ-01: 30 FPS (nie z konfiguracji)
    for k, v in ocz.items():
        if s.get(k) != v:
            bl.append(_k("E_MP4", k, f"{k} = {s.get(k)} ≠ {v}"))
    n = int(s.get("nb_read_frames", -1))
    if n != n_ocz:   # [K14] liczba klatek = indeks
        bl.append(_k("E_MP4", "nb_read_frames", f"{n} klatek ≠ indeks {n_ocz}"))
    d = float(fm["duration"])
    if not abs(d - n_ocz / fps) <= 1 / fps + 1e-9:
        bl.append(_k("E_MP4", "duration", f"czas {d} s ≠ {n_ocz}/{fps} s ± 1/{fps}"))
    return {"ffprobe": {**{k: s.get(k) for k in ocz}, "nb_read_frames": n, "duration": d}, "bledy": bl}


def dekoduj(mp4: Path):
    p = subprocess.Popen([ffmpeg_exe(), "-v", "error", "-i", str(mp4), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    n = W_PX * H_PX * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, dtype=np.uint8).reshape(H_PX, W_PX, 3)
    p.wait()


def _mse(a: np.ndarray, b: np.ndarray) -> float:
    d = a.astype(np.int16) - b.astype(np.int16)
    return float(np.mean(d.astype(np.int32) ** 2))


def kontrola_tresci_mp4(mp4: Path, out: Path, wiersze: list[dict]) -> dict:
    """[K15] każda klatka zdekodowana: PSNR ≥ 30 dB wobec swojej klatki źródłowej i bliżej (MSE) swojej niż sąsiedniej różnej chwili."""
    grupy = []   # (klucz klatki bazowej, pierwszy wiersz)
    for w in wiersze:
        if not grupy or grupy[-1][0] != w["klatka_bazowa"]:
            grupy.append((w["klatka_bazowa"], w))
    gi = {}
    for i, (k, _) in enumerate(grupy):
        gi.setdefault(k, i)
    pam = {}

    def zrodlo(w):
        k = (w["klatka_bazowa"], w["napis"])
        if k not in pam:
            if len(pam) > 12:
                pam.clear()
            pam[k] = klatka_wideo(_wczytaj(out / w["klatka_bazowa"]), w["napis"])
        return pam[k]

    bl, psnr_min, n, marg_min = [], float("inf"), 0, float("inf")
    for f, (fr, w) in enumerate(zip(dekoduj(mp4), wiersze)):
        n += 1
        own = _mse(fr, zrodlo(w))
        ps = 10 * math.log10(255.0 ** 2 / own) if own > 0 else float("inf")
        psnr_min = min(psnr_min, ps)
        i = gi[w["klatka_bazowa"]]
        sas = [grupy[k][1] for k in (i - 1, i + 1) if 0 <= k < len(grupy)]
        ms = [_mse(fr, zrodlo(s)) for s in sas]
        if ms:
            marg_min = min(marg_min, min(ms) - own)
        if not ps >= PSNR_MIN:
            bl.append(_k("E_MP4_TRESC", f"klatka {f}", f"PSNR {ps:.2f} dB < {PSNR_MIN} wobec klatki źródłowej {w['klatka_bazowa']}"))
        if ms and not own < min(ms):   # [K15] kryterium sąsiedztwa (kolejność)
            bl.append(_k("E_MP4_TRESC", f"klatka {f}", f"MSE wobec swojej klatki {own:.3f} ≥ wobec sąsiedniej {min(ms):.3f}"))
    if n != len(wiersze):
        bl.append(_k("E_MP4_TRESC", "liczba", f"zdekodowano {n} klatek ≠ indeks {len(wiersze)}"))
    return {"n_zdekodowanych": n, "psnr_min_dB": psnr_min, "margines_mse_min": marg_min, "bledy": bl[:30], "n_bledow": len(bl)}


# ======================= eksport [K17] =======================
def _vtu_tablice(p: Path) -> dict:
    """Tablice CellData z VTU ASCII (ElementTree)."""
    import xml.etree.ElementTree as ET
    r = ET.parse(p).getroot()
    out = {}
    for da in r.iter("DataArray"):
        nm = da.get("Name")
        if nm and da.get("format") == "ascii":
            out[nm] = np.array(da.text.split(), dtype=float)
    pc = next(r.iter("Piece"))
    out["_n_komorek"] = int(pc.get("NumberOfCells"))
    return out


def zapisz_pvd(eksport: Path, plan: dict) -> Path:
    p = eksport / "przekroj.pvd"
    L = ['<?xml version="1.0"?>', '<VTKFile type="Collection" version="0.1">', "  <Collection>"]
    for ch in plan["chwile"]:
        v = eksport / f"przekroj_{ch['katalog']}.vtu"
        if not ch["luka"] and v.is_file():   # [K17] wpis z SHA pliku VTU zapisanego przez pvbatch
            L.append(f'    <DataSet timestep="{ch["t"]!r}" part="0" file="{v.name}" sha256="{_sha(v)}"/>')
    L += ["  </Collection>", "</VTKFile>"]
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p


def kontrola_eksportu(eksport: Path, plan: dict, case: Path, render: Path, sk: dict, stan: dict | None) -> dict:
    """[K17] VTU chwili: liczba komórek = przekrój potoku, p i T ∈ float32(parser chwili), min/max = odczyt potoku; PVD; .pvsm."""
    import xml.etree.ElementTree as ET
    bl, out = [], {}
    for ch in plan["chwile"]:
        if ch["luka"]:
            continue
        od = _J(render / ch["katalog"] / "odczyt.json")
        p = eksport / f"przekroj_{ch['katalog']}.vtu"
        if not p.is_file():
            bl.append(_k("E_EKSPORT", ch["katalog"], f"brak {p.name}"))
            continue
        V = _vtu_tablice(p)
        e = {"n_komorek": V["_n_komorek"]}
        if V["_n_komorek"] != od["n_komorek_przekroju"]:
            bl.append(_k("E_EKSPORT", ch["katalog"], f"{p.name}: {V['_n_komorek']} komórek ≠ przekrój potoku {od['n_komorek_przekroju']}"))
        for f in ("p", "T"):
            a = A.internal(case / ch["chwila"] / f)
            zb = set(np.unique(a.astype(np.float32)).tolist())
            v = V[f].astype(np.float32)
            poza = int(sum(1 for x in v.tolist() if x not in zb))
            e[f"{f}_poza_parserem"] = poza
            if poza:
                bl.append(_k("E_EKSPORT", ch["katalog"], f"{p.name}: {poza} wartości {f} spoza pola chwili {ch['chwila']}"))
        f32 = np.float32   # VTU ASCII: float32 w najkrótszym zapisie; odczyt potoku: float64 z tej samej wartości float32
        for a in ("T", "dp_kPa"):   # min/max T i Δp (z p) = odczyt potoku (recenzja KONTROLE-11)
            if not (f32(V[a].min()) == f32(od[f"{a}_min"]) and f32(V[a].max()) == f32(od[f"{a}_max"])):
                bl.append(_k("E_EKSPORT", ch["katalog"],
                             f"{p.name}: min/max {a} {V[a].min()}/{V[a].max()} ≠ odczyt {od[f'{a}_min']}/{od[f'{a}_max']}"))
        out[ch["katalog"]] = e
    pvd = eksport / "przekroj.pvd"
    ds = [d for d in ET.parse(pvd).getroot().iter("DataSet")] if pvd.is_file() else []
    ok_ch = plan["chwile"]   # wpis dla każdej chwili planu (luka = brak wpisu = błąd; recenzja KONTROLE-1)
    if len(ds) != len(ok_ch) or any(abs(float(d.get("timestep")) - ch["t"]) > TOL_T or d.get("file") != f"przekroj_{ch['katalog']}.vtu"
                                    or not (eksport / d.get("file")).is_file() or d.get("sha256") != _sha(eksport / d.get("file"))
                                    for d, ch in zip(ds, ok_ch)):
        bl.append(_k("E_EKSPORT", "pvd", f"przekroj.pvd: {len(ds)} wpisów / czasy, pliki albo SHA niezgodne z chwilami"))
    if stan is not None:
        if not stan.get("czytniki") or stan["czytniki"][0]["n_chwil"] != stan["n_chwil_ocz"]:
            bl.append(_k("E_EKSPORT", "pvsm", f"stan: czytnik {stan.get('czytniki')} ≠ {stan['n_chwil_ocz']} chwil"))
        cs = stan.get("czas_stanu") or {}   # stan w chwili wskazanej (≈ 50 ms; recenzja PVBATCH-1)
        if "chwila_ocz" in stan and not all(isinstance(cs.get(k), float) and abs(cs[k] - stan["chwila_ocz"]) <= TOL_T
                                             for k in ("TimeKeeper", "AnimationTime")):
            bl.append(_k("E_EKSPORT", "pvsm", f"stan: czas {cs} ≠ chwila stanu {stan['chwila_ocz']}"))
        for pole, sk_k in (("T", "T"), ("dp_kPa", "dp_kPa"), ("magU", "U")):
            z = stan.get("tablice", {}).get(pole, {}).get("zakres")
            lo, hi = sk[sk_k]
            if not z or abs(z[0] - lo) > TOL_SKALI * abs(lo) + 1e-12 or abs(z[1] - hi) > TOL_SKALI * abs(hi) + 1e-12:
                bl.append(_k("E_EKSPORT", "pvsm", f"stan: zakres tablicy {pole} {z} ≠ S1 [{lo}, {hi}]"))
    return {"vtu": out, "n_pvd": len(ds), "stan": stan, "bledy": bl[:30], "n_bledow": len(bl)}


# ======================= film =======================
def _przebiegi_wejscia(zrodlo: Path, indeks_dir: Path, k154a: Path) -> dict:
    """[K4] przebiegi wejściowe filmu (plansze: pliki §3 sprawdzane SHA w K9, nie run_id)."""
    return {"pola": zrodlo.name, "indeks": indeks_dir.name, "fea": k154a.name, "etykieta_T": B.R_K153B, "zbieznosc": B.R_K153C,
            "u_T09": B.R_K154B, "statusy": B.R_K155B}


def kontrola_tabeli(runs: Path) -> dict:
    """[K10] przed renderem: tabela §6 (a) tekst źródła teraz = tekst_zrodla, (b) ciąg liczb tekst_en = źródło; język wszystkich
    tekstów angielskich tabeli (etykiety tekst_en, nazwy, szablony, plansze) — odmowa bez klatek."""
    T = tab()
    wsz = [e["tekst_en"] for e in T["etykiety"]] + [v for g in T["nazwy"].values() for v in g.values()]
    wsz += [v for v in T["szablony"].values()]
    _zbierz = lambda x: [x] if isinstance(x, str) else [s for y in (x.values() if isinstance(x, dict) else x) for s in _zbierz(y)]
    wsz += _zbierz(T["plansze"])
    r = kontrola_tekstow_en(runs, {}, {"tabela": wsz}, [])
    return r


def seria_theta_csv(p: Path, run_id_ocz: str) -> dict:
    """Seria θ z pliku CSV w radianach (T48-P): run_id każdego wiersza = przebieg filmu, inaczej E_RUN_ID; wynik w stopniach."""
    w = B.czytaj_csv(p)
    obce = sorted({r["run_id"] for r in w} - {run_id_ocz})
    if obce or not w:
        raise K143cError("E_RUN_ID", f"seria θ {p.name}: run_id {obce or 'brak wierszy'} ≠ {run_id_ocz}")
    return {"t": np.array([float(r["t_s"]) for r in w]), "v": np.degrees(np.array([float(r["theta_rad"]) for r in w])),
            "zrodlo": f"{run_id_ocz}/{p.parent.name}/{p.name} theta_rad", "run_id": run_id_ocz}


def film(runs: Path, out: Path, cfg: dict, run_id: str, zrodlo: Path | None = None, indeks_dir: Path | None = None,
         k154a: Path | None = None, mp4: bool = True, eksport: bool = False, stan: bool = False, theta_stopnie: bool = False,
         powiekszenie: float = B.POWIEKSZENIE_U, theta_seria: Path | None = None, widoki: list[str] | None = None,
         tempo_kf_napis: int | None = None, skala_nadpis: dict | None = None, slad_nadpis: Path | None = None,
         przesun_krzywa: bool = False, zastrz_po: dict | None = None) -> dict:
    """Pełny potok filmu: K0, K4, K2, K3, K10, A1–A4 (K18 a), plansze (K9), plan i K13 przed renderem; render (jeden pvbatch, K19);
    kontrole chwil; skład ujęć; K10 (c), K18 (b); MP4; eksport. Parametry testowe: przesun_krzywa (X20), zastrz_po (X23: tekst liczby
    A1–A4 zmieniony po obliczeniu, przed zapisem)."""
    runs = Path(runs)
    B.RUNS = runs
    zrodlo = Path(zrodlo or runs / cfg["zrodlo_pol"])
    indeks_dir = Path(indeks_dir or runs / B.R_INDEKS)
    k154a = Path(k154a or runs / B.R_K154A)
    out.mkdir(parents=True, exist_ok=True)
    demo = _J(ROOT / B.KARTA_DEMO)
    cfdk = _J(ROOT / B.KARTA_CFD)
    P0 = float(cfdk["fluid"]["initial_p_abs_Pa"])
    B.P0 = P0
    pocz = {"p": P0, "T": float(cfdk["fluid"]["initial_T_K"])}
    filmy = list(cfg["filmy"])
    plansze_on = "combined" in filmy and float(cfg["plansze_poczatkowe_s"]) > 0
    K = {}
    K["K4"] = B.kontrola_runid(runs, _przebiegi_wejscia(zrodlo, indeks_dir, k154a))   # [K4]
    if K["K4"]["pola"]["bledy"]:
        raise K143cError("E_RUN_ID", K["K4"]["pola"]["bledy"][0]["komunikat"])
    S = B.synchronizacja(indeks_dir)
    slad = B.czytaj_csv(slad_nadpis or zrodlo / "scena" / "klatki_pol.csv")
    plan = plan_klatek(cfg, slad)   # [K0]
    K["K0"] = {"n_chwil": len(plan["chwile"]), "dt_z": plan["dt_z"], "luki": [c["t"] for c in plan["chwile"] if c["luka"]], "bledy": []}
    K["K2"] = B.kontrola_mesh(zrodlo, indeks_dir, k154a)   # [K2]
    K["K3"] = B.kontrola_zegara(zrodlo, indeks_dir)   # [K3]
    blok = {}
    bl_cfd = K["K2"]["cfd"] + K["K3"]["bledy"] + K["K4"]["indeks"]["bledy"]
    if bl_cfd:
        blok["cfd"] = f"{bl_cfd[0]['kod']}: {bl_cfd[0]['komunikat']}"
    bl_fea = K["K2"]["fea"] + K["K4"]["fea"]["bledy"]
    if bl_fea:
        blok["fea"] = f"{bl_fea[0]['kod']}: {bl_fea[0]['komunikat']}"
    case = zrodlo / "cfd" / "P1" / "case"
    if cfg["skale"] == "S1":
        # [K1] [S1] skala S1 czyta wszystkie chwile śladu: najpierw SHA każdego pliku p, T, U = ślad (odmowa E_SLAD kontrolą,
        # nie wywrotką parsera — recenzja C2AB-1); błąd parsera modułów odebranych też jako E_SLAD
        for r in slad:
            for f in ("p", "T", "U"):
                pf = case / r["chwila"] / f
                if not pf.is_file() or _sha(pf) != r[f"sha256_{f}"]:
                    raise K143cError("E_SLAD", f"S1: plik {r['chwila']}/{f} ≠ SHA śladu klatki_pol.csv")
        try:
            sk = B.skale(case, [r["chwila"] for r in slad], P0,
                         klucz=tuple((r["chwila"], r["sha256_p"], r["sha256_T"], r["sha256_U"]) for r in slad))
        except (A.K143aError, B.K143bError) as e:
            raise K143cError("E_SLAD", f"S1: odczyt pól śladu: {e}")
    else:
        sk = {k: list(cfg["skale"][k]) for k in ("T", "dp_kPa", "U")}
    if theta_seria is not None:   # T48-P: plik CSV (run_id, sensor_id, t_s, theta_rad) → stopnie; run_id serii przed renderem
        theta_seria = seria_theta_csv(Path(theta_seria), run_id.split("/")[0])
    with pamiec_pp() as org_pp:
        ser = B.serie_klatki(zrodlo, S, k154a, P0)
        if theta_seria is not None:
            ser["theta"]["θ klapy"] = theta_seria
        pp_max = B.postprocessing(case, [f"{z}_max" for z in B.STREFY_SR])
        ser_max = {}
        for z, lab in (("przedzial_luku", "łuk"), ("przedzial_wylacznika", "wyłącznik"), ("otoczenie", "otoczenie")):
            t, v = B.kolumna(pp_max, f"{z}_max", "max(p)")
            ser_max[f"Δp_max {lab}"] = {"t": t, "v": (v - P0) / 1e3, "zrodlo": f"{zrodlo.name}/postProcessing/{z}_max max(p)"}
        # kontrola pamięci: odczyt bez pamięci = odczyt z pamięci (jedna funkcja)
        a0 = org_pp(case, ["panel"])["panel"]
        a1 = B.postprocessing(case, ["panel"])["panel"]
        K["pamiec_pp"] = {"zgodne": bool(np.array_equal(a0["t"], a1["t"]) and np.array_equal(a0["v"], a1["v"]))}
        if not K["pamiec_pp"]["zgodne"]:
            raise K143cError("E_ODCZYT", "pamięć postProcessing ≠ odczyt bez pamięci")
        E = B.etykiety(runs)
        sc = {"run_id": run_id, "run_pola": zrodlo.name, "run_indeksu": indeks_dir.name, "run_fea": k154a.name,
              "mesh_cfd": K["K2"]["mesh_id_cfd"], "mesh_fea": K["K2"]["mesh_id_fea"],
              "zegar": _J(indeks_dir / "indeks.json")["zegar"]["nazwa_krotka"], "zrodlo_mocy": cfdk["scenariusz_mocy"],
              "kp": float(cfdk["kp"]["wartosc"]), "skale": sk, "n_chwil_w_etykiecie": len(slad), "etykiety": E,
              "powiekszenie_u": B.POWIEKSZENIE_U, "skala_konf": cfg["skale"] != "S1"}
        st = B.czytaj_csv(runs / B.R_K155B / "scena" / "statusy_V3.csv", sep=";")
        sc["statusy"] = {r["wiersz"]: {k: r[k] for k in ("test", "wariant", "werdykt", "kod_M18", "przyczyna_1_znany_blad",
                                                           "etykieta_sceny", "zastrzezenie_T09")} for r in st}
        sc["statusy_krotko"] = "; ".join(f"w. {r['wiersz']} {r['test']} {r['wariant']}: {r['werdykt']}" for r in st) + \
            " " + STATUSY_SUFIKS_PL
        sc["znany_blad_krotko"] = st[0]["przyczyna_1_znany_blad"]
        # [K10] [S4] etykiety ze źródeł; liczba chwil = wiersze śladu (spec. §6 K10); tekst figury sprawdzany po składzie
        K["K10"] = B.kontrola_etykiet(sc, runs, len(slad))
        if K["K10"]["bledy"]:
            raise K143cError("E_ETYKIETA", K["K10"]["bledy"][0]["komunikat"])
        # [K10] [S14] tabela tekstów angielskich (a), (b) i język — przed renderem (odmowa bez klatek; X21, X22)
        K["K10"]["tabela"] = kontrola_tabeli(runs)
        if K["K10"]["tabela"]["bledy"]:
            raise K143cError("E_ETYKIETA", K["K10"]["tabela"]["bledy"][0]["komunikat"])
        EN = {e["id"]: e["tekst_en"] for e in tab()["etykiety"]}
        sc["etykiety_en"] = EN
        sc["p0_Pa"] = P0
        sc["statusy_en"] = "; ".join(S_("status_wiersz", wiersz=r["wiersz"], test=r["test"], wariant=nazwa_en("warianty_statusow", r["wariant"]),
                                        werdykt=r["werdykt"]) for r in st) + " " + EN["statusy_sufiks"]
        # [S15] [K18 a] zastrzeżenia A1–A4 z pól śladu (SHA sprawdzone wyżej przez S1) i funkcji solvera — przed renderem
        if cfg["skale"] == "S1":
            Z = zastrzezenia(case, slad, pp_max, strefy_komorek(case), demo, _J(ROOT / B.EH_JSON))
        else:
            raise K143cError("E_KONFIG", "zastrzeżenia A1–A4 wymagają skal S1 (SHA pól śladu sprawdzone)")
        Zz = copy.deepcopy(Z)
        for (a, k_), v in (zastrz_po or {}).items():   # X23: tekst liczby zmieniony po obliczeniu (parametr testowy)
            Zz[a]["teksty"][k_] = v
        (out / "zastrzezenia.json").write_text(json.dumps(Zz, ensure_ascii=False, indent=1), encoding="utf-8")
        Zp = _J(out / "zastrzezenia.json")
        K["K18"] = {"przed_renderem": [_k("E_ETYKIETA", a, f"zastrzezenia.json {a} {Zp[a]['teksty']} ≠ obliczone z pól {Z[a]['teksty']}")
                                       for a in ("A1", "A2", "A3", "A4") if Zp[a]["teksty"] != Z[a]["teksty"]]}
        if K["K18"]["przed_renderem"]:
            raise K143cError("E_ETYKIETA", K["K18"]["przed_renderem"][0]["komunikat"])
        # [S12′] [K9] plansze początkowe (tylko combined): liczby z plików §3, rysunek, SHA plansz do napisu pasa
        sha_pl, lp, rys = {}, None, None
        if plansze_on:
            dpl = out / "plansze"
            lp = liczby_plansz(runs, Zp)
            dpl.mkdir(parents=True, exist_ok=True)
            (dpl / "liczby_plansz.json").write_text(json.dumps(lp, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            rys = rysuj_plansze(runs, dpl, lp, run_id.split("/")[0], przesun_krzywa=przesun_krzywa)
            (dpl / "teksty_plansz.json").write_text(json.dumps(rys["teksty"], ensure_ascii=False, indent=1), encoding="utf-8")
            with open(dpl / "krzywe_plansz.csv", "w", encoding="utf-8", newline="") as fh:
                wr = csv.writer(fh)
                wr.writerow(["plansza", "plik", "i", "t_ms", "dp_kPa"])
                for k_, kr in rys["krzywe"].items():
                    for rel, d_ in kr.items():
                        for i_, (x_, y_) in enumerate(zip(d_["x"], d_["y"])):
                            wr.writerow([k_, rel, i_, repr(x_), repr(y_)])
            sha_pl = {k_: _sha(dpl / f"plansza_{k_}.png") for k_ in range(1, N_PLANSZ + 1)}
        wiersze = wiersze_indeksu(cfg, plan, filmy, tempo_kf_napis, sha_pl)
        K["K13"] = kontrola_sekwencji(wiersze, cfg, plan, filmy, sha_pl)   # [K13]
        if K["K13"]["bledy"]:
            raise K143cError(K["K13"]["bledy"][0]["kod"], K["K13"]["bledy"][0]["komunikat"], [b["kod"] for b in K["K13"]["bledy"]])
        # ---- dane chwil przed renderem: ślad [K1], θ, u_c, panel ----
        geo = geometria_sceny(demo, cfdk)
        L = float(_J(ROOT / "inputs/przypadki/V3-DEMO/zawias_B3.json")["L_m"])
        pvd_fea = _J(k154a / "scena" / "indeks.json")
        pc = B.czytaj_csv(k154a / "scena" / "indeks_czasu.csv")
        th_s = ser["theta"]["θ klapy"]
        u_s = ser["u"]["u_c środka panelu"]
        dane, kl_lista = {}, []
        for ch in plan["chwile"]:
            if ch["luka"]:
                continue
            try:
                K1 = B.kontrola_sladu(zrodlo, ch["chwila"], S)   # [K1]
            except B.K143bError as e:   # chwila planu jest wierszem śladu: brak t w indeksie = błąd K1 (odmowa E_SLAD), nie luka S10
                raise K143cError("E_SLAD", f"K1 chwili {ch['chwila']}: {e}")
            th = B.wartosc_w(th_s["t"], th_s["v"], ch["t"])
            if th is None:
                raise K143cError("E_BRAK_PROBKI", f"brak próbki θ w t = {ch['t']} s (bez uzupełniania)")
            uc = B.wartosc_w(u_s["t"], u_s["v"], ch["t"])
            k_in = plan_renderu(ch, th, demo, L, pc, k154a, pvd_fea, powiekszenie, theta_stopnie, bool(blok.get("fea")))
            if skala_nadpis and ch["chwila"] in skala_nadpis:   # X8: skala T tej klatki = min/max T tej klatki (S1 złamane)
                k_in["skale"] = {"T": B._skale(case, [ch["chwila"]], P0)["surowe"]["T"], "dp_kPa": sk["dp_kPa"], "U": sk["U"]}
            kl_lista.append(k_in)
            dane[ch["katalog"]] = {"K1": K1, "theta_deg": th, "u_c_mm": uc, "ch": ch}
        if any(c["luka"] for c in plan["chwile"]):   # luka po K1 (chwila poza indeksem): plan i indeks wierszy od nowa
            wiersze = wiersze_indeksu(cfg, plan, filmy, tempo_kf_napis, sha_pl)
        # ---- render: jeden proces pvbatch ----
        render = out / "render"
        wid = widoki or sorted({n for f in filmy for u in cfg["ujecia"][f] for n in WIDOKI_UJECIA[(f, u)]},
                               key=[w["nazwa"] for w in WIDOKI].index)
        kamery = {u: {k: cfg["kamery"][u][k] for k in ("pozycja", "cel", "gora", "skala")} for u in cfg["kamery"]}
        stan_plik = None
        if kl_lista and not blok.get("cfd"):
            render.mkdir(exist_ok=True)
            tag = f"{run_id}".replace("/", "_").replace(".", "_")
            caseW, K["K19"] = przygotuj_case(case, tag, [r["chwila"] for r in slad] if stan else [k["chwila"] for k in kl_lista])   # [K19]
            W = {"tryb": "render", "out": B.wsl_path(render), "case_foam": caseW, "p0_Pa": P0,
                 "n_komorek": int(A.internal(case / "0" / "V").size), "skale": {k: sk[k] for k in ("T", "dp_kPa", "U")},
                 "przekroj": {"origin": [B.PRZEKROJ_X, 1.0, 1.0], "normal": [1, 0, 0]},
                 "przekroj_z": {"origin": [B.PRZEKROJ_X, 1.0, Z_PRZEKROJU], "normal": [0, 0, 1]},   # [S13]
                 "kamery": kamery,   # [S2] [S13] kamera każdego ujęcia
                 "wektory": {"co_ktory": 3, "dlugosc_m": 0.07}, "obrysy": geo["obrysy"], "sondy": geo["sondy"],
                 "sondy_3d": geo["sondy_3d"], "widoki": [v for v in WIDOKI if v["nazwa"] in wid], "klatki": kl_lista}
            if eksport:
                (out / "eksport").mkdir(exist_ok=True)
                W["eksport"] = B.wsl_path(out / "eksport")
            if stan:
                ch_st = min(kl_lista, key=lambda k: abs(k["t"] - 0.05))
                stan_plik = out / "eksport" / "scena.pvsm"
                W["stan"] = {"chwila_s": ch_st["t"], "plik": B.wsl_path(stan_plik)}
            (render / "wejscie.json").write_text(json.dumps(W, ensure_ascii=False, indent=1), encoding="utf-8")
            kod = pvbatch(render / "wejscie.json", render / "pvbatch.log")
            if kod:
                b = render / "scena_blad.json"
                raise K143cError(_J(b)["kod"] if b.is_file() else "E_PVBATCH", f"pvbatch kod {kod}")
        # ---- kontrole chwil po renderze ----
        strefy = strefy_komorek(case)
        V_kom = A.internal(case / "0" / "V")
        n_kom = int(V_kom.size)
        theta0_deg = math.degrees(float(_J(ROOT / "inputs/przypadki/V3-DEMO/zawias_B3.json")["theta0_rad"]))
        skala_u = float(np.nanmax(u_s["v"]) - np.nanmin(u_s["v"])) / 1e3
        K["chwile"] = {}
        kody_odmowy = []
        for kat, d in dane.items():
            ch = d["ch"]
            kc = {"t_s": ch["t"], "chwila": ch["chwila"], "K1": d["K1"]["status"]}
            # wykresy (K5, K5b, kursory) nie zależą od renderu: liczone także przy blokadzie widoków 3D (jak C2b)
            kc["K5b"] = kontrola_maksimow(case, ch["chwila"], pp_max, strefy, n_kom, pocz)   # [K5b]
            sc_ = {g: {n: dict(s) for n, s in D.items()} for g, D in ser.items()}
            kc["K5"] = B.kontrola_kursora(sc_, S, zrodlo, k154a, ch["t"], P0)   # [K5]
            kc["K5"]["uzup"] = kontrola_kursora_uzup(kc["K5"], sc_, case, ch["chwila"], ch["t"], strefy, V_kom, n_kom, theta0_deg)   # [K5]
            kc["K5"]["bledy"] = kc["K5"]["bledy"] + kc["K5"]["uzup"]["bledy"]
            if theta_seria is not None:
                kc["K5"]["bledy"] = [b for b in kc["K5"]["bledy"] if b["kontrola"] != "θ klapy"]
            d["kursory"] = {n: s.get("kursor") for g in sc_.values() for n, s in g.items()}
            for n, s in ser_max.items():
                d["kursory"][n] = B.wartosc_w(s["t"], s["v"], ch["t"])
            d["blokady_serii"] = {b["kontrola"] for b in kc["K5"]["bledy"]}
            d["blokady_serii"] |= {f"Δp_max {dict(przedzial_luku='łuk', przedzial_wylacznika='wyłącznik', otoczenie='otoczenie')[b['kontrola'].split('|')[0]]}"
                                   for b in kc["K5b"]["bledy"] if b["kontrola"].endswith("max(p)")}
            d["blokady_serii"] |= {f"T_max {dict(przedzial_luku='łuk', przedzial_wylacznika='wyłącznik', otoczenie='otoczenie')[b['kontrola'].split('|')[0]]}"
                                   for b in kc["K5b"]["bledy"] if b["kontrola"].endswith("max(T)")}
            kc["bledy_blokady"] = [b["kod"] for b in kc["K5"]["bledy"] + kc["K5b"]["bledy"]]
            kc["blokady_serii"] = sorted(d["blokady_serii"])
            if blok.get("cfd"):   # [K2] [K3] blokada widoków 3D: bez kontroli renderu (ramka S8)
                kc["kody"] = sorted({b["kod"] for k in ("K5", "K5b") for b in kc[k]["bledy"]})
                K["chwile"][kat] = kc
                continue
            od = _J(render / kat / "odczyt.json")
            d["render"] = render / kat
            kc["K6"] = B.kontrola_klapy(od["klapa"], math.radians(d["theta_deg"]), demo)   # [K6]
            kc["K7"] = B.kontrola_barw(od, wid)   # [K7]
            kc["K16"] = kontrola_stalych_skal(od, wid, sk)   # [K16]
            kc["K8"] = B.kontrola_pola(case, ch["chwila"], render / kat / "pv_pola.npz", pocz)   # [K8]
            kc["K8"]["render"] = kontrola_renderu_chwili(od, wid, ch["t"], kamery)   # [K8] obraz z danych tej chwili, kamera ujęcia
            kc["K8"]["bledy"] = kc["K8"]["bledy"] + kc["K8"]["render"]["bledy"]
            if od.get("panel") and d["u_c_mm"] is not None:
                kc["K12"] = B.kontrola_panelu(od["panel"], d["u_c_mm"] / 1e3, skala_u)   # [K12]
            d["barwy"] = kc["K7"]["widoki"]
            for k in ("K6", "K7", "K16", "K8", "K12"):
                if k in kc and kc[k]["bledy"]:
                    kody_odmowy += [b["kod"] for b in kc[k]["bledy"]]
            kc["kody"] = sorted({b["kod"] for k in ("K5", "K5b", "K6", "K7", "K16", "K8", "K12") if k in kc for b in kc[k]["bledy"]})
            K["chwile"][kat] = kc
        if kody_odmowy:   # odmowa po renderze: bez klatek i bez PNG widoków (spec. §9)
            kody_wszystkie = sorted({k for kc in K["chwile"].values() for k in kc.get("kody", [])})
            for p in render.rglob("widok_*.png"):
                p.unlink()
            err = K143cError(kody_odmowy[0], f"kontrole chwil: {sorted(set(kody_odmowy))}", kody_wszystkie)
            err.K = {k: v for k, v in K.items() if k != "wiersze"}   # kontrole do diagnozy w results.json
            raise err
        # ---- skład klatek bazowych ----
        sc["sondy_poza_kadrem"] = geo["sondy_poza_kadrem"]
        narysowane = {}
        wczytane = {}
        bazy = {}
        teksty_fig = {}
        if widoki is None:
            for f in filmy:
                for u in cfg["ujecia"][f]:   # [S13] ujęcia w kolejności konfiguracji
                    (out / "klatki" / f / u).mkdir(parents=True, exist_ok=True)
                    sk_f = Sklad(f, u, sc, ser, ser_max, kamery, geo, blok, Zp)
                    for ch in plan["chwile"]:
                        p = out / "klatki" / f / u / f"k_{ch['katalog']}.png"
                        d = dane.get(ch["katalog"]) if not ch["luka"] else None
                        n_ = sk_f.klatka(p, ch, d)
                        narysowane[(f, u, ch["katalog"])] = n_
                        wczytane[(f, u, ch["katalog"])] = dict(sk_f.wczytane)
                        bazy[(f, u, ch["katalog"])] = p
                        K.setdefault("naglowki", {})[f"{f}|{u}|{ch['katalog']}"] = sk_f.h1.get_text()   # napis t klatki (T48-P)
                        K.setdefault("figury_blokad", {})[f"{f}|{u}|{ch['katalog']}"] = sk_f.stan
                    teksty_fig[(f, u)] = sk_f.teksty()
                    sk_f.zamknij()
            (out / "teksty_figur.json").write_text(json.dumps({f"{f}|{u}": t for (f, u), t in teksty_fig.items()}, ensure_ascii=False,
                                                              indent=1), encoding="utf-8")
            if plansze_on:   # [S12′] [K9] klatki bazowe plansz (PNG planszy na tle 1920 × 1080)
                for k_ in range(1, N_PLANSZ + 1):
                    p = out / "klatki" / "combined" / f"plansza_{k_}.png"
                    klatka_bazowa_planszy(out / "plansze" / f"plansza_{k_}.png", p)
                    bazy[("combined", "", f"plansza_{k_}")] = p
                K["K9"] = kontrola_plansz(runs, lp, rys, out / "plansze",
                                          {k_: bazy[("combined", "", f"plansza_{k_}")] for k_ in range(1, N_PLANSZ + 1)})
            # [K10] teksty figur ujęć: (c) tekst_en etykiet na figurach filmów, język (figury, plansze, pas), liczba chwil wykresu T
            K["K10"]["teksty_en"] = kontrola_tekstow_en(runs, teksty_fig, (rys or {}).get("teksty", {}), [w["napis"] for w in wiersze])
            for (f, u), tx in teksty_fig.items():
                if f in ("combined", "temperature"):
                    wT = S_("wykres_T" if f == "combined" else "wykres_T_film", n=len(slad))
                    if "".join(wT.split()) not in "".join("".join(tx).split()):
                        K["K10"]["teksty_en"]["bledy"].append(_k("E_ETYKIETA", f"{f}|{u}", f"film {f}/{u}: brak „{wT}” (liczba chwil = ślad)"))
            K["K18"].update(kontrola_zastrzezen(Z, out / "zastrzezenia.json", teksty_fig))   # [K18 b]
            K["K18"]["bledy"] = K["K18"]["przed_renderem"] + K["K18"]["bledy"]
            bl_t = K["K10"]["teksty_en"]["bledy"] + K["K18"]["bledy"]
            if bl_t:   # odmowa po składzie: bez klatek (jak odmowa po renderze, spec. C2c §9)
                for p in list((out / "klatki").rglob("*.png")) + list(render.rglob("widok_*.png")):   # recenzja P5
                    p.unlink()
                err = K143cError("E_ETYKIETA", bl_t[0]["komunikat"], [b["kod"] for b in bl_t])
                err.K = {k: v for k, v in K.items() if k != "wiersze"}
                raise err
        # ---- [K11] kursor narysowany = kursor chwili ----
        bl11 = []
        for (f, u, kat), n_ in narysowane.items():
            d = dane.get(kat)
            if d is None:
                continue
            for nazwa, a in n_.items():
                ocz = d["kursory"].get(nazwa)
                if nazwa in d["blokady_serii"]:
                    ocz = None
                if abs(a["x_ms"] - d["ch"]["t"] * 1e3) > 1e-9 or (ocz is None) != (a["y"] is None) or \
                        (ocz is not None and (a["y"] != ocz or abs(a["x_punktu_ms"] - d["ch"]["t"] * 1e3) > 1e-9)):
                    bl11.append(_k("E_WARTOSC", f"{f}|{u}|{kat}|{nazwa}", f"kursor narysowany ({a}) ≠ kursor chwili t = {d['ch']['t']} ({ocz})"))
        K["K11"] = {"bledy": bl11[:30], "n_bledow": len(bl11)}
        # ---- indeks klatek z SHA ----
        sha_w = {}
        for kat, d in dane.items():
            if "render" in d:
                sha_w[kat] = hashlib.sha256("".join(_sha(d["render"] / v["plik"]) for v in WIDOKI if v["nazwa"] in wid).encode()).hexdigest()
        sha_b = {k: _sha(p) for k, p in bazy.items()}
        slad_po = {r["chwila"]: r for r in slad}
        zabl = set((lp or {}).get("zablokowane", []))
        kody_zabl = {k: sorted({b["kod"] for b in (lp or {}).get("bledy", []) if b["kontrola"] in PLANSZE_ZRODLA[k]
                                or (k == 4 and b["kontrola"] == "NIST")}) or ["E_SHA"] for k in zabl}   # recenzja P4
        bl9_pl = {b["kontrola"] for b in K.get("K9", {}).get("bledy", []) if b["kontrola"].startswith("plansza_")}
        for w in wiersze:
            kb = (w["film"], w["ujecie"], w["katalog"])
            w["klatka_bazowa"] = bazy[kb].relative_to(out).as_posix() if kb in bazy else ""
            w["sha256_klatki_bazowej"] = sha_b.get(kb, "")
            w["render"] = f"render/{w['katalog']}" if w["katalog"] in sha_w else ""
            wz = wczytane.get(kb, {})   # [K15] widoki faktycznie wczytane przez skład tego filmu w tej chwili
            w["sha256_widokow"] = hashlib.sha256("".join(f"{n}:{wz[n]};" for n in sorted(wz)).encode()).hexdigest() if wz else ""
            r = slad_po.get(w["chwila"]) if w["rodzaj"] == "pola" else None
            for f in ("p", "T", "U"):
                w[f"sha256_{f}"] = r[f"sha256_{f}"] if r else ""
            kc = K["chwile"].get(w["katalog"], {})
            w["blokady"] = ";".join(sorted(set(kc.get("bledy_blokady", []) + (["E_BRAK_CHWILI"] if w["rodzaj"] == "luka" else []) +
                                               ([blok["cfd"].split(":")[0]] if blok.get("cfd") and w["rodzaj"] != "plansza" else []) +
                                               (kody_zabl[int(w["katalog"][-1])] if w["rodzaj"] == "plansza" and int(w["katalog"][-1]) in zabl else []) +
                                               (["E_WARTOSC"] if w["rodzaj"] == "plansza" and w["katalog"] in bl9_pl else []))))
        K["wiersze"] = wiersze
        if widoki is None and wiersze and all(w["klatka_bazowa"] for w in wiersze):
            kol = list(wiersze[0].keys())
            with open(out / "indeks_klatek.csv", "w", encoding="utf-8", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=kol)
                wr.writeheader()
                wr.writerows(wiersze)
        # ---- dane wykresów i kursory [K11] ----
        wyk = {"klatka_p": {"jednostka": "kPa", "serie": ser["p"]}, "klatka_T": {"jednostka": "K", "serie": ser["T"]},
               "klatka_theta": {"jednostka": "°", "serie": ser["theta"]}, "klatka_u": {"jednostka": "mm", "serie": ser["u"]},
               "film_dp_max": {"jednostka": "kPa", "serie": ser_max}}
        K["K11"]["n_punktow"] = B.wykresy_dane(out / "wykresy_dane.csv", wyk)
        if narysowane:
            K["K11"]["n_kursorow"] = kursory_csv(out / "kursory.csv", narysowane, dane)
        # ---- MP4 [K14] [K15] ----
        if mp4 and widoki is None:
            (out / "film").mkdir(exist_ok=True)
            K["K14"], K["K15"] = {}, {}
            for f in filmy:
                W_f = [w for w in wiersze if w["film"] == f]
                mp = out / "film" / PLIK_FILMU[f]
                n = koduj(zrodla_klatek(out, W_f), mp, cfg)
                with tempfile.TemporaryDirectory() as td:   # powtarzalność: drugie kodowanie tym samym poleceniem
                    mp2 = Path(td) / mp.name
                    koduj(zrodla_klatek(out, W_f), mp2, cfg)
                    s1, s2 = _sha(mp), _sha(mp2)
                k14 = kontrola_mp4(mp, len(W_f), int(cfg["fps"]), out / "film" / f"ffprobe_{f}.json")
                k14.update(n_podanych=n, sha256=s1, sha256_powtorki=s2)
                if s1 != s2:
                    k14["bledy"].append(_k("E_MP4", "powtarzalnosc", f"drugie kodowanie: SHA {s2[:16]} ≠ {s1[:16]}"))
                K["K14"][f] = k14
                K["K15"][f] = kontrola_tresci_mp4(mp, out, W_f)
            # [K15] trzy filmy: dla chwili j te same pliki widoków
            # (recenzja KONTROLE-3: SHA pliku wczytanego przez skład każdego filmu = plik render/<chwila> tego samego przebiegu pvbatch)
            blx = []
            for (f, u, kat), wz in sorted(wczytane.items()):
                d = dane.get(kat)
                if d is None or "render" not in d:
                    continue
                for n in WIDOKI_UJECIA[(f, u)]:
                    plik = next(v["plik"] for v in WIDOKI if v["nazwa"] == n)
                    if wz.get(n) != _sha(d["render"] / plik):
                        blx.append(_k("E_MP4_TRESC", f"{f}|{u}|{kat}|{n}",
                                      f"film {f}/{u}, chwila {kat}: widok {n} wczytany {wz.get(n)} ≠ render/{kat}/{plik}"))
            K["K15"]["_widoki_wspolne"] = {"bledy": blx, "n_sprawdzonych": sum(len(WIDOKI_UJECIA[(f, u)]) for (f, u, _k_) in wczytane)}
        # ---- eksport [K17] ----
        if eksport and kl_lista and not blok.get("cfd"):
            zapisz_pvd(out / "eksport", plan)
            st_od = None
            if stan and stan_plik is not None and stan_plik.is_file():
                Ws = {"tryb": "stan", "out": B.wsl_path(out / "eksport"), "pvsm": B.wsl_path(stan_plik)}
                (render / "wejscie_stan.json").write_text(json.dumps(Ws, ensure_ascii=False, indent=1), encoding="utf-8")
                kod = pvbatch(render / "wejscie_stan.json", render / "pvbatch_stan.log", timeout=1800)
                st_od = _J(out / "eksport" / "stan_odczyt.json") if kod == 0 else {"czytniki": [], "tablice": {}, "kod": kod}
                st_od["n_chwil_ocz"] = len(slad)
                st_od["chwila_ocz"] = W["stan"]["chwila_s"]
            elif stan:
                st_od = {"czytniki": [], "tablice": {}, "n_chwil_ocz": len(slad), "brak_pliku": True}
            K["K17"] = kontrola_eksportu(out / "eksport", plan, case, render, sk, st_od)
        K["plan"] = {"chwile": plan["chwile"], "dt_z": plan["dt_z"], "widoki": wid, "skale": sk, "blokady": blok}
        K["sc"] = {k: v for k, v in sc.items() if k not in ("statusy",)}
        K["dane_chwil"] = {kat: {"theta_deg": d["theta_deg"], "u_c_mm": d["u_c_mm"], "kursory": d.get("kursory"),
                                 "blokady_serii": sorted(d.get("blokady_serii", []))} for kat, d in dane.items()}
    return K


# ======================= przypadki X, T48-P =======================
def _korzen(runs: Path, d: Path, kopiuj: dict, dodatkowe=PRZEBIEGI_PLANSZ) -> Path:
    """Korzeń przebiegów przypadku X: INDEX.jsonl + dowiązania (junction) katalogów, kopie tylko mutowanych przebiegów."""
    root = d / "korzen"
    root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(runs / "INDEX.jsonl", root / "INDEX.jsonl")
    for rid in (B.R_POLA, B.R_INDEKS, B.R_K153B, B.R_K153C, B.R_K154A, B.R_K154B, B.R_K155B) + tuple(dodatkowe):
        if rid in kopiuj:
            continue
        lnk = root / rid
        if not lnk.exists():
            subprocess.run(["cmd", "/c", "mklink", "/J", str(lnk), str(runs / rid)], capture_output=True)
    for rid, fn in kopiuj.items():
        fn(runs / rid, root / rid)
    return root


def _kopia_indeksu(src: Path, dst: Path, mut) -> None:
    """Kopia przebiegu indeksu K14.2 (całe drzewo, jak C2b X3/X6), potem mutacja."""
    shutil.copytree(src, dst)
    mut(dst)


def _okno_x() -> list[str]:
    return ["0.049", "0.05", "0.051"]


def _forma_blokady(K: dict) -> dict:
    """Forma „blokada” (spec. §9) z obiektów figury: widok zablokowany (CFD albo luka S10) = ramka widoczna i obraz ukryty;
    seria zablokowana w chwili = napis BLOKADA w osi, linia i punkt kursora niewidoczne (recenzja XMUT-7)."""
    bl, n = [], 0
    luki = {c["katalog"] for c in K["plan"]["chwile"] if c["luka"]}
    cfd = bool(K["plan"]["blokady"].get("cfd"))
    for key, st in K.get("figury_blokad", {}).items():
        f, u, kat = key.split("|")
        if cfd or kat in luki:
            for nw, w in st["widoki"].items():
                n += 1
                if not w["ramka"] or w["obraz"]:
                    bl.append(f"{key} widok {nw}: ramka {w['ramka']!r}, obraz widoczny {w['obraz']}")
        for s in K["chwile"].get(kat, {}).get("blokady_serii", []):
            v = st["serie"].get(s)
            if v is None:
                continue
            n += 1
            if not v["ramka"] or v["linia"] or v["punkt"]:
                bl.append(f"{key} seria {s}: napis BLOKADA {v['ramka']}, linia {v['linia']}, punkt {v['punkt']}")
    return {"n_sprawdzonych": n, "bledy": bl[:20], "n_bledow": len(bl)}


def _uruchom_plansze(X: dict, xd: Path, nazwa: str, oczek: str, korzen: Path, cfg: dict, out: Path, **kw) -> None:
    """[K9] przypadek X plansz (X10, X20): forma „blokada” = klatki plansz w filmie, kod w indeksie przy planszy 1, plansze 2–4 bez
    blokady; X10 (E_SHA): plansza 1 bez krzywych, z ramką BLOCKED (tekst z obiektów figury)."""
    d = xd / nazwa
    d.mkdir(parents=True, exist_ok=True)
    try:
        K = film(korzen, d / "film", cfg, run_id=f"{out.name}/X/{nazwa}", mp4=False, **kw)
        K9 = K.get("K9", {})
        kody = sorted({b["kod"] for b in K9.get("bledy", [])})
        bl1 = sorted({x for r in K["wiersze"] if r["katalog"] == "plansza_1" for x in r["blokady"].split(";") if x})
        bl_inne = sorted({x for r in K["wiersze"] if r["rodzaj"] == "plansza" and r["katalog"] != "plansza_1"
                          for x in r["blokady"].split(";") if x})
        tp = _J(d / "film" / "plansze" / "teksty_plansz.json")["1"]
        kr = list(csv.DictReader(open(d / "film" / "plansze" / "krzywe_plansz.csv", encoding="utf-8")))
        n_png = len(list((d / "film" / "klatki" / "combined").glob("plansza_*.png")))
        w = {"odmowa": False, "kody": kody, "blokady_plansza_1": bl1, "blokady_plansz_2_4": bl_inne, "n_klatek_png": n_png,
             "zablokowane": K9.get("zablokowane"), "n_punktow_krzywych_planszy_1": sum(r["plansza"] == "1" for r in kr)}
        ok = oczek in kody and oczek in bl1 and not bl_inne and n_png == N_PLANSZ
        if oczek == "E_SHA":
            ok = ok and K9.get("zablokowane") == [1] and w["n_punktow_krzywych_planszy_1"] == 0 and \
                any(S_("ramka_blokady", kod="E_SHA") in t for t in tp)
    except K143cError as e:
        w, ok = {"odmowa": True, "kody": e.kody, "komunikat": str(e)}, False
    w.update(oczekiwany=oczek, forma="blokada", status="PASS" if ok else "FAIL")
    (d / "X.json").write_text(json.dumps(w, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    X[nazwa] = w


def przypadki_x(runs: Path, out: Path, konf: Path) -> dict:
    """X1–X19 (spec. §8–§9) na krótkim oknie 0,049–0,051 s."""
    X = {}
    xd = out / "X"
    cfg_x = konfiguracja(konf, KONF_X)

    def zapisz(nazwa, wynik):
        (xd / nazwa).mkdir(parents=True, exist_ok=True)
        (xd / nazwa / "X.json").write_text(json.dumps(wynik, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        X[nazwa] = wynik

    def uruchom(nazwa, oczek, forma, cfg=None, korzen=None, **kw):
        d = xd / nazwa
        d.mkdir(parents=True, exist_ok=True)
        try:
            K = film(korzen or runs, d / "film", cfg or cfg_x, run_id=f"{out.name}/X/{nazwa}", mp4=False, **kw)
            kody = sorted({b["kod"] for kc in K.get("chwile", {}).values() for k in ("K5", "K5b") if k in kc for b in kc[k]["bledy"]}
                          | ({K["K2"]["cfd"][0]["kod"]} if K["K2"]["cfd"] else set()) | {b["kod"] for b in K["K3"]["bledy"]}
                          | ({"E_BRAK_CHWILI"} if any(c["luka"] for c in K["plan"]["chwile"]) else set())
                          | {b["kod"] for b in K.get("K9", {}).get("bledy", [])})
            klatki = sorted(p.relative_to(d).as_posix() for p in (d / "film" / "klatki").rglob("*.png")) if (d / "film" / "klatki").exists() else []
            w = {"odmowa": False, "kody": kody, "n_klatek_png": len(klatki),
                 "blokady_w_indeksie": sorted({x for r in K["wiersze"] for x in r["blokady"].split(";") if x}),
                 "forma_blokady": _forma_blokady(K)}
        except K143cError as e:
            klatki = sorted(p.name for p in (d / "film").rglob("*.png")) if (d / "film").exists() else []   # tylko wyjście przypadku (korzen/ = dowiązania)
            w = {"odmowa": True, "kody": e.kody, "komunikat": str(e), "n_klatek_png": len(klatki)}
        w.update(oczekiwany=oczek, forma=forma)
        ok = oczek in w["kody"]
        if forma == "odmowa":
            ok = ok and w["odmowa"] and w["n_klatek_png"] == 0
        else:   # blokada: klatki z ramką, kod w indeksie
            fb = w.get("forma_blokady") or {}
            ok = ok and not w["odmowa"] and w["n_klatek_png"] > 0 and oczek in w.get("blokady_w_indeksie", []) and \
                fb.get("n_sprawdzonych", 0) > 0 and not fb.get("bledy")
        w["status"] = "PASS" if ok else "FAIL"
        zapisz(nazwa, w)

    tst = "0.05"

    def x1(dst):   # ślad bez wiersza 0,05 s (luka S10)
        B._kopia_pol(runs / B.R_POLA, dst, _okno_x())
        p = dst / "scena/klatki_pol.csv"
        L = p.read_text(encoding="utf-8").splitlines()
        h = L[0].split(",")
        L = [L[0]] + [x for x in L[1:] if x.split(",")[h.index("chwila")] != tst]
        p.write_text("\n".join(L) + "\n", encoding="utf-8")
    uruchom("X1", "E_BRAK_CHWILI", "blokada", korzen=_korzen(runs, xd / "X1", {B.R_POLA: lambda s, d: x1(d)}))

    def x2(dst):
        B._kopia_pol(runs / B.R_POLA, dst, _okno_x())
        p = dst / "cfd/P1/case" / tst / "T"
        b = bytearray(p.read_bytes())   # cyfra pierwszej wartości listy (plik formalnie poprawny; recenzja XMUT-3: nie znak '\n')
        k = b.index(b"(", b.index(b"internalField")) + 1
        while not chr(b[k]).isdigit():
            k += 1
        b[k] = ord("4") if b[k] != ord("4") else ord("5")
        p.write_bytes(bytes(b))
    uruchom("X2", "E_SLAD", "odmowa", korzen=_korzen(runs, xd / "X2", {B.R_POLA: lambda s, d: x2(d)}))

    def x3(dst):
        p = dst / "indeks.json"
        I = _J(p)
        m = I["widoki"]["POLE_p"]["mesh_id_z_plikow"]
        I["widoki"]["POLE_p"]["mesh_id_z_plikow"] = m[:-1] + ("0" if m[-1] != "0" else "1")
        p.write_text(json.dumps(I, ensure_ascii=False, indent=1), encoding="utf-8")
    uruchom("X3", "E_MESH_ID", "blokada", korzen=_korzen(runs, xd / "X3", {B.R_INDEKS: lambda s, d: _kopia_indeksu(s, d, x3)}))

    def x4(dst):
        B._kopia_pol(runs / B.R_POLA, dst, _okno_x())
        p = dst / "cfd/P1/ksiega.csv"
        L = p.read_text(encoding="utf-8").splitlines()
        iq = L[0].split(",").index("Q_J")
        for j in range(1, len(L)):
            c = L[j].split(",")
            if float(c[iq]) > 0:
                c[iq] = "0.0"
                L[j] = ",".join(c)
                break
        p.write_text("\n".join(L) + "\n", encoding="utf-8")
    uruchom("X4", "E_ZEGAR", "blokada", korzen=_korzen(runs, xd / "X4", {B.R_POLA: lambda s, d: x4(d)}))

    uruchom("X5", "E_RUN_ID", "odmowa", zrodlo=runs / "K14.3a-DEV-20261217T133623")

    def x6(dst):
        p = dst / "synchronizacja.csv"
        L = p.read_text(encoding="utf-8").splitlines()
        hdr = L[1].split(",")
        import io
        for j in range(2, len(L)):
            r = next(csv.reader([L[j]]))
            if r[hdr.index("widok")] == "KLAPA" and abs(float(r[hdr.index("t_s")]) - 0.05) <= TOL_T:
                r[hdr.index("wartosc")] = repr(float(r[hdr.index("wartosc")]) + math.radians(1.0))
                s = io.StringIO()
                csv.writer(s, lineterminator="").writerow(r)
                L[j] = s.getvalue()
        p.write_text("\n".join(L) + "\n", encoding="utf-8")
    uruchom("X6", "E_WARTOSC", "blokada", korzen=_korzen(runs, xd / "X6", {B.R_INDEKS: lambda s, d: _kopia_indeksu(s, d, x6)}))
    uruchom("X7", "E_KLAPA", "odmowa", theta_stopnie=True)
    uruchom("X8", "E_SKALA", "odmowa", skala_nadpis={tst: None})   # zakres jednej klatki z jej danych (ustalany niżej)

    def x9(dst):   # p × 2 w komórce 0 chwili 0,05 z przeliczonym SHA śladu
        B._kopia_pol(runs / B.R_POLA, dst, _okno_x())
        _mnoz_komorke(dst, tst, "p", 0)
    uruchom("X9", "E_POLE", "odmowa", korzen=_korzen(runs, xd / "X9", {B.R_POLA: lambda s, d: x9(d)}))

    # X10, X20 (plansze): film combined tylko z planszami i jednym ujęciem przekroju (okno X); X10: kopia seria_S5.csv z jedną cyfrą
    # zmienioną (plik poprawny) → E_SHA, plansza 1 z ramką; X20: krzywa autorów planszy 1 przesunięta o jeden punkt → E_WARTOSC
    cfg_pl = {**cfg_x, "plansze_poczatkowe_s": 0.1}
    s5 = "K07.2-20261213T211533-0b1d495d"

    def x10(src, dst):
        dst.mkdir(parents=True, exist_ok=True)
        rel = "cal/kandydaci/cal-C005-20261213T213004363493-470361fc-b6e0/seria_S5.csv"
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / "results.json", dst / "results.json")
        L = (src / rel).read_text(encoding="utf-8").splitlines()
        c = L[1000].split(",")
        c[1] = repr(float(c[1]) + 1.0)   # jedna wartość dp_Pa + 1 Pa: plik formalnie poprawny, inny SHA
        L[1000] = ",".join(c)
        (dst / rel).write_text("\n".join(L) + "\n", encoding="utf-8")
    uruchom_pl = lambda nazwa, oczek, korzen=None, **kw: _uruchom_plansze(X, xd, nazwa, oczek, korzen or runs, cfg_pl, out, **kw)
    uruchom_pl("X10", "E_SHA", korzen=_korzen(runs, xd / "X10", {s5: x10}))
    uruchom_pl("X20", "E_WARTOSC", przesun_krzywa=True)
    # X21, X22 (tabela tekstów): kopia tabeli z mutacją → odmowa E_ETYKIETA przed renderem
    for nazwa, mut in (("X21", "liczba"), ("X22", "jezyk")):
        T = copy.deepcopy(_J(ROOT / TEKSTY_REL))
        if mut == "liczba":   # tekst_en etykiety E1 z innym ułamkiem (≤ 1.25% → ≤ 1.35%)
            e = next(x for x in T["etykiety"] if x["id"] == "E1")
            e["tekst_en"] = e["tekst_en"].replace("≤ 1.25%", "≤ 1.35%")
        else:   # nazwa sondy S2 = identyfikator polski
            T["nazwy"]["sondy"]["S2_luk"] = "S2_luk"
        (xd / nazwa).mkdir(parents=True, exist_ok=True)
        pt = xd / nazwa / "teksty_EN.json"
        pt.write_text(json.dumps(T, ensure_ascii=False, indent=1), encoding="utf-8")
        with tabela_tekstow(pt):
            uruchom(nazwa, "E_ETYKIETA", "odmowa")
    # X23: tekst odsetka A1 zmieniony po obliczeniu, przed zapisem zastrzezenia.json → odmowa E_ETYKIETA (K18 a)
    Zx = zastrzezenia(runs / B.R_POLA / "cfd" / "P1" / "case", B.czytaj_csv(runs / B.R_POLA / "scena" / "klatki_pol.csv"),
                      B.postprocessing(runs / B.R_POLA / "cfd" / "P1" / "case", [f"{z}_max" for z in B.STREFY_SR]),
                      strefy_komorek(runs / B.R_POLA / "cfd" / "P1" / "case"), _J(ROOT / B.KARTA_DEMO), _J(ROOT / B.EH_JSON))
    uruchom("X23", "E_ETYKIETA", "odmowa", zastrz_po={("A1", "frac"): f"{float(Zx['A1']['teksty']['frac']) - 1.0:.1f}"})
    uruchom("X11", "E_ETYKIETA", "odmowa", tempo_kf_napis=int(cfg_x["klatek_na_chwile"]) - 1)
    uruchom("X12", "E_PANEL", "odmowa", powiekszenie=10.0)
    uruchom("X13", "E_KONFIG", "odmowa", cfg={**cfg_x, "krok_s": 0.0005})
    try:
        konfiguracja(konf, KONF_X, usun=("fps",))
        zapisz("X14", {"odmowa": False, "kody": [], "oczekiwany": "E_KONFIG", "forma": "odmowa", "status": "FAIL"})
    except K143cError as e:
        zapisz("X14", {"odmowa": True, "kody": e.kody, "komunikat": str(e), "oczekiwany": "E_KONFIG", "forma": "odmowa",
                       "status": "PASS" if e.kod == "E_KONFIG" and "fps" in str(e) else "FAIL"})
    # X15–X17: kopie wyjść krótkiego filmu bazowego (MP4 przekodowany poprawnie, VTU zastąpiony innym poprawnym)
    bd = xd / "baza"
    try:
        KB = film(runs, bd, cfg_x, run_id=f"{out.name}/X/baza", mp4=True, eksport=True)
        WB = [w for w in KB["wiersze"] if w["film"] == "combined"]
        baza_ok = not KB["K14"]["combined"]["bledy"] and not KB["K15"]["combined"]["bledy"] and not KB["K17"]["bledy"]
        zapisz("baza", {"status": "PASS" if baza_ok else "FAIL", "K14": KB["K14"]["combined"]["bledy"],
                        "K15": KB["K15"]["combined"]["bledy"], "K17": KB["K17"]["bledy"]})
        (xd / "X15").mkdir(parents=True, exist_ok=True)
        koduj((fr for i, fr in enumerate(zrodla_klatek(bd, WB)) if i != len(WB) // 2), xd / "X15" / "film.mp4", cfg_x)
        r = kontrola_mp4(xd / "X15" / "film.mp4", len(WB), int(cfg_x["fps"]))
        kody = sorted({b["kod"] for b in r["bledy"]})
        zapisz("X15", {"odmowa": False, "kody": kody, "oczekiwany": "E_MP4", "forma": "film odrzucony", "ffprobe": r.get("ffprobe"),
                       "status": "PASS" if "E_MP4" in kody else "FAIL"})
        k_f = int(cfg_x["klatek_na_chwile"])
        zam = WB[k_f:2 * k_f] + WB[:k_f] + WB[2 * k_f:]   # zamiana dwóch pierwszych chwil
        (xd / "X16").mkdir(parents=True, exist_ok=True)
        koduj(zrodla_klatek(bd, zam), xd / "X16" / "film.mp4", cfg_x)
        r = kontrola_tresci_mp4(xd / "X16" / "film.mp4", bd, WB)
        kody = sorted({b["kod"] for b in r["bledy"]})
        zapisz("X16", {"odmowa": False, "kody": kody, "oczekiwany": "E_MP4_TRESC", "forma": "film odrzucony", "psnr_min_dB": r["psnr_min_dB"],
                       "n_bledow": r["n_bledow"], "status": "PASS" if "E_MP4_TRESC" in kody else "FAIL"})
        # X19 (recenzja XMUT-2): kolejność wykrywalna tylko kryterium sąsiedztwa. Klatka bazowa chwili 0 (kopia) := 0,7·chwila 1
        # + 0,3·chwila 0; klatki chwili 1 w filmie pokazują ją. PSNR wobec własnej ≥ 30 dB, a bliżej (MSE) klatki sąsiedniej.
        from PIL import Image
        x19 = xd / "X19"
        shutil.copytree(bd / "klatki", x19 / "klatki", dirs_exist_ok=True)
        g0, g1 = WB[0]["klatka_bazowa"], WB[k_f]["klatka_bazowa"]
        M = np.clip(np.rint(0.7 * _wczytaj(bd / g1).astype(float) + 0.3 * _wczytaj(bd / g0).astype(float)), 0, 255).astype(np.uint8)
        Image.fromarray(M).save(x19 / g0)
        WX = WB[:k_f] + [dict(w, klatka_bazowa=g0) for w in WB[k_f:2 * k_f]] + WB[2 * k_f:]
        koduj(zrodla_klatek(x19, WX), x19 / "film.mp4", cfg_x)
        r = kontrola_tresci_mp4(x19 / "film.mp4", x19, WB)
        kody = sorted({b["kod"] for b in r["bledy"]})
        tylko_sas = r["psnr_min_dB"] >= PSNR_MIN and all("MSE wobec swojej" in b["komunikat"] for b in r["bledy"])
        zapisz("X19", {"odmowa": False, "kody": kody, "oczekiwany": "E_MP4_TRESC", "forma": "film odrzucony",
                       "psnr_min_dB": r["psnr_min_dB"], "n_bledow": r["n_bledow"], "tylko_kryterium_sasiedztwa": tylko_sas,
                       "status": "PASS" if "E_MP4_TRESC" in kody and tylko_sas else "FAIL"})
        e17 = xd / "X17" / "eksport"
        shutil.copytree(bd / "eksport", e17)
        ch = {c["chwila"]: c for c in KB["plan"]["chwile"]}
        shutil.copyfile(bd / "eksport" / f"przekroj_{ch['0.049']['katalog']}.vtu", e17 / f"przekroj_{ch[tst]['katalog']}.vtu")
        case = runs / B.R_POLA / "cfd" / "P1" / "case"
        r = kontrola_eksportu(e17, {"chwile": KB["plan"]["chwile"]}, case, bd / "render", KB["plan"]["skale"], None)
        kody = sorted({b["kod"] for b in r["bledy"]})
        zapisz("X17", {"odmowa": False, "kody": kody, "oczekiwany": "E_EKSPORT", "forma": "eksport odrzucony", "bledy": r["bledy"][:3],
                       "status": "PASS" if "E_EKSPORT" in kody else "FAIL"})
    except K143cError as e:
        for n in ("baza", "X15", "X16", "X17", "X19"):
            if n not in X:
                zapisz(n, {"status": "FAIL", "kody": e.kody, "komunikat": str(e)})

    def x18(dst):   # T × 2 w jednej komórce przedziału wyłącznika (K5b: max(T) strefy; K8b też)
        B._kopia_pol(runs / B.R_POLA, dst, _okno_x())
        case = dst / "cfd/P1/case"
        iz = strefy_komorek(case)["przedzial_wylacznika"]   # komórka max(T) strefy: ×2 zmienia max strefy (K5b) i średnią (K8b)
        i = int(iz[int(np.argmax(A.internal(case / tst / "T")[iz]))])   # (pierwsza komórka strefy nie zmieniała max — recenzja KONTROLE-2)
        _mnoz_komorke(dst, tst, "T", i)
    uruchom("X18", "E_WARTOSC", "odmowa", korzen=_korzen(runs, xd / "X18", {B.R_POLA: lambda s, d: x18(d)}))
    return X


def _mnoz_komorke(dst: Path, chwila: str, pole: str, i: int) -> None:
    """Wartość pola w komórce i × 2 (plik OpenFOAM nonuniform List<scalar>), SHA śladu przeliczony (plik formalnie poprawny)."""
    p = dst / "cfd/P1/case" / chwila / pole
    s = p.read_text(encoding="utf-8")
    k = s.index("(", s.index("internalField")) + 1
    L = s[k:].split("\n")
    assert L[0].strip() == "", "nieoczekiwany format listy"
    L[1 + i] = repr(float(L[1 + i]) * 2)
    p.write_text(s[:k] + "\n".join(L), encoding="utf-8")
    sl = dst / "scena/klatki_pol.csv"
    W = sl.read_text(encoding="utf-8").splitlines()
    h = W[0].split(",")
    for j in range(1, len(W)):
        c = W[j].split(",")
        if c[h.index("chwila")] == chwila:
            c[h.index(f"sha256_{pole}")] = _sha(p)
            W[j] = ",".join(c)
    sl.write_text("\n".join(W) + "\n", encoding="utf-8")


def _png_text_crc(p: Path) -> None:
    """Jeden bajt tekstu bloku tEXt zmieniony i CRC bloku przeliczone: obraz poprawny, inny SHA (jak K14.3b X10)."""
    import struct
    import zlib
    b = bytearray(p.read_bytes())
    i = 8
    while b[i + 4:i + 8] != b"tEXt":
        i += 12 + struct.unpack(">I", b[i:i + 4])[0]
    n = struct.unpack(">I", b[i:i + 4])[0]
    b[i + 8 + n - 1] ^= 0x01
    b[i + 8 + n:i + 12 + n] = struct.pack(">I", zlib.crc32(bytes(b[i + 4:i + 8 + n])) & 0xFFFFFFFF)
    p.write_bytes(bytes(b))


def tech_t48(runs: Path, out: Path, konf: Path) -> dict:
    """T48-P: syntetyczna seria θ (0, 10, 30 ms → 0°, 5°, 15° w radianach) przez potok filmu; 20 ms i obcy run_id → odmowa."""
    d = out / "tech_T48"
    d.mkdir(parents=True, exist_ok=True)
    t = np.array([0.0, 0.01, 0.03])
    th = np.radians([0.0, 5.0, 15.0])

    def zapisz_serie(p: Path, rid: str) -> Path:
        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run_id", "sensor_id", "t_s", "theta_rad"])
            for a, b in zip(t, th):
                w.writerow([rid, "KLAPA", repr(float(a)), repr(float(b))])
        return p
    seria = zapisz_serie(d / "seria_theta.csv", out.name)          # radiany; film przelicza na stopnie (KONTROLE-4)
    seria_obca = zapisz_serie(d / "seria_theta_obcy_run_id.csv", "K14.3a-DEV-20261217T133623")   # KONTROLE-5
    cfg = konfiguracja(konf, {"chwile_s": [0.0, 0.01, 0.03], "filmy": ["combined"], "plansze_poczatkowe_s": 0.0,
                              "ujecia": {"combined": ["przekroj"]}})
    P = {}
    try:
        # pełny skład klatki filmu combined (napis t w nagłówku klatki — recenzja XMUT-6), bez MP4
        K = film(runs, d / "P", cfg, run_id=f"{out.name}/tech_T48/P", mp4=False, theta_seria=seria)
        W = _J(d / "P" / "render" / "wejscie.json")
        sondy = [s["nazwa"] for s in W["sondy"]]
        for c, kat, napis_t in (("0", 0.0, "t = 0.0 ms"), ("0.01", 5.0, "t = 10.0 ms"), ("0.03", 15.0, "t = 30.0 ms")):
            kc = next(v for v in K["chwile"].values() if v["chwila"] == c)
            katalog = next(k for k, v in K["chwile"].items() if v["chwila"] == c)
            nagl = K.get("naglowki", {}).get(f"combined|przekroj|{katalog}", "")
            ok = abs(kc["K6"]["kat_potok_deg"] - kat) <= B.TOL_THETA_DEG and not kc["K16"]["bledy"] and \
                (d / "P" / "render" / katalog / "widok_dp.png").is_file() and "S3_panel" in sondy and \
                (d / "P" / "klatki" / "combined" / "przekroj" / f"k_{katalog}.png").is_file() and f"| {napis_t} after ignition |" in nagl
            P[c] = {"kat_potok_deg": kc["K6"]["kat_potok_deg"], "oczekiwany_deg": kat, "skala_dp_kPa": kc["K16"]["zakresy"]["dp"],
                    "sonda": "S3_panel" if "S3_panel" in sondy else None, "napis_t": napis_t, "naglowek_klatki": nagl,
                    "klatka": f"tech_T48/P/klatki/combined/przekroj/k_{katalog}.png", "status": "PASS" if ok else "FAIL"}
    except K143cError as e:
        P["blad"] = {"status": "FAIL", "kod": e.kod, "komunikat": str(e)}
    Xr = {}
    try:
        film(runs, d / "X_0.02", {**cfg, "chwile_s": [0.02]}, run_id=f"{out.name}/tech_T48/X_0.02", mp4=False,
             theta_seria=seria, widoki=["dp"])
        Xr["X_20ms"] = {"status": "FAIL", "kod": None}
    except K143cError as e:
        Xr["X_20ms"] = {"status": "PASS" if e.kod == "E_BRAK_PROBKI" and not list((d / "X_0.02").rglob("*.png")) else "FAIL", "kod": e.kod}
    try:
        film(runs, d / "X_obcy", cfg, run_id=f"{out.name}/tech_T48/X_obcy", mp4=False,   # źródło pól poprawne, obca seria θ
             theta_seria=seria_obca, widoki=["dp"])
        Xr["X_obcy_run_id"] = {"status": "FAIL", "kod": None}
    except K143cError as e:
        Xr["X_obcy_run_id"] = {"status": "PASS" if e.kod == "E_RUN_ID" and not list((d / "X_obcy").rglob("*.png")) else "FAIL",
                               "kod": e.kod}
    r = {"P": P, "X": Xr, "status": "PASS" if P and all(v["status"] == "PASS" for v in list(P.values()) + list(Xr.values())) else "FAIL"}
    (d / "T48_P.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    return r


# ======================= przebieg =======================
def _bez_bledow(K: dict, k: str) -> bool:
    """Kontrola k bez błędów w całym przebiegu (chwile: każda chwila; filmy: każdy film)."""
    if k in ("K1", "K5", "K5b", "K6", "K7", "K8", "K12", "K16"):
        ch = K.get("chwile", {})
        if not ch:
            return False
        if k == "K1":   # 100% chwil planu ze śladem: luka S10 (blokada E_BRAK_CHWILI) też nie spełnia K1 (recenzja KONTROLE-1)
            luki = [c for c in K.get("plan", {}).get("chwile", []) if c["luka"]]
            return not luki and all(v.get("K1") == "PASS" for v in ch.values())
        if k == "K12":
            return all(not v["K12"]["bledy"] for v in ch.values() if "K12" in v) and any("K12" in v for v in ch.values())
        return all(k in v and not v[k]["bledy"] for v in ch.values())
    if k == "K2":
        return k in K and not K[k]["cfd"] and not K[k]["fea"]
    if k == "K4":
        return k in K and all(not v["bledy"] for v in K[k].values())
    if k == "K9":
        return k in K and not K[k]["bledy"] and len(K[k].get("piksele", {})) == N_PLANSZ
    if k == "K10":   # etykiety C2c + tabela §6 przed renderem + teksty figur (c) i język po składzie
        return k in K and not K[k]["bledy"] and "tabela" in K[k] and not K[k]["tabela"]["bledy"] and \
            "teksty_en" in K[k] and not K[k]["teksty_en"]["bledy"]
    if k == "K18":
        return k in K and "bledy" in K[k] and not K[k]["bledy"] and K[k].get("n_sprawdzonych", 0) > 0
    if k == "K19":
        return k in K and not K[k]["bledy"] and K[k]["n_dowiazan"] == K[k]["n_oczekiwanych"]
    if k in ("K14", "K15"):
        return k in K and bool(K[k]) and all(not v["bledy"] for v in K[k].values())
    if k == "K11":
        return k in K and not K[k]["bledy"] and K[k].get("n_punktow", 0) > 0
    if k == "K17":
        return k in K and not K[k]["bledy"] and K[k]["stan"] is not None
    return k in K and not K[k].get("bledy")


def run(runs: Path = ROOT / "runs", dev: bool = False, konf: Path = ROOT / KONF_REL, wyjscie: Path | None = None, test: bool = False,
        tylko_film: bool = False) -> Path:
    """Przebieg K14.3c. dev=True: katalog K14.3c-DEV-<czas> (bez INDEX). test=True: konfiguracja testowa (okno 0,049–0,051 s)."""
    runs = Path(runs)
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    rid = f"K14.3c-DEV-{t0:%Y%m%dT%H%M%S}" if dev else f"K14.3c-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(wyjscie or runs) / rid
    out.mkdir(parents=True, exist_ok=False)
    konf = Path(konf)
    wej = [SPEC_REL, B.KARTA_DEMO, B.KARTA_CFD, "inputs/przypadki/V3-DEMO/zawias_B3.json", B.EH_JSON, TEKSTY_REL]
    try:
        ffv = subprocess.run([ffmpeg_exe(), "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    except Exception as e:   # noqa: BLE001
        ffv = f"brak: {e}"
    res = {"run_id": rid, "stage": "K14", "increment": INCREMENT, "rodzaj": "DEV" if dev else "TECH",
           "etykieta": "pokaz techniczny V3 na geometrii demo (D01 v2); jawne, bez powiernika (D03 v4); TECH, EXP BLOCKED",
           "started": t0.isoformat(), "code_sha256": kod, "env": env_versions() | {"ffmpeg_windows": ffv, "pvbatch": B.PVBATCH},
           "dev": dev, "test": test,
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k14_3c"] + sys.argv[1:]),
           "spec": {"file": SPEC_REL, "sha256": _sha(ROOT / SPEC_REL)},
           "konfiguracja": {"file": konf.relative_to(ROOT).as_posix() if konf.is_relative_to(ROOT) else str(konf), "sha256": _sha(konf),
                            "nadpis_testu": KONF_TEST if test else None},
           "wejscia_sha256": {r: _sha(ROOT / r) for r in wej}, "ref_box": REF_BOX}
    cfg = None
    try:
        cfg = konfiguracja(konf, KONF_TEST if test else None)   # [K0]
        R0 = runs / cfg["zrodlo_pol"]
        res["przebiegi_wejscia"] = _przebiegi_wejscia(R0, runs / B.R_INDEKS, runs / B.R_K154A) | {"plansze": list(PRZEBIEGI_PLANSZ)}
        res["pliki_zrodel_sha256"] = {f"{cfg['zrodlo_pol']}/scena/klatki_pol.csv": _sha(R0 / "scena/klatki_pol.csv"),
                                      f"{B.R_INDEKS}/indeks.json": _sha(runs / B.R_INDEKS / "indeks.json"),
                                      f"{B.R_INDEKS}/synchronizacja.csv": _sha(runs / B.R_INDEKS / "synchronizacja.csv"),
                                      f"{B.R_K155B}/scena/statusy_V3.csv": _sha(runs / B.R_K155B / "scena/statusy_V3.csv")} | \
            {rel: (_sha(_plik_zrodla(runs, rel)) if _plik_zrodla(runs, rel).is_file() else None) for rel in ZRODLA_PLANSZ}
        (out / "manifest_wejsc.json").write_text(json.dumps(
            {"wejscia_sha256": res["wejscia_sha256"], "konfiguracja": res["konfiguracja"], "pliki_zrodel_sha256": res["pliki_zrodel_sha256"],
             "przebiegi_wejscia": res["przebiegi_wejscia"],
             "moduly_sha256": {p.name: _sha(p) for p in sorted(set((ROOT / "arcflash").glob("k14_3*.py"))
                                                               | {ROOT / "arcflash/pv_k14_3c.py", ROOT / "arcflash/pv_k14_3b.py"})}},
            ensure_ascii=False, indent=1), encoding="utf-8")
        K = film(runs, out, cfg, run_id=rid, mp4=True, eksport=True, stan=True)
        res["status_filmu"] = "PASS"
    except K143cError as e:
        K = getattr(e, "K", {})
        res["status_filmu"] = "FAIL"
        res["blad"] = {"kod": e.kod, "kody": e.kody, "komunikat": str(e)}
    wiersze = K.pop("wiersze", [])
    k_f = int(cfg["klatek_na_chwile"]) if cfg else None
    if cfg:
        dt_z = K.get("plan", {}).get("dt_z", 0.001)
        res["tempo"] = {"klatek_na_chwile": k_f, "fps": int(cfg["fps"]), "dt_zapisu_s": dt_z,
                        "spowolnienie": k_f / (int(cfg["fps"]) * dt_z), "napis": napis_tempa(k_f, int(cfg["fps"]), dt_z),
                        "n_klatek": {f: sum(w["film"] == f for w in wiersze) for f in cfg["filmy"]},
                        "czas_s": {f: sum(w["film"] == f for w in wiersze) / int(cfg["fps"]) for f in cfg["filmy"]}}
    res["kontrole"] = K
    if not tylko_film:
        res["X"] = przypadki_x(runs, out, konf)
        res["T48_P"] = tech_t48(runs, out, konf)
    else:
        res["X"], res["T48_P"] = {}, {"status": "POMINIETY"}
    xs = [v for k, v in res["X"].items() if k.startswith("X")]
    res["X_n_ok"] = f"{sum(v['status'] == 'PASS' for v in xs)}/{len(xs)}"
    x_ok = bool(xs) and all(v["status"] == "PASS" for v in xs) and res["X"].get("baza", {}).get("status") == "PASS"
    st = {k: ("PASS" if _bez_bledow(K, k) else "FAIL") for k in sorted(set(T17_KONTROLE + T48_KONTROLE) - {"X", "T48_P"})}
    st["X"] = "PASS" if x_ok else "FAIL"
    st["T48_P"] = res["T48_P"]["status"]
    res["kontrole_status"] = st
    res["T17_kontrole"] = {k: st[k] for k in T17_KONTROLE}
    res["T48_kontrole"] = {k: st[k] for k in T48_KONTROLE}
    ok_f = res["status_filmu"] == "PASS"
    res["T17"] = "PASS" if ok_f and all(v == "PASS" for v in res["T17_kontrole"].values()) else "FAIL"
    res["T48"] = "PASS" if ok_f and all(v == "PASS" for v in res["T48_kontrole"].values()) else "FAIL"
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): _sha(p) for p in sorted(out.glob("*")) if p.is_file() and p.suffix in (".csv", ".json")}
    for p in sorted((out / "film").glob("*.mp4")) + sorted((out / "plansze").glob("*")) + \
            [out / "eksport" / "przekroj.pvd", out / "eksport" / "scena.pvsm"]:
        if p.is_file():
            res["pliki_sha256"][p.relative_to(out).as_posix()] = _sha(p)
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--konfiguracja", default=str(ROOT / KONF_REL))
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--test", action="store_true", help="konfiguracja testowa: chwile 0,049–0,051 s")
    ap.add_argument("--tylko-film", action="store_true", help="bez przypadków X i T48-P (podgląd DEV; nie do odbioru)")
    a = ap.parse_args()
    out = run(Path(a.runs), dev=a.dev, konf=Path(a.konfiguracja).resolve(), test=a.test, tylko_film=a.tylko_film)
    R = _J(out / "results.json")
    print(json.dumps({k: R.get(k) for k in ("run_id", "status_filmu", "T17", "T48", "X_n_ok", "blad", "kontrole_status")} |
                     {"T48_P": R["T48_P"]["status"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
