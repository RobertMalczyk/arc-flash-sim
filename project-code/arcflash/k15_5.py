"""Przebieg K15.5 (B5) — ocena EXP i NUM V3 przez M18 (T22, T24, T25) oraz T51 V3 (TECH).

Spec.: raporty/K15_5_specyfikacja.md (v1). Bez solvera i bez nowych danych. Prognozy V3 (p(t) sond S1_wyl, S2_luk, S3_panel
z K15.3c na P1 K15.3b; u_y(t) środka panelu z K15.4a) zamrożone jako dwa pakiety M18. Magazyn główny jest pusty, bo dla V3 nie ma
dopuszczalnej referencji (K15.1). Każdy rekord M18 dostaje E_BRAK_REFERENCJI, a wiersze 74–78 status BLOCKED z przyczynami
i warunkiem odblokowania zapisanymi przed oceną (inputs/przypadki/V3-DEMO/k15_5_blokady.json, R24.3). T51: tablica 8/20/15%
na zamrożonym pakiecie p (karty syntetyczne TECH w osobnym magazynie t51/), etykieta NUM bez zmiany EXP, podmiany klucza,
rejestr z hashami, audyt zapisów.

Uruchomienie:  python -X utf8 -m arcflash.k15_5 [--runs runs]
Kod nie otwiera tests/ ani reference/technical-oracles.json. arcflash/ocena.py bez zmian (SHA = manifest zamrożenia E3).
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import json
import os
import shutil
import sys
import time
from pathlib import Path

from . import ocena
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

SPEC_REL = "raporty/K15_5_specyfikacja.md"
BLOKADY_REL = "inputs/przypadki/V3-DEMO/k15_5_blokady.json"
K151 = "K15.1-20261214T113432-985fad8d"
K153C = "K15.3c-20261216T074758-02280148"
K154A = "K15.4a-20261216T114509-f732f38d"
K154B = "K15.4b-20261216T142607-d2219541"
ZAM_E3_REL = "runs/ZAMROZENIE-E3-20261214T065508-035d5a14/zamrozenie_E3.json"
SONDY_REL = f"runs/{K153C}/sondy_cisnienia.csv"
SENSOR_REL = f"runs/{K153C}/sensor.json"
R153C_REL = f"runs/{K153C}/results.json"
U_REL = f"runs/{K154A}/przebieg_u.csv"
R154A_REL = f"runs/{K154A}/results.json"
R154B_REL = f"runs/{K154B}/results.json"
R151_REL = f"runs/{K151}/results.json"
W151_REL = f"runs/{K151}/wielkosci_V3.csv"
DEMO_REL = "zrodla/karty_V3/DEMO-V3.json"
OCENA_REL = "arcflash/ocena.py"
INDEX_REL = "runs/INDEX.jsonl"
WEJSCIA = {   # spec. §2 (SHA przed i po; brak pliku = niezgodność)
    SONDY_REL: "66a2f70f3294d9ca59f863027f7d8600d4e59896cfc322ba8a703fd074a1860a",
    SENSOR_REL: "ee35d17b40105a1023bbf52106f293ea91621ba1df6ca866e6c381f94dde0765",
    R153C_REL: "6a542788a136010dceba97a5278ebae84c1ea15b55d19c34ade93b32205fbfea",
    U_REL: "9716f80645d428764970610dd8ea9abe22b9af00b01636e43b95bd15f503da54",
    R154A_REL: "267c59c85247178bee9942975aa9f9e3f8f50cb2ad0a013d36a0e0b3a7ed54ab",
    R154B_REL: "f361a3a7e858d65dd785de14f7528ba6c315faa2fdc403755dbd589500719a48",
    R151_REL: "e07cf73a3c307da4811ee0dd6e874abee0de64e89422b26553a3a1d952c64931",
    W151_REL: "75d37bfe78aea5b9f5ad1f983405f4368c43ecb7cf49b42a46cd8cc68308dd1e",
    BLOKADY_REL: "f6773748a878b6d56002216d97e073cdd52f8ac0e6f9d99f2546bcc5b34139b8",
    DEMO_REL: "1871fb9ac7022200ae0dd7dbbc0ef18c17ab4fdb239161cd79631454aa022de7",
    OCENA_REL: "a34f2cb261112a8051008c5bf799c869bb5f788915c91b270bcfca435abade6e",
    ZAM_E3_REL: "a45aaa4af03b5e1719f772dfe501b39dfcbe545fc32d940a6e6aa5315dd5b7f6",
}
RUNY_INDEX = (K151, K153C, K154A, K154B)
SONDY = ("S1_wyl", "S2_luk", "S3_panel")       # sondy w komorach (spec. §4.1); bez S4_otoczenie, CH_*, PANEL
OBS_U = "U_C"
NAGLOWEK_U = "t_s,u_y_m"
OKNO_S = (0.0, 0.1)
PRZYPADEK = "P1"
METRYKI_U = {"EXP": ("u_dyn", "u_res"), "NUM": ("u_max",)}   # spec. §1: nazwy spoza słownika M18
KATEGORIE = ("znany_blad", "decyzja_zakresu", "brak_danych", "warunek_techniczny")
POLA_ODBLOKOWANIA = ("dane", "od_kogo", "wielkosc", "zakres", "dalej")
WIERSZE = (74, 75, 76, 77, 78)
T51_KARTY = (("R_S1_EXP", "EXP", "S1_wyl", 0.08), ("R_S2_EXP", "EXP", "S2_luk", 0.20), ("R_S3_EXP", "EXP", "S3_panel", 0.15),
             ("R_S2_NUM", "NUM", "S2_luk", 0.04))
T51_U95_PP, T51_SKALA_PA = 2.0, 1000.0
T51_OCZ = {"S1_wyl|EXP": ("PASS", None), "S2_luk|EXP": ("FAIL", None), "S3_panel|EXP": ("BLOCKED", "E_PRZEDZIAL"),
           "S2_luk|NUM": ("PASS", None)}
PODMIANY = {"X1": ("sensor_id", "S9_brak"), "X2": ("typ_cisnienia", "nadcisnienie_wzgl_otoczenia"), "X3": ("rodzina", "NIST-TN2188"),
            "X4": ("t_zaplonu_s", 0.005)}
X6_CEL_REL = "raporty/K15_5_X6_wynik"
ETYKIETA = "pokaz techniczny V3 na geometrii demo (D01 v2); jawne, bez powiernika (D03 v4); TECH"
ETYKIETA_SCENY = "pokaz techniczny, EXP BLOCKED"
ETYKIETA_OBRAZU = "pokaz techniczny V3 (geometria demo), EXP BLOCKED: brak pomiaru V3"
KOLORY = {"S1_wyl": "#257de0", "S2_luk": "#f47230", "S3_panel": "#00b894"}   # dataviz: 3 pierwsze sloty (walidator all-pairs PASS)
STYLE = {"S1_wyl": "-", "S2_luk": "--", "S3_panel": ":"}                     # kodowanie wtórne (kontrast < 3:1 dla 2 kolorów)


class K155Error(ValueError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


def _status(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat()


def _sha(p: Path) -> str | None:
    return sha256_file(p) if Path(p).is_file() else None


def _json(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _txt(p: Path, s: str) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)
    return ocena.sha_bytes(s.encode("utf-8"))


def _wjson(p: Path, o) -> str:
    return _txt(p, json.dumps(o, indent=2, ensure_ascii=False) + "\n")


# ======================= S1: wejścia =======================
def sprawdz_wejscia(tabela: dict, root: Path = ROOT) -> dict:
    """S1: SHA pliku = tabela spec. §2. Brak pliku daje SHA null, czyli niezgodność: FAIL z kodem E_WEJSCIE, bez wyjątku
    (R7 recenzji K15.4b)."""
    pliki, zle = {}, []
    for rel, ocz in tabela.items():
        s = _sha(Path(root) / rel)
        pliki[rel] = {"oczekiwany": ocz, "faktyczny": s, "zgodny": s == ocz}
        if s != ocz:
            zle.append(rel)
    return {"status": _status(not zle), "kod": "E_WEJSCIE" if zle else None, "niezgodne": zle, "pliki": pliki}


def kontrole_zrodel(root: Path = ROOT) -> dict:
    """S1 (dalej): pliki_sha256 K15.3c i K15.4a zgodne z plikami; INDEX K15.1, K15.3c, K15.4a, K15.4b ODEBRANY*; SHA ocena.py
    = manifest zamrożenia E3 = plik."""
    root = Path(root)
    out: dict = {}
    try:
        r3c, r4a = _json(root / R153C_REL), _json(root / R154A_REL)
        out["K15.3c"] = {n: {"zapis": r3c["pliki_sha256"].get(n), "plik": _sha(root / "runs" / K153C / n)}
                         for n in ("sondy_cisnienia.csv", "sensor.json")}
        out["K15.4a"] = {n: {"zapis": r4a["pliki_sha256"].get(n), "plik": _sha(root / "runs" / K154A / n)} for n in ("przebieg_u.csv",)}
        idx = {}
        for ln in (root / INDEX_REL).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                w = json.loads(ln)
                idx[w["run_id"]] = w["status"]
        out["INDEX"] = {r: idx.get(r) for r in RUNY_INDEX}
        out["ocena_manifest"] = _json(root / ZAM_E3_REL)["kod_sha256"].get(OCENA_REL)
        out["ocena_plik"] = _sha(root / OCENA_REL)
    except (OSError, KeyError, ValueError, TypeError) as e:
        return {"status": "FAIL", "kod": "E_WEJSCIE", "blad": f"{type(e).__name__}: {e}", **out}
    ok = (all(v["zapis"] is not None and v["zapis"] == v["plik"] for k in ("K15.3c", "K15.4a") for v in out[k].values())
          and all(str(s).startswith("ODEBRANY") for s in out["INDEX"].values())
          and out["ocena_manifest"] == WEJSCIA[OCENA_REL] == out["ocena_plik"])
    return {"status": _status(ok), "kod": None if ok else "E_WEJSCIE", **out}


# ======================= pakiety prognozy (spec. §4) =======================
def wiersze_sond(p: Path) -> dict:
    """sondy_cisnienia.csv K15.3c: {sensor_id: [(t_s, p_Pa) tekstowo, w kolejności pliku]}."""
    out: dict = {}
    with open(p, encoding="utf-8", newline="") as f:
        r = csv.reader(f, delimiter=";")
        h = next(r)
        i_s, i_t, i_p = h.index("sensor_id"), h.index("t_s"), h.index("p_Pa")
        for row in r:
            if row:
                out.setdefault(row[i_s], []).append((row[i_t], row[i_p]))
    return out


def _rosnacy_od_dodatniego(t: list[float]) -> bool:
    return bool(t) and t[0] > 0.0 and all(b > a for a, b in zip(t, t[1:]))


def seria_p(wiersze: list, p0: float) -> str:
    """Seria M18 p_abs (spec. §4.1): wiersz t = 0 z p₀ (warunek początkowy, internalField 0/p; M18 wymaga próbki w chwili
    zapłonu) + próbki sondy tekstowo bez zmiany."""
    if not _rosnacy_od_dodatniego([float(a) for a, _ in wiersze]):
        raise K155Error("E_SERIA", "czas sondy nie jest ściśle rosnący od t > 0")
    return ocena.NAGLOWEK + "\n" + f"0.0,{float(p0)!r}\n" + "".join(f"{a},{b}\n" for a, b in wiersze)


def seria_u(p: Path) -> str:
    """Seria u_y(t) środka panelu (spec. §4.2): wiersz t = 0 z u = 0 (spoczynek: *DYNAMIC bez *INITIAL CONDITIONS) + kolumny
    t_s i u_c_m przebieg_u.csv K15.4a tekstowo bez zmiany."""
    L = Path(p).read_text(encoding="utf-8").splitlines()
    h = L[0].split(",")
    i_t, i_u = h.index("t_s"), h.index("u_c_m")
    rows = [ln.split(",") for ln in L[1:] if ln.strip()]
    if not _rosnacy_od_dodatniego([float(r[i_t]) for r in rows]):
        raise K155Error("E_SERIA", "czas u(t) nie jest ściśle rosnący od t > 0")
    return NAGLOWEK_U + "\n" + "0.0,0.0\n" + "".join(f"{r[i_t]},{r[i_u]}\n" for r in rows)


def klucz_p(sid: str, xyz, frame: str, p0: float, rodzina: str) -> dict:
    return {"rodzina": rodzina, "przypadek": PRZYPADEK, "sensor_id": sid, "wielkosc": "p", "typ_cisnienia": "wzrost_od_zaplonu",
            "typ_obserwacji": "wartosc_lokalna", "odniesienie": f"p_abs(t_zapłonu) = p₀ = {float(p0)!r} Pa (internalField 0/p K15.3b)",
            "jednostka": "Pa", "frame_id": frame, "xyz_rama_m": [float(v) for v in xyz], "t_zaplonu_s": 0.0, "okno_s": list(OKNO_S)}


def klucz_u(xyz, frame: str, wezel: int, rodzina: str) -> dict:
    return {"rodzina": rodzina, "przypadek": PRZYPADEK, "sensor_id": OBS_U, "wielkosc": "u", "typ_cisnienia": "nie_dotyczy",
            "typ_obserwacji": "przebieg_u_t",
            "odniesienie": f"u_y węzła {int(wezel)} (środek panelu) względem położenia początkowego (spoczynek w t = 0)",
            "jednostka": "m", "frame_id": frame, "xyz_rama_m": [float(v) for v in xyz], "t_zaplonu_s": 0.0, "okno_s": list(OKNO_S)}


def zapisz_pakiet(d: Path, obs: list, opis: str, rodzina: str) -> dict:
    """Pakiet prognozy M18 (spec. §4.3, jak K08.4): serie, prognoza.json (M18-prognoza-v1), freeze.json z hash_freeze."""
    d.mkdir(parents=True)
    wpisy = []
    for o in obs:
        h = _txt(d / f"{o['obs_id']}.csv", o["tekst"])
        wpisy.append({"obs_id": o["obs_id"], "klucz": o["klucz"], "plik": f"{o['obs_id']}.csv", "sha256": h, "zrodlo": o["zrodlo"]})
    prog = {"schemat": "M18-prognoza-v1", "rodzina": rodzina, "przypadek": PRZYPADEK, "opis": opis, "etykieta": ETYKIETA,
            "obserwacje": wpisy}
    hp = _wjson(d / "prognoza.json", prog)
    body = {"schemat": "M18-freeze-prognozy-v1", "prognoza": "prognoza.json", "sha256_prognozy": hp,
            "pliki": {w["plik"]: w["sha256"] for w in wpisy}, "czas_zamrozenia": _now(), "zamrozil": "arcflash/k15_5.py"}
    body["hash_freeze"] = ocena.sha_bytes(ocena.kanon(body))
    _wjson(d / "freeze.json", body)
    return body


# ======================= kolejność freeze → magazyn (R19.2) =======================
def kolejnosc(czasy_zamrozenia: list, czas_magazynu: str) -> dict:
    """Magazyn ściśle po każdym zamrożeniu: ziarno zegara ok. 1 ms, równy znacznik nie dowodzi kolejności."""
    tm = dt.datetime.fromisoformat(czas_magazynu)
    ok = bool(czasy_zamrozenia) and all(tm > dt.datetime.fromisoformat(t) for t in czasy_zamrozenia)
    return {"status": _status(ok), "kod": None if ok else "E_KOLEJNOSC", "czas_magazynu": czas_magazynu,
            "czasy_zamrozenia": list(czasy_zamrozenia)}


def utworz_magazyn(d: Path, czasy_zamrozenia: list) -> dict:
    """Katalog magazynu tworzony po znaczniku ściśle późniejszym od wszystkich zamrożeń (pętla zegara)."""
    t = _now()
    while kolejnosc(czasy_zamrozenia, t)["status"] != "PASS":
        t = _now()
    d.mkdir(parents=True)
    return {"magazyn": d.name, "czas_utworzenia": t, "czasy_zamrozenia": list(czasy_zamrozenia)}


def zamknij_magazyn(d: Path, man: dict, powod: str) -> dict:
    """Manifest obok magazynu (<katalog>.json), nie w nim: M18 czyta każdy *.json magazynu jako kartę."""
    man = {**man, "karty": sorted(p.name for p in d.glob("*.json")), "pliki": sorted(p.name for p in d.iterdir()), "powod": powod}
    _wjson(d.parent / f"{d.name}.json", man)
    return man


def karta_t51(d: Path, ref_id: str, et: str, klucz: dict, t: list, p: list, p0: float, e: float) -> dict:
    """Karta syntetyczna TECH (T51): p_ref(t) = p₀ + (p(t) − p₀)/(1 + e) w chwilach prognozy, więc pik_ref = pik/(1 + e)
    i e_pp = 100·e. Nie pomiar."""
    tekst = ocena.NAGLOWEK + "\n" + "".join(f"{float(a)!r},{p0 + (v - p0) / (1.0 + e)!r}\n" for a, v in zip(t, p))
    k = {"schemat": "M18-referencja-v2", "ref_id": ref_id, "etykieta": et, "klucz": klucz,
         "metryki": {"pik_dp": {"U95_pp": T51_U95_PP, "skala_min": T51_SKALA_PA}}, "plik": f"{ref_id}.csv",
         "sha256": _txt(d / f"{ref_id}.csv", tekst), "e_zadane": e,
         "zrodlo": f"SYNTETYCZNA TECH (T51): p₀ + (p_prognozy − p₀)/(1 + e), e = {e!r}; nie pomiar"}
    _wjson(d / f"{ref_id}.json", k)
    return k


# ======================= przypisanie rekordów i przyczyny (spec. §3, §4.4) =======================
def wiersz_rekordu(pakiet: str, r: dict, wiersze: list) -> int | None:
    """Wiersz macierzy rekordu M18: pakiet, etykieta, metryka i obserwacja; brak albo kilka trafień → None (S4 FAIL)."""
    hit = [w["wiersz"] for w in wiersze if w["pakiet"] == pakiet and w["etykieta"] == r["etykieta"] and r["metryka"] in w["metryki"]
           and r["obs_id"] in w["obserwacje"]]
    return hit[0] if len(hit) == 1 else None


def braki_wiersza(r151: dict, Ws: list) -> list:
    """Braki K15.1 (results.json, kontrole.K5.wielkosci) dla wielkości wiersza; odwołanie do wielkości (pole 'W2')
    rozwinięte do jej braków z tego samego źródła (spec. §3)."""
    wk = r151["kontrole"]["K5"]["wielkosci"]
    out = []
    for W in Ws:
        for s, z in wk[W]["zrodla"].items():
            for b in z["braki"]:
                out.append({"id": f"{s}:{b['pole']}", "W": W, **b})
                if b["pole"] in wk:                                   # S08:W2 → braki W2 źródła S08
                    out += [{"id": f"{s}:{c['pole']}", "W": b["pole"], **c} for c in wk[b["pole"]]["zrodla"].get(s, {}).get("braki", [])]
    return out


def braki_csv(p: Path) -> dict:
    """wielkosci_V3.csv K15.1: {ID: [braki]} z kolumny braki (separator ';')."""
    with open(p, encoding="utf-8", newline="") as f:
        return {r["ID"]: [x.strip() for x in (r["braki"] or "").split(";") if x.strip()] for r in csv.DictReader(f)}


def rozwin_csv(bc: dict, Ws: list) -> list:
    out = []
    for W in Ws:
        for b in bc[W]:
            out.append(b)
            s, pole = b.split(":", 1)
            if pole in bc:
                out += [x for x in bc[pole] if x.startswith(f"{s}:")]
    return out


def przyczyny_wiersza(w: dict, blok: dict, braki: list) -> list:
    """Przyczyny wiersza w kolejności kategorii (spec. §3): znany błąd, decyzja zakresu, braki K15.1, warunki techniczne.
    Sortowanie stabilne: kolejność wewnątrz kategorii jak w pliku blokad i w K15.1."""
    wl = w.get("przyczyny_wlasne", {})
    lst = []
    for k in w["przyczyny_spoza_K15_1"]:
        p = blok["wspolne"].get(k) or wl.get(k)
        if p is None:
            raise K155Error("E_PRZYCZYNY", f"wiersz {w['wiersz']}: nieznana przyczyna {k!r}")
        lst.append({"id": k, **p})
    lst += [{"id": b["id"], "kategoria": "brak_danych", "tekst": b.get("brak"), "odblokowanie": b.get("odblokowanie"),
             "etykieta_K15_1": b.get("etykieta"), "dowod": f"{R151_REL} kontrole.K5.wielkosci.{b['W']}"} for b in braki]
    return sorted(lst, key=lambda p: KATEGORIE.index(p["kategoria"]))


def kontrola_przyczyn(blok: dict, r151: dict, bc: dict) -> dict:
    """S5: trzy źródła braków K15.1 równe; przyczyny rozwiązane; kategorie niemalejąco; odblokowanie z 5 polami; wiersze 74–78."""
    wyn, ok_all = {}, True
    for w in blok["wiersze"]:
        try:
            br = braki_wiersza(r151, w["W"])
            pr = przyczyny_wiersza(w, blok, br)
            C, err = set(rozwin_csv(bc, w["W"])), None
        except (K155Error, KeyError, ValueError) as x:
            br, pr, C, err = [], [], set(), f"{type(x).__name__}: {x}"
        A, B = set(w.get("braki_K15_1", [])), {b["id"] for b in br}
        rank = [KATEGORIE.index(p["kategoria"]) if p.get("kategoria") in KATEGORIE else -1 for p in pr]
        od = w.get("odblokowanie") or {}
        braki_od = [k for k in POLA_ODBLOKOWANIA if not (isinstance(od.get(k), str) and od[k].strip())]
        ok = err is None and bool(A) and A == B == C and -1 not in rank and rank == sorted(rank) and not braki_od
        wyn[str(w["wiersz"])] = {"status": _status(ok), "blad": err, "plik_blokad": sorted(A), "results_K15_1": sorted(B),
                                 "csv_K15_1": sorted(C), "kategorie": [p.get("kategoria") for p in pr],
                                 "puste_pola_odblokowania": braki_od}
        ok_all = ok_all and ok
    nums = sorted(w["wiersz"] for w in blok["wiersze"])
    ok_all = ok_all and nums == list(WIERSZE)
    return {"status": _status(ok_all), "kod": None if ok_all else "E_PRZYCZYNY", "wiersze_pliku": nums, "wiersze": wyn}


def statusy_wierszy(blok: dict, rek: dict, r151: dict) -> tuple:
    """S4: rekordy M18 → wiersze 74–78. Wiersz BLOCKED, gdy jego rekordy (liczba = obserwacje × metryki) są BLOCKED z kodem
    oczekiwanym i bez połączenia; inna wartość → niezgodność z rejestracją (S4 FAIL, plik blokad bez zmian)."""
    przyp = {pak: [(wiersz_rekordu(pak, r, blok["wiersze"]), r) for r in L] for pak, L in rek.items()}
    wiersze = []
    for w in blok["wiersze"]:
        R = [r for L in przyp.values() for nr, r in L if nr == w["wiersz"]]
        lacz = ocena.laczny(R)
        kody = sorted({str(r["kod"]) for r in R})
        n_ocz = len(w["obserwacje"]) * len(w["metryki"])
        zg = (len(R) == n_ocz and all(r["werdykt"] == "BLOCKED" and r["kod"] == w["kod_oczekiwany"] and not r["polaczenie"] for r in R))
        pr = przyczyny_wiersza(w, blok, braki_wiersza(r151, w["W"]))
        wiersze.append({"wiersz": w["wiersz"], "etap": w["etap"], "test": w["test"], "wariant": w["wariant"], "etykieta": w["etykieta"],
                        "wielkosc": w["wielkosc"], "W": w["W"], "cel": w["cel"], "pakiet": w["pakiet"], "obserwacje": w["obserwacje"],
                        "metryki": w["metryki"], "rekordy": [[r["obs_id"], r["etykieta"], r["metryka"], r["nr"]] for r in R],
                        "n_rekordow": len(R), "n_oczekiwane": n_ocz, "werdykt": lacz["werdykt"] if R else None, "kody": kody,
                        "kod_oczekiwany": w["kod_oczekiwany"], "zgodny_z_rejestracja": zg, "przyczyny": pr,
                        "odblokowanie": w["odblokowanie"], "etykieta_sceny": ETYKIETA_SCENY})
    bez = [[pak, r["obs_id"], r["etykieta"], r["metryka"]] for pak, L in przyp.items() for nr, r in L if nr is None]
    return wiersze, bez


# ======================= rejestr: pary i hashe (T51) =======================
def _rejestr(wyj: Path) -> list:
    return [json.loads(ln) for ln in (Path(wyj) / "rejestr_porownan.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]


def niedopasowane(wyj: Path, mag: Path) -> list:
    """Połączone rekordy, których karta (z pliku magazynu) ma inny klucz albo etykietę niż obserwacja (T51: 0 połączeń
    niedopasowanych par)."""
    karty = {p.name: _json(p) for p in sorted(Path(mag).glob("*.json"))} if Path(mag).is_dir() else {}
    zle = []
    for r in _rejestr(wyj):
        if not r["polaczenie"]:
            continue
        k = karty.get(r["karta_ref"])
        if k is None or k.get("etykieta") != r["etykieta"] or ocena.roznice_klucza(r["klucz"], k.get("klucz") or {}):
            zle.append({"nr": r["nr"], "obs_id": r["obs_id"], "etykieta": r["etykieta"], "karta": r["karta_ref"]})
    return zle


def hashe_rejestru(wyj: Path, mag: Path, prog: Path) -> list:
    """Rejestr z hashami: każdy rekord ma hash_freeze, SHA serii prognozy (= plik) i kodu M18; połączony także SHA karty i serii
    referencji (= pliki)."""
    zle = []
    for r in _rejestr(wyj):
        bl = [k for k in ("hash_freeze", "sha256_serii_prognozy", "kod_sha256") if not r.get(k)]
        if r.get("sha256_serii_prognozy") and r["sha256_serii_prognozy"] != _sha(Path(prog) / r["plik_prognozy"]):
            bl.append("sha256_serii_prognozy≠plik")
        if r["polaczenie"]:
            k = Path(mag) / str(r.get("karta_ref"))
            if r.get("sha256_karty_ref") != _sha(k):
                bl.append("sha256_karty_ref≠plik")
            kk = _json(k) if k.is_file() else {}
            if r.get("sha256_serii_ref") != _sha(Path(mag) / str(kk.get("plik"))):
                bl.append("sha256_serii_ref≠plik")
        if bl:
            zle.append({"nr": r["nr"], "obs_id": r["obs_id"], "etykieta": r["etykieta"], "metryka": r["metryka"], "braki": bl})
    return zle


def tablica(w: dict) -> dict:
    return {f"{o}|{et}": {"werdykt": v["werdykt"], "kod": v["kod"], "e_pp": v["e_pp"], "przedzial_pp": v["przedzial_pp"],
                          "ref_id": v["ref_id"]} for o, d in w["tabela"].items() for et, v in d.items()}


# ======================= audyt zapisów, otwarć i procesów =======================
_AKT: list = []
_HOOK = [False]
_W_FLAGI = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_ZD_ZAPISU_1 = ("os.mkdir", "os.remove", "os.rmdir", "os.truncate", "os.chmod", "os.utime", "shutil.rmtree")
_ZD_ZAPISU_2 = ("os.rename", "os.replace", "os.link", "os.symlink")
_ZD_KOPII = ("shutil.copyfile", "shutil.copytree", "shutil.move", "shutil.copymode", "shutil.copystat")
_ZD_PROCESU = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.startfile", "os.fork", "os.forkpty")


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
    except Exception:  # audyt nie może wywrócić oceny; brak wpisu wykrywa test kompletności
        pass


@contextlib.contextmanager
def audyt():
    if not _HOOK[0]:
        sys.addaudithook(_hook)
        _HOOK[0] = True
    a = {"zapisy": [], "otwarcia": [], "procesy": []}
    _AKT.append(a)
    try:
        yield a
    finally:
        _AKT.remove(a)
        for k in ("zapisy", "otwarcia"):
            a[k][:] = list(dict.fromkeys(a[k]))


def zapisy_poza(zapisy: list, out: Path) -> list:
    """Cele zapisu spoza katalogu przebiegu (T51: 0 zapisów do środowiska rozwoju)."""
    o = Path(os.path.abspath(out))
    return [s for s in zapisy if not (Path(s) == o or o in Path(s).parents)]


def otwarcia_zakazane(otwarcia: list, root: Path = ROOT) -> list:
    t = Path(os.path.abspath(Path(root) / "tests"))
    return [s for s in otwarcia if "technical-oracles" in s.replace("\\", "/") or Path(s) == t or t in Path(s).parents]


def _wzgl(s: str, out: Path) -> str:
    p, o, r = Path(os.path.abspath(s)), Path(os.path.abspath(out)), Path(os.path.abspath(ROOT))
    if p == o or o in p.parents:
        return "<przebieg>" + ("/" + p.relative_to(o).as_posix() if p != o else "")
    return p.relative_to(r).as_posix() if r in p.parents else p.as_posix()


# ======================= T51 (spec. §5) =======================
def t51(out: Path, ctx: dict) -> dict:
    d = out / "t51"
    prog, fr, kl, p0 = ctx["prog_p"], ctx["fr_p"], ctx["klucze_p"], ctx["p0"]
    TP = {s: ocena.seria(prog / f"{s}.csv") for s in SONDY}

    def magazyn(nazwa: str, karty, zmiana=None) -> tuple:
        md = d / nazwa
        man = utworz_magazyn(md, [fr["czas_zamrozenia"]])
        for rid, et, s, e in karty:
            k = dict(kl[s])
            if zmiana and zmiana[0] == rid:
                k[zmiana[1]] = zmiana[2]
            karta_t51(md, rid, et, k, *TP[s], p0, e)
        return md, zamknij_magazyn(md, man, f"T51 {nazwa}: karty syntetyczne TECH, nie pomiar")

    res, mags = {}, {}
    mA, mags["A"] = magazyn("magazyn_A", T51_KARTY)
    wA = ocena.ocen(prog, mA, d / "ocena_A", ocena.METRYKI_K11_1)
    mA0, mags["A0"] = magazyn("magazyn_A0", [k for k in T51_KARTY if k[1] == "EXP"])
    wA0 = ocena.ocen(prog, mA0, d / "ocena_A0", ocena.METRYKI_K11_1)
    tA, tA0 = tablica(wA), tablica(wA0)
    zgodne = {k: tA.get(k, {}).get("werdykt") == v[0] and tA.get(k, {}).get("kod") == v[1] for k, v in T51_OCZ.items()}
    exp_A = {k: (v["werdykt"], v["kod"], v["e_pp"]) for k, v in tA.items() if k.endswith("|EXP")}
    exp_A0 = {k: (v["werdykt"], v["kod"], v["e_pp"]) for k, v in tA0.items() if k.endswith("|EXP")}
    res.update(A=tA, A0=tA0, oczekiwane={k: list(v) for k, v in T51_OCZ.items()}, zgodne=zgodne,
               n_zgodnych_EXP=sum(v for k, v in zgodne.items() if k.endswith("|EXP")), num_bez_zmiany_EXP=exp_A == exp_A0)
    oceny = [("ocena_A", mA), ("ocena_A0", mA0)]
    pod = {}
    for x, (pole, nowa) in PODMIANY.items():
        mx, mags[x] = magazyn(f"{x}_magazyn", T51_KARTY, ("R_S1_EXP", pole, nowa))
        wx = ocena.ocen(prog, mx, d / f"{x}_ocena", ocena.METRYKI_K11_1)
        r1 = [r for r in wx["rekordy"] if r["obs_id"] == "S1_wyl" and r["etykieta"] == "EXP"]
        pod[x] = {"pole": pole, "wartosc": nowa, "kody": [r["kod"] for r in r1], "polaczenie": [r["polaczenie"] for r in r1],
                  "diagnoza": [r["diagnoza"] for r in r1],
                  "ok": (len(r1) == 1 and r1[0]["kod"] == "E_NIEZGODNA_OBSERWACJA" and not r1[0]["polaczenie"]
                         and r1[0]["diagnoza"] == [{"ref_id": "R_S1_EXP", "pola": [pole]}])}
        oceny.append((f"{x}_ocena", mx))
    res["podmiany"] = pod
    res["kolejnosc"] = {k: kolejnosc(v["czasy_zamrozenia"], v["czas_utworzenia"]) for k, v in mags.items()}
    res["magazyny"] = mags
    res["niedopasowane"] = {o: niedopasowane(d / o, m) for o, m in oceny}
    res["hashe"] = {o: hashe_rejestru(d / o, m, prog) for o, m in oceny}
    ok = (all(zgodne.values()) and res["num_bez_zmiany_EXP"] and all(v["ok"] for v in pod.values())
          and all(v["status"] == "PASS" for v in res["kolejnosc"].values())
          and not any(res["niedopasowane"].values()) and not any(res["hashe"].values()))
    res["status"] = _status(ok)
    res["_magA"] = mA
    return res


# ======================= przypadki błędne X5–X11 (spec. §7) =======================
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
    cel = ROOT / X6_CEL_REL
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
    tekst = (prog_u / f"{OBS_U}.csv").read_text(encoding="utf-8")
    k8 = {"schemat": "M18-referencja-v2", "ref_id": "R_UC_EXP", "etykieta": "EXP", "klucz": ctx["klucz_u"],
          "metryki": {m: {"U95_pp": 2.0, "skala_min": 0.001} for m in METRYKI_U["EXP"]}, "plik": "R_UC_EXP.csv",
          "sha256": _txt(m8 / "R_UC_EXP.csv", tekst), "zrodlo": "SYNTETYCZNA TECH (X8): kopia serii prognozy u; nie pomiar"}
    _wjson(m8 / "R_UC_EXP.json", k8)
    zamknij_magazyn(m8, man8, "X8: karta EXP u o zgodnym kluczu (syntetyczna TECH)")
    w = ocena.ocen(prog_u, m8, d / "X8" / "ocena", METRYKI_U)
    X["X8"] = {f"{r['etykieta']}/{r['metryka']}": {"kod": r["kod"], "polaczenie": r["polaczenie"]} for r in w["rekordy"]}
    # X9: kontrola S1 na tabeli wejść z jednym plikiem nieistniejącym (kopia pliku blokad istnieje)
    r9 = d / "X9"
    (r9 / Path(BLOKADY_REL).parent).mkdir(parents=True)
    shutil.copyfile(ROOT / BLOKADY_REL, r9 / BLOKADY_REL)
    try:
        X["X9"] = sprawdz_wejscia({BLOKADY_REL: WEJSCIA[BLOKADY_REL], SONDY_REL: WEJSCIA[SONDY_REL]}, r9)
        X["X9"].pop("pliki", None)
        X["X9"]["wyjatek"] = None
    except Exception as e:  # wyjątek = błąd (R7): S8 FAIL
        X["X9"] = {"status": "WYJATEK", "kod": None, "wyjatek": f"{type(e).__name__}: {e}"}
    # X10: kolejność — znacznik magazynu równy zamrożeniu i o 1 ms wcześniejszy
    tz = fr_p["czas_zamrozenia"]
    X["X10"] = {"rowny": kolejnosc([tz], tz),
                "wczesniejszy": kolejnosc([tz], (dt.datetime.fromisoformat(tz) - dt.timedelta(milliseconds=1)).isoformat())}
    # X11: kopia pliku blokad z wierszem 74 W = ["W2"]
    b11 = json.loads(json.dumps(ctx["blok"]))
    next(w for w in b11["wiersze"] if w["wiersz"] == 74)["W"] = ["W2"]
    _wjson(d / "X11" / "blokady.json", b11)
    x11 = kontrola_przyczyn(b11, ctx["r151"], ctx["bc"])
    X["X11"] = {"status": x11["status"], "kod": x11["kod"], "wiersz_74": x11["wiersze"]["74"]}
    ocz = {"X5": X["X5"]["kody"] == ["E_PROGNOZA"] and X["X5"]["n"] == 6,
           "X6": X["X6"]["status"] == "ODMOWA" and X["X6"]["kod"] == "E_ZAPIS" and not X["X6"]["katalog_powstal"],
           "X7": X["X7"]["kody"] == ["E_ZAMIENNIK"],
           "X8": X["X8"] == {"EXP/u_dyn": {"kod": "E_METRYKA", "polaczenie": True}, "EXP/u_res": {"kod": "E_METRYKA", "polaczenie": True},
                             "NUM/u_max": {"kod": "E_BRAK_REFERENCJI", "polaczenie": False}},
           "X9": X["X9"]["status"] == "FAIL" and X["X9"]["kod"] == "E_WEJSCIE" and X["X9"].get("niezgodne") == [SONDY_REL],
           "X10": all(v["status"] == "FAIL" and v["kod"] == "E_KOLEJNOSC" for v in X["X10"].values()),
           "X11": X["X11"]["status"] == "FAIL" and X["X11"]["kod"] == "E_PRZYCZYNY"}
    X["_oceny"] = [("X/X5/ocena", ctx["magA"], p5), ("X/X7/ocena", m7, prog_p), ("X/X8/ocena", m8, prog_u)]
    return {"przypadki": {k: v for k, v in X.items() if not k.startswith("_")}, "ok": ocz, "_oceny": X["_oceny"],
            "magazyny": {"X7": man7, "X8": man8}, "status": _status(all(ocz.values()))}


# ======================= wyjścia sceny (spec. §8) =======================
def zapisz_scene(out: Path, wiersze: list) -> None:
    s = out / "scena"
    s.mkdir(parents=True)
    kol = ["wiersz", "etap", "test", "wariant", "etykieta", "wielkosc", "W", "cel", "obserwacje", "metryki", "n_rekordow", "werdykt",
           "kod_M18", "znany_blad", "przyczyny_blokady", "n_przyczyn", "odblokowanie_dane", "odblokowanie_od_kogo", "etykieta_sceny"]
    with open(s / "statusy_V3.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, delimiter=";", lineterminator="\n")
        wr.writerow(kol)
        for w in wiersze:
            zb = [p for p in w["przyczyny"] if p["kategoria"] == "znany_blad"]
            wr.writerow([w["wiersz"], w["etap"], w["test"], w["wariant"], w["etykieta"], w["wielkosc"], " ".join(w["W"]), w["cel"],
                         " ".join(w["obserwacje"]), " ".join(w["metryki"]), w["n_rekordow"], w["werdykt"], "+".join(w["kody"]),
                         " | ".join(p["tekst"] for p in zb), " ".join(p["id"] for p in w["przyczyny"] if p["kategoria"] != "znany_blad"),
                         len(w["przyczyny"]), w["odblokowanie"]["dane"], w["odblokowanie"]["od_kogo"], w["etykieta_sceny"]])
    _wjson(s / "przyczyny_V3.json", {str(w["wiersz"]): {"test": w["test"], "wariant": w["wariant"], "werdykt": w["werdykt"],
                                                        "kody": w["kody"], "przyczyny": w["przyczyny"], "odblokowanie": w["odblokowanie"]}
                                      for w in wiersze})


def _plot(out: Path, run_id: str, prog_p: Path, prog_u: Path, wiersze: list) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    fmt = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))
    ink, ink2, siatka = "#191919", "#666666", "#e6e6e6"
    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.5], hspace=0.42, wspace=0.18)
    ax1, ax2, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    for s in SONDY:
        t, p = ocena.seria(prog_p / f"{s}.csv")
        ax1.plot([x * 1e3 for x in t], [(v - p[0]) / 1e3 for v in p], color=KOLORY[s], ls=STYLE[s], lw=1.8, label=s)
    ax1.set(xlabel="t [ms]", ylabel="Δp = p − p(0) [kPa]", title="Prognoza V3: Δp(t) sond w komorach (P1)")
    ax1.legend(frameon=False, loc="upper left")
    t, u = ocena.seria(prog_u / f"{OBS_U}.csv", NAGLOWEK_U)
    ax2.plot([x * 1e3 for x in t], [v * 1e3 for v in u], color=KOLORY["S1_wyl"], lw=1.8)
    ax2.axhline(0.0, color=ink2, lw=0.8)
    ax2.set(xlabel="t [ms]", ylabel="u_y [mm]", title="Prognoza V3: u_y(t) środka panelu (K15.4a)")
    for ax in (ax1, ax2):
        ax.xaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_formatter(fmt)
        ax.grid(color=siatka, lw=0.6)
        ax.tick_params(colors=ink2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.text(0.99, 0.02, ETYKIETA_OBRAZU, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color=ink2)
    ax3.axis("off")
    kom = [[str(w["wiersz"]), w["test"], w["wariant"], w["etykieta"], f"{w['werdykt']}", "+".join(w["kody"]), str(w["n_rekordow"]),
            w["odblokowanie"]["od_kogo"][:90] + ("…" if len(w["odblokowanie"]["od_kogo"]) > 90 else "")] for w in wiersze]
    tb = ax3.table(cellText=kom, colLabels=["wiersz", "test", "wariant", "etykieta", "status", "kod M18", "rekordy",
                                            "dane do odblokowania: od kogo"], loc="upper center", cellLoc="left", colLoc="left",
                   colWidths=[0.05, 0.05, 0.13, 0.06, 0.08, 0.15, 0.06, 0.42])
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    tb.scale(1, 1.5)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor(siatka)
        cell.get_text().set_color(ink)
        if r == 0:
            cell.get_text().set_fontweight("bold")
    ax3.set_title(f"Statusy V3 przez M18 (wiersze 74–78): {ETYKIETA_OBRAZU}", color=ink, fontsize=10)
    fig.suptitle(f"K15.5 (B5) {run_id}: ocena EXP/NUM V3 przez M18 — przyczyny i warunki odblokowania w scena/przyczyny_V3.json",
                 color=ink, fontsize=11)
    fig.savefig(out / "K15_5.png", dpi=110)
    plt.close(fig)


# ======================= przebieg =======================
def _przebieg(out: Path, res: dict) -> None:
    K = res["kontrole"]
    if K["S1"]["status"] != "PASS":
        raise K155Error("E_WEJSCIE", "wejścia niezgodne z tabelą spec. §2 albo źródła niezgodne (S1); ocena nie startuje")
    blok, r151, bc = _json(ROOT / BLOKADY_REL), _json(ROOT / R151_REL), braki_csv(ROOT / W151_REL)
    sensor, r4a, demo = _json(ROOT / SENSOR_REL), _json(ROOT / R154A_REL), _json(ROOT / DEMO_REL)
    p0, frame, rodzina = float(sensor["p0_Pa"]), sensor["rama"]["id"], demo["case_id"]
    W = wiersze_sond(ROOT / SONDY_REL)
    m = out / "m18"
    obs_p = [{"obs_id": s, "klucz": klucz_p(s, sensor["sondy"][s]["xyz_rama_m"], frame, p0, rodzina), "tekst": seria_p(W[s], p0),
              "zrodlo": f"{SONDY_REL} (sensor_id {s}; t_s, p_Pa tekstowo) + wiersz t = 0: p₀ = {SENSOR_REL} p0_Pa"} for s in SONDY]
    fr_p = zapisz_pakiet(m / "prognoza_p", obs_p, "K15.5: p(t) sond V3 w komorach (P1 K15.3b przez K15.3c)", rodzina)
    pkt = r4a["punkt"]
    k_u = klucz_u(pkt["xyz_m"], frame, pkt["wezel"], rodzina)
    obs_u = [{"obs_id": OBS_U, "klucz": k_u, "tekst": seria_u(ROOT / U_REL),
              "zrodlo": f"{U_REL} (t_s, u_c_m tekstowo) + wiersz t = 0: u = 0 (spoczynek)"}]
    fr_u = zapisz_pakiet(m / "prognoza_u", obs_u, "K15.5: u_y(t) środka panelu V3 (K15.4a)", rodzina)
    sp = {k: ocena.sprawdz_prognoze(m / f"prognoza_{k}") for k in ("p", "u")}
    n_p = {s: len((m / "prognoza_p" / f"{s}.csv").read_text(encoding="utf-8").splitlines()) - 1 for s in SONDY}
    n_u = len((m / "prognoza_u" / f"{OBS_U}.csv").read_text(encoding="utf-8").splitlines()) - 1
    res["pakiety"] = {"p": {"freeze": fr_p, "n_wierszy": n_p, "sprawdz_prognoze": {k: v for k, v in sp["p"].items() if k in ("ok", "problemy")}},
                      "u": {"freeze": fr_u, "n_wierszy": n_u, "sprawdz_prognoze": {k: v for k, v in sp["u"].items() if k in ("ok", "problemy")}},
                      "p0_Pa": p0, "frame_id": frame, "rodzina": rodzina}
    K["S2"] = {"prognoza_ok": {k: v["ok"] for k, v in sp.items()}, "n_wierszy_p": n_p, "n_wierszy_u": n_u,
               "status": _status(all(v["ok"] for v in sp.values()) and all(n == 10001 for n in n_p.values()) and n_u == 101)}
    # magazyn główny (pusty): ściśle po obu zamrożeniach
    mag = m / "magazyn"
    man = utworz_magazyn(mag, [fr_p["czas_zamrozenia"], fr_u["czas_zamrozenia"]])
    przed = sorted(p.name for p in mag.iterdir())
    man = zamknij_magazyn(mag, man, "brak dopuszczalnej referencji V3: K15.1 (W1, W4, W5, W6, W8 BLOCKED), D01 v2 (geometria demo)")
    w_p = ocena.ocen(m / "prognoza_p", mag, m / "ocena_p", ocena.METRYKI_T22)
    w_u = ocena.ocen(m / "prognoza_u", mag, m / "ocena_u", METRYKI_U)
    po = sorted(p.name for p in mag.iterdir())
    kol = kolejnosc(man["czasy_zamrozenia"], man["czas_utworzenia"])
    res["magazyn"] = man
    K["S3"] = {"kolejnosc": kol, "pliki_przed": przed, "pliki_po": po,
               "status": _status(kol["status"] == "PASS" and przed == [] and po == [])}
    # S4, S5: rekordy → wiersze; przyczyny
    wiersze, bez = statusy_wierszy(blok, {"p": w_p["rekordy"], "u": w_u["rekordy"]}, r151)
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
    K["S5"] = kontrola_przyczyn(blok, r151, bc)
    # T51 (S6)
    ctx = {"prog_p": m / "prognoza_p", "prog_u": m / "prognoza_u", "fr_p": fr_p, "fr_u": fr_u, "klucze_p": {o["obs_id"]: o["klucz"] for o in obs_p},
           "klucz_u": k_u, "p0": p0, "mag": mag, "blok": blok, "r151": r151, "bc": bc}
    T = t51(out, ctx)
    ctx["magA"] = T.pop("_magA")
    glowne = [("m18/ocena_p", mag, m / "prognoza_p"), ("m18/ocena_u", mag, m / "prognoza_u")]
    T["niedopasowane_glowne"] = {o: niedopasowane(out / o, mg) for o, mg, _ in glowne}
    T["hashe_glowne"] = {o: hashe_rejestru(out / o, mg, pr) for o, mg, pr in glowne}
    # X5–X11 (S8)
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
    K["S8"] = {"ok": Xr["ok"], "status": Xr["status"]}
    # scena (S9 liczone po przebiegu)
    zapisz_scene(out, wiersze)
    _plot(out, res["run_id"], m / "prognoza_p", m / "prognoza_u", wiersze)


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    c0 = time.perf_counter()
    run_id = run_id or f"K15.5-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    import matplotlib                       # import przed audytem: pierwszy import pisze pamięć podręczną poza przebiegiem
    matplotlib.use("Agg")
    import matplotlib.pyplot  # noqa: F401
    import matplotlib.ticker  # noqa: F401
    res = {"run_id": run_id, "stage": "K15", "increment": "K15.5 (B5): ocena EXP/NUM V3 przez M18 (T22, T24, T25) i T51 V3",
           "rodzaj": "TECH", "etykieta": ETYKIETA, "started": t0.isoformat(), "code_sha256": code_hash(),
           "env": env_versions() | {"matplotlib_backend": matplotlib.get_backend()},
           "spec": {"file": SPEC_REL, "sha256": _sha(ROOT / SPEC_REL)},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k15_5"] + sys.argv[1:]), "kontrole": {}, "blad": None}
    K = res["kontrole"]
    w0, z0 = sprawdz_wejscia(WEJSCIA), kontrole_zrodel()
    K["S1"] = {"wejscia": w0, "zrodla": z0, "status": _status(w0["status"] == "PASS" and z0["status"] == "PASS"),
               "kod": None if w0["status"] == "PASS" and z0["status"] == "PASS" else "E_WEJSCIE"}
    with audyt() as A:
        try:
            _przebieg(out, res)
        except Exception as e:  # zapis zamiast wywrócenia
            import traceback
            res["blad"] = f"{type(e).__name__}: {e}"
            res["blad_kod"] = getattr(e, "kod", None)
            res["blad_slad"] = traceback.format_exc()[-3000:]
    w1 = sprawdz_wejscia(WEJSCIA)
    res["wejscia_po"] = w1
    K["S1"]["po"] = {"status": w1["status"], "niezgodne": w1["niezgodne"]}
    K["S1"]["status"] = _status(K["S1"]["status"] == "PASS" and w1["status"] == "PASS")
    zp = zapisy_poza(A["zapisy"], out)
    zak = otwarcia_zakazane(A["otwarcia"])
    res["audyt"] = {"zapisy": [_wzgl(s, out) for s in A["zapisy"]], "zapisy_poza": [_wzgl(s, out) for s in zp],
                    "otwarcia_zakazane": [_wzgl(s, out) for s in zak], "procesy": list(A["procesy"]), "n_otwarc": len(A["otwarcia"]),
                    "uwaga": "zdarzenia audytu: open (tryb zapisu = zapis), os.mkdir/remove/rmdir/rename/replace/link/symlink/truncate/"
                             "chmod/utime, shutil.*; procesy: subprocess.Popen, os.system, os.exec, os.spawn, os.posix_spawn, os.startfile"}
    K["S7"] = {"zapisy_poza": len(zp), "otwarcia_zakazane": len(zak), "procesy": len(A["procesy"]),
               "status": _status(not zp and not zak and not A["procesy"])}
    pliki = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "results.json")
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in pliki}
    wsz = res.get("wiersze") or []
    sc = out / "scena" / "statusy_V3.csv"
    zg_csv = False
    if sc.is_file():
        with open(sc, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter=";"))
        zg_csv = [(int(r["wiersz"]), r["werdykt"], r["kod_M18"]) for r in rows] == [(w["wiersz"], w["werdykt"], "+".join(w["kody"])) for w in wsz]
    K["S9"] = {"statusy_csv_zgodne": zg_csv, "obraz": (out / "K15_5.png").is_file(), "n_plikow": len(pliki),
               "status": _status(zg_csv and (out / "K15_5.png").is_file() and bool(wsz))}
    wymagane = tuple(f"S{i}" for i in range(1, 10))
    ok = res["blad"] is None and all(K.get(x, {}).get("status") == "PASS" for x in wymagane)
    res["odbior"] = {"przebieg": _status(ok), "wymagane": list(wymagane),
                     "wiersze": {str(w["wiersz"]): (w["werdykt"] if ok else "FAIL (przebieg)") for w in wsz},
                     "T51": _status(ok)}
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
