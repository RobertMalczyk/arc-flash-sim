"""K15.1 (B1): kwalifikacja źródeł V3 — S08 (NIST TN 2188, próba 2-19 = E5) i S04 (Togay = E8, N3) (T35, A03).

Kryteria: raporty/K15_1_specyfikacja.md. Statusy wielkości W1–W9 wynikają z reguły §2 zastosowanej do pól kart; każdy cytat wyciągu
jest sprawdzany w tekście PDF (PyMuPDF, normalizacja N §4). Przebieg nie digitalizuje krzywych i nie otwiera inputs/S07/.
Uruchomienie:  python -X utf8 -m arcflash.k15_1 [--runs runs]
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import hashlib
import json
import re
import shutil
import sys
import unicodedata
from pathlib import Path

from . import luk
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file
from .partition import AccessDenied, DevLoader, RegistryError, check_partition, validate

SPEC_REL = "raporty/K15_1_specyfikacja.md"
PRACA_REL = "rejestr/praca_ai.jsonl"
ZRODLA = {
    "S08": {"pdf": "inputs/S08/NIST.TN.2188.pdf", "zrodlo": "inputs/S08/zrodlo.json", "wyciag": "zrodla/NIST_TN2188_wyciag.json",
            "karta": "zrodla/karty_V3/NIST-2-19.json", "pobranie": "pobranie_S08"},
    "S04": {"pdf": "inputs/S04/electrica-2026-25213.pdf", "zrodlo": "inputs/S04/zrodlo.json", "wyciag": "zrodla/Togay2026_wyciag.json",
            "karta": "zrodla/karty_V3/TOGAY.json", "pobranie": "pobranie_S04"},
}
REJ1_REL, REJ1_SHA = "zrodla/rejestr_rodzin.json", "30688571e6046b3045b0edbf6112342c789618a176e228d0d3ed78e19371bde6"
REJ2_REL = "zrodla/rejestr_rodzin_v2.json"
REJ3_REL = "zrodla/rejestr_rodzin_v3.json"
EXP_V3 = {"E5": "NIST-TN2188", "E8": "Togay", "N3": "Togay"}

PODAJE = ("publikacja podaje", "publikacja podaje (render)")
ETYKIETY = {"publikacja podaje": ("cytat",), "publikacja podaje (render)": ("cytat",), "wybór agenta": ("uzasadnienie", "wplyw"),
            "publikacja nie podaje": ("wplyw",)}
JEDNOSTKI = {"in": 0.0254, "ft": 0.3048, "mm": 0.001, "cm": 0.01, "m": 1.0, "kA": 1000.0, "kV": 1000.0, "MJ": 1e6, "kJ": 1000.0,
             "s": 1.0, "ms": 0.001, "psi": 6894.757293168361, "kPa": 1000.0, "A": 1.0, "V": 1.0, "J": 1.0, "Pa": 1.0, "1": 1.0,
             "Hz": 1.0, "kHz": 1000.0, "MPa": 1e6, "GPa": 1e9}

# spec. §1 — tabela wielkości (pola istotne / założenie dopuszczalne / zależności)
WIELKOSCI = {
    "W1": {"nazwa": "p(t) w komorach, EXP", "test": "T22", "zrodla": ["S08"],
           "istotne": ["geometria.przedzialy", "czujniki_p", "rysunek_p", "zegar_t0", "okno.zmiana_geometrii"],
           "zalozenia": ["p0", "T0", "pasmo_czujnika"], "zalezy": ["W2"]},
    "W2": {"nazwa": "moc i energia (wejście Replay)", "test": "T05", "zrodla": ["S08"],
           "istotne": ["rysunek_P", "port_pomiaru"], "zalozenia": ["E_calk"], "zalezy": []},
    "W3": {"nazwa": "otwór lub klapa, mechanizm odciążenia", "test": "A03/A04", "zrodla": ["S08", "S04"],
           "istotne": ["odciazenie.mechanizm", "odciazenie.polozenie", "odciazenie.wymiary_lub_pole"],
           "zalozenia": ["odciazenie.chwila_otwarcia"], "zalezy": []},
    "W4": {"nazwa": "u_res panelu, EXP", "test": "T24", "zrodla": ["S04"],
           "istotne": ["panel", "panel.wymiary", "panel.grubosc", "material", "podpory", "u_res", "pomiar_u.metoda_dokladnosc", "proba",
                       "wejscie_energii_proby", "geometria.przedzialy", "odciazenie.w_probie"], "zalozenia": [], "zalezy": []},
    "W5": {"nazwa": "u panelu z FEA autorów, NUM", "test": "T25", "zrodla": ["S04"],
           "istotne": ["panel.wymiary", "panel.grubosc", "material_modelu", "podpory_modelu", "obciazenie_modelu", "u_FEA", "stan_klap"],
           "zalozenia": [], "zalezy": []},
    "W6": {"nazwa": "p w komorach z CFD autorów, NUM", "test": "T25", "zrodla": ["S04"],
           "istotne": ["rysunek_p_CFD", "wejscie_mocy_modelu", "geometria.przedzialy", "odciazenie_modelu"], "zalozenia": ["p0", "T0"],
           "zalezy": []},
    "W7": {"nazwa": "T gazu, EXP", "test": "T32", "zrodla": ["S08", "S04"], "istotne": ["czujnik_T_gazu"], "zalozenia": [], "zalezy": []},
    "W8": {"nazwa": "u dynamiczne, EXP", "test": "T24", "zrodla": ["S04", "S08"], "istotne": ["pomiar_u_t"], "zalozenia": [], "zalezy": []},
    "W9": {"nazwa": "model klapy na zawiasie (dane M11, bez EXP)", "test": "M11", "zrodla": ["S04", "S08"],
           "istotne": ["klapa.wymiary", "klapa.os_zawiasu"], "zalozenia": ["klapa.masa_lub_J", "klapa.prog_zwolnienia"], "zalezy": []},
}
GEOM = {"geometria.przedzialy", "czujniki_p", "odciazenie.polozenie", "odciazenie.wymiary_lub_pole", "panel.wymiary", "panel.grubosc",
        "klapa.wymiary", "klapa.os_zawiasu"}
MECHANIZMY = ("zawias", "rozerwanie", "przepalenie", "inny", "brak")


class K151Error(RuntimeError):
    def __init__(self, kod: str, msg: str, odczyty: dict | None = None):
        super().__init__(f"{kod}: {msg}")
        self.kod, self.odczyty = kod, odczyty or {}


def _json(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ---------------- N: normalizacja tekstu (spec. §4) ----------------
def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).replace("­", "")
    return re.sub(r"\s+", " ", s).strip()


def bez_przeniesien(s: str) -> str:
    return re.sub(r"(?<=[^\W\d_])- (?=[^\W\d_])", "", s)


def teksty_stron(pdf: Path) -> list[str]:
    import fitz
    with fitz.open(str(pdf)) as d:
        return [norm(p.get_text()) for p in d]


def cytat_w_tekscie(cytat: str, strona: str) -> str | None:
    c = norm(cytat)
    if c and c in strona:
        return "N1"
    if c and (bez_przeniesien(c) in bez_przeniesien(strona)):
        return "N2"
    return None


def liczba(zapis: str) -> float:
    z = norm(zapis).replace(",", "").replace(" ", "")
    if not re.fullmatch(r"[-+]?\d+(\.\d+)?([eE][-+]?\d+)?", z):
        raise ValueError(f"zapis {zapis!r} nie jest liczbą")
    return float(z)


# ---------------- K1: PDF ----------------
def _wpisy(praca: Path, rodzaj: str) -> list[dict]:
    out = []
    for ln in Path(praca).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            d = json.loads(ln)
            if d.get("rodzaj") == rodzaj and d.get("zadanie") == "K15.1":
                out.append(d)
    return out


def sprawdz_pdf(pdf: Path, zrodlo: dict, wyciag: dict, wpisy: list[dict]) -> dict:
    b = Path(pdf).read_bytes()
    s = hashlib.sha256(b).hexdigest()
    od = {"sha_pliku": s, "sha_zrodlo": zrodlo["sha256"], "sha_wyciagu": wyciag["sha256"], "sha_wpisow": [w.get("sha256") for w in wpisy],
          "rozmiar_B": len(b), "naglowek": b[:5].decode("latin-1")}
    if not (s == zrodlo["sha256"] == wyciag["sha256"] and wpisy and all(w.get("sha256") == s for w in wpisy) and b.startswith(b"%PDF")
            and len(b) == zrodlo["rozmiar_B"]):
        raise K151Error("E_PDF", f"SHA {s[:16]}… niezgodny ze źródłem/wyciągiem/wpisem albo zły nagłówek/rozmiar", od)
    return od


# ---------------- K2, K3: wyciąg ----------------
def sprawdz_cytaty(wyc: dict, strony: list[str]) -> dict:
    wyn, render = {}, []
    for k, c in wyc["cytaty"].items():
        if c.get("render"):
            render.append(k)
            continue
        n = c["strona_pdf"]
        if not (1 <= n <= len(strony)):
            raise K151Error("E_CYTAT", f"cytat {k}: strona {n} poza PDF", {"klucz": k})
        w = cytat_w_tekscie(c["tekst"], strony[n - 1])
        if w is None:
            raise K151Error("E_CYTAT", f"cytat {k} nie występuje na stronie PDF {n}", {"klucz": k, "tekst": c["tekst"], "strona": n})
        wyn[k] = w
    return {"n_tekstowych": len(wyn), "n_render": len(render), "render": render, "wariant": wyn,
            "n_N2": sum(v == "N2" for v in wyn.values())}


def sprawdz_liczby(wyc: dict) -> dict:
    out = {}
    for k, w in wyc["wielkosci"].items():
        c = wyc["cytaty"].get(w["cytat"])
        if c is None:
            raise K151Error("E_WARTOSC", f"wielkość {k}: brak cytatu {w['cytat']}", {"klucz": k})
        if norm(w["zapis"]) not in norm(c["tekst"]):
            raise K151Error("E_WARTOSC", f"wielkość {k}: zapis {w['zapis']!r} nie występuje w cytacie {w['cytat']}", {"klucz": k})
        try:
            v = liczba(w["zapis"])
        except ValueError as e:
            raise K151Error("E_WARTOSC", f"wielkość {k}: {e}", {"klucz": k})
        if v != float(w["wartosc_zrodla"]) or w["jednostka_zrodla"] not in JEDNOSTKI:
            raise K151Error("E_WARTOSC", f"wielkość {k}: {w['wartosc_zrodla']} ≠ liczba z zapisu {v} albo jednostka spoza tabeli",
                            {"klucz": k, "zapis": w["zapis"], "wartosc_zrodla": w["wartosc_zrodla"]})
        out[k] = {"wartosc_zrodla": v, "jednostka": w["jednostka_zrodla"], "SI": v * JEDNOSTKI[w["jednostka_zrodla"]]}
    return {"n": len(out), "wielkosci": out}


# ---------------- K4: karta ----------------
def sprawdz_karte(k: dict, wyc: dict) -> dict:
    lista = []
    for nazwa, p in k["pola"].items():
        po = p.get("pochodzenie")
        if not isinstance(po, dict):
            raise K151Error("E_POCHODZENIE", f"pole {nazwa} bez pochodzenia", {"pole": nazwa})
        et = po.get("etykieta")
        if et not in ETYKIETY or any(not po.get(x) for x in ETYKIETY[et]):
            raise K151Error("E_ETYKIETA", f"pole {nazwa}: etykieta {et!r} bez wymaganych {ETYKIETY.get(et)}", {"pole": nazwa})
        if et == "publikacja nie podaje" and not (po.get("zalozenie") or po.get("brak")):
            raise K151Error("E_ETYKIETA", f"pole {nazwa}: 'publikacja nie podaje' bez założenia ani braku", {"pole": nazwa})
        cyt = po.get("cytat")
        cyt = [cyt] if isinstance(cyt, str) else (cyt or [])
        for c in cyt:
            if c not in wyc["cytaty"]:
                raise K151Error("E_ETYKIETA", f"pole {nazwa}: cytat {c!r} spoza wyciągu", {"pole": nazwa})
        if et == "publikacja podaje (render)" and not all(wyc["cytaty"][c].get("render") for c in cyt):
            raise K151Error("E_ETYKIETA", f"pole {nazwa}: etykieta render bez cytatu render", {"pole": nazwa})
        klucze = p.get("klucze_wyciagu") or ([p["klucz_wyciagu"]] if "klucz_wyciagu" in p else [])
        if klucze:
            wart = p["wartosc"] if isinstance(p["wartosc"], list) and len(klucze) > 1 else [p["wartosc"]]
            if len(wart) != len(klucze):
                raise K151Error("E_ZRODLO", f"pole {nazwa}: liczba wartości ≠ liczba kluczy wyciągu", {"pole": nazwa})
            for kk, v in zip(klucze, wart):
                w = wyc["wielkosci"][kk]
                si = float(w["wartosc_zrodla"]) * JEDNOSTKI[w["jednostka_zrodla"]]
                if not isinstance(v, (int, float)) or abs(float(v) - si) > 1e-12 * max(abs(si), 1e-300):
                    raise K151Error("E_ZRODLO", f"pole {nazwa} = {v!r} ≠ wyciąg {kk} × jednostka = {si!r}", {"pole": nazwa, "karta": v, "SI": si})
        lista.append({"pole": nazwa, "etykieta": et, "wartosc": p.get("wartosc"), "cytat": cyt, "klucze_wyciagu": klucze})
    return {"n_pol": len(lista), "etykiety": {e: sum(x["etykieta"] == e for x in lista) for e in ETYKIETY}, "pola": lista}


# ---------------- K5, K6: statusy, klasa geometrii, R-MECH ----------------
def _etykieta(k: dict, pole: str) -> str | None:
    p = k["pola"].get(pole)
    return None if p is None else p["pochodzenie"].get("etykieta")


def _brak(k: dict, pole: str) -> dict:
    p = k["pola"].get(pole)
    if p is None:
        return {"pole": pole, "etykieta": None, "brak": "pole nieobecne w karcie", "odblokowanie": f"uzupełnić kartę polem {pole}"}
    po = p["pochodzenie"]
    return {"pole": pole, "etykieta": po.get("etykieta"),
            "brak": po.get("brak") or po.get("zalozenie") or ("wybór agenta: " + str(po.get("uzasadnienie"))),
            "odblokowanie": po.get("odblokowanie") or f"wartość '{pole}' z publikacji, od autorów albo z nowego pomiaru"}


def status_zrodla(wid: str, k: dict, zalezne: dict) -> dict:
    W = WIELKOSCI[wid]
    braki = [_brak(k, f) for f in W["istotne"] if _etykieta(k, f) not in PODAJE]
    braki += [_brak(k, f) | {"zalozenie_dopuszczalne": True} for f in W["zalozenia"] if _etykieta(k, f) is None]
    for z in W["zalezy"]:
        if zalezne.get(z) != "ocenialna":
            braki.append({"pole": z, "etykieta": None, "brak": f"wielkość zależna {z} ma status {zalezne.get(z)!r}",
                          "odblokowanie": f"{z} ocenialna (zmierzony przebieg mocy właściwego portu)"})
    if not braki:
        return {"status": "ocenialna", "braki": []}
    if wid == "W2" and _etykieta(k, "E_calk") in PODAJE:
        return {"status": "tylko E — scenariusz zadany", "braki": braki}
    return {"status": "BLOCKED", "braki": braki}


def statusy(karty: dict) -> dict:
    out, glob = {}, {}
    for wid in ("W2", "W1", "W3", "W4", "W5", "W6", "W7", "W8", "W9"):
        W = WIELKOSCI[wid]
        per = {s: status_zrodla(wid, karty[s], {z: glob.get(z) for z in W["zalezy"]}) for s in W["zrodla"]}
        st = [v["status"] for v in per.values()]
        g = "ocenialna" if "ocenialna" in st else ("tylko E — scenariusz zadany" if "tylko E — scenariusz zadany" in st else "BLOCKED")
        glob[wid] = g
        out[wid] = {"nazwa": W["nazwa"], "test": W["test"], "status": g, "zrodla": per,
                    "zrodlo_oceny": [s for s, v in per.items() if v["status"] == "ocenialna"]}
    return {w: out[w] for w in sorted(out)}


def klasa_geometrii(karty: dict) -> dict:
    out = {}
    for s, k in karty.items():
        pola = sorted({f for W in WIELKOSCI.values() if s in W["zrodla"] for f in W["istotne"] if f in GEOM and f in k["pola"]})
        brak = [f for f in pola if _etykieta(k, f) not in PODAJE]
        out[s] = {"klasa": "benchmark" if pola and not brak else "demo", "pola_geometrii": pola, "brakujace": brak}
    return out


def rmech(karty: dict, st: dict, klasy: dict) -> dict:
    mech = {}
    for s, k in karty.items():
        p = k["pola"].get("odciazenie.mechanizm")
        m = p.get("wartosc") if p and _etykieta(k, "odciazenie.mechanizm") in PODAJE else None
        if m is not None and m not in MECHANIZMY:
            raise K151Error("E_ETYKIETA", f"{s}: mechanizm {m!r} spoza {MECHANIZMY}")
        mech[s] = m
    w1 = st["W1"]["zrodla"]["S08"]["status"] == "ocenialna"
    jedna = bool(w1 and mech.get("S08") == "zawias" and klasy["S08"]["klasa"] == "benchmark")
    return {"mechanizm": mech, "W1_ocenialna": w1, "klasa_S08": klasy["S08"]["klasa"], "jedna_geometria": jedna,
            "R_MECH_1": "okno p E5 od t0 do pierwszej zmiany geometrii" + ("" if mech.get("S08") == "zawias" else
                                                                               " (mechanizm E5 ≠ zawias: koniec okna = pierwsze otwarcie w próbie)"),
            "R_MECH_2": "p E5 nie waliduje ruchu klapy" if mech.get("S08") != "zawias" else "mechanizm E5 = zawias",
            "decyzja": None if jedna else "wymagana decyzja D01 v2 (zakres V3)"}


# ---------------- K7: rejestr rodzin v3 ----------------
def sprawdz_rejestr(reg: dict, root: Path = ROOT) -> dict:
    try:
        validate(reg)
    except RegistryError as e:
        raise K151Error("E_REJESTR", str(e))
    cp = check_partition(reg)
    rodz = {f["family_id"]: f for f in reg["rodziny"]}
    role = {e["exp_id"]: (f["family_id"], e["rola"]) for f in reg["rodziny"] for e in f["eksperymenty"]}
    od = {"sha_v1": sha256_file(root / REJ1_REL), "sha_v2": sha256_file(root / REJ2_REL), "role_V3": {x: role.get(x) for x in EXP_V3},
          "n_kolizji": cp["n_kolizji"]}
    pubs_ok = all(rodz.get(f) and rodz[f]["publikacje"] and all(pp.get("sha256") == sha256_file(root / pp["plik"]) for pp in rodz[f]["publikacje"])
                  for f in set(EXP_V3.values()))
    if (od["sha_v1"] != REJ1_SHA or reg.get("wersja") != 3 or reg.get("poprzednia", {}).get("sha256") != od["sha_v2"]
            or any(role.get(x) != (f, "TEST") for x, f in EXP_V3.items()) or cp["n_kolizji"] or not pubs_ok):
        raise K151Error("E_REJESTR", f"rejestr v3 niezgodny z §5/K7: role {od['role_V3']}, kolizje {cp['n_kolizji']}, publikacje {pubs_ok}", od)
    dl = DevLoader(reg, store=root / "inputs")
    odm = {}
    for x in EXP_V3:
        try:
            dl.open(x, "S08/zrodlo.json")
            odm[x] = False
        except AccessDenied:
            odm[x] = True
    if not all(odm.values()) or dl.reads:
        raise K151Error("E_REJESTR", f"bramka DevLoader wydała dane V3: {odm}", od)
    return od | {"odmowy": odm, "odczyty_bramki": dl.reads, "korzenie": cp["korzenie"]}


# ---------------- K9: przypadki błędne ----------------
def _probuj(fn, kod: str) -> dict:
    try:
        od = fn()
        return {"status": "BRAK_ODMOWY", "kod": None, "oczekiwany": kod, "odczyty": od}
    except K151Error as e:
        return {"status": "ODMOWA" if e.kod == kod else "INNA_ODMOWA", "kod": e.kod, "oczekiwany": kod, "komunikat": str(e)}


def _zapisz(p: Path, o) -> Path:
    p.write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return p


def przypadki_bledne(out: Path, root: Path, wyc: dict, karty: dict, strony: dict, reg: dict) -> dict:
    d = out / "bledne"
    d.mkdir()
    # X1: PDF S08 z jednym bajtem zmienionym
    b = bytearray((root / ZRODLA["S08"]["pdf"]).read_bytes())
    b[len(b) // 2] ^= 0xFF
    (d / "X1.pdf").write_bytes(bytes(b))
    zr8, wp8 = _json(root / ZRODLA["S08"]["zrodlo"]), _wpisy(root / PRACA_REL, ZRODLA["S08"]["pobranie"])
    # X2: cytat tekstowy S04 z jednym słowem zmienionym
    w2 = copy.deepcopy(wyc["S04"])
    k2 = next(k for k, c in w2["cytaty"].items() if not c.get("render"))
    slowa = w2["cytaty"][k2]["tekst"].split(" ")
    i2 = next(i for i, s in enumerate(slowa) if len(s) > 3 and s.isalpha())
    slowa[i2] = slowa[i2] + "zz"
    w2["cytaty"][k2]["tekst"] = " ".join(slowa)
    _zapisz(d / "X2_wyciag_S04.json", w2)
    # X3: zapis wielkości S08 zmieniony o jedną cyfrę
    w3 = copy.deepcopy(wyc["S08"])
    k3 = next(iter(w3["wielkosci"]))
    z = w3["wielkosci"][k3]["zapis"]
    j = max(i for i, ch in enumerate(z) if ch.isdigit())
    w3["wielkosci"][k3]["zapis"] = z[:j] + str((int(z[j]) + 1) % 10) + z[j + 1:]
    _zapisz(d / "X3_wyciag_S08.json", w3)
    # X4–X6: kopie karty S08
    k4 = copy.deepcopy(karty["S08"])
    p4 = next(iter(k4["pola"]))
    del k4["pola"][p4]["pochodzenie"]
    k5 = copy.deepcopy(karty["S08"])
    k5["pola"][p4]["pochodzenie"] = {"etykieta": "wybór agenta", "uzasadnienie": "przypadek błędny X5 (bez wpływu)"}
    s6 = next(s for s in ("S08", "S04") if any("klucz_wyciagu" in p or "klucze_wyciagu" in p for p in karty[s]["pola"].values()))
    k6 = copy.deepcopy(karty[s6])
    p6 = next(n for n, p in k6["pola"].items() if "klucz_wyciagu" in p or "klucze_wyciagu" in p)
    k6["pola"][p6]["wartosc"] = [v * 1.01 for v in k6["pola"][p6]["wartosc"]] if isinstance(k6["pola"][p6]["wartosc"], list) \
        else k6["pola"][p6]["wartosc"] * 1.01
    for n, kk in (("X4", k4), ("X5", k5), ("X6", k6)):
        _zapisz(d / f"{n}_karta.json", kk)
    # X7: pole istotne W1 z 'publikacja podaje' na 'publikacja nie podaje'
    k7 = copy.deepcopy(karty["S08"])
    p7 = next((f for f in WIELKOSCI["W1"]["istotne"] if _etykieta(k7, f) in PODAJE), None)
    if p7 is not None:
        k7["pola"][p7]["pochodzenie"] = {"etykieta": "publikacja nie podaje", "brak": "przypadek błędny X7", "wplyw": "W1 bez pola"}
    _zapisz(d / "X7_karta.json", k7)
    # X8: rejestr v3 z E5 w roli CAL
    r8 = copy.deepcopy(reg)
    for f in r8["rodziny"]:
        for e in f["eksperymenty"]:
            if e["exp_id"] == "E5":
                e["rola"] = "CAL"
    _zapisz(d / "X8_rejestr.json", r8)

    def x7():
        if p7 is None:
            return {"uwaga": "W1 nie ma pola 'publikacja podaje' do zmiany"}
        st = statusy({"S08": _json(d / "X7_karta.json"), "S04": karty["S04"]})["W1"]
        pola = [b_["pole"] for b_ in st["zrodla"]["S08"]["braki"]]
        if st["status"] == "BLOCKED" and p7 in pola:
            raise K151Error("S_BLOCKED", f"W1 BLOCKED z polem {p7} w wykazie", {"braki": pola})
        return {"status_W1": st["status"], "braki": pola}

    X = {
        "X1": _probuj(lambda: sprawdz_pdf(d / "X1.pdf", zr8, wyc["S08"], wp8), "E_PDF"),
        "X2": _probuj(lambda: sprawdz_cytaty(_json(d / "X2_wyciag_S04.json"), strony["S04"]), "E_CYTAT"),
        "X3": _probuj(lambda: sprawdz_liczby(_json(d / "X3_wyciag_S08.json")), "E_WARTOSC"),
        "X4": _probuj(lambda: sprawdz_karte(_json(d / "X4_karta.json"), wyc["S08"]), "E_POCHODZENIE"),
        "X5": _probuj(lambda: sprawdz_karte(_json(d / "X5_karta.json"), wyc["S08"]), "E_ETYKIETA"),
        "X6": _probuj(lambda: sprawdz_karte(_json(d / "X6_karta.json"), wyc[s6]), "E_ZRODLO"),
        "X7": _probuj(x7, "S_BLOCKED"),
        "X8": _probuj(lambda: sprawdz_rejestr(_json(d / "X8_rejestr.json"), root), "E_REJESTR"),
    }
    return {"przypadki": X, "n_ok": sum(v["status"] == "ODMOWA" for v in X.values()), "n": len(X),
            "zmienione": {"X2": k2, "X3": k3, "X4_X5": p4, "X6": [s6, p6], "X7": p7}}


# ---------------- render pól 'render' ----------------
def renderuj(out: Path, root: Path, wyc: dict) -> list[str]:
    import fitz
    pliki = []
    for s, w in wyc.items():
        r = {k: c["render"] for k, c in w["cytaty"].items() if c.get("render")}
        if not r:
            continue
        with fitz.open(str(root / ZRODLA[s]["pdf"])) as dpdf:
            for k, rr in r.items():
                pg = dpdf[rr["strona_pdf"] - 1]
                pix = pg.get_pixmap(dpi=150, clip=fitz.Rect(*rr["prostokat_pt"]))
                f = out / "render" / f"{s}_{k}.png"
                f.parent.mkdir(exist_ok=True)
                pix.save(str(f))
                pliki.append(f"render/{s}_{k}.png")
    return pliki


# ---------------- przebieg ----------------
def _wejscia() -> list[str]:
    rel = [v[x] for v in ZRODLA.values() for x in ("pdf", "zrodlo", "wyciag", "karta")]
    return rel + [REJ1_REL, REJ2_REL, REJ3_REL]


def _przebieg(out: Path, res: dict, root: Path) -> None:
    K = res["kontrole"]
    w = out / "wejscia"
    for rel in _wejscia():
        (w / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / rel, w / rel)
    res["wejscia_sha256"] = {rel: sha256_file(root / rel) for rel in _wejscia()}
    wyc = {s: _json(root / z["wyciag"]) for s, z in ZRODLA.items()}
    karty = {s: _json(root / z["karta"]) for s, z in ZRODLA.items()}
    strony = {s: teksty_stron(root / z["pdf"]) for s, z in ZRODLA.items()}
    reg = _json(root / REJ3_REL)

    def krok(kid, fn):
        try:
            K[kid] = {"status": "PASS", **fn()}
        except K151Error as e:
            K[kid] = {"status": "FAIL", "kod": e.kod, "komunikat": str(e), "odczyty": e.odczyty}

    krok("K1", lambda: {s: sprawdz_pdf(root / z["pdf"], _json(root / z["zrodlo"]), wyc[s], _wpisy(root / PRACA_REL, z["pobranie"]))
                        for s, z in ZRODLA.items()})
    krok("K2", lambda: {s: sprawdz_cytaty(wyc[s], strony[s]) for s in ZRODLA})
    krok("K3", lambda: {s: sprawdz_liczby(wyc[s]) for s in ZRODLA})
    krok("K4", lambda: {s: sprawdz_karte(karty[s], wyc[s]) for s in ZRODLA})
    st = statusy(karty)
    kl = klasa_geometrii(karty)
    pelne = all(v["status"] in ("ocenialna", "BLOCKED", "tylko E — scenariusz zadany") and
                (v["status"] == "ocenialna" or all(z["braki"] for z in v["zrodla"].values() if z["status"] != "ocenialna")) for v in st.values())
    K["K5"] = {"status": "PASS" if pelne and len(st) == 9 else "FAIL", "wielkosci": st}
    krok("K6", lambda: {"klasy": kl, "R_MECH": rmech(karty, st, kl)})
    krok("K7", lambda: sprawdz_rejestr(reg, root))
    bl = przypadki_bledne(out, root, wyc, karty, strony, reg)
    K["K9"] = {"status": "PASS" if bl["n_ok"] == bl["n"] else "FAIL", **bl}
    res["_render"] = renderuj(out, root, wyc)
    with open(out / "wielkosci_V3.csv", "w", encoding="utf-8", newline="\n") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["ID", "wielkosc", "test", "status", "zrodlo_oceny", "braki", "klasy_geometrii"])
        for wid, v in st.items():
            braki = "; ".join(f"{s}:{b_['pole']}" for s, z in v["zrodla"].items() for b_ in z["braki"] if not b_.get("zalozenie_dopuszczalne"))
            wr.writerow([wid, v["nazwa"], v["test"], v["status"], ",".join(v["zrodlo_oceny"]), braki,
                         ",".join(f"{s}:{kl[s]['klasa']}" for s in WIELKOSCI[wid]["zrodla"])])


def run(runs: Path, run_id: str | None = None, root: Path = ROOT) -> Path:
    import fitz
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K15.1-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    res = {"run_id": run_id, "stage": "K15", "increment": "K15.1 kwalifikacja źródeł V3 (B1): S08 NIST TN 2188 próba 2-19, S04 Togay",
           "rodzaj": "TECH kwalifikacja danych (T35, A03); jawne, bez powiernika (D03 v4)", "started": t0.isoformat(),
           "code_sha256": code_hash(), "env": env_versions() | {"pymupdf": fitz.VersionBind},
           "spec": {"file": SPEC_REL, "sha256": sha256_file(root / SPEC_REL)},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k15_1"] + sys.argv[1:]), "kontrole": {}, "blad": None}
    with luk.zapis_dostepu() as audyt:
        try:
            _przebieg(out, res, root)
        except Exception as e:  # zapis zamiast wywrócenia
            import traceback
            res["blad"] = f"{type(e).__name__}: {e}"
            res["blad_slad"] = traceback.format_exc()[-3000:]
    render = res.pop("_render", [])
    pl = list(audyt)
    res["audyt_otwarc"] = {"n": len(pl), "pod_tests": [p for p in pl if p.startswith("tests/")], "oracle": [p for p in pl if "technical-oracles" in p],
                           "S07": [p for p in pl if p.startswith("inputs/S07")], "pliki": pl}
    K = res["kontrole"]
    pliki_out = [p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()]
    csv_serii = [p for p in pliki_out if p.endswith(".csv") and p != "wielkosci_V3.csv"]
    png = sorted(p for p in pliki_out if p.endswith(".png"))
    A = res["audyt_otwarc"]
    K["K8"] = {"status": "PASS" if (not A["pod_tests"] and not A["oracle"] and not A["S07"] and not csv_serii and png == sorted(render)
                                    and res["blad"] is None) else "FAIL", "csv_serii": csv_serii, "png": png, "render_oczekiwane": render}
    wymagane = tuple(f"K{i}" for i in range(1, 10))
    ok = res["blad"] is None and all(K.get(x, {}).get("status") == "PASS" for x in wymagane)
    st = K.get("K5", {}).get("wielkosci", {})
    rm = K.get("K6", {}).get("R_MECH", {})
    res["odbior"] = {"T35": "PASS" if ok else "FAIL", "przebieg": "PASS" if ok else "FAIL",
                     "statusy": {w: v["status"] for w, v in st.items()}, "jedna_geometria": rm.get("jedna_geometria"),
                     "decyzja": rm.get("decyzja"), "klasy": {s: v["klasa"] for s, v in K.get("K6", {}).get("klasy", {}).items()}}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    out = run(Path(a.runs))
    r = _json(out / "results.json")
    print(json.dumps({"run": str(out), "odbior": r["odbior"], "blad": r["blad"],
                      "kontrole": {k: v.get("status") for k, v in r["kontrole"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
