"""M07 Electrical Arc Model: wspólny interfejs mocy łuku w trybach Replay i Predictive (T40, K03.3; F04a/F04b).

Kryteria: raporty/K03_3_specyfikacja.md. Jeden schemat wyjścia `M07-moc-v1` (SCHEMAT_KLUCZE) dla:
- Replay P(t)  — czas.wczytaj (T33), energia moc.energia (luki jawne, odmowa ekstrapolacji, E ≤ 0 → E_ZNAK),
- Replay U/I   — moc.wczytaj_ui (T05, konwencja odbiornikowa),
- Replay tylko E — energia bez przebiegu: wyłącznie kontrola bilansu (uzycie = tylko_bilans), bez P(t),
- Predictive   — obwód DC z prawem łuku U_łuk = const (zastępcze, wersjonowane); bez etykiet (zmierzonej P/E) na wejściu.
Bramki odbiorcy (M08, analiza czasowa) wydają przebieg zawsze razem z lukami; z samej energii nie odtwarzają kształtu.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import moc
from .czas import CzasError, Seria, calka_okna, siatka_srednia, wczytaj, znajdz_luki
from .manifest import sha256_file

SCHEMAT = "M07-moc-v1"
KONWENCJA = "odbiornikowa, P>0 do łuku"
SCHEMAT_KLUCZE = {"schemat", "tryb", "rodzaj_wejscia", "port", "t_s", "P_W", "E_J", "status_E", "E_pokryte_J", "pokrycie",
                  "luki_s", "okno_s", "jakosc", "uzycie", "wersja_prawa_luku", "konwencja", "wejscia", "szczegoly"}
RODZAJE = {"Replay": {"P(t)", "U/I", "tylko_E"}, "Predictive": {"obwod"}}
PRED_DOZWOLONE = {"charakter", "port", "zrodlo", "obwod", "prawo_luku", "t_zaplonu_s", "t_wylaczenia_s", "dt_s"}
ETYKIETA = re.compile(r"^(P|E)_|moc|energia|pomiar|rejestr", re.IGNORECASE)   # zmierzona P/E = etykieta (M18)
PRAWA = {"U_stale"}
PROG_BILANSU = 0.005    # Katalog T40/T05: E ≤0,5%
ROOT = Path(__file__).resolve().parents[1]


# ---------- zapis dostępu (niezależny od deklaracji adaptera) ----------
_AKTYWNE: list[list[str]] = []
_HOOK = [False]
_POMIN = tuple(str(Path(p).resolve()).lower() for p in {sys.prefix, sys.base_prefix})


def _hook(ev, args):
    if ev == "open" and _AKTYWNE and args and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.fsdecode(args[0])
        for log in _AKTYWNE:
            log.append(p)


def _norm(p: str) -> str | None:
    r = Path(p).resolve()
    if str(r).lower().startswith(_POMIN) or r.suffix in {".py", ".pyc", ".pyd", ".dll", ".so"}:
        return None
    try:
        return r.relative_to(ROOT).as_posix()
    except ValueError:
        return r.as_posix()


@contextmanager
def zapis_dostepu():
    """Rejestruje pliki otwierane w bloku (zdarzenie audytu 'open'); po wyjściu lista znormalizowana i bez powtórzeń."""
    if not _HOOK[0]:
        sys.addaudithook(_hook)
        _HOOK[0] = True
    log: list[str] = []
    _AKTYWNE.append(log)
    try:
        yield log
    finally:
        _AKTYWNE.remove(log)
        norm = [n for n in (_norm(p) for p in log) if n]
        log[:] = list(dict.fromkeys(norm))


# ---------- rekord wspólnego schematu ----------
def _rekord(tryb, rodzaj, port, s: Seria | None, e: dict | None, okno, wersja, pliki, szczegoly) -> dict:
    m = {"schemat": SCHEMAT, "tryb": tryb, "rodzaj_wejscia": rodzaj, "port": port, "okno_s": [float(okno[0]), float(okno[1])],
         "wersja_prawa_luku": wersja, "konwencja": KONWENCJA, "szczegoly": szczegoly,
         "wejscia": {_norm(str(p)) or str(p): sha256_file(Path(p)) for p in pliki}}
    if s is None:   # tylko E
        m.update(t_s=None, P_W=None, E_J=float(e["E_J"]), status_E="tylko_E", E_pokryte_J=None, pokrycie=None, luki_s=None,
                 jakosc="bez_historii_czasowej", uzycie="tylko_bilans")
    else:
        m.update(t_s=s.t_s.tolist(), P_W=s.v.tolist(), E_J=e["E_J"], status_E=e["status_okna"], E_pokryte_J=e["E_pokryte_J"],
                 pokrycie=e["pokrycie"], luki_s=[list(g) for g in s.luki], jakosc="luka" if s.luki else "ok",
                 uzycie="analiza_czasowa+bilans")
    sprawdz_schemat(m)
    return m


def replay(csv_path: Path, port_luku: str, okno) -> dict:
    """Adapter Replay: CSV 't_lok_s,P_W' + JSON (T33) albo CSV U/I + JSON (T05). Energia w oknie przez moc.energia."""
    csv_path = Path(csv_path)
    with open(csv_path, encoding="utf-8") as f:
        head = [c.strip() for c in f.readline().split(",")]
    if head == ["t_lok_s", "P_W"]:
        s = wczytaj(csv_path)
        if s.port != port_luku:
            raise CzasError("E_PORT", f"{csv_path.name}: rejestracja z portu {s.port!r}, port łuku to {port_luku!r}")
        rec, rodzaj, szcz = {"P": s, "fazy": {}}, "P(t)", {"zegar": s.zegar}
    else:
        rec = moc.wczytaj_ui(csv_path, port_luku)
        rodzaj, szcz = "U/I", {k: rec["meta"][k] for k in ("topologia", "fazy", "prad_odwrocony")}
    e = moc.energia(rec, float(okno[0]), float(okno[1]))
    return _rekord("Replay", rodzaj, port_luku, rec["P"], e, okno, None, [csv_path, csv_path.with_suffix(".json")], szcz)


def replay_karta(case_path: Path) -> dict:
    """Adapter Replay z karty przypadku (K04.2): source.csv 't_s,P_W' (t od zapłonu), okno = zakres danych karty.
    Karta nie podaje portu elektrycznego — port '<case_id>/source' zapisany jawnie w szczegółach."""
    from .power import PowerError, load_power_csv
    case_path = Path(case_path)
    d = json.loads(case_path.read_text(encoding="utf-8"))
    src = d.get("source") or {}
    if not src.get("csv"):
        raise CzasError("E_BRAK_PT", f"{case_path.name}: brak source.csv (przebiegu P(t))")
    csv_path = case_path.parent / src["csv"]
    if not csv_path.exists():
        raise CzasError("E_BRAK_PT", f"{case_path.name}: plik P(t) {src['csv']!r} nie istnieje")
    try:
        t, p = load_power_csv(csv_path)
    except PowerError as e:
        raise CzasError("E_FORMAT", str(e)) from None
    port = f"{d.get('case_id', case_path.stem)}/source"
    s = Seria(t, p, "P_W", "W", "karta: t_s od zapłonu", port, znajdz_luki(t), csv_path.name)
    okno = (float(t[0]), float(t[-1]))
    e = moc.energia({"P": s, "fazy": {}}, *okno)
    szcz = {"zegar": s.zegar, "interpolacja_karty": src.get("interpolation"), "region_karty": src.get("region"),
            "port_uwaga": "karta nie podaje portu elektrycznego; port = <case_id>/source"}
    return _rekord("Replay", "P(t)", port, s, e, okno, None, [csv_path, case_path], szcz)


def tylko_energia(json_path: Path, port_luku: str) -> dict:
    """Energia podana bez przebiegu P(t): rekord schematu z t_s = P_W = None, użycie wyłącznie do kontroli bilansu."""
    json_path = Path(json_path)
    d = json.loads(json_path.read_text(encoding="utf-8"))
    if d.get("port") != port_luku:
        raise CzasError("E_PORT", f"{json_path.name}: energia z portu {d.get('port')!r}, port łuku to {port_luku!r}")
    if not isinstance(d.get("E_J"), (int, float)) or not math.isfinite(d["E_J"]) or "okno_s" not in d:
        raise CzasError("E_FORMAT", f"{json_path.name}: wymagane E_J [J] i okno_s")
    return _rekord("Replay", "tylko_E", port_luku, None, d, d["okno_s"], None, [json_path],
                   {"zrodlo_wartosci": d.get("zrodlo_wartosci")})


def _klucze(d: dict, pref: str = ""):
    for k, v in d.items():
        yield pref + k, k
        if isinstance(v, dict):
            yield from _klucze(v, pref + k + ".")


def predictive(json_path: Path) -> dict:
    """Adapter Predictive: obwód DC, U_zr − R·I − L·dI/dt − U_łuk = 0 z prawem U_łuk = const; tu tylko L = 0."""
    json_path = Path(json_path)
    par = json.loads(json_path.read_text(encoding="utf-8"))
    etyk = [full for full, k in _klucze(par) if ETYKIETA.search(k)]
    if etyk:
        raise CzasError("E_POMIAR_W_PREDICTIVE", f"{json_path.name}: {etyk} — zmierzona P/E to etykieta (M18), nie wejście "
                                                 "Predictive; wskazanych plików nie otwieram")
    obce = sorted(set(par) - PRED_DOZWOLONE)
    if obce:
        raise CzasError("E_PARAMETR", f"{json_path.name}: parametry spoza listy dozwolonej {obce}")
    prawo = par.get("prawo_luku") or {}
    if prawo.get("typ") not in PRAWA or not prawo.get("wersja"):
        raise CzasError("E_PRAWO", f"{json_path.name}: prawo łuku {prawo} — wymagany typ z {sorted(PRAWA)} i wersja")
    zr, ob = par["zrodlo"], par["obwod"]
    if zr.get("typ") != "DC" or float(ob["L_H"]) != 0.0:
        raise CzasError("E_ZAKRES", f"{json_path.name}: źródło {zr.get('typ')}, L = {ob['L_H']} H — zweryfikowany zakres: DC, L = 0")
    Uz, R, Ul = float(zr["U_zr_V"]), float(ob["R_Ohm"]), float(prawo["U_luk_V"])
    t0, t1, dt = float(par["t_zaplonu_s"]), float(par["t_wylaczenia_s"]), float(par["dt_s"])
    n = round((t1 - t0) / dt)
    if R <= 0 or n < 1 or abs(n * dt - (t1 - t0)) > 1e-9 * (t1 - t0):
        raise CzasError("E_PARAMETR", f"{json_path.name}: R = {R} Ω, okno [{t0}, {t1}] s, dt = {dt} s")
    I = max(0.0, (Uz - Ul) / R)                     # łuk podtrzymany tylko przy U_zr > U_łuk
    t = t0 + np.arange(n + 1) * dt
    t[-1] = t1
    P = np.full(t.size, Ul * I)
    s = Seria(t, P, "P_W", "W", "model", par["port"], znajdz_luki(t), json_path.name)
    c = calka_okna(s, t0, t1)
    e = {"E_J": c["calka_okno"], "status_okna": c["status_okna"], "E_pokryte_J": c["calka_pokryta"], "pokrycie": c["pokrycie"]}
    szcz = {"U_zr_V": Uz, "R_Ohm": R, "L_H": 0.0, "U_luk_V": Ul, "I_A": I, "prawo": prawo["typ"],
            "flagi": [] if I > 0 else ["luk_niepodtrzymany"]}
    return _rekord("Predictive", "obwod", par["port"], s, e, [t0, t1], prawo.get("wersja"), [json_path], szcz)


# ---------- walidacja i bramki odbiorcy ----------
def sprawdz_schemat(m: dict) -> None:
    def nie(msg):
        raise CzasError("E_SCHEMAT", msg)
    if set(m) != SCHEMAT_KLUCZE:
        nie(f"klucze {sorted(set(m) ^ SCHEMAT_KLUCZE)} niezgodne ze schematem {SCHEMAT}")
    if m["schemat"] != SCHEMAT or m["tryb"] not in RODZAJE or m["rodzaj_wejscia"] not in RODZAJE[m["tryb"]]:
        nie(f"schemat/tryb/rodzaj {m['schemat']}/{m['tryb']}/{m['rodzaj_wejscia']}")
    if not m["port"] or m["konwencja"] != KONWENCJA or not m["wejscia"]:
        nie("brak portu, konwencji lub pochodzenia")
    if (m["tryb"] == "Predictive") != bool(m["wersja_prawa_luku"]):
        nie(f"wersja prawa łuku {m['wersja_prawa_luku']!r} w trybie {m['tryb']}")
    if m["rodzaj_wejscia"] == "tylko_E":
        if m["t_s"] is not None or m["P_W"] is not None or m["uzycie"] != "tylko_bilans" or m["jakosc"] != "bez_historii_czasowej":
            nie("tylko E: przebieg niedozwolony, użycie wyłącznie do bilansu")
        return
    t, p = np.asarray(m["t_s"], float), np.asarray(m["P_W"], float)
    if t.size < 2 or t.size != p.size or not np.all(np.isfinite(t)) or not np.all(np.isfinite(p)) or np.any(np.diff(t) <= 0):
        nie("t_s/P_W: równej długości, skończone, t ściśle rosnący")
    luki = [list(g) for g in znajdz_luki(t)]
    if luki != m["luki_s"] or m["jakosc"] != ("luka" if luki else "ok"):
        nie(f"luki w przebiegu {luki} ≠ zapis {m['luki_s']} / jakość {m['jakosc']} (niejawna luka)")
    a, b = m["okno_s"]
    w_oknie = any(g0 < b and g1 > a for g0, g1 in luki)
    if w_oknie != (m["E_J"] is None) or m["uzycie"] != "analiza_czasowa+bilans":
        nie(f"E_J = {m['E_J']} przy lukach w oknie: {w_oknie}")


def przebieg_czasowy(m: dict) -> dict:
    """Przebieg dla analizy czasowej (M08), zawsze z lukami. Energia bez P(t) → E_BRAK_PT (kształtu nie odtwarzamy)."""
    sprawdz_schemat(m)
    if m["P_W"] is None:
        raise CzasError("E_BRAK_PT", f"{m['rodzaj_wejscia']}: energia bez przebiegu P(t) nie zasila analizy czasowej")
    return {"t_s": np.asarray(m["t_s"]), "P_W": np.asarray(m["P_W"]), "luki_s": m["luki_s"], "jakosc": m["jakosc"],
            "tryb": m["tryb"], "port": m["port"]}


def na_siatke(m: dict, siatka) -> list[dict]:
    """Moc średnia z całki na przedziałach wspólnej siatki (flagi 'luka' / 'poza_danymi' jak w T33)."""
    pc = przebieg_czasowy(m)
    s = Seria(pc["t_s"], pc["P_W"], "P_W", "W", "", pc["port"], [tuple(g) for g in pc["luki_s"]])
    return siatka_srednia(s, np.asarray(siatka, float))


def kontrola_bilansu(m: dict, E_ref: float | None, prog: float = PROG_BILANSU) -> dict:
    """Jedyne dozwolone użycie energii bez przebiegu: porównanie z niezależnie wyznaczoną energią."""
    sprawdz_schemat(m)
    E = m["E_J"]
    if E is None or E_ref is None:
        return {"E_J": E, "E_ref_J": E_ref, "e": None, "prog": prog, "status": "nieustalony"}
    e = abs(E - E_ref) / abs(E_ref)
    return {"E_J": E, "E_ref_J": E_ref, "e": e, "prog": prog, "status": "zgodny" if e <= prog else "niezgodny"}


def zapisz(m: dict, out: Path, nazwa: str) -> None:
    """Tabela mocy moc_<nazwa>.csv (nagłówek t_s,P_W, wspólny dla trybów) + moc_<nazwa>.json (pozostałe klucze)."""
    out = Path(out)
    tab = None
    if m["P_W"] is not None:
        tab = f"moc_{nazwa}.csv"
        with open(out / tab, "w", encoding="utf-8", newline="\n") as f:
            f.write("t_s,P_W\n" + "".join(f"{t!r},{p!r}\n" for t, p in zip(m["t_s"], m["P_W"])))
    meta = {k: v for k, v in m.items() if k not in ("t_s", "P_W")} | {"t_s": tab, "P_W": tab}
    (out / f"moc_{nazwa}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
