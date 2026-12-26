"""M06 Boundary Conditions Manager — ciśnienia z typem i odniesieniem, temperatury, regiony, ściany i progi (T03, T39; K04.1).

Kryteria: raporty/K04_1_specyfikacja.md. Zasady:
- każda wartość ciśnienia ma typ (dataset.PRESSURE_TYPES), jednostkę, źródło; typ względny ma jedno jawne odniesienie,
- p_abs liczone przez łańcuch odniesień do wartości bezwzględnej; p_abs ≤ 0 lub T ≤ 0 K → E_FIZYKA,
- p_gauge = p_abs − p_abs(otoczenie wskazane w regionie), p_rise = p_abs − p_abs(p0 regionu),
  Δp_wall = p_abs(strona +) − p_abs(strona −) w tej samej chwili (normalna od + do −),
- brak domyślnych odniesień: moduł nie zna żadnej wartości ciśnienia atmosferycznego.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .dataset import PRESSURE_TYPES, UnitError, to_si

T_UNITS = {"K": 0.0, "°C": 273.15}


class BCError(ValueError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


@dataclass(frozen=True)
class Cisnienie:
    id: str
    Pa: float               # wartość w SI w swoim typie (nie zawsze bezwzględna)
    typ: str
    odniesienie: str | None
    t_s: float | None
    zrodlo: str


def _parse_p(pid: str, d: dict) -> Cisnienie:
    if d.get("typ") is None:
        raise BCError("E_TYP", f"{pid}: brak typu ciśnienia (dozwolone {PRESSURE_TYPES})")
    if d["typ"] not in PRESSURE_TYPES:
        raise BCError("E_TYP", f"{pid}: typ {d['typ']!r} spoza {PRESSURE_TYPES}")
    try:
        Pa = to_si(d["wartosc"], d.get("jednostka"), "cisnienie")
    except UnitError as e:
        raise BCError("E_JEDNOSTKA", f"{pid}: {e}") from None
    odn = d.get("odniesienie")
    if d["typ"] == "absolutne" and odn:
        raise BCError("E_ODNIESIENIE", f"{pid}: wartość bezwzględna nie ma odniesienia (podano {odn!r})")
    if d["typ"] != "absolutne" and not odn:
        raise BCError("E_ODNIESIENIE", f"{pid}: typ {d['typ']} wymaga jawnego odniesienia — brak wartości domyślnej")
    return Cisnienie(pid, Pa, d["typ"], odn, d.get("t_s"), d.get("zrodlo", ""))


class StanBC:
    """Karta stanu: wartości ciśnienia, temperatury, regiony, ściany i progi. Walidacja przy wczytaniu."""

    def __init__(self, d: dict, zrodlo: str = ""):
        self.zrodlo = zrodlo
        self.p = {k: _parse_p(k, v) for k, v in (d.get("wartosci") or {}).items()}
        self.T = {k: self._parse_T(k, v) for k, v in (d.get("temperatury") or {}).items()}
        self.regiony = d.get("regiony") or {}
        self.sciany = d.get("sciany") or {}
        self.progi = {k: (_parse_p(k, v), v.get("region")) for k, v in (d.get("progi") or {}).items()}
        for k in self.p:
            self.p_abs(k)
        for r, reg in self.regiony.items():
            for rola in ("p", "p0"):
                if rola in reg and reg[rola] not in self.p:
                    raise BCError("E_ODNIESIENIE", f"region {r}: {rola} = {reg[rola]!r} nie istnieje")
            if "p" not in reg:
                raise BCError("E_ODNIESIENIE", f"region {r}: brak ciśnienia p")
            if "otoczenie" in reg and reg["otoczenie"] not in self.regiony:
                raise BCError("E_ODNIESIENIE", f"region {r}: otoczenie {reg['otoczenie']!r} nie istnieje")
        for s in self.sciany:
            self._strony(s)
        for k, (c, reg) in self.progi.items():
            if reg not in self.regiony:
                raise BCError("E_ODNIESIENIE", f"próg {k}: region {reg!r} nie istnieje")
            self._abs_c(c, ())

    @staticmethod
    def _parse_T(tid: str, d: dict) -> float:
        if d.get("jednostka") not in T_UNITS:
            raise BCError("E_JEDNOSTKA", f"{tid}: jednostka temperatury {d.get('jednostka')!r} — dozwolone {list(T_UNITS)}")
        T = float(d["wartosc"]) + T_UNITS[d["jednostka"]]
        if not T > 0:
            raise BCError("E_FIZYKA", f"{tid}: T = {T} K ≤ 0")
        return T

    @classmethod
    def wczytaj(cls, path: Path) -> "StanBC":
        path = Path(path)
        return cls(json.loads(path.read_text(encoding="utf-8")), path.name)

    # ---------- ciśnienie bezwzględne ----------
    def _abs_c(self, c: Cisnienie, stos: tuple) -> float:
        if c.typ == "absolutne":
            v = c.Pa
        else:
            if c.odniesienie not in self.p:
                raise BCError("E_ODNIESIENIE", f"{c.id}: odniesienie {c.odniesienie!r} nie istnieje")
            if c.odniesienie in stos:
                raise BCError("E_ODNIESIENIE", f"{c.id}: cykl odniesień {stos + (c.odniesienie,)}")
            v = c.Pa + self._abs_c(self.p[c.odniesienie], stos + (c.id,))
        if not v > 0:
            raise BCError("E_FIZYKA", f"{c.id}: p_abs = {v} Pa ≤ 0")
        return v

    def p_abs(self, pid: str) -> float:
        return self._abs_c(self.p[pid], ())

    def _reg(self, r: str) -> dict:
        if r not in self.regiony:
            raise BCError("E_ODNIESIENIE", f"region {r!r} nie istnieje")
        return self.regiony[r]

    def p_abs_regionu(self, r: str) -> float:
        return self.p_abs(self._reg(r)["p"])

    def p_gauge(self, r: str) -> float:
        reg = self._reg(r)
        if not reg.get("otoczenie"):
            raise BCError("E_ODNIESIENIE", f"region {r}: p_gauge wymaga jawnie wskazanego otoczenia — brak wartości domyślnej")
        return self.p_abs(reg["p"]) - self.p_abs_regionu(reg["otoczenie"])

    def p_rise(self, r: str) -> float:
        reg = self._reg(r)
        if not reg.get("p0"):
            raise BCError("E_ODNIESIENIE", f"region {r}: p_rise wymaga stanu początkowego p0")
        return self.p_abs(reg["p"]) - self.p_abs(reg["p0"])

    # ---------- ściany i progi ----------
    def _strony(self, s: str) -> tuple[str, str]:
        w = self.sciany[s]
        for strona in ("plus", "minus"):
            if not w.get(strona) or w[strona] not in self.regiony:
                raise BCError("E_STRONA", f"ściana {s}: strona {strona} = {w.get(strona)!r} — wymagany identyfikator regionu")
        n = w.get("normalna")
        if not (isinstance(n, list) and len(n) == 3 and abs(math.sqrt(sum(x * x for x in n)) - 1) < 1e-9):
            raise BCError("E_NORMALNA", f"ściana {s}: normalna {n!r} — wymagany wektor jednostkowy")
        tp, tm = (self.p[self.regiony[w[k]]["p"]].t_s for k in ("plus", "minus"))
        if tp is not None and tm is not None and abs(tp - tm) > 1e-12:
            raise BCError("E_CZAS", f"ściana {s}: strony w różnych chwilach ({tp} s i {tm} s)")
        return w["plus"], w["minus"]

    def dp_wall(self, s: str) -> float:
        plus, minus = self._strony(s)
        return self.p_abs_regionu(plus) - self.p_abs_regionu(minus)

    def prog(self, k: str) -> dict:
        c, reg = self.progi[k]
        pa, pr = self._abs_c(c, ()), self.p_abs_regionu(reg)
        return {"prog": k, "typ": c.typ, "odniesienie": c.odniesienie, "p_abs_prog_Pa": pa, "region": reg,
                "p_abs_regionu_Pa": pr, "przekroczony": pr > pa}

    # ---------- zestawienie i karta ----------
    def zestawienie(self) -> list[dict]:
        rows = []
        for r, reg in self.regiony.items():
            pid, t = reg["p"], self.p[reg["p"]].t_s
            rows.append({"wielkosc": "p_abs", "obiekt": r, "Pa": self.p_abs(pid), "t_s": t, "typ": "absolutne",
                         "odniesienie": f"wartość {pid} ({self.p[pid].typ})", "wzor": f"p_abs({pid})"})
            if reg.get("otoczenie"):
                ot = self._reg(reg["otoczenie"])["p"]
                rows.append({"wielkosc": "p_gauge", "obiekt": r, "Pa": self.p_gauge(r), "t_s": t, "typ": "wzgledem_otoczenia",
                             "odniesienie": f"region {reg['otoczenie']} ({ot})", "wzor": f"p_abs({pid}) − p_abs({ot})"})
            if reg.get("p0"):
                rows.append({"wielkosc": "p_rise", "obiekt": r, "Pa": self.p_rise(r), "t_s": t, "typ": "przyrost",
                             "odniesienie": f"p0 {reg['p0']}", "wzor": f"p_abs({pid}) − p_abs({reg['p0']})"})
        for s in self.sciany:
            plus, minus = self._strony(s)
            rows.append({"wielkosc": "dp_wall", "obiekt": s, "Pa": self.dp_wall(s), "t_s": self.p[self.regiony[plus]["p"]].t_s,
                         "typ": "obciazenie_sciany", "odniesienie": f"strona − {minus}",
                         "wzor": f"p_abs({plus}) − p_abs({minus}), normalna {self.sciany[s]['normalna']}"})
        return rows

    def karta(self) -> dict:
        """Karta BC w SI (Pa, K) w formacie wejścia — ponowne wczytanie daje ten sam stan (odczyt BC)."""
        w = {}
        for k, c in self.p.items():
            w[k] = {"wartosc": c.Pa, "jednostka": "Pa", "typ": c.typ, **({"odniesienie": c.odniesienie} if c.odniesienie else {}),
                    **({"t_s": c.t_s} if c.t_s is not None else {}), "zrodlo": c.zrodlo, "p_abs_Pa": self.p_abs(k)}
        pr = {k: {"wartosc": c.Pa, "jednostka": "Pa", "typ": c.typ, **({"odniesienie": c.odniesienie} if c.odniesienie else {}),
                  "zrodlo": c.zrodlo, "region": reg} for k, (c, reg) in self.progi.items()}
        return {"schemat": "M06-bc-v1", "zrodlo": self.zrodlo, "wartosci": w,
                "temperatury": {k: {"wartosc": T, "jednostka": "K"} for k, T in self.T.items()},
                "regiony": self.regiony, "sciany": self.sciany, "progi": pr}


def stan_gazu(baza: StanBC, p_abs_Pa: float, t_s: float, zrodlo: str) -> StanBC:
    """Stan BC w chwili t (K04.2; K04.4): ciśnienie gazu z solvera jako wartość bezwzględna; p0 bez zmian;
    ciśnienie regionu otoczenia gazu (REF-BOX: OTOCZENIE_PANELU) stałe z karty, przypisane tej samej chwili
    (Δp_wall wymaga stron w tej samej chwili)."""
    k = baza.karta()
    w = k["wartosci"]
    w["GAZ_p"] = {"wartosc": float(p_abs_Pa), "jednostka": "Pa", "typ": "absolutne", "t_s": float(t_s), "zrodlo": zrodlo}
    ot = k["regiony"][k["regiony"]["gaz"]["otoczenie"]]["p"]
    w[ot] = {**w[ot], "t_s": float(t_s)}
    for v in w.values():
        v.pop("p_abs_Pa", None)
    reg = {**k["regiony"], "gaz": {**k["regiony"]["gaz"], "p": "GAZ_p", "p0": "GAZ_p0"}}
    return StanBC({"wartosci": w, "temperatury": k["temperatury"], "regiony": reg, "sciany": k["sciany"], "progi": {}},
                  f"{baza.zrodlo} + {zrodlo}")


def z_karty_przypadku(case_path: Path) -> StanBC:
    """Stan BC z karty przypadku (REF-BOX): typ ciśnienia tylko z jawnej nazwy klucza *_abs_Pa; brak → E_TYP.
    Karta bez panelu z otoczenie.p_abs_Pa (K04.4, zbiornik Li): regiony gaz i otoczenie, bez ścian."""
    case_path = Path(case_path)
    d = json.loads(case_path.read_text(encoding="utf-8"))
    fl, pan, ot = d.get("fluid") or {}, d.get("panel") or {}, d.get("otoczenie") or {}
    if not pan and "p_abs_Pa" in ot:
        return _bez_panelu(case_path, d, fl, ot)
    if "initial_p_abs_Pa" not in fl or "outside_p_abs_Pa" not in pan:
        raise BCError("E_TYP", f"{case_path.name}: wymagane fluid.initial_p_abs_Pa i panel.outside_p_abs_Pa (typ w nazwie klucza)")
    src = f"{d.get('case_id', case_path.stem)}/{case_path.name}"
    stan = {"wartosci": {
        "GAZ_p0": {"wartosc": fl["initial_p_abs_Pa"], "jednostka": "Pa", "typ": "absolutne", "t_s": 0.0,
                   "zrodlo": f"{src}: fluid.initial_p_abs_Pa"},
        "OTOCZENIE_PANELU": {"wartosc": pan["outside_p_abs_Pa"], "jednostka": "Pa", "typ": "absolutne",
                             "zrodlo": f"{src}: panel.outside_p_abs_Pa"}},
        "temperatury": {"GAZ_T0": {"wartosc": fl["initial_T_K"], "jednostka": "K"}} if "initial_T_K" in fl else {},
        "regiony": {"gaz": {"p": "GAZ_p0", "p0": "GAZ_p0", "otoczenie": "otoczenie_panelu"},
                    "otoczenie_panelu": {"p": "OTOCZENIE_PANELU"}},
        "sciany": {f"panel_{pan.get('face')}": {"plus": "gaz", "minus": "otoczenie_panelu", "normalna": pan.get("normal")}},
        "progi": {}}
    return StanBC(stan, src)


def _bez_panelu(case_path: Path, d: dict, fl: dict, ot: dict) -> StanBC:
    """Karta zbiornika bez panelu (K04.4): p0 gazu i otoczenie z kluczy *_abs_Pa; p_gauge względem regionu 'otoczenie'; bez ścian."""
    if "initial_p_abs_Pa" not in fl:
        raise BCError("E_TYP", f"{case_path.name}: wymagane fluid.initial_p_abs_Pa (typ w nazwie klucza)")
    src = f"{d.get('case_id', case_path.stem)}/{case_path.name}"
    stan = {"wartosci": {
        "GAZ_p0": {"wartosc": fl["initial_p_abs_Pa"], "jednostka": "Pa", "typ": "absolutne", "t_s": 0.0,
                   "zrodlo": f"{src}: fluid.initial_p_abs_Pa"},
        "OTOCZENIE": {"wartosc": ot["p_abs_Pa"], "jednostka": "Pa", "typ": "absolutne", "zrodlo": f"{src}: otoczenie.p_abs_Pa"}},
        "temperatury": {"GAZ_T0": {"wartosc": fl["initial_T_K"], "jednostka": "K"}} if "initial_T_K" in fl else {},
        "regiony": {"gaz": {"p": "GAZ_p0", "p0": "GAZ_p0", "otoczenie": "otoczenie"}, "otoczenie": {"p": "OTOCZENIE"}},
        "sciany": {}, "progi": {}}
    return StanBC(stan, src)
