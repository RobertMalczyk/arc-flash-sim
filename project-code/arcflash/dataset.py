"""Dataset Manager (K01.4, T35): jednostki SI z typem ciśnienia, rejestr pochodzenia kanałów i kwarantanna.

Model sprawdza strukturę i skróty plików. Dosłowność cytatów względem PDF sprawdza warstwa testowa (jak S1 w K01).
"""
from __future__ import annotations

import json
from pathlib import Path

from .manifest import sha256_file

PRESSURE_TYPES = ("absolutne", "wzgledem_otoczenia", "przyrost")

# wielkość -> {jednostka: mnożnik do SI}
UNITS = {
    "czas": {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6},
    "cisnienie": {"Pa": 1.0, "kPa": 1e3, "MPa": 1e6, "bar": 1e5},
    "prad": {"A": 1.0, "kA": 1e3},
    "napiecie": {"V": 1.0, "kV": 1e3},
    "moc": {"W": 1.0, "kW": 1e3, "MW": 1e6},
}
SI = {"czas": "s", "cisnienie": "Pa", "prad": "A", "napiecie": "V", "moc": "W"}


class UnitError(ValueError):
    pass


def to_si(value: float, unit: str, quantity: str) -> float:
    if quantity not in UNITS:
        raise UnitError(f"nieznana wielkość {quantity!r}")
    if unit not in UNITS[quantity]:
        raise UnitError(f"jednostka {unit!r} nie należy do wielkości {quantity!r} (dozwolone: {sorted(UNITS[quantity])})")
    return float(value) * UNITS[quantity][unit]


def check_pressure_type(typ) -> str:
    if typ not in PRESSURE_TYPES:
        raise UnitError(f"typ ciśnienia {typ!r} spoza listy {PRESSURE_TYPES}")
    return typ


def convert_point(t: float, t_unit: str, p: float, p_unit: str, typ) -> dict:
    """Punkt (czas, ciśnienie) do SI. Typ ciśnienia jest obowiązkowy i przechodzi bez zmian."""
    typ = check_pressure_type(typ)
    return {"t_s": to_si(t, t_unit, "czas"), "p_Pa": to_si(p, p_unit, "cisnienie"), "typ_cisnienia": typ}


# ---------- pochodzenie ----------

def provenance_problem(src, root: Path) -> str | None:
    """None, gdy źródło jest kompletne. Rodzaje: cytat (lista ze stroną i tekstem), plik (ze zgodnym sha256), niepodane (opis)."""
    if not isinstance(src, dict) or not src:
        return "brak pochodzenia"
    if "cytat" in src:
        q = src["cytat"]
        if not isinstance(q, list) or not q or any(not isinstance(c, dict) or not c.get("tekst") or not isinstance(c.get("strona"), int) for c in q):
            return "cytat bez strony lub tekstu"
        return None
    if "plik" in src:
        f = root / src["plik"]
        if not f.exists():
            return f"brak pliku {src['plik']}"
        if src.get("sha256") != sha256_file(f):
            return f"skrót pliku {src['plik']} niezgodny"
        return None
    if "niepodane" in src:
        return None if str(src["niepodane"]).strip() else "puste 'niepodane'"
    return "nieznany rodzaj pochodzenia"


def check_card(card: dict, root: Path) -> dict:
    pola = card.get("pola") or {}
    problems = {k: provenance_problem(v.get("zrodlo") if isinstance(v, dict) else None, root) for k, v in pola.items()}
    pub = card.get("publikacja")
    if pub:
        f = root / pub["plik"]
        problems["publikacja"] = None if f.exists() and sha256_file(f) == pub["sha256"] else "PDF niezgodny ze skrótem"
    bad = {k: v for k, v in problems.items() if v}
    return {"karta_id": card.get("karta_id"), "n_pol": len(pola), "n_ze_zrodlem": len(pola) - len([k for k in bad if k != "publikacja"]),
            "niepodane": [k for k, v in pola.items() if isinstance(v, dict) and "niepodane" in (v.get("zrodlo") or {})],
            "problemy": bad, "ok": not bad and len(pola) > 0}


# ---------- kanały ----------

REQUIRED = ("kanal_id", "karta", "wielkosc", "jednostka", "jednostka_czasu", "charakter", "pochodzenie")


def channel_problems(ch: dict, cards: dict, root: Path) -> list[str]:
    out = [f"brak pola {k}" for k in REQUIRED if not ch.get(k)]
    if out:
        return out
    if ch["karta"] not in cards:
        out.append(f"nieznana karta próby {ch['karta']!r}")
    elif ch["kanal_id"] not in cards[ch["karta"]].get("kanaly", []):
        out.append(f"karta {ch['karta']} nie wymienia kanału")
    q = ch["wielkosc"]
    if q not in UNITS or q == "czas":
        out.append(f"nieznana wielkość {q!r}")
    elif ch["jednostka"] not in UNITS[q]:
        out.append(f"jednostka {ch['jednostka']!r} nie pasuje do {q!r}")
    if ch["jednostka_czasu"] not in UNITS["czas"]:
        out.append(f"jednostka czasu {ch['jednostka_czasu']!r} nieznana")
    if q == "cisnienie":
        if ch.get("typ_cisnienia") not in PRESSURE_TYPES:
            out.append("ciśnienie bez typu (absolutne / względem otoczenia / przyrost)")
    elif "typ_cisnienia" in ch:
        out.append("typ ciśnienia przy kanale innym niż ciśnienie")
    pp = provenance_problem(ch["pochodzenie"], root)
    if pp:
        out.append(pp)
    return out


def build_registry(channels: list[dict], cards: dict, root: Path) -> dict:
    """Przyjęte i kwarantanna. Zdublowany identyfikator wysyła do kwarantanny wszystkie jego wystąpienia."""
    ids = [c.get("kanal_id") for c in channels]
    accepted, quarantine = [], []
    for ch in channels:
        why = channel_problems(ch, cards, root)
        if ch.get("kanal_id") and ids.count(ch["kanal_id"]) > 1:
            why.append("zdublowany identyfikator kanału")
        (quarantine if why else accepted).append({"kanal": ch, "powody": why} if why else ch)
    n_p = [c for c in accepted if c["wielkosc"] == "cisnienie"]
    return {"przyjete": accepted, "kwarantanna": quarantine, "n_kanalow": len(channels), "n_przyjetych": len(accepted),
            "n_kwarantanna": len(quarantine),
            "udzial_z_pochodzeniem": (sum(1 for c in accepted if provenance_problem(c["pochodzenie"], root) is None) / len(accepted)) if accepted else None,
            "udzial_cisnienia_z_typem": (sum(1 for c in n_p if c.get("typ_cisnienia") in PRESSURE_TYPES) / len(n_p)) if n_p else None}


def load_cards(card_dir: Path) -> dict:
    cards = {}
    for f in sorted(Path(card_dir).glob("*.json")):
        c = json.loads(f.read_text(encoding="utf-8"))
        if c["karta_id"] in cards:
            raise ValueError(f"zdublowana karta {c['karta_id']}")
        cards[c["karta_id"]] = c
    return cards
