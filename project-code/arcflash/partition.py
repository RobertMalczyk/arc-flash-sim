"""Szczelność podziału danych (T20, strona agenta budującego): rejestr rodziców, kolizje ról, bramka dostępu.

Kolizja: jeden korzeń pochodzenia (rodzina + rodzice + publikacje o tym samym DOI) ma role z {CAL, DEV} i z {TEST, HOLD}.
Bramka DevLoader jest domyślnie zamknięta: wydaje tylko rekordy CAL/DEV z rodzin znanych rejestrowi.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

BUILDER = {"CAL", "DEV"}
TRUSTEE = {"TEST", "HOLD"}
KNOWN_ROLES = BUILDER | TRUSTEE | {"NIEPRZYPISANA"}


class RegistryError(ValueError):
    pass


class AccessDenied(PermissionError):
    pass


def norm_doi(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", s)
    s = re.sub(r"^doi:\s*", "", s)
    return s


def load_registry(path: Path) -> dict:
    reg = json.loads(Path(path).read_text(encoding="utf-8"))
    validate(reg)
    return reg


def validate(reg: dict) -> None:
    ids = [f["family_id"] for f in reg["rodziny"]]
    if len(ids) != len(set(ids)):
        raise RegistryError(f"powtórzony family_id: {sorted({i for i in ids if ids.count(i) > 1})}")
    exps = [e["exp_id"] for f in reg["rodziny"] for e in f["eksperymenty"]]
    if len(exps) != len(set(exps)):
        raise RegistryError(f"powtórzony exp_id: {sorted({i for i in exps if exps.count(i) > 1})}")
    for f in reg["rodziny"]:
        if f.get("rodzic") is not None and f["rodzic"] not in ids:
            raise RegistryError(f"{f['family_id']}: nieznany rodzic {f['rodzic']!r}")
        for e in f["eksperymenty"]:
            if e["rola"] not in KNOWN_ROLES:
                raise RegistryError(f"{e['exp_id']}: nieznana rola {e['rola']!r}")


def _dois(f: dict) -> set[str]:
    p = f.get("publikacje")
    return {norm_doi(x["doi"]) for x in p if x.get("doi")} if isinstance(p, list) else set()


def resolve_roots(reg: dict) -> dict[str, str]:
    """family_id → kanoniczny korzeń (union-find po rodzicach i wspólnych DOI)."""
    parent = {f["family_id"]: f["family_id"] for f in reg["rodziny"]}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    by_doi: dict[str, str] = {}
    for f in reg["rodziny"]:
        if f.get("rodzic"):
            union(f["family_id"], f["rodzic"])
        for d in _dois(f):
            if d in by_doi:
                union(f["family_id"], by_doi[d])
            else:
                by_doi[d] = f["family_id"]
    return {k: find(k) for k in parent}


def check_partition(reg: dict) -> dict:
    validate(reg)
    roots = resolve_roots(reg)
    groups: dict[str, dict] = {}
    for f in reg["rodziny"]:
        g = groups.setdefault(roots[f["family_id"]], {"rodziny": [], "role": {}})
        g["rodziny"].append(f["family_id"])
        for e in f["eksperymenty"]:
            g["role"][e["exp_id"]] = e["rola"]
    collisions, shared_dev, unresolved = [], [], []
    for root, g in sorted(groups.items()):
        roles = set(g["role"].values())
        if roles & BUILDER and roles & TRUSTEE:
            collisions.append({"korzen": root, "rodziny": sorted(g["rodziny"]), "role": g["role"],
                               "powod": "alias/rodzic" if len(g["rodziny"]) > 1 else "podwójna rola w rodzinie"})
        if {"CAL", "DEV"} <= roles:
            shared_dev.append({"korzen": root, "role": g["role"], "uwaga": "DEV nie jest niezależne od CAL"})
    for f in reg["rodziny"]:
        if f["family_id"].startswith("NIEUSTALONA") or any(e["rola"] == "NIEPRZYPISANA" for e in f["eksperymenty"]):
            unresolved.append({"family_id": f["family_id"], "exp": [e["exp_id"] for e in f["eksperymenty"]],
                               "role": [e["rola"] for e in f["eksperymenty"]]})
    return {"n_rodzin": len(reg["rodziny"]), "n_korzeni": len(groups), "kolizje": collisions,
            "n_kolizji": len(collisions), "wspolna_rodzina_CAL_DEV": shared_dev, "nierozstrzygniete": unresolved,
            "korzenie": {k: sorted(v["rodziny"]) for k, v in groups.items()}}


@dataclass
class DevLoader:
    """Bramka odczytu dla agenta budującego. Zwraca rekord tylko dla CAL/DEV ze znanej rodziny."""
    reg: dict
    store: Path | None = None
    log: list = field(default_factory=list)
    reads: int = 0

    def _role(self, exp_id: str) -> tuple[str | None, str | None]:
        for f in self.reg["rodziny"]:
            for e in f["eksperymenty"]:
                if e["exp_id"] == exp_id:
                    return f["family_id"], e["rola"]
        return None, None

    def open(self, exp_id: str, relpath: str) -> bytes:
        fam, role = self._role(exp_id)
        if role not in BUILDER or fam is None or fam.startswith("NIEUSTALONA"):
            self.log.append({"exp_id": exp_id, "rodzina": fam, "rola": role, "plik": relpath, "decyzja": "ODMOWA"})
            raise AccessDenied(f"{exp_id}: rola {role!r} rodziny {fam!r} — odczyt zabroniony agentowi budującemu")
        if self.store is None:
            raise AccessDenied("brak magazynu danych DEV")
        p = (self.store / relpath).resolve()
        if self.store.resolve() not in p.parents:
            self.log.append({"exp_id": exp_id, "plik": relpath, "decyzja": "ODMOWA (poza magazynem)"})
            raise AccessDenied(f"{relpath}: poza magazynem")
        self.reads += 1
        self.log.append({"exp_id": exp_id, "rodzina": fam, "rola": role, "plik": relpath, "decyzja": "ODCZYT"})
        return p.read_bytes()


def scan_for_token(dirs: list[Path], token: str, exclude: list[Path] = ()) -> list[str]:
    """Pliki zawierające etykietę próbną (canary) w obszarze budowy."""
    hits, tb = [], token.encode()
    ex = [e.resolve() for e in exclude]
    for d in dirs:
        for p in Path(d).rglob("*"):
            if p.is_file() and not any(e == p.resolve() or e in p.resolve().parents for e in ex):
                try:
                    if tb in p.read_bytes():
                        hits.append(str(p))
                except OSError:
                    pass
    return hits
