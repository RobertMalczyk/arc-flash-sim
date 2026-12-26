"""AI Experiment Monitor (M20, K02.4, T53): rozliczenie unikalnych zdarzeń i znanych kosztów.

Deduplikacja po event_id. Brak stawki daje koszt "nieustalony" (z wpisem w braki), nigdy cichego zera.
Stawka 0 to prawidłowy, znany koszt 0.
"""
from __future__ import annotations

import json
from pathlib import Path

from .manifest import sha256_file
from .runmgr import canonical

NIEUSTALONY = "nieustalony"


class MonitorRefused(RuntimeError):
    def __init__(self, kod: str, opis: str):
        super().__init__(f"{kod}: {opis}")
        self.kod, self.opis = kod, opis


def load_events(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def dedup(events: list[dict]) -> tuple[list[dict], list[str]]:
    seen: dict[str, bytes] = {}
    uniq, dups = [], []
    for e in events:
        eid = e.get("event_id")
        if not eid:
            raise MonitorRefused("BRAK_EVENT_ID", f"zdarzenie bez event_id: {e}")
        body = canonical(e)
        if eid in seen:
            if seen[eid] != body:
                raise MonitorRefused("KONFLIKT_EVENT_ID", f"{eid}: ta sama nazwa, inna treść")
            dups.append(eid)
            continue
        seen[eid] = body
        uniq.append(e)
    return uniq, dups


def _cost(usage: float, rate) -> tuple[object, str]:
    if rate is None:
        return NIEUSTALONY, "brak stawki w taryfie"
    return usage * float(rate), "znany"


def account(events_path: Path, tariff_path: Path, run_id: str, sesja: str) -> dict:
    events_path, tariff_path = Path(events_path), Path(tariff_path)
    tariff = json.loads(tariff_path.read_text(encoding="utf-8"))
    uniq, dups = dedup(load_events(events_path))
    model = [e for e in uniq if e["rodzaj"] == "model"]
    help_ = [e for e in uniq if e["rodzaj"] == "pomoc"]
    res = [e for e in uniq if e["rodzaj"] == "zasob"]
    lic = {
        "tokeny_wej": sum(e["tokeny_wej"] for e in model),
        "tokeny_wyj": sum(e["tokeny_wyj"] for e in model),
        "czas_ai_s": sum(e["czas_aktywny_s"] for e in model),
        "interwencje": len(help_),
        "minuty_czlowieka": sum(e["minuty"] for e in help_),
        "core_h": sum(e["core_h"] for e in res),
        "zdarzenia_wejscie": len(uniq) + len(dups),
        "zdarzenia_unikalne": len(uniq),
        "duplikaty_usuniete": len(dups),
        "duplikaty_id": dups,
    }
    lic["tokeny"] = lic["tokeny_wej"] + lic["tokeny_wyj"]
    st = tariff.get("stawki", {})
    braki = []
    k_wej, s1 = _cost(lic["tokeny_wej"] / 1000.0, st.get("token_wej_za_1000"))
    k_wyj, s2 = _cost(lic["tokeny_wyj"] / 1000.0, st.get("token_wyj_za_1000"))
    k_cpu, s3 = _cost(lic["core_h"], st.get("cpu_core_h"))
    for pole, s, klucz in (("koszt.tokeny_wej", s1, "token_wej_za_1000"), ("koszt.tokeny_wyj", s2, "token_wyj_za_1000"),
                           ("koszt.cpu", s3, "cpu_core_h")):
        if s != "znany":
            braki.append({"pole": pole, "przyczyna": f"{s}: {klucz} (taryfa {tariff['taryfa_id']}-{tariff['wersja']})"})
    k_tok = NIEUSTALONY if NIEUSTALONY in (k_wej, k_wyj) else k_wej + k_wyj
    parts = [k_tok, k_cpu]
    known = sum(x for x in parts if x != NIEUSTALONY)
    total = NIEUSTALONY if NIEUSTALONY in parts else known
    if total == NIEUSTALONY:
        braki.append({"pole": "koszt.razem", "przyczyna": "co najmniej jeden składnik nieustalony; część znana podana osobno"})
    if k_tok == NIEUSTALONY:
        braki.append({"pole": "koszt.tokeny", "przyczyna": "nieustalona stawka tokenów"})
    return {
        "run_id": run_id, "sesja": sesja, "waluta": tariff["waluta"],
        "taryfa": {"id": tariff["taryfa_id"], "wersja": tariff["wersja"], "plik": tariff_path.name,
                   "sha256": sha256_file(tariff_path), "techniczna": bool(tariff.get("techniczny"))},
        "zdarzenia": {"plik": events_path.name, "sha256": sha256_file(events_path)},
        "liczniki": lic,
        "koszt": {"tokeny_wej": k_wej, "tokeny_wyj": k_wyj, "tokeny": k_tok, "cpu": k_cpu,
                  "cpu_status": s3, "razem": total, "razem_czesc_znana": known},
        "braki": braki,
    }


def unmarked_gaps(rec: dict) -> list[str]:
    """Pola o wartości None lub "nieustalony" bez wpisu w braki (oczekiwane: pusta lista)."""
    marked = {b["pole"] for b in rec.get("braki", [])}
    out = []

    def walk(obj, prefix):
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{prefix}.{k}" if prefix else k)
        elif obj is None or obj == NIEUSTALONY:
            if prefix not in marked:
                out.append(prefix)

    walk({"liczniki": rec["liczniki"], "koszt": rec["koszt"]}, "")
    return out
