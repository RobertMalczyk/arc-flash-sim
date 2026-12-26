"""Case & Run Manager (K02.1, T34): identyfikacja przebiegu, hash wejść, rodzic, indeks append-only i bramka raportu.

Przebieg jest ukończony tylko wtedy, gdy ma COMPLETE.json, a w indeksie ostatni status to UKONCZONY.
Proces zabity w trakcie nie musi niczego sprzątać: brak tych dwóch znaczników wystarcza, żeby nie trafił do raportu.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import secrets
from pathlib import Path

from .manifest import sha256_file

INDEX = "index.jsonl"
META = "run.json"
DONE = "COMPLETE.json"


class RunRefused(RuntimeError):
    pass


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def input_hash(files: dict[str, Path], config: dict) -> tuple[str, dict]:
    shas = {k: sha256_file(Path(v)) for k, v in sorted(files.items())}
    return hashlib.sha256(canonical({"pliki": shas, "konfiguracja": config})).hexdigest(), shas


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="microseconds")


class Run:
    def __init__(self, mgr: "RunManager", run_id: str):
        self.mgr, self.run_id, self.dir = mgr, run_id, mgr.root / run_id
        self.artifacts: dict[str, str] = {}

    def write_artifact(self, name: str, data: bytes) -> Path:
        if name in (META, DONE) or "/" in name or "\\" in name:
            raise ValueError(f"niedozwolona nazwa artefaktu {name!r}")
        p = self.dir / name
        with open(p, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        self.artifacts[name] = hashlib.sha256(data).hexdigest()
        return p

    def adopt_tree(self, sub: str) -> int:
        """Rejestruje jako artefakty wszystkie pliki już zapisane w podkatalogu przebiegu (ścieżki względne POSIX)."""
        base = self.dir / sub
        n = 0
        for p in sorted(x for x in base.rglob("*") if x.is_file()):
            self.artifacts[p.relative_to(self.dir).as_posix()] = sha256_file(p)
            n += 1
        return n

    def complete(self, summary: dict | None = None) -> None:
        body = {"run_id": self.run_id, "zakonczono": _now(), "artefakty": self.artifacts, "podsumowanie": summary or {}}
        tmp = self.dir / (DONE + ".tmp")
        tmp.write_bytes(canonical(body))
        os.replace(tmp, self.dir / DONE)  # atomowo: COMPLETE.json jest albo pełny, albo go nie ma
        self.mgr._append({"run_id": self.run_id, "status": "UKONCZONY", "czas": body["zakonczono"]})


class RunManager:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    # ---- indeks (tylko dopisywanie) ----
    def _append(self, rec: dict) -> None:
        with open(self.root / INDEX, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def history(self) -> list[dict]:
        p = self.root / INDEX
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []

    def last_status(self, run_id: str) -> str | None:
        st = [r["status"] for r in self.history() if r["run_id"] == run_id]
        return st[-1] if st else None

    # ---- start ----
    def start(self, case: str, files: dict[str, Path], config: dict, parent: str | None = None, extra: dict | None = None) -> Run:
        h, shas = input_hash(files, config)
        if parent is not None and not (self.root / parent / META).exists():
            raise RunRefused(f"rodzic {parent} nie istnieje")
        run_id = f"{case}-{dt.datetime.now():%Y%m%dT%H%M%S%f}-{h[:8]}-{secrets.token_hex(2)}"
        d = self.root / run_id
        d.mkdir(parents=False, exist_ok=False)
        meta = {"run_id": run_id, "przypadek": case, "hash_wejsc": h, "pliki": shas, "konfiguracja": config,
                "rodzic": parent, "start": _now(), **(extra or {})}
        (d / META).write_bytes(canonical(meta))
        self._append({"run_id": run_id, "status": "START", "hash_wejsc": h, "rodzic": parent, "czas": meta["start"]})
        return Run(self, run_id)

    # ---- weryfikacja i bramka raportu ----
    def verify(self, run_id: str) -> dict:
        d = self.root / run_id
        probs = []
        if self.last_status(run_id) != "UKONCZONY":
            probs.append(f"status w indeksie: {self.last_status(run_id)}")
        if not (d / DONE).exists():
            probs.append("brak COMPLETE.json")
            return {"run_id": run_id, "ok": False, "problemy": probs}
        done = json.loads((d / DONE).read_text(encoding="utf-8"))
        for name, sha in done["artefakty"].items():
            p = d / name
            if not p.exists():
                probs.append(f"brak artefaktu {name}")
            elif sha256_file(p) != sha:
                probs.append(f"skrót artefaktu {name} niezgodny")
        extra = sorted(r for r in (p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file())
                       if r not in {META, DONE, *done["artefakty"]})
        if extra:
            probs.append(f"pliki spoza listy: {extra}")
        return {"run_id": run_id, "ok": not probs, "problemy": probs}

    def completed(self) -> list[str]:
        ids = list(dict.fromkeys(r["run_id"] for r in self.history()))
        return [i for i in ids if self.verify(i)["ok"]]

    def open_for_report(self, run_id: str) -> dict:
        v = self.verify(run_id)
        if not v["ok"]:
            raise RunRefused(f"{run_id}: przebieg nie może zasilić raportu ilościowego: {'; '.join(v['problemy'])}")
        meta = json.loads((self.root / run_id / META).read_text(encoding="utf-8"))
        done = json.loads((self.root / run_id / DONE).read_text(encoding="utf-8"))
        return {"meta": meta, "complete": done}
