"""Przebieg WIZ-01.0 — środowisko wizualizacji (M15, wczesny): ParaView 6.2.1 pvbatch bez ekranu + FFmpeg w WSL.

Uruchomienie:  python -X utf8 -m arcflash.wiz01_0 [--runs runs]
Kryteria: raporty/WIZ01_0_specyfikacja.md. Instalacja (wsl -u root, D-WIZ01 v3) jest osobnym krokiem:
tools/wsl/wiz01_0.sh instaluj srodowisko/wiz01_0. Runner czyta jej zapisy (MD5, SHA256, wersje), renderuje scenę testową
(tools/wiz/scena_test.py) dwa razy (W2, W3), 30 klatek → MP4 + ffprobe (W4), próbę z nieistniejącym pvbatch (W5),
i przypina narzędzia w srodowisko/locki/HISTORIA.jsonl (append-only, wpis tylko gdy tego SHA256 jeszcze nie ma).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

from .cfd import DISTRO, wslpath
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

SPEC_REL = "raporty/WIZ01_0_specyfikacja.md"
SKRYPT_REL = "tools/wsl/wiz01_0.sh"
SCENA_REL = "tools/wiz/scena_test.py"
INSTAL_REL = "srodowisko/wiz01_0"
HISTORIA_REL = "srodowisko/locki/HISTORIA.jsonl"
PVBATCH = "/opt/paraview-6.2.1/bin/pvbatch"
N_KLATEK = 30


def _wsl(args: list[str], timeout: int = 1800) -> dict:
    cmd = ["wsl", "-d", DISTRO, "--", "bash", wslpath(ROOT / SKRYPT_REL), *args]
    t0 = dt.datetime.now()
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout)
        rc, raw = p.returncode, p.stdout + b"\n" + p.stderr
    except (OSError, subprocess.TimeoutExpired) as ex:
        rc, raw = -1, str(ex).encode()
    return {"polecenie": " ".join(cmd), "kod": rc, "czas_s": (dt.datetime.now() - t0).total_seconds(),
            "wyjscie": raw.replace(b"\x00", b"").decode("utf-8", errors="replace")[-1500:]}


def _txt(p: Path) -> str | None:
    return p.read_text(encoding="utf-8", errors="replace").strip() if p.exists() else None


def instalacja() -> dict:
    d = ROOT / INSTAL_REL
    plik = Path(_txt(d / "zrodlo_paraview.txt") or "").name
    md5 = _txt(d / "md5_archiwum.txt")
    linia = next((ln for ln in (_txt(d / "kitware_md5sum.txt") or "").splitlines() if plik and ln.strip().endswith(plik)), None)
    return {"zrodlo_paraview": _txt(d / "zrodlo_paraview.txt"), "plik": plik, "md5_archiwum": md5, "md5_kitware_linia": linia,
            "sha256_archiwum": _txt(d / "sha256_archiwum.txt"), "apt_wersje": _txt(d / "apt_wersje.txt"),
            "pliki": {p.name: sha256_file(p) for p in sorted(d.iterdir()) if p.is_file()}}


def przypnij(inst: dict, wersje: dict) -> dict:
    """Wpis append-only do HISTORIA.jsonl, jeśli tego archiwum (SHA256) jeszcze tam nie ma."""
    h = ROOT / HISTORIA_REL
    wpisy = [json.loads(x) for x in h.read_text(encoding="utf-8").splitlines() if x.strip()]
    if any(w.get("sha256") == inst["sha256_archiwum"] for w in wpisy):
        return {"dopisano": False}
    rec = {"wersja": "WSL-WIZ01-v1", "plik": inst["zrodlo_paraview"], "sha256": inst["sha256_archiwum"], "md5_kitware": inst["md5_archiwum"],
           "od": "WIZ-01.0 (2026-12-07)", "do": None, "srodowisko": f"WSL {DISTRO}",
           "narzedzia": {"paraview": (wersje.get("pvbatch") or "").splitlines()[0] if wersje.get("pvbatch") else None,
                         "instalacja_paraview": "/opt/paraview-6.2.1 (tar, wsl -u root, D-WIZ01 v3)",
                         "ffmpeg_apt": inst["apt_wersje"], "ffmpeg": (wersje.get("ffmpeg") or "").splitlines()[0] if wersje.get("ffmpeg") else None},
           "opis": "ParaView binarka Kitware (render bez ekranu) + ffmpeg z apt; Windows: imageio-ffmpeg 0.6.0 (ffmpeg 7.1) jako niezależny czytnik MP4 w testach"}
    with open(h, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {"dopisano": True, "wpis": rec}


def run(runs: Path, run_id: str | None = None, pvbatch: str = PVBATCH) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"WIZ-01.0-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    res = {"run_id": run_id, "stage": "WIZ-01", "increment": "WIZ-01.0 środowisko wizualizacji", "rodzaj": "TECH (środowisko)",
           "started": t0.isoformat(), "code_sha256": kod, "env": env_versions(), "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {r: sha256_file(ROOT / r) for r in (SKRYPT_REL, SCENA_REL)},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.wiz01_0"] + sys.argv[1:])}
    res["instalacja"] = instalacja()
    w = _wsl(["wersje", wslpath(out / "wersje")])
    res["wersje"] = {"kod": w["kod"], **{k: _txt(out / "wersje" / f) for k, f in (("pvbatch", "pvbatch_version.txt"), ("ffmpeg", "ffmpeg_version.txt"),
                                                                                    ("ffprobe", "ffprobe_version.txt"), ("apt_ffmpeg", "apt_ffmpeg.txt"))}}
    scena = wslpath(ROOT / SCENA_REL)
    res["W2_W3"] = {}
    for k in ("A", "B"):
        png = out / f"klatka_{k}.png"
        r = _wsl(["render", pvbatch, scena, wslpath(png), "1"])
        res["W2_W3"][k] = {"kod": r["kod"], "czas_s": r["czas_s"], "png": png.name, "istnieje": png.exists(),
                           "sha256": sha256_file(png) if png.exists() else None, "wyjscie": r["wyjscie"][-400:],
                           "gl": [ln.split("|", 1)[1] for ln in r["wyjscie"].splitlines() if ln.startswith("GL|")],
                           "okno": next((ln.split("|", 1)[1] for ln in r["wyjscie"].splitlines() if ln.startswith("OKNO|")), None),
                           "ostrzezenie_X": "bad X server connection" in r["wyjscie"]}
    kl = out / "klatki"
    kl.mkdir()
    r = _wsl(["render", pvbatch, scena, wslpath(kl) + "/klatka_%03d.png", str(N_KLATEK)])
    res["W4"] = {"render": {"kod": r["kod"], "czas_s": r["czas_s"], "wyjscie": r["wyjscie"][-400:]},
                 "klatki": {p.name: sha256_file(p) for p in sorted(kl.glob("klatka_*.png"))}}
    f = _wsl(["film", wslpath(kl), wslpath(out / "film.mp4"), wslpath(out / "ffprobe.json")])
    res["W4"]["film"] = {"kod": f["kod"], "czas_s": f["czas_s"], "mp4": "film.mp4", "ffprobe": "ffprobe.json",
                         "sha256": sha256_file(out / "film.mp4") if (out / "film.mp4").exists() else None, "wyjscie": f["wyjscie"][-400:]}
    png5 = out / "W5_brak_narzedzia.png"
    r5 = _wsl(["render", "/opt/brak-paraview/bin/pvbatch", scena, wslpath(png5), "1"])
    res["W5"] = {"kod_wyjscia": r5["kod"], "kod": "E_NARZEDZIE" if r5["kod"] == 40 and "E_NARZEDZIE" in r5["wyjscie"] else None,
                 "png_istnieje": png5.exists(), "komunikat": r5["wyjscie"].strip()[-300:]}
    if res["W2_W3"]["A"]["kod"] == 0 and res["instalacja"]["sha256_archiwum"]:
        res["lock"] = przypnij(res["instalacja"], res["wersje"])
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
