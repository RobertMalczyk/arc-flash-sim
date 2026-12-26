"""Przebieg K06.4 — T16 + T47 sondy wirtualne M14 (TECH, V1): punkt, średnia płata, ramy, CSV sond z operatorem i flagami.

Uruchomienie:  python -X utf8 -m arcflash.k06_4 [--runs runs] [--dev]
Kryteria: raporty/K06_4_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/K06_4_wzorzec.json, technical-oracles.json).
Karta TECH inputs/fixture_TECH/T47/sondy_T47.json (tools/gen_T47.py): pole liniowe VTK (syntetyczne), sondy `probes` K06.3 (bieg plus)
i średnia komory 0D K04.2 z zapisanych przebiegów. Wejścia kopiowane bajtowo do `wejscia/<nośnik>/`; M14 (arcflash/sondy.py)
próbkuje z kopii → sondy.csv, sensor.json. Niezależny odczyt VTK 9.7.2 w WSL (tools/wsl/k06_4_vtk.py) → vtk_odczyt.json.
Przypadki błędne X1–X5 w `bledne/`. Bez biegu solvera.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from . import cfd, sondy
from .k00 import ROOT, code_hash, env_versions
from .k05_1 import _jsonable
from .k06_3 import _probuj
from .manifest import sha256_file

TECH_REL = "inputs/fixture_TECH/T47/sondy_T47.json"
GEN_REL = "tools/gen_T47.py"
VTK_REL = "tools/wsl/k06_4_vtk.py"
SPEC_REL = "raporty/K06_4_specyfikacja.md"
VTK_PY = "/opt/ccx2paraview-venv/bin/python"


# ======================= kopie wejść =======================
def _kopiuj(src: Path, dst: Path, rej: dict | None = None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    if rej is not None:
        rej[src.relative_to(ROOT).as_posix()] = sha256_file(src)


def kopiuj_wejscia(karta: dict, wej: Path, rej: dict | None = None) -> dict:
    """Bajtowe kopie plików nośników do wej/<nośnik>/; zwraca katalogi dla sondy.rekordy. rej: nośnik → {oryginał: SHA256}."""
    kat = {}
    rej = {} if rej is None else rej
    for nid, n in karta["nosniki"].items():
        if n.get("zrodlo") is None:
            continue
        src, d = ROOT / n["zrodlo"], wej / nid
        r = rej.setdefault(nid, {})
        if n["rodzaj"] == "vtk_pvd":
            for f in sorted(q for q in src.rglob("*") if q.is_file()):
                _kopiuj(f, d / f.relative_to(src), r)
        elif n["rodzaj"] == "openfoam_probes":
            from .fala import SONDY_DIR
            for rel in [f"{SONDY_DIR}/p", f"{SONDY_DIR}/U", "0/Cx", "0/Cy", "0/Cz"]:
                _kopiuj(src / rel, d / rel, r)
            for c in cfd.czasy_zapisu(src):
                for rel in (f"{c}/{n['pole']}", f"{c}/uniform/time"):
                    _kopiuj(src / rel, d / rel, r)
        elif n["rodzaj"] == "zerod_serie":
            _kopiuj(src / n["plik"], d / n["plik"], r)
        kat[nid] = d
    return kat


# ======================= niezależny odczyt VTK =======================
def odczyt_vtk(out: Path, karta: dict, kat: dict) -> dict:
    nid = "pole_vtk"
    pkt = {}
    for s in karta["sondy"]:
        if s["nosnik"] == nid and s["typ_obserwacji"] == "wartosc_lokalna":
            pkt[s["sensor_id"]] = sondy.do_siatki(sondy._rama(karta, s["frame_id"]), s["xyz_m"]).tolist()
    (out / "vtk_punkty.json").write_text(json.dumps(pkt, indent=1), encoding="utf-8")
    cmd = ["wsl", "-d", cfd.DISTRO, "--", VTK_PY, cfd.wslpath(ROOT / VTK_REL), cfd.wslpath(kat[nid]),
           karta["nosniki"][nid]["pvd"], cfd.wslpath(out / "vtk_punkty.json"), cfd.wslpath(out / "vtk_odczyt.json")]
    t0 = dt.datetime.now()
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=600)
        rc, txt = p.returncode, (p.stdout + p.stderr).replace(b"\x00", b"").decode("utf-8", errors="replace")[-1500:]
    except (OSError, subprocess.TimeoutExpired) as ex:
        rc, txt = -1, str(ex)
    return {"polecenie": " ".join(cmd), "kod": rc, "czas_s": (dt.datetime.now() - t0).total_seconds(), "wyjscie": txt,
            "plik": "vtk_odczyt.json" if (out / "vtk_odczyt.json").exists() else None}


# ======================= przypadki błędne X1–X5 =======================
def _sonda(karta: dict, sid: str) -> dict:
    return next(s for s in karta["sondy"] if s["sensor_id"] == sid)


def _bez_chwili(src: Path, dst: Path, plik: str) -> Path:
    shutil.copytree(src, dst)
    (dst / plik).unlink()
    pvd = dst / "pole.pvd"
    pvd.write_text("".join(ln for ln in pvd.read_text(encoding="utf-8").splitlines(keepends=True) if f'file="{plik}"' not in ln),
                   encoding="utf-8", newline="")
    return dst


def _zapis_x(b: Path, nazwa: str, karta: dict, kat: dict, run_id: str, edycja: str) -> dict:
    d = b / nazwa
    d.mkdir(parents=True, exist_ok=True)
    (d / "karta.json").write_text(json.dumps(karta, indent=1, ensure_ascii=False), encoding="utf-8")
    r = _probuj(lambda: sondy.rekordy(karta, kat))
    wy = {"edycja": edycja, "odmowa": r["odmowa"], "kod": r.get("kod"), "komunikat": r.get("komunikat")}
    if not r["odmowa"]:
        rek = r["wynik"]
        sondy.zapisz_csv(rek, d / "sondy.csv", run_id)
        wy.update({"n_rekordow": len(rek), "csv": f"bledne/{nazwa}/sondy.csv",
                   "flagi": {f"{x['sensor_id']}@{x['t_s']}": x["flaga"] for x in rek if x["sensor_id"] not in ("S_A", "S_B", "CH-01")}})
    else:
        wy["n_rekordow"] = 0
    return wy


def przypadki_bledne(out: Path, karta: dict, kat: dict, run_id: str) -> dict:
    b = out / "bledne"
    b.mkdir()
    res = {}
    k1 = copy.deepcopy(karta)
    _sonda(k1, "P-01")["xyz_m"] = [0.7, -0.015, -0.015]
    res["X1"] = _zapis_x(b, "X1", k1, kat, run_id, "P-01 przesunięta poza domenę: vessel_local (0,7; −0,015; −0,015) → siatka x = 1,2 m")
    k2 = copy.deepcopy(karta)
    _sonda(k2, "P-01")["nosnik"] = "zerod_K042"
    res["X2"] = _zapis_x(b, "X2", k2, kat, run_id, "P-01 z nośnika 0D (średnia komory K04.2 jako punkt)")
    kat3 = dict(kat, pole_vtk=_bez_chwili(kat["pole_vtk"], b / "X3" / "pole_vtk", "pole_0001.vtu"))
    res["X3"] = _zapis_x(b, "X3", karta, kat3, run_id, "usunięta chwila 0,001 s (wpis PVD i plik pole_0001.vtu)")
    kat4 = dict(kat, pole_vtk=_bez_chwili(kat["pole_vtk"], b / "X4" / "pole_vtk", "pole_0000.vtu"))
    res["X4"] = _zapis_x(b, "X4", karta, kat4, run_id, "usunięta chwila 0 (zapłon t₀; wpis PVD i plik pole_0000.vtu)")
    k5 = copy.deepcopy(karta)
    _sonda(k5, "P-01")["frame_id"] = "rama_nieznana"
    res["X5"] = _zapis_x(b, "X5", k5, kat, run_id, "P-01 w nieznanej ramie 'rama_nieznana'")
    return res


# ======================= przebieg =======================
def run(runs: Path, run_id: str | None = None, dev: bool = False) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"K06.4{'-DEV' if dev else ''}-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    karta = sondy.wczytaj_karte(ROOT / TECH_REL)
    res = {"run_id": run_id, "stage": "K06", "increment": "K06.4 T16 + T47 sondy wirtualne M14 (TECH, V1)",
           "rodzaj": "DEV" if dev else "TECH", "started": t0.isoformat(), "code_sha256": kod, "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {r: sha256_file(ROOT / r) for r in [TECH_REL, GEN_REL, VTK_REL]},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k06_4"] + sys.argv[1:])}
    wej = out / "wejscia"
    _kopiuj(ROOT / TECH_REL, wej / "sondy_T47.json")
    zrodla = {}
    kat = kopiuj_wejscia(karta, wej, zrodla)
    res["zrodla_sha256"] = zrodla
    res["katalogi"] = {k: v.relative_to(out).as_posix() for k, v in kat.items()}
    rek = sondy.rekordy(karta, kat)
    sondy.zapisz_csv(rek, out / "sondy.csv", run_id)
    (out / "sensor.json").write_text(json.dumps(_jsonable(sondy.metadane(karta, rek)), indent=1, ensure_ascii=False), encoding="utf-8")
    res["rekordy"] = {"n": len(rek), "na_sonde": dict(Counter(r["sensor_id"] for r in rek)), "flagi": dict(Counter(r["flaga"] for r in rek)),
                      "pole_vtk": [{k: r[k] for k in ("sensor_id", "typ_obserwacji", "operator", "t_s", "wartosc", "flaga", "xyz_siatki_m",
                                                         "A_plat_m2", "odniesienie")} for r in rek
                                   if r["nosnik"].startswith("pole_vtk") or r["sensor_id"] == "ANG-01"]}
    res["vtk"] = odczyt_vtk(out, karta, kat)
    if not dev:
        res["bledne"] = przypadki_bledne(out, karta, kat, run_id)
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()}
    try:
        _plot(out, rek, kat)
    except Exception as ex:  # wykres nie jest kryterium
        res["wykres_blad"] = repr(ex)
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(_jsonable(res), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def _plot(out: Path, rek: list[dict], kat: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from . import oss
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.4))
    d = oss.read_vtu(kat["pole_vtk"] / "pole_0000.vtu")
    P, v = d["punkty"], d["PointData"]["p"]
    a = ax[0]
    a.plot(P[:, 0], v, ".", color="0.6", ms=4, label="węzły pola VTK (t = 0)")
    for r in rek:
        if r["t_s"] == 0.0 and r["flaga"] == "OK" and r["nosnik"].startswith("pole_vtk"):
            if r["typ_obserwacji"] == "wartosc_lokalna" and r["typ_cisnienia"] == "absolutne":
                a.plot(r["xyz_siatki_m"][0], r["wartosc"], "o", ms=8, label=f"{r['sensor_id']} punkt ({r['frame_id']}): {r['wartosc']:.3f} Pa")
            elif r["typ_obserwacji"] == "srednia_powierzchniowa":
                a.axhline(r["wartosc"], ls="--", lw=1, color="C3" if r["plat"] == "plat_y0" else "C4",
                          label=f"{r['sensor_id']} średnia płata {r['plat']} ({r['A_plat_m2']:.3f} m²): {r['wartosc']:.3f} Pa")
    a.set(xlabel="x w ramie siatki [m]", ylabel="p_abs [Pa]", title="Pole liniowe VTK (TECH) i sondy M14, t = 0")
    a.legend(fontsize=7)
    for a, sid, tyt in ((ax[1], ("S_A", "S_B"), "Sondy CFD K06.3 (probes, wartość komórki)"), (ax[2], ("CH-01",), "Średnia komory 0D K04.2")):
        for s in sid:
            t = [r["t_s"] for r in rek if r["sensor_id"] == s and r["flaga"] == "OK"]
            w = [r["wartosc"] for r in rek if r["sensor_id"] == s and r["flaga"] == "OK"]
            a.plot(np.array(t) * 1e3, w, lw=1.1, label=f"{s} ({next(r['typ_obserwacji'] for r in rek if r['sensor_id'] == s)})")
        a.set(xlabel="t [ms]", ylabel="p_abs [Pa]", title=tyt)
        a.legend(fontsize=8)
    fig.suptitle(f"K06.4 / T16 + T47 — {out.name}: rekordy z typem obserwacji, operatorem i nośnikiem; ANG-01: E_BRAK_HISTORII_M12 (V1)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "K06_4_sondy.png", dpi=105)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args(argv)
    print(run(Path(a.runs), dev=a.dev))
    return 0


if __name__ == "__main__":
    sys.exit(main())
