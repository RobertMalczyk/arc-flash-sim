"""Przebieg WIZ-01.1 — statyczna klatka z danych CFD (M15 wczesny; T48/T17 „V1 wczesny”). Specyfikacja: raporty/WIZ01_1_specyfikacja.md.

Uruchomienie:  python -X utf8 -m arcflash.wiz01_1 [--runs runs] [--konfiguracja inputs/fixture_TECH/WIZ01_1/konfiguracja.json]

Runner (Windows) sprawdza źródło (tylko przebieg odebrany, D-WIZ01 v2 A), chwilę zapisu, pola i p₀ adapterem M10
(`wyniki_cfd`), kopiuje wejścia do `wejscia/case/` (SHA256 = oryginał), liczy napisy stanu źródła (karta mocy, fvOptions)
i obrys strefy z polyMesh, uruchamia scenę pvbatch (`arcflash/pv_wiz01_1.py`, przez `tools/wsl/wiz01_1.sh`) i porównuje
odczyt sceny z adapterem (V1–V8). Przypadki błędne X1–X7 kończą się kodem bez obrazu.
Katalog przebiegów źródłowych: zmienna ARCFLASH_RUNS (domyślnie ROOT/runs) — dla świeżych przebiegów w kopii projektu.
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import wyniki_cfd as wc
from .cfd import DISTRO, czytaj_strefy, wslpath
from .encje import czytaj_etykiety, czytaj_punkty, czytaj_sciany
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

SPEC_REL = "raporty/WIZ01_1_specyfikacja.md"
KONF_REL = "inputs/fixture_TECH/WIZ01_1/konfiguracja.json"
SKRYPT_REL = "tools/wsl/wiz01_1.sh"
SCENA_REL = "arcflash/pv_wiz01_1.py"
TOL_CHWILI = 1e-12
PLIKI_SIATKI = ("points", "faces", "owner", "neighbour", "boundary", "cellZones", "faceZones", "pointZones")
NIEODEBRANY = "E_RUN_ID"


class WizError(ValueError):
    def __init__(self, kod: str, msg: str, warstwa: str = "runner"):
        super().__init__(f"{kod}: {msg}")
        self.kod, self.warstwa = kod, warstwa


def runs_root() -> Path:
    return Path(os.environ.get("ARCFLASH_RUNS") or (ROOT / "runs"))


def status_przebiegu(root: Path, run_id: str) -> str | None:
    st = None
    f = Path(root) / "INDEX.jsonl"
    if f.exists():
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                d = json.loads(ln)
                if d.get("run_id") == run_id:
                    st = d.get("status")
    return st


def zrodlo(konf: dict, root: Path) -> dict:
    """Przebieg źródłowy: musi być odebrany (ODEBRANY*) i mieć ten sam run_id w results.json katalogu."""
    z = konf["zrodlo"]
    rid = z["run_id"]
    st = status_przebiegu(root, rid)
    if st is None or not st.startswith("ODEBRANY"):
        raise WizError(NIEODEBRANY, f"przebieg {rid} nie jest ODEBRANY w INDEX.jsonl (status {st}) — tylko konfiguracje zweryfikowane (D-WIZ01 v2 A)")
    d = Path(root) / z.get("katalog", rid)
    rj = d / "results.json"
    if not rj.exists():
        raise WizError(NIEODEBRANY, f"brak {rj}")
    rid_kat = json.loads(rj.read_text(encoding="utf-8")).get("run_id")
    if rid_kat != rid:
        raise WizError(NIEODEBRANY, f"obcy run_id: konfiguracja {rid}, katalog {d.name} ma {rid_kat}")
    return {"run_dir": d, "case": d / z["case_rel"], "status": st, "results_sha256": sha256_file(rj)}


def nazwa_chwili(case: Path, t: float) -> str:
    """Katalog zapisu o czasie t (bez zaokrąglania do najbliższego); czas sprawdzony z uniform/time."""
    kand = [c for c in wc.chwile(case) if abs(float(c) - t) <= TOL_CHWILI]
    if len(kand) != 1:
        raise WizError("E_BRAK_CHWILI", f"chwila {t!r} s nie jest zapisem przebiegu (zapisy {wc.chwile(case)}); bez obrazu")
    try:
        wc.czas_chwili(case, kand[0])
    except wc.WynikiError as e:
        raise WizError(e.kod, str(e).split(": ", 1)[-1]) from e
    return kand[0]


def p0_pole(case: Path, n: int) -> float:
    try:
        p = wc.czytaj_pole(case, "0", "p", n)["wartosci"]
    except wc.WynikiError as e:
        raise WizError("E_ODNIESIENIE", f"p₀ z 0/p: {e}") from e
    if float(p.min()) != float(p.max()):
        raise WizError("E_ODNIESIENIE", f"0/p niejednorodne ({float(p.min())!r}…{float(p.max())!r}) — p₀ niejednoznaczne")
    return float(p[0])


def obrys_strefy(case: Path, nazwa: str) -> tuple[list, int]:
    """Obrys z węzłów komórek strefy (polyMesh, double)."""
    pm = Path(case) / "constant" / "polyMesh"
    kom = czytaj_strefy(case).get(nazwa)
    if kom is None or len(kom) == 0:
        raise WizError("E_STREFA", f"brak strefy {nazwa!r} w cellZones")
    P, F = czytaj_punkty(pm / "points"), czytaj_sciany(pm / "faces")
    own, nei = czytaj_etykiety(pm / "owner"), czytaj_etykiety(pm / "neighbour")
    w = np.zeros(int(max(own.max(), nei.max(initial=-1))) + 1, bool)
    w[kom] = True
    sc = np.flatnonzero(w[own] | np.concatenate([w[nei], np.zeros(len(own) - len(nei), bool)]))
    idx = np.unique(np.concatenate([F[i] for i in sc]))
    Q = P[idx]
    return [[float(Q[:, i].min()), float(Q[:, i].max())] for i in range(3)], int(len(kom))


def obrys_domeny(case: Path) -> list:
    P = czytaj_punkty(Path(case) / "constant" / "polyMesh" / "points")
    return [[float(P[:, i].min()), float(P[:, i].max())] for i in range(3)]


def fvoptions(case: Path) -> dict:
    s = wc._bez_komentarzy((Path(case) / "constant" / "fvOptions").read_text(encoding="utf-8"))
    t0 = float(re.search(r"timeStart\s+([^\s;]+)\s*;", s).group(1))
    dur = float(re.search(r"duration\s+([^\s;]+)\s*;", s).group(1))
    tab = re.search(r"explicit\s+table\s*\((.*?)\)\s*;", s, re.S).group(1)
    pary = [(float(a), float(b)) for a, b in re.findall(r"\(\s*([^\s()]+)\s+([^\s()]+)\s*\)", tab)]
    strefa = re.search(r"cellZone\s+([^\s;]+)\s*;", s).group(1)
    tryb = re.search(r"volumeMode\s+([^\s;]+)\s*;", s).group(1)
    return {"timeStart": t0, "duration": dur, "tabela": pary, "cellZone": strefa, "volumeMode": tryb}


def karta_mocy(path: Path) -> list[tuple[float, float]]:
    with open(path, encoding="utf-8") as f:
        return [(float(r["t_s"]), float(r["P_W"])) for r in csv.DictReader(f)]


def stan_zrodla(src: dict, konf: dict, t: float) -> dict:
    fo = fvoptions(src["case"])
    km = karta_mocy(src["run_dir"] / konf["zrodlo"]["karta_mocy_rel"])
    kp = json.loads((src["run_dir"] / konf["zrodlo"]["karta_rel"]).read_text(encoding="utf-8"))["source"]["kp"]
    tk, pk = zip(*km)
    P = float(np.interp(t, tk, pk)) if tk[0] <= t <= tk[-1] else 0.0
    ft, fq = zip(*fo["tabela"])
    q = float(np.interp(t, ft, fq)) if fo["timeStart"] <= t <= fo["timeStart"] + fo["duration"] else 0.0
    return {"P_luku_W": P, "qv_W_m3": q, "kp": kp, "aktywne": q > 0.0 and P > 0.0, "okno_karty_s": [tk[0], tk[-1]],
            "fvOptions": fo, "karta_mocy": km}


def _l(x: float, n: int) -> str:
    return f"{x:,.{n}f}".replace(",", " ").replace(".", ",")


def napisy(konf: dict, src: dict, stan: dict, t: float, nazwa: str, p0: float, n_kom: int, run_id: str) -> dict:
    z = konf["zrodlo"]
    ok = stan["okno_karty_s"]
    linia_t = f"t = {_l(t * 1e3, 3)} ms (zapis {nazwa}) · skale barw stałe"
    linia_z = (f"Źródło {'aktywne' if stan['aktywne'] else 'nieaktywne'} (karta mocy {_l(ok[0] * 1e3, 0)}–{_l(ok[1] * 1e3, 0)} ms): "
               f"P łuku = {_l(stan['P_luku_W'] / 1e3, 1)} kW\n"
               f"q_v = {_l(stan['qv_W_m3'] / 1e6, 2)} MW/m³ w strefie {stan['fvOptions']['cellZone']} (fvOptions, kp {_l(stan['kp'], 1)})")
    linia_d = f"Dane: {z['run_id']} / {z['bieg']} ({z['opis_biegu']})\nKlatka: {run_id}"
    tech = ("Wynik symulacji TECH, niewalidowany eksperymentalnie\n"
            "Obrys: domena (czarny), strefa źródła (biały, zastępcze q_v jednorodne); prawa krawędź = panel x_max")
    T_, D_ = konf["widoki"][0], konf["widoki"][1]
    return {
        T_["id"]: {"naglowek": [f"Temperatura gazu T (K) · przekrój {konf['przekroj']['opis']} · wartości komórek, bez wygładzania\n"
                                f"{linia_t}\n{linia_z}\n{linia_d}", "Upper Left Corner", 17],
                   "tech": [tech, "Lower Left Corner", 17]},
        D_["id"]: {"naglowek": [f"Przyrost ciśnienia od zapłonu Δp = p − p0 (kPa) · przekrój {konf['przekroj']['opis']}\n"
                                f"p0 = {_l(p0 / 1e3, 3)} kPa (pole 0/p przebiegu, t = 0) · {linia_t}\n{linia_z}\n{linia_d}", "Upper Left Corner", 17],
                    "tech": [tech, "Lower Left Corner", 17]},
    }


def kopiuj_wejscia(case: Path, nazwa: str, cel: Path) -> dict:
    rel = [f"constant/polyMesh/{p}" for p in PLIKI_SIATKI if (case / "constant" / "polyMesh" / p).exists()]
    rel += ["constant/fvOptions", "system/controlDict", "0/p", "0/T", "0/C", "0/V", f"{nazwa}/p", f"{nazwa}/T", f"{nazwa}/uniform/time"]
    out = {}
    for r in rel:
        s, d = case / r, cel / r
        if not s.exists():
            raise WizError("E_BRAK_POLA", f"brak pliku wejścia {r}")
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(s, d)
        out[r] = {"oryginal": sha256_file(s), "kopia": sha256_file(d)}
    (cel / "case.foam").write_bytes(b"")
    return out


def przygotuj(konf: dict, root: Path, out: Path, run_id: str) -> dict:
    """Kontrole runnera i wejście sceny. Błąd danych → WizError (warstwa runner), bez kopii i bez sceny."""
    src = zrodlo(konf, root)
    case = src["case"]
    t = float(konf["chwila_s"])
    nazwa = nazwa_chwili(case, t)
    sat = wc.Siatka(case)
    pola = {}
    for f in ("p", "T"):
        try:
            pola[f] = wc.czytaj_pole(case, nazwa, f, sat.n_kom)["wartosci"]
        except wc.WynikiError as e:
            raise WizError(e.kod, str(e).split(": ", 1)[-1]) from e
    p0 = p0_pole(case, sat.n_kom)
    bbox_s, n_s = obrys_strefy(case, konf["strefa"])
    bbox_d = obrys_domeny(case)
    stan = stan_zrodla(src, konf, t)
    kop = kopiuj_wejscia(case, nazwa, out / "wejscia" / "case")
    nap = napisy(konf, src, stan, t, nazwa, p0, sat.n_kom, run_id)
    W = {"case_foam": wslpath(out / "wejscia" / "case" / "case.foam"), "out": wslpath(out / "scena"), "chwila_s": t, "chwila_nazwa": nazwa,
         "n_komorek": sat.n_kom, "strefa": konf["strefa"], "przekroj": konf["przekroj"], "paleta": konf["paleta"], "poziomy": konf["poziomy"],
         "rozdzielczosc": konf["rozdzielczosc"], "kamera": konf["kamera"], "n_punktow_kontrolnych": konf["n_punktow_kontrolnych"],
         "obrys_strefy": bbox_s, "obrys_domeny": bbox_d,
         "widoki": [{**w, "napisy": nap[w["id"]]} for w in konf["widoki"]], "run_id": run_id, "zrodlo_run_id": konf["zrodlo"]["run_id"]}
    return {"src": src, "nazwa": nazwa, "n_kom": sat.n_kom, "p0_Pa": p0, "obrys_strefy": bbox_s, "n_komorek_strefy": n_s, "obrys_domeny": bbox_d,
            "stan_zrodla": {k: v for k, v in stan.items()}, "kopie": kop, "scena_wejscie": W,
            "zakres_danych": {"T": [float(pola["T"].min()), float(pola["T"].max())],
                              "dp_kPa": [float((pola["p"].min() - p0) / 1e3), float((pola["p"].max() - p0) / 1e3)]}}


KODY_SCENY = ("E_BRAK_CHWILI", "E_ODNIESIENIE", "E_SCENA", "E_NARZEDZIE")


def scena(W: dict, wej_json: Path, pvbatch: str, skrypt: str = SCENA_REL, kody: tuple = KODY_SCENY) -> dict:
    """Scena pvbatch przez tools/wsl/wiz01_1.sh (skrypt sceny: WIZ-01.1 domyślnie, WIZ-01.2 pv_wiz01_2.py)."""
    wej_json.parent.mkdir(parents=True, exist_ok=True)
    wej_json.write_text(json.dumps(W, ensure_ascii=False, indent=1), encoding="utf-8")
    cmd = ["wsl", "-d", DISTRO, "--", "bash", wslpath(ROOT / SKRYPT_REL), pvbatch, wslpath(ROOT / skrypt), wslpath(wej_json)]
    t0 = dt.datetime.now()
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=900)
        rc, raw = p.returncode, p.stdout + b"\n" + p.stderr
    except (OSError, subprocess.TimeoutExpired) as ex:
        rc, raw = -1, str(ex).encode()
    txt = raw.replace(b"\x00", b"").decode("utf-8", errors="replace")
    kod = next((k for k in kody if k in txt), None)
    return {"polecenie": " ".join(cmd), "kod_wyjscia": rc, "kod": kod, "czas_s": (dt.datetime.now() - t0).total_seconds(),
            "wyjscie": "\n".join(ln for ln in txt.splitlines() if "WARN|" not in ln and ln.strip())[-1500:]}


# ---------- ocena (podsumowanie runnera; testy liczą kryteria same) ----------
def _png(path: Path) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"))


def ocena(out: Path, prz: dict) -> dict:
    s = json.loads((out / "scena" / "scena.json").read_text(encoding="utf-8"))
    case = out / "wejscia" / "case"
    n = prz["n_kom"]
    nazwa = prz["nazwa"]
    ad = {f: wc.czytaj_pole(case, nazwa, f, n)["wartosci"] for f in ("p", "T")}
    ad0 = {f: wc.czytaj_pole(case, "0", f, n)["wartosci"] for f in ("p", "T")}
    pv = {k: np.load(out / "scena" / f"pv_{k}.npy") for k in ("T", "p", "dp", "T0", "p0", "C")}
    C0 = wc._lista(*(lambda s_: (s_, s_.index("internalField") + re.match(r"internalField\s+nonuniform\s+List<vector>\s*\d+",
                                                                           s_[s_.index("internalField"):]).end()))(
        wc._bez_komentarzy((case / "0" / "C").read_text(encoding="utf-8"))), n, True)
    V1 = {}
    for k, a, b in (("T", pv["T"], ad["T"]), ("p", pv["p"], ad["p"]), ("T0", pv["T0"], ad0["T"]), ("p0", pv["p0"], ad0["p"])):
        V1[k] = {"n": int(a.size), "typ": str(a.dtype), "rowne_float32": bool(a.size == n and np.array_equal(a, b.astype(np.float32))),
                 "max_wzgl": float(np.max(np.abs(a.astype(float) - b) / np.abs(b)))}
    V1["srodki_max_m"] = float(np.abs(pv["C"] - C0).max())
    dp_ad = (ad["p"] - prz["p0_Pa"]) / 1e3
    V2 = {"p0_scena": s["p0_Pa"], "p0_adapter": prz["p0_Pa"],
          "max_dp_vs_pv": float(np.abs(pv["dp"] - (pv["p"].astype(float) - s["p0_Pa"]) / 1e3).max()),
          "max_dp_vs_adapter": float(np.abs(pv["dp"] - dp_ad).max()),
          "granica_float32_kPa": float(0.5 * np.spacing(np.float32(ad["p"].max())) / 1e3)}
    V3 = {w["id"]: {"zakres": w["lut"]["zakres"], "tryb": w["lut"]["tryb"], "n": w["lut"]["n_poziomow"],
                    "zakres_danych": prz["zakres_danych"][w["tablica"]], "tytul": w["skala"]["tytul"]} for w in s["widoki"]}
    K = _png(out / "scena" / "klatka.png")
    V4, x0 = {}, 0
    for w in s["widoki"]:
        img = _png(out / "scena" / f"widok_{w['id']}.png")
        h, wpx = img.shape[:2]
        wycinek = bool(np.array_equal(K[:h, x0:x0 + wpx], img))
        tab = np.array(w["lut"]["tablica_rgb"], float)
        lo, hi = w["lut"]["zakres"]
        dl = (hi - lo) / len(tab)
        ok, bl, odl = [], [], []
        for pk in w["punkty_kontrolne"]:
            r_, c_ = pk["wiersz"], pk["px"]
            if not (2 <= r_ < h - 2 and 2 <= c_ < wpx - 2):
                continue
            lat = img[r_ - 2:r_ + 3, c_ - 2:c_ + 3].reshape(-1, 3)
            if not (lat == lat[0]).all():
                continue
            d2 = np.linalg.norm(tab - lat[0], axis=1)
            j = int(np.argmin(d2))
            v = dp_ad[pk["komorka"]] if w["tablica"] == "dp_kPa" else ad["T"][pk["komorka"]]
            lv = int(np.clip(np.floor((v - lo) / dl), 0, len(tab) - 1))
            ok.append(abs(lv - j) <= 1)
            bl.append(abs(lv - j))
            odl.append(float(d2[j]))
        V4[w["id"]] = {"wycinek_klatki": wycinek, "x0": x0, "n_punktow": len(ok), "zgodne": int(sum(ok)),
                       "max_roznica_poziomow": max(bl) if bl else None, "max_odleglosc_barwy": max(odl) if odl else None, "poziom": dl}
        x0 += wpx + int(s["uklad"]["separator_px"] or 0)
    V6 = {"narysowany": s["obrys_strefy_narysowany"], "adapter": prz["obrys_strefy"], "czytnik": s["obrys_strefy_czytnik"],
          "max_narysowany_m": float(np.abs(np.array(s["obrys_strefy_narysowany"]) - np.array(prz["obrys_strefy"])).max()),
          "max_czytnik_m": float(np.abs(np.array(s["obrys_strefy_czytnik"]) - np.array(prz["obrys_strefy"])).max()),
          "n_strefy_czytnik": s["n_komorek_strefy_czytnik"], "n_strefy_adapter": prz["n_komorek_strefy"]}
    V7 = {"SkipZeroTime": s["czytnik"]["SkipZeroTime"], "zero_na_liscie": 0.0 in s["czytnik"]["czasy"],
          "Createcelltopointfiltereddata": s["czytnik"]["Createcelltopointfiltereddata"],
          "filtry": sorted(set(s["potok"].values())), "asocjacje": [w["asocjacja"] for w in s["widoki"]],
          "tablice_punktow_przekroju": s["przekroj"]["tablice_punktow"]}
    V8 = {"rozmiar": list(K.shape[1::-1]), "sha_klatka": sha256_file(out / "scena" / "klatka.png"),
          "sha_drugi_zrzut": sha256_file(out / "scena" / "klatka_drugi_zrzut.png"),
          "kopie_zgodne": all(v["oryginal"] == v["kopia"] for v in prz["kopie"].values())}
    return {"V1": V1, "V2": V2, "V3": V3, "V4": V4, "V5": {"napisy": s["napisy"]}, "V6": V6, "V7": V7, "V8": V8}


# ---------- przypadki błędne ----------
def _x_runner(konf: dict, root: Path, td: Path, run_id: str) -> dict:
    out = td / "out"
    out.mkdir(parents=True, exist_ok=True)
    try:
        przygotuj(konf, root, out, run_id)
        wynik = {"kod": None, "warstwa": None, "komunikat": "brak odmowy"}
    except WizError as e:
        wynik = {"kod": e.kod, "warstwa": e.warstwa, "komunikat": str(e)}
    wynik["png"] = sorted(p.name for p in out.rglob("*.png"))
    wynik["kopie_wejsc"] = (out / "wejscia").exists()
    return wynik


def _x_zrodlo_kopia(konf: dict, root: Path, td: Path, zmiana) -> Path:
    """Tymczasowy katalog przebiegów: wpis INDEX + results.json + kopia wejść przypadku źródłowego, z wprowadzoną usterką."""
    src = zrodlo(konf, root)
    r2 = td / "runs"
    d = r2 / src["run_dir"].name
    d.mkdir(parents=True)
    shutil.copyfile(src["run_dir"] / "results.json", d / "results.json")
    for rel in (konf["zrodlo"]["karta_mocy_rel"], konf["zrodlo"]["karta_rel"]):
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src["run_dir"] / rel, d / rel)
    nazwa = nazwa_chwili(src["case"], float(konf["chwila_s"]))
    case2 = d / konf["zrodlo"]["case_rel"]
    kopiuj_wejscia(src["case"], nazwa, case2)
    shutil.copytree(src["case"] / "0", case2 / "0", dirs_exist_ok=True)
    (r2 / "INDEX.jsonl").write_text(json.dumps({"run_id": konf["zrodlo"]["run_id"], "status": src["status"]}) + "\n", encoding="utf-8")
    zmiana(case2, nazwa)
    return r2


def _nonuniform_p0(case: Path, _n):
    f = case / "0" / "p"
    s = f.read_text(encoding="utf-8")
    n = wc.Siatka(case).n_kom
    vals = "\n".join(repr(100000.0 + (1.0 if i == 7 else 0.0)) for i in range(n))
    s2 = re.sub(r"internalField\s+uniform\s+[^;]+;", f"internalField   nonuniform List<scalar> {n}\n(\n{vals}\n)\n;", s)
    assert s2 != s
    f.write_text(s2, encoding="utf-8")


def przypadki_bledne(konf: dict, root: Path, out: Path, prz: dict, run_id: str, pvbatch: str) -> dict:
    X = {}
    with tempfile.TemporaryDirectory() as td:
        k = copy.deepcopy(konf)
        k["chwila_s"] = 0.0015
        X["X1"] = {"opis": "chwila 0,0015 s bez zapisu (runner)", **_x_runner(k, root, Path(td) / "X1", run_id)}
        k = copy.deepcopy(konf)
        k["zrodlo"]["katalog"] = konf.get("x3_katalog_obcy", "K06.3-20261207T180745-9e0b99d2")
        X["X3"] = {"opis": f"obcy run_id: katalog {k['zrodlo']['katalog']} pod run_id {konf['zrodlo']['run_id']}",
                   **_x_runner(k, root, Path(td) / "X3", run_id)}
        k = copy.deepcopy(konf)
        k["zrodlo"]["run_id"] = konf.get("x4_run_niezweryfikowany", "K06.2-20261207T171348-67aaa76f")
        X["X4"] = {"opis": f"przebieg niezweryfikowany {k['zrodlo']['run_id']} (status {status_przebiegu(root, k['zrodlo']['run_id'])})",
                   **_x_runner(k, root, Path(td) / "X4", run_id)}
        r5 = _x_zrodlo_kopia(konf, root, Path(td) / "X5", lambda c, nz: (c / nz / "T").unlink())
        X["X5"] = {"opis": "brak pola T w chwili (kopia źródła)", **_x_runner(konf, r5, Path(td) / "X5", run_id)}
        r6 = _x_zrodlo_kopia(konf, root, Path(td) / "X6", _nonuniform_p0)
        X["X6"] = {"opis": "0/p niejednorodne (kopia źródła)", **_x_runner(konf, r6, Path(td) / "X6", run_id)}
        # X2: scena wprost, chwila bez zapisu (kontrola runnera pominięta)
        W2 = copy.deepcopy(prz["scena_wejscie"])
        W2["chwila_s"] = 0.0015
        o2 = Path(td) / "X2" / "scena"
        W2["out"] = wslpath(o2)
        r = scena(W2, Path(td) / "X2" / "scena_wejscie.json", pvbatch)
        X["X2"] = {"opis": "chwila 0,0015 s wprost do sceny pvbatch", "kod_wyjscia": r["kod_wyjscia"], "kod": r["kod"], "warstwa": "scena",
                   "png": sorted(p.name for p in o2.rglob("*.png")) if o2.exists() else [],
                   "blad_sceny": json.loads((o2 / "scena_blad.json").read_text(encoding="utf-8")) if (o2 / "scena_blad.json").exists() else None}
        # X7: scena na kopii wejść bez katalogu 0/
        c7 = Path(td) / "X7" / "case"
        shutil.copytree(out / "wejscia" / "case", c7)
        shutil.rmtree(c7 / "0")
        W7 = copy.deepcopy(prz["scena_wejscie"])
        o7 = Path(td) / "X7" / "scena"
        W7.update(case_foam=wslpath(c7 / "case.foam"), out=wslpath(o7))
        r = scena(W7, Path(td) / "X7" / "scena_wejscie.json", pvbatch)
        X["X7"] = {"opis": "scena na kopii bez katalogu 0/", "kod_wyjscia": r["kod_wyjscia"], "kod": r["kod"], "warstwa": "scena",
                   "png": sorted(p.name for p in o7.rglob("*.png")) if o7.exists() else [],
                   "blad_sceny": json.loads((o7 / "scena_blad.json").read_text(encoding="utf-8")) if (o7 / "scena_blad.json").exists() else None}
    return X


def run(runs: Path, run_id: str | None = None, konf_path: Path | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"WIZ-01.1-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    kp = Path(konf_path) if konf_path else ROOT / KONF_REL
    shutil.copyfile(kp, out / "konfiguracja.json")
    konf = json.loads(kp.read_text(encoding="utf-8"))
    root = runs_root()
    pvbatch = konf["pvbatch"]
    res = {"run_id": run_id, "stage": "WIZ-01", "increment": "WIZ-01.1 klatka statyczna z danych CFD", "rodzaj": "TECH (wizualizacja, niewalidowane)",
           "started": t0.isoformat(), "code_sha256": kod, "env": env_versions(), "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {r: sha256_file(ROOT / r) for r in (SKRYPT_REL, SCENA_REL)} | {"konfiguracja.json": sha256_file(kp)},
           "konfiguracja": konf, "nosnik_pola": wc.NOSNIK, "runs_zrodlowe": str(root),
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.wiz01_1"] + sys.argv[1:])}
    try:
        prz = przygotuj(konf, root, out, run_id)
    except WizError as e:
        res.update(status="ODMOWA", kod=e.kod, warstwa=e.warstwa, komunikat=str(e), finished=dt.datetime.now().astimezone().isoformat())
        (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        return out
    res["przygotowanie"] = {k: (str(v) if isinstance(v, Path) else v) for k, v in prz.items() if k not in ("src", "scena_wejscie")}
    res["zrodlo"] = {"run_dir": str(prz["src"]["run_dir"]), "case": str(prz["src"]["case"]), "status": prz["src"]["status"],
                     "results_sha256": prz["src"]["results_sha256"]}
    r1 = scena(prz["scena_wejscie"], out / "scena_wejscie.json", pvbatch)
    res["scena"] = r1
    W2 = copy.deepcopy(prz["scena_wejscie"])
    W2["out"] = wslpath(out / "scena_powtorna")
    r2 = scena(W2, out / "scena_powtorna_wejscie.json", pvbatch)
    res["scena_powtorna"] = {**r2, "sha_klatka": sha256_file(out / "scena_powtorna" / "klatka.png") if (out / "scena_powtorna" / "klatka.png").exists() else None}
    if r1["kod_wyjscia"] == 0 and (out / "scena" / "scena.json").exists():
        res["ocena"] = ocena(out, prz)
    res["bledne"] = przypadki_bledne(konf, root, out, prz, run_id, pvbatch)
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file() and p.name != "results.json"}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--konfiguracja", default=None)
    a = ap.parse_args(argv)
    print(run(Path(a.runs), konf_path=a.konfiguracja))
    return 0


if __name__ == "__main__":
    sys.exit(main())
