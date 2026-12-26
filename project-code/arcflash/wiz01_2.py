"""Przebieg WIZ-01.2 — wykresy max T i max Δp(t) z kursorem chwili (M15 wczesny + M14 operator maksimum; T48/T17 „V1 wczesny”).
Specyfikacja: raporty/WIZ01_2_specyfikacja.md.

Uruchomienie:  python -X utf8 -m arcflash.wiz01_2 [--runs runs] [--konfiguracja inputs/fixture_TECH/WIZ01_2/konfiguracja.json]

Runner (Windows): źródło tylko odebrane (wiz01_1.zrodlo, D-WIZ01 v2 A), kursor = t_sym odebranej klatki tego samego źródła,
kopie wejść wszystkich zapisów (SHA256 = oryginał), seria M14 `maksimum_domeny` (sondy, adapter M10) → `wykres_max.csv`,
odmowa przy rekordzie bez wartości (E_SERIA), czas przelotu L/c z karty i siatki, scena pvbatch tą samą drogą co WIZ-01.1
(`tools/wsl/wiz01_1.sh`, skrypt `arcflash/pv_wiz01_2.py`), podsumowanie i przypadki błędne X1–X6 (bez obrazu).
Katalog przebiegów źródłowych i klatek: zmienna ARCFLASH_RUNS (domyślnie ROOT/runs).
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import sondy
from . import wiz01_1 as w1
from . import wyniki_cfd as wc
from .cfd import wslpath
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

SPEC_REL = "raporty/WIZ01_2_specyfikacja.md"
KONF_REL = "inputs/fixture_TECH/WIZ01_2/konfiguracja.json"
SCENA_REL = "arcflash/pv_wiz01_2.py"
KODY = w1.KODY_SCENY + ("E_RUN_ID", "E_TYP_OBSERWACJI")
WizError = w1.WizError
NOSNIK_ID = "pola_zrodla"


def _l(x: float, n: int) -> str:
    return w1._l(x, n)


def kursor(konf: dict, case: Path, root_klatek: Path) -> dict:
    """Chwila kursora: t_sym odebranej klatki tego samego źródła i biegu (albo jawne chwila_s); musi być zapisem pól."""
    k = konf["kursor"]
    wyn = {}
    if "klatka_run_id" in k:
        rid = k["klatka_run_id"]
        st = w1.status_przebiegu(root_klatek, rid)
        if st is None or not st.startswith("ODEBRANY"):
            raise WizError("E_RUN_ID", f"klatka {rid} nie jest ODEBRANA w INDEX.jsonl (status {st})")
        rj = Path(root_klatek) / rid / "results.json"
        if not rj.exists():
            raise WizError("E_RUN_ID", f"brak {rj}")
        res = json.loads(rj.read_text(encoding="utf-8"))
        if res.get("run_id") != rid:
            raise WizError("E_RUN_ID", f"obcy run_id klatki: {rid} ≠ {res.get('run_id')}")
        zk, zw = res["konfiguracja"]["zrodlo"], konf["zrodlo"]
        if (zk["run_id"], zk["bieg"], zk["case_rel"]) != (zw["run_id"], zw["bieg"], zw["case_rel"]):
            raise WizError("E_RUN_ID", f"klatka {rid} pochodzi z innego źródła ({zk['run_id']}/{zk['bieg']}) niż wykres ({zw['run_id']}/{zw['bieg']})")
        wyn = {"klatka_run_id": rid, "chwila_s": float(res["konfiguracja"]["chwila_s"]), "status_klatki": st, "results_sha256": sha256_file(rj)}
    if "chwila_s" in k:
        if wyn and float(k["chwila_s"]) != wyn["chwila_s"]:
            raise WizError("E_KURSOR", f"kursor {k['chwila_s']!r} s ≠ t_sym klatki {wyn['chwila_s']!r} s")
        wyn.setdefault("chwila_s", float(k["chwila_s"]))
    if "chwila_s" not in wyn:
        raise WizError("E_KURSOR", "brak kursora (klatka_run_id albo chwila_s)")
    wyn["chwila_nazwa"] = w1.nazwa_chwili(case, wyn["chwila_s"])
    return wyn


def kopiuj_wejscia(case: Path, cel: Path) -> dict:
    zap = [c for c in wc.chwile(case) if c != "0"]
    rel = [f"constant/polyMesh/{p}" for p in w1.PLIKI_SIATKI if (case / "constant" / "polyMesh" / p).exists()]
    rel += ["constant/fvOptions", "system/controlDict", "0/p", "0/T", "0/C", "0/V"]
    for c in zap:
        rel += [f"{c}/p", f"{c}/T", f"{c}/uniform/time"]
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


def karta_sond(konf: dict) -> dict:
    z = konf["zrodlo"]
    nos = {NOSNIK_ID: {"rodzaj": "openfoam_pola", "zrodlo": f"{z['run_id']}/{z['case_rel']}", "run_id": z["run_id"],
                       "t_zaplonu_s": float(konf["t_zaplonu_s"]), "opis": wc.NOSNIK}}
    sd = []
    for wd in konf["wykresy"]:
        s = {"sensor_id": wd["sensor_id"], "typ_obserwacji": "maksimum_domeny", "nosnik": NOSNIK_ID, "pole": wd["pole"]}
        if wd.get("typ_cisnienia"):
            s["typ_cisnienia"] = wd["typ_cisnienia"]
        sd.append(s)
    return {"ramy": {}, "nosniki": nos, "sondy": sd}


def przelot(src: dict, konf: dict, case: Path, n: int) -> dict:
    """Czas przelotu dźwięku przez najdłuższy wymiar domeny: L/c, c = √(γ R T₀) z karty i pola 0/T."""
    karta = json.loads((src["run_dir"] / konf["zrodlo"]["karta_rel"]).read_text(encoding="utf-8"))
    g, R = float(karta["fluid"]["gamma"]), float(karta["fluid"]["R_J_kgK"])
    T0 = wc.czytaj_pole(case, "0", "T", n)["wartosci"]
    if float(T0.min()) != float(T0.max()):
        raise WizError("E_ODNIESIENIE", "0/T niejednorodne — c₀ niejednoznaczne")
    L = max(b - a for a, b in w1.obrys_domeny(case))
    c = math.sqrt(g * R * float(T0[0]))
    zap = [float(x) for x in wc.chwile(case)]
    return {"L_m": L, "c_m_s": c, "L_c_s": L / c, "gamma": g, "R_J_kgK": R, "T0_K": float(T0[0]),
            "dt_zapisu_s": sorted({round(b - a, 12) for a, b in zip(zap, zap[1:])}), "n_zapisow": len(zap)}


def krok_ms(x_s: float) -> str:
    """Krok zapisu w ms z dokładnością do tysięcznych, bez zbędnych zer: 0,001 s → „1”, 5e-5 s → „0,05”."""
    t = _l(round(x_s * 1e3, 3), 3).rstrip("0")
    return t.rstrip(",")


def napisy(konf: dict, kur: dict, prz: dict, p0: float, n: int, run_id: str) -> dict:
    z = konf["zrodlo"]
    dtz = prz["dt_zapisu_s"]
    dtxt = krok_ms(dtz[0]) if len(dtz) == 1 else "/".join(_l(x * 1e3, 3) for x in dtz)
    linia_r = (f"Punkty: zapisy pól co {dtxt} ms ({prz['n_zapisow']}), bez interpolacji. Przelot fali L/c = {_l(prz['L_c_s'] * 1e3, 2)} ms: "
               f"między zapisami maksimum nieznane")
    linia_d = (f"Dane: {z['run_id']} / {z['bieg']} · klatka {kur.get('klatka_run_id', '—')}\n"
               f"Wykres {run_id} · wynik symulacji TECH, niewalidowany eksperymentalnie")
    tyt = {"T": f"Maksimum po komórkach domeny ({_l(n, 0)} kom.): temperatura gazu T (K)",
           "dp": f"Maksimum po komórkach domeny: Δp = p − p0 (kPa), przyrost od zapłonu, p0 = {_l(p0 / 1e3, 3)} kPa"}
    return {wd["id"]: f"{tyt.get(wd['id'], wd['tytul_osi'])}\n{linia_r}\n{linia_d}" for wd in konf["wykresy"]}


def przygotuj(konf: dict, root: Path, out: Path, run_id: str, root_klatek: Path | None = None) -> dict:
    """Kontrole runnera, kopie wejść, seria M14 i wejście sceny. Błąd danych → WizError (warstwa runner), bez sceny."""
    src = w1.zrodlo(konf, root)
    case = src["case"]
    kur = kursor(konf, case, Path(root_klatek or root))
    sat = wc.Siatka(case)
    p0 = w1.p0_pole(case, sat.n_kom)
    km = w1.karta_mocy(src["run_dir"] / konf["zrodlo"]["karta_mocy_rel"])
    if float(konf["t_zaplonu_s"]) != km[0][0]:
        raise WizError("E_ODNIESIENIE", f"t_zaplonu {konf['t_zaplonu_s']!r} s ≠ początek karty mocy {km[0][0]!r} s")
    kop = kopiuj_wejscia(case, out / "wejscia" / "case")
    kopia = out / "wejscia" / "case"
    karta = karta_sond(konf)
    rek = sondy.rekordy(karta, {NOSNIK_ID: kopia})
    zle = [(r["sensor_id"], r["t_s"], r["flaga"]) for r in rek if r["flaga"] != "OK"]
    if zle:
        raise WizError("E_SERIA", f"seria z rekordami bez wartości {zle[:5]} — wykres z luką byłby ukrytym uzupełnieniem")
    poza = [(r["sensor_id"], r["chwila"], r["wartosc"]) for r in rek for wd in konf["wykresy"] if wd["sensor_id"] == r["sensor_id"]
            and not (wd["skala_y"][0] <= float(r["wartosc"]) / float(wd["dzielnik"]) <= wd["skala_y"][1])]
    if poza:
        raise WizError("E_POZA_SKALA", f"{len(poza)} wartości serii poza stałą osią wykresu, np. {poza[:3]} — punkt zostałby po cichu przycięty")
    sondy.zapisz_csv(rek, out / "wykres_max.csv", run_id)
    pl = przelot(src, konf, kopia, sat.n_kom)
    tyt = napisy(konf, kur, pl, p0, sat.n_kom, run_id)
    W = {"case_foam": wslpath(kopia / "case.foam"), "out": wslpath(out / "scena"), "seria_csv": wslpath(out / "wykres_max.csv"),
         "run_id": run_id, "zrodlo_run_id": konf["zrodlo"]["run_id"], "kursor_s": kur["chwila_s"],
         "legenda_kursora": f"{'chwila klatki' if 'klatka_run_id' in kur else 'kursor'} t = {_l(kur['chwila_s'] * 1e3, 3)} ms",
         "wykresy": [{**wd, "tytul": tyt[wd["id"]]} for wd in konf["wykresy"]], "os_t_ms": konf["os_t_ms"],
         "barwa_kursora": konf["barwa_kursora"], "marker": konf["marker"], "rozdzielczosc": konf["rozdzielczosc"]}
    return {"src": src, "kursor": kur, "n_kom": sat.n_kom, "p0_Pa": p0, "kopie": kop, "karta_sond": karta, "n_rekordow": len(rek),
            "przelot": pl, "scena_wejscie": W, "seria_sha256": sha256_file(out / "wykres_max.csv")}


def scena(W: dict, wej_json: Path, pvbatch: str) -> dict:
    return w1.scena(W, wej_json, pvbatch, skrypt=SCENA_REL, kody=KODY)


# ---------- podsumowanie runnera (testy liczą kryteria same) ----------
def ocena(out: Path, prz: dict) -> dict:
    s = json.loads((out / "scena" / "scena.json").read_text(encoding="utf-8"))
    rek = sondy.czytaj_csv(out / "wykres_max.csv")
    mc = {round(m["t_s"], 12): m for m in s["max_czytnik"]}
    W1 = {}
    for wd in s["wejscie"]["wykresy"]:
        rs = [r for r in rek if r["sensor_id"] == wd["sensor_id"]]
        key = "max_T_K" if wd["pole"] == "T" else "max_dp_Pa"
        e = [abs(float(r["wartosc"]) - mc[round(float(r["t_s"]), 12)][key]) for r in rs]
        W1[wd["id"]] = {"n": len(rs), "max_roznica_czytnik": max(e), "skala": wd["skala_y"][1] - wd["skala_y"][0],
                        "max_roznica_czytnik_proc_skali": 100 * max(e) / float(wd["dzielnik"]) / (wd["skala_y"][1] - wd["skala_y"][0])}
    W2 = {o["id"]: {"n_punktow": len(o["dane"]["t_ms"]), "styl_linii": o["seria"]["styl_linii"], "t_ms": o["dane"]["t_ms"]} for o in s["wykresy"]}
    W3 = {o["id"]: {"kursor_t_ms": sorted(set(o["kursor"]["t_ms"])), "klatka_t_s": prz["kursor"]["chwila_s"]} for o in s["wykresy"]}
    W5 = {o["id"]: {"osie": o["osie_widoku"], "osie_wykresu": {k: [v["min"], v["max"]] for k, v in o["osie_wykresu"].items()}} for o in s["wykresy"]}
    return {"W1": W1, "W2": W2, "W3": W3, "W5": W5, "bez_glifu": s["glify"]["bez_glifu"],
            "W7": {"sha_wykres": sha256_file(out / "scena" / "wykres.png"), "sha_drugi_zrzut": sha256_file(out / "scena" / "wykres_drugi_zrzut.png"),
                   "kopie_zgodne": all(v["oryginal"] == v["kopia"] for v in prz["kopie"].values())}}


def miedzy_zapisami(rek: list[dict], konf: dict, przedzial_s: float) -> dict:
    """Dla każdego przedziału [k·Δ; (k+1)·Δ]: maksimum serii w przedziale (zapisy gęste), większa z wartości na końcach,
    różnica i chwila maksimum. Wynik (pokazuje, ile zapis co Δ gubi), nie kryterium."""
    out = {}
    for wd in konf["wykresy"]:
        rs = sorted(((float(r["t_s"]), float(r["wartosc"])) for r in rek if r["sensor_id"] == wd["sensor_id"]))
        t, v = np.array([a for a, _ in rs]), np.array([b for _, b in rs])
        n = int(round((t[-1] - t[0]) / przedzial_s))
        w = []
        for k in range(n):
            a, b = t[0] + k * przedzial_s, t[0] + (k + 1) * przedzial_s
            m = (t >= a - 1e-12) & (t <= b + 1e-12)
            i = int(np.argmax(np.where(m, v, -np.inf)))
            konce = max(float(v[np.argmin(abs(t - a))]), float(v[np.argmin(abs(t - b))]))
            w.append({"od_s": a, "do_s": b, "max_gesty": float(v[i]), "t_max_s": float(t[i]), "max_koncow": konce,
                      "roznica": float(v[i]) - konce, "roznica_proc_skali": 100 * (float(v[i]) - konce) / float(wd["dzielnik"])
                      / (wd["skala_y"][1] - wd["skala_y"][0]), "n_zapisow": int(m.sum())})
        out[wd["sensor_id"]] = w
    return out


# ---------- przypadki błędne ----------
def _x_runner(konf: dict, root: Path, td: Path, run_id: str, root_klatek: Path | None = None) -> dict:
    out = td / "out"
    out.mkdir(parents=True, exist_ok=True)
    try:
        przygotuj(konf, root, out, run_id, root_klatek)
        wynik = {"kod": None, "warstwa": None, "komunikat": "brak odmowy"}
    except WizError as e:
        wynik = {"kod": e.kod, "warstwa": e.warstwa, "komunikat": str(e)}
    wynik["png"] = sorted(p.name for p in out.rglob("*.png"))
    return wynik


def _x_scena(prz: dict, out: Path, td: Path, nazwa: str, pvbatch: str, zmiana_W=None, zmiana_csv=None) -> dict:
    d = td / nazwa
    d.mkdir(parents=True)
    W = copy.deepcopy(prz["scena_wejscie"])
    if zmiana_csv:
        with open(out / "wykres_max.csv", encoding="utf-8", newline="") as f:
            rd = csv.reader(f, delimiter=";")
            wiersze = list(rd)
        nag = wiersze[0]
        wiersze = [wiersze[0]] + [zmiana_csv(dict(zip(nag, w)), nag) for w in wiersze[1:]]
        with open(d / "wykres_max.csv", "w", encoding="utf-8", newline="") as f:
            csv.writer(f, delimiter=";").writerows(wiersze)
        W["seria_csv"] = wslpath(d / "wykres_max.csv")
    if zmiana_W:
        zmiana_W(W)
    o = d / "scena"
    W["out"] = wslpath(o)
    r = scena(W, d / "scena_wejscie.json", pvbatch)
    return {"kod_wyjscia": r["kod_wyjscia"], "kod": r["kod"], "warstwa": "scena",
            "png": sorted(p.name for p in o.rglob("*.png")) if o.exists() else [],
            "blad_sceny": json.loads((o / "scena_blad.json").read_text(encoding="utf-8")) if (o / "scena_blad.json").exists() else None}


def _wiersz(zm: dict):
    return lambda r, nag: [zm.get(k, r[k]) for k in nag]


def _klatka_inna(konf: dict, root: Path, td: Path) -> Path:
    """Tymczasowy katalog klatek: wpis INDEX (ODEBRANY) + results.json klatki z innym biegiem źródła."""
    rid = konf["kursor"]["klatka_run_id"]
    r2 = td / "klatki"
    (r2 / rid).mkdir(parents=True)
    res = json.loads((Path(root) / rid / "results.json").read_text(encoding="utf-8"))
    res["konfiguracja"]["zrodlo"]["bieg"] = konf.get("x6_bieg_obcy", "h2_dt3")
    res["konfiguracja"]["zrodlo"]["case_rel"] = f"cfd/{res['konfiguracja']['zrodlo']['bieg']}/case"
    (r2 / rid / "results.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    (r2 / "INDEX.jsonl").write_text(json.dumps({"run_id": rid, "status": w1.status_przebiegu(root, rid)}) + "\n", encoding="utf-8")
    return r2


def przypadki_bledne(konf: dict, root: Path, out: Path, prz: dict, run_id: str, pvbatch: str) -> dict:
    X = {}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        k = copy.deepcopy(konf)
        tb = float(konf.get("x_chwila_bez_zapisu_s", 0.0015))
        k["kursor"] = {"chwila_s": tb}
        X["X1"] = {"opis": f"kursor {tb!r} s (bez zapisu), runner", **_x_runner(k, root, td / "X1", run_id)}
        X["X2"] = {"opis": f"kursor {tb!r} s wprost do sceny",
                   **_x_scena(prz, out, td, "X2", pvbatch, zmiana_W=lambda W: W.update(kursor_s=tb))}
        obcy = konf.get("x3_run_obcy", "K06.3-20261207T180745-9e0b99d2")
        X["X3"] = {"opis": f"seria z obcego przebiegu (zrodlo_run_id = {obcy}) wprost do sceny",
                   **_x_scena(prz, out, td, "X3", pvbatch, zmiana_csv=_wiersz({"zrodlo_run_id": obcy}))}
        k = copy.deepcopy(konf)
        k["zrodlo"]["run_id"] = konf.get("x4_run_niezweryfikowany", "K06.2-20261207T171348-67aaa76f")
        X["X4"] = {"opis": f"źródło niezweryfikowane {k['zrodlo']['run_id']} (status {w1.status_przebiegu(root, k['zrodlo']['run_id'])})",
                   **_x_runner(k, root, td / "X4", run_id)}
        X["X5"] = {"opis": "seria innego typu (srednia_komory, operator średniej) wprost do sceny",
                   **_x_scena(prz, out, td, "X5", pvbatch, zmiana_csv=_wiersz({"typ_obserwacji": "srednia_komory", "operator": "srednia_komory"}))}
        if "klatka_run_id" in konf["kursor"]:
            r6 = _klatka_inna(konf, root, td / "X6")
            X["X6"] = {"opis": "kursor z klatki innego źródła (bieg h2_dt3)", **_x_runner(konf, root, td / "X6", run_id, root_klatek=r6)}
        if "x7_skala_dp" in konf:
            k = copy.deepcopy(konf)
            next(w for w in k["wykresy"] if w["id"] == "dp")["skala_y"] = konf["x7_skala_dp"]
            X["X7"] = {"opis": f"oś Δp {konf['x7_skala_dp']} kPa (część serii poza osią), runner", **_x_runner(k, root, td / "X7", run_id)}
    return X


def run(runs: Path, run_id: str | None = None, konf_path: Path | None = None, prefiks: str = "WIZ-01.2", spec_rel: str = SPEC_REL) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"{prefiks}-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    kp = Path(konf_path) if konf_path else ROOT / KONF_REL
    shutil.copyfile(kp, out / "konfiguracja.json")
    konf = json.loads(kp.read_text(encoding="utf-8"))
    root = w1.runs_root()
    pvbatch = konf["pvbatch"]
    res = {"run_id": run_id, "stage": "WIZ-01", "increment": f"{prefiks} wykresy max T i max Δp(t) z kursorem", "rodzaj": "TECH (wizualizacja, niewalidowane)",
           "started": t0.isoformat(), "code_sha256": kod, "env": env_versions(), "spec": {"file": spec_rel, "sha256": sha256_file(ROOT / spec_rel)},
           "wejscia_sha256": {r: sha256_file(ROOT / r) for r in (w1.SKRYPT_REL, SCENA_REL)} | {"konfiguracja.json": sha256_file(kp)},
           "konfiguracja": konf, "operator_M14": sondy.OPERATORY[("maksimum_domeny", "openfoam_pola")], "nosnik_pola": wc.NOSNIK,
           "runs_zrodlowe": str(root), "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.wiz01_2"] + sys.argv[1:])}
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
    if r1["kod_wyjscia"] == 0 and (out / "scena" / "scena.json").exists():
        res["ocena"] = ocena(out, prz)
    if "przedzial_tabeli_s" in konf:
        res["miedzy_zapisami"] = miedzy_zapisami(sondy.czytaj_csv(out / "wykres_max.csv"), konf, float(konf["przedzial_tabeli_s"]))
    res["bledne"] = przypadki_bledne(konf, root, out, prz, run_id, pvbatch)
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file() and p.name != "results.json"}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--konfiguracja", default=None)
    ap.add_argument("--prefiks", default="WIZ-01.2", help="prefiks run_id (WIZ-01.2c: wykresy z gęstego zapisu)")
    ap.add_argument("--spec", default=SPEC_REL)
    a = ap.parse_args(argv)
    print(run(Path(a.runs), konf_path=a.konfiguracja, prefiks=a.prefiks, spec_rel=a.spec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
