"""Przebieg K04.3 — T42 Reduced Order Solver na karcie REF-PAIR: dwie komory, port wewnętrzny (M12 prawo portu), księga portu,
F06 (U(x,t) z 0D → „nieobsługiwane”), T08 dla sieci komór, regresja REF-BOX po rozbudowie zerod.py.

Uruchomienie próby:  python -X utf8 -m arcflash.k04_3 [--runs runs]
Jeden bieg 0D (osobny proces):  python -B -X utf8 -m arcflash.k04_3 bieg --run-dir KATALOG --case case.json --config JSON
Kryteria: raporty/K04_3_specyfikacja.md. Kod nie czyta wzorców (technical-oracles.json, tests/fixtures/T42_wzorzec.json).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from . import port as M12
from . import zerod
from .czas import CzasError
from .k00 import ROOT, code_hash
from .manifest import sha256_file
from .runmgr import RunManager, canonical
from .verify import bilans_komor

CASE_REL = "inputs/startowe/models/REF-PAIR/case.json"
T42_REL = "inputs/fixture_TECH/T42"
WARIANTY = {"odwrocona": f"{T42_REL}/case_odwrocona.json", "dlawienie": f"{T42_REL}/case_dlawienie.json"}
CIEPLO_REL = f"{T42_REL}/case_cieplo.json"
SPEC_REL = "raporty/K04_3_specyfikacja.md"
K042_REF = "runs/K04.2-20261207T081719-99e19082"          # zapisany przebieg K04.2 (regresja REF-BOX)
CONFIG = {"model": "arcflash.k04_3 bieg: siec_z_karty_pary → rozwiaz_siec (M09) z prawem portu M12", "okno_s": [0.0, 1.0],
          "dt_wyj_s": 1e-3, "metoda": "RK45", "rtol": 1e-10}
MPI = {"mpi": "brak", "procesy": 1}
LIMIT_P, LIMIT_M, LIMIT_E, LIMIT_T = 0.02, 0.005, 0.02, 0.005     # Katalog T42 (p, masa, energia); K7 — moje kryterium
POLA_3D = (".vtu", ".vtk", ".vtp", ".pvd", ".pvtu", ".foam", ".frd", ".xdmf", ".h5", ".hdf5")
XYZ = [0.05, 0.05, 0.05]
ZADANIA_F06 = {"U_punkt": ("U", "punkt", "komora_1", XYZ), "U_srednia": ("U", "srednia_komory", "komora_1", None),
               "p_punkt": ("p_abs_Pa", "punkt", "komora_1", XYZ), "p_srednia_komora_1": ("p_abs_Pa", "srednia_komory", "komora_1", None),
               "T_srednia_komora_2": ("T_K", "srednia_komory", "komora_2", None)}


def image() -> dict:
    from .k04_2 import image as im
    return im()


# ======================= jeden bieg 0D (proces potomny) =======================
def bieg(run_dir: Path, case_path: Path, cfg: dict) -> None:
    out = Path(run_dir) / "0D"
    out.mkdir(exist_ok=True)
    reg, porty, meta = zerod.siec_z_karty_pary(case_path)
    w = zerod.rozwiaz_siec(reg, porty, {}, cfg["okno_s"], cfg["dt_wyj_s"], rtol=cfg["rtol"], metoda=cfg["metoda"])
    for rid, r in w["regiony"].items():
        zerod.zapisz_serie(r, out / f"serie_{rid}.csv")
    for pid, k in w["porty"].items():
        zerod.zapisz_ksiege(k, out / f"ksiega_{pid}.csv")
    obs = {k: zerod.obserwacja(w, *v) for k, v in ZADANIA_F06.items()}
    (out / "obserwacje.json").write_text(json.dumps(obs, indent=1, ensure_ascii=False), encoding="utf-8")
    R = {rid: {"nosnik": r["nosnik"], "typ": r["typ"], "region": r["region"], "p0_Pa": float(r["p_abs_Pa"][0]),
               "T0_K": float(r["T_K"][0]), "m0_kg": float(r["m_kg"][0]), "p_k_Pa": float(r["p_abs_Pa"][-1]), "T_k_K": float(r["T_K"][-1]),
               "m_k_kg": float(r["m_kg"][-1]), "U_k_J": float(r["U_J"][-1])} for rid, r in w["regiony"].items()}
    P = {pid: {"port": k["port"], "prawo": k["prawo"], "mdot_0_kg_s": float(k["mdot_kg_s"][0]), "mdot_k_kg_s": float(k["mdot_kg_s"][-1]),
               "M_kum_kg": float(k["M_kum_kg"][-1]), "H_kum_J": float(k["H_kum_J"][-1]), "rezimy": dict(Counter(k["rezim"])),
               "kierunki": dict(Counter(k["kierunek"])),
               "t_wyrownania_s": next((float(t) for t, x in zip(k["t_s"], k["rezim"]) if x == "zero"), None)}
         for pid, k in w["porty"].items()}
    wy = {"typ": w["typ"], "regiony": R, "porty": P, "solver": w["solver"], "karta": meta, "konfiguracja": cfg,
          "obserwacje": {k: {x: v.get(x) for x in ("status", "kod", "typ", "nosnik", "zadanie")} for k, v in obs.items()}}
    (out / "wyniki0D.json").write_text(json.dumps(wy, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


# ======================= bieg 0D pod RunManagerem (proces rodzica) =======================
def bieg_0d(root: Path, nazwa: str, case_path: Path, cfg: dict) -> dict:
    mgr = RunManager(root)
    run = mgr.start(nazwa, {Path(case_path).name: Path(case_path)}, cfg, extra={"obraz": image(), "mpi": MPI})
    (run.dir / "0D").mkdir()
    pr = subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "arcflash.k04_3", "bieg", "--run-dir", str(run.dir),
                         "--case", str(case_path), "--config", json.dumps(cfg)],
                        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=600)
    wp = run.dir / "0D" / "wyniki0D.json"
    w = json.loads(wp.read_text(encoding="utf-8")) if (pr.returncode == 0 and wp.exists()) else {}
    w["kod_wyjscia"] = pr.returncode
    run.write_artifact("wyniki.json", canonical(w))
    run.write_artifact("proces.txt", f"kod wyjścia {pr.returncode}\n--- stdout\n{pr.stdout[-2000:]}\n--- stderr\n{pr.stderr[-2000:]}\n".encode())
    run.adopt_tree("0D")
    if pr.returncode == 0:
        run.complete({"nazwa": nazwa, "p_k_Pa": {k: v["p_k_Pa"] for k, v in w["regiony"].items()}})
    return {"run_id": run.run_id, "dir": run.dir, "kod_wyjscia": pr.returncode, "stderr": pr.stderr[-600:]}


# ======================= porównania ze wzorem z wejść karty =======================
def _por(wielkosc, wartosc, wzor, opis, jedn, limit, nosnik, run_id, zrodlo) -> dict:
    e = abs(wartosc - wzor) / abs(wzor)
    return {"wielkosc": wielkosc, "wartosc": wartosc, "wzor": wzor, "opis_wzoru": opis, "jednostka": jedn, "e": e, "limit": limit,
            "ok": e <= limit, "nosnik": nosnik, "typ": zerod.TYP, "run_id": run_id, "zrodlo": zrodlo}


def wzor_karty(case_path: Path) -> dict:
    """Stan równowagi z wejść karty: p_f = Σp_iV_i/ΣV_i; dawca (wyższe p₀) rozpręża się izentropowo; odbiorca z zachowania masy."""
    d = json.loads(Path(case_path).read_text(encoding="utf-8"))
    V, p, T = d["volumes_m3"], d["p_abs_Pa"], d["initial_T_K"]
    g, R = d["gamma"], d["R_J_kgK"]
    pf = (p[0] * V[0] + p[1] * V[1]) / (V[0] + V[1])
    i = 0 if p[0] > p[1] else 1
    j = 1 - i
    m0 = [p[k] * V[k] / (R * T[k]) for k in (0, 1)]
    Tdf = T[i] * (pf / p[i]) ** ((g - 1) / g)
    mdf = pf * V[i] / (R * Tdf)
    Tof = pf * V[j] / (R * (sum(m0) - mdf))
    Tf = [0.0, 0.0]
    Tf[i], Tf[j] = Tdf, Tof
    return {"p_f_Pa": pf, "T_f_K": Tf, "m_tot_kg": sum(m0), "dawca": f"komora_{i + 1}", "H_transport_J": (p[i] - pf) * V[i] / (g - 1)}


def porownania(w: dict, case_path: Path, run_id: str) -> list[dict]:
    wz = wzor_karty(case_path)
    out = []
    for n, rid in enumerate(("komora_1", "komora_2")):
        r = w["regiony"][rid]
        out.append(_por(f"p_k_Pa {rid}", r["p_k_Pa"], wz["p_f_Pa"], "(p₁V₁ + p₂V₂)/(V₁ + V₂)", "Pa", LIMIT_P, r["nosnik"], run_id, "M09 rozwiaz_siec"))
    for n, rid in enumerate(("komora_1", "komora_2")):
        r = w["regiony"][rid]
        opis = "T₀·(p_f/p₀)^((γ−1)/γ) — dawca izentropowo" if rid == wz["dawca"] else "p_f·V/(R·(m_całk − m_dawcy,f)) — odbiorca z masy"
        out.append(_por(f"T_k_K {rid}", r["T_k_K"], wz["T_f_K"][n], opis, "K", LIMIT_T, r["nosnik"], run_id, "M09 rozwiaz_siec (K7, moje)"))
    m_k = sum(r["m_k_kg"] for r in w["regiony"].values())
    out.append(_por("m_calk_kg (domena)", m_k, wz["m_tot_kg"], "Σ p₀V/(RT₀)", "kg", LIMIT_M, "domena:komora_1+komora_2", run_id, "M09 rozwiaz_siec"))
    return out


def _pliki_bieg(b: dict) -> tuple[dict, list[Path]]:
    d = b["dir"] / "0D"
    return {rid: d / f"serie_{rid}.csv" for rid in ("komora_1", "komora_2")}, sorted(d.glob("ksiega_*.csv"))


# ======================= przypadki błędne (D2–D6) =======================
class _Licznik:
    def __init__(self, f):
        self.f, self.n = f, 0

    def __call__(self, *a, **k):
        self.n += 1
        return self.f(*a, **k)


def _probuj(fn) -> dict:
    try:
        return {"odmowa": False, "wynik": fn()}
    except (zerod.ZeroDError, M12.PortError, CzasError) as e:
        return {"odmowa": True, "kod": e.kod, "komunikat": str(e)}
    except Exception as e:  # nieoczekiwany wyjątek: zapis z osobnym kodem, ocenia test kryterium
        return {"odmowa": True, "kod": f"WYJATEK_{type(e).__name__}", "komunikat": str(e)}


def przypadki_bledne(case_path: Path) -> dict:
    reg, porty, _ = zerod.siec_z_karty_pary(case_path)
    P = M12.Port
    run = lambda pp: float(zerod.rozwiaz_siec(reg, pp, {}, [0.0, 1.0], 1e-3)["regiony"]["komora_1"]["p_abs_Pa"][-1])
    licz = _Licznik(M12.wydatek)
    org, M12.wydatek = M12.wydatek, licz
    try:
        D = {"D2": _probuj(lambda: run([P("port_12", "komora_1", "komora_2", 1.2, 0.001)])),
             "D3": _probuj(lambda: run([P("port_12", "komora_1", "komora_2", 0.8, 0.0)])),
             "D4": _probuj(lambda: run([P("port_12", "komora_1", "komora_3", 0.8, 0.001)])),
             "D5": _probuj(lambda: run([porty[0], porty[0]])),
             "D6": _probuj(lambda: zerod.siec_z_karty_pary(ROOT / CIEPLO_REL) and "przyjęta")}
    finally:
        M12.wydatek = org
    for d in D.values():
        if not d["odmowa"]:
            d["wynik"] = str(d["wynik"])
    return D | {"wywolania_prawa_portu": licz.n}


# ======================= prawo portu (L1–L7) =======================
def prawo_portu() -> dict:
    g, R, A = 1.4, 287.0, 0.001
    w = lambda pa, Ta, pb, Tb, Cd=1.0: M12.wydatek(pa, Ta, pb, Tb, Cd, A, g, R)
    ps = M12.pi_kryt(g)
    L = {"pi_kryt": ps,
         "L1": {"zadanie": "120 kPa, 300 K → 50 kPa, Cd = 1, A = 0,001 m²", **w(120e3, 300.0, 50e3, 300.0)},
         "L2": {"p_odb_50kPa": w(120e3, 300.0, 50e3, 300.0)["mdot"], "p_odb_20kPa": w(120e3, 300.0, 20e3, 300.0)["mdot"]},
         "L3": {"zadanie": "100,1 → 100 kPa, 300 K, Cd = 1", **w(100.1e3, 300.0, 100e3, 300.0),
                "nieściśliwy_kg_s": A * math.sqrt(2.0 * 100.1e3 / (R * 300.0) * 100.0)},
         "L4": w(110e3, 300.0, 110e3, 300.0),
         "L5": {"a_do_b": w(120e3, 300.0, 100e3, 350.0), "b_do_a": w(100e3, 350.0, 120e3, 300.0), "T_dawcy_K": 300.0},
         "L6": {"przed": w(120e3, 300.0, 120e3 * ps * (1 + 1e-12), 300.0)["mdot"], "po": w(120e3, 300.0, 120e3 * ps * (1 - 1e-12), 300.0)["mdot"]},
         "L7": {"Cd_0_5": w(120e3, 300.0, 100e3, 300.0, 0.5)["mdot"], "Cd_1": w(120e3, 300.0, 100e3, 300.0, 1.0)["mdot"]},
         "prawo": M12.PRAWO}
    L["L7"]["stosunek"] = L["L7"]["Cd_0_5"] / L["L7"]["Cd_1"]
    L["L3"]["stosunek"] = L["L3"]["mdot"] / L["L3"]["nieściśliwy_kg_s"]
    return L


# ======================= T08: warianty błędne bilansu (kopie plików, TECH) =======================
def _edytuj(src: Path, dst: Path, fn) -> None:
    lines = src.read_text(encoding="utf-8").splitlines()
    hi = 1 if lines[0].startswith("#") else 0
    head = lines[hi].split(",")
    out = lines[:hi + 1]
    for ln in lines[hi + 1:]:
        row = {h: (v if h in ("kierunek", "rezim") else float(v)) for h, v in zip(head, ln.split(","))}
        fn(row)
        out.append(",".join(row[h] if isinstance(row[h], str) else repr(row[h]) for h in head))
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")


def _koncowy(serie: dict, ksiegi: list[Path], case: Path) -> dict:
    """Bilans tylko stanu końcowego (pierwsza i ostatnia chwila), żeby pokazać, czego nie widzi."""
    tmp = {}
    for rid, p in serie.items():
        lines = p.read_text(encoding="utf-8").splitlines()
        tmp[rid] = p.with_name(p.stem + "_koniec.csv")
        tmp[rid].write_text("\n".join(lines[:3] + lines[-1:]) + "\n", encoding="utf-8")
    ks = []
    for k in ksiegi:
        lines = k.read_text(encoding="utf-8").splitlines()
        meta, c = lines[:2], lines[2:]
        # trapez na dwóch chwilach zastępuje całkę — dlatego ∫ z księgi podajemy jako skumulowane kolumny M_kum/H_kum
        head = lines[1].split(",")
        last = dict(zip(head, c[-1].split(",")))
        first = dict(zip(head, c[0].split(",")))
        dtk = float(last["t_s"]) - float(first["t_s"])
        f2 = {**last, "mdot_kg_s": repr(2 * float(last["M_kum_kg"]) / dtk), "Hdot_W": repr(2 * float(last["H_kum_J"]) / dtk)}
        f1 = {**first, "mdot_kg_s": "0.0", "Hdot_W": "0.0"}
        kp = k.with_name(k.stem + "_koniec.csv")
        kp.write_text("\n".join(meta + [",".join(f1[h] for h in head), ",".join(f2[h] for h in head)]) + "\n", encoding="utf-8")
        ks.append(kp)
    b = bilans_komor(tmp, ks, case)
    return {"status": b["status"], "kod": b["kod"], "powod": b["powod"]}


def warianty_T08(out: Path, A: dict, case: Path) -> dict:
    serie, ksiegi = _pliki_bieg(A)
    k = ksiegi[0]
    cp_cv = 1.4

    def garb(r):
        if abs(r["t_s"] - 0.05) < 1e-9:
            r["p_abs_Pa"] += 500.0

    def podwojny(r):
        r["mdot_kg_s"] *= 2.0

    def wyciek(r):
        if r["t_s"] > 0.5 + 1e-12:
            r["T_K"] *= 1.01

    def cv_zamiast_cp(r):
        r["Hdot_W"] /= cp_cv

    W = {"X1": ("garb p₁ +500 Pa w t = 0,05 s, stan końcowy poprawny", "komora_1", garb, "E_BILANS"),
         "X2": ("księga: ṁ × 2 (podwójny strumień)", "ksiega", podwojny, "E_BILANS_MASY"),
         "X3": ("T₁ +1% w drugiej połowie przy tym samym p (masa −1%)", "komora_1", wyciek, "E_BILANS_MASY"),
         "X4": ("księga: Ḣ = ṁ·c_v·T (energia wewnętrzna zamiast entalpii)", "ksiega", cv_zamiast_cp, "E_BILANS"),
         "X5": ("księga portu zapisana dwa razy", "duplikat", None, "E_PORT_DUPLIKAT")}
    res = {}
    for x, (opis, cel, fn, kod) in W.items():
        d = out / x
        d.mkdir(parents=True, exist_ok=True)
        s2 = {}
        for rid, p in serie.items():
            s2[rid] = d / p.name
            if cel == rid:
                _edytuj(p, s2[rid], fn)
            else:
                shutil.copyfile(p, s2[rid])
        k2 = [d / k.name]
        if cel == "ksiega":
            _edytuj(k, k2[0], fn)
        else:
            shutil.copyfile(k, k2[0])
        if cel == "duplikat":
            shutil.copyfile(k, d / (k.stem + "_kopia.csv"))
            k2.append(d / (k.stem + "_kopia.csv"))
        b = bilans_komor(s2, k2, case)
        res[x] = {"opis": opis, "pliki": [p.relative_to(out.parent).as_posix() for p in list(s2.values()) + k2], "oczekiwany_kod": kod,
                  "techniczny": True, "T08": {y: b.get(y) for y in ("status", "kod", "powod")},
                  "max_rm": {r: v["max_rm"] for r, v in b.get("regiony", {}).items()}, "max_re": {r: v["max_re"] for r, v in b.get("regiony", {}).items()},
                  "T08_koncowy": _koncowy(s2, k2[:1], case) if x == "X1" else None}
    return res


# ======================= regresja REF-BOX (K04.2) po rozbudowie zerod.py =======================
def regresja_ref_box(root: Path) -> dict:
    from . import k04_2
    ref_dir = ROOT / K042_REF
    b = k04_2.bieg_0d(root, "REF-BOX-0D-regresja", ROOT / k04_2.CASE_REL, ROOT / k04_2.POWER_REL, k04_2.CONFIG)
    out = {"run_id": b["run_id"], "kod_wyjscia": b["kod_wyjscia"], "zapisany_przebieg": K042_REF}
    if not (ref_dir / "results.json").exists():
        return out | {"dostepny": False}
    gid = json.loads((ref_dir / "results.json").read_text(encoding="utf-8"))["glowny"]["run_id"]
    ref = ref_dir / "biegi" / gid / "0D" / "serie_gaz.csv"
    a, r = zerod.wczytaj_serie(b["dir"] / "0D" / "serie_gaz.csv"), zerod.wczytaj_serie(ref)
    return out | {"dostepny": True, "seria_zapisana": f"{K042_REF}/biegi/{gid}/0D/serie_gaz.csv", "n": int(a["t_s"].size),
                  "max_dp_Pa": float(np.max(np.abs(a["p_abs_Pa"] - r["p_abs_Pa"]))), "max_dT_K": float(np.max(np.abs(a["T_K"] - r["T_K"]))),
                  "p_k_Pa": float(a["p_abs_Pa"][-1]), "sha_nowa": sha256_file(b["dir"] / "0D" / "serie_gaz.csv"), "sha_zapisana": sha256_file(ref)}


def skan_pol_3d(d: Path) -> list[str]:
    return sorted(p.relative_to(d).as_posix() for p in Path(d).rglob("*") if p.is_file() and (p.suffix.lower() in POLA_3D or p.name == "U"))


# ======================= przebieg odbiorowy =======================
def _wariant(root: Path, nazwa: str, case: Path) -> dict:
    b = bieg_0d(root, f"REF-PAIR-TECH-{nazwa}", case, CONFIG)
    w = json.loads((b["dir"] / "wyniki.json").read_text(encoding="utf-8"))
    s, k = _pliki_bieg(b)
    bl = bilans_komor(s, k, case) if b["kod_wyjscia"] == 0 else {"status": "FAIL", "kod": "E_SOLVER", "powod": b["stderr"]}
    return {"run_id": b["run_id"], "kod_wyjscia": b["kod_wyjscia"], "wyniki": w, "karta": case.relative_to(ROOT).as_posix(),
            "porownania": porownania(w, case, b["run_id"]) if b["kod_wyjscia"] == 0 else [],
            "bilans": {x: bl.get(x) for x in ("status", "kod", "powod", "domena", "regiony")},
            "ksiega": f"biegi/{b['run_id']}/0D/ksiega_port_12.csv"}


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K04.3-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=False)
    case = ROOT / CASE_REL
    wej = {r: sha256_file(ROOT / r) for r in [CASE_REL, CIEPLO_REL] + list(WARIANTY.values())}
    root = out / "biegi"

    A = bieg_0d(root, "REF-PAIR-0D", case, CONFIG)
    wA = json.loads((A["dir"] / "wyniki.json").read_text(encoding="utf-8"))
    sA, kA = _pliki_bieg(A)
    bA = bilans_komor(sA, kA, case) if A["kod_wyjscia"] == 0 else {"status": "FAIL", "kod": "E_SOLVER", "powod": A["stderr"]}
    warianty = {n: _wariant(root, n, ROOT / c) for n, c in WARIANTY.items()}
    reg_box = regresja_ref_box(root)

    res = {"run_id": run_id, "stage": "K04", "increment": "K04.3 T42 Reduced Order Solver na REF-PAIR (port M12, F06, T08 sieci)",
           "rodzaj": "TECH", "started": t0.isoformat(), "code_sha256": code_hash(), "env": image()["env"],
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)}, "wejscia_sha256": wej,
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k04_3"] + sys.argv[1:]),
           "glowny": {"run_id": A["run_id"], "kod_wyjscia": A["kod_wyjscia"], "wyniki": wA,
                      "porownania": porownania(wA, case, A["run_id"]) if A["kod_wyjscia"] == 0 else [],
                      "serie": {rid: f"biegi/{A['run_id']}/0D/serie_{rid}.csv" for rid in ("komora_1", "komora_2")},
                      "ksiega": f"biegi/{A['run_id']}/0D/ksiega_port_12.csv", "obserwacje": f"biegi/{A['run_id']}/0D/obserwacje.json",
                      "przebieg_ok": RunManager(root).verify(A["run_id"])["ok"]},
           "bilans": bA, "warianty": warianty, "prawo_portu": prawo_portu(),
           "T08_warianty": warianty_T08(out / "T08_warianty", A, case),
           "N": {"N1": {"metoda": "port zamknięty: p₁ bez zmian", "p_k_Pa": float(wA["regiony"]["komora_1"]["p0_Pa"])},
                 "N2": {"metoda": "komory izotermiczne: T₁ = T₀", "T_k_K": float(wA["regiony"]["komora_1"]["T0_K"])}},
           "D": przypadki_bledne(case), "regresja_REF_BOX": reg_box,
           "zakres": "V1/V2 0D, port o stałym przekroju otwarty w t = 0. Przebieg przejściowy bez wzorca (karta). Klapa, zawias, "
                     "iteracja M11↔M12 → K09; T10 (Cd = 1) i T31 (CFD) — późniejsze etapy; pola CFD → K05/K06."}
    res["pola_3D"] = {"pliki": skan_pol_3d(out), "liczba": len(skan_pol_3d(out))}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    try:
        _plot(out, A, warianty, bA, wA)
    except Exception as e:  # wykres nie może wywrócić przebiegu — brak obrazu wykrywa test
        (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    return out


def _plot(out, A, warianty, bA, wA):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = {rid: zerod.wczytaj_serie(A["dir"] / "0D" / f"serie_{rid}.csv") for rid in ("komora_1", "komora_2")}
    k = zerod.wczytaj_ksiege(A["dir"] / "0D" / "ksiega_port_12.csv")
    wz = wzor_karty(ROOT / CASE_REL)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    lim = 300
    x = ax[0, 0]
    for rid, c in (("komora_1", "C3"), ("komora_2", "C0")):
        m = s[rid]["t_s"] * 1e3 <= lim
        x.plot(s[rid]["t_s"][m] * 1e3, s[rid]["p_abs_Pa"][m] / 1e3, c, lw=2.2, label=f"M09 0D {rid} (średnia komory)")
    x.axhline(wz["p_f_Pa"] / 1e3, color="k", ls="--", lw=1, label="równowaga z karty: (p₁V₁+p₂V₂)/(V₁+V₂) = 110 kPa")
    pk = [wA["regiony"][r]["p_k_Pa"] for r in ("komora_1", "komora_2")]
    x.text(150, 116, f"p(1 s): {pk[0]:.3f} / {pk[1]:.3f} Pa abs", fontsize=9)
    x.set(xlabel="t [ms]", ylabel="p_abs [kPa]", title="REF-PAIR: ciśnienia komór. Przebieg = model (karta nie podaje wzorca przebiegu)")
    x.legend(fontsize=8, loc="lower right")
    x.grid(alpha=0.3)
    x = ax[0, 1]
    for n, (rid, c) in enumerate((("komora_1", "C3"), ("komora_2", "C0"))):
        m = s[rid]["t_s"] * 1e3 <= lim
        x.plot(s[rid]["t_s"][m] * 1e3, s[rid]["T_K"][m], c, lw=2.2, label=f"{rid}: T(1 s) = {s[rid]['T_K'][-1]:.4f} K")
        x.axhline(wz["T_f_K"][n], color=c, ls=":", lw=1.2)
    x.set(xlabel="t [ms]", ylabel="T [K]", title="Temperatury komór; linie kropkowane: dawca izentropowo, odbiorca z masy (K7)")
    x.legend(fontsize=8)
    x.grid(alpha=0.3)
    x = ax[1, 0]
    m = k["t_s"] * 1e3 <= lim
    x.plot(k["t_s"][m] * 1e3, k["mdot_kg_s"][m], "C2", lw=2.2, label="REF-PAIR: ṁ port_12 (> 0: komora_1→komora_2)")
    for n, c in (("odwrocona", "C1"), ("dlawienie", "C4")):
        kv = zerod.wczytaj_ksiege(out / warianty[n]["ksiega"])
        mm = kv["t_s"] * 1e3 <= lim
        x.plot(kv["t_s"][mm] * 1e3, kv["mdot_kg_s"][mm], c, lw=1.5, label=f"TECH {n}")
        kr = [i for i, r in enumerate(kv["rezim"]) if r == "krytyczny"]
        if kr:
            x.axvspan(0, kv["t_s"][kr[-1]] * 1e3, color=c, alpha=0.12, label=f"{n}: reżim krytyczny (dławienie)")
    x.axhline(0, color="k", lw=0.8)
    x.set(xlabel="t [ms]", ylabel="ṁ [kg/s]", title=f"Księga portu ({M12.PRAWO['id']} v{M12.PRAWO['wersja']}, Cd·A = 0,8·0,001 m²)")
    x.legend(fontsize=7)
    x.grid(alpha=0.3)
    x = ax[1, 1]
    x.axis("off")
    d = bA.get("domena", {})
    ob = wA["obserwacje"]
    txt = (f"T08 sieci (verify.bilans_komor): {bA['status']}\n{bA['powod']}\n"
           f"domena: max rₘ {d.get('max_rm', float('nan')):.1e}, max rₑ {d.get('max_re', float('nan')):.1e},\n"
           f"suma portów wewnętrznych {d.get('suma_portow_wewnetrznych_kg', float('nan')):.1e} kg\n"
           f"transport: {k['M_kum_kg'][-1]:.6f} kg, {k['H_kum_J'][-1]:.2f} J\n\n"
           f"F06 żądania z 0D:\n" + "".join(f"  {n}: {v['status']}\n" for n, v in ob.items()) +
           f"pola 3D w przebiegu: {len(skan_pol_3d(out))}\n\nrun_id: {A['run_id']}\ntyp: srednia_komory; SciPy solve_ivp RK45")
    x.text(0.0, 0.98, txt, va="top", fontsize=8.5, family="monospace")
    fig.tight_layout()
    fig.savefig(out / "K04_3_przebieg.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("bieg")
    b.add_argument("--run-dir", required=True)
    b.add_argument("--case", required=True)
    b.add_argument("--config", required=True)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    if a.cmd == "bieg":
        bieg(Path(a.run_dir), Path(a.case), json.loads(a.config))
    else:
        print(run(Path(a.runs)))


if __name__ == "__main__":
    main()
