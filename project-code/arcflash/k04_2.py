"""Przebieg K04.2 — gałąź 0D na REF-BOX: T07 Zamknięty gaz, T54 (V1, część 0D), T08 Bilans przez cały bieg; powtórka T19 i T18.

Uruchomienie próby:  python -X utf8 -m arcflash.k04_2 [--runs runs]
Jeden bieg 0D (osobny proces, wywoływany przez próbę):
    python -B -X utf8 -m arcflash.k04_2 bieg --run-dir KATALOG --case case.json --config JSON
Kryteria: raporty/K04_2_specyfikacja.md. Kod nie czyta wzorców (technical-oracles.json, tests/fixtures/T07_T08_T54_wzorzec.json).
Wstrzyknięcia błędów TECH (kp_pominiety, nan_w_zrodle) istnieją tylko w tym runnerze, nie w modułach M07–M09.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import bc, energia, luk, zerod
from .czas import CzasError
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file
from .power import energy_J, load_power_csv
from .repro import compare
from .runmgr import RunManager, canonical
from .verify import bilans_przebiegu, verdict

CASE_REL = "inputs/startowe/models/REF-BOX/case.json"
POWER_REL = "inputs/startowe/models/REF-BOX/power.csv"
ZERO_REL = "inputs/fixture_TECH/T07/P_zero_1s.csv"
T40 = ROOT / "inputs" / "fixture_TECH" / "T40"
SPEC_REL = "raporty/K04_2_specyfikacja.md"
CONFIG = {"model": "arcflash.k04_2 bieg: M07 replay_karta → M08 rozdziel → M09 rozwiaz → M06 stan_gazu", "zrodlo": "karta",
          "okno_s": [0.0, 0.1], "dt_wyj_s": 1e-3, "metoda": "RK45", "rtol": 1e-10, "wstrzykniecie": None}
CONFIG_BEZ = {**CONFIG, "zrodlo": "brak", "okno_s": [0.0, 1.0]}
MPI = {"mpi": "brak", "procesy": 1}
LIMIT_E = LIMIT_P = 0.005           # Katalog T54: M07/M08 energia ±0,5%; M09 wobec wzoru ≤0,5%; T07 0D ≤0,5%
STALOSC_TOL = {"p_Pa": 1.0, "T_K": 0.003}   # spec P4: 0,5% skali przypadku wymuszonego (200 Pa, 0,6 K)


def image() -> dict:
    import scipy
    return {"env": env_versions() | {"scipy": scipy.__version__},
            "requirements_lock_sha256": sha256_file(ROOT / "requirements-lock.txt"), "code_sha256": code_hash(),
            "python_exe": sys.executable}


# ======================= jeden bieg 0D (proces potomny) =======================
class _NanZrodlo:
    """TECH: źródło zwraca NaN od t > t_nan (awaria numeryczna solvera, T18 U8)."""

    def __init__(self, z, t_nan):
        self.z, self.t_nan, self.dziedzina_s = z, t_nan, z.dziedzina_s

    def __call__(self, t):
        return math.nan if t > self.t_nan else self.z(t)


def _csv(path: Path, head: list[str], cols: list) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(",".join(head) + "\n")
        for row in zip(*cols):
            f.write(",".join(repr(float(x)) for x in row) + "\n")


def _trapz(t, q) -> float:
    t, q = np.asarray(t, float), np.asarray(q, float)
    return float(np.sum(0.5 * (q[1:] + q[:-1]) * np.diff(t)))


def bieg(run_dir: Path, case_path: Path, cfg: dict) -> None:
    out = Path(run_dir) / "0D"
    out.mkdir(exist_ok=True)
    card = json.loads(Path(case_path).read_text(encoding="utf-8"))
    reg = zerod.region_z_karty(case_path)
    m07_info, rejestr = None, {"zrodlo": "brak"}
    if cfg["zrodlo"] == "karta":
        m07 = luk.replay_karta(case_path)
        luk.zapisz(m07, out, "REF-BOX")
        m07_info = {k: m07[k] for k in ("schemat", "tryb", "rodzaj_wejscia", "port", "E_J", "status_E", "okno_s", "jakosc", "uzycie")}
        m08 = energia.rozdziel(m07, (card.get("source") or {}).get("kp"), reg.id,
                               f"{card.get('case_id')}/case.json: source.kp (start M01)")
        rejestr = m08["rejestr"]
        zr = m08["zrodlo"]
        if cfg.get("wstrzykniecie") == "kp_pominiety":          # TECH: błąd połączenia M08→M09 (do solvera trafia P, nie Q̇gaz)
            zr = energia.Zrodlo(m08["t_s"], m08["P_luk_W"], reg.id)
        elif cfg.get("wstrzykniecie") == "nan_w_zrodle":
            zr = _NanZrodlo(zr, 0.05)
        _csv(out / "zrodlo_gaz.csv", ["t_s", "P_luk_W", "Q_gaz_W"], [m08["t_s"], m08["P_luk_W"], m08["Q_gaz_W"]])
        (out / "rejestr_energii.json").write_text(json.dumps(rejestr, indent=2, ensure_ascii=False), encoding="utf-8")
        t_w, straty = m08["t_s"], m08["P_luk_W"] - m08["Q_gaz_W"]
    else:
        zr, t_w = None, np.array(cfg["okno_s"], float)
        straty = np.zeros(2)
    w = zerod.rozwiaz(reg, zr, cfg["okno_s"], cfg["dt_wyj_s"], rtol=cfg["rtol"], metoda=cfg["metoda"])
    zerod.zapisz_serie(w, out / "serie_gaz.csv")
    _csv(out / "wymiany.csv", ["t_s", "nie_do_gazu_kp_W", "sciany_W"], [t_w, straty, np.zeros_like(t_w)])

    # M06: zestawienie ciśnień w każdej chwili wyjścia (p_rise, p_gauge, Δp_wall panelu)
    baza = bc.z_karty_przypadku(case_path)
    rows = []
    for t, p in zip(w["t_s"], w["p_abs_Pa"]):
        st = bc.stan_gazu(baza, p, t, f"M09 {Path(run_dir).name}")
        rows.append((t, st.p_abs_regionu("gaz"), st.p_rise("gaz"), st.p_gauge("gaz"), st.dp_wall("panel_x_max")))
    _csv(out / "cisnienia_panel.csv", ["t_s", "p_abs_Pa", "p_rise_Pa", "p_gauge_Pa", "dp_wall_panel_x_max_Pa"],
         list(zip(*rows)))
    zest = bc.stan_gazu(baza, w["p_abs_Pa"][-1], w["t_s"][-1], f"M09 {Path(run_dir).name}").zestawienie()

    dp = w["p_abs_Pa"] - w["p_abs_Pa"][0]
    met = {"pik_dp_Pa": float(np.max(dp)), "impuls_dp_Pas": _trapz(w["t_s"], np.maximum(dp, 0.0)), "p_k_Pa": float(w["p_abs_Pa"][-1]),
           "T_k_K": float(w["T_K"][-1]), "m_k_kg": float(w["m_kg"][-1]),
           "E_luk_J": float(rejestr.get("E_luk_J", 0.0)), "Q_gaz_J": float(rejestr.get("Q_gaz_J", 0.0))}
    (out / "metryki.json").write_bytes(canonical(met))
    r = w["region"]
    wy = {"p0_Pa": r["p0_abs_Pa"], "p_k_Pa": met["p_k_Pa"], "V_m3": r["V_m3"], "gamma": r["gamma"], "T0_K": r["T0_K"],
          "T_k_K": met["T_k_K"], "m0_kg": float(w["m_kg"][0]), "m_k_kg": met["m_k_kg"], "typ": w["typ"], "nosnik": w["nosnik"],
          "region": r, "solver": w["solver"], "metryki": met, "rejestr_energii": rejestr, "m07": m07_info,
          "zestawienie_bc_koniec": zest, "konfiguracja": cfg}
    (out / "wyniki0D.json").write_text(json.dumps(wy, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


# ======================= bieg 0D pod RunManagerem (proces rodzica) =======================
def bieg_0d(root: Path, nazwa: str, case_path: Path, power_path: Path, cfg: dict) -> dict:
    mgr = RunManager(root)
    run = mgr.start(nazwa, {Path(case_path).name: Path(case_path), Path(power_path).name: Path(power_path)}, cfg,
                    extra={"obraz": image(), "mpi": MPI})
    (run.dir / "0D").mkdir()
    pr = subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "arcflash.k04_2", "bieg", "--run-dir", str(run.dir),
                         "--case", str(case_path), "--config", json.dumps(cfg)],
                        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=600)
    wp = run.dir / "0D" / "wyniki0D.json"
    w = json.loads(wp.read_text(encoding="utf-8")) if (pr.returncode == 0 and wp.exists()) else {}
    w["kod_wyjscia"] = pr.returncode
    run.write_artifact("wyniki.json", canonical(w))
    if (run.dir / "0D" / "wymiany.csv").exists():
        run.write_artifact("wymiany.csv", (run.dir / "0D" / "wymiany.csv").read_bytes())
    run.write_artifact("proces.txt", f"kod wyjścia {pr.returncode}\n--- stdout\n{pr.stdout[-2000:]}\n--- stderr\n{pr.stderr[-2000:]}\n".encode())
    run.adopt_tree("0D")
    if pr.returncode == 0:
        run.complete({"metryki": w.get("metryki"), "nazwa": nazwa})
    return {"run_id": run.run_id, "dir": run.dir, "kod_wyjscia": pr.returncode, "stderr": pr.stderr[-600:]}


# ======================= przypadki błędne M08/M09 (D1–D5) =======================
def _probuj(fn) -> dict:
    try:
        return {"odmowa": False, "wynik": fn()}
    except (CzasError, zerod.ZeroDError) as e:
        return {"odmowa": True, "kod": e.kod, "komunikat": str(e)}
    except Exception as e:  # nieoczekiwany wyjątek: zapis z osobnym kodem, ocenia test kryterium
        return {"odmowa": True, "kod": f"WYJATEK_{type(e).__name__}", "komunikat": str(e)}


class _Licznik:
    def __init__(self, z):
        self.z, self.dziedzina_s, self.n = z, z.dziedzina_s, 0

    def __call__(self, t):
        self.n += 1
        return self.z(t)


def przypadki_bledne(case_path: Path) -> dict:
    reg = zerod.region_z_karty(case_path)
    m07 = luk.replay_karta(case_path)
    D = {"D1": _probuj(lambda: energia.rozdziel(luk.tylko_energia(T40 / "E1.json", "PORT-LUK-1"), 0.5, "gaz", "TECH")["rejestr"]),
         "D2": _probuj(lambda: energia.rozdziel(m07, None, "gaz", "TECH")["rejestr"]),
         "D3": _probuj(lambda: energia.rozdziel(m07, 1.5, "gaz", "TECH")["rejestr"]),
         "D4": _probuj(lambda: energia.rozdziel(luk.replay(T40 / "R3.csv", "PORT-LUK-1", (0.0, 0.1)), 0.5, "gaz", "TECH")["rejestr"])}
    lz = _Licznik(energia.rozdziel(m07, 0.5, "gaz", "TECH")["zrodlo"])
    d5 = _probuj(lambda: zerod.rozwiaz(reg, lz, [0.0, 0.2], 1e-3)["p_abs_Pa"][-1])
    D["D5"] = d5 | {"wywolania_zrodla": lz.n}
    for d in D.values():
        if not d["odmowa"]:
            d["wynik"] = float(d["wynik"]) if isinstance(d["wynik"], (int, float, np.floating)) else str(d["wynik"])
    return D


# ======================= T08: warianty błędne bilansu (kopie serii, TECH) =======================
def _edytuj_serie(src: Path, dst: Path, fn) -> None:
    lines = src.read_text(encoding="utf-8").splitlines()
    head_i = 1 if lines[0].startswith("#") else 0
    head = lines[head_i].split(",")
    out = lines[:head_i + 1]
    for ln in lines[head_i + 1:]:
        row = dict(zip(head, map(float, ln.split(","))))
        fn(row)
        out.append(",".join(repr(row[h]) for h in head))
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")


def _final_T50(serie: Path, power: Path, case: Path) -> dict:
    """Bilans tylko stanu końcowego (jak T50), żeby pokazać, czego nie widzi."""
    s = zerod.wczytaj_serie(serie)
    d = json.loads(case.read_text(encoding="utf-8"))
    dm, fl = d["dimensions_m"], d["fluid"]
    V = dm["x"] * dm["y"] * dm["z"]
    t, P = load_power_csv(power)
    E_in = energy_J(t, P, float(s["t_s"][0]), float(s["t_s"][-1]))
    dU = (s["p_abs_Pa"][-1] - s["p_abs_Pa"][0]) * V / (fl["gamma"] - 1)
    r = E_in - dU - (1 - d["source"]["kp"]) * E_in
    e = abs(r) / E_in if E_in > 0 else 0.0
    return {"e": e, "status": "PASS" if e <= 0.02 else "FAIL"}


def warianty_T08(out: Path, serie_A: Path, serie_S: Path, case: Path, power: Path, zero: Path, wym_A: Path, wym_S: Path) -> dict:
    def garb(r):
        if abs(r["t_s"] - 0.05) < 1e-9:
            r["p_abs_Pa"] += 20.0

    def wyciek(r):
        if r["t_s"] > 0.05 + 1e-12:
            r["T_K"] *= 1.01

    def dryf(r):
        if r["t_s"] > 0.5 - 1e-12:
            r["p_abs_Pa"] += 5.0

    W = {"X1": ("garb +20 Pa w t = 0,05 s, stan końcowy poprawny", serie_A, garb, power, wym_A, "E_BILANS"),
         "X2": ("T +1% w drugiej połowie przy tym samym p (masa −1%)", serie_A, wyciek, power, wym_A, "E_BILANS_MASY"),
         "X3": ("bez źródła: dryf +5 Pa od t = 0,5 s", serie_S, dryf, zero, wym_S, "E_STALOSC")}
    res = {}
    for k, (opis, src, fn, pw, wym, kod) in W.items():
        dst = out / k / "serie_gaz.csv"
        _edytuj_serie(src, dst, fn)
        b = bilans_przebiegu(dst, pw, case, wym, stalosc_tol=STALOSC_TOL)
        res[k] = {"opis": opis, "plik": dst.relative_to(out.parent).as_posix(), "oczekiwany_kod": kod, "techniczny": True,
                  "T08": {x: b.get(x) for x in ("status", "kod", "powod", "max_rm", "max_re", "max_dp_Pa", "max_dT_K", "tryb")},
                  "T50_koncowy": _final_T50(dst, pw, case) if k != "X3" else None}
    return res


# ======================= T19 (V1): dwa czyste starty =======================
def t19(root: Path, a: str, b: str) -> dict:
    mgr = RunManager(root)
    ra, rb = mgr.open_for_report(a), mgr.open_for_report(b)
    ma, mb = ra["complete"]["podsumowanie"]["metryki"], rb["complete"]["podsumowanie"]["metryki"]
    cmp = compare(ra["meta"], ma, rb["meta"], mb)
    neg = {}
    m2 = copy.deepcopy(ra["meta"]); m2["hash_wejsc"] = "0" * 64
    neg["inny_hash_wejsc"] = compare(ra["meta"], ma, m2, ma)
    x = dict(ma); x["pik_dp_Pa"] *= 1.02
    neg["pik_2proc"] = compare(ra["meta"], ma, ra["meta"], x)
    y = dict(ma); y["impuls_dp_Pas"] *= 1.005
    neg["impuls_0_5proc"] = compare(ra["meta"], ma, ra["meta"], y)
    return {"starty": [a, b], "porownanie": cmp, "techniczne_negatywy": {k: {"status": v["status"], "powod": v["powod"]} for k, v in neg.items()},
            "obraz_zgodny": ra["meta"]["obraz"] == rb["meta"]["obraz"], "scipy": ra["meta"]["obraz"]["env"].get("scipy")}


# ======================= T18 (V1): 8 usterek z prawdziwym solverem 0D =======================
def t18(out: Path, regression: Path) -> dict:
    from .k02_5 import CASE_REL as C5, INPUTS as IN5, NOT_BUILT, POWER_REL as P5, RUNS as R5, _write_inputs
    from .preflight import check_case
    wstrz = {"K0_kontrola": None, "U5_energia": "kp_pominiety", "U8_solver": "nan_w_zrodle"}
    opisy = {"U5_energia": "błąd połączenia M08→M09: kₚ pominięty (Q̇ = P) — energia niezbilansowana po starcie",
             "U8_solver": "źródło NaN od t > 0,05 s — proces solvera kończy się błędem"}
    biegi = {}
    for bid, (opis, case_mut, pt_mut, _dp, _code, exp_code, exp_status) in R5.items():
        d = out / "biegi" / bid
        inp = d / "wejscia"
        _write_inputs(inp, case_mut, pt_mut)
        pub = d / "opublikowane"
        pub.mkdir()
        rec = {"bieg": bid, "usterka": opisy.get(bid, opis), "oczekiwany_kod": exp_code, "oczekiwany_status": exp_status,
               "manifest": {"oryginaly": {C5: sha256_file(IN5 / C5), P5: sha256_file(IN5 / P5)},
                            "wejscia": {p.name: sha256_file(p) for p in sorted(inp.iterdir())},
                            "brak_pliku": ["power.csv"] if pt_mut == "usun" else []}}
        errs = check_case(inp / "case.json")
        rec["preflight"] = errs
        if errs:
            rec.update(status="BLOCKED", kody=sorted({e["kod"] for e in errs}), etap="przed_startem", start_solvera=False)
        else:
            b = bieg_0d(d / "przebieg", bid, inp / "case.json", inp / "power.csv", {**CONFIG, "wstrzykniecie": wstrz[bid]})
            v = verdict("T18", b["dir"], inp / "power.csv", regression, [b["dir"] / "wyniki.json"], karta=inp / "case.json",
                        serie=b["dir"] / "0D" / "serie_gaz.csv", stalosc_tol=STALOSC_TOL)
            rec.update(status=v["status"], kody=[v["kod"]] if v["kod"] else [], etap="po_starcie", start_solvera=True,
                       solver_0D={"run_id": b["run_id"], "kod_wyjscia": b["kod_wyjscia"], "wstrzykniecie": wstrz[bid]},
                       werdykt={k: v.get(k) for k in ("status", "kod", "powod", "bilans")})
            if v["status"] == "PASS":
                shutil.copyfile(b["dir"] / "wyniki.json", pub / "wyniki.json")
        rec["opublikowane"] = sorted(p.name for p in pub.iterdir())
        rec["zgodny"] = rec["status"] == exp_status and rec["kody"] == ([exp_code] if exp_code else [])
        biegi[bid] = rec
    built = [k for k in biegi if k != "K0_kontrola"]
    ok = sum(biegi[k]["zgodny"] and not biegi[k]["opublikowane"] for k in built)
    s = {"wlasciwe_odrzucenia": ok, "zbudowane": len(built), "wymagane": 8,
         "kontrola_dodatnia": biegi["K0_kontrola"]["zgodny"] and biegi["K0_kontrola"]["opublikowane"] == ["wyniki.json"]}
    s["ocena_T18"] = ("FAIL" if ok < len(built) or not s["kontrola_dodatnia"] else "PASS" if ok == 8 else "BLOCKED")
    return {"biegi": biegi, "niezbudowane": NOT_BUILT, "podsumowanie": s}


# ======================= przebieg odbiorowy =======================
def _porownanie(wielkosc, wartosc, wzor, opis_wzoru, jedn, limit, nosnik, run_id, zrodlo) -> dict:
    e = abs(wartosc - wzor) / abs(wzor)
    return {"wielkosc": wielkosc, "wartosc": wartosc, "wzor": wzor, "opis_wzoru": opis_wzoru, "jednostka": jedn, "e": e,
            "limit": limit, "ok": e <= limit, "nosnik": nosnik, "typ": zerod.TYP, "run_id": run_id, "zrodlo": zrodlo}


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K04.2-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=False)
    case, power, zero = ROOT / CASE_REL, ROOT / POWER_REL, ROOT / ZERO_REL
    wej = {r: sha256_file(ROOT / r) for r in (CASE_REL, POWER_REL, ZERO_REL)}
    reg = out / "regresja_fixture"
    reg.mkdir()
    (reg / "ok.txt").write_text("TECH fixture\n..........\n10 passed in 1.00s\n", encoding="utf-8")
    root = out / "biegi"

    A = bieg_0d(root, "REF-BOX-0D", case, power, CONFIG)
    B = bieg_0d(root, "REF-BOX-0D", case, power, CONFIG)
    S = bieg_0d(root, "REF-BOX-0D-bez-zrodla", case, zero, CONFIG_BEZ)
    wA = json.loads((A["dir"] / "wyniki.json").read_text(encoding="utf-8"))
    wS = json.loads((S["dir"] / "wyniki.json").read_text(encoding="utf-8"))

    # werdykty M17 (T50 + T08 przez cały bieg)
    vA = verdict("T08", A["dir"], power, reg / "ok.txt", [A["dir"] / "wyniki.json", A["dir"] / "0D" / "serie_gaz.csv"],
                 karta=case, serie=A["dir"] / "0D" / "serie_gaz.csv", stalosc_tol=STALOSC_TOL)
    vS = verdict("T08", S["dir"], zero, reg / "ok.txt", [S["dir"] / "wyniki.json", S["dir"] / "0D" / "serie_gaz.csv"],
                 t_window=(0.0, 1.0), karta=case, serie=S["dir"] / "0D" / "serie_gaz.csv", stalosc_tol=STALOSC_TOL)

    # porównania ze wzorem (M17 zapisuje, M19 publikuje z identyfikatorami); wzór z wejść, nie z pliku wzorca
    rej, r0 = wA["rejestr_energii"], wA["region"]
    tP, P = load_power_csv(power)
    E_raw = energy_J(tP, P, *CONFIG["okno_s"])
    kp = rej["kp"]
    cv = r0["R_J_kgK"] / (r0["gamma"] - 1)
    nos, rid = wA["nosnik"], A["run_id"]
    dp_k = wA["p_k_Pa"] - wA["p0_Pa"]
    zk = {(z["wielkosc"], z["obiekt"]): z for z in wA["zestawienie_bc_koniec"]}
    por = [
        _porownanie("E_luk_J (M07)", wA["m07"]["E_J"], E_raw, "∫P dt z surowego power.csv", "J", LIMIT_E, f"port:{wA['m07']['port']}", rid, "M07 luk.replay_karta"),
        _porownanie("Q_gaz_J (M08)", rej["Q_gaz_J"], kp * E_raw, "kₚ·∫P dt", "J", LIMIT_E, nos, rid, "M08 rejestr"),
        _porownanie("E_straty_J (M08)", rej["E_straty_J"], (1 - kp) * E_raw, "(1−kₚ)·∫P dt", "J", LIMIT_E, "poza_gazem", rid, "M08 rejestr"),
        _porownanie("dp_Pa(t_k) (M09)", dp_k, (r0["gamma"] - 1) * rej["Q_gaz_J"] / r0["V_m3"], "(γ−1)·Q_gaz/V", "Pa", LIMIT_P, nos, rid, "M09 solve_ivp"),
        _porownanie("dT_K(t_k) (M09)", wA["T_k_K"] - wA["T0_K"], rej["Q_gaz_J"] / (wA["m0_kg"] * cv), "Q_gaz/(m₀·cᵥ)", "K", LIMIT_P, nos, rid, "M09 solve_ivp"),
        _porownanie("dp_wall_panel_x_max_Pa(t_k) (M06)", zk[("dp_wall", "panel_x_max")]["Pa"], dp_k, "p_k − p_otoczenia (= p₀ w REF-BOX)", "Pa", LIMIT_P,
                    "sciana:panel_x_max (strona + gaz, − otoczenie_panelu)", rid, "M06 bc.stan_gazu"),
    ]
    sA = zerod.wczytaj_serie(A["dir"] / "0D" / "serie_gaz.csv")
    sS = zerod.wczytaj_serie(S["dir"] / "0D" / "serie_gaz.csv")
    w01 = sS["t_s"] <= 0.1 + 1e-12
    bez = {"run_id": S["run_id"], "okno_s": CONFIG_BEZ["okno_s"], "p0_Pa": wS["p0_Pa"], "T0_K": wS["T0_K"],
           "max_dp_Pa_0_01": float(np.max(np.abs(sS["p_abs_Pa"][w01] - sS["p_abs_Pa"][0]))),
           "max_dT_K_0_01": float(np.max(np.abs(sS["T_K"][w01] - sS["T_K"][0]))),
           "max_dp_Pa_0_1": float(np.max(np.abs(sS["p_abs_Pa"] - sS["p_abs_Pa"][0]))),
           "max_dT_K_0_1": float(np.max(np.abs(sS["T_K"] - sS["T_K"][0]))), "tol": STALOSC_TOL, "kod_wyjscia": wS["kod_wyjscia"]}
    N = {"N1": {"metoda": "kₚ pominięty: Δp = (γ−1)·E_łuk/V", "dp_Pa": (r0["gamma"] - 1) * rej["E_luk_J"] / r0["V_m3"]},
         "N2": {"metoda": "(γ−1) pominięte: Δp = Q_gaz/V", "dp_Pa": rej["Q_gaz_J"] / r0["V_m3"]}}

    res = {"run_id": run_id, "stage": "K04", "increment": "K04.2 Gałąź 0D na REF-BOX (T07, T54 V1 0D, T08; powtórka T19, T18)",
           "rodzaj": "TECH", "started": t0.isoformat(), "code_sha256": code_hash(), "env": image()["env"],
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)}, "wejscia_sha256": wej,
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k04_2"] + sys.argv[1:]),
           "glowny": {"run_id": A["run_id"], "kod_wyjscia": A["kod_wyjscia"], "wyniki": wA, "porownania": por,
                      "serie": f"biegi/{A['run_id']}/0D/serie_gaz.csv", "cisnienia": f"biegi/{A['run_id']}/0D/cisnienia_panel.csv",
                      "zrodlo": f"biegi/{A['run_id']}/0D/zrodlo_gaz.csv", "moc_M07": f"biegi/{A['run_id']}/0D/moc_REF-BOX.csv"},
           "bez_zrodla": bez | {"serie": f"biegi/{S['run_id']}/0D/serie_gaz.csv"},
           "werdykty": {"glowny": vA, "bez_zrodla": vS},
           "T08_warianty": warianty_T08(out / "T08_warianty", A["dir"] / "0D" / "serie_gaz.csv", S["dir"] / "0D" / "serie_gaz.csv",
                                        case, power, zero, A["dir"] / "wymiany.csv", S["dir"] / "wymiany.csv"),
           "N": N, "D": przypadki_bledne(case), "T19": t19(root, A["run_id"], B["run_id"]),
           "T18": t18(out / "T18", reg / "ok.txt"),
           "zakres": "V1 0D. Poza zakresem: M10 CFD ≤2% (T07/T54), siła 40 N i impuls 2 N·s (T54 V3, K12/K13), port V2 (T08), U(x,t) (K04.3)."}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (out / "werdykty.json").write_text(json.dumps(res["werdykty"], indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    try:
        _plot(out, sA, sS, A, rej, vA)
    except Exception as e:  # wykres nie może wywrócić przebiegu (lekcja K03.3) — brak obrazu wykrywa test
        (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    return out


def _plot(out, sA, sS, A, rej, vA):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = np.genfromtxt(A["dir"] / "0D" / "cisnienia_panel.csv", delimiter=",", names=True)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    x = ax[0, 0]
    t = sA["t_s"]
    x.plot(t * 1e3, sA["p_abs_Pa"] - 1e5, "C0", lw=2.5, label="M09 0D: p_abs − 100 kPa")
    x.plot(t * 1e3, c["dp_wall_panel_x_max_Pa"], "C3--", lw=1.2, label="M06: Δp_wall panelu x_max (= p_rise = p_gauge)")
    x.plot(sS["t_s"][sS["t_s"] <= 0.1 + 1e-12] * 1e3, sS["p_abs_Pa"][sS["t_s"] <= 0.1 + 1e-12] - 1e5, "0.5", lw=2,
           label="bez źródła (stan stały)")
    x.annotate(f"p_abs(0,1 s) = {sA['p_abs_Pa'][-1]:.3f} Pa abs", xy=(100, sA["p_abs_Pa"][-1] - 1e5), xytext=(45, 120),
               arrowprops=dict(arrowstyle="->"), fontsize=9)
    x.set(xlabel="t [ms]", ylabel="ciśnienie względem 100 kPa abs [Pa]", title="REF-BOX 0D: przebieg ciśnienia średniego komory")
    x.legend(fontsize=8, loc="center right")
    x.grid(alpha=0.3)
    x = ax[0, 1]
    x.plot(t * 1e3, sA["T_K"] - sA["T_K"][0], "C1", lw=2.5, label="M09 0D: T − T₀")
    x.plot(sS["t_s"][sS["t_s"] <= 0.1 + 1e-12] * 1e3, sS["T_K"][sS["t_s"] <= 0.1 + 1e-12] - sS["T_K"][0], "0.5", lw=2, label="bez źródła")
    x.set(xlabel="t [ms]", ylabel="ΔT [K]", title=f"Temperatura średnia: ΔT(0,1 s) = {sA['T_K'][-1] - sA['T_K'][0]:.6f} K")
    x.legend(fontsize=8)
    x.grid(alpha=0.3)
    x = ax[1, 0]
    wA = json.loads((A["dir"] / "wyniki.json").read_text(encoding="utf-8"))
    dU = (wA["p_k_Pa"] - wA["p0_Pa"]) * wA["V_m3"] / (wA["gamma"] - 1)
    nm = ["E_łuk (M07)", "Q_gaz (M08)", "E_straty (M08)", "ΔU gazu (M09)"]
    vv = [rej["E_luk_J"], rej["Q_gaz_J"], rej["E_straty_J"], dU]
    bars = x.bar(nm, vv, color=["C0", "C2", "0.6", "C1"])
    for bb, v in zip(bars, vv):
        x.text(bb.get_x() + bb.get_width() / 2, v + 1.5, f"{v:.4f} J", ha="center", fontsize=9)
    x.set(ylabel="J", ylim=(0, 120), title=f"Księga energii (kₚ = {rej['kp']}): E_łuk = Q_gaz + E_straty; ΔU = Q_gaz")
    x.tick_params(axis="x", labelsize=8)
    x = ax[1, 1]
    b = vA.get("bilans_przebiegu") or {}
    x.axis("off")
    txt = (f"Werdykt M17 (verify.py) przebiegu głównego: {vA['status']}\n{vA['powod']}\n\n"
           f"T08 w {b.get('n_chwil')} chwilach: max rₘ = {b.get('max_rm', float('nan')):.2e} (limit 0,5%),\n"
           f"max rₑ = {b.get('max_re', float('nan')):.2e} (limit 2%)\n"
           f"Niezależnie: m, E z p i T; Q̇gaz = kₚ·P z surowego power.csv\n\n"
           f"run_id: {A['run_id']}\nnośnik: region:gaz, typ srednia_komory\nsolver: SciPy solve_ivp RK45")
    x.text(0.0, 0.95, txt, va="top", fontsize=9, family="monospace")
    fig.tight_layout()
    fig.savefig(out / "K04_2_przebieg.png", dpi=110)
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
