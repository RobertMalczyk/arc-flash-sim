"""Przebieg K06.6 — porządki po K06.5 (TECH, V1): spójna stała gazowa solvera (M10/M05) i verify.energia_pol poza oknem karty.

Uruchomienie:  python -X utf8 -m arcflash.k06_6 [--runs runs] [--dev]
Kryteria: raporty/K06_6_specyfikacja.md.
- S0: stała RR = 1e3·N_A·k z plików instalacji OpenFOAM v2312 (kopie w `instalacja/`, tools/wsl/k06_6_stale.sh) = cfd.RU_SOLVERA.
- S1: RR zmierzone z zapisanego biegu K06.1 (seria volIntegrate(rho), Volume, molWeight, p₀, T₀) — tylko odczyt.
- S2: dwa krótkie biegi rhoPimpleFoam (10 kroków) na kopii przypadku K06.1: `spojna` (RU_SOLVERA) i `historyczna` (RU_SI).
- S3: eksport M05 (karta powietrza K05.4) — R solvera z molWeight = R karty.
- E1–E2: energia_pol na zapisanych przypadkach (w oknie bitowo jak wyniki K06.1/K05.1; za oknem P = 0, zgodnie z bilans_cfd.q_in).
- X1–X4: przypadki błędne (kopie plików, bez nowych biegów solvera).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

from . import bilans_cfd, cfd, material, verify
from .k00 import ROOT, code_hash, env_versions
from .k05_1 import _jsonable
from .manifest import sha256_file
from .power import load_power_csv

SPEC_REL = "raporty/K06_6_specyfikacja.md"
SKRYPT_REL = "tools/wsl/k06_6_stale.sh"
OWNER_REL = "inputs/startowe/models/REF-BOX/case.json"
POWER_REL = "inputs/startowe/models/REF-BOX/power.csv"
PRZEBIEG_K061 = "K06.1-20261207T151605-b6d7b003"
PRZEBIEG_K051 = "K05.1-20261207T094625-9f61c20b"
PRZEBIEG_K054 = "K05.4-20261207T144219-74355d3a"
CASE_K061 = "cfd/case"
CASES_K051 = {"A_hex": "inputs/fixture_TECH/T41/case_T41.json", "B_tet": "inputs/fixture_TECH/T41/case_T41.json",
              "C_tet_walec": "inputs/fixture_TECH/T41/case_T41_walec.json"}   # karty użyte w K05.1 (k05_1.CARD_REL, WALEC_REL)
END_S2 = 0.001                      # 10 kroków po 100 µs
LIMIT_S1 = 1e-12
LIMIT_S2 = 1e-10
LIMIT_S3 = 1e-12
LIMIT_E2_J = 1e-9
PRZEWIDYWANIE_HIST = cfd.RU_SOLVERA / cfd.RU_SI - 1.0   # 8,958309e-7
KOPIA_K061 = ("constant/polyMesh", "constant/fvOptions", "constant/cellZones", "0", "system")


def katalog_przebiegu(out: Path, przebieg: str) -> Path:
    for d in (Path(out).parent / przebieg, ROOT / "runs" / przebieg):
        if d.is_dir():
            return d
    raise FileNotFoundError(f"brak przebiegu źródłowego {przebieg}")


def _rel_runs(p: Path) -> str:
    p = Path(p).resolve()
    for base in (ROOT / "runs", ROOT):
        try:
            return p.relative_to(base.resolve()).as_posix()
        except ValueError:
            pass
    return p.as_posix()


# ----------------------------- odczyty -----------------------------
def mol_weight(path: Path) -> float:
    return float(re.search(r"molWeight\s+([^;\s]+)\s*;", Path(path).read_text(encoding="utf-8")).group(1))


def uniform(path: Path) -> float:
    return float(re.search(r"internalField\s+uniform\s+([^;\s]+)\s*;", Path(path).read_text(encoding="utf-8")).group(1))


def r_zmierzone(case: Path) -> dict:
    """R gazu wg solvera w każdym kroku: R = p₀·ΣV/(T₀·m_k) (pole początkowe jednorodne, masa stała w zamkniętym zbiorniku)."""
    case = Path(case)
    s = bilans_cfd.seria(case, bilans_cfd.SERIA_MASY, ("volIntegrate(rho)",))
    m = np.asarray(s["volIntegrate(rho)"], float)
    p0, T0, V = uniform(case / "0" / "p"), uniform(case / "0" / "T"), float(s["_V"])
    R = p0 * V / (T0 * m)
    return {"t_s": np.asarray(s["Time"], float), "m_kg": m, "R": R, "p0_Pa": p0, "T0_K": T0, "V_m3": V,
            "molWeight": mol_weight(case / "constant" / "thermophysicalProperties"), "plik": s["_plik"]}


# ----------------------------- S0 -----------------------------
def s0(out: Path, case_controldict: Path | None) -> dict:
    d = out / "instalacja"
    d.mkdir(parents=True, exist_ok=True)
    w = cfd._wsl([cfd.wslpath(d)], timeout=300, skrypt=SKRYPT_REL)
    wy = {"wsl": {k: w[k] for k in ("kod", "czas_s") if k in w}, "pliki": sorted(p.name for p in d.iterdir())}
    if w.get("kod") != 0:
        return wy | {"status": "BLOCKED", "kod": "E_STALA_SOLVERA", "powod": f"skrypt {SKRYPT_REL}: kod {w.get('kod')}"}
    return wy | sprawdz_stala(d, case_controldict)


def sprawdz_stala(d: Path, case_controldict: Path | None) -> dict:
    try:
        r = cfd.stala_solvera((d / "etc_controlDict").read_text(encoding="utf-8"),
                              (d / "fundamentalConstants.C").read_text(encoding="utf-8"),
                              None if case_controldict is None else Path(case_controldict).read_text(encoding="utf-8"))
        return {"status": "PASS", "kod": None, **r}
    except cfd.CfdError as e:
        return {"status": "BLOCKED", "kod": e.kod, "powod": str(e)}


# ----------------------------- S1 -----------------------------
def s1(k061: Path) -> dict:
    r = r_zmierzone(k061 / CASE_K061)
    RR = r["R"] * r["molWeight"]
    e = np.abs(RR / cfd.RU_SOLVERA - 1.0)
    man = json.loads((k061 / "results.json").read_text(encoding="utf-8")).get("pliki_sha256", {})
    pliki = [f"{CASE_K061}/{x}" for x in (bilans_cfd.SERIA_MASY, "0/p", "0/T", "constant/thermophysicalProperties")]
    skroty = {p: sha256_file(k061 / p) for p in pliki}
    zgod = {p: (man.get(p) == h if p in man else None) for p, h in skroty.items()}
    ok = bool(e.max() <= LIMIT_S1) and not any(v is False for v in zgod.values())
    return {"status": "PASS" if ok else "FAIL", "kod": None if ok else "E_STALA_GAZOWA", "n_krokow": int(e.size),
            "RR_zmierzone_pierwszy": float(RR[0]), "RR_min": float(RR.min()), "RR_max": float(RR.max()), "e_max": float(e.max()),
            "limit": LIMIT_S1, "R_wzgl_karty_minus_1": float(r["R"][0] / 287.0 - 1.0), "molWeight": r["molWeight"],
            "p0_Pa": r["p0_Pa"], "T0_K": r["T0_K"], "V_m3": r["V_m3"], "sha256": skroty, "zgodne_z_manifestem_K061": zgod}


# ----------------------------- S2 -----------------------------
def kopia_k061(src: Path, dst: Path) -> None:
    for rel in KOPIA_K061:
        s = src / rel
        if s.is_dir():
            shutil.copytree(s, dst / rel)
        elif s.exists():
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(s, dst / rel)
    cd = dst / "system" / "controlDict"
    t = cd.read_text(encoding="utf-8")
    t2, n = re.subn(r"^(endTime\s+)[^;\s]+;", rf"\g<1>{END_S2!r};", t, flags=re.M)
    assert n == 1
    cd.write_text(t2, encoding="utf-8", newline="\n")


def _pliki_przypadku(case: Path) -> dict:
    return {p.relative_to(case).as_posix(): sha256_file(p) for p in sorted(Path(case).rglob("*")) if p.is_file()}


def ocena_r(case: Path, R_karty: float, oczekiwane: float, limit: float = LIMIT_S2) -> dict:
    r = r_zmierzone(case)
    dev = r["R"] / R_karty - 1.0
    e = np.abs(dev - oczekiwane)
    ok = bool(e.max() <= limit)
    return {"status": "PASS" if ok else "FAIL", "kod": None if ok else "E_STALA_GAZOWA", "n_krokow": int(dev.size),
            "odchylenie_R_pierwsze": float(dev[0]), "odchylenie_R_max": float(dev.max()), "odchylenie_R_min": float(dev.min()),
            "oczekiwane": oczekiwane, "e_max": float(e.max()), "limit": limit, "molWeight": r["molWeight"],
            "m_kg_pierwsze": float(r["m_kg"][0]), "V_m3": r["V_m3"]}


def s2(out: Path, k061: Path, owner: dict) -> dict:
    R_karty = float(owner["fluid"]["R_J_kgK"])
    wy, przed = {}, {}
    for nazwa, ru in (("spojna", cfd.RU_SOLVERA), ("historyczna", cfd.RU_SI)):
        case = out / "S2" / nazwa / "case"
        kopia_k061(k061 / CASE_K061, case)
        gaz = cfd.zapisz_gaz(case, owner, ru=ru)
        przed[nazwa] = _pliki_przypadku(case)
        b = cfd.uruchom(case)
        wy[nazwa] = {"case": f"S2/{nazwa}/case", "ru": ru, "gaz": gaz,
                     "solver": {k: b.get(k) for k in ("kod", "czas_s", "zakonczony", "n_krokow", "log_N_komorek", "log_V_m3")}}
    wspolne = sorted(set(przed["spojna"]) | set(przed["historyczna"]))
    rozne = [p for p in wspolne if przed["spojna"].get(p) != przed["historyczna"].get(p)]
    thermo_k061 = (k061 / CASE_K061 / "constant/thermophysicalProperties").read_bytes()
    thermo_hist = (out / "S2/historyczna/case/constant/thermophysicalProperties").read_bytes()
    solv_ok = all(v["solver"]["kod"] == 0 and v["solver"]["zakonczony"] and v["solver"]["n_krokow"] == 10 for v in wy.values())
    c = {"pliki_przed_biegiem": len(wspolne), "rozne": rozne, "historyczna_thermo_rowna_K061": thermo_hist == thermo_k061,
         "solvery_ok": solv_ok}
    c["status"] = "PASS" if (rozne == ["constant/thermophysicalProperties"] and c["historyczna_thermo_rowna_K061"] and solv_ok) else "FAIL"
    wy["S2c"] = c
    if solv_ok:
        wy["S2a"] = ocena_r(out / "S2/spojna/case", R_karty, 0.0)
        wy["S2b"] = ocena_r(out / "S2/historyczna/case", R_karty, PRZEWIDYWANIE_HIST)
    else:
        wy["S2a"] = wy["S2b"] = {"status": "BLOCKED", "kod": "E_SOLVER", "powod": "bieg krótki nie zakończony"}
    wy["pliki_przed_biegiem_sha256"] = przed
    return wy


# ----------------------------- S3 -----------------------------
def s3(out: Path, k054: Path) -> dict:
    karta = json.loads((k054 / "T04" / "karta_gazu.json").read_text(encoding="utf-8"))
    gaz, braki = material.wczytaj_gaz(karta)
    path = out / "S3" / "constant" / "thermophysicalProperties"
    ex = material.eksport_openfoam(gaz, 300.0, path)
    mw = mol_weight(path)
    R_solv = 1e3 * material.R_U_SOLVERA / mw
    e = abs(R_solv / gaz.R - 1.0)
    ok = e <= LIMIT_S3 and ex["konwencja"] == "R_solvera"
    return {"status": "PASS" if ok else "FAIL", "kod": None if ok else "E_STALA_GAZOWA", "karta": _rel_runs(k054 / "T04" / "karta_gazu.json"),
            "karta_sha256": sha256_file(k054 / "T04" / "karta_gazu.json"), "eksport": ex, "molWeight_plik": mw, "R_karty": gaz.R,
            "R_solvera": R_solv, "e": e, "limit": LIMIT_S3, "molWeight_historyczny_M": gaz.M * 1000.0,
            "odchylenie_historyczne": 1e3 * material.R_U_SOLVERA / (gaz.M * 1000.0) / gaz.R - 1.0}


# ----------------------------- E -----------------------------
def _wiersze_rowne(a: list[dict], b: list[dict]) -> list[str]:
    roz = []
    if len(a) != len(b):
        return [f"liczba chwil {len(a)} ≠ {len(b)}"]
    for x, y in zip(a, b):
        for k in y:
            if x.get(k) != y[k]:
                roz.append(f"t={y.get('t_s')} {k}: {x.get(k)!r} ≠ {y[k]!r}")
    return roz


def e1(k061: Path, k051: Path, owner: dict) -> dict:
    """W oknie karty: energia_pol po poprawce = wyniki zapisane w K06.1 i K05.1 (równość bitowa każdego pola każdej chwili)."""
    g, R, kp = float(owner["fluid"]["gamma"]), float(owner["fluid"]["R_J_kgK"]), float(owner["source"]["kp"])
    power = ROOT / POWER_REL
    wy = {}
    r61 = json.loads((k061 / "results.json").read_text(encoding="utf-8"))["cfd"]["energia_pol"]
    chw = [f"{c['t_s']:g}" for c in r61["chwile"]]
    n = verify.energia_pol(k061 / CASE_K061, g, R, power, kp, chw)
    wy["K06.1"] = {"chwile": chw, "roznice": _wiersze_rowne(n["chwile"], r61["chwile"]), "e_max": n["e_max"], "e_max_zapis": r61["e_max"]}
    r51 = json.loads((k051 / "results.json").read_text(encoding="utf-8"))["cfd"]
    for c, karta_rel in CASES_K051.items():
        karta51 = json.loads((ROOT / karta_rel).read_text(encoding="utf-8"))
        z = r51[c]["energia_pol"]
        chw = [f"{x['t_s']:g}" for x in z["chwile"]]
        n = verify.energia_pol(k051 / "cfd" / c / "case", float(karta51["fluid"]["gamma"]), float(karta51["fluid"]["R_J_kgK"]), power,
                               float(karta51["source"]["kp"]), chw)
        wy[f"K05.1/{c}"] = {"chwile": chw, "roznice": _wiersze_rowne(n["chwile"], z["chwile"]), "e_max": n["e_max"], "e_max_zapis": z["e_max"]}
    ok = all(not v["roznice"] and v["e_max"] == v["e_max_zapis"] for v in wy.values())
    return {"status": "PASS" if ok else "FAIL", "przypadki": wy}


def e2(k061: Path, owner: dict) -> dict:
    g, R, kp = float(owner["fluid"]["gamma"]), float(owner["fluid"]["R_J_kgK"]), float(owner["source"]["kp"])
    case = k061 / CASE_K061
    chw = [c for c in cfd.czasy_zapisu(case) if float(c) > 0]
    n = verify.energia_pol(case, g, R, ROOT / POWER_REL, kp, chw)
    t = np.array([w["t_s"] for w in n["chwile"]])
    q = bilans_cfd.q_in(t, ROOT / POWER_REL, kp)
    d_q = np.abs(np.array([w["dE_ref_J"] for w in n["chwile"]]) - q)
    tp, P = load_power_csv(ROOT / POWER_REL)
    pelna = kp * float(np.trapezoid(P, tp)) if hasattr(np, "trapezoid") else kp * float(np.trapz(P, tp))
    za = [w for w in n["chwile"] if w["t_s"] > float(tp[-1])]
    d_za = max((abs(w["dE_ref_J"] - pelna) for w in za), default=float("inf"))
    ok = n["status"] == "PASS" and float(d_q.max()) <= LIMIT_E2_J and d_za <= LIMIT_E2_J and len(za) > 0
    return {"status": "PASS" if ok else "FAIL", "chwile": chw, "n_za_oknem": len(za), "Q_karty_J": pelna, "max_dE_ref_minus_Qin_J": float(d_q.max()),
            "max_dE_ref_za_oknem_minus_Q_J": d_za, "e_max": n["e_max"], "status_energia_pol": n["status"], "limit_J": LIMIT_E2_J,
            "wiersze": n["chwile"]}


def _stara_calka(t_p, P, tc: float, kp: float) -> float:
    """Zachowanie sprzed K06.6 (do porównania w X4): np.interp trzyma ostatnią wartość P za oknem karty."""
    t_p, P = np.asarray(t_p, float), np.asarray(P, float)
    tt = np.concatenate([t_p[t_p < tc], [tc]])
    PP = np.interp(tt, t_p, P)
    return kp * float(np.sum(0.5 * (PP[1:] + PP[:-1]) * np.diff(tt)))


E3_PRZYPADKI = [  # (opis, t_p, P, t, kp, wzorzec J)
    ("stała 1000 W, t = 0,05 s", [0.0, 0.1], [1000.0, 1000.0], 0.05, 0.5, 25.0),
    ("stała 1000 W, t = 0,1 s (koniec karty)", [0.0, 0.1], [1000.0, 1000.0], 0.1, 0.5, 50.0),
    ("stała 1000 W, t = 0,15 s (za oknem)", [0.0, 0.1], [1000.0, 1000.0], 0.15, 0.5, 50.0),
    ("karta od 0,02 s, t = 0,01 s (przed oknem)", [0.02, 0.1], [1000.0, 1000.0], 0.01, 0.5, 0.0),
    ("trójkąt nierównomierny 0/0,013/0,05 s, P_max 2000 W, t = 0,08 s", [0.0, 0.013, 0.05], [0.0, 2000.0, 0.0], 0.08, 0.5,
     0.5 * 2000.0 * 0.05 * 0.5),
]


def e3() -> dict:
    w = []
    for opis, tp, P, t, kp, wz in E3_PRZYPADKI:
        v = verify.calka_karty(tp, P, t, kp)
        w.append({"opis": opis, "t_s": t, "wartosc_J": v, "wzorzec_J": wz, "e_J": abs(v - wz), "stara_J": _stara_calka(tp, P, t, kp)})
    ok = all(x["e_J"] <= 1e-12 for x in w)
    return {"status": "PASS" if ok else "FAIL", "przypadki": w, "limit_J": 1e-12}


# ----------------------------- X -----------------------------
def przypadki_bledne(out: Path, k061: Path, owner: dict, s2wy: dict) -> dict:
    inst, b = out / "instalacja", out / "bledne"
    wy = {}
    # X1: k = 1,380649e-23 w kopii etc/controlDict
    d = b / "X1"
    d.mkdir(parents=True)
    shutil.copyfile(inst / "fundamentalConstants.C", d / "fundamentalConstants.C")
    t = (inst / "etc_controlDict").read_text(encoding="utf-8")
    t2, n = re.subn(r"(k\s+k\s+\[1 2 -2 -1 0 0 0\]\s+)1\.38065e-23", r"\g<1>1.380649e-23", t, count=1)
    (d / "etc_controlDict").write_text(t2, encoding="utf-8", newline="\n")
    wy["X1"] = {"opis": "etc/controlDict: k = 1,380649e-23", "zmian": n, **sprawdz_stala(d, None),
                "oczekiwane": {"status": "BLOCKED", "kod": "E_STALA_SOLVERA"}}
    # X2: DimensionedConstants w controlDict przypadku
    d = b / "X2"
    d.mkdir(parents=True)
    cd = (k061 / CASE_K061 / "system/controlDict").read_text(encoding="utf-8")
    (d / "controlDict").write_text(cd + "\nDimensionedConstants\n{\n    unitSet SI;\n    SICoeffs { physicoChemical { NA NA [0 0 0 0 -1 0 0] 6.02214076e+23; } }\n}\n",
                                   encoding="utf-8", newline="\n")
    wy["X2"] = {"opis": "system/controlDict przypadku z DimensionedConstants (NA)", **sprawdz_stala(inst, d / "controlDict"),
                "oczekiwane": {"status": "BLOCKED", "kod": "E_STALA_SOLVERA"}}
    # X3: bieg historyczny oceniony kryterium S2a
    if (out / "S2/historyczna/case").exists() and s2wy.get("S2c", {}).get("solvery_ok"):
        r = ocena_r(out / "S2/historyczna/case", float(owner["fluid"]["R_J_kgK"]), 0.0)
        wy["X3"] = {"opis": "bieg historyczna oceniony kryterium S2a (oczekiwane 0)", **r, "oczekiwane": {"status": "FAIL", "kod": "E_STALA_GAZOWA"}}
    else:
        wy["X3"] = {"status": "BLOCKED", "kod": "E_SOLVER", "oczekiwane": {"status": "FAIL", "kod": "E_STALA_GAZOWA"}}
    # X4: chwila za oknem karty z niezerową ostatnią wartością — stara funkcja a nowa
    tp, P = load_power_csv(ROOT / POWER_REL)
    kp = float(owner["source"]["kp"])
    stara, nowa = _stara_calka(tp, P, 0.15, kp), verify.calka_karty(tp, P, 0.15, kp)
    dE_pola = next(w["dE_J"] for w in e2(k061, owner)["wiersze"] if abs(w["t_s"] - 0.15) < 1e-12)
    wy["X4"] = {"opis": "REF-BOX, t = 0,15 s (karta 0–0,1 s, P(0,1 s) = 1000 W)", "stara_J": stara, "nowa_J": nowa, "dE_pola_J": dE_pola,
                "e_stara": abs(dE_pola - stara) / abs(stara), "e_nowa": abs(dE_pola - nowa) / abs(nowa),
                "status": "FAIL" if abs(dE_pola - stara) / abs(stara) > verify.LIMIT_ZRODLA else "PASS",
                "kod": "E_BILANS" if abs(dE_pola - stara) / abs(stara) > verify.LIMIT_ZRODLA else None,
                "oczekiwane": {"status": "FAIL (stara funkcja)", "kod": "E_BILANS"}}
    return wy


# ----------------------------- przebieg -----------------------------
def run(runs: Path, run_id: str | None = None, dev: bool = False) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"K06.6{'-DEV' if dev else ''}-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True)
    owner = json.loads((ROOT / OWNER_REL).read_text(encoding="utf-8"))
    k061, k051, k054 = (katalog_przebiegu(out, p) for p in (PRZEBIEG_K061, PRZEBIEG_K051, PRZEBIEG_K054))
    res = {"run_id": run_id, "stage": "K06", "increment": "K06.6 porządki: spójna stała gazowa solvera i energia_pol poza oknem karty (TECH, V1)",
           "rodzaj": "DEV" if dev else "TECH", "started": t0.isoformat(), "code_sha256": kod, "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {r: sha256_file(ROOT / r) for r in (OWNER_REL, POWER_REL, SKRYPT_REL, cfd.SKRYPT_REL, *sorted(set(CASES_K051.values())))},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k06_6"] + sys.argv[1:]),
           "stale_kodu": {"RU_SI": cfd.RU_SI, "RU_SOLVERA": cfd.RU_SOLVERA, "NA_OPENFOAM": cfd.NA_OPENFOAM, "K_OPENFOAM": cfd.K_OPENFOAM,
                          "material.R_U_SOLVERA": material.R_U_SOLVERA, "przewidywanie_hist": PRZEWIDYWANIE_HIST},
           "przebiegi_zrodlowe": [PRZEBIEG_K061, PRZEBIEG_K051, PRZEBIEG_K054]}
    res["S1"] = s1(k061)
    res["S2"] = s2(out, k061, owner)
    res["S0"] = s0(out, out / "S2/spojna/case/system/controlDict")
    res["S3"] = s3(out, k054)
    res["E1"] = e1(k061, k051, owner)
    res["E2"] = e2(k061, owner)
    res["E3"] = e3()
    if not dev:
        res["bledne"] = przypadki_bledne(out, k061, owner, res["S2"])
    oceny = [res["S0"]["status"], res["S1"]["status"], res["S2"]["S2a"]["status"], res["S2"]["S2b"]["status"], res["S2"]["S2c"]["status"],
             res["S3"]["status"], res["E1"]["status"], res["E2"]["status"], res["E3"]["status"]]
    res["ocena"] = "FAIL" if "FAIL" in oceny else ("BLOCKED" if "BLOCKED" in oceny else "PASS")
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(_jsonable(res), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args(argv)
    print(run(Path(a.runs), dev=a.dev))
    return 0


if __name__ == "__main__":
    sys.exit(main())
