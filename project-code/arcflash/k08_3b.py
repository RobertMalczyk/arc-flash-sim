"""K08.3b (P10b) i K08.3c (P10c): naprawiona ekstrakcja rys. 2 Tanaki (k08_3, A1/A2), nowy rekord moc_TANAKA-E3 i reguła strefy
R-E3-4 v2 z zamrożenia append-only (D-STREFA-E3 v1 (b)).

Kryteria: raporty/K08_3b_specyfikacja.md (K1–K11 jak K08.3 bez zmian progów; K9v2, K12). Przebieg wykonuje k08_3._przebieg (zakaz ΔPRE,
ekstrakcje, energia, rekord), potem: K12 sprawdzenie manifestu R-E3-4 v2, K9v2 reguła v2, porównanie z przebiegiem K08.3.
Uruchomienie:  python -X utf8 -m arcflash.k08_3b [--runs runs]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import fitz
import numpy as np

from . import k06_7 as K67
from . import k08_3 as K83
from .kalibracja import sha256_obj
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

SPEC_REL = "raporty/K08_3b_specyfikacja.md"
MANIFEST_V2_REL = "runs/ZAMROZENIE-E3-v2-20261214T090642/zamrozenie_E3_v2.json"
HASH_V2 = "2fbf1afc4491222885c023ae745aad02a7907e999b7178b9545996d8683a6f13"
REGULY_V2_REL = "raporty/K08_3c_zamrozenie_R-E3-4_v2.md"
DECYZJA_REL = "decyzje/D-STREFA-E3.md"
K083_REL = "runs/K08.3-20261214T080434-01d3a48a"
KP_CAL = K83.KP_CAL
ETYKIETA_V2 = ("zmiana po ujawnieniu danych wejściowych (rys. 2: U, I, PWR, ENG), przed odczytem ΔPRE; predykcja P11 — ekstrapolacja "
               "kₚ_CAL poza zakres energii Li i lokalnie poza kartą gazu")


def _json(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ======================= K12: zamrożenie R-E3-4 v2 =======================
def sprawdz_zamrozenie_v2(manifest: Path, praca: Path, root: Path = ROOT) -> dict:
    m = _json(manifest)
    h = sha256_obj({k: v for k, v in m.items() if k != "hash"})
    wp = [json.loads(x) for x in Path(praca).read_text(encoding="utf-8").splitlines() if x.strip()]
    wp = [w for w in wp if w.get("zadanie") == "K08.3c" and w.get("rodzaj") == "zamrozenie_R_E3_4_v2"]
    od = {"hash_odtworzony": h, "hash_pola": m.get("hash"), "hash_spec": HASH_V2, "n_wpisow": len(wp)}
    if h != m.get("hash") or h != HASH_V2:
        raise K83.K083Error("E_ZAMROZENIE", f"manifest v2: hash odtworzony {h[:16]}… ≠ pole/spec.", od)
    if len(wp) != 1 or wp[0].get("hash_manifestu") != h or wp[0].get("sha256") != sha256_file(manifest):
        raise K83.K083Error("E_ZAMROZENIE", "wpis zamrożenia v2 w praca_ai niezgodny z manifestem", od)
    pliki = {"reguly": m["reguly"], "decyzja": m["decyzja"], "estymator": m["estymator"]}
    sha = {k: (v["sha256"], sha256_file(root / v["plik"])) for k, v in pliki.items()}
    zm = sorted(k for k, (a, b) in sha.items() if a != b)
    ok = (not zm and m["reguly"]["plik"] == REGULY_V2_REL and m["decyzja"]["plik"] == DECYZJA_REL
          and m["zamrozenie_poprzednie"]["hash_odtworzony"] == K83.K82.MANIFEST_HASH and m["kp_CAL"] == KP_CAL)
    od |= {"zmienione": zm, "wpis_czas": wp[0]["czas"], "zamrozenie_poprzednie": m["zamrozenie_poprzednie"]["hash_odtworzony"],
           "kp_CAL": m["kp_CAL"], "etykieta": m["etykieta"]}
    if not ok:
        raise K83.K083Error("E_ZAMROZENIE", f"manifest v2: pliki zmienione po wpisie {zm}", od)
    return od


# ======================= K9v2: reguła strefy R-E3-4 v2 =======================
def regula_strefy_v2(t, P, karta_e3: dict, kp: float = KP_CAL) -> dict:
    v1 = K83.regula_strefy(t, P, karta_e3, kp)
    V, g, p0, T0 = v1["V_m3"], v1["gamma"], v1["p0_Pa"], v1["T0_K"]
    t, P = np.asarray(t, float), np.asarray(P, float)
    E = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(t))])
    p = p0 + (g - 1.0) * kp * E / V
    Tk = K67.szacunek_T_strefy(t, kp * P, p, V, T0, p0, g)
    Tk_max = float(np.max(Tk))
    lok = [a for a in K83.BOKI if v1["boki"][f"{a:g}"]["miesci_sie"] and v1["boki"][f"{a:g}"]["T_max_K"] <= K83.T_MAX_K]
    dom = [a for a in K83.BOKI if v1["boki"][f"{a:g}"]["miesci_sie"]]
    war = Tk_max <= K83.T_MAX_K
    bok = (min(lok) if lok else max(dom)) if war and dom else None
    Tb = v1["boki"][f"{bok:g}"]["T_max_K"] if bok is not None else None
    return {"status": f"bok {bok:g}" if bok is not None else "BLOCKED", "bok_m": bok, "warunek_komory": war,
            "T_komory_max_K": Tk_max, "T_komory_k_K": float(Tk[-1]), "T_max_reguly_K": K83.T_MAX_K, "bok_lokalny_istnieje": bool(lok),
            "T_max_boku_K": Tb, "lokalnie_poza_karta_gazu": bool(Tb is not None and Tb > K83.T_MAX_K), "a_max_m": v1["a_max_m"],
            "V_m3": V, "gamma": g, "p0_Pa": p0, "T0_K": T0, "kp": kp, "E_rek_T_J": v1["E_rek_T_J"], "E_rek_max_J": float(np.max(E)),
            "p_k_Pa": float(p[-1]), "etykieta": ETYKIETA_V2, "regula": REGULY_V2_REL, "manifest": MANIFEST_V2_REL}


# ======================= porównanie z K08.3 =======================
def porownanie_K083(out: Path, res: dict, root: Path) -> dict:
    r3 = _json(root / K083_REL / "results.json")

    def wczytaj(p: Path):
        d = np.loadtxt(p, delimiter=",", skiprows=1)
        return d[:, 0], d[:, 1]
    t3, P3 = wczytaj(root / K083_REL / "moc_TANAKA-E3.csv")
    tb, Pb = wczytaj(out / "moc_TANAKA-E3.csv")
    n = min(t3.size, tb.size)
    if np.max(np.abs(t3[:n] - tb[:n])) > 1e-12:
        raise K83.K083Error("E_SIATKA", "siatki rekordów K08.3 i K08.3b różne")
    dP = float(np.max(np.abs(Pb[:n] - P3[:n])))
    K3, Kb = r3["kontrole"], res["kontrole"]
    k5 = {k: {"K08.3": {x: K3["K5"]["kanaly"][k]["rozrzut_AB"][x] for x in ("max_px", "p95_px", "status")},
              "K08.3b": {x: Kb["K5"]["kanaly"][k]["rozrzut_AB"][x] for x in ("max_px", "p95_px", "status")}} for k in K83.KANALY}
    return {"przebieg_K083": K083_REL, "E_dol_K083_J": K3["K7"]["E_dol_J"], "E_dol_J": Kb["K7"]["E_dol_J"],
            "dE_dol_J": Kb["K7"]["E_dol_J"] - K3["K7"]["E_dol_J"], "dE_dol_wzgl": (Kb["K7"]["E_dol_J"] - K3["K7"]["E_dol_J"]) / K3["K7"]["E_dol_J"],
            "E_ENG_K083_J": K3["K7"]["E_ENG_J"], "E_ENG_J": Kb["K7"]["E_ENG_J"], "n_wspolnych": int(n), "max_abs_dP_W": dP,
            "max_abs_dP_udzial_Pmax": dP / float(np.max(Pb)), "K5": k5}


# ======================= przebieg =======================
def run(runs: Path, run_id: str | None = None, root: Path = ROOT) -> Path:
    import matplotlib
    import scipy
    from . import luk
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K08.3b-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    res = {"run_id": run_id, "stage": "K08",
           "increment": "K08.3b naprawa ekstrakcji rys. 2 Tanaki (P10b) i R-E3-4 v2 (K08.3c, P10c)",
           "rodzaj": f"przetworzenie jawnej publikacji; {K83.ETYKIETA}", "started": t0.isoformat(), "code_sha256": code_hash(),
           "env": env_versions() | {"matplotlib": matplotlib.__version__, "scipy": scipy.__version__, "pymupdf": fitz.VersionBind},
           "spec": {"file": SPEC_REL, "sha256": sha256_file(root / SPEC_REL)},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k08_3b"] + sys.argv[1:]), "kontrole": {}, "blad": None}
    K83.ODCZYTY.update(wywolania_obraz=0, wiersze_max=0)
    K = res["kontrole"]
    with luk.zapis_dostepu() as audyt:
        try:
            K83._przebieg(out, res, root)
            try:
                K["K12"] = {"status": "PASS"} | sprawdz_zamrozenie_v2(root / MANIFEST_V2_REL, root / K83.PRACA_REL, root)
                K["K12"]["wpis_przed_startem"] = dt.datetime.fromisoformat(K["K12"]["wpis_czas"]) < t0
                if not K["K12"]["wpis_przed_startem"]:
                    K["K12"]["status"] = "FAIL"
            except K83.K083Error as e:
                K["K12"] = {"status": "FAIL", "kod": e.kod, "opis": str(e), "odczyty": e.odczyty}
            w = res["_wykres"]
            res["strefa_R_E3_4_v2"] = regula_strefy_v2(w["t"], w["P"], _json(root / K83.KARTA_E3_REL))
            K["K9v2"] = {"status": "ZAPIS", "wynik": res["strefa_R_E3_4_v2"]["status"]}
            res["porownanie_K083"] = porownanie_K083(out, res, root)
        except Exception as e:  # zapis zamiast wywrócenia
            import traceback
            res["blad"] = f"{type(e).__name__}: {e}"
            res["blad_kod"] = getattr(e, "kod", None)
            res["blad_slad"] = traceback.format_exc()[-3000:]
    wyk = res.pop("_wykres", None)
    pl = list(audyt)
    res["audyt_otwarc"] = {"n": len(pl), "pod_tests": [p for p in pl if p.startswith("tests/")],
                           "oracle": [p for p in pl if "technical-oracles" in p], "pliki": pl}
    try:
        if wyk is not None:
            K83._plot(out, res, wyk)
    except Exception as e:  # brak obrazu wykrywa K11
        (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    K["K11"] = {"status": "PASS" if (not res["audyt_otwarc"]["pod_tests"] and not res["audyt_otwarc"]["oracle"]
                                     and (out / "K08_3.png").is_file() and res["blad"] is None) else "FAIL"}
    wymagane = ("K1", "K2", "K3", "K4", "K5", "K6", "K7", "K8", "K10", "K11")
    ok = res["blad"] is None and all(K.get(x, {}).get("status") == "PASS" for x in wymagane)
    ok_c = res["blad"] is None and K.get("K12", {}).get("status") == "PASS" and "strefa_R_E3_4_v2" in res
    res["odbior"] = {"T35": "PASS" if ok else "FAIL", "przebieg": "PASS" if ok else "FAIL",
                     "T35_K08_3c": "PASS" if ok_c else "FAIL", "R_E3_4": res.get("strefa_R_E3_4", {}).get("status"),
                     "R_E3_4_v2": res.get("strefa_R_E3_4_v2", {}).get("status")}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    out = run(Path(a.runs))
    r = _json(out / "results.json")
    print(json.dumps({"run": str(out), "odbior": r["odbior"], "blad": r["blad"],
                      "kontrole": {k: v.get("status") for k, v in r["kontrole"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
