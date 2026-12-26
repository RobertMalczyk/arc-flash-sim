"""K08.3d (P10b′): ekstrakcja B rys. 2 Tanaki z rozróżnieniem kreski linii zera i śladu krzywej przy zerze (k08_3.slad_zera_B),
nowy rekord moc_TANAKA-E3 na pełnym oknie, reguła R-E3-4 v2 przeliczona z energią rekordu (zamrożenie v2 bez zmian).

Kryteria: raporty/K08_3d_specyfikacja.md (K1–K11 jak K08.3 bez zmian progów; K12 zamrożenie v2; K9v2 zapis; K13 pełne okno).
Uruchomienie:  python -X utf8 -m arcflash.k08_3d [--runs runs]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import fitz
import numpy as np

from . import k03_4 as K34
from . import k08_3 as K83
from . import k08_3b as KB
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

SPEC_REL = "raporty/K08_3d_specyfikacja.md"
K083B_REL = "runs/K08.3b-20261214T092248-a8d6446f"
K083_REL = KB.K083_REL


def _json(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ======================= K13: pełne okno rekordu =======================
def pelne_okno(A_U: dict, A_I: dict, B_U: dict, B_I: dict) -> dict:
    """T z obu ekstrakcji = T z samej A (B nie skraca okna), ścieżki B kanałów U, I zaczynają się w t ≤ 0 (spec. §3 K13)."""
    T_AB = K34.koniec_okna(A_U["t"], A_I["t"], B_U["t"], B_I["t"])
    T_A = K34.koniec_okna(A_U["t"], A_I["t"])
    t0 = {"B_U": float(np.min(B_U["t"])), "B_I": float(np.min(B_I["t"]))}
    konce = {k: float(np.max(v["t"])) for k, v in (("A_U", A_U), ("A_I", A_I), ("B_U", B_U), ("B_I", B_I))}
    ok = abs(T_AB - T_A) <= 1e-12 and all(v <= 0.0 for v in t0.values())
    return {"status": "PASS" if ok else "FAIL", "T_s": T_AB, "T_A_s": T_A, "poczatki_B_s": t0, "konce_s": konce,
            "n_rekordu": int(round(T_AB / K34.H_S)) + 1}


# ======================= porównanie z poprzednim przebiegiem =======================
def porownanie(out: Path, res: dict, root: Path, rel: str) -> dict:
    rp = _json(root / rel / "results.json")

    def wczytaj(p: Path):
        d = np.loadtxt(p, delimiter=",", skiprows=1)
        return d[:, 0], d[:, 1]
    tp, Pp = wczytaj(root / rel / "moc_TANAKA-E3.csv")
    tn, Pn = wczytaj(out / "moc_TANAKA-E3.csv")
    n = min(tp.size, tn.size)
    if np.max(np.abs(tp[:n] - tn[:n])) > 1e-12:
        raise K83.K083Error("E_SIATKA", f"siatki rekordów {rel} i bieżącego różne")
    dP = float(np.max(np.abs(Pn[:n] - Pp[:n])))
    Kp, Kn = rp["kontrole"], res["kontrole"]
    pola = ("max_px", "p95_px", "n_A", "n_B", "status")
    k5 = {k: {"poprzedni": {x: Kp["K5"]["kanaly"][k]["rozrzut_AB"][x] for x in pola},
              "biezacy": {x: Kn["K5"]["kanaly"][k]["rozrzut_AB"][x] for x in pola}} for k in K83.KANALY}
    return {"przebieg": rel, "E_dol_poprz_J": Kp["K7"]["E_dol_J"], "E_dol_J": Kn["K7"]["E_dol_J"],
            "dE_dol_J": Kn["K7"]["E_dol_J"] - Kp["K7"]["E_dol_J"], "dE_dol_wzgl": (Kn["K7"]["E_dol_J"] - Kp["K7"]["E_dol_J"]) / Kp["K7"]["E_dol_J"],
            "E_ENG_poprz_J": Kp["K7"]["E_ENG_J"], "E_ENG_J": Kn["K7"]["E_ENG_J"], "okno_poprz_s": Kp["K8"]["okno_s"], "okno_s": Kn["K8"]["okno_s"],
            "n_rek_poprz": int(tp.size), "n_rek": int(tn.size), "n_wspolnych": int(n), "max_abs_dP_W": dP,
            "max_abs_dP_udzial_Pmax": dP / float(np.max(Pn)), "K5": k5}


# ======================= przebieg =======================
def run(runs: Path, run_id: str | None = None, root: Path = ROOT) -> Path:
    import matplotlib
    import scipy
    from . import luk
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K08.3d-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    res = {"run_id": run_id, "stage": "K08",
           "increment": "K08.3d identyfikacja kresek linii zera w ekstrakcji B, rekord moc_TANAKA-E3 na pełnym oknie (P10b′)",
           "rodzaj": f"przetworzenie jawnej publikacji; {K83.ETYKIETA}", "started": t0.isoformat(), "code_sha256": code_hash(),
           "env": env_versions() | {"matplotlib": matplotlib.__version__, "scipy": scipy.__version__, "pymupdf": fitz.VersionBind},
           "spec": {"file": SPEC_REL, "sha256": sha256_file(root / SPEC_REL)},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k08_3d"] + sys.argv[1:]), "kontrole": {}, "blad": None}
    K83.ODCZYTY.update(wywolania_obraz=0, wiersze_max=0)
    K = res["kontrole"]
    with luk.zapis_dostepu() as audyt:
        try:
            K83._przebieg(out, res, root)
            try:
                K["K12"] = {"status": "PASS"} | KB.sprawdz_zamrozenie_v2(root / KB.MANIFEST_V2_REL, root / K83.PRACA_REL, root)
                K["K12"]["wpis_przed_startem"] = dt.datetime.fromisoformat(K["K12"]["wpis_czas"]) < t0
                if not K["K12"]["wpis_przed_startem"]:
                    K["K12"]["status"] = "FAIL"
            except K83.K083Error as e:
                K["K12"] = {"status": "FAIL", "kod": e.kod, "opis": str(e), "odczyty": e.odczyty}
            w = res["_wykres"]
            A, B = w["A"], w["B"]
            K["K13"] = pelne_okno(A["TANAKA-E3-u"], A["TANAKA-E3-i"], B["TANAKA-E3-u"], B["TANAKA-E3-i"])
            res["strefa_R_E3_4_v2"] = KB.regula_strefy_v2(w["t"], w["P"], _json(root / K83.KARTA_E3_REL))
            K["K9v2"] = {"status": "ZAPIS", "wynik": res["strefa_R_E3_4_v2"]["status"]}
            res["porownanie_K083b"] = porownanie(out, res, root, K083B_REL)
            res["porownanie_K083"] = porownanie(out, res, root, K083_REL)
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
    wymagane = ("K1", "K2", "K3", "K4", "K5", "K6", "K7", "K8", "K10", "K11", "K12", "K13")
    ok = res["blad"] is None and all(K.get(x, {}).get("status") == "PASS" for x in wymagane)
    res["odbior"] = {"T35": "PASS" if ok else "FAIL", "przebieg": "PASS" if ok else "FAIL",
                     "R_E3_4": res.get("strefa_R_E3_4", {}).get("status"), "R_E3_4_v2": res.get("strefa_R_E3_4_v2", {}).get("status")}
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
