"""Przebieg K10.2 — klapa M11 w sprzężeniu z OpenFOAM (TECH V2 CFD): T12, wiersz zakresu K10.

Uruchomienie:  python -X utf8 -m arcflash.k10_2 [--runs runs] [--dev]
Kryteria: raporty/K10_2_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/K10_2_wzorzec.json).
Biegi: P1 (Δt_c 0,25 ms) i P2 (0,125 ms) równolegle; po P1 z jego chwil zatrzymanych: P1s (restart), P1r (wymuszone ponowienie),
R (duży Δt_c, odzysk przez połowienie), Npt (metoda K09.2: p_t średniej komory, bez relaksacji; informacyjnie), D (próba różnicowa źródła pracy). X w `X/`.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np

from . import bilans_pary as BP
from . import cfd
from . import klapa_cfd as KC
from . import port as M12
from . import port_cfd
from . import przypadek_pary as PP
from . import sprzezenie as SP
from . import zawias as M11
from .k00 import ROOT, code_hash, env_versions
from .k05_1 import _jsonable
from .manifest import sha256_file

FIX = "inputs/fixture_TECH/K10_2"
KARTA_REL = f"{FIX}/case_P.json"
SPEC_REL = "raporty/K10_2_specyfikacja.md"
KORZEN_WSL = "arcflash_k10_2"
SZABLON_RELS = [f"inputs/fixture_TECH/T41/szablon/{p}" for p in ("system/fvSchemes", "system/fvSolution", "constant/turbulenceProperties")]
K101_P1_REL = "runs/K10.1-20261208T212203-021ca695/biegi/P1/historia.csv"     # 0D, tylko informacyjnie (wykres)
CONFIG = {"P1": {"kroki": 8}, "P2": {"kroki": 4},
          "P1s": {"start_s": 0.035, "koniec_s": 0.04, "kroki": 8},
          "R": {"start_s": 0.03, "koniec_s": 0.04, "kroki": 320},
          "Npt": {"start_s": 0.045, "koniec_s": 0.08, "kroki": 8, "metoda": {"stan_prawa": "spietrzenia", "relaksacja": False}},
          "P1r": {"kroki": 8}, "D": {"kroki": 8}}
BLEDY = (KC.KlapaCfdError, SP.SprzezenieError, port_cfd.PortCfdError, M11.ZawiasError, M12.PortError)


def wejscia() -> list[str]:
    k = json.loads((ROOT / KARTA_REL).read_text(encoding="utf-8"))
    return [KARTA_REL, k["karta_gazu"], k["klapa"]["karta_zawiasu"]] + SZABLON_RELS


def karty(karta_rel: str = KARTA_REL, zawias_dict: dict | None = None) -> tuple[dict, M11.Karta]:
    k = PP.karta(ROOT / karta_rel)
    kz_path = ROOT / k["tech"]["klapa"]["karta_zawiasu"]
    kz = M11.karta_z_dict(zawias_dict, "X") if zawias_dict is not None else M11.karta_z_pliku(kz_path)
    if abs(kz.A_max_m2 - k["port"].A_m2) > 1e-12 * kz.A_max_m2:
        raise KC.KlapaCfdError("E_PARAMETR", f"A portu karty gazu {k['port'].A_m2} ≠ A_max klapy {kz.A_max_m2}")
    return k, kz


def uklad(k: dict, kz: M11.Karta, A_platu: float, metoda: dict | None = None) -> KC.Uklad:
    t = k["tech"]
    zr = t["zrodlo"]
    if zr.get("region") != k["port"].a:
        raise KC.KlapaCfdError("E_PARAMETR", f"źródło tylko w komorze a ({k['port'].a}), jest {zr.get('region')!r}")
    pl = t["port"]["platy"]
    return KC.Uklad(k["port"].a, k["port"].b, pl[k["port"].a], pl[k["port"].b], dict(k["V"]), k["gamma"], k["R"], k["port"].Cd, A_platu,
                    float(t["cfd"]["dt_s"]), float(zr["Q_W"]), float(zr["okno_s"][0]), float(zr["okno_s"][1]),
                    **(metoda if metoda is not None else t["sprzezenie"]))


def _i(t: float, dt_s: float) -> int:
    i = int(round(t / dt_s))
    if abs(i * dt_s - t) > 1e-9 * max(dt_s, abs(t)):
        raise KC.KlapaCfdError("E_PARAMETR", f"chwila {t} niewyrównana do kroku {dt_s}")
    return i


# ======================= jeden bieg sprzężony =======================
def bieg(ident: str, out: Path, run_id: str, kroki: int, koniec_s: float | None = None, restart: dict | None = None,
         wymus=frozenset(), metoda: dict | None = None, jednostka: str = port_cfd.JEDNOSTKA, V_mnoznik: float = 1.0, zawias_dict: dict | None = None,
         karta_rel: str = KARTA_REL, po_przygotowaniu=None) -> dict:
    """restart: {"case": katalog przypadku źródłowego (Windows), "stan": plik stan_<chwila>.json, "sha256": skrót pliku stanu lub None}."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"id": ident, "kroki_odcinka": kroki, "restart": {a: str(b) for a, b in (restart or {}).items()}, "wymus": sorted(wymus),
           "metoda": metoda, "jednostka": jednostka}
    pw, petla, case_wsl = None, None, None
    try:
        k, kz = karty(karta_rel, zawias_dict)
        c = k["tech"]["cfd"]
        dt_s, prec = float(c["dt_s"]), int(c["time_precision"])
        co = _i(float(c["zapis_pol_co_s"]), dt_s)
        i_konca = _i(float(c["okno_s"][1]) if koniec_s is None else koniec_s, dt_s)
        pw = SP.Powloka()
        res["openfoam"] = pw.wersja
        case_wsl = f"{pw.home}/{KORZEN_WSL}/{run_id}/{ident}/case"
        prz = SP.przygotuj(pw, k, case_wsl)
        A_pl = prz["para"]["A_m2"]
        u = uklad(k, kz, A_pl, metoda)
        V_siatki = {z: v["V_siatki_m3"] * (V_mnoznik if z == u.a else 1.0) for z, v in prz["objetosci"].items()}
        gaz = KC.GazCFD(pw, k, case_wsl, prz, dt_s, prec, co)
        if po_przygotowaniu:
            po_przygotowaniu(gaz)
        if restart:
            S0, meta = KC.wczytaj_stan(restart["stan"], restart.get("sha256"))
            src = Path(restart["case"]) / S0.chwila
            kod, w = pw.run(f"cp -r '{cfd.wslpath(src)}' '{case_wsl}/{S0.chwila}'")
            if kod != 0:
                raise KC.KlapaCfdError("E_RESTART", f"brak katalogu czasu {src}")
            sha = gaz.pliki_sha(S0.chwila)
            if sha != meta["pliki_sha256"]:
                zle = sorted(f for f in set(sha) | set(meta["pliki_sha256"]) if sha.get(f) != meta["pliki_sha256"].get(f))
                raise KC.KlapaCfdError("E_RESTART", f"pliki chwili {S0.chwila} niezgodne ze stanem zapisanym: {zle}")
            st, lok = gaz.stany(S0.chwila)
            S0 = KC.Stan(S0.i, S0.chwila, st, lok, S0.zawias, S0.W_oczek, S0.nr)
            res["restart_pliki_zgodne"] = True
        else:
            st, lok = gaz.stany("0")
            S0 = KC.Stan(0, "0", st, lok, M11.stan_poczatkowy(kz), (0.0, 0.0), 0)
        k_cd = copy.deepcopy(k)
        petla = KC.Petla(gaz, u, kz, kz.prog_Pa, k_cd=k_cd, V_siatki=V_siatki, wymus=frozenset(wymus), jednostka=jednostka, etykieta=ident)
        (out / "stany").mkdir(exist_ok=True)
        stany = {}

        def zapis(S: KC.Stan):
            if S.i % co == 0:
                f = out / "stany" / f"stan_{S.chwila}.json"
                stany[S.chwila] = {"plik": f.name, "sha256": KC.zapisz_stan(S, gaz.pliki_sha(S.chwila), f, {"run_id": run_id, "bieg": ident}),
                                   "i": S.i, "nr": S.nr}

        if not restart:
            zapis(S0)
        r = petla.bieg(S0, i_konca, kroki, zapis_stanu=zapis)
        res |= {"status": "OBLICZONE", "wynik": r, "stany": stany, "uklad": {"A_platu_m2": A_pl, "V_siatki_m3": V_siatki, "stan_prawa": u.stan_prawa, "relaksacja": u.relaksacja,
                                                                             "Cd": u.Cd, "dt_s": dt_s, "m_skala_kg_s": petla.m_skala},
                "kontrole": {"objetosci": prz["objetosci"], "para": prz["para"], "checkMesh_ok": prz["checkMesh_ok"], "n_komorek": prz["n_komorek"]}}
    except BLEDY as e:
        res |= {"status": "ODMOWA", "kod": e.kod, "komunikat": str(e)}
    finally:
        if petla is not None:
            try:
                KC.zapisz_csv(petla.ksiega, out / "ksiega.csv")
                KC.zapisz_csv(petla.historia, out / "historia.csv")
                KC.zapisz_csv(petla.iteracje, out / "iteracje.csv")
                KC.zapisz_csv(petla.zdarzenia, out / "zdarzenia.csv")
                with open(out / "wejscia.jsonl", "w", encoding="utf-8", newline="\n") as f:
                    for w_ in petla.wejscia:
                        f.write(json.dumps(w_, ensure_ascii=False) + "\n")
            except Exception as ex:  # noqa: BLE001 — kopia przypadku musi powstać mimo błędu zapisu
                res["blad_zapisu"] = repr(ex)
            res["biegi_solvera"] = petla.biegi_solvera
        else:
            res["biegi_solvera"] = 0
        if pw is not None:
            if case_wsl:
                dest = cfd.wslpath(out / "case")
                pw.run(f"if [ -d '{case_wsl}' ]; then cd '{case_wsl}' && if [ -d postProcessing ]; then tar czf postProcessing.tar.gz "
                       f"postProcessing && rm -rf postProcessing; fi && rm -f log.odcinek && mkdir -p '{dest}' && cp -r . '{dest}/' && cd ~ && "
                       f"rm -rf '{case_wsl}'; fi", timeout=900)
            pw.close()
    (out / "bieg.json").write_text(json.dumps(_jsonable(res), indent=1, ensure_ascii=False, default=str), encoding="utf-8", newline="\n")
    return res


# ======================= ocena (z plików na dysku) =======================
def czytaj(bdir: Path) -> dict:
    bdir = Path(bdir)
    d = {"ksiega": KC.wczytaj_csv(bdir / "ksiega.csv"), "historia": KC.wczytaj_csv(bdir / "historia.csv"),
         "iteracje": KC.wczytaj_csv(bdir / "iteracje.csv"), "bieg": json.loads((bdir / "bieg.json").read_text(encoding="utf-8"))}
    f = bdir / "wejscia.jsonl"
    d["wejscia"] = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()] if f.exists() else []
    return d


def proba_przyjeta(iteracje: list, r: dict) -> list:
    """Wiersze ostatniej próby (od wiersza „start”) kroku r z dziennika iteracji."""
    rows = [x for x in iteracje if x["nr"] == r["krok"] and x["i_od"] == r["i_od"] and x["i_do"] == r["i_do"] and x["k"] >= 0]
    starts = [j for j, x in enumerate(rows) if x["status"] == "start"]
    return rows[starts[-1]:] if starts else []


def reszty(d: dict, kz: M11.Karta, tol: float = KC.TOL) -> dict:
    """(a): reszty przyjętego kandydata liczone od nowa z A_k i Δp_k dwóch ostatnich wierszy próby (start = A⁰, Δp⁰)."""
    mx_a, mx_p, zle, it = 0.0, 0.0, [], []
    for r in d["ksiega"]:
        g = proba_przyjeta(d["iteracje"], r)
        if len(g) < 2 or g[-1]["k"] != r["iteracje"]:
            zle.append(r["krok"])
            continue
        rA = abs(g[-1]["A_k"] - g[-2]["A_k"]) / kz.A_max_m2
        rp = abs(g[-1]["dp_k"] - g[-2]["dp_k"]) / kz.prog_Pa
        mx_a, mx_p = max(mx_a, rA), max(mx_p, rp)
        it.append(r["iteracje"])
        if not (rA <= tol and rp <= tol):
            zle.append(r["krok"])
    out = {"kroki": len(d["ksiega"]), "max_r_A": mx_a, "max_r_p": mx_p, "tol": tol, "max_iteracji": max(it, default=0),
           "srednio_iteracji": float(np.mean(it)) if it else 0.0, "poziomy": {str(p): sum(1 for r in d["ksiega"] if r["poziom"] == p) for p in range(4)}}
    return out | ({"status": "FAIL", "kod": "E_RESZTY", "kroki_zle": zle[:20]} if zle else {"status": "PASS"})


def serie_biegu(bdir: Path, dt_s: float, n_krokow: int) -> dict:
    s = BP.serie(Path(bdir) / "case")
    for obj in s:
        BP.ciaglosc(s[obj]["t"], dt_s, n_krokow, obj)
    return s


def poczatek(bdir: Path, k: dict) -> dict:
    from .k09_2 import poczatek as p0
    return p0(Path(bdir) / "case", k)


def bilans(d: dict, s: dict, p0: dict, k: dict, dt_s: float) -> dict:
    """T08 CFD z źródłami (Q̇ w a, praca −W₁ w a, +W₂ w b z księgi) i transport pary (T43 M1, M2) w każdej przyjętej chwili."""
    K = d["ksiega"]
    a, b = k["port"].a, k["port"].b
    pl = k["tech"]["port"]["platy"]
    g, cp = k["gamma"], k["gamma"] * k["R"] / (k["gamma"] - 1.0)
    t = s[a]["t"]
    idx = np.array([int(round(r["i_do"])) - 1 for r in K])
    if np.any(np.abs(t[idx] - np.array([r["t_do"] for r in K])) > 0.5e-11 * np.array([r["t_do"] for r in K]) + 1e-15):
        raise BP.BilansParyError("E_CIAGLOSC", "chwile księgi bez kroku w seriach")
    dM = np.cumsum([r["dM_kg"] for r in K])
    M = np.cumsum([abs(r["dM_kg"]) for r in K])
    Qc = np.cumsum([r["Q_J"] for r in K])
    W1c = np.cumsum([r["W1_zast_J"] for r in K])
    W2c = np.cumsum([r["W2_zast_J"] for r in K])
    E_sk = max(float(Qc[-1]), float(np.sum([abs(r["dH_J"]) for r in K]) + np.sum([abs(r["W_J"]) for r in K])))
    out, zm = {"E_skala_J": E_sk, "M_przetransportowana_kg": float(M[-1]), "komory": {}}, {}
    for z, src in ((a, Qc - W1c), (b, W2c)):
        p = pl[z]
        m = BP.kolumna(s, z, "volIntegrate(rho)")[idx]
        E = (BP.kolumna(s, z, "volIntegrate(p)") / (g - 1.0) + BP.kolumna(s, f"{z}_K", "weightedVolIntegrate(K)"))[idx]
        Fm = (np.cumsum(BP.kolumna(s, p, "sum(phi)")) * dt_s)[idx]
        Fe = (np.cumsum(cp * BP.kolumna(s, f"{p}_h", "weightedSum(T)") + BP.kolumna(s, f"{p}_h", "weightedSum(K)")) * dt_s)[idx]
        rm = np.abs(m - p0[z]["m0"] + Fm) / max(p0[z]["m0"], float(M[-1]))
        re = np.abs(E - p0[z]["E0"] + Fe - src) / E_sk
        zm[z] = (m, E, Fm, Fe, src)
        out["komory"][z] = {"max_rm": float(rm.max()), "max_re": float(re.max()), "t_max_re_s": float(t[idx][np.argmax(re)])}
    mt = sum(zm[z][0] for z in zm)
    Et = sum(zm[z][1] - zm[z][4] for z in zm)
    Ft, Fet = sum(zm[z][2] for z in zm), sum(zm[z][3] for z in zm)
    m0 = sum(p0[z]["m0"] for z in zm)
    E0 = sum(p0[z]["E0"] for z in zm)
    out["domena"] = {"max_rm": float((np.abs(mt - m0 + Ft) / max(m0, float(M[-1]))).max()), "max_re": float((np.abs(Et - E0 + Fet) / E_sk).max())}
    j = np.nonzero(M > 0)[0]
    Ca, Cb = zm[a][2], zm[b][2]
    out["T43"] = {"max_M1": float((np.abs(Ca + Cb)[j] / M[j]).max()) if j.size else None,
                  "max_M2_a": float((np.abs(Ca - dM)[j] / M[j]).max()) if j.size else None,
                  "max_M2_b": float((np.abs(Cb + dM)[j] / M[j]).max()) if j.size else None}
    wm = max([v["max_rm"] for v in out["komory"].values()] + [out["domena"]["max_rm"]])
    we = max([v["max_re"] for v in out["komory"].values()] + [out["domena"]["max_re"]])
    out["T08"] = {"max_rm": wm, "max_re": we, "limit_m": BP.LIMIT_M, "limit_e": BP.LIMIT_E,
                  "status": "FAIL" if not wm <= BP.LIMIT_M else "FAIL" if not we <= BP.LIMIT_E else "PASS",
                  "kod": "E_BILANS_MASY" if not wm <= BP.LIMIT_M else "E_BILANS" if not we <= BP.LIMIT_E else None}
    t43 = out["T43"]
    ok43 = t43["max_M1"] is not None and t43["max_M1"] <= BP.LIMIT_T43 and max(t43["max_M2_a"], t43["max_M2_b"]) <= BP.LIMIT_T43
    t43["status"] = "PASS" if ok43 else "FAIL"
    return out


def _fv(txt: str) -> dict:
    """fvOptions odcinka → {nazwa: q̇ᵥ}."""
    import re
    # tylko bloki źródeł (wcześniejsza wersja łapała nagłówek FoamFile jako nazwę pierwszego źródła)
    return {m.group(1): float(m.group(2)) for m in re.finditer(r"^(\w+)\n\{\s*type\s+scalarSemiImplicitSource;.*?explicit\s+([^\s;]+);",
                                                                txt, re.S | re.M)}


def praca_raz(d: dict, k: dict) -> dict:
    """W₁ − W₂ = W M11 w każdym kroku; źródło odcinka n+1 = W kroku n (fvOptions vs księga); Σ zastosowane + oczekująca = Σ W."""
    K, wej = d["ksiega"], {w["krok"]: w["pliki"] for w in d["wejscia"]}
    a, b = k["port"].a, k["port"].b
    skala = max([abs(r["W1_J"]) for r in K] + [1e-300])
    e_strony = max([abs((r["W1_J"] - r["W2_J"]) - r["W_J"]) / skala for r in K] + [0.0])
    e_zast, W_prev = 0.0, None
    for r in K:
        q = _fv(wej[r["krok"]]["constant/fvOptions"])
        W1_f, W2_f = -q["praca_klapy_a"] * k["V"][a] * r["dt"], q["praca_klapy_b"] * k["V"][b] * r["dt"]
        e_zast = max(e_zast, abs(W1_f - r["W1_zast_J"]) / skala, abs(W2_f - r["W2_zast_J"]) / skala)
        if W_prev is not None:
            e_zast = max(e_zast, abs(r["W1_zast_J"] - W_prev[0]) / skala, abs(r["W2_zast_J"] - W_prev[1]) / skala)
        W_prev = (r["W1_J"], r["W2_J"])
    ocz = d["bieg"]["wynik"]["W_oczekujaca_J"]
    s1 = sum(r["W1_zast_J"] for r in K) + ocz[0] - (K[0]["W1_zast_J"] if K else 0.0)
    e_suma = abs(s1 - sum(r["W1_J"] for r in K)) / skala
    out = {"max_e_strony": e_strony, "max_e_zastosowana": e_zast, "e_suma": e_suma, "W_M11_J": sum(r["W_J"] for r in K),
           "W1_suma_J": sum(r["W1_J"] for r in K), "W2_suma_J": sum(r["W2_J"] for r in K), "W_oczekujaca_J": ocz, "tol": 1e-12}
    return out | {"status": "PASS" if max(e_strony, e_zast, e_suma) <= 1e-12 else "FAIL"}


def przebieg(d: dict, kz: M11.Karta) -> dict:
    K = d["ksiega"]
    zw = [r for r in K if "zwolnienie" in r["zdarzenia"]]
    ko = [r for r in K if "kontakt" in r["zdarzenia"]]
    eA = max([abs(r["A"] - M11.A_geo(r["theta"], kz)) / kz.A_max_m2 for r in K] + [0.0])
    return {"zwolnienie_s": [float(r["zdarzenia"].split("zwolnienie@")[1].split(";")[0]) for r in zw], "kontakt_s":
            [float(r["zdarzenia"].split("kontakt@")[1].split(";")[0]) for r in ko], "max_theta_rad": max(r["theta"] for r in K),
            "theta_max_rad": kz.theta_max_rad, "max_e_A_geo": eA, "ksiega": KC.sprawdz_ksiege(K, d["historia"])}


def piki(d: dict, s: dict, p0: dict, k: dict) -> dict:
    a, b = k["port"].a, k["port"].b
    K = d["ksiega"]
    m = np.array([0.5 * (r["mdot_s"] + r["mdot_e"]) for r in K])
    t = s[a]["t"]
    pa = BP.kolumna(s, a, "volIntegrate(p)") / p0[a]["V"]
    pb = BP.kolumna(s, b, "volIntegrate(p)") / p0[b]["V"]
    zw = [float(r["zdarzenia"].split("zwolnienie@")[1].split(";")[0]) for r in K if "zwolnienie" in r["zdarzenia"]] or [0.0]
    po = t >= zw[0]
    return {"pik_mdot_kg_s": float(np.max(np.abs(m))), "pik_p_a_Pa": float(pa.max()), "max_dp_po_zwolnieniu_Pa": float((pa - pb)[po].max()),
            "max_dp_panelu_Pa": max(r["dp_panel_Pa"] for r in K)}


def porownaj_ksiegi(A: list, B: list, kroki: list) -> dict:
    """Wiersze księgi o numerach `kroki` z A i B: wszystkie liczby bitowo równe (i względnie ≤1e-12 informacyjnie)."""
    ia, ib = {r["krok"]: r for r in A}, {r["krok"]: r for r in B}
    bitowo, e = True, 0.0
    for n in kroki:
        ra, rb = ia.get(n), ib.get(n)
        if ra is None or rb is None:
            return {"status": "FAIL", "powod": f"brak kroku {n}"}
        for c, v in ra.items():
            if c in ("ponowienia", "iteracje"):
                continue
            w = rb.get(c)
            if isinstance(v, float) and isinstance(w, float):
                if v != w:
                    bitowo = False
                    e = max(e, abs(v - w) / max(abs(v), abs(w), 1e-300))
            elif v != w:
                bitowo = False
                e = max(e, 1.0)
    return {"status": "PASS" if e <= 1e-12 else "FAIL", "bitowo": bitowo, "max_e": e, "kroki": [min(kroki), max(kroki)]}


# ======================= biegi zależne od P1 =======================
def _stany_P1(p1: Path) -> dict:
    return json.loads((Path(p1) / "bieg.json").read_text(encoding="utf-8"))["stany"]


def _restart(p1: Path, chwila: str, st: dict) -> dict:
    return {"case": Path(p1) / "case", "stan": Path(p1) / "stany" / st[chwila]["plik"], "sha256": st[chwila]["sha256"]}


def wybor_P1r(p1: Path) -> dict:
    K = KC.wczytaj_csv(Path(p1) / "ksiega.csv")
    st = _stany_P1(p1)
    j = max(K, key=lambda r: abs(r["dM_kg"]))
    przed = max((c for c, v in st.items() if v["i"] <= j["i_od"]), key=lambda c: st[c]["i"])
    po = min((c for c, v in st.items() if v["i"] >= j["i_do"]), key=lambda c: st[c]["i"])
    return {"krok": j["krok"], "start": przed, "koniec": po, "koniec_s": st[po]["i"] * float(K[0]["dt"]) / (K[0]["i_do"] - K[0]["i_od"])}


def wybor_D(p1: Path) -> str:
    st = _stany_P1(p1)
    H = {round(h["i"]): h for h in KC.wczytaj_csv(Path(p1) / "historia.csv")}
    return max((c for c, v in st.items() if v["i"] in H), key=lambda c: abs(H[st[c]["i"]]["W1_oczek_J"]))


def _dat_koniec(case: Path, obj: str, chwila: str) -> dict:
    f = Path(case) / "postProcessing" / obj / chwila
    fs = sorted(f.glob("*.dat"))
    lines = fs[0].read_text(encoding="utf-8").splitlines()
    kol = [x.strip() for x in [x for x in lines if x.startswith("# Time")][0][1:].split("\t") if x.strip()]
    v = np.array([[float(y) for y in x.split()] for x in lines if x.strip() and not x.startswith("#")])
    return {"kol": kol, "v": v}


def _proba_D_wykonaj(out: Path, run_id: str, p1: Path) -> dict:
    """D: ten sam odcinek z pracą klapy (wejścia P1) i bez niej, od chwili zatrzymanej z największym W₁ oczekującym."""
    k, kz = karty()
    c = wybor_D(p1)
    st = _stany_P1(p1)
    S0, meta = KC.wczytaj_stan(Path(p1) / "stany" / st[c]["plik"], st[c]["sha256"])
    wej = {w["krok"]: w["pliki"] for w in (json.loads(x) for x in (Path(p1) / "wejscia.jsonl").read_text(encoding="utf-8").splitlines() if x)}
    pliki = wej[S0.nr + 1]
    q = _fv(pliki["constant/fvOptions"])
    pw = SP.Powloka()
    case_wsl = f"{pw.home}/{KORZEN_WSL}/{run_id}/D/case"
    res = {"chwila": c, "krok": S0.nr + 1}
    try:
        prz = SP.przygotuj(pw, k, case_wsl)
        g, cp = k["gamma"], k["gamma"] * k["R"] / (k["gamma"] - 1.0)
        dt_s, prec = float(k["tech"]["cfd"]["dt_s"]), int(k["tech"]["cfd"]["time_precision"])
        gaz = KC.GazCFD(pw, k, case_wsl, prz, dt_s, prec, 10 ** 9)
        pw.run(f"cp -r '{cfd.wslpath(Path(p1) / 'case' / S0.chwila)}' '{case_wsl}/{S0.chwila}'")
        if gaz.pliki_sha(S0.chwila) != meta["pliki_sha256"]:
            raise KC.KlapaCfdError("E_RESTART", "D: pliki chwili niezgodne")
        st0, lok0 = gaz.stany(S0.chwila)
        S0 = KC.Stan(S0.i, S0.chwila, st0, lok0, S0.zawias, S0.W_oczek, S0.nr)
        n = int(k["tech"]["cfd"]["kroki_odcinka"])
        E = {}
        for wariant in ("z_praca", "bez_pracy"):
            pl = dict(pliki)
            if wariant == "bez_pracy":
                pl["constant/fvOptions"] = pl["constant/fvOptions"].replace(f"explicit    {q['praca_klapy_a']!r};", "explicit    0.0;").replace(
                    f"explicit    {q['praca_klapy_b']!r};", "explicit    0.0;")
            gaz.proba(S0, S0.i + n, pl, {}, f"D {wariant}")
            E[wariant] = {}
            dd = Path(out) / wariant
            dd.mkdir(parents=True, exist_ok=True)
            (dd / "fvOptions").write_text(pl["constant/fvOptions"], encoding="utf-8", newline="\n")
            for z in (k["port"].a, k["port"].b):
                p = k["tech"]["port"]["platy"][z]
                for obj in (z, f"{z}_K", f"{p}_h"):          # serie odcinka na dysk: test liczy ΔE z plików
                    fs = sorted((gaz.case / "postProcessing" / obj / S0.chwila).glob("*.dat"))
                    (dd / f"{obj}.dat").write_bytes(fs[0].read_bytes())
                v1, vK = _dat_koniec(gaz.case, z, S0.chwila), _dat_koniec(gaz.case, f"{z}_K", S0.chwila)
                h = _dat_koniec(gaz.case, f"{p}_h", S0.chwila)
                Ez = v1["v"][-1, v1["kol"].index("volIntegrate(p)")] / (g - 1.0) + vK["v"][-1, vK["kol"].index("weightedVolIntegrate(K)")]
                Fe = float(np.sum(cp * h["v"][:, h["kol"].index("weightedSum(T)")] + h["v"][:, h["kol"].index("weightedSum(K)")]) * dt_s)
                E[wariant][z] = float(Ez + Fe)
            gaz.cofnij(S0)
        W1, W2 = S0.W_oczek
        dEa = E["z_praca"][k["port"].a] - E["bez_pracy"][k["port"].a]
        dEb = E["z_praca"][k["port"].b] - E["bez_pracy"][k["port"].b]
        ea, eb = abs(dEa + W1) / abs(W1), abs(dEb - W2) / abs(W2)
        res |= {"W1_J": W1, "W2_J": W2, "dE_a_J": dEa, "dE_b_J": dEb, "e_a": ea, "e_b": eb, "tol": 0.01,
                "fvOptions_q": q, "status": "PASS" if max(ea, eb) <= 0.01 else "FAIL"}
    except BLEDY as e:
        res |= {"status": "ODMOWA", "kod": e.kod, "komunikat": str(e)}
    finally:
        pw.run(f"rm -rf '{case_wsl}'")
        pw.close()
    return res


# ======================= przypadki błędne =======================
def _probuj(fn) -> dict:
    try:
        return {"odmowa": False, "wynik": fn()}
    except Exception as e:  # noqa: BLE001 — zapis z kodem, ocenia test
        return {"odmowa": True, "kod": getattr(e, "kod", None) or f"WYJATEK_{type(e).__name__}", "komunikat": str(e)}


def przypadki_bledne(out: Path, run_id: str, p1: Path) -> dict:
    import shutil
    X = Path(out) / "X"
    X.mkdir(parents=True, exist_ok=True)
    k, kz = karty()
    zaw = json.loads((ROOT / k["tech"]["klapa"]["karta_zawiasu"]).read_text(encoding="utf-8"))
    st = _stany_P1(p1)
    zad = {"X1": dict(zawias_dict={**zaw, "Cd": 0.8}, koniec_s=0.00025), "X2": dict(jednostka="m3/s", koniec_s=0.00025),
           "X3": dict(V_mnoznik=1.01, koniec_s=0.00025)}
    c4 = sorted(st, key=lambda c: st[c]["i"])[1]
    src4 = X / "X4" / "src"
    shutil.copytree(Path(p1) / "case" / c4, src4 / c4)
    f = src4 / c4 / "p"
    b = bytearray(f.read_bytes())
    j = b.index(b"internalField") + 40
    b[j] = ord("7") if b[j] != ord("7") else ord("8")
    f.write_bytes(bytes(b))
    zad["X4"] = dict(restart={"case": src4, "stan": Path(p1) / "stany" / st[c4]["plik"], "sha256": st[c4]["sha256"]}, koniec_s=st[c4]["i"] *
                     float(k["tech"]["cfd"]["dt_s"]) + 0.00025)
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        fut = {x: ex.submit(bieg, x, X / x, run_id, 8, **kw) for x, kw in zad.items()}
        res = {x: fu.result() for x, fu in fut.items()}
    out_x = {x: {"status": r["status"], "kod": r.get("kod"), "biegi_solvera": r.get("biegi_solvera")} for x, r in res.items()}
    d = czytaj(p1)
    K = d["ksiega"]
    j = max(range(len(K)), key=lambda i: abs(K[i]["dM_kg"]))
    out_x["X5"] = KC.sprawdz_ksiege(K[:j + 1] + [K[j]] + K[j + 1:], d["historia"]) | {"krok": K[j]["krok"]}
    out_x["X6"] = KC.sprawdz_ksiege(K[:j] + K[j + 1:], d["historia"][:j + 1] + d["historia"][j + 2:]) | {"krok": K[j]["krok"]}
    # X7: seria ∫ρ dV komory a × 1,01 od zwolnienia → T08
    (X / "X7" / "case").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(p1) / "case" / "postProcessing.tar.gz", X / "X7" / "case" / "postProcessing.tar.gz")
    t_zw = przebieg(d, kz)["zwolnienie_s"][0]
    BP.zmien_archiwum(X / "X7" / "case", lambda obj, od, txt: BP.skaluj_kolumne(txt, t_zw, 1, 1.01) if obj == k["port"].a else txt)
    dt_s = float(k["tech"]["cfd"]["dt_s"])
    n = K[-1]["i_do"]
    out_x["X7"] = _probuj(lambda: bilans(d, serie_biegu(X / "X7", dt_s, n), poczatek(p1, k), k, dt_s)["T08"])
    # X8: dziennik z resztą r_p = 2·10⁻³ w kroku przyjętym o największym ΔM
    d8 = copy.deepcopy(d)
    g = proba_przyjeta(d8["iteracje"], K[j])
    g[-1]["dp_k"] = g[-2]["dp_k"] + 2e-3 * kz.prog_Pa
    out_x["X8"] = reszty(d8, kz) | {"krok": K[j]["krok"]}
    out_x["X9"] = _probuj(lambda: M11.moment_nacisku({"p_Pa": 1.1e5, "typ": "absolutne"}, {"p_Pa": 1e4, "typ": "przyrost"}, kz))
    (X / "X.json").write_text(json.dumps(_jsonable(out_x), indent=1, ensure_ascii=False, default=str), encoding="utf-8", newline="\n")
    return out_x


# ======================= przebieg =======================
def ocena_biegu(bdir: Path, k: dict, kz: M11.Karta, pelny: bool) -> dict:
    d = czytaj(bdir)
    o = {"reszty": reszty(d, kz), "przebieg": przebieg(d, kz), "praca": praca_raz(d, k), "biegi_solvera": d["bieg"].get("biegi_solvera"),
         "status_biegu": d["bieg"]["status"], "wynik": d["bieg"].get("wynik")}
    if pelny:
        dt_s = float(k["tech"]["cfd"]["dt_s"])
        s = serie_biegu(bdir, dt_s, d["ksiega"][-1]["i_do"])
        p0 = poczatek(bdir, k)
        o["bilans"] = bilans(d, s, p0, k, dt_s)
        o["piki"] = piki(d, s, p0, k)
    return o


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"K10.2-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    k, kz = karty()
    res = {"run_id": run_id, "stage": "K10", "increment": "K10.2 klapa M11 w sprzężeniu CFD (TECH V2): T12 wiersz zakresu",
           "rodzaj": "TECH", "started": t0.isoformat(), "code_sha256": kod, "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {r: sha256_file(ROOT / r) for r in wejscia()},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k10_2"] + sys.argv[1:]), "config": CONFIG,
           "sprzezenie": KC.SPRZEZENIE, "prawo": M12.PRAWO}
    C = out / "cfd"
    p1 = C / "P1"
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        f2 = ex.submit(bieg, "P2", C / "P2", run_id, CONFIG["P2"]["kroki"])
        r1 = bieg("P1", p1, run_id, CONFIG["P1"]["kroki"])
        zal = {}
        if r1["status"] == "OBLICZONE":
            st = _stany_P1(p1)
            wr = wybor_P1r(p1)
            res["wybor_P1r"] = wr
            dts = float(k["tech"]["cfd"]["dt_s"])
            zal = {"P1s": ex.submit(bieg, "P1s", C / "P1s", run_id, 8, CONFIG["P1s"]["koniec_s"],
                                    _restart(p1, KC.nazwa_czasu(_i(CONFIG["P1s"]["start_s"], dts), dts, 12), st)),
                   "P1r": ex.submit(bieg, "P1r", C / "P1r", run_id, 8, wr["koniec_s"], _restart(p1, wr["start"], st), frozenset({wr["krok"]})),
                   "R": ex.submit(bieg, "R", C / "R", run_id, CONFIG["R"]["kroki"], CONFIG["R"]["koniec_s"],
                                  _restart(p1, KC.nazwa_czasu(_i(CONFIG["R"]["start_s"], dts), dts, 12), st)),
                   "Npt": ex.submit(bieg, "Npt", C / "Npt", run_id, 8, CONFIG["Npt"]["koniec_s"],
                                    _restart(p1, KC.nazwa_czasu(_i(CONFIG["Npt"]["start_s"], dts), dts, 12), st), metoda=CONFIG["Npt"]["metoda"]),
                   "D": ex.submit(_proba_D_wykonaj, C / "D", run_id, p1),
                   "X": ex.submit(przypadki_bledne, out, run_id, p1)}
        r2 = f2.result()
        zr = {n: f.result() for n, f in zal.items()}
    res["biegi"] = {"P1": {"status": r1["status"], "kod": r1.get("kod")}, "P2": {"status": r2["status"], "kod": r2.get("kod")}}
    oc = {}
    for n in ("P1", "P2"):
        if res["biegi"][n]["status"] == "OBLICZONE":
            oc[n] = _probuj(lambda n=n: ocena_biegu(C / n, k, kz, True))
    for n in ("P1s", "P1r", "R", "Npt"):
        if n in zr:
            res["biegi"][n] = {"status": zr[n]["status"], "kod": zr[n].get("kod")}
            if zr[n]["status"] == "OBLICZONE":
                oc[n] = _probuj(lambda n=n: ocena_biegu(C / n, k, kz, False))
    res["ocena"] = oc
    if "D" in zr:
        res["D"] = zr["D"]
    if "X" in zr:
        res["X"] = zr["X"]
    if all(n in oc and not oc[n]["odmowa"] for n in ("P1", "P2")):
        a1, a2 = oc["P1"]["wynik"]["piki"], oc["P2"]["wynik"]["piki"]
        res["polkrok"] = {x: {"P1": a1[x], "P2": a2[x], "zmiana": abs(a2[x] / a1[x] - 1.0)} for x in a1}
    if "P1s" in oc and not oc["P1s"]["odmowa"]:
        d1, ds = czytaj(p1), czytaj(C / "P1s")
        res["restart"] = porownaj_ksiegi(d1["ksiega"], ds["ksiega"], [r["krok"] for r in ds["ksiega"]])
        sts = json.loads((C / "P1s" / "bieg.json").read_text(encoding="utf-8"))["stany"]
        st1 = _stany_P1(p1)
        res["restart"]["pliki_konca"] = {c: json.loads((C / "P1s" / "stany" / v["plik"]).read_text(encoding="utf-8"))["pliki_sha256"] ==
                                         json.loads((p1 / "stany" / st1[c]["plik"]).read_text(encoding="utf-8"))["pliki_sha256"] for c, v in sts.items()}
    if "P1r" in oc and not oc["P1r"]["odmowa"]:
        d1, dr = czytaj(p1), czytaj(C / "P1r")
        res["ponowienie"] = porownaj_ksiegi(d1["ksiega"], dr["ksiega"], [r["krok"] for r in dr["ksiega"]])
        res["ponowienie"]["ponowienia"] = {r["krok"]: r["ponowienia"] for r in dr["ksiega"] if r["ponowienia"]}
        str_ = json.loads((C / "P1r" / "bieg.json").read_text(encoding="utf-8"))["stany"]
        st1 = _stany_P1(p1)
        res["ponowienie"]["pliki_konca"] = {c: json.loads((C / "P1r" / "stany" / v["plik"]).read_text(encoding="utf-8"))["pliki_sha256"] ==
                                            json.loads((p1 / "stany" / st1[c]["plik"]).read_text(encoding="utf-8"))["pliki_sha256"] for c, v in str_.items()}
        it = [x for x in dr["iteracje"] if x["status"] == "odrzucony_wymuszony"]
        res["ponowienie"]["sha_tn_po_cofnieciu"] = [x.get("sha_tn") for x in it]
    try:
        _plot(out, res)
    except Exception as ex:  # wykres nie jest kryterium
        res["wykres_blad"] = repr(ex)
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()
                           and (p.suffix in (".json", ".csv", ".gz", ".jsonl") or p.name in ("p", "T", "U", "phi", "fvOptions", "controlDict"))}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(_jsonable(res), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def _plot(out: Path, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = Path(out) / "cfd"
    d1 = czytaj(C / "P1")
    h1 = d1["historia"]
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    t = np.array([h["t_s"] for h in h1]) * 1e3
    z0 = None
    f0 = ROOT / K101_P1_REL
    if f0.exists():
        import csv
        with open(f0, encoding="utf-8") as f:
            z0 = list(csv.DictReader(f))
    a = ax[0, 0]
    a.plot(t, [h["p_a_Pa"] / 1e3 for h in h1], label="p̄₁ CFD (P1)")
    a.plot(t, [h["p_b_Pa"] / 1e3 for h in h1], label="p̄₂ CFD (P1)")
    a.plot(t, [h["plok_a_Pa"] / 1e3 for h in h1], lw=0.6, label="p̄ płatu 1 (obciążenie)")
    if z0:
        a.plot([float(r["t_s"]) * 1e3 for r in z0], [float(r["p1_Pa"]) / 1e3 for r in z0], "k--", lw=0.8, label="p₁ 0D K10.1")
        a.plot([float(r["t_s"]) * 1e3 for r in z0], [float(r["p2_Pa"]) / 1e3 for r in z0], "k:", lw=0.8, label="p₂ 0D K10.1")
    a.set_xlabel("t [ms]"), a.set_ylabel("p [kPa]"), a.legend(fontsize=8), a.set_title("Ciśnienia komór: CFD z klapą vs 0D")
    a = ax[0, 1]
    a.plot(t, [h["theta_rad"] for h in h1], label="θ CFD")
    a.plot(t, [h["A_m2"] * 100 for h in h1], label="A_geo CFD [×100 m²]")
    if z0:
        a.plot([float(r["t_s"]) * 1e3 for r in z0], [float(r["theta_rad"]) for r in z0], "k--", lw=0.8, label="θ 0D K10.1")
    a.set_xlabel("t [ms]"), a.legend(fontsize=8), a.set_title("Klapa: kąt i pole otwarcia")
    a = ax[1, 0]
    for n, st in (("P1", "-"), ("P2", "--")):
        try:
            K = czytaj(C / n)["ksiega"]
            a.plot([r["t_do"] * 1e3 for r in K], [0.5 * (r["mdot_s"] + r["mdot_e"]) for r in K], st, label=f"ṁ {n} (Δt_c {'0,25' if n == 'P1' else '0,125'} ms)")
        except Exception:  # noqa: BLE001
            pass
    a.set_xlabel("t [ms]"), a.set_ylabel("ṁ [kg/s]"), a.legend(fontsize=8), a.set_title("Wydatek przez klapę (księga)")
    a = ax[1, 1]
    K = d1["ksiega"]
    a.plot([r["t_do"] * 1e3 for r in K], [r["iteracje"] for r in K], ".", ms=3, label="iteracje P1")
    a.plot([r["t_do"] * 1e3 for r in K], [r["poziom"] for r in K], "x", ms=4, label="poziom połowienia P1")
    o = res.get("ocena", {}).get("P1", {}).get("wynik", {})
    txt = []
    if o:
        txt.append(f"P1: max r_A {o['reszty']['max_r_A']:.1e}, max r_p {o['reszty']['max_r_p']:.1e} (≤1e-3)")
        txt.append(f"T08 rₘ {o['bilans']['T08']['max_rm']:.1e} rₑ {o['bilans']['T08']['max_re']:.1e}; M1 {o['bilans']['T43']['max_M1']:.1e}")
    if res.get("polkrok"):
        txt.append("półkrok: " + ", ".join(f"{x.split('_')[1]} {v['zmiana']:.2%}" for x, v in res["polkrok"].items() if x != "max_dp_panelu_Pa"))
    a.text(0.02, 0.98, "\n".join(txt), transform=a.transAxes, va="top", fontsize=8)
    a.set_xlabel("t [ms]"), a.legend(fontsize=8, loc="center right"), a.set_title("Iteracje M12 i połowienia")
    fig.suptitle(f"K10.2 {res['run_id']} — klapa M11 w sprzężeniu z OpenFOAM (TECH V2)")
    fig.tight_layout()
    fig.savefig(Path(out) / "K10_2_przebieg.png", dpi=110)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--dev-koniec", type=float, default=None)
    a = ap.parse_args(argv)
    if a.dev:
        out = Path(a.runs) / f"K10.2-DEV-{dt.datetime.now():%Y%m%dT%H%M%S}"
        r = bieg("P1", out / "cfd" / "P1", out.name, CONFIG["P1"]["kroki"], a.dev_koniec)
        print(json.dumps(_jsonable({x: r.get(x) for x in ("status", "kod", "komunikat", "biegi_solvera")}), ensure_ascii=False))
        print(out)
        return 0
    out = run(Path(a.runs))
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
