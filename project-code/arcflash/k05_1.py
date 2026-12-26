"""Przebieg K05.1 — T41 Energy Transfer Model (M08, F05): 1 000 W, kₚ = 0,5, strefa 0,25 m³ → 500 W do gazu, 2 000 W/m³.
Gałąź 0D bez siatki (M07 → M08 → M09) i CFD na dwóch siatkach jednorodnej strefy (Gmsh → OpenFOAM v2312 w WSL) + wariant walcowy.

Uruchomienie:  python -X utf8 -m arcflash.k05_1 [--runs runs]
Kryteria: raporty/K05_1_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/T41_wzorzec.json, technical-oracles.json).
Przypadki błędne (D, X, N1) to kopie plików przypadku A lub C w katalogu przebiegu `bledne/`; solver w nich nie startuje.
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

from . import cfd, energia, luk, siatka, verify, zerod
from .czas import CzasError
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

CARD_REL = "inputs/fixture_TECH/T41/case_T41.json"
WALEC_REL = "inputs/fixture_TECH/T41/case_T41_walec.json"
POWER_REL = "inputs/startowe/models/REF-BOX/power.csv"
SPEC_REL = "raporty/K05_1_specyfikacja.md"
SZABLON_RELS = [f"inputs/fixture_TECH/T41/szablon/{p}" for p in ("system/fvSchemes", "system/fvSolution", "constant/turbulenceProperties")]
LIM = 0.005                         # Katalog T41: ≤0,5% P i E
DT_0D = 1e-3
SIATKA_ROZSZ = (".msh", ".geo", ".geo_unrolled", ".step", ".stp", ".vtu", ".unv")


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, Path):
        return o.as_posix()
    return o


def _rel(p: Path, out: Path) -> str:
    return Path(p).relative_to(out).as_posix()


def _probuj(fn) -> dict:
    try:
        return {"odmowa": False, "wynik": fn()}
    except (CzasError, cfd.CfdError, siatka.SiatkaError, zerod.ZeroDError) as e:
        return {"odmowa": True, "kod": e.kod, "komunikat": str(e)}
    except Exception as e:  # nieoczekiwany wyjątek: zapis z osobnym kodem, ocenia test kryterium
        return {"odmowa": True, "kod": f"WYJATEK_{type(e).__name__}", "komunikat": str(e)}


def _karta(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


# ======================= 0D bez siatki =======================
def galaz_0d(out: Path, card_path: Path, nazwa: str = "0D") -> dict:
    d = out / nazwa
    d.mkdir(parents=True, exist_ok=False)
    cfd_przed = (out / "cfd").exists()
    with luk.zapis_dostepu() as dostep:
        karta = json.loads(Path(card_path).read_text(encoding="utf-8"))
        m07 = luk.replay_karta(card_path)
        rozd = energia.rozdziel(m07, karta["source"]["kp"], "gaz", karta["source"]["kp_zrodlo"])
        reg = zerod.region_z_karty(card_path)
        w = zerod.rozwiaz(reg, rozd["zrodlo"], (float(rozd["t_s"][0]), float(rozd["t_s"][-1])), DT_0D)
    zerod.zapisz_serie(w, d / "serie_gaz.csv")
    tab = energia.tabela_mocy(rozd)
    wy = {"wejscia_otwarte": list(dostep), "cfd_istnial_przed_0D": cfd_przed, "region": reg.id, "V_m3": reg.V_m3,
          "t_s": rozd["t_s"], "P_luk_W": rozd["P_luk_W"], "Q_gaz_W": rozd["Q_gaz_W"], "rejestr": rozd["rejestr"], "tabela_mocy": tab,
          "q_v_nominalne_W_m3": float(np.mean(rozd["Q_gaz_W"])) / _v_nom(karta),
          "p0_Pa": float(w["p_abs_Pa"][0]), "p_k_Pa": float(w["p_abs_Pa"][-1]), "dp_Pa": float(w["p_abs_Pa"][-1] - w["p_abs_Pa"][0]),
          "dU_J": float(w["U_J"][-1] - w["U_J"][0]), "dT_K": float(w["T_K"][-1] - w["T_K"][0]), "m0_kg": float(w["m_kg"][0]),
          "typ": w["typ"], "nosnik": w["nosnik"], "solver": w["solver"], "seria": f"{nazwa}/serie_gaz.csv"}
    (d / "wyniki0D.json").write_text(json.dumps(_jsonable(wy), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return wy


def _v_nom(karta: dict) -> float:
    s = karta["strefa"]
    if s["ksztalt"] == "prostopadloscian":
        return float(np.prod(s["dims_m"]))
    return float(np.pi * s["promien_m"] ** 2 * s["dlugosc_m"])


# ======================= CFD na jednej siatce =======================
def galaz_cfd(out: Path, karta: dict, spec: dict, rozd: dict, power: Path) -> dict:
    d = out / "cfd" / spec["id"]
    g = siatka.zbuduj(karta, spec, d / "gmsh")
    nazwa = karta["strefa"]["nazwa"]
    case = d / "case"
    cfd.zapisz_system(case, karta, (float(rozd["t_s"][0]), float(rozd["t_s"][-1])))
    imp = cfd.importuj(g["msh"], case)
    wy = {"siatka": spec, "mapa": f"cfd/{spec['id']}/gmsh/mapa.json", "msh": _rel(g["msh"], out), "case": _rel(case, out),
          "gmsh_grupy": {k: {kk: v for kk, v in gr.items() if kk != "encje"} for k, gr in g["mapa"]["grupy"].items()},
          "import": {k: imp[k] for k in ("kod", "czas_s", "checkMesh_ok", "n_komorek_checkMesh")}}
    if imp["kod"] != 0 or not imp["checkMesh_ok"]:
        return wy | {"status": "BLOCKED", "przyczyna": f"import OpenFOAM: kod {imp['kod']}, checkMesh_ok {imp['checkMesh_ok']}",
                     "warunek_odblokowania": "naprawić OpenFOAM v2312 w WSL (tools/wsl/instaluj_T29.sh), powtórzyć K05.1"}
    st = cfd.strefa_po_imporcie(case, nazwa, g["mapa"]["grupy"][nazwa]["V_geo_m3"])
    wy["strefa"] = {k: v for k, v in st.items() if k != "komorki"}
    C = verify._pole(case / "0" / "C", st["n_komorek_siatki"], wektor=True)
    wew = np.asarray(siatka.wewnatrz_strefy(karta["strefa"], C))
    w_strefie = np.zeros(C.shape[0], bool)
    w_strefie[st["komorki"]] = True
    wy["przynaleznosc"] = {"strefa_srodek_poza_geometria": int(np.sum(w_strefie & ~wew)),
                           "poza_strefa_srodek_w_geometrii": int(np.sum(~w_strefie & wew))}
    zr = energia.normalizuj(rozd, st)
    wy["zrodlo_M08"] = {"jednostka": zr["jednostka"], "strefa": zr["strefa"], "V_strefy_m3": zr["V_strefy_m3"], "n_komorek": zr["n_komorek"],
                        "zrodlo_objetosci": zr["zrodlo_objetosci"], "t_s": zr["t_s"], "q_v_W_m3": zr["q_v"]}
    wy["przygotowanie"] = cfd.przygotuj(case, karta, zr)
    wy["tabela_komorek"] = {"plik": f"cfd/{spec['id']}/tabela_komorek_{spec['id']}.csv",
                            **cfd.tabela_komorek(case, st, zr, d / f"tabela_komorek_{spec['id']}.csv")}
    wy["tabela_mocy"] = energia.tabela_mocy(rozd, zr)
    wy["rejestr"] = rozd["rejestr"]
    bieg = cfd.uruchom(case)
    wy["solver"] = {k: bieg[k] for k in ("polecenie", "kod", "czas_s", "log_N_komorek", "log_V_m3", "zakonczony", "n_krokow")}
    chwile = cfd.czasy_zapisu(case)
    wy["chwile_zapisu"] = chwile
    if bieg["kod"] != 0 or not bieg["zakonczony"]:
        return wy | {"status": "BLOCKED", "przyczyna": f"rhoPimpleFoam: kod {bieg['kod']}, zakończony {bieg['zakonczony']}",
                     "warunek_odblokowania": "sprawdzić log.rhoPimpleFoam, naprawić przypadek, powtórzyć K05.1"}
    kp = float(karta["source"]["kp"])
    wy["suma_zrodla"] = verify.suma_zrodla(case, power, kp)
    wy["energia_pol"] = verify.energia_pol(case, float(karta["fluid"]["gamma"]), float(karta["fluid"]["R_J_kgK"]), power, kp, chwile)
    wy["status"] = "OBLICZONE"
    return wy


# ======================= przypadki błędne (kopie plików) =======================
def _kopia_przypadku(src_case: Path, dst_case: Path, z_fvoptions: bool = False) -> Path:
    (dst_case / "constant").mkdir(parents=True)
    shutil.copytree(src_case / "constant" / "polyMesh", dst_case / "constant" / "polyMesh")
    shutil.copytree(src_case / "system", dst_case / "system")
    (dst_case / "0").mkdir()
    shutil.copyfile(src_case / "0" / "V", dst_case / "0" / "V")
    if z_fvoptions:
        shutil.copyfile(src_case / "constant" / "fvOptions", dst_case / "constant" / "fvOptions")
    return dst_case


def _edytuj_strefe(cellzones: Path, nazwa: str, fn) -> None:
    s = cellzones.read_text(encoding="utf-8")
    m = re.search(rf"({re.escape(nazwa)}\s*\{{\s*type\s+cellZone\s*;\s*cellLabels\s+List<label>\s*)(\d+)\s*\((.*?)\)", s, re.S)
    v = [int(x) for x in m.group(3).split()]
    nowe = fn(v)
    s2 = s[:m.start()] + m.group(1) + f"{len(nowe)}\n(\n" + "\n".join(map(str, nowe)) + ("\n" if nowe else "") + ")" + s[m.end():]
    cellzones.write_text(s2, encoding="utf-8", newline="\n")


def przypadki_bledne(out: Path, karta: dict, rozd: dict, caseA: Path, power: Path) -> dict:
    b = out / "bledne"
    b.mkdir()
    nazwa = karta["strefa"]["nazwa"]
    kp = float(karta["source"]["kp"])
    m07 = luk.replay_karta(ROOT / CARD_REL)
    res = {}

    def odmowa(klucz, case, fn):
        n0 = len(cfd.WYWOLANIA_SOLVERA)
        r = _probuj(fn)
        res[klucz] = {**{k: v for k, v in r.items() if k != "wynik"}, "starty_solvera": len(cfd.WYWOLANIA_SOLVERA) - n0,
                      "fvOptions_zapisany": bool(case and (case / "constant" / "fvOptions").exists()),
                      "case": _rel(case, out) if case else None}

    # D1 strefa pusta po imporcie: cellZones z 0 komórek strefy
    c1 = _kopia_przypadku(caseA, b / "D1_pusta_strefa" / "case")
    _edytuj_strefe(c1 / "constant" / "polyMesh" / "cellZones", nazwa, lambda v: [])

    def d1():
        st = cfd.strefa_po_imporcie(c1, nazwa)
        zr = energia.normalizuj(rozd, st)
        cfd.przygotuj(c1, karta, zr)
        return cfd.uruchom(c1)
    odmowa("D1", c1, d1)
    res["D1"]["0D_w_tym_scenariuszu"] = {k: v for k, v in galaz_0d(out, ROOT / CARD_REL, "bledne/D1_pusta_strefa/0D").items()
                                         if k in ("dU_J", "dp_Pa", "Q_gaz_W", "wejscia_otwarte", "seria")}
    # D2 strefa nieobecna w siatce
    c2 = _kopia_przypadku(caseA, b / "D2_brak_strefy" / "case")

    def d2():
        st = cfd.strefa_po_imporcie(c2, "strefa_brak")
        zr = energia.normalizuj(energia.rozdziel(m07, kp, "strefa_brak", "K05.1 D2"), st)
        cfd.przygotuj(c2, karta, zr)
        return cfd.uruchom(c2)
    odmowa("D2", c2, d2)
    # D3 rekord źródła w W (500 W jako q̇ᵥ)
    c3 = _kopia_przypadku(caseA, b / "D3_jednostka_W" / "case")

    def d3():
        st = cfd.strefa_po_imporcie(c3, nazwa)
        zr = energia.normalizuj(rozd, st)
        zr_w = dict(zr, q_v=rozd["Q_gaz_W"], jednostka="W")
        cfd.przygotuj(c3, karta, zr_w)
        return cfd.uruchom(c3)
    odmowa("D3", c3, d3)
    # D4 objętość z karty zamiast z siatki
    c4 = _kopia_przypadku(caseA, b / "D4_objetosc_z_karty" / "case")

    def d4():
        st = dict(cfd.strefa_po_imporcie(c4, nazwa), V_m3=_v_nom(karta), zrodlo_objetosci="karta")
        zr = energia.normalizuj(rozd, st)
        cfd.przygotuj(c4, karta, zr)
        return cfd.uruchom(c4)
    odmowa("D4", c4, d4)
    # D5 kₚ brak / poza [0, 1]
    odmowa("D5_brak", None, lambda: energia.rozdziel(m07, None, nazwa, "K05.1 D5"))
    odmowa("D5_1,5", None, lambda: energia.rozdziel(m07, 1.5, nazwa, "K05.1 D5"))
    # X1 fvOptions: volumeMode absolute z wartością 2000 (W zamiast W/m³) — wykrycie po imporcie
    x1 = _kopia_przypadku(caseA, b / "X1_absolute" / "case", z_fvoptions=True)
    fo = x1 / "constant" / "fvOptions"
    fo.write_text(fo.read_text(encoding="utf-8").replace("volumeMode      specific;", "volumeMode      absolute;"), encoding="utf-8", newline="\n")
    res["X1"] = {"suma": verify.suma_zrodla(x1, power, kp), "case": _rel(x1, out), "edycja": "volumeMode specific → absolute"}
    # X2 cellZones bez 10% komórek strefy
    x2 = _kopia_przypadku(caseA, b / "X2_strefa_90proc" / "case", z_fvoptions=True)
    _edytuj_strefe(x2 / "constant" / "polyMesh" / "cellZones", nazwa, lambda v: v[: len(v) - len(v) // 10])
    res["X2"] = {"suma": verify.suma_zrodla(x2, power, kp), "case": _rel(x2, out), "edycja": "usunięte 10% komórek strefy"}
    return res


def metoda_n1(out: Path, karta_w: dict, rozd: dict, caseC: Path, power: Path) -> dict:
    """N1: q̇ᵥ z objętości nominalnej karty (πr²L) zamiast z siatki, ta sama siatka C; suma niezależna."""
    c = _kopia_przypadku(caseC, out / "bledne" / "N1_walec_V_nominalna" / "case")
    st = cfd.strefa_po_imporcie(c, karta_w["strefa"]["nazwa"])
    V_nom = _v_nom(karta_w)
    zr = {"t_s": rozd["t_s"], "q_v": rozd["Q_gaz_W"] / V_nom, "jednostka": "W/m3", "strefa": st["nazwa"], "V_strefy_m3": V_nom,
          "n_komorek": st["n_komorek"]}
    (c / "constant" / "fvOptions").write_text(cfd._fvoptions(zr, float(rozd["t_s"][0]), float(rozd["t_s"][-1]), float(karta_w["cfd"]["dt_s"])),
                                              encoding="utf-8", newline="\n")
    s = verify.suma_zrodla(c, power, float(karta_w["source"]["kp"]))
    return {"suma": s, "V_nom_m3": V_nom, "V_siatki_m3": st["V_m3"], "case": _rel(c, out),
            "blad_metody": s["e_E"], "oczekiwany_blad": abs(st["V_m3"] / V_nom - 1.0)}


# ======================= przebieg =======================
def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"K05.1-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    card, walec, power = ROOT / CARD_REL, ROOT / WALEC_REL, ROOT / POWER_REL
    import scipy
    res = {"run_id": run_id, "stage": "K05", "increment": "K05.1 T41 Energy Transfer Model", "rodzaj": "TECH", "started": t0.isoformat(),
           "code_sha256": kod, "env": env_versions() | {"scipy": scipy.__version__}, "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {r: sha256_file(ROOT / r) for r in [CARD_REL, WALEC_REL, POWER_REL, cfd.SKRYPT_REL] + SZABLON_RELS},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k05_1"] + sys.argv[1:])}
    # 1) 0D bez siatki — przed budową jakiejkolwiek siatki
    res["0D"] = galaz_0d(out, card)
    # 2) CFD: dwie siatki strefy prostopadłościennej + wariant walcowy
    karta, karta_w = siatka.wczytaj_karte(card), siatka.wczytaj_karte(walec)
    m07 = luk.replay_karta(card)
    rozd = energia.rozdziel(m07, karta["source"]["kp"], karta["strefa"]["nazwa"], karta["source"]["kp_zrodlo"])
    rozd_w = energia.rozdziel(luk.replay_karta(walec), karta_w["source"]["kp"], karta_w["strefa"]["nazwa"], karta_w["source"]["kp_zrodlo"])
    res["cfd"] = {}
    for kk, spec, rr in [(karta, s, rozd) for s in karta["siatki"]] + [(karta_w, s, rozd_w) for s in karta_w["siatki"]]:
        r = _probuj(lambda: galaz_cfd(out, kk, spec, rr, power))
        res["cfd"][spec["id"]] = r["wynik"] if not r["odmowa"] else {"status": "ODMOWA", **r}
    A, C = res["cfd"].get("A_hex", {}), res["cfd"].get("C_tet_walec", {})
    # 3) przypadki błędne i metoda N1
    if A.get("status") == "OBLICZONE":
        res["bledne"] = przypadki_bledne(out, karta, rozd, out / A["case"], power)
    if C.get("status") == "OBLICZONE":
        res["N1"] = metoda_n1(out, karta_w, rozd_w, out / C["case"], power)
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()
                           and (p.suffix in (".msh", ".json", ".csv") or p.name in ("fvOptions", "cellZones", "V", "C", "p", "T", "U", "controlDict",
                                                                                    "thermophysicalProperties") or p.name.startswith("log."))}
    try:
        _plot(out, res, karta, karta_w)
    except Exception as ex:  # wykres nie jest kryterium
        res["wykres_blad"] = repr(ex)
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(_jsonable(res), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def _plot(out: Path, res: dict, karta: dict, karta_w: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    for i, (sid, k) in enumerate((("A_hex", karta), ("B_tet", karta), ("C_tet_walec", karta_w))):
        a, c = ax[0, i], res["cfd"].get(sid, {})
        if "strefa" not in c:
            a.set_title(f"{sid}: {c.get('status')}")
            continue
        case = out / c["case"]
        st = cfd.strefa_po_imporcie(case, k["strefa"]["nazwa"])
        C = verify._pole(case / "0" / "C", st["n_komorek_siatki"], wektor=True)
        h = float(c["siatka"]["h_m"])
        sel = np.abs(C[:, 2] - 0.25) <= 0.5 * h
        w = np.zeros(C.shape[0], bool)
        w[st["komorki"]] = True
        a.scatter(C[sel & ~w, 0], C[sel & ~w, 1], s=6, c="0.7", label="gaz_poza_strefa")
        a.scatter(C[sel & w, 0], C[sel & w, 1], s=6, c="C3", label=k["strefa"]["nazwa"])
        if k["strefa"]["ksztalt"] == "walec":
            tt = np.linspace(0, 2 * np.pi, 200)
            cx, cy = k["strefa"]["srodek_podstawy_m"][:2]
            a.plot(cx + k["strefa"]["promien_m"] * np.cos(tt), cy + k["strefa"]["promien_m"] * np.sin(tt), "k-", lw=0.8)
        else:
            x0, x1 = k["strefa"]["origin_m"][0], k["strefa"]["origin_m"][0] + k["strefa"]["dims_m"][0]
            a.axvline(x0, color="k", lw=0.8)
            a.axvline(x1, color="k", lw=0.8)
        a.set(aspect="equal", xlim=(0, 1), ylim=(0, 1), xlabel="x [m]", ylabel="y [m]",
              title=f"{sid}: {st['n_komorek']}/{st['n_komorek_siatki']} kom., V_strefy = {st['V_m3']:.6f} m³\n"
                    f"środki komórek, warstwa z ≈ 0,25 m (q̇ᵥ = {c['zrodlo_M08']['q_v_W_m3'][0]:.2f} W/m³)")
        a.legend(fontsize=7, loc="lower right")
    # tabela mocy
    a = ax[1, 0]
    kol = ["0D"] + [s for s in ("A_hex", "B_tet", "C_tet_walec") if "suma_zrodla" in res["cfd"].get(s, {})]
    tab0 = {w["pozycja"]: w["P_W"] for w in res["0D"]["tabela_mocy"]}
    x = np.arange(len(kol))
    a.bar(x - 0.3, [tab0["luk"]] * len(kol), 0.2, label="P łuku")
    a.bar(x - 0.1, [tab0["gaz_kp"]] * len(kol), 0.2, label="P do gazu (kₚ)")
    a.bar(x + 0.1, [tab0["straty_1-kp"]] * len(kol), 0.2, label="straty (1 − kₚ), raz")
    a.bar(x + 0.3, [float(np.mean(res["0D"]["Q_gaz_W"]))] + [float(np.mean(res["cfd"][s]["suma_zrodla"]["P_cfd_W"])) for s in kol[1:]], 0.2,
          label="Σq̇ᵥΔV po imporcie (verify) / Q̇gaz 0D")
    a.set(xticks=x, xticklabels=kol, ylabel="P [W]", title="Tabela mocy (wzorzec: 1000 / 500 / 500 / 500 W)")
    a.legend(fontsize=7)
    # ΔE(t)
    a = ax[1, 1]
    s0 = zerod.wczytaj_serie(out / res["0D"]["seria"])
    a.plot(s0["t_s"], s0["U_J"] - s0["U_J"][0], "k-", lw=1, label="0D M09 ΔU (bez siatki)")
    for s, mk in (("A_hex", "o"), ("B_tet", "s"), ("C_tet_walec", "^")):
        e = res["cfd"].get(s, {}).get("energia_pol")
        if e:
            a.plot([w["t_s"] for w in e["chwile"]], [w["dE_J"] for w in e["chwile"]], mk, ms=7, mfc="none",
                   label=f"CFD {s}: max e = {e['e_max']:.1e}")
    a.set(xlabel="t [s]", ylabel="ΔE gazu [J]", title="Energia gazu: kₚ∫P dt = 500 W · t (do 50 J), limit 0,5%")
    a.legend(fontsize=7)
    # werdykty
    a = ax[1, 2]
    a.axis("off")
    lin = [f"0D: Qgaz {np.mean(res['0D']['Q_gaz_W']):.3f} W, ΔU {res['0D']['dU_J']:.4f} J, Δp {res['0D']['dp_Pa']:.4f} Pa"]
    for s in ("A_hex", "B_tet", "C_tet_walec"):
        c = res["cfd"].get(s, {})
        if "suma_zrodla" in c:
            lin.append(f"{s}: suma qv*dV e_P {c['suma_zrodla']['e_P']:.1e}, e_E {c['suma_zrodla']['e_E']:.1e}; "
                       f"dE z pol e {c['energia_pol']['e_max']:.1e} (limit 5e-3)")
        else:
            lin.append(f"{s}: {c.get('status')} {c.get('kod', '')}")
    if "N1" in res:
        lin.append(f"N1 walec z V_nom: e {res['N1']['blad_metody'] * 100:.2f}% → {res['N1']['suma']['status']}")
    for k_, v in (res.get("bledne") or {}).items():
        lin.append(f"{k_}: " + (f"odmowa {v.get('kod')}, starty solvera {v.get('starty_solvera')}" if "odmowa" in v
                                else f"{v['suma']['status']} {v['suma']['kod']} (P {np.mean(v['suma']['P_cfd_W']):.0f} W)"))
    a.text(0, 1, "\n".join(lin), va="top", family="monospace", fontsize=7.5)
    fig.suptitle(f"K05.1 / T41 — {out.name} (TECH; moc z power.csv REF-BOX)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "K05_1_przebieg.png", dpi=110)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    out = run(Path(a.runs))
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
