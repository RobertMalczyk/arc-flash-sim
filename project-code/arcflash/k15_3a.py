"""Przebieg K15.3a (B3, część 1) — przypadek CFD V3 z siatki B2: zszycie otworu przegrody, strefa źródła, konfiguracja B′, kₚ_CAL,
scenariusz mocy (wybór agenta), klapa zamknięta; T08, kryterium C z detektorem D, zapis dla sceny C2.

Uruchomienie:  python -X utf8 -m arcflash.k15_3a [--runs runs]
Kryteria: raporty/K15_3a_specyfikacja.md (wspólne: raporty/K15_3_specyfikacja.md). Karta: inputs/przypadki/V3-DEMO/cfd_B3.json.
Biegi WSL kolejno (cfd.uruchom_wsl): B′ 0–0,1 s, detektor D (schematy B) 0–0,02 s. Przypadki błędne X: 0 startów solvera.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import os
import re
import shutil
import sys
import uuid
from pathlib import Path

import numpy as np

from . import cfd, encje, oss
from . import k06_7 as k7
from . import k08_4a
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

KARTA_REL = "inputs/przypadki/V3-DEMO/cfd_B3.json"
SPEC_REL = "raporty/K15_3a_specyfikacja.md"
SPEC_WSP_REL = "raporty/K15_3_specyfikacja.md"
SKRYPT_REL = "tools/wsl/k15_3.sh"
STREFY = ("przedzial_wylacznika", "przedzial_luku", "otoczenie")
OBUDOWA = ("przedzial_wylacznika", "przedzial_luku")
LIMIT_M, LIMIT_E = 0.005, 0.02       # T08
DELTA_K = 1.0                        # kryterium C i detektor D (K08.4a)
TOL_MOCY = 1e-9
TOL_GEOM = 1e-12
TOL_IZOLACJI_PA = 1.0                # K8
N_SZYCIE = 42                        # ściany płata otwor_przegrody_wyl w K15.2b (K5 K15.2b)
ETYKIETA = ("pokaz techniczny V3 na geometrii demo (D01 v2); jawne, bez powiernika (D03 v4); moc = scenariusz zadany "
            "(wybór agenta), nie pomiar")


class K153aError(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


def _status(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def _json(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _wjson(p: Path, d) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(d, indent=2, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                       encoding="utf-8", newline="\n")


def _index(run_id: str, root: Path = ROOT) -> str | None:
    st = None
    for ln in (root / "runs" / "INDEX.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            e = json.loads(ln)
            if e.get("run_id") == run_id:
                st = e.get("status")
    return st


# ======================= karta (spec. §2.1) =======================
def wczytaj_karte(root: Path = ROOT, rel: str = KARTA_REL) -> dict:
    return _json(Path(root) / rel)


def geometria_demo(demo: dict) -> dict:
    """Prostopadłościany przedziałów z karty demo (rama V3-rama-1): {strefa: (min, max)}."""
    W, Lg, H = demo["pola"]["geometria.zewnetrzne_m"]["wartosc"]
    pr = demo["pola"]["przedzialy"]["wartosc"]
    return {"przedzial_wylacznika": (np.array([0.0, pr["przedzial_wylacznika"]["y_od_m"], 0.0]), np.array([W, pr["przedzial_wylacznika"]["y_do_m"], H])),
            "przedzial_luku": (np.array([0.0, pr["przedzial_luku"]["y_od_m"], 0.0]), np.array([W, pr["przedzial_luku"]["y_do_m"], H]))}


def objetosci_demo(demo: dict) -> dict:
    g = geometria_demo(demo)
    return {z: float(np.prod(b - a)) for z, (a, b) in g.items()}


def gestosci(kb: dict, demo: dict, V_strefy: float | None = None) -> dict:
    """Energia scenariusza na objętość przedziału łuku [kJ/m³] i strefy [MJ/m³] (strefa: zmierzona albo bok³ z karty)."""
    s = kb["scenariusz_mocy"]
    E = float(s["P_W"]) * (float(s["t_do_s"]) - float(s["t_od_s"]))
    Vz = float(kb["strefa_zrodla"]["bok_m"]) ** 3 if V_strefy is None else float(V_strefy)
    return {"E_J": E, "E_na_V_przedzialu_kJ_m3": E / objetosci_demo(demo)[kb["strefa_zrodla"]["region"]] / 1e3,
            "E_na_V_strefy_MJ_m3": E / Vz / 1e6, "V_strefy_m3": Vz}


def kontrola_karty(kb: dict, root: Path = ROOT) -> dict:
    """Kontrole przed jakimkolwiek plikiem przypadku: SHA wejść (E_WEJSCIE), kₚ = kₚ_CAL obu zamrożeń (E_KP), schematy = B ⊕ zmiana
    E3 v3 (E_KONFIG), jednostka scenariusza (E_JEDNOSTKA), gęstości energii w zakresie (E_ZAKRES), strefa w przedziale (E_STREFA)."""
    root = Path(root)
    w = kb["wejscia"]
    for n in ("karta_demo", "karta_siatek", "zamrozenie_P7", "zamrozenie_E3_v3"):
        s = sha256_file(root / w[n]["plik"])
        if s != w[n]["sha256"]:
            raise K153aError("E_WEJSCIE", f"{w[n]['plik']}: SHA {s[:16]}… ≠ {w[n]['sha256'][:16]}… z karty B3")
    p7, e3 = _json(root / w["zamrozenie_P7"]["plik"]), _json(root / w["zamrozenie_E3_v3"]["plik"])
    if e3.get("hash") != w["zamrozenie_E3_v3"]["hash"]:
        raise K153aError("E_WEJSCIE", "hash manifestu E3 v3 ≠ karta B3")
    kp = float(kb["kp"]["wartosc"])
    if not (kp == float(p7["kp_CAL"]) == float(e3["kp_CAL"])):
        raise K153aError("E_KP", f"kₚ karty {kp!r} ≠ kₚ_CAL P7 {p7['kp_CAL']!r} / E3 v3 {e3['kp_CAL']!r}")
    sch_ocz = {**e3["konfiguracja_B"], **{k: v for k, v in e3["zmiana"].items() if k.startswith("div")}}
    int_ocz = {k: v for k, v in e3["zmiana"].items() if k.startswith("interpolate")}
    if dict(kb["cfd"]["schematy"]) != sch_ocz or dict(kb["cfd"].get("interpolacja", {})) != int_ocz:
        raise K153aError("E_KONFIG", f"schematy {kb['cfd']['schematy']}, interpolacja {kb['cfd'].get('interpolacja')} ≠ B′ ({sch_ocz}, {int_ocz})")
    s = kb["scenariusz_mocy"]
    if s.get("jednostka") != "W" or s.get("typ") != "prostokat":
        raise K153aError("E_JEDNOSTKA", f"scenariusz: jednostka {s.get('jednostka')!r}, typ {s.get('typ')!r} — wymagane W, prostokat")
    demo = _json(root / w["karta_demo"]["plik"])
    g = gestosci(kb, demo)
    zk = kb["zakres_sprawdzony_Bprim"]
    for kl in ("E_na_V_przedzialu_kJ_m3", "E_na_V_strefy_MJ_m3"):
        lo, hi = (float(v) for v in zk[kl])
        if not lo <= g[kl] <= hi:
            raise K153aError("E_ZAKRES", f"{kl} = {g[kl]:.4g} poza zakresem sprawdzonym B′ [{lo}; {hi}] (K08.4a)")
    z = kb["strefa_zrodla"]
    a, b = geometria_demo(demo)[z["region"]]
    c, h = np.asarray(z["srodek_m"], float), float(z["bok_m"]) / 2.0
    if not (np.all(c - h > a) and np.all(c + h < b)):
        raise K153aError("E_STREFA", f"sześcian {c.tolist()} ± {h} m wychodzi poza {z['region']} [{a.tolist()}; {b.tolist()}]")
    return {"kp": kp, "schematy": sch_ocz, "interpolacja": int_ocz, "gestosci_karta": g, "demo": demo, "e3": e3}


# ======================= siatka (spec. §2.2) =======================
def kopiuj_siatke(src_case: Path, case: Path, mesh_id: str, case_id: str = "V3-DEMO", siatka_id: str = "CFD_h008") -> dict:
    """Kopia constant/polyMesh z przebiegu B2; mesh_id kopii = mesh_id karty (E_WEJSCIE)."""
    dst = Path(case) / "constant" / "polyMesh"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(Path(src_case) / "constant" / "polyMesh", dst)
    mid = encje.mesh_id_polymesh(case, case_id, siatka_id)
    if mid != mesh_id:
        raise K153aError("E_WEJSCIE", f"mesh_id kopii {mid} ≠ {mesh_id} (karta B3)")
    return {"mesh_id_kopii": mid}


def topo_dict(kb: dict) -> str:
    z = kb["strefa_zrodla"]
    c, h = np.asarray(z["srodek_m"], float), float(z["bok_m"]) / 2.0
    lo, hi = " ".join(repr(float(v)) for v in c - h), " ".join(repr(float(v)) for v in c + h)
    n = z["nazwa"]
    return cfd._naglowek("dictionary", "topoSetDict", "system") + (
        "actions\n(\n"
        f"    {{ name {n}; type cellSet; action new; source boxToCell; box ({lo}) ({hi}); }}\n"
        f"    {{ name {n}; type cellZoneSet; action new; source setToCellZone; set {n}; }}\n);\n")


def przygotuj_siatke(case: Path, kb: dict) -> dict:
    """WSL: zszycie otworu przegrody, strefa źródła, checkMesh, V i C komórek."""
    case = Path(case)
    cfd.zapisz_system_importu(case)
    (case / "system" / "topoSetDict").write_text(topo_dict(kb), encoding="utf-8", newline="\n")
    a, b = kb["otwor_przegrody"]["platy"]
    w = cfd._wsl(["przygotuj", cfd.wslpath(case), a, b], skrypt=SKRYPT_REL, timeout=1800)
    if w["kod"] != 0:
        raise K153aError("E_SIATKA", f"{SKRYPT_REL} przygotuj: kod {w['kod']}: {w['wyjscie'][-300:]}")
    return {k: w[k] for k in ("polecenie", "kod", "czas_s")}


def faceZones(case: Path) -> dict:
    """constant/polyMesh/faceZones → {nazwa: (etykiety, flipMap)}."""
    s = (Path(case) / "constant" / "polyMesh" / "faceZones").read_text(encoding="utf-8")
    s = re.sub(r"//[^\n]*", "", s[s.index("}", s.index("meta") if "meta" in s else s.index("FoamFile")) + 1:])
    out = {}
    for m in re.finditer(r"(\w+)\s*\{\s*type\s+faceZone\s*;\s*faceLabels\s+List<label>", s):
        lab, j = cfd._lista_etykiet(s, m.end())
        mf = re.compile(r"\s*;?\s*flipMap\s+List<bool>").match(s, j)
        flip = np.zeros(lab.size, bool)
        if mf:
            fl, _ = cfd._lista_etykiet(s, mf.end())
            flip = fl.astype(bool)
        out[m.group(1)] = (lab, flip)
    return out


def opis_siatki(case: Path) -> dict:
    """Liczby siatki z plików: komórki, ściany wewnętrzne, płaty (ściany), strefy (komórki, V z 0/V), faceZone."""
    pm = encje.czytaj_polymesh(case)
    V = oss.read_foam_scalar_field(Path(case) / "0" / "V")
    st = pm["cellZones"]
    return {"n_komorek": int(V.size), "n_scian_wewn": int(np.asarray(pm["neighbour"]).size),
            "platy": {n: int(b["nFaces"]) for n, b in pm["boundary"].items()},
            "strefy": {z: {"n": int(v.size), "V_m3": float(np.sum(V[v]))} for z, v in st.items()},
            "faceZones": {n: int(l.size) for n, (l, _) in faceZones(case).items()} if (Path(case) / "constant/polyMesh/faceZones").exists() else {}}


def platy_geom(case: Path, nazwy) -> dict:
    """Środki i pola ścian płatów (posortowane leksykograficznie po środku) — porównanie geometrii z B2."""
    pm = encje.czytaj_polymesh(case)
    out = {}
    for n in nazwy:
        b = pm["boundary"][n]
        idx = np.arange(b["startFace"], b["startFace"] + b["nFaces"])
        S, c = encje.geometria_scian(pm["points"], [pm["faces"][i] for i in idx])
        o = np.lexsort((c[:, 2], c[:, 1], c[:, 0]))
        out[n] = {"c": c[o], "A": np.linalg.norm(S, axis=1)[o]}
    return out


def kontrola_szycia(case: Path, src_case: Path, kb: dict) -> dict:
    """K2: komórki bez zmian, +42 ściany wewnętrzne, płaty otworu puste, faceZone 42, V stref = B2, checkMesh OK, płaty panelu i klapy
    geometrycznie = B2."""
    a, b = opis_siatki(case), opis_siatki(src_case)
    cm = cfd.tabele_checkmesh(Path(case) / "log.checkMesh")
    pa, pb = kb["otwor_przegrody"]["platy"]
    fz = list(a["faceZones"].items())
    dV = {z: abs(a["strefy"][z]["V_m3"] / b["strefy"][z]["V_m3"] - 1.0) for z in STREFY}
    nazwy = ("panel_y_max", "klapa_luk", "klapa_otoczenie")
    ga, gb = platy_geom(case, nazwy), platy_geom(src_case, nazwy)
    dpl = {}
    for n in nazwy:
        same = ga[n]["c"].shape == gb[n]["c"].shape
        dpl[n] = {"n_scian": int(ga[n]["c"].shape[0]), "max_dc_m": float(np.max(np.abs(ga[n]["c"] - gb[n]["c"]))) if same else None,
                  "max_dA_m2": float(np.max(np.abs(ga[n]["A"] - gb[n]["A"]))) if same else None}
    ok = (a["n_komorek"] == b["n_komorek"] and a["n_scian_wewn"] - b["n_scian_wewn"] == N_SZYCIE
          and b["platy"][pa] == N_SZYCIE and a["platy"][pa] == 0 and a["platy"][pb] == 0
          and len(fz) == 1 and fz[0][1] == N_SZYCIE and all(v <= TOL_GEOM for v in dV.values())
          and cm["mesh_ok"] and cm["n_bledow_gwiazdka"] == 0 and cm["n_nieudanych"] == 0
          and all(d["max_dc_m"] is not None and d["max_dc_m"] <= TOL_GEOM and d["max_dA_m2"] <= TOL_GEOM for d in dpl.values()))
    return {"status": _status(ok), "n_komorek": [b["n_komorek"], a["n_komorek"]], "n_scian_wewn": [b["n_scian_wewn"], a["n_scian_wewn"]],
            "platy_otworu": {pa: [b["platy"][pa], a["platy"][pa]], pb: [b["platy"][pb], a["platy"][pb]]}, "faceZone": dict(fz),
            "e_V_stref": dV, "checkMesh": {k: cm[k] for k in ("mesh_ok", "n_bledow_gwiazdka", "n_nieudanych", "n_komorek")},
            "platy_B2": dpl}


# ======================= przypadek (spec. §2.3–2.5) =======================
def sondy(case: Path, kb: dict, demo: dict, n: int) -> list[dict]:
    """S1–S3: przyscienne_wlasciciel (k06_7.sondy_scienne, ślad ≤ tol od środka ściany); S4: punkt w prostopadłościanie otoczenia.
    Odmowa E_SONDY."""
    karta_s = kb["sondy"]
    pkt = demo["pola"]["sondy"]["wartosc"]
    sc = [{"sensor_id": sid, "sciana": karta_s[sid]["patch"], "slad_m": pkt[sid]["punkt_m"]}
          for sid in pkt if karta_s[sid]["metoda"] == "przyscienne_wlasciciel"]
    wy = k7.sondy_scienne(case, {"sondy": {"lista": sc}}, n) if sc else []
    tol = float(karta_s["tol_slad_m"])
    for s in wy:
        if not s["d_slad_sciana_m"] <= tol:
            raise K153aError("E_SONDY", f"{s['sensor_id']}: ślad {s['slad_m']} jest {s['d_slad_sciana_m']:.3g} m od płata {s['sciana']} (> {tol} m)")
        s["metoda"] = "przyscienne_wlasciciel"
    ot = demo["pola"]["otoczenie"]["wartosc"]
    a = np.array([ot["x_od_m"], ot["y_od_m"], ot["z_od_m"]], float)
    b = a + float(ot["bok_m"])
    for sid in pkt:
        if karta_s[sid]["metoda"] == "punkt_w_komorce":
            x = np.asarray(pkt[sid]["punkt_m"], float)
            if not (np.all(x > a) and np.all(x < b)):
                raise K153aError("E_SONDY", f"{sid}: punkt {x.tolist()} poza strefą {karta_s[sid]['strefa']}")
            wy.append({"sensor_id": sid, "metoda": "punkt_w_komorce", "strefa": karta_s[sid]["strefa"], "slad_m": x.tolist(), "punkt_m": x.tolist()})
    return wy


def pola_poczatkowe(case: Path, kb: dict) -> dict:
    """0/p, 0/T, 0/U: stan jednorodny z karty; każdy płat (także klapa i puste płaty otworu) jako ściana."""
    pm_b = encje.czytaj_boundary(Path(case) / "constant" / "polyMesh" / "boundary")
    fl = kb["fluid"]
    pola = {"p": ("volScalarField", "[1 -1 -2 0 0 0 0]", f"uniform {float(fl['initial_p_abs_Pa'])!r}", "zeroGradient"),
            "T": ("volScalarField", "[0 0 0 1 0 0 0]", f"uniform {float(fl['initial_T_K'])!r}", "zeroGradient"),
            "U": ("volVectorField", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", "noSlip")}
    for nazwa, (kl, wym, war, bc) in pola.items():
        wpisy = "".join(f"    {p}\n    {{\n        type            {bc};\n    }}\n" for p in pm_b)
        (Path(case) / "0" / nazwa).write_text(cfd._naglowek(kl, nazwa, "0") + f"dimensions      {wym};\ninternalField   {war};\n"
                                              f"boundaryField\n{{\n{wpisy}}}\n", encoding="utf-8", newline="\n")
    return {"platy": list(pm_b), "warunek": "ściana (zeroGradient / noSlip)"}


def zrodlo(case: Path, kb: dict, kp: float, V_mnoznik: float = 1.0) -> dict:
    """fvOptions: q̇ᵥ = kₚ·P₀/V_strefy(przypadek) w strefie źródła na [t_od; t_do] (duration + 0,5Δt). Bramka mocy przed zapisem:
    q̇ᵥ·V_strefy(przypadek) = kₚ·P₀ (≤ TOL_MOCY, E_MOC). V_mnoznik ≠ 1: przypadek błędny X3 (normalizacja na złą objętość)."""
    z, s = kb["strefa_zrodla"], kb["scenariusz_mocy"]
    st = cfd.strefa_po_imporcie(case, z["nazwa"])
    if st["n_komorek"] == 0:
        raise K153aError("E_STREFA", f"strefa {z['nazwa']} pusta w przypadku")
    Q = kp * float(s["P_W"])
    q = Q / (st["V_m3"] * V_mnoznik)
    e = abs(q * st["V_m3"] - Q) / Q
    if not e <= TOL_MOCY:
        raise K153aError("E_MOC", f"q̇ᵥ·V_strefy = {q * st['V_m3']!r} W ≠ kₚ·P₀ = {Q!r} W (e {e:.3g}) — solver nie startuje")
    t0, t1, dts = float(s["t_od_s"]), float(s["t_do_s"]), float(kb["cfd"]["dt_s"])
    txt = cfd._naglowek("dictionary", "fvOptions", "constant") + (
        f"// K15.3a: scenariusz zadany (wybór agenta) P0 = {float(s['P_W'])!r} W na [{t0!r}; {t1!r}) s, kp = {kp!r};\n"
        f"// strefa {z['nazwa']}: {st['n_komorek']} komórek, V = {st['V_m3']!r} m3 (siatka przypadku); q_v = kp P0 / V [W/m3]\n"
        f"zrodlo_luku\n{{\n    type            scalarSemiImplicitSource;\n    timeStart       {t0!r};\n"
        f"    duration        {(t1 - t0) + 0.5 * dts!r};\n    selectionMode   cellZone;\n    cellZone        {z['nazwa']};\n"
        f"    volumeMode      specific;\n    sources\n    {{\n        {cfd.POLE_ENERGII}\n        {{\n"
        f"            explicit    table ( ({t0!r} {q!r}) ({t1!r} {q!r}) );\n            implicit    none;\n        }}\n    }}\n}}\n")
    (Path(case) / "constant" / "fvOptions").write_text(txt, encoding="utf-8", newline="\n")
    return {"strefa": z["nazwa"], "n_komorek": st["n_komorek"], "V_strefy_m3": st["V_m3"], "q_v_W_m3": q, "Q_gaz_W": Q, "e_bramki": e,
            "t_od_s": t0, "t_do_s": t1}


FUNKCJE_STREFY = """    {n}_int {{ type volFieldValue; {w} regionType cellZone; name {z}; operation volIntegrate; fields (rho p); }}
    {n}_K {{ type volFieldValue; {w} regionType cellZone; name {z}; operation weightedVolIntegrate; weightField rho; fields (K); }}
    {n}_sr {{ type volFieldValue; {w} regionType cellZone; name {z}; operation volAverage; fields (p T); }}
    {n}_min {{ type volFieldValue; {w} regionType cellZone; name {z}; operation min; fields (p T); }}
    {n}_max {{ type volFieldValue; {w} regionType cellZone; name {z}; operation max; fields (p T); }}
"""


def funkcje(kb: dict, sondy_pkt: list, fz: str) -> str:
    """Obiekty funkcyjne co krok (spec. §2.5)."""
    w = "libs (fieldFunctionObjects); writeControl timeStep; writeInterval 1; log false; writeFields false;"
    s = "functions\n{\n"
    for z in STREFY:
        s += FUNKCJE_STREFY.format(n=z, z=z, w=w)
    zn = kb["strefa_zrodla"]["nazwa"]
    s += (f"    {zn}_sr {{ type volFieldValue; {w} regionType cellZone; name {zn}; operation volAverage; fields (T); }}\n"
          f"    {zn}_max {{ type volFieldValue; {w} regionType cellZone; name {zn}; operation max; fields (T); }}\n"
          f"    otwor {{ type surfaceFieldValue; {w} regionType faceZone; name {fz}; operation sum; fields (phi); }}\n"
          f"    panel {{ type surfaceFieldValue; {w} regionType patch; name panel_y_max; operation areaAverage; fields (p); }}\n"
          f"    klapa {{ type surfaceFieldValue; {w} regionType patch; name klapa_luk; operation areaAverage; fields (p); }}\n"
          "    sondy\n    {\n        type            probes;\n        libs            (sampling);\n        fields          (p);\n"
          f"        probeLocations  ({' '.join('(' + ' '.join(repr(float(v)) for v in p) + ')' for p in sondy_pkt)});\n"
          "        interpolationScheme cell;\n        writeControl    timeStep;\n        writeInterval   1;\n        log             false;\n    }\n")
    return s + "}\n"


def system(case: Path, kb: dict, schematy: dict, interp: dict, t_kon: float, sondy_pkt: list, fz: str) -> dict:
    """controlDict (+ obiekty funkcyjne), fvSchemes szablonu ze schematami (k06_7._schematy) i interpolacją (k08_4a), fvSolution szablonu."""
    case = Path(case)
    c = kb["cfd"]
    txt = cfd._naglowek("dictionary", "controlDict", "system") + (
        "application     rhoPimpleFoam;\nstartFrom       startTime;\nstartTime       0;\nstopAt          endTime;\n"
        f"endTime         {float(t_kon)!r};\ndeltaT          {float(c['dt_s'])!r};\nwriteControl    timeStep;\n"
        f"writeInterval   {int(c['zapis_co_krokow'])};\npurgeWrite      0;\nwriteFormat     ascii;\nwritePrecision  15;\n"
        f"writeCompression off;\ntimeFormat      general;\ntimePrecision   {int(c['time_precision'])};\nrunTimeModifiable false;\n") + funkcje(kb, sondy_pkt, fz)
    (case / "system" / "controlDict").write_text(txt, encoding="utf-8", newline="\n")
    for rel in ("system/fvSchemes", "system/fvSolution"):
        shutil.copyfile(cfd.SZABLON / rel, case / rel)
    (case / "system" / "topoSetDict").unlink(missing_ok=True)
    sch = k7._schematy(case, schematy)
    si = k08_4a.zastosuj_interpolacje(case, interp)
    return {"schematy": sch, "interpolacja": si, "t_kon_s": float(t_kon)}


def przygotuj(case: Path, kb: dict, kk: dict, root: Path = ROOT) -> dict:
    """Przypadek B′ (spec. §2.2–2.5): kopia siatki B2 → zszycie i strefa (WSL) → sondy → pola → gaz → źródło → system."""
    case = Path(case)
    case.mkdir(parents=True, exist_ok=True)
    sb = kb["wejscia"]["siatka_B2"]
    src = Path(root) / sb["case"]
    kop = kopiuj_siatke(src, case, sb["mesh_id"], kb["case_id"], sb["siatka_id"])
    ps = przygotuj_siatke(case, kb)
    n = int(oss.read_foam_scalar_field(case / "0" / "V").size)
    sd = sondy(case, kb, kk["demo"], n)
    for f in ("p", "T", "U", "meshPhi"):
        (case / "0" / f).unlink(missing_ok=True)
    pp = pola_poczatkowe(case, kb)
    gaz = cfd.zapisz_gaz(case, {"case_id": kb["case_id"], "fluid": kb["fluid"]})
    zr = zrodlo(case, kb, kk["kp"])
    fz = list(faceZones(case))[0]
    sy = system(case, kb, kk["schematy"], kk["interpolacja"], float(kb["cfd"]["okno_s"][1]), [s["punkt_m"] for s in sd], fz)
    return {"case": case, "kopia": kop, "siatka": ps, "sondy": sd, "pola": pp, "gaz": gaz, "zrodlo": zr, "faceZone": fz, "system": sy,
            "mesh_id_B3": encje.mesh_id_polymesh(case, kb["case_id"], sb["siatka_id"] + "_B3")}


def przypadek_D(case_B: Path, case_D: Path, kb: dict, kk: dict) -> dict:
    """Detektor D: kopia przypadku B′ (0/, constant/) ze schematami B (konfiguracja_B E3 v3, bez interpolacji) i oknem 0–0,02 s."""
    case_D = Path(case_D)
    case_D.mkdir(parents=True, exist_ok=True)
    for s in ("0", "constant"):
        shutil.copytree(Path(case_B) / s, case_D / s)
    (case_D / "system").mkdir()
    shutil.copyfile(Path(case_B) / "system" / "controlDict", case_D / "system" / "controlDict")
    k08_4a.skroc_bieg(case_D, float(kb["cfd"]["detektor_D"]["okno_s"][1]))
    for rel in ("system/fvSchemes", "system/fvSolution"):
        shutil.copyfile(cfd.SZABLON / rel, case_D / rel)
    sch = k7._schematy(case_D, kk["e3"]["konfiguracja_B"])
    return {"case": case_D, "schematy": sch, "t_kon_s": float(kb["cfd"]["detektor_D"]["okno_s"][1])}


# ======================= serie i analiza (spec. §3) =======================
def dat(case: Path, nazwa: str) -> tuple[list[str], np.ndarray]:
    """Seria obiektu funkcyjnego `postProcessing/<nazwa>/<start>/*.dat` (jeden start) → (kolumny, dane); czas ściśle rosnący."""
    pl = sorted((Path(case) / "postProcessing" / nazwa).glob("*/*.dat"))
    if len(pl) != 1:
        raise K153aError("E_SERIA", f"{nazwa}: {len(pl)} plików serii (oczekiwany 1)")
    kol, rows = None, []
    for ln in pl[0].read_text(encoding="utf-8").splitlines():
        if ln.startswith("# Time"):
            kol = [x.strip() for x in ln[1:].split("\t") if x.strip()]
        elif ln.strip() and not ln.startswith("#"):
            rows.append([float(x) for x in ln.split()])
    a = np.array(rows)
    if kol is None or a.ndim != 2 or a.shape[0] < 2 or a.shape[1] != len(kol) or not np.all(np.diff(a[:, 0]) > 0):
        raise K153aError("E_SERIA", f"{nazwa}: seria pusta, bez nagłówka albo czas nie rośnie ściśle")
    return kol, a


def kol(case: Path, nazwa: str, c: str) -> tuple[np.ndarray, np.ndarray]:
    k, a = dat(case, nazwa)
    return a[:, 0], a[:, k.index(c)]


def sondy_seria(case: Path) -> tuple[np.ndarray, np.ndarray]:
    a = np.loadtxt(Path(case) / "postProcessing" / "sondy" / "0" / "p", comments="#")
    return a[:, 0], a[:, 1:]


def stan0(case: Path) -> dict:
    """p₀, T₀, R, c_p, γ, κ z plików przypadku (k08_4a.gaz) i V stref z 0/V + cellZones."""
    g = k08_4a.gaz(case)
    V = oss.read_foam_scalar_field(Path(case) / "0" / "V")
    st = cfd.czytaj_strefy(case)
    return g | {"V": {z: float(np.sum(V[st[z]])) for z in st}}


def energia_zrodla(case: Path, t: np.ndarray, dt_s: float) -> dict:
    """Q(t) z fvOptions: q̇ᵥ (tabela stała), V_strefy z przypadku, aktywne kroki t_k ∈ [timeStart; timeStart + duration]."""
    s = (Path(case) / "constant" / "fvOptions").read_text(encoding="utf-8")
    t0 = float(re.search(r"timeStart\s+([^;\s]+);", s).group(1))
    du = float(re.search(r"duration\s+([^;\s]+);", s).group(1))
    zn = re.search(r"cellZone\s+(\w+);", s).group(1)
    tab = [(float(a), float(b)) for a, b in re.findall(r"\(\s*([0-9.eE+\-]+)\s+([0-9.eE+\-]+)\s*\)", s.split("table", 1)[1].split(";", 1)[0])]
    qs = {q for _, q in tab}
    if len(qs) != 1:
        raise K153aError("E_MOC", f"tabela źródła niestała: {tab}")
    q = qs.pop()
    V = oss.read_foam_scalar_field(Path(case) / "0" / "V")
    Vz = float(np.sum(V[cfd.czytaj_strefy(case)[zn]]))
    akt = (t >= t0 - 1e-12) & (t <= t0 + du + 1e-12)
    Q = np.cumsum(np.where(akt, q * Vz * dt_s, 0.0))
    return {"Q_J": Q, "q_v": q, "V_strefy_m3": Vz, "Q_koniec_J": float(Q[-1]), "n_aktywnych": int(akt.sum()), "timeStart": t0, "duration": du}


def bilans(case: Path, dt_s: float) -> dict:
    """T08 (spec. K5): masa i energia obudowy, otoczenia i domeny; masa przedziałów z przepływem przez faceZone otworu (znak s jeden)."""
    s0 = stan0(case)
    g, R = s0["gamma"], s0["R"]
    rho0 = s0["p0_Pa"] / (R * s0["T0_K"])
    t, _ = kol(case, f"{STREFY[0]}_int", "volIntegrate(rho)")
    m = {z: kol(case, f"{z}_int", "volIntegrate(rho)")[1] for z in STREFY}
    E = {z: kol(case, f"{z}_int", "volIntegrate(p)")[1] / (g - 1.0) + kol(case, f"{z}_K", "weightedVolIntegrate(K)")[1] for z in STREFY}
    m0 = {z: rho0 * s0["V"][z] for z in STREFY}
    E0 = {z: s0["p0_Pa"] * s0["V"][z] / (g - 1.0) for z in STREFY}
    zr = energia_zrodla(case, t, dt_s)
    Q, Esk = zr["Q_J"], zr["Q_koniec_J"]
    grupy = {"obudowa": OBUDOWA, "otoczenie": ("otoczenie",), "domena": STREFY}
    out = {"E_skala_J": Esk, "zrodlo": {k: v for k, v in zr.items() if k != "Q_J"}, "grupy": {}}
    for gname, zs in grupy.items():
        mm, mm0 = sum(m[z] for z in zs), sum(m0[z] for z in zs)
        EE, EE0 = sum(E[z] for z in zs), sum(E0[z] for z in zs)
        src = Q if "przedzial_luku" in zs else 0.0
        rm = np.abs(mm - mm0) / mm0
        re_ = np.abs(EE - EE0 - src) / Esk
        out["grupy"][gname] = {"max_rm": float(rm.max()), "max_re": float(re_.max()), "t_max_re_s": float(t[int(np.argmax(re_))]),
                               "re_koniec": float((EE - EE0 - src)[-1] / Esk)}
    tf, phi = kol(case, "otwor", "sum(phi)")
    if tf.shape != t.shape or np.any(np.abs(tf - t) > 1e-12):
        raise K153aError("E_SERIA", "czasy serii otworu ≠ czasy serii stref")
    F = np.cumsum(phi) * dt_s
    dmw = m["przedzial_wylacznika"] - m0["przedzial_wylacznika"]
    sgn = 1.0 if np.dot(dmw, F) >= 0 else -1.0
    rw = np.abs(dmw - sgn * F) / m0["przedzial_wylacznika"]
    rl = np.abs(m["przedzial_luku"] - m0["przedzial_luku"] + sgn * F) / m0["przedzial_luku"]
    out["przedzialy"] = {"znak_s": sgn, "max_rm_wylacznika": float(rw.max()), "max_rm_luku": float(rl.max()),
                         "przeplyw_max_kg": float(np.max(np.abs(F))), "dm_wylacznika_koniec_kg": float(dmw[-1])}
    wm = max([v["max_rm"] for v in out["grupy"].values()] + [float(rw.max()), float(rl.max())])
    we = max(v["max_re"] for v in out["grupy"].values())
    out["T08"] = {"max_rm": wm, "max_re": we, "limit_m": LIMIT_M, "limit_e": LIMIT_E,
                  "status": _status(wm <= LIMIT_M and we <= LIMIT_E)}
    out["_t"], out["_m"], out["_E"], out["_Q"] = t, m, E, Q
    return out


def dT_viol(case: Path, strefa: str, t_do: float | None = None) -> dict:
    """ΔT_viol(t) = T_min − T₀(p_min/p₀)^κ ze strefowych minimów co krok (K08.4a §2.1)."""
    g = k08_4a.gaz(case)
    k, a = dat(case, f"{strefa}_min")
    t, p, T = a[:, 0], a[:, k.index("min(p)")], a[:, k.index("min(T)")]
    w = np.ones_like(t, bool) if t_do is None else t <= t_do + 1e-12
    d = (T - g["T0_K"] * (p / g["p0_Pa"]) ** g["kappa"])[w]
    i = int(np.argmin(d))
    return {"dT_viol_min_K": float(d[i]), "t_s": float(t[w][i]), "T_min_K": float(T[w].min()), "p_min_Pa": float(p[w].min()), "n": int(w.sum()),
            "pierwsze_ponizej_s": float(t[w][np.argmax(d < -DELTA_K)]) if np.any(d < -DELTA_K) else None, "_t": t[w], "_d": d}


def koniec(case: Path) -> dict:
    kb = k08_4a.koniec_biegu(case)
    return kb | k7.czas_biegu(Path(case) / "log.rhoPimpleFoam")


# ======================= przypadki błędne (spec. §4) =======================
def _proba(fn) -> dict:
    n0 = len(cfd.WYWOLANIA_SOLVERA)
    try:
        fn()
        r = {"odmowa": False, "kod": None}
    except Exception as e:  # noqa: BLE001 — kod ocenia test
        r = {"odmowa": True, "kod": getattr(e, "kod", None) or f"WYJATEK_{type(e).__name__}", "komunikat": str(e)[:300]}
    return r | {"starty_solvera": len(cfd.WYWOLANIA_SOLVERA) - n0}


def przypadki_bledne(out: Path, kb: dict, kk: dict, case: Path, root: Path = ROOT) -> dict:
    X = Path(out) / "X"
    X.mkdir(parents=True, exist_ok=True)

    def mod(f):
        k = copy.deepcopy(kb)
        f(k)
        return k

    def x6():
        src = X / "X6" / "src"
        shutil.copytree(Path(root) / kb["wejscia"]["siatka_B2"]["case"] / "constant" / "polyMesh", src / "constant" / "polyMesh")
        f = src / "constant" / "polyMesh" / "points"
        b = bytearray(f.read_bytes())
        j = b.index(b"(", b.index(b"\n(") + 2) + 1
        b[j] = ord("7") if b[j] != ord("7") else ord("8")
        f.write_bytes(bytes(b))
        kopiuj_siatke(src, X / "X6" / "case", kb["wejscia"]["siatka_B2"]["mesh_id"])

    def x3():
        d = X / "X3" / "case"
        for s in ("constant", "0"):
            shutil.copytree(Path(case) / s, d / s)
        (d / "constant" / "fvOptions").unlink()
        zrodlo(d, kb, kk["kp"], V_mnoznik=1.01)

    def x8():
        demo = copy.deepcopy(kk["demo"])
        demo["pola"]["sondy"]["wartosc"]["S1_wyl"]["punkt_m"] = [-0.5, 0.5, 1.143]
        sondy(case, kb, demo, int(oss.read_foam_scalar_field(Path(case) / "0" / "V").size))

    zad = {
        "X1": lambda: kontrola_karty(mod(lambda k: k["scenariusz_mocy"].__setitem__("jednostka", "kW")), root),
        "X2": lambda: kontrola_karty(mod(lambda k: k["strefa_zrodla"].__setitem__("srodek_m", [0.4572, 1.1, 1.143])), root),
        "X3": x3,
        "X4": lambda: kontrola_karty(mod(lambda k: k["cfd"].__setitem__("schematy", dict(kk["e3"]["konfiguracja_B"]))), root),
        "X5": lambda: kontrola_karty(mod(lambda k: k["kp"].__setitem__("wartosc", 0.5)), root),
        "X6": x6,
        "X7": lambda: kontrola_karty(mod(lambda k: k["scenariusz_mocy"].__setitem__("P_W", 5 * float(k["scenariusz_mocy"]["P_W"]))), root),
        "X8": x8,
    }
    ocz = {"X1": "E_JEDNOSTKA", "X2": "E_STREFA", "X3": "E_MOC", "X4": "E_KONFIG", "X5": "E_KP", "X6": "E_WEJSCIE", "X7": "E_ZAKRES",
           "X8": "E_SONDY"}
    res = {x: _proba(f) | {"oczekiwany": ocz[x]} for x, f in zad.items()}
    for x, r in res.items():
        r["status"] = _status(r["odmowa"] and r["kod"] == ocz[x] and r["starty_solvera"] == 0)
    n_ok = sum(r["status"] == "PASS" for r in res.values())
    out_x = {"przypadki": res, "n_ok": n_ok, "n": len(res), "status": _status(n_ok == len(res))}
    _wjson(X / "X.json", out_x)
    return out_x


# ======================= przebieg =======================
def kontrola_wejsc(kb: dict, root: Path = ROOT) -> dict:
    """K1: SHA wejść (karta B3, demo, siatek, zamrożeń, spec.), K15.2b ODEBRANY, mesh_id B2."""
    sb = kb["wejscia"]["siatka_B2"]
    mid = encje.mesh_id_polymesh(Path(root) / sb["case"], kb["case_id"], sb["siatka_id"])
    st = _index(sb["run_id"], root)
    return {"status": _status(st == "ODEBRANY" and mid == sb["mesh_id"]), "K15_2b_INDEX": st, "mesh_id_B2": mid}


def _rel(p: Path, out: Path) -> str:
    return Path(p).relative_to(out).as_posix()


def scena(out: Path, case: Path, s0: dict, sd: list, dT: dict) -> dict:
    """CSV do sceny C2: p̄ przedziałów i otoczenia, p̄ panelu, sondy, ΔT_viol(t) (co krok)."""
    S = Path(out) / "scena"
    S.mkdir(parents=True, exist_ok=True)
    t, _ = kol(case, f"{STREFY[0]}_sr", "volAverage(p)")
    cols = {f"p_{z}_Pa": kol(case, f"{z}_sr", "volAverage(p)")[1] for z in STREFY}
    cols["p_panel_Pa"] = kol(case, "panel", "areaAverage(p)")[1]
    cols["p_klapa_luk_Pa"] = kol(case, "klapa", "areaAverage(p)")[1]
    ts, P = sondy_seria(case)
    if ts.shape != t.shape:
        raise K153aError("E_SERIA", "sondy: inna liczba chwil niż serie stref")
    for j, s in enumerate(sd):
        cols[f"{s['sensor_id']}_Pa"] = P[:, j]
    with open(S / "przebiegi.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("t_s," + ",".join(cols) + "\n")
        for i in range(t.size):
            f.write(repr(float(t[i])) + "," + ",".join(repr(float(v[i])) for v in cols.values()) + "\n")
    with open(S / "dT_viol.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("t_s," + ",".join(f"dT_viol_{z}_K" for z in dT) + "\n")
        tt = next(iter(dT.values()))["_t"]
        for i in range(tt.size):
            f.write(repr(float(tt[i])) + "," + ",".join(repr(float(dT[z]["_d"][i])) for z in dT) + "\n")
    return {"przebiegi": "scena/przebiegi.csv", "dT_viol": "scena/dT_viol.csv", "n_wierszy": int(t.size), "kolumny": list(cols),
            "skonczone": bool(all(np.all(np.isfinite(v)) for v in cols.values()))}


def run(runs: Path, run_id: str | None = None, root: Path = ROOT) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"K15.3a-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    kb = wczytaj_karte(root)
    wej = [KARTA_REL, SPEC_REL, SPEC_WSP_REL, SKRYPT_REL] + [kb["wejscia"][n]["plik"] for n in ("karta_demo", "karta_siatek", "zamrozenie_P7", "zamrozenie_E3_v3")]
    sha_przed = {r: sha256_file(Path(root) / r) for r in wej}
    import scipy  # noqa: F401 — wersja w results
    res = {"run_id": run_id, "stage": "K15", "increment": "K15.3a CFD V3 ze scenariuszem mocy, klapa zamknięta (T08)", "rodzaj": "TECH",
           "etykieta": ETYKIETA, "started": t0.isoformat(), "code_sha256": kod, "env": env_versions() | {"scipy": scipy.__version__},
           "spec": {"file": SPEC_REL, "sha256": sha_przed[SPEC_REL]}, "spec_wspolna": {"file": SPEC_WSP_REL, "sha256": sha_przed[SPEC_WSP_REL]},
           "wejscia_sha256": sha_przed, "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k15_3a"] + sys.argv[1:]),
           "kontrole": {}}
    K = res["kontrole"]
    K["K1"] = kontrola_wejsc(kb, root)
    kk = kontrola_karty(kb, root)
    res["karta"] = {"kp": kk["kp"], "schematy": kk["schematy"], "interpolacja": kk["interpolacja"], "gestosci_karta": kk["gestosci_karta"]}
    cB = out / "cfd" / "Bprim" / "case"
    pb = przygotuj(cB, kb, kk, root)
    res["przypadek"] = {k: v for k, v in pb.items() if k not in ("case",)} | {"case": _rel(cB, out)}
    K["K2"] = kontrola_szycia(cB, Path(root) / kb["wejscia"]["siatka_B2"]["case"], kb)
    st = cfd.czytaj_strefy(cB)
    zn, reg = kb["strefa_zrodla"]["nazwa"], kb["strefa_zrodla"]["region"]
    g_m = gestosci(kb, kk["demo"], pb["zrodlo"]["V_strefy_m3"])
    zk = kb["zakres_sprawdzony_Bprim"]
    w_zak = all(float(zk[c][0]) <= g_m[c] <= float(zk[c][1]) for c in ("E_na_V_przedzialu_kJ_m3", "E_na_V_strefy_MJ_m3"))
    e_V = abs(pb["zrodlo"]["V_strefy_m3"] / float(kb["strefa_zrodla"]["bok_m"]) ** 3 - 1.0)
    w_reg = bool(np.all(np.isin(st[zn], st[reg])))
    K["K3"] = {"status": _status(w_reg and e_V <= float(kb["strefa_zrodla"]["tol_V_wzgl"]) and pb["zrodlo"]["e_bramki"] <= TOL_MOCY and w_zak),
               "komorki_w_regionie": w_reg, "n_komorek": int(st[zn].size), "V_strefy_m3": pb["zrodlo"]["V_strefy_m3"], "e_V_wzgl_bok3": e_V,
               "e_bramki": pb["zrodlo"]["e_bramki"], "gestosci_zmierzone": g_m, "w_zakresie": w_zak}
    cD = out / "cfd" / "D" / "case"
    pd_ = przypadek_D(cB, cD, kb, kk)
    res["przypadek_D"] = {"case": _rel(cD, out), "schematy": pd_["schematy"], "t_kon_s": pd_["t_kon_s"]}
    res["X"] = przypadki_bledne(out, kb, kk, cB, root)
    # biegi kolejno (WSL)
    biegi = {}
    for nazwa, c in (("Bprim", cB), ("D", cD)):
        w = cfd.uruchom_wsl(c, f"K153a_{nazwa}_{os.getpid()}_{uuid.uuid4().hex[:8]}")
        biegi[nazwa] = {k: w.get(k) for k in ("polecenie", "kod", "czas_s", "zakonczony", "n_krokow", "katalog_biegu")}
    res["biegi"] = biegi
    dts, ok_b = float(kb["cfd"]["dt_s"]), biegi["Bprim"]["kod"] == 0
    kn = koniec(cB)
    n_ocz = int(round(float(kb["cfd"]["okno_s"][1]) / dts))
    K["K4"] = {"status": "FAIL", "koniec": kn, "n_krokow_oczekiwane": n_ocz}
    if ok_b:
        t, _ = kol(cB, f"{STREFY[0]}_int", "volIntegrate(rho)")
        ez = energia_zrodla(cB, t, dts)
        Q_ocz = kk["kp"] * float(kb["scenariusz_mocy"]["P_W"]) * (float(kb["scenariusz_mocy"]["t_do_s"]) - float(kb["scenariusz_mocy"]["t_od_s"]))
        e_Q = abs(ez["Q_koniec_J"] / Q_ocz - 1.0)
        K["K4"] |= {"status": _status(kn["End"] and kn["n_krokow"] == n_ocz and abs(kn["t_ostatni_s"] - float(kb["cfd"]["okno_s"][1])) <= 1e-12
                                      and e_Q <= TOL_MOCY), "Q_zrodla_J": ez["Q_koniec_J"], "Q_oczekiwane_J": Q_ocz, "e_Q": e_Q,
                    "n_krokow_aktywnych": ez["n_aktywnych"]}
        bl = bilans(cB, dts)
        K["K5"] = {k: v for k, v in bl.items() if not k.startswith("_")} | {"status": bl["T08"]["status"]}
        s0 = stan0(cB)
        Vob = sum(s0["V"][z] for z in OBUDOWA)
        p_ob = sum(kol(cB, f"{z}_int", "volIntegrate(p)")[1] for z in OBUDOWA) / Vob
        p0d = s0["p0_Pa"] + (s0["gamma"] - 1.0) * bl["_Q"] / Vob
        K["K5"]["wzorzec_0D"] = {"dp_0D_koniec_Pa": float(p0d[-1] - s0["p0_Pa"]), "dp_CFD_koniec_Pa": float(p_ob[-1] - s0["p0_Pa"]),
                                 "e_koniec": float((p_ob[-1] - p0d[-1]) / (p0d[-1] - s0["p0_Pa"]))}
        dT = {z: dT_viol(cB, z) for z in STREFY}
        K["K6"] = {"status": _status(all(dT[z]["dT_viol_min_K"] >= -DELTA_K for z in OBUDOWA)), "delta_K": DELTA_K,
                   "strefy": {z: {k: v for k, v in dT[z].items() if not k.startswith("_")} for z in STREFY}}
        okD = biegi["D"]["kod"] == 0
        tD = float(kb["cfd"]["detektor_D"]["okno_s"][1])
        dD = dT_viol(cD, "przedzial_luku") if okD else None
        dBw = dT_viol(cB, "przedzial_luku", tD)
        K["K7"] = {"status": _status(okD and dD["dT_viol_min_K"] < -DELTA_K and dBw["dT_viol_min_K"] >= -DELTA_K),
                   "B": {k: v for k, v in (dD or {}).items() if not k.startswith("_")}, "Bprim_okno_D": {k: v for k, v in dBw.items() if not k.startswith("_")},
                   "koniec_D": koniec(cD) if okD else None}
        ts, P = sondy_seria(cB)
        ids = [s["sensor_id"] for s in pb["sondy"]]
        j4 = ids.index("S4_otoczenie")
        p_ot = kol(cB, "otoczenie_sr", "volAverage(p)")[1]
        d4, dot = float(np.max(np.abs(P[:, j4] - s0["p0_Pa"]))), float(np.max(np.abs(p_ot - s0["p0_Pa"])))
        K["K8"] = {"status": _status(d4 <= TOL_IZOLACJI_PA and dot <= TOL_IZOLACJI_PA), "max_dp_S4_Pa": d4, "max_dp_otoczenia_Pa": dot,
                   "limit_Pa": TOL_IZOLACJI_PA}
        sc = scena(out, cB, s0, pb["sondy"], {z: dT[z] for z in OBUDOWA})
        chw = cfd.czasy_zapisu(cB)
        chw_ocz = [f"{0.01 * i:.6g}" for i in range(1, 11)]
        K["K9"] = {"status": _status(sc["n_wierszy"] == n_ocz and sc["skonczone"] and chw == chw_ocz
                                     and all(s.get("d_slad_sciana_m", 0.0) <= float(kb["sondy"]["tol_slad_m"]) for s in pb["sondy"])),
                   "scena": sc, "chwile_pol": chw, "sondy": pb["sondy"]}
        n_kom = K["K2"]["n_komorek"][1]
        us = {n: biegi[n]["czas_s"] / (n_kom * (n_ocz if n == "Bprim" else int(round(tD / dts)))) * 1e6 for n in biegi if biegi[n]["kod"] == 0}
        res["kontrole"]["K10"] = {"status": "ZAPIS", "czas_solvera_s": {n: biegi[n]["czas_s"] for n in biegi}, "us_na_komorke_krok": us,
                                  "suma_V3_s": float(sum(biegi[n]["czas_s"] for n in biegi)),
                                  "prognoza_K15_3b_h": None, "uwaga": "prognoza b i c w raporcie z µs/komórkę·krok tego przebiegu"}
        res["dp"] = {"p0_Pa": s0["p0_Pa"], "max_p_przedzialow_Pa": {z: float(kol(cB, f"{z}_sr", "volAverage(p)")[1].max()) for z in OBUDOWA},
                     "max_p_panel_Pa": float(kol(cB, "panel", "areaAverage(p)")[1].max()), "max_sondy_Pa": {i: float(P[:, j].max()) for j, i in enumerate(ids)}}
    sha_po = {r: sha256_file(Path(root) / r) for r in wej}
    res["wejscia_po"] = {"zgodne": sha_po == sha_przed, "zmienione": sorted(r for r in wej if sha_po[r] != sha_przed[r])}
    if not res["wejscia_po"]["zgodne"]:
        K["K1"]["status"] = "FAIL"
    for c in ("K5", "K6", "K7", "K8", "K9"):
        K.setdefault(c, {"status": "FAIL", "powod": "bieg B′ nieukończony"})
    try:
        _plot(out, res, cB, cD, float(kb["cfd"]["dt_s"]))
        K["K11"] = {"status": "ZAPIS", "plik": "K15_3a.png", "sha256": sha256_file(out / "K15_3a.png")}
    except Exception as e:  # obraz nie jest kryterium
        K["K11"] = {"status": "BRAK", "blad": repr(e)}
    res["T08"] = _status(all(K[c]["status"] == "PASS" for c in ("K1", "K2", "K3", "K4", "K5", "K6", "K7", "K8", "K9")) and res["X"]["status"] == "PASS")
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()
                           and (p.suffix in (".json", ".csv", ".dat", ".png") or p.name in encje.PLIKI_POLYMESH + ("V", "C", "fvOptions", "controlDict",
                                                                                                            "fvSchemes", "fvSolution", "p", "T", "U", "faceZones", "topoSetDict")
                                or p.name.startswith("log."))}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    _wjson(out / "results.json", res)
    return out


def _przekroj(case: Path, chwila: str, x0: float, dx: float) -> tuple[np.ndarray, np.ndarray]:
    n = int(oss.read_foam_scalar_field(Path(case) / "0" / "V").size)
    from . import sondy as SD
    C = SD.srodki_komorek(case, n)
    p = oss.read_foam_scalar_field(Path(case) / chwila / "p")
    w = np.abs(C[:, 0] - x0) <= dx
    return C[w], p[w]


def _plot(out: Path, res: dict, cB: Path, cD: Path, dts: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    K = res["kontrole"]
    s0 = stan0(cB)
    p0 = s0["p0_Pa"]
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
    a = ax[0, 0]
    for z, lab in (("przedzial_luku", "przedział łuku"), ("przedzial_wylacznika", "przedział wyłącznika"), ("otoczenie", "otoczenie")):
        t, p = kol(cB, f"{z}_sr", "volAverage(p)")
        a.plot(t * 1e3, (p - p0) / 1e3, label=f"p̄ − p₀ {lab} (CFD)")
    bl = bilans(cB, dts)
    Vob = sum(s0["V"][z] for z in OBUDOWA)
    a.plot(bl["_t"] * 1e3, (s0["gamma"] - 1.0) * bl["_Q"] / Vob / 1e3, "k--", lw=1, label="0D obudowy (zamknięta)")
    a.axvspan(0, 80, color="orange", alpha=0.08, label="łuk 5 MW (scenariusz zadany)")
    a.set_xlabel("t [ms]"), a.set_ylabel("Δp [kPa]"), a.legend(fontsize=7), a.set_title("Ciśnienia przedziałów, klapa zamknięta")
    a = ax[0, 1]
    ts, P = sondy_seria(cB)
    for j, s in enumerate(res["przypadek"]["sondy"]):
        a.plot(ts * 1e3, (P[:, j] - p0) / 1e3, lw=0.8, label=s["sensor_id"])
    a.set_xlabel("t [ms]"), a.set_ylabel("p − p₀ [kPa]"), a.legend(fontsize=7), a.set_title("Sondy S1–S4 (wartość komórki)")
    a = ax[0, 2]
    t, pp = kol(cB, "panel", "areaAverage(p)")
    a.plot(t * 1e3, (pp - p0) / 1e3, label="p̄ panelu − p₀ (obciążenie B4)")
    t, pk = kol(cB, "klapa", "areaAverage(p)")
    a.plot(t * 1e3, (pk - p0) / 1e3, label="p̄ klapy (strona łuku) − p₀")
    a.axhline(10, color="r", ls=":", lw=0.8, label="próg zwolnienia klapy K15.3b (10 kPa)")
    a.set_xlabel("t [ms]"), a.set_ylabel("kPa"), a.legend(fontsize=7), a.set_title("Obciążenie panelu i klapy")
    a = ax[1, 0]
    for z in OBUDOWA:
        d = dT_viol(cB, z)
        a.plot(d["_t"] * 1e3, d["_d"], lw=0.8, label=f"B′ {z}")
    if (cD / "postProcessing").exists():
        d = dT_viol(cD, "przedzial_luku")
        a.plot(d["_t"] * 1e3, d["_d"], "r", lw=0.8, label="B (detektor D) przedzial_luku")
    a.axhline(-1, color="k", ls=":", lw=0.8, label="−1 K (kryterium C)")
    a.set_xlabel("t [ms]"), a.set_ylabel("ΔT_viol [K]"), a.legend(fontsize=7), a.set_title("Granica izentropowa")
    a = ax[1, 1]
    C, p = _przekroj(cB, "0.01", 0.4572, 0.04)
    sc = a.scatter(C[:, 1], C[:, 2], c=(p - p0) / 1e3, s=4, cmap="viridis")
    fig.colorbar(sc, ax=a, label="p − p₀ [kPa]")
    a.set_xlim(-0.05, 2.07), a.set_ylim(-0.05, 2.34), a.set_aspect("equal")
    a.set_xlabel("y [m]"), a.set_ylabel("z [m]"), a.set_title("Pole p, przekrój x ≈ 0,457 m, t = 10 ms")
    a = ax[1, 2]
    a.axis("off")
    txt = [f"{c}: {K[c]['status']}" for c in ("K1", "K2", "K3", "K4", "K5", "K6", "K7", "K8", "K9") if c in K]
    if "max_rm" in K.get("K5", {}).get("T08", {}):
        txt.append(f"T08 rₘ {K['K5']['T08']['max_rm']:.2e}, rₑ {K['K5']['T08']['max_re']:.2e}")
    if "strefy" in K.get("K6", {}):
        txt.append("ΔT_viol min: " + ", ".join(f"{z[10:]} {v['dT_viol_min_K']:.3f} K" for z, v in K["K6"]["strefy"].items() if z in OBUDOWA))
    if K.get("K7", {}).get("B"):
        txt.append(f"detektor B: {K['K7']['B']['dT_viol_min_K']:.2f} K")
    txt.append(f"X: {res['X']['n_ok']}/{res['X']['n']}")
    txt.append(ETYKIETA[:60] + "…")
    a.text(0.02, 0.98, "\n".join(txt), va="top", fontsize=9, family="monospace")
    fig.suptitle(f"K15.3a {res['run_id']} — V3 demo, scenariusz 5 MW × 80 ms, klapa zamknięta (pokaz techniczny)")
    fig.tight_layout()
    fig.savefig(Path(out) / "K15_3a.png", dpi=105)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
