"""Przebieg K15.3b (B3, część 2) — klapa M11 i port M12 w CFD V3: T12 (reszty, półkrok, restart) i T08 z wypływem do otoczenia.

Uruchomienie:  python -X utf8 -m arcflash.k15_3b [--runs runs] [--dev --dev-koniec 0.008 --dev-prog 1000]
Kryteria: raporty/K15_3b_specyfikacja.md (z uzupełnieniami; wspólne: raporty/K15_3_specyfikacja.md). Karty: cfd_B3.json (K15.3a),
zawias_B3.json (M11), klapa_B3.json (port M12, Δt_c, nOuter, okna biegów).
Przypadek bazowy jak K15.3a (k15_3a.przygotuj: kopia siatki B2, zszycie, strefa, sondy) + płaty klapy jako port (port_cfd), nOuter
z karty klapy. Pętla `klapa_cfd.Petla` z gazem `GazCFD` (adaptery stref V3), biegi WSL kolejno: P1 [0; 0,1], P2 (od chwili P1 przed
zwolnieniem), P1s (restart 0,05 → 0,06 s). Przypadki błędne X: 0 startów solvera.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import re
import shutil
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import cfd, encje, oss
from . import k08_4a
from . import k10_2 as K102
from . import k15_3a as A
from . import klapa_cfd as KC
from . import port as M12
from . import port_cfd
from . import sprzezenie as SP
from . import zawias as M11
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

KARTA_KLAPY_REL = "inputs/przypadki/V3-DEMO/klapa_B3.json"
SPEC_REL = "raporty/K15_3b_specyfikacja.md"
SPEC_WSP_REL = "raporty/K15_3_specyfikacja.md"
SPEC_A_REL = "raporty/K15_3a_specyfikacja.md"
K153A_RUN = "K15.3a-20261214T210537-e03b6c8f"
K153A_RESULTS_SHA = "bc263b18ce9a8d559e75a6f826a2cfd2f8e95887415a2318ab769c9e0e8cbc13"
KORZEN_WSL = "arcflash_k15_3b"
STREFY, OBUDOWA = A.STREFY, A.OBUDOWA
LIMIT_M, LIMIT_E, LIMIT_T43, LIMIT_POLKROK = 0.005, 0.02, 0.005, 0.03
TOL_RESZT, DELTA_K, TOL_MOCY = KC.TOL, A.DELTA_K, 1e-9
ETYKIETA = A.ETYKIETA
BLEDY = (KC.KlapaCfdError, SP.SprzezenieError, port_cfd.PortCfdError, M11.ZawiasError, M12.PortError, A.K153aError)


class K153bError(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


BLEDY = BLEDY + (K153bError,)
_status = A._status
_json, _wjson = A._json, A._wjson


# ======================= karty (spec. §2) =======================
def wczytaj_karty(root: Path = ROOT, rel: str = KARTA_KLAPY_REL) -> tuple[dict, dict, dict]:
    kl = _json(Path(root) / rel)
    kb = _json(Path(root) / kl["wejscia"]["karta_B3"]["plik"])
    zaw = _json(Path(root) / kl["wejscia"]["karta_zawiasu"]["plik"])
    return kl, kb, zaw


def kontrola_kart(kl: dict, zaw: dict, root: Path = ROOT) -> M11.Karta:
    """SHA kart B3 i zawiasu = karta klapy (E_WEJSCIE); karta zawiasu przez M11 (E_ZAWIAS, E_ZAKRES, E_ODNIESIENIE); A_max = para płatów
    sprawdza bieg."""
    for n in ("karta_B3", "karta_zawiasu"):
        s = sha256_file(Path(root) / kl["wejscia"][n]["plik"])
        if s != kl["wejscia"][n]["sha256"]:
            raise K153bError("E_WEJSCIE", f"{kl['wejscia'][n]['plik']}: SHA {s[:16]}… ≠ {kl['wejscia'][n]['sha256'][:16]}… z karty klapy")
    kz = M11.karta_z_dict(zaw, "zawias_B3.json")
    Cd = kl["port"]["Cd"]
    if isinstance(Cd, bool) or not isinstance(Cd, (int, float)) or not 0.0 < Cd <= 1.0:
        raise K153bError("E_PARAMETR", f"Cd = {Cd!r} poza (0, 1]")
    return kz


# ======================= przypadek (spec. §3) =======================
def pola_klapy(case: Path, kb: dict, kl: dict) -> dict:
    """0/p, 0/T, 0/U: stan jednorodny z karty; płaty klapy jako port (port_cfd.wpisy_brzegowe), pozostałe płaty ściany (K15.3a)."""
    pm_b = encje.czytaj_boundary(Path(case) / "constant" / "polyMesh" / "boundary")
    fl = kb["fluid"]
    pl = list(kl["port"]["platy"].values())
    w = port_cfd.wpisy_brzegowe(pl, False, {p: float(fl["initial_T_K"]) for p in pl})
    pola = {"p": ("volScalarField", "[1 -1 -2 0 0 0 0]", f"uniform {float(fl['initial_p_abs_Pa'])!r}", "zeroGradient"),
            "T": ("volScalarField", "[0 0 0 1 0 0 0]", f"uniform {float(fl['initial_T_K'])!r}", "zeroGradient"),
            "U": ("volVectorField", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", "noSlip")}
    for nazwa, (klasa, wym, war, bc) in pola.items():
        wpisy = "".join(f"    {p}\n    {{\n        {w[nazwa][p] if p in pl else f'type            {bc};'}\n    }}\n" for p in pm_b)
        (Path(case) / "0" / nazwa).write_text(cfd._naglowek(klasa, nazwa, "0") + f"dimensions      {wym};\ninternalField   {war};\n"
                                              f"boundaryField\n{{\n{wpisy}}}\n", encoding="utf-8", newline="\n")
    return {"platy": list(pm_b), "port": pl}


def funkcje(kb: dict, kl: dict, sondy_pkt: list, fz: str) -> str:
    """Obiekty funkcyjne K15.3a + płaty klapy: Σφ, Σφ·(T, K) z wagą φ, p̄ ważone polem."""
    w = "libs (fieldFunctionObjects); writeControl timeStep; writeInterval 1; log false; writeFields false;"
    s = A.funkcje(kb, sondy_pkt, fz)
    ex = ""
    for p in kl["port"]["platy"].values():
        ex += (f"    {p}_phi {{ type surfaceFieldValue; {w} regionType patch; name {p}; operation sum; fields (phi); }}\n"
               f"    {p}_h {{ type surfaceFieldValue; {w} regionType patch; name {p}; operation weightedSum; weightField phi; fields (T K); }}\n"
               f"    {p}_p {{ type surfaceFieldValue; {w} regionType patch; name {p}; operation areaAverage; fields (p); }}\n")
    assert s.endswith("}\n")
    return s[:-2] + ex + "}\n"


def control_dict(kb: dict, kl: dict, sondy_pkt: list, fz: str, t_kon: float, kroki: int) -> str:
    c = kl["cfd"]
    return cfd._naglowek("dictionary", "controlDict", "system") + (
        "application     rhoPimpleFoam;\nstartFrom       latestTime;\nstartTime       0;\nstopAt          endTime;\n"
        f"endTime         {float(t_kon)!r};\ndeltaT          {float(c['dt_s'])!r};\nwriteControl    timeStep;\n"
        f"writeInterval   {int(kroki)};\npurgeWrite      0;\nwriteFormat     ascii;\nwritePrecision  15;\n"
        f"writeCompression off;\ntimeFormat      general;\ntimePrecision   {int(c['time_precision'])};\nrunTimeModifiable false;\n"
    ) + funkcje(kb, kl, sondy_pkt, fz)


def ustaw_nouter(case: Path, n: int) -> None:
    f = Path(case) / "system" / "fvSolution"
    s = f.read_text(encoding="utf-8")
    if s.count("nOuterCorrectors 1;") != 1:
        raise K153bError("E_PARAMETR", "fvSolution bez jednego wpisu nOuterCorrectors 1 (szablon K06)")
    f.write_text(s.replace("nOuterCorrectors 1;", f"nOuterCorrectors {int(n)};"), encoding="utf-8", newline="\n")


def ustaw_schematy(case: Path, kl: dict) -> dict:
    """D-V3-PORT v1: schematy V3 przy porcie klapy (karta klapy `cfd.schematy_V3`) zastępują wpisy szablonu B′ — każdy wpis raz."""
    f = Path(case) / "system" / "fvSchemes"
    s = f.read_text(encoding="utf-8")
    for k, v in kl["cfd"].get("schematy_V3", {}).items():
        s, n = re.subn(r"(?m)^([ \t]*)" + re.escape(k) + r"\s+[^;\n]+;", lambda m: f"{m.group(1)}{k:<15} {v};", s)
        if n != 1:
            raise K153bError("E_PARAMETR", f"fvSchemes: wpis {k} występuje {n} razy (oczekiwano 1)")
    f.write_text(s, encoding="utf-8", newline="\n")
    return dict(kl["cfd"].get("schematy_V3", {}))


def przygotuj(case: Path, kb: dict, kl: dict, kk: dict, root: Path = ROOT) -> dict:
    """Przypadek bazowy: K15.3a (siatka, zszycie, strefa, sondy, gaz, B′) → płaty klapy jako port, bez fvOptions startu (pętla zapisuje
    źródła każdego odcinka), nOuter z karty, controlDict V3."""
    case = Path(case)
    pb = A.przygotuj(case, kb, kk, root)
    (case / "constant" / "fvOptions").unlink()
    pk = pola_klapy(case, kb, kl)
    ustaw_nouter(case, int(kl["cfd"]["n_outer"]))
    ustaw_schematy(case, kl)
    sp = [s["punkt_m"] for s in pb["sondy"]]
    (case / "system" / "controlDict").write_text(control_dict(kb, kl, sp, pb["faceZone"], 0.0, int(kl["biegi"]["P1"]["kroki_odcinka"])),
                                                encoding="utf-8", newline="\n")
    pl = kl["port"]["platy"]
    para = port_cfd.sprawdz_pare(case, pl[kl["port"]["a"]], pl[kl["port"]["b"]])
    ctx = {"sondy_pkt": sp, "faceZone": pb["faceZone"], "zrodlo": pb["zrodlo"], "sondy": pb["sondy"], "para": para,
           "mesh_id_B3": pb["mesh_id_B3"], "pola": pk}
    _wjson(case.parent / "przygotowanie.json", ctx)
    return pb | {"ctx": ctx}


def prz_v3(case: Path, kl: dict) -> dict:
    """Adapter dla GazCFD/SP._stany: V komórek, strefy, płaty klapy (właściciele, pola)."""
    V = oss.read_foam_scalar_field(Path(case) / "0" / "V")
    st = cfd.czytaj_strefy(case)
    return {"n_komorek": int(V.size), "V": V, "strefy_idx": st,
            "plat_info": {p: port_cfd.plat(case, p) for p in kl["port"]["platy"].values()}}


def uklad(kb: dict, kl: dict, kp: float, prz: dict, A_platu: float) -> KC.Uklad:
    po = kl["port"]
    a, b, zq = po["a"], po["b"], kl["zrodlo"]["strefa"]
    V = {z: float(np.sum(prz["V"][prz["strefy_idx"][z]])) for z in (a, b, zq)}
    s = kb["scenariusz_mocy"]
    return KC.Uklad(a, b, po["platy"][a], po["platy"][b], V, float(kb["fluid"]["gamma"]), float(kb["fluid"]["R_J_kgK"]), float(po["Cd"]),
                    A_platu, float(kl["cfd"]["dt_s"]), kp * float(s["P_W"]), float(s["t_od_s"]), float(s["t_do_s"]),
                    stan_prawa=po["stan_prawa"], relaksacja=bool(po["relaksacja"]), strefa_Q=zq)


def _i(t: float, dts: float) -> int:
    return K102._i(t, dts)


# ======================= bieg sprzężony =======================
def bieg(ident: str, out: Path, run_id: str, baza: Path, kb: dict, kl: dict, kz: M11.Karta, kp: float, kroki: int, koniec_s: float,
         restart: dict | None = None, jednostka: str = port_cfd.JEDNOSTKA, wymus=frozenset()) -> dict:
    """restart: {"case": katalog przypadku źródłowego, "stan": plik stan_<t>.json, "sha256"}."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = _json(Path(baza).parent / "przygotowanie.json")
    res = {"id": ident, "kroki_odcinka": kroki, "koniec_s": koniec_s, "restart": {a: str(b) for a, b in (restart or {}).items()}}
    pw, petla, case_wsl = None, None, None
    t_start = dt.datetime.now().astimezone()
    try:
        dts, prec = float(kl["cfd"]["dt_s"]), int(kl["cfd"]["time_precision"])
        co = int(kl["cfd"]["zapis_pol_co_krokow"])
        i_konca = _i(koniec_s, dts)
        prz = prz_v3(baza, kl)
        u = uklad(kb, kl, kp, prz, float(ctx["para"]["A_m2"]))
        if abs(kz.A_max_m2 - u.A_platu) > 1e-12 * kz.A_max_m2:
            raise K153bError("E_PARAMETR", f"A_max klapy {kz.A_max_m2} ≠ pole płatu {u.A_platu}")
        pw = SP.Powloka()
        res["openfoam"] = pw.wersja
        case_wsl = f"{pw.home}/{KORZEN_WSL}/{run_id}/{ident}/case"
        kod, w = pw.run(f"rm -rf '{case_wsl}' && mkdir -p '{case_wsl}' && cd '{cfd.wslpath(baza)}' && cp -r 0 constant system '{case_wsl}/'")
        if kod != 0:
            raise K153bError("E_SOLVER", f"kopia przypadku bazowego do WSL: {w[-3:]}")
        k_v3 = {"regiony": [SimpleNamespace(id=u.a), SimpleNamespace(id=u.b)], "gamma": u.gamma, "R": u.R}
        gaz = KC.GazCFD(pw, k_v3, case_wsl, prz, dts, prec, co)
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
        sp, fz = ctx["sondy_pkt"], ctx["faceZone"]
        petla = KC.Petla(gaz, u, kz, kz.prog_Pa, k_cd=lambda t1, n: control_dict(kb, kl, sp, fz, t1, n), V_siatki=dict(u.V),
                         wymus=frozenset(wymus), jednostka=jednostka, etykieta=ident)
        (out / "stany").mkdir(exist_ok=True)
        stany = {}

        def zapis(S: KC.Stan):
            if S.i % co == 0:
                f = out / "stany" / f"stan_{S.chwila}.json"
                stany[S.chwila] = {"plik": f.name, "sha256": KC.zapisz_stan(S, gaz.pliki_sha(S.chwila), f, {"run_id": run_id, "bieg": ident}),
                                   "i": S.i, "nr": S.nr}

        if not restart:
            zapis(S0)
        res["start"] = {"i": S0.i, "chwila": S0.chwila, "nr": S0.nr}
        r = petla.bieg(S0, i_konca, kroki, zapis_stanu=zapis)
        res |= {"status": "OBLICZONE", "wynik": r, "stany": stany,
                "uklad": {"a": u.a, "b": u.b, "plat_a": u.plat_a, "plat_b": u.plat_b, "V_m3": u.V, "strefa_Q": u.strefa_Q, "Cd": u.Cd,
                          "A_platu_m2": u.A_platu, "dt_s": dts, "Q_W": u.Q_W, "m_skala_kg_s": petla.m_skala, "stan_prawa": u.stan_prawa,
                          "relaksacja": u.relaksacja}}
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
            res["czas_wywolan_s"] = float(sum(x.get("czas_s", 0.0) or 0.0 for x in petla.iteracje if x.get("status") == "iteracja"))
        else:
            res["biegi_solvera"] = 0
            res["czas_wywolan_s"] = 0.0
        if pw is not None:
            if case_wsl:
                dest = cfd.wslpath(out / "case")
                pw.run(f"if [ -d '{case_wsl}' ]; then cd '{case_wsl}' && if [ -d postProcessing ]; then tar czf postProcessing.tar.gz "
                       f"postProcessing && rm -rf postProcessing; fi && rm -f log.odcinek && mkdir -p '{dest}' && cp -r . '{dest}/' && cd ~ && "
                       f"rm -rf '{case_wsl}'; fi", timeout=1800)
            pw.close()
        res["zegar_biegu_s"] = (dt.datetime.now().astimezone() - t_start).total_seconds()
    _wjson(out / "bieg.json", res)
    return res


# ======================= ocena z plików (spec. §4) =======================
def czytaj(bdir: Path) -> dict:
    return K102.czytaj(bdir)


def serie(case: Path, t_start: float, dts: float, t_end: float, prec: int = 6) -> dict:
    """R1: serie obiektów funkcyjnych i sond z wielu katalogów startu (`postProcessing.tar.gz`): sklejone po chwili startu, czas ściśle
    rosnący, kroki co Δt od t_start + Δt do t_end bez luk i powtórzeń (E_SERIA)."""
    f = Path(case) / "postProcessing.tar.gz"
    if not f.exists():
        raise K153bError("E_SERIA", f"brak {f}")
    raw: dict[str, list] = {}
    with tarfile.open(f, "r:gz") as tf:
        for m in tf.getmembers():
            cz = m.name.split("/")
            if m.isfile() and len(cz) == 4 and cz[0] == "postProcessing":
                raw.setdefault(cz[1], []).append((float(cz[2]), cz[3], tf.extractfile(m).read().decode("utf-8")))
    n = int(round((t_end - t_start) / dts))
    ref = t_start + dts * np.arange(1, n + 1)
    tol = 0.5 * 10.0 ** (1 - prec) * np.abs(ref) + 1e-15
    out = {}
    for obj, lst in raw.items():
        lst.sort(key=lambda x: x[0])
        if len({x[1] for x in lst}) != 1:
            raise K153bError("E_SERIA", f"{obj}: różne nazwy plików w katalogach startu")
        kol, rows = None, []
        for _, nm, txt in lst:
            for ln in txt.splitlines():
                if nm.endswith(".dat") and ln.startswith("# Time"):
                    k = [x.strip() for x in ln[1:].split("\t") if x.strip()]
                    if kol is not None and k != kol:
                        raise K153bError("E_SERIA", f"{obj}: różne kolumny w katalogach startu")
                    kol = k
                elif ln.strip() and not ln.startswith("#"):
                    rows.append([float(x) for x in ln.split()])
        v = np.array(rows, float)
        if v.ndim != 2 or v.shape[0] == 0:
            raise K153bError("E_SERIA", f"{obj}: seria pusta")
        if kol is None:
            kol = ["Time"] + [f"S{j}" for j in range(v.shape[1] - 1)]
        t = v[:, 0]
        if not np.all(np.diff(t) > 0):
            raise K153bError("E_SERIA", f"{obj}: czas nie rośnie ściśle")
        if t.size != n or np.any(np.abs(t - ref) > tol):
            raise K153bError("E_SERIA", f"{obj}: {t.size} kroków, oczekiwano {n} co Δt od {t_start!r} (luka lub powtórzenie)")
        out[obj] = {"t": t, "kol": kol, "v": v, "starty": [x[0] for x in lst]}
    return out


def kolumna(s: dict, obj: str, c: str) -> np.ndarray:
    if obj not in s:
        raise K153bError("E_SERIA", f"brak serii {obj}")
    return s[obj]["v"][:, s[obj]["kol"].index(c)]


def stan_pocz(case: Path, chwila: str, baza: Path) -> dict:
    """m₀, E₀ stref z pól chwili startu (ρ = p/(R_solvera·T), E = ∫p/(γ−1) + ∫½ρ|U|²), gaz z przypadku bazowego."""
    g = k08_4a.gaz(baza)
    V = oss.read_foam_scalar_field(Path(baza) / "0" / "V")
    st = cfd.czytaj_strefy(baza)
    f = port_cfd.pola_chwili(case, chwila, int(V.size))
    rho = f["p"] / (g["R"] * f["T"])
    ek = 0.5 * rho * np.einsum("ij,ij->i", f["U"], f["U"])
    out = {"gaz": g}
    for z in STREFY:
        i = st[z]
        out[z] = {"m0": float(np.sum(rho[i] * V[i])), "E0": float(np.sum(f["p"][i] * V[i]) / (g["gamma"] - 1.0) + np.sum(ek[i] * V[i])),
                  "V": float(np.sum(V[i]))}
    return out


def zrodla_co_krok(K: list, i0: int, n: int) -> dict:
    """Przyrosty Q, W₁, W₂ zastosowane w krokach solvera (stałe w odcinku) i ṁ księgi → skumulowane co krok od i0."""
    q, w1, w2 = np.zeros(n), np.zeros(n), np.zeros(n)
    for r in K:
        a, b = int(r["i_od"]) - i0, int(r["i_do"]) - i0
        m = b - a
        q[a:b] = r["Q_J"] / m
        w1[a:b] = r["W1_zast_J"] / m
        w2[a:b] = r["W2_zast_J"] / m
    return {"Q": np.cumsum(q), "W1": np.cumsum(w1), "W2": np.cumsum(w2)}


def znak_otworu(case: Path) -> dict:
    """R3: znak s z geometrii faceZone. Ściana bez flipMap: φ > 0 = przepływ właściciel → sąsiad; z flipMap odwrotnie. Strefa „od”
    każdej ściany musi być jedna: od przedziału wyłącznika → s = −1 (Σφ > 0 opróżnia przedział wyłącznika), od przedziału łuku → s = +1."""
    pm = encje.czytaj_polymesh(case)
    (nazwa, (lab, flip)), = A.faceZones(case).items()
    st = cfd.czytaj_strefy(case)
    strefa = np.full(pm["n_cells"], -1)
    strefa[st["przedzial_wylacznika"]] = 0
    strefa[st["przedzial_luku"]] = 1
    nin = pm["neighbour"].size
    if np.any(lab >= nin):
        raise K153bError("E_GEOMETRIA", f"faceZone {nazwa}: ściany brzegowe w strefie ścian otworu")
    own, nei = strefa[pm["owner"][lab]], strefa[pm["neighbour"][lab]]
    od = np.where(flip, nei, own)
    do = np.where(flip, own, nei)
    if np.any(od == do) or np.any(od < 0) or len(set(od.tolist())) != 1:
        raise K153bError("E_GEOMETRIA", f"faceZone {nazwa}: niespójna orientacja ścian (od {sorted(set(od.tolist()))})")
    s = -1.0 if od[0] == 0 else 1.0
    return {"faceZone": nazwa, "n_scian": int(lab.size), "n_flip": int(flip.sum()), "od": ["przedzial_wylacznika", "przedzial_luku"][int(od[0])],
            "znak_s": s, "sha256_faceZones": sha256_file(Path(case) / "constant" / "polyMesh" / "faceZones")}


def bilans(d: dict, s: dict, p0: dict, gaz: dict, i0: int, dts: float, s_geom: float, t_zw: float | None, plat_a: str, plat_b: str) -> dict:
    """K9 (T08 z otoczeniem) co krok solvera i K10 (T43) w chwilach końca odcinków."""
    K = d["ksiega"]
    t = s[f"{STREFY[0]}_int"]["t"]
    n = t.size
    zr = zrodla_co_krok(K, i0, n)
    g, cp = gaz["gamma"], gaz["cp"]
    m = {z: kolumna(s, f"{z}_int", "volIntegrate(rho)") for z in STREFY}
    E = {z: kolumna(s, f"{z}_int", "volIntegrate(p)") / (g - 1.0) + kolumna(s, f"{z}_K", "weightedVolIntegrate(K)") for z in STREFY}
    Fm = {p: np.cumsum(kolumna(s, f"{p}_phi", "sum(phi)")) * dts for p in (plat_a, plat_b)}
    Fe = {p: np.cumsum(cp * kolumna(s, f"{p}_h", "weightedSum(T)") + kolumna(s, f"{p}_h", "weightedSum(K)")) * dts for p in (plat_a, plat_b)}
    Mtr = float(np.sum([abs(r["dM_kg"]) for r in K]))
    Esk = max(float(zr["Q"][-1]), float(np.sum([abs(r["dH_J"]) for r in K]) + np.sum([abs(r["W_J"]) for r in K])))
    grupy = {"obudowa": (OBUDOWA, (plat_a,), zr["Q"] - zr["W1"]), "otoczenie": (("otoczenie",), (plat_b,), zr["W2"]),
             "domena": (STREFY, (plat_a, plat_b), zr["Q"] - zr["W1"] + zr["W2"])}
    faz = {"zamknieta": t < (t_zw if t_zw is not None else np.inf) - 1e-12,
           "otwarta_luk": (t >= (t_zw if t_zw is not None else np.inf) - 1e-12) & (t < 0.08 + 1e-12),
           "po_luku": t >= 0.08 + 1e-12}
    out = {"E_skala_J": Esk, "M_przetransportowana_kg": Mtr, "grupy": {}, "_re": {}}
    for gn, (zs, pls, src) in grupy.items():
        mm, mm0 = sum(m[z] for z in zs), sum(p0[z]["m0"] for z in zs)
        EE, EE0 = sum(E[z] for z in zs), sum(p0[z]["E0"] for z in zs)
        FM, FE = sum(Fm[p] for p in pls), sum(Fe[p] for p in pls)
        rm = np.abs(mm - mm0 + FM) / max(mm0, Mtr)
        re_ = np.abs(EE - EE0 + FE - src) / Esk
        out["_re"][gn] = re_
        out["grupy"][gn] = {"max_rm": float(rm.max()), "max_re": float(re_.max()), "t_max_re_s": float(t[int(np.argmax(re_))]),
                            "re_koniec": float((EE - EE0 + FE - src)[-1] / Esk),
                            "re_fazy": {f: (float(re_[w].max()) if w.any() else None) for f, w in faz.items()}}
    F = np.cumsum(kolumna(s, "otwor", "sum(phi)")) * dts
    dmw = m["przedzial_wylacznika"] - p0["przedzial_wylacznika"]["m0"]
    dml = m["przedzial_luku"] - p0["przedzial_luku"]["m0"]
    rw = np.abs(dmw - s_geom * F) / p0["przedzial_wylacznika"]["m0"]
    rl = np.abs(dml + s_geom * F + Fm[plat_a]) / p0["przedzial_luku"]["m0"]
    s_dane = 1.0 if np.dot(dmw, F) >= 0 else -1.0
    out["przedzialy"] = {"znak_s_geometria": s_geom, "znak_s_dane": s_dane, "zgodne": s_dane == s_geom, "max_rm_wylacznika": float(rw.max()),
                         "max_rm_luku": float(rl.max()), "przeplyw_otworu_max_kg": float(np.max(np.abs(F)))}
    wm = max([v["max_rm"] for v in out["grupy"].values()] + [float(rw.max()), float(rl.max())])
    we = max(v["max_re"] for v in out["grupy"].values())
    out["T08"] = {"max_rm": wm, "max_re": we, "limit_m": LIMIT_M, "limit_e": LIMIT_E,
                  "status": _status(wm <= LIMIT_M and we <= LIMIT_E and s_dane == s_geom)}
    # T43 w chwilach końca odcinków
    idx = np.array([int(r["i_do"]) - i0 - 1 for r in K])
    dM = np.cumsum([r["dM_kg"] for r in K])
    Mc = np.cumsum([abs(r["dM_kg"]) for r in K])
    Ca, Cb = Fm[plat_a][idx], Fm[plat_b][idx]
    j = np.nonzero(Mc > 0)[0]
    t43 = {"max_M1": float((np.abs(Ca + Cb)[j] / Mc[j]).max()) if j.size else None,
           "max_M2_a": float((np.abs(Ca - dM)[j] / Mc[j]).max()) if j.size else None,
           "max_M2_b": float((np.abs(Cb + dM)[j] / Mc[j]).max()) if j.size else None}
    t43["status"] = _status(t43["max_M1"] is not None and max(t43["max_M1"], t43["max_M2_a"], t43["max_M2_b"]) <= LIMIT_T43)
    out["T43"] = t43
    out["e_H_portu"] = float(abs(Fe[plat_a][-1] + Fe[plat_b][-1]) / Esk)
    out["_t"], out["_m"], out["_E"], out["_Q"] = t, m, E, zr["Q"]
    return out


def dT_viol(s: dict, gaz: dict, strefa: str) -> dict:
    t = s[f"{strefa}_min"]["t"]
    p, T = kolumna(s, f"{strefa}_min", "min(p)"), kolumna(s, f"{strefa}_min", "min(T)")
    d = T - gaz["T0_K"] * (p / gaz["p0_Pa"]) ** gaz["kappa"]
    i = int(np.argmin(d))
    return {"dT_viol_min_K": float(d[i]), "t_s": float(t[i]), "T_min_K": float(T.min()), "_t": t, "_d": d}


def zwolnienie(d: dict, kz: M11.Karta) -> dict:
    """K8: zwolnienie raz, w pierwszej chwili tₙ historii z Δp_klapy,ₙ ≥ próg; kontakt najwyżej raz; θ ≤ θ_max; A = A_geo(θ)."""
    H, K = d["historia"], d["ksiega"]
    zw = [(r["krok"], float(x.split("@")[1])) for r in K for x in r["zdarzenia"].split(";") if x.startswith("zwolnienie@")]
    ko = [r["krok"] for r in K for x in r["zdarzenia"].split(";") if x.startswith("kontakt@")]
    pierwszy = None
    for h in H:
        if h["zwolniony"]:
            break
        if h["plok_a_Pa"] - h["plok_b_Pa"] >= kz.prog_Pa:
            pierwszy = h["t_s"]
            break
    eA = max([abs(r["A"] - M11.A_geo(r["theta"], kz)) / kz.A_max_m2 for r in K] + [0.0])
    zwolniony_na_starcie = bool(H[0]["zwolniony"])
    ok_zw = (len(zw) == 1 and pierwszy is not None and abs(zw[0][1] - pierwszy) <= 1e-12) or (zwolniony_na_starcie and not zw)
    mx = max(r["theta"] for r in K)
    ok = ok_zw and len(ko) <= 1 and mx <= kz.theta_max_rad and eA <= 1e-12
    return {"status": _status(ok), "zwolnienie_s": [x[1] for x in zw], "pierwsza_chwila_progu_s": pierwszy, "zwolniony_na_starcie": zwolniony_na_starcie,
            "kontakt_krok": ko, "max_theta_rad": mx, "theta_max_rad": kz.theta_max_rad, "max_e_A_geo": eA}


def praca_raz(d: dict, V: dict, a: str, b: str) -> dict:
    """K8: W₁ − W₂ = W M11; fvOptions odcinka n+1 = W kroku n (q̇ᵥ·V_strefy·Δt); Σ zastosowane + oczekująca = Σ W (≤10⁻¹²)."""
    K, wej = d["ksiega"], {w["krok"]: w["pliki"] for w in d["wejscia"]}
    skala = max([abs(r["W1_J"]) for r in K] + [1e-300])
    e_str = max([abs((r["W1_J"] - r["W2_J"]) - r["W_J"]) / skala for r in K] + [0.0])
    e_zast, W_prev = 0.0, None
    for r in K:
        q = K102._fv(wej[r["krok"]]["constant/fvOptions"])
        W1f, W2f = -q["praca_klapy_a"] * V[a] * r["dt"], q["praca_klapy_b"] * V[b] * r["dt"]
        e_zast = max(e_zast, abs(W1f - r["W1_zast_J"]) / skala, abs(W2f - r["W2_zast_J"]) / skala)
        if W_prev is not None:
            e_zast = max(e_zast, abs(r["W1_zast_J"] - W_prev[0]) / skala, abs(r["W2_zast_J"] - W_prev[1]) / skala)
        W_prev = (r["W1_J"], r["W2_J"])
    ocz = d["bieg"]["wynik"]["W_oczekujaca_J"]
    s1 = sum(r["W1_zast_J"] for r in K) + ocz[0] - (K[0]["W1_zast_J"] if K else 0.0)
    e_suma = abs(s1 - sum(r["W1_J"] for r in K)) / skala
    return {"max_e_strony": e_str, "max_e_zastosowana": e_zast, "e_suma": e_suma, "W_M11_J": sum(r["W_J"] for r in K),
            "W1_suma_J": sum(r["W1_J"] for r in K), "W2_suma_J": sum(r["W2_J"] for r in K), "status": _status(max(e_str, e_zast, e_suma) <= 1e-12)}


def log_info(case: Path) -> dict:
    """K4 (R7): równania e z maxIter 1000, max Courant, liczba kroków."""
    s = (Path(case) / "log.rhoPimpleFoam").read_text(encoding="utf-8", errors="replace")
    e = re.findall(r"Solving for e,.*No Iterations (\d+)", s)
    co = [float(x) for x in re.findall(r"Courant Number mean: \S+ max: (\S+)", s)]
    return {"n_rownan_e": len(e), "n_e_maxIter_1000": sum(1 for x in e if int(x) >= 1000), "max_Courant": max(co) if co else None,
            "n_bledow_FATAL": len(re.findall(r"FOAM FATAL", s))}


def piki(d: dict, s: dict, t_od: float) -> dict:
    K = [r for r in d["ksiega"] if r["t_od"] >= t_od - 1e-12]
    t = s[f"{STREFY[0]}_sr"]["t"]
    w = t > t_od + 1e-12
    out = {"pik_mdot_kg_s": float(max(abs(0.5 * (r["mdot_s"] + r["mdot_e"])) for r in K))}
    for z in OBUDOWA:
        out[f"pik_p_{z}_Pa"] = float(kolumna(s, f"{z}_sr", "volAverage(p)")[w].max())
    out["pik_p_panel_Pa"] = float(kolumna(s, "panel", "areaAverage(p)")[w].max())
    out["max_dp_klapy_Pa"] = float(max(r["dp_panel_Pa"] for r in K))
    return out


def ocena_biegu(bdir: Path, baza: Path, kz: M11.Karta, kl: dict, t_koniec: float) -> dict:
    bdir = Path(bdir)
    d = czytaj(bdir)
    o = {"status_biegu": d["bieg"]["status"], "wynik": d["bieg"].get("wynik"), "biegi_solvera": d["bieg"].get("biegi_solvera"),
         "czas_wywolan_s": d["bieg"].get("czas_wywolan_s"), "zegar_biegu_s": d["bieg"].get("zegar_biegu_s")}
    if d["bieg"]["status"] != "OBLICZONE" or d["bieg"]["wynik"]["status"] != "ukonczony":
        o["status"] = "FAIL"
        return o
    dts = float(kl["cfd"]["dt_s"])
    st0 = d["bieg"]["start"]
    i0, ch0 = int(st0["i"]), st0["chwila"]
    t0 = i0 * dts
    pa, pb = kl["port"]["platy"][kl["port"]["a"]], kl["port"]["platy"][kl["port"]["b"]]
    o["reszty"] = K102.reszty(d, kz)
    o["ksiega"] = KC.sprawdz_ksiege(d["ksiega"], d["historia"])
    o["zwolnienie"] = zwolnienie(d, kz)
    o["praca"] = praca_raz(d, d["bieg"]["uklad"]["V_m3"], kl["port"]["a"], kl["port"]["b"])
    case = bdir / "case"
    s = serie(case, t0, dts, t_koniec, int(kl["cfd"]["time_precision"]))
    o["serie"] = {"n_obiektow": len(s), "n_krokow": int(s[f"{STREFY[0]}_int"]["t"].size), "starty_min": min(len(v["starty"]) for v in s.values()),
                  "status": "PASS"}
    gaz = k08_4a.gaz(baza)
    p0 = stan_pocz(case, ch0, baza)
    zw = o["zwolnienie"]["zwolnienie_s"]
    sg = znak_otworu(baza)
    o["znak_otworu"] = sg
    bl = bilans(d, s, p0, gaz, i0, dts, sg["znak_s"], zw[0] if zw else (t0 if o["zwolnienie"]["zwolniony_na_starcie"] else None), pa, pb)
    o["bilans"] = {k: v for k, v in bl.items() if not k.startswith("_")}
    o["dT_viol"] = {z: {k: v for k, v in dT_viol(s, gaz, z).items() if not k.startswith("_")} for z in STREFY}
    o["kryterium_C"] = _status(all(o["dT_viol"][z]["dT_viol_min_K"] >= -DELTA_K for z in OBUDOWA))
    Qk = sum(r["Q_J"] for r in d["ksiega"])
    sc = d["bieg"]["uklad"]
    kp_P = sc["Q_W"]
    t_luk = max(0.0, min(0.08, t_koniec) - max(0.0, t0))
    o["energia_zrodla"] = {"Q_ksiegi_J": Qk, "Q_oczekiwane_J": kp_P * t_luk, "e": abs(Qk - kp_P * t_luk) / (kp_P * t_luk) if t_luk else abs(Qk)}
    o["log"] = log_info(case)
    o["status"] = _status(o["reszty"]["status"] == "PASS" and o["ksiega"]["status"] == "PASS" and o["zwolnienie"]["status"] == "PASS"
                          and o["praca"]["status"] == "PASS" and o["energia_zrodla"]["e"] <= TOL_MOCY and o["log"]["n_bledow_FATAL"] == 0)
    o["_s"], o["_bl"], o["_d"] = s, bl, d
    return o


# ======================= przypadki błędne (spec. §5) =======================
def przypadki_bledne(out: Path, run_id: str, kl: dict, kb: dict, zaw: dict, kz: M11.Karta, kp: float, baza: Path, p1: Path, root: Path = ROOT) -> dict:
    X = Path(out) / "X"
    X.mkdir(parents=True, exist_ok=True)

    def zaw_mod(**kw):
        z = copy.deepcopy(zaw)
        z.update(kw)
        return lambda: M11.karta_z_dict(z, "X")

    def x5():
        st = _json(Path(p1) / "bieg.json")["stany"]
        c = "0.05" if "0.05" in st else sorted(st, key=lambda x: st[x]["i"])[1]
        src = X / "X5" / "src"
        shutil.copytree(Path(p1) / "case" / c, src / c)
        f = src / c / "p"
        b = bytearray(f.read_bytes())
        j = b.index(b"internalField") + 40
        b[j] = ord("7") if b[j] != ord("7") else ord("8")
        f.write_bytes(bytes(b))
        r = bieg("X5", X / "X5", run_id, baza, kb, kl, kz, kp, 20, st[c]["i"] * float(kl["cfd"]["dt_s"]) + 0.0002,
                 restart={"case": src, "stan": Path(p1) / "stany" / st[c]["plik"], "sha256": st[c]["sha256"]})
        if r["status"] == "ODMOWA":
            raise KC.KlapaCfdError(r["kod"], r["komunikat"])
        return r

    def x6():
        prz = prz_v3(baza, kl)
        u = uklad(kb, kl, kp, prz, 0.3)
        V = dict(u.V)
        V[u.a] *= 1.01
        KC.fv_options_odcinka(u, 0.0, 1.0, 1.0, 2e-4, V)

    def x7():
        prz = prz_v3(baza, kl)
        u = uklad(kb, kl, kp, prz, 0.3)
        port_cfd.rekord({"mdot": 1.0, "h_t": 3e5}, "m3/s")

    def x8():
        k = copy.deepcopy(kl)
        k["wejscia"]["karta_zawiasu"]["sha256"] = "0" * 64
        kontrola_kart(k, zaw, root)

    d = czytaj(p1)
    K = d["ksiega"]
    j = max(range(len(K)), key=lambda i: abs(K[i]["dM_kg"]))

    def x9():
        r = KC.sprawdz_ksiege(K[:j + 1] + [K[j]] + K[j + 1:], d["historia"])
        if r["status"] == "FAIL":
            raise KC.KlapaCfdError(r["kod"], r["powod"])

    def x10():
        d8 = copy.deepcopy(d)
        g = K102.proba_przyjeta(d8["iteracje"], K[j])
        g[-1]["dp_k"] = g[-2]["dp_k"] + 2e-3 * kz.prog_Pa
        r = K102.reszty(d8, kz)
        if r["status"] == "FAIL":
            raise KC.KlapaCfdError(r["kod"], f"kroki {r['kroki_zle']}")

    zad = {"X1": zaw_mod(Cd=0.8), "X2": zaw_mod(theta_max_rad=1.6), "X3": zaw_mod(ciezar_Nm=17.3),
           "X4": zaw_mod(prog={"wartosc": 1e4, "jednostka": "Pa", "odniesienie": "przyrost"}), "X5": x5, "X6": x6, "X7": x7, "X8": x8,
           "X9": x9, "X10": x10}
    ocz = {"X1": "E_ZAWIAS", "X2": "E_ZAWIAS", "X3": "E_ZAKRES", "X4": "E_ODNIESIENIE", "X5": "E_RESTART", "X6": "E_MOC", "X7": "E_JEDNOSTKA",
           "X8": "E_WEJSCIE", "X9": "E_KSIEGA_DUPLIKAT", "X10": "E_RESZTY"}
    res = {}
    for x, f in zad.items():
        n0 = len(cfd.WYWOLANIA_SOLVERA)
        try:
            w = f()
            r = {"odmowa": False, "kod": None}
            if isinstance(w, dict) and "biegi_solvera" in w:
                r["biegi_solvera"] = w["biegi_solvera"]
        except Exception as e:  # noqa: BLE001 — kod ocenia test
            r = {"odmowa": True, "kod": getattr(e, "kod", None) or f"WYJATEK_{type(e).__name__}", "komunikat": str(e)[:300]}
        bx = X / x / "bieg.json"
        r["starty_solvera"] = (len(cfd.WYWOLANIA_SOLVERA) - n0) + (int(_json(bx).get("biegi_solvera", 0)) if bx.exists() else 0)
        r["oczekiwany"] = ocz[x]
        r["status"] = _status(r["odmowa"] and r["kod"] == ocz[x] and r["starty_solvera"] == 0)
        res[x] = r
    n_ok = sum(r["status"] == "PASS" for r in res.values())
    out_x = {"przypadki": res, "n_ok": n_ok, "n": len(res), "status": _status(n_ok == len(res)), "krok_X9_X10": K[j]["krok"]}
    _wjson(X / "X.json", out_x)
    return out_x


# ======================= kontrole przypadku (K1–K3) =======================
def kontrola_wejsc(kl: dict, kb: dict, root: Path = ROOT) -> dict:
    st = A._index(K153A_RUN, root)
    s = sha256_file(Path(root) / "runs" / K153A_RUN / "results.json")
    k2b = A.kontrola_wejsc(kb, root)
    return {"status": _status(st == "ODEBRANY" and s == K153A_RESULTS_SHA and k2b["status"] == "PASS"), "K15_3a_INDEX": st,
            "K15_3a_results_sha256": s, "K15_2b": k2b}


def wpisy_pliku(case: Path, pole: str) -> dict:
    s = (Path(case) / "0" / pole).read_text(encoding="utf-8")
    b = s[s.index("boundaryField"):]
    pm_b = encje.czytaj_boundary(Path(case) / "constant" / "polyMesh" / "boundary")
    return {p: " ".join((port_cfd._wpis(b, p) or "").split()) for p in pm_b}


OCZ_FUNKCJE = {"volIntegrate": "fields (rho p)", "weightedVolIntegrate": "fields (K)", "volAverage": None, "min": "fields (p T)", "max": None,
               "sum": "fields (phi)", "weightedSum": "fields (T K)", "areaAverage": "fields (p)"}


def obiekty(cd: str) -> dict:
    """Obiekty funkcyjne controlDict: nazwa → słownik wpisów (type, operation, regionType, name, fields, weightField)."""
    out = {}
    for m in re.finditer(r"^    (\w+) \{ (type [^}]*)\}$", cd, re.M):
        out[m.group(1)] = {k: v.strip() for k, v in re.findall(r"(\w+) ([^;]+);", m.group(2))}
    return out


def kontrola_przypadku(case: Path, kb: dict, kl: dict) -> dict:
    """K3 (R2): asercje semantyczne warunków brzegowych, obiektów funkcyjnych, sond, nOuter, schematów, gazu."""
    pl = list(kl["port"]["platy"].values())
    zle = []
    W = {f: wpisy_pliku(case, f) for f in ("p", "T", "U")}
    for p in W["p"]:
        if p in pl:
            ok = (W["p"][p] == "type zeroGradient;" and W["T"][p].startswith("type uniformInletOutlet;") and f'"<constant>/port/T_{p}"' in W["T"][p]
                  and W["U"][p].startswith("type flowRateInletVelocity;") and f'massFlowRate {{ type tableFile; file "<constant>/port/mdot_{p}"; }}' in W["U"][p])
        else:
            ok = W["p"][p] == "type zeroGradient;" and W["T"][p] == "type zeroGradient;" and W["U"][p] == "type noSlip;"
        if not ok:
            zle.append(f"warunki {p}: {W['p'][p]} | {W['T'][p]} | {W['U'][p]}")
    cd = (Path(case) / "system" / "controlDict").read_text(encoding="utf-8")
    ob = obiekty(cd)
    ocz = {}
    for z in STREFY:
        ocz |= {f"{z}_int": ("cellZone", z, "volIntegrate", "(rho p)"), f"{z}_K": ("cellZone", z, "weightedVolIntegrate", "(K)"),
                f"{z}_sr": ("cellZone", z, "volAverage", "(p T)"), f"{z}_min": ("cellZone", z, "min", "(p T)"), f"{z}_max": ("cellZone", z, "max", "(p T)")}
    zn = kb["strefa_zrodla"]["nazwa"]
    ocz |= {f"{zn}_sr": ("cellZone", zn, "volAverage", "(T)"), f"{zn}_max": ("cellZone", zn, "max", "(T)"),
            "panel": ("patch", "panel_y_max", "areaAverage", "(p)"), "klapa": ("patch", pl[0], "areaAverage", "(p)")}
    for p in pl:
        ocz |= {f"{p}_phi": ("patch", p, "sum", "(phi)"), f"{p}_h": ("patch", p, "weightedSum", "(T K)"), f"{p}_p": ("patch", p, "areaAverage", "(p)")}
    for n, (rt, nm, op, fl) in ocz.items():
        o = ob.get(n, {})
        if not (o.get("regionType") == rt and o.get("name") == nm and o.get("operation") == op and o.get("fields") == fl
                and o.get("writeInterval") == "1" and (op not in ("weightedSum",) or o.get("weightField") == "phi")
                and (op != "weightedVolIntegrate" or o.get("weightField") == "rho")):
            zle.append(f"obiekt {n}: {o}")
    o = ob.get("otwor", {})
    if not (o.get("regionType") == "faceZone" and o.get("operation") == "sum" and o.get("fields") == "(phi)"):
        zle.append(f"obiekt otwor: {o}")
    if not re.search(r"interpolationScheme\s+cell;", cd) or "startFrom       latestTime;" not in cd:
        zle.append("sondy: interpolationScheme cell / startFrom latestTime")
    fs = (Path(case) / "system" / "fvSolution").read_text(encoding="utf-8")
    m = re.findall(r"nOuterCorrectors\s+(\d+);", fs)
    if m != [str(int(kl["cfd"]["n_outer"]))]:
        zle.append(f"nOuter {m}")
    sch = (Path(case) / "system" / "fvSchemes").read_text(encoding="utf-8")
    for k, v in {**kb["cfd"]["schematy"], **kb["cfd"]["interpolacja"], **kl["cfd"].get("schematy_V3", {})}.items():
        if not re.search(re.escape(k) + r"\s+" + re.escape(v) + r"\s*;", sch):
            zle.append(f"fvSchemes {k} ≠ {v}")
    th = (Path(case) / "constant" / "thermophysicalProperties").read_text(encoding="utf-8")
    g, R = float(kb["fluid"]["gamma"]), float(kb["fluid"]["R_J_kgK"])
    cp = float(re.search(r"Cp\s+([0-9.eE+\-]+)", th).group(1))
    mw = float(re.search(r"molWeight\s+([0-9.eE+\-]+)", th).group(1))
    if abs(cp / (g * R / (g - 1.0)) - 1.0) > 1e-12 or abs(mw / (cfd.RU_SOLVERA / R) - 1.0) > 1e-12:
        zle.append(f"gaz Cp {cp}, molWeight {mw}")
    return {"status": _status(not zle), "bledy": zle[:20], "n_obiektow": len(ob)}


# ======================= przebieg =======================
def start_P2(p1: Path, dts: float, d1: dict) -> dict:
    """Reguła karty: chwila zatrzymana P1 (co 10 ms) największa ≤ t_zw(P1) − 0,005 s (≥ 0)."""
    st = _json(Path(p1) / "bieg.json")["stany"]
    tz = [float(x.split("@")[1]) for r in d1["ksiega"] for x in r["zdarzenia"].split(";") if x.startswith("zwolnienie@")]
    if not tz:
        raise K153bError("E_PARAMETR", "P1 bez zwolnienia klapy — P2 nieokreślony")
    kand = [c for c in st if st[c]["i"] * dts <= tz[0] - 0.005 + 1e-12]
    c = max(kand, key=lambda x: st[x]["i"])
    return {"chwila": c, "i": st[c]["i"], "t_zw_P1_s": tz[0]}


def run(runs: Path, run_id: str | None = None, root: Path = ROOT, dev: dict | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or (f"K15.3b-{t0:%Y%m%dT%H%M%S}-{kod[:8]}" if not dev else f"K15.3b-DEV-{t0:%Y%m%dT%H%M%S}")
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    kl, kb, zaw = wczytaj_karty(root)
    wej = [KARTA_KLAPY_REL, kl["wejscia"]["karta_B3"]["plik"], kl["wejscia"]["karta_zawiasu"]["plik"], SPEC_REL, SPEC_WSP_REL, SPEC_A_REL,
           A.SKRYPT_REL] + [kb["wejscia"][n]["plik"] for n in ("karta_demo", "karta_siatek", "zamrozenie_P7", "zamrozenie_E3_v3")]
    sha_przed = {r: sha256_file(Path(root) / r) for r in wej}
    import scipy  # noqa: F401 — wersja w results
    res = {"run_id": run_id, "stage": "K15", "increment": "K15.3b klapa M11/M12 w CFD V3 (T12, T08 z otoczeniem)", "rodzaj": "TECH" if not dev else "DEV",
           "etykieta": ETYKIETA, "started": t0.isoformat(), "code_sha256": kod, "env": env_versions() | {"scipy": scipy.__version__},
           "spec": {"file": SPEC_REL, "sha256": sha_przed[SPEC_REL]}, "wejscia_sha256": sha_przed, "dev": dev,
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k15_3b"] + sys.argv[1:]), "kontrole": {}}
    K = res["kontrole"]
    K["K1"] = kontrola_wejsc(kl, kb, root)
    kz = kontrola_kart(kl, zaw, root)
    if dev and dev.get("prog") is not None:
        kz = M11.karta_z_dict({**zaw, "prog": {**zaw["prog"], "wartosc": float(dev["prog"])}}, "DEV")
    kk = A.kontrola_karty(kb, root)
    res["karta_zawiasu"] = {"J_kgm2": kz.J_kgm2, "prog_Pa": kz.prog_Pa, "theta_max_rad": kz.theta_max_rad, "A_max_m2": kz.A_max_m2, "c_m3": kz.c_m3}
    baza = out / "cfd" / "baza" / "case"
    pb = przygotuj(baza, kb, kl, kk, root)
    res["przypadek"] = {k: v for k, v in pb.items() if k not in ("case", "ctx")} | {"case": A._rel(baza, out), "para": pb["ctx"]["para"]}
    k2 = A.kontrola_szycia(baza, Path(root) / kb["wejscia"]["siatka_B2"]["case"], kb)
    zo = znak_otworu(baza)
    k3a = _json(Path(root) / "runs" / K153A_RUN / "results.json")["przypadek"]["mesh_id_B3"]
    K["K2"] = k2 | {"para_klapy": pb["ctx"]["para"], "mesh_id_B3": pb["mesh_id_B3"], "mesh_id_B3_K15_3a": k3a, "faceZones": zo,
                    "status": _status(k2["status"] == "PASS" and pb["mesh_id_B3"] == k3a)}
    K["K3"] = kontrola_przypadku(baza, kb, kl)
    dts = float(kl["cfd"]["dt_s"])
    C = out / "cfd"
    b = kl["biegi"]
    kon = float(dev["koniec"]) if dev else float(b["P1"]["koniec_s"])
    biegi = {"P1": bieg("P1", C / "P1", run_id, baza, kb, kl, kz, kk["kp"], int(b["P1"]["kroki_odcinka"]), kon)}
    oc = {}
    if biegi["P1"]["status"] == "OBLICZONE" and not dev:
        d1 = czytaj(C / "P1")
        try:
            sp2 = start_P2(C / "P1", dts, d1)
            res["start_P2"] = sp2
            st1 = biegi["P1"]["stany"]
            biegi["P2"] = bieg("P2", C / "P2", run_id, baza, kb, kl, kz, kk["kp"], int(b["P2"]["kroki_odcinka"]), float(b["P2"]["koniec_s"]),
                               restart=K102._restart(C / "P1", sp2["chwila"], st1) if sp2["i"] > 0 else None)
            cs = KC.nazwa_czasu(_i(float(b["P1s"]["start_s"]), dts), dts, int(kl["cfd"]["time_precision"]))
            biegi["P1s"] = bieg("P1s", C / "P1s", run_id, baza, kb, kl, kz, kk["kp"], int(b["P1s"]["kroki_odcinka"]), float(b["P1s"]["koniec_s"]),
                                restart=K102._restart(C / "P1", cs, st1))
        except BLEDY as e:
            res["blad_biegow"] = {"kod": e.kod, "komunikat": str(e)}
    res["biegi"] = {n: {k: v.get(k) for k in ("status", "kod", "komunikat", "biegi_solvera", "czas_wywolan_s", "zegar_biegu_s", "start")}
                    for n, v in biegi.items()}
    for n, r in biegi.items():
        if r["status"] == "OBLICZONE":
            tk = kon if n == "P1" else float(b[n]["koniec_s"])
            try:
                oc[n] = ocena_biegu(C / n, baza, kz, kl, tk)
            except BLEDY as e:
                oc[n] = {"status": "FAIL", "kod": e.kod, "komunikat": str(e)}
    res["ocena"] = {n: {k: v for k, v in o.items() if not k.startswith("_")} for n, o in oc.items()}
    ok = {n: oc.get(n, {}).get("status") == "PASS" for n in ("P1", "P2", "P1s")}
    K["K4"] = {"status": _status(all(ok.values())), "biegi": {n: {"status": oc.get(n, {}).get("status"), "log": oc.get(n, {}).get("log"),
                                                                    "energia_zrodla": oc.get(n, {}).get("energia_zrodla")} for n in oc}}
    K["K5"] = {"status": _status(all(n in oc and oc[n].get("reszty", {}).get("status") == "PASS" for n in ("P1", "P2", "P1s"))),
               "biegi": {n: oc[n].get("reszty") for n in oc}}
    if all(n in oc and "_s" in oc[n] for n in ("P1", "P2")):
        tP2 = res["start_P2"]["i"] * dts
        a1, a2 = piki(oc["P1"]["_d"], oc["P1"]["_s"], tP2), piki(oc["P2"]["_d"], oc["P2"]["_s"], tP2)
        zm = {x: {"P1": a1[x], "P2": a2[x], "zmiana": abs(a2[x] / a1[x] - 1.0)} for x in a1}
        kr = [x for x in a1 if x != "max_dp_klapy_Pa"]
        K["K6"] = {"status": _status(all(zm[x]["zmiana"] <= LIMIT_POLKROK for x in kr)), "piki": zm, "z_kryterium": kr, "limit": LIMIT_POLKROK,
                   "okno_od_s": tP2, "zwolnienie_s": {n: oc[n]["zwolnienie"]["zwolnienie_s"] for n in ("P1", "P2")},
                   "kontakt_krok": {n: oc[n]["zwolnienie"]["kontakt_krok"] for n in ("P1", "P2")}}
    if all(n in oc and "_d" in oc[n] for n in ("P1", "P1s")):
        d1, ds = oc["P1"]["_d"], oc["P1s"]["_d"]
        rk = K102.porownaj_ksiegi(d1["ksiega"], ds["ksiega"], [r["krok"] for r in ds["ksiega"]])
        h1 = {int(h["i"]): h for h in d1["historia"]}
        eh = max(abs(float(h[c]) - float(h1[int(h["i"])][c])) / max(abs(float(h[c])), 1e-300) for h in ds["historia"] for c in h
                 if c not in ("zwolniony", "kontakt") and isinstance(h[c], float))
        st1, sts = biegi["P1"]["stany"], biegi["P1s"]["stany"]
        pliki = {c: _json(C / "P1s" / "stany" / v["plik"])["pliki_sha256"] == _json(C / "P1" / "stany" / st1[c]["plik"])["pliki_sha256"]
                 for c, v in sts.items() if c in st1}
        K["K7"] = {"status": _status(rk["status"] == "PASS" and eh <= 1e-12 and pliki and all(pliki.values())), "ksiega": rk, "max_e_historii": eh,
                   "pliki_konca": pliki}
    K["K8"] = {"status": _status(all(n in oc and oc[n].get("zwolnienie", {}).get("status") == "PASS" and oc[n]["praca"]["status"] == "PASS"
                                     and oc[n]["ksiega"]["status"] == "PASS" for n in ("P1", "P2"))),
               "biegi": {n: {"zwolnienie": oc[n].get("zwolnienie"), "praca": oc[n].get("praca"), "ksiega": oc[n].get("ksiega")} for n in oc}}
    K["K9"] = {"status": _status(all(n in oc and oc[n].get("bilans", {}).get("T08", {}).get("status") == "PASS" for n in ("P1", "P2"))),
               "biegi": {n: {k: v for k, v in oc[n]["bilans"].items() if k != "T43"} for n in oc if "bilans" in oc[n]}}
    K["K10"] = {"status": _status(all(n in oc and oc[n].get("bilans", {}).get("T43", {}).get("status") == "PASS" for n in ("P1", "P2"))),
                "biegi": {n: oc[n]["bilans"]["T43"] for n in oc if "bilans" in oc[n]}}
    K["K11"] = {"status": _status(all(n in oc and oc[n].get("kryterium_C") == "PASS" for n in ("P1", "P2", "P1s"))), "delta_K": DELTA_K,
                "biegi": {n: oc[n].get("dT_viol") for n in oc}}
    K["K12"] = {"status": _status(all(n in oc and oc[n].get("serie", {}).get("status") == "PASS" for n in ("P1", "P2", "P1s"))),
                "biegi": {n: oc[n].get("serie") for n in oc}}
    if "P1" in oc and "_s" in oc["P1"]:
        K["K13"] = scena(out, oc["P1"], C / "P1", pb["sondy"], kz)
        res["informacyjnie"] = informacyjnie(oc["P1"], kb, root)
    for c in ("K6", "K7", "K13"):
        K.setdefault(c, {"status": "FAIL", "powod": "brak biegów"})
    if "P1" in oc and "_d" in oc["P1"] and not dev:
        res["X"] = przypadki_bledne(out, run_id, kl, kb, zaw, kz, kk["kp"], baza, C / "P1", root)
    else:
        res["X"] = {"status": "FAIL", "n_ok": 0, "n": 10, "powod": "brak P1" if not dev else "DEV"}
    czas = {n: r.get("czas_wywolan_s", 0.0) for n, r in biegi.items()}
    n_kom = K["K2"]["n_komorek"][1]
    kroki = {n: sum(x["i_do"] - x["i_od"] for x in czytaj(C / n)["iteracje"] if x["status"] == "iteracja")
             for n in biegi if (C / n / "iteracje.csv").exists()}
    K["K14"] = {"status": "ZAPIS", "czas_wywolan_s": czas, "zegar_biegow_s": {n: r.get("zegar_biegu_s") for n, r in biegi.items()},
                "wywolania": {n: r.get("biegi_solvera") for n, r in biegi.items()}, "kroki_solvera": kroki,
                "us_na_komorke_krok_z_narzutem": {n: czas[n] / (n_kom * kroki[n]) * 1e6 for n in kroki if kroki[n]},
                "suma_s": float(sum(czas.values()))}
    sha_po = {r: sha256_file(Path(root) / r) for r in wej}
    res["wejscia_po"] = {"zgodne": sha_po == sha_przed, "zmienione": sorted(r for r in wej if sha_po[r] != sha_przed[r])}
    if not res["wejscia_po"]["zgodne"]:
        K["K1"]["status"] = "FAIL"
    try:
        _plot(out, res, oc, kz)
        K["K15"] = {"status": "ZAPIS", "plik": "K15_3b.png", "sha256": sha256_file(out / "K15_3b.png")}
    except Exception as e:  # obraz nie jest kryterium
        K["K15"] = {"status": "BRAK", "blad": repr(e)}
    res["T12_T08"] = _status(all(K[c]["status"] == "PASS" for c in [f"K{i}" for i in range(1, 14)]) and res["X"]["status"] == "PASS")
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()
                           and (p.suffix in (".json", ".csv", ".jsonl", ".gz", ".png") or p.name in encje.PLIKI_POLYMESH
                                + ("V", "C", "fvOptions", "controlDict", "fvSchemes", "fvSolution", "p", "T", "U", "faceZones"))
                           and "/X/" not in "/" + p.relative_to(out).as_posix()}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    _wjson(out / "results.json", res)
    return out


def scena(out: Path, o: dict, bdir: Path, sondy: list, kz: M11.Karta) -> dict:
    """K13: CSV dla sceny C2 i T stref (R5)."""
    S = Path(out) / "scena"
    S.mkdir(parents=True, exist_ok=True)
    s, d = o["_s"], o["_d"]
    t = s[f"{STREFY[0]}_sr"]["t"]
    cols = {f"p_{z}_Pa": kolumna(s, f"{z}_sr", "volAverage(p)") for z in STREFY}
    cols["p_panel_Pa"] = kolumna(s, "panel", "areaAverage(p)")
    for p in ("klapa_luk", "klapa_otoczenie"):
        cols[f"p_{p}_Pa"] = kolumna(s, f"{p}_p", "areaAverage(p)")
    P = s["sondy"]["v"][:, 1:]
    for j, sd in enumerate(sondy):
        cols[f"{sd['sensor_id']}_Pa"] = P[:, j]
    with open(S / "przebiegi.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("t_s," + ",".join(cols) + "\n")
        for i in range(t.size):
            f.write(repr(float(t[i])) + "," + ",".join(repr(float(v[i])) for v in cols.values()) + "\n")
    with open(S / "klapa.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("t_s,theta_rad,omega_rad_s,A_geo_m2,mdot_kg_s,dp_klapy_Pa\n")
        for h, r in zip(d["historia"][1:], d["ksiega"]):
            f.write(f"{h['t_s']!r},{h['theta_rad']!r},{h['omega_rad_s']!r},{h['A_m2']!r},{0.5 * (r['mdot_s'] + r['mdot_e'])!r},{r['dp_panel_Pa']!r}\n")
    gaz = k08_4a.gaz(Path(bdir).parent / "baza" / "case")
    dT = {z: dT_viol(s, gaz, z) for z in OBUDOWA}
    with open(S / "dT_viol.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("t_s," + ",".join(f"dT_viol_{z}_K" for z in dT) + "\n")
        for i in range(t.size):
            f.write(repr(float(t[i])) + "," + ",".join(repr(float(dT[z]["_d"][i])) for z in dT) + "\n")
    Tst = {z: {"T_max_K": float(kolumna(s, f"{z}_max", "max(T)").max()), "T_max_t_s": float(t[int(np.argmax(kolumna(s, f"{z}_max", "max(T)")))]),
               "T_sr_max_K": float(kolumna(s, f"{z}_sr", "volAverage(T)").max())} for z in STREFY}
    Tst["strefa_luku"] = {"T_max_K": float(kolumna(s, "strefa_luku_max", "max(T)").max()), "T_sr_max_K": float(kolumna(s, "strefa_luku_sr", "volAverage(T)").max())}
    chw = cfd.czasy_zapisu(Path(bdir) / "case")
    chw_ocz = [f"{0.01 * i:.6g}" for i in range(1, 11)]
    skon = all(np.all(np.isfinite(v)) for v in cols.values())
    return {"status": _status(skon and chw == chw_ocz and len(d["ksiega"]) > 0), "przebiegi": "scena/przebiegi.csv", "klapa": "scena/klapa.csv",
            "dT_viol": "scena/dT_viol.csv", "n_wierszy": int(t.size), "kolumny": list(cols), "skonczone": skon, "chwile_pol": chw,
            "T_stref": Tst, "etykieta_T": "gaz doskonały γ = 1,4: T lokalne w strefie i przy otworach poza zakresem modelu gazu (R5); ciśnienie zależy od energii"}


def informacyjnie(o: dict, kb: dict, root: Path) -> dict:
    """Faza zamknięta P1 a K15.3a (max |Δp̄| do zwolnienia), e_H portu, 0D obudowy."""
    s = o["_s"]
    zw = o["zwolnienie"]["zwolnienie_s"]
    t = s[f"{STREFY[0]}_sr"]["t"]
    w = t < (zw[0] if zw else t[-1])
    c3a = Path(root) / "runs" / K153A_RUN / "cfd" / "Bprim" / "case"
    out = {"e_H_portu": o["bilans"]["e_H_portu"]}
    for z in OBUDOWA:
        ta, pa = A.kol(c3a, f"{z}_sr", "volAverage(p)")
        p1 = kolumna(s, f"{z}_sr", "volAverage(p)")[w]
        pa_i = np.interp(t[w], ta, pa)
        out[f"faza_zamknieta_max_dp_{z}_Pa"] = float(np.max(np.abs(p1 - pa_i)))
    return out


def _plot(out: Path, res: dict, oc: dict, kz: M11.Karta) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    o = oc["P1"]
    s, d = o["_s"], o["_d"]
    p0 = 102100.0
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
    a = ax[0, 0]
    for z, lab in (("przedzial_luku", "przedział łuku"), ("przedzial_wylacznika", "przedział wyłącznika"), ("otoczenie", "otoczenie")):
        a.plot(s[f"{z}_sr"]["t"] * 1e3, (kolumna(s, f"{z}_sr", "volAverage(p)") - p0) / 1e3, label=f"p̄ − p₀ {lab} (P1)")
    try:
        ta, pa = A.kol(ROOT / "runs" / K153A_RUN / "cfd" / "Bprim" / "case", "przedzial_luku_sr", "volAverage(p)")
        a.plot(ta * 1e3, (pa - p0) / 1e3, "k:", lw=0.8, label="przedział łuku K15.3a (klapa zamknięta)")
    except Exception:  # noqa: BLE001
        pass
    a.axvspan(0, 80, color="orange", alpha=0.08, label="łuk 5 MW (scenariusz zadany)")
    a.set_xlabel("t [ms]"), a.set_ylabel("Δp [kPa]"), a.legend(fontsize=7), a.set_title("Ciśnienia przedziałów i otoczenia")
    a = ax[0, 1]
    H = d["historia"]
    th = np.array([h["t_s"] for h in H]) * 1e3
    a.plot(th, [h["theta_rad"] for h in H], label="θ [rad]")
    a.plot(th, [h["A_m2"] / kz.A_max_m2 for h in H], label="A_geo / A_max")
    a.set_xlabel("t [ms]"), a.legend(fontsize=7), a.set_title("Klapa M11: kąt i pole otwarcia")
    a = ax[0, 2]
    for n, st in (("P1", "-"), ("P2", "--")):
        if n in oc and "_d" in oc[n]:
            Kn = oc[n]["_d"]["ksiega"]
            a.plot([r["t_do"] * 1e3 for r in Kn], [0.5 * (r["mdot_s"] + r["mdot_e"]) for r in Kn], st, lw=0.9, label=f"ṁ {n}")
    a.set_xlabel("t [ms]"), a.set_ylabel("ṁ [kg/s]"), a.legend(fontsize=7), a.set_title("Wydatek przez klapę (M12, księga)")
    a = ax[1, 0]
    for n, st in (("P1", "-"), ("P2", "--")):
        if n in oc and "_s" in oc[n]:
            sn = oc[n]["_s"]
            a.plot(sn["panel"]["t"] * 1e3, (kolumna(sn, "panel", "areaAverage(p)") - p0) / 1e3, st, lw=0.9, label=f"p̄ panelu − p₀ {n}")
    a.plot(th, [(h["plok_a_Pa"] - h["plok_b_Pa"]) / 1e3 for h in H], lw=0.7, label="Δp klapy (P1)")
    a.axhline(kz.prog_Pa / 1e3, color="r", ls=":", lw=0.8, label=f"próg zwolnienia {kz.prog_Pa / 1e3:g} kPa (karta zawiasu, spec. K15.3b)")
    a.set_xlabel("t [ms]"), a.set_ylabel("kPa"), a.legend(fontsize=7), a.set_title("Obciążenie panelu (B4) i klapy")
    a = ax[1, 1]
    gaz = k08_4a.gaz(Path(out) / "cfd" / "baza" / "case")
    for n in ("P1", "P2", "P1s"):
        if n in oc and "_s" in oc[n]:
            dd = dT_viol(oc[n]["_s"], gaz, "przedzial_luku")
            a.plot(dd["_t"] * 1e3, dd["_d"], lw=0.8, label=f"{n} przedział łuku")
    a.axhline(-1, color="k", ls=":", lw=0.8, label="−1 K (kryterium C)")
    a.set_xlabel("t [ms]"), a.set_ylabel("ΔT_viol [K]"), a.legend(fontsize=7), a.set_title("Granica izentropowa")
    a = ax[1, 2]
    a.axis("off")
    K = res["kontrole"]
    txt = [f"{c}: {K[c]['status']}" for c in [f"K{i}" for i in range(1, 15)] if c in K]
    if "K6" in K and "piki" in K["K6"]:
        txt.append("półkrok: " + ", ".join(f"{x[4:12]} {v['zmiana']:.2%}" for x, v in K["K6"]["piki"].items() if x in K["K6"]["z_kryterium"]))
    if "bilans" in o:
        txt.append(f"T08 P1 rₘ {o['bilans']['T08']['max_rm']:.1e}, rₑ {o['bilans']['T08']['max_re']:.2e}")
    txt.append(f"X: {res['X'].get('n_ok')}/{res['X'].get('n')}")
    txt.append(ETYKIETA[:60] + "…")
    a.text(0.02, 0.98, "\n".join(txt), va="top", fontsize=9, family="monospace")
    fig.suptitle(f"K15.3b {res['run_id']} — V3 demo, klapa M11/M12, scenariusz 5 MW × 80 ms (pokaz techniczny)")
    fig.tight_layout()
    fig.savefig(Path(out) / "K15_3b.png", dpi=105)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--dev-koniec", type=float, default=0.008)
    ap.add_argument("--dev-prog", type=float, default=None)
    a = ap.parse_args(argv)
    dev = {"koniec": a.dev_koniec, "prog": a.dev_prog} if a.dev else None
    print(run(Path(a.runs), dev=dev))
    return 0


if __name__ == "__main__":
    sys.exit(main())
