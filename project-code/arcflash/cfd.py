"""M10 CFD Solver Adapter — część K05.1 (T41, F05): import siatki Gmsh do OpenFOAM v2312 (WSL), strefa po imporcie,
zapis przypadku rhoPimpleFoam ze źródłem objętościowym M08 (`fvOptions`), bieg i odczyt pól.

Kryteria: raporty/K05_1_specyfikacja.md. Zasady:
- objętość strefy = Σ V_c komórek strefy z pola V (writeCellVolumes) po imporcie — to jest wejście normalizacji M08,
- źródło przyjmowane tylko jako q̇ᵥ [W/m³] (`jednostka` = W/m3) i zapisywane z `volumeMode specific`; inna jednostka → E_JEDNOSTKA,
- strefa nieobecna lub pusta w przygotowywanym przypadku → E_PUSTA_STREFA, przed zapisem `fvOptions` i bez startu solvera,
- bramka mocy (K05.2, T06): q̇ᵥ·V_strefy zmierzonej w przypadku ≠ Q̇gaz → E_MOC, przed zapisem `fvOptions` i bez startu solvera,
- okno źródła = zakres P(t) (bez ekstrapolacji); `duration` = szerokość okna + ½Δt (zaokrąglenie zegara OpenFOAM).
"""
from __future__ import annotations

import datetime as dt
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from . import oss

ROOT = Path(__file__).resolve().parents[1]
SKRYPT_REL = "tools/wsl/t41_cfd.sh"
SZABLON = ROOT / "inputs" / "fixture_TECH" / "T41" / "szablon"
DISTRO = "Ubuntu-22.04"
RU_SI = 8314.46261815324       # J/(kmol K), SI 2019 (N_A·k dokładne) — konwencja historyczna biegów K05–K06 i WIZ-01.2b
RU = RU_SI                     # alias zgodności (dawna nazwa)
# K06.6: stała, której używa OpenFOAM v2312 (R gazu = RR/molWeight, RR = 1e3·N_A·k):
NA_OPENFOAM = 6.0221417930e+23    # 1/mol — domyślna w src/OpenFOAM/global/constants/fundamental/fundamentalConstants.C
K_OPENFOAM = 1.38065e-23          # J/K — etc/controlDict, DimensionedConstants/SICoeffs/physicoChemical/k
RU_SOLVERA = 1e3 * NA_OPENFOAM * K_OPENFOAM   # = 8314.47006650545 J/(kmol K); RU_SOLVERA/RU_SI − 1 = 8,958e-7
PATCH = "sciany"
POLE_ENERGII = "e"             # rhoPimpleFoam, energy sensibleInternalEnergy: równanie ρe, źródło w W/m³
WYWOLANIA_SOLVERA: list[str] = []   # rejestr startów solvera w procesie (D: 0 startów przy odmowie)


class CfdError(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


def wslpath(p: Path) -> str:
    p = Path(p).resolve()
    return f"/mnt/{p.drive[0].lower()}{p.as_posix()[2:]}"


def _wsl(args: list[str], timeout: int = 3600, skrypt: str = SKRYPT_REL) -> dict:
    cmd = ["wsl", "-d", DISTRO, "--", "bash", wslpath(ROOT / skrypt), *args]
    t0 = dt.datetime.now()
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout)
        rc, raw = p.returncode, p.stdout + b"\n" + p.stderr
    except (OSError, subprocess.TimeoutExpired) as ex:
        rc, raw = -1, str(ex).encode()
    return {"polecenie": " ".join(cmd), "kod": rc, "czas_s": (dt.datetime.now() - t0).total_seconds(),
            "wyjscie": raw.replace(b"\x00", b"").decode("utf-8", errors="replace")[-2000:]}


def _naglowek(klasa: str, obiekt: str, lokalizacja: str = "") -> str:
    loc = f'    location    "{lokalizacja}";\n' if lokalizacja else ""
    return ("FoamFile\n{\n    version     2.0;\n    format      ascii;\n" f"    class       {klasa};\n{loc}    object      {obiekt};\n}}\n"
            "// K05.1 M10 arcflash/cfd.py — plik wygenerowany\n\n")


# ---------------------------------------------------------------- import i strefa po imporcie
def zapisz_system(case: Path, karta: dict, okno_s) -> dict:
    """system/controlDict z karty (Δt, okno = zakres P(t), zapis co N kroków) + fvSchemes, fvSolution z szablonu."""
    case = Path(case)
    (case / "system").mkdir(parents=True, exist_ok=True)
    c = karta["cfd"]
    t0, t1 = float(okno_s[0]), float(okno_s[1])
    txt = _naglowek("dictionary", "controlDict", "system") + (
        "application     rhoPimpleFoam;\nstartFrom       startTime;\n"
        f"startTime       {t0!r};\nstopAt          endTime;\nendTime         {t1!r};\ndeltaT          {float(c['dt_s'])!r};\n"
        f"writeControl    timeStep;\nwriteInterval   {int(c['zapis_co_krokow'])};\npurgeWrite      0;\nwriteFormat     ascii;\n"
        "writePrecision  15;\nwriteCompression off;\ntimeFormat      general;\ntimePrecision   6;\nrunTimeModifiable false;\n")
    (case / "system" / "controlDict").write_text(txt, encoding="utf-8", newline="\n")
    for rel in ("system/fvSchemes", "system/fvSolution"):
        shutil.copyfile(SZABLON / rel, case / rel)
    return {"controlDict": txt}


def importuj(msh: Path, case: Path) -> dict:
    """gmshToFoam + typ wall + checkMesh + writeCellVolumes/writeCellCentres (tools/wsl/t41_cfd.sh import)."""
    w = _wsl(["import", wslpath(case), wslpath(msh)])
    log = Path(case) / "log.checkMesh"
    s = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    m = re.search(r"^\s*cells:\s+(\d+)", s, re.M)
    return {**w, "checkMesh_ok": "Mesh OK." in s, "n_komorek_checkMesh": int(m.group(1)) if m else None}


SKRYPT_NAZWANE_REL = "tools/wsl/t37_siatki.sh"   # K05.3: import z nazwanymi patchami + niezależne odczyty encji


def zapisz_system_importu(case: Path) -> None:
    """Minimalny katalog system/ do importu i odczytów (bez solvera): controlDict ascii + fvSchemes, fvSolution z szablonu."""
    case = Path(case)
    (case / "system").mkdir(parents=True, exist_ok=True)
    txt = _naglowek("dictionary", "controlDict", "system") + (
        "application     none;\nstartFrom       startTime;\nstartTime       0;\nstopAt          endTime;\nendTime         0;\n"
        "deltaT          1;\nwriteControl    timeStep;\nwriteInterval   1;\nwriteFormat     ascii;\nwritePrecision  15;\n"
        "writeCompression off;\ntimeFormat      general;\ntimePrecision   6;\nrunTimeModifiable false;\n")
    (case / "system" / "controlDict").write_text(txt, encoding="utf-8", newline="\n")
    for rel in ("system/fvSchemes", "system/fvSolution"):
        shutil.copyfile(SZABLON / rel, case / rel)


def tabele_checkmesh(log: Path) -> dict:
    """Niezależna lista encji z log.checkMesh: patche (ściany, punkty), cellZone (komórki, objętość), liczba komórek, wynik."""
    s = Path(log).read_text(encoding="utf-8", errors="replace") if Path(log).exists() else ""
    patche, strefy = {}, {}
    m = re.search(r"Patch\s+Faces\s+Points\s+Surface topology\s*\n(.*?)\n\s*\n", s, re.S)
    for ln in (m.group(1).splitlines() if m else []):
        w = ln.split()
        if len(w) >= 3 and w[1].isdigit() and not w[0].startswith('"'):
            patche[w[0]] = {"n_scian": int(w[1]), "n_punktow": int(w[2])}
    m = re.search(r"CellZone\s+Cells\s+Points\s+Volume\s+BoundingBox\s*\n(.*?)\n\s*\n", s, re.S)
    for ln in (m.group(1).splitlines() if m else []):
        w = ln.split()
        if len(w) >= 4 and w[1].isdigit():
            strefy[w[0]] = {"n_komorek": int(w[1]), "n_punktow": int(w[2]), "V_m3": float(w[3])}
    mc = re.search(r"^\s*cells:\s+(\d+)", s, re.M)
    return {"patche": patche, "strefy": strefy, "n_komorek": int(mc.group(1)) if mc else None, "mesh_ok": "Mesh OK." in s,
            "n_bledow_gwiazdka": len(re.findall(r"^\s*\*\*\*", s, re.M)),
            "n_nieudanych": int(mf.group(1)) if (mf := re.search(r"Failed (\d+) mesh checks", s)) else 0}


def log_patchintegrate(log: Path) -> dict:
    s = Path(log).read_text(encoding="utf-8", errors="replace") if Path(log).exists() else ""
    f, a = re.search(r"total faces\s*=\s*(\d+)", s), re.search(r"total area\s*=\s*([0-9.eE+\-]+)", s)
    return {"n_scian": int(f.group(1)) if f else None, "pole_m2": float(a.group(1)) if a else None, "blad": "FATAL" in s}


def importuj_nazwane(msh: Path, case: Path, patche: list[str]) -> dict:
    """K05.3: gmshToFoam + wskazane patche jako wall + checkMesh + V, C + patchIntegrate (tools/wsl/t37_siatki.sh import)."""
    case = Path(case)
    zapisz_system_importu(case)
    w = _wsl(["import", wslpath(case), wslpath(msh), *patche], skrypt=SKRYPT_NAZWANE_REL)
    return {**w, "checkMesh": tabele_checkmesh(case / "log.checkMesh"),
            "patchIntegrate": {p: log_patchintegrate(case / f"log.patchIntegrate_{p}") for p in patche}}


def _lista_etykiet(s: str, i: int) -> tuple[np.ndarray, int]:
    """Lista etykiet OpenFOAM od pozycji i: 'N ( a b ... )' lub 'N{v}' — zwraca tablicę i pozycję za ')'."""
    m = re.compile(r"\s*(\d+)\s*(\{\s*(\d+)\s*\}|\()").match(s, i)
    if not m:
        raise CfdError("E_FORMAT", f"cellZones: oczekiwano listy etykiet przy znaku {i}")
    n = int(m.group(1))
    if m.group(3) is not None:
        return np.full(n, int(m.group(3)), dtype=np.int64), m.end()
    j = s.index(")", m.end())
    v = np.array(s[m.end():j].split(), dtype=np.int64)
    if v.size != n:
        raise CfdError("E_FORMAT", f"cellZones: {v.size} etykiet zamiast {n}")
    return v, j + 1


def czytaj_strefy(case: Path) -> dict[str, np.ndarray]:
    """constant/polyMesh/cellZones → {nazwa: etykiety komórek}."""
    p = Path(case) / "constant" / "polyMesh" / "cellZones"
    if not p.exists():
        return {}
    s = p.read_text(encoding="utf-8")
    s = re.sub(r"//[^\n]*", "", s[s.index("}", s.index("FoamFile")) + 1:])
    out = {}
    for m in re.finditer(r"(\w+)\s*\{\s*type\s+cellZone\s*;\s*cellLabels\s+List<label>", s):
        out[m.group(1)], _ = _lista_etykiet(s, m.end())
    return out


def strefa_po_imporcie(case: Path, nazwa: str, V_geo_m3: float | None = None) -> dict:
    """Pomiar strefy po imporcie: komórki z cellZones, objętość Σ V_c z pola V (writeCellVolumes). Brak strefy → n = 0 (decyduje M08)."""
    strefy = czytaj_strefy(case)
    V = oss.read_foam_scalar_field(Path(case) / "0" / "V")
    kom = strefy.get(nazwa, np.array([], dtype=np.int64))
    return {"nazwa": nazwa, "komorki": kom, "n_komorek": int(kom.size), "V_m3": float(np.sum(V[kom])),
            "zrodlo_objetosci": "siatka_po_imporcie:writeCellVolumes", "V_geo_m3": V_geo_m3,
            "strefy_w_siatce": {k: int(v.size) for k, v in strefy.items()}, "n_komorek_siatki": int(V.size),
            "V_siatki_m3": float(np.sum(V))}


# ---------------------------------------------------------------- przypadek rhoPimpleFoam ze źródłem
def _fvoptions(zr: dict, t0: float, t1: float, dt_s: float) -> str:
    tab = " ".join(f"({float(t)!r} {float(q)!r})" for t, q in zip(zr["t_s"], zr["q_v"]))
    return _naglowek("dictionary", "fvOptions", "constant") + (
        f"// źródło M08 (F05): strefa {zr['strefa']} z siatki po imporcie: {zr['n_komorek']} komórek, V = {zr['V_strefy_m3']!r} m3;\n"
        f"// q_v = Q_gaz / V [W/m3]; duration = okno + 0,5 dt (zaokrąglenie zegara)\n"
        "zrodlo_luku\n{\n    type            scalarSemiImplicitSource;\n"
        f"    timeStart       {t0!r};\n    duration        {(t1 - t0) + 0.5 * dt_s!r};\n"
        f"    selectionMode   cellZone;\n    cellZone        {zr['strefa']};\n    volumeMode      specific;\n"
        f"    sources\n    {{\n        {POLE_ENERGII}\n        {{\n            explicit    table ( {tab} );\n"
        "            implicit    none;\n        }\n    }\n}\n")


def przygotuj(case: Path, karta: dict, zrodlo: dict, patche: list[str] | None = None, ru: float = RU_SOLVERA) -> dict:
    """Pola początkowe, gaz z karty i fvOptions ze źródła M08. Odmowa (bez zapisu fvOptions): jednostka ≠ W/m³, strefa pusta/nieobecna.
    patche: płaty ścian (K06.1: nazwane płaty, np. panel_x_max + sciany); domyślnie jeden płat PATCH.
    ru: stała uniwersalna do molWeight (K06.6: domyślnie RU_SOLVERA; RU_SI odtwarza biegi odebrane przed K06.6)."""
    case = Path(case)
    if zrodlo.get("jednostka") != "W/m3":
        raise CfdError("E_JEDNOSTKA", f"źródło w {zrodlo.get('jednostka')!r} — adapter przyjmuje tylko q̇ᵥ w W/m3")
    strefy = czytaj_strefy(case)
    n = int(strefy[zrodlo["strefa"]].size) if zrodlo["strefa"] in strefy else 0
    if n == 0 or n != zrodlo["n_komorek"]:
        raise CfdError("E_PUSTA_STREFA", f"strefa {zrodlo['strefa']!r}: {n} komórek w przypadku, źródło dla {zrodlo['n_komorek']}")
    kontrola = kontrola_mocy(case, zrodlo)
    fl = karta["fluid"]
    (case / "0").mkdir(exist_ok=True)
    (case / "constant").mkdir(exist_ok=True)
    pola = {"p": ("volScalarField", "[1 -1 -2 0 0 0 0]", f"uniform {float(fl['initial_p_abs_Pa'])!r}", "zeroGradient"),
            "T": ("volScalarField", "[0 0 0 1 0 0 0]", f"uniform {float(fl['initial_T_K'])!r}", "zeroGradient"),
            "U": ("volVectorField", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", "noSlip")}
    for nazwa, (kl, wym, war, bc) in pola.items():
        wpisy = " ".join(f"{p} {{ type {bc}; }}" for p in (patche or [PATCH]))
        (case / "0" / nazwa).write_text(_naglowek(kl, nazwa, "0") + f"dimensions      {wym};\ninternalField   {war};\n"
                                        f"boundaryField {{ {wpisy} }}\n", encoding="utf-8", newline="\n")
    gaz = zapisz_gaz(case, karta, ru=ru)
    t = np.asarray(zrodlo["t_s"], float)
    fo = _fvoptions(zrodlo, float(t[0]), float(t[-1]), float(karta["cfd"]["dt_s"]))
    (case / "constant" / "fvOptions").write_text(fo, encoding="utf-8", newline="\n")
    return {"fvOptions": "constant/fvOptions", "Cp": gaz["Cp"], "molWeight": gaz["molWeight"], "n_komorek_strefy": n, "kontrola_mocy": kontrola}


def zapisz_gaz(case: Path, karta: dict, ru: float = RU_SOLVERA) -> dict:
    """constant/thermophysicalProperties (gaz doskonały z karty: Cp = γR/(γ−1), molWeight = R_u/R) i turbulenceProperties
    z szablonu. Wydzielone z `przygotuj` w K06.3 (T30: przypadek bez źródła).
    K06.6: ru = RU_SOLVERA (domyślnie) daje R solvera = R karty; ru = RU_SI odtwarza bajtowo pliki biegów sprzed K06.6."""
    case = Path(case)
    (case / "constant").mkdir(parents=True, exist_ok=True)
    fl = karta["fluid"]
    g, R = float(fl["gamma"]), float(fl["R_J_kgK"])
    cp = g * R / (g - 1.0)
    ru = float(ru)
    kom = f"// z karty {karta['case_id']}: gamma = {g}, R = {R} J/(kg K) → Cp = gamma R/(gamma-1), molWeight = R_u/R\n"
    if ru != RU_SI:
        zr = "OpenFOAM v2312: 1e3 N_A k" if ru == RU_SOLVERA else "podana jawnie"
        kom += f"// R_u = {ru!r} J/(kmol K) ({zr}), tak aby R solvera = R karty (K06.6)\n"
    thermo = _naglowek("dictionary", "thermophysicalProperties", "constant") + (
        "thermoType\n{\n    type hePsiThermo;\n    mixture pureMixture;\n    transport const;\n    thermo hConst;\n"
        "    equationOfState perfectGas;\n    specie specie;\n    energy sensibleInternalEnergy;\n}\n"
        f"mixture\n{{\n    specie {{ molWeight {ru / R!r}; }}\n    thermodynamics {{ Cp {cp!r}; Hf 0; }}\n"
        "    transport { mu 1.8e-05; Pr 0.7; }\n}\n" + kom)
    (case / "constant" / "thermophysicalProperties").write_text(thermo, encoding="utf-8", newline="\n")
    shutil.copyfile(SZABLON / "constant" / "turbulenceProperties", case / "constant" / "turbulenceProperties")
    return {"Cp": cp, "molWeight": ru / R, "R_u_J_kmolK": ru, "konwencja": "SI_historyczna" if ru == RU_SI else "solver"}


def _bez_komentarzy_c(s: str) -> str:
    return re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", s, flags=re.S))


def _blok(s: str, nazwa: str) -> str | None:
    """Treść bloku `nazwa { ... }` (pierwsze wystąpienie, nawiasy zagnieżdżone)."""
    m = re.search(r"(?<![\w])" + re.escape(nazwa) + r"\s*\{", s)
    if not m:
        return None
    i, d = m.end(), 1
    for j in range(i, len(s)):
        d += {"{": 1, "}": -1}.get(s[j], 0)
        if d == 0:
            return s[i:j]
    return None


def stala_solvera(etc_controldict: str, fundamental_c: str, controldict_przypadku: str | None = None) -> dict:
    """K06.6 (S0): RR = 1e3·N_A·k, którą liczy OpenFOAM v2312, z tekstów instalacji: k z etc/controlDict
    (DimensionedConstants/SICoeffs/physicoChemical), N_A domyślne z fundamentalConstants.C, gdy etc/controlDict go nie nadpisuje.
    Zgodność z RU_SOLVERA kodu; nadpisanie w przypadku albo rozbieżność → CfdError E_STALA_SOLVERA (BLOCKED)."""
    braki = []
    etc = _bez_komentarzy_c(etc_controldict)
    dc = _blok(etc, "DimensionedConstants")
    unit = re.search(r"unitSet\s+(\w+)\s*;", dc or "")
    si = _blok(dc or "", "SICoeffs")
    pc = _blok(si or "", "physicoChemical")
    mk = re.search(r"(?<![\w])k\s+k\s+\[[^\]]*\]\s+([0-9.eE+\-]+)\s*;", pc or "")
    k = float(mk.group(1)) if mk else None
    if not (unit and unit.group(1) == "SI"):
        braki.append(f"unitSet {unit.group(1) if unit else None!r} ≠ SI")
    if k is None:
        braki.append("brak k w DimensionedConstants/SICoeffs/physicoChemical")
    elif k != K_OPENFOAM:
        braki.append(f"k = {k!r} ≠ {K_OPENFOAM!r} (stała kodu)")
    if pc is not None and re.search(r"(?<![\w])NA\s+NA\s+\[", pc):
        braki.append("etc/controlDict nadpisuje NA")
    mn = re.search(r'"NA"\s*,\s*dimensionSet\([^)]*\)\s*,[^\n]*\n\s*([0-9.eE+\-]+)', fundamental_c)
    na = float(mn.group(1)) if mn else None
    if na is None:
        braki.append("brak domyślnej N_A w fundamentalConstants.C")
    elif na != NA_OPENFOAM:
        braki.append(f"N_A = {na!r} ≠ {NA_OPENFOAM!r} (stała kodu)")
    if controldict_przypadku is not None and "DimensionedConstants" in _bez_komentarzy_c(controldict_przypadku):
        braki.append("system/controlDict przypadku nadpisuje DimensionedConstants")
    rr = 1e3 * na * k if (na is not None and k is not None) else None
    if braki or rr != RU_SOLVERA:
        raise CfdError("E_STALA_SOLVERA", "; ".join(braki) or f"RR = {rr!r} ≠ RU_SOLVERA = {RU_SOLVERA!r}")
    return {"N_A": na, "k": k, "RR_J_kmolK": rr, "RU_SOLVERA": RU_SOLVERA, "RU_SI": RU_SI,
            "RR_do_RU_SI_minus_1": rr / RU_SI - 1.0, "unitSet": "SI"}


TOL_MOCY = 1e-9   # K05.2 (T06): q̇ᵥ·V_strefy(przypadek) = Q̇gaz to tożsamość arytmetyczna, nie przybliżenie


def kontrola_mocy(case: Path, zrodlo: dict) -> dict:
    """Bramka M10 przed zapisem fvOptions (K05.2, T06): moc, którą dostanie solver, q̇ᵥ(t)·V_strefy — z objętością zmierzoną
    w przygotowywanym przypadku (cellZones + 0/V), nie z rekordu źródła — równa Q̇gaz(t) z M08 w każdej próbce. Inaczej E_MOC."""
    Q = zrodlo.get("Q_gaz_W")
    if Q is None:
        raise CfdError("E_MOC", "rekord źródła bez Q_gaz_W — M10 nie może potwierdzić mocy gazu przed startem")
    Vs = strefa_po_imporcie(case, zrodlo["strefa"])["V_m3"]
    q, Q = np.asarray(zrodlo["q_v"], float), np.asarray(Q, float)
    if q.shape != Q.shape:
        raise CfdError("E_MOC", f"q̇ᵥ ma {q.shape} próbek, Q̇gaz {Q.shape} — niezgodny rekord źródła")
    P = q * Vs
    skala = float(np.max(np.abs(Q))) if Q.size else 0.0
    e = float(np.max(np.abs(P - Q))) / skala if skala > 0 else float(np.max(np.abs(P), initial=0.0))
    if not np.all(np.isfinite(P)) or not e <= TOL_MOCY:
        raise CfdError("E_MOC", f"q̇ᵥ·V_strefy(przypadek) = {P.tolist()} W ≠ Q̇gaz = {Q.tolist()} W (e = {e:.3g}, V_strefy {Vs!r} m3, "
                                f"źródło normalizowane na {zrodlo.get('V_strefy_m3')!r} m3) — solver nie startuje")
    return {"V_strefy_przypadku_m3": Vs, "P_przed_startem_W": P.tolist(), "e": e, "tolerancja": TOL_MOCY}


def uruchom(case: Path) -> dict:
    """rhoPimpleFoam (tools/wsl/t41_cfd.sh solve). Zwraca kod, czas, zakończenie i strefę wg logu solvera."""
    WYWOLANIA_SOLVERA.append(str(case))
    w = _wsl(["solve", wslpath(case)])
    return {**w, **log_solvera(Path(case) / "log.rhoPimpleFoam")}


SKRYPT_WSL_REL = "tools/wsl/cfd_wsl.sh"   # K06.8: bieg w katalogu roboczym na dysku WSL, wyniki kopiowane do przypadku


def uruchom_wsl(case: Path, znacznik: str, timeout: int = 4 * 3600) -> dict:
    """K06.8: rhoPimpleFoam w ~/arcflash_cfd/<znacznik> na dysku WSL (tools/wsl/cfd_wsl.sh solve), wyniki (katalogi czasu,
    postProcessing, log) kopiowane do `case`, katalog roboczy usuwany. Zwraca to samo co `uruchom` + katalog."""
    WYWOLANIA_SOLVERA.append(str(case))
    w = _wsl(["solve", wslpath(case), znacznik], timeout=timeout, skrypt=SKRYPT_WSL_REL)
    return {**w, **log_solvera(Path(case) / "log.rhoPimpleFoam"), "katalog_biegu": f"dysk WSL ~/arcflash_cfd/{znacznik}"}


def log_solvera(log: Path) -> dict:
    s = Path(log).read_text(encoding="utf-8", errors="replace") if Path(log).exists() else ""
    m = re.search(r"- selected (\d+) cell\(s\) with volume ([0-9.eE+\-]+)", s)
    return {"log_N_komorek": int(m.group(1)) if m else None, "log_V_m3": float(m.group(2)) if m else None,
            "zakonczony": bool(re.search(r"^End\s*$", s, re.M)), "n_krokow": len(re.findall(r"^Time = ", s, re.M))}


def czasy_zapisu(case: Path) -> list[str]:
    out = []
    for d in Path(case).iterdir():
        try:
            if d.is_dir() and float(d.name) > 0:
                out.append(d.name)
        except ValueError:
            pass
    return sorted(out, key=float)


def tabela_komorek(case: Path, strefa: dict, zrodlo: dict, path: Path) -> dict:
    """Tabela źródeł komórek (T41): komórka, strefa, V_c, q̇ᵥ(t₀), P_c = q̇ᵥ·V_c. Zwraca sumy."""
    V = oss.read_foam_scalar_field(Path(case) / "0" / "V")
    w_strefie = np.zeros(V.size, bool)
    w_strefie[strefa["komorki"]] = True
    q0 = float(zrodlo["q_v"][0])
    qv = np.where(w_strefie, q0, 0.0)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# t_s={float(zrodlo['t_s'][0])!r};jednostki=m3,W/m3,W;strefa={strefa['nazwa']}\nkomorka,strefa,V_m3,qv_W_m3,P_W\n")
        for i in range(V.size):
            f.write(f"{i},{strefa['nazwa'] if w_strefie[i] else 'poza'},{float(V[i])!r},{float(qv[i])!r},{float(qv[i] * V[i])!r}\n")
    return {"P_suma_W": float(np.sum(qv * V)), "n_komorek": int(V.size), "n_w_strefie": int(w_strefie.sum())}


def zapisz_json(path: Path, d: dict) -> None:
    Path(path).write_text(json.dumps(d, indent=2, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                          encoding="utf-8")
