"""M13 Structural Solver Adapter — część K12.1: tabela sił M12 (F08) → karta `*CLOAD` dla CCX, z odmową przed CCX.

Kryteria: raporty/K12_1_specyfikacja.md. Adapter odbiorcy (`przyjmij_sily`) zbiera wszystkie błędy:
E_JEDNOSTKA (siła nie w N, np. Pa), E_MESH_ID (mesh_id wierszy ≠ mesh_id treści INP celu albo jego nagłówek), E_WEZEL (węzeł spoza
NSET celu), E_DOF (DOF spoza 1–3 albo powtórzona para węzeł/DOF), E_CZAS (więcej niż jedna chwila — K12.1), E_FIZYKA (wartość
nieskończona). Jakikolwiek kod = odmowa: plik kart nie powstaje, CCX nie dostaje obciążenia.

K12.2 (raporty/K12_2_specyfikacja.md): tabela z wieloma chwilami → *AMPLITUDE (TIME=TOTAL TIME) + *CLOAD, deck CCX (statyka w krokach,
podpory z brzegu płata), CCX 2.22 w WSL, odczyt RF z .dat i indeks czasu (E_CZAS_CCX).
"""
from __future__ import annotations

import copy
import hashlib
import math
import re
from pathlib import Path

from . import encje
from .mapowanie import NAGLOWEK_SIL, czesci_mesh_id


class KartyError(RuntimeError):
    def __init__(self, bledy: list[dict]):
        self.bledy = bledy
        self.kody = sorted({b["kod"] for b in bledy})
        super().__init__("; ".join(f"{b['kod']}: {b['opis']}" for b in bledy))


def _err(kod: str, opis: str) -> dict:
    return {"kod": kod, "opis": opis}


def czytaj_sily(path: Path) -> dict:
    meta, wiersze = {}, []
    lin = Path(path).read_text(encoding="utf-8").splitlines()
    body = []
    for ln in lin:
        if ln.startswith("#"):
            if "=" in ln:
                k, v = ln[1:].split("=", 1)
                meta[k.strip()] = v.strip()
        elif ln.strip():
            body.append(ln)
    h = body[0].split(",")
    if tuple(h) != NAGLOWEK_SIL:
        raise KartyError([_err("E_FORMAT", f"nagłówek tabeli sił {h} ≠ {list(NAGLOWEK_SIL)}")])
    for ln in body[1:]:
        c = ln.split(",")
        wiersze.append({"mesh_id": c[0], "node_id": int(c[1]), "dof": int(c[2]), "t_s": float(c[3]), "F": float(c[4]), "jednostka": c[5]})
    return {"meta": meta, "wiersze": wiersze}


def przyjmij_sily(sily_csv: Path, inp_fea: Path, zbior: str) -> dict:
    t = czytaj_sily(sily_csv)
    W = t["wiersze"]
    d = encje.czytaj_inp(inp_fea)
    errs = []
    zle_j = sorted({w["jednostka"] for w in W if w["jednostka"] != "N"})
    if zle_j:
        errs.append(_err("E_JEDNOSTKA", f"jednostki {zle_j} w tabeli sił — CCX *CLOAD przyjmuje siłę w N"))
    nag = d["naglowek_mesh_id"]
    if nag is None:
        errs.append(_err("E_MESH_ID", f"INP celu {Path(inp_fea).name}: brak nagłówka mesh_id"))
        mid = None
    else:
        mid = encje.mesh_id_inp_tresci(d["tresc"], *czesci_mesh_id(nag))
        if mid != nag:
            errs.append(_err("E_MESH_ID", f"INP celu: nagłówek {nag} ≠ skrót treści {mid}"))
    obce = sorted({w["mesh_id"] for w in W if w["mesh_id"] != mid})
    if obce:
        errs.append(_err("E_MESH_ID", f"tabela sił dla siatki {obce}, cel {mid}"))
    nset = set(d["nset"].get(zbior.casefold(), []))
    poza = sorted({w["node_id"] for w in W if w["node_id"] not in nset})
    if poza:
        errs.append(_err("E_WEZEL", f"{len(poza)} węzłów spoza NSET {zbior} celu (np. {poza[:3]})"))
    pary = [(w["node_id"], w["dof"]) for w in W]
    if any(w["dof"] not in (1, 2, 3) for w in W) or len(set(pary)) != len(pary):
        errs.append(_err("E_DOF", f"DOF spoza 1–3 albo powtórzone pary węzeł/DOF ({len(pary) - len(set(pary))})"))
    ts = sorted({w["t_s"] for w in W})
    if len(ts) != 1:
        errs.append(_err("E_CZAS", f"chwile {ts[:5]} — K12.1 przyjmuje jedną chwilę (*AMPLITUDE w K12.2)"))
    if not all(math.isfinite(w["F"]) for w in W):
        errs.append(_err("E_FIZYKA", "wartość siły nieskończona"))
    if errs:
        raise KartyError(errs)
    return {"mesh_id": mid, "t_s": ts[0], "wiersze": W, "rama": t["meta"].get("rama"),
            "sily_sha256": hashlib.sha256(Path(sily_csv).read_bytes()).hexdigest()}


def zapisz_cload(path: Path, przyjete: dict) -> dict:
    lin = [f"** mesh_id = {przyjete['mesh_id']}", "** M13 arcflash/karty_ccx.py: *CLOAD z tabeli sił M12 (F08)", "** jednostka = N",
           f"** rama = {przyjete['rama']}", f"** t_s = {float(przyjete['t_s'])!r}", f"** sily_sha256 = {przyjete['sily_sha256']}", "*CLOAD"]
    for w in przyjete["wiersze"]:
        lin.append(f"{w['node_id']}, {w['dof']}, {float(w['F'])!r}")
    Path(path).write_text("\n".join(lin) + "\n", encoding="utf-8", newline="\n")
    return {"plik": Path(path).name, "mesh_id": przyjete["mesh_id"], "n_wierszy": len(przyjete["wiersze"]),
            "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def karta_cload(sily_csv: Path, inp_fea: Path, zbior: str, out: Path) -> dict:
    """Adapter M13 + zapis. Odmowa: KartyError (plik nie powstaje)."""
    return zapisz_cload(out, przyjmij_sily(sily_csv, inp_fea, zbior))


# ---------------------------------------------------------------- K12.2: wiele chwil, *AMPLITUDE, deck i CCX (raporty/K12_2_specyfikacja.md)
SKRYPT_CCX = "tools/wsl/k12_2_ccx.sh"
NSET_PODPOR = "PODPORY"
TOL_CZASU_CCX_S = 1e-9


def przyjmij_historie(sily_csv: Path, inp_fea: Path, zbior: str, rama_celu: str) -> dict:
    """Adapter M13 tabeli z wieloma chwilami. Zbiera błędy: E_JEDNOSTKA, E_MESH_ID, E_WEZEL, E_DOF, E_FIZYKA (jak K12.1) oraz
    E_CZAS (różne siatki wierszy, chwile nierosnące, pierwsza ≠ 0), E_WEZEL_BRAK (brak węzła NSET × DOF 1–3), E_RAMA."""
    t = czytaj_sily(sily_csv)
    W = t["wiersze"]
    d = encje.czytaj_inp(inp_fea)
    errs = []
    zle_j = sorted({w["jednostka"] for w in W if w["jednostka"] != "N"})
    if zle_j:
        errs.append(_err("E_JEDNOSTKA", f"jednostki {zle_j} w tabeli sił — amplituda CCX w N"))
    nag = d["naglowek_mesh_id"]
    if nag is None:
        errs.append(_err("E_MESH_ID", f"INP celu {Path(inp_fea).name}: brak nagłówka mesh_id"))
        mid = None
    else:
        mid = encje.mesh_id_inp_tresci(d["tresc"], *czesci_mesh_id(nag))
        if mid != nag:
            errs.append(_err("E_MESH_ID", f"INP celu: nagłówek {nag} ≠ skrót treści {mid}"))
    obce = sorted({w["mesh_id"] for w in W if w["mesh_id"] != mid})
    if obce:
        errs.append(_err("E_MESH_ID", f"tabela sił dla siatki {obce}, cel {mid}"))
    nset = set(d["nset"].get(zbior.casefold(), []))
    poza = sorted({w["node_id"] for w in W if w["node_id"] not in nset})
    if poza:
        errs.append(_err("E_WEZEL", f"{len(poza)} węzłów spoza NSET {zbior} celu (np. {poza[:3]})"))
    trojki = [(w["node_id"], w["dof"], w["t_s"]) for w in W]
    if any(w["dof"] not in (1, 2, 3) for w in W) or len(set(trojki)) != len(trojki):
        errs.append(_err("E_DOF", f"DOF spoza 1–3 albo powtórzone trójki węzeł/DOF/t ({len(trojki) - len(set(trojki))})"))
    hist: dict = {}
    for w in W:
        hist.setdefault((w["node_id"], w["dof"]), []).append((w["t_s"], w["F"]))
    ts = sorted({w["t_s"] for w in W})
    rozne = [p for p, h in hist.items() if sorted(x for x, _ in h) != ts]
    if (len(ts) < 2 or not all(math.isfinite(x) for x in ts) or ts[0] != 0.0 or rozne):
        errs.append(_err("E_CZAS", f"chwile {len(ts)} (pierwsza {ts[0] if ts else None!r}; wymagane ≥ 2, pierwsza = 0 = zapłon); "
                                   f"{len(rozne)} wierszy z inną siatką czasu (np. {rozne[:2]})"))
    brak = sorted({(n, k) for n in nset for k in (1, 2, 3)} - set(hist))
    if brak:
        errs.append(_err("E_WEZEL_BRAK", f"{len(brak)} par węzeł/DOF zbioru {zbior} bez historii (np. {brak[:3]})"))
    rama = t["meta"].get("rama")
    if rama != rama_celu:
        errs.append(_err("E_RAMA", f"rama tabeli {rama!r} ≠ rama celu {rama_celu!r}"))
    if not all(math.isfinite(w["F"]) for w in W):
        errs.append(_err("E_FIZYKA", "wartość siły nieskończona"))
    if errs:
        raise KartyError(errs)
    pary = list(hist)
    return {"mesh_id": mid, "siatka_s": ts, "pary": pary, "F": {p: [F for _, F in sorted(hist[p])] for p in pary}, "rama": rama,
            "sily_sha256": hashlib.sha256(Path(sily_csv).read_bytes()).hexdigest()}


def nazwa_amplitudy(wezel: int, dof: int) -> str:
    return f"F{wezel}_{dof}"


def zapisz_historie(katalog: Path, p: dict, stem: str = "obciazenie") -> dict:
    """Dwa pliki: <stem>_amp.inp (*AMPLITUDE, dane modelu) i <stem>_cload.inp (*CLOAD z AMPLITUDE=, w pierwszym kroku)."""
    katalog = Path(katalog)
    nag = [f"** mesh_id = {p['mesh_id']}", "** M13 arcflash/karty_ccx.py: *AMPLITUDE + *CLOAD z tabeli sił M12 (F08), wiele chwil",
           "** jednostka = N (wartości amplitudy), wartość *CLOAD = 1.0", f"** rama = {p['rama']}",
           "** czas = t_s od zapłonu [s], TIME=TOTAL TIME", f"** siatka_s = {', '.join(repr(float(x)) for x in p['siatka_s'])}",
           f"** sily_sha256 = {p['sily_sha256']}"]
    amp, cl = list(nag), list(nag)
    for (n, k) in p["pary"]:
        a = nazwa_amplitudy(n, k)
        amp.append(f"*AMPLITUDE, NAME={a}, TIME=TOTAL TIME")
        amp += [f"{float(t)!r}, {float(F)!r}" for t, F in zip(p["siatka_s"], p["F"][(n, k)])]
        cl += [f"*CLOAD, AMPLITUDE={a}", f"{n}, {k}, 1.0"]
    pliki = {}
    for nazwa, lin in ((f"{stem}_amp.inp", amp), (f"{stem}_cload.inp", cl)):
        (katalog / nazwa).write_text("\n".join(lin) + "\n", encoding="utf-8", newline="\n")
        pliki[nazwa] = hashlib.sha256((katalog / nazwa).read_bytes()).hexdigest()
    return {"pliki": pliki, "mesh_id": p["mesh_id"], "n_amplitud": len(p["pary"]), "n_chwil": len(p["siatka_s"])}


def karta_historii(sily_csv: Path, inp_fea: Path, zbior: str, rama_celu: str, katalog: Path) -> dict:
    """Adapter M13 + zapis kart. Odmowa: KartyError (pliki nie powstają)."""
    return zapisz_historie(katalog, przyjmij_historie(sily_csv, inp_fea, zbior, rama_celu))


def wezly_brzegu(inp_fea: Path, zbior: str) -> list[int]:
    """Węzły brzegu płata: krawędzie elementów zbioru należące do jednego elementu (topologia, bez współrzędnych)."""
    d = encje.czytaj_inp(inp_fea)
    E = d["elementy"]
    ile: dict = {}
    for e in d["elset"][zbior.casefold()]:
        c = E[e]["wezly"]
        for a, b in zip(c, c[1:] + c[:1]):
            ile[tuple(sorted((a, b)))] = ile.get(tuple(sorted((a, b))), 0) + 1
    return sorted({n for kr, k in ile.items() if k == 1 for n in kr})


def deck_ccx(inp_nazwa: str, inp_fea: Path, zbior: str, konstrukcja: dict, siatka_s, stem: str = "obciazenie") -> str:
    """Deck CCX: model z INP celu (*INCLUDE), podpory (brzeg topologiczny, DOF 1–3), stal sprężysta, powłoka; jeden krok *STATIC na
    przedział siatki (amplitudy TIME=TOTAL TIME: koniec kroku k = t_k); RF podpór (węzły + suma) w każdym kroku."""
    g = [float(x) for x in siatka_s]
    pod = wezly_brzegu(inp_fea, zbior)
    m = konstrukcja["material"]
    s = ["** K12.2 M13 arcflash/karty_ccx.py: statyka liniowa w krokach (przekazanie obciążenia; dynamika: K13)", "** jednostki SI: m, N, Pa, kg/m3, s",
         f"*INCLUDE, INPUT={inp_nazwa}", f"*NSET, NSET={NSET_PODPOR}"]
    s += [", ".join(str(n) for n in pod[i:i + 8]) for i in range(0, len(pod), 8)]
    s += [f"*INCLUDE, INPUT={stem}_amp.inp", "*MATERIAL, NAME=STAL_TECH", "*ELASTIC", f"{float(m['E_Pa'])!r}, {float(m['nu'])!r}",
          "*DENSITY", f"{float(m['rho_kg_m3'])!r}", f"*SHELL SECTION, ELSET={zbior}, MATERIAL=STAL_TECH", f"{float(konstrukcja['grubosc_m'])!r}"]
    for k in range(1, len(g)):
        dt_k = g[k] - g[k - 1]
        s += ["*STEP", "*STATIC", f"{dt_k!r}, {dt_k!r}, {dt_k!r}, {dt_k!r}"]
        if k == 1:
            s += ["*BOUNDARY", f"{NSET_PODPOR}, 1, 3", f"*INCLUDE, INPUT={stem}_cload.inp"]
        s += [f"*NODE PRINT, NSET={NSET_PODPOR}, TOTALS=YES", "RF", "*END STEP"]
    return "\n".join(s) + "\n"


NAGLOWEK_DAT = re.compile(r"^\s*(forces|total force)\s*\(fx,fy,fz\)\s*for set\s+(\S+)\s+and time\s+(\S+)")


def czytaj_reakcje(dat: Path, nset: str = NSET_PODPOR) -> list[dict]:
    """Bloki RF z .dat: [{czas, RF {węzeł: [fx, fy, fz]}, suma [fx, fy, fz]}] w kolejności pliku."""
    out, akt, rodz = [], None, None
    for ln in Path(dat).read_text(encoding="utf-8", errors="replace").splitlines():
        h = NAGLOWEK_DAT.match(ln)
        if h:
            rodz = h.group(1)
            if h.group(2).upper() != nset.upper():
                akt = None
                continue
            t = float(h.group(3))
            if rodz == "forces":
                out.append({"czas": t, "RF": {}, "suma": None})
            akt = out[-1] if out and out[-1]["czas"] == t else None
            continue
        c = ln.split()
        if akt is None or not c:
            continue
        try:
            v = [float(x) for x in c]
        except ValueError:
            akt = None
            continue
        if rodz == "forces" and len(v) == 4:
            akt["RF"][int(v[0])] = v[1:]
        elif rodz == "total force" and len(v) == 3:
            akt["suma"] = v
    return out


def indeks_czasu(reakcje: list[dict], siatka_s) -> list[dict]:
    """F09: chwile .dat = siatka bez t = 0, każda raz, w kolejności (|Δt| ≤ 1e-9 s). Zwraca listę błędów (E_CZAS_CCX)."""
    tc = [r["czas"] for r in reakcje]
    g = [float(x) for x in siatka_s][1:]
    if len(tc) != len(g) or any(abs(a - b) > TOL_CZASU_CCX_S for a, b in zip(tc, g)):
        return [_err("E_CZAS_CCX", f"chwile .dat {len(tc)} ({tc[:3]}…) ≠ siatka bez 0 {len(g)} ({g[:3]}…)")]
    return []


def bilans_reakcji(reakcje: list[dict], wezly: dict, O) -> list[dict]:
    """Dla każdej chwili: suma RF węzłów, suma TOTALS z .dat i moment RF węzłów wobec O."""
    O = [float(v) for v in O]
    out = []
    for r in reakcje:
        F, M = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        for n, f in r["RF"].items():
            x = [wezly[n][i] - O[i] for i in range(3)]
            F = [F[i] + f[i] for i in range(3)]
            M = [M[0] + x[1] * f[2] - x[2] * f[1], M[1] + x[2] * f[0] - x[0] * f[2], M[2] + x[0] * f[1] - x[1] * f[0]]
        out.append({"t_s": r["czas"], "RF_N": F, "RF_suma_dat_N": r["suma"], "M_RF_Nm": M, "n_wezlow": len(r["RF"])})
    return out


def obciazenie_tabeli(sily_csv: Path, inp_fea: Path, zbior: str, O) -> list[dict]:
    """Suma sił i moment wobec O tabeli w każdej chwili, osobno węzły poza podporami (te widzi RF CCX) i węzły podpór
    (obciążenie w DOF z więzem CCX przekazuje wprost do podpory, poza RF — uzupełnienie 1 specyfikacji K12.2)."""
    pod = set(wezly_brzegu(inp_fea, zbior))
    W = encje.czytaj_inp(inp_fea)["wezly"]
    O = [float(v) for v in O]
    acc: dict = {}
    for w in czytaj_sily(sily_csv)["wiersze"]:
        a = acc.setdefault(w["t_s"], {"wolne": [[0.0] * 3, [0.0] * 3], "podpory": [[0.0] * 3, [0.0] * 3]})
        F, M = a["podpory" if w["node_id"] in pod else "wolne"]
        f = [0.0, 0.0, 0.0]
        f[w["dof"] - 1] = w["F"]
        x = [W[w["node_id"]][i] - O[i] for i in range(3)]
        for i in range(3):
            F[i] += f[i]
        m = [x[1] * f[2] - x[2] * f[1], x[2] * f[0] - x[0] * f[2], x[0] * f[1] - x[1] * f[0]]
        for i in range(3):
            M[i] += m[i]
    return [{"t_s": t, "F_wolne_N": a["wolne"][0], "M_wolne_Nm": a["wolne"][1], "F_podpory_N": a["podpory"][0],
             "M_podpory_Nm": a["podpory"][1]} for t, a in sorted(acc.items())]


def uruchom_ccx(katalog: Path, job: str) -> dict:
    """CCX 2.22 w WSL (tools/wsl/k12_2_ccx.sh). Zwraca kod, czas i wersję z logu."""
    from .cfd import _wsl, wslpath
    w = _wsl([wslpath(Path(katalog)), job], timeout=900, skrypt=SKRYPT_CCX)
    v = re.search(r"ccx=(.*)", w["wyjscie"])
    return {"kod": w["kod"], "czas_s": w["czas_s"], "wersja": v.group(1).strip() if v else None,
            "dat": (Path(katalog) / f"{job}.dat").exists(), "wyjscie": w["wyjscie"][-600:] if w["kod"] != 0 else ""}


def czytaj_cload(path: Path) -> dict:
    mid, wiersze, w_bloku = None, [], False
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s.startswith("** mesh_id = "):
            mid = s[len("** mesh_id = "):]
        if not s or s.startswith("**"):
            continue
        if s.startswith("*"):
            w_bloku = s.upper().startswith("*CLOAD")
            continue
        if w_bloku:
            c = [x.strip() for x in s.split(",")]
            wiersze.append((int(c[0]), int(c[1]), float(c[2])))
    return {"mesh_id": mid, "wiersze": wiersze}


# ---------------------------------------------------------------- K13.1: podpory, deck bryły, odczyt u i postaci (raporty/K13_1_specyfikacja.md)
def przyjmij_podpory(inp_fea: Path, podpory: dict | None, wezly_obciazone) -> dict:
    """E_PODPORY (wszystkie naraz, odmowa przed CCX): brak podpór lub pusty NSET; DOF nie obejmuje 1–3 (mechanizm — CCX 2.22
    liczy wtedy bez ostrzeżenia, rozpoznanie DEV K13.1); węzeł podpory obciążony (obciążenie idzie wprost do podpory, K12.2)."""
    errs = []
    if not podpory or not podpory.get("nset"):
        raise KartyError([_err("E_PODPORY", "brak podpór (utwierdzenia) — model kinematycznie zmienny")])
    d = encje.czytaj_inp(inp_fea)
    wez = sorted(set(d["nset"].get(str(podpory["nset"]).casefold(), [])))
    if not wez:
        errs.append(_err("E_PODPORY", f"NSET podpór {podpory['nset']!r} pusty albo brak w INP"))
    dof = sorted({int(v) for v in podpory.get("dof") or []})
    if dof != [1, 2, 3]:
        errs.append(_err("E_PODPORY", f"DOF podpór {dof}, wymagane [1, 2, 3] (utwierdzenie bryły)"))
    wsp = sorted(set(wez) & {int(n) for n in wezly_obciazone})
    if wsp:
        errs.append(_err("E_PODPORY", f"{len(wsp)} węzłów podpór jest obciążonych (np. {wsp[:3]}) — obciążenie nie przejdzie przez konstrukcję"))
    if errs:
        raise KartyError(errs)
    return {"nset": podpory["nset"], "dof": dof, "wezly": wez}


def deck_wspornika(rodzaj: str, podpory: dict, elset: str = "BELKA", nazwa_ccx: str = "STAL_TECH", n_postaci: int = 4,
                   siatka: str = "siatka.inp", material: str = "material.inp", karty: str = "obciazenie.inp",
                   punkt: str = "PUNKT", os_: str = "OS") -> str:
    """Deck CCX bryły: siatka i materiał M05 przez *INCLUDE, *SOLID SECTION, utwierdzenie; 'statyka' (*STATIC, karty *CLOAD, U w PUNKT
    i OS, RF podpór z sumą, *NODE FILE U) albo 'czestosc' (*FREQUENCY n_postaci, U postaci w PUNKT i OS, *NODE FILE U)."""
    s = ["** K13.1 M13 arcflash/karty_ccx.py: wspornik — " + ("statyka liniowa" if rodzaj == "statyka" else "drgania własne"),
         "** jednostki SI: m, N, Pa, kg/m3, s", f"*INCLUDE, INPUT={siatka}", f"*INCLUDE, INPUT={material}",
         f"*SOLID SECTION, ELSET={elset}, MATERIAL={nazwa_ccx}", "*BOUNDARY",
         f"{podpory['nset']}, {min(podpory['dof'])}, {max(podpory['dof'])}", "*STEP"]
    if rodzaj == "statyka":
        s += ["*STATIC", f"*INCLUDE, INPUT={karty}", f"*NODE PRINT, NSET={punkt}", "U", f"*NODE PRINT, NSET={os_}", "U",
              f"*NODE PRINT, NSET={podpory['nset']}, TOTALS=YES", "RF"]
    elif rodzaj == "czestosc":
        s += ["*FREQUENCY", f"{int(n_postaci)}", f"*NODE PRINT, NSET={punkt}", "U", f"*NODE PRINT, NSET={os_}", "U"]
    else:
        raise ValueError(rodzaj)
    s += ["*NODE FILE", "U", "*END STEP"]
    return "\n".join(s) + "\n"


NAGLOWEK_U = re.compile(r"^\s*displacements\s*\(vx,vy,vz\)\s*for set\s+(\S+)\s+and time\s+(\S+)")
NUMER_POSTACI = re.compile(r"E I G E N V A L U E\s+N U M B E R\s+(\d+)")


def czytaj_przemieszczenia(dat: Path, nset: str) -> list[dict]:
    """Bloki U z .dat dla NSET: [{czas, postac (numer postaci własnej albo None), U {węzeł: [ux, uy, uz]}}] w kolejności pliku."""
    out, akt, postac = [], None, None
    for ln in Path(dat).read_text(encoding="utf-8", errors="replace").splitlines():
        p = NUMER_POSTACI.search(ln)
        if p:
            postac, akt = int(p.group(1)), None
            continue
        h = NAGLOWEK_U.match(ln)
        if h:
            akt = None
            if h.group(1).upper() == nset.upper():
                out.append({"czas": float(h.group(2)), "postac": postac, "U": {}})
                akt = out[-1]
            continue
        c = ln.split()
        if akt is None or not c:
            continue
        try:
            v = [float(x) for x in c]
        except ValueError:
            akt = None
            continue
        if len(v) == 4:
            akt["U"][int(v[0])] = v[1:]
        else:
            akt = None
    return out


def czytaj_czestosci(dat: Path) -> list[dict]:
    """Tabela EIGENVALUE OUTPUT z .dat: [{nr, wartosc_wlasna, f_rad_s, f_Hz}] (kolumna CYCLES/TIME = Hz przy czasie w s)."""
    out, w_tabeli = [], False
    for ln in Path(dat).read_text(encoding="utf-8", errors="replace").splitlines():
        if "E I G E N V A L U E   O U T P U T" in ln:
            w_tabeli = True
            continue
        if not w_tabeli:
            continue
        if "P A R T I C I P A T I O N" in ln or NUMER_POSTACI.search(ln):
            break
        c = ln.split()
        try:
            v = [float(x) for x in c]
        except ValueError:
            continue
        if len(v) == 5:
            out.append({"nr": int(v[0]), "wartosc_wlasna": v[1], "f_rad_s": v[2], "f_Hz": v[3]})
    return out


SKLADOWE = ("u_x", "u_y", "u_z")


def rekord_przemieszczenia(dat: Path, inp_fea: Path, nset: str, skladowa: str, nazwa_pliku: str) -> dict:
    """F09/K13: punkt (węzeł NSET, xyz, mesh_id), składowa (nazwa, DOF, m), czas CCX (blok .dat), wartość, składowa dominująca."""
    d = encje.czytaj_inp(inp_fea)
    wez = d["nset"].get(nset.casefold(), [])
    bl = [b for b in czytaj_przemieszczenia(dat, nset) if b["postac"] is None]
    if len(wez) != 1 or len(bl) != 1:
        raise KartyError([_err("E_ODCZYT", f"NSET {nset}: {len(wez)} węzłów, {len(bl)} bloków U w .dat (oczekiwane 1 i 1)")])
    n = wez[0]
    u = bl[0]["U"].get(n)
    if u is None:
        raise KartyError([_err("E_ODCZYT", f"brak węzła {n} w bloku U .dat")])
    i = SKLADOWE.index(skladowa)
    dom = max(range(3), key=lambda k: abs(u[k]))
    return {"mesh_id": d["naglowek_mesh_id"], "node_id": n, "xyz_m": [float(v) for v in d["wezly"][n]], "skladowa": skladowa,
            "dof": i + 1, "jednostka": "m", "wartosc_m": float(u[i]), "u_m": [float(v) for v in u], "skladowa_dominujaca": SKLADOWE[dom],
            "czas_ccx": bl[0]["czas"], "krok": 1, "przyrost": 1, "rodzaj_stanu": "statyka liniowa (czas = czas całkowity kroku CCX, bez czasu fizycznego)",
            "plik": nazwa_pliku}


def postacie(dat: Path, inp_fea: Path, nset: str = "PUNKT") -> list[dict]:
    """Postacie własne: nr, f [Hz], kształt w węźle NSET i składowa dominująca."""
    d = encje.czytaj_inp(inp_fea)
    n = d["nset"].get(nset.casefold(), [None])[0]
    ks = {b["postac"]: b["U"].get(n) for b in czytaj_przemieszczenia(dat, nset) if b["postac"] is not None}
    out = []
    for r in czytaj_czestosci(dat):
        u = ks.get(r["nr"])
        out.append({**r, "node_id": n, "ksztalt_P": None if u is None else [float(v) for v in u],
                    "skladowa_dominujaca": None if u is None else SKLADOWE[max(range(3), key=lambda k: abs(u[k]))]})
    return out


# ---------------------------------------------------------------- K13.2: pełen cykl pręta (raporty/K13_2_specyfikacja.md)
FAZY = ("obciazenie", "odciazenie")
TOL_ODCIAZENIA = 1e-4          # |F_x końca(t_end)| ≤ TOL·F_skala → stan odciążony potwierdzony z wyników


def przyjmij_cykl(inp_fea: Path, karta: dict) -> dict:
    """Odmowa przed CCX (wszystkie błędy naraz). E_PODPORY: brak podparcia, pusty NSET, brak DOF 1–3 w podparciu, < 6 więzów
    (ruch sztywny — CCX liczy wtedy bez błędu, rozpoznanie K13.1), węzeł podparcia sterowany. E_CYKL: brak fazy obciążenia, u_max ≤ 0,
    faza lub sterowanie nieznane, DOF ≠ 1–3. Brak fazy odciążenia NIE jest odmową (bieg urwany → u_res BLOCKED z wyników, F09)."""
    d = encje.czytaj_inp(inp_fea)
    errs, pod = [], []
    for p in karta.get("podparcie") or []:
        wez = sorted(set(d["nset"].get(str(p.get("nset", "")).casefold(), [])))
        dof = sorted({int(v) for v in p.get("dof") or []})
        if not wez:
            errs.append(_err("E_PODPORY", f"NSET podparcia {p.get('nset')!r} pusty albo brak w INP"))
        if not dof or any(v not in (1, 2, 3) for v in dof):
            errs.append(_err("E_PODPORY", f"DOF podparcia {p.get('nset')!r}: {dof}, dozwolone 1–3"))
        pod.append({"nset": p.get("nset"), "dof": dof, "wezly": wez})
    if not pod:
        errs.append(_err("E_PODPORY", "brak podparcia — model kinematycznie zmienny"))
    else:
        pokryte = {v for p in pod for v in p["dof"]}
        n_wiezow = sum(len(p["wezly"]) * len(p["dof"]) for p in pod)
        if pokryte != {1, 2, 3}:
            errs.append(_err("E_PODPORY", f"podparcie blokuje DOF {sorted(pokryte)}, wymagane 1, 2 i 3"))
        if n_wiezow < 6:
            errs.append(_err("E_PODPORY", f"{n_wiezow} więzów < 6 (ruch sztywny bryły)"))
    cykl = karta.get("cykl") or []
    fazy = [f.get("faza") for f in cykl]
    if not cykl or fazy[0] != "obciazenie" or any(f not in FAZY for f in fazy) or len(set(fazy)) != len(fazy):
        errs.append(_err("E_CYKL", f"fazy {fazy}: wymagane ['obciazenie'] albo ['obciazenie', 'odciazenie']"))
    ster = set()
    for f in cykl:
        s = f.get("sterowanie")
        if s == "przemieszczenie":
            wez = set(d["nset"].get(str(f.get("nset", "")).casefold(), []))
            if not wez:
                errs.append(_err("E_CYKL", f"faza {f.get('faza')}: NSET sterowania {f.get('nset')!r} pusty albo brak"))
            if int(f.get("dof", 0)) not in (1, 2, 3):
                errs.append(_err("E_CYKL", f"faza {f.get('faza')}: DOF sterowania {f.get('dof')!r}"))
            if not isinstance(f.get("u_m"), (int, float)) or not math.isfinite(f["u_m"]):
                errs.append(_err("E_CYKL", f"faza {f.get('faza')}: u_m {f.get('u_m')!r}"))
            ster |= wez
        elif not (s == "zwolnienie" and f.get("faza") == "odciazenie"):
            errs.append(_err("E_CYKL", f"faza {f.get('faza')}: sterowanie {s!r} nieznane"))
        if not (isinstance(f.get("przyrost"), (int, float)) and 0 < f["przyrost"] <= 1):
            errs.append(_err("E_CYKL", f"faza {f.get('faza')}: przyrost {f.get('przyrost')!r} spoza (0; 1]"))
        c = f.get("cofniecie_ulamek_eps_y")
        if c is not None and not (s == "zwolnienie" and isinstance(c, (int, float)) and 0 < c <= 1):
            errs.append(_err("E_CYKL", f"faza {f.get('faza')}: cofniecie_ulamek_eps_y {c!r} (tylko przy zwolnieniu, (0; 1])"))
    if cykl and cykl[0].get("sterowanie") == "przemieszczenie" and isinstance(cykl[0].get("u_m"), (int, float)) and not cykl[0]["u_m"] > 0:
        errs.append(_err("E_CYKL", f"u_max {cykl[0]['u_m']!r} ≤ 0 (wzorzec T15: rozciąganie)"))
    wsp = sorted({w for p in pod for w in p["wezly"]} & ster)
    if wsp:
        errs.append(_err("E_PODPORY", f"{len(wsp)} węzłów podparcia jest sterowanych (np. {wsp[:3]})"))
    if errs:
        raise KartyError(errs)
    return {"podparcie": [{k: v for k, v in p.items() if k != "wezly"} | {"n_wezlow": len(p["wezly"])} for p in pod], "cykl": cykl,
            "n_wiezow": sum(len(p["wezly"]) * len(p["dof"]) for p in pod)}


def deck_cyklu(przyjety: dict, elset: str = "PRET", nazwa_ccx: str = "STAL_TECH", siatka: str = "siatka.inp",
               material: str = "material.inp", punkt: str = "PUNKT", nset_reakcji: tuple = ("KONIEC", "PODSTAWA")) -> str:
    """Deck CCX pełnego cyklu: podparcie w części modelu, każda faza = *STEP, NLGEOM (CCX 2.22 bez NLGEOM nie liczy odciążenia
    z *PLASTIC — rozpoznanie K13.2), *STATIC. Faza 'zwolnienie': *BOUNDARY, OP=NEW z samym podparciem (siła końca zerowa).
    Wydruki: U PUNKT, RF z sumą dla KONIEC i PODSTAWA, S i PEEQ elementów; pliki U, S, PE."""
    podp = [f"{p['nset']}, {v}, {v}" for p in przyjety["podparcie"] for v in p["dof"]]
    s = ["** K13.2 M13 arcflash/karty_ccx.py: pręt — pełen cykl (obciążenie przemieszczeniem, odciążenie)",
         "** jednostki SI: m, N, Pa; czas = pseudo-czas całkowity kroków CCX (bez czasu fizycznego)",
         f"*INCLUDE, INPUT={siatka}", f"*INCLUDE, INPUT={material}", f"*SOLID SECTION, ELSET={elset}, MATERIAL={nazwa_ccx}",
         "*BOUNDARY"] + podp
    wyj = [f"*NODE PRINT, NSET={punkt}", "U"] + [x for n in nset_reakcji for x in (f"*NODE PRINT, NSET={n}, TOTALS=YES", "RF")]
    wyj += [f"*EL PRINT, ELSET={elset}", "S, PEEQ", "*NODE FILE", "U", "*EL FILE", "S, PE"]
    u_ost = None
    for f in przyjety["cykl"]:
        dt0 = float(f["przyrost"])
        if f["sterowanie"] == "zwolnienie" and f.get("cofniecie_m") is not None:
            # K13.2 uzupełnienie 1: sprężyste cofnięcie przemieszczeniem przed zwolnieniem — styczna stanu uplastycznionego
            # (plastyczność idealna: sztywność osiowa ≈0) przy swobodnym końcu daje w CCX 2.22 'too many cutbacks'
            ob = przyjety["cykl"][0]
            s += [f"** faza: {f['faza']} — cofnięcie sprężyste o {float(f['cofniecie_m'])!r} m", "*STEP, NLGEOM, INC=1000", "*STATIC",
                  "1.0, 1.0, 1e-05, 1.0", "*BOUNDARY", f"{ob['nset']}, {int(ob['dof'])}, {int(ob['dof'])}, {u_ost - float(f['cofniecie_m'])!r}"]
            s += wyj + ["*END STEP"]
        s += [f"** faza: {f['faza']} ({f['sterowanie']})", "*STEP, NLGEOM, INC=1000", "*STATIC", f"{dt0!r}, 1.0, 1e-05, {dt0!r}"]
        if f["sterowanie"] == "przemieszczenie":
            u_ost = float(f["u_m"])
        if f["faza"] == "odciazenie":
            s += ["*BOUNDARY, OP=NEW"] + podp
        if f["sterowanie"] == "przemieszczenie":
            s += (["*BOUNDARY"] if f["faza"] == "obciazenie" else []) + [f"{f['nset']}, {int(f['dof'])}, {int(f['dof'])}, {float(f['u_m'])!r}"]
        s += wyj + ["*END STEP"]
    return "\n".join(s) + "\n"


NAGLOWEK_EL = re.compile(r"^\s*(stresses|equivalent plastic strain)\s*\(.*?\)\s*for set\s+(\S+)\s+and time\s+(\S+)")
EL_WIELKOSC = {"S": "stresses", "PEEQ": "equivalent plastic strain"}


def czytaj_el(dat: Path, wielkosc: str, elset: str = "PRET") -> list[dict]:
    """Bloki *EL PRINT z .dat: [{czas, wartosci {(element, punkt całkowania): [..]}}] w kolejności pliku. S: 6 składowych
    (sxx, syy, szz, sxy, sxz, syz) [Pa]; PEEQ: 1 wartość [–]."""
    nazwa, n = EL_WIELKOSC[wielkosc], (6 if wielkosc == "S" else 1)
    out, akt = [], None
    for ln in Path(dat).read_text(encoding="utf-8", errors="replace").splitlines():
        h = NAGLOWEK_EL.match(ln)
        if h:
            akt = None
            if h.group(1) == nazwa and h.group(2).upper() == elset.upper():
                out.append({"czas": float(h.group(3)), "wartosci": {}})
                akt = out[-1]
            continue
        if NAGLOWEK_U.match(ln) or NAGLOWEK_DAT.match(ln):
            akt = None
            continue
        c = ln.split()
        if akt is None or not c:
            continue
        try:
            v = [float(x) for x in c]
        except ValueError:
            akt = None
            continue
        if len(v) == 2 + n:
            akt["wartosci"][(int(v[0]), int(v[1]))] = v[2:]
        else:
            akt = None
    return out


def czytaj_sta(sta: Path) -> list[dict]:
    """Plik .sta CCX: przyrosty przyjęte (próby z sufiksem 'U' pominięte) → [{krok, przyrost, czas_calkowity, czas_kroku}]."""
    out = []
    for ln in Path(sta).read_text(encoding="utf-8", errors="replace").splitlines():
        c = ln.split()
        if len(c) != 7 or not c[0].isdigit() or not c[1].isdigit() or not c[2].isdigit():
            continue
        out.append({"krok": int(c[0]), "przyrost": int(c[1]), "czas_calkowity": float(c[4]), "czas_kroku": float(c[5])})
    return out


def krok_przyrost(sta: list[dict], t: float) -> dict | None:
    """Krok i przyrost przyjętego przyrostu o czasie całkowitym t (.sta drukuje 6 cyfr: |Δt| ≤ 1e-5·max(1, t))."""
    k = [r for r in sta if abs(r["czas_calkowity"] - t) <= 1e-5 * max(1.0, abs(t))]
    return k[-1] if k else None


def stan_cyklu(historia: list[dict], F_skala: float, kod_ccx: int | None) -> dict:
    """Stan odciążony potwierdzony z WYNIKÓW (nie z karty): kod CCX 0, ostatni zapis po chwili max |F_x końca|,
    |F_x końca(t_end)| ≤ TOL_ODCIAZENIA·F_skala (F_skala z karty, > 0). Inaczej E_NIEODCIAZONY (u(t) i szczyt zostają, u_res BLOCKED)."""
    if not historia or kod_ccx != 0:
        return {"odciazony": False, "kod": "E_NIEODCIAZONY", "opis": f"brak historii albo kod CCX {kod_ccx}"}
    if not F_skala > 0:
        raise ValueError(f"F_skala {F_skala!r} ≤ 0")
    i_max = max(range(len(historia)), key=lambda i: abs(historia[i]["F_x_koniec_N"]))
    F_end = historia[-1]["F_x_koniec_N"]
    po = len(historia) - 1 > i_max
    ok = po and abs(F_end) <= TOL_ODCIAZENIA * F_skala
    return {"odciazony": ok, "kod": None if ok else "E_NIEODCIAZONY", "t_F_max": historia[i_max]["t_ccx"], "t_end": historia[-1]["t_ccx"],
            "F_end_N": F_end, "F_max_N": historia[i_max]["F_x_koniec_N"], "F_skala_N": F_skala, "tol": TOL_ODCIAZENIA,
            "opis": "stan po odciążeniu (F = 0) potwierdzony" if ok else "; ".join(
                ([] if po else ["ostatni zapis = chwila największej |F| końca (brak zapisu po szczycie)"])
                + ([] if abs(F_end) <= TOL_ODCIAZENIA * F_skala else [f"|F_end| = {abs(F_end)!r} N > {TOL_ODCIAZENIA}·F_skala (nie odciążono do F = 0)"]))}


# ---------------------------------------------------------------- K13.3: dwie fazy z restartem, dynamika (raporty/K13_3_specyfikacja.md)
JEDNOSTKI_SI = {"dlugosc": "m", "sila": "N", "naprezenie": "Pa", "czas": "s", "masa": "kg"}
RAMPY = ("kosinus",)
N_RAMPY = 40                   # odcinki rampy kosinusowej w *AMPLITUDE (41 punktów)
POLE_ZNAKOW = 20               # CCX 2.22 czyta pole liczby do 20 znaków (dłuższe: błąd krytyczny decku przy kodzie 0 — rozpoznanie)
TOL_KOMPLETNOSCI_S = 1e-9
WYJSCIE_FRD = {"DISP": "U", "VELO": "V", "STRESS": "S", "PE": "PE"}     # blok .frd → słowo *NODE/EL FILE


def rampa(a0: float, a1: float, T: float, n: int = N_RAMPY) -> list[tuple[float, float]]:
    """Rampa kosinusowa a(τ) = a0 + (a1 − a0)·(1 − cos(πτ/T))/2 w n + 1 punktach (zerowa pochodna na końcach)."""
    return [(T * i / n, a0 + (a1 - a0) * (1 - math.cos(math.pi * i / n)) / 2) for i in range(n + 1)]


def liczba_ccx(x: float) -> str:
    s = f"{float(x):.12g}"
    if len(s) > POLE_ZNAKOW:
        raise ValueError(f"liczba {s} dłuższa niż {POLE_ZNAKOW} znaków (pole CCX)")
    return s


def karta_amplitudy(nazwa: str, pts: list[tuple[float, float]]) -> list[str]:
    """*AMPLITUDE (czas kroku), dwie pary w wierszu, pola ≤20 znaków."""
    lin = [f"*AMPLITUDE, NAME={nazwa}"]
    for i in range(0, len(pts), 2):
        lin.append(", ".join(f"{liczba_ccx(t)}, {liczba_ccx(a)}" for t, a in pts[i:i + 2]))
    return lin


def _wielokrotnosc(T, dt) -> bool:
    return isinstance(T, (int, float)) and T > 0 and abs(T / dt - round(T / dt)) <= 1e-9 * max(1.0, T / dt)


def przyjmij_fazy(inp_fea: Path, karta: dict) -> dict:
    """Odmowa przed CCX (wszystkie błędy naraz). E_JEDNOSTKA: układ jednostek karty ≠ SI (indeks eksportu deklaruje m, m/s, Pa, s).
    E_PODPORY: jak K13.2. E_CYKL: faza 1 bez kroku obciążania przemieszczeniem u_max > 0, czas kroku nie jest wielokrotnością Δt,
    zapis_co < 1, rampa nieznana, cofnięcie poza (0; 1], faza 2 bez zwolnienia z reakcji albo czas rampy poza [Δt; czas kroku].
    Brak fazy 2 NIE jest odmową (bieg urwany → u_res BLOCKED z wyników, F09)."""
    d = encje.czytaj_inp(inp_fea)
    errs, pod = [], []
    if karta.get("jednostki") != JEDNOSTKI_SI:
        errs.append(_err("E_JEDNOSTKA", f"jednostki karty {karta.get('jednostki')} ≠ SI {JEDNOSTKI_SI} (indeks eksportu: m, m/s, Pa, s)"))
    for p in karta.get("podparcie") or []:
        wez = sorted(set(d["nset"].get(str(p.get("nset", "")).casefold(), [])))
        dof = sorted({int(v) for v in p.get("dof") or []})
        if not wez:
            errs.append(_err("E_PODPORY", f"NSET podparcia {p.get('nset')!r} pusty albo brak w INP"))
        if not dof or any(v not in (1, 2, 3) for v in dof):
            errs.append(_err("E_PODPORY", f"DOF podparcia {p.get('nset')!r}: {dof}, dozwolone 1–3"))
        pod.append({"nset": p.get("nset"), "dof": dof, "wezly": wez})
    if not pod:
        errs.append(_err("E_PODPORY", "brak podparcia — model kinematycznie zmienny"))
    elif {v for p in pod for v in p["dof"]} != {1, 2, 3} or sum(len(p["wezly"]) * len(p["dof"]) for p in pod) < 6:
        errs.append(_err("E_PODPORY", "podparcie nie blokuje DOF 1–3 albo ma < 6 więzów (ruch sztywny)"))
    cz = karta.get("czas") or {}
    dt = cz.get("dt_s")
    co = cz.get("zapis_co")
    if not (isinstance(dt, (int, float)) and dt > 0) or not (isinstance(co, int) and co >= 1):
        errs.append(_err("E_CYKL", f"czas: dt_s {dt!r}, zapis_co {co!r} (wymagane dt > 0, zapis_co ≥ 1)"))
        dt = None
    fazy = karta.get("fazy") or []
    nr = [f.get("faza") for f in fazy]
    if nr not in ([1], [1, 2]):
        errs.append(_err("E_CYKL", f"fazy {nr}: wymagane [1] albo [1, 2]"))
    ster = set()
    for f in fazy:
        kroki = f.get("kroki") or []
        oczek = ["obciazanie", "cofniecie"] if f.get("faza") == 1 else ["zwolnienie"]
        if [k.get("krok") for k in kroki] != oczek:
            errs.append(_err("E_CYKL", f"faza {f.get('faza')}: kroki {[k.get('krok') for k in kroki]}, wymagane {oczek}"))
            continue
        if f.get("faza") == 2 and f.get("restart") is not True:
            errs.append(_err("E_CYKL", "faza 2 bez restartu (wymagany *RESTART, READ stanu fazy 1)"))
        for k in kroki:
            if k.get("rampa") not in RAMPY:
                errs.append(_err("E_CYKL", f"krok {k['krok']}: rampa {k.get('rampa')!r} nieznana"))
            if dt and not _wielokrotnosc(k.get("czas_s"), dt):
                errs.append(_err("E_CYKL", f"krok {k['krok']}: czas_s {k.get('czas_s')!r} nie jest dodatnią wielokrotnością Δt {dt!r}"))
        ob, z = kroki[0], kroki[-1]
        if f.get("faza") == 1:
            wez = set(d["nset"].get(str(ob.get("nset", "")).casefold(), []))
            u = ob.get("u_m")
            if ob.get("sterowanie") != "przemieszczenie" or not wez or int(ob.get("dof", 0)) not in (1, 2, 3):
                errs.append(_err("E_CYKL", f"obciążanie: sterowanie {ob.get('sterowanie')!r}, NSET {ob.get('nset')!r}, DOF {ob.get('dof')!r}"))
            if not (isinstance(u, (int, float)) and math.isfinite(u) and u > 0):
                errs.append(_err("E_CYKL", f"u_max {u!r} ≤ 0 albo nieskończone (wzorzec T15: rozciąganie)"))
            c = z.get("cofniecie_ulamek_eps_y")
            if z.get("sterowanie") != "przemieszczenie" or not (isinstance(c, (int, float)) and 0 < c <= 1):
                errs.append(_err("E_CYKL", f"cofnięcie: sterowanie {z.get('sterowanie')!r}, ułamek ε_y {c!r} (wymagane (0; 1])"))
            ster |= wez
        else:
            wez = set(d["nset"].get(str(z.get("nset", "")).casefold(), []))
            tr, lim = z.get("czas_rampy_s"), z.get("limit_przyrostow")
            if z.get("sterowanie") != "sila_z_reakcji" or not wez:
                errs.append(_err("E_CYKL", f"zwolnienie: sterowanie {z.get('sterowanie')!r}, NSET {z.get('nset')!r}"))
            if dt and not (isinstance(tr, (int, float)) and dt - 1e-15 <= tr <= z.get("czas_s", 0) + 1e-15):
                errs.append(_err("E_CYKL", f"zwolnienie: czas_rampy_s {tr!r} poza [Δt; czas kroku]"))
            if not (isinstance(lim, int) and lim >= 1):
                errs.append(_err("E_CYKL", f"zwolnienie: limit_przyrostow {lim!r}"))
    wsp = sorted({w for p in pod for w in p["wezly"]} & ster)
    if wsp:
        errs.append(_err("E_PODPORY", f"{len(wsp)} węzłów podparcia jest sterowanych (np. {wsp[:3]})"))
    if errs:
        raise KartyError(errs)
    t, kroki = 0.0, []
    for f in fazy:
        for k in f["kroki"]:
            kroki.append({"faza": f["faza"], "krok_ccx": len(kroki) + 1, "nazwa": k["krok"], "t_od_s": t, "t_do_s": t + float(k["czas_s"]),
                          "przyrosty": round(float(k["czas_s"]) / dt)})
            t += float(k["czas_s"])
    return {"podparcie": [{k: v for k, v in p.items() if k != "wezly"} | {"n_wezlow": len(p["wezly"])} for p in pod],
            "fazy": copy.deepcopy(fazy), "dt_s": float(dt), "zapis_co": int(co), "kroki": kroki,
            "t_konca_fazy_s": {f["faza"]: max(k["t_do_s"] for k in kroki if k["faza"] == f["faza"]) for f in fazy}}


def _wyjscia_dyn(co: int, pola: list[dict], punkt: str = "PUNKT", nset_reakcji: tuple = ("KONIEC", "PODSTAWA"), elset: str = "PRET") -> list[str]:
    """Wydruki .dat (U PUNKT, RF z sumą, S i PEEQ) i pliki .frd (pola karty) z jedną częstością (CCX 2.22: FREQUENCY wspólne dla .dat i .frd)."""
    nod = [WYJSCIE_FRD[p["frd"]] for p in pola if p["frd"] in ("DISP", "VELO")]
    el = [WYJSCIE_FRD[p["frd"]] for p in pola if p["frd"] in ("STRESS", "PE")]
    s = [f"*NODE PRINT, NSET={punkt}, FREQUENCY={co}", "U"]
    s += [x for n in nset_reakcji for x in (f"*NODE PRINT, NSET={n}, FREQUENCY={co}, TOTALS=YES", "RF")]
    s += [f"*EL PRINT, ELSET={elset}, FREQUENCY={co}", "S, PEEQ", f"*NODE FILE, FREQUENCY={co}", ", ".join(nod),
          f"*EL FILE, FREQUENCY={co}", ", ".join(el)]
    return s


def deck_fazy1(przyjete: dict, cofniecie_m: float, pola: list[dict], elset: str = "PRET", nazwa_ccx: str = "STAL_TECH",
               siatka: str = "siatka.inp", material: str = "material.inp") -> str:
    """Faza 1: krok 1 obciążanie (u_x końca 0 → u_max, rampa), krok 2 cofnięcie (u_max → u_max − Δu), oba *DYNAMIC, DIRECT z NLGEOM;
    *RESTART, WRITE w kroku 2. Amplitudy NARAST, COFN i (gdy jest faza 2) ZWOLN — dane modelu zapisywane w restarcie."""
    f1 = przyjete["fazy"][0]
    ob, cf = f1["kroki"]
    dt, co = przyjete["dt_s"], przyjete["zapis_co"]
    u = float(ob["u_m"])
    podp = [f"{p['nset']}, {v}, {v}" for p in przyjete["podparcie"] for v in p["dof"]]
    s = ["** K13.3 M13 arcflash/karty_ccx.py: faza 1 — pręt, dynamika bezpośrednia (obciążanie, cofnięcie), *RESTART, WRITE",
         "** jednostki SI: m, N, Pa, kg/m3, s; czas = s od początku obciążenia (TECH: brak zapłonu)",
         f"*INCLUDE, INPUT={siatka}", f"*INCLUDE, INPUT={material}", f"*SOLID SECTION, ELSET={elset}, MATERIAL={nazwa_ccx}", "*BOUNDARY"] + podp
    s += karta_amplitudy("NARAST", rampa(0.0, 1.0, float(ob["czas_s"])))
    s += karta_amplitudy("COFN", rampa(1.0, (u - cofniecie_m) / u, float(cf["czas_s"])))
    if len(przyjete["fazy"]) > 1:
        z = przyjete["fazy"][1]["kroki"][0]
        s += karta_amplitudy("ZWOLN", rampa(1.0, 0.0, float(z["czas_rampy_s"])) + [(1.0, 0.0)])
    wyj = _wyjscia_dyn(co, pola, elset=elset)
    for k, amp in ((ob, "NARAST"), (cf, "COFN")):                 # limit przyrostów = przyrosty kroku (stały Δt)
        s += [f"** krok: {k['krok']}", f"*STEP, NLGEOM, INC={int(round(float(k['czas_s']) / dt))}", "*DYNAMIC, DIRECT",
              f"{liczba_ccx(dt)}, {liczba_ccx(k['czas_s'])}",
              f"*BOUNDARY, AMPLITUDE={amp}", f"{ob['nset']}, {int(ob['dof'])}, {int(ob['dof'])}, {liczba_ccx(u)}"] + wyj
        if k is cf:
            s.append("*RESTART, WRITE, FREQUENCY=1")
        s.append("*END STEP")
    return "\n".join(s) + "\n"


def deck_fazy2(przyjete: dict, rf_konca: dict, t_rf: float, pola: list[dict], elset: str = "PRET") -> str:
    """Faza 2 (*RESTART, READ): krok 3 *DYNAMIC, DIRECT, NLGEOM; *BOUNDARY, OP=NEW z samym podparciem; *CLOAD węzłów końca =
    RF tych węzłów z końca fazy 1 (3 składowe) × ZWOLN (1 → 0 w czasie rampy, potem 0). Limit przyrostów z karty."""
    z = przyjete["fazy"][1]["kroki"][0]
    dt, co = przyjete["dt_s"], przyjete["zapis_co"]
    podp = [f"{p['nset']}, {v}, {v}" for p in przyjete["podparcie"] for v in p["dof"]]
    s = ["*RESTART, READ", "** K13.3 M13 arcflash/karty_ccx.py: faza 2 — zwolnienie (więz końca → *CLOAD = RF końca fazy 1 × ZWOLN), uspokojenie",
         f"** przekazanie stanu: RF węzłów {z['nset']} z faza1.dat, t = {t_rf!r} s",
         f"** krok: {z['krok']}", f"*STEP, NLGEOM, INC={int(z['limit_przyrostow'])}", "*DYNAMIC, DIRECT",
         f"{liczba_ccx(dt)}, {liczba_ccx(z['czas_s'])}", "*BOUNDARY, OP=NEW"] + podp + ["*CLOAD, AMPLITUDE=ZWOLN"]
    s += [f"{n}, {k + 1}, {float(rf_konca[n][k])!r}" for n in sorted(rf_konca) for k in range(3)]
    s += _wyjscia_dyn(co, pola, elset=elset) + ["*END STEP"]
    return "\n".join(s) + "\n"


def reakcje_konca(dat: Path, nset: str = "KONIEC") -> tuple[float, dict]:
    """RF węzłów NSET z ostatniego bloku .dat (koniec fazy): (czas, {węzeł: [fx, fy, fz]})."""
    r = czytaj_reakcje(dat, nset)
    if not r or not r[-1]["RF"]:
        raise KartyError([_err("E_ODCZYT", f"brak bloku RF {nset} w {Path(dat).name}")])
    return r[-1]["czas"], r[-1]["RF"]


def kompletnosc(katalog: Path, job: str, t_konca_s: float, kod: int | None) -> dict:
    """Bieg kompletny: kod 0, brak '*ERROR' w logu, ostatni przyjęty przyrost .sta w t_konca decku (±1e-9 s). CCX 2.22 daje kod 201
    przy błędzie odczytu decku i limicie przyrostów (K13.3, uzupełnienie 3); log i .sta są drugą, niezależną kontrolą → E_URWANY
    z każdą przyczyną."""
    katalog = Path(katalog)
    log, sta = katalog / f"{job}.log", katalog / f"{job}.sta"
    bl = [ln.strip() for ln in log.read_text(encoding="utf-8", errors="replace").splitlines() if "*ERROR" in ln] if log.exists() else ["brak logu"]
    st = czytaj_sta(sta) if sta.exists() else []
    t_end = st[-1]["czas_calkowity"] if st else None
    prz = []
    if kod != 0:
        prz.append(f"kod CCX {kod}")
    if bl:
        prz.append(f"log: {bl[0]}")
    if t_end is None or abs(t_end - t_konca_s) > TOL_KOMPLETNOSCI_S:
        prz.append(f"ostatni przyrost .sta t = {t_end!r} s ≠ koniec decku {t_konca_s!r} s")
    return {"job": job, "kompletny": not prz, "kod": None if not prz else "E_URWANY", "t_konca_decku_s": t_konca_s,
            "t_end_sta_s": t_end, "n_przyrostow": len(st), "bledy_logu": bl[:3], "przyczyny": prz}


# ---------------------------------------------------------------- K13.4: panel — płyta S4 w CCX (raporty/K13_4_specyfikacja.md)
PODPORY_RODZAJE = ("brzeg",)


def podpory_brzegu(inp_fea: Path, zbior: str, karta_podpor: dict | None) -> dict:
    """E_PODPORY (wszystkie naraz, odmowa przed CCX): brak karty podpór albo rodzaj spoza listy; DOF nie obejmuje 1–3 albo nie jest
    ciągłym zakresem 1…n ≤ 6 (CCX 2.22 liczy z kodem 0 bez podpór i z DOF 1 — rozpoznanie K13.4); pusty brzeg płata. Węzły = brzeg
    topologiczny (`wezly_brzegu`). Obciążenie węzłów brzegu jest dozwolone (ciśnienie rozłożone): trafia wprost do podpór (K12.2)."""
    if not karta_podpor:
        raise KartyError([_err("E_PODPORY", "brak podpór — płyta kinematycznie zmienna")])
    errs = []
    if karta_podpor.get("rodzaj") not in PODPORY_RODZAJE:
        errs.append(_err("E_PODPORY", f"rodzaj podpór {karta_podpor.get('rodzaj')!r} spoza {list(PODPORY_RODZAJE)}"))
    dof = sorted({int(v) for v in karta_podpor.get("dof") or []})
    if len(dof) < 3 or dof != list(range(1, len(dof) + 1)) or dof[-1] > 6:
        errs.append(_err("E_PODPORY", f"DOF podpór {dof}: wymagany ciągły zakres 1…n, 3 ≤ n ≤ 6 (przesunięcia 1–3 zawsze)"))
    d = encje.czytaj_inp(inp_fea)
    wez = wezly_brzegu(inp_fea, zbior) if d["elset"].get(zbior.casefold()) else []
    if not wez:
        errs.append(_err("E_PODPORY", f"brzeg płata {zbior!r} pusty albo brak zbioru w INP"))
    if errs:
        raise KartyError(errs)
    return {"nset": NSET_PODPOR, "dof": dof, "wezly": wez, "rodzaj": karta_podpor["rodzaj"]}


def wezel_punktu(inp_fea: Path, xyz, tol_m: float = 1e-9) -> int:
    """Węzeł INP o współrzędnych xyz (±tol). Brak albo więcej niż jeden: E_PUNKT."""
    W = encje.czytaj_inp(inp_fea)["wezly"]
    k = [n for n, x in W.items() if max(abs(x[i] - float(xyz[i])) for i in range(3)) <= tol_m]
    if len(k) != 1:
        raise KartyError([_err("E_PUNKT", f"{len(k)} węzłów INP w punkcie {list(map(float, xyz))} (±{tol_m} m), wymagany 1")])
    return k[0]


def deck_panelu(rodzaj: str, inp_nazwa: str, podpory: dict, wezel_P: int, grubosc_m: float, siatka_s=None, elset: str = "panel_x_max",
                nazwa_ccx: str = "STAL_TECH", material: str = "material.inp", stem: str = "obciazenie", n_postaci: int = 4) -> str:
    """Deck CCX płyty S4: *INCLUDE siatki i materiału M05, NSET PODPORY (brzeg) i PUNKT, *SHELL SECTION. 'statyka': amplitudy
    (TIME=TOTAL TIME), jeden krok *STATIC na przedział siatki (koniec kroku k = t_k), w kroku 1 *BOUNDARY i *CLOAD; w każdym kroku
    U w PUNKT, RF podpór z sumą, *NODE FILE U, *EL FILE S. 'czestosc': *BOUNDARY, *FREQUENCY n_postaci, U postaci w PUNKT, *NODE FILE U."""
    dof = podpory["dof"]
    bc = [f"{NSET_PODPOR}, {dof[0]}, {dof[-1]}"]
    s = ["** K13.4 M13 arcflash/karty_ccx.py: panel — " + ("statyka liniowa w krokach (quasi-statyka)" if rodzaj == "statyka" else "drgania własne"),
         "** jednostki SI: m, N, Pa, kg/m3, s", f"*INCLUDE, INPUT={inp_nazwa}", f"*INCLUDE, INPUT={material}", f"*NSET, NSET={NSET_PODPOR}"]
    w = podpory["wezly"]
    s += [", ".join(str(n) for n in w[i:i + 8]) for i in range(0, len(w), 8)]
    s += ["*NSET, NSET=PUNKT", str(int(wezel_P)), f"*SHELL SECTION, ELSET={elset}, MATERIAL={nazwa_ccx}", f"{float(grubosc_m)!r}"]
    if rodzaj == "statyka":
        g = [float(x) for x in siatka_s]
        s += [f"*INCLUDE, INPUT={stem}_amp.inp"]
        for k in range(1, len(g)):
            dt_k = g[k] - g[k - 1]
            s += ["*STEP", "*STATIC", f"{dt_k!r}, {dt_k!r}, {dt_k!r}, {dt_k!r}"]
            if k == 1:
                s += ["*BOUNDARY", *bc, f"*INCLUDE, INPUT={stem}_cload.inp"]
            s += ["*NODE PRINT, NSET=PUNKT", "U", f"*NODE PRINT, NSET={NSET_PODPOR}, TOTALS=YES", "RF", "*NODE FILE", "U", "*EL FILE", "S",
                  "*END STEP"]
    elif rodzaj == "czestosc":
        s += ["*BOUNDARY", *bc, "*STEP", "*FREQUENCY", f"{int(n_postaci)}", "*NODE PRINT, NSET=PUNKT", "U", "*NODE FILE", "U", "*END STEP"]
    else:
        raise ValueError(rodzaj)
    return "\n".join(s) + "\n"
