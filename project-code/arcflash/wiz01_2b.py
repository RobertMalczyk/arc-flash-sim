"""Przebieg WIZ-01.2b — gęsty zapis pól biegu K06.2 h3_dt3 (co 0,05 ms): ta sama karta, siatka, Δt i solver, inny zapis.
Specyfikacja: raporty/WIZ01_2b_specyfikacja.md.

Uruchomienie:  python -X utf8 -m arcflash.wiz01_2b [--runs runs] [--konfiguracja inputs/fixture_TECH/WIZ01_2b/konfiguracja.json]

Źródło (bieg odniesienia) tylko ODEBRANE (E_RUN_ID), wejścia o SHA256 zapisanych w źródle (E_KONFIGURACJA) — obie kontrole
przed biegiem solvera. Potem siatka h3, import, przygotowanie i bieg drogą K06.2 (k06_2._siatki/_import/przygotuj_bieg,
cfd.uruchom) z nadpisanym tylko `zapis_pol_co_s`. Kontrole: G (konfiguracja = bieg odniesienia, controlDict różni się jednym
wierszem writeInterval), Z (zgodność w chwilach wspólnych: bajtowo i liczbowo ≤ próg·max|v|), C (ciągłość zapisu: pełna
lista chwil, uniform/time, komplet pól, log), B (bilans T08 bilans_cfd = K06.5), przypadki błędne X1–X5 na lekkich kopiach.
Katalog przebiegów źródłowych: zmienna ARCFLASH_RUNS (domyślnie ROOT/runs).
"""
from __future__ import annotations

import argparse
import datetime as dt
import difflib
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np

from . import bilans_cfd, cfd, energia, k06_2, luk, wyniki_cfd as wc, zbieznosc
from .k00 import ROOT, code_hash, env_versions
from .k05_1 import _jsonable
from .manifest import sha256_file

SPEC_REL = "raporty/WIZ01_2b_specyfikacja.md"
KONF_REL = "inputs/fixture_TECH/WIZ01_2b/konfiguracja.json"
POLA_Z = ("T", "U", "e", "p", "phi", "rho")         # pola porównywane w chwilach wspólnych (Z)
POLA_C = ("p", "T", "U", "phi", "rho", "e")         # komplet pól w każdej chwili zapisu (C)
SERIE = ("postProcessing/srednie/0/volFieldValue.dat", "postProcessing/masa/0/volFieldValue.dat",
         "postProcessing/panel_srednia/0/surfaceFieldValue.dat", "postProcessing/panel_calka/0/surfaceFieldValue.dat")
PLIKI_G = ("constant/fvOptions", "constant/thermophysicalProperties", "constant/turbulenceProperties",
           "system/fvSchemes", "system/fvSolution", "system/controlDict")
TOL_CZASU = wc.TOL_CZASU


class Wiz2bError(ValueError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


def runs_root() -> Path:
    return Path(os.environ.get("ARCFLASH_RUNS") or (ROOT / "runs"))


def status_przebiegu(root: Path, run_id: str) -> str | None:
    st = None
    f = Path(root) / "INDEX.jsonl"
    if f.exists():
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                d = json.loads(ln)
                if d.get("run_id") == run_id:
                    st = d.get("status")
    return st


# ======================= źródło i wejścia (przed solverem) =======================
def zrodlo(konf: dict, root: Path) -> dict:
    """Bieg odniesienia: przebieg ODEBRANY* w INDEX, ten sam run_id w results.json, bieg OBLICZONE — inaczej E_RUN_ID."""
    z = konf["zrodlo"]
    rid = z["run_id"]
    st = status_przebiegu(root, rid)
    if st is None or not st.startswith("ODEBRANY"):
        raise Wiz2bError("E_RUN_ID", f"przebieg {rid} nie jest ODEBRANY w INDEX.jsonl (status {st}) — tylko bieg odebrany jako odniesienie")
    d = Path(root) / rid
    rj = d / "results.json"
    if not rj.exists():
        raise Wiz2bError("E_RUN_ID", f"brak {rj}")
    res = json.loads(rj.read_text(encoding="utf-8"))
    if res.get("run_id") != rid:
        raise Wiz2bError("E_RUN_ID", f"obcy run_id: konfiguracja {rid}, katalog ma {res.get('run_id')}")
    b = res.get("biegi", {}).get(z["bieg"])
    if not b or b.get("status") != "OBLICZONE":
        raise Wiz2bError("E_RUN_ID", f"bieg {z['bieg']} w {rid}: {None if not b else b.get('status')}")
    return {"run_dir": d, "case": d / z["case_rel"], "status": st, "results": res, "bieg": b, "results_sha256": sha256_file(rj)}


def wejscia(konf: dict, src_res: dict) -> dict:
    """SHA256 kart, karty mocy, skryptów WSL i szablonu = zapis w results.json źródła (ta sama karta) — inaczej E_KONFIGURACJA."""
    zap = src_res["wejscia_sha256"]
    tech_path = ROOT / konf["karta_tech"]
    tech = json.loads(tech_path.read_text(encoding="utf-8"))
    pary = {k06_2.OWNER_REL: ROOT / konf["karta_wlasciciela"], k06_2.TECH_REL: tech_path, tech["moc_csv"]: ROOT / tech["moc_csv"]}
    pary |= {r: ROOT / r for r in k06_2.SKRYPTY_RELS + k06_2.SZABLON_RELS}
    wyn, zle = {}, []
    for rel, p in pary.items():
        h = sha256_file(p) if p.exists() else None
        wyn[rel] = {"plik": str(p), "sha256": h, "zrodlo": zap.get(rel)}
        if h is None or zap.get(rel) != h:
            zle.append(rel)
    if zle:
        raise Wiz2bError("E_KONFIGURACJA", f"wejścia różne od biegu odniesienia: {zle}")
    if set(zap) != set(pary):
        raise Wiz2bError("E_KONFIGURACJA", f"zestaw wejść źródła {sorted(zap)} ≠ sprawdzany {sorted(pary)}")
    return {"pliki": wyn, "tech": tech}


def karta_tech_gesta(tech: dict, konf: dict, bieg_src: dict) -> dict:
    """Karta T09 z nadpisanym tylko zapisem; zapis musi być całkowitą wielokrotnością Δt biegu (E_KONFIGURACJA)."""
    dt_s = float(bieg_src["karta_cfd"]["dt_s"])
    zap = float(konf["zapis_pol_co_s"])
    co = int(round(zap / dt_s))
    if co < 1 or abs(co * dt_s - zap) > 1e-12 * zap:
        raise Wiz2bError("E_KONFIGURACJA", f"zapis co {zap!r} s nie jest wielokrotnością Δt {dt_s!r} s")
    return dict(tech, zapis_pol_co_s=zap)


# ======================= G: ta sama konfiguracja =======================
def _pliki_katalogu(d: Path) -> list[str]:
    return sorted(p.relative_to(d).as_posix() for p in Path(d).rglob("*") if p.is_file())


def konfiguracja_rowna(nowy: Path, wzorzec: Path, msh_nowy: Path | None, msh_wzorzec: Path | None, co_wzorca: int, co_nowe: int) -> dict:
    """Pliki przypadku bajtowo = bieg odniesienia; controlDict różni się dokładnie wierszem writeInterval co_wzorca → co_nowe."""
    nowy, wzorzec = Path(nowy), Path(wzorzec)
    rel = [f"constant/polyMesh/{p}" for p in _pliki_katalogu(wzorzec / "constant" / "polyMesh")]
    rel += [f"0/{p}" for p in _pliki_katalogu(wzorzec / "0")]
    rel += [r for r in PLIKI_G if r != "system/controlDict"]
    pliki, zle = {}, []
    for r in rel:
        a, b = nowy / r, wzorzec / r
        rowne = a.exists() and a.read_bytes() == b.read_bytes()
        pliki[r] = rowne
        if not rowne:
            zle.append(r)
    nadmiar = sorted(({f"constant/polyMesh/{p}" for p in _pliki_katalogu(nowy / "constant" / "polyMesh")}
                      | {f"0/{p}" for p in _pliki_katalogu(nowy / "0")}) - set(rel))
    if msh_nowy is not None:
        pliki["siatka.msh"] = Path(msh_nowy).read_bytes() == Path(msh_wzorzec).read_bytes()
        if not pliki["siatka.msh"]:
            zle.append("siatka.msh")
    cd_a = (nowy / "system/controlDict").read_text(encoding="utf-8").splitlines()
    cd_b = (wzorzec / "system/controlDict").read_text(encoding="utf-8").splitlines()
    rozn = [ln for ln in difflib.unified_diff(cd_b, cd_a, lineterm="", n=0) if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
    oczek = [f"-writeInterval   {co_wzorca};", f"+writeInterval   {co_nowe};"]
    cd_ok = [" ".join(x.split()) for x in rozn] == [" ".join(x.split()) for x in oczek]
    if not cd_ok:
        zle.append("system/controlDict")
    ok = not zle and not nadmiar
    return {"status": "PASS" if ok else "FAIL", "kod": None if ok else "E_KONFIGURACJA", "pliki_rowne": pliki, "rozne": zle,
            "nadmiarowe": nadmiar, "controlDict_roznice": rozn, "controlDict_oczekiwane": oczek, "n_plikow": len(pliki) + 1}


# ======================= Z: zgodność w chwilach wspólnych =======================
_TOK = re.compile(r"[^\s()\[\];{}]+|[()\[\];{}]")


def _liczba(s: str) -> float | None:
    try:
        return float(s)
    except ValueError:
        return None


def _tokeny_rowne(a: str, b: str, tol: float) -> dict:
    """Porównanie tokenów całego pliku: tekst równy, liczby |Δ| ≤ tol. Zwraca max |Δ| i pierwszą niezgodność tekstu."""
    ta, tb = _TOK.findall(a), _TOK.findall(b)
    if len(ta) != len(tb):
        return {"ok": False, "max_abs": None, "powod": f"liczba tokenów {len(ta)} ≠ {len(tb)}"}
    mx, ile = 0.0, 0
    for i, (x, y) in enumerate(zip(ta, tb)):
        if x == y:
            continue
        fx, fy = _liczba(x), _liczba(y)
        if fx is None or fy is None:
            return {"ok": False, "max_abs": None, "powod": f"token {i}: {x!r} ≠ {y!r}"}
        d = abs(fx - fy)
        ile += 1
        mx = max(mx, d)
    return {"ok": mx <= tol, "max_abs": mx, "n_roznych_tokenow": ile, "powod": None if mx <= tol else f"max |Δ| {mx!r} > {tol!r}"}


def zgodnosc(nowy: Path, wzorzec: Path, chwile: list[str], prog: float, pola: tuple[str, ...] = POLA_Z, serie: tuple[str, ...] = SERIE) -> dict:
    """Każde pole wzorca w każdej chwili: bajtowo (obserwacja) i liczbowo |Δ| ≤ prog·max|v_wzorca| (pole wewnętrzne adapterem M10
    z numerem komórki/ściany, cały plik tokenami); serie postProcessing kolumnami ≤ prog·max|kolumny|. Kod E_ROZBIEZNOSC."""
    nowy, wzorzec = Path(nowy), Path(wzorzec)
    sat = wc.Siatka(wzorzec)
    wiersze, zle = [], []
    for c in chwile:
        for f in pola:
            a, b = nowy / c / f, wzorzec / c / f
            w = {"chwila": c, "plik": f, "bajtowo": a.exists() and a.read_bytes() == b.read_bytes()}
            if not a.exists():
                w.update(ok=False, powod="brak pliku")
            else:
                n = sat.n_wewn if wc.POLA[f][3] else sat.n_kom
                va = np.asarray(wc.czytaj_pole(nowy, c, f, n)["wartosci"], float).reshape(n, -1)
                vb = np.asarray(wc.czytaj_pole(wzorzec, c, f, n)["wartosci"], float).reshape(n, -1)
                skala = float(np.max(np.abs(vb)))
                tol = prog * skala
                d = np.max(np.abs(va - vb), axis=1)
                i = int(np.argmax(d))
                t = _tokeny_rowne(a.read_text(encoding="utf-8"), b.read_text(encoding="utf-8"), tol)
                ok = bool(d[i] <= tol) and t["ok"]
                w.update(ok=ok, skala=skala, tol=tol, max_abs_wewn=float(d[i]), max_wzgl=float(d[i]) / skala if skala > 0 else float(d[i]),
                         indeks_max=i, rodzaj_indeksu="ściana wewnętrzna" if wc.POLA[f][3] else "komórka",
                         tokeny=t, powod=None if ok else (t["powod"] or f"wewnętrzne: max |Δ| {float(d[i])!r} > {tol!r} w indeksie {i}"))
            wiersze.append(w)
            if not w["ok"]:
                zle.append(w)
    sr = []
    for r in serie:
        a, b = nowy / r, wzorzec / r
        w = {"seria": r, "bajtowo": a.exists() and a.read_bytes() == b.read_bytes()}
        if not a.exists():
            w.update(ok=False, powod="brak pliku")
        else:
            ka, kb = wc.czytaj_postprocessing(a), wc.czytaj_postprocessing(b)
            kol = {}
            ok = set(ka) == set(kb)
            for k in kb:
                xa, xb = np.asarray(ka.get(k, []), float), np.asarray(kb[k], float)
                if xa.shape != xb.shape:
                    kol[k] = {"ok": False, "powod": f"długość {xa.shape} ≠ {xb.shape}"}
                    ok = False
                    continue
                skala = float(np.max(np.abs(xb)))
                d = np.abs(xa - xb)
                j = int(np.argmax(d))
                kol[k] = {"ok": bool(d[j] <= prog * skala), "max_abs": float(d[j]), "wiersz": j, "tol": prog * skala}
                ok = ok and kol[k]["ok"]
            w.update(ok=ok, kolumny=kol, n_wierszy=len(kb.get("Time", [])))
        sr.append(w)
        if not w["ok"]:
            zle.append(w)
    ok = not zle
    return {"status": "PASS" if ok else "FAIL", "kod": None if ok else "E_ROZBIEZNOSC", "prog_wzgl": prog, "chwile": list(chwile),
            "pola": wiersze, "serie": sr, "niezgodne": zle,
            "bajtowo_wszystkie": all(w["bajtowo"] for w in wiersze) and all(w["bajtowo"] for w in sr)}


# ======================= C: ciągłość zapisu =======================
def chwile_oczekiwane(dt_s: float, co: int, n: int, P: int = 6) -> list[str]:
    return ["0"] + [f"{k * co * dt_s:.{P}g}" for k in range(1, n + 1)]


def ciaglosc(case: Path, dt_s: float, co: int, n: int, pliki: tuple[str, ...] = POLA_C, log: bool = True) -> dict:
    """Pełna lista chwil 0, t_k = k·co·Δt (k = 1…n), nazwa %.6g; uniform/time: value = t_k (≤ TOL_CZASU), index = k·co;
    komplet plików w każdej chwili t > 0; log solvera: n·co kroków i End. Kody E_CIAGLOSC, E_CZAS."""
    case = Path(case)
    ocz = chwile_oczekiwane(dt_s, co, n)
    jest = wc.chwile(case)
    braki = [c for c in ocz if c not in jest]
    nadmiar = [c for c in jest if c not in ocz]
    czasy, bledy_czasu, braki_plikow = [], [], []
    for k, c in enumerate(ocz[1:], start=1):
        if c not in jest:
            continue
        tk = k * co * dt_s
        f = case / c / "uniform" / "time"
        try:
            t = wc.czas_chwili(case, c)
            s = f.read_text(encoding="utf-8")
            mv = re.search(r"^\s*value\s+([^\s;]+)\s*;", s, re.M)
            mi = re.search(r"^\s*index\s+(\d+)\s*;", s, re.M)
            v, idx = float(mv.group(1)), int(mi.group(1)) if mi else None
            if abs(v - tk) > TOL_CZASU * max(1.0, tk):
                raise wc.WynikiError("E_CZAS", f"{c}: uniform/time {v!r} ≠ k·co·Δt {tk!r}")
            if idx != k * co:
                raise wc.WynikiError("E_CZAS", f"{c}: index {idx} ≠ {k * co}")
            czasy.append((c, t, v, idx))
        except (wc.WynikiError, AttributeError) as e:
            bledy_czasu.append({"chwila": c, "kod": getattr(e, "kod", "E_CZAS"), "komunikat": str(e)})
        for p in pliki:
            if not (case / c / p).exists():
                braki_plikow.append(f"{c}/{p}")
    dts = np.diff([0.0] + [x[2] for x in czasy]) if czasy else np.array([])
    lg = cfd.log_solvera(case / "log.rhoPimpleFoam") if log else None
    log_ok = (not log) or (lg["zakonczony"] and lg["n_krokow"] == n * co)
    kod = ("E_CIAGLOSC" if braki or nadmiar else "E_CZAS" if bledy_czasu else "E_CIAGLOSC" if braki_plikow or not log_ok else None)
    return {"status": "PASS" if kod is None else "BLOCKED", "kod": kod, "n_oczekiwanych": len(ocz), "n_zapisow": len(jest),
            "brakujace": braki, "nadmiarowe": nadmiar, "bledy_czasu": bledy_czasu, "brakujace_pliki": braki_plikow[:50],
            "n_brakujacych_plikow": len(braki_plikow), "log": lg, "log_ok": log_ok,
            "dt_zapisu_min_s": float(dts.min()) if dts.size else None, "dt_zapisu_max_s": float(dts.max()) if dts.size else None,
            "pierwsza": jest[1] if len(jest) > 1 else None, "ostatnia": jest[-1] if jest else None}


# ======================= B: bilans T08 =======================
def bilans(case: Path, karta_case: Path, odniesienie: dict | None, prog: float) -> dict:
    r = bilans_cfd.bilans(case, bilans_cfd.karta_gazu(karta_case))
    out = {k: v for k, v in r.items() if k not in ("serie", "pliki", "chwile_zapisu")}
    out["n_chwil_zapisu"] = len(r.get("chwile_zapisu", []))
    if odniesienie is not None:
        porown = {}
        for k in ("max_rm", "max_re"):
            a, b = r.get(k), odniesienie.get(k)
            porown[k] = {"nowy": a, "K06.5": b, "wzgl": None if a is None or b is None else abs(a - b) / abs(b)}
        out["porownanie_K06.5"] = porown
        out["zgodny_z_K06.5"] = all(v["wzgl"] is not None and v["wzgl"] <= prog for v in porown.values())
    return out


# ======================= przypadki błędne X1–X5 =======================
def zmien_wartosc_pola(path: Path, indeks: int, fn) -> tuple[float, float]:
    """Zmienia indeks-tą wartość internalField (nonuniform List<scalar>) pliku pola; zwraca (stara, nowa)."""
    s = Path(path).read_text(encoding="utf-8")
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(\n", s)
    lines = s[m.end():].split("\n")
    stara = float(lines[indeks])
    nowa = fn(stara)
    lines[indeks] = repr(nowa)
    nowy = s[:m.end()] + "\n".join(lines)
    assert nowy != s
    Path(path).write_bytes(nowy.encode("utf-8"))
    return stara, nowa


def kopia_czasow(case: Path, dst: Path, pomin: tuple[str, ...] = ()) -> Path:
    """Lekka kopia: katalog 0 i uniform/time każdej chwili (bez pól)."""
    (dst / "0").mkdir(parents=True, exist_ok=True)
    for c in wc.chwile(case):
        if c == "0" or c in pomin:
            continue
        (dst / c / "uniform").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(case / c / "uniform" / "time", dst / c / "uniform" / "time")
    return dst


def kopia_chwili(case: Path, dst: Path, chwila: str, pola: tuple[str, ...]) -> Path:
    """Lekka kopia do zgodności: polyMesh, 0/V i wskazane pola jednej chwili."""
    for rel in [f"constant/polyMesh/{p}" for p in _pliki_katalogu(case / "constant" / "polyMesh")] + ["0/V"] + [f"{chwila}/{p}" for p in pola]:
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(case / rel, dst / rel)
    return dst


def _probuj(fn) -> dict:
    try:
        return {"odmowa": False, "wynik": fn()}
    except Exception as e:  # noqa: BLE001 — zapis z kodem, ocenia test
        return {"odmowa": True, "kod": getattr(e, "kod", None) or f"WYJATEK_{type(e).__name__}", "komunikat": str(e)}


X1_ZRODLO = "K06.2-20261207T171348-67aaa76f"
X3_CHWILA = "0.005"
X4_POMIN = "0.00235"
X5_CHWILA, X5_WARTOSC = "0.0042", "0.00421"


def przypadki_bledne(out: Path, konf: dict, root: Path, case: Path, wzorzec: Path, dt_s: float, co: int, n: int) -> dict:
    b = out / "bledne"
    b.mkdir(exist_ok=True)
    res = {}
    r = _probuj(lambda: zrodlo(dict(konf, zrodlo=dict(konf["zrodlo"], run_id=X1_ZRODLO)), root))
    res["X1"] = {"opis": f"źródło nieodebrane {X1_ZRODLO} (status {status_przebiegu(root, X1_ZRODLO)})", **r}

    x2 = b / "X2" / "case_REFBOX_PULS.json"
    x2.parent.mkdir(parents=True, exist_ok=True)
    t = json.loads((ROOT / konf["karta_tech"]).read_text(encoding="utf-8"))
    t["strefa"]["origin_m"][0] = 0.06
    x2.write_text(json.dumps(t, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    src_res = json.loads((Path(root) / konf["zrodlo"]["run_id"] / "results.json").read_text(encoding="utf-8"))
    r = _probuj(lambda: wejscia(dict(konf, karta_tech=str(x2.resolve())), src_res))   # ścieżka bezwzględna: ROOT / abs = abs
    res["X2"] = {"opis": "kopia karty T09 ze strefą przesuniętą (origin x 0,06 m)", "plik": str(x2), **r}

    x3 = kopia_chwili(case, b / "X3" / "case", X3_CHWILA, ("p",))
    nk = wc.Siatka(x3).n_kom
    idx = nk // 2
    stara, nowa = zmien_wartosc_pola(x3 / X3_CHWILA / "p", idx, lambda v: v * (1.0 + 1e-12))
    r = zgodnosc(x3, wzorzec, [X3_CHWILA], float(konf["prog_zgodnosci_wzgl"]), pola=("p",), serie=())
    res["X3"] = {"opis": f"{X3_CHWILA}/p: komórka {idx} × (1 + 1e-12) ({stara!r} → {nowa!r})", "komorka": idx,
                 "odmowa": r["status"] != "PASS", "kod": r["kod"],
                 "niezgodne": [{k: w.get(k) for k in ("chwila", "plik", "indeks_max", "max_abs_wewn", "tol", "powod")} for w in r["niezgodne"]]}

    x4 = kopia_czasow(case, b / "X4" / "case", pomin=(X4_POMIN,))
    r = ciaglosc(x4, dt_s, co, n, pliki=(), log=False)
    res["X4"] = {"opis": f"kopia chwil bez {X4_POMIN}", "odmowa": r["status"] != "PASS", "kod": r["kod"], "brakujace": r["brakujace"],
                 "nadmiarowe": r["nadmiarowe"]}

    x5 = kopia_czasow(case, b / "X5" / "case")
    f = x5 / X5_CHWILA / "uniform" / "time"
    s = f.read_text(encoding="utf-8")
    s2 = re.sub(r"^(\s*value\s+)[^\s;]+;", lambda m: f"{m.group(1)}{X5_WARTOSC};", s, count=1, flags=re.M)
    assert s2 != s
    f.write_bytes(s2.encode("utf-8"))
    r = ciaglosc(x5, dt_s, co, n, pliki=(), log=False)
    res["X5"] = {"opis": f"uniform/time chwili {X5_CHWILA}: value {X5_WARTOSC}", "odmowa": r["status"] != "PASS", "kod": r["kod"],
                 "bledy_czasu": r["bledy_czasu"]}
    return res


# ======================= przebieg =======================
def run(runs: Path, run_id: str | None = None, konf_path: Path | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"WIZ-01.2b-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    kp = Path(konf_path) if konf_path else ROOT / KONF_REL
    shutil.copyfile(kp, out / "konfiguracja.json")
    konf = json.loads(kp.read_text(encoding="utf-8"))
    root = runs_root()
    res = {"run_id": run_id, "stage": "WIZ-01", "increment": "WIZ-01.2b gęsty zapis pól K06.2 h3_dt3 (co 0,05 ms)", "rodzaj": "TECH (dane wizualizacji)",
           "started": t0.isoformat(), "code_sha256": kod, "env": env_versions(), "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "konfiguracja": konf, "konfiguracja_sha256": sha256_file(kp), "runs_zrodlowe": str(root),
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.wiz01_2b"] + sys.argv[1:])}

    def _zapisz(**kw):
        res.update(kw, finished=dt.datetime.now().astimezone().isoformat())
        (out / "results.json").write_text(json.dumps(_jsonable(res), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        return out

    try:
        src = zrodlo(konf, root)
        wej = wejscia(konf, src["results"])
        tech = karta_tech_gesta(wej["tech"], konf, src["bieg"])
    except Wiz2bError as e:
        return _zapisz(status="ODMOWA", kod=e.kod, komunikat=str(e))
    res["zrodlo"] = {"run_dir": str(src["run_dir"]), "case": str(src["case"]), "status": src["status"], "results_sha256": src["results_sha256"],
                     "bieg": konf["zrodlo"]["bieg"], "karta_cfd": src["bieg"]["karta_cfd"]}
    res["wejscia"] = wej["pliki"]
    owner = json.loads((ROOT / konf["karta_wlasciciela"]).read_text(encoding="utf-8"))
    bieg = next(b for b in tech["biegi"] if b["id"] == konf["zrodlo"]["bieg"])
    dt_s = float(tech["kroki_s"][bieg["krok"]])
    co = int(round(float(tech["zapis_pol_co_s"]) / dt_s))
    n = int(round((float(tech["okno_s"][1]) - float(tech["okno_s"][0])) / (co * dt_s)))
    res["zapis"] = {"dt_s": dt_s, "co_krokow": co, "co_s": co * dt_s, "n_chwil_po_zero": n, "co_krokow_wzorca": src["bieg"]["karta_cfd"]["zapis_co_krokow"]}

    # karta mocy jak K06.2 (WIZ-01.2 czyta karta_mocy/case.json i power_puls.csv)
    power = ROOT / tech["moc_csv"]
    kpth = out / "karta_mocy" / "case.json"
    kpth.parent.mkdir(parents=True)
    kpth.write_text(json.dumps(dict(owner, source=dict(owner["source"], csv=power.name), case_id=tech["case_id"]), indent=1, ensure_ascii=False),
                    encoding="utf-8")
    shutil.copyfile(power, kpth.parent / power.name)
    m07 = luk.replay_karta(kpth)
    rozd = energia.rozdziel(m07, float(owner["source"]["kp"]), tech["strefa"]["nazwa"], tech["kp_zrodlo"])
    res["M07_E_J"], res["M08"] = m07["E_J"], rozd["rejestr"]
    platy = [s["nazwa"] for s in tech["sciany"]]
    sia = k06_2._siatki(out, owner, tech, {bieg["siatka"]})
    imp = k06_2._import(out, bieg, sia, platy)
    case = imp["case"]
    if imp["imp"]["kod"] != 0 or not imp["imp"]["checkMesh"]["mesh_ok"]:
        return _zapisz(status="BLOCKED", kod="E_IMPORT", komunikat=f"import: {imp['imp']['kod']}")
    res["import"] = {k: imp["imp"][k] for k in ("kod", "czas_s", "checkMesh")}
    res["przygotowanie"] = k06_2.przygotuj_bieg(case, owner, tech, bieg, rozd, ru=cfd.RU_SI)   # K06.6: konwencja biegu K06.2
    solv = cfd.uruchom(case)
    res["solver"] = {k: solv[k] for k in ("polecenie", "kod", "czas_s", "log_N_komorek", "log_V_m3", "zakonczony", "n_krokow")}
    if solv["kod"] != 0 or not solv["zakonczony"]:
        return _zapisz(status="BLOCKED", kod="E_SOLVER", komunikat=f"rhoPimpleFoam kod {solv['kod']}")

    wz = src["case"]
    msh_src = src["run_dir"] / "cfd" / "siatki" / bieg["siatka"] / f"{bieg['siatka']}.msh"
    res["G"] = konfiguracja_rowna(case, wz, sia[bieg["siatka"]]["msh"], msh_src, int(src["bieg"]["karta_cfd"]["zapis_co_krokow"]), co)
    wspolne = [c for c in wc.chwile(wz) if c != "0"]
    res["Z"] = zgodnosc(case, wz, wspolne, float(konf["prog_zgodnosci_wzgl"]))
    m_src = src["bieg"]["metryki"]
    m_new = zbieznosc.metryki_biegu(case, tech["okno_s"])
    res["Z"]["metryki"] = {k: {"nowy": m_new[k], "K06.2": m_src[k], "wzgl": abs(m_new[k] - m_src[k]) / abs(m_src[k])}
                           for k in ("pik_Pa", "t_piku_s", "impuls_Pa_s")}
    man = src["results"].get("pliki_sha256", {})
    pre = f"{konf['zrodlo']['case_rel']}/"
    zg = {"zgodne": 0, "rozne": [], "poza_manifestem": 0}
    for c in wspolne:
        for f in POLA_Z + ("uniform/time",):
            rel = f"{pre}{c}/{f}"
            if rel not in man:
                zg["poza_manifestem"] += 1
            elif man[rel] == sha256_file(wz / c / f):
                zg["zgodne"] += 1
            else:
                zg["rozne"].append(rel)
    for r in SERIE:
        rel = pre + r
        if rel not in man:
            zg["poza_manifestem"] += 1
        elif man[rel] == sha256_file(wz / r):
            zg["zgodne"] += 1
        else:
            zg["rozne"].append(rel)
    res["Z"]["manifest_wzorca"] = zg
    res["Z"]["uniform_bajtowo"] = {c: {p: (case / c / "uniform" / p).read_bytes() == (wz / c / "uniform" / p).read_bytes()
                                       for p in ("time", "functionObjects/functionObjectProperties")} for c in wspolne}
    res["C"] = ciaglosc(case, dt_s, co, n)
    bo = konf.get("bilans_odniesienia")
    odn = None
    if bo:
        if not str(status_przebiegu(root, bo["run_id"])).startswith("ODEBRANY"):
            raise Wiz2bError("E_RUN_ID", f"bilans odniesienia {bo['run_id']} nie jest ODEBRANY")
        odn = json.loads((Path(root) / bo["run_id"] / "results.json").read_text(encoding="utf-8"))["biegi"][bo["bieg"]]
    res["B"] = bilans(case, kpth, odn, float(konf["prog_bilansu_wzgl"]))
    rozmiar = sum(p.stat().st_size for p in case.rglob("*") if p.is_file())
    res["R"] = {"rozmiar_case_B": rozmiar, "rozmiar_case_GB": rozmiar / 1e9, "czas_solvera_s": solv["czas_s"]}
    with open(out / "zgodnosc.csv", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"# run_id={run_id};wzorzec={konf['zrodlo']['run_id']}/{konf['zrodlo']['bieg']};prog_wzgl={konf['prog_zgodnosci_wzgl']!r}\n")
        fh.write("chwila;plik;bajtowo;max_abs_wewn;skala;max_wzgl;indeks_max;ok\n")
        for w in res["Z"]["pola"]:
            fh.write(";".join([w["chwila"], w["plik"], str(w["bajtowo"]), repr(float(w.get("max_abs_wewn", float("nan")))),
                               repr(float(w.get("skala", float("nan")))), repr(float(w.get("max_wzgl", float("nan")))), str(w.get("indeks_max")),
                               str(w["ok"])]) + "\n")
    res["bledne"] = przypadki_bledne(out, konf, root, case, wz, dt_s, co, n)
    res["status"] = "OBLICZONE"
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file() and p.name != "results.json"}
    return _zapisz()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--konfiguracja", default=None)
    a = ap.parse_args(argv)
    out = run(Path(a.runs), konf_path=Path(a.konfiguracja) if a.konfiguracja else None)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
