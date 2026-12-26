"""M16 Calibration Manager (K07.1; F12, T21, T49): start, pętla kalibracji na CAL, kontrola rzędu czułości, zamrożenie.

Kryteria: raporty/K07_1_specyfikacja.md. Zasady:
- CAL tylko przez bramkę partition.DevLoader; TEST/HOLD/nieustalone → E_DOSTEP, DEV → E_DOSTEP_ROLA (DEV nie stroi); przed biegami,
- każde wywołanie funkcji celu (także punkt gradientu) = osobny bieg RunManager z własnym kandydat_id i run_id,
- budżet egzekwuje licznik M16 (odmowa startu biegu ponad budżet: E_BUDZET, katalog nie powstaje), nie SciPy,
- J liczone wyłącznie z pliku dopuszczonego biegu (verify skrótów + bilans energii); FAIL → brak J, kara tylko dla optymalizatora,
- wybór = argmin J wśród dopuszczonych z historii na dysku; kandydat FAIL nie może wygrać,
- więcej niż jeden parametr → najpierw rząd macierzy czułości (kolumny normowane, SVD, τ); rząd niepełny → E_NIEIDENTYFIKOWALNE,
- freeze.json zapis jednokrotny (E_ZAMROZONY), hash kanonicznego JSON; odmowa na granicy (E_NA_GRANICY) i po budżecie (E_BUDZET).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from . import energia, luk, partition, runmgr, zerod
from .czas import CzasError
from .k00 import ROOT, code_hash
from .manifest import sha256_file

KARA_Pa2 = 1e12          # wartość dla optymalizatora po FAIL kandydata; nie trafia do historii jako J
TOL_BILANS = 1e-6
TOL_GRANICA = 1e-6
SCHEMAT_FREEZE = "M16-freeze-v1"
PARAMETRY_MODELU = ("kp", "f_P", "p0_abs_Pa")
HISTORIA = "historia.jsonl"


class KalibracjaError(RuntimeError):
    def __init__(self, kod: str, msg: str, szczegoly: dict | None = None):
        super().__init__(f"{kod}: {msg}")
        self.kod, self.szczegoly = kod, szczegoly or {}


def sha256_obj(obj) -> str:
    return hashlib.sha256(runmgr.canonical(obj)).hexdigest()


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


# ---------- dostęp do CAL (bramka budującego) ----------
def wczytaj_cal(rejestr: Path, magazyn: Path | None, exp_id: str) -> dict:
    """CAL przez DevLoader. Zwraca chwile, ciśnienia, skróty i dziennik bramki."""
    reg = partition.load_registry(rejestr)
    dl = partition.DevLoader(reg, Path(magazyn) if magazyn else None)
    fam, rola = dl._role(exp_id)
    if rola == "DEV":
        raise KalibracjaError("E_DOSTEP_ROLA", f"{exp_id}: rola DEV służy diagnozie, nie strojeniu (F12: ocena celu tylko na CAL)",
                              {"reads": dl.reads, "dziennik": dl.log, "rola": rola, "rodzina": fam})
    plik = next((e.get("plik") for f in reg["rodziny"] for e in f["eksperymenty"] if e["exp_id"] == exp_id), None) or ""
    try:
        raw = dl.open(exp_id, plik)
    except partition.AccessDenied as e:
        raise KalibracjaError("E_DOSTEP", str(e), {"reads": dl.reads, "dziennik": dl.log, "rola": rola, "rodzina": fam}) from None
    lines = raw.decode("utf-8").splitlines()
    if lines[0].strip() != "t_s,p_abs_Pa":
        raise KalibracjaError("E_FORMAT", f"{plik}: nagłówek {lines[0]!r}")
    d = np.array([[float(x) for x in ln.split(",")] for ln in lines[1:] if ln.strip()])
    return {"exp_id": exp_id, "rodzina": fam, "rola": rola, "plik": _rel(Path(magazyn) / plik), "t_s": d[:, 0], "p_abs_Pa": d[:, 1],
            "sha256": hashlib.sha256(raw).hexdigest(), "rejestr": _rel(rejestr), "sha256_rejestru": sha256_file(Path(rejestr)),
            "reads": dl.reads, "dziennik": dl.log}


# ---------- model 0D REF-BOX (M07 → M08 → M09) ----------
class Model0D:
    def __init__(self, karta: Path, okno_s, dt_wyj_s: float, rtol: float):
        self.karta = Path(karta)
        d = json.loads(self.karta.read_text(encoding="utf-8"))
        self.moc = self.karta.parent / d["source"]["csv"]
        self.kp_karty = d["source"]["kp"]
        self.reg = zerod.region_z_karty(self.karta)
        self.m07 = luk.replay_karta(self.karta)
        self.E_luk = float(self.m07["E_J"])
        self.okno_s, self.dt_wyj_s, self.rtol = tuple(okno_s), float(dt_wyj_s), float(rtol)

    def bieg(self, th: dict, run: runmgr.Run) -> None:
        reg = dataclasses.replace(self.reg, p0_abs_Pa=float(th.get("p0_abs_Pa", self.reg.p0_abs_Pa)))
        zerod.sprawdz_region(reg)
        m08 = energia.rozdziel(self.m07, th["kp"], reg.id, "M16 kandydat")
        fP = float(th.get("f_P", 1.0))
        zr = energia.Zrodlo(m08["t_s"], fP * m08["Q_gaz_W"], reg.id)
        w = zerod.rozwiaz(reg, zr, self.okno_s, self.dt_wyj_s, rtol=self.rtol)
        p = run.dir / "serie_gaz.csv"
        zerod.zapisz_serie(w, p)
        run.artifacts["serie_gaz.csv"] = sha256_file(p)
        rej = {**m08["rejestr"], "f_P": fP, "Q_gaz_do_modelu_J": fP * m08["rejestr"]["Q_gaz_J"], "p0_abs_Pa": reg.p0_abs_Pa}
        run.write_artifact("rejestr_energii.json", json.dumps(rej, indent=2, ensure_ascii=False).encode("utf-8"))


# ---------- menedżer ----------
class Menedzer:
    def __init__(self, katalog: Path, wariant: str, protokol: dict, cal: dict, model: Model0D, wstrzykniecie=None):
        self.dir, self.wariant, self.protokol, self.cal, self.model = Path(katalog), wariant, protokol, cal, model
        self.dir.mkdir(parents=True, exist_ok=False)
        self.mgr = runmgr.RunManager(self.dir / "kandydaci")
        self.sha_protokolu = sha256_obj(protokol)
        (self.dir / "protokol.json").write_text(json.dumps(protokol, indent=2, ensure_ascii=False), encoding="utf-8")
        self.licznik, self.odmowy, self.wywolania_celu = 0, [], 0
        self.wstrzykniecie = wstrzykniecie
        self.zamrozone = dict(protokol.get("zamrozone") or {})
        nazwy = [p["nazwa"] for p in protokol["parametry"]]
        if not nazwy or set(nazwy) - set(PARAMETRY_MODELU) or set(nazwy) & set(self.zamrozone):
            raise KalibracjaError("E_PROTOKOL", f"parametry {nazwy}, zamrożone {sorted(self.zamrozone)}")

    # ---- jeden bieg kandydata ----
    def _bieg(self, theta: dict, prefiks: str) -> dict:
        if self.licznik >= self.protokol["budzet_biegow"]:
            self.odmowy.append({"kod": "E_BUDZET", "theta": theta, "po_biegach": self.licznik})
            raise KalibracjaError("E_BUDZET", f"budżet {self.protokol['budzet_biegow']} biegów wyczerpany")
        self.licznik += 1
        cid = f"{prefiks}{self.licznik:03d}"
        th = {**self.zamrozone, **theta}
        conf = {"kandydat_id": cid, "theta": theta, "zamrozone": self.zamrozone, "sha256_protokolu": self.sha_protokolu,
                "sha256_cal": self.cal["sha256"]}
        run = self.mgr.start(f"{self.wariant}-{cid}", {"karta": self.model.karta, "moc": self.model.moc}, conf,
                             extra={"wariant": self.wariant})
        rec = {"n": self.licznik, "kandydat_id": cid, "run_id": run.run_id, "theta": theta}
        try:
            self.model.bieg(th, run)
            run.complete({"kandydat_id": cid})
        except (CzasError, zerod.ZeroDError, ValueError, ArithmeticError) as e:
            rec.update(status="FAIL", kod=getattr(e, "kod", type(e).__name__), przyczyna=str(e)[:300], J_Pa2=None)
            return self._zapisz(rec)
        if self.wstrzykniecie is not None:            # TECH: wstrzyknięcie zdefiniowane w runnerze przebiegu, nie w M16
            self.wstrzykniecie(rec, run.dir)
        ok, kod, przyczyna, p = self._dopusc(run.run_id, th)
        rec.update(status="DOPUSZCZONY" if ok else "FAIL", kod=kod, przyczyna=przyczyna,
                   J_Pa2=float(np.mean((p - self.cal["p_abs_Pa"]) ** 2)) if ok else None)
        rec["_p"] = p if ok else None
        return self._zapisz(rec)

    def _zapisz(self, rec: dict) -> dict:
        with open(self.dir / HISTORIA, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({k: v for k, v in rec.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")
        return rec

    def _dopusc(self, run_id: str, th: dict):
        """Dopuszczenie biegu: skróty z COMPLETE (RunManager.verify) i bilans energii z pliku. p z pliku na chwilach CAL."""
        v = self.mgr.verify(run_id)
        if not v["ok"]:
            return False, "E_PRZEBIEG", "; ".join(v["problemy"])[:300], None
        s = zerod.wczytaj_serie(self.mgr.root / run_id / "serie_gaz.csv")
        fP, kp = float(th.get("f_P", 1.0)), float(th["kp"])
        dU = float(s["U_J"][-1] - s["U_J"][0])
        r = abs(dU - fP * kp * self.model.E_luk) / max(fP * self.model.E_luk, 1.0)
        if not r <= TOL_BILANS:
            return False, "E_BILANS", f"|ΔU − f_P·kₚ·E_łuk| względnie {r:.3e} > {TOL_BILANS}", None
        return True, None, None, np.interp(self.cal["t_s"], s["t_s"], s["p_abs_Pa"])

    def historia(self) -> list[dict]:
        p = self.dir / HISTORIA
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []

    # ---- kontrola rzędu ----
    def czulosc(self) -> dict:
        par = self.protokol["parametry"]
        tau, hrel = self.protokol["kontrola_rzedu"]["tau"], self.protokol["kontrola_rzedu"]["h_wzgl"]
        th0 = {p["nazwa"]: float(p["start"]) for p in par}
        kol, biegi = [], []
        for p in par:
            n = p["nazwa"]
            h = hrel * abs(th0[n]) if th0[n] != 0 else hrel
            rp, rm = self._bieg({**th0, n: th0[n] + h}, "S"), self._bieg({**th0, n: th0[n] - h}, "S")
            biegi += [rp["kandydat_id"], rm["kandydat_id"]]
            if rp["status"] != "DOPUSZCZONY" or rm["status"] != "DOPUSZCZONY":
                raise KalibracjaError("E_CZULOSC", f"bieg czułości {n} niedopuszczony")
            kol.append((rp["_p"] - rm["_p"]) / (2 * h))
        S = np.column_stack(kol)
        Sn = S / np.linalg.norm(S, axis=0)
        sv = np.linalg.svd(Sn, compute_uv=False)
        wzg = sv / sv[0]
        rzad = int(np.sum(wzg > tau))
        nazwy = [p["nazwa"] for p in par]
        cos = Sn.T @ Sn
        pary = [{"a": nazwy[i], "b": nazwy[j], "cos": float(cos[i, j])} for i in range(len(nazwy)) for j in range(i + 1, len(nazwy))
                if abs(cos[i, j]) > 1 - tau]
        out = {"parametry": nazwy, "punkt": th0, "biegi": biegi, "sigma": sv.tolist(), "sigma_wzgl": wzg.tolist(), "tau": tau,
               "rzad": rzad, "cos": cos.tolist(), "pary_wspolliniowe": pary,
               "decyzja": "DOPUSZCZONE" if rzad == len(nazwy) else "ODMOWA"}
        (self.dir / "czulosc.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    # ---- pętla kalibracji ----
    def kalibruj(self) -> dict:
        par = self.protokol["parametry"]
        out = {"wariant": self.wariant, "sha256_protokolu": self.sha_protokolu, "exp_id": self.cal["exp_id"]}
        if len(par) > 1:
            cz = self.czulosc()
            out["czulosc"] = cz
            if cz["decyzja"] != "DOPUSZCZONE":
                out["blad"] = {"kod": "E_NIEIDENTYFIKOWALNE", "opis": f"rząd {cz['rzad']} < {len(par)} parametrów; pary współliniowe "
                               f"{[(q['a'], q['b']) for q in cz['pary_wspolliniowe']]}: zamrozić albo zmierzyć niezależnie"}
                return self._podsumuj(out, None)
            if not self.protokol.get("stroj_po_kontroli", False):
                out["uwaga"] = "rząd pełny: strojenie wspólne dopuszczone (w tym wariancie nie wykonywane)"
                return self._podsumuj(out, None)
        nazwy = [p["nazwa"] for p in par]
        o = self.protokol["optymalizator"]

        def f(x):
            self.wywolania_celu += 1
            r = self._bieg({n: float(v) for n, v in zip(nazwy, x)}, "C")
            return r["J_Pa2"] if r["status"] == "DOPUSZCZONY" else KARA_Pa2

        try:
            res = minimize(f, [float(p["start"]) for p in par], method=o["metoda"], jac=o["jac"], bounds=[tuple(p["granice"]) for p in par],
                           options={"finite_diff_rel_step": o["finite_diff_rel_step"], "ftol": o["ftol"], "gtol": o["gtol"], "maxfun": o["maxfun"], "maxiter": o["maxiter"]})
            out["optymalizator"] = {"success": bool(res.success), "message": str(res.message), "nfev": int(res.nfev), "nit": int(res.nit),
                                    "x": [float(v) for v in res.x]}
        except KalibracjaError as e:
            if e.kod != "E_BUDZET":
                raise
            out["optymalizator"] = {"success": False, "przerwane": e.kod, "message": str(e), "nfev": None, "nit": None, "x": None}
        return self._podsumuj(out, self.wybor())

    def wybor(self) -> dict | None:
        dop = [h for h in self.historia() if h["status"] == "DOPUSZCZONY" and h["kandydat_id"].startswith("C")]
        return min(dop, key=lambda h: (h["J_Pa2"], h["n"])) if dop else None

    def _podsumuj(self, out: dict, wybrany: dict | None) -> dict:
        h = self.historia()
        idx = self.mgr.history()
        out.update(wybrany=wybrany, historia=h, odmowy=self.odmowy,
                   liczniki={"menedzer": self.licznik, "index_START": sum(r["status"] == "START" for r in idx),
                             "scipy_nfev": (out.get("optymalizator") or {}).get("nfev"), "wywolania_celu": self.wywolania_celu,
                             "katalogi": sum(1 for p in self.mgr.root.iterdir() if p.is_dir()) if self.mgr.root.exists() else 0,
                             "budzet": self.protokol["budzet_biegow"]})
        return out

    # ---- zamrożenie ----
    def tresc_freeze(self, wybrany: dict, protokol: dict | None = None) -> dict:
        protokol = self.protokol if protokol is None else protokol
        seria = self.mgr.root / wybrany["run_id"] / "serie_gaz.csv"
        body = {"schemat": SCHEMAT_FREEZE, "wariant": self.wariant, "kandydat_id": wybrany["kandydat_id"], "run_id": wybrany["run_id"],
                "parametry": wybrany["theta"], "zamrozone": self.zamrozone, "J_Pa2": wybrany["J_Pa2"], "protokol": protokol,
                "budzet_biegow": protokol["budzet_biegow"], "biegi": self.licznik,
                "pliki": {"cal": {"sciezka": self.cal["plik"], "sha256": self.cal["sha256"]},
                          "rejestr_cal": {"sciezka": self.cal["rejestr"], "sha256": self.cal["sha256_rejestru"]},
                          "karta": {"sciezka": _rel(self.model.karta), "sha256": sha256_file(self.model.karta)},
                          "moc": {"sciezka": _rel(self.model.moc), "sha256": sha256_file(self.model.moc)},
                          "seria_kandydata": {"sciezka": _rel(seria), "sha256": sha256_file(seria)}},
                "sha256": {"protokol": sha256_obj(protokol), "kod_arcflash": code_hash()}}
        body["hash_freeze"] = sha256_obj(body)
        return body

    def zamroz(self, wynik: dict) -> dict:
        w = wynik.get("wybrany")
        if w is None:
            raise KalibracjaError("E_BRAK_DOPUSZCZONYCH", "brak dopuszczonego kandydata")
        opt = wynik.get("optymalizator") or {}
        if opt.get("przerwane") == "E_BUDZET":
            raise KalibracjaError("E_BUDZET", f"budżet wyczerpany po {self.licznik} biegach — wybór niezbieżny, nie zamrażam")
        if not opt.get("success"):
            raise KalibracjaError("E_OPTYMALIZATOR", f"optymalizator: {opt.get('message')}")
        for p in self.protokol["parametry"]:
            v, (lo, hi) = w["theta"][p["nazwa"]], p["granice"]
            if abs(v - lo) <= TOL_GRANICA or abs(v - hi) <= TOL_GRANICA:
                raise KalibracjaError("E_NA_GRANICY", f"{p['nazwa']} = {v} na granicy [{lo}, {hi}]: sprawdzić port i jednostki "
                                                      "albo rozszerzyć model fizyczny")
        body = self.tresc_freeze(w)
        try:
            with open(self.dir / "freeze.json", "x", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(body, indent=2, ensure_ascii=False) + "\n")
        except FileExistsError:
            raise KalibracjaError("E_ZAMROZONY", f"{self.dir / 'freeze.json'} już istnieje — zapis jednokrotny") from None
        return body


def sprawdz_freeze(path: Path, baza: Path = ROOT) -> dict:
    """Ponowne przeliczenie hash_freeze i skrótów plików z dysku (ścieżki względem baza albo bezwzględne)."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    body = {k: v for k, v in d.items() if k != "hash_freeze"}
    probs = []
    if sha256_obj(body) != d.get("hash_freeze"):
        probs.append("hash_freeze niezgodny z treścią")
    if sha256_obj(d["protokol"]) != d["sha256"]["protokol"]:
        probs.append("sha256 protokołu niezgodny")
    for k, v in d["pliki"].items():
        p = Path(v["sciezka"]) if Path(v["sciezka"]).is_absolute() else Path(baza) / v["sciezka"]
        if not p.exists():
            probs.append(f"brak pliku {k}")
        elif sha256_file(p) != v["sha256"]:
            probs.append(f"skrót {k} niezgodny")
    return {"ok": not probs, "problemy": probs, "hash_freeze": d.get("hash_freeze")}


def protokol_bazowy(karta: Path, exp_id: str, budzet: int = 20) -> dict:
    """Protokół W1: kₚ ze startem z karty (M01, source.kp), granice [0, 1], f_P = 1 zamrożone."""
    import scipy
    kp0 = json.loads(Path(karta).read_text(encoding="utf-8"))["source"]["kp"]
    return {"przypadek": _rel(karta), "exp_id": exp_id, "parametry": [{"nazwa": "kp", "start": kp0, "granice": [0.0, 1.0]}],
            "zamrozone": {"f_P": 1.0}, "budzet_biegow": budzet, "cel": "MSE p_abs na chwilach CAL [Pa²], p modelu interpolowane liniowo",
            "optymalizator": {"metoda": "L-BFGS-B", "jac": "3-point", "finite_diff_rel_step": 1e-4, "ftol": 1e-10, "gtol": 1e-8, "maxfun": 1000, "maxiter": 1000,
                              "wersja_scipy": scipy.__version__},
            "solver": {"metoda": "RK45", "rtol": 1e-10, "dt_wyj_s": 1e-4, "okno_s": [0.0, 0.1]},
            "kontrola_rzedu": {"tau": 1e-3, "h_wzgl": 1e-3, "kolumny": "normowane do jedności"},
            "dopuszczenie": {"verify": "RunManager.verify", "bilans_wzgl": TOL_BILANS}}
