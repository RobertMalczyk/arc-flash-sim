"""M16 dla CFD (K07.2, krok P7): kalibracja kₚ na Li E1 (CAL, NUM) w CFD, sonda S5. Rozszerza kalibracja.Menedzer bez zmian w M16.

Kryteria: raporty/K07_2_specyfikacja.md (§4 definicje, §8 protokół, §9 model). Zasady:
- referencja przez bramkę partition.DevLoader z karty rejestru P7: DEV → E_DOSTEP_ROLA, typ ≠ typ protokołu → E_TYP_REFERENCJI,
  TEST/HOLD/nieznane → E_DOSTEP; wszystkie odmowy przed odczytem pliku; skróty ścieżek A i B zgodne z kartą (E_WEJSCIE),
- przed biegiem (bez licznika i bez katalogu): parametr poza przedziałem → E_PARAMETR, skrót wejścia modelu ≠ protokół → E_WEJSCIE,
- C001 = start z karty, potem SciPy minimize_scalar (bounded); każde wywołanie celu = osobny bieg (licznik M16, budżet M16),
- dopuszczenie: RunManager.verify, analiza.json K4 i K5 PASS, seria_S5.csv na U(W) (E_SIATKA); J = średnia (m − f)² na U(W)
  (liczone w M16 z pola p_abs_Pa słownika CAL, tu: f referencji na U(W) [Pa przyrostu]),
- zamrożenie: success, bez przerwania budżetem, kₚ dalej od granicy niż tolerancja protokołu (xatol) → inaczej E_NA_GRANICY.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import uuid
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from . import cfd, k06_8, k06_9, luk, partition, siatka
from . import k06_7 as k7
from . import kalibracja as M16
from .k00 import code_hash
from .manifest import sha256_file

SCHEMAT_FREEZE = "M16-freeze-CFD-v1"
KP_B = 0.5                 # kₚ biegu B K06.8 (karta 0D, source.kp) — skala atrapy
TOL_SIATKI_S = 1e-9
SERIA = "seria_S5.csv"
ANALIZA = "analiza.json"
NAGLOWEK_REF = "t_s,cisnienie_Pa"
NAGLOWEK_SERII = "t_s,dp_Pa"

KalibracjaError = M16.KalibracjaError


class BiegCFDError(ValueError):
    """Awaria biegu kandydata (zapisywana przez M16 jako FAIL kandydata; liczy się do budżetu, D04 v2)."""

    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


def _json(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, Path):
        return o.as_posix()
    return str(o)


# ---------- referencja przez bramkę budującego ----------
def wczytaj_ref(rejestr: Path, magazyn: Path, exp_id: str, typ: str, U) -> dict:
    """Ścieżki A i B referencji exp_id z karty rejestru P7 przez DevLoader; f = Krzywa A (konwencja E1) na U(W)."""
    rejestr = Path(rejestr)
    reg = partition.load_registry(rejestr)
    dl = partition.DevLoader(reg, Path(magazyn))
    fam, rola = dl._role(exp_id)
    e = next((x for f in reg["rodziny"] for x in f["eksperymenty"] if x["exp_id"] == exp_id), None)

    def szcz():
        return {"reads": dl.reads, "dziennik": list(dl.log), "rola": rola, "rodzina": fam}
    if rola == "DEV":
        dl.log.append({"exp_id": exp_id, "rodzina": fam, "rola": rola, "plik": None, "decyzja": "ODMOWA (DEV nie stroi, F12)"})
        raise KalibracjaError("E_DOSTEP_ROLA", f"{exp_id}: rola DEV służy diagnozie, nie strojeniu (F12: cel tylko na CAL)", szcz())
    if rola in partition.BUILDER and e is not None and e.get("typ") != typ:
        dl.log.append({"exp_id": exp_id, "rodzina": fam, "rola": rola, "plik": None, "decyzja": "ODMOWA (typ referencji)"})
        raise KalibracjaError("E_TYP_REFERENCJI", f"{exp_id}: typ {e.get('typ')!r} ≠ {typ!r} protokołu (D-DIGIT v3: odniesienie NUM)",
                              szcz())
    raw = {}
    try:
        for k in ("A", "B"):
            raw[k] = dl.open(exp_id, (e or {}).get(f"plik_{k}") or "")
    except partition.AccessDenied as x:
        raise KalibracjaError("E_DOSTEP", str(x), szcz()) from None
    sha = {k: hashlib.sha256(v).hexdigest() for k, v in raw.items()}
    zle = [k for k in sha if sha[k] != e.get(f"sha256_{k}")]
    if zle:
        raise KalibracjaError("E_WEJSCIE", f"{exp_id}: skróty ścieżek {zle} ≠ karta rejestru", szcz())
    kr = {}
    for k, b in raw.items():
        lines = b.decode("utf-8").splitlines()
        if lines[0].strip() != NAGLOWEK_REF:
            raise KalibracjaError("E_FORMAT", f"{exp_id}-{k}: nagłówek {lines[0]!r}")
        d = np.array([[float(x) for x in ln.split(",")] for ln in lines[1:] if ln.strip()])
        kr[k] = k06_9.Krzywa(d[:, 0], d[:, 1], konwencja=True, nazwa=f"{exp_id}-{k}")
    U = np.asarray(U, float)
    f = kr["A"].f(U)
    if not np.all(np.isfinite(f)):
        raise KalibracjaError("E_DZIEDZINA", f"{exp_id}: referencja niezdefiniowana na U(W) (do {kr['A'].t_kon} s)")
    mag = Path(magazyn)
    return {"exp_id": exp_id, "rodzina": fam, "rola": rola, "typ": typ, "krzywe": kr, "t_s": U, "p_abs_Pa": f,
            "plik": M16._rel(mag / e["plik_A"]), "plik_B": M16._rel(mag / e["plik_B"]), "sha256": sha["A"], "sha256_B": sha["B"],
            "rejestr": M16._rel(rejestr), "sha256_rejestru": sha256_file(rejestr), "reads": dl.reads, "dziennik": list(dl.log)}


# ---------- seria S5 kandydata ----------
def zapisz_serie(run, t, m) -> None:
    txt = NAGLOWEK_SERII + "\n" + "".join(f"{float(a)!r},{float(b)!r}\n" for a, b in zip(t, m))
    run.write_artifact(SERIA, txt.encode("utf-8"))


def czytaj_serie(p: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = Path(p).read_text(encoding="utf-8").splitlines()
    if lines[0].strip() != NAGLOWEK_SERII:
        raise BiegCFDError("E_FORMAT", f"{p}: nagłówek {lines[0]!r}")
    d = np.array([[float(x) for x in ln.split(",")] for ln in lines[1:] if ln.strip()], float).reshape(-1, 2)
    return d[:, 0], d[:, 1]


# ---------- modele kandydata ----------
class ModelAtrapa:
    """Atrapa (spec. §9): m(kₚ, f_P) = (kₚ·f_P/0,5)·m_B na U(W); analiza.json z K4 i K5 PASS i znacznikiem atrapy.
    wada(theta) → None | "K4" | "K5" | "SIATKA": wstrzyknięcie zapisane w biegu, przed COMPLETE (X7, X10)."""

    def __init__(self, U, mB, pliki: dict, wada=None):
        self.U, self.mB = np.asarray(U, float), np.asarray(mB, float)
        self.pliki = {k: Path(v) for k, v in pliki.items()}
        self.karta, self.moc = self.pliki["karta_CFD"], self.pliki["moc"]
        self.wada = wada

    def bieg(self, th: dict, run) -> None:
        kp, fP = float(th["kp"]), float(th.get("f_P", 1.0))
        if not 0.0 <= kp <= 1.0:            # jak energia.rozdziel w biegu CFD
            raise BiegCFDError("E_PARAMETR", f"kₚ = {kp!r} poza [0, 1]")
        w = self.wada(th) if self.wada is not None else None
        t = self.U.copy()
        if w == "SIATKA":
            t[len(t) // 2] += 1e-6
        zapisz_serie(run, t, (kp * fP / KP_B) * self.mB)
        an = {"atrapa": True, "kp": kp, "f_P": fP, "wstrzykniecie": w,
              "K4": {"status": "FAIL" if w == "K4" else "PASS"}, "K5": {"status": "FAIL" if w == "K5" else "PASS"}}
        run.write_artifact(ANALIZA, json.dumps(an, indent=2, ensure_ascii=False).encode("utf-8"))


class ModelCFD:
    """Bieg kandydata = bieg B K06.8 z kₚ kandydata (spec. §9): k06_8._przygotuj_bieg i _analiza_biegu bez zmian, solver na dysku WSL.
    kat = katalog wejść przebiegu (kopie z k06_8.wejscia: warianty.json, case_CFD.json, case_0D.json, P_LI-E1.csv)."""

    def __init__(self, kat: Path, siatki_dir: Path, U, pliki: dict):
        kat = Path(kat)
        kw = json.loads((kat / "warianty.json").read_text(encoding="utf-8"))
        self.kc = k06_8.karta_bazowa(kw, kat / "case_CFD.json")
        self.k0 = json.loads((kat / "case_0D.json").read_text(encoding="utf-8"))
        rm = self.k0["source"]["rekord_M07"]
        self.okno = (float(rm["okno_s"][0]), float(rm["okno_s"][1]))
        self.geo = k7.geometria(self.kc, self.k0)
        sciany = {s["nazwa"]: s for s in self.kc["sciany"]}
        self.b = dict(next(x for x in kw["biegi"] if x["id"] == "B"))
        self.zapis_co = k06_8.kontrola_wariantow(kw, self.kc)["zapis_co_krokow"]["B"]
        R_pkt = k06_8.obszar_czujnika(kw["obszar_czujnika"], self.geo, sciany)
        self.sondy_lista = list(self.kc["sondy"]["lista"]) + R_pkt
        self.ids = [s["sensor_id"] for s in self.sondy_lista]
        self.s5 = kw["sonda_oceniana"]["sensor_id"]
        self.m07 = luk.replay(kat / "P_LI-E1.csv", rm["port"], self.okno)
        self.t_p, self.P = np.asarray(self.m07["t_s"], float), np.asarray(self.m07["P_W"], float)
        sid = "LI-CYL-CFD-h040"
        kc_s = copy.deepcopy(self.kc)
        kc_s["strefa"]["bok_m"] = float(self.b["bok_m"])
        g = siatka.zbuduj_grupy(self.geo, {"id": sid, "h_m": float(self.b["h_m"])}, Path(siatki_dir) / sid, self.kc["sciany"],
                                strefa=k7.strefa_box(kc_s))
        self.sia = {"id": sid, "msh": g["msh"], "mapa": g["mapa"]}
        self.U = np.asarray(U, float)
        self.pliki = {k: Path(v) for k, v in pliki.items()}
        self.karta, self.moc = self.pliki["karta_CFD"], self.pliki["moc"]
        self.znacznik = f"K072_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        self.n = 0

    def bieg(self, th: dict, run) -> None:
        kp = float(th["kp"])
        if float(th.get("f_P", 1.0)) != 1.0 or "p0_abs_Pa" in th:
            raise BiegCFDError("E_PARAMETR", "CFD P7: f_P = 1 i p₀ z karty zamrożone (spec. §8)")
        k0 = copy.deepcopy(self.k0)
        k0["source"]["kp"] = kp
        b = {**self.b, "id": "bieg"}
        d = run.dir / "cfd"
        d.mkdir()
        luk.zapisz(self.m07, d, "LI-E1")
        pb = k06_8._przygotuj_bieg(run.dir, b, self.kc, k0, self.geo, self.sia, self.m07, {"zapis_co_krokow": {"bieg": self.zapis_co}},
                                   self.sondy_lista)
        self.n += 1
        solv = cfd.uruchom_wsl(pb["case"], f"{self.znacznik}_{self.n:03d}")
        if solv["kod"] != 0 or not solv["zakonczony"]:
            run.adopt_tree("cfd")
            raise BiegCFDError("E_SOLVER", f"rhoPimpleFoam kod {solv['kod']}, zakończony {solv['zakonczony']}")
        an = k06_8._analiza_biegu(run.dir, b, pb, solv, k0, self.t_p, self.P, self.ids)
        met = an["met"]
        j = met["ids"].index(self.s5)
        t, f = np.asarray(met["t"], float), np.asarray(met["f"][:, j], float)
        w = (t > 0.0) & (t <= self.U[-1] + TOL_SIATKI_S)
        zapisz_serie(run, t[w], f[w])
        body = {"atrapa": False, "kp": kp, "sonda": self.s5, "K3_status": pb["K3"].get("status"), "K4": an["K4"], "K5": an["K5"],
                "K12": an["K12"], "O3": an["O3"], "p0_Pa": met["p0_Pa"], "metryki_sond_okno_karty": met["metryki"],
                "chwile_zapisu": an["chwile_zapisu"], "import": pb["import"], "strefa": pb["strefa"], "n_komorek": pb["n"],
                "solver": {k: solv.get(k) for k in ("polecenie", "kod", "czas_s", "zakonczony", "n_krokow", "katalog_biegu")},
                "case": "cfd/bieg/case"}
        run.write_artifact(ANALIZA, json.dumps(body, indent=2, ensure_ascii=False, default=_json).encode("utf-8"))
        run.adopt_tree("cfd")


# ---------- menedżer ----------
class MenedzerCFD(M16.Menedzer):
    def __init__(self, katalog: Path, wariant: str, protokol: dict, cal: dict, model, wstrzykniecie=None, po_starcie=None):
        super().__init__(katalog, wariant, protokol, cal, model, wstrzykniecie)
        self.po_starcie = po_starcie

    def _bieg(self, theta: dict, prefiks: str) -> dict:
        for p in self.protokol["parametry"]:
            v, (lo, hi) = theta.get(p["nazwa"]), p["granice"]
            if not isinstance(v, (int, float)) or not np.isfinite(v) or not lo <= v <= hi:
                self.odmowy.append({"kod": "E_PARAMETR", "theta": theta, "po_biegach": self.licznik})
                raise KalibracjaError("E_PARAMETR", f"{p['nazwa']} = {v!r} poza [{lo}, {hi}] — odmowa przed biegiem")
        ocz = self.protokol["wejscia_sha256"]
        zle = sorted(k for k in set(ocz) | set(self.model.pliki)
                     if k not in self.model.pliki or k not in ocz or sha256_file(self.model.pliki[k]) != ocz[k])
        if zle:
            self.odmowy.append({"kod": "E_WEJSCIE", "theta": theta, "pliki": zle, "po_biegach": self.licznik})
            raise KalibracjaError("E_WEJSCIE", f"skróty wejść modelu {zle} ≠ protokół — odmowa przed biegiem")
        return super()._bieg(theta, prefiks)

    def _dopusc(self, run_id: str, th: dict):
        v = self.mgr.verify(run_id)
        if not v["ok"]:
            return False, "E_PRZEBIEG", "; ".join(v["problemy"])[:300], None
        d = self.mgr.root / run_id
        an = json.loads((d / ANALIZA).read_text(encoding="utf-8"))
        zle = [k for k in ("K4", "K5") if (an.get(k) or {}).get("status") != "PASS"]
        if zle:
            return False, "E_ANALIZA", f"analiza {zle} ≠ PASS", None
        t, m = czytaj_serie(d / SERIA)
        U = np.asarray(self.cal["t_s"], float)
        if t.size != U.size or float(np.max(np.abs(t - U))) > TOL_SIATKI_S:
            return False, "E_SIATKA", f"chwile serii ({t.size}) ≠ U(W) ({U.size}) do {TOL_SIATKI_S} s", None
        return True, None, None, m

    def kalibruj(self) -> dict:
        par = self.protokol["parametry"]
        if len(par) > 1:
            return super().kalibruj()          # kontrola rzędu M16 (W2)
        n, o = par[0]["nazwa"], self.protokol["optymalizator"]
        out = {"wariant": self.wariant, "sha256_protokolu": self.sha_protokolu, "exp_id": self.cal["exp_id"]}
        try:
            r0 = self._bieg({n: float(par[0]["start"])}, "C")
            out["start"] = {k: r0.get(k) for k in ("kandydat_id", "run_id", "theta", "status", "kod", "J_Pa2")}
            if self.po_starcie is not None:
                chk = self.po_starcie(r0, self.mgr.root / r0["run_id"])
                out["start"]["kontrola"] = chk
                if not chk.get("ok"):
                    out["blad"] = {"kod": "E_TOZSAMOSC", "opis": "C001 ≠ bieg B K06.8 — stop serii (spec. §9)"}
                    out["optymalizator"] = {"success": False, "przerwane": "E_TOZSAMOSC", "message": out["blad"]["opis"],
                                            "nfev": None, "nit": None, "x": None}
                    return self._podsumuj(out, self.wybor())

            def f(x):
                self.wywolania_celu += 1
                r = self._bieg({n: float(x)}, "C")
                return r["J_Pa2"] if r["status"] == "DOPUSZCZONY" else M16.KARA_Pa2

            res = minimize_scalar(f, bounds=tuple(par[0]["granice"]), method=o["metoda"],
                                  options={"xatol": o["xatol"], "maxiter": o["maxiter"]})
            out["optymalizator"] = {"success": bool(res.success), "message": str(res.message), "nfev": int(res.nfev), "nit": int(res.nit),
                                    "x": [float(res.x)], "fun": float(res.fun)}
        except KalibracjaError as e:
            if e.kod != "E_BUDZET":
                raise
            out["optymalizator"] = {"success": False, "przerwane": e.kod, "message": str(e), "nfev": None, "nit": None, "x": None}
        return self._podsumuj(out, self.wybor())

    def zamroz(self, wynik: dict) -> dict:
        w = wynik.get("wybrany")
        if w is None:
            raise KalibracjaError("E_BRAK_DOPUSZCZONYCH", "brak dopuszczonego kandydata")
        opt = wynik.get("optymalizator") or {}
        if opt.get("przerwane"):
            raise KalibracjaError(opt["przerwane"], f"seria przerwana ({opt['przerwane']}) po {self.licznik} biegach — nie zamrażam")
        if not opt.get("success"):
            raise KalibracjaError("E_OPTYMALIZATOR", f"optymalizator: {opt.get('message')}")
        tol = float(self.protokol["zamrozenie"]["tol_granica"])
        for p in self.protokol["parametry"]:
            v, (lo, hi) = w["theta"][p["nazwa"]], p["granice"]
            if min(v - lo, hi - v) <= tol:
                raise KalibracjaError("E_NA_GRANICY", f"{p['nazwa']} = {v} w odległości ≤ {tol} od granicy [{lo}, {hi}] (Brent ograniczony "
                                                      "zatrzymuje się przy granicy): sprawdzić port i jednostki albo rozszerzyć model")
        return super().zamroz(wynik)

    def tresc_freeze(self, wybrany: dict, protokol: dict | None = None) -> dict:
        protokol = self.protokol if protokol is None else protokol
        d = self.mgr.root / wybrany["run_id"]
        pliki = {"ref_A": {"sciezka": self.cal["plik"], "sha256": self.cal["sha256"]},
                 "ref_B": {"sciezka": self.cal["plik_B"], "sha256": self.cal["sha256_B"]},
                 "rejestr_P7": {"sciezka": self.cal["rejestr"], "sha256": self.cal["sha256_rejestru"]}}
        pliki.update({k: {"sciezka": M16._rel(p), "sha256": sha256_file(p)} for k, p in sorted(self.model.pliki.items())})
        pliki["seria_kandydata"] = {"sciezka": M16._rel(d / SERIA), "sha256": sha256_file(d / SERIA)}
        pliki["analiza_kandydata"] = {"sciezka": M16._rel(d / ANALIZA), "sha256": sha256_file(d / ANALIZA)}
        body = {"schemat": SCHEMAT_FREEZE, "wariant": self.wariant, "kandydat_id": wybrany["kandydat_id"], "run_id": wybrany["run_id"],
                "parametry": wybrany["theta"], "zamrozone": self.zamrozone, "J_Pa2": wybrany["J_Pa2"], "protokol": protokol,
                "budzet_biegow": protokol["budzet_biegow"], "biegi": self.licznik, "exp_id": self.cal["exp_id"], "pliki": pliki,
                "sha256": {"protokol": M16.sha256_obj(protokol), "kod_arcflash": code_hash()}}
        body["hash_freeze"] = M16.sha256_obj(body)
        return body


def protokol_P7(karta_0D: Path, budzet: int, wejscia_sha256: dict, exp_id: str = "E1-NUM", typ: str = "NUM") -> dict:
    """Protokół P7 (spec. §8): kₚ ze startem z karty 0D (source.kp), [0, 1], f_P = 1 zamrożone, C001 + Brent ograniczony."""
    import scipy
    kp0 = json.loads(Path(karta_0D).read_text(encoding="utf-8"))["source"]["kp"]
    return {"przypadek": "Li E1 CFD, sonda S5 (bieg B K06.8, kₚ kandydata)", "exp_id": exp_id, "typ_referencji": typ,
            "parametry": [{"nazwa": "kp", "start": kp0, "granice": [0.0, 1.0]}], "zamrozone": {"f_P": 1.0}, "budzet_biegow": int(budzet),
            "cel": "J = średnia na U(W) z (m_S5 − f)² [Pa²]; m = próbki sondy S5 (p − p₀), f = Krzywa calc A, konwencja E1 (spec. §4)",
            "optymalizator": {"kolejnosc": "C001 = start z karty, potem minimize_scalar", "metoda": "bounded", "xatol": 1e-3, "maxiter": 500,
                              "wersja_scipy": scipy.__version__},
            "zamrozenie": {"tol_granica": 1e-3, "uzasadnienie": "Brent ograniczony zatrzymuje się ok. 4e-4 od granicy (spec. §2, §8)"},
            "kontrola_rzedu": {"tau": 1e-3, "h_wzgl": 1e-3, "kolumny": "normowane do jedności"},
            "dopuszczenie": {"verify": "RunManager.verify", "analiza": ["K4", "K5"], "siatka_tol_s": TOL_SIATKI_S},
            "wejscia_sha256": dict(sorted(wejscia_sha256.items()))}
