"""M18 Independent Validation Framework (K11.1, T51 TECH; F13): werdykt dla właściwej obserwacji z regułą U₉₅.

Kryteria: raporty/K11_1_specyfikacja.md. Zasady:
- prognoza musi być zamrożona: hash_freeze oraz skróty prognoza.json i serii zgodne z plikami, inaczej E_PROGNOZA dla całego pakietu;
- para (obserwacja prognozy, referencja) powstaje tylko przy zgodności CAŁEGO klucza obserwacji (typ, wielkość, operator,
  odniesienie, położenie, czas; F13). Brak zgodnej referencji blokuje porównanie z przyczyną;
- etykiety EXP i NUM są oceniane osobno. Referencja NUM nigdy nie zastępuje EXP (E_ZAMIENNIK);
- metryka pik_dp: Δp = p_abs(t) − p_abs(t_zapłonu), maksimum po próbkach w oknie od zapłonu, bez interpolacji;
- K11.2 (T22, raporty/K11_2_specyfikacja.md): impuls_dp = ∫max(Δp,0)dt i nrmse = RMSE/(max(ref) − min(ref)) w tym samym oknie,
  na interpolancie liniowym próbek (granice okna z interpolacji, bez ekstrapolacji: E_POKRYCIE), impuls z dokładnym zerem odcinka,
  RMSE ważone czasem na sumie siatek, bez dopasowania piku; skala z karty (E_SKALA = nierozstrzygalne); werdykt łączny T22;
- K11.3 (T23, raporty/K11_3_specyfikacja.md): t_otw = pierwsze dojście interpolantu kąta do progu od dołu w oknie (próg
  prog_kata_deg w kluczu obu stron, bez wartości domyślnej), e = |Δt_otw| [ms] wobec max(2 ms, 2 lokalne okresy próbek), U₉₅ w ms;
  stan początkowy ≥ progu, brak przekroczenia, brak pokrycia → BLOCKED; metryki stosowane tylko do swojej wielkości (T22 p, T23 theta);
- K11.4 (T22, czujnik względny, raporty/K11_4_specyfikacja.md): typ_cisnienia wybiera definicję Δp (TYPY_DP, inny → E_TYP_CISNIENIA);
  wzgledne_p_ref: Δp(t) = p(t) − p_ref(t) z osobnej serii p_ref karty referencji (skrót sha256_p_ref), seria p_rel czujnika jest już Δp,
  seria p_abs minus interpolant p_ref na sumie siatek; brak p_ref → E_BRAK_PREF, brak pokrycia okna przez p_ref → E_POKRYCIE_PREF;
- reguła (plan s. 10, D02 v1): PASS gdy e_hi ≤ limit, FAIL gdy e_lo > limit, inaczej BLOCKED (E_PRZEDZIAL);
- rejestr porównań (dopisywanie) ze skrótami serii prognozy, serii i karty referencji oraz hash_freeze; wiersz na (obserwacja,
  etykieta, metryka);
- zapis wyłącznie do nowego katalogu wyjścia poza drzewem projektu albo w runs/ (E_ZAPIS przed zapisem).
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ETYKIETY = ("EXP", "NUM")
KLUCZ_TEKST = ("rodzina", "przypadek", "sensor_id", "wielkosc", "typ_cisnienia", "typ_obserwacji", "odniesienie", "jednostka",
               "frame_id")
KLUCZ_LICZBY = {"xyz_rama_m": 1e-9, "t_zaplonu_s": 1e-9, "okno_s": 1e-9}
KLUCZ = KLUCZ_TEKST + tuple(KLUCZ_LICZBY)
LIMITY_PP = {("EXP", "pik_dp"): 15.0, ("NUM", "pik_dp"): 15.0,      # D02 v1: T22 pik ≤15%, NUM p ≤15%
             ("EXP", "impuls_dp"): 15.0, ("EXP", "nrmse"): 15.0}    # D02 v1: T22 impuls ≤15%, NRMSE ≤15%
METRYKI_K11_1 = {"EXP": ("pik_dp",), "NUM": ("pik_dp",)}             # domyślne (K11.1, T51)
METRYKI_T22 = {"EXP": ("pik_dp", "impuls_dp", "nrmse"), "NUM": ("pik_dp",)}   # T22 osobno; NUM tylko pik (T25)
METRYKI_T23 = {"EXP": ("t_otw",)}                                    # T23 tylko EXP (T25 NUM dotyczy p i u)
WIELKOSC_METRYKI = {"pik_dp": "p", "impuls_dp": "p", "nrmse": "p", "t_otw": "theta"}
JEDNOSTKA_BLEDU = {"pik_dp": "Pa", "impuls_dp": "Pa·s", "nrmse": "Pa", "t_otw": "s"}
T23_MIN_MS, T23_OKRESY = 2.0, 2                                      # D02 v1: |Δt_otw| ≤ max(2 ms, 2 okresy próbek)
KLUCZ_OPCJA = {"prog_kata_deg": 1e-9}                                # pole opcjonalne klucza: obie strony albo żadna
REGULA = "D02 v1 / plan s. 10"
TOL_T = 1e-9
NAGLOWEK = "t_s,p_abs_Pa"
NAGLOWEK_KATA = "t_s,theta_rad"
NAGLOWEK_REL = "t_s,p_rel_Pa"                                        # odczyt czujnika względnego (już p − p_ref)
NAGLOWEK_PREF = "t_s,p_ref_Pa"                                       # ciśnienie bezwzględne w porcie odniesienia czujnika
TYPY_DP = {"wzrost_od_zaplonu": "p_abs − p_abs(t_zaplonu)",          # plan s. 9, D02 v1; inny typ → E_TYP_CISNIENIA
           "wzgledne_p_ref": "p − p_ref(t)"}


class OcenaError(ValueError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    return sha_bytes(Path(p).read_bytes())


def kanon(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


# ---------------------------------------------------------------- reguła
def przedzial(e_pp: float, U95_pp) -> tuple[float, float]:
    if U95_pp is None or not isinstance(U95_pp, (int, float)) or not math.isfinite(U95_pp) or U95_pp < 0:
        raise OcenaError("E_BRAK_U95", f"brak lub niepoprawna półszerokość U95: {U95_pp!r}")
    return e_pp - U95_pp, e_pp + U95_pp


def decyzja(e_lo, e_hi, limit_pp: float) -> tuple[str, str | None]:
    """Plan s. 10: PASS gdy e_hi ≤ limit; FAIL gdy e_lo > limit; inaczej BLOCKED (przedział przecina limit)."""
    for x in (e_lo, e_hi):
        if x is None or not isinstance(x, (int, float)) or not math.isfinite(x):
            return "BLOCKED", "E_BRAK_U95"
    if e_hi < e_lo or e_hi < 0:
        return "BLOCKED", "E_METRYKA"
    if e_hi <= limit_pp:
        return "PASS", None
    if e_lo > limit_pp:
        return "FAIL", None
    return "BLOCKED", "E_PRZEDZIAL"


# ---------------------------------------------------------------- klucz
def roznice_klucza(a: dict, b: dict) -> list[str]:
    out = []
    for k in KLUCZ_TEKST:
        if a.get(k) is None or a.get(k) != b.get(k):
            out.append(k)
    for k, tol in KLUCZ_LICZBY.items():
        x, y = a.get(k), b.get(k)
        xs = x if isinstance(x, list) else [x]
        ys = y if isinstance(y, list) else [y]
        if x is None or y is None or len(xs) != len(ys) or any(abs(float(p) - float(q)) > tol for p, q in zip(xs, ys)):
            out.append(k)
    for k, tol in KLUCZ_OPCJA.items():
        x, y = a.get(k), b.get(k)
        if (x is None) != (y is None) or (x is not None and abs(float(x) - float(y)) > tol):
            out.append(k)
    return out


# ---------------------------------------------------------------- dane
def seria(p: Path, naglowek: str = NAGLOWEK) -> tuple[list[float], list[float]]:
    L = Path(p).read_text(encoding="utf-8").splitlines()
    if not L or L[0].strip() != naglowek:
        raise OcenaError("E_SERIA", f"{Path(p).name}: nagłówek ≠ {naglowek}")
    t, v = [], []
    for ln in L[1:]:
        if ln.strip():
            a, b = ln.split(",")
            t.append(float(a))
            v.append(float(b))
    if any(t[i + 1] <= t[i] for i in range(len(t) - 1)):
        raise OcenaError("E_SERIA", f"{Path(p).name}: czas nierosnący")
    return t, v


def odniesienie(t: list[float], p: list[float], t_z: float) -> float:
    """p_abs(t_zapłonu): próbka w chwili zapłonu (tolerancja TOL_T), bez interpolacji."""
    i0 = [i for i, x in enumerate(t) if abs(x - t_z) <= TOL_T]
    if len(i0) != 1:
        raise OcenaError("E_ODNIESIENIE", f"brak próbki w chwili zapłonu t = {t_z} s")
    return p[i0[0]]


def pokrycie(t: list[float], a: float, b: float) -> None:
    """Bez ekstrapolacji: seria musi pokrywać całe okno [a; b]."""
    if not t or t[0] > a + TOL_T or t[-1] < b - TOL_T:
        raise OcenaError("E_POKRYCIE", f"seria [{t[0] if t else None}; {t[-1] if t else None}] s nie pokrywa okna [{a:.9g}; {b:.9g}] s "
                                       "(bez ekstrapolacji)")


def pik_dp(t: list[float], p: list[float], t_z: float, okno: list[float], p0: float | None = None) -> float:
    """Maksimum Δp = p − p0 w węzłach okna; p0 domyślnie p_abs(t_zapłonu), dla serii już będącej Δp (typ względny) 0."""
    p0 = odniesienie(t, p, t_z) if p0 is None else p0
    a, b = t_z + okno[0], t_z + okno[1]
    pokrycie(t, a, b)
    dp = [v - p0 for x, v in zip(t, p) if a - TOL_T <= x <= b + TOL_T]
    if not dp:
        raise OcenaError("E_ODNIESIENIE", "brak próbek w oknie")
    return max(dp)


def _interp(t: list[float], v: list[float], x: float) -> float:
    """Interpolacja liniowa (wywoływana tylko wewnątrz pokrycia; na brzegu ±TOL_T wartość brzegowa)."""
    j = bisect.bisect_left(t, x)
    if j < len(t) and t[j] == x:
        return v[j]
    if j == 0:
        return v[0]
    if j == len(t):
        return v[-1]
    return v[j - 1] + (v[j] - v[j - 1]) * (x - t[j - 1]) / (t[j] - t[j - 1])


def okno_dp(t: list[float], p: list[float], t_z: float, okno: list[float], p0: float | None = None) -> tuple[list[float], list[float]]:
    """Interpolant Δp w oknie: próbki w [a; b] i granice okna z interpolacji liniowej (gdy nie są próbkami)."""
    p0 = odniesienie(t, p, t_z) if p0 is None else p0
    a, b = t_z + okno[0], t_z + okno[1]
    pokrycie(t, a, b)
    w = [(x, v - p0) for x, v in zip(t, p) if a - TOL_T <= x <= b + TOL_T]
    if not w or w[0][0] > a + TOL_T:
        w.insert(0, (a, _interp(t, p, a) - p0))
    if w[-1][0] < b - TOL_T:
        w.append((b, _interp(t, p, b) - p0))
    return [x for x, _ in w], [y for _, y in w]


def impuls_dp(tw: list[float], dw: list[float]) -> float:
    """∫max(Δp, 0)dt [Pa·s] interpolantu liniowego; na odcinku ze zmianą znaku zero wyznaczone liniowo (dokładnie)."""
    s = 0.0
    for i in range(len(tw) - 1):
        h, y0, y1 = tw[i + 1] - tw[i], dw[i], dw[i + 1]
        if y0 >= 0 and y1 >= 0:
            s += 0.5 * h * (y0 + y1)
        elif y0 > 0 > y1:
            s += 0.5 * y0 * (h * y0 / (y0 - y1))
        elif y1 > 0 > y0:
            s += 0.5 * y1 * (h * y1 / (y1 - y0))
    return s


def rmse_okna(tp: list[float], dp_: list[float], tr: list[float], dr: list[float], T: float) -> float:
    """RMSE ważone czasem: √((1/T)∫(Δp_pred − Δp_ref)²dt) na sumie siatek; d liniowe na odcinku → ∫d² = h(d₀² + d₀d₁ + d₁²)/3.
    Bez dopasowania piku i przesunięcia czasu (T33)."""
    tu = sorted(set(tp) | set(tr))
    d = [_interp(tp, dp_, x) - _interp(tr, dr, x) for x in tu]
    s = 0.0
    for i in range(len(tu) - 1):
        s += (tu[i + 1] - tu[i]) * (d[i] * d[i] + d[i] * d[i + 1] + d[i + 1] * d[i + 1]) / 3.0
    return math.sqrt(s / T)


def wartosci(metryka: str, tp, pp_, tr, pr_, t_z: float, okno: list[float], p0: float | None = None) -> tuple:
    """(wartość prognozy, wartość referencji, mianownik, błąd bezwzględny) w Pa, Pa·s albo Pa (RMSE). p0: jak pik_dp."""
    if metryka == "pik_dp":
        pp, pr = pik_dp(tp, pp_, t_z, okno, p0), pik_dp(tr, pr_, t_z, okno, p0)
        return pp, pr, abs(pr), pp - pr
    Pw, Rw = okno_dp(tp, pp_, t_z, okno, p0), okno_dp(tr, pr_, t_z, okno, p0)
    if metryka == "impuls_dp":
        ip, ir = impuls_dp(*Pw), impuls_dp(*Rw)
        return ip, ir, abs(ir), ip - ir
    if metryka == "nrmse":
        z = max(Rw[1]) - min(Rw[1])
        return None, z, z, rmse_okna(*Pw, *Rw, okno[1] - okno[0])
    raise OcenaError("E_METRYKA", f"nieznana metryka {metryka!r}")


def seria_wzgl(p: Path) -> tuple[list[float], list[float], bool]:
    """Seria czujnika przy typie wzgledne_p_ref: (t, p, czy_p_rel). Nagłówek p_rel: odczyt względny; inaczej wymagany p_abs (E_SERIA)."""
    L = Path(p).read_text(encoding="utf-8").split("\n", 1)
    if L[0].strip() == NAGLOWEK_REL:
        return (*seria(p, NAGLOWEK_REL), True)
    return (*seria(p), False)


def dp_wzgledne(t: list[float], v: list[float], rel: bool, pref, a: float, b: float) -> tuple[list[float], list[float]]:
    """K11.4: Δp(t) = p(t) − p_ref(t) [Pa]. Seria p_rel jest już Δp (odejmowanie wykonał czujnik). Seria p_abs: różnica interpolantów
    liniowych p i p_ref na sumie siatek obu serii w ich wspólnym zakresie (węzły p_ref między próbkami p zostają). Bez ekstrapolacji:
    seria i p_ref muszą pokrywać okno [a; b] (E_POKRYCIE, E_POKRYCIE_PREF); p_ref potrzebne, a nieobecne → E_BRAK_PREF."""
    pokrycie(t, a, b)
    if rel:
        return t, v
    if pref is None:
        raise OcenaError("E_BRAK_PREF", "seria p_abs przy typie wzgledne_p_ref, a karta referencji nie podaje serii p_ref(t) (plik_p_ref)")
    tr, vr = pref
    if not tr or tr[0] > a + TOL_T or tr[-1] < b - TOL_T:
        raise OcenaError("E_POKRYCIE_PREF", f"p_ref(t) [{tr[0] if tr else None}; {tr[-1] if tr else None}] s nie pokrywa okna "
                                            f"[{a:.9g}; {b:.9g}] s (bez ekstrapolacji)")
    lo, hi = max(t[0], tr[0]), min(t[-1], tr[-1])
    tu = sorted({x for x in t + tr if lo <= x <= hi})
    return tu, [_interp(t, v, x) - _interp(tr, vr, x) for x in tu]


def przekroczenie(t: list[float], th: list[float], t_z: float, okno: list[float], prog_rad: float) -> tuple[float, float]:
    """T23: pierwsza chwila dojścia interpolantu liniowego θ do progu od dołu w oknie (granice z interpolacji, bez ekstrapolacji)
    i lokalny okres próbek h (odcinek z pierwszą próbką t_j ≥ t_otw − TOL_T). Zwraca (t_otw [s, czas bezwzględny], h [s])."""
    a, b = t_z + okno[0], t_z + okno[1]
    pokrycie(t, a, b)                                      # T23: bez ekstrapolacji (wybór 5)
    w = [(a, _interp(t, th, a))] + [(x, v) for x, v in zip(t, th) if a + TOL_T < x < b - TOL_T] + [(b, _interp(t, th, b))]
    if w[0][1] >= prog_rad:
        raise OcenaError("E_STAN_POCZATKOWY", f"θ(początek okna) = {w[0][1]:.6g} rad ≥ próg {prog_rad:.6g} rad: brak pierwszego przekroczenia")
    tc = None
    for (x0, y0), (x1, y1) in zip(w, w[1:]):
        if y1 >= prog_rad:
            tc = x0 + (prog_rad - y0) * (x1 - x0) / (y1 - y0)
            break
    if tc is None:
        raise OcenaError("E_BRAK_PRZEKROCZENIA", f"θ nie osiąga progu {prog_rad:.6g} rad w oknie [{a:.9g}; {b:.9g}] s")
    j = min(max(bisect.bisect_left(t, tc - TOL_T), 1), len(t) - 1)
    return tc, t[j] - t[j - 1]


def sprawdz_prognoze(d: Path) -> dict:
    """Zamrożenie: hash_freeze, skrót prognoza.json, skróty serii. Zwraca {ok, problemy, prognoza, freeze}."""
    d = Path(d)
    prob = []
    try:
        fr = json.loads((d / "freeze.json").read_text(encoding="utf-8"))
        prog_b = (d / fr["prognoza"]).read_bytes()
        prog = json.loads(prog_b.decode("utf-8"))
    except (OSError, KeyError, ValueError) as e:
        return {"ok": False, "problemy": [f"brak lub błędny pakiet prognozy: {e}"], "prognoza": None, "freeze": None}
    body = {k: v for k, v in fr.items() if k != "hash_freeze"}
    if sha_bytes(kanon(body)) != fr.get("hash_freeze"):
        prob.append("hash_freeze niezgodny z treścią freeze.json")
    if sha_bytes(prog_b) != fr.get("sha256_prognozy"):
        prob.append("skrót prognoza.json ≠ freeze")
    for o in prog.get("obserwacje", []):
        f = d / o["plik"]
        s = sha_file(f) if f.is_file() else None
        if s is None or s != o.get("sha256") or s != fr.get("pliki", {}).get(o["plik"]):
            prob.append(f"seria {o['plik']}: skrót ≠ zamrożony")
    return {"ok": not prob, "problemy": prob, "prognoza": prog, "freeze": fr}


def wczytaj_referencje(m: Path) -> list[dict]:
    out = []
    for p in sorted(Path(m).glob("*.json")):
        k = json.loads(p.read_text(encoding="utf-8"))
        s = Path(m) / k["plik"]
        k["_karta"] = p.name
        k["_sha256_karty"] = sha_file(p)
        k["_sha256_serii"] = sha_file(s) if s.is_file() else None
        k["_naruszona"] = k["_sha256_serii"] is None or k["_sha256_serii"] != k.get("sha256")
        k["_sha256_p_ref"] = None
        if k.get("plik_p_ref") is not None:                              # K11.4: osobna seria p_ref(t) ze skrótem w karcie
            sp = Path(m) / k["plik_p_ref"]
            k["_sha256_p_ref"] = sha_file(sp) if sp.is_file() else None
            k["_naruszona"] = k["_naruszona"] or k["_sha256_p_ref"] is None or k["_sha256_p_ref"] != k.get("sha256_p_ref")
        if isinstance(k.get("metryki"), dict):                          # karta v2: {metryka: {U95_pp, skala_min}}
            k["_metryki"] = k["metryki"]
        else:                                                          # karta v1 (K11.1): jedna metryka, skala w Pa
            m1 = {"skala_min": k.get("skala_min_Pa")}
            if "U95_pp" in k:
                m1["U95_pp"] = k["U95_pp"]
            k["_metryki"] = {k.get("metryka"): m1}
        out.append(k)
    return out


# ---------------------------------------------------------------- zapis
def straznik_zapisu(wyj: Path) -> Path:
    w = Path(wyj).resolve()
    root = ROOT.resolve()
    if w.is_relative_to(root) and not w.is_relative_to(root / "runs"):
        raise OcenaError("E_ZAPIS", f"katalog wyjścia w środowisku rozwoju: {w.relative_to(root).as_posix()}")
    if w.exists():
        raise OcenaError("E_ZAPIS", f"katalog wyjścia już istnieje: {w.name}")
    return w


# ---------------------------------------------------------------- ocena
def _rekord(nr, o, et, fr_hash, sha_pred, metryka="pik_dp") -> dict:
    return {"nr": nr, "obs_id": o["obs_id"], "klucz": o["klucz"], "etykieta": et, "polaczenie": False, "ref_id": None,
            "karta_ref": None, "sha256_karty_ref": None, "sha256_serii_ref": None, "plik_prognozy": o["plik"],
            "sha256_serii_prognozy": sha_pred, "hash_freeze": fr_hash, "metryka": metryka, "pik_pred_Pa": None,
            "pik_ref_Pa": None, "wart_pred": None, "wart_ref": None, "mianownik": None, "blad_bezwzgl": None,
            "jednostka_bezwzgl": JEDNOSTKA_BLEDU.get(metryka), "e_pp": None, "U95_pp": None, "przedzial_pp": None, "limit_pp": None,
            "e_ms": None, "U95_ms": None, "przedzial_ms": None, "limit_ms": None, "okres_pred_ms": None, "okres_ref_ms": None,
            "prog_kata_deg": None, "definicja_ruchu": None, "plik_p_ref": None, "sha256_serii_p_ref": None, "definicja_dp": None,
            "werdykt": "BLOCKED", "kod": None, "powod": None, "diagnoza": [], "regula": REGULA}


def _porownaj_t23(r: dict, o: dict, ref: dict, prog_dir: Path, mag: Path) -> None:
    """T23: e = |Δt_otw| [ms] wobec max(2 ms, 2 lokalne okresy próbek), reguła U₉₅ w ms (raporty/K11_3_specyfikacja.md, wybory 1–7)."""
    kl = o["klucz"]
    r["definicja_ruchu"] = ref.get("definicja_ruchu")
    mk = ref["_metryki"].get("t_otw")
    if not isinstance(mk, dict):
        r.update(kod="E_BRAK_METRYKI", powod=f"karta {ref['_karta']} nie podaje metryki t_otw (U95_ms)")
        return
    prog = kl.get("prog_kata_deg")
    if not isinstance(prog, (int, float)) or not math.isfinite(prog) or prog <= 0:
        r.update(kod="E_PROG_KATA", powod="brak zadanego progu kąta prog_kata_deg w kluczu obserwacji (bez wartości domyślnej)")
        return
    prog_rad = math.radians(prog)
    r["prog_kata_deg"] = prog
    t_z, wyn, bledy = kl["t_zaplonu_s"], {}, []
    for strona, sc in (("prognoza", prog_dir / o["plik"]), ("referencja", mag / ref["plik"])):
        try:
            wyn[strona] = przekroczenie(*seria(sc, NAGLOWEK_KATA), t_z, kl["okno_s"], prog_rad)
        except OcenaError as e:
            bledy.append((strona, e))
    if "prognoza" in wyn:
        r.update(wart_pred=wyn["prognoza"][0] - t_z, okres_pred_ms=wyn["prognoza"][1] * 1e3)
    if "referencja" in wyn:
        r.update(wart_ref=wyn["referencja"][0] - t_z, okres_ref_ms=wyn["referencja"][1] * 1e3)
    if bledy:
        r.update(kod=bledy[0][1].kod, powod="; ".join(f"{s}: {e}" for s, e in bledy))
        return
    (tp, hp), (tr, hr) = wyn["prognoza"], wyn["referencja"]
    dt_s = tp - tr
    lim = max(T23_MIN_MS, T23_OKRESY * max(hp, hr) * 1e3)
    e = abs(dt_s) * 1e3
    r.update(blad_bezwzgl=dt_s, e_ms=e, limit_ms=lim)
    U = mk.get("U95_ms")
    try:
        lo, hi = przedzial(e, U)
    except OcenaError as x:
        r.update(kod=x.kod, powod=str(x))
        return
    w, kod = decyzja(lo, hi, lim)
    r.update(U95_ms=U, przedzial_ms=[lo, hi], werdykt=w, kod=kod,
             powod={"PASS": f"e + U95 = {hi:.6g} ≤ {lim:g} ms", "FAIL": f"e − U95 = {lo:.6g} > {lim:g} ms"}.get(
                 w, f"przedział [{lo:.6g}; {hi:.6g}] ms przecina limit {lim:g} ms" if kod == "E_PRZEDZIAL" else kod))


def _porownaj(r: dict, o: dict, ref: dict, prog_dir: Path, mag: Path, metryka: str = "pik_dp") -> None:
    r.update(polaczenie=True, ref_id=ref["ref_id"], karta_ref=ref["_karta"], sha256_karty_ref=ref["_sha256_karty"],
             sha256_serii_ref=ref["_sha256_serii"], metryka=metryka)
    r.update(plik_p_ref=ref.get("plik_p_ref"), sha256_serii_p_ref=ref["_sha256_p_ref"])
    if ref["_naruszona"]:
        r.update(kod="E_REFERENCJA", powod="seria referencji lub p_ref ≠ skrót w karcie")
        return
    if metryka == "t_otw":
        _porownaj_t23(r, o, ref, prog_dir, mag)
        return
    lim = LIMITY_PP.get((ref["etykieta"], metryka))
    if lim is None:
        r.update(kod="E_METRYKA", powod=f"metryka {metryka!r} bez limitu dla {ref['etykieta']}")
        return
    r["limit_pp"] = lim
    mk = ref["_metryki"].get(metryka)
    if not isinstance(mk, dict):
        r.update(kod="E_BRAK_METRYKI", powod=f"karta {ref['_karta']} nie podaje metryki {metryka} (U95, skala): T22 wymaga każdej osobno")
        return
    kl = o["klucz"]
    typ = kl.get("typ_cisnienia")
    if typ not in TYPY_DP:
        r.update(kod="E_TYP_CISNIENIA", powod=f"typ ciśnienia {typ!r} bez definicji Δp w M18 (znane: {', '.join(TYPY_DP)}); "
                                               "bez definicji domyślnej")
        return
    try:
        if typ == "wzgledne_p_ref":
            a, b = kl["t_zaplonu_s"] + kl["okno_s"][0], kl["t_zaplonu_s"] + kl["okno_s"][1]
            pp_plik = mag / ref["plik_p_ref"] if ref.get("plik_p_ref") else None
            S, dfn = [], {}
            for strona, sc in (("prognoza", prog_dir / o["plik"]), ("referencja", mag / ref["plik"])):
                t, v, rel = seria_wzgl(sc)
                pref = None if rel or pp_plik is None else seria(pp_plik, NAGLOWEK_PREF)
                S += dp_wzgledne(t, v, rel, pref, a, b)
                dfn[strona] = "p_rel" if rel else "p_abs − p_ref(t)"
            r["definicja_dp"] = dfn
            wp, wr, mian, bl = wartosci(metryka, *S, kl["t_zaplonu_s"], kl["okno_s"], 0.0)
        else:
            r["definicja_dp"] = {"prognoza": TYPY_DP[typ], "referencja": TYPY_DP[typ]}
            wp, wr, mian, bl = wartosci(metryka, *seria(prog_dir / o["plik"]), *seria(mag / ref["plik"]), kl["t_zaplonu_s"], kl["okno_s"])
    except OcenaError as e:
        r.update(kod=e.kod, powod=str(e))
        return
    r.update(wart_pred=wp, wart_ref=wr, mianownik=mian, blad_bezwzgl=bl)
    if metryka == "pik_dp":
        r.update(pik_pred_Pa=wp, pik_ref_Pa=wr)
    skala = mk.get("skala_min")
    if skala is None or not mian > skala:
        r.update(kod="E_SKALA", powod=f"mianownik {metryka} = {mian:.6g} ≤ skala_min {skala!r}: metryka nierozstrzygalna")
        return
    e = abs(bl) / mian * 100.0
    U = mk.get("U95_pp")
    r.update(e_pp=e, U95_pp=U)
    try:
        lo, hi = przedzial(e, U)
    except OcenaError as x:
        r.update(kod=x.kod, powod=str(x))
        return
    w, kod = decyzja(lo, hi, lim)
    r.update(przedzial_pp=[lo, hi], werdykt=w, kod=kod,
             powod={"PASS": f"e + U95 = {hi:.6g} ≤ {lim:g}", "FAIL": f"e − U95 = {lo:.6g} > {lim:g}"}.get(
                 w, f"przedział [{lo:.6g}; {hi:.6g}] przecina limit {lim:g}" if kod == "E_PRZEDZIAL" else kod))


POLA_METRYKI = ("werdykt", "kod", "e_pp", "U95_pp", "przedzial_pp", "limit_pp", "wart_pred", "wart_ref", "mianownik", "blad_bezwzgl",
                "jednostka_bezwzgl", "e_ms", "U95_ms", "przedzial_ms", "limit_ms", "okres_pred_ms", "okres_ref_ms")
POLA_JEDNEJ = ("e_pp", "U95_pp", "przedzial_pp", "limit_pp", "e_ms", "U95_ms", "przedzial_ms", "limit_ms")


def laczny(rows: list[dict]) -> dict:
    """Werdykt łączny (obserwacja, etykieta): FAIL gdy któraś metryka FAIL; PASS gdy wszystkie PASS; inaczej BLOCKED z kodami metryk."""
    ws = [r["werdykt"] for r in rows]
    w = "FAIL" if "FAIL" in ws else "PASS" if ws and all(x == "PASS" for x in ws) else "BLOCKED"
    kod = None
    if w == "BLOCKED":
        kod = "+".join(sorted({str(r["kod"]) for r in rows if r["werdykt"] == "BLOCKED"})) or "E_BRAK_METRYKI"
    d ={"werdykt": w, "kod": kod, "ref_id": rows[0]["ref_id"] if rows else None,
         "metryki": {r["metryka"]: {k: r[k] for k in POLA_METRYKI} for r in rows}}
    jedna = rows[0] if len(rows) == 1 else None                       # kształt K11.1 (jedna metryka)
    d.update({k: (jedna[k] if jedna else None) for k in POLA_JEDNEJ})
    return d


def stosowalna(m: str, o: dict) -> bool:
    """Metryka dotyczy wielkości obserwacji (metryka spoza słownika: bez filtra, kończy się E_METRYKA)."""
    return WIELKOSC_METRYKI.get(m, o["klucz"].get("wielkosc")) == o["klucz"].get("wielkosc")


def ocen(prognoza: Path, magazyn: Path, wyjscie: Path, metryki: dict | None = None) -> dict:
    """Ocena zamrożonej prognozy wobec magazynu referencji. Zapis: <wyjscie>/rejestr_porownan.jsonl, tabela.json.
    metryki: {etykieta: (metryka, …)}; domyślnie METRYKI_K11_1 (sam pik), dla T22 METRYKI_T22."""
    out = straznik_zapisu(wyjscie)
    metryki = dict(metryki or METRYKI_K11_1)
    prognoza, magazyn = Path(prognoza), Path(magazyn)
    spr = sprawdz_prognoze(prognoza)
    refs = wczytaj_referencje(magazyn)
    kod_sha = sha_file(Path(__file__))
    prog = spr["prognoza"] or {"obserwacje": []}
    fr_hash = (spr["freeze"] or {}).get("hash_freeze")
    rek, nr = [], 0
    for o in prog["obserwacje"]:
        f = prognoza / o["plik"]
        sp = sha_file(f) if f.is_file() else None
        for et in ETYKIETY:
            for m in metryki.get(et, ()):
                if not stosowalna(m, o):                                 # T22 tylko p, T23 tylko theta (osobne statusy)
                    continue
                nr += 1
                r = _rekord(nr, o, et, fr_hash, sp, m)
                rek.append(r)
                if not spr["ok"]:
                    r.update(kod="E_PROGNOZA", powod="prognoza niezamrożona lub zmieniona: " + "; ".join(spr["problemy"]))
                    continue
                zg = [x for x in refs if x["etykieta"] == et and not roznice_klucza(o["klucz"], x["klucz"])]
                if len(zg) == 1:
                    _porownaj(r, o, zg[0], prognoza, magazyn, m)
                    continue
                if len(zg) > 1:
                    r.update(kod="E_NIEJEDNOZNACZNA", powod="więcej niż jedna zgodna referencja: " + ", ".join(x["ref_id"] for x in zg))
                    continue
                blisko = [(x["ref_id"], roznice_klucza(o["klucz"], x["klucz"])) for x in refs if x["etykieta"] == et]
                blisko = [(i, d) for i, d in blisko if len(d) == 1]
                r["diagnoza"] = [{"ref_id": i, "pola": d} for i, d in blisko]
                if blisko:
                    r.update(kod="E_NIEZGODNA_OBSERWACJA",
                             powod="brak zgodnej obserwacji; najbliższe: " + "; ".join(f"{i} ({', '.join(d)})" for i, d in blisko))
                elif et == "EXP" and any(x["etykieta"] == "NUM" and not roznice_klucza(o["klucz"], x["klucz"]) for x in refs):
                    r.update(kod="E_ZAMIENNIK", powod="dostępna tylko referencja NUM; NUM nie zastępuje EXP")
                else:
                    r.update(kod="E_BRAK_REFERENCJI", powod=f"brak referencji {et} dla tej obserwacji")
    out.mkdir(parents=True)
    with open(out / "rejestr_porownan.jsonl", "a", encoding="utf-8", newline="\n") as f:
        for r in rek:
            f.write(json.dumps({**r, "kod_sha256": kod_sha}, ensure_ascii=False) + "\n")
    tab = {o["obs_id"]: {et: laczny([r for r in rek if r["obs_id"] == o["obs_id"] and r["etykieta"] == et])
                         for et in ETYKIETY if any(stosowalna(m, o) for m in metryki.get(et, ()))} for o in prog["obserwacje"]}
    wyn = {"regula": REGULA, "metryki": {k: list(v) for k, v in metryki.items()},
           "limity_pp": {f"{a}/{b}": v for (a, b), v in LIMITY_PP.items()}, "prognoza_ok": spr["ok"],
           "limit_t23": {"min_ms": T23_MIN_MS, "okresy": T23_OKRESY, "U95": "ms z karty"},
           "prognoza_problemy": spr["problemy"], "hash_freeze": fr_hash, "kod_sha256": kod_sha, "tabela": tab,
           "referencje": [{"ref_id": x["ref_id"], "etykieta": x["etykieta"], "karta": x["_karta"], "naruszona": x["_naruszona"]}
                          for x in refs],
           "liczba_porownan": len(rek), "polaczone": sum(r["polaczenie"] for r in rek)}
    with open(out / "tabela.json", "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(wyn, indent=2, ensure_ascii=False) + "\n")
    return wyn | {"rekordy": rek}
