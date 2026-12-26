"""M11 Pressure Relief Model — ruch klapy na zawiasie, pole geometryczne otwarcia i praca (K10.1; plan s. 4, F07).

Kryteria: raporty/K10_1_specyfikacja.md. Równanie Jθ″ = Mₚ (tarcie, sprężyna i ciężar = 0 w K10.1, inaczej E_ZAKRES).
Krok trapezów: M̄ = ½(Mₙ + Mₙ₊₁), ωₙ₊₁ = ωₙ + Δt·M̄/J, θₙ₊₁ = θₙ + ½Δt(ωₙ + ωₙ₊₁), W += M̄·Δθ (dokładny przy stałym M).
Zatrzask: zwolnienie w tₙ, gdy Δpₙ ≥ próg (różnica stron panelu, Pa). Ogranicznik θ_max: obcięcie, ω = 0, zdarzenie „kontakt” raz.
A_geo(θ) = min(2bL·sin(θ/2) + L²·sin θ, bL) — funkcja geometrii, bez Cd (Cd należy do prawa portu M12).
Stan jest niezmienny; krok nic nie zapisuje — zapis należy do przyjęcia kroku (M12 / bieg_zawiasu).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

MODEL = {"id": "M11-zawias-trapez", "wersja": "1", "rownanie": "J·θ″ = Mₚ (tarcie, sprężyna, ciężar = 0)",
         "A_geo": "min(2·b·L·sin(θ/2) + L²·sin θ, b·L)", "moment": "Mₚ = (p_a − p_b)·A_panelu·r_c, p absolutne obu stron"}


class ZawiasError(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


@dataclass(frozen=True)
class Karta:
    J_kgm2: float
    b_m: float
    L_m: float
    A_panelu_m2: float
    r_c_m: float
    prog_Pa: float
    theta_max_rad: float
    zwolniony_na_starcie: bool
    zrodlo: str = ""

    @property
    def A_max_m2(self) -> float:
        return self.b_m * self.L_m

    @property
    def c_m3(self) -> float:
        return self.A_panelu_m2 * self.r_c_m


@dataclass(frozen=True)
class Stan:
    t: float
    theta: float
    omega: float
    W: float
    zwolniony: bool
    kontakt: bool


def _liczba(d: dict, k: str, dodatnia: bool = True) -> float:
    v = d.get(k)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or (dodatnia and v <= 0):
        raise ZawiasError("E_ZAWIAS", f"{k} = {v!r} — wymagana skończona liczba{' > 0' if dodatnia else ''}")
    return float(v)


def karta_z_dict(d: dict, zrodlo: str = "") -> Karta:
    """Kontrola karty zawiasu przed startem (E_ZAWIAS, E_ODNIESIENIE, E_ZAKRES)."""
    if "Cd" in d or "Cd_A" in d:
        raise ZawiasError("E_ZAWIAS", "karta zawiasu zawiera Cd — współczynnik wypływu należy do prawa portu M12 (stosowany raz)")
    J, b, L, Ap, rc, tmax = (_liczba(d, k) for k in ("J_kgm2", "b_m", "L_m", "A_panelu_m2", "r_c_m", "theta_max_rad"))
    if abs(Ap - b * L) > 1e-12 * b * L:
        raise ZawiasError("E_ZAWIAS", f"A_panelu = {Ap} m² ≠ b·L = {b * L} m²")
    if abs(rc - L / 2) > 1e-12 * L:
        raise ZawiasError("E_ZAWIAS", f"r_c = {rc} m ≠ L/2 = {L / 2} m (środek nacisku przy równomiernym Δp)")
    if tmax > math.pi / 2:
        raise ZawiasError("E_ZAWIAS", f"theta_max = {tmax} rad > π/2")
    pr = d.get("prog")
    if not isinstance(pr, dict):
        raise ZawiasError("E_ZAWIAS", f"prog = {pr!r} — wymagane {{wartosc, jednostka, odniesienie}}")
    if pr.get("jednostka") != "Pa":
        raise ZawiasError("E_ZAWIAS", f"jednostka progu {pr.get('jednostka')!r} — wymagane 'Pa'")
    if pr.get("odniesienie") != "roznica_stron":
        raise ZawiasError("E_ODNIESIENIE", f"odniesienie progu {pr.get('odniesienie')!r} — wymagane 'roznica_stron' (Δp po obu stronach panelu)")
    prog = _liczba(pr, "wartosc", dodatnia=False)
    if prog < 0:
        raise ZawiasError("E_ZAWIAS", f"próg {prog} Pa < 0")
    for k in ("theta0_rad", "omega0_rad_s"):
        if _liczba(d, k, dodatnia=False) != 0.0:
            raise ZawiasError("E_ZAKRES", f"{k} ≠ 0 — K10.1 startuje z θ₀ = ω₀ = 0")
    for k in ("tarcie_Nm", "sprezyna_Nm_rad", "ciezar_Nm"):
        if _liczba(d, k, dodatnia=False) != 0.0:
            raise ZawiasError("E_ZAKRES", f"{k} = {d[k]} ≠ 0 — tarcie, sprężyna i ciężar poza zakresem K10.1")
    zw = d.get("zwolniony_na_starcie")
    if not isinstance(zw, bool):
        raise ZawiasError("E_ZAWIAS", f"zwolniony_na_starcie = {zw!r} — wymagane true/false")
    return Karta(J, b, L, Ap, rc, prog, tmax, zw, zrodlo)


def karta_z_pliku(path: Path) -> Karta:
    path = Path(path)
    return karta_z_dict(json.loads(path.read_text(encoding="utf-8")), path.name)


def stan_poczatkowy(k: Karta, t0: float = 0.0) -> Stan:
    return Stan(t0, 0.0, 0.0, 0.0, k.zwolniony_na_starcie, False)


def A_geo(theta: float, k: Karta) -> float:
    """Pole geometryczne otwarcia [m²]: kurtyna krawędzi swobodnej + dwa trójkąty boczne, ograniczone ramą b·L. Bez Cd."""
    b, L = k.b_m, k.L_m
    return min(2.0 * b * L * math.sin(theta / 2.0) + L * L * math.sin(theta), b * L)


def moment_nacisku(strona_a: dict, strona_b: dict, k: Karta) -> dict:
    """Mₚ z różnicy ciśnień po obu stronach panelu. Strony: {p_Pa, typ}; oba typy 'absolutne' (inaczej E_ODNIESIENIE)."""
    for n, s in (("a", strona_a), ("b", strona_b)):
        if s.get("typ") != "absolutne":
            raise ZawiasError("E_ODNIESIENIE", f"strona {n}: typ ciśnienia {s.get('typ')!r} — moment wymaga p absolutnego obu stron")
    dp = float(strona_a["p_Pa"]) - float(strona_b["p_Pa"])
    return {"dp_Pa": dp, "M_Nm": dp * k.c_m3}


def krok(s: Stan, M_n: float, M_n1: float, dp_n: float, dt: float, k: Karta) -> tuple[Stan, list]:
    """Jeden krok [s.t, s.t + dt]. Zwraca (stan kandydata, zdarzenia [(nazwa, t)]). Nic nie zapisuje."""
    zd = []
    zw = s.zwolniony
    if not zw and dp_n >= k.prog_Pa:
        zw = True
        zd.append(("zwolnienie", s.t))
    t1 = s.t + dt
    if not zw:
        return Stan(t1, s.theta, s.omega, s.W, False, s.kontakt), zd
    Mb = 0.5 * (M_n + M_n1)
    if s.kontakt and Mb >= 0.0:                                   # docisk do ogranicznika
        return Stan(t1, k.theta_max_rad, 0.0, s.W, True, True), zd
    if s.theta == 0.0 and s.omega == 0.0 and Mb <= 0.0:           # oparcie na ramie
        return Stan(t1, 0.0, 0.0, s.W, True, False), zd
    om1 = s.omega + dt * Mb / k.J_kgm2
    th1 = s.theta + 0.5 * dt * (s.omega + om1)
    kontakt = False
    if th1 >= k.theta_max_rad:
        th1, om1, kontakt = k.theta_max_rad, 0.0, True
        if not s.kontakt:
            zd.append(("kontakt", t1))
    elif th1 <= 0.0:
        th1, om1 = 0.0, 0.0
        zd.append(("oparcie", t1))
    return Stan(t1, th1, om1, s.W + Mb * (th1 - s.theta), True, kontakt), zd


def bieg_zawiasu(k: Karta, M_fn, dp_fn, dt: float, n: int, wymus: frozenset = frozenset(), t0: float = 0.0) -> dict:
    """M11 sam (moment zadany): n kroków; rejestr przyjętych kroków (θ, ω, A_geo, W, zdarzenia).
    wymus: numery kroków (1…n), w których kandydat zostaje odrzucony i krok liczony od nowa z ostatniego stanu przyjętego."""
    s = stan_poczatkowy(k, t0)
    rejestr = [{"krok": 0, "t_s": t0, "theta_rad": 0.0, "omega_rad_s": 0.0, "A_geo_m2": A_geo(0.0, k), "praca_J": 0.0,
                "zwolniony": s.zwolniony, "kontakt": False, "zdarzenia": "", "ponowienia": 0}]
    odrzucone = []
    for i in range(1, n + 1):
        ta, tb = t0 + (i - 1) * dt, t0 + i * dt
        Mn, Mn1, dpn = M_fn(ta), M_fn(tb), dp_fn(ta)
        kand, zd = krok(s, Mn, Mn1, dpn, dt, k)
        pon = 0
        if i in wymus:
            odrzucone.append({"krok": i, "kandydat": asdict(kand), "stan_po_cofnieciu": asdict(s)})
            kand, zd = krok(s, Mn, Mn1, dpn, dt, k)
            pon = 1
        s = Stan(tb, kand.theta, kand.omega, kand.W, kand.zwolniony, kand.kontakt)
        rejestr.append({"krok": i, "t_s": tb, "theta_rad": s.theta, "omega_rad_s": s.omega, "A_geo_m2": A_geo(s.theta, k),
                        "praca_J": s.W, "zwolniony": s.zwolniony, "kontakt": s.kontakt,
                        "zdarzenia": ";".join(f"{a}@{b!r}" for a, b in zd), "ponowienia": pon})
    return {"model": dict(MODEL), "karta": asdict(k), "dt_s": dt, "kroki": n, "rejestr": rejestr, "odrzucone": odrzucone}


REJESTR_KOL = ("krok", "t_s", "theta_rad", "omega_rad_s", "A_geo_m2", "praca_J", "zwolniony", "kontakt", "zdarzenia", "ponowienia")


def zapisz_rejestr(rej: list, path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(",".join(REJESTR_KOL) + "\n")
        for r in rej:
            f.write(",".join(repr(float(r[c])) if isinstance(r[c], float) else str(r[c]) for c in REJESTR_KOL) + "\n")


def wczytaj_rejestr(path: Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    head = lines[0].split(",")
    out = []
    for ln in lines[1:]:
        if not ln.strip():
            continue
        v = dict(zip(head, ln.split(",")))
        out.append({"krok": int(v["krok"]), "ponowienia": int(v["ponowienia"]), "zdarzenia": v["zdarzenia"],
                    "zwolniony": v["zwolniony"] == "True", "kontakt": v["kontakt"] == "True",
                    **{c: float(v[c]) for c in ("t_s", "theta_rad", "omega_rad_s", "A_geo_m2", "praca_J")}})
    return out
