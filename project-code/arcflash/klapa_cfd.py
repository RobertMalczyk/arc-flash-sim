"""M12 Coupling (CFD, F07) — klapa M11 w sprzężeniu z OpenFOAM rhoPimpleFoam (K10.2).

Kryteria: raporty/K10_2_specyfikacja.md. Odcinek [tₙ, tₙ₊₁] od stanu przyjętego Sₙ (katalog czasu tₙ + stan zawiasu + praca
oczekująca), iteracja k = 1…MAX_ITER:
  port (M12: tabela ṁ liniowa ṁ(Sₙ, Aₙ) → ṁ(koniec kandydata k−1, A^(k−1)), prawo ze średnich statycznych p̄ komór, relaksacja Aitkena na ṁ końca, Cd raz, A = A_geo bez Cd)
  → gaz (OpenFOAM od tₙ; wejścia równe próbie k−1 → wynik bez solvera) → Δp panelu z p̄ płatów → M11 krok → A^k → reszty.
Brak zbieżności → powrót do Sₙ i dwa półkroki (≤ MAX_POLOWIEN poziomów), potem FAIL E_ZBIEZNOSC. Przyjęcie jest jedynym zapisem
(księga, historia, zdarzenia, wejścia odcinka). Praca kroku n (W₁, W₂ z p̄ komór, W₁ − W₂ = W M11) przechodzi do gazu raz, jako
źródło fvOptions odcinka n+1; praca ostatniego kroku zostaje „oczekująca”.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from . import cfd
from . import port as M12
from . import port_cfd
from . import przypadek_pary as PP
from . import sprzezenie as SP
from . import zawias as M11

TOL, MAX_ITER, MAX_POLOWIEN = 1e-3, 10, 3
TOL_MOCY = 1e-9
SPRZEZENIE = {"id": "M12-klapa-CFD", "wersja": "1", "tol_reszt": TOL, "max_iter": MAX_ITER, "max_polowien": MAX_POLOWIEN,
              "reszty": "r_A = |A^k − A^(k−1)|/A_max, r_p = |Δp^k − Δp^(k−1)|/p_skala (Δp panelu z p̄ płatów); start A⁰ = Aₙ, Δp⁰ = Δpₙ",
              "port": "tabela ṁ liniowa: ṁ(Sₙ, Aₙ) → ṁ(koniec kandydata k−1, A^(k−1)); k = 1 jawne (K09.2)",
              "praca": "W kroku n → źródło fvOptions odcinka n+1 (−W₁/Δt w komora_1, +W₂/Δt w komora_2)"}


class KlapaCfdError(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


@dataclass(frozen=True)
class Stan:
    i: int                  # indeks kroku solvera chwili tₙ (t = i·dt)
    chwila: str             # nazwa katalogu czasu tₙ
    st: dict                # stany komór (p_t, T_t, p, ...)
    lok: dict               # stany płatów (p_t, T_t, p) — p̄ płatu = obciążenie panelu
    zawias: M11.Stan
    W_oczek: tuple = (0.0, 0.0)   # (W₁, W₂) przyjętego kroku poprzedniego → źródło następnego odcinka
    nr: int = 0             # liczba przyjętych kroków


@dataclass
class Uklad:
    """Parametry sprzężenia z kart: komory a/b (a pcha klapę do otwarcia), płaty, gaz, Cd (M12), źródło Q̇ w komorze a."""
    a: str
    b: str
    plat_a: str
    plat_b: str
    V: dict
    gamma: float
    R: float
    Cd: float
    A_platu: float
    dt: float
    Q_W: float = 0.0
    Q_od: float = 0.0
    Q_do: float = 0.0
    stan_prawa: str = "statyczne"    # "statyczne": p̄ komór obu stron (uzupełnienie 2); "spietrzenia": p_t dawcy vs p odbiorcy (K09.2)
    relaksacja: bool = True          # Aitken na ṁ końca odcinka (uzupełnienie 2); False = podstawienie (Picard)
    strefa_Q: str | None = None      # K15.3b: strefa źródła ciepła (None → komora a, jak K10.2)

    @property
    def cp(self) -> float:
        return self.gamma * self.R / (self.gamma - 1.0)

    def Q(self, i_od: int, i_do: int) -> float:
        tm = 0.5 * (i_od + i_do) * self.dt
        return self.Q_W if self.Q_od <= tm < self.Q_do else 0.0


def nazwa_czasu(i: int, dt: float, prec: int) -> str:
    return "0" if i == 0 else f"{i * dt:.{prec}g}"


# ---------------------------------------------------------------- wejścia odcinka (M12 → M10 → pliki)
def stan_prawa(s: dict, u: Uklad) -> dict:
    """Stan strony dla prawa portu. „statyczne”: zbiornik o ciśnieniu p̄ komory (energia kinetyczna kołysania gazu nie napędza
    otworu), entalpia z T_t ważonego masą. „spietrzenia”: p_t średnie komory (K09.2)."""
    if u.stan_prawa == "statyczne":
        return {"p_t": s["p"], "T_t": s["T_t"], "p": s["p"]}
    if u.stan_prawa == "spietrzenia":
        return s
    raise KlapaCfdError("E_PARAMETR", f"stan_prawa = {u.stan_prawa!r}")


def _strumien(sa: dict, sb: dict, A: float, u: Uklad) -> dict:
    if A <= 0.0:
        return {"mdot": 0.0, "Hdot": 0.0, "h_t": 0.0, "rezim": "zamkniety", "dawca": None}
    return M12.wydatek_stanow(stan_prawa(sa, u), stan_prawa(sb, u), u.Cd, A, u.gamma, u.R)


def wydatek_konca(st: dict, A: float, u: Uklad) -> float:
    """F: ṁ końca odcinka ze stanu komór i pola A (prawo M12, Cd raz)."""
    return _strumien(st[u.a], st[u.b], A, u)["mdot"]


def _t_in(m: float, st: dict, u: Uklad) -> tuple[float, float]:
    """T dopływu każdego płatu liczone dla niego jako odbiorcy (h_t komory przeciwnej, p statyczne własnej komory)."""
    sa, sb = st[u.a], st[u.b]
    Ta = port_cfd.t_doplywu(m, u.cp * sb["T_t"], sa["p"], u.A_platu, u.gamma, u.R)["T_in"]
    Tb = port_cfd.t_doplywu(m, u.cp * sa["T_t"], sb["p"], u.A_platu, u.gamma, u.R)["T_in"]
    return Ta, Tb


def _tabela(t0: float, t1: float, v0: float, v1: float) -> str:
    return f"(\n({t0!r} {v0!r})\n({t1!r} {v1!r})\n)\n"


def fv_options_odcinka(u: Uklad, Q: float, W1: float, W2: float, dtc: float, V_siatki: dict | None) -> str:
    """Źródła energii odcinka (stałe): Q̇ i −W₁/Δt_c w komorze a, +W₂/Δt_c w komorze b; q̇ᵥ = P/V_karty. Bramka mocy: q̇ᵥ·V_siatki = P
    (V_siatki: objętości stref zmierzone w przypadku) → inaczej E_MOC, przed startem solvera."""
    zr = [("zrodlo_ciepla", u.strefa_Q or u.a, Q), ("praca_klapy_a", u.a, -W1 / dtc), ("praca_klapy_b", u.b, W2 / dtc)]
    txt = cfd._naglowek("dictionary", "fvOptions", "constant") + "// K10.2: źródła stałe w odcinku; q_v = P / V_karty [W/m3]\n"
    for nazwa, strefa, P in zr:
        q = P / u.V[strefa]
        if V_siatki is not None:
            Vs = V_siatki[strefa]
            if not abs(q * Vs - P) <= TOL_MOCY * max(abs(P), 1e-300) and P != 0.0:
                raise KlapaCfdError("E_MOC", f"{nazwa}: q̇ᵥ·V_strefy(przypadek) = {q * Vs!r} W ≠ P = {P!r} W (V_karty {u.V[strefa]!r}, "
                                             f"V_siatki {Vs!r} m3) — solver nie startuje")
        txt += (f"{nazwa}\n{{\n    type            scalarSemiImplicitSource;\n    selectionMode   cellZone;\n    cellZone        {strefa};\n"
                f"    volumeMode      specific;\n    sources\n    {{\n        {cfd.POLE_ENERGII}\n        {{\n"
                f"            explicit    {q!r};\n            implicit    none;\n        }}\n    }}\n}}\n")
    return txt


def wejscia(S: Stan, kon_st: dict, A_n: float, me_we: float, i_od: int, i_do: int, u: Uklad, k_cd: dict, V_siatki: dict | None,
            jednostka: str = port_cfd.JEDNOSTKA) -> tuple[dict, dict]:
    """Pliki odcinka (tabele portu, fvOptions, controlDict) i opis (ṁ_s, ṁ_e, ΔM, ΔH, Q, W zastosowane).
    ṁ_s z prawa M12 w stanie Sₙ i polu Aₙ; me_we = ṁ końca odcinka podane przez iterację (F końca kandydata, po relaksacji);
    kon_st = stan komór końca poprzedniego kandydata (entalpia dawcy na końcu, T dopływu)."""
    dt = u.dt
    n = i_do - i_od
    t0, t1 = i_od * dt, i_do * dt
    ws = _strumien(S.st[u.a], S.st[u.b], A_n, u)
    don = kon_st[u.a] if me_we > 0 else kon_st[u.b]
    we = {"mdot": me_we, "h_t": u.cp * don["T_t"] if me_we != 0.0 else 0.0, "rezim": "iteracja"}
    we["Hdot"] = me_we * we["h_t"]
    ms, me = port_cfd.rekord(ws, jednostka)["mdot"], port_cfd.rekord(we, jednostka)["mdot"]
    Tas, Tbs = _t_in(ms, S.st, u)
    # ṁ_e = 0: brak dopływu na końcu odcinka — T dopływu bez znaczenia, bierzemy stan początku (wejścia iteracji nie zależą wtedy od
    # stanu końca, więc zamknięta klapa daje wejście równe i jeden bieg solvera na odcinek)
    Tae, Tbe = _t_in(me, kon_st, u) if me != 0.0 else _t_in(me, S.st, u)
    Q = u.Q(i_od, i_do)
    W1, W2 = S.W_oczek
    pliki = {f"constant/port/mdot_{u.plat_a}": _tabela(t0, t1, -ms, -me), f"constant/port/mdot_{u.plat_b}": _tabela(t0, t1, ms, me),
             f"constant/port/T_{u.plat_a}": _tabela(t0, t1, Tas, Tae), f"constant/port/T_{u.plat_b}": _tabela(t0, t1, Tbs, Tbe),
             "constant/fvOptions": fv_options_odcinka(u, Q, W1, W2, n * dt, V_siatki),
             "system/controlDict": (k_cd(t1, n) if callable(k_cd) else PP.control_dict(k_cd, t1, n) if k_cd is not None
                                    else f"endTime {t1!r}; kroki {n}\n")}
    # wydatek zrealizowany przez solver: wartości tabeli na końcu każdego kroku solvera (prostokąty, jak K09.2)
    mj = [ms + (me - ms) * j / n for j in range(1, n + 1)]
    Hs, He = ws["Hdot"], we["Hdot"]
    Hj = [Hs + (He - Hs) * j / n for j in range(1, n + 1)]
    opis = {"mdot_s": ms, "mdot_e": me, "Hdot_s": Hs, "Hdot_e": He, "dM_kg": dt * sum(mj), "dH_J": dt * sum(Hj), "Q_J": Q * n * dt,
            "W1_zast_J": W1, "W2_zast_J": W2, "rezim_s": ws["rezim"], "rezim_e": we["rezim"], "T_in": [Tas, Tae, Tbs, Tbe]}
    return pliki, opis


# ---------------------------------------------------------------- pętla M12
class Petla:
    """gaz: obiekt z metodami proba(S, i_do, pliki, opis, etykieta) → {"chwila", "st", "lok", "sha_tn"}, przyjmij(S_stary, S_nowy),
    zachowaj(S) (opcjonalnie). Atrapa gazu (test) może ignorować pliki."""

    def __init__(self, gaz, u: Uklad, karta: M11.Karta, p_skala: float, k_cd: dict | None = None, V_siatki: dict | None = None,
                 wymus: frozenset = frozenset(), jednostka: str = port_cfd.JEDNOSTKA, etykieta: str = ""):
        if not (math.isfinite(p_skala) and p_skala > 0):
            raise KlapaCfdError("E_PARAMETR", f"p_skala = {p_skala!r} — wymagana stała dodatnia")
        self.gaz, self.u, self.k, self.p_skala = gaz, u, karta, p_skala
        self.k_cd, self.V_siatki, self.wymus, self.jednostka, self.etykieta = k_cd, V_siatki, frozenset(wymus), jednostka, etykieta
        self.m_skala = abs(M12.wydatek_stanow({"p_t": 1e5 + p_skala, "T_t": 300.0, "p": 1e5 + p_skala}, {"p_t": 1e5, "T_t": 300.0, "p": 1e5},
                                              u.Cd, karta.A_max_m2, u.gamma, u.R)["mdot"])
        self.ksiega, self.historia, self.iteracje, self.zdarzenia, self.wejscia = [], [], [], [], []
        self._wykonane_ponowienia = set()
        self.biegi_solvera = 0

    def _dp(self, lok: dict) -> tuple[float, float]:
        m = M11.moment_nacisku({"p_Pa": lok[self.u.plat_a]["p"], "typ": "absolutne"}, {"p_Pa": lok[self.u.plat_b]["p"], "typ": "absolutne"},
                               self.k)
        return m["dp_Pa"], m["M_Nm"]

    def _A(self, z: M11.Stan) -> float:
        return M11.A_geo(z.theta, self.k)

    def _log(self, nr, poziom, k, i_od, i_do, status, **kw):
        self.iteracje.append({"nr": nr, "poziom": poziom, "k": k, "i_od": i_od, "i_do": i_do, "t_od": i_od * self.u.dt,
                              "t_do": i_do * self.u.dt, "status": status, **kw})

    def _probuj(self, S: Stan, i_od: int, i_do: int, poziom: int, nr: int):
        u = self.u
        dt = (i_do - i_od) * u.dt
        dpn, Mn = self._dp(S.lok)
        An = self._A(S.zawias)
        A_prev, dp_prev, kon_st = An, dpn, S.st
        x = wydatek_konca(S.st, An, u)                  # k = 1: ṁ końca = ṁ początku (sprzężenie jawne K09.2)
        self._log(nr, poziom, 0, i_od, i_do, "start", A_k=An, dp_k=dpn, r_A=float("nan"), r_p=float("nan"), r_m=float("nan"),
                  theta=S.zawias.theta, omega=S.zawias.omega, W=S.zawias.W, mdot_s=float("nan"), mdot_e=x, mdot_F=float("nan"),
                  omega_rel=float("nan"), sha_tn="")
        pliki_prev, wyn, r_prev, w_prev = None, None, None, 1.0
        for k in range(1, MAX_ITER + 1):
            pliki, opis = wejscia(S, kon_st, An, x, i_od, i_do, u, self.k_cd, self.V_siatki, self.jednostka)
            if pliki == pliki_prev:
                status = "wejscie_rowne"
            else:
                status = "iteracja"
                t0 = time.perf_counter()
                self.biegi_solvera += 1
                try:
                    wyn = self.gaz.proba(S, i_do, pliki, opis, f"{self.etykieta} krok {nr} poziom {poziom} k {k}")
                except KlapaCfdError as e:
                    # awaria solvera w próbie kandydata (uzupełnienie 4): jak brak zbieżności — powrót do tₙ i połowienie
                    if e.kod != "E_SOLVER":
                        raise
                    self._log(nr, poziom, k, i_od, i_do, "awaria_solvera", A_uzyte=A_prev, mdot_s=opis["mdot_s"], mdot_e=x, powod=str(e).translate({44: 59, 10: 32, 13: 32})[:200])
                    return None
                wyn = {**wyn, "czas_s": time.perf_counter() - t0}
            dp, M = self._dp(wyn["lok"])
            z, zd = M11.krok(S.zawias, Mn, M, dpn, dt, self.k)
            Ak = self._A(z)
            f = wydatek_konca(wyn["st"], Ak, u)          # ṁ końca zgodny ze stanem i polem kandydata k
            r = f - x
            rA, rp = abs(Ak - A_prev) / self.k.A_max_m2, abs(dp - dp_prev) / self.p_skala
            # relaksacja Aitkena (sieczna na r(ṁ_e) = F − ṁ_e); ω ∈ [0,05; 1], ω = 1 → podstawienie
            if not u.relaksacja or r_prev is None or r == r_prev:
                w = 1.0
            else:
                w = min(1.0, max(0.05, -w_prev * r_prev / (r - r_prev)))
            self._log(nr, poziom, k, i_od, i_do, status, A_uzyte=A_prev, A_k=Ak, dp_k=dp, r_A=rA, r_p=rp, r_m=abs(r) / self.m_skala,
                      theta=z.theta, omega=z.omega, W=z.W, mdot_s=opis["mdot_s"], mdot_e=x, mdot_F=f, omega_rel=w,
                      sha_tn=wyn.get("sha_tn", ""), czas_s=wyn.get("czas_s", 0.0) if status == "iteracja" else 0.0)
            if rA <= TOL and rp <= TOL:
                return {"wyn": wyn, "z": z, "zd": zd, "dp": dp, "A": Ak, "k": k, "rA": rA, "rp": rp, "opis": opis, "pliki": pliki,
                        "dpn": dpn}
            A_prev, dp_prev, kon_st, pliki_prev = Ak, dp, wyn["st"], pliki
            x, r_prev, w_prev = x + w * r, r, w
        return None

    def krok(self, S: Stan, i_od: int, i_do: int, poziom: int = 0) -> Stan:
        nr = S.nr + 1
        c = self._probuj(S, i_od, i_do, poziom, nr)
        if c is None:
            self._log(nr, poziom, -1, i_od, i_do, "brak_zbieznosci_powrot", sha_tn=self.gaz.sha(S) if hasattr(self.gaz, "sha") else "")
            if poziom >= MAX_POLOWIEN or (i_do - i_od) % 2:
                raise KlapaCfdError("E_ZBIEZNOSC", f"odcinek [{i_od * self.u.dt!r}, {i_do * self.u.dt!r}] s: brak zbieżności po {MAX_ITER} "
                                                   f"iteracjach na poziomie połowienia {poziom} ({i_do - i_od} kroków solvera)")
            im = (i_od + i_do) // 2
            S1 = self.krok(S, i_od, im, poziom + 1)
            return self.krok(S1, im, i_do, poziom + 1)
        pon = 0
        if nr in self.wymus and nr not in self._wykonane_ponowienia:
            self._wykonane_ponowienia.add(nr)
            self.gaz.cofnij(S)
            self._log(nr, poziom, -2, i_od, i_do, "odrzucony_wymuszony", sha_tn=self.gaz.sha(S) if hasattr(self.gaz, "sha") else "")
            c = self._probuj(S, i_od, i_do, poziom, nr)
            if c is None:
                raise KlapaCfdError("E_ZBIEZNOSC", f"ponowienie kroku {nr} nie zbiegło się")
            pon = 1
        return self._przyjmij(S, c, i_od, i_do, poziom, nr, pon)

    def _przyjmij(self, S: Stan, c: dict, i_od: int, i_do: int, poziom: int, nr: int, pon: int) -> Stan:
        u, k = self.u, self.k
        z0, z, wyn, o = S.zawias, c["z"], c["wyn"], c["opis"]
        dth = z.theta - z0.theta
        # praca stron z p̄ płatów (to samo ciśnienie co moment M11): W₁ − W₂ = M̄·Δθ = W kroku M11
        W1 = 0.5 * (S.lok[u.plat_a]["p"] + wyn["lok"][u.plat_a]["p"]) * k.c_m3 * dth
        W2 = 0.5 * (S.lok[u.plat_b]["p"] + wyn["lok"][u.plat_b]["p"]) * k.c_m3 * dth
        zn = M11.Stan(i_do * u.dt, z.theta, z.omega, z.W, z.zwolniony, z.kontakt)
        Sn = Stan(i_do, wyn["chwila"], wyn["st"], wyn["lok"], zn, (W1, W2), nr)
        zd = ";".join(f"{a}@{b!r}" for a, b in c["zd"])
        self.zdarzenia += [{"nr": nr, "zdarzenie": a, "t_s": b} for a, b in c["zd"]]
        sa, sb, la, lb = wyn["st"][u.a], wyn["st"][u.b], wyn["lok"][u.plat_a], wyn["lok"][u.plat_b]
        self.ksiega.append({"krok": nr, "i_od": i_od, "i_do": i_do, "t_od": i_od * u.dt, "t_do": i_do * u.dt, "dt": (i_do - i_od) * u.dt,
                            "poziom": poziom, "iteracje": c["k"], "ponowienia": pon, "mdot_s": o["mdot_s"], "mdot_e": o["mdot_e"],
                            "dM_kg": o["dM_kg"], "dH_J": o["dH_J"], "Q_J": o["Q_J"], "W1_zast_J": o["W1_zast_J"], "W2_zast_J": o["W2_zast_J"],
                            "W1_J": W1, "W2_J": W2, "W_J": z.W - z0.W, "theta": z.theta, "omega": z.omega, "A": self._A(zn),
                            "dp_panel_Pa": c["dp"], "dp_kom_Pa": sa["p"] - sb["p"], "r_A": c["rA"], "r_p": c["rp"],
                            "pt_a": sa["p_t"], "Tt_a": sa["T_t"], "p_a": sa["p"], "pt_b": sb["p_t"], "Tt_b": sb["T_t"], "p_b": sb["p"],
                            "plok_a": la["p"], "plok_b": lb["p"], "ptlok_a": la["p_t"], "ptlok_b": lb["p_t"], "chwila": wyn["chwila"],
                            "zdarzenia": zd})
        self.wejscia.append({"krok": nr, "pliki": c["pliki"]})
        self.historia.append(self._wiersz(Sn))
        self.gaz.przyjmij(S, Sn)
        self.S_ost = Sn
        return Sn

    def _wiersz(self, S: Stan) -> dict:
        u, z = self.u, S.zawias
        sa, sb = S.st[u.a], S.st[u.b]
        return {"t_s": S.i * u.dt, "i": S.i, "p_a_Pa": sa["p"], "p_b_Pa": sb["p"], "pt_a_Pa": sa["p_t"], "pt_b_Pa": sb["p_t"],
                "plok_a_Pa": S.lok[u.plat_a]["p"], "plok_b_Pa": S.lok[u.plat_b]["p"], "theta_rad": z.theta, "omega_rad_s": z.omega,
                "A_m2": self._A(z), "W_J": z.W, "W1_oczek_J": S.W_oczek[0], "W2_oczek_J": S.W_oczek[1], "zwolniony": z.zwolniony,
                "kontakt": z.kontakt}

    def bieg(self, S0: Stan, i_konca: int, n_odcinka: int, zapis_stanu=None) -> dict:
        """Odcinki nominalne po n_odcinka kroków solvera od S0.i do i_konca. zapis_stanu(S): wywoływany po każdym przyjętym kroku."""
        if (i_konca - S0.i) % n_odcinka:
            raise KlapaCfdError("E_PARAMETR", f"okno {S0.i}…{i_konca} niepodzielne na odcinki po {n_odcinka} kroków")
        u = self.u
        for gr in (u.Q_od, u.Q_do):
            if u.Q_W and abs(gr / (n_odcinka * u.dt) - round(gr / (n_odcinka * u.dt))) > 1e-9:
                raise KlapaCfdError("E_PARAMETR", f"granica impulsu {gr} s niewyrównana do odcinka {n_odcinka * u.dt} s")
        if not self.historia:
            self.historia.append(self._wiersz(S0))
        S, status, blad = S0, "ukonczony", None
        self.S_ost = S0
        try:
            for i in range(S0.i, i_konca, n_odcinka):
                S = self.krok(S, i, i + n_odcinka)
                if zapis_stanu:
                    zapis_stanu(S)
        except KlapaCfdError as e:
            if e.kod != "E_ZBIEZNOSC":
                raise
            status, blad = "FAIL", {"kod": e.kod, "powod": str(e)}
            S = self.S_ost          # ostatni przyjęty (pod)krok, także z połowienia przed porażką
        return {"status": status, "blad": blad, "kroki_przyjete": len(self.ksiega), "stan_koncowy": stan_dict(S),
                "biegi_solvera": self.biegi_solvera, "W_oczekujaca_J": list(S.W_oczek)}


def stan_dict(S: Stan) -> dict:
    return {"i": S.i, "chwila": S.chwila, "zawias": asdict(S.zawias), "W_oczek": list(S.W_oczek), "nr": S.nr}


# ---------------------------------------------------------------- gaz: OpenFOAM (trwała powłoka WSL)
class GazCFD:
    """Przypadek pary komór w WSL. proba: cofnięcie do tₙ (katalogi > tₙ i postProcessing/*/<tₙ> usunięte), zapis plików wejścia,
    rhoPimpleFoam od tₙ, odczyt stanów końca. przyjmij: usunięcie tₙ, jeśli nie jest chwilą zatrzymaną (co `co` kroków)."""

    def __init__(self, pw: SP.Powloka, k: dict, case_wsl: str, prz: dict, dt: float, prec: int, co: int):
        self.pw, self.k, self.case_wsl, self.prz, self.dt, self.prec, self.co = pw, k, case_wsl, prz, dt, prec, co
        self.case = pw.unc(case_wsl)

    def stany(self, chwila: str) -> tuple[dict, dict]:
        return SP._stany(self.case, chwila, self.k, self.prz)

    def _tol(self, t: float) -> float:
        return 0.5 * 10.0 ** (1 - self.prec) * abs(t) + 1e-15

    def _cofnij_cmd(self, S: Stan) -> str:
        tn = repr(S.i * self.dt)
        return (f"cd '{self.case_wsl}' && for d in $(ls -d [0-9]* 2>/dev/null); do if awk -v a=\"$d\" -v b={tn} "
                f"'BEGIN{{exit !(a+0 > b+{self._tol(S.i * self.dt)!r})}}'; then rm -rf \"$d\"; fi; done; "
                f"rm -rf postProcessing/*/'{S.chwila}'")

    def sha(self, S: Stan) -> str:
        kod, w = self.pw.run(f"cd '{self.case_wsl}/{S.chwila}' && find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-64")
        return w[-1].strip() if kod == 0 and w else f"blad:{kod}"

    def pliki_sha(self, chwila: str) -> dict:
        kod, w = self.pw.run(f"cd '{self.case_wsl}/{chwila}' && find . -type f -print0 | sort -z | xargs -0 sha256sum")
        if kod != 0:
            raise KlapaCfdError("E_RESTART", f"brak katalogu czasu {chwila}")
        return {x.split(None, 1)[1].strip(): x.split(None, 1)[0] for x in w if x.strip()}

    def cofnij(self, S: Stan) -> None:
        kod, w = self.pw.run(self._cofnij_cmd(S))
        if kod != 0:
            raise KlapaCfdError("E_SOLVER", f"cofnięcie do {S.chwila} nieudane: {w[-3:]}")

    def proba(self, S: Stan, i_do: int, pliki: dict, opis: dict, etykieta: str) -> dict:
        t1 = i_do * self.dt
        cmd = [self._cofnij_cmd(S)]
        for rel, txt in pliki.items():
            tok = "EOF_" + hashlib.sha1(rel.encode()).hexdigest()[:12]
            if tok in txt or not txt.endswith("\n"):
                raise KlapaCfdError("E_PARAMETR", f"{rel}: znacznik heredoc w treści lub brak końca linii")
            cmd.append(f"mkdir -p \"$(dirname '{rel}')\"\ncat > '{rel}' <<'{tok}'\n{txt}{tok}")
        sha_cmd = f"cd '{S.chwila}' && find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-64"   # bez „$((”
        cmd.append(f"echo \"@S $({sha_cmd})\"; echo '### {etykieta} [{S.i * self.dt!r}, {t1!r}]' >> log.rhoPimpleFoam && "
                   "rhoPimpleFoam > log.odcinek 2>&1; rc=$?; cat log.odcinek >> log.rhoPimpleFoam; e=$(grep -c '^End' log.odcinek); "
                   "t=$(grep '^Time = ' log.odcinek | tail -1 | cut -d' ' -f3); echo \"@W $rc $e $t\"")
        kod, w = self.pw.run("\n".join(cmd), timeout=600)
        wl = [x for x in w if x.startswith("@W ")]
        sl = [x for x in w if x.startswith("@S ")]
        parts = wl[-1].split() if wl else []
        ok = len(parts) == 4 and parts[1] == "0" and int(parts[2]) >= 1 and abs(float(parts[3]) - t1) <= self._tol(t1)
        if not ok:
            raise KlapaCfdError("E_SOLVER", f"{etykieta}: odcinek do {t1!r} nieprzyjęty: {wl or w[-5:]}")
        st, lok = self.stany(parts[3])
        return {"chwila": parts[3], "st": st, "lok": lok, "sha_tn": sl[-1].split()[1] if sl else ""}

    def przyjmij(self, S_stary: Stan, S_nowy: Stan) -> None:
        if S_stary.i != 0 and S_stary.i % self.co != 0:
            self.pw.run(f"cd '{self.case_wsl}' && rm -rf '{S_stary.chwila}'")


# ---------------------------------------------------------------- restart
def zapisz_stan(S: Stan, pliki_sha: dict, path: Path, meta: dict) -> str:
    d = {"stan": stan_dict(S), "st": S.st, "lok": S.lok, "pliki_sha256": pliki_sha, **meta}
    b = json.dumps(d, indent=1, ensure_ascii=False).encode("utf-8")
    Path(path).write_bytes(b)
    return hashlib.sha256(b).hexdigest()


def wczytaj_stan(path: Path, sha256: str | None = None) -> tuple[Stan, dict]:
    b = Path(path).read_bytes()
    if sha256 is not None and hashlib.sha256(b).hexdigest() != sha256:
        raise KlapaCfdError("E_RESTART", f"{Path(path).name}: SHA256 niezgodny z zapisem — restart odrzucony")
    d = json.loads(b.decode("utf-8"))
    s = d["stan"]
    return Stan(s["i"], s["chwila"], d["st"], d["lok"], M11.Stan(**s["zawias"]), tuple(s["W_oczek"]), s["nr"]), d


# ---------------------------------------------------------------- kontrola księgi
def sprawdz_ksiege(ksiega: list, historia: list) -> dict:
    """Kroki ciągłe i jednokrotne (E_KSIEGA_DUPLIKAT, E_KSIEGA_LUKA); historia = stan po każdym kroku."""
    nr = [int(r["krok"]) for r in ksiega]
    if len(set(nr)) != len(nr) or any(b <= a for a, b in zip(nr, nr[1:])):
        return {"status": "FAIL", "kod": "E_KSIEGA_DUPLIKAT", "powod": "powtórzony lub nierosnący numer kroku"}
    for a, b in zip(ksiega, ksiega[1:]):
        if int(b["i_od"]) < int(a["i_do"]):
            return {"status": "FAIL", "kod": "E_KSIEGA_DUPLIKAT", "powod": f"krok {b['krok']} zaczyna się przed końcem kroku {a['krok']}"}
        if int(b["i_od"]) > int(a["i_do"]) or int(b["krok"]) != int(a["krok"]) + 1:
            return {"status": "FAIL", "kod": "E_KSIEGA_LUKA", "powod": f"luka między krokiem {a['krok']} i {b['krok']}"}
    if len(historia) != len(ksiega) + 1:
        return {"status": "FAIL", "kod": "E_KSIEGA_LUKA", "powod": f"{len(ksiega)} wpisów księgi, {len(historia) - 1} stanów przyjętych"}
    for h, r in zip(historia[1:], ksiega):
        if int(h["i"]) != int(r["i_do"]):
            return {"status": "FAIL", "kod": "E_KSIEGA_LUKA", "powod": f"stan {h['i']} ≠ koniec kroku {r['i_do']}"}
    return {"status": "PASS", "kod": None, "kroki": len(ksiega)}


# ---------------------------------------------------------------- pliki
_TXT = {"powod", "zdarzenia", "zdarzenie", "status", "zwolniony", "kontakt", "chwila", "sha_tn", "rezim_s", "rezim_e"}
_INT = {"krok", "poziom", "iteracje", "ponowienia", "nr", "k", "i_od", "i_do", "i"}


def zapisz_csv(rows: list, path: Path) -> None:
    kol = list(rows[0]) if rows else []
    for r in rows:
        for c in r:
            if c not in kol:
                kol.append(c)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(",".join(kol) + "\n")
        for r in rows:
            f.write(",".join("" if c not in r else str(r[c]) if c in _TXT or c in _INT else repr(float(r[c])) for c in kol) + "\n")


def wczytaj_csv(path: Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    head = lines[0].split(",")
    out = []
    for ln in lines[1:]:
        if not ln.strip():
            continue
        v = dict(zip(head, ln.split(",")))
        r = {}
        for c in head:
            x = v.get(c, "")
            if x == "":
                if c in _TXT:
                    r[c] = ""
                continue
            r[c] = (x == "True" if c in ("zwolniony", "kontakt") else x if c in _TXT else int(x) if c in _INT else float(x))
        out.append(r)
    return out
