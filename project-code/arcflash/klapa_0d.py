"""M12 Coupling (0D, F07) — sprzężenie gaz ↔ klapa ↔ port w jednym kroku czasu z ponowieniem od zapisanego stanu (K10.1).

Kryteria: raporty/K10_1_specyfikacja.md. Krok [tₙ, tₙ₊₁] od stanu przyjętego Sₙ, iteracja k = 1…MAX_ITER:
  gaz (solve_ivp, A(t) liniowe Aₙ → A^(k−1)) → Δp^k → M11 krok → A^k = A_geo(θ^k) → reszty r_A = |ΔA|/A_max, r_p = |ΔΔp|/p_skala.
Brak zbieżności → powrót do Sₙ i dwa półkroki (najwyżej MAX_POLOWIEN poziomów), potem FAIL E_ZBIEZNOSC.
Przyjęcie kroku jest jedynym miejscem zapisu: księga (ΔM, ΔH, praca stron), historia stanu, zdarzenia. Praca zawiasu przechodzi
do gazu raz: ΔU₁ −= ½(p₁ₙ+p₁)·c·Δθ, ΔU₂ += ½(p₂ₙ+p₂)·c·Δθ (c = A_panelu·r_c), suma = −W kroku M11.
Cd stosuje wyłącznie prawo portu (port.wydatek), A_geo z M11 jest bez Cd.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from . import port as M12
from . import zawias as M11

TOL, MAX_ITER, MAX_POLOWIEN = 1e-3, 10, 3
SPRZEZENIE = {"id": "M12-klapa-0D", "wersja": "1", "tol_reszt": TOL, "max_iter": MAX_ITER, "max_polowien": MAX_POLOWIEN,
              "reszty": "r_A = |A^k − A^(k−1)|/A_max, r_p = |Δp^k − Δp^(k−1)|/p_skala; start A⁰ = Aₙ, Δp⁰ = Δpₙ",
              "gaz": "scipy solve_ivp RK45 rtol 1e-10 na krok, A(t) liniowe", "prawo_portu": f"{M12.PRAWO['id']} v{M12.PRAWO['wersja']}"}


class KlapaError(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


@dataclass(frozen=True)
class Uklad:
    """Dwie sztywne komory 0D z klapą między nimi (strona a = komora_1 pcha klapę do otwarcia)."""
    V1: float
    V2: float
    gamma: float
    R: float
    Cd: float
    Q_W: float = 0.0                     # Q̇gaz w komorze 1 na [Q_od, Q_do)
    Q_od: float = 0.0
    Q_do: float = 0.0

    @property
    def cv(self) -> float:
        return self.R / (self.gamma - 1.0)

    def stany(self, g: tuple) -> tuple:
        m1, U1, m2, U2 = g
        G = self.gamma - 1.0
        return G * U1 / self.V1, U1 / (m1 * self.cv), G * U2 / self.V2, U2 / (m2 * self.cv)

    def Q(self, t_od: float, t_do: float) -> float:
        tm = 0.5 * (t_od + t_do)                       # kroki wyrównane do granic impulsu (kontrola w bieg)
        return self.Q_W if self.Q_od <= tm < self.Q_do else 0.0


def strumien(pa: float, Ta: float, pb: float, Tb: float, A: float, Cd: float, gamma: float, R: float) -> dict:
    """Wydatek przez otwór klapy: Cd raz (prawo portu M12), A = A_geo z M11. A ≤ 0 → brak przepływu."""
    if A <= 0.0:
        return {"mdot": 0.0, "Hdot": 0.0}
    return M12.wydatek(pa, Ta, pb, Tb, Cd, A, gamma, R)


def uklad_z_karty(path: Path) -> tuple[Uklad, tuple, M11.Karta, dict]:
    path = Path(path)
    d = json.loads(path.read_text(encoding="utf-8"))
    try:
        V, p, T = [float(x) for x in d["volumes_m3"]], [float(x) for x in d["p_abs_Pa"]], [float(x) for x in d["initial_T_K"]]
        g, R, Cd = float(d["gamma"]), float(d["R_J_kgK"]), float(d["Cd"])
        zr = d.get("zrodlo") or {}
        Q, (Qa, Qb) = float(zr.get("Q_W", 0.0)), (float(x) for x in zr.get("okno_s", [0.0, 0.0]))
        kz = M11.karta_z_pliku(path.parent / d["karta_zawiasu"])
    except (KeyError, TypeError, ValueError) as e:
        raise KlapaError("E_PARAMETR", f"{path.name}: niekompletna karta komór/klapy ({e!r})") from None
    if zr and zr.get("region") != "komora_1":
        raise KlapaError("E_PARAMETR", f"{path.name}: źródło tylko w komorze_1 (strona a), jest {zr.get('region')!r}")
    if not (len(V) == len(p) == len(T) == 2) or min(V + p + T) <= 0 or not g > 1 or R <= 0:
        raise KlapaError("E_PARAMETR", f"{path.name}: wymagane dwie komory z V, p, T > 0, γ > 1, R > 0")
    if isinstance(d["Cd"], bool) or not 0.0 < Cd <= 1.0:
        raise KlapaError("E_PORT", f"{path.name}: Cd = {Cd} poza (0, 1]")
    u = Uklad(V[0], V[1], g, R, Cd, Q, Qa, Qb)
    g0 = (p[0] * V[0] / (R * T[0]), p[0] * V[0] / (g - 1), p[1] * V[1] / (R * T[1]), p[1] * V[1] / (g - 1))
    return u, g0, kz, {"plik": path.name, "case_id": d.get("case_id"), "rola": d.get("role")}


@dataclass(frozen=True)
class Stan:
    t: float
    gaz: tuple
    zawias: M11.Stan


class Sprzezenie:
    """Pętla kroku M12. ksiega/historia/iteracje/zdarzenia dopisywane wyłącznie przy przyjęciu (iteracje: każda próba)."""

    def __init__(self, uklad: Uklad, karta: M11.Karta, p_skala: float, wymus: frozenset = frozenset(), klapa_stala: float | None = None,
                 stale_stany: bool = False):
        if not (math.isfinite(p_skala) and p_skala > 0):
            raise KlapaError("E_PARAMETR", f"p_skala = {p_skala!r} — wymagana stała dodatnia")
        self.u, self.k, self.p_skala, self.wymus = uklad, karta, p_skala, frozenset(wymus)
        self.klapa_stala, self.stale_stany = klapa_stala, stale_stany
        self.ksiega, self.historia, self.iteracje, self.zdarzenia = [], [], [], []
        self._wykonane_ponowienia = set()

    # ---------- gaz w kroku ----------
    def _gaz(self, g0: tuple, t_od: float, t_do: float, A0: float, A1: float) -> tuple:
        u = self.u
        dt = t_do - t_od
        if self.stale_stany:                         # T45: stałe stany obu stron (zbiorniki), A stałe
            p1, T1, p2, T2 = u.stany(g0)
            w = strumien(p1, T1, p2, T2, 0.5 * (A0 + A1), u.Cd, u.gamma, u.R)
            return g0, w["mdot"] * dt, w["Hdot"] * dt
        from scipy.integrate import solve_ivp
        Q = u.Q(t_od, t_do)

        def rhs(t, y):
            A = A0 + (A1 - A0) * (t - t_od) / dt
            p1, T1, p2, T2 = u.stany(y[:4])
            w = strumien(p1, T1, p2, T2, A, u.Cd, u.gamma, u.R)
            return [-w["mdot"], Q - w["Hdot"], w["mdot"], w["Hdot"], w["mdot"], w["Hdot"]]

        sol = solve_ivp(rhs, (t_od, t_do), list(g0) + [0.0, 0.0], method="RK45", rtol=1e-10,
                        atol=[1e-12, 1e-6, 1e-12, 1e-6, 1e-12, 1e-6])
        if not sol.success or not all(math.isfinite(x) for x in sol.y[:, -1]):
            raise KlapaError("E_SOLVER", f"solve_ivp w kroku [{t_od}, {t_do}]: {sol.message}")
        y = sol.y[:, -1]
        return (float(y[0]), float(y[1]), float(y[2]), float(y[3])), float(y[4]), float(y[5])

    def _dp(self, g: tuple) -> tuple:
        p1, _, p2, _ = self.u.stany(g)
        m = M11.moment_nacisku({"p_Pa": p1, "typ": "absolutne"}, {"p_Pa": p2, "typ": "absolutne"}, self.k)
        return p1, p2, m["dp_Pa"], m["M_Nm"]

    def _A(self, z: M11.Stan) -> float:
        return self.klapa_stala if self.klapa_stala is not None else M11.A_geo(z.theta, self.k)

    # ---------- iteracja jednego kroku ----------
    def _probuj(self, S: Stan, t_od: float, t_do: float, poziom: int, nr: int):
        dt = t_do - t_od
        p1n, p2n, dpn, Mn = self._dp(S.gaz)
        An = self._A(S.zawias)
        A_prev, dp_prev = An, dpn
        for k in range(1, MAX_ITER + 1):
            g, dM, dH = self._gaz(S.gaz, t_od, t_do, An, A_prev)
            p1, p2, dp, M = self._dp(g)
            if self.klapa_stala is not None:
                z, zd = M11.Stan(t_do, S.zawias.theta, S.zawias.omega, S.zawias.W, S.zawias.zwolniony, S.zawias.kontakt), []
            else:
                z, zd = M11.krok(S.zawias, Mn, M, dpn, dt, self.k)
            Ak = self._A(z)
            rA, rp = abs(Ak - A_prev) / self.k.A_max_m2, abs(dp - dp_prev) / self.p_skala
            self.iteracje.append({"nr": nr, "poziom": poziom, "k": k, "t_od": t_od, "t_do": t_do, "A_uzyte": A_prev, "A_k": Ak, "dp_k": dp,
                                  "r_A": rA, "r_p": rp, "status": "iteracja", "theta": z.theta, "omega": z.omega, "W": z.W,
                                  "m1": g[0], "U1": g[1], "m2": g[2], "U2": g[3], "dM": dM, "dH": dH})
            if rA <= TOL and rp <= TOL:
                return {"gaz": g, "dM": dM, "dH": dH, "z": z, "zd": zd, "p1n": p1n, "p2n": p2n, "p1": p1, "p2": p2, "dp": dp,
                        "A": Ak, "k": k, "rA": rA, "rp": rp}
            A_prev, dp_prev = Ak, dp
        return None

    def _log_stan(self, nr, poziom, t_od, t_do, status, S: Stan):
        g, z = S.gaz, S.zawias
        self.iteracje.append({"nr": nr, "poziom": poziom, "k": 0, "t_od": t_od, "t_do": t_do, "A_uzyte": float("nan"), "A_k": self._A(z),
                              "dp_k": self._dp(g)[2], "r_A": float("nan"), "r_p": float("nan"), "status": status, "theta": z.theta,
                              "omega": z.omega, "W": z.W, "m1": g[0], "U1": g[1], "m2": g[2], "U2": g[3], "dM": float("nan"),
                              "dH": float("nan")})

    def krok(self, S: Stan, t_od: float, t_do: float, poziom: int = 0) -> Stan:
        nr = len(self.ksiega) + 1
        c = self._probuj(S, t_od, t_do, poziom, nr)
        if c is None:
            self._log_stan(nr, poziom, t_od, t_do, "brak_zbieznosci_powrot", S)
            if poziom >= MAX_POLOWIEN:
                raise KlapaError("E_ZBIEZNOSC", f"krok [{t_od!r}, {t_do!r}] s: brak zbieżności po {MAX_ITER} iteracjach na poziomie "
                                                f"połowienia {poziom} (Δt = {t_do - t_od:.3e} s)")
            tm = 0.5 * (t_od + t_do)
            S1 = self.krok(S, t_od, tm, poziom + 1)
            return self.krok(S1, tm, t_do, poziom + 1)
        pon = 0
        if nr in self.wymus and nr not in self._wykonane_ponowienia:
            self._wykonane_ponowienia.add(nr)
            self._log_stan(nr, poziom, t_od, t_do, "odrzucony_wymuszony", S)
            c = self._probuj(S, t_od, t_do, poziom, nr)
            if c is None:
                raise KlapaError("E_ZBIEZNOSC", f"ponowienie kroku {nr} nie zbiegło się")
            pon = 1
        return self._przyjmij(S, c, t_od, t_do, poziom, nr, pon)

    def _przyjmij(self, S: Stan, c: dict, t_od: float, t_do: float, poziom: int, nr: int, pon: int) -> Stan:
        z0, z = S.zawias, c["z"]
        dth = z.theta - z0.theta
        cc = self.k.c_m3
        W1 = 0.5 * (c["p1n"] + c["p1"]) * cc * dth
        W2 = 0.5 * (c["p2n"] + c["p2"]) * cc * dth
        m1, U1, m2, U2 = c["gaz"]
        g = (m1, U1 - W1, m2, U2 + W2)
        zn = M11.Stan(t_do, z.theta, z.omega, z.W, z.zwolniony, z.kontakt)
        Sn = Stan(t_do, g, zn)
        zd = ";".join(f"{a}@{b!r}" for a, b in c["zd"])
        self.zdarzenia += [{"nr": nr, "zdarzenie": a, "t_s": b} for a, b in c["zd"]]
        self.ksiega.append({"krok": nr, "t_od": t_od, "t_do": t_do, "dt": t_do - t_od, "poziom": poziom, "iteracje": c["k"],
                            "ponowienia": pon, "dM_kg": c["dM"], "dH_J": c["dH"], "W1_J": W1, "W2_J": W2, "W_J": z.W - z0.W,
                            "theta": z.theta, "omega": z.omega, "A": self._A(zn), "dp": c["dp"], "r_A": c["rA"], "r_p": c["rp"],
                            "Q_J": self.u.Q(t_od, t_do) * (t_do - t_od), "zdarzenia": zd})
        self.historia.append(self._wiersz(Sn))
        return Sn

    def _wiersz(self, S: Stan) -> dict:
        p1, T1, p2, T2 = self.u.stany(S.gaz)
        z = S.zawias
        return {"t_s": S.t, "p1_Pa": p1, "p2_Pa": p2, "T1_K": T1, "T2_K": T2, "m1_kg": S.gaz[0], "U1_J": S.gaz[1], "m2_kg": S.gaz[2],
                "U2_J": S.gaz[3], "theta_rad": z.theta, "omega_rad_s": z.omega, "A_m2": self._A(z), "W_J": z.W, "dp_Pa": p1 - p2,
                "zwolniony": z.zwolniony, "kontakt": z.kontakt}

    # ---------- bieg ----------
    def bieg(self, S0: Stan, t0: float, dt: float, n0: int, n1: int, zapis_stanu: dict | None = None) -> dict:
        """Kroki nominalne n0…n1−1: tₙ = t0 + n·dt. zapis_stanu: {n: ścieżka} → zapis stanu przyjętego w chwili t0 + n·dt."""
        u = self.u
        for gr in (u.Q_od, u.Q_do):
            if u.Q_W and abs(gr / dt - round(gr / dt)) > 1e-9:
                raise KlapaError("E_PARAMETR", f"granica impulsu {gr} s niewyrównana do kroku {dt} s")
        if not self.historia:
            self.historia.append(self._wiersz(S0))
        S, status, blad = S0, "ukonczony", None
        try:
            for n in range(n0, n1):
                S = self.krok(S, t0 + n * dt, t0 + (n + 1) * dt)
                if zapis_stanu and (n + 1) in zapis_stanu:
                    zapisz_stan(S, t0, dt, n + 1, zapis_stanu[n + 1])
        except KlapaError as e:
            if e.kod != "E_ZBIEZNOSC":
                raise
            status, blad = "FAIL", {"kod": e.kod, "powod": str(e)}
        return {"status": status, "blad": blad, "stan_koncowy": stan_dict(S), "kroki_przyjete": len(self.ksiega)}


def stan_dict(S: Stan) -> dict:
    return {"t": S.t, "gaz": list(S.gaz), "zawias": asdict(S.zawias)}


def zapisz_stan(S: Stan, t0: float, dt: float, n: int, path: Path) -> None:
    d = {"t0": t0, "dt": dt, "n": n, "stan": stan_dict(S)}
    Path(path).write_text(json.dumps(d, indent=1), encoding="utf-8", newline="\n")


def wczytaj_stan(path: Path, sha256: str) -> tuple[Stan, dict]:
    """Restart: stan przyjęty z pliku, skrót zgodny z zapisem (E_RESTART)."""
    b = Path(path).read_bytes()
    if hashlib.sha256(b).hexdigest() != sha256:
        raise KlapaError("E_RESTART", f"{Path(path).name}: SHA256 niezgodny z zapisem — restart odrzucony")
    d = json.loads(b.decode("utf-8"))
    s = d["stan"]
    return Stan(s["t"], tuple(s["gaz"]), M11.Stan(**s["zawias"])), d


# ---------- kontrola księgi (model) ----------
def sprawdz_ksiege(ksiega: list, historia: list, tol_m: float = 0.005, bilans: bool = True) -> dict:
    """Kroki ciągłe i jednokrotne (E_KSIEGA_DUPLIKAT, E_KSIEGA_LUKA), m₂ − m₂₀ = ΣΔM w każdej chwili historii (E_BILANS_MASY).
    bilans=False: stałe stany (T45, zbiorniki) — tylko struktura księgi."""
    nr = [int(r["krok"]) for r in ksiega]
    if len(set(nr)) != len(nr) or any(b <= a for a, b in zip(nr, nr[1:])):
        return {"status": "FAIL", "kod": "E_KSIEGA_DUPLIKAT", "powod": "powtórzony lub nierosnący numer kroku"}
    for a, b in zip(ksiega, ksiega[1:]):
        if b["t_od"] < a["t_do"]:
            return {"status": "FAIL", "kod": "E_KSIEGA_DUPLIKAT", "powod": f"krok {b['krok']} zaczyna się przed końcem kroku {a['krok']}"}
        if b["t_od"] > a["t_do"] or b["krok"] != a["krok"] + 1:
            return {"status": "FAIL", "kod": "E_KSIEGA_LUKA", "powod": f"luka między krokiem {a['krok']} i {b['krok']}"}
    if len(historia) != len(ksiega) + 1:
        return {"status": "FAIL", "kod": "E_KSIEGA_LUKA", "powod": f"{len(ksiega)} wpisów księgi, {len(historia) - 1} stanów przyjętych"}
    m0, mk, rm = historia[0]["m1_kg"] + historia[0]["m2_kg"], 0.0, 0.0
    for h, r in zip(historia[1:], ksiega):
        if h["t_s"] != r["t_do"]:
            return {"status": "FAIL", "kod": "E_KSIEGA_LUKA", "powod": f"stan {h['t_s']} ≠ koniec kroku {r['t_do']}"}
        if not bilans:
            continue
        mk += r["dM_kg"]
        rm = max(rm, abs((h["m2_kg"] - historia[0]["m2_kg"]) - mk) / max(m0, abs(mk)))
    if not bilans:
        return {"status": "PASS", "kod": None, "r_m": None, "kroki": len(ksiega), "tryb": "struktura (stałe stany)"}
    if rm > tol_m:
        return {"status": "FAIL", "kod": "E_BILANS_MASY", "powod": f"max rₘ = {rm:.3e} > {tol_m}", "r_m": rm}
    return {"status": "PASS", "kod": None, "r_m": rm, "kroki": len(ksiega)}


# ---------- pliki ----------
KSIEGA_KOL = ("krok", "t_od", "t_do", "dt", "poziom", "iteracje", "ponowienia", "dM_kg", "dH_J", "W1_J", "W2_J", "W_J", "theta", "omega",
              "A", "dp", "r_A", "r_p", "Q_J", "zdarzenia")
HIST_KOL = ("t_s", "p1_Pa", "p2_Pa", "T1_K", "T2_K", "m1_kg", "U1_J", "m2_kg", "U2_J", "theta_rad", "omega_rad_s", "A_m2", "W_J", "dp_Pa",
            "zwolniony", "kontakt")
ITER_KOL = ("nr", "poziom", "k", "t_od", "t_do", "A_uzyte", "A_k", "dp_k", "r_A", "r_p", "status", "theta", "omega", "W", "m1", "U1", "m2", "U2",
            "dM", "dH")
_TXT = {"zdarzenia", "status", "zwolniony", "kontakt"}
_INT = {"krok", "poziom", "iteracje", "ponowienia", "nr", "k"}


def zapisz_csv(rows: list, kol: tuple, path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(",".join(kol) + "\n")
        for r in rows:
            f.write(",".join(str(r[c]) if c in _TXT or c in _INT else repr(float(r[c])) for c in kol) + "\n")


def wczytaj_csv(path: Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    head = lines[0].split(",")
    out = []
    for ln in lines[1:]:
        if not ln.strip():
            continue
        v = dict(zip(head, ln.split(",")))
        out.append({c: (v[c] == "True" if c in ("zwolniony", "kontakt") else v[c] if c in _TXT else int(v[c]) if c in _INT
                        else float(v[c])) for c in head})
    return out
