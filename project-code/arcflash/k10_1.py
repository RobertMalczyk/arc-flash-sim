"""Przebieg K10.1 — ruch klapy w jednym kroku czasu w 0D: T44 i T11 (M11 sam, moment zadany), T45 V2 (M12 przy stałych
stanach), T12 V2 0D (sprzężenie gaz ↔ klapa ↔ port: P1, półkrok P2, wymuszone ponowienie P1r, restart P1s, odzysk R, FAIL F).

Uruchomienie:  python -X utf8 -m arcflash.k10_1 [--runs runs]
Kryteria: raporty/K10_1_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/K10_1_wzorzec.json, technical-oracles.json).
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path

from . import klapa_0d as K
from . import zawias as Z
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

FIX = "inputs/fixture_TECH/K10_1"
KARTY = {"T44": f"{FIX}/zawias_T44.json", "T44_G": f"{FIX}/zawias_T44_G.json", "T11": f"{FIX}/zawias_T11.json",
         "T11_rampa": f"{FIX}/zawias_T11_rampa.json", "P": f"{FIX}/case_P.json", "P_zawias": f"{FIX}/zawias_P.json"}
SPEC_REL = "raporty/K10_1_specyfikacja.md"
CONFIG = {"T44": {"M_Nm": 2.0, "dt_s": 2e-3, "kroki": 50, "wymus_ponowienie": 25},
          "T11": {"dt_s": 1e-4, "kroki": 1000, "t_skoku_s": 0.01, "eps": 1e-6, "rampa_Pa_s": 3e4, "p_odn_Pa": 1e5},
          "T45": {"a": {"p_Pa": 120e3, "T_K": 300.0}, "b": {"p_Pa": 100e3, "T_K": 300.0}, "V_m3": 0.1, "dt_s": 1e-4, "Cd": [1.0, 0.5]},
          "P": {"t0_s": 0.0, "t1_s": 0.1, "dt_P1_s": 1e-4, "dt_P2_s": 5e-5, "dt_R_s": 1e-2, "restart_n": 400},
          "F": {"opis": "atrapa gazu bez punktu stałego (spec, uzupełnienie 1): Δp^k = +20 kPa gdy A^(k−1) = 0, inaczej −30 kPa",
                "dp_plus_Pa": 20e3, "dp_minus_Pa": -30e3, "dp_start_Pa": 1e4, "dt_s": 1e-3},
          "sprzezenie": K.SPRZEZENIE, "model_M11": Z.MODEL}


# ======================= M11 sam =======================
def _zapisz_m11(out: Path, nazwa: str, w: dict) -> dict:
    d = out / "M11" / nazwa
    d.mkdir(parents=True)
    Z.zapisz_rejestr(w["rejestr"], d / "rejestr.csv")
    (d / "odrzucone.json").write_text(json.dumps(w["odrzucone"], indent=1), encoding="utf-8")
    zd = [z for r in w["rejestr"] for z in r["zdarzenia"].split(";") if z]
    return {"katalog": f"M11/{nazwa}", "kroki": w["kroki"], "dt_s": w["dt_s"], "zdarzenia": zd, "karta": w["karta"],
            "koniec": {k: w["rejestr"][-1][k] for k in ("t_s", "theta_rad", "omega_rad_s", "praca_J", "A_geo_m2")}}


def t44(out: Path) -> dict:
    c = CONFIG["T44"]
    M = lambda t: c["M_Nm"]
    zero = lambda t: 0.0
    res = {}
    for nazwa, karta, wym in (("T44", "T44", frozenset()), ("T44_R", "T44", frozenset({c["wymus_ponowienie"]})), ("T44_G", "T44_G", frozenset())):
        k = Z.karta_z_pliku(ROOT / KARTY[karta])
        res[nazwa] = _zapisz_m11(out, nazwa, Z.bieg_zawiasu(k, M, zero, c["dt_s"], c["kroki"], wym))
    return res


def t11(out: Path) -> dict:
    c = CONFIG["T11"]
    res = {}
    k = Z.karta_z_pliku(ROOT / KARTY["T11"])
    for nazwa, f in (("S_plus", 1 + c["eps"]), ("S_rowny", 1.0), ("S_minus", 1 - c["eps"])):
        dp2 = k.prog_Pa * f
        dpf = lambda t, dp2=dp2: dp2 if t >= c["t_skoku_s"] - 1e-12 else 0.0
        Mf = lambda t, dpf=dpf: Z.moment_nacisku({"p_Pa": c["p_odn_Pa"] + dpf(t), "typ": "absolutne"},
                                                  {"p_Pa": c["p_odn_Pa"], "typ": "absolutne"}, k)["M_Nm"]
        res[nazwa] = _zapisz_m11(out, f"T11_{nazwa}", Z.bieg_zawiasu(k, Mf, dpf, c["dt_s"], c["kroki"]))
        res[nazwa]["dp2_Pa"] = dp2
    kr = Z.karta_z_pliku(ROOT / KARTY["T11_rampa"])
    dpf = lambda t: c["rampa_Pa_s"] * t
    Mf = lambda t: Z.moment_nacisku({"p_Pa": c["p_odn_Pa"] + dpf(t), "typ": "absolutne"}, {"p_Pa": c["p_odn_Pa"], "typ": "absolutne"}, kr)["M_Nm"]
    res["rampa"] = _zapisz_m11(out, "T11_rampa", Z.bieg_zawiasu(kr, Mf, dpf, c["dt_s"], c["kroki"]))
    return res


# ======================= sprzężenie: zapis biegu =======================
def _zapisz_bieg(out: Path, nazwa: str, s: K.Sprzezenie, w: dict, extra: dict | None = None) -> dict:
    d = out / "biegi" / nazwa
    d.mkdir(parents=True, exist_ok=True)
    K.zapisz_csv(s.historia, K.HIST_KOL, d / "historia.csv")
    K.zapisz_csv(s.ksiega, K.KSIEGA_KOL, d / "ksiega.csv")
    K.zapisz_csv(s.iteracje, K.ITER_KOL, d / "iteracje.csv")
    kontrola = K.sprawdz_ksiege(s.ksiega, s.historia, bilans=not s.stale_stany)
    wynik = {"status": w["status"], "blad": w["blad"], "kroki_przyjete": w["kroki_przyjete"], "stan_koncowy": w["stan_koncowy"],
             "zdarzenia": s.zdarzenia, "kontrola_ksiegi": kontrola, **(extra or {})}
    (d / "wynik.json").write_text(json.dumps(wynik, indent=1, ensure_ascii=False), encoding="utf-8")
    return {"katalog": f"biegi/{nazwa}", **wynik}


def _P(dt_s: float, wymus=frozenset(), zapis=None, restart: tuple | None = None, uklad=None, karta=None):
    u, g0, kz, _ = K.uklad_z_karty(ROOT / KARTY["P"])
    u, kz = uklad or u, karta or kz
    c = CONFIG["P"]
    s = K.Sprzezenie(u, kz, kz.prog_Pa, wymus)
    n1 = round((c["t1_s"] - c["t0_s"]) / dt_s)
    if restart:
        S0, d = K.wczytaj_stan(*restart)
        w = s.bieg(S0, d["t0"], d["dt"], d["n"], n1, zapis)
    else:
        w = s.bieg(K.Stan(c["t0_s"], g0, Z.stan_poczatkowy(kz, c["t0_s"])), c["t0_s"], dt_s, 0, n1, zapis)
    return s, w


class GazBezPunktuStalego(K.Sprzezenie):
    """F (atrapa, spec uzupełnienie 1): odpowiedź gazu bez punktu stałego — sprawdza tylko ścieżkę sterowania M12."""

    def _gaz(self, g0, t_od, t_do, A0, A1):
        c = CONFIG["F"]
        m1, U1, m2, U2 = g0
        p2 = (self.u.gamma - 1.0) * U2 / self.u.V2
        dp = c["dp_plus_Pa"] if A1 <= 0.0 else c["dp_minus_Pa"]
        return (m1, (p2 + dp) * self.u.V1 / (self.u.gamma - 1.0), m2, U2), 0.0, 0.0


def t12(out: Path) -> dict:
    c = CONFIG["P"]
    res = {}
    stan_pliki = {c["restart_n"]: out / "biegi" / "P1" / f"stan_n{c['restart_n']}.json"}
    (out / "biegi" / "P1").mkdir(parents=True)
    s1, w1 = _P(c["dt_P1_s"], zapis=stan_pliki)
    sha = sha256_file(stan_pliki[c["restart_n"]])
    res["P1"] = _zapisz_bieg(out, "P1", s1, w1, {"dt_s": c["dt_P1_s"], "stan_restartu": {"plik": f"biegi/P1/stan_n{c['restart_n']}.json",
                                                                                         "sha256": sha, "n": c["restart_n"]}})
    s2, w2 = _P(c["dt_P2_s"])
    res["P2"] = _zapisz_bieg(out, "P2", s2, w2, {"dt_s": c["dt_P2_s"]})
    kr = max(s1.ksiega, key=lambda r: abs(r["dM_kg"]))["krok"]           # krok o największej przeniesionej masie
    sr, wr = _P(c["dt_P1_s"], wymus=frozenset({kr}))
    res["P1r"] = _zapisz_bieg(out, "P1r", sr, wr, {"dt_s": c["dt_P1_s"], "krok_ponowiony": kr})
    ss, ws = _P(c["dt_P1_s"], restart=(stan_pliki[c["restart_n"]], sha))
    res["P1s"] = _zapisz_bieg(out, "P1s", ss, ws, {"dt_s": c["dt_P1_s"], "restart_z": res["P1"]["stan_restartu"]})
    sR, wR = _P(c["dt_R_s"])
    res["R"] = _zapisz_bieg(out, "R", sR, wR, {"dt_s": c["dt_R_s"]})
    # F: atrapa
    cf = CONFIG["F"]
    u, g0, kz, _ = K.uklad_z_karty(ROOT / KARTY["P"])
    u = replace(u, Q_W=0.0)
    kz = replace(kz, zwolniony_na_starcie=True)
    p1 = 1e5 + cf["dp_start_Pa"]
    g = (g0[0], p1 * u.V1 / (u.gamma - 1.0), g0[2], g0[3])
    sF = GazBezPunktuStalego(u, kz, kz.prog_Pa)
    wF = sF.bieg(K.Stan(0.0, g, Z.stan_poczatkowy(kz)), 0.0, cf["dt_s"], 0, 1)
    res["F"] = _zapisz_bieg(out, "F", sF, wF, {"dt_s": cf["dt_s"], "atrapa": cf["opis"]})
    return res


# ======================= T45 V2: M12 przy stałych stanach =======================
def t45(out: Path) -> dict:
    c = CONFIG["T45"]
    kz = Z.karta_z_pliku(ROOT / KARTY["P_zawias"])
    res = {}
    for kier, (a, b) in (("a_b", (c["a"], c["b"])), ("b_a", (c["b"], c["a"]))):
        for Cd in c["Cd"]:
            u = K.Uklad(c["V_m3"], c["V_m3"], 1.4, 287.0, Cd)
            g = (a["p_Pa"] * c["V_m3"] / (287.0 * a["T_K"]), a["p_Pa"] * c["V_m3"] / 0.4,
                 b["p_Pa"] * c["V_m3"] / (287.0 * b["T_K"]), b["p_Pa"] * c["V_m3"] / 0.4)
            s = K.Sprzezenie(u, kz, kz.prog_Pa, wymus=frozenset({1}), klapa_stala=kz.A_max_m2, stale_stany=True)
            w = s.bieg(K.Stan(0.0, g, Z.stan_poczatkowy(kz)), 0.0, c["dt_s"], 0, 1)
            res[f"{kier}_Cd{Cd:g}"] = _zapisz_bieg(out, f"T45_{kier}_Cd{Cd:g}", s, w, {"Cd": Cd, "A_m2": kz.A_max_m2, "a": a, "b": b,
                                                                                       "dt_s": c["dt_s"]})
    return res


# ======================= przypadki błędne X =======================
def _karta_x(out: Path, nr: str, src: str, fn) -> Path:
    d = out / "X" / nr
    d.mkdir(parents=True, exist_ok=True)
    k = json.loads((ROOT / src).read_text(encoding="utf-8"))
    fn(k)
    p = d / Path(src).name
    p.write_text(json.dumps(k, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def _probuj(fn) -> dict:
    try:
        r = fn()
        return {"odmowa": False, "kod": None, "wynik": str(r)}
    except (Z.ZawiasError, K.KlapaError) as e:
        return {"odmowa": True, "kod": e.kod, "powod": str(e)}


def przypadki_bledne(out: Path, t12r: dict) -> dict:
    X = {}
    zp = KARTY["P_zawias"]

    def start(p):
        """Karta zawiasu z X → próba startu biegu P (kopia karty komór obok); 0 kroków przy odmowie."""
        case = json.loads((ROOT / KARTY["P"]).read_text(encoding="utf-8"))
        (p.parent / "case_P.json").write_text(json.dumps(case, indent=2, ensure_ascii=False), encoding="utf-8")
        u, g0, kz, _ = K.uklad_z_karty(p.parent / "case_P.json")
        return "przyjęta"

    X["X1"] = {"opis": "karta zawiasu J = 0", "oczekiwany_kod": "E_ZAWIAS",
               **_probuj(lambda: start(_karta_x(out, "X1", zp, lambda k: k.update(J_kgm2=0.0))))}
    X["X2a"] = {"opis": "próg w kPa", "oczekiwany_kod": "E_ZAWIAS",
                **_probuj(lambda: start(_karta_x(out, "X2a", zp, lambda k: k["prog"].update(wartosc=10.0, jednostka="kPa"))))}
    X["X2b"] = {"opis": "próg względem otoczenia", "oczekiwany_kod": "E_ODNIESIENIE",
                **_probuj(lambda: start(_karta_x(out, "X2b", zp, lambda k: k["prog"].update(odniesienie="wzgledem_otoczenia"))))}
    X["X3"] = {"opis": "karta zawiasu z Cd = 0,8", "oczekiwany_kod": "E_ZAWIAS",
               **_probuj(lambda: start(_karta_x(out, "X3", zp, lambda k: k.update(Cd=0.8))))}
    kz = Z.karta_z_pliku(ROOT / zp)
    X["X4"] = {"opis": "moment: strona b typu 'przyrost'", "oczekiwany_kod": "E_ODNIESIENIE",
               **_probuj(lambda: Z.moment_nacisku({"p_Pa": 110e3, "typ": "absolutne"}, {"p_Pa": 0.0, "typ": "przyrost"}, kz))}
    X["X7"] = {"opis": "karta zawiasu z tarciem 0,1 N·m", "oczekiwany_kod": "E_ZAKRES",
               **_probuj(lambda: start(_karta_x(out, "X7", zp, lambda k: k.update(tarcie_Nm=0.1))))}
    # X5, X6: księga P1 w kroku o największym ΔM
    d1 = out / "biegi" / "P1"
    ks, hi = K.wczytaj_csv(d1 / "ksiega.csv"), K.wczytaj_csv(d1 / "historia.csv")
    i = max(range(len(ks)), key=lambda j: abs(ks[j]["dM_kg"]))
    for nr, kod, ks2 in (("X5", "E_KSIEGA_DUPLIKAT", ks[:i + 1] + [copy.deepcopy(ks[i])] + ks[i + 1:]),
                         ("X6", "E_KSIEGA_LUKA", ks[:i] + ks[i + 1:])):
        d = out / "X" / nr
        d.mkdir(parents=True)
        K.zapisz_csv(ks2, K.KSIEGA_KOL, d / "ksiega.csv")
        shutil.copyfile(d1 / "historia.csv", d / "historia.csv")
        b = K.sprawdz_ksiege(K.wczytaj_csv(d / "ksiega.csv"), K.wczytaj_csv(d / "historia.csv"))
        X[nr] = {"opis": f"księga P1: {'powtórzony' if nr == 'X5' else 'usunięty'} wiersz kroku {ks[i]['krok']} (największe ΔM)",
                 "oczekiwany_kod": kod, "krok": ks[i]["krok"], "kontrola": b, "katalog": f"X/{nr}"}
    return X


# ======================= przebieg =======================
def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K10.1-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=False)
    wej = {r: sha256_file(ROOT / r) for r in KARTY.values()}
    res = {"run_id": run_id, "stage": "K10", "increment": "K10.1 ruch klapy w jednym kroku czasu w 0D (T11, T44, T45 V2, T12 V2 0D)",
           "rodzaj": "TECH", "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)}, "wejscia_sha256": wej,
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k10_1"] + sys.argv[1:]), "konfiguracja": CONFIG}
    res["T44"] = t44(out)
    res["T11"] = t11(out)
    res["T45"] = t45(out)
    res["T12"] = t12(out)
    res["X"] = przypadki_bledne(out, res["T12"])
    res["zakres"] = ("V2 0D: dwie komory, klapa na zawiasie (M11), sprzężenie M12 z ponowieniem kroku. CFD (wiersz zakresu T12) → K10.2. "
                     "F = atrapa gazu (ścieżka sterowania), nie fizyka.")
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    try:
        _plot(out, res)
    except Exception as e:  # wykres nie może wywrócić przebiegu — brak obrazu wykrywa test
        (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    return out


def _plot(out: Path, res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    R = lambda n: Z.wczytaj_rejestr(out / "M11" / n / "rejestr.csv")
    B = lambda n, f: K.wczytaj_csv(out / "biegi" / n / f)
    fig, ax = plt.subplots(2, 2, figsize=(14, 9.5))
    x = ax[0, 0]
    for n, col, lab in (("T44", "C0", "T44: M = 2 N·m, J = 1"), ("T44_G", "C3", "T44 G: ogranicznik 0,004 rad"),
                        ("T11_rampa", "C2", "T11 rampa Δp = 3·10⁴·t, ogranicznik 0,02 rad"), ("T11_S_plus", "C4", "T11 skok Δp = próg(1+10⁻⁶)")):
        r = R(n)
        x.plot([q["t_s"] for q in r], [q["theta_rad"] for q in r], col, lw=2, label=lab)
    tt = np.linspace(0, 0.1, 21)
    x.plot(tt, 2 * tt ** 2 / 2, "ko", ms=4, mfc="none", label="θ = M t²/(2J) (T44, wzór)")
    x.set(xlabel="t [s]", ylabel="θ [rad]", title="M11: ruch zawiasu przy zadanym momencie (ocena wobec wzorca: test)")
    x.legend(fontsize=8)
    x.grid(alpha=0.3)
    x = ax[0, 1]
    h = B("P1", "historia.csv")
    t = np.array([q["t_s"] for q in h]) * 1e3
    x.plot(t, [q["p1_Pa"] / 1e3 for q in h], "C3", lw=2, label="p₁ (Q̇ 90 kW do 50 ms)")
    x.plot(t, [q["p2_Pa"] / 1e3 for q in h], "C0", lw=2, label="p₂")
    x.set(xlabel="t [ms]", ylabel="p [kPa abs]", title="T12 P1 (Δt 0,1 ms): komory 0D i klapa")
    x2 = x.twinx()
    x2.plot(t, [q["theta_rad"] for q in h], "C2", lw=1.5, label="θ [rad]")
    x2.plot(t, [q["A_m2"] * 100 for q in h], "C1", ls="--", lw=1.5, label="A_geo [10⁻² m²]")
    x2.set_ylabel("θ [rad], A_geo [10⁻² m²]")
    for z in res["T12"]["P1"]["zdarzenia"]:
        x.axvline(z["t_s"] * 1e3, color="k", ls=":", lw=1)
        x.text(z["t_s"] * 1e3, x.get_ylim()[1], z["zdarzenie"], fontsize=8, va="top", rotation=90)
    h1, l1 = x.get_legend_handles_labels()
    h2, l2 = x2.get_legend_handles_labels()
    x.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")
    x.grid(alpha=0.3)
    x = ax[1, 0]
    for n, col, lab in (("P1", "C0", "P1 Δt 0,1 ms"), ("P2", "C1", "P2 Δt 0,05 ms"), ("R", "C3", "R Δt 10 ms (połowienie)")):
        k = B(n, "ksiega.csv")
        x.step([q["t_do"] * 1e3 for q in k], [q["dM_kg"] / q["dt"] for q in k], col, where="pre", lw=1.5 if n != "R" else 2, label=lab)
    x.set(xlabel="t [ms]", ylabel="ṁ = ΔM/Δt z księgi [kg/s]", title="T12: wydatek z księgi przyjętych kroków, krok i półkrok")
    x.legend(fontsize=8)
    x.grid(alpha=0.3)
    x = ax[1, 1]
    x.axis("off")
    T = res["T12"]
    L = [f"run_id {res['run_id']}", ""]
    for n in ("P1", "P2", "P1r", "P1s", "R", "F"):
        b = T[n]
        L.append(f"{n}: {b['status']:9s} kroki {b['kroki_przyjete']:5d}  księga {b['kontrola_ksiegi']['status']} {b['kontrola_ksiegi'].get('kod') or ''}"
                 + (f"  {b['blad']['kod']}" if b.get("blad") else ""))
    L.append(f"P1r: krok ponowiony {T['P1r']['krok_ponowiony']}")
    L += ["", "T45 (stałe stany, A = 0,01 m², Δt 0,1 ms):"]
    for n, b in res["T45"].items():
        k = B(f"T45_{n}", "ksiega.csv")
        L.append(f"  {n}: wiersze {len(k)}, ponowienia {k[0]['ponowienia']}, ṁ = {k[0]['dM_kg'] / k[0]['dt']:+.5f} kg/s")
    L += ["", "Przypadki błędne:"]
    for n, v in res["X"].items():
        L.append(f"  {n}: {v.get('kod') or v.get('kontrola', {}).get('kod')}")
    L += ["", "TECH, 0D: ruch sprzężony bez wzorca poza chwilą zwolnienia;", "F = atrapa gazu (ścieżka sterowania M12)"]
    x.text(0.0, 0.98, "\n".join(L), va="top", fontsize=8.3, family="monospace")
    fig.tight_layout()
    fig.savefig(out / "K10_1_przebieg.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()
