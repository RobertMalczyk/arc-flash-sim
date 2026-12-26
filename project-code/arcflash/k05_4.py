"""Przebieg K05.4 (T04 Funkcje materiałów, T38 Material Database V1; M05, F03).

Uruchomienie:  python -X utf8 -m arcflash.k05_4 [--runs runs]
Kryteria: raporty/K05_4_specyfikacja.md. Wejścia TECH: inputs/fixture_TECH/T04, T38 (tools/gen_T04.py; Shomate z NIST S17).
Kod nie czyta wzorca (tests/fixtures/T04_T38_wzorzec.json) — oceniają go testy. Odczyt kart przez solvery: WSL
(foamDictionary OpenFOAM v2312, ccx 2.22) skryptem tools/wsl/t38_odczyt.sh.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import shutil
from pathlib import Path

from . import material as m
from .cfd import _wsl
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

FX = ROOT / "inputs" / "fixture_TECH"
SKRYPT = "tools/wsl/t38_odczyt.sh"
SPEC_REL = "raporty/K05_4_specyfikacja.md"
T_PUNKTY = [300.0, 2000.0, 350.0, 1234.5]
T_POZA = [299.9, 2000.1, 3500.0, 0.0, float("nan")]
EOS_STANY = [(100000.0, 300.0), (140000.0, 650.0), (1.0e6, 2000.0)]
T_REF, T_REF_POZA = 300.0, 2500.0
L_EL = 0.1                                   # krawędź kostki C3D8 [m]
EPS_SPREZ, EPS_PLAST = 1.0e-4, 2.0e-3        # zadane odkształcenia (próba sprężysta, plastyczna)
BLEDNE_G = ["G1", "G2", "G3", "G4"]
BLEDNE_S = ["S1", "S2", "S3", "S4", "S5"]


# ---------- CCX: jeden element ----------
def deck_elementu(eps: float, plast: bool, material_inp: str = "material.inp", nazwa: str = "STAL_TECH") -> str:
    L = L_EL
    wezly = [(0, 0, 0), (L, 0, 0), (L, L, 0), (0, L, 0), (0, 0, L), (L, 0, L), (L, L, L), (0, L, L)]
    s = ["*HEADING", f"K05.4 T38: jeden element C3D8, rozciaganie jednoosiowe, eps = {eps!r}", "*NODE"]
    s += [f"{i + 1}, {x!r}, {y!r}, {z!r}" for i, (x, y, z) in enumerate(wezly)]
    s += ["*ELEMENT, TYPE=C3D8, ELSET=EALL", "1, 1, 2, 3, 4, 5, 6, 7, 8",
          "*NSET, NSET=X0", "1, 4, 5, 8", "*NSET, NSET=Y0", "1, 2, 5, 6", "*NSET, NSET=Z0", "1, 2, 3, 4",
          "*NSET, NSET=XL", "2, 3, 6, 7", "*NSET, NSET=YL", "3, 4, 7, 8",
          f"*INCLUDE, INPUT={material_inp}", f"*SOLID SECTION, ELSET=EALL, MATERIAL={nazwa}",
          "*STEP, INC=200" if plast else "*STEP", "*STATIC", "0.05, 1.0" if plast else "1.0, 1.0",
          "*BOUNDARY", "X0, 1, 1", "Y0, 2, 2", "Z0, 3, 3", f"XL, 1, 1, {eps * L!r}",
          "*NODE PRINT, NSET=XL", "RF", "*NODE PRINT, NSET=YL", "U", "*EL PRINT, ELSET=EALL", "S"]
    if plast:
        s += ["*EL PRINT, ELSET=EALL", "PE"]
    s += ["*END STEP"]
    return "\n".join(s) + "\n"


NAGLOWEK_DAT = re.compile(r"^\s*(.+?)\s*\(([^)]*)\)\s*for set\s+(\S+)\s+and time\s+(\S+)")


def czytaj_dat(path: Path) -> dict:
    """Bloki .dat ccx: {(nazwa, zbiór): [(czas, wiersze liczb)]}; wiersz = lista float (pierwsze kolumny to numery)."""
    bloki: dict = {}
    akt = None
    for linia in path.read_text(encoding="utf-8", errors="replace").splitlines():
        h = NAGLOWEK_DAT.match(linia)
        if h:
            klucz = f"{h.group(1).strip()}|{h.group(3)}"
            akt = []
            bloki.setdefault(klucz, []).append({"czas": float(h.group(4)), "wiersze": akt})
            continue
        if akt is not None and linia.strip():
            try:
                akt.append([float(v) for v in linia.split()])
            except ValueError:
                akt = None
    return bloki


def _ostatni(bloki: dict, nazwa: str, zbior: str) -> dict:
    return bloki[f"{nazwa}|{zbior}"][-1]


def wynik_ccx(d: Path, job: str, plast: bool) -> dict:
    b = czytaj_dat(d / f"{job}.dat")
    rf = _ostatni(b, "forces", "XL")
    uy = _ostatni(b, "displacements", "YL")
    st = _ostatni(b, "stresses", "EALL")
    F = sum(w[1] for w in rf["wiersze"])
    A = L_EL * L_EL
    eps = EPS_PLAST if plast else EPS_SPREZ
    u_y = [w[2] for w in uy["wiersze"]]
    out = {"czas_konc": rf["czas"], "F_x_N": F, "u_y_m": u_y, "sigma_xx_Pa": [w[2] for w in st["wiersze"]],
           "sigma_yy_Pa": [w[3] for w in st["wiersze"]], "liczba_przyrostow": len(b.get("forces|XL", [])), "eps_zad": eps}
    if not plast:
        out["E_ef_Pa"] = F / (A * eps)
        out["nu_ef"] = -(sum(u_y) / len(u_y)) / L_EL / eps
    else:
        out["pe"] = [w[2] for w in _ostatni(b, "equivalent plastic strain", "EALL")["wiersze"]]
    return out


def uruchom_ccx(d: Path, stal: m.Stal, plast: bool) -> dict:
    job = "plast" if plast else "sprez"
    d.mkdir(parents=True, exist_ok=True)
    eks = m.eksport_ccx(stal, d / "material.inp")
    (d / f"{job}.inp").write_text(deck_elementu(EPS_PLAST if plast else EPS_SPREZ, plast), encoding="utf-8", newline="\n")
    w = _wsl(["ccx", str(_wslp(d)), job], timeout=600, skrypt=SKRYPT)
    v = re.search(r"ccx=(.*)", w["wyjscie"])
    r = {"eksport": eks, "wsl": {k: w[k] for k in ("kod", "czas_s")}, "ccx": v.group(1).strip() if v else None}
    if w["kod"] != 0 or not (d / f"{job}.dat").exists():
        r.update(status="BLAD_SOLVERA", wyjscie=w["wyjscie"][-800:])
        return r
    try:
        r.update(status="OK", **wynik_ccx(d, job, plast))
    except (KeyError, IndexError, ValueError, ZeroDivisionError) as e:
        r.update(status="BLAD_ODCZYTU", komunikat=repr(e))
    return r


def _wslp(p: Path) -> str:
    from .cfd import wslpath
    return wslpath(p)


def odczyt_foam(case: Path) -> dict:
    w = _wsl(["foam", _wslp(case)], timeout=300, skrypt=SKRYPT)
    od = dict(re.findall(r"^([\w/]+)=(.*)$", w["wyjscie"], re.M))
    return {"wsl": {k: w[k] for k in ("kod", "czas_s")}, "odczyt": od}


def _probuj(fn) -> dict:
    try:
        return {"odmowa": False, "wynik": fn()}
    except m.MaterialError as e:
        return {"odmowa": True, "kod": e.kod, "material": e.material, "wielkosc": e.wielkosc, "komunikat": str(e)}


def _rel(p: Path, out: Path) -> str:
    return p.relative_to(out).as_posix()


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K05.4-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = runs / run_id
    out.mkdir(parents=True, exist_ok=False)
    wej = {}
    for sub in ("T04", "T38"):
        for p in sorted((FX / sub).rglob("*.json")):
            dst = out / "wejscia" / sub / p.relative_to(FX / sub)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dst)
            wej[f"inputs/fixture_TECH/{sub}/{p.relative_to(FX / sub).as_posix()}"] = sha256_file(p)
    shomate = json.loads((FX / "T04" / "shomate_S17.json").read_text(encoding="utf-8"))
    zrodla = {v["plik"]: sha256_file(ROOT / v["plik"]) for v in shomate["skladniki"].values()}

    # ---------- T04: karta gazu i funkcje ----------
    spec = json.loads((FX / "T04" / "gaz_spec.json").read_text(encoding="utf-8"))
    karta = m.karta_gazu_z_shomate(spec, shomate)
    (out / "T04").mkdir()
    (out / "T04" / "karta_gazu.json").write_text(json.dumps(karta, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    gaz, braki = m.wczytaj_gaz(json.loads((out / "T04" / "karta_gazu.json").read_text(encoding="utf-8")))
    t04 = {"karta": "T04/karta_gazu.json", "braki": braki, "przyjeta": gaz is not None, "sklad_molowy": karta["sklad_molowy"]}
    t38: dict = {"R_karty_CFD": 287.0}
    if gaz is not None:     # karta odrzucona → brak ocen gazu; rozstrzygają testy kryteriów (przebieg się nie wywraca)
        def _wezel(T: float) -> dict:
            try:
                return {"T_K": float(T), "status": "OK", "cp": gaz.cp(T), "h": gaz.wartosc("h", T), "cv": gaz.cv(T),
                        "gamma": gaz.gamma(T), "mu": gaz.mu, "k": gaz.k(T)}
            except m.MaterialError as e:
                return {"T_K": float(T), "status": "BLOCKED", "kod": e.kod, "komunikat": str(e)}
        srodki = []
        for a, b in zip(gaz.T[:-1], gaz.T[1:]):
            Tm = float((a + b) / 2)
            ref = sum(x * m.shomate(shomate["skladniki"][s]["segmenty"], Tm)[0] for s, x in karta["sklad_molowy"].items()) / gaz.M
            srodki.append({"T_K": Tm, "cp_interp": gaz.cp(Tm), "cp_shomate": ref, "e_wzgl": gaz.cp(Tm) / ref - 1})
        t04.update({"material": gaz.nazwa, "M_g_mol": gaz.M * 1000, "R_J_kgK": gaz.R, "zakres_T_K": list(gaz.zakres),
                    "wezly": [_wezel(T) for T in gaz.T],
                    "punkty": {"cp": gaz.ocen("cp", T_PUNKTY), "h": gaz.ocen("h", T_PUNKTY)}, "poza": gaz.ocen("cp", T_POZA),
                    "interpolacja_srodki_info": srodki, "max_e_interp_info": max(abs(s["e_wzgl"]) for s in srodki)})

        # ---------- T38: EOS, OpenFOAM ----------
        t38.update({"EOS": [{"p_Pa": p, "T_K": T, **_probuj(lambda p=p, T=T: gaz.rho(p, T))} for p, T in EOS_STANY],
                    "EOS_bledne": {"p0": _probuj(lambda: gaz.rho(0.0, 300.0)), "T_poza": _probuj(lambda: gaz.rho(1e5, 2500.0))},
                    "e_R_wobec_287": gaz.R / 287.0 - 1})
        for s in t38["EOS"]:
            s["rho"] = s.pop("wynik", None)
        foam = out / "T38" / "foam"
        t38["foam"] = {"eksport": m.eksport_openfoam(gaz, T_REF, foam / "constant" / "thermophysicalProperties"),
                       "plik": _rel(foam / "constant" / "thermophysicalProperties", out), **odczyt_foam(foam)}
        poza = out / "T38" / "foam_poza"
        t38["foam_poza"] = {**_probuj(lambda: m.eksport_openfoam(gaz, T_REF_POZA, poza / "constant" / "thermophysicalProperties")),
                            "T_ref_K": T_REF_POZA, "plik_istnieje": (poza / "constant" / "thermophysicalProperties").exists()}

    # ---------- T38: stal, CCX ----------
    kst = json.loads((FX / "T38" / "stal.json").read_text(encoding="utf-8"))
    stal, bs = m.wczytaj_stal(kst)
    t38["stal"] = {"braki": bs, "przyjeta": stal is not None}
    t38["ccx"] = {}
    if stal is not None:
        t38["stal"].update({"material": stal.nazwa, "E_Pa": stal.E, "nu": stal.nu, "rho": stal.rho, "krzywa_Pa": stal.krzywa,
                            "zakres_T_K": list(stal.zakres)})
        for plast in (False, True):
            if plast and stal.krzywa is None:
                continue
            d = out / "T38" / "ccx" / ("plastyczny" if plast else "sprezysty")
            t38["ccx"]["plastyczny" if plast else "sprezysty"] = {"katalog": _rel(d, out), **uruchom_ccx(d, stal, plast)}

    # ---------- karty błędne ----------
    bledne = {}
    for g in BLEDNE_G:
        k = json.loads((FX / "T04" / "bledne" / f"{g}.json").read_text(encoding="utf-8"))
        obj, b = m.wczytaj_gaz(k)
        bledne[g] = {"braki": b, "przyjeta": obj is not None, "eksport_foam": None}
        if obj is not None:
            bledne[g]["eksport_foam"] = m.eksport_openfoam(obj, T_REF, out / "T38" / "bledne" / g / "constant" / "thermophysicalProperties")
    for s in BLEDNE_S:
        k = json.loads((FX / "T38" / "bledne" / f"{s}.json").read_text(encoding="utf-8"))
        obj, b = m.wczytaj_stal(k)
        r = {"braki": b, "przyjeta_sprezyscie": obj is not None, "plastycznosc": None, "ccx_sprezysty": None}
        if obj is not None:
            pl = _probuj(obj.plastycznosc)
            r["plastycznosc"] = {"status": "BLOCKED", **pl} if pl["odmowa"] else {"status": "OK"}
            d = out / "T38" / "bledne" / s / "ccx_sprezysty"
            r["ccx_sprezysty"] = {"katalog": _rel(d, out), **uruchom_ccx(d, obj, False)}
        bledne[s] = r
    t38["bledne"] = bledne

    res = {"run_id": run_id, "etap": "K05.4", "testy": ["T04", "T38"], "rodzaj": "TECH",
           "czas_start": t0.isoformat(timespec="seconds"), "czas_koniec": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
           "kod_sha256": code_hash(), "wersje": env_versions(), "specyfikacja": SPEC_REL,
           "specyfikacja_sha256": sha256_file(ROOT / SPEC_REL), "wejscia_sha256": wej, "zrodla_sha256": zrodla,
           "skrypt_wsl_sha256": sha256_file(ROOT / SKRYPT), "T04": t04, "T38": t38}
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        wykres(out, res, shomate, karta)
    except Exception as e:  # wykres nie może wywrócić przebiegu — oceniają testy kryteriów
        (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    return out


def wykres(out: Path, r: dict, shomate: dict, karta: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    t = r["T04"]
    M = t["M_g_mol"] / 1000
    TT = np.linspace(300, 2600, 400)        # Shomate Ar od 298 K
    ref = [sum(x * m.shomate(shomate["skladniki"][s]["segmenty"], T)[0] for s, x in karta["sklad_molowy"].items()) / M for T in TT]
    ax[0].plot(TT, ref, color="0.6", lw=1, label="Shomate NIST S17 (mieszanina)")
    ax[0].plot([w["T_K"] for w in t["wezly"]], [w["cp"] for w in t["wezly"]], "o", ms=4, label="karta M05: węzły")
    lo, hi = t["zakres_T_K"]
    ax[0].axvspan(lo, hi, color="tab:blue", alpha=0.06, label=f"zakres karty {lo:.0f}–{hi:.0f} K")
    for p in t["poza"]:
        if p["status"] == "BLOCKED" and p["T_K"] == p["T_K"]:
            ax[0].axvline(p["T_K"], color="tab:red", ls=":", lw=1)
    ax[0].text(0.02, 0.97, "czerwone: T poza zakresem → E_POZA_ZAKRESEM\n(299,9; 2000,1; 3500 K; 0 K)", transform=ax[0].transAxes,
               va="top", fontsize=8, color="tab:red")
    ax[0].set(xlabel="T [K]", ylabel="cₚ [J/(kg·K)]", title=f"T04: {t['material']}, R = {t['R_J_kgK']:.4f} J/(kg·K)")
    ax[0].legend(fontsize=8, loc="lower right")
    s = r["T38"]["stal"]
    E = s["E_Pa"]
    (sy, _), (s2, e2) = s["krzywa_Pa"][0], s["krzywa_Pa"][-1]
    H = (s2 - sy) / e2
    eps = np.linspace(0, 3e-3, 200)
    sig = np.where(eps * E <= sy, eps * E, (sy + H * eps) / (1 + H / E))
    ax[1].plot(eps * 1e3, sig / 1e6, color="0.4", label="karta: E, σ_y, H (jednoosiowo)")
    c = r["T38"]["ccx"]
    for k, mk in (("sprezysty", "s"), ("plastyczny", "D")):
        if c[k].get("status") == "OK":
            ax[1].plot(c[k]["eps_zad"] * 1e3, np.mean(c[k]["sigma_xx_Pa"]) / 1e6, mk, ms=8, label=f"ccx C3D8: {k}")
    ax[1].set(xlabel="ε [‰]", ylabel="σ_xx [MPa]", title=f"T38: {s['material']} w CCX (E = {E:.3g} Pa, ν = {s['nu']})")
    ax[1].legend(fontsize=8)
    ax[2].axis("off")
    cs, cp = c["sprezysty"], c["plastyczny"]
    lin = [f"Przebieg {r['run_id']} (TECH)", "",
           f"cₚ(300 K) = {t['wezly'][0]['cp']:.3f} J/(kg·K), γ = {t['wezly'][0]['gamma']:.5f}",
           f"interpolacja: max |e| w środkach przedziałów {t['max_e_interp_info'] * 100:.3f}% (info)",
           f"OpenFOAM: Cp = {r['T38']['foam']['odczyt'].get('mixture/thermodynamics/Cp')}, molWeight = "
           f"{r['T38']['foam']['odczyt'].get('mixture/specie/molWeight')}",
           f"ccx sprężysty: E_ef = {cs.get('E_ef_Pa', float('nan')):.6g} Pa, ν_ef = {cs.get('nu_ef', float('nan')):.6f}",
           f"ccx plastyczny: σ = {np.mean(cp.get('sigma_xx_Pa', [np.nan])):.6g} Pa, ε_pl = {np.mean(cp.get('pe', [np.nan])):.5g}", "",
           "Karty błędne (braki: materiał / wielkość / kod):"]
    for k, v in r["T38"]["bledne"].items():
        lin.append(f"  {k}: " + ", ".join(f"{b['wielkosc']} {b['kod']}" for b in v["braki"])
                   + ("  → ccx sprężysty wykonany" if v.get("ccx_sprezysty") else ""))
    ax[2].text(0, 1, "\n".join(lin), va="top", fontsize=8.5, family="monospace")
    fig.tight_layout()
    fig.savefig(out / "K05_4_przebieg.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args()
    o = run(Path(a.runs))
    print(o)
