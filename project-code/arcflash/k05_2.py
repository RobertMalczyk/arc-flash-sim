"""Przebieg K05.2 — T06 Jednostka źródła CFD (M04, M08, M10; F05): stała moc 1 000 W, kₚ = 0,5, dwie objętości strefy
(0,1 i 0,3 m³) × dwie siatki (hex, tet) — q̇ᵥ zależy od objętości strefy, moc gazu (500 W) nie zależy od objętości ani siatki.

Uruchomienie:  python -X utf8 -m arcflash.k05_2 [--runs runs]
Kryteria: raporty/K05_2_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/T06_wzorzec.json, technical-oracles.json).
Łańcuch K05.1 (k05_1.galaz_cfd): siatka.zbuduj → cfd.importuj → strefa_po_imporcie → energia.normalizuj → cfd.przygotuj (z bramką mocy)
→ rhoPimpleFoam → verify.suma_zrodla + energia_pol. Przypadki błędne (D, N) to kopie plików przypadku w `bledne/`; solver w nich nie startuje.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

from . import cfd, energia, k05_1, luk, oss, siatka, verify
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

KARTY = {"V010": "inputs/fixture_TECH/T06/case_T06_V010.json", "V030": "inputs/fixture_TECH/T06/case_T06_V030.json"}
POWER_REL = "inputs/startowe/models/REF-BOX/power.csv"
SPEC_REL = "raporty/K05_2_specyfikacja.md"
IDS = ("V010_hex", "V010_tet", "V030_hex", "V030_tet")


def _moc_solvera(case: Path) -> dict:
    """Moc, którą raportuje solver: q̇ᵥ z fvOptions × objętość strefy z logu („selected N cell(s) with volume V”)."""
    fo = verify.czytaj_fvoptions(case / "constant" / "fvOptions")
    lg = cfd.log_solvera(case / "log.rhoPimpleFoam")
    q = [b for _, b in fo["tablica"]]
    P = [float(x) * lg["log_V_m3"] for x in q] if lg["log_V_m3"] is not None and fo["volumeMode"] == "specific" else None
    return {"q_v_fvOptions_W_m3": q, "log_N_komorek": lg["log_N_komorek"], "log_V_m3": lg["log_V_m3"], "P_log_W": P,
            "volumeMode": fo["volumeMode"]}


def tabela_niezaleznosci(cf: dict) -> dict:
    """Tabela 2 × 2 (objętość × siatka): q̇ᵥ, Σq̇ᵥΔV, P z logu solvera, ΔE z pól w ostatniej chwili; rozrzut względem średniej."""
    w = []
    for sid in IDS:
        c = cf.get(sid, {})
        if c.get("status") != "OBLICZONE":
            w.append({"id": sid, "status": c.get("status"), "kod": c.get("kod")})
            continue
        w.append({"id": sid, "status": "OBLICZONE", "V_strefy_m3": c["strefa"]["V_m3"], "n_komorek_strefy": c["strefa"]["n_komorek"],
                  "n_komorek_siatki": c["strefa"]["n_komorek_siatki"], "typ_siatki": c["siatka"]["typ"],
                  "q_v_W_m3": float(np.mean(c["zrodlo_M08"]["q_v_W_m3"])), "P_suma_W": float(np.mean(c["suma_zrodla"]["P_cfd_W"])),
                  "E_suma_J": c["suma_zrodla"]["E_cfd_J"], "P_log_W": float(np.mean(c["moc_solvera"]["P_log_W"] or [np.nan])),
                  "dE_pola_J": c["energia_pol"]["chwile"][-1]["dE_J"] if c["energia_pol"]["chwile"] else None})
    ok = [x for x in w if x["status"] == "OBLICZONE"]
    roz = lambda k: (max(x[k] for x in ok) - min(x[k] for x in ok)) if len(ok) == len(IDS) else None
    return {"wiersze": w, "rozrzut_P_suma_W": roz("P_suma_W"), "rozrzut_E_suma_J": roz("E_suma_J"), "rozrzut_P_log_W": roz("P_log_W"),
            "rozrzut_dE_pola_J": roz("dE_pola_J"),
            "q_v_razy_V_W": [x["q_v_W_m3"] * x["V_strefy_m3"] for x in ok]}


# ======================= przypadki błędne (kopie plików) =======================
def przypadki_bledne(out: Path, karta010: dict, rozd010: dict, case010: Path, karta030: dict, case030: Path, q_v010: float,
                     power: Path) -> dict:
    b = out / "bledne"
    b.mkdir()
    nazwa = karta010["strefa"]["nazwa"]
    kp = float(karta010["source"]["kp"])
    res = {}

    def odmowa(klucz, case, fn, opis):
        n0 = len(cfd.WYWOLANIA_SOLVERA)
        r = k05_1._probuj(fn)
        res[klucz] = {**{k: v for k, v in r.items() if k != "wynik"}, "starty_solvera": len(cfd.WYWOLANIA_SOLVERA) - n0,
                      "fvOptions_zapisany": (case / "constant" / "fvOptions").exists(), "case": k05_1._rel(case, out), "opis": opis}

    # D1 etykieta W/m3, wartość w W (q̇ᵥ = Q̇gaz = 500)
    c1 = k05_1._kopia_przypadku(case010, b / "D1_W_z_etykieta_Wm3" / "case")

    def d1():
        zr = energia.normalizuj(rozd010, cfd.strefa_po_imporcie(c1, nazwa))
        cfd.przygotuj(c1, karta010, dict(zr, q_v=np.asarray(rozd010["Q_gaz_W"], float).copy()))
        return cfd.uruchom(c1)
    odmowa("D1", c1, d1, "rekord M08 z etykietą W/m3, a q̇ᵥ = Q̇gaz [W]")

    # D2 normalizacja na objętość jednej komórki (etykieta „siatka po imporcie” zachowana — M08 tego nie widzi)
    c2 = k05_1._kopia_przypadku(case010, b / "D2_V_jednej_komorki" / "case")

    def d2():
        st = cfd.strefa_po_imporcie(c2, nazwa)
        V1 = float(oss.read_foam_scalar_field(c2 / "0" / "V")[st["komorki"][0]])
        zr = energia.normalizuj(rozd010, dict(st, V_m3=V1))
        cfd.przygotuj(c2, karta010, zr)
        return cfd.uruchom(c2)
    odmowa("D2", c2, d2, "q̇ᵥ = Q̇gaz / V pierwszej komórki strefy")

    # N: fvOptions zapisany z pominięciem adaptera (ręcznie / obce narzędzie), wykrycie po imporcie przez verify
    def n_case(klucz, src, opis, q_fn):
        c = k05_1._kopia_przypadku(src, b / klucz / "case")
        st = cfd.strefa_po_imporcie(c, nazwa)
        q = q_fn(c, st)
        zr = {"t_s": rozd010["t_s"], "q_v": np.full(len(rozd010["t_s"]), float(q)), "strefa": nazwa, "n_komorek": st["n_komorek"],
              "V_strefy_m3": st["V_m3"]}
        t = np.asarray(rozd010["t_s"], float)
        (c / "constant" / "fvOptions").write_text(cfd._fvoptions(zr, float(t[0]), float(t[-1]), float(karta010["cfd"]["dt_s"])),
                                                  encoding="utf-8", newline="\n")
        res[klucz] = {"suma": verify.suma_zrodla(c, power, kp), "case": k05_1._rel(c, out), "q_v_W_m3": float(q),
                      "V_strefy_m3": st["V_m3"], "opis": opis}

    Q = float(np.mean(rozd010["Q_gaz_W"]))
    n_case("N1a", case010, "500 (W) wpisane jako q̇ᵥ, specific, strefa 0,1 m³", lambda c, st: Q)
    n_case("N1b", case030, "500 (W) wpisane jako q̇ᵥ, specific, strefa 0,3 m³", lambda c, st: Q)
    n_case("N2", case030, "q̇ᵥ ze strefy 0,1 m³ użyte na strefie 0,3 m³", lambda c, st: q_v010)
    n_case("N3", case010, "q̇ᵥ = Q̇gaz / V jednej komórki",
           lambda c, st: Q / float(oss.read_foam_scalar_field(c / "0" / "V")[st["komorki"][0]]))
    return res


# ======================= przebieg =======================
def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"K05.2-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    power = ROOT / POWER_REL
    import scipy
    res = {"run_id": run_id, "stage": "K05", "increment": "K05.2 T06 Jednostka źródła CFD", "rodzaj": "TECH", "started": t0.isoformat(),
           "code_sha256": kod, "env": env_versions() | {"scipy": scipy.__version__}, "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {r: sha256_file(ROOT / r) for r in list(KARTY.values()) + [POWER_REL, cfd.SKRYPT_REL] + k05_1.SZABLON_RELS},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k05_2"] + sys.argv[1:]), "cfd": {}}
    karty, rozdz = {}, {}
    for tag, rel in KARTY.items():
        karty[tag] = siatka.wczytaj_karte(ROOT / rel)
        k = karty[tag]
        rozdz[tag] = energia.rozdziel(luk.replay_karta(ROOT / rel), k["source"]["kp"], k["strefa"]["nazwa"], k["source"]["kp_zrodlo"])
        for spec in k["siatki"]:
            r = k05_1._probuj(lambda: k05_1.galaz_cfd(out, k, spec, rozdz[tag], power))
            c = r["wynik"] if not r["odmowa"] else {"status": "ODMOWA", **r}
            c["objetosc"] = tag
            if c.get("status") == "OBLICZONE":
                c["moc_solvera"] = _moc_solvera(out / c["case"])
            res["cfd"][spec["id"]] = c
    res["niezaleznosc"] = tabela_niezaleznosci(res["cfd"])
    a, b_ = res["cfd"].get("V010_hex", {}), res["cfd"].get("V030_hex", {})
    if a.get("status") == "OBLICZONE" and b_.get("status") == "OBLICZONE":
        res["bledne"] = przypadki_bledne(out, karty["V010"], rozdz["V010"], out / a["case"], karty["V030"], out / b_["case"],
                                         float(np.mean(a["zrodlo_M08"]["q_v_W_m3"])), power)
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()
                           and (p.suffix in (".msh", ".json", ".csv") or p.name in ("fvOptions", "cellZones", "V", "C", "p", "T", "U", "controlDict",
                                                                                    "thermophysicalProperties") or p.name.startswith("log."))}
    try:
        _plot(out, res, karty)
    except Exception as ex:  # wykres nie jest kryterium
        res["wykres_blad"] = repr(ex)
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(k05_1._jsonable(res), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def _plot(out: Path, res: dict, karty: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 4, figsize=(20, 10))
    for i, sid in enumerate(IDS):
        a, c = ax[0, i], res["cfd"].get(sid, {})
        k = karty[sid[:4]]
        if "strefa" not in c:
            a.set_title(f"{sid}: {c.get('status')} {c.get('kod', '')}")
            continue
        case = out / c["case"]
        st = cfd.strefa_po_imporcie(case, k["strefa"]["nazwa"])
        C = verify._pole(case / "0" / "C", st["n_komorek_siatki"], wektor=True)
        h = float(c["siatka"]["h_m"])
        sel = np.abs(C[:, 2] - 0.25) <= 0.5 * h
        w = np.zeros(C.shape[0], bool)
        w[st["komorki"]] = True
        a.scatter(C[sel & ~w, 0], C[sel & ~w, 1], s=6, c="0.7", label="gaz_poza_strefa")
        a.scatter(C[sel & w, 0], C[sel & w, 1], s=6, c="C3", label="strefa_luku")
        x0 = k["strefa"]["origin_m"][0]
        for x in (x0, x0 + k["strefa"]["dims_m"][0]):
            a.axvline(x, color="k", lw=0.8)
        a.set(aspect="equal", xlim=(0, 1), ylim=(0, 1), xlabel="x [m]", ylabel="y [m]",
              title=f"{sid}: {st['n_komorek']}/{st['n_komorek_siatki']} kom., V_strefy = {st['V_m3']:.6f} m³\n"
                    f"q̇ᵥ = {np.mean(c['zrodlo_M08']['q_v_W_m3']):.3f} W/m³, Σq̇ᵥΔV = {np.mean(c['suma_zrodla']['P_cfd_W']):.3f} W")
        a.legend(fontsize=7, loc="lower right")
    ok = [w for w in res["niezaleznosc"]["wiersze"] if w["status"] == "OBLICZONE"]
    # q̇ᵥ wobec 1/V
    a = ax[1, 0]
    vv = np.linspace(0.08, 0.35, 100)
    a.plot(vv, 500.0 / vv, "k-", lw=0.8, label="kₚP / V = 500 W / V")
    for w, mk in zip(ok, "osos"):
        a.plot(w["V_strefy_m3"], w["q_v_W_m3"], mk, ms=9, mfc="none", label=w["id"])
    a.set(xlabel="V strefy po imporcie [m³]", ylabel="q̇ᵥ [W/m³]", title="q̇ᵥ zależy od objętości strefy")
    a.legend(fontsize=7)
    # moc gazu 2 × 2
    a = ax[1, 1]
    x = np.arange(len(ok))
    a.bar(x - 0.27, [w["P_suma_W"] for w in ok], 0.27, label="Σq̇ᵥΔV z plików (verify)")
    a.bar(x, [w["P_log_W"] for w in ok], 0.27, label="q̇ᵥ · V z logu solvera")
    a.bar(x + 0.27, [w["dE_pola_J"] / 0.1 for w in ok], 0.27, label="ΔE z pól / 0,1 s")
    a.axhline(500 * 1.005, color="r", lw=0.6, ls="--")
    a.axhline(500 * 0.995, color="r", lw=0.6, ls="--", label="500 W ± 0,5%")
    a.set(xticks=x, xticklabels=[w["id"] for w in ok], ylabel="P gazu [W]", ylim=(480, 520),
          title="Moc gazu nie zależy od objętości ani siatki")
    a.legend(fontsize=7)
    # ΔE(t)
    a = ax[1, 2]
    tt = np.linspace(0, 0.1, 11)
    a.plot(tt, 500 * tt, "k-", lw=0.8, label="kₚ∫P dt = 500 W · t")
    for sid, mk in zip(IDS, "osos"):
        e = res["cfd"].get(sid, {}).get("energia_pol")
        if e:
            a.plot([w["t_s"] for w in e["chwile"]], [w["dE_J"] for w in e["chwile"]], mk, ms=7, mfc="none", label=f"{sid}: e {e['e_max']:.1e}")
    a.set(xlabel="t [s]", ylabel="ΔE gazu [J]", title="Energia gazu z pól solvera, limit 0,5%")
    a.legend(fontsize=7)
    # werdykty
    a = ax[1, 3]
    a.axis("off")
    n = res["niezaleznosc"]
    f_ = lambda v: "brak" if v is None else f"{v:.1e}"
    lin = [f"rozrzut 4 przypadkow: suma qv*dV {f_(n['rozrzut_P_suma_W'])} W, log solvera {f_(n['rozrzut_P_log_W'])} W,",
           f"  dE(0,1 s) z pol {f_(n['rozrzut_dE_pola_J'])} J (limit 0,5% = 2,5 W / 0,25 J)", ""]
    for sid in IDS:
        c = res["cfd"].get(sid, {})
        if "suma_zrodla" in c:
            lin.append(f"{sid}: suma e_P {c['suma_zrodla']['e_P']:.1e} e_E {c['suma_zrodla']['e_E']:.1e}; "
                       f"pola e {c['energia_pol']['e_max']:.1e}; bramka e {c['przygotowanie']['kontrola_mocy']['e']:.0e}")
        else:
            lin.append(f"{sid}: {c.get('status')} {c.get('kod', '')}")
    lin.append("")
    for k_, v in (res.get("bledne") or {}).items():
        lin.append(f"{k_}: " + (f"odmowa {v.get('kod')}, starty solvera {v.get('starty_solvera')}" if "odmowa" in v
                                else f"{v['suma']['status']} {v['suma']['kod']} (P {np.mean(v['suma']['P_cfd_W']):.1f} W)"))
    a.text(0, 1, "\n".join(lin), va="top", family="monospace", fontsize=7)
    fig.suptitle(f"K05.2 / T06 — {out.name} (TECH; stała moc 1000 W z power.csv REF-BOX, kₚ 0,5)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "K05_2_przebieg.png", dpi=105)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    out = run(Path(a.runs))
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
