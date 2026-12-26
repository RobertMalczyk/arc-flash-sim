"""Przebieg K15.6a (C5, część 1) — karta, geometria i siatki przypadku „bliżej NIST” (V3-C5): T02, T37.

Uruchomienie:  python -X utf8 -m arcflash.k15_6a [--runs runs]
Kryteria: raporty/K15_6a_specyfikacja.md. Obliczenia i kontrole przez odebrane funkcje K15.2a i K15.2b; nowe są tylko: reguła doboru
parametrów (R1), porównanie z kartami V3 (R2), rozmiar siatki przy otworze przegrody (S1) i sam przebieg.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import datetime as dt
import json
import math
import sys
from pathlib import Path

from . import cfd, encje, k05_3, k15_2a, k15_2b
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

D = "inputs/przypadki/V3-C5/"
KARTA_REL, SIATKI_REL, CFD_REL, KLAPA_REL = D + "karta.json", D + "siatki.json", D + "cfd.json", D + "klapa.json"
V3_KARTA_REL = "zrodla/karty_V3/DEMO-V3.json"
V3_CFD_REL = "inputs/przypadki/V3-DEMO/cfd_B3.json"
V3_KLAPA_REL = "inputs/przypadki/V3-DEMO/klapa_B3_pola1ms.json"
SPEC_REL = "raporty/K15_6a_specyfikacja.md"
SPEC_WSP_REL = "raporty/K15_6_specyfikacja.md"
ETYKIETA = "wariant scenariusza, nie walidacja; NIST = rodzina znana; EXP BLOCKED"
TOL = 1e-9
E_LUKU_J, T_KEMA_S = 21.0e6, 2.05          # K15.6 §3: „Arc energy” KEMA, s. 236 TN 2188
GL_LUKU_M, BOK_OTWORU_M, KROK_LUKU_S = 0.7, 0.1, 5e-3
MIN_SCIAN_OTWORU = 25                      # S1: 5 × 5
OTWOR = ("otwor_przegrody_wyl", "otwor_przegrody_luk")
# R2: jedyne liście, którymi C5 może się różnić od V3 (wartości sprawdza R1)
ROZNICE = {
    "karta": {"przedzialy/przegroda_y_m", "przedzialy/przedzial_wylacznika/y_do_m", "przedzialy/przedzial_luku/y_od_m", "otwor_przegrody/bok_m",
              "klapa/srodek_xy_m/1", "klapa/os_zawiasu/punkt_m/1", "sondy/S1_wyl/punkt_m/1", "sondy/S2_luk/punkt_m/1", "sondy/S4_otoczenie/punkt_m/1"},
    "cfd": {"scenariusz_mocy/P_W", "scenariusz_mocy/t_do_s", "strefa_zrodla/srodek_m/1"},
    "klapa": set()}
SEKCJE_CFD = ("kp", "fluid", "scenariusz_mocy", "zakres_sprawdzony_Bprim", "strefa_zrodla", "otwor_przegrody", "cfd", "sondy", "panel_obciazenie")
SEKCJE_KLAPA = ("port", "zrodlo", "cfd", "biegi")
OPISOWE = {"pochodzenie", "zrodlo_mocy", "polozenia", "uwaga"}


class K156aError(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


def _j(root: Path, rel: str) -> dict:
    return json.loads((Path(root) / rel).read_text(encoding="utf-8"))


def _status(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


# ======================= R1, R2 =======================
def czas_luku(P: float, V_strefy: float, V_przedzialu: float, zakres: dict) -> float:
    """Największa wielokrotność 5 ms, dla której gęstości energii mieszczą się w zakresie sprawdzonym schematu B′."""
    gora = min(zakres["E_na_V_strefy_MJ_m3"][1] * 1e6 * V_strefy, zakres["E_na_V_przedzialu_kJ_m3"][1] * 1e3 * V_przedzialu) / P
    return math.floor(gora / KROK_LUKU_S + 1e-9) * KROK_LUKU_S


def regula(k: dict, kb: dict) -> dict:
    """R1: wartości z reguły K15.6 §3 wobec wartości kart; różnica > 1e-9 → E_REGULA."""
    p = {n: v["wartosc"] for n, v in k["pola"].items()}
    W, L, H = p["geometria.zewnetrzne_m"]
    yp, P = L - GL_LUKU_M, E_LUKU_J / T_KEMA_S
    ys = 0.5 * (yp + L)
    t_l = czas_luku(P, kb["strefa_zrodla"]["bok_m"] ** 3, W * H * GL_LUKU_M, kb["zakres_sprawdzony_Bprim"])
    pz, kl, s, sc = p["przedzialy"], p["klapa"], p["sondy"], kb["scenariusz_mocy"]
    pary = {"moc łuku [W]": (P, sc["P_W"]), "początek łuku [s]": (0.0, sc["t_od_s"]), "koniec łuku [s]": (t_l, sc["t_do_s"]),
            "przegroda y [m]": (yp, pz["przegroda_y_m"]), "przedział wyłącznika do [m]": (yp, pz["przedzial_wylacznika"]["y_do_m"]),
            "przedział łuku od [m]": (yp, pz["przedzial_luku"]["y_od_m"]), "bok otworu [m]": (BOK_OTWORU_M, p["otwor_przegrody"]["bok_m"]),
            "środek klapy y [m]": (ys, kl["srodek_xy_m"][1]), "oś zawiasu y [m]": (ys - kl["L_m"] / 2, kl["os_zawiasu"]["punkt_m"][1]),
            "środek strefy łuku y [m]": (ys, kb["strefa_zrodla"]["srodek_m"][1]), "S1 y [m]": (yp / 2, s["S1_wyl"]["punkt_m"][1]),
            "S2 y [m]": (ys, s["S2_luk"]["punkt_m"][1]), "S4 y [m]": (ys, s["S4_otoczenie"]["punkt_m"][1])}
    out = {n: {"regula": a, "karta": b, "e": abs(a - b) / max(abs(a), 1.0)} for n, (a, b) in pary.items()}
    zle = [f"{n}: karta {v['karta']!r}, reguła {v['regula']!r}" for n, v in out.items() if not v["e"] <= TOL]
    if zle:
        raise K156aError("E_REGULA", "; ".join(zle))
    return {"status": "PASS", "wartosci": out, "E_na_V_strefy_MJ_m3": P * t_l / kb["strefa_zrodla"]["bok_m"] ** 3 / 1e6,
            "E_na_V_przedzialu_kJ_m3": P * t_l / (W * H * GL_LUKU_M) / 1e3}


def liscie(d, pre: str = "") -> dict:
    """Karta → {ścieżka: wartość}; listy rozwijane po indeksie, pola opisowe pominięte."""
    if isinstance(d, dict):
        return {k: v for n, x in d.items() if n not in OPISOWE for k, v in liscie(x, f"{pre}{n}/").items()}
    if isinstance(d, list):
        return {k: v for i, x in enumerate(d) for k, v in liscie(x, f"{pre}{i}/").items()}
    return {pre[:-1]: d}


def reszta_jak_v3(nowe: dict, v3: dict) -> dict:
    """R2: zbiór różniących się liści = dozwolony (ROZNICE); inny → E_INNE_NIZ_V3."""
    out, zle = {}, []
    for n in ROZNICE:
        a, b = nowe[n], v3[n]
        if n == "karta":
            a, b = ({p: v["wartosc"] for p, v in x["pola"].items()} for x in (a, b))
        else:
            a, b = ({s: x.get(s) for s in (SEKCJE_CFD if n == "cfd" else SEKCJE_KLAPA)} for x in (a, b))
        la, lb = liscie(a), liscie(b)
        roz = {p for p in la.keys() | lb.keys() if p not in la or p not in lb or la[p] != lb[p] or type(la[p]) is not type(lb[p])}
        out[n] = {"n_lisci": len(la), "rozne": {p: [lb.get(p), la.get(p)] for p in sorted(roz)}}
        zle += [f"{n}: {p}" for p in sorted(roz ^ ROZNICE[n])]
    if zle:
        raise K156aError("E_INNE_NIZ_V3", f"różnice wobec V3 inne niż dozwolone: {zle}")
    return {"status": "PASS", "karty": out}


def karty(root: Path) -> tuple[dict, dict]:
    return ({n: _j(root, r) for n, r in (("karta", KARTA_REL), ("cfd", CFD_REL), ("klapa", KLAPA_REL))},
            {n: _j(root, r) for n, r in (("karta", V3_KARTA_REL), ("cfd", V3_CFD_REL), ("klapa", V3_KLAPA_REL))})


def przypadki_kart(nowe: dict, v3: dict) -> dict:
    """X1–X6: karty błędne odrzucone przed eksportem."""
    def ust(n, *sc):
        def f(d):
            x = d[n]
            for s in sc[:-2]:
                x = x[s]
            x[sc[-2]] = sc[-1]
        return f
    pz = ("karta", "pola", "przedzialy", "wartosc")
    zad = {"X1": ("E_REGULA", "moc 10,5 MW", ust("cfd", "scenariusz_mocy", "P_W", 10.5e6)),
           "X2": ("E_REGULA", "łuk 80 ms", ust("cfd", "scenariusz_mocy", "t_do_s", 0.08)),
           "X3": ("E_REGULA", "przegroda +1 cm", ust(*pz, "przegroda_y_m", 1.3293)),
           "X4": ("E_REGULA", "środek klapy z V3", ust("karta", "pola", "klapa", "wartosc", "srodek_xy_m", [0.4572, 1.50965])),
           "X5": ("E_INNE_NIZ_V3", "Cd klapy 0,7", ust("klapa", "port", "Cd", 0.7)),
           "X6": ("E_INNE_NIZ_V3", "gaz z γ 1,3", ust("cfd", "fluid", "gamma", 1.3))}
    res = {}
    for x, (ocz, opis, f) in zad.items():
        d = copy.deepcopy(nowe)
        f(d)
        try:
            regula(d["karta"], d["cfd"])
            reszta_jak_v3(d, v3)
            kod, msg = None, "przyjęta"
        except K156aError as e:
            kod, msg = e.kod, str(e)
        res[x] = {"opis": opis, "oczekiwany": ocz, "kod": kod, "komunikat": msg, "zgodny": kod == ocz}
    return {"status": _status(all(r["zgodny"] for r in res.values())), "przypadki": res, "n_zgodnych": sum(r["zgodny"] for r in res.values()), "n": len(res)}


# ======================= siatka =======================
@contextlib.contextmanager
def _siatka_otworu(h_otwor: float):
    """Na czas `k15_2b.eksport_cfd`: rozmiar h_otwor w narożnikach płatów otworu i ta sama siatka na obu jego płatach (jak K15.3c)."""
    import gmsh
    model, rozm = k15_2a.zbuduj_model, k15_2b.rozmiary_cfd

    def zbuduj(geo, *a, **k):
        g = model(geo, *a, **k)
        gmsh.model.mesh.setPeriodic(2, g[OTWOR[1]]["encje"], g[OTWOR[0]]["encje"], [float(i % 5 == 0) for i in range(16)])
        return g

    def rozmiary(geo, h_ob, h_ot):
        ile = rozm(geo, h_ob, h_ot)
        gmsh.option.setNumber("Mesh.MeshSizeMin", min(0.25 * h_ob, h_otwor))
        pl = next(p for p in geo["platy"] if p["nazwa"] == OTWOR[0])
        rogi = [(x, pl["wartosc"], z) for x in (pl["lo2"][0], pl["hi2"][0]) for z in (pl["lo2"][1], pl["hi2"][1])]
        n = 0
        for _, p in gmsh.model.getEntities(0):
            if any(math.dist(gmsh.model.getValue(0, p, []), r) <= k15_2a.TOL_BB for r in rogi):
                gmsh.model.mesh.setSize([(0, p)], h_otwor)
                n += 1
        if n != 8:
            raise K156aError("E_SIATKA", f"narożniki otworu: {n} punktów zamiast 8")
        return ile | {"otwor": n}

    k15_2a.zbuduj_model, k15_2b.rozmiary_cfd = zbuduj, rozmiary
    try:
        yield
    finally:
        k15_2a.zbuduj_model, k15_2b.rozmiary_cfd = model, rozm


def siatka_cfd(geo: dict, sc: dict, rama: dict, d: Path) -> dict:
    with _siatka_otworu(float(sc["h_otwor_m"])):
        return k15_2b.eksport_cfd(geo, sc, rama, d)


# ======================= przebieg =======================
def _plot(out: Path, res: dict, geo: dict, cf: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.collections import PolyCollection
    pm = encje.czytaj_polymesh(cf["case"])
    C = np.asarray(encje._pole_wektor(Path(cf["case"]) / "0" / "C", pm["n_cells"]))
    fig, ax = plt.subplots(1, 2, figsize=(15, 7))
    a, xc = ax[0], geo["klapa"]["srodek_xy_m"][0]
    for n, kol, lab in (("przedzial_wylacznika", "#1c7ed6", "przedział wyłącznika"), ("przedzial_luku", "#e03131", "przedział łuku"), ("otoczenie", "#868e96", "otoczenie")):
        c = C[pm["cellZones"][n]]
        c = c[np.abs(c[:, 0] - xc) < (0.3 if n == "otoczenie" else 0.05)]
        a.scatter(c[:, 1], c[:, 2], s=2, color=kol, label=f"{lab}: {pm['cellZones'][n].size} komórek")
    H, L, yp = geo["H"], geo["L"], geo["yp"]
    a.plot([0, L, L, 0, 0], [0, 0, H, H, 0], color="0.3", lw=0.8)
    op = next(p for p in geo["platy"] if p["nazwa"] == OTWOR[0])
    a.plot([yp, yp], [0, op["lo2"][1]], "0.3", lw=1.5), a.plot([yp, yp], [op["hi2"][1], H], "0.3", lw=1.5, label="przegroda z otworem 0,1 m")
    kl = geo["klapa"]
    a.plot([kl["srodek_xy_m"][1] - kl["L_m"] / 2, kl["srodek_xy_m"][1] + kl["L_m"] / 2], [H, H], "#1971c2", lw=5, label="klapa")
    a.plot([L, L], [geo["panel"]["naroza"][0][2], geo["panel"]["naroza"][2][2]], "#e8590c", lw=5, label="panel")
    a.plot([1.0, 1.0], [0, H], "0.6", ls=":", label="przegroda w przypadku V3")
    a.set(xlim=(-0.2, 2.3), ylim=(-0.1, 3.0), aspect="equal", xlabel="y [m]", ylabel="z [m]", title="Środki komórek w przekroju przez środek obudowy")
    a.legend(fontsize=8, loc="lower left")
    a, w = ax[1], cf["opis"]["encje"]
    for n, kol in ((OTWOR[0], "#2f9e44"), ("sciany_wyl", "0.7")):
        b = pm["boundary"][n]
        F = [pm["points"][f] for f in pm["faces"][b["startFace"]:b["startFace"] + b["nFaces"]]]
        a.add_collection(PolyCollection([f[:, [0, 2]] for f in F if np.all(np.abs(f[:, 1] - yp) < 1e-6)], facecolor="none", edgecolor=kol, lw=0.7))
    a.set(xlim=(0, geo["W"]), ylim=(0.65, 1.65), aspect="equal", xlabel="x [m]", ylabel="z [m]", title=f"Siatka przegrody: otwór (zielony) {w[OTWOR[0]]['n_scian']} ścian")
    fig.suptitle(f"C5: geometria i siatka ({cf['opis']['n_komorek']} komórek) — wariant scenariusza, nie walidacja   {res['run_id']}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "K15_6a.png", dpi=110)
    plt.close(fig)


def run(runs: Path, run_id: str | None = None, root: Path = ROOT) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"K15.6a-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    nowe, v3 = karty(root)
    wej = [KARTA_REL, SIATKI_REL, CFD_REL, KLAPA_REL, V3_KARTA_REL, V3_CFD_REL, V3_KLAPA_REL, nowe["karta"]["zrodlo"]["karta"], SPEC_REL, SPEC_WSP_REL,
           cfd.SKRYPT_NAZWANE_REL]
    sha = {r: sha256_file(Path(root) / r) for r in wej}
    res = {"run_id": run_id, "stage": "K15", "increment": "K15.6a (C5) karta, geometria i siatki przypadku „bliżej NIST” (T02, T37)", "rodzaj": "TECH",
           "etykieta": ETYKIETA, "started": t0.isoformat(), "code_sha256": kod, "env": env_versions(), "spec": {"file": SPEC_REL, "sha256": sha[SPEC_REL]},
           "wejscia_sha256": sha, "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k15_6a"] + sys.argv[1:]), "kontrole": {}}
    K = res["kontrole"]
    K["R1"], K["R2"] = regula(nowe["karta"], nowe["cfd"]), reszta_jak_v3(nowe, v3)
    res["X"] = przypadki_kart(nowe, v3)
    geo = k15_2a.wczytaj_karte(Path(root) / KARTA_REL, root)
    ks = _j(root, SIATKI_REL)
    sc, sf, rama = ks["CFD"], ks["FEA"], ks["rama"]
    res["siatki"] = {"CFD": sc, "FEA": sf}
    ex = k15_2a.eksport(geo, out / "model")
    A, B = k15_2a.odczyt_step(ex["step"], geo), k15_2a.odczyt_msh(ex["msh"], geo)
    g2, g3 = k15_2a.k2_k3(geo, A, B, k15_2a.wzorzec(geo))
    g4, g6 = k15_2a.k4(geo, B, ex["grupy"], list(k15_2b.PARY_PORTOW)), k15_2a.k6(geo)
    K["G1"] = {"status": _status(all(g["status"] == "PASS" for g in (g2, g3, g4, g6))), "objetosci": g2, "platy": g3, "grupy": g4, "polozenia": g6}
    cf = siatka_cfd(geo, sc, rama, out / "CFD")
    res["CFD"] = {"case": "CFD/case", "msh": f"CFD/gmsh/{cf['gmsh']['msh'].name}", "mesh_id": cf["opis"]["mesh_id"], "gmsh": cf["gmsh"]["gmsh"],
                  "punkty_rozmiar": cf["gmsh"]["punkty_rozmiar"], "import": {k: cf["import"][k] for k in ("kod", "czas_s", "checkMesh", "patchIntegrate")},
                  "encje": cf["opis"]["encje"], "pokrycie": cf["opis"]["pokrycie"]}
    K.update(k15_2b.kontrole_cfd(geo, cf))
    ns = [cf["opis"]["encje"][n]["n_scian"] for n in OTWOR]
    K["S1"] = {"status": _status(ns[0] == ns[1] >= MIN_SCIAN_OTWORU), "n_scian": dict(zip(OTWOR, ns)), "minimum": MIN_SCIAN_OTWORU}
    pf = k15_2b.siatka_panelu(geo, sf, out / "FEA" / "gmsh")
    fR = k15_2b.eksport_fea(out / "FEA" / "FEA_R.inp", pf, geo, sf, rama, False)
    fB = k15_2b.eksport_fea(out / "FEA" / "FEA_B.inp", pf, geo, sf, rama, True)
    K["K6"] = k15_2b.kontrola_fea(fR, fB, pf, k05_3.tozsamosc(out / "FEA" / "FEA_R.inp", out / "FEA" / "FEA_B.inp"))
    para = ks["para_panelu"]
    bp = encje.sprawdz_pare(cf["mapa"], fB["mapa"], para) if not (cf["bledy"] or fB["bledy"]) else [{"kod": "E_EKSPORT", "opis": "eksport odrzucony"}]
    if not bp:
        k15_2b._json(out / "przekazanie" / "para.json", {
            "para": para, "CFD": {"mesh_id": cf["mapa"]["mesh_id"], "encja": cf["mapa"]["encje"][para["CFD"]]},
            "FEA": {"mesh_id": fB["mapa"]["mesh_id"], "encja": fB["mapa"]["encje"][para["FEA"]]}, "rama": rama})
    K["K7"] = {"status": _status(not bp), "przyjeta": not bp, "bledy": bp}
    k15_2b._json(out / "mapa_encji.json", {"case_id": geo["case_id"], "rama": rama, "eksporty": {"CFD": cf["mapa"], "FEA": fB["mapa"]}, "pary": [para]})
    res["D"] = k15_2b.przypadki_bledne(out, geo, sc, cf, fR, fB, pf, sf, rama)
    res["T02"] = _status(all(K[c]["status"] == "PASS" for c in ("R1", "R2", "G1", "K2", "K3", "S1")))
    res["T37"] = _status(all(K[c]["status"] == "PASS" for c in ("K4", "K5", "K6", "K7")) and res["D"]["status"] == res["X"]["status"] == "PASS")
    _plot(out, res, geo, cf)
    po = {r: sha256_file(Path(root) / r) for r in wej}
    if po != sha:
        raise K156aError("E_WEJSCIE", f"wejścia zmienione w trakcie przebiegu: {sorted(r for r in wej if po[r] != sha[r])}")
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()
                           and (p.suffix in (".msh", ".json", ".inp", ".png", ".step") or p.name in encje.PLIKI_POLYMESH + ("V", "C") or p.name.startswith("log."))}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    k15_2b._json(out / "results.json", res)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--run-id", default=None, help="własny identyfikator, np. przebiegu roboczego K15.6a-DEV-…")
    a = ap.parse_args(argv)
    print(run(Path(a.runs), a.run_id))
    return 0


if __name__ == "__main__":
    sys.exit(main())
