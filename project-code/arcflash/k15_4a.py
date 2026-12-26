"""Przebieg K15.4a (B4, część 1) — panel V3 w CCX dynamicznie. Obciążenie panelu z różnicy stron (p̄ panelu K15.3b − p₀) →
M12 (siły węzłowe pola odniesienia p₀ + Δp_ref na parze CFD B2 ↔ FEA) → karta rozdzielona M13 (*AMPLITUDE DP × *CLOAD) →
CCX 2.22 *DYNAMIC, DIRECT, NLGEOM na siatce konstrukcji FEA_S: u(t) środka, pole ugięcia VTU/PVD z indeksem czasu, ΔV(t).
Kryteria T45, T13, T46 V3 (mechanika z progami T14), przypadki błędne X1–X3.

Uruchomienie:  python -X utf8 -m arcflash.k15_4a [--roboczy] [--runs runs]
Specyfikacja: raporty/K15_4_specyfikacja.md (§4 wybory, §5 kontrole, §7 etykiety); karta wyborów inputs/przypadki/V3-DEMO/fea_B4.json.
--roboczy: ten sam kod i ta sama karta, biegi dynamiczne do okno_robocze_s (przebieg roboczy; nie trafia do INDEX).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np

from . import cfd, encje, k15_2a, k15_2b, wyniki_cfd
from . import eksport_frd as EKS
from . import k15_3a as A
from . import karty_ccx as M13
from . import mapowanie as M12
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

_status, _json, _wjson, _index = A._status, A._json, A._wjson, A._index

KARTA_REL = "inputs/przypadki/V3-DEMO/fea_B4.json"
SPEC_REL = "raporty/K15_4_specyfikacja.md"
SKRYPT_CCX_WSL = "tools/wsl/k15_4_ccx.sh"
PROGI = {"T45_F": 0.01, "T45_M": 0.02, "T13_F": 0.01, "T13_M": 0.02, "T13_I": 0.01, "T46_konwersja": 1e-3, "T46_mech": 0.02,
         "T14_f1": 0.03, "R1": 1e-5, "t_s": 1e-9, "O1": 1e-9}
SIATKI_FD = (70, 140)               # wzorzec w kodzie: FD na dwóch siatkach + Richardson rzędu 2 (spec. §3.1; test: fixture z 3 siatek)
BRAMKI_INDEX = {"K15.2b": "ODEBRANY", "K15.3b": "ODEBRANY_WYNIK_FAIL", "K15.3c": "ODEBRANY"}
RODZAJ = "dynamika bezpośrednia (CCX *DYNAMIC, DIRECT, NLGEOM), panel V3"
STAN = "Δp(t) = p̄ panelu − p₀ jednorodnie (karta B3 panel_obciazenie): karta rozdzielona DP × *CLOAD (M12, Δp_ref)"
POLA_KARTY = [{"frd": "DISP", "skladowe": 3}, {"frd": "STRESS", "skladowe": 6}]
JOBY = {"M1": "m1", "M2": "m2", "R1": "r1", "DYN": "dyn", "X3": "x3"}
ETYKIETA = "pokaz techniczny V3 na geometrii demo (D01 v2); jawne, bez powiernika (D03 v4); TECH"
ETYKIETA_Z1 = "model sprężysty przekroczony"
ETYKIETY = {
    "E1": "Uproszczenie: praca klapy ujęta jako źródło energii na nieruchomej siatce (klapa nie porusza się w siatce CFD). Wpływ tego "
          "uproszczenia na ciśnienia przedziałów i panelu: do 9% maksymalnego nadciśnienia (porównanie z wariantem bez pracy klapy, okno "
          "30–100 ms). Błędu względem rzeczywistości nie zmierzono (brak pomiaru V3 i obliczenia z ruchomą klapą). Numeryka przy otworze "
          "klapy zmienia ciśnienia o ≤ 1,25%.",
    "E2": "Zbieżność obciążenia panelu (p̄, T09 K15.3c) sprawdzona tylko w oknie 0–50 ms (szczyt 43,8 ms; PASS na obu osiach). Po 50 ms "
          "zbieżności nie sprawdzono (kryterium C od 55,86 ms). u_max (ok. 47 ms) zależy od obciążenia do chwili szczytu; u(t) po 50 ms "
          "nie ma sprawdzonej zbieżności obciążenia.",
    "E3": "Druga strona panelu: p₀ = 102 100 Pa (atmosfera poza obudową, nie modelowana; karta B3 panel_obciazenie).",
    "E4": "Obciążenie jednorodne równe średniej ciśnienia ważonej polem (definicja karty B3). Niejednorodność pola na panelu: RMS ≤ 1,1% "
          "średniej w 20–60 ms, do 54% w 90–100 ms przy Δp̄ ≤ 8% szczytu; wpływ na u_c w 40 i 50 ms: −0,16% i +0,12% (statyka NLGEOM, DEV).",
    "E5": "Pokaz techniczny V3 na geometrii demo (D01 v2); EXP zablokowane (brak pomiaru V3).",
    "E6": "Panel sprężysty NLGEOM bez tłumienia konstrukcyjnego, jednokierunkowo (H2): u_max jest górnym oszacowaniem względem tłumienia "
          "(Rayleigh ζ = 2%: −12,5% przy f₁ liniowym, −7,0% przy 90 Hz; DEV).",
}
KLUCZE_KARTY = ("schemat", "case_id", "wejscia", "przebiegi_wejsc", "case_cfd_B2", "case_cfd_P1", "chwile_pol_P1", "siatki", "element",
                "zbior", "podpory", "material_ccx", "punkt_m", "obciazenie", "T45", "T13", "dynamika", "czestosc", "T09", "H2", "X3",
                "okno_robocze_s", "timeout_ccx_s", "pochodzenie")
WYBORY = ("siatki", "podpory", "material", "obciazenie", "dynamika", "zapis", "H2", "X3", "okno_robocze")
KLUCZE_SI = (("dynamika", "dt_s"), ("dynamika", "t_konca_s"), ("obciazenie", "dp_ref_Pa"), ("T45", "przesuniecie_O_m"),
             ("T13", "g_x_Pa_m"), ("T13", "g_z_Pa_m"), ("T13", "trojkat_t_s"), ("T13", "chwile_R1_s"), ("T09", "os_dt_s"))
# kolory wykresów: sloty 1–2 palety referencyjnej (dataviz), tekst i linie pomocnicze w barwach tekstu
KOLOR = {"s1": "#257de0", "s2": "#f47230", "tekst": "#191919", "tekst2": "#666666", "siatka": "#e6e6e6", "okno": "#efefef"}
RAMPA = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


class K154aError(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


def _e(x, ref) -> float:
    """‖x − ref‖ / ‖ref‖."""
    x, ref = np.asarray(x, float), np.asarray(ref, float)
    return float(np.linalg.norm(x - ref) / np.linalg.norm(ref))


def _rel(p: Path, out: Path) -> str:
    return Path(p).relative_to(out).as_posix()


# ======================= karta i wejścia (S1, S4) =======================
def wczytaj_karte(root: Path = ROOT, rel: str = KARTA_REL) -> dict:
    return _json(Path(root) / rel)


def kontrola_karty(k: dict) -> dict:
    """S4: schemat FEA-B4-v1, komplet kluczy, wielkości z jednostką SI w nazwie klucza, pochodzenie (etykieta, uzasadnienie, wpływ)
    każdego wyboru agenta."""
    brak = [x for x in KLUCZE_KARTY if x not in k]
    poch = k.get("pochodzenie", {})
    bez = [w for w in WYBORY if not all(str(poch.get(w, {}).get(p, "")).strip() for p in ("etykieta", "uzasadnienie", "wplyw"))]
    si = {f"{a}.{b}": bool(a in k and isinstance(k[a], dict) and b in k[a]) for a, b in KLUCZE_SI}
    ok = k.get("schemat") == "FEA-B4-v1" and not brak and not bez and all(si.values()) and k.get("element") == "S4"
    return {"status": _status(ok), "schemat": k.get("schemat"), "brak_kluczy": brak, "wybory_bez_pochodzenia": bez, "klucze_SI": si}


def przypiete(k: dict, root: Path) -> dict:
    """Pliki czytane z przebiegów wejściowych, przypięte SHA z tych przebiegów: polyMesh CFD B2 (mapa encji K15.2b) oraz pola p
    i polyMesh P1 (pliki_sha256 K15.3b)."""
    m = _json(root / k["wejscia"]["mapa_encji_K15_2b"]["plik"])
    out = {f"{k['case_cfd_B2']}/constant/polyMesh/{n}": s for n, s in m["eksporty"]["CFD"]["pliki_sha256"].items()}
    r3b = _json(root / k["wejscia"]["results_K15_3b"]["plik"])["pliki_sha256"]
    run3b = "runs/" + k["przebiegi_wejsc"]["K15.3b"] + "/"
    if not k["case_cfd_P1"].startswith(run3b):
        raise K154aError("E_WEJSCIE", f"case P1 {k['case_cfd_P1']} spoza przebiegu {run3b}")
    rel = k["case_cfd_P1"][len(run3b):]
    for ch in ["0"] + list(k["chwile_pol_P1"]):
        out[f"{k['case_cfd_P1']}/{ch}/p"] = r3b[f"{rel}/{ch}/p"]
    out[f"{k['case_cfd_P1']}/0/V"] = r3b[f"{rel}/0/V"]                  # wyniki_cfd.Siatka czyta objętości komórek
    for n in encje.PLIKI_POLYMESH + ("faceZones",):
        if f"{rel}/constant/polyMesh/{n}" in r3b:
            out[f"{k['case_cfd_P1']}/constant/polyMesh/{n}"] = r3b[f"{rel}/constant/polyMesh/{n}"]
    return out


def czytane(k: dict, root: Path) -> dict:
    """Pliki czytane bez SHA w przebiegu źródłowym (uniform/time chwil P1, `wyniki_cfd.czas_chwili`): SHA z pierwszego odczytu,
    porównanie po przebiegu (wejscia_po)."""
    return {f"{k['case_cfd_P1']}/{ch}/uniform/time": sha256_file(root / k["case_cfd_P1"] / ch / "uniform" / "time") for ch in k["chwile_pol_P1"]}


def kontrola_wejsc(k: dict, root: Path) -> dict:
    """S1: SHA wejść karty i plików przypiętych (różnica → E_WEJSCIE, przebieg staje) oraz bramki INDEX (zapis PASS/FAIL)."""
    zle = {n: w["plik"] for n, w in k["wejscia"].items() if sha256_file(root / w["plik"]) != w["sha256"]}
    if zle:
        raise K154aError("E_WEJSCIE", f"SHA wejść ≠ karta {KARTA_REL}: {zle}")
    prz = przypiete(k, root)
    zle_p = sorted(p for p, s in prz.items() if sha256_file(root / p) != s)
    if zle_p:
        raise K154aError("E_WEJSCIE", f"SHA plików przypiętych ≠ przebieg źródłowy: {zle_p[:5]}")
    br = {}
    for e, wym in BRAMKI_INDEX.items():
        rid = k["przebiegi_wejsc"][e]
        st = _index(rid, root)
        br[e] = {"run_id": rid, "status": st, "wymagany": wym, "zgodny": st == wym}
    return {"status": _status(all(v["zgodny"] for v in br.values())), "wejscia_sha256": {w["plik"]: w["sha256"] for w in k["wejscia"].values()},
            "przypiete_sha256": prz, "czytane_sha256": czytane(k, root), "bramki_INDEX": br}


def wejscia_po(res_S1: dict, root: Path) -> dict:
    pl = {**res_S1["wejscia_sha256"], **res_S1["przypiete_sha256"], **res_S1["czytane_sha256"]}
    zm = sorted(p for p, s in pl.items() if sha256_file(root / p) != s)
    return {"zgodne": not zm, "zmienione": zm, "n_plikow": len(pl)}


# ======================= siatki (S2, S3; W1) =======================
def siatka_panelu_n(geo: dict, s: dict, n, out_dir: Path) -> dict:
    """Jak k15_2b.siatka_panelu, z liczbą podziałów krawędzi z karty (n = [n₁, n₂] wzdłuż osi płaszczyzny płata w kolejności lo2/hi2
    karty: x i z) zamiast round(L/h) (W1). Kontrola S2: n = (28, 40) z kartą siatek B2 odtwarza FEA_R K15.2b."""
    import gmsh
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = next(x for x in geo["platy"] if x["nazwa"] == geo["panel"]["nazwa"])
    osie = [i for i in range(3) if i != p["os"]]
    gmsh.initialize(["-noenv"])
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(s["id"])
        occ = gmsh.model.occ
        f = k15_2a._prostokat(occ, p["os"], p["wartosc"], p["lo2"], p["hi2"], np.zeros(3))
        occ.synchronize()
        A_geo = occ.getMass(2, f)
        for _, c in gmsh.model.getBoundary([(2, f)], oriented=False):
            a = gmsh.model.getBoundingBox(1, c)
            d = [a[3 + i] - a[i] for i in osie]
            gmsh.model.mesh.setTransfiniteCurve(c, int(n[0 if d[0] > d[1] else 1]) + 1)
        gmsh.model.mesh.setTransfiniteSurface(f)
        gmsh.model.mesh.setRecombine(2, f)
        gmsh.model.addPhysicalGroup(2, [f], name=p["nazwa"])
        gmsh.model.mesh.generate(2)
        ntag, xyz, _ = gmsh.model.mesh.getNodes(2, f, includeBoundary=True)
        et, etag, enod = gmsh.model.mesh.getElements(2, f)
        if len(et) != 1 or gmsh.model.mesh.getElementProperties(et[0])[3] != 4:
            raise K154aError("E_GEOMETRIA", f"panel: oczekiwano samych czworokątów, typy {list(et)}")
        gmsh.option.setNumber("Mesh.SaveAll", 0)
        gmsh.option.setNumber("Mesh.SaveGroupsOfNodes", 1)
        raw = out_dir / f"{s['id']}_gmsh.inp"
        gmsh.write(str(raw))
    finally:
        gmsh.finalize()
    return {"wezly_id": [int(t) for t in ntag], "wezly_xyz": [[float(v) for v in xyz[3 * i:3 * i + 3]] for i in range(len(ntag))],
            "elementy_id": [int(t) for t in etag[0]], "elementy_wezly": [[int(v) for v in enod[0][4 * i:4 * i + 4]] for i in range(len(etag[0]))],
            "A_geo_m2": A_geo, "surowy_inp": raw, "nazwa": p["nazwa"], "normalna": p["normalna"]}


def siatka_fea(k: dict, nazwa: str, geo: dict, rama: dict, mapa_cfd: dict, para_panelu: dict, out_dir: Path) -> dict:
    """Siatka konstrukcji z karty B4 (FEA_S, FEA_S2): generator W1 → eksport M04 (`k15_2b.eksport_fea`, numeracja Gmsh, mesh_id
    case:id:sha16) → para CFD B2 ↔ FEA (`encje.sprawdz_pare`) → para.json w formacie K15.2b."""
    ks = k["siatki"][nazwa]
    s = {"id": ks["id"], "element": k["element"], "n": list(ks["n"]), "pochodzenie": "karta B4 (wybór agenta W1), raporty/K15_4_specyfikacja.md §4"}
    out_dir = Path(out_dir)
    pf = siatka_panelu_n(geo, s, ks["n"], out_dir / "gmsh")
    inp = out_dir / f"{nazwa}.inp"
    f = k15_2b.eksport_fea(inp, pf, geo, s, rama, False)
    bp = encje.sprawdz_pare(mapa_cfd, f["mapa"], para_panelu) if not f["bledy"] else [{"kod": "E_EKSPORT", "opis": "eksport odrzucony"}]
    para = None
    if not bp:
        para = {"para": para_panelu, "CFD": {"mesh_id": mapa_cfd["mesh_id"], "encja": mapa_cfd["encje"][para_panelu["CFD"]]},
                "FEA": {"mesh_id": f["mapa"]["mesh_id"], "encja": f["mapa"]["encje"][para_panelu["FEA"]]}, "rama": rama,
                "uwaga": f"para CFD B2 ↔ {nazwa} (K15.4, B4): mapowanie obciążenia panelu M12 → CCX"}
        A._wjson(out_dir / "para.json", para)
    enc = f["mapa"]["encje"].get(para_panelu["FEA"].casefold()) or f["mapa"]["encje"].get(para_panelu["FEA"], {})
    return {"inp": inp, "mesh_id": f["mapa"]["mesh_id"], "n": list(ks["n"]), "n_wezlow": f["eksport"]["n_wezlow"],
            "n_elementow": f["eksport"]["n_elementow"], "pole_m2": enc.get("pole_m2"), "bledy_eksportu": f["bledy"], "bledy_pary": bp,
            "para": para, "mapa": f["mapa"]}


# ======================= obciążenie (O1, W5) =======================
def seria_dp(k: dict, root: Path) -> dict:
    """Δp(t) = p̄_panel(t) − p₀ (W5): kolumna karty z serii K15.3b (co 10 µs, bez t = 0) z punktem (0; 0) ze stanu początkowego
    (pole 0/p P1 na ścianach panelu = p₀; sprawdzane). a(t) = Δp / Δp_ref."""
    ob = k["obciazenie"]
    p0 = float(_json(root / k["wejscia"]["karta_B3"]["plik"])["fluid"]["initial_p_abs_Pa"])
    t, p = [], []
    with open(root / k["wejscia"]["seria_K15_3b"]["plik"], encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            t.append(float(r["t_s"]))
            p.append(float(r[ob["kolumna"]]))
    p_init = np.asarray(wyniki_cfd.wartosci_sciany(root / k["case_cfd_P1"], "0", k["zbior"])["wartosci"], float)
    odch0 = float(np.max(np.abs(p_init - p0)))
    if ob["punkt_zero"]:
        t, p = [0.0] + t, [p0] + p
    t, p = np.asarray(t, float), np.asarray(p, float)
    dp = p - p0
    i = int(np.argmax(dp))
    ros = bool(np.all(np.diff(t) > 0))
    ok = ros and t[0] == 0.0 and odch0 == 0.0 and bool(np.all(np.isfinite(p)))
    return {"t": t, "p": p, "dp": dp, "a": dp / float(ob["dp_ref_Pa"]), "p0": p0, "dp_ref": float(ob["dp_ref_Pa"]),
            "O1": {"status": _status(ok), "n": int(len(t)), "n_wierszy_csv": int(len(t) - (1 if ob["punkt_zero"] else 0)), "rosnace": ros,
                   "t0_s": float(t[0]), "t_konca_s": float(t[-1]), "p0_Pa": p0, "p0_zrodlo": "karta B3 fluid.initial_p_abs_Pa",
                   "pole_0_P1_max_odch_od_p0_Pa": odch0, "dp_max_Pa": float(dp[i]), "t_dp_max_s": float(t[i]),
                   "calka_dp_Pa_s": float(np.trapezoid(dp, t)), "kolumna": ob["kolumna"]}}


def strony(k: dict, normalna, p0: float) -> tuple[dict, dict]:
    """Ściana M12 (plus = gaz przedziału łuku, normalna z karty demo: z gazu na zewnątrz) i druga strona: p₀ (karta B3, E3)."""
    ob = k["obciazenie"]
    sciana = {"plus": ob["region_gazu"], "minus": ob["region_drugi"], "normalna": [float(v) for v in normalna]}
    druga = {"region": ob["region_drugi"], "wartosc": p0, "jednostka": "Pa", "typ": "absolutne",
             "zrodlo": "karta B3 panel_obciazenie.strona_zewnetrzna: p₀ (atmosfera poza obudową, nie modelowana)"}
    return sciana, druga


def mapuj_pole(case: Path, inp: Path, para: dict, wartosci, sciana: dict, druga: dict, O, katalog: Path, region: str, meta: dict) -> dict:
    """M12: pole (wartość na ścianę płata CFD B2, kolejność polyMesh) → siły węzłowe FEA → sily.csv (F08) i raport_M12.json.
    Odmowa M12 → ODMOWA z kodami; katalog i pliki nie powstają."""
    pole = {"mesh_id": para["CFD"]["mesh_id"], "plat": para["para"]["CFD"], "region": region, "typ": "absolutne", "jednostka": "Pa",
            "t_s": 0.0, "wartosci": [float(v) for v in wartosci]}
    try:
        wiersze, rap = M12.mapuj(case, inp, para, pole, sciana, druga, O)
    except M12.MapowanieError as e:
        return {"status": "ODMOWA", "warstwa": "M12", "kody": list(e.kody), "bledy": e.bledy}
    katalog = Path(katalog)
    katalog.mkdir(parents=True, exist_ok=True)
    M12.zapisz_sily(katalog / "sily.csv", wiersze, para["rama"]["id"], meta)
    _wjson(katalog / "raport_M12.json", rap)
    return {"status": "PRZYJETE", "raport": rap, "sily": katalog / "sily.csv"}


def karta_rozdzielona(sily: Path, inp: Path, zbior: str, t, a, katalog: Path, nazwa: str, opis: list[str], stem: str = "obciazenie") -> dict:
    """W5: adapter M13 (`przyjmij_sily`: mesh_id, NSET, DOF, jedna chwila, wartości skończone; odmowa → KartyError, pliki nie
    powstają), potem {stem}_amp.inp — jedna *AMPLITUDE NAME=nazwa, TIME=TOTAL TIME, pary (t, a) przez liczba_ccx (≤ 20 znaków),
    dwie w wierszu — i {stem}_cload.inp — *CLOAD, AMPLITUDE=nazwa z F_i,ref ≠ 0 (liczba_ccx)."""
    prz = M13.przyjmij_sily(sily, inp, zbior)
    t, a = [float(x) for x in t], [float(x) for x in a]
    if len(t) != len(a) or len(t) < 2 or t[0] != 0.0 or any(b <= c for c, b in zip(t, t[1:])) or not all(map(math.isfinite, a)):
        raise M13.KartyError([M13._err("E_CZAS", "amplituda: t₀ ≠ 0, czas nie rośnie ściśle albo wartości nieskończone")])
    amp = [f"** mesh_id = {prz['mesh_id']}", *[f"** {x}" for x in opis], f"*AMPLITUDE, NAME={nazwa}, TIME=TOTAL TIME"]
    for i in range(0, len(t), 2):
        amp.append(", ".join(f"{M13.liczba_ccx(x)}, {M13.liczba_ccx(y)}" for x, y in zip(t[i:i + 2], a[i:i + 2])))
    rows = [w for w in prz["wiersze"] if float(w["F"]) != 0.0]
    cl = [f"** mesh_id = {prz['mesh_id']}", "** K15.4a M13 karta rozdzielona (W5): F_i,ref z tabeli sil M12; F_i(t) = a(t)*F_i,ref",
          "** jednostka = N", f"** rama = {prz['rama']}", f"** sily_sha256 = {prz['sily_sha256']}", f"*CLOAD, AMPLITUDE={nazwa}"]
    cl += [f"{w['node_id']}, {w['dof']}, {M13.liczba_ccx(w['F'])}" for w in rows]
    katalog = Path(katalog)
    katalog.mkdir(parents=True, exist_ok=True)
    pa, pc = katalog / f"{stem}_amp.inp", katalog / f"{stem}_cload.inp"
    pa.write_text("\n".join(amp) + "\n", encoding="utf-8", newline="\n")
    pc.write_text("\n".join(cl) + "\n", encoding="utf-8", newline="\n")
    return {"amp": pa.name, "cload": pc.name, "sha256": {pa.name: sha256_file(pa), pc.name: sha256_file(pc)}, "n_punktow": len(t),
            "n_cload": len(rows), "mesh_id": prz["mesh_id"], "nazwa_amplitudy": nazwa}


def czytaj_amplitude(path: Path, nazwa: str) -> tuple[np.ndarray, np.ndarray]:
    """Pary (t, a) *AMPLITUDE o nazwie `nazwa` z pliku karty."""
    t, a, w = [], [], False
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("**"):
            continue
        if s.startswith("*"):
            w = s.upper().startswith("*AMPLITUDE") and f"NAME={nazwa.upper()}" in s.upper().replace(" ", "").split(",")
            continue
        if w:
            v = [float(x) for x in s.split(",") if x.strip()]
            t += v[0::2]
            a += v[1::2]
    return np.asarray(t, float), np.asarray(a, float)


def sumy_cload(cload: Path, inp: Path, O) -> dict:
    """Odczyt *CLOAD i współrzędnych węzłów INP: ΣF, moment wobec O, Σ F_y, min F_y, maks. |F| poza DOF 2."""
    W = encje.czytaj_inp(inp)["wezly"]
    O = np.asarray(O, float)
    F, M = np.zeros(3), np.zeros(3)
    fy, inne = [], 0.0
    rows = M13.czytaj_cload(cload)["wiersze"]
    for n, dof, v in rows:
        f = np.zeros(3)
        f[dof - 1] = v
        F += f
        M += np.cross(np.asarray(W[n], float) - O, f)
        if dof == 2:
            fy.append(v)
        else:
            inne = max(inne, abs(v))
    return {"F_N": F.tolist(), "M_Nm": M.tolist(), "n_wierszy": len(rows), "min_F_y_N": min(fy) if fy else None, "max_abs_F_poza_y_N": inne}


def zapisz_material(path: Path, mat: dict, nazwa: str) -> None:
    lin = ["** K15.4a: material panelu z karty demo V3 (sprezysty, W3; zalozenie sprawdza Z1), SI",
           f"*MATERIAL, NAME={nazwa}", "*ELASTIC", f"{float(mat['E_Pa'])!r}, {float(mat['nu'])!r}", "*DENSITY", f"{float(mat['rho_kg_m3'])!r}"]
    Path(path).write_text("\n".join(lin) + "\n", encoding="utf-8", newline="\n")


# ======================= decki CCX (W6, W7) =======================
def deck_dynamiki(podpory: dict, wezel_P: int, grubosc_m: float, dt_s: float, t_konca_s: float, inc: int, alpha: float, co: int,
                  nlgeom: bool = True, panel: bool = True, pliki: bool = True, elset: str = "panel_y_max", nazwa_ccx: str = "STAL_DEMO",
                  inp_nazwa: str = "fea.inp", material: str = "material.inp", stem: str = "obciazenie") -> str:
    """Deck CCX panelu S4: dynamika bezpośrednia (*DYNAMIC, ALPHA=α HHT, DIRECT: stały Δt), NLGEOM, podpory obwodu (model),
    karta rozdzielona (amplituda na poziomie modelu, *CLOAD w kroku). Wyjścia ze wspólnym FREQUENCY=co (CCX 2.22: jedno FREQUENCY
    dla .dat i .frd): U w PUNKT, [U węzłów płata (ΔV)], [*NODE FILE U, *EL FILE S]."""
    dof = podpory["dof"]
    s = ["** K15.4a arcflash/k15_4a.py: panel V3, dynamika bezposrednia" + (" NLGEOM" if nlgeom else "") + " (HHT)",
         "** karta rozdzielona: amplituda DP x CLOAD (obciazenie_amp.inp, obciazenie_cload.inp)",
         "** jednostki SI: m, N, Pa, kg/m3, s", f"*INCLUDE, INPUT={inp_nazwa}", f"*INCLUDE, INPUT={material}", f"*NSET, NSET={M13.NSET_PODPOR}"]
    w = podpory["wezly"]
    s += [", ".join(str(n) for n in w[i:i + 8]) for i in range(0, len(w), 8)]
    s += ["*NSET, NSET=PUNKT", str(int(wezel_P)), f"*SHELL SECTION, ELSET={elset}, MATERIAL={nazwa_ccx}", f"{float(grubosc_m)!r}",
          "*BOUNDARY", f"{M13.NSET_PODPOR}, {dof[0]}, {dof[-1]}", f"*INCLUDE, INPUT={stem}_amp.inp",
          f"*STEP{', NLGEOM' if nlgeom else ''}, INC={int(inc)}", f"*DYNAMIC, ALPHA={M13.liczba_ccx(alpha)}, DIRECT",
          f"{M13.liczba_ccx(dt_s)}, {M13.liczba_ccx(t_konca_s)}", f"*INCLUDE, INPUT={stem}_cload.inp",
          f"*NODE PRINT, NSET=PUNKT, FREQUENCY={int(co)}", "U"]
    if panel:
        s += [f"*NODE PRINT, NSET={elset}, FREQUENCY={int(co)}", "U"]
    if pliki:
        s += [f"*NODE FILE, FREQUENCY={int(co)}", "U", f"*EL FILE, FREQUENCY={int(co)}", "S"]
    s += ["*END STEP"]
    return "\n".join(s) + "\n"


def _zapisz(p: Path, txt: str) -> None:
    Path(p).write_text(txt, encoding="utf-8", newline="\n")


def katalog_ccx(d: Path, inp: Path, material: Path, karta_dir: Path | None, amp_txt: str | None = None) -> None:
    """Katalog zadania CCX: fea.inp (kopia siatki), material.inp, [obciazenie_amp.inp, obciazenie_cload.inp]."""
    d.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(inp, d / "fea.inp")
    shutil.copyfile(material, d / "material.inp")
    if karta_dir is not None:
        shutil.copyfile(Path(karta_dir) / "obciazenie_cload.inp", d / "obciazenie_cload.inp")
        if amp_txt is None:
            shutil.copyfile(Path(karta_dir) / "obciazenie_amp.inp", d / "obciazenie_amp.inp")
        else:
            _zapisz(d / "obciazenie_amp.inp", amp_txt)


# ======================= wzorzec płyty w kodzie (§3.1; precedens k13_4.analityka) =======================
def wzorzec_plyty(P: dict, siatki=SIATKI_FD) -> dict:
    """Płyta Kirchhoffa utwierdzona na obwodzie, ciśnienie równomierne: α (w_c = α·q·a⁴/D) i f₁ z różnic skończonych (operator
    13-punktowy, punkt duch dla ∂w/∂n = 0), dwie siatki + Richardson rzędu 2. Kopia metody tools/wzorce_K15_4a.py (3 siatki)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    M = P["material"]
    E, nu, rho, h_t = float(M["E_Pa"]), float(M["nu"]), float(M["rho_kg_m3"]), float(P["grubosc_m"])
    a, b = P["x_do_m"] - P["x_od_m"], P["z_do_m"] - P["z_od_m"]
    if b < a:
        a, b = b, a
    D = E * h_t ** 3 / (12 * (1 - nu ** 2))
    st = {(0, 0): 20, (1, 0): -8, (-1, 0): -8, (0, 1): -8, (0, -1): -8, (1, 1): 2, (1, -1): 2, (-1, 1): 2, (-1, -1): 2,
          (2, 0): 1, (-2, 0): 1, (0, 2): 1, (0, -2): 1}
    al, fq = [], []
    for n in siatki:
        h = a / n
        m = int(round(b / h))
        idx = lambda i, j: (i - 1) * (m - 1) + (j - 1)  # noqa: E731
        r, c, v = [], [], []
        for i in range(1, n):
            for j in range(1, m):
                for (di, dj), kk in st.items():
                    ii, jj = i + di, j + dj
                    if ii in (0, n) or jj in (0, m):
                        continue
                    ii = 1 if ii == -1 else (n - 1 if ii == n + 1 else ii)
                    jj = 1 if jj == -1 else (m - 1 if jj == m + 1 else jj)
                    r.append(idx(i, j))
                    c.append(idx(ii, jj))
                    v.append(kk / h ** 4)
        N = (n - 1) * (m - 1)
        K = sp.csc_matrix((v, (r, c)), shape=(N, N))
        w = spl.spsolve(D * K, np.ones(N))
        lam = spl.eigsh(D * K, k=1, sigma=0, which="LM", return_eigenvectors=False)[0]
        al.append(float(w[idx(n // 2, m // 2)] * D / a ** 4))
        fq.append(float(math.sqrt(lam / (rho * h_t)) / (2 * math.pi)))
    return {"metoda": "FD 13-punktowy, punkt duch, Richardson rzędu 2 (kopia tools/wzorce_K15_4a.py)", "siatki_n_a": list(siatki),
            "alfa_siatki": al, "f1_siatki_Hz": fq, "alfa": al[1] + (al[1] - al[0]) / 3, "f1_Hz": fq[1] + (fq[1] - fq[0]) / 3,
            "D_Nm": D, "a_m": a, "b_m": b}


# ======================= uruchomienie i odczyty CCX =======================
def uruchom(katalog: Path, job: str, timeout: int) -> dict:
    """CCX 2.22 w WSL (tools/wsl/k15_4_ccx.sh: kopia w katalogu WSL, wyniki z powrotem). Czas wywołania (zegar Pythona) i czas
    CalculiX z logu."""
    w = cfd._wsl([cfd.wslpath(Path(katalog)), job], timeout=int(timeout), skrypt=SKRYPT_CCX_WSL)
    v = re.search(r"ccx=(.*)", w["wyjscie"])
    log = Path(katalog) / f"{job}.log"
    m = re.search(r"Total CalculiX Time:\s*([0-9.Ee+-]+)", log.read_text(encoding="utf-8", errors="replace")) if log.exists() else None
    return {"job": job, "kod": w["kod"], "czas_s": w["czas_s"], "czas_calculix_s": float(m.group(1)) if m else None,
            "wersja": v.group(1).strip() if v else None, "wyjscie": w["wyjscie"][-600:] if w["kod"] != 0 else ""}


def von_mises(sxx, syy, szz, sxy, syz, szx) -> float:
    return math.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * (sxy ** 2 + syz ** 2 + szx ** 2))


def naprezenia_frd(frd: Path) -> list[dict]:
    """Blok STRESS .frd (węzły rozwinięte powłoki; składowe XX YY ZZ XY YZ ZX): σ_vM,max w każdej klatce (czas 100C, węzeł)."""
    out = []
    lines = Path(frd).read_text(encoding="utf-8", errors="replace").splitlines()
    i, n = 0, len(lines)
    while i < n:
        ln = lines[i]
        if re.match(r"^\s+100C", ln) and i + 1 < n and lines[i + 1].split()[1:2] == ["STRESS"]:
            t = float(re.match(r"^\s+100C\S*\s+\d+\s+(\S+)", ln).group(1))
            i += 2
            while lines[i].startswith(" -5"):
                i += 1
            best = (-1.0, None)
            while not lines[i].startswith(" -3"):
                r = lines[i]
                if r.startswith(" -1"):
                    vm = von_mises(*(float(r[13 + 12 * j:25 + 12 * j]) for j in range(6)))
                    if vm > best[0]:
                        best = (vm, int(r[3:13]))
                i += 1
            out.append({"t_s": t, "vM_max_Pa": best[0], "wezel": best[1]})
        i += 1
    return out


def odczyt_dyn(d: Path, job: str, wezel: int, zbior: str | None, a_i: dict | None) -> dict:
    """U środka (PUNKT) z .dat w każdej zapisanej chwili; przy zbior: ΔV(t) = Σ a_i·u_y,i węzłów płata (W9)."""
    U = [b for b in M13.czytaj_przemieszczenia(d / f"{job}.dat", "PUNKT") if b["postac"] is None]
    t = [float(b["czas"]) for b in U]
    uc = [float(b["U"][wezel][1]) for b in U]
    r = {"t_s": t, "u_c_m": uc}
    if zbior:
        P = [b for b in M13.czytaj_przemieszczenia(d / f"{job}.dat", zbior) if b["postac"] is None]
        r["t_plat_s"] = [float(b["czas"]) for b in P]
        r["dV_m3"] = [float(sum(a_i.get(n, 0.0) * u[1] for n, u in b["U"].items())) for b in P]
        r["n_wezlow_plata"] = [len(b["U"]) for b in P]
        r["_bloki"] = P
    return r


def wagi_dV(cload: Path, dp_ref: float) -> dict:
    """Pola wpływu węzłów a_i = F_i,ref,y / Δp_ref z *CLOAD karty rozdzielonej (W9; ΔV = Σ a_i·u_y,i)."""
    return {n: v / float(dp_ref) for n, dof, v in M13.czytaj_cload(cload)["wiersze"] if dof == 2}


# ======================= ocena (S, O, T45, T13, M, R1, Z1, T46, X) =======================
def ocena_T45(k: dict, ctx: dict) -> dict:
    """T45 V3: ΣF i moment wobec O = środek płata + przesunięcie karty z odczytu *CLOAD kart (pole p₀ + Δp_ref), siatki FEA_S i FEA_B."""
    wz = ctx["wzorce"]["T45"]
    r = {}
    for nazwa, x in ctx["obciazenie"].items():
        s = sumy_cload(x["katalog"] / "obciazenie_cload.inp", x["inp"], wz["O_m"])
        eF, eM = _e(s["F_N"], wz["F_N"]), _e(s["M_Nm"], wz["M_O_Nm"])
        r[nazwa] = {"cload": _rel(x["katalog"] / "obciazenie_cload.inp", ctx["out"]), **s, "e_F": eF, "e_M": eM,
                    "M12_wezly_F_N": x["raport"]["wezly"]["F_N"], "M12_wezly_M_Nm": x["raport"]["wezly"]["M_Nm"],
                    "M12_zrodlo_F_N": x["raport"]["zrodlo"]["F_N"], "pokrycie": x["raport"]["pokrycie"],
                    "status": _status(eF <= PROGI["T45_F"] and eM <= PROGI["T45_M"])}
    return {"status": _status(all(v["status"] == "PASS" for v in r.values())), "wzorzec": wz, "siatki": r,
            "progi": {"F": PROGI["T45_F"], "M": PROGI["T45_M"]}}


def ocena_T13(k: dict, ctx: dict, seria: dict) -> dict:
    """T13 V3: (i) pole stałe i liniowe na dwóch siatkach (siły, moment, zwrot), (ii) impuls trójkątny karty rozdzielonej (zegar CFD
    i chwile przyrostów CCX), (iii) obciążenie rzeczywiste: F(t), impuls i M_O(t) kart wobec CFD, pola P1 w 10 chwilach."""
    out, root = ctx["out"], ctx["root"]
    wz = ctx["wzorce"]
    # (i)
    i_ = {}
    for nazwa, x in ctx["T13_liniowe"].items():
        s = sumy_cload(x["cload"], x["inp"], wz["srodek_m"])
        eF, eM = _e(s["F_N"], wz["T13_liniowe"]["F_N"]), _e(s["M_Nm"], wz["T13_liniowe"]["M_c_Nm"])
        zw = s["min_F_y_N"] is not None and s["min_F_y_N"] > 0 and s["max_abs_F_poza_y_N"] == 0.0
        i_[nazwa] = {"cload": _rel(x["cload"], out), **s, "e_F": eF, "e_M": eM, "zwrot_plus_y": zw,
                     "status": _status(eF <= PROGI["T13_F"] and eM <= PROGI["T13_M"] and zw)}
    # (ii)
    tr = ctx["T13_trojkat"]
    tt, at = czytaj_amplitude(tr["katalog"] / "obciazenie_amp.inp", tr["nazwa"])
    Fy = sum(v for _, dof, v in M13.czytaj_cload(tr["katalog"] / "obciazenie_cload.inp")["wiersze"] if dof == 2)
    I_k = float(np.trapezoid(at, tt) * Fy)
    dt = float(k["dynamika"]["dt_s"])
    T = float(k["T13"]["trojkat_t_s"][-1])
    tc = np.array([i * dt for i in range(int(round(T / dt)) + 1)])
    I_c = float(np.trapezoid(np.interp(tc, tt, at), tc) * Fy)
    I_w = wz["T13_trojkat"]["I_Ns"]
    ii = {"karta": _rel(tr["katalog"] / "obciazenie_amp.inp", out), "n_punktow": int(len(tt)), "suma_F_ref_y_N": Fy, "I_karta_Ns": I_k,
          "I_przyrosty_CCX_Ns": I_c, "dt_s": dt, "I_wzorzec_Ns": I_w, "e_I_karta": abs(I_k - I_w) / I_w, "e_I_przyrosty": abs(I_c - I_w) / I_w}
    ii["status"] = _status(ii["e_I_karta"] <= PROGI["T13_I"] and ii["e_I_przyrosty"] <= PROGI["T13_I"])
    # (iii)
    kS = ctx["obciazenie"]["FEA_S"]
    ta, aa = czytaj_amplitude(kS["katalog"] / "obciazenie_amp.inp", k["obciazenie"]["nazwa_amplitudy"])
    O = wz["narozniki_O_m"]
    sc = sumy_cload(kS["katalog"] / "obciazenie_cload.inp", kS["inp"], O)
    pc = M12.plat_cfd(root / k["case_cfd_B2"], k["zbior"])
    A_f = np.linalg.norm(pc["S"], axis=1)
    A_cfd = float(A_f.sum())
    c_cfd = (pc["c"] * A_f[:, None]).sum(axis=0) / A_cfd
    n_hat = np.asarray(ctx["normalna"], float)
    F_kart = aa * sc["F_N"][1]
    F_cfd = seria["dp"] * A_cfd
    t_ok = len(ta) == len(seria["t"]) and float(np.max(np.abs(ta - seria["t"]))) <= 1e-12
    eF = float(np.max(np.abs(F_kart - F_cfd)) / np.max(np.abs(F_cfd))) if t_ok else float("inf")
    I_kart, I_cfd = float(np.trapezoid(F_kart, ta)), float(np.trapezoid(F_cfd, seria["t"]))
    M_kart = np.outer(aa, sc["M_Nm"])
    M_cfd = np.outer(seria["dp"] * A_cfd, np.cross(c_cfd - np.asarray(O, float), n_hat))
    eM = float(np.max(np.linalg.norm(M_kart - M_cfd, axis=1)) / np.max(np.linalg.norm(M_cfd, axis=1))) if t_ok else float("inf")
    P1 = pola_P1(k, root, seria["p0"], O, n_hat)
    for w in P1["chwile"]:
        w["F_karta_N"] = float(np.interp(w["t_s"], ta, aa) * sc["F_N"][1])
        w["e_F_skali"] = abs(w["F_karta_N"] - w["F_P1_N"]) / float(np.max(np.abs(F_cfd)))
        w["e_F_wzgl_chwili_info"] = abs(w["F_karta_N"] - w["F_P1_N"]) / abs(w["F_P1_N"]) if w["F_P1_N"] else None
    eP1 = max(w["e_F_skali"] for w in P1["chwile"])
    iii = {"n_chwil": int(len(ta)), "czas_zgodny": t_ok, "A_CFD_m2": A_cfd, "c_CFD_m": c_cfd.tolist(), "O_m": O, "e_F_max_skali": eF,
           "F_max_CFD_N": float(np.max(np.abs(F_cfd))), "I_karta_Ns": I_kart, "I_CFD_Ns": I_cfd, "e_I": abs(I_kart - I_cfd) / abs(I_cfd),
           "e_M_max_skali": eM, "M_O_ref_karta_Nm": sc["M_Nm"], "P1": P1, "e_F_P1_max_skali": eP1}
    iii["status"] = _status(eF <= PROGI["T13_F"] and iii["e_I"] <= PROGI["T13_I"] and eM <= PROGI["T13_M"] and eP1 <= PROGI["T13_F"])
    st = all(v["status"] == "PASS" for v in i_.values()) and ii["status"] == "PASS" and iii["status"] == "PASS"
    return {"status": _status(st), "i_pole_stale_i_liniowe": i_, "ii_impuls_trojkatny": ii, "iii_obciazenie_rzeczywiste": iii,
            "progi": {"F": PROGI["T13_F"], "M": PROGI["T13_M"], "I": PROGI["T13_I"]}}


def pola_P1(k: dict, root: Path, p0: float, O, n_hat) -> dict:
    """Pola p ścian panelu P1 (K15.3b) w chwilach karty: F = Σ (p_f − p₀)|S_f| i moment wobec O pola rzeczywistego i jednorodnego
    (O3i, informacyjnie)."""
    case = root / k["case_cfd_P1"]
    sat = wyniki_cfd.Siatka(case)
    b = sat.boundary[k["zbior"]]
    s0, n = int(b["startFace"]), int(b["nFaces"])
    S, C = wyniki_cfd.geometria_scian(sat.points, sat.faces[s0:s0 + n])
    Af = np.linalg.norm(S, axis=1)
    cbar = (C * Af[:, None]).sum(axis=0) / Af.sum()
    O = np.asarray(O, float)
    out = []
    for ch in k["chwile_pol_P1"]:
        w = wyniki_cfd.wartosci_sciany(case, ch, k["zbior"], sat)
        dp = np.asarray(w["wartosci"], float) - p0
        F = float((dp * Af).sum())
        M_rz = np.cross(C - O, (dp * Af)[:, None] * np.asarray(n_hat, float)).sum(axis=0)
        M_j = np.cross(cbar - O, F * np.asarray(n_hat, float))
        out.append({"chwila": ch, "t_s": float(w["t_s"]), "F_P1_N": F, "M_rzeczywiste_Nm": M_rz.tolist(), "M_jednorodne_Nm": M_j.tolist(),
                    "O3i_roznica_M_wzgl": float(np.linalg.norm(M_rz - M_j) / np.linalg.norm(M_j)) if np.linalg.norm(M_j) > 0 else None})
    return {"case": k["case_cfd_P1"], "A_m2": float(Af.sum()), "chwile": out}


def ocena_M1(ctx: dict, d: Path, wz: dict) -> dict:
    """M1: statyka liniowa FEA_S z kartą T45 (a = 1, Δp_ref) — u_c wobec w_c = α·q·a⁴/D wzorca w kodzie (próg T46/T14 2%)."""
    U = [b for b in M13.czytaj_przemieszczenia(d / "m1.dat", "PUNKT") if b["postac"] is None]
    u = float(U[-1]["U"][ctx["wezel_P"]][1]) if U else None
    w = wz["alfa"] * ctx["dp_ref"] * wz["a_m"] ** 4 / wz["D_Nm"]
    e = (u / w - 1.0) if u is not None else None
    return {"u_c_m": u, "t_s": U[-1]["czas"] if U else None, "w_c_wzorzec_m": w, "e": e,
            "status": _status(e is not None and abs(e) <= PROGI["T46_mech"]), "prog": PROGI["T46_mech"]}


def ocena_M2(d: Path, wz: dict) -> dict:
    f = M13.czytaj_czestosci(d / "m2.dat")
    f1 = f[0]["f_Hz"] if f else None
    e = (f1 / wz["f1_Hz"] - 1.0) if f1 else None
    return {"f_Hz": [x["f_Hz"] for x in f], "f1_Hz": f1, "f1_wzorzec_Hz": wz["f1_Hz"], "e": e,
            "status": _status(e is not None and abs(e) <= PROGI["T14_f1"]), "prog": PROGI["T14_f1"]}


def ocena_R1(k: dict, ctx: dict, d: Path, seria: dict) -> dict:
    """R1: statyka liniowa z kartą rozdzieloną w chwilach karty — CCX czyta amplitudę i *CLOAD: ‖ΣRF + ΣF_poza podporami(t)‖ ≤ 1e-5·‖ΣF(t)‖,
    ΣF(t) kart = a(t)·ΣF_ref z a(t) karty równym a(t) serii (wzór K12.2 R1)."""
    re_ = M13.czytaj_reakcje(d / "r1.dat", M13.NSET_PODPOR)
    ta, aa = czytaj_amplitude(d / "obciazenie_amp.inp", k["obciazenie"]["nazwa_amplitudy"])
    cl = M13.czytaj_cload(d / "obciazenie_cload.inp")["wiersze"]
    pod = set(ctx["podpory"]["wezly"])
    F_wol = np.zeros(3)
    F_all = np.zeros(3)
    for n, dof, v in cl:
        F_all[dof - 1] += v
        if n not in pod:
            F_wol[dof - 1] += v
    ch = [float(x) for x in k["T13"]["chwile_R1_s"]]
    rows = []
    for r, tz in zip(re_, ch):
        a_k = float(np.interp(r["czas"], ta, aa))
        a_s = float(np.interp(tz, seria["t"], seria["a"]))
        S = np.asarray(r["suma"] if r["suma"] is not None else np.sum(list(r["RF"].values()), axis=0), float)
        res = float(np.linalg.norm(S + a_k * F_wol) / np.linalg.norm(a_k * F_all))
        rows.append({"t_dat_s": r["czas"], "t_karta_s": tz, "a_karta": a_k, "a_seria": a_s, "suma_RF_N": S.tolist(),
                     "F_poza_podporami_N": (a_k * F_wol).tolist(), "F_kart_N": (a_k * F_all).tolist(), "residuum_wzgl": res})
    ok = (len(re_) == len(ch) and all(abs(x["t_dat_s"] - x["t_karta_s"]) <= PROGI["t_s"] for x in rows)
          and all(x["residuum_wzgl"] <= PROGI["R1"] for x in rows) and all(abs(x["a_karta"] - x["a_seria"]) <= PROGI["R1"] for x in rows))
    return {"status": _status(ok), "chwile": rows, "n_blokow_RF": len(re_), "suma_F_ref_N": F_all.tolist(), "suma_F_ref_poza_podporami_N": F_wol.tolist(),
            "prog": PROGI["R1"]}


def ocena_dyn(k: dict, ctx: dict, d: Path, job: str, t_k: float, inc_ocz: int, plat: bool) -> dict:
    """O5: kompletność biegu (kod, log, .sta, liczba przyrostów), u_c(t), u_max (zapis co karta), t(u_max), ΔV(t), maks. u_y po
    węzłach w klatce szczytu."""
    kp = M13.kompletnosc(d, job, t_k, ctx["czasy"].get(job, {}).get("kod"))
    r = {"kompletnosc": kp, "przyrosty_oczekiwane": inc_ocz}
    if not (d / f"{job}.dat").exists():
        return {**r, "status": "FAIL", "opis": "brak .dat"}
    o = odczyt_dyn(d, job, ctx["wezel_P"], ctx["zbior"] if plat else None, ctx["a_i"] if plat else None)
    if not o["t_s"]:
        return {**r, "status": "FAIL", "opis": "brak bloków U w .dat"}
    j = int(np.argmax(o["u_c_m"]))
    r.update({"t_s": o["t_s"], "u_c_m": o["u_c_m"], "n_zapisow": len(o["t_s"]), "u_max_m": o["u_c_m"][j], "t_u_max_s": o["t_s"][j],
              "u_min_m": float(min(o["u_c_m"]))})
    if plat:
        P = o.pop("_bloki")
        jP = int(np.argmin([abs(t - o["t_s"][j]) for t in o["t_plat_s"]]))
        uy = {n: u[1] for n, u in P[jP]["U"].items()}
        nmax = max(uy, key=uy.get)
        r.update({"t_plat_s": o["t_plat_s"], "dV_m3": o["dV_m3"], "n_wezlow_plata": sorted(set(o["n_wezlow_plata"])),
                  "dV_max_m3": float(max(o["dV_m3"])), "t_dV_max_s": o["t_plat_s"][int(np.argmax(o["dV_m3"]))],
                  "klatka_szczytu": {"t_s": o["t_plat_s"][jP], "u_y_max_wezly_m": uy[nmax], "wezel_u_y_max": nmax,
                                     "u_c_m": uy.get(ctx["wezel_P"]), "stosunek_max_do_u_c": uy[nmax] / uy[ctx["wezel_P"]]},
                  "_uy_szczytu": uy})
    r["status"] = _status(kp["kompletny"] and kp["n_przyrostow"] == inc_ocz and len(o["t_s"]) == inc_ocz // int(k["dynamika"]["zapis_sceny_co_przyrostow"]))
    return r


def ocena_Z1(k: dict, d: Path, job: str, Re: float) -> dict:
    """Z1 (założenie W3): σ_vM,max z bloku STRESS .frd (węzły rozwinięte, wszystkie klatki) < Re z karty demo."""
    n = naprezenia_frd(d / f"{job}.frd") if (d / f"{job}.frd").exists() else []
    if not n:
        return {"status": "FAIL", "opis": "brak bloków STRESS w .frd", "Re_Pa": Re}
    j = int(np.argmax([x["vM_max_Pa"] for x in n]))
    ok = n[j]["vM_max_Pa"] < Re
    return {"status": _status(ok), "vM_max_Pa": n[j]["vM_max_Pa"], "t_vM_max_s": n[j]["t_s"], "wezel_frd": n[j]["wezel"], "Re_Pa": Re,
            "zapas_wzgl": 1.0 - n[j]["vM_max_Pa"] / Re, "n_klatek": len(n), "etykieta": None if ok else ETYKIETA_Z1,
            "vM_max_klatek_Pa": [[x["t_s"], x["vM_max_Pa"]] for x in n]}


def punkt_zewnetrzny(ctx: dict) -> list[float]:
    """Węzeł rozwinięty zewnętrzny środka panelu: (x_c, y_c + h/2·n_y, z_c) (CCX 2.22 rozwija S4 do C3D8I, y = y_P ± h/2)."""
    return [ctx["punkt"][0], ctx["punkt"][1] + 0.5 * ctx["grubosc"] * ctx["normalna"][1], ctx["punkt"][2]]


def konwertuj_scene(ctx: dict, d: Path, job: str, out_e: Path) -> dict:
    """T46 (konwersja): FRD → VTU/PVD (eksport_frd.eksport: kontrola serii, ccx2paraview, kontrola VTU, PVD, indeks czasu) ze stanem
    obciążenia F_zadana = a(t)·ΣF_y,ref karty rozdzielonej."""
    ta, aa = czytaj_amplitude(d / "obciazenie_amp.inp", ctx["nazwa_amp"])
    Fy = ctx["suma_F_ref_y_N"]

    def stan(t: float, krok: int):
        return STAN, None, float(np.interp(t, ta, aa)) * Fy
    xyz = punkt_zewnetrzny(ctx)
    opis = {"mesh_id": ctx["mesh_id_S"], "jednostki": {"dlugosc": "m", "sila": "N", "naprezenie": "Pa", "czas": "s"},
            "t0": "zapłon łuku (t = 0 serii K15.3b)", "punkt_odczytu": {"xyz_m": xyz, "opis": "węzeł rozwinięty zewnętrzny środka panelu (y + h/2)"},
            "czas": {"jednostka": "s", "rodzaj": "czas fizyczny = czas całkowity CCX (*DYNAMIC; amplituda DP TIME=TOTAL TIME)",
                     "identyfikacja_chwili": "(faza, klatka_frd) i t_s; jedna faza; klatka co zapis_sceny_co_przyrostow przyrostów"},
            "wezly": "węzły rozwinięte powłoki CCX 2.22 (C3D8I, y = y_P ± h/2); węzeł pierwotny S4 tylko w .dat",
            "stan_obciazenia": "F_zadana_N = a(t)·ΣF_y,ref karty rozdzielonej (wszystkie węzły, w tym podpory)", "etykiety": ETYKIETY}
    try:
        e = EKS.eksport([{"faza": 1, "frd": d / f"{job}.frd"}], POLA_KARTY, out_e, stan, opis=opis, rodzaj_analizy=RODZAJ)
    except M13.KartyError as ex:
        return {"status": "ODMOWA", "kody": ex.kody, "bledy": ex.bledy}
    return {"status": "EKSPORT", "konwersja": e["konwersja"], "tablice": e["tablice"], "n_wierszy": len(e["wiersze"])}


def wiersze_indeksu(out_e: Path) -> list[dict]:
    with open(Path(out_e) / "indeks_czasu.csv", encoding="utf-8", newline="") as f:
        return [{"lp": int(w["lp"]), "t_s": float(w["t_s"]), "klatka_frd": int(w["klatka_frd"]), "plik_vtu": w["plik_vtu"],
                 "F_zadana_N": float(w["F_zadana_N"]) if w["F_zadana_N"] else None} for w in csv.DictReader(f)]


def ocena_eksportu(ctx: dict, d: Path, job: str, out_e: Path, s_u: float) -> dict:
    """T46 (ocena zapisanego eksportu): chwile indeksu (unikalne, rosnące, lp 1…n, t_k = k·co·Δt), FRD↔VTU dla węzła rozwiniętego
    zewnętrznego środka we wszystkich klatkach (≤ 0,1% s_u)."""
    W = wiersze_indeksu(out_e)
    F = EKS.klatki_frd(d / f"{job}.frd")
    xyz = punkt_zewnetrzny(ctx)
    nf = min(F["wezly"], key=lambda n: sum((F["wezly"][n][i] - xyz[i]) ** 2 for i in range(3)))
    d_nf = math.dist(F["wezly"][nf], xyz)
    uP = EKS.u_w_punkcie(out_e, W, xyz)
    frd_u = [F["klatki"][w["klatka_frd"] - 1]["DISP"][nf] for w in W]
    e_k = max(max(abs(x - y) for x, y in zip(a_, b_)) for a_, b_ in zip(uP["U"], frd_u)) / s_u if (s_u and W) else None
    co, dt = int(ctx["co"]), float(ctx["dt"])
    t = [w["t_s"] for w in W]
    t_ocz = [(i + 1) * co * dt for i in range(len(W))]
    chw = {"n_chwil": len(W), "unikalne": len(set(t)) == len(t), "rosnace": all(b > a for a, b in zip(t, t[1:])),
           "lp_1_n": [w["lp"] for w in W] == list(range(1, len(W) + 1)),
           "max_odch_od_siatki_zapisu_s": max(abs(a - b) for a, b in zip(t, t_ocz)) if W else None}
    return {"status": "EKSPORT", "katalog": _rel(out_e, ctx["out"]), "n_chwil": len(W), "chwile": chw, "wezel_frd": nf,
            "odleglosc_wezla_frd_m": d_nf, "id_punktu_vtu": uP["id_punktu_vtu"], "odleglosc_punktu_vtu_m": uP["odleglosc_m"], "s_u_m": s_u,
            "e_konwersji_skali_u": e_k, "t_s": t}


def ocena_T46(ex: dict, M1: dict, M2: dict, R1: dict, n_ocz: int) -> dict:
    """T46 V3: chwile (100%, t_k = k·1 ms), konwersja FRD↔VTU ≤ 0,1% s_u, błąd mechaniczny M1 ≤ 2% i M2 ≤ 3% (części T46), R1 (warunek)."""
    ch = ex.get("chwile", {})
    c_ok = (ex.get("status") == "EKSPORT" and ex["n_chwil"] == n_ocz and ch.get("unikalne") and ch.get("rosnace") and ch.get("lp_1_n")
            and ch.get("max_odch_od_siatki_zapisu_s") is not None and ch["max_odch_od_siatki_zapisu_s"] <= PROGI["t_s"])
    k_ok = ex.get("e_konwersji_skali_u") is not None and ex["e_konwersji_skali_u"] <= PROGI["T46_konwersja"]
    m1, m2, r1 = M1["status"] == "PASS", M2["status"] == "PASS", R1["status"] == "PASS"
    return {"status": _status(bool(c_ok and k_ok and m1 and m2 and r1)), "chwile_100proc": bool(c_ok), "konwersja": bool(k_ok),
            "mechanika_M1": m1, "czestosc_M2": m2, "warunek_R1": r1, "e_konwersji_skali_u": ex.get("e_konwersji_skali_u"), "e_M1": M1.get("e"),
            "e_M2": M2.get("e"), "n_chwil": ex.get("n_chwil"), "n_oczekiwane": n_ocz,
            "progi": {"konwersja_skali_u": PROGI["T46_konwersja"], "M1": PROGI["T46_mech"], "M2": PROGI["T14_f1"], "R1": PROGI["R1"], "t_s": PROGI["t_s"]}}


def stan_X3(k: dict, ctx: dict, d: Path, t_k: float) -> dict:
    """X3 (Katalog T46: bieg urwany): INC karty < przyrosty okna → E_URWANY; dostępny szczyt z opisem okna; u_max całego okna i ΔV_max
    BLOCKED (E_URWANY). Eksport dostępnych klatek ocenia `status_X3`."""
    job = JOBY["X3"]
    kp = M13.kompletnosc(d, job, t_k, ctx["czasy"].get(job, {}).get("kod"))
    r = {"kompletnosc": kp, "inc": int(k["X3"]["inc"]), "kod_ccx": ctx["czasy"].get(job, {}).get("kod")}
    o = odczyt_dyn(d, job, ctx["wezel_P"], None, None) if (d / f"{job}.dat").exists() else {"t_s": [], "u_c_m": []}
    if o["t_s"]:
        j = int(np.argmax(o["u_c_m"]))
        t_end = kp["t_end_sta_s"] if kp["t_end_sta_s"] is not None else o["t_s"][-1]
        r["szczyt_dostepny"] = {"u_m": o["u_c_m"][j], "t_s": o["t_s"][j], "opis": f"w oknie 0–{t_end * 1e3:.4g} ms (bieg urwany)",
                                "s_u_m": max(abs(u) for u in o["u_c_m"]), "n_zapisow": len(o["t_s"])}
    r["u_max_okna"] = {"status": "BLOCKED", "kod": "E_URWANY"} if kp["kod"] == "E_URWANY" else {"status": "OCENIONY"}
    r["dV_max"] = {"status": "BLOCKED", "kod": "E_URWANY"} if kp["kod"] == "E_URWANY" else {"status": "OCENIONY"}
    return r


def status_X3(r: dict, ex: dict) -> str:
    """X3: odmowa kompletności (E_URWANY przy kodzie CCX ≠ 0), szczyt z opisem, BLOCKED u_max i ΔV_max, eksport dostępnych klatek
    z konwersją ≤ 0,1% skali."""
    return _status(r["kompletnosc"]["kod"] == "E_URWANY" and r["kod_ccx"] not in (0, None) and "szczyt_dostepny" in r
                   and r["u_max_okna"]["status"] == "BLOCKED" and r["dV_max"]["status"] == "BLOCKED" and ex.get("status") == "EKSPORT"
                   and ex.get("e_konwersji_skali_u") is not None and ex["e_konwersji_skali_u"] <= PROGI["T46_konwersja"])


# ======================= przygotowanie (deterministyczne, bez solvera; test P odtwarza) =======================
def wzorce(k: dict, demo: dict) -> dict:
    """Wzorce T45/T13 V3 z wymiarów karty demo (spec. §5): F = Δp_ref·A·n, M_O, pole liniowe, impuls trójkątny."""
    ob, t13 = k["obciazenie"], k["T13"]
    a, b = demo["x_do_m"] - demo["x_od_m"], demo["z_do_m"] - demo["z_od_m"]
    A_ = a * b
    n = np.asarray(demo["normalna"], float)
    c = np.array([0.5 * (demo["x_od_m"] + demo["x_do_m"]), demo["y_m"], 0.5 * (demo["z_od_m"] + demo["z_do_m"])])
    dp = float(ob["dp_ref_Pa"])
    F = dp * A_ * n
    O = c + np.asarray(k["T45"]["przesuniecie_O_m"], float)
    gx, gz = float(t13["g_x_Pa_m"]), float(t13["g_z_Pa_m"])
    I_x, I_z = b * a ** 3 / 12, a * b ** 3 / 12
    tt = [float(x) for x in t13["trojkat_t_s"]]
    return {"A_m2": A_, "srodek_m": c.tolist(), "narozniki_O_m": [demo["x_od_m"], demo["y_m"], demo["z_od_m"]],
            "T45": {"dp_Pa": dp, "F_N": F.tolist(), "O_m": O.tolist(), "M_O_Nm": np.cross(c - O, F).tolist()},
            "T13_liniowe": {"g_x_Pa_m": gx, "g_z_Pa_m": gz, "I_x_m4": I_x, "I_z_m4": I_z, "F_N": F.tolist(),
                            "M_c_Nm": (dp * A_ * np.array([-gz * I_z / A_, 0.0, gx * I_x / A_]) / dp * float(n[1])).tolist()},
            "T13_trojkat": {"t_s": tt, "I_Ns": 0.5 * dp * A_ * (tt[-1] - tt[0])}}


def przygotuj(k: dict, root: Path, out: Path, roboczy: bool) -> dict:
    """Wszystko przed solverem: siatki (S2, S3), seria Δp (O1), M12 i karty (T45, T13, X1, X2), wzorzec płyty, katalogi i decki CCX."""
    out = Path(out)
    ks = _json(root / k["wejscia"]["karta_siatek"]["plik"])
    geo = k15_2a.wczytaj_karte(root / ks["karta"], root)
    demo = _json(root / k["wejscia"]["karta_demo"]["plik"])["pola"]["panel"]["wartosc"]
    rama = ks["rama"]
    mapa = _json(root / k["wejscia"]["mapa_encji_K15_2b"]["plik"])
    mapa_cfd = mapa["eksporty"]["CFD"]
    para_B = _json(root / k["wejscia"]["para_K15_2b"]["plik"])
    inp_B = root / k["wejscia"]["FEA_B"]["plik"]
    zb = k["zbior"]
    ctx = {"out": out, "root": root, "zbior": zb, "normalna": [float(v) for v in demo["normalna"]], "grubosc": float(demo["grubosc_m"]),
           "punkt": [float(v) for v in k["punkt_m"]], "dt": float(k["dynamika"]["dt_s"]), "co": int(k["dynamika"]["zapis_sceny_co_przyrostow"])}
    # S2: generator W1 odtwarza FEA_R K15.2b (węzły, elementy, plik po nagłówku)
    pf = siatka_panelu_n(geo, ks["FEA"], k["siatki"]["FEA_B"]["n"], out / "siatki" / "S2" / "gmsh")
    fR = k15_2b.eksport_fea(out / "siatki" / "S2" / "FEA_R.inp", pf, geo, ks["FEA"], rama, False)
    p_ref, p_now = root / k["wejscia"]["FEA_R"]["plik"], out / "siatki" / "S2" / "FEA_R.inp"
    ref, nowy = p_ref.read_bytes(), p_now.read_bytes()
    dR, dN = encje.czytaj_inp(p_ref), encje.czytaj_inp(p_now)
    po_nag = nowy.split(b"\n", 2)[2] == ref.split(b"\n", 2)[2]
    ctx["S2"] = {"status": _status(dN["wezly"] == dR["wezly"] and dN["elementy"] == dR["elementy"] and po_nag and not fR["bledy"]),
                 "plik": "siatki/S2/FEA_R.inp", "wezly_identyczne": dN["wezly"] == dR["wezly"], "elementy_identyczne": dN["elementy"] == dR["elementy"],
                 "plik_po_naglowku_identyczny": po_nag, "identyczny_bajtowo": nowy == ref, "n_wezlow": len(dN["wezly"]), "n_elementow": len(dN["elementy"]),
                 "mesh_id": fR["mapa"]["mesh_id"], "mesh_id_K15_2b": mapa["poprzednie"]["FEA"]["mesh_id"], "n": list(k["siatki"]["FEA_B"]["n"])}
    # S3: siatka konstrukcji FEA_S i para CFD B2 ↔ FEA_S; A = a·b z karty demo
    A_demo = (demo["x_do_m"] - demo["x_od_m"]) * (demo["z_do_m"] - demo["z_od_m"])
    sS = siatka_fea(k, "FEA_S", geo, rama, mapa_cfd, ks["para_panelu"], out / "siatki" / "FEA_S")
    ctx["S3"] = {"status": _status(not sS["bledy_eksportu"] and not sS["bledy_pary"] and sS["pole_m2"] is not None
                                   and abs(sS["pole_m2"] - A_demo) <= 1e-9 * A_demo), "A_demo_m2": A_demo,
                 **{x: (_rel(v, out) if isinstance(v, Path) else v) for x, v in sS.items() if x not in ("para", "mapa")}}
    inp_S, para_S = sS["inp"], sS["para"]
    if para_S is None:
        raise K154aError("E_PARA", f"para CFD B2 ↔ FEA_S odrzucona: {sS['bledy_pary'] or sS['bledy_eksportu']}")
    ctx["mesh_id_S"] = sS["mesh_id"]
    # O1: seria Δp(t)
    seria = seria_dp(k, root)
    ctx["seria"] = seria
    ctx["dp_ref"] = seria["dp_ref"]
    wz = wzorce(k, demo)
    ctx["wzorce"] = wz
    sciana, druga = strony(k, demo["normalna"], seria["p0"])
    ctx["sciana"], ctx["druga"] = sciana, druga
    case = root / k["case_cfd_B2"]
    ob = k["obciazenie"]
    nazwa = ob["nazwa_amplitudy"]
    opis_amp = ["K15.4a M13 karta rozdzielona (W5): a(t) = dp(t)/dp_ref",
                f"dp = {ob['kolumna']} - p0; seria K15.3b scena/przebiegi.csv; punkt (0; 0) ze stanu poczatkowego",
                f"p0_Pa = {seria['p0']!r}; dp_ref_Pa = {seria['dp_ref']!r}; n = {len(seria['t'])}",
                f"seria_sha256 = {k['wejscia']['seria_K15_3b']['sha256']}"]
    # T45: pole p₀ + Δp_ref na FEA_S i FEA_B → karta rozdzielona
    pc = M12.plat_cfd(case, zb)
    ctx["obciazenie"] = {}
    for nm, inp, para in (("FEA_S", inp_S, para_S), ("FEA_B", inp_B, para_B)):
        kat = out / "obciazenie" / nm
        m = mapuj_pole(case, inp, para, [seria["p0"] + seria["dp_ref"]] * len(pc["faces"]), sciana, druga, wz["T45"]["O_m"], kat,
                       ob["region_gazu"], {"pole": "jednorodne p0 + dp_ref (pole odniesienia karty rozdzielonej)", "t_s": "umowne (przebieg: amplituda)"})
        if m["status"] != "PRZYJETE":
            raise K154aError("E_M12", f"{nm}: {m['kody']}")
        kr = karta_rozdzielona(m["sily"], inp, zb, seria["t"], seria["a"], kat, nazwa, opis_amp)
        ctx["obciazenie"][nm] = {"katalog": kat, "inp": inp, "raport": m["raport"], "karta": kr}
    # T13 (i): pole liniowe w środkach ścian CFD na FEA_S i FEA_B (K12.1: *CLOAD jednej chwili)
    c = np.asarray(wz["srodek_m"], float)
    gx, gz = wz["T13_liniowe"]["g_x_Pa_m"], wz["T13_liniowe"]["g_z_Pa_m"]
    lin = [seria["p0"] + seria["dp_ref"] + gx * (cf[0] - c[0]) + gz * (cf[2] - c[2]) for cf in pc["c"]]
    ctx["T13_liniowe"] = {}
    for nm, inp, para in (("FEA_S", inp_S, para_S), ("FEA_B", inp_B, para_B)):
        kat = out / "T13" / f"liniowe_{nm}"
        m = mapuj_pole(case, inp, para, lin, sciana, druga, wz["srodek_m"], kat, ob["region_gazu"],
                       {"pole": f"liniowe p0 + dp_ref + g_x(x − x_c) + g_z(z − z_c), g_x = {gx!r} Pa/m, g_z = {gz!r} Pa/m (T13)"})
        if m["status"] != "PRZYJETE":
            raise K154aError("E_M12", f"T13 {nm}: {m['kody']}")
        M13.karta_cload(m["sily"], inp, zb, kat / "cload.inp")
        ctx["T13_liniowe"][nm] = {"cload": kat / "cload.inp", "inp": inp}
    # T13 (ii): impuls trójkątny w karcie rozdzielonej (zegar CFD 10 µs)
    tt = wz["T13_trojkat"]["t_s"]
    dtc = float(np.median(np.diff(seria["t"][1:])))
    n_tr = int(round((tt[-1] - tt[0]) / dtc))
    t_tr = [tt[0] + i * (tt[-1] - tt[0]) / n_tr for i in range(n_tr + 1)]
    a_tr = list(np.interp(t_tr, tt, [0.0, 1.0, 0.0]))
    kat = out / "T13" / "trojkat"
    shutil.copytree(ctx["obciazenie"]["FEA_S"]["katalog"], kat, ignore=shutil.ignore_patterns("obciazenie_*.inp"))
    karta_rozdzielona(kat / "sily.csv", inp_S, zb, t_tr, a_tr, kat, "TRI",
                      [f"K15.4a T13 (ii): impuls trojkatny a = 0, 1, 0 w t = {tt} s; zegar {dtc!r} s"])
    ctx["T13_trojkat"] = {"katalog": kat, "nazwa": "TRI"}
    # X1: odwrócona normalna strony; X2: stary mesh_id (para z mesh_id FEA_R przy INP FEA_B)
    sc_x1 = {**sciana, "normalna": [-v for v in sciana["normalna"]]}
    x1 = mapuj_pole(case, inp_B, para_B, [seria["p0"] + seria["dp_ref"]] * len(pc["faces"]), sc_x1, druga, wz["T45"]["O_m"], out / "X1",
                    ob["region_gazu"], {})
    para_x2 = json.loads(json.dumps(para_B))
    para_x2["FEA"]["mesh_id"] = mapa["poprzednie"]["FEA"]["mesh_id"]
    x2 = mapuj_pole(case, inp_B, para_x2, [seria["p0"] + seria["dp_ref"]] * len(pc["faces"]), sciana, druga, wz["T45"]["O_m"], out / "X2",
                    ob["region_gazu"], {})
    for x, wyn, opis, kody in (("X1", x1, "sciana.normalna = −y przy plus = przedział łuku", ["E_NORMALNA"]),
                               ("X2", x2, f"para z mesh_id FEA_R ({para_x2['FEA']['mesh_id']}) przy INP FEA_B", ["E_MESH_ID"])):
        pl = sorted(_rel(p, out) for p in (out / x).rglob("*")) if (out / x).exists() else []
        ctx[x] = {"opis": opis, "kody_oczekiwane": kody, "wynik_M12": wyn["status"], "kody": wyn.get("kody", []), "bledy": wyn.get("bledy", []),
                  "pliki": pl, "ccx_uruchomiony": False,
                  "status": _status(wyn["status"] == "ODMOWA" and set(kody) <= set(wyn.get("kody", [])) and not pl)}
    # CCX: podpory, punkt, materiał, decki
    ctx["podpory"] = M13.podpory_brzegu(inp_S, zb, k["podpory"])
    ctx["wezel_P"] = M13.wezel_punktu(inp_S, k["punkt_m"])
    kS = ctx["obciazenie"]["FEA_S"]
    mat = out / "ccx" / "material.inp"
    mat.parent.mkdir(parents=True, exist_ok=True)
    zapisz_material(mat, demo["material"], k["material_ccx"])
    dyn = k["dynamika"]
    t_k = float(k["okno_robocze_s"]) if roboczy else float(dyn["t_konca_s"])
    inc = int(round(t_k / float(dyn["dt_s"])))
    ctx["t_k"], ctx["inc"] = t_k, inc
    P_, g = ctx["podpory"], float(demo["grubosc_m"])
    ccx = {}
    d = out / "ccx" / JOBY["M1"]
    katalog_ccx(d, inp_S, mat, kS["katalog"],
                amp_txt=f"** K15.4a M1: amplituda stala a = 1 (dp = dp_ref, karta T45)\n*AMPLITUDE, NAME={nazwa}, TIME=TOTAL TIME\n0, 1, 1, 1\n")
    _zapisz(d / f"{JOBY['M1']}.inp", M13.deck_panelu("statyka", "fea.inp", P_, ctx["wezel_P"], g, siatka_s=[0.0, 1.0], elset=zb,
                                                     nazwa_ccx=k["material_ccx"]))
    ccx["M1"] = d
    d = out / "ccx" / JOBY["M2"]
    katalog_ccx(d, inp_S, mat, None)
    _zapisz(d / f"{JOBY['M2']}.inp", M13.deck_panelu("czestosc", "fea.inp", P_, ctx["wezel_P"], g, elset=zb, nazwa_ccx=k["material_ccx"],
                                                     n_postaci=int(k["czestosc"]["n_postaci"])))
    ccx["M2"] = d
    d = out / "ccx" / JOBY["R1"]
    katalog_ccx(d, inp_S, mat, kS["katalog"])
    _zapisz(d / f"{JOBY['R1']}.inp", M13.deck_panelu("statyka", "fea.inp", P_, ctx["wezel_P"], g,
                                                     siatka_s=[0.0] + [float(x) for x in k["T13"]["chwile_R1_s"]], elset=zb, nazwa_ccx=k["material_ccx"]))
    ccx["R1"] = d
    for nm, inc_ in (("DYN", inc), ("X3", int(k["X3"]["inc"]))):
        d = out / "ccx" / JOBY[nm]
        katalog_ccx(d, inp_S, mat, kS["katalog"])
        _zapisz(d / f"{JOBY[nm]}.inp", deck_dynamiki(P_, ctx["wezel_P"], g, float(dyn["dt_s"]), t_k, inc_, float(dyn["alpha_hht"]),
                                                     int(dyn["zapis_sceny_co_przyrostow"]), nlgeom=bool(dyn["nlgeom"]), elset=zb,
                                                     nazwa_ccx=k["material_ccx"]))
        ccx[nm] = d
    ctx["ccx"] = ccx
    ctx["demo"] = demo
    return ctx


# ======================= ocena z plików przebiegu (run i testy na zapisanym przebiegu) =======================
def kontekst(out: Path, root: Path, k: dict, roboczy: bool, czasy: dict | None = None) -> dict:
    """Kontekst oceny odtworzony z katalogu przebiegu i wejść (bez generowania plików): seria Δp, wzorce, ścieżki kart i biegów CCX,
    węzeł środka i podpory z INP FEA_S, wagi ΔV z *CLOAD, V przedziału łuku, kody wywołań CCX (`czasy`: zapis S5)."""
    out, root = Path(out), Path(root)
    demo = _json(root / k["wejscia"]["karta_demo"]["plik"])["pola"]["panel"]["wartosc"]
    mapa = _json(root / k["wejscia"]["mapa_encji_K15_2b"]["plik"])
    zb = k["zbior"]
    inp_S, inp_B = out / "siatki" / "FEA_S" / "FEA_S.inp", root / k["wejscia"]["FEA_B"]["plik"]
    seria = seria_dp(k, root)
    dyn = k["dynamika"]
    t_k = float(k["okno_robocze_s"]) if roboczy else float(dyn["t_konca_s"])
    ctx = {"out": out, "root": root, "zbior": zb, "normalna": [float(v) for v in demo["normalna"]], "grubosc": float(demo["grubosc_m"]),
           "punkt": [float(v) for v in k["punkt_m"]], "dt": float(dyn["dt_s"]), "co": int(dyn["zapis_sceny_co_przyrostow"]), "demo": demo,
           "seria": seria, "dp_ref": seria["dp_ref"], "wzorce": wzorce(k, demo), "nazwa_amp": k["obciazenie"]["nazwa_amplitudy"],
           "obciazenie": {nm: {"katalog": out / "obciazenie" / nm, "inp": inp, "raport": _json(out / "obciazenie" / nm / "raport_M12.json")}
                          for nm, inp in (("FEA_S", inp_S), ("FEA_B", inp_B))},
           "T13_liniowe": {nm: {"cload": out / "T13" / f"liniowe_{nm}" / "cload.inp", "inp": inp} for nm, inp in (("FEA_S", inp_S), ("FEA_B", inp_B))},
           "T13_trojkat": {"katalog": out / "T13" / "trojkat", "nazwa": "TRI"},
           "podpory": M13.podpory_brzegu(inp_S, zb, k["podpory"]), "wezel_P": M13.wezel_punktu(inp_S, k["punkt_m"]),
           "t_k": t_k, "inc": int(round(t_k / float(dyn["dt_s"]))), "ccx": {nm: out / "ccx" / job for nm, job in JOBY.items()},
           "mesh_id_S": encje.czytaj_inp(inp_S)["naglowek_mesh_id"],
           "V_m3": float(mapa["eksporty"]["CFD"]["encje"][k["H2"]["przedzial"]]["V_m3"]), "czasy": czasy or {}}
    ctx["a_i"] = wagi_dV(ctx["obciazenie"]["FEA_S"]["katalog"] / "obciazenie_cload.inp", seria["dp_ref"])
    ctx["suma_F_ref_y_N"] = float(sum(v for _, dof, v in M13.czytaj_cload(ctx["obciazenie"]["FEA_S"]["katalog"] / "obciazenie_cload.inp")["wiersze"]
                                      if dof == 2))
    return ctx


def ocen(ctx: dict, k: dict) -> tuple[dict, dict, dict]:
    """Ocena z plików przebiegu bez solvera i bez konwersji VTU: T45, T13, O3i, M1, M2, R1, O5, Z1, stan X3. Zwraca (kontrole,
    przebieg sceny z polem u_y szczytu, wzorzec płyty)."""
    wz = wzorzec_plyty(ctx["demo"])
    K = {"T45": ocena_T45(k, ctx), "T13": ocena_T13(k, ctx, ctx["seria"])}
    K["O3i"] = {"status": "INFORMACYJNIE", "chwile": [{x: w[x] for x in ("chwila", "t_s", "O3i_roznica_M_wzgl")}
                                                      for w in K["T13"]["iii_obciazenie_rzeczywiste"]["P1"]["chwile"]]}
    K["M1"] = ocena_M1(ctx, ctx["ccx"]["M1"], wz)
    K["M2"] = ocena_M2(ctx["ccx"]["M2"], wz)
    K["R1"] = ocena_R1(k, ctx, ctx["ccx"]["R1"], ctx["seria"])
    dyn = ocena_dyn(k, ctx, ctx["ccx"]["DYN"], JOBY["DYN"], ctx["t_k"], ctx["inc"], True)
    K["O5"] = {x: v for x, v in dyn.items() if not x.startswith("_")}
    K["Z1"] = ocena_Z1(k, ctx["ccx"]["DYN"], JOBY["DYN"], float(ctx["demo"]["material"]["Re_Pa"]))
    K["X3"] = stan_X3(k, ctx, ctx["ccx"]["X3"], ctx["t_k"])
    return K, dyn, wz


def eksporty(ctx: dict, K: dict, dyn: dict, konwertuj: bool = True) -> None:
    """T46 i eksport X3: konwersja (gdy `konwertuj`) i ocena zapisanego eksportu; uzupełnia K o T46_eksport, T46 i X3 (eksport, status)."""
    out = ctx["out"]
    n_ocz = ctx["inc"] // ctx["co"]
    if dyn["status"] == "PASS":
        d, oe = ctx["ccx"]["DYN"], out / "scena"
        kv = konwertuj_scene(ctx, d, JOBY["DYN"], oe) if konwertuj else {"status": "EKSPORT"}
        ex = {**kv, **ocena_eksportu(ctx, d, JOBY["DYN"], oe, float(dyn["u_max_m"]))} if kv["status"] == "EKSPORT" else kv
    else:
        ex = {"status": "BLOCKED", "kod": "E_URWANY", "opis": "bieg sceny niekompletny (O5)"}
    K["T46_eksport"] = ex
    K["T46"] = (ocena_T46(ex, K["M1"], K["M2"], K["R1"], n_ocz) if ex.get("status") == "EKSPORT"
                else {"status": "BLOCKED", "kod": ex.get("kod"), "opis": ex.get("opis")})
    x3, d3 = K["X3"], ctx["ccx"]["X3"]
    if (d3 / f"{JOBY['X3']}.frd").exists() and "szczyt_dostepny" in x3:
        oe = out / "X3" / "eksport"
        kv = konwertuj_scene(ctx, d3, JOBY["X3"], oe) if konwertuj else {"status": "EKSPORT"}
        x3["eksport"] = {**kv, **ocena_eksportu(ctx, d3, JOBY["X3"], oe, x3["szczyt_dostepny"]["s_u_m"])} if kv["status"] == "EKSPORT" else kv
    else:
        x3["eksport"] = {"status": "BRAK_WEJSCIA"}
    x3["status"] = status_X3(x3, x3["eksport"])


# ======================= wykresy (zapis, nie kryterium) =======================
def _osie(ax, tytul: str | None = None) -> None:
    ax.grid(True, color=KOLOR["siatka"], linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(KOLOR["tekst2"])
    ax.tick_params(colors=KOLOR["tekst2"], labelsize=8)
    ax.xaxis.label.set_color(KOLOR["tekst"])
    ax.yaxis.label.set_color(KOLOR["tekst"])
    if tytul:
        ax.set_title(tytul, fontsize=9, color=KOLOR["tekst"], loc="left")


def _stopka(fig, kody, szer: int = 190) -> float:
    """Etykiety §7 dosłownie (spec.: także w tytułach wykresów, gdy dotyczą) jako stopka małym drukiem; zwraca ułamek wysokości."""
    import textwrap
    lin = []
    for kod in kody:
        lin += textwrap.wrap(f"{kod}: {ETYKIETY[kod]}", szer)
    fig.text(0.01, 0.006, "\n".join(lin), fontsize=6, color=KOLOR["tekst2"], va="bottom", ha="left", linespacing=1.25)
    return (len(lin) * 0.105 + 0.12) / fig.get_size_inches()[1]


def wykresy(out: Path, res: dict, ctx: dict, dyn: dict) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    W = out / "wykresy"
    W.mkdir(exist_ok=True)
    s = ctx["seria"]
    T = res["kontrole"]["T13"]["iii_obciazenie_rzeczywiste"]
    nag = f"K15.4a  run_id: {res['run_id']}  ({res['rodzaj']}; pokaz techniczny V3, geometria demo)"
    zr = "obciążenie: p̄ panelu K15.3b (CFD B3) − p₀"
    pliki = {}
    # 1. Δp(t) i F_y(t) kart wobec CFD
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 7.4), sharex=True)
    for ax in (a1, a2):
        ax.axvspan(0, 50, color=KOLOR["okno"], zorder=0)
    a1.plot(s["t"] * 1e3, s["dp"] / 1e3, color=KOLOR["s1"], lw=1.6)
    a1.set_ylabel("Δp = p̄ − p₀ [kPa]")
    a1.text(1, 0.5, "okno T09 obciążenia (K15.3c): 0–50 ms", fontsize=8, color=KOLOR["tekst2"], transform=a1.get_xaxis_transform())
    _osie(a1, "Różnica ciśnień na panelu (seria CFD, punkt (0; 0) ze stanu początkowego)")
    ta, aa = czytaj_amplitude(ctx["obciazenie"]["FEA_S"]["katalog"] / "obciazenie_amp.inp", ctx["nazwa_amp"])
    a2.plot(s["t"] * 1e3, s["dp"] * T["A_CFD_m2"] / 1e3, color=KOLOR["s1"], lw=2.4, label="CFD: Δp·A (polyMesh B2)")
    a2.plot(ta * 1e3, aa * ctx["suma_F_ref_y_N"] / 1e3, color=KOLOR["s2"], lw=1.2, ls="--", label="karty CCX: a(t)·ΣF_ref (FEA_S)")
    a2.set_ylabel("F_y [kN]")
    a2.set_xlabel("t [ms]")
    a2.legend(frameon=False, fontsize=8, labelcolor=KOLOR["tekst"])
    _osie(a2, f"Siła na panel: max |ΔF|/F_max = {T['e_F_max_skali']:.2e} (próg 1%)")
    fig.suptitle(f"{nag}\n{zr}", fontsize=9, color=KOLOR["tekst"], x=0.01, ha="left")
    fig.tight_layout(rect=(0, _stopka(fig, ("E1", "E2", "E3", "E4", "E5")), 1, 0.94))
    pliki["obciazenie"] = W / "K15_4a_obciazenie.png"
    fig.savefig(pliki["obciazenie"], dpi=110)
    plt.close(fig)
    if dyn.get("t_s"):
        tz = np.array([0.0] + dyn["t_s"])
        uz = np.array([0.0] + dyn["u_c_m"])
        # 2. u_c(t) i Δp(t) (dwa panele, wspólna oś czasu)
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 7.0), sharex=True)
        a1.plot(tz * 1e3, uz * 1e3, color=KOLOR["s1"], lw=1.8, marker="o", ms=2.5)
        a1.plot([dyn["t_u_max_s"] * 1e3], [dyn["u_max_m"] * 1e3], ls="none", marker="o", ms=8, mfc="none", mec=KOLOR["tekst"], mew=1.0)
        a1.text(0.01, 0.97, f"u_max = {dyn['u_max_m'] * 1e3:.3f} mm w t = {dyn['t_u_max_s'] * 1e3:.0f} ms (kółko; zapis co 1 ms)",
                transform=a1.transAxes, va="top", ha="left", fontsize=8, color=KOLOR["tekst"])
        a1.set_ylabel("u_y środka [mm]")
        _osie(a1, "Ugięcie środka panelu (CCX *DYNAMIC NLGEOM, FEA_S 40×56, bez tłumienia — E6)")
        a2.plot(s["t"] * 1e3, s["dp"] / 1e3, color=KOLOR["s1"], lw=1.4)
        a2.set_ylabel("Δp [kPa]")
        a2.set_xlabel("t [ms]")
        _osie(a2, "Obciążenie (jednorodne, E4)")
        a2.set_xlim(0, ctx["t_k"] * 1e3)
        fig.suptitle(f"{nag}\n{zr}", fontsize=9, color=KOLOR["tekst"], x=0.01, ha="left")
        fig.tight_layout(rect=(0, _stopka(fig, ("E2", "E5", "E6")), 1, 0.94))
        pliki["u_c"] = W / "K15_4a_u_c.png"
        fig.savefig(pliki["u_c"], dpi=110)
        plt.close(fig)
    if dyn.get("_uy_szczytu"):
        # 3. mapa u_y(x, z) w chwili u_max
        Wz = encje.czytaj_inp(ctx["out"] / "siatki" / "FEA_S" / "FEA_S.inp")["wezly"]
        n_ = sorted(dyn["_uy_szczytu"])
        X = np.array([Wz[n][0] for n in n_])
        Z = np.array([Wz[n][2] for n in n_])
        U = np.array([dyn["_uy_szczytu"][n] for n in n_]) * 1e3
        fig, ax = plt.subplots(figsize=(6.6, 8.2))
        cm = LinearSegmentedColormap.from_list("rampa", RAMPA)
        tc = ax.tricontourf(X, Z, U, levels=14, cmap=cm)
        cb = fig.colorbar(tc, ax=ax, shrink=0.8)
        cb.set_label("u_y [mm]", color=KOLOR["tekst"])
        cb.ax.tick_params(colors=KOLOR["tekst2"], labelsize=8)
        kp = dyn["klatka_szczytu"]
        ax.plot([ctx["punkt"][0]], [ctx["punkt"][2]], marker="+", ms=12, color=KOLOR["tekst"])
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("z [m]")
        _osie(ax, f"u_y(x, z) w t = {kp['t_s'] * 1e3:.0f} ms: maks. {kp['u_y_max_wezly_m'] * 1e3:.3f} mm (węzeł {kp['wezel_u_y_max']}), "
                  f"min {U.min():.3f} mm; + = środek")
        fig.suptitle(f"{nag}\n{zr}", fontsize=7.5, color=KOLOR["tekst"], x=0.01, ha="left")
        fig.tight_layout(rect=(0, _stopka(fig, ("E5", "E6"), szer=135), 1, 0.94))
        pliki["mapa_uy"] = W / "K15_4a_mapa_uy.png"
        fig.savefig(pliki["mapa_uy"], dpi=110)
        plt.close(fig)
    if dyn.get("dV_m3"):
        # 4. ΔV/V(t) z linią 1% (H2)
        V = ctx["V_m3"]
        fig, ax = plt.subplots(figsize=(9, 5.0))
        ax.plot(np.array([0.0] + dyn["t_plat_s"]) * 1e3, np.array([0.0] + dyn["dV_m3"]) / V * 100, color=KOLOR["s1"], lw=1.8)
        ax.axhline(1.0, color=KOLOR["tekst2"], lw=1.0, ls="--")
        ax.text(1, 1.0, " próg H2: 1%", va="bottom", fontsize=8, color=KOLOR["tekst2"], transform=ax.get_yaxis_transform())
        ax.set_ylim(0, max(1.15, 1.1 * max(dyn["dV_m3"]) / V * 100))
        ax.set_xlabel("t [ms]")
        ax.set_ylabel("ΔV/V przedziału łuku [%]")
        _osie(ax, f"ΔV/V(t) z ugięcia panelu: maks. {max(dyn['dV_m3']) / V * 100:.4f}% (V = {V:.6g} m³; ocena H2 w K15.4b)")
        fig.suptitle(f"{nag}\n{zr}", fontsize=9, color=KOLOR["tekst"], x=0.01, ha="left")
        fig.tight_layout(rect=(0, _stopka(fig, ("E5", "E6")), 1, 0.89))
        pliki["dV_V"] = W / "K15_4a_dV_V.png"
        fig.savefig(pliki["dV_V"], dpi=110)
        plt.close(fig)
    return {n: {"plik": _rel(p, out), "sha256": sha256_file(p)} for n, p in pliki.items()}


# ======================= przebieg =======================
def run(runs: Path, run_id: str | None = None, root: Path = ROOT, roboczy: bool = False) -> Path:
    import scipy
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"K15.4a-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    k = wczytaj_karte(root)
    res = {"run_id": run_id, "stage": "K15",
           "increment": "K15.4a panel V3 w CCX dynamicznie: obciążenie M12 → karta rozdzielona → *DYNAMIC NLGEOM; u(t), VTU/PVD, ΔV(t) (T45, T13, T46)",
           "rodzaj": "ROBOCZY" if roboczy else "TECH", "etykieta": ETYKIETA, "etykiety": ETYKIETY, "started": t0.isoformat(), "code_sha256": kod,
           "env": env_versions() | {"scipy": scipy.__version__}, "spec": {"file": SPEC_REL, "sha256": sha256_file(root / SPEC_REL)},
           "karta": {"file": KARTA_REL, "sha256": sha256_file(root / KARTA_REL)},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k15_4a"] + sys.argv[1:]), "kontrole": {}}
    K = res["kontrole"]
    K["S4"] = kontrola_karty(k)
    K["S1"] = kontrola_wejsc(k, root)
    gen = przygotuj(k, root, out, roboczy)
    res["okno_s"], res["przyrosty"] = gen["t_k"], gen["inc"]
    K["S2"], K["S3"], K["O1"] = gen["S2"], gen["S3"], gen["seria"]["O1"]
    K["X1"], K["X2"] = gen["X1"], gen["X2"]
    res["obciazenie"] = {nm: {"katalog": _rel(x["katalog"], out), "karta": x["karta"], "M12": {kk: x["raport"][kk] for kk in ("zrodlo", "wezly", "pokrycie")}}
                         for nm, x in gen["obciazenie"].items()}
    res["strony"] = {"sciana": gen["sciana"], "druga": gen["druga"]}
    # CCX (kolejno)
    cz = {}
    for nm in ("M1", "M2", "R1", "DYN", "X3"):
        cz[JOBY[nm]] = uruchom(gen["ccx"][nm], JOBY[nm], int(k["timeout_ccx_s"]))
    K["S5"] = {"status": "ZAPIS", "wywolania": cz, "suma_zegara_s": sum(v["czas_s"] for v in cz.values()),
               "suma_calculix_s": sum(v["czas_calculix_s"] or 0.0 for v in cz.values()),
               "suma_zegara_h": sum(v["czas_s"] for v in cz.values()) / 3600, "wersja_ccx": next((v["wersja"] for v in cz.values() if v["wersja"]), None)}
    # ocena z plików przebiegu (ta sama funkcja wołana przez testy na zapisanym przebiegu)
    ctx = kontekst(out, root, k, roboczy, cz)
    res["punkt"] = {"wezel": ctx["wezel_P"], "xyz_m": ctx["punkt"], "wezel_rozwiniety_xyz_m": punkt_zewnetrzny(ctx)}
    res["podpory"] = {"dof": ctx["podpory"]["dof"], "n_wezlow": len(ctx["podpory"]["wezly"]), "rodzaj": ctx["podpory"]["rodzaj"]}
    res["V_m3"] = {"wartosc": ctx["V_m3"], "zrodlo": f"mapa encji K15.2b, cellZone {k['H2']['przedzial']}"}
    Kc, dyn, wz = ocen(ctx, k)
    K.update(Kc)
    res["wzorzec_plyty"] = wz
    eksporty(ctx, K, dyn, konwertuj=True)
    z1_ok = K["Z1"]["status"] == "PASS"
    res["wyniki"] = {
        "u_max_m": dyn.get("u_max_m") if z1_ok else None, "u_max_sceny_m": dyn.get("u_max_m"), "t_u_max_s": dyn.get("t_u_max_s"),
        "u_max_status": "ZAPIS" if z1_ok else "BLOCKED",
        "u_max_opis": "u_c,max z zapisu co 1 ms (scena; u_max odbiorowe: poziom bazowy T09, K15.4b)"
                      + ("" if z1_ok else f"; BLOCKED: {ETYKIETA_Z1}"),
        "dV_max_m3": dyn.get("dV_max_m3"), "dV_V_max": (dyn["dV_max_m3"] / ctx["V_m3"]) if dyn.get("dV_max_m3") is not None else None,
        "t_dV_max_s": dyn.get("t_dV_max_s"), "vM_max_Pa": K["Z1"].get("vM_max_Pa"), "f1_Hz": K["M2"]["f1_Hz"], "u_c_statyka_10kPa_m": K["M1"]["u_c_m"],
        "etykieta_modelu": None if z1_ok else ETYKIETA_Z1}
    _przebieg_csv(out / "przebieg_u.csv", dyn, ctx)
    S_ok = all(K[x]["status"] in ("PASS", "ZAPIS") for x in ("S1", "S2", "S3", "S4", "S5"))
    res["S"] = _status(S_ok)
    res["T45"], res["T13"], res["T46"] = K["T45"]["status"], K["T13"]["status"], K["T46"]["status"]
    res["X"] = _status(all(K[x]["status"] == "PASS" for x in ("X1", "X2", "X3")))
    try:
        res["wykresy"] = wykresy(out, res, ctx, dyn)
    except Exception as e:  # wykres nie jest kryterium (lekcja K03.3)
        res["wykresy"] = {"status": "BRAK", "blad": repr(e)}
    res["wejscia_po"] = wejscia_po(K["S1"], root)
    res["pliki_sha256"] = {_rel(p, out): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file() and p.name != "results.json"}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    _wjson(out / "results.json", res)
    return out


def _przebieg_csv(path: Path, dyn: dict, ctx: dict) -> None:
    """Przebieg sceny z .dat: t, u_c, ΔV, ΔV/V, a(t) i F_y(t) kart (wiersze zapisu CCX; bez t = 0)."""
    if not dyn.get("t_s"):
        return
    ta, aa = czytaj_amplitude(ctx["ccx"]["DYN"] / "obciazenie_amp.inp", ctx["nazwa_amp"])
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("t_s,u_c_m,dV_m3,dV_V,a,F_y_N\n")
        for i, t in enumerate(dyn["t_s"]):
            a = float(np.interp(t, ta, aa))
            dv = dyn["dV_m3"][i] if dyn.get("dV_m3") else float("nan")
            f.write(f"{t!r},{dyn['u_c_m'][i]!r},{dv!r},{dv / ctx['V_m3']!r},{a!r},{a * ctx['suma_F_ref_y_N']!r}\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--roboczy", action="store_true")
    a = ap.parse_args(argv)
    print(run(Path(a.runs), roboczy=a.roboczy))
    return 0


if __name__ == "__main__":
    sys.exit(main())
