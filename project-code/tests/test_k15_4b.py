"""K15.4b — T09 V3: zbieżność u_max środka panelu po siatce FEA (28×40, 40×56, 56×80 przy Δt 0,1 ms) i po kroku czasu (0,2 / 0,1 /
0,05 ms na 40×56) przy wejściach zamrożonych; H2: e = ΔV_max/V przedziału łuku z biegu sceny K15.4a, U95, reguła CLAUDE.md; XO, XH.
Kryteria: raporty/K15_4_specyfikacja.md §6 (T09, H2), §4 W7, §7 (etykiety) i raporty/K15_4_specyfikacja_uzupelnienie_1.md (U1–U4).
Uzupełnienie 2 (raporty/K15_4_specyfikacja_uzupelnienie_2.md, sha256 66c94d8a…ec2b, V4): testy X_H2_granice, X_T09_poziom,
X_wejscia_po i W1_frd_sha (gałęzie bez pokrycia, ustalenia R2, R3, R5 recenzji fazy 1); treść ustalona przed wynikiem odbiorowym.
Stałe ze spec., nie z results ani z karty. Odczyt niezależny: parsery z tests/test_k15_4a.py (INP, decki i karty CCX, .dat, .sta,
.frd; bez arcflash) i własna ocena osi i H2 w tym pliku. Testy K i P wołają kod (arcflash.k15_4b) na danych zapisanego przebiegu
(mutacje kodu oceniane bez ponownego CCX)."""
import functools
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from tests.test_k15_4a import (DEMO, F_T45, H, KARTA, LX, LZ, M_T45, O_T45, PR, PUNKT, ROOT, RUN_B2, SPEC, SPEC_SHA, V_LUKU, X0, Z0, J,
                               _e, _etykiety_spec, _norm, cload, dat_bloki, dV_dat, dV_frd, inp, kroki_decku, nset_decku, shaf,
                               slowa_kluczowe, sta, sumy)

# uzupełnienie 1 specyfikacji (U1–U4), przypięte
UZUP, UZUP_SHA = "raporty/K15_4_specyfikacja_uzupelnienie_1.md", "326e710a203963bda4aac023ee61410056f9448a89641c082f2ab7fb34b50c13"
KODY = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]
# spec. §6 (T09, H2), §4 W6–W7
DT0 = 1e-4
POZIOMY = {"h1": ("FEA_B", DT0, 28, 40), "h2": ("FEA_S", DT0, 40, 56), "h3": ("FEA_S2", DT0, 56, 80),
           "dt1": ("FEA_S", 2e-4, 40, 56), "dt3": ("FEA_S", 5e-5, 40, 56)}
OSIE = {"h": (("h1", "h2", "h3"), 0.05), "dt": (("dt1", "h2", "dt3"), 0.03)}
SZUM = 1e-4
PROG_H2, U95_WZGL, U95_PROBK, EPS_PONAD = 0.01, 0.05, 0.04, 0.01
XO, XH = [100.0, 100.5, 102.0], 0.012
OPIS_H2 = "interpretacja jednokierunkowa wstrzymana"
D_KLAPA, D_PRZEGRODA = 0.693, 1.019
# pliki przebiegu K15.4a czytane przez K15.4b (amplituda, materiał, siatka FEA_S, karty *CLOAD FEA_S i FEA_B, ΔV(t) sceny)
PLIKI_K154A = ("results.json", "ccx/dyn/obciazenie_amp.inp", "ccx/dyn/obciazenie_cload.inp", "ccx/dyn/dyn.dat", "ccx/material.inp",
               "siatki/FEA_S/FEA_S.inp", "obciazenie/FEA_S/obciazenie_cload.inp", "obciazenie/FEA_B/obciazenie_cload.inp")


def _etykiety_b() -> dict:
    """Etykiety K15.4b dosłownie (uzupełnienie 1 U4 pkt 4): E1–E3, E5, E6 ze spec. §7; E4 (wersja 2), E7 i E8 z U1–U3 uzupełnienia."""
    s = (ROOT / UZUP).read_text(encoding="utf-8")
    sek = s[s.index("## U1."):s.index("## U4.")]
    u = {m.group(1): _norm(m.group(2)) for m in re.finditer(r"\*\*(E\d) \([^)]*\):\*\* „(.*?)”", sek, re.S)}
    sp = _etykiety_spec()
    assert set(u) == {"E4", "E7", "E8"} and set(sp) == {"E1", "E2", "E3", "E4", "E5", "E6"}, (sorted(u), sorted(sp))
    return {x: u.get(x, sp.get(x)) for x in KODY}


def okno(r: dict) -> float:
    """t_k biegów T09: odbiorowy 0,1 s, roboczy (--roboczy) 0,02 s (spec. §1)."""
    return 0.02 if r["rodzaj"] == "ROBOCZY" else 0.1


def n_inc(r: dict, nm: str) -> int:
    return int(round(okno(r) / POZIOMY[nm][1]))


def run_a(r: dict) -> Path:
    """Przebieg K15.4a z bramki S1; w INDEX wpis K15.4a o tym run_id ze statusem ODEBRANY* (odczyt niezależny)."""
    b = r["kontrole"]["S1"]["bramki_INDEX"]["K15.4a"]
    w = [json.loads(x) for x in (ROOT / "runs/INDEX.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    st = [x["status"] for x in w if x.get("run_id") == b["run_id"]]
    assert b["run_id"].startswith("K15.4a-") and st and st[-1].startswith("ODEBRANY") and b["status"] == st[-1], (b, st)
    return ROOT / "runs" / b["run_id"]


def siatka(out: Path, A: Path, nm: str) -> Path:
    return {"FEA_B": ROOT / RUN_B2 / "FEA/FEA_B.inp", "FEA_S": A / "siatki/FEA_S/FEA_S.inp",
            "FEA_S2": out / "siatki/FEA_S2/FEA_S2.inp"}[POZIOMY[nm][0]]


def karta_cl(out: Path, A: Path, nm: str) -> Path:
    return {"FEA_B": A / "obciazenie/FEA_B/obciazenie_cload.inp", "FEA_S": A / "obciazenie/FEA_S/obciazenie_cload.inp",
            "FEA_S2": out / "obciazenie/FEA_S2/obciazenie_cload.inp"}[POZIOMY[nm][0]]


def wezel(W: dict) -> int:
    k = [n for n, x in W.items() if np.max(np.abs(x - PUNKT)) <= 1e-9]
    assert len(k) == 1, k
    return k[0]


def brzeg(W: dict) -> set:
    return {n for n, x in W.items() if min(abs(x[0] - X0), abs(x[0] - X0 - LX), abs(x[2] - Z0), abs(x[2] - Z0 - LZ)) <= 1e-9}


@functools.lru_cache(maxsize=None)
def poziom(rd: str, nm: str) -> dict:
    """Odczyt niezależny poziomu: u_c co przyrost z .dat (PUNKT), .sta, liczba elementów fea.inp."""
    D = Path(rd) / "T09" / nm
    d = inp(str(D / "fea.inp"))
    n = wezel(d["W"])
    h = [(t, b[n][1]) for t, b in dat_bloki(str(D / f"t09_{nm}.dat"))[("U", "PUNKT")]]
    j = int(np.argmax([u for _, u in h]))
    return {"h": h, "u_max": h[j][1], "t_u_max": h[j][0], "sta": sta(D / f"t09_{nm}.sta"), "n_el": len(d["E"]), "wezel": n}


def os_ref(rd: str, o: str) -> dict:
    """Ocena osi T09 niezależnie (spec. §6): ε₂₃ = |f₃ − f₂|/|f₃|, BLOCKED E_NIEUPORZADKOWANA gdy |d₂₃| ≥ |d₁₂| poza szumem 1e-4;
    r = √(N_el,drobna/N_el,gruba) (oś h) albo Δt_gruby/Δt_drobny; rząd p i GCI dla r₂₁ = r₃₂ (wzór zamknięty)."""
    nm, lim = OSIE[o]
    f = [poziom(rd, x)["u_max"] for x in nm]
    if o == "h":
        n = [poziom(rd, x)["n_el"] for x in nm]
        r21, r32 = math.sqrt(n[1] / n[0]), math.sqrt(n[2] / n[1])
    else:
        d = [POZIOMY[x][1] for x in nm]
        r21, r32 = d[0] / d[1], d[1] / d[2]
    d12, d23 = f[1] - f[0], f[2] - f[1]
    eps = abs(d23) / abs(f[2])
    szum = abs(d12) <= SZUM * abs(f[2]) and abs(d23) <= SZUM * abs(f[2])
    upo = szum or abs(d23) < abs(d12)
    w = "BLOCKED" if not upo else ("FAIL" if eps > lim else "PASS")
    p = gci = None
    if upo and d12 * d23 > 0 and not szum:
        assert r21 == r32
        p = math.log(abs(d12 / d23)) / math.log(r21)
        gci = 1.25 * eps / (r32 ** p - 1.0) if p > 0 else None
    return {"poziomy": list(nm), "f": f, "eps23": eps, "werdykt": w, "kod": None if upo else "E_NIEUPORZADKOWANA", "r21": r21, "r32": r32,
            "rzad_p": p, "GCI3": gci, "limit": lim}


def t09_ref(rd: str) -> str:
    w = [os_ref(rd, o)["werdykt"] for o in OSIE]
    return "FAIL" if "FAIL" in w else ("BLOCKED" if "BLOCKED" in w else "PASS")


@functools.lru_cache(maxsize=None)
def h2_ref(rd: str) -> dict:
    """H2 niezależnie: ΔV(t) sceny K15.4a dwiema drogami (.dat: węzły S4 płata; .frd: średnia dwóch powierzchni węzłów rozwiniętych),
    e = max ΔV / V_łuku (spec.), U95 = 0,05·e albo (0,04 + max ε₂₃)·e, reguła CLAUDE.md."""
    r = J(Path(rd) / "results.json")
    A = run_a(r)
    a, b = dV_dat(A), dV_frd(A)
    j = int(np.argmax([x for _, x in a]))
    e = a[j][1] / V_LUKU
    eps = max(os_ref(rd, o)["eps23"] for o in OSIE)
    wz = U95_WZGL if eps <= EPS_PONAD else U95_PROBK + eps
    U = wz * e
    w = "PASS" if e + U <= PROG_H2 else ("FAIL" if e - U > PROG_H2 else "BLOCKED")
    return {"a": a, "b": b, "e": e, "t": a[j][0], "U95": U, "U95_wzgl": wz, "eps_max": eps, "werdykt": w}


@functools.lru_cache(maxsize=None)
def ocena_kodu(rd: str) -> tuple:
    """Kod (arcflash.k15_4b) na zapisanym przebiegu: poziomy z plików, ocena bez solvera."""
    from arcflash import k15_4b as K
    out = Path(rd)
    r = J(out / "results.json")
    k = K.A4.wczytaj_karte(ROOT)
    return K.ocen(out, ROOT, k, r["rodzaj"] == "ROBOCZY", r["kontrole"]["S5"]["wywolania"], run_a(r))


def _js(x):
    return json.loads(json.dumps(x))


# ---------- W: wejścia, wersje, etykiety ----------
def test_W1_wejscia_K15_4a_karta_wersje(k154b_run):
    out, r = k154b_run
    assert r["stage"] == "K15" and r["rodzaj"] in ("TECH", "ROBOCZY") and r["run_id"] == out.name and out.name.startswith("K15.4b-")
    assert r["spec"] == {"file": SPEC, "sha256": SPEC_SHA} and shaf(ROOT / SPEC) == SPEC_SHA
    assert r["spec_uzupelnienie"] == {"file": UZUP, "sha256": UZUP_SHA} and shaf(ROOT / UZUP) == UZUP_SHA
    assert r["karta"] == {"file": KARTA, "sha256": shaf(ROOT / KARTA)}
    S1 = r["kontrole"]["S1"]
    A = run_a(r)
    assert S1["status"] == "PASS" and set(S1["bramki_INDEX"]) == {"K15.2b", "K15.3b", "K15.3c", "K15.4a"}
    assert {e: v["status"] for e, v in S1["bramki_INDEX"].items() if e != "K15.4a"} == {"K15.2b": "ODEBRANY", "K15.3b": "ODEBRANY_WYNIK_FAIL",
                                                                                         "K15.3c": "ODEBRANY"}
    for grupa in ("wejscia_sha256", "przypiete_sha256", "czytane_sha256", "K15_4a_sha256"):
        for rel, s in S1[grupa].items():
            assert shaf(ROOT / rel) == s, rel
    ra = J(A / "results.json")
    assert set(S1["K15_4a_sha256"]) == {f"runs/{A.name}/{p}" for p in PLIKI_K154A}
    for p in PLIKI_K154A[1:]:
        assert S1["K15_4a_sha256"][f"runs/{A.name}/{p}"] == ra["pliki_sha256"][p], p
    assert ra["rodzaj"] == "TECH" and ra["T45"] == ra["T13"] == ra["T46"] == "PASS"
    k = J(ROOT / KARTA)
    assert {w["plik"]: w["sha256"] for w in k["wejscia"].values()} == S1["wejscia_sha256"]
    n = sum(len(S1[g]) for g in ("wejscia_sha256", "przypiete_sha256", "czytane_sha256", "K15_4a_sha256"))
    assert r["wejscia_po"] == {"zgodne": True, "zmienione": [], "n_plikow": n}
    assert r["kontrole"]["S4"]["status"] == "PASS" and r["S"] == "PASS" and r["S_kod"] is None
    S5 = r["kontrole"]["S5"]
    assert "2.22" in S5["wersja_ccx"] and set(S5["wywolania"]) == {f"t09_{nm}" for nm in POZIOMY}
    assert S5["suma_zegara_s"] == pytest.approx(sum(v["czas_s"] for v in S5["wywolania"].values()), rel=1e-12)
    kpl = [v["czas_calculix_s"] for v in S5["wywolania"].values() if v["czas_calculix_s"] is not None]
    assert len(kpl) == len(POZIOMY) == S5["n_biegow_z_czasem_calculix"] and S5["suma_calculix_s"] == pytest.approx(sum(kpl), rel=1e-12)
    assert "tylko biegi kompletne" in S5["suma_calculix_opis"]                       # uzupełnienie 1 U4 pkt 7
    assert r["env"]["numpy"] and r["env"]["scipy"]


def test_W1_frd_sha_K15_4a(k154b_run):
    """Uzupełnienie 2 V4 (R5): .frd sceny K15.4a (druga droga ΔV w H2) ma SHA z zapisu przebiegu K15.4a."""
    out, r = k154b_run
    A = run_a(r)
    assert shaf(A / "ccx/dyn/dyn.frd") == J(A / "results.json")["pliki_sha256"]["ccx/dyn/dyn.frd"]


def test_W2_etykiety_i_wykresy(k154b_run):
    from arcflash import k15_4b as K
    out, r = k154b_run
    ref = _etykiety_b()
    assert list(r["etykiety"]) == KODY and {x: _norm(v) for x, v in r["etykiety"].items()} == ref
    assert r["etykieta"] == "pokaz techniczny V3 na geometrii demo (D01 v2); jawne, bez powiernika (D03 v4); TECH"
    w = r["wykresy"]
    assert set(w) == {"T09_u_c", "H2"}
    for n, v in w.items():
        assert (out / v["plik"]).stat().st_size > 20000 and shaf(out / v["plik"]) == v["sha256"], n
        assert v["etykiety"] == KODY, n                                                # uzupełnienie 1 U4 pkt 4
    x = h2_ref(str(out))
    lo, hi = w["H2"]["zakres_y_pct"]                                                   # uzupełnienie 1 U4 pkt 5
    assert lo <= min(0.0, min(y for _, y in x["a"]) / V_LUKU * 100) and hi >= max(PROG_H2, x["e"] + x["U95"]) * 100
    # kod (następny przebieg i scena C2): te same etykiety i kody wykresów
    assert list(K.ETYKIETY) == KODY and {x: _norm(v) for x, v in K.ETYKIETY.items()} == ref
    assert {n: list(v) for n, v in K.ETYKIETY_WYKRESOW.items()} == {"T09_u_c": KODY, "H2": KODY}


# ---------- S6: siatka FEA_S2 i siły M12 ----------
def test_S6_siatka_FEA_S2_i_sily(k154b_run):
    out, r = k154b_run
    d = inp(str(out / "siatki/FEA_S2/FEA_S2.inp"))
    W, E = d["W"], d["E"]
    nx, nz = POZIOMY["h3"][2:]
    assert len(W) == (nx + 1) * (nz + 1) and len(E) == nx * nz and {t for t, _ in E.values()} == {"S4"}
    assert sorted(d["NS"]["PANEL_Y_MAX"]) == sorted(W) and d["naglowek"] == d["mesh_id_tresci"]
    assert d["naglowek"].startswith("V3-DEMO:FEA_panel_56x80:")
    ij = set()
    for x in W.values():
        i, j = round((x[0] - X0) / (LX / nx)), round((x[2] - Z0) / (LZ / nz))
        assert abs(x[0] - X0 - i * LX / nx) <= 1e-12 and abs(x[2] - Z0 - j * LZ / nz) <= 1e-12 and abs(x[1] - PUNKT[1]) <= 1e-12, x
        ij.add((i, j))
    assert ij == {(i, j) for i in range(nx + 1) for j in range(nz + 1)}
    A, n_plus = 0.0, 0
    for _, q in E.values():
        s = np.cross(W[q[2]] - W[q[0]], W[q[3]] - W[q[1]]) / 2
        A += np.linalg.norm(s)
        n_plus += s[1] > 0
    assert A == pytest.approx(0.7, rel=1e-12) and n_plus == len(E)
    p = J(out / "siatki/FEA_S2/para.json")
    assert p["FEA"]["mesh_id"] == d["naglowek"] and p["CFD"]["mesh_id"] == J(ROOT / RUN_B2 / "mapa_encji.json")["eksporty"]["CFD"]["mesh_id"]
    assert p["para"] == {"nazwa": "panel", "CFD": "panel_y_max", "FEA": "panel_y_max"} and p["rama"]["id"] == "V3-rama-1"
    D = out / "obciazenie/FEA_S2"
    rows, o = cload(D / "obciazenie_cload.inp")
    F, M = sumy(rows, W, O_T45)
    assert _e(F, F_T45) <= PR["T45_F"] and _e(M, M_T45) <= PR["T45_M"], (F, M)
    assert o == {"AMPLITUDE": "DP"} and {dof for _, dof, _ in rows} == {2} and min(v for _, _, v in rows) > 0
    assert (D / "obciazenie_cload.inp").read_text(encoding="utf-8").splitlines()[0] == f"** mesh_id = {d['naglowek']}"
    L = [x for x in (D / "sily.csv").read_text(encoding="utf-8").splitlines() if x and not x.startswith("#")]
    sc = [x.split(",") for x in L[1:]]
    assert L[0] == "mesh_id,node_id,dof,t_s,F,jednostka" and {c[0] for c in sc} == {d["naglowek"]} and len(sc) == 3 * len(W)
    Fs = np.zeros(3)
    for c in sc:
        Fs[int(c[2]) - 1] += float(c[4])
    assert np.linalg.norm(Fs - F) <= 1e-10 * np.linalg.norm(F)
    v = r["kontrole"]["S6"]
    assert v["status"] == "PASS" and v["mesh_id"] == d["naglowek"] and v["n_elementow"] == len(E)
    assert np.linalg.norm(np.array(v["F_N"]) - F) <= 1e-12 * np.linalg.norm(F_T45) and np.linalg.norm(np.array(v["M_Nm"]) - M) <= 1e-12 * np.linalg.norm(M_T45)


# ---------- S7: wejścia zamrożone i decki poziomów ----------
def _szkielet(p: Path) -> list:
    """Deck bez danych zależnych od siatki i Δt: listy węzłów *NSET, INC kroku, wiersz danych *DYNAMIC."""
    out = []
    for s, o, f, w in slowa_kluczowe(p):
        if s == "*NSET":
            out.append((s, o))
        elif s == "*STEP":
            out.append((s, {x: v for x, v in o.items() if x != "INC"}, f))
        elif s == "*DYNAMIC":
            out.append((s, o, f))
        else:
            out.append((s, o, f, w))
    return out


@pytest.mark.parametrize("nm", list(POZIOMY))
def test_S7_wejscia_zamrozone_i_deck(k154b_run, nm):
    out, r = k154b_run
    A = run_a(r)
    D = out / "T09" / nm
    job = f"t09_{nm}"
    assert (D / "obciazenie_amp.inp").read_bytes() == (A / "ccx/dyn/obciazenie_amp.inp").read_bytes()
    assert (D / "material.inp").read_bytes() == (A / "ccx/material.inp").read_bytes()
    assert (D / "fea.inp").read_bytes() == siatka(out, A, nm).read_bytes()
    assert (D / "obciazenie_cload.inp").read_bytes() == karta_cl(out, A, nm).read_bytes()
    d = inp(str(D / "fea.inp"))
    _, dt, nx, nz = POZIOMY[nm]
    assert len(d["E"]) == nx * nz and len(d["W"]) == (nx + 1) * (nz + 1)
    rows, o = cload(D / "obciazenie_cload.inp")
    assert o == {"AMPLITUDE": "DP"} and {n for n, _, _ in rows} <= set(d["W"])
    assert (D / "obciazenie_cload.inp").read_text(encoding="utf-8").splitlines()[0] == f"** mesh_id = {d['naglowek']}"
    kr = kroki_decku(D / f"{job}.inp")
    assert len(kr) == 2
    mod = {s: (o_, f_, w_) for s, o_, f_, w_ in kr[0]}
    assert [o_["INPUT"] for s, o_, f_, w_ in kr[0] if s == "*INCLUDE"] == ["fea.inp", "material.inp", "obciazenie_amp.inp"]
    assert mod["*SHELL SECTION"][0] == {"ELSET": "panel_y_max", "MATERIAL": "STAL_DEMO"} and mod["*SHELL SECTION"][2] == [[repr(H)]]
    assert mod["*BOUNDARY"][2] == [["PODPORY", "1", "6"]] and set(nset_decku(D / f"{job}.inp", "PODPORY")) == brzeg(d["W"])
    assert nset_decku(D / f"{job}.inp", "PUNKT") == [wezel(d["W"])]
    st = kr[1]
    assert st[0][0] == "*STEP" and st[0][2] == {"NLGEOM"} and st[0][1] == {"INC": str(n_inc(r, nm))}
    dyn = [(o_, f_, w_) for s, o_, f_, w_ in st if s == "*DYNAMIC"]
    assert len(dyn) == 1 and dyn[0][0] == {"ALPHA": "-0.05"} and dyn[0][1] == {"DIRECT"} and len(dyn[0][2]) == 1
    assert float(dyn[0][2][0][0]) == dt and float(dyn[0][2][0][1]) == okno(r)
    assert [o_["INPUT"] for s, o_, f_, w_ in st if s == "*INCLUDE"] == ["obciazenie_cload.inp"]
    wy = [(s, o_, w_) for s, o_, f_, w_ in st if s in ("*NODE PRINT", "*NODE FILE", "*EL FILE", "*EL PRINT")]
    assert wy == [("*NODE PRINT", {"NSET": "PUNKT", "FREQUENCY": "1"}, [["U"]])]
    assert not {s for s, o_, f_, w_ in st + kr[0]} & {"*DAMPING", "*PLASTIC", "*STATIC", "*MODAL DAMPING"}
    assert _szkielet(D / f"{job}.inp") == _szkielet(out / "T09/h2/t09_h2.inp")
    v = r["kontrole"]["S7"]
    assert v["status"] == "PASS" and v["poziomy"][nm] == {"amp_rowna_K15_4a": True, "material_rowny_K15_4a": True, "szkielet_rowny_h2": True}


def test_S7_kontrola_kodu_wykrywa_zmiane(k154b_run, tmp_path):
    """Kontrola zamrożenia (kod) na kopii wejść poziomów: bez zmian PASS; zmieniona amplituda dt3 albo α HHT decku dt1 → FAIL."""
    from arcflash import k15_4b as K
    out, r = k154b_run
    A = run_a(r)
    k = K.A4.wczytaj_karte(ROOT)
    P = K.poziomy(k, r["rodzaj"] == "ROBOCZY")
    kop = tmp_path / "run"
    for nm in P:
        (kop / "T09" / nm).mkdir(parents=True)
        for f in (out / "T09" / nm).glob("*.inp"):
            shutil.copyfile(f, kop / "T09" / nm / f.name)
    assert K.kontrola_zamrozenia(kop, P, A)["status"] == "PASS"
    p = kop / "T09/dt3/obciazenie_amp.inp"
    t = p.read_text(encoding="utf-8")
    p.write_text(t[:-2] + ("1" if t[-2] != "1" else "2") + "\n", encoding="utf-8", newline="\n")
    z = K.kontrola_zamrozenia(kop, P, A)
    assert z["status"] == "FAIL" and z["poziomy"]["dt3"]["amp_rowna_K15_4a"] is False
    p.write_text(t, encoding="utf-8", newline="\n")
    q = kop / "T09/dt1/t09_dt1.inp"
    tq = q.read_text(encoding="utf-8")
    assert tq.count("ALPHA=-0.05") == 1
    q.write_text(tq.replace("ALPHA=-0.05", "ALPHA=-0.1"), encoding="utf-8", newline="\n")
    z = K.kontrola_zamrozenia(kop, P, A)
    assert z["status"] == "FAIL" and z["poziomy"]["dt1"]["szkielet_rowny_h2"] is False and z["poziomy"]["dt3"]["amp_rowna_K15_4a"] is True


# ---------- T09: poziomy i osie ----------
@pytest.mark.parametrize("nm", list(POZIOMY))
def test_T09_poziom_u_max(k154b_run, nm):
    out, r = k154b_run
    D = out / "T09" / nm
    job = f"t09_{nm}"
    n = n_inc(r, nm)
    dt = POZIOMY[nm][1]
    log = (D / f"{job}.log").read_text(encoding="utf-8", errors="replace")
    assert "*ERROR" not in log and "Version 2.22" in log and r["kontrole"]["S5"]["wywolania"][job]["kod"] == 0
    x = poziom(str(out), nm)
    s = x["sta"]
    assert len(s) == n and [y[1] for y in s] == list(range(1, n + 1)) and s[-1][2] == pytest.approx(okno(r), abs=PR["t_s"])
    assert len(x["h"]) == n and [t for t, _ in x["h"]] == pytest.approx([(i + 1) * dt for i in range(n)], abs=5e-7 * okno(r))
    v = r["kontrole"]["poziomy"][nm]
    assert v["status"] == "PASS" and v["u_max_m"] == x["u_max"] and v["t_u_max_s"] == x["t_u_max"] and v["n_zapisow"] == n
    assert v["n_elementow"] == x["n_el"] and v["dt_s"] == dt and v["inc"] == n and v["siatka"] == POZIOMY[nm][0]
    assert 0.0 < x["u_max"] < 0.05


@pytest.mark.parametrize("o", list(OSIE))
def test_T09_os_ocena(k154b_run, o):
    out, r = k154b_run
    ref = os_ref(str(out), o)
    v = r["kontrole"]["T09"]["osie"][o]
    assert v["poziomy"] == ref["poziomy"] and v["f"] == ref["f"] and v["werdykt"] == ref["werdykt"] and v["kod"] == ref["kod"]
    assert v["eps23"] == pytest.approx(ref["eps23"], rel=1e-12) and v["r21"] == pytest.approx(ref["r21"], rel=1e-15)
    assert v["r32"] == pytest.approx(ref["r32"], rel=1e-15) and v["limit"] == ref["limit"]
    for x in ("rzad_p", "GCI3"):
        assert (v[x] is None) == (ref[x] is None) and (v[x] is None or v[x] == pytest.approx(ref[x], rel=1e-9)), x
    assert r["kontrole"]["T09"]["werdykt"] == r["T09"] == t09_ref(str(out))


def test_XO_sekwencja_nieuporzadkowana(k154b_run):
    out, r = k154b_run
    v = r["kontrole"]["XO"]
    d12, d23 = XO[1] - XO[0], XO[2] - XO[1]
    assert abs(d23) >= abs(d12) and abs(d12) > SZUM * abs(XO[2])                     # niezależnie: sekwencja nieuporządkowana
    assert v["sekwencja"] == XO and v["ocena"]["werdykt"] == "BLOCKED" and v["ocena"]["kod"] == "E_NIEUPORZADKOWANA" and v["status"] == "PASS"
    assert r["X"] == "PASS"


def test_X_T09_poziom_syntetyczny():
    """Uzupełnienie 2 V4 (R3): poziom h3 niekompletny (status FAIL, u_max zapisane) → oś h BLOCKED E_POZIOM bez ε₂₃; oś Δt oceniona
    zwykle (sekwencja uporządkowana); T09 BLOCKED; H2 bez max ε₂₃ → BLOCKED E_H2 z dopiskiem „brak ε₂₃ T09”."""
    from arcflash import k15_4b as K
    u = {"h1": 4.90e-3, "h2": 4.95e-3, "h3": 4.96e-3, "dt1": 4.94e-3, "dt3": 4.952e-3}
    L = {nm: {"status": "FAIL" if nm == "h3" else "PASS", "u_max_m": u[nm], "dt_s": POZIOMY[nm][1],
              "n_elementow": POZIOMY[nm][2] * POZIOMY[nm][3]} for nm in POZIOMY}
    k = J(ROOT / KARTA)
    v = K.ocena_T09(k, L)
    h, d = v["osie"]["h"], v["osie"]["dt"]
    assert h["werdykt"] == "BLOCKED" and h["kod"] == "E_POZIOM" and h["eps23"] is None
    f = [u["dt1"], u["h2"], u["dt3"]]
    assert abs(f[2] - f[1]) < abs(f[1] - f[0])                                             # niezależnie: oś Δt uporządkowana
    assert d["werdykt"] == "PASS" and d["kod"] is None and d["eps23"] == pytest.approx(abs(f[2] - f[1]) / f[2], rel=1e-12)
    assert v["werdykt"] == "BLOCKED"
    H = K.ocena_H2(k, 8e-4, None)
    assert H["werdykt"] == "BLOCKED" and H["kod"] == "E_H2" and H["opis"].startswith(OPIS_H2) and H["opis"].endswith("brak ε₂₃ T09")


def test_X_T09_poziom_na_przebiegu(k154b_run):
    """Uzupełnienie 2 V4 (R3): ocena kodu na zapisanym przebiegu z kodem CCX 1 dla t09_h3 → h3 niekompletny, oś h BLOCKED E_POZIOM
    bez ε₂₃, oś Δt jak w zapisie, H2 BLOCKED E_H2 „brak ε₂₃ T09” (ścieżka max ε₂₃ w ocen)."""
    from arcflash import k15_4b as K
    out, r = k154b_run
    cz = _js(r["kontrole"]["S5"]["wywolania"])
    cz["t09_h3"]["kod"] = 1
    Kc, _, _ = K.ocen(out, ROOT, K.A4.wczytaj_karte(ROOT), r["rodzaj"] == "ROBOCZY", cz, run_a(r))
    assert Kc["poziomy"]["h3"]["status"] == "FAIL" and "kod CCX 1" in Kc["poziomy"]["h3"]["kompletnosc"]["przyczyny"]
    h = Kc["T09"]["osie"]["h"]
    assert h["werdykt"] == "BLOCKED" and h["kod"] == "E_POZIOM" and h["eps23"] is None
    dt = r["kontrole"]["T09"]["osie"]["dt"]
    assert _js(Kc["T09"]["osie"]["dt"]) == dt and Kc["T09"]["werdykt"] == ("FAIL" if dt["werdykt"] == "FAIL" else "BLOCKED")
    H = Kc["H2"]
    assert H["werdykt"] == "BLOCKED" and H["kod"] == "E_H2" and H["opis"].startswith(OPIS_H2) and H["opis"].endswith("brak ε₂₃ T09")


# ---------- H2 ----------
def test_H2_e_dwie_drogi_i_regula(k154b_run):
    out, r = k154b_run
    x = h2_ref(str(out))
    s = max(abs(y) for _, y in x["a"])
    assert len(x["a"]) == len(x["b"]) and all(abs(p[0] - q[0]) <= PR["t_s"] for p, q in zip(x["a"], x["b"]))
    assert max(abs(p[1] - q[1]) for p, q in zip(x["a"], x["b"])) <= 1e-6 * s       # spec. §6: .frd ≤ 1e-6·ΔV_max
    v = r["kontrole"]["H2"]
    assert v["e"] == pytest.approx(x["e"], rel=1e-9) and v["dane"]["V_m3"] == pytest.approx(V_LUKU, rel=1e-11)
    assert v["dane"]["przedzial"] == "przedzial_luku" and v["dane"]["zgodny_z_K15_4a"] is True and v["dane"]["t_dV_max_s"] == x["t"]
    assert v["eps_T09_max"] == pytest.approx(x["eps_max"], rel=1e-12) and v["U95_wzgl"] == pytest.approx(x["U95_wzgl"], rel=1e-12)
    assert v["U95"] == pytest.approx(x["U95"], rel=1e-9) and v["limit"] == PROG_H2 and v["werdykt"] == r["H2"] == x["werdykt"]
    assert (v["kod"], v["opis"]) == ((None, None) if x["werdykt"] == "PASS" else ("E_H2", OPIS_H2))
    ra = J(run_a(r) / "results.json")
    assert v["dane"]["dV_max_K15_4a_m3"] == ra["wyniki"]["dV_max_m3"] and v["dane"]["Z1_K15_4a"] == ra["kontrole"]["Z1"]["status"]


def test_H2_otwor_nie_dotyczy(k154b_run):
    out, r = k154b_run
    pola = J(ROOT / DEMO)["pola"]
    pn, kl = pola["panel"]["wartosc"], pola["klapa"]["wartosc"]
    yp = float(pola["przedzialy"]["wartosc"]["przegroda_y_m"])
    c = kl["srodek_xy_m"]
    dx = max(0.0, (c[0] - kl["b_m"] / 2) - pn["x_do_m"], pn["x_od_m"] - (c[0] + kl["b_m"] / 2))
    dy = max(0.0, (c[1] - kl["L_m"] / 2) - pn["y_m"], pn["y_m"] - (c[1] + kl["L_m"] / 2))
    dz = max(0.0, kl["z_m"] - pn["z_do_m"], pn["z_od_m"] - kl["z_m"])
    d_k = math.sqrt(dx * dx + dy * dy + dz * dz)
    v = r["kontrole"]["H2"]["otwor"]
    assert abs(d_k - D_KLAPA) <= 5e-4 and abs(abs(pn["y_m"] - yp) - D_PRZEGRODA) <= 5e-4
    assert v["dotyczy"] is False and v["d_klapa_m"] == pytest.approx(d_k, abs=1e-12)
    assert v["d_plaszczyzna_otworu_przegrody_m"] == pytest.approx(abs(pn["y_m"] - yp), abs=1e-12)


def test_XH_przekroczenie_H2(k154b_run):
    out, r = k154b_run
    v = r["kontrole"]["XH"]
    U = U95_WZGL * XH
    assert XH - U > PROG_H2                                                               # niezależnie: FAIL reguły CLAUDE.md
    assert v["e"] == XH and v["ocena"]["werdykt"] == "FAIL" and v["ocena"]["kod"] == "E_H2" and v["ocena"]["opis"] == OPIS_H2
    assert v["ocena"]["U95"] == pytest.approx(U, rel=1e-12) and v["status"] == "PASS"


def _h2_regula(e: float, eps: float) -> tuple:
    """Reguła H2 (spec. §6, stałe literalne): U95 = 0,05·e, a gdy ε > 0,01: (0,04 + ε)·e; PASS gdy e + U95 ≤ 1%, FAIL gdy e − U95 > 1%."""
    wz = U95_WZGL if eps <= EPS_PONAD else U95_PROBK + eps
    U = wz * e
    return ("PASS" if e + U <= PROG_H2 else ("FAIL" if e - U > PROG_H2 else "BLOCKED")), wz, U


@pytest.mark.parametrize("e, eps, U_ref, w_ref", [(0.0095, 0.0, 4.75e-4, "PASS"), (0.0096, 0.0, 4.8e-4, "BLOCKED"),
                                                  (0.0095, 0.02, 5.7e-4, "BLOCKED"), (0.0095, 0.005, 4.75e-4, "PASS")])
def test_X_H2_granice(e, eps, U_ref, w_ref):
    """Uzupełnienie 2 V4 (R2, R3): granica PASS, gałąź BLOCKED i gałąź U95 = (0,04 + ε)·e funkcji oceny H2 (dane syntetyczne)."""
    from arcflash import k15_4b as K
    w, wz, U = _h2_regula(e, eps)
    assert w == w_ref and U == pytest.approx(U_ref, rel=1e-12, abs=0)                       # wzorzec zgodny z uzupełnieniem 2
    v = K.ocena_H2(J(ROOT / KARTA), e, eps)
    assert v["werdykt"] == w and v["U95_wzgl"] == pytest.approx(wz, rel=1e-12, abs=0) and v["U95"] == pytest.approx(U, rel=1e-12, abs=0)
    assert (v["kod"], v["opis"]) == ((None, None) if w == "PASS" else ("E_H2", OPIS_H2))


def test_X_wejscia_po_wykrywa_zmiane(tmp_path):
    """Uzupełnienie 2 V4 (R3): kontrola wejść „po” na kopii dwóch plików; zmiana jednego bajtu → niezgodne, lista zmienionych."""
    from arcflash import k15_4b as K
    (tmp_path / "a").mkdir()
    pa, pb = tmp_path / "a" / "x.txt", tmp_path / "y.bin"
    pa.write_bytes(b"abc")
    pb.write_bytes(b"\x00\x01")
    S1 = {"wejscia_sha256": {"a/x.txt": shaf(pa)}, "przypiete_sha256": {"y.bin": shaf(pb)}, "czytane_sha256": {}, "K15_4a_sha256": {}}
    assert K.wejscia_po(S1, tmp_path) == {"zgodne": True, "zmienione": [], "n_plikow": 2}
    pa.write_bytes(b"abd")
    assert K.wejscia_po(S1, tmp_path) == {"zgodne": False, "zmienione": ["a/x.txt"], "n_plikow": 2}


def test_wyniki(k154b_run):
    out, r = k154b_run
    ra = J(run_a(r) / "results.json")
    z1 = ra["kontrole"]["Z1"]["status"] == "PASS"
    x = poziom(str(out), "h2")
    w = r["wyniki"]
    assert w["u_max_poziomu_bazowego_m"] == x["u_max"] and w["t_u_max_s"] == x["t_u_max"]
    assert w["u_max_m"] == (x["u_max"] if z1 else None) and w["u_max_status"] == ("ZAPIS" if z1 else "BLOCKED")
    assert w["u_max_sceny_K15_4a_m"] == ra["wyniki"]["u_max_sceny_m"] and w["T09"] == r["T09"] and w["H2"] == r["H2"]
    assert w["e_H2"] == r["kontrole"]["H2"]["e"] and w["U95_H2"] == r["kontrole"]["H2"]["U95"]


# ---------- P: wejścia CCX od nowa (bez solvera) ----------
def test_P_wejscia_CCX_od_nowa(k154b_run, tmp_path):
    from arcflash import k15_4b as K
    out, r = k154b_run
    k = K.A4.wczytaj_karte(ROOT)
    g = K.przygotuj(k, ROOT, tmp_path / "P", r["rodzaj"] == "ROBOCZY", run_a(r).name)
    assert _js(g["S6"]) == r["kontrole"]["S6"]               # uzupełnienie 1 U4 pkt 3: status S6 z przygotuj wobec zapisu

    def pliki(d: Path) -> dict:
        return {p.relative_to(d).as_posix(): p.read_bytes() for top in ("siatki", "obciazenie", "T09") for p in (d / top).rglob("*")
                if p.is_file() and "gmsh" not in p.parts and (top != "T09" or p.suffix == ".inp")}
    a, b = pliki(tmp_path / "P"), pliki(out)
    assert set(a) == set(b) and len([f for f in a if f.startswith("T09/")]) == 5 * len(POZIOMY)
    for f in sorted(a):
        assert a[f] == b[f], f


# ---------- K: kod na zapisanym przebiegu wobec odczytu niezależnego ----------
def test_K_ocena_kodu_na_zapisanym_przebiegu(k154b_run):
    from arcflash import k15_4b as K
    out, r = k154b_run
    Kc, P, h2d = ocena_kodu(str(out))
    for nm in POZIOMY:
        x = poziom(str(out), nm)
        v = Kc["poziomy"][nm]
        assert v["u_max_m"] == x["u_max"] and v["t_u_max_s"] == x["t_u_max"] and v["n_elementow"] == x["n_el"] and v["status"] == "PASS", nm
    for o in OSIE:
        ref, v = os_ref(str(out), o), Kc["T09"]["osie"][o]
        assert v["poziomy"] == ref["poziomy"] and v["f"] == ref["f"] and v["werdykt"] == ref["werdykt"] and v["kod"] == ref["kod"], o
        assert v["eps23"] == pytest.approx(ref["eps23"], rel=1e-12) and v["r21"] == pytest.approx(ref["r21"], rel=1e-15), o
        assert v["r32"] == pytest.approx(ref["r32"], rel=1e-15), o
        for x in ("rzad_p", "GCI3"):
            assert (v[x] is None) == (ref[x] is None) and (v[x] is None or v[x] == pytest.approx(ref[x], rel=1e-9)), (o, x)
    assert Kc["T09"]["werdykt"] == t09_ref(str(out))
    x = h2_ref(str(out))
    H = Kc["H2"]
    assert H["e"] == pytest.approx(x["e"], rel=1e-9) and H["U95"] == pytest.approx(x["U95"], rel=1e-9) and H["werdykt"] == x["werdykt"]
    assert H["dane"]["V_m3"] == pytest.approx(V_LUKU, rel=1e-11) and H["dane"]["zgodny_z_K15_4a"] is True
    assert Kc["XO"]["status"] == "PASS" and Kc["XH"]["status"] == "PASS" and Kc["S7"]["status"] == "PASS"
    assert Kc["XH"]["ocena"]["werdykt"] == "FAIL" and Kc["XO"]["ocena"]["kod"] == "E_NIEUPORZADKOWANA"
    assert K.kontrola_wejsc(K.A4.wczytaj_karte(ROOT), ROOT) == r["kontrole"]["S1"]
    for kl in ("S7", "poziomy", "T09", "XO", "H2", "XH"):
        assert _js(Kc[kl]) == r["kontrole"][kl], kl
    # werdykty przebiegu (czysta funkcja; uzupełnienie 1 U4 pkt 1–2): zapis, oczekiwanie niezależne i dwie gałęzie syntetyczne
    ar = json.loads((run_a(r) / "results.json").read_text(encoding="utf-8"))
    W = K.werdykty(r["kontrole"], h2d, ar, r["wejscia_po"])
    assert (W["S1"], W["T09"], W["H2"], W["S"], W["S_kod"], W["X"]) == (r["kontrole"]["S1"]["status"], r["T09"], r["H2"], r["S"], r["S_kod"], r["X"])
    assert _js(W["wyniki"]) == r["wyniki"]
    assert r["S"] == "PASS" and r["X"] == "PASS" and r["wejscia_po"]["zgodne"] is True and W["S_kod"] is None and W["S1"] == "PASS"
    assert r["wyniki"]["u_max_m"] == poziom(str(out), "h2")["u_max"] and r["wyniki"]["u_max_status"] == "ZAPIS"
    W2 = K.werdykty(r["kontrole"], h2d, ar, {**r["wejscia_po"], "zgodne": False})
    assert W2["S1"] == "FAIL" and W2["S"] == "FAIL" and W2["S_kod"] == "E_WEJSCIE"
    W3 = K.werdykty(r["kontrole"], {**h2d, "Z1_K15_4a": "FAIL"}, ar, r["wejscia_po"])
    assert W3["wyniki"]["u_max_status"] == "BLOCKED" and W3["wyniki"]["u_max_m"] is None and K.A4.ETYKIETA_Z1 in W3["wyniki"]["u_max_opis"]
