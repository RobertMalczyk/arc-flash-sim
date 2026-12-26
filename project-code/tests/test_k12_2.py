"""K12.2 — historia sił węzłowych w czasie i CCX (TECH V3): T13 impuls trójkątny po przepróbkowaniu, T45 V3 czas i CCX.
Kryteria: raporty/K12_2_specyfikacja.md (z uzupełnieniem 1). Wzorce czytane wyłącznie tutaj: tests/fixtures/K12_2_wzorzec.json
(tools/wzorce_K12_2.py, bez importu arcflash). Odczyt niezależny: własne parsery INP (węzły, elementy), tabeli sił, kart *AMPLITUDE/*CLOAD,
decku i .dat CCX w tym pliku (bez arcflash.encje/karty_ccx); siły źródła z polyMesh parserem testu K12.1. Przypadki X i R wołają kod
(arcflash.k12_2.wywolaj) na wejściach zapisanych w przebiegu, w kopii katalogu."""
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K12_2_wzorzec.json").read_text(encoding="utf-8"))
PR = WZ["progi"]
O = np.array(WZ["O_m"])
T37 = ROOT / "inputs/fixture_TECH/K12_1/T37"
INP = {"R": T37 / "FEA/FEA_R.inp", "B": T37 / "FEA/FEA_B.inp"}
G = np.array(WZ["siatka_s"])
H = ["H_B", "H_R"]
X_KODY = {"X1b": ["E_CZAS"], "X2a": ["E_WEZEL_BRAK"], "X3": ["E_RAMA"], "X5": ["E_IMPULS"], "X6": ["E_EKSTRAPOLACJA"], "X7": ["E_CZAS"]}
X_WARSTWA = {"X1b": "M12", "X5": "M12", "X6": "M12", "X2a": "M13", "X3": "M13", "X7": "M13"}


def shaf(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def J(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ---------- parsery niezależne ----------
def inp(path: Path) -> dict:
    raw = Path(path).read_bytes()
    nl = raw.find(b"\n")
    nag = raw[:nl].decode("utf-8")[len("** mesh_id = "):].strip()
    pref = nag.rsplit(":", 1)[0]
    W, E, nset, blok = {}, {}, [], None
    for ln in raw.decode("utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("**"):
            continue
        if s.startswith("*"):
            u = s.upper().replace(" ", "")
            blok = "N" if u == "*NODE" else "E" if u.startswith("*ELEMENT,") else "S" if u.startswith("*NSET,NSET=PANEL_X_MAX") else None
            continue
        c = [x.strip() for x in s.split(",") if x.strip()]
        if blok == "N":
            W[int(c[0])] = np.array([float(v) for v in c[1:4]])
        elif blok == "E":
            E[int(c[0])] = [int(v) for v in c[1:]]
        elif blok == "S":
            nset += [int(v) for v in c]
    return {"naglowek": nag, "mesh_id_tresci": f"{pref}:{hashlib.sha256(raw[nl + 1:]).hexdigest()[:16]}", "W": W, "E": E, "nset": nset}


def brzeg(d: dict) -> set:
    """Węzły krawędzi należących do jednego elementu."""
    ile = {}
    for c in d["E"].values():
        for a, b in zip(c, c[1:] + c[:1]):
            k = (min(a, b), max(a, b))
            ile[k] = ile.get(k, 0) + 1
    return {n for k, v in ile.items() if v == 1 for n in k}


def sily(path: Path) -> dict:
    L = Path(path).read_text(encoding="utf-8").splitlines()
    meta = dict(l[2:].split("=", 1) for l in L if l.startswith("# ") and "=" in l)
    D = [l for l in L if l.strip() and not l.startswith("#")]
    assert D[0] == "mesh_id,node_id,dof,t_s,F,jednostka"
    return {"meta": meta, "w": [l.split(",") for l in D[1:]]}


def historia(path: Path) -> dict:
    """{(węzeł, DOF): {t: F}} z tabeli."""
    h = {}
    for c in sily(path)["w"]:
        h.setdefault((int(c[1]), int(c[2])), {})[float(c[3])] = float(c[4])
    return h


def sumy(h: dict, W: dict, tylko=None):
    """ΣF i M_O w chwilach siatki (słownik t → wektor), opcjonalnie tylko wybrane węzły."""
    F, M = {}, {}
    for (n, k), hs in h.items():
        if tylko is not None and n not in tylko:
            continue
        for t, v in hs.items():
            e = np.zeros(3)
            e[k - 1] = v
            F[t] = F.get(t, np.zeros(3)) + e
            M[t] = M.get(t, np.zeros(3)) + np.cross(W[n] - O, e)
    ts = sorted(F)
    return np.array(ts), np.array([F[t] for t in ts]), np.array([M[t] for t in ts])


def karty(d: Path) -> dict:
    amp, cl, akt, blok, nag = {}, [], None, None, {}
    for nazwa in ("obciazenie_amp.inp", "obciazenie_cload.inp"):
        for ln in (d / nazwa).read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if s.startswith("** ") and " = " in s:
                k, v = s[3:].split(" = ", 1)
                nag.setdefault(nazwa, {})[k] = v
            if not s or s.startswith("**"):
                continue
            if s.startswith("*"):
                u = s.upper().replace(" ", "")
                if u.startswith("*AMPLITUDE,"):
                    opt = dict(p.split("=") for p in u.split(",")[1:])
                    akt, blok = opt["NAME"], "A"
                    amp[akt] = {"tt": opt.get("TIME"), "p": []}
                elif u.startswith("*CLOAD,"):
                    akt, blok = dict(p.split("=") for p in u.split(",")[1:])["AMPLITUDE"], "C"
                else:
                    blok = None
                continue
            c = [x.strip() for x in s.split(",")]
            if blok == "A":
                amp[akt]["p"].append((float(c[0]), float(c[1])))
            elif blok == "C":
                cl.append((int(c[0]), int(c[1]), float(c[2]), akt))
    return {"amp": amp, "cload": cl, "nag": nag}


def dat(path: Path) -> list[dict]:
    """Bloki RF .dat: [{t, RF {węzeł: wektor}, suma}]."""
    out, akt, rodz = [], None, None
    h = re.compile(r"^\s*(forces|total force)\s*\(fx,fy,fz\) for set (\S+) and time\s+(\S+)")
    for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = h.match(ln)
        if m:
            rodz, t = m.group(1), float(m.group(3))
            if rodz == "forces":
                out.append({"t": t, "RF": {}, "suma": None, "zbior": m.group(2)})
            akt = out[-1]
            assert akt["t"] == t
            continue
        c = ln.split()
        if not c or akt is None:
            continue
        if re.fullmatch(r"-?\d+", c[0]) and len(c) == 4 and rodz == "forces":
            akt["RF"][int(c[0])] = np.array([float(v) for v in c[1:]])
        elif len(c) == 3 and rodz == "total force":
            akt["suma"] = np.array([float(v) for v in c])
        else:
            akt = None
    return out


def zrodlo_serii(d: Path):
    """Siła i moment ścian CFD w każdej chwili źródła z polyMesh (parser K12.1) i seria.json/druga.json: F_f = (p − p_druga)·S_f."""
    from tests.test_k12_1 import plat_cfd
    S, C, _ = plat_cfd(T37 / "CFD/case")
    s, dr = J(d / "seria.json"), J(d / "druga.json")
    t = np.array([c["t_zegar_s"] for c in s["chwile"]]) - s["czas"]["t_znacznik_s"]
    F, M = [], []
    for c in s["chwile"]:
        Ff = (np.asarray(c["wartosci"]) - dr["wartosc"])[:, None] * S
        F.append(Ff.sum(axis=0))
        M.append(np.cross(C - O, Ff).sum(axis=0))
    return t, np.array(F), np.array(M)


def calka_okna(t, v, a, b):
    m = (t > a) & (t < b)
    tt = np.concatenate([[a], t[m], [b]])
    return np.array([np.trapezoid(np.interp(tt, t, v[:, j]), tt) for j in range(v.shape[1])])


def _wzg(a, b) -> float:
    return float(np.linalg.norm(np.subtract(a, b)) / np.linalg.norm(b))


def reakcje(out: Path, case: str, siatka: str, tabela: Path):
    """Bilans R1 z .dat (RF węzłów) i tabeli (węzły poza podporami z NSET PODPORY decku)."""
    d = inp(INP[siatka])
    pod = podpory_decku(out / case)
    h = historia(tabela)
    ts, Fw, Mw = sumy(h, d["W"], tylko=set(d["nset"]) - pod)
    _, Fp, Mp = sumy(h, d["W"], tylko=pod)
    B = dat(out / case / "k12_2.dat")
    return d, pod, ts, Fw, Mw, Fp, Mp, B


def podpory_decku(d: Path) -> set:
    L = (d / "k12_2.inp").read_text(encoding="utf-8").splitlines()
    i = L.index("*NSET, NSET=PODPORY") + 1
    s = set()
    while not L[i].startswith("*"):
        s |= {int(v) for v in L[i].split(",")}
        i += 1
    return s


# ---------- W ----------
def test_W0_wzorce_rachunek_reczny():
    assert WZ["I_F_Ns"] == pytest.approx([10.7, 0, 0], abs=1e-12)
    assert WZ["I_M_Nms"] == pytest.approx([0, 1.294, -1.21], abs=1e-12)
    i = int(round(0.0045 / 0.0005))
    assert WZ["F_siatka_N"][i][0] == pytest.approx(2000 * (0.0107 - 0.0045) / 0.0064, abs=1e-9)          # 1 937,5 N
    assert WZ["M_siatka_Nm"][i][1] == pytest.approx(0.1 * 1937.5 + 20000 * 0.5 * 0.4 ** 3 / 12 * (0.0045 - 0.001) / 0.0051, abs=1e-9)  # b rośnie do 6,1 ms
    assert len(G) == 25 and G[0] == 0 and G[-1] == pytest.approx(0.012, abs=1e-15)
    assert WZ["konstrukcja"]["n_podpor"] == 36


def test_W1_wejscia_specyfikacja_wersje(k122_run):
    out, r = k122_run
    assert r["rodzaj"] == "TECH" and r["stage"] == "K12" and r["wariant"] == "V3"
    assert r["spec"]["file"] == "raporty/K12_2_specyfikacja.md" and r["spec"]["sha256"] == shaf(ROOT / r["spec"]["file"])
    for rel, s in r["wejscia_sha256"].items():
        assert shaf(ROOT / rel) == s, rel
    assert {"inputs/fixture_TECH/K12_2/karta_K12_2.json", "tools/wsl/k12_2_ccx.sh", "inputs/fixture_TECH/T38/stal.json"} <= set(r["wejscia_sha256"])
    assert len(r["env"]["ccx"]) == 1 and "Version 2.22" in r["env"]["ccx"][0] and r["env"]["numpy"]
    poch = J(T37 / "pochodzenie.json")
    for rel, s in poch["pliki"].items():
        assert shaf(T37 / rel) == s, rel


# ---------- T: czas źródła i siatka ----------
@pytest.mark.parametrize("case", H)
def test_T_czas_od_zaplonu_bez_ekstrapolacji(k122_run, case):
    out, r = k122_run
    s, rp = J(out / case / "seria.json"), J(out / case / "raport.json")
    t = np.array([c["t_zegar_s"] for c in s["chwile"]]) - s["czas"]["t_znacznik_s"]
    assert s["czas"]["t_znacznik_s"] == WZ["znacznik_s"] and s["czas"]["jednostka"] == "s"
    assert np.max(np.abs(t - np.array(rp["t_zrodla_s"]))) <= 1e-15 and len(t) == 41 and np.all(np.diff(t) > 0)
    assert np.ptp(np.diff(t)) > 1e-4                                   # chwile niejednorodne
    assert np.allclose(rp["siatka_s"], G, rtol=0, atol=1e-15) and t[0] <= G[0] and G[-1] <= t[-1]
    assert sorted({float(c[3]) for c in sily(out / case / "sily.csv")["w"]}) == pytest.approx(list(G), abs=1e-15)


# ---------- K1–K3 (T13 / T45 V3) ----------
@pytest.mark.parametrize("case", H)
def test_K1_K2_K3_tabela_wobec_wzoru(k122_run, case):
    """Impuls siły ≤1%, F(t) ≤1% max, M(t) ≤2% max, impuls momentu ≤2% — z tabeli (amplituda CCX liniowa między punktami siatki)."""
    out, r = k122_run
    assert r[case]["status"] == "PRZYJETY"
    d = inp(INP[r[case]["siatka_FEA"]])
    ts, F, M = sumy(historia(out / case / "sily.csv"), d["W"])
    assert np.allclose(ts, G, rtol=0, atol=1e-15)
    IF, IM = np.trapezoid(F, ts, axis=0), np.trapezoid(M, ts, axis=0)
    assert _wzg(IF, WZ["I_F_Ns"]) <= PR["K1_impuls"], IF
    assert np.max(np.linalg.norm(F - np.array(WZ["F_siatka_N"]), axis=1)) / WZ["max_F_N"] <= PR["K2_F"]
    assert np.max(np.linalg.norm(M - np.array(WZ["M_siatka_Nm"]), axis=1)) / WZ["max_M_Nm"] <= PR["K3_M"]
    assert _wzg(IM, WZ["I_M_Nms"]) <= PR["K3_impuls_M"], IM
    assert np.all(F[:, 0] >= -1e-9) and np.max(np.abs(F[:, 1:])) <= 1e-9 * WZ["max_F_N"]


@pytest.mark.parametrize("case", H)
def test_K1c_impuls_z_reakcji_CCX(k122_run, case):
    """Impuls reakcji (−ΣRF + ΣF węzłów podpór, trapezy po chwilach .dat i t = 0) wobec 10,7 N·s ≤1%."""
    out, r = k122_run
    d, pod, ts, Fw, Mw, Fp, Mp, B = reakcje(out, case, r[case]["siatka_FEA"], out / case / "sily.csv")
    R = np.array([np.zeros(3)] + [-sum(b["RF"].values()) for b in B])
    tt = np.array([0.0] + [b["t"] for b in B])
    Rc = R + Fp                                                     # Fp w chwilach siatki (= tt, sprawdza R2)
    assert _wzg(np.trapezoid(Rc, tt, axis=0), WZ["I_F_Ns"]) <= PR["K1c_impuls_reakcji"]


# ---------- R1, R2: CCX ----------
@pytest.mark.parametrize("case", H)
def test_R1_reakcje_rowne_tabeli_w_kazdej_chwili(k122_run, case):
    out, r = k122_run
    d, pod, ts, Fw, Mw, Fp, Mp, B = reakcje(out, case, r[case]["siatka_FEA"], out / case / "sily.csv")
    assert len(pod) == WZ["konstrukcja"]["n_podpor"] and pod == brzeg(d)
    eF, eM = r1(B, d, ts, Fw, Mw)
    assert eF <= PR["R1"] and eM <= PR["R1"], (eF, eM)
    for b in B:                                                     # suma TOTALS = suma węzłów (precyzja .dat)
        assert set(b["RF"]) == pod and np.linalg.norm(b["suma"] - sum(b["RF"].values())) <= PR["R1"] * np.max(np.linalg.norm(Fw, axis=1))
    assert np.max(np.abs(Fp[:, 0])) > 0.18 * WZ["max_F_N"]            # obciążenie podpór istnieje (≈21%) i jest raportowane osobno
    rj = J(out / case / "reakcje.json")
    q = {round(x["t_s"], 12): x for x in rj["tabela"]}
    for t, f, m, fw in zip(ts, Fp, Mp, Fw):
        assert np.linalg.norm(np.subtract(q[round(t, 12)]["F_podpory_N"], f)) <= 1e-9 * WZ["max_F_N"]
        assert np.linalg.norm(np.subtract(q[round(t, 12)]["M_podpory_Nm"], m)) <= 1e-9 * WZ["max_M_Nm"]
        assert np.linalg.norm(np.subtract(q[round(t, 12)]["F_wolne_N"], fw)) <= 1e-9 * WZ["max_F_N"]
    assert len(rj["bilans"]) == len(B) and rj["indeks_czasu"] == []
    for x, b in zip(rj["bilans"], B):                               # raport M13 = odczyt niezależny .dat
        assert x["t_s"] == b["t"] and x["n_wezlow"] == len(b["RF"])
        assert np.linalg.norm(np.subtract(x["RF_N"], sum(b["RF"].values()))) <= 1e-9 * WZ["max_F_N"]
        MR = sum(np.cross(d["W"][n] - O, f) for n, f in b["RF"].items())
        assert np.linalg.norm(np.subtract(x["M_RF_Nm"], MR)) <= 1e-9 * WZ["max_M_Nm"]
        assert np.linalg.norm(np.subtract(x["RF_suma_dat_N"], b["suma"])) == 0.0


def r1(B, d, ts, Fw, Mw):
    mF, mM = np.max(np.linalg.norm(Fw, axis=1)), np.max(np.linalg.norm(Mw, axis=1))
    eF = eM = 0.0
    for b in B:
        k = int(np.argmin(np.abs(ts - b["t"])))
        assert abs(ts[k] - b["t"]) <= PR["R2_czas_s"]
        RF = sum(b["RF"].values())
        MR = sum(np.cross(d["W"][n] - O, f) for n, f in b["RF"].items())
        eF = max(eF, np.linalg.norm(RF + Fw[k]) / mF)
        eM = max(eM, np.linalg.norm(MR + Mw[k]) / mM)
    return eF, eM


@pytest.mark.parametrize("case", H)
def test_R2_indeks_czasu_CCX(k122_run, case):
    out, r = k122_run
    B = dat(out / case / "k12_2.dat")
    t = [b["t"] for b in B]
    assert len(t) == len(G) - 1 == len(set(t)) and t == sorted(t)
    assert np.max(np.abs(np.array(t) - G[1:])) <= PR["R2_czas_s"]
    assert all(b["zbior"] == "PODPORY" for b in B) and r[case]["n_chwil_dat"] == 24 and r[case]["kody_indeksu"] == []


# ---------- KI, C, N ----------
@pytest.mark.parametrize("case", H)
def test_KI_kontrola_impulsu_przeliczona(k122_run, case):
    """I_zr (seria + polyMesh, trapezy w oknie z interpolacją końców) i I_FEA (tabela) = raport ≤1e-9; różnica ≤1%."""
    out, r = k122_run
    rp = J(out / case / "raport.json")["impuls"]
    t, F, M = zrodlo_serii(out / case)
    d = inp(INP[r[case]["siatka_FEA"]])
    ts, Ft, Mt = sumy(historia(out / case / "sily.csv"), d["W"])
    for k, v in (("zr_F_Ns", calka_okna(t, F, G[0], G[-1])), ("zr_M_Nms", calka_okna(t, M, G[0], G[-1])),
                 ("FEA_F_Ns", np.trapezoid(Ft, ts, axis=0)), ("FEA_M_Nms", np.trapezoid(Mt, ts, axis=0))):
        assert np.linalg.norm(np.subtract(rp[k], v)) <= 1e-9 * np.linalg.norm(v), k
    assert _wzg(rp["FEA_F_Ns"], rp["zr_F_Ns"]) == pytest.approx(rp["wzgl_F"], rel=1e-9) and rp["wzgl_F"] <= PR["KI"]
    assert rp["wzgl_M"] <= PR["KI"] and rp["tol"] == PR["KI"]


@pytest.mark.parametrize("case", H)
def test_C_zachowanie_w_czasie(k122_run, case):
    """ΣF, M_O tabeli w t_k = interpolacja liniowa sił i momentów ścian CFD (chwile źródła) ≤1e-9."""
    out, r = k122_run
    t, F, M = zrodlo_serii(out / case)
    d = inp(INP[r[case]["siatka_FEA"]])
    ts, Ft, Mt = sumy(historia(out / case / "sily.csv"), d["W"])
    Fi = np.column_stack([np.interp(ts, t, F[:, j]) for j in range(3)])
    Mi = np.column_stack([np.interp(ts, t, M[:, j]) for j in range(3)])
    assert np.max(np.linalg.norm(Ft - Fi, axis=1)) <= PR["C"] * WZ["max_F_N"]
    assert np.max(np.linalg.norm(Mt - Mi, axis=1)) <= PR["C"] * WZ["max_M_Nm"]
    rp = J(out / case / "raport.json")
    for c, f, m in zip(rp["zrodlo_chwile"], F, M):
        assert np.linalg.norm(np.subtract(c["wezly"]["F_N"], f)) <= PR["C"] * WZ["max_F_N"]
        assert np.linalg.norm(np.subtract(c["wezly"]["M_Nm"], m)) <= PR["C"] * WZ["max_M_Nm"]


def test_N_dwie_siatki_FEA(k122_run):
    out, r = k122_run
    a, b = inp(INP["R"]), inp(INP["B"])
    ha, hb = historia(out / "H_R" / "sily.csv"), historia(out / "H_B" / "sily.csv")
    assert not {n for n, _ in ha} & {n for n, _ in hb}
    ka = {(tuple(np.round(a["W"][n], 9)), k): v for (n, k), v in ha.items()}
    kb = {(tuple(np.round(b["W"][n], 9)), k): v for (n, k), v in hb.items()}
    assert set(ka) == set(kb) and len(ka) == 297
    m = max(abs(v) for h in kb.values() for v in h.values())
    assert max(abs(ka[k][t] - kb[k][t]) for k in ka for t in kb[k]) <= PR["N_sily"] * m
    Ba, Bb = dat(out / "H_R" / "k12_2.dat"), dat(out / "H_B" / "k12_2.dat")
    assert max(np.linalg.norm(x["suma"] - y["suma"]) for x, y in zip(Ba, Bb)) <= PR["N_reakcje"] * WZ["max_F_N"]


# ---------- I: karty i deck ----------
@pytest.mark.parametrize("case", H)
def test_I_karty_amplitud_i_deck(k122_run, case):
    out, r = k122_run
    s = r[case]["siatka_FEA"]
    d = inp(INP[s])
    k = karty(out / case)
    h = historia(out / case / "sily.csv")
    tab = sily(out / case / "sily.csv")
    assert tab["meta"]["rama"] == "REF-BOX" and {c[0] for c in tab["w"]} == {d["mesh_id_tresci"]} == {d["naglowek"]}
    assert {c[5] for c in tab["w"]} == {"N"}
    for nazwa in ("obciazenie_amp.inp", "obciazenie_cload.inp"):
        n = k["nag"][nazwa]
        assert n["mesh_id"] == d["mesh_id_tresci"] and n["rama"] == "REF-BOX" and n["sily_sha256"] == shaf(out / case / "sily.csv")
    assert len(k["cload"]) == len(h) == 3 * len(set(d["nset"])) and len({(a, b) for a, b, _, _ in k["cload"]}) == len(h)
    for n, dof, v, a in k["cload"]:
        assert v == 1.0 and k["amp"][a]["tt"] == "TOTALTIME"
        p = k["amp"][a]["p"]
        assert [x for x, _ in p] == [float(c) for c in sorted(h[(n, dof)])] and [y for _, y in p] == [h[(n, dof)][x] for x, _ in p]
    assert len(k["amp"]) == len(k["cload"])
    deck = (out / case / "k12_2.inp").read_text(encoding="utf-8")
    assert (out / case / "fea.inp").read_bytes() == INP[s].read_bytes()
    assert "*INCLUDE, INPUT=fea.inp" in deck and "*INCLUDE, INPUT=obciazenie_amp.inp" in deck and deck.count("*INCLUDE, INPUT=obciazenie_cload.inp") == 1
    assert podpory_decku(out / case) == brzeg(d) and deck.count("*BOUNDARY") == 1 and "PODPORY, 1, 3" in deck
    L = deck.splitlines()
    kon = WZ["konstrukcja"]
    assert L[L.index("*ELASTIC") + 1] == f"{kon['E_Pa']!r}, {kon['nu']!r}" and L[L.index("*DENSITY") + 1] == repr(kon["rho_kg_m3"])
    assert float(L[L.index("*SHELL SECTION, ELSET=panel_x_max, MATERIAL=STAL_TECH") + 1]) == kon["grubosc_m"]
    okr = [float(L[i + 1].split(",")[1]) for i, l in enumerate(L) if l == "*STATIC"]
    assert len(okr) == 24 and np.max(np.abs(np.cumsum(okr) - G[1:])) <= 1e-15
    assert deck.index("*INCLUDE, INPUT=obciazenie_amp.inp") < deck.index("*STEP") < deck.index("*INCLUDE, INPUT=obciazenie_cload.inp")


@pytest.mark.parametrize("case", H)
def test_R_odtworzenie_z_wejsc(k122_run, case, tmp_path):
    """Kod wywołany ponownie (z CCX) na zapisanych wejściach daje bajtowo te same sily.csv, karty i deck."""
    from arcflash.k12_2 import wywolaj
    out, r = k122_run
    pliki = ("sily.csv", "obciazenie_amp.inp", "obciazenie_cload.inp", "k12_2.inp")
    shutil.copytree(out / case, tmp_path / case, ignore=shutil.ignore_patterns(*pliki, "raport.json", "reakcje.json", "k12_2.*", "fea.inp"))
    v = wywolaj(J(out / case / "wywolanie.json"), tmp_path)
    assert v["status"] == "PRZYJETY", v
    for f in pliki:
        assert (tmp_path / case / f).read_bytes() == (out / case / f).read_bytes(), f


# ---------- X ----------
@pytest.mark.parametrize("x", list(X_KODY))
def test_X_odmowa(k122_run, x, tmp_path):
    """Dokładny zbiór kodów w przebiegu i przy ponownym wywołaniu kodu (kopia); brak tabeli, kart i biegu CCX."""
    from arcflash.k12_2 import wywolaj
    out, r = k122_run
    v = r["bledne"][x]
    assert v["status"] == "ODMOWA" and v["kody"] == X_KODY[x] and v["warstwa"] == X_WARSTWA[x], v
    assert v["pliki_wyjscia"] == []
    shutil.copytree(out / "bledne" / x, tmp_path / "bledne" / x)
    (tmp_path / "H_B").mkdir()
    shutil.copyfile(out / "H_B" / "sily.csv", tmp_path / "H_B" / "sily.csv")
    v2 = wywolaj(J(out / "bledne" / x / "wywolanie.json"), tmp_path)
    assert v2["status"] == "ODMOWA" and v2["kody"] == X_KODY[x], v2
    assert not any((tmp_path / "bledne" / x / f).exists() for f in ("sily.csv", "obciazenie_amp.inp", "obciazenie_cload.inp", "k12_2.dat"))


def test_X1a_przesuniecie_czasu_bez_PASS(k122_run, tmp_path):
    """Znacznik 0 zamiast 2 ms: M12 przyjmuje (formalnie poprawne), a K2 (siła w czasie) przekracza 1%; impuls tego prawie nie widzi."""
    from arcflash.k12_2 import wywolaj
    out, r = k122_run
    assert r["bledne"]["X1a"]["status"] == "PRZYJETY" and J(out / "bledne/X1a/seria.json")["czas"]["t_znacznik_s"] == 0.0
    shutil.copytree(out / "bledne" / "X1a", tmp_path / "bledne" / "X1a", ignore=shutil.ignore_patterns("sily.csv", "raport.json"))
    assert wywolaj(J(out / "bledne/X1a/wywolanie.json"), tmp_path)["status"] == "PRZYJETY"
    for base in (out, tmp_path):
        ts, F, M = sumy(historia(base / "bledne/X1a/sily.csv"), inp(INP["B"])["W"])
        eK2 = np.max(np.linalg.norm(F - np.array(WZ["F_siatka_N"]), axis=1)) / WZ["max_F_N"]
        assert eK2 > PR["K2_F"] * 10, eK2


@pytest.mark.parametrize("x", ["X2b", "X4"])
def test_X_karty_CCX_bez_PASS(k122_run, x, tmp_path):
    """Karta bez węzła / amplitudy przesunięte: CCX liczy, ale R1 (reakcje wobec tabeli M12 H_B) przekracza 10⁻⁵ — w przebiegu
    i przy ponownym wywołaniu kodu z CCX (kopia)."""
    from arcflash.k12_2 import wywolaj
    out, r = k122_run
    v = r["bledne"][x]
    assert v["status"] == "PRZYJETY" and v["ccx_status"] == "OK", v
    shutil.copytree(out / "bledne" / x, tmp_path / "bledne" / x, ignore=shutil.ignore_patterns("k12_2.*", "reakcje.json", "fea.inp"))
    (tmp_path / "H_B").mkdir()
    shutil.copyfile(out / "H_B" / "sily.csv", tmp_path / "H_B" / "sily.csv")
    assert wywolaj(J(out / "bledne" / x / "wywolanie.json"), tmp_path)["status"] == "PRZYJETY"
    for base in (out, tmp_path):
        d, pod, ts, Fw, Mw, Fp, Mp, B = reakcje(base, f"bledne/{x}", "B", out / "H_B" / "sily.csv")
        eF, eM = r1(B, d, ts, Fw, Mw)
        assert eF > PR["R1"] * 100, eF


def test_X_wejscia_usterek(k122_run):
    """Usterki są tam, gdzie mają być."""
    out, r = k122_run
    assert "t_znacznik_s" not in J(out / "bledne/X1b/seria.json")["czas"]
    n = r["bledne"]["X2a"]["wezel"]
    hb = historia(out / "H_B" / "sily.csv")
    assert max(abs(v) for (m, k), h in hb.items() for v in h.values() if m == n) == max(abs(v) for h in hb.values() for v in h.values())
    assert n not in {int(c[1]) for c in sily(out / "bledne/X2a/sily_wejscie.csv")["w"]} and n not in brzeg(inp(INP["B"]))
    kb, k2 = karty(out / "H_B"), karty(out / "bledne/X2b")
    assert {(a, b) for a, b, _, _ in kb["cload"]} - {(a, b) for a, b, _, _ in k2["cload"]} == {(n, 1)} and k2["amp"] == kb["amp"]
    assert sily(out / "bledne/X3/sily_wejscie.csv")["meta"]["rama"] == "PLAT-lokalna"
    k4 = karty(out / "bledne/X4")
    assert k4["cload"] == kb["cload"]
    for a in kb["amp"]:
        assert [x + 0.0005 for x, _ in kb["amp"][a]["p"]] == pytest.approx([x for x, _ in k4["amp"][a]["p"]], abs=1e-15)
    w5, w6 = J(out / "bledne/X5/wywolanie.json"), J(out / "bledne/X6/wywolanie.json")
    assert np.diff(w5["siatka_s"]) == pytest.approx(0.003, abs=1e-15) and w6["siatka_s"][-1] == pytest.approx(0.02, abs=1e-15)
    t7 = [float(c[3]) for c in sily(out / "bledne/X7/sily_wejscie.csv")["w"]]
    assert sorted(set(t7) - set(G.tolist())) == pytest.approx([0.0006], abs=1e-15)


def test_obraz(k122_run):
    out, r = k122_run
    p = out / "K12_2_przebieg.png"
    assert p.is_file() and p.stat().st_size > 50_000 and not (out / "wykres_blad.txt").exists()
