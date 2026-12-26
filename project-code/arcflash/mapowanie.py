"""M12 Coupling and Load Mapper — część F08 (K12.1): ciśnienie na ścianach płata CFD → siły węzłowe [N] na siatce FEA (S4).

Kryteria: raporty/K12_1_specyfikacja.md. Zasady:
- przed mapowaniem: mesh_id plików i pola = para (M04), typ „absolutne” obu stron (brak niejawnego odniesienia), karta ściany M06
  (plus, minus, normalna) zgodna ze zwrotem płata CFD, orientacja elementów FEA, płaszczyzna; jakikolwiek kod = odmowa, brak tabeli,
- siła ściany F_f = (p_gaz − p_druga)·S_f (S_f z gazu na konstrukcję), czyli s·(p_plus − p_minus)·S_f, s = +1 gdy gaz = plus,
- rozdział konserwatywny: ściana CFD przycięta do elementu FEA (Sutherland–Hodgman w płaszczyźnie), kawałki wachlarzem na trójkąty,
  reguła 3 punktów w środkach boków, F_i += F_f/A_f·∫N_i dA (N_i dwuliniowe, (ξ, η) z Newtona); ΣN_i = 1 i ΣN_i x_i = x,
  więc siła i moment są zachowane; pokrycie ścian i elementów ≤ 1e-9 względnie, inaczej E_POKRYCIE,
- wynik: tabela mesh_id, node_id, DOF 1–3, t_s, F, jednostka „N” dla każdego węzła zbioru FEA + raport siły i momentu.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import bc, encje
from .dataset import UnitError, to_si

TOL_COS = 1e-9              # zwrot: n·n_zad ≥ 1 − 1e-9 (jak M04)
TOL_PLASZCZYZNY_M = 1e-6    # odległość węzła od płaszczyzny pary
TOL_POKRYCIA = 1e-9         # suma pól kawałków = pole ściany / elementu (względnie)
TOL_XI = 1e-12
MAX_NEWTON = 20
TOL_W_ELEMENCIE = 1e-9
NAGLOWEK_SIL = ("mesh_id", "node_id", "dof", "t_s", "F", "jednostka")


class MapowanieError(RuntimeError):
    def __init__(self, bledy: list[dict]):
        self.bledy = bledy
        self.kody = sorted({b["kod"] for b in bledy})
        super().__init__("; ".join(f"{b['kod']}: {b['opis']}" for b in bledy))


def _err(kod: str, opis: str) -> dict:
    return {"kod": kod, "opis": opis}


def czesci_mesh_id(mid: str) -> tuple[str, str]:
    case_id, siatka_id, _ = mid.rsplit(":", 2)
    return case_id, siatka_id


# ======================= geometria =======================
def plat_cfd(case: Path, nazwa: str) -> dict | None:
    """Ściany płata z polyMesh: wierzchołki, wektor pola S_f (zwrot z kolejności = z domeny na zewnątrz), środek ciężkości pola."""
    pm = encje.czytaj_polymesh(case)
    b = pm["boundary"].get(nazwa)
    if b is None:
        return None
    P = pm["points"]
    faces = [pm["faces"][i] for i in range(b["startFace"], b["startFace"] + b["nFaces"])]
    S = np.zeros((len(faces), 3))
    c = np.zeros((len(faces), 3))
    for k, f in enumerate(faces):
        X = P[f]
        acc, mom, a = np.zeros(3), np.zeros(3), 0.0
        for j in range(1, len(X) - 1):
            s = 0.5 * np.cross(X[j] - X[0], X[j + 1] - X[0])
            acc += s
            a += np.linalg.norm(s)
            mom += np.linalg.norm(s) * (X[0] + X[j] + X[j + 1]) / 3.0
        S[k] = acc
        c[k] = mom / a if a > 0 else X.mean(axis=0)
    return {"P": P, "faces": faces, "S": S, "c": c, "wezly": np.unique(np.concatenate(faces))}


def plat_fea(inp: dict, zbior: str) -> dict | None:
    key = zbior.casefold()
    if key not in inp["elset"]:
        return None
    W, E = inp["wezly"], inp["elementy"]
    el = [e for e in inp["elset"][key] if e in E]
    X = [np.array([W[t] for t in E[e]["wezly"]], float) for e in el]
    S = np.array([0.5 * sum((np.cross(x[j] - x[0], x[j + 1] - x[0]) for j in range(1, len(x) - 1)), np.zeros(3)) for x in X])
    return {"elementy": el, "conn": [E[e]["wezly"] for e in el], "X": X, "S": S, "typy": sorted({E[e]["typ"] for e in el}),
            "nset": sorted(set(inp["nset"].get(key, [])))}


def _baza(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e = np.zeros(3)
    e[int(np.argmin(np.abs(n)))] = 1.0
    t1 = np.cross(n, e)
    t1 /= np.linalg.norm(t1)
    return t1, np.cross(n, t1)


def _pole2(Q: np.ndarray) -> float:
    x, y = Q[:, 0], Q[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def przytnij(poly: np.ndarray, okno: np.ndarray) -> np.ndarray:
    """Sutherland–Hodgman: wielokąt `poly` przycięty do wypukłego `okno` (oba CCW w 2D)."""
    out = [p for p in poly]
    m = len(okno)
    for i in range(m):
        a, b = okno[i], okno[(i + 1) % m]
        e = b - a
        inp, out = out, []
        if not inp:
            break
        for j in range(len(inp)):
            p, q = inp[j - 1], inp[j]
            dp = e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0])
            dq = e[0] * (q[1] - a[1]) - e[1] * (q[0] - a[0])
            if dq >= 0:
                if dp < 0:
                    out.append(p + (q - p) * (dp / (dp - dq)))
                out.append(q)
            elif dp >= 0:
                out.append(p + (q - p) * (dp / (dp - dq)))
    return np.array(out) if len(out) >= 3 else np.zeros((0, 2))


def ksztalt(xi: float, eta: float) -> np.ndarray:
    return 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])


def odwrotne(Q: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """(ξ, η) punktu p w czworokącie Q (4 × 2, kolejność węzłów elementu) — Newton od (0, 0)."""
    xi = eta = 0.0
    for _ in range(MAX_NEWTON):
        N = ksztalt(xi, eta)
        dxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
        deta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
        r = N @ Q - p
        J = np.column_stack([dxi @ Q, deta @ Q])
        d = np.linalg.solve(J, -r)
        xi, eta = xi + d[0], eta + d[1]
        if np.max(np.abs(d)) <= TOL_XI:
            break
    else:
        raise MapowanieError([_err("E_POZA_PLATA", f"Newton bez zbieżności dla punktu {p}")])
    if max(abs(xi), abs(eta)) > 1 + TOL_W_ELEMENCIE:
        raise MapowanieError([_err("E_POZA_PLATA", f"punkt {p} poza elementem (ξ, η) = ({xi}, {eta})")])
    return xi, eta


# ======================= kontrole =======================
def _strona_stala(druga: dict) -> tuple[float | None, list[dict]]:
    try:
        c = bc._parse_p(druga.get("region", "?"), druga)
    except bc.BCError as e:
        return None, [_err(e.kod if e.kod != "E_TYP" else "E_ODNIESIENIE", str(e))]
    if c.typ != "absolutne":
        return None, [_err("E_ODNIESIENIE", f"druga strona {druga.get('region')}: typ {c.typ!r} — wymagane ciśnienie bezwzględne")]
    if not np.isfinite(c.Pa) or c.Pa <= 0:
        return None, [_err("E_FIZYKA", f"druga strona: p_abs = {c.Pa}")]
    return c.Pa, []


def kontrole(case_cfd: Path, inp_fea: Path, para: dict, pole: dict, sciana: dict, druga: dict) -> tuple[list[dict], dict]:
    errs, ctx = [], {}
    nazwa_cfd, nazwa_fea = para["para"]["CFD"], para["para"]["FEA"]
    mid_cfd, mid_fea = para["CFD"]["mesh_id"], para["FEA"]["mesh_id"]
    # --- CFD: plik i pole
    cid, sid = czesci_mesh_id(mid_cfd)
    mid_plik = encje.mesh_id_polymesh(case_cfd, cid, sid)
    if mid_plik != mid_cfd:
        errs.append(_err("E_MESH_ID", f"polyMesh: mesh_id z plików {mid_plik} ≠ para {mid_cfd}"))
    if pole.get("mesh_id") != mid_cfd:
        errs.append(_err("E_MESH_ID", f"pole CFD: mesh_id {pole.get('mesh_id')} ≠ para {mid_cfd}"))
    pc = plat_cfd(case_cfd, nazwa_cfd)
    if pc is None:
        errs.append(_err("E_POLE_CFD", f"płat {nazwa_cfd!r} nie istnieje w polyMesh"))
    if pole.get("plat") != nazwa_cfd:
        errs.append(_err("E_POLE_CFD", f"pole na płacie {pole.get('plat')!r}, para wymaga {nazwa_cfd!r}"))
    w = np.asarray(pole.get("wartosci", []), float)
    if pc is not None and w.shape != (len(pc["faces"]),):
        errs.append(_err("E_POLE_CFD", f"pole: {w.size} wartości, płat ma {len(pc['faces'])} ścian"))
    # --- FEA
    d = encje.czytaj_inp(inp_fea)
    cf, sf = czesci_mesh_id(mid_fea)
    mid_inp = encje.mesh_id_inp_tresci(d["tresc"], cf, sf)
    if mid_inp != mid_fea or d["naglowek_mesh_id"] != mid_fea:
        errs.append(_err("E_MESH_ID", f"INP: mesh_id z treści {mid_inp}, nagłówek {d['naglowek_mesh_id']} ≠ para {mid_fea}"))
    pf = plat_fea(d, nazwa_fea)
    if pf is None or not pf["elementy"]:
        errs.append(_err("E_BRAK_ENCJI", f"INP: brak zbioru {nazwa_fea!r}"))
    elif pf["typy"] != ["S4"]:
        errs.append(_err("E_BRAK_ENCJI", f"INP: typy elementów {pf['typy']} — K12.1 obsługuje S4"))
    # --- pole gazu: typ, jednostka, wartości
    if pole.get("typ") != "absolutne":
        errs.append(_err("E_ODNIESIENIE", f"pole {pole.get('region')}: typ {pole.get('typ')!r} (odniesienie {pole.get('odniesienie')!r}) — "
                                          f"wymagane ciśnienie bezwzględne, brak niejawnego odniesienia"))
    try:
        k = to_si(1.0, pole.get("jednostka"), "cisnienie")
    except UnitError as e:
        errs.append(_err("E_JEDNOSTKA", f"pole: {e}"))
        k = None
    if k is not None and w.size:
        if not np.all(np.isfinite(w)) or not np.all(w * k > 0):
            errs.append(_err("E_FIZYKA", "pole: wartości nieskończone lub p_abs ≤ 0"))
    p_druga, e2 = _strona_stala(druga)
    errs += e2
    # --- karta ściany (M06): strony i normalna
    reg_pole, reg_druga = pole.get("region"), druga.get("region")
    plus, minus = sciana.get("plus"), sciana.get("minus")
    if {plus, minus} != {reg_pole, reg_druga} or reg_pole == reg_druga:
        errs.append(_err("E_STRONA", f"ściana: plus {plus!r}, minus {minus!r}; strony danych: pole {reg_pole!r}, stała {reg_druga!r}"))
    n_c = np.asarray(sciana.get("normalna", [0, 0, 0]), float)
    s = 1.0 if plus == reg_pole else -1.0
    if n_c.shape != (3,) or abs(np.linalg.norm(n_c) - 1) > 1e-9:
        errs.append(_err("E_NORMALNA", f"ściana: normalna {sciana.get('normalna')!r} — wymagany wektor jednostkowy"))
    elif pc is not None:
        Sh = pc["S"] / np.linalg.norm(pc["S"], axis=1)[:, None]
        cos = s * (Sh @ n_c)
        ile = int(np.sum(cos >= 1 - TOL_COS))
        if ile != len(cos):
            errs.append(_err("E_NORMALNA", f"ściana: normalna {_v(n_c)} (od {plus} do {minus}) niezgodna ze zwrotem płata CFD "
                                           f"(z gazu na konstrukcję) w {len(cos) - ile}/{len(cos)} ścianach"))
    # --- orientacja i płaszczyzna pary
    n_p = np.asarray(para["CFD"]["encja"]["normalna_zadana"], float)
    n_pf = np.asarray(para["FEA"]["encja"]["normalna_zadana"], float)
    if pc is not None:
        Sh = pc["S"] / np.linalg.norm(pc["S"], axis=1)[:, None]
        zle = int(np.sum(Sh @ n_p < 1 - TOL_COS))
        if zle:
            errs.append(_err("E_ORIENTACJA", f"CFD {nazwa_cfd}: {zle}/{len(Sh)} ścian ze zwrotem ≠ {_v(n_p)}"))
    if pf is not None and pf["elementy"]:
        Se = pf["S"] / np.linalg.norm(pf["S"], axis=1)[:, None]
        zle = int(np.sum(Se @ n_pf < 1 - TOL_COS))
        if zle:
            errs.append(_err("E_ORIENTACJA", f"FEA {nazwa_fea}: {zle}/{len(Se)} elementów ze zwrotem ≠ {_v(n_pf)}"))
    if pc is not None and pf is not None and pf["elementy"]:
        p0 = pc["P"][pc["wezly"]].mean(axis=0)
        dc = np.abs((pc["P"][pc["wezly"]] - p0) @ n_p)
        df = np.abs((np.vstack(pf["X"]) - p0) @ n_p)
        if max(dc.max(), df.max()) > TOL_PLASZCZYZNY_M:
            errs.append(_err("E_POZA_PLATA", f"odległość od płaszczyzny pary: CFD {dc.max():.3g} m, FEA {df.max():.3g} m"))
        ctx["p0"] = p0
    ctx.update(pc=pc, pf=pf, inp=d, n=n_p, s=s, p_druga=p_druga, k=k, w=w, mid_fea=mid_fea, mid_cfd=mid_cfd)
    return errs, ctx


# ======================= mapowanie =======================
def operator(ctx: dict) -> dict:
    """Geometria rozdziału (niezależna od ciśnienia): lista wkładów (ściana f, węzeł, a/3, N_i) w kolejności pętli K12.1,
    pokrycie ścian i elementów. Odmowa E_POKRYCIE. Wynik zależy tylko od siatek i płaszczyzny pary (K12.2: liczony raz)."""
    pc, pf, n = ctx["pc"], ctx["pf"], ctx["n"]
    t1, t2 = _baza(n)
    p0 = ctx["p0"]
    do2 = lambda X: np.column_stack([(X - p0) @ t1, (X - p0) @ t2])
    A_f = np.linalg.norm(pc["S"], axis=1)
    Q = [do2(x) for x in pf["X"]]
    bb = np.array([[q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()] for q in Q])
    A_e = np.array([_pole2(q) for q in Q])
    wezly = sorted({t for c in pf["conn"] for t in c})
    idx = {t: i for i, t in enumerate(wezly)}
    wf, ww, wa, wn = [], [], [], []
    pok_f = np.zeros(len(pc["faces"]))
    pok_e = np.zeros(len(Q))
    n_kaw = 0
    for f, fa in enumerate(pc["faces"]):
        T = do2(pc["P"][fa])
        if _pole2(T) < 0:
            T = T[::-1]
        tb = (T[:, 0].min(), T[:, 1].min(), T[:, 0].max(), T[:, 1].max())
        for e in np.nonzero((bb[:, 0] <= tb[2]) & (bb[:, 2] >= tb[0]) & (bb[:, 1] <= tb[3]) & (bb[:, 3] >= tb[1]))[0]:
            C = przytnij(T, Q[e])
            if len(C) < 3:
                continue
            n_kaw += 1
            for j in range(1, len(C) - 1):
                tri = np.array([C[0], C[j], C[j + 1]])
                a = _pole2(tri)
                if a <= 0:
                    continue
                pok_f[f] += a
                pok_e[e] += a
                for m in ((tri[0] + tri[1]) / 2, (tri[1] + tri[2]) / 2, (tri[2] + tri[0]) / 2):
                    N = ksztalt(*odwrotne(Q[e], m))
                    for i, t in enumerate(pf["conn"][e]):
                        wf.append(f)
                        ww.append(idx[t])
                        wa.append(a)
                        wn.append(N[i])
    ef = np.abs(pok_f - A_f) / A_f
    ee = np.abs(pok_e - A_e) / A_e
    if ef.max() > TOL_POKRYCIA or ee.max() > TOL_POKRYCIA:
        raise MapowanieError([_err("E_POKRYCIE", f"pokrycie: ściany CFD max |ΣA_kaw − A_f|/A_f = {ef.max():.3g} "
                                                 f"({int(np.sum(ef > TOL_POKRYCIA))}/{len(ef)}), elementy FEA {ee.max():.3g} "
                                                 f"({int(np.sum(ee > TOL_POKRYCIA))}/{len(ee)})")])
    return {"wezly": wezly, "idx": idx, "f": np.array(wf, int), "w": np.array(ww, int), "a": np.array(wa, float),
            "N": np.array(wn, float), "pok_f": pok_f, "pok_e": pok_e, "ef": ef, "ee": ee, "n_kaw": n_kaw, "n_el": len(Q),
            "klucz": _klucz_op(ctx)}


def _klucz_op(ctx: dict) -> tuple:
    return (ctx["mid_cfd"], ctx["mid_fea"], tuple(float(v) for v in ctx["n"]), tuple(float(v) for v in ctx["p0"]))


def mapuj(case_cfd: Path, inp_fea: Path, para: dict, pole: dict, sciana: dict, druga: dict, O, op: dict | None = None) -> tuple[list[dict], dict]:
    """Zwraca (wiersze tabeli sił, raport). Odmowa: MapowanieError z listą kodów (przed mapowaniem albo przy braku pokrycia).
    `op`: pamięć operatora (słownik) dla kolejnych chwil tej samej pary (K12.2); kontrole pola i pary wykonywane są zawsze."""
    errs, ctx = kontrole(Path(case_cfd), Path(inp_fea), para, pole, sciana, druga)
    if errs:
        raise MapowanieError(errs)
    if op is None or op.get("klucz") != _klucz_op(ctx):
        nowy = operator(ctx)
        if op is None:
            op = nowy
        else:
            op.clear()
            op.update(nowy)
    pc, pf, s = ctx["pc"], ctx["pf"], ctx["s"]
    O = np.asarray(O, float)
    p_gaz = ctx["w"] * ctx["k"]
    dp = p_gaz - ctx["p_druga"]                         # p_gaz − p_druga = s·(p_plus − p_minus)
    A_f = np.linalg.norm(pc["S"], axis=1)
    Fh = pc["S"] / A_f[:, None]
    F_f = dp[:, None] * pc["S"]                         # siła ściany na konstrukcję [N]
    wezly, idx = op["wezly"], op["idx"]
    F_w = np.zeros((len(wezly), 3))
    wkl = (((dp[op["f"]] * op["a"]) / 3.0) * op["N"])[:, None] * Fh[op["f"]]   # te same działania co pętla K12.1
    np.add.at(F_w, op["w"], wkl)                        # dodawanie po kolei, w kolejności wkładów
    pok_f, ef, ee, n_kaw = op["pok_f"], op["ef"], op["ee"], op["n_kaw"]
    Q = range(op["n_el"])
    t_s = float(pole["t_s"])
    nset = pf["nset"]
    W = ctx["inp"]["wezly"]
    wiersze = []
    for t in nset:
        F = F_w[idx[t]] if t in idx else np.zeros(3)
        for dof in (1, 2, 3):
            wiersze.append({"mesh_id": ctx["mid_fea"], "node_id": int(t), "dof": dof, "t_s": t_s, "F": float(F[dof - 1]), "jednostka": "N"})
    Xw = np.array([W[t] for t in nset], float)
    Fw = np.array([F_w[idx[t]] if t in idx else np.zeros(3) for t in nset])
    rap = {"mesh_id_CFD": ctx["mid_cfd"], "mesh_id_FEA": ctx["mid_fea"], "t_s": t_s, "O_m": [float(v) for v in O],
           "znak_s": s, "p_druga_Pa": ctx["p_druga"],
           "zrodlo": {"F_N": _v(F_f.sum(axis=0)), "M_Nm": _v(np.cross(pc["c"] - O, F_f).sum(axis=0)),
                      "suma_modulow_F_N": float(np.sum(np.linalg.norm(F_f, axis=1))), "n_scian": len(pc["faces"]),
                      "pole_m2": float(A_f.sum())},
           "wezly": {"F_N": _v(Fw.sum(axis=0)), "M_Nm": _v(np.cross(Xw - O, Fw).sum(axis=0)), "n_wezlow": len(nset),
                     "n_wierszy": len(wiersze)},
           "pokrycie": {"max_wzgl_sciany": float(ef.max()), "max_wzgl_elementy": float(ee.max()), "pole_kawalkow_m2": float(pok_f.sum()),
                        "n_kawalkow": n_kaw, "n_elementow": len(Q)},
           "przekatna_plata_m": float(np.linalg.norm(np.ptp(pc["P"][pc["wezly"]], axis=0)))}
    rap["osie"] = {"M_y_Nm": rap["wezly"]["M_Nm"][1], "M_z_Nm": rap["wezly"]["M_Nm"][2]}
    return wiersze, rap


def _v(a) -> list[float]:
    return [float(x) for x in a]


def zapisz_sily(path: Path, wiersze: list[dict], rama: str, meta: dict | None = None) -> None:
    lin = ["# M12 arcflash/mapowanie.py: siły węzłowe F08 (konserwatywne, funkcje kształtu S4)", f"# rama={rama}"]
    lin += [f"# {k}={v}" for k, v in (meta or {}).items()]
    lin.append(",".join(NAGLOWEK_SIL))
    for w in wiersze:
        lin.append(f"{w['mesh_id']},{w['node_id']},{w['dof']},{float(w['t_s'])!r},{float(w['F'])!r},{w['jednostka']}")
    Path(path).write_text("\n".join(lin) + "\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- K12.2: historia w czasie (raporty/K12_2_specyfikacja.md)
TOL_CZASU_S = 1e-12
ZERO_M_WZGL = 1e-6        # K12.3: moment impulsu < 1e-6·‖I_F‖·przekątna płata = zero numeryczne (mianownik kontroli M)


def czas_serii(seria: dict) -> tuple[np.ndarray, list[dict]]:
    """t_s chwil serii = t_zegar − t_znacznik (znacznik zapłonu w zegarze źródła). Błędy: E_JEDNOSTKA, E_CZAS."""
    errs = []
    cz = seria.get("czas") or {}
    if cz.get("jednostka") != "s":
        errs.append(_err("E_JEDNOSTKA", f"czas serii w {cz.get('jednostka')!r} — wymagane s"))
    tz = cz.get("t_znacznik_s")
    ok_tz = isinstance(tz, (int, float)) and not isinstance(tz, bool) and np.isfinite(tz)
    if not ok_tz:
        errs.append(_err("E_CZAS", f"seria: brak skończonego znacznika zapłonu t_znacznik_s ({tz!r}) w zegarze {cz.get('zegar')!r}"))
    tc = np.array([float(c.get("t_zegar_s", np.nan)) for c in seria.get("chwile", [])], float)
    if tc.size < 2 or not np.all(np.isfinite(tc)) or np.any(np.diff(tc) <= 0):
        errs.append(_err("E_CZAS", f"seria: {tc.size} chwil — wymagane ≥ 2 skończone i ściśle rosnące"))
    return (tc - float(tz) if ok_tz else tc), errs


def calka_okna(t: np.ndarray, v: np.ndarray, a: float, b: float) -> np.ndarray:
    """Całka trapezów kolumn v (n, k) po chwilach t w [a, b]; końce okna interpolowane liniowo (bez ekstrapolacji: a, b w danych)."""
    wew = (t > a) & (t < b)
    tt = np.concatenate([[a], t[wew], [b]])
    vv = np.column_stack([np.interp(tt, t, v[:, j]) for j in range(v.shape[1])])
    return np.trapezoid(vv, tt, axis=0)


def sumy_wierszy(F: np.ndarray, klucze: list[tuple[int, int]], wezly: dict, O) -> tuple[np.ndarray, np.ndarray]:
    """F (n_t, n_wierszy) → suma sił (n_t, 3) i moment wobec O (n_t, 3) z położeń węzłów."""
    O = np.asarray(O, float)
    Fs, Ms = np.zeros((F.shape[0], 3)), np.zeros((F.shape[0], 3))
    for j, (t, dof) in enumerate(klucze):
        e = np.zeros((F.shape[0], 3))
        e[:, dof - 1] = F[:, j]
        Fs += e
        Ms += np.cross(np.asarray(wezly[t], float) - O, e)
    return Fs, Ms


def _wzgl(a: np.ndarray, b: np.ndarray) -> float:
    nb = float(np.linalg.norm(b))
    d = float(np.linalg.norm(np.asarray(a) - np.asarray(b)))
    return d / nb if nb > 0 else (0.0 if d == 0 else float("inf"))


def mapuj_historie(case_cfd: Path, inp_fea: Path, para: dict, seria: dict, sciana: dict, druga: dict, O, siatka_s,
                   tol_impulsu: float) -> tuple[list[dict], dict]:
    """Seria pól na płacie CFD → siły węzłowe w chwilach źródła (`mapuj`) → siatka FEA (interpolacja liniowa, bez ekstrapolacji)
    z kontrolą impulsu sumy sił i momentu. Odmowa: MapowanieError (E_CZAS, E_JEDNOSTKA, E_EKSTRAPOLACJA, E_IMPULS, kody `mapuj`)."""
    t_src, errs = czas_serii(seria)
    g = np.asarray(siatka_s, float)
    if g.size < 2 or not np.all(np.isfinite(g)) or np.any(np.diff(g) <= 0):
        errs.append(_err("E_CZAS", f"siatka FEA: {g.size} chwil — wymagane ≥ 2 skończone i ściśle rosnące"))
    elif not errs and (g[0] < t_src[0] - TOL_CZASU_S or g[-1] > t_src[-1] + TOL_CZASU_S):
        errs.append(_err("E_EKSTRAPOLACJA", f"siatka FEA [{float(g[0])!r}, {float(g[-1])!r}] s poza danymi źródła "
                                            f"[{float(t_src[0])!r}, {float(t_src[-1])!r}] s"))
    if errs:
        raise MapowanieError(errs)
    baza = {k: v for k, v in seria.items() if k not in ("czas", "chwile")}
    F_src, klucze, chwile, mid, op, L = [], None, [], None, {}, 0.0
    for c, ts in zip(seria["chwile"], t_src):
        wiersze, rap = mapuj(case_cfd, inp_fea, para, {**baza, "t_s": float(ts), "wartosci": c["wartosci"]}, sciana, druga, O, op=op)
        L = rap["przekatna_plata_m"]
        k = [(w["node_id"], w["dof"]) for w in wiersze]
        if klucze is None:
            klucze, mid = k, wiersze[0]["mesh_id"]
        F_src.append([w["F"] for w in wiersze])
        chwile.append({"t_s": float(ts), "zrodlo": {"F_N": rap["zrodlo"]["F_N"], "M_Nm": rap["zrodlo"]["M_Nm"]},
                       "wezly": {"F_N": rap["wezly"]["F_N"], "M_Nm": rap["wezly"]["M_Nm"]}})
    F_src = np.array(F_src, float)
    F_g = np.column_stack([np.interp(g, t_src, F_src[:, j]) for j in range(F_src.shape[1])])
    W = encje.czytaj_inp(inp_fea)["wezly"]
    Fs_src, Ms_src = sumy_wierszy(F_src, klucze, W, O)
    Fs_g, Ms_g = sumy_wierszy(F_g, klucze, W, O)
    I = {"zr_F_Ns": calka_okna(t_src, Fs_src, g[0], g[-1]), "FEA_F_Ns": np.trapezoid(Fs_g, g, axis=0),
         "zr_M_Nms": calka_okna(t_src, Ms_src, g[0], g[-1]), "FEA_M_Nms": np.trapezoid(Ms_g, g, axis=0)}
    eF = _wzgl(I["FEA_F_Ns"], I["zr_F_Ns"])
    skala_M = max(float(np.linalg.norm(I["zr_M_Nms"])), ZERO_M_WZGL * float(np.linalg.norm(I["zr_F_Ns"])) * L)
    dM = float(np.linalg.norm(I["FEA_M_Nms"] - I["zr_M_Nms"]))
    eM = dM / skala_M if skala_M > 0 else (0.0 if dM == 0 else float("inf"))
    imp = {k: _v(v) for k, v in I.items()} | {"wzgl_F": eF, "wzgl_M": eM, "skala_M_Nms": skala_M, "tol": float(tol_impulsu)}
    if not (eF <= tol_impulsu and eM <= tol_impulsu):
        raise MapowanieError([_err("E_IMPULS", f"przepróbkowanie zmienia impuls: F {eF:.4g}, M {eM:.4g} (tol {tol_impulsu!r}); "
                                               f"I_zr {_v(I['zr_F_Ns'])} N·s, I_FEA {_v(I['FEA_F_Ns'])} N·s")])
    wiersze = [{"mesh_id": mid, "node_id": int(t), "dof": int(d), "t_s": float(g[i]), "F": float(F_g[i, j]), "jednostka": "N"}
               for i in range(g.size) for j, (t, d) in enumerate(klucze)]
    rap = {"mesh_id_CFD": para["CFD"]["mesh_id"], "mesh_id_FEA": mid, "O_m": _v(O), "zegar": (seria.get("czas") or {}).get("zegar"),
           "t_znacznik_s": float(seria["czas"]["t_znacznik_s"]), "t_zrodla_s": _v(t_src), "siatka_s": _v(g),
           "zrodlo_chwile": chwile,
           "siatka": [{"t_s": float(g[i]), "F_N": _v(Fs_g[i]), "M_Nm": _v(Ms_g[i])} for i in range(g.size)],
           "impuls": imp, "max_F_zrodlo_N": float(np.linalg.norm(Fs_src, axis=1).max()),
           "max_F_siatka_N": float(np.linalg.norm(Fs_g, axis=1).max()), "n_wierszy": len(klucze), "n_chwil_siatki": int(g.size)}
    return wiersze, rap
