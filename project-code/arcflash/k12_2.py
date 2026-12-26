"""Przebieg K12.2 — historia sił węzłowych w czasie i CCX (TECH V3): T13 impuls trójkątny po przepróbkowaniu, T45 V3 czas i CCX;
M12 `mapuj_historie` (seria pól → siatka FEA z kontrolą impulsu) → M13 *AMPLITUDE/*CLOAD → CCX 2.22 w WSL (statyka w krokach) →
reakcje podpór w każdej chwili; X1a–X7.

Uruchomienie:  python -X utf8 -m arcflash.k12_2 [--runs runs]
Kryteria: raporty/K12_2_specyfikacja.md. Kod nie czyta wzorców (tests/fixtures/K12_2_wzorzec.json). Pole jest syntetyczne
(wartość pola z karty w środku ciężkości ściany płata CFD T37 w każdej chwili źródła).
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from . import encje
from . import karty_ccx as M13
from . import mapowanie as M12
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

FIX = ROOT / "inputs/fixture_TECH/K12_2"
KARTA = FIX / "karta_K12_2.json"
T37 = ROOT / "inputs/fixture_TECH/K12_1/T37"
CASE = T37 / "CFD/case"
INP = {"R": T37 / "FEA/FEA_R.inp", "B": T37 / "FEA/FEA_B.inp"}
SPEC_REL = "raporty/K12_2_specyfikacja.md"
ZBIOR = "panel_x_max"
JOB = "k12_2"


def _rel(p: Path, out: Path) -> str:
    p = Path(p).resolve()
    o = out.resolve()
    return "<przebieg>/" + p.relative_to(o).as_posix() if o in p.parents else p.relative_to(ROOT).as_posix()


def sciezka(s: str, out: Path) -> Path:
    return out / s[len("<przebieg>/"):] if s.startswith("<przebieg>/") else ROOT / s


def _zapisz(path: Path, d) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def _J(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def trojkat(t, d: dict) -> np.ndarray:
    t = np.asarray(t, float)
    a, p, e = d["t_start_s"], d["t_szczyt_s"], d["t_koniec_s"]
    return np.where(t <= a, 0.0, np.where(t <= p, (t - a) / (p - a), np.where(t <= e, (e - t) / (e - p), 0.0)))


def siatka(dt_s: float, t_koniec_s: float) -> list[float]:
    n = int(round(t_koniec_s / dt_s))
    return [k * dt_s for k in range(n + 1)]


def seria_syntetyczna(karta: dict, mid_cfd: str) -> dict:
    """Seria pól w chwilach zegara CFD: p = p_ot + a(t)·Δp + b(t)·[g_y(y − y0) + g_z(z − z0)] w środkach ścian płata."""
    z, d = karta["zrodlo"], karta["pole"]
    c = z["chwile"]
    j = np.arange(c["N"] + 1)
    t_s = c["t0_s"] + c["T_s"] * (j / c["N"]) ** c["w"]
    pc = M12.plat_cfd(CASE, ZBIOR)
    y, zz = pc["c"][:, 1], pc["c"][:, 2]
    g = d["dp_dy_Pa_m"] * (y - d["y0_m"]) + d["dp_dz_Pa_m"] * (zz - d["z0_m"])
    a, b = trojkat(t_s, d["a"]), trojkat(t_s, d["b"])
    chw = [{"t_zegar_s": float(t + z["t_znacznik_s"]), "wartosci": [float(v) for v in d["p_otoczenia_Pa"] + a[i] * d["dp_Pa"] + b[i] * g]}
           for i, t in enumerate(t_s)]
    return {"mesh_id": mid_cfd, "plat": ZBIOR, "region": "gaz", "typ": "absolutne", "jednostka": "Pa",
            "zrodlo": "syntetyczna seria pól (karta K12.2) w środkach ciężkości ścian płata CFD T37",
            "czas": {"zegar": z["zegar"], "jednostka": "s", "t_znacznik_s": z["t_znacznik_s"]}, "chwile": chw}


def _ccx(d: Path, inp: Path, siatka_s, konstrukcja: dict, O, sily: Path, job: str = JOB) -> dict:
    """Deck + CCX + odczyt RF (reakcje.json). Karty obciążenia (obciazenie_amp/_cload.inp) muszą już leżeć w katalogu."""
    shutil.copyfile(inp, d / "fea.inp")
    (d / f"{job}.inp").write_text(M13.deck_ccx("fea.inp", d / "fea.inp", ZBIOR, konstrukcja, siatka_s), encoding="utf-8", newline="\n")
    r = M13.uruchom_ccx(d, job)
    if r["kod"] != 0 or not r["dat"]:
        return {"status": "BLAD_SOLVERA", "ccx": r}
    try:
        re_ = M13.czytaj_reakcje(d / f"{job}.dat")
        bil = M13.bilans_reakcji(re_, encje.czytaj_inp(d / "fea.inp")["wezly"], O)
    except (KeyError, IndexError, ValueError) as e:
        return {"status": "BLAD_ODCZYTU", "ccx": r, "komunikat": repr(e)}
    ind = M13.indeks_czasu(re_, siatka_s)
    tab = M13.obciazenie_tabeli(sily, d / "fea.inp", ZBIOR, O)
    _zapisz(d / "reakcje.json", {"t_s_dat": [x["czas"] for x in re_], "bilans": bil, "indeks_czasu": ind, "tabela": tab,
                                 "tabela_sil_sha256": sha256_file(sily)})
    return {"status": "OK" if not ind else "E_CZAS_CCX", "ccx": r, "n_chwil_dat": len(re_), "kody_indeksu": [e["kod"] for e in ind]}


def wywolaj(wyw: dict, out: Path) -> dict:
    """Wywołanie z `wywolanie.json` (używają go też testy X): M12 (historia → tabela [→ karty → CCX]), M13 (tabela → karty [→ CCX])
    albo CCX (gotowe karty w katalogu → deck → CCX)."""
    d = out / wyw["katalog"]
    d.mkdir(parents=True, exist_ok=True)
    J = lambda k: _J(sciezka(wyw[k], out))
    inp = sciezka(wyw["inp"], out)
    try:
        if wyw["warstwa"] == "M12":
            para = J("para")
            wiersze, rap = M12.mapuj_historie(sciezka(wyw["case_cfd"], out), inp, para, J("seria"), J("sciana"), J("druga"), wyw["O_m"],
                                              wyw["siatka_s"], wyw["tol_impulsu"])
            M12.zapisz_sily(d / "sily.csv", wiersze, para["rama"]["id"],
                            {"zegar": rap["zegar"], "t_znacznik_s": repr(rap["t_znacznik_s"]), "jednostka_czasu": "s"})
            _zapisz(d / "raport.json", rap)
            if not wyw.get("karty", True):
                return {"status": "PRZYJETY", "warstwa": "M12"}
            sily = d / "sily.csv"
        elif wyw["warstwa"] == "M13":
            sily = sciezka(wyw["sily"], out)
        if wyw["warstwa"] in ("M12", "M13"):
            k = M13.karta_historii(sily, inp, ZBIOR, wyw["rama_celu"], d)
        else:
            k, sily = None, sciezka(wyw["tabela_odniesienia"], out)
        if not wyw.get("ccx", True):
            return {"status": "PRZYJETY", "karty": k}
        c = _ccx(d, inp, wyw["siatka_s"], wyw["konstrukcja"], wyw["O_m"], sily, wyw.get("job", JOB))
        return {**c, "status": "PRZYJETY" if c["status"] == "OK" else c["status"], "ccx_status": c["status"], "karty": k}
    except (M12.MapowanieError, M13.KartyError) as e:
        return {"status": "ODMOWA", "warstwa": "M12" if isinstance(e, M12.MapowanieError) else "M13", "kody": e.kody, "bledy": e.bledy}


def _zapisz_wywolanie(out: Path, d: Path, wyw: dict) -> dict:
    wyw = {"katalog": _rel(d, out)[len("<przebieg>/"):], **wyw}
    _zapisz(d / "wywolanie.json", wyw)
    return {"wywolanie": f"{wyw['katalog']}/wywolanie.json", **wywolaj(wyw, out)}


def _m12(out: Path, nazwa: str, seria: dict, para: dict, inp: Path, karta: dict, siatka_s, **kw) -> dict:
    d = out / nazwa
    for k, v in (("seria", seria), ("sciana", karta["sciana"]), ("druga", {"region": "otoczenie", **karta["otoczenie"]}), ("para", para)):
        _zapisz(d / f"{k}.json", v)
    wyw = {"warstwa": "M12", "case_cfd": _rel(CASE, out), "inp": _rel(inp, out), "seria": _rel(d / "seria.json", out),
           "sciana": _rel(d / "sciana.json", out), "druga": _rel(d / "druga.json", out), "para": _rel(d / "para.json", out),
           "O_m": karta["punkt_momentu_m"], "siatka_s": siatka_s, "tol_impulsu": karta["tol_impulsu"], "rama_celu": para["rama"]["id"],
           "konstrukcja": karta["konstrukcja"], **kw}
    return _zapisz_wywolanie(out, d, wyw)


def _edytuj(src: Path, dst: Path, fn) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(fn(src.read_text(encoding="utf-8").splitlines())) + "\n", encoding="utf-8", newline="\n")


def _x7(L: list[str], nag, t1: float) -> list[str]:
    """Pierwszy wiersz danych w chwili t1 dostaje czas t1 + 0,1 ms (jeden wiersz z inną siatką czasu)."""
    out, zrobione = [], False
    for l in L:
        c = l.split(",")
        if not zrobione and not nag(l) and c[3] == repr(t1):
            c[3] = repr(t1 + 1e-4)
            l, zrobione = ",".join(c), True
        out.append(l)
    return out


def wezel_max(sily_csv: Path) -> int:
    """Węzeł o największym |F| w tabeli (cel przypadków „zgubiony węzeł”)."""
    t = M13.czytaj_sily(sily_csv)
    return max(t["wiersze"], key=lambda w: abs(w["F"]))["node_id"]


def przypadki(out: Path) -> dict:
    karta = _J(KARTA)
    para_B = _J(T37 / "przekazanie/para.json")
    mapa = _J(T37 / "mapa_encji.json")
    para_R = copy.deepcopy(para_B)
    para_R["FEA"]["mesh_id"] = para_R["FEA"]["encja"]["mesh_id"] = mapa["poprzednie"]["FEA"]["mesh_id"]
    para_R["uwaga"] = "K12.2: para CFD ↔ FEA_R (poprzedni eksport z mapy encji), druga siatka FEA do T13"
    s = seria_syntetyczna(karta, para_B["CFD"]["mesh_id"])
    G = siatka(karta["siatka_FEA"]["dt_s"], karta["siatka_FEA"]["t_koniec_s"])
    res = {"siatka_s": G, "n_chwil_zrodla": len(s["chwile"])}
    res["H_B"] = {"siatka_FEA": "B", **_m12(out, "H_B", s, para_B, INP["B"], karta, G)}
    res["H_R"] = {"siatka_FEA": "R", **_m12(out, "H_R", s, para_R, INP["R"], karta, G)}
    X, xb, kb = {}, out / "bledne", karta["bledne"]
    s1a = copy.deepcopy(s)
    s1a["czas"]["t_znacznik_s"] = 0.0
    X["X1a"] = _m12(out, "bledne/X1a", s1a, para_B, INP["B"], karta, G, karty=False)
    s1b = copy.deepcopy(s)
    del s1b["czas"]["t_znacznik_s"]
    X["X1b"] = _m12(out, "bledne/X1b", s1b, para_B, INP["B"], karta, G)
    X["X5"] = _m12(out, "bledne/X5", s, para_B, INP["B"], karta, siatka(kb["X5_dt_s"], karta["siatka_FEA"]["t_koniec_s"]))
    X["X6"] = _m12(out, "bledne/X6", s, para_B, INP["B"], karta, siatka(karta["siatka_FEA"]["dt_s"], kb["X6_t_koniec_s"]))
    hb = out / "H_B"
    baza_m13 = {"inp": _rel(INP["B"], out), "siatka_s": G, "rama_celu": para_B["rama"]["id"], "O_m": karta["punkt_momentu_m"],
                "konstrukcja": karta["konstrukcja"], "tabela_odniesienia": "<przebieg>/H_B/sily.csv"}
    if not (hb / "sily.csv").exists() or not (hb / "obciazenie_cload.inp").exists():
        for k in ("X2a", "X2b", "X3", "X4", "X7"):       # przypadek źródłowy odrzucony: X bez wejścia, przebieg trwa dalej
            X[k] = {"status": "BRAK_WEJSCIA", "opis": f"H_B nie dał tabeli lub kart ({res['H_B']['status']})"}
    else:
        n_max = wezel_max(hb / "sily.csv")
        nag = lambda l: l.startswith("#") or l.startswith("mesh_id,")
        for k, fn in (("X2a", lambda L: [l for l in L if nag(l) or l.split(",")[1] != str(n_max)]),
                      ("X3", lambda L: ["# rama=" + kb["X3_rama"] if l.startswith("# rama=") else l for l in L]),
                      ("X7", lambda L: _x7(L, nag, G[1]))):
            d = xb / k
            _edytuj(hb / "sily.csv", d / "sily_wejscie.csv", fn)
            X[k] = _zapisz_wywolanie(out, d, {"warstwa": "M13", "sily": _rel(d / "sily_wejscie.csv", out), **baza_m13})
        X["X2a"]["wezel"] = n_max
        d = xb / "X2b"
        d.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(hb / "obciazenie_amp.inp", d / "obciazenie_amp.inp")
        a = M13.nazwa_amplitudy(n_max, 1)
        _edytuj(hb / "obciazenie_cload.inp", d / "obciazenie_cload.inp",
                lambda L: [l for i, l in enumerate(L) if l != f"*CLOAD, AMPLITUDE={a}" and not (i > 0 and L[i - 1] == f"*CLOAD, AMPLITUDE={a}")])
        X["X2b"] = {"wezel": n_max, **_zapisz_wywolanie(out, d, {"warstwa": "CCX", **baza_m13})}
        d = xb / "X4"
        d.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(hb / "obciazenie_cload.inp", d / "obciazenie_cload.inp")
        dts = kb["X4_przesuniecie_s"]
        _edytuj(hb / "obciazenie_amp.inp", d / "obciazenie_amp.inp",
                lambda L: [l if l.startswith("*") else f"{float(l.split(',')[0]) + dts!r}, {l.split(',')[1].strip()}" for l in L])
        X["X4"] = {"przesuniecie_s": dts, **_zapisz_wywolanie(out, d, {"warstwa": "CCX", **baza_m13})}
    for k, v in X.items():
        d = xb / k
        v["pliki_wyjscia"] = sorted(p.name for p in d.iterdir() if p.name in ("sily.csv", "obciazenie_amp.inp", "obciazenie_cload.inp",
                                                                              f"{JOB}.dat", "reakcje.json")) if d.exists() else []
    res["bledne"] = X
    return res


def run(runs: Path, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K12.2-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    wej = [KARTA, ROOT / "inputs/fixture_TECH/T38/stal.json", T37 / "pochodzenie.json", ROOT / M13.SKRYPT_CCX] + \
        sorted(p for p in T37.rglob("*") if p.is_file() and p.name != "pochodzenie.json")
    res = {"run_id": run_id, "stage": "K12", "increment": "K12.2 historia sił w czasie i CCX (T13 impuls trójkątny, T45 V3 czas i CCX)",
           "rodzaj": "TECH", "wariant": "V3", "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in wej},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k12_2"] + sys.argv[1:])}
    res.update(przypadki(out))
    wer = {v.get("ccx", {}).get("wersja") for v in [res["H_B"], res["H_R"], *res["bledne"].values()] if isinstance(v.get("ccx"), dict)}
    res["env"]["ccx"] = sorted(w for w in wer if w)
    res["zakres"] = ("TECH V3: seria pól syntetycznych (41 chwil zegara CFD, znacznik 2 ms) → siły węzłowe FEA_B i FEA_R → siatka 0,5 ms "
                     "z kontrolą impulsu → *AMPLITUDE/*CLOAD → CCX 2.22 statyka w 24 krokach → reakcje. Bez dynamiki i odpowiedzi (K13), "
                     "bez pola K06.1 i T54 (K12.3).")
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
    karta = _J(KARTA)
    d = karta["pole"]
    tt = np.linspace(0, karta["siatka_FEA"]["t_koniec_s"], 1201)
    A = 0.2      # tylko wykres; kryteria liczy test z fixture
    Fw = A * d["dp_Pa"] * trojkat(tt, d["a"])
    My = 0.1 * Fw + d["dp_dz_Pa_m"] * 0.5 * 0.4 ** 3 / 12 * trojkat(tt, d["b"])
    Mz = -0.1 * Fw - d["dp_dy_Pa_m"] * 0.4 * 0.5 ** 3 / 12 * trojkat(tt, d["b"])
    fig, ax = plt.subplots(2, 2, figsize=(15, 10.5))
    ms = 1e3
    for x, kom, wz, et in ((ax[0, 0], 0, [Fw], "Fₓ [N]"), (ax[0, 1], None, [My, Mz], "M_O [N·m]")):
        for w, lab in zip(wz, ["wzór (trójkąt)"] if kom == 0 else ["M_y wzór", "M_z wzór"]):
            x.plot(tt * ms, w, "k-", lw=0.8, label=lab)
        rp = out / "H_B" / "raport.json"
        if rp.exists():
            r = _J(rp)
            ts = [c["t_s"] for c in r["zrodlo_chwile"]]
            tg = [c["t_s"] for c in r["siatka"]]
            if kom == 0:
                x.plot(np.array(ts) * ms, [c["wezly"]["F_N"][0] for c in r["zrodlo_chwile"]], "o", ms=3.5, mfc="none", color="C1",
                       label=f"węzły w chwilach źródła ({len(ts)}, niejednorodne)")
                x.plot(np.array(tg) * ms, [c["F_N"][0] for c in r["siatka"]], "s", ms=3, color="C0", label="tabela M12, siatka 0,5 ms")
            else:
                for i, c in ((1, "C0"), (2, "C2")):
                    x.plot(np.array(tg) * ms, [s["M_Nm"][i] for s in r["siatka"]], "s", ms=3, color=c, label=f"M_{'yz'[i - 1]} tabela M12")
        rj = out / "H_B" / "reakcje.json"
        if rj.exists():
            rr = _J(rj)
            b, tp = rr["bilans"], {q["t_s"]: q for q in rr["tabela"]}
            tr = [0.0] + [q["t_s"] for q in b]
            P = [tp[min(tp, key=lambda s: abs(s - q["t_s"]))] for q in b]
            if kom == 0:
                x.plot(np.array(tr) * ms, [0.0] + [-q["RF_N"][0] + p["F_podpory_N"][0] for q, p in zip(b, P)], "x", ms=6, color="C3",
                       label="reakcja CCX: −ΣRF + ΣF węzłów podpór")
            else:
                for i in (1, 2):
                    x.plot(np.array(tr) * ms, [0.0] + [-q["M_RF_Nm"][i] + p["M_podpory_Nm"][i] for q, p in zip(b, P)], "x", ms=6,
                           color="C3", label="reakcja CCX: −M_O(RF) + M_O(F podpór)" if i == 1 else None)
        x.set(xlabel="t_s od zapłonu [ms]", ylabel=et)
        x.grid(alpha=0.3)
        x.legend(fontsize=8)
    ax[0, 0].set_title("H_B: siła na panel w czasie — wzór, węzły w chwilach źródła, tabela po przepróbkowaniu, reakcje CCX", fontsize=9)
    ax[0, 1].set_title("H_B: moment wobec O = (0,5; 0,15; 0,1) m — kształt b(t) ≠ a(t), więc M_y/M_z ≠ stała·Fₓ", fontsize=9)
    x = ax[1, 0]
    for nazwa, c in (("H_B", "C0"), ("H_R", "C1"), ("bledne/X2b", "C3"), ("bledne/X4", "C4")):
        rj = out / nazwa / "reakcje.json"
        if not rj.exists():
            continue
        r = _J(rj)
        Fk = {q["t_s"]: q["F_wolne_N"] for q in r["tabela"]}
        mx = max(np.linalg.norm(v) for v in Fk.values())
        e = [np.linalg.norm(np.add(q["RF_N"], Fk[min(Fk, key=lambda s: abs(s - q["t_s"]))])) / mx for q in r["bilans"]]
        x.semilogy([q["t_s"] * ms for q in r["bilans"]], np.maximum(e, 1e-12), "o-", ms=3, color=c, label=nazwa)
    x.axhline(1e-5, color="k", ls="--", label="próg R1 10⁻⁵")
    x.set(xlabel="t_s [ms]", ylabel="‖ΣRF + ΣF_wolne‖ / max‖ΣF_wolne‖")
    x.set_title("R1: reakcje CCX wobec tabeli M12 (węzły poza podporami) w każdej chwili\n"
                "X2b: karta bez węzła o największym |F|; X4: amplitudy przesunięte o +0,5 ms", fontsize=9)
    x.grid(alpha=0.3)
    x.legend(fontsize=8)
    x = ax[1, 1]
    x.axis("off")
    rb = _J(out / "H_B" / "raport.json")["impuls"] if (out / "H_B" / "raport.json").exists() else {}
    L = [f"run_id {res['run_id']}", f"CCX: {', '.join(res['env'].get('ccx', [])) or '—'}", "",
         f"Impuls H_B: źródło {rb.get('zr_F_Ns', ['—'])[0]!s:.10} N·s, siatka {rb.get('FEA_F_Ns', ['—'])[0]!s:.10} N·s "
         f"(różnica {rb.get('wzgl_F', float('nan')):.3g})"]
    if (out / "H_B" / "reakcje.json").exists():
        tb = _J(out / "H_B" / "reakcje.json")["tabela"]
        q = max(tb, key=lambda q: abs(q["F_wolne_N"][0] + q["F_podpory_N"][0]))
        L.append(f"Obciążenie węzłów podpór (CCX: wprost do podpory, poza RF): {q['F_podpory_N'][0]:.2f} N z "
                 f"{q['F_wolne_N'][0] + q['F_podpory_N'][0]:.2f} N przy t = {q['t_s'] * 1e3:.1f} ms")
    L += ["", "Przypadki błędne:"]
    for k, v in res["bledne"].items():
        L.append(f"  {k:4s} {v['status']:12s} {v.get('warstwa', ''):4s} {','.join(v.get('kody', []))}  pliki: {','.join(v['pliki_wyjscia']) or '—'}")
    L += ["", "X1a znacznik 0 (przesunięcie 2 ms) → ocena K2; X1b brak znacznika;", "X2a tabela bez węzła; X2b karta bez węzła → CCX → R1;",
          "X3 rama PLAT-lokalna; X4 amplitudy +0,5 ms → CCX → R1;", "X5 siatka 3 ms (impuls); X6 siatka do 20 ms; X7 inna siatka jednego wiersza", "",
          "TECH V3; statyka w krokach (przekazanie obciążenia), dynamika: K13"]
    x.text(-0.05, 0.98, "\n".join(L), va="top", fontsize=8, family="monospace")
    fig.tight_layout()
    fig.savefig(out / "K12_2_przebieg.png", dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    print(run(Path(a.runs)))


if __name__ == "__main__":
    main()
