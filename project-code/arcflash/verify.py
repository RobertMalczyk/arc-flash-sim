"""Verification Framework (K02.3, T50): bramka werdyktu z niezależnym bilansem energii.

Bramka nie ufa bilansowi ani statusowi zgłoszonemu przez solver. Kolejność: dane obowiązkowe → kod wyjścia → regresja → bilans.
Każdy werdykt inny niż PASS ma kod przyczyny (K02.5, T18): E_BRAK_DANYCH, E_SOLVER, E_PRZEBIEG, E_REGRESJA, E_BILANS.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from .manifest import sha256_file
from .power import energy_J, load_power_csv

LIMIT_BILANSU = 0.02
WYNIKI_REQ = ("p0_Pa", "p_k_Pa", "V_m3", "gamma", "kod_wyjscia")


def _trapz(t: list[float], q: list[float]) -> float:
    return sum(0.5 * (q[i] + q[i + 1]) * (t[i + 1] - t[i]) for i in range(len(t) - 1))


def boundary_energy(path: Path) -> dict:
    """Σ ∫q dt dla każdej kolumny wymiany (W; dodatnie = energia wychodzi z gazu)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    t = [float(r["t_s"]) for r in rows]
    cols = [c for c in rows[0] if c != "t_s"] if rows else []
    per = {c: _trapz(t, [float(r[c]) for r in rows]) for c in cols}
    return {"kolumny": per, "suma_J": sum(per.values())}


def regression_state(path: Path) -> tuple[str, str]:
    txt = path.read_text(encoding="utf-8", errors="replace")
    tail = [l for l in txt.splitlines() if l.strip()][-1:] or [""]
    if re.search(r"\b\d+ (failed|error|errors)\b", txt):
        return "FAIL", f"regresja z błędami: {tail[0].strip()}"
    if not re.search(r"\b\d+ passed\b", tail[0]):
        return "BLOCKED", "regresja niepełna: brak podsumowania 'N passed'"
    return "OK", tail[0].strip()


def verdict(test: str, run_dir: Path, power_csv: Path, regression: Path | None, evidence: list[Path],
            limit: float = LIMIT_BILANSU, t_window: tuple[float, float] = (0.0, 0.1), karta: Path | None = None,
            serie: Path | None = None, stalosc_tol: dict | None = None) -> dict:
    """Werdykt T50; z kartą i serią 0D dodatkowo T08 (bilans masy i energii w każdym zapisanym czasie, K04.2)."""
    run_dir = Path(run_dir)
    v = {"test": test, "run_id": run_dir.name, "limit": limit,
         "dowod": {"regresja": str(regression) if regression else None, "pliki": [str(p) for p in evidence]},
         "status": None, "kod": None, "powod": ""}

    # 1. dane obowiązkowe
    missing = []
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8")) if (run_dir / "run.json").exists() else None
    if meta is None:
        missing.append("run.json")
    w = json.loads((run_dir / "wyniki.json").read_text(encoding="utf-8")) if (run_dir / "wyniki.json").exists() else None
    if w is None:
        missing.append("wyniki.json")
    elif w.get("kod_wyjscia") not in (None, 0):
        # K04.2: proces solvera, który padł, nie zapisze stanu końcowego — to FAIL po starcie, nie brak danych (s. 9)
        v.update(status="FAIL", kod="E_SOLVER", powod=f"awaria solvera: kod wyjścia {w['kod_wyjscia']}")
        return v
    else:
        missing += [f"wyniki.{k}" for k in WYNIKI_REQ if w.get(k) is None]
    if not Path(power_csv).exists():
        missing.append(f"plik mocy {power_csv}")
    elif meta is not None:
        rec = {k: s for k, s in meta.get("pliki", {}).items() if k.endswith(Path(power_csv).name)}
        if not rec or sha256_file(power_csv) not in rec.values():
            missing.append("plik mocy niezgodny z run.json")
    if regression is None or not Path(regression).exists():
        missing.append("plik regresji")
    missing += [f"dowód {p}" for p in evidence if not Path(p).exists()]
    v["dowod"]["skroty"] = {str(p): sha256_file(p) for p in evidence if Path(p).exists()}
    if missing:
        v.update(status="BLOCKED", kod="E_BRAK_DANYCH", powod="brak danych obowiązkowych: " + ", ".join(missing),
                 odblokowanie="dostarczyć brakujące dane i powtórzyć werdykt")
        return v

    # 2. awaria solvera
    if w["kod_wyjscia"] != 0:
        v.update(status="FAIL", kod="E_SOLVER", powod=f"awaria solvera: kod wyjścia {w['kod_wyjscia']}")
        return v

    # 2b. przebieg ukończony i nienaruszony (bramka T34)
    from .runmgr import RunManager
    rv = RunManager(run_dir.parent).verify(run_dir.name)
    if not rv["ok"]:
        v.update(status="BLOCKED", kod="E_PRZEBIEG", powod="przebieg nieukończony lub naruszony: " + "; ".join(rv["problemy"]),
                 odblokowanie="ponowić przebieg (nowy run_id z rodzicem)")
        return v

    # 3. regresja
    st, why = regression_state(Path(regression))
    v["regresja"] = why
    if st != "OK":
        v.update(status=st, kod="E_REGRESJA", powod=why)
        if st == "BLOCKED":
            v["odblokowanie"] = "uruchomić pełną regresję i dołączyć jej wynik"
        return v

    # 4. niezależny bilans
    t, p = load_power_csv(Path(power_csv))
    E_in = energy_J(t, p, *t_window)
    dU = (w["p_k_Pa"] - w["p0_Pa"]) * w["V_m3"] / (w["gamma"] - 1.0)
    bnd = boundary_energy(run_dir / "wymiany.csv") if (run_dir / "wymiany.csv").exists() else {"kolumny": {}, "suma_J": 0.0}
    r = E_in - dU - bnd["suma_J"]
    e = abs(r) / E_in if E_in > 0 else None          # zerowa skala → test stałości stanu (T08)
    v["bilans"] = {"E_wej_J": E_in, "dU_J": dU, "E_granice_J": bnd["suma_J"], "wymiany": bnd["kolumny"],
                   "reszta_J": r, "blad_wzgl": e, "bilans_zgloszony_przez_solver": w.get("bilans_zgloszony")}
    if e is not None:
        v.update(status="PASS" if e <= limit else "FAIL", kod=None if e <= limit else "E_BILANS",
                 powod=f"bilans {e:.2%} {'≤' if e <= limit else '>'} limit {limit:.0%}")
        if e > limit:
            return v
    elif karta is None or serie is None:
        v.update(status="BLOCKED", kod="E_BRAK_DANYCH", powod="zerowa energia wejścia: test stałości wymaga karty i serii",
                 odblokowanie="podać kartę i serię stanu")
        return v

    # 5. T08: bilans przez cały bieg (K04.2)
    if karta is not None and serie is not None:
        b = bilans_przebiegu(Path(serie), Path(power_csv), Path(karta), run_dir / "wymiany.csv", t_window, stalosc_tol=stalosc_tol)
        v["bilans_przebiegu"] = b
        v.update(status=b["status"], kod=b["kod"], powod=(v["powod"] + "; " if v["powod"] else "") + b["powod"])
    return v


LIMIT_MASY = 0.005


def bilans_przebiegu(serie_csv: Path, power_csv: Path, karta: Path, wymiany_csv: Path | None, t_window=(0.0, 0.1),
                     limit_m: float = LIMIT_MASY, limit_e: float = LIMIT_BILANSU, stalosc_tol: dict | None = None) -> dict:
    """T08 (s. 9): w każdym zapisanym czasie Rₘ = Δm − ∫(ṁ_in − ṁ_out)dt, Rₑ = ΔE − ∫(Q̇gaz − Q̇ścian)dt (V1: bez portów i klapy).
    Niezależnie od M08/M09: m = pV/(RT) i E = pV/(γ−1) z serii p, T; Q̇gaz = kₚ·P z surowego P(t) i karty; Q̇ścian z wymiany.csv.
    Zerowa skala energii → test stałości stanu (|p − p₀|, |T − T₀| w tolerancjach wywołującego)."""
    d = json.loads(Path(karta).read_text(encoding="utf-8"))
    fl, dm = d["fluid"], d["dimensions_m"]
    V, g, R, kp = dm["x"] * dm["y"] * dm["z"], fl["gamma"], fl["R_J_kgK"], d["source"]["kp"]
    rows = [l for l in Path(serie_csv).read_text(encoding="utf-8").splitlines() if l and not l.startswith("#")]
    head = rows[0].split(",")
    col = {h: [float(r.split(",")[i]) for r in rows[1:]] for i, h in enumerate(head)}
    t, p, T = col["t_s"], col["p_abs_Pa"], col["T_K"]
    tP, P = load_power_csv(Path(power_csv))
    qs = {"t": [0.0], "q": [0.0]}
    if wymiany_csv is not None and Path(wymiany_csv).exists():
        with open(wymiany_csv, newline="", encoding="utf-8") as f:
            wr = list(csv.DictReader(f))
        if wr and "sciany_W" in wr[0]:
            qs = {"t": [float(r["t_s"]) for r in wr], "q": [float(r["sciany_W"]) for r in wr]}
    m = [pi * V / (R * Ti) for pi, Ti in zip(p, T)]
    E = [pi * V / (g - 1.0) for pi in p]
    m0, E0 = m[0], E[0]
    Q_in = [kp * energy_J(tP, P, t[0], ti) for ti in t]
    Q_sc = [_calka_do(qs["t"], qs["q"], ti) for ti in t]
    E_skala = max(Q_in[-1], sum(abs(x) for x in [Q_sc[-1]]))
    rm = [abs(mi - m0) / m0 for mi in m]                       # V1: masa przetransportowana = 0
    Re = [(Ei - E0) - (qi - si) for Ei, qi, si in zip(E, Q_in, Q_sc)]
    out = {"n_chwil": len(t), "t_s": [t[0], t[-1]], "m0_kg": m0, "E_skala_J": E_skala, "max_rm": max(rm),
           "t_max_rm_s": t[rm.index(max(rm))], "limit_m": limit_m, "limit_e": limit_e,
           "zrodla_niezalezne": "m, E z serii p, T; Q̇gaz = kₚ·P z surowego P(t) i karty; Q̇ścian z wymiany.csv"}
    if E_skala > 0:
        re = [abs(x) / E_skala for x in Re]
        out.update(max_re=max(re), t_max_re_s=t[re.index(max(re))], tryb="wymuszony")
        if out["max_rm"] > limit_m:
            return out | {"status": "FAIL", "kod": "E_BILANS_MASY", "powod": f"T08 rₘ max {out['max_rm']:.3%} > {limit_m:.1%} (t = {out['t_max_rm_s']} s)"}
        if out["max_re"] > limit_e:
            return out | {"status": "FAIL", "kod": "E_BILANS", "powod": f"T08 rₑ max {out['max_re']:.3%} > {limit_e:.0%} (t = {out['t_max_re_s']} s)"}
        return out | {"status": "PASS", "kod": None, "powod": f"T08 rₘ max {out['max_rm']:.2e}, rₑ max {out['max_re']:.2e} w {len(t)} chwilach"}
    tol = stalosc_tol or {}
    if "p_Pa" not in tol or "T_K" not in tol:
        return out | {"status": "BLOCKED", "kod": "E_BRAK_DANYCH", "powod": "zerowa skala: brak tolerancji testu stałości",
                      "odblokowanie": "podać stalosc_tol {p_Pa, T_K}"}
    dp, dT = max(abs(x - p[0]) for x in p), max(abs(x - T[0]) for x in T)
    out.update(tryb="stalosc", max_dp_Pa=dp, max_dT_K=dT, tol=tol)
    if out["max_rm"] > limit_m:
        return out | {"status": "FAIL", "kod": "E_BILANS_MASY", "powod": f"stałość: rₘ max {out['max_rm']:.3%} > {limit_m:.1%}"}
    if dp > tol["p_Pa"] or dT > tol["T_K"]:
        return out | {"status": "FAIL", "kod": "E_STALOSC", "powod": f"stan bez źródła nie jest stały: |Δp| {dp:.3g} Pa, |ΔT| {dT:.3g} K"}
    return out | {"status": "PASS", "kod": None, "powod": f"stałość: |Δp| ≤ {dp:.2e} Pa, |ΔT| ≤ {dT:.2e} K, rₘ {out['max_rm']:.1e}"}


def _calka_do(t: list[float], q: list[float], tk: float) -> float:
    """∫q dt od t[0] do tk (trapezy, interpolacja liniowa); poza danymi q = 0 tylko gdy cała seria jest zerowa."""
    if all(x == 0 for x in q):
        return 0.0
    if tk > t[-1] or tk < t[0]:
        raise ValueError(f"wymiany: chwila {tk} s poza danymi [{t[0]}, {t[-1]}] s")
    tt = [x for x in t if x < tk] + [tk]
    qq = [q[i] for i in range(len(tt) - 1)] + [_interp(t, q, tk)]
    return _trapz(tt, qq)


def _interp(t, q, x):
    for i in range(len(t) - 1):
        if t[i] <= x <= t[i + 1]:
            return q[i] + (q[i + 1] - q[i]) * (x - t[i]) / (t[i + 1] - t[i])
    return q[-1]


def _czytaj_csv(path: Path) -> tuple[dict, dict]:
    """CSV z opcjonalnym komentarzem '# k=v;…' w pierwszej linii; kolumny liczbowe jako listy float, pozostałe jako tekst."""
    lines = [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    meta = dict(kv.split("=", 1) for kv in lines[0].lstrip("# ").split(";")) if lines[0].startswith("#") else {}
    body = lines[1:] if meta else lines
    head = body[0].split(",")
    rows = [l.split(",") for l in body[1:]]
    col = {}
    for i, h in enumerate(head):
        try:
            col[h] = [float(r[i]) for r in rows]
        except ValueError:
            col[h] = [r[i] for r in rows]
    return meta, col


def _kum(t: list[float], q: list[float]) -> list[float]:
    out = [0.0]
    for i in range(len(t) - 1):
        out.append(out[-1] + 0.5 * (q[i] + q[i + 1]) * (t[i + 1] - t[i]))
    return out


def bilans_komor(serie: dict[str, Path], ksiegi: list[Path], karta: Path, limit_m: float = LIMIT_MASY,
                 limit_e: float = LIMIT_BILANSU, stalosc_tol: dict | None = None) -> dict:
    """T08 dla sieci komór z portami wewnętrznymi (K04.3, s. 9) w każdym zapisanym czasie, niezależnie od M09/M12:
    m_i = p_i·V_i/(R·T_i), E_i = p_i·V_i/(γ−1) z serii; ∫ṁ dt i ∫Ḣ dt z księgi portu (trapezy); port wewnętrzny: −ṁ dla a, +ṁ dla b.
    Skale: masa max(m₀, ∫|ṁ|dt), energia Σ∫|Ḣ|dt (ciepło zewnętrzne 0). Domena: wkłady portów wewnętrznych sumują się do zera.
    serie: id regionu ('komora_<n>', n = pozycja w karcie) → CSV średnich.
    Brak jakiejkolwiek wymiany (∫|ṁ| = ∫|Ḣ| = 0 we wszystkich portach) → test stałości stanu (K09.1, s. 9): |p − p₀| ≤ tol p_Pa,
    |T − T₀| ≤ tol T_K, rₘ = |m − m₀|/m₀ ≤ limit_m w każdej chwili; bez stalosc_tol → BLOCKED."""
    d = json.loads(Path(karta).read_text(encoding="utf-8"))
    g, R = float(d["gamma"]), float(d["R_J_kgK"])
    V = {f"komora_{i + 1}": float(v) for i, v in enumerate(d["volumes_m3"])}
    out = {"limit_m": limit_m, "limit_e": limit_e, "regiony": {}, "porty": {},
           "zrodla_niezalezne": "m, E z serii p, T i objętości z karty; ∫ṁ, ∫Ḣ z księgi portu (trapezy)"}
    S = {}
    for rid, p in serie.items():
        meta, c = _czytaj_csv(p)
        S[rid] = {"t": c["t_s"], "m": [pi * V[rid] / (R * Ti) for pi, Ti in zip(c["p_abs_Pa"], c["T_K"])],
                  "E": [pi * V[rid] / (g - 1.0) for pi in c["p_abs_Pa"]], "p": c["p_abs_Pa"], "T": c["T_K"], "meta": meta}
    t = next(iter(S.values()))["t"]
    P = {}
    for k in ksiegi:
        meta, c = _czytaj_csv(k)
        pid = meta.get("port")
        if pid in P:
            return out | {"status": "FAIL", "kod": "E_PORT_DUPLIKAT", "powod": f"port {pid} w księdze więcej niż raz — podwójny strumień"}
        if meta.get("a") not in S or meta.get("b") not in S or meta.get("a") == meta.get("b"):
            return out | {"status": "FAIL", "kod": "E_PORT", "powod": f"port {pid}: końce {meta.get('a')}→{meta.get('b')} poza komorami {sorted(S)}"}
        if len(c["t_s"]) != len(t) or max(abs(x - y) for x, y in zip(c["t_s"], t)) > 1e-12:
            return out | {"status": "BLOCKED", "kod": "E_BRAK_DANYCH", "powod": f"księga {pid}: inne chwile niż serie komór",
                          "odblokowanie": "księga w chwilach wyjścia serii"}
        P[pid] = {"a": meta["a"], "b": meta["b"], "M": _kum(t, c["mdot_kg_s"]), "H": _kum(t, c["Hdot_W"]),
                  "M_abs": _kum(t, [abs(x) for x in c["mdot_kg_s"]]), "H_abs": _kum(t, [abs(x) for x in c["Hdot_W"]]),
                  "prawo": f"{meta.get('prawo')} v{meta.get('wersja')}"}
        out["porty"][pid] = {"a": meta["a"], "b": meta["b"], "M_kg": P[pid]["M"][-1], "H_J": P[pid]["H"][-1],
                             "M_abs_kg": P[pid]["M_abs"][-1], "H_abs_J": P[pid]["H_abs"][-1], "prawo": P[pid]["prawo"]}
    J = range(len(t))                       # każda zapisana chwila (T08)
    if P and all(q["M_abs"][-1] == 0.0 and q["H_abs"][-1] == 0.0 for q in P.values()):
        return out | _stalosc_komor(S, J, limit_m, stalosc_tol)
    s = {rid: {pid: (-1.0 if q["a"] == rid else 1.0 if q["b"] == rid else 0.0) for pid, q in P.items()} for rid in S}
    wynik = []
    for rid, x in S.items():
        fm = [sum(s[rid][pid] * P[pid]["M"][j] for pid in P) for j in J]
        fe = [sum(s[rid][pid] * P[pid]["H"][j] for pid in P) for j in J]
        sk_m = max(x["m"][0], sum(P[pid]["M_abs"][-1] for pid in P if s[rid][pid]))
        sk_e = sum(P[pid]["H_abs"][-1] for pid in P if s[rid][pid])
        rm = [abs(x["m"][j] - x["m"][0] - f) / sk_m for j, f in zip(J, fm)]
        re = [abs(x["E"][j] - x["E"][0] - f) / sk_e for j, f in zip(J, fe)] if sk_e > 0 else None
        wynik.append((rid, rm, re))
        out["regiony"][rid] = {"m0_kg": x["m"][0], "skala_m_kg": sk_m, "E_skala_J": sk_e, "max_rm": max(rm),
                               "t_max_rm_s": t[list(J)[rm.index(max(rm))]], "max_re": max(re) if re else None,
                               "t_max_re_s": t[list(J)[re.index(max(re))]] if re else None, "typ": x["meta"].get("typ"),
                               "nosnik": x["meta"].get("nosnik")}
    suma_portow = max(abs(sum(s[rid][pid] * P[pid]["M"][j] for rid in S for pid in P)) for j in J) if P else 0.0
    m_tot = [sum(S[rid]["m"][j] for rid in S) for j in J]
    E_tot = [sum(S[rid]["E"][j] for rid in S) for j in J]
    sk_m = max(m_tot[0], sum(q["M_abs"][-1] for q in P.values()))
    sk_e = sum(q["H_abs"][-1] for q in P.values())
    rm = [abs(m - m_tot[0]) / sk_m for m in m_tot]
    re = [abs(e - E_tot[0]) / sk_e for e in E_tot] if sk_e > 0 else None
    wynik.append(("domena", rm, re))
    out["domena"] = {"m0_kg": m_tot[0], "skala_m_kg": sk_m, "E_skala_J": sk_e, "max_rm": max(rm), "max_re": max(re) if re else None,
                     "suma_portow_wewnetrznych_kg": suma_portow, "n_chwil": len(t)}
    out["n_chwil"] = len(t)
    if any(re is None for _, _, re in wynik):
        return out | {"status": "BLOCKED", "kod": "E_BRAK_DANYCH", "powod": "zerowa skala energii: brak wymiany przez port — test stałości dla sieci nieobsługiwany",
                      "odblokowanie": "przypadek z wymianą przez port"}
    for rid, rm, _ in wynik:
        if max(rm) > limit_m:
            return out | {"status": "FAIL", "kod": "E_BILANS_MASY", "powod": f"T08 {rid}: rₘ max {max(rm):.3%} > {limit_m:.1%}"}
    for rid, _, re in wynik:
        if max(re) > limit_e:
            return out | {"status": "FAIL", "kod": "E_BILANS", "powod": f"T08 {rid}: rₑ max {max(re):.3%} > {limit_e:.0%}"}
    return out | {"status": "PASS", "kod": None,
                  "powod": f"T08 sieć: max rₘ {max(max(r) for _, r, _ in wynik):.2e}, max rₑ {max(max(e) for _, _, e in wynik):.2e} w {len(t)} chwilach"}


def _stalosc_komor(S: dict, J, limit_m: float, tol: dict | None) -> dict:
    """Test stałości sieci bez wymiany przez porty (zerowa skala T08): każda komora i domena w każdej chwili J."""
    t = next(iter(S.values()))["t"]
    if not tol or "p_Pa" not in tol or "T_K" not in tol:
        return {"tryb": "stalosc", "n_chwil": len(t), "status": "BLOCKED", "kod": "E_BRAK_DANYCH",
                "powod": "zerowa skala: brak wymiany przez porty i brak tolerancji testu stałości",
                "odblokowanie": "podać stalosc_tol {p_Pa, T_K}"}
    reg = {}
    for rid, x in S.items():
        reg[rid] = {"m0_kg": x["m"][0], "max_rm": max(abs(x["m"][j] - x["m"][0]) / x["m"][0] for j in J),
                    "max_dp_Pa": max(abs(x["p"][j] - x["p"][0]) for j in J), "max_dT_K": max(abs(x["T"][j] - x["T"][0]) for j in J),
                    "typ": x["meta"].get("typ"), "nosnik": x["meta"].get("nosnik")}
    m_tot = [sum(S[rid]["m"][j] for rid in S) for j in J]
    dom = {"m0_kg": m_tot[0], "max_rm": max(abs(m - m_tot[0]) / m_tot[0] for m in m_tot), "suma_portow_wewnetrznych_kg": 0.0,
           "n_chwil": len(t)}
    out = {"tryb": "stalosc", "tol": dict(tol), "regiony": reg, "domena": dom, "n_chwil": len(t)}
    for rid, v in list(reg.items()) + [("domena", dom)]:
        if v["max_rm"] > limit_m:
            return out | {"status": "FAIL", "kod": "E_BILANS_MASY", "powod": f"stałość {rid}: rₘ max {v['max_rm']:.3%} > {limit_m:.1%}"}
    for rid, v in reg.items():
        if v["max_dp_Pa"] > tol["p_Pa"] or v["max_dT_K"] > tol["T_K"]:
            return out | {"status": "FAIL", "kod": "E_STALOSC",
                          "powod": f"stałość {rid}: stan bez wymiany nie jest stały: |Δp| {v['max_dp_Pa']:.3g} Pa, |ΔT| {v['max_dT_K']:.3g} K"}
    return out | {"status": "PASS", "kod": None,
                  "powod": f"T08 stałość (port bez wymiany): max |Δp| {max(v['max_dp_Pa'] for v in reg.values()):.2e} Pa, "
                           f"max |ΔT| {max(v['max_dT_K'] for v in reg.values()):.2e} K, rₘ {dom['max_rm']:.1e} w {len(t)} chwilach"}


# ---------- K05.1 (T41): niezależna suma źródła CFD po imporcie i bilans energii z pól ----------
# Niezależne od M08/M10: własne parsery fvOptions, cellZones i pól; kₚ i P(t) z surowej karty i power.csv.
LIMIT_ZRODLA = 0.005    # Katalog T41: błąd całki mocy i energii ≤0,5%


def _bez_komentarzy(s: str) -> str:
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.S)
    return re.sub(r"//[^\n]*", "", s)


def czytaj_fvoptions(path: Path) -> dict:
    """Jedno źródło scalarSemiImplicitSource: tryb objętości, strefa, okno czasu i tablica explicit (t, wartość) dla pola."""
    s = _bez_komentarzy(Path(path).read_text(encoding="utf-8"))
    g = lambda k: (re.search(rf"\b{k}\s+([^;\s]+)\s*;", s) or [None, None])[1]
    m = re.search(r"\bsources\s*\{\s*(\w+)\s*\{(.*?)\}\s*\}", s, re.S)
    if g("type") != "scalarSemiImplicitSource" or not m:
        raise ValueError(f"{path}: oczekiwano jednego scalarSemiImplicitSource z blokiem sources")
    pole, blok = m.group(1), m.group(2)
    tm = re.search(r"explicit\s+table\s*\((.*)\)\s*;", blok, re.S)
    if tm:
        tab = [(float(a), float(b)) for a, b in re.findall(r"\(\s*([^\s()]+)\s+([^\s()]+)\s*\)", tm.group(1))]
    else:
        cm = re.search(r"explicit\s+(?:constant\s+)?([^;\s]+)\s*;", blok)
        if not cm:
            raise ValueError(f"{path}: brak explicit dla pola {pole}")
        tab = [(float("-inf"), float(cm.group(1))), (float("inf"), float(cm.group(1)))]
    return {"pole": pole, "volumeMode": g("volumeMode"), "selectionMode": g("selectionMode"), "cellZone": g("cellZone"),
            "timeStart": float(g("timeStart")) if g("timeStart") else None, "duration": float(g("duration")) if g("duration") else None,
            "tablica": tab}


def _strefy_niezal(path: Path) -> dict:
    s = _bez_komentarzy(Path(path).read_text(encoding="utf-8"))
    s = s[s.index("}", s.index("FoamFile")) + 1:]
    out = {}
    for m in re.finditer(r"(\w+)\s*\{[^{}]*?cellLabels\s+List<label>\s*(\d+)\s*(?:\{\s*(\d+)\s*\}|\(([^)]*)\))", s, re.S):
        n = int(m.group(2))
        v = [int(m.group(3))] * n if m.group(3) is not None else [int(x) for x in m.group(4).split()]
        if len(v) != n:
            raise ValueError(f"{path}: strefa {m.group(1)}: {len(v)} etykiet zamiast {n}")
        out[m.group(1)] = v
    return out


def _pole(path: Path, n: int, wektor: bool = False):
    import numpy as np
    s = Path(path).read_text(encoding="utf-8")
    if wektor:
        m = re.search(r"internalField\s+uniform\s+\(([^)]*)\)\s*;", s)
        if m:
            return np.tile(np.array(m.group(1).split(), float), (n, 1))
        m = re.search(r"internalField\s+nonuniform\s+List<vector>\s*(\d+)\s*\((.*?)\n\)\s*;", s, re.S)
        v = np.array(re.findall(r"\(\s*([^\s()]+)\s+([^\s()]+)\s+([^\s()]+)\s*\)", m.group(2)), float) if m else None
    else:
        m = re.search(r"internalField\s+uniform\s+([^;\s]+)\s*;", s)
        if m:
            return np.full(n, float(m.group(1)))
        m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\((.*?)\)\s*;", s, re.S)
        v = np.array(m.group(2).split(), float) if m else None
    if v is None or len(v) != n:
        raise ValueError(f"{path}: pole o {None if v is None else len(v)} wartościach zamiast {n}")
    return v


def _objetosci(case: Path):
    import numpy as np
    s = Path(case, "0", "V").read_text(encoding="utf-8")
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\((.*?)\)\s*;", s, re.S)
    v = np.array(m.group(2).split(), float)
    if v.size != int(m.group(1)):
        raise ValueError(f"{case}/0/V: {v.size} wartości zamiast {m.group(1)}")
    return v


def suma_zrodla(case: Path, power_csv: Path, kp: float, limit: float = LIMIT_ZRODLA) -> dict:
    """Σ q̇ᵥΔV po imporcie z plików przypadku (fvOptions, cellZones, V) w chwilach tablicy; tryb `absolute` jak w OpenFOAM
    (wartość = moc całkowita strefy). Wzorzec: kₚ·P(t) z surowego power.csv. FAIL → kod E_MOC."""
    import numpy as np
    case = Path(case)
    fo = czytaj_fvoptions(case / "constant" / "fvOptions")
    V = _objetosci(case)
    strefy = _strefy_niezal(case / "constant" / "polyMesh" / "cellZones")
    kom = strefy.get(fo["cellZone"], [])
    V_s = float(np.sum(V[kom])) if kom else 0.0
    t_p, P = load_power_csv(power_csv)
    t_p, P = np.asarray(t_p, float), np.asarray(P, float)
    tab = [(t, q) for t, q in fo["tablica"] if np.isfinite(t)] or [(float(t_p[0]), fo["tablica"][0][1]), (float(t_p[-1]), fo["tablica"][0][1])]
    t = np.array([a for a, _ in tab])
    q = np.array([b for _, b in tab])
    if fo["volumeMode"] == "specific":
        P_cfd = q * V_s
    elif fo["volumeMode"] == "absolute":
        P_cfd = q.copy() if V_s > 0 else np.zeros_like(q)
    else:
        raise ValueError(f"fvOptions: nieznany volumeMode {fo['volumeMode']!r}")
    Q_ref = kp * np.interp(t, t_p, P)
    e_P = float(np.max(np.abs(P_cfd - Q_ref)) / np.max(np.abs(Q_ref)))
    E_cfd = float(np.sum(0.5 * (P_cfd[1:] + P_cfd[:-1]) * np.diff(t)))
    E_ref = kp * float(np.sum(0.5 * (P[1:] + P[:-1]) * np.diff(t_p)))
    e_E = abs(E_cfd - E_ref) / abs(E_ref)
    ok = e_P <= limit and e_E <= limit and len(kom) > 0
    return {"status": "PASS" if ok else "FAIL", "kod": None if ok else "E_MOC", "limit": limit, "e_P": e_P, "e_E": e_E,
            "P_cfd_W": P_cfd.tolist(), "t_s": t.tolist(), "Q_ref_W": Q_ref.tolist(), "E_cfd_J": E_cfd, "E_ref_J": E_ref,
            "strefa": fo["cellZone"], "n_komorek": len(kom), "V_strefy_m3": V_s, "volumeMode": fo["volumeMode"], "pole": fo["pole"],
            "okno_zrodla_s": [fo["timeStart"], None if fo["timeStart"] is None else fo["timeStart"] + fo["duration"]],
            "zrodla": "fvOptions + cellZones + 0/V (parsery verify) ; kₚ z karty, P(t) z power.csv"}


def calka_karty(t_p, P, t: float, kp: float) -> float:
    """kₚ∫₀ᵗ P dt (trapezy po węzłach karty), P = 0 poza oknem karty [t_p[0], t_p[-1]] (jak bilans_cfd.q_in).
    K06.6: dla t ≤ t_p[-1] rachunek bitowo jak przed poprawką; dla t > t_p[-1] całka kończy się na t_p[-1]
    (wcześniej np.interp trzymał ostatnią wartość P za oknem)."""
    import numpy as np
    t_p, P = np.asarray(t_p, float), np.asarray(P, float)
    tc = float(t)
    if tc > t_p[-1]:
        tc = float(t_p[-1])
    tt = np.concatenate([t_p[t_p < tc], [tc]])
    PP = np.interp(tt, t_p, P)
    return kp * float(np.sum(0.5 * (PP[1:] + PP[:-1]) * np.diff(tt)))


def energia_pol(case: Path, gamma: float, R: float, power_csv: Path, kp: float, chwile: list[str],
                limit_e: float = LIMIT_ZRODLA, limit_m: float = 0.005) -> dict:
    """ΔE gazu z pól w chwilach zapisu: E = Σ[p V/(γ−1) + ½ρ|U|²V], ρ = p/(RT); wzorzec kₚ∫₀ᵗP dt (ściany adiabatyczne, zamknięte).
    Masa Σ ρV stała. FAIL → E_BILANS (energia) lub E_BILANS_MASY."""
    import numpy as np
    case = Path(case)
    V = _objetosci(case)
    n = V.size
    t_p, P = load_power_csv(power_csv)
    t_p, P = np.asarray(t_p, float), np.asarray(P, float)

    def stan(d: Path):
        p, T, U = _pole(d / "p", n), _pole(d / "T", n), _pole(d / "U", n, wektor=True)
        rho = p / (R * T)
        return float(np.sum(p * V) / (gamma - 1.0)), float(np.sum(0.5 * rho * np.sum(U * U, axis=1) * V)), float(np.sum(rho * V))

    Ei0, Ek0, m0 = stan(case / "0")
    wiersze = []
    for c in chwile:
        tc = float(c)
        Ei, Ek, m = stan(case / c)
        dE_ref = calka_karty(t_p, P, tc, kp)
        dE = (Ei + Ek) - (Ei0 + Ek0)
        wiersze.append({"t_s": tc, "dE_J": dE, "dE_wewn_J": Ei - Ei0, "E_kin_J": Ek, "dE_ref_J": dE_ref,
                        "e": abs(dE - dE_ref) / abs(dE_ref), "r_m": abs(m - m0) / m0, "dp_sr_Pa": (gamma - 1.0) * (Ei - Ei0) / float(np.sum(V))})
    e = max(w["e"] for w in wiersze) if wiersze else float("inf")
    rm = max(w["r_m"] for w in wiersze) if wiersze else float("inf")
    kod = None if (e <= limit_e and rm <= limit_m) else ("E_BILANS_MASY" if rm > limit_m else "E_BILANS")
    return {"status": "PASS" if kod is None else "FAIL", "kod": kod, "limit_e": limit_e, "limit_m": limit_m, "e_max": e, "r_m_max": rm,
            "chwile": wiersze, "m0_kg": m0, "E0_J": Ei0 + Ek0, "V_domeny_m3": float(np.sum(V)),
            "metoda": "E = Σ[pV/(γ−1) + ½ρ|U|²V], ρ = p/(RT) z pól na dysku; γ, R z karty"}
