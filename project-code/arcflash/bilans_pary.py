"""K09.2 — ocena transportu przez parę ścian portu w CFD (T43 V2), bilansu dwóch komór (T08 CFD) i stanu końcowego (T31 CFD).

Niezależnie od M10/M12: serie solvera co krok z archiwum `postProcessing.tar.gz` (masa i ∫p strefy, ∫ρK, Σφ i ΣφT, ΣφK płatu),
stan początkowy z pól 0/ i karty (R, γ), księga portu M12 (ṁ, Ḣ w przyjętych odcinkach). Całki strumieni: prostokąty z wartości na
końcu kroku solvera (zmiana masy w kroku Eulera niejawnego wynika ze strumienia na końcu kroku); φ > 0 = wypływ z komory płatu.
Kody: E_BRAK_DANYCH, E_CIAGLOSC (BLOCKED); E_ROZNICA_STRON, E_KSIEGA_STRUMIEN, E_ZAMKNIETY, E_BILANS_MASY, E_BILANS, E_STALOSC (FAIL).
Kryteria: raporty/K09_2_specyfikacja.md.
"""
from __future__ import annotations

import io
import re
import tarfile
from pathlib import Path

import numpy as np

LIMIT_M = 0.005
LIMIT_E = 0.02
LIMIT_T43 = 0.005
P_CZASU = 6


class BilansParyError(ValueError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


def serie(case: Path) -> dict:
    """Serie obiektów funkcyjnych z archiwum: obiekt → {t, kolumny, v (n × k), odcinki (chwile startu)}. Wiersze w kolejności odcinków."""
    f = Path(case) / "postProcessing.tar.gz"
    if not f.exists():
        raise BilansParyError("E_BRAK_DANYCH", f"brak {f.name}")
    surowe: dict[str, list] = {}
    with tarfile.open(f, "r:gz") as tf:
        for m in tf.getmembers():
            cz = m.name.split("/")
            if not m.isfile() or len(cz) != 4 or cz[0] != "postProcessing" or not cz[3].endswith(".dat"):
                continue
            surowe.setdefault(cz[1], []).append((float(cz[2]), cz[2], tf.extractfile(m).read().decode("utf-8")))
    out = {}
    for obj, lst in surowe.items():
        lst.sort(key=lambda x: x[0])
        kol, wiersze = None, []
        for _, _, txt in lst:
            for ln in txt.splitlines():
                if ln.startswith("# Time"):
                    k = [x.strip() for x in ln[1:].split("\t") if x.strip()][1:]
                    if kol is not None and k != kol:
                        raise BilansParyError("E_BRAK_DANYCH", f"{obj}: różne kolumny w odcinkach")
                    kol = k
                elif ln.strip() and not ln.startswith("#"):
                    wiersze.append([float(x) for x in ln.split()])
        v = np.array(wiersze, float)
        out[obj] = {"t": v[:, 0], "kolumny": kol, "v": v[:, 1:], "odcinki": [x[1] for x in lst]}
    return out


def ciaglosc(t: np.ndarray, dt: float, n_krokow: int, nazwa: str) -> None:
    """Kolejne kroki solvera co Δt od Δt do n·Δt (tolerancja zapisu timePrecision), bez luk i powtórzeń przez restarty."""
    if t.size != n_krokow:
        raise BilansParyError("E_CIAGLOSC", f"{nazwa}: {t.size} kroków w serii, oczekiwano {n_krokow}")
    ref = dt * np.arange(1, n_krokow + 1)
    tol = 0.5 * 10.0 ** (1 - P_CZASU) * ref + 1e-15
    bad = np.nonzero(np.abs(t - ref) > tol)[0]
    if bad.size:
        j = int(bad[0])
        raise BilansParyError("E_CIAGLOSC", f"{nazwa}: krok {j + 1}: t = {t[j]!r}, oczekiwano {ref[j]!r}")


def kolumna(s: dict, obj: str, nazwa: str) -> np.ndarray:
    if obj not in s:
        raise BilansParyError("E_BRAK_DANYCH", f"brak serii {obj}")
    k = s[obj]["kolumny"]
    if nazwa not in k:
        raise BilansParyError("E_BRAK_DANYCH", f"{obj}: brak kolumny {nazwa} ({k})")
    return s[obj]["v"][:, k.index(nazwa)]


def przygotuj(case: Path, ksiega: dict, dt: float, komory: list[str], platy: dict[str, str]) -> dict:
    """Serie co krok + kontrola ciągłości wszystkich obiektów; indeksy kroków przyjętych chwil księgi."""
    s = serie(case)
    t_do = np.asarray(ksiega["t_do_s"], float)
    n = int(round(t_do[-1] / dt))
    for obj in s:
        ciaglosc(s[obj]["t"], dt, n, obj)
    t = s[komory[0]]["t"]
    idx = np.array([int(np.argmin(np.abs(t - x))) for x in t_do])
    if np.any(np.abs(t[idx] - t_do) > 0.5 * 10.0 ** (1 - P_CZASU) * t_do + 1e-15):
        raise BilansParyError("E_CIAGLOSC", "chwile przyjęte księgi bez kroku w seriach")
    return {"s": s, "t": t, "idx": idx, "t_do": t_do, "dt": dt, "komory": komory, "platy": platy}


def t43(pr: dict, ksiega: dict, a: str, b: str, limit: float = LIMIT_T43) -> dict:
    """M1: |Σφ_aΔt + Σφ_bΔt| / Σ|ṁ|Δt_c; M2: |Σφ_aΔt − Σṁ·Δt_c|, |Σφ_bΔt + Σṁ·Δt_c| na tej samej skali — w każdej przyjętej chwili."""
    s, dt, idx = pr["s"], pr["dt"], pr["idx"]
    pa, pb = pr["platy"][a], pr["platy"][b]
    Ca = np.cumsum(kolumna(s, pa, "sum(phi)")) * dt
    Cb = np.cumsum(kolumna(s, pb, "sum(phi)")) * dt
    m = np.asarray(ksiega["mdot_kg_s"], float)
    dtc = np.asarray(ksiega["t_do_s"], float) - np.asarray(ksiega["t_od_s"], float)
    M = np.cumsum(np.abs(m) * dtc)
    Ms = np.cumsum(m * dtc)
    if M[-1] == 0.0:
        return {"status": "N/D", "powod": "brak wymiany (port zamknięty) — ocena M4"}
    j = np.nonzero(M > 0)[0]
    m1 = np.abs(Ca[idx] + Cb[idx])[j] / M[j]
    m2a = np.abs(Ca[idx] - Ms)[j] / M[j]
    m2b = np.abs(Cb[idx] + Ms)[j] / M[j]
    out = {"n_chwil": int(j.size), "max_M1": float(m1.max()), "t_max_M1_s": float(pr["t_do"][j][np.argmax(m1)]),
           "max_M2_a": float(m2a.max()), "max_M2_b": float(m2b.max()), "M_przetransportowana_kg": float(M[-1]),
           "Sigma_phi_a_kg": float(Ca[idx][-1]), "Sigma_phi_b_kg": float(Cb[idx][-1]), "Sigma_mdot_kg": float(Ms[-1]),
           "M1_koncowe": float(m1[-1]), "limit": limit, "calka": "prostokąty z wartości na końcu kroku solvera"}
    if not out["max_M1"] <= limit:
        return out | {"status": "FAIL", "kod": "E_ROZNICA_STRON"}
    if not max(out["max_M2_a"], out["max_M2_b"]) <= limit:
        return out | {"status": "FAIL", "kod": "E_KSIEGA_STRUMIEN"}
    return out | {"status": "PASS"}


def zamkniety(pr: dict, ksiega: dict, a: str, b: str) -> dict:
    """M4: Σφ = 0 dokładnie na obu płatach w każdym kroku i ṁ = Ḣ = 0 w każdym odcinku księgi."""
    s = pr["s"]
    fa, fb = kolumna(s, pr["platy"][a], "sum(phi)"), kolumna(s, pr["platy"][b], "sum(phi)")
    nz = int(np.count_nonzero(fa) + np.count_nonzero(fb))
    km = int(np.count_nonzero(np.asarray(ksiega["mdot_kg_s"], float)) + np.count_nonzero(np.asarray(ksiega["Hdot_W"], float)))
    out = {"n_krokow": int(fa.size), "kroki_phi_niezerowe": nz, "odcinki_ksiegi_niezerowe": km, "max_abs_phi": float(max(np.abs(fa).max(), np.abs(fb).max()))}
    return out | ({"status": "PASS"} if nz == 0 and km == 0 else {"status": "FAIL", "kod": "E_ZAMKNIETY"})


def stan_poczatkowy(V: np.ndarray, strefy: dict, p: np.ndarray, T: np.ndarray, gamma: float, R: float) -> dict:
    """m₀ = Σ p·V/(R·T), E₀ = Σ p·V/(γ−1) (U = 0) każdej strefy z pól 0/."""
    return {z: {"m0": float(np.sum(p[c] * V[c] / (R * T[c]))), "E0": float(np.sum(p[c] * V[c]) / (gamma - 1.0)), "V": float(np.sum(V[c])),
                "p0": float(np.sum(p[c] * V[c]) / np.sum(V[c])), "T0": float(np.sum(T[c] * V[c]) / np.sum(V[c]))} for z, c in strefy.items()}


def t08(pr: dict, ksiega: dict, poczatek: dict, gamma: float, cp: float, limit_m: float = LIMIT_M, limit_e: float = LIMIT_E,
        stalosc_tol: dict | None = None) -> dict:
    """Bilans każdej komory i domeny w każdej przyjętej chwili; bez wymiany → test stałości."""
    s, dt, idx = pr["s"], pr["dt"], pr["idx"]
    m = np.asarray(ksiega["mdot_kg_s"], float)
    H = np.asarray(ksiega["Hdot_W"], float)
    dtc = np.asarray(ksiega["t_do_s"], float) - np.asarray(ksiega["t_od_s"], float)
    M_tr, H_tr = float(np.sum(np.abs(m) * dtc)), float(np.sum(np.abs(H) * dtc))
    out = {"limit_m": limit_m, "limit_e": limit_e, "M_przetransportowana_kg": M_tr, "E_skala_J": H_tr, "komory": {}}
    zm = {}
    for z in pr["komory"]:
        pl = pr["platy"][z]
        mk = kolumna(s, z, "volIntegrate(rho)")[idx]
        Ek = (kolumna(s, z, "volIntegrate(p)") / (gamma - 1.0) + kolumna(s, f"{z}_K", "weightedVolIntegrate(K)"))[idx]
        Fm = (np.cumsum(kolumna(s, pl, "sum(phi)")) * dt)[idx]
        Fe = (np.cumsum(cp * kolumna(s, f"{pl}_h", "weightedSum(T)") + kolumna(s, f"{pl}_h", "weightedSum(K)")) * dt)[idx]
        p0 = poczatek[z]
        zm[z] = {"m": mk, "E": Ek, "Fm": Fm, "Fe": Fe}
        if M_tr == 0.0:
            pk = kolumna(s, z, "volIntegrate(p)")[idx] / p0["V"]
            Tk = kolumna(s, f"{z}_T", "volAverage(T)")[idx]
            out["komory"][z] = {"max_dp_Pa": float(np.max(np.abs(pk - p0["p0"]))), "max_dT_K": float(np.max(np.abs(Tk - p0["T0"]))),
                                "max_rm": float(np.max(np.abs(mk - p0["m0"])) / p0["m0"])}
            continue
        sk_m = max(p0["m0"], M_tr)
        rm = np.abs(mk - p0["m0"] + Fm) / sk_m
        re = np.abs(Ek - p0["E0"] + Fe) / H_tr
        out["komory"][z] = {"m0_kg": p0["m0"], "E0_J": p0["E0"], "skala_m_kg": sk_m, "max_rm": float(rm.max()),
                            "t_max_rm_s": float(pr["t_do"][np.argmax(rm)]), "max_re": float(re.max()), "t_max_re_s": float(pr["t_do"][np.argmax(re)]),
                            "dm_kg": float(mk[-1] - p0["m0"]), "dE_J": float(Ek[-1] - p0["E0"])}
    if M_tr == 0.0:
        if stalosc_tol is None:
            return out | {"status": "BLOCKED", "kod": "E_BRAK_DANYCH", "powod": "brak wymiany i brak tolerancji stałości"}
        zle = [z for z, d in out["komory"].items() if not (d["max_dp_Pa"] <= stalosc_tol["p_Pa"] and d["max_dT_K"] <= stalosc_tol["T_K"])]
        zm_ = [z for z, d in out["komory"].items() if not d["max_rm"] <= limit_m]
        out["tryb"] = "stalosc"
        if zm_:
            return out | {"status": "FAIL", "kod": "E_BILANS_MASY", "komora": zm_}
        return out | ({"status": "FAIL", "kod": "E_STALOSC", "komora": zle} if zle else {"status": "PASS"})
    m_tot = sum(zm[z]["m"] for z in zm)
    E_tot = sum(zm[z]["E"] for z in zm)
    m0 = sum(poczatek[z]["m0"] for z in zm)
    E0 = sum(poczatek[z]["E0"] for z in zm)
    F_tot = sum(zm[z]["Fm"] for z in zm)
    Fe_tot = sum(zm[z]["Fe"] for z in zm)
    rm = np.abs(m_tot - m0 + F_tot) / max(m0, M_tr)
    re = np.abs(E_tot - E0 + Fe_tot) / H_tr
    out["domena"] = {"max_rm": float(rm.max()), "max_re": float(re.max()), "max_suma_portow_kg": float(np.max(np.abs(F_tot))),
                     "dm_kg": float(m_tot[-1] - m0), "dE_J": float(E_tot[-1] - E0)}
    out["tryb"] = "wymiana"
    wm = max([d["max_rm"] for d in out["komory"].values()] + [out["domena"]["max_rm"]])
    we = max([d["max_re"] for d in out["komory"].values()] + [out["domena"]["max_re"]])
    if not wm <= limit_m:
        return out | {"status": "FAIL", "kod": "E_BILANS_MASY"}
    if not we <= limit_e:
        return out | {"status": "FAIL", "kod": "E_BILANS"}
    return out | {"status": "PASS"}


def koncowe(pr: dict, poczatek: dict) -> dict:
    """p̄ komór w ostatnim kroku (volIntegrate p / V)."""
    s = pr["s"]
    return {z: float(kolumna(s, z, "volIntegrate(p)")[-1] / poczatek[z]["V"]) for z in pr["komory"]}


def przebieg_p(pr: dict, poczatek: dict) -> dict:
    """p̄(t) komór we wszystkich krokach (do wykresu i porównania z 0D)."""
    s = pr["s"]
    return {"t": pr["t"], **{z: kolumna(s, z, "volIntegrate(p)") / poczatek[z]["V"] for z in pr["komory"]}}


def zmien_archiwum(case: Path, fn) -> None:
    """Pomocnik przypadków błędnych: fn(obj, odcinek, tekst) → nowy tekst lub None (usuń). Zapis nowego archiwum."""
    f = Path(case) / "postProcessing.tar.gz"
    pliki = []
    with tarfile.open(f, "r:gz") as tf:
        for m in tf.getmembers():
            if m.isfile():
                cz = m.name.split("/")
                txt = tf.extractfile(m).read().decode("utf-8")
                nowy = fn(cz[1], cz[2], txt) if len(cz) == 4 else txt
                if nowy is not None:
                    pliki.append((m.name, nowy))
    with tarfile.open(f, "w:gz") as tf:
        for nazwa, txt in pliki:
            b = txt.encode("utf-8")
            ti = tarfile.TarInfo(nazwa)
            ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))


def skaluj_kolumne(txt: str, od_t: float, kol: int, f: float) -> str:
    """Pomocnik: wartości kolumny kol (1 = pierwsza po czasie) × f w wierszach t ≥ od_t."""
    out = []
    for ln in txt.splitlines():
        if ln.strip() and not ln.startswith("#"):
            w = ln.split()
            if float(w[0]) >= od_t:
                w[kol] = repr(float(w[kol]) * f)
                ln = "\t".join(w)
        out.append(ln)
    return "\n".join(out) + "\n"


def _re_num(s: str) -> list[float]:
    return [float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", s)]
