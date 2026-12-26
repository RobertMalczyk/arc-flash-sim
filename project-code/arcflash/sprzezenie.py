"""M12 — pętla zewnętrzna sprzężenia portu z CFD (K09.2, F07): stan komór z pól (M10) → prawo portu M12 (Cd raz) →
warunki pary płatów (M10) → rhoPimpleFoam od tₙ do tₙ + Δt_c → przyjęcie kroku → wiersz księgi.

Kryteria: raporty/K09_2_specyfikacja.md. Zasady:
- przypadek liczony na dysku WSL (ext4: ~/arcflash_k09_2/<run_id>/<Id>/case), jedna trwała powłoka bash na bieg; po biegu kopia
  do katalogu przebiegu (postProcessing jako archiwum tar.gz), katalog WSL usuwany,
- krok przyjęty: kod 0, `End` w logu odcinka, ostatnia chwila = tₙ₊₁ (≤ tolerancja timePrecision), pola tₙ₊₁ skończone; dopiero wtedy
  wiersz trafia do księgi; brak przyjęcia → E_SOLVER (BLOCKED), bez ponawiania (K10),
- pola zapisywane co odcinek; zostają chwile co `zapis_pol_co_s` i ostatnia, pozostałe usuwane po przyjęciu następnego kroku,
- kontrole przed startem (M10): objętości stref = karta, para płatów; odmowa → 0 startów solvera.
"""
from __future__ import annotations

import queue
import shutil
import subprocess
import threading
import uuid
from pathlib import Path

import numpy as np

from . import cfd, oss
from . import port as M12
from . import port_cfd
from . import przypadek_pary as PP

DISTRO = cfd.DISTRO
OF_BASHRC = "/usr/lib/openfoam/openfoam2312/etc/bashrc"
KORZEN_WSL = "arcflash_k09_2"
WYWOLANIA_SOLVERA: list[str] = []
KOLUMNY = ["n", "t_od_s", "t_do_s", "pt_1_Pa", "Tt_1_K", "p_1_Pa", "pt_2_Pa", "Tt_2_K", "p_2_Pa", "mdot_kg_s", "Hdot_W", "h_t_J_kg",
           "rezim", "dawca", "pi", "mf_a_kg_s", "mf_b_kg_s", "T_in_K", "U_in_m_s", "ptlok_1_Pa", "ptlok_2_Pa", "proby", "przyjety"]


class SprzezenieError(RuntimeError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


class Powloka:
    """Trwały proces bash w WSL (bez startu wsl.exe na każdy odcinek). run(cmd) → (kod, linie)."""

    def __init__(self, timeout: float = 600.0):
        self.p = subprocess.Popen(["wsl", "-d", DISTRO, "--", "bash", "--noprofile", "--norc"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._czytaj, daemon=True).start()
        self.timeout = timeout
        kod, w = self.run(f"source {OF_BASHRC} >/dev/null 2>&1; echo $HOME; echo \"openfoam=$WM_PROJECT_VERSION\"")
        if kod != 0 or len(w) < 2 or not w[1].startswith("openfoam="):
            raise SprzezenieError("E_SRODOWISKO", f"powłoka WSL/OpenFOAM: kod {kod}, {w}")
        self.home, self.wersja = w[0].strip(), w[1].strip()

    def _czytaj(self):
        for b in iter(self.p.stdout.readline, b""):
            self.q.put(b.decode("utf-8", errors="replace").rstrip("\r\n"))
        self.q.put(None)

    def run(self, cmd: str, timeout: float | None = None) -> tuple[int, list[str]]:
        tok = "@@" + uuid.uuid4().hex
        self.p.stdin.write((cmd + f"\necho {tok} $?\n").encode("utf-8"))
        self.p.stdin.flush()
        out = []
        while True:
            try:
                ln = self.q.get(timeout=timeout or self.timeout)
            except queue.Empty:
                raise SprzezenieError("E_SOLVER", f"brak odpowiedzi powłoki WSL po {timeout or self.timeout} s: {cmd[:120]}") from None
            if ln is None:
                raise SprzezenieError("E_SRODOWISKO", "powłoka WSL zakończyła się")
            if ln.startswith(tok):
                return int(ln.split()[1]), out
            out.append(ln)

    def unc(self, sciezka_wsl: str) -> Path:
        return Path(rf"\\wsl.localhost\{DISTRO}") / sciezka_wsl.lstrip("/")

    def close(self):
        try:
            self.p.stdin.write(b"exit\n")
            self.p.stdin.flush()
            self.p.wait(timeout=30)
        except Exception:  # noqa: BLE001
            self.p.kill()


def _nazwa(t: float) -> str:
    return "0" if t == 0.0 else f"{t:.6g}"


def _tol(t: float) -> float:
    return 0.5 * 10.0 ** (1 - 6) * abs(t) + 1e-15


def przygotuj(pw: Powloka, k: dict, case_wsl: str, przed_kontrola=None, wariant: str | None = None) -> dict:
    """Siatka (blockMesh), objętości, kontrole M10 (S1, S2), pola początkowe. Odmowa → wyjątek, 0 startów solvera."""
    case = pw.unc(case_wsl)
    kod, _ = pw.run(f"rm -rf '{case_wsl}' && mkdir -p '{case_wsl}'")
    PP.zapisz_siatke(case, k)
    kod, w = pw.run(f"cd '{case_wsl}' && blockMesh > log.blockMesh 2>&1 && checkMesh > log.checkMesh 2>&1 && "
                    "postProcess -func writeCellVolumes -time 0 > log.writeCellVolumes 2>&1 && "
                    "postProcess -func writeCellCentres -time 0 > log.writeCellCentres 2>&1 && "
                    "echo \"openfoam=$WM_PROJECT_VERSION $(tr '\\n' ' ' < $WM_PROJECT_DIR/META-INFO/api-info)\" > wersja_openfoam.txt")
    if kod != 0:
        raise SprzezenieError("E_SIATKA", f"blockMesh/checkMesh: kod {kod}")
    if przed_kontrola:
        przed_kontrola(case)
    strefy = cfd.czytaj_strefy(case)
    V = oss.read_foam_scalar_field(case / "0" / "V")
    obj = port_cfd.sprawdz_objetosci(V, strefy, k["V"])
    pl = k["tech"]["port"]["platy"]
    a, b = pl[k["port"].a], pl[k["port"].b]
    para = port_cfd.sprawdz_pare(case, a, b)
    pola = PP.zapisz_pola(case, k, strefy, int(V.size))
    if wariant == "N1_objetosciowy":        # metoda błędna: zamiana strumienia masowego na objętościowy bez ρ
        f = case / "0" / "U"
        s = f.read_text(encoding="utf-8")
        f.write_text(s.replace("massFlowRate", "volumetricFlowRate"), encoding="utf-8", newline="\n")
    if wariant == "N3_jedna_iteracja":      # metoda błędna: jedna iteracja zewnętrzna PIMPLE (szablon K06 bez zmian)
        shutil.copyfile(PP.SZABLON / "system" / "fvSolution", case / "system" / "fvSolution")
    log_cm = (case / "log.checkMesh").read_text(encoding="utf-8", errors="replace")
    return {"strefy": {z: int(v.size) for z, v in strefy.items()}, "V": V, "strefy_idx": strefy, "objetosci": obj, "para": para,
            "pola": pola, "plat_a": a, "plat_b": b, "n_komorek": int(V.size), "checkMesh_ok": "Mesh OK." in log_cm,
            "plat_info": {a: port_cfd.plat(case, a), b: port_cfd.plat(case, b)}}


def _stany(case: Path, chwila: str, k: dict, prz: dict) -> tuple[dict, dict]:
    f = port_cfd.pola_chwili(case, chwila, prz["n_komorek"])
    g, R = k["gamma"], k["R"]
    st = {r.id: port_cfd.stan_komory(f["p"], f["T"], f["U"], prz["V"], prz["strefy_idx"][r.id], g, R) for r in k["regiony"]}
    lok = {p: port_cfd.stan_lokalny(f["p"], f["T"], f["U"], i["wlasciciele"], i["pola_m2"], g, R) for p, i in prz["plat_info"].items()}
    return st, lok


def bieg(karta_path: Path, out: Path, run_id: str, ident: str, n_odcinkow: int | None = None, wariant: str | None = None,
         przed_kontrola=None, jednostka: str = port_cfd.JEDNOSTKA, pw: Powloka | None = None) -> dict:
    """Bieg sprzężony jednego przypadku. out: katalog wyników przypadku (księga, kopia case/). wariant: None | N1_objetosciowy |
    N2_lokalny. Zwraca opis biegu (status OBLICZONE / ODMOWA z kodem)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    k = PP.karta(karta_path)
    wlasna = pw is None
    pw = pw or Powloka()
    case_wsl = f"{pw.home}/{KORZEN_WSL}/{run_id}/{ident}/case"
    case = pw.unc(case_wsl)
    c = k["tech"]["cfd"]
    dt, nk = float(c["dt_s"]), int(c["kroki_odcinka"])
    dtc = dt * nk
    t0, t1 = (float(v) for v in c["okno_s"])
    N = int(round((t1 - t0) / dtc)) if n_odcinkow is None else int(n_odcinkow)
    co = max(1, int(round(float(c["zapis_pol_co_s"]) / dtc)))
    res = {"id": ident, "karta": str(karta_path), "wariant": wariant, "openfoam": pw.wersja, "case_wsl": case_wsl,
           "dt_s": dt, "dt_sprzezenia_s": dtc, "n_odcinkow_plan": N}
    przyjete: list[float] = []
    try:
        prz = przygotuj(pw, k, case_wsl, przed_kontrola, wariant)
        port = k["port"]
        g, R = k["gamma"], k["R"]
        A_pl = prz["para"]["A_m2"]
        a_pl, b_pl = prz["plat_a"], prz["plat_b"]
        ksiega = out / "ksiega_port_12.csv"
        with open(ksiega, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"# port={port.id};a={port.a};b={port.b};plat_a={a_pl};plat_b={b_pl};prawo={M12.PRAWO['id']};wersja={M12.PRAWO['wersja']};"
                    f"Cd={port.Cd!r};A_m2={port.A_m2!r};A_platu_m2={A_pl!r};zamkniety={port.zamkniety};dt_s={dt!r};dt_sprzezenia_s={dtc!r};"
                    f"stan=srednia_komory(p_t V, T_t masa, p V);wariant={wariant};jednostki=s,Pa,K,kg/s,W,J/kg\n")
            f.write(",".join(KOLUMNY) + "\n")
        chwila = "0"
        pw.run(f"cd '{case_wsl}' && : > log.rhoPimpleFoam")
        st, lok = _stany(case, chwila, k, prz)
        for n in range(N):
            tn, tn1 = t0 + n * dtc, t0 + (n + 1) * dtc
            sa, sb = st[port.a], st[port.b]
            if wariant == "N2_lokalny":
                sa, sb = lok[a_pl], lok[b_pl]
            if port.zamkniety:
                s = {"mdot": 0.0, "Hdot": 0.0, "h_t": 0.0, "rezim": "zamkniety", "pi": float("nan"), "dawca": None}
                war = {"massFlowRate": {a_pl: 0.0, b_pl: 0.0}, "T_in": float("nan"), "U_in": 0.0}
            else:
                s = M12.wydatek_stanow(sa, sb, port.Cd, port.A_m2, g, R)
                rek = port_cfd.rekord(s, jednostka)
                war = port_cfd.warunki(rek, a_pl, b_pl, sa["p"], sb["p"], A_pl, g, R)
                port_cfd.zapisz_tabele(case, war, tn, tn1)
            (case / "system" / "controlDict").write_text(PP.control_dict(k, tn1), encoding="utf-8", newline="\n")
            usun = f" && rm -rf '{chwila}'" if (n > 0 and n % co != 0) else ""
            WYWOLANIA_SOLVERA.append(f"{ident}:{n}")
            kod, w = pw.run(f"cd '{case_wsl}' && echo '### odcinek {n} {tn!r} {tn1!r}' >> log.rhoPimpleFoam && rhoPimpleFoam > log.odcinek 2>&1; "
                            "rc=$?; cat log.odcinek >> log.rhoPimpleFoam; e=$(grep -c '^End' log.odcinek); "
                            "t=$(grep '^Time = ' log.odcinek | tail -1 | cut -d' ' -f3); echo \"@W $rc $e $t\"; "
                            f"if [ $rc -eq 0 ]; then true{usun}; fi", timeout=300)
            wl = [x for x in w if x.startswith("@W ")]
            parts = wl[-1].split() if wl else []
            ok = len(parts) == 4 and parts[1] == "0" and int(parts[2]) >= 1 and abs(float(parts[3]) - tn1) <= _tol(tn1)
            if not ok:
                raise SprzezenieError("E_SOLVER", f"odcinek {n} [{tn!r}, {tn1!r}] nieprzyjęty: {wl or w[-5:]}")
            # przyjęcie: pola tₙ₊₁ czytelne i skończone (E_POLE przy błędzie) — dopiero potem wiersz księgi
            st_n1, lok_n1 = _stany(case, parts[3], k, prz)
            row = [n, tn, tn1, sa["p_t"], sa["T_t"], sa["p"], sb["p_t"], sb["T_t"], sb["p"], s["mdot"], s["Hdot"], s["h_t"], s["rezim"],
                   s["dawca"] or "", s["pi"], war["massFlowRate"][a_pl], war["massFlowRate"][b_pl], war["T_in"], war["U_in"],
                   lok[a_pl]["p_t"], lok[b_pl]["p_t"], 1, 1]
            with open(ksiega, "a", encoding="utf-8", newline="\n") as f:
                f.write(",".join(x if isinstance(x, str) else str(x) if isinstance(x, int) else repr(float(x)) for x in row) + "\n")
            przyjete.append(tn1)
            chwila, st, lok = parts[3], st_n1, lok_n1
        res |= {"status": "OBLICZONE", "n_odcinkow": len(przyjete), "chwila_koncowa": chwila, "stan_koncowy": st,
                "kontrole": {"objetosci": prz["objetosci"], "para": prz["para"], "checkMesh_ok": prz["checkMesh_ok"],
                             "n_komorek": prz["n_komorek"], "strefy": prz["strefy"]},
                "ksiega": "ksiega_port_12.csv"}
    except (SprzezenieError, port_cfd.PortCfdError, M12.PortError) as e:
        res |= {"status": "ODMOWA", "kod": e.kod, "komunikat": str(e), "n_odcinkow": len(przyjete)}
    finally:
        dest = cfd.wslpath(out / "case")
        pw.run(f"if [ -d '{case_wsl}' ]; then cd '{case_wsl}' && if [ -d postProcessing ]; then tar czf postProcessing.tar.gz postProcessing "
               f"&& rm -rf postProcessing; fi && rm -f log.odcinek && mkdir -p '{dest}' && cp -r . '{dest}/' && cd ~ && rm -rf '{case_wsl}'; fi",
               timeout=900)
        if wlasna:
            pw.close()
    return res


def czytaj_ksiege(path: Path) -> dict:
    """Księga K09.2 → meta (nagłówek) i kolumny (liczby jako float, tekst jako str)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    meta = dict(x.split("=", 1) for x in lines[0].lstrip("# ").split(";") if "=" in x)
    kol = lines[1].split(",")
    dane = {c: [] for c in kol}
    for ln in lines[2:]:
        for c, v in zip(kol, ln.split(",")):
            try:
                dane[c].append(float(v))
            except ValueError:
                dane[c].append(v)
    return {"meta": meta, "kolumny": kol, **{c: (np.array(v) if all(isinstance(x, float) for x in v) else v) for c, v in dane.items()}}
