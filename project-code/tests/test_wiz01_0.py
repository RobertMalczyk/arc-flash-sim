"""WIZ-01.0 — środowisko wizualizacji: ParaView pvbatch bez ekranu + FFmpeg (WSL). Kryteria: raporty/WIZ01_0_specyfikacja.md.
Testy czytają pliki przebiegu: nagłówek PNG (IHDR) własnym parserem, MP4 niezależnym czytnikiem (imageio-ffmpeg, ffmpeg 7.1
na Windows) i ffprobe.json z WSL; pliki instalacji i srodowisko/locki/HISTORIA.jsonl."""
import json
import struct
import zlib
from pathlib import Path

from arcflash.manifest import sha256_file

ROOT = Path(__file__).resolve().parents[1]
W, H, N, FPS = 1920, 1080, 30, 30


def _ihdr(p: Path) -> tuple[int, int]:
    b = p.read_bytes()
    assert b[:8] == b"\x89PNG\r\n\x1a\n" and b[12:16] == b"IHDR", p
    return struct.unpack(">II", b[16:24])


def _png_wiele_kolorow(p: Path) -> bool:
    """Dekoduje IDAT (8 bit, RGB/RGBA, bez przeplotu) i sprawdza, czy obraz ma więcej niż jeden kolor."""
    b = p.read_bytes()
    i, idat, hdr = 8, b"", None
    while i < len(b):
        n = struct.unpack(">I", b[i:i + 4])[0]
        typ, dane = b[i + 4:i + 8], b[i + 8:i + 8 + n]
        if typ == b"IHDR":
            hdr = struct.unpack(">IIBBBBB", dane)
        elif typ == b"IDAT":
            idat += dane
        i += 12 + n
    w, h, bit, kol, _, _, przeplot = hdr
    assert bit == 8 and kol in (2, 6) and przeplot == 0, hdr
    raw = zlib.decompress(idat)
    bpp = 3 if kol == 2 else 4
    stride = w * bpp + 1
    # bez odwracania filtrów: obraz jednolity daje identyczne wiersze (ten sam bajt filtra i te same dane), scena — różne
    wiersze = {raw[k * stride:(k + 1) * stride] for k in range(0, h, 20)}
    return len(wiersze) > 1


def _R(wiz010_run):
    out, res = wiz010_run
    return out, res


def test_W1_instalacja_i_lock(wiz010_run):
    out, res = _R(wiz010_run)
    inst = res["instalacja"]
    assert inst["plik"] == "ParaView-6.2.1-MPI-Linux-Python3.12-x86_64.tar.gz"
    d = ROOT / "srodowisko" / "wiz01_0"
    md5 = (d / "md5_archiwum.txt").read_text(encoding="utf-8").strip()
    linie = [ln.split() for ln in (d / "kitware_md5sum.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [md5, inst["plik"]] in [[a, b.lstrip("*").rsplit("/", 1)[-1]] for a, b in linie], "MD5 archiwum nie zgadza się z listą Kitware"
    assert inst["md5_archiwum"] == md5
    sha = (d / "sha256_archiwum.txt").read_text(encoding="utf-8").strip()
    assert len(sha) == 64 and inst["sha256_archiwum"] == sha
    hist = [json.loads(x) for x in (ROOT / "srodowisko/locki/HISTORIA.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    wpis = [h for h in hist if h.get("sha256") == sha]
    assert len(wpis) == 1 and wpis[0]["md5_kitware"] == md5 and "6.2.1" in (wpis[0]["narzedzia"]["paraview"] or "")
    wer = res["wersje"]
    assert wer["kod"] == 0 and "6.2.1" in wer["pvbatch"]
    assert wer["ffmpeg"].startswith("ffmpeg version") and wer["ffprobe"].startswith("ffprobe version")
    assert (out / "wersje" / "pvbatch_version.txt").read_text(encoding="utf-8").strip() == wer["pvbatch"]


def test_W2_klatka_bez_wyswietlacza(wiz010_run):
    out, res = _R(wiz010_run)
    a = res["W2_W3"]["A"]
    assert a["kod"] == 0 and a["istnieje"]
    p = out / a["png"]
    assert _ihdr(p) == (W, H)
    assert _png_wiele_kolorow(p)
    assert sha256_file(p) == a["sha256"]
    sh = (ROOT / "tools/wsl/wiz01_0.sh").read_text(encoding="utf-8")
    assert "env -u DISPLAY -u WAYLAND_DISPLAY" in sh and "--opengl-window-backend OSMesa" in sh
    for k in ("A", "B"):                                         # renderer programowy, niezależny od GPU; bez próby połączenia z X
        r = res["W2_W3"][k]
        assert any("llvmpipe" in g for g in r["gl"]), r["gl"]
        assert not r["ostrzezenie_X"]


def test_W3_powtarzalnosc(wiz010_run):
    out, res = _R(wiz010_run)
    a, b = res["W2_W3"]["A"], res["W2_W3"]["B"]
    assert b["kod"] == 0
    assert sha256_file(out / a["png"]) == sha256_file(out / b["png"])


def test_W4_film(wiz010_run):
    out, res = _R(wiz010_run)
    w4 = res["W4"]
    assert w4["render"]["kod"] == 0 and w4["film"]["kod"] == 0
    kl = sorted((out / "klatki").glob("klatka_*.png"))
    assert [p.name for p in kl] == [f"klatka_{k:03d}.png" for k in range(1, N + 1)]
    assert all(_ihdr(p) == (W, H) for p in kl)
    assert len({sha256_file(p) for p in kl}) == N                  # numer klatki zmienia obraz
    pr = json.loads((out / "ffprobe.json").read_text(encoding="utf-8"))
    s = pr["streams"][0]
    assert (s["width"], s["height"], s["r_frame_rate"], int(s["nb_read_frames"])) == (W, H, f"{FPS}/1", N)
    assert abs(float(pr["format"]["duration"]) - N / FPS) <= 1.0 / FPS
    import imageio_ffmpeg
    n, t = imageio_ffmpeg.count_frames_and_secs(str(out / "film.mp4"))
    assert n == N and abs(t - N / FPS) <= 1.0 / FPS
    assert sha256_file(out / "film.mp4") == w4["film"]["sha256"]


def test_W5_brak_narzedzia(wiz010_run):
    out, res = _R(wiz010_run)
    w5 = res["W5"]
    assert w5["kod_wyjscia"] == 40 and w5["kod"] == "E_NARZEDZIE"
    assert not w5["png_istnieje"] and not (out / "W5_brak_narzedzia.png").exists()


def test_integralnosc(wiz010_run):
    out, res = _R(wiz010_run)
    for r, h in res["wejscia_sha256"].items():
        assert sha256_file(ROOT / r) == h, r
    assert sha256_file(ROOT / res["spec"]["file"]) == res["spec"]["sha256"]
