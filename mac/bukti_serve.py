#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""
Bukti lima fitur kisi-convert + bihaba-serve di Mac (Apple Silicon). Satu model kecil: Qwen3.5-0.8B MLX 4-bit.

  python3 mac/bukti_serve.py [--serve ~/bihaba-next] [--mlx ~/models/Qwen3.5-0.8B-mlx4]
                             [--persona SERVE/scripts/persona_kisi_1000.json] [--kerja ~/models/kisi-convert-bukti]

Kriteria (ditetapkan sebelum mengukur):
  1 satu berkas   folder berisi HANYA .kisi4 itu; server memuatnya (tokenizer + templat dari berkas, cache 0700/0600);
                  jawaban greedy 3 prompt chat SAMA token demi token dengan berkas yang sama di samping tokenizer.json.
  2 --state       konversi menanam state; --uji-engine: cek kelas 1 LULUS; engine --state-ttft: >= 5x lebih cepat,
                  muat state <= 10 % dari prefill yang diganti, token pertama sama; lewat daemon server (permintaan
                  pertama setelah pemanasan, max_tokens 1): >= 3x lebih cepat dari berkas tanpa state, token sama.
  3 --uji-engine  konversi selesai dengan kode 0 dan "Jalan di bihaba-serve: ya, terbukti".
  4 --selftest    uji diri tertanam; engine --selftest: semua kasus lulus.
  5 tanpa salinan engine mencetak "0 disalin untuk perataan" untuk .kisi4. Folder safetensors yang sama dan RAM
                  puncak keduanya (/usr/bin/time -l) dilaporkan sebagai pembanding, tidak diwajibkan.
Jalankan tanpa server atau uji lain. Butuh: python3 dengan numpy dan tokenizers (python yang dipakai server).
Log: KERJA/bukti_serve.txt. Berkas uji dihapus di akhir kecuali --simpan.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import time
from pathlib import Path

SINI = Path(__file__).resolve().parents[1]
ALAT = SINI / "kisi-convert"
LOGF = None
HASIL: list[tuple[str, bool, str]] = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOGF:
        LOGF.write(s + "\n")
        LOGF.flush()


def cek(nama, ok, info=""):
    HASIL.append((nama, bool(ok), info))
    log("[%s] %s%s" % ("LULUS" if ok else "GAGAL", nama, ("  — " + info) if info else ""))


def jalan(cmd, batas=7200):
    log("$ " + " ".join(str(c) for c in cmd))
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=batas)
    return p.returncode, p.stdout, p.stderr


def i32(path, ids):
    with open(path, "wb") as f:
        f.write(struct.pack("<%di" % len(ids), *ids))


def main():
    global LOGF
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", default="~/bihaba-next")
    ap.add_argument("--mlx", default="~/models/Qwen3.5-0.8B-mlx4")
    ap.add_argument("--persona", default="")
    ap.add_argument("--kerja", default="~/models/kisi-convert-bukti")
    ap.add_argument("--simpan", action="store_true")
    a = ap.parse_args()
    serve = Path(a.serve).expanduser().resolve()
    mlx = Path(a.mlx).expanduser().resolve()
    persona = Path(a.persona).expanduser() if a.persona else serve / "scripts" / "persona_kisi_1000.json"
    kerja = Path(a.kerja).expanduser()
    engine = serve / "build" / "bihaba-kisi"
    for p, apa in ((engine, "engine (make kisi)"), (mlx / "config.json", "model MLX"), (persona, "persona")):
        if not p.exists():
            print("tidak ada %s: %s" % (apa, p))
            return 2
    try:
        import numpy  # noqa: F401
        import tokenizers  # noqa: F401
    except ImportError as e:
        print("python ini tidak punya %s. Pakai python yang dipakai server." % e.name)
        return 2
    kerja.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(kerja).free < 3e9:
        print("ruang kosong < 3 GB di %s" % kerja)
        return 2
    LOGF = open(kerja / "bukti_serve.txt", "w")
    sys.path.insert(0, str(serve / "python"))
    from bihaba_serve.daemon import EngineDaemon
    from bihaba_serve.detector import detect_model

    log("=== bukti kisi-convert + bihaba-serve  %s" % time.strftime("%Y-%m-%d %H:%M:%S %z"))
    log("serve  : %s (%s)" % (serve, subprocess.run(["git", "-C", str(serve), "log", "--oneline", "-1"],
                                                    capture_output=True, text=True).stdout.strip()))
    log("alat   : %s" % subprocess.run([sys.executable, "-I", str(ALAT), "--versi"], capture_output=True,
                                       text=True).stdout.strip())
    log("model  : %s" % mlx)
    log("python : %s %s" % (sys.executable, sys.version.split()[0]))

    satu, dasar_d, samping = kerja / "satu", kerja / "dasar", kerja / "samping"
    for d in (satu, dasar_d, samping):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir()
    f_satu, f_dasar = satu / "q08.kisi4", dasar_d / "q08_dasar.kisi4"

    # ---- konversi: dasar (tanpa tambahan) dan lengkap (state + uji diri + uji engine)
    rc, out, err = jalan([sys.executable, "-I", ALAT, mlx, f_dasar])
    log(out + err)
    cek("konversi dasar", rc == 0 and f_dasar.exists())
    js = kerja / "satu.json"
    t0 = time.time()
    rc, out, err = jalan([sys.executable, "-I", ALAT, mlx, f_satu, "--state", persona, "--selftest", "--uji-engine",
                          "--serve", serve, "--json", js])
    log(out + err)
    log("konversi lengkap: %.0f detik" % (time.time() - t0))
    h = json.load(open(js)) if js.exists() else {}
    ue = h.get("uji_engine") or {}
    cek("3 --uji-engine: kode 0, dimuat dan dijalankan bihaba-kisi",
        rc == 0 and "ya, terbukti" in out and ue.get("lulus") is True, "kode %d" % rc)
    st_baris = ue.get("state") or {}
    cek("2 --state: setiap state cek kelas 1 LULUS di engine", bool(st_baris) and all(
        "cek kelas 1 LULUS" in v for v in st_baris.values()), "; ".join("%s: %s" % kv for kv in st_baris.items()))
    stt = ue.get("selftest") if isinstance(ue.get("selftest"), dict) else {}
    cek("4 --selftest: tertanam dan semua kasus lulus di engine", bool(stt.get("generate_cases")) and
        stt.get("cases_pass") == stt.get("generate_cases"), json.dumps(stt) if stt else str(ue.get("selftest")))
    if not f_satu.exists():
        return ringkas(kerja, a.simpan)

    # ---- 1 satu berkas lewat jalur server
    isi = sorted(os.listdir(satu))
    tok_files = [n for n in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json",
                             "generation_config.json", "special_tokens_map.json") if (mlx / n).exists()]
    os.link(f_satu, samping / f_satu.name)
    for n in tok_files:
        shutil.copy2(mlx / n, samping / n)
    prompts = [[{"role": "user", "content": "Jelaskan singkat apa itu fotosintesis."}],
               [{"role": "system", "content": "You are concise."}, {"role": "user", "content": "Name three planets."}],
               [{"role": "user", "content": "Write a Python function that checks whether a string is a palindrome."}]]

    def jawab(path, n=64):
        d = EngineDaemon(detect_model(path), serve, max_spec=0, session_cache=False)
        try:
            res = []
            for m in prompts:
                ids = None
                for ev in d.stream_tokens(m, max_tokens=n, temperature=0.0, seed=0):
                    if ev.get("done"):
                        ids = ev.get("raw_ids")
                    if ev.get("error"):
                        raise RuntimeError(ev["error"])
                res.append((ids or [], d.tok.decode(ids or [])))
            return res
        finally:
            d.close()

    cache = Path.home() / ".cache" / "bihaba-serve" / "kisi"
    sebelum = set(os.listdir(cache)) if cache.is_dir() else set()
    try:
        a1 = jawab(f_satu)
        ok1 = True
    except Exception as e:  # noqa: BLE001
        a1, ok1 = [], False
        log("galat satu berkas: %s" % e)
    baru = sorted((set(os.listdir(cache)) if cache.is_dir() else set()) - sebelum)
    ada_cache = [cache / x for x in (os.listdir(cache) if cache.is_dir() else []) if not x.startswith(".tmp-")]
    izin_ok = cache.is_dir() and all(stat.S_IMODE(os.stat(c).st_mode) == 0o700 and all(
        stat.S_IMODE(os.stat(c / f).st_mode) == 0o600 for f in os.listdir(c)) for c in ada_cache)
    a2 = jawab(samping / f_satu.name)
    for i, ((ia, ta), (ib, _)) in enumerate(zip(a1, a2)):
        log("  prompt %d: %d token, sama=%s: %r" % (i + 1, len(ia), ia == ib, ta[:160]))
    cek("1 satu berkas: folder hanya berisi .kisi4, server memuat dan menjawab", ok1 and isi == [f_satu.name] and
        len(a1) == 3 and all(x[0] for x in a1), "isi folder: %s; cache baru: %s" % (isi, baru or "(sudah ada)"))
    cek("1 satu berkas: jawaban greedy sama token demi token dengan tokenizer.json di samping",
        ok1 and [x[0] for x in a1] == [x[0] for x in a2])
    cek("1 satu berkas: cache tokenizer folder 0700, berkas 0600", izin_ok, str(cache))

    # ---- 2 TTFT: engine --state-ttft dan daemon server
    sys.path.insert(0, str(SINI / "vendor" / "ref"))
    import kisi_ref
    k = kisi_ref.Kisi(str(f_satu), reader_minor=3)
    nama = sorted(k.states())[0]
    sids = list(struct.unpack("<%di" % k.tensors["state.%s.ids" % nama]["shape"][0], bytes(k.raw("state.%s.ids" % nama))))
    k.close()
    with open(persona, encoding="utf-8") as f:
        sistem = [p for p in json.load(f)["persona"] if p["nama"] == nama][0]["sistem"]
    pesan = [{"role": "system", "content": sistem}, {"role": "user", "content": "Apa jam buka toko hari Minggu?"}]
    d = EngineDaemon(detect_model(f_satu), serve, max_spec=0, session_cache=False)
    try:
        full, plen = d.tok.format_chat_with_prefix(pesan)
    finally:
        d.close()
    cek("2 --state: id state = awalan prompt server", full[:len(sids)] == sids, "t=%d, prompt %d token" %
        (len(sids), len(full)))
    f_ids = kerja / "ttft.i32"
    i32(f_ids, full)
    rc, out, err = jalan([engine, f_satu, "--prefill-chunk", "2048", "--state-ttft", nama, f_ids,
                          str(len(full) - len(sids)), "7"])
    log(out.strip())
    m = [json.loads(x) for x in out.splitlines() if x.startswith('{"state_ttft"')]
    if m:
        m = m[-1]
        x, muat = m["speedup"], m["load_over_prefill"]
        cek("2 engine TTFT: >= 5x, muat <= 10 %, token pertama sama",
            x >= 5 and muat <= 0.10 and m["same_first_token"] is True,
            "%.1f vs %.1f ms = %.2fx; muat state %.1f ms = %.1f %% dari prefill %.1f ms" % (
                m["ttft_full_ms"], m["ttft_state_ms"], x, m["load_ms"], 100 * muat, m["prefill_sys_ms"]))
    else:
        cek("2 engine TTFT", False, (err.strip().splitlines() or ["?"])[-1])

    def ttft_daemon(path):
        d = EngineDaemon(detect_model(path), serve, max_spec=0, session_cache=False)
        try:
            for _ in d.stream_tokens([{"role": "user", "content": "Halo"}], max_tokens=4, temperature=0.0):
                pass                                                # pemanasan kernel, tanpa prompt sistem
            t = time.perf_counter()
            ids = None
            for ev in d.stream_tokens(pesan, max_tokens=1, temperature=0.0, seed=0):
                if ev.get("done"):
                    ids = ev.get("raw_ids")
            return (time.perf_counter() - t) * 1000, ids
        finally:
            d.close()
    ms_s, id_s = ttft_daemon(f_satu)
    ms_d, id_d = ttft_daemon(f_dasar)
    cek("2 server (daemon) permintaan pertama: >= 3x lebih cepat dengan state, token sama",
        ms_d / ms_s >= 3 and id_s == id_d, "%.0f ms dengan state vs %.0f ms tanpa = %.1fx" % (ms_s, ms_d, ms_d / ms_s))

    # ---- 5 tanpa salinan: KISI vs folder safetensors yang sama, RAM puncak
    f_g = kerja / "gen.txt"
    f_g.write_text(" ".join(str(x) for x in full[:64]))

    def muat(path):
        rc, out, err = jalan(["/usr/bin/time", "-l", engine, path, "--ids-gen", f_g, "8"], 1800)
        b = re.findall(r"▸ muat: (\d+) tensor langsung dari berkas \(tanpa salinan\), (\d+) disalin", err)
        rss = re.findall(r"(\d+)\s+maximum resident set size", err)
        return rc, (tuple(map(int, b[-1])) if b else None), (int(rss[-1]) / 2**20 if rss else None)
    rk, bk, rss_k = muat(f_satu)
    rs, bs, rss_s = muat(mlx)
    cek("5 .kisi4: 0 tensor disalin untuk perataan", rk == 0 and bk is not None and bk[1] == 0,
        "langsung %s, disalin %s; RAM puncak %.0f MB" % (bk and bk[0], bk and bk[1], rss_k or -1))
    log("  pembanding safetensors (%s): kode %d, langsung %s, disalin %s, RAM puncak %s MB" % (
        mlx.name, rs, bs and bs[0], bs and bs[1], "%.0f" % rss_s if rss_s else "?"))
    return ringkas(kerja, a.simpan)


def ringkas(kerja, simpan):
    n = sum(1 for _, ok, _ in HASIL if ok)
    log("\n%d/%d LULUS%s" % (n, len(HASIL), "  — LULUS SEMUA" if n == len(HASIL) else ""))
    if not simpan:
        for d in ("satu", "dasar", "samping"):
            shutil.rmtree(kerja / d, ignore_errors=True)
    log("log: %s" % (kerja / "bukti_serve.txt"))
    return 0 if n == len(HASIL) else 1


if __name__ == "__main__":
    sys.exit(main())
