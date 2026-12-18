#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""Folder model mini untuk menguji kisi-convert, dibuat dari uji/contoh_spek.json (nama, dtype dan bentuk tensor +
berkas teks kecil). Bobot acak dan deterministik (bukan model terlatih). Hanya numpy.

    python3 -I uji/buat_contoh.py FOLDER_KELUAR             # semua contoh
    python3 -I uji/buat_contoh.py --spek FOLDER... > spek.json   # (pembuat) ambil spek dari folder model yang ada

Contoh: hf_qwen35 (Qwen3.5 F32), hf_qwen35_bf16 (BF16, bentuk asli), hf_qwen3 (Qwen3 padat), hf_visi (Qwen3.5 +
menara visi), mlx_moe (MLX 4 bit MoE + tokenizer), mlx_produksi (MLX 4 bit, MTP di config), hf_mtp_untuk_mlx (folder
HF yang hanya membawa kepala MTP, bentuk cocok dengan mlx_produksi, untuk --mtp-dari).
"""
import json
import os
import struct
import sys

import numpy as np

SINI = os.path.dirname(os.path.abspath(__file__))
TEKS = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
        "special_tokens_map.json")


def baca_header(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def spek(folders):
    out = {}
    for d in folders:
        nama = os.path.basename(os.path.normpath(d))
        ten = []
        for nm in sorted(x for x in os.listdir(d) if x.endswith(".safetensors")):
            h = baca_header(os.path.join(d, nm))
            ten += [[nm, k, v["dtype"], v["shape"]] for k, v in h.items() if k != "__metadata__"]
        out[nama] = {"tensor": ten, "berkas": {t: open(os.path.join(d, t), encoding="utf-8").read()
                                              for t in TEKS if os.path.isfile(os.path.join(d, t))}}
    return out


def _bf16(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")


def isi(rng, nama, dt, bentuk):
    n = int(np.prod(bentuk)) if bentuk else 1
    if dt == "U32":
        return rng.integers(0, 2 ** 32, n, dtype=np.uint64).astype("<u4").tobytes()
    if dt in ("I32", "I64"):
        return np.zeros(n, "<i4" if dt == "I32" else "<i8").tobytes()
    if nama.endswith(".scales"):
        x = rng.uniform(0.002, 0.02, n)
    elif nama.endswith(".biases"):
        x = rng.uniform(-0.1, 0.0, n)
    elif nama.endswith("A_log"):
        x = rng.uniform(0.0, 1.0, n)
    elif "norm" in nama:
        x = rng.normal(0.0, 0.1, n)
    else:
        x = rng.normal(0.0, 0.05, n)
    x = np.asarray(x, np.float32)
    if dt == "F32":
        return x.astype("<f4").tobytes()
    if dt == "F16":
        return x.astype("<f2").tobytes()
    if dt == "BF16":
        return _bf16(x).tobytes()
    raise SystemExit("dtype %s tidak didukung generator" % dt)


def tulis_st(path, daftar, rng):
    hdr, data, off = {}, [], 0
    for nama, dt, bentuk in daftar:
        b = isi(rng, nama, dt, bentuk)
        hdr[nama] = {"dtype": dt, "shape": bentuk, "data_offsets": [off, off + len(b)]}
        data.append(b)
        off += len(b)
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for b in data:
            f.write(b)


def buat(keluar):
    with open(os.path.join(SINI, "contoh_spek.json"), encoding="utf-8") as f:
        sp = json.load(f)
    for i, (nama, s) in enumerate(sorted(sp.items())):
        d = os.path.join(keluar, nama)
        os.makedirs(d, exist_ok=True)
        rng = np.random.default_rng(20261217 + i)
        per = {}
        for berkas, k, dt, bentuk in s["tensor"]:
            per.setdefault(berkas, []).append((k, dt, bentuk))
        for berkas, daftar in sorted(per.items()):
            tulis_st(os.path.join(d, berkas), daftar, rng)
        for t, isi_teks in s["berkas"].items():
            with open(os.path.join(d, t), "w", encoding="utf-8") as f:
                f.write(isi_teks)
    return sorted(sp)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--spek":
        json.dump(spek(sys.argv[2:]), sys.stdout, ensure_ascii=False, indent=0)
        sys.exit(0)
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        print(__doc__)
        sys.exit(2)
    print("dibuat:", ", ".join(buat(sys.argv[1])))
