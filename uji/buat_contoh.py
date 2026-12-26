#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""Folder model mini untuk menguji kisi-convert, dibuat dari uji/contoh_spek.json (nama, dtype dan bentuk tensor +
berkas teks kecil). Bobot acak dan deterministik (bukan model terlatih). Hanya numpy.

    python3 -I uji/buat_contoh.py FOLDER_KELUAR             # semua contoh
    python3 -I uji/buat_contoh.py --spek FOLDER... > spek.json   # (pembuat) ambil spek dari folder model yang ada

Contoh: hf_qwen35 (Qwen3.5 F32), hf_qwen35_bf16 (BF16, bentuk asli), hf_qwen3 (Qwen3 padat), hf_visi (Qwen3.5 +
menara visi), mlx_moe (MLX 4 bit MoE + tokenizer), mlx_produksi (MLX 4 bit, MTP di config), hf_mtp_untuk_mlx (folder
HF yang hanya membawa kepala MTP, bentuk cocok dengan mlx_produksi, untuk --mtp-dari), mlx_inkling (Inkling 2 kecil
bentuk mlx-vlm: affine 4 bit, expert nvfp4 dengan weight_scale_2, menara visi, drafter blok; dibuat oleh buat_inkling).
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


INKLING_TC = {"model_type": "inkling2", "num_hidden_layers": 3, "hidden_size": 64, "vocab_size": 320,
              "n_routed_experts": 4, "num_experts_per_tok": 2, "n_shared_experts": 0, "intermediate_size": 32,
              "head_dim": 16, "num_attention_heads": 4, "num_key_value_heads": 2, "sconv_kernel_size": 4,
              "model_max_length": 4096, "rms_norm_eps": 1e-6, "local_layer_ids": [0, 2], "sliding_window_size": 16,
              "loop_config": {"core_start": 1, "core_end": 2, "num_passes": 3, "gate_rank": 8}, "d_rel": 4,
              "rel_extent": 16, "n_layers_per_attn_res_block": 2, "attn_res_normalize_values": True,
              "unpadded_vocab_size": 300, "log_scaling_n_floor": 8192, "use_gate_bias": True,
              "use_value_norm_no_gamma": True, "final_logit_softcapping": 30.0, "mlp_gate_softcap": 4.0,
              "mlp_up_softcap": 25.0, "route_scale": 8.0, "log_scaling_alpha": 0.1, "qk_l2_clip_threshold": 22.6,
              "rel_l2_clip_threshold": 8.0, "eos_token_id": 2}


def buat_inkling(d, rng):
    """Inkling 2 mini (inkling2_loop) seperti keluaran mlx-vlm: bobot U32 affine 4 bit grup 64 dengan skala/bias BF16,
    expert switch_mlp nvfp4 (skala U8 e4m3 grup 16, weight_scale_2 F32 per expert), menara visi BF16, dan tensor
    drafter blok (layers.*, markov_head.*, norm.weight) yang tidak ikut ke KISI 4.4."""
    os.makedirs(d, exist_ok=True)
    D, V, E, FF = 64, 320, 4, 32
    bf = lambda *s: ("BF16", list(s), _bf16(rng.normal(0, 0.05, int(np.prod(s)))).tobytes())
    u32 = lambda *s: ("U32", list(s), rng.integers(0, 2 ** 32, int(np.prod(s)), dtype=np.uint64).astype("<u4").tobytes())
    u8 = lambda *s: ("U8", list(s), rng.integers(0x30, 0x40, int(np.prod(s)), dtype=np.uint8).tobytes())
    f32 = lambda *s: ("F32", list(s), rng.uniform(0.5, 2.0, int(np.prod(s))).astype("<f4").tobytes())
    t, q = {}, {"bits": 4, "group_size": 64, "mode": "affine"}

    def affine(nama, rows, cols):
        t[nama + ".weight"], t[nama + ".scales"], t[nama + ".biases"] = u32(rows, cols // 8), bf(rows, cols // 64), \
            bf(rows, cols // 64)
    lm = "language_model.model."
    t[lm + "embed_tokens.weight"] = bf(V, D)
    t[lm + "norm.weight"] = bf(D)
    affine("language_model.lm_head", V, D)
    for i in range(3):
        p = lm + "layers.%d." % i
        t[p + "input_layernorm.weight"] = bf(D)
        affine(p + "self_attn.q_proj", D, D)
        g = p + "mlp.switch_mlp.gate_proj"
        t[g + ".weight"], t[g + ".scales"], t[g + ".weight_scale_2"] = u32(E, FF, D // 8), u8(E, FF, D // 16), f32(E)
        q[g] = {"mode": "nvfp4", "bits": 4, "group_size": 16}
    t["vision_tower.patch_embed.proj.weight"] = bf(32, 48)
    t["vision_tower.blocks.0.norm1.weight"] = bf(32)
    for n in ("layers.0.self_attn.q_proj.weight", "markov_head.weight", "norm.weight", "mask_embed"):
        t[n] = bf(16, 8)
    hdr, data, off = {}, [], 0
    for nama in sorted(t):
        dt, sh, b = t[nama]
        hdr[nama] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(b)]}
        data.append(b)
        off += len(b)
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(os.path.join(d, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(data))
    cfg = {"model_type": "inkling2_loop", "text_config": INKLING_TC, "vision_config": {"hidden_size": 32, "patch_size": 4},
           "mtp_config": {"num_hidden_layers": 3}, "eos_token_id": 2, "quantization": q}
    teks = {"config.json": json.dumps(cfg, indent=1),
            "generation_config.json": json.dumps({"eos_token_id": [2, 3], "temperature": 0.7, "top_p": 0.95}),
            "preprocessor_config.json": json.dumps({"patch_size": 4, "image_mean": [0.5, 0.5, 0.5]}),
            "chat_template.jinja": "{% for m in messages %}{{ m.content }}{% endfor %}",
            "README.md": "---\nlicense: apache-2.0\n---\nInkling 2 mini, bobot acak untuk uji kisi-convert.\n"}
    for nm, s in teks.items():
        with open(os.path.join(d, nm), "w", encoding="utf-8") as f:
            f.write(s)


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
    buat_inkling(os.path.join(keluar, "mlx_inkling"), np.random.default_rng(20261227))
    return sorted(sp) + ["mlx_inkling"]


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--spek":
        json.dump(spek(sys.argv[2:]), sys.stdout, ensure_ascii=False, indent=0)
        sys.exit(0)
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        print(__doc__)
        sys.exit(2)
    print("dibuat:", ", ".join(buat(sys.argv[1])))
