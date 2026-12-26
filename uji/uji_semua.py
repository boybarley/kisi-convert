#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""Uji kisi-convert dengan model mini acak (uji/buat_contoh.py). Hanya numpy. Tidak butuh unduhan.

    python3 -I uji/uji_semua.py [FOLDER_KERJA]        # bawaan: folder sementara, dihapus bila semua lulus

Mencetak satu baris per cek dan ringkasan "N lulus, M gagal". Kode keluar 0 bila semua lulus.
"""
import glob
import importlib.machinery
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import contextlib

SINI = os.path.dirname(os.path.abspath(__file__))
AKAR = os.path.dirname(SINI)
ALAT = os.path.join(AKAR, "kisi-convert")
sys.path.insert(0, SINI)
import buat_contoh  # noqa: E402

HASIL = []


ENGINE_PALSU = r"""#!@PY@
# Pengganti bihaba-kisi untuk uji: --state-export menulis state yang benar STRUKTURNYA (nilai nol).
import json, os, struct, sys
sys.path.insert(0, "@REF@")
import kisi_ref
a = sys.argv
if "--state-export" not in a:
    sys.exit(0)
i = a.index("--state-export")
f_ids, d = a[i + 1], a[i + 2]
with open(f_ids, "rb") as f:
    raw = f.read()
ids = list(struct.unpack("<%di" % (len(raw) // 4), raw))
k = kisi_ref.Kisi(a[1], reader_minor=3)
p, t, parts = k.profile, len(ids), []
os.makedirs(d, exist_ok=True)
cc = 2 * p["nk"] * p["dk"] + p["nv"] * p["dv"]
for li, l in enumerate(k.layers):
    if l["kind"] in ("delta", "qdelta"):
        sp = [("delta.L%d" % li, "F32", [p["nv"], p["dk"], p["dv"]], 4), ("konv.L%d" % li, "F16", [cc, p["conv_k"] - 1], 2)]
    else:
        sp = [("%s.L%d" % (kv, li), "F16", [t - 1, p["kv_heads"], p["head_dim"]], 2) for kv in "kv"]
    for n, dt, sh, b in sp:
        for x in sh:
            b *= x
        with open(os.path.join(d, n + ".bin"), "wb") as f:
            f.write(bytes(b))
        parts.append({"part": n, "dtype": dt, "shape": sh})
with open(os.path.join(d, "state.json"), "w") as f:
    json.dump({"ids": ids, "engine": "uji", "precision": "f16", "cek_ids": list(range(8)),
               "cek_f32_hex": ["%08x" % struct.unpack(">I", struct.pack(">f", 8 - j))[0] for j in range(8)],
               "parts": parts}, f)
"""


def cek(nama, syarat, info=""):
    HASIL.append(bool(syarat))
    print("[%s] %s%s" % ("LULUS" if syarat else "GAGAL", nama, (" (" + info + ")") if info and not syarat else ""))


def jalan(*arg):
    p = subprocess.run([sys.executable, "-I", "-B", ALAT] + [str(a) for a in arg], capture_output=True, text=True,
                       cwd=tempfile.gettempdir())
    return p.returncode, p.stdout + p.stderr


def muat_modul():
    loader = importlib.machinery.SourceFileLoader("kisi_convert", ALAT)
    spec = importlib.util.spec_from_loader("kisi_convert", loader)
    m = importlib.util.module_from_spec(spec)
    loader.exec_module(m)
    return m


def jsn(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main(argv):
    kerja = argv[1] if len(argv) > 1 else tempfile.mkdtemp(prefix="uji_kisi_convert_")
    os.makedirs(kerja, exist_ok=True)
    c = os.path.join(kerja, "contoh")
    k = os.path.join(kerja, "keluar")
    shutil.rmtree(c, ignore_errors=True)
    shutil.rmtree(k, ignore_errors=True)
    os.makedirs(k)
    buat_contoh.buat(c)
    C = lambda n: os.path.join(c, n)
    K = lambda n: os.path.join(k, n)

    # 1. lihat
    rc, out = jalan("--versi")
    cek("versi", rc == 0 and "kisi-convert" in out, out)
    for nm, harap in (("hf_qwen35", "Qwen3.5"), ("hf_qwen3", "Qwen3 padat"), ("mlx_moe", "Qwen3.5-MoE"),
                      ("mlx_produksi", "Qwen3.5")):
        rc, out = jalan("lihat", C(nm), "--json", K(nm + ".lihat.json"))
        r = jsn(K(nm + ".lihat.json"))
        cek("lihat %s: didukung, %s" % (nm, harap), rc == 0 and r["didukung"] and r["keluarga"] == harap, out)
    r = jsn(K("hf_qwen3.lihat.json"))
    cek("lihat: lisensi dari README.md", r["lisensi"] == "apache-2.0" and r["base_model"] == "contoh/Mini-Qwen3",
        str(r.get("lisensi")))
    with open(K("m.gguf"), "wb") as f:
        f.write(b"GGUF\x03\x00\x00\x00" + bytes(64))
    rc, out = jalan("lihat", K("m.gguf"))
    cek("lihat GGUF: tidak didukung, kode 1", rc == 1 and "GGUF belum didukung" in out, out)
    rc, out = jalan("lihat", os.path.join(C("hf_qwen35"), "model.safetensors"))
    cek("lihat satu berkas safetensors: minta foldernya", rc == 1 and "Beri foldernya" in out, out)
    llama = K("llama")
    shutil.copytree(C("hf_qwen35"), llama)
    with open(os.path.join(llama, "config.json"), "w") as f:
        json.dump({"model_type": "llama", "hidden_size": 128}, f)
    rc, out = jalan(llama, K("llama.kisi4"))
    cek("model_type llama: ditolak, tanpa keluaran", rc == 1 and "belum didukung" in out and
        not os.path.exists(K("llama.kisi4")), out)
    rc, out = jalan("lihat", K("tidak_ada"))
    cek("lihat folder yang tidak ada: kode 1", rc == 1, out)

    # 2. konversi HF
    rc, out = jalan(C("hf_qwen35"), K("q35.kisi4"), "--uji", "--json", K("q35.json"))
    j = jsn(K("q35.json"))
    cek("HF Qwen3.5 asli profil 2: lulus, semua tensor sama byte", rc == 0 and j["lulus"] and
        j["isi"]["tensor_byte_sama"] == 108 and j["keluaran"]["minor"] == 3, out)
    cek("HF Qwen3.5 asli: logit identik bit (selisih 0)", j.get("uji", {}).get("selisih_maks") == 0.0 and
        j["uji"]["argmax_sama"] == 1.0, json.dumps(j.get("uji")))
    rc, out = jalan("periksa", K("q35.kisi4"))
    cek("periksa hasil HF: lulus", rc == 0 and "LULUS" in out, out)
    rc, out = jalan(C("hf_qwen35_bf16"), K("q35bf.kisi4"), "--profil", "1", "--uji")
    cek("HF Qwen3.5 BF16 profil 1 (KISI 4.2): lulus dan logit identik", rc == 0 and "minor 2" in out and
        "identik bit" in out, out)
    for pres, grup in (("q4", "64"), ("q8", "32"), ("q3", "128")):
        rc, out = jalan(C("hf_qwen35"), K("q35_%s.kisi4" % pres), "--presisi", pres, "--grup", grup, "--json",
                        K("q35_%s.json" % pres))
        j = jsn(K("q35_%s.json" % pres))
        cek("HF Qwen3.5 %s grup %s: QPACK dalam batas kuantisasi" % (pres, grup),
            rc == 0 and j["isi"]["tensor_qpack_dalam_batas"] > 0 and j["isi"]["galat_qpack_maks_per_batas"] <= 1, out)
    for pres in ("q5", "q6", "q8"):     # sumber BF16: skala BF16 dibulatkan, batas harus memperhitungkannya
        rc, out = jalan(C("hf_qwen35_bf16"), K("bf_%s.kisi4" % pres), "--presisi", pres)
        cek("HF Qwen3.5 BF16 %s: QPACK dalam batas (pembulatan skala BF16)" % pres, rc == 0, out)
    rc, out = jalan("uji", C("hf_qwen35"), K("q35_q8.kisi4"))
    cek("uji logit q8: dijalankan sebagai informasi", rc == 0 and "presisi QPACK" in out, out)
    rc, out = jalan(C("hf_qwen3"), K("q3.kisi4"), "--json", K("q3.json"), "--nama", "Mini-Qwen3-KISI",
                    "--pembuat", "Penguji")
    j = jsn(K("q3.json"))
    cek("HF Qwen3 padat: lulus", rc == 0 and j["isi"]["tensor_byte_sama"] == 69, out)
    m = muat_modul()
    kk = m.buka_kisi(K("q3.kisi4"))
    prov = kk.provenance
    kk.close()
    cek("kartu asal-usul: lisensi, base_model, nama, pembuat, alat", prov.get("license") == "apache-2.0" and
        prov.get("base_model") == "contoh/Mini-Qwen3" and prov.get("name") == "Mini-Qwen3-KISI" and
        prov.get("packaged_by") == "Penguji" and prov.get("converted_with", "").startswith("kisi-convert"),
        json.dumps(prov)[:300])
    with open(K("kartu.json"), "w") as f:
        json.dump({"license": "mit", "catatan": "dari --kartu"}, f)
    rc, out = jalan(C("hf_qwen3"), K("q3b.kisi4"), "--kartu", K("kartu.json"))
    kk = m.buka_kisi(K("q3b.kisi4"))
    prov = kk.provenance
    kk.close()
    cek("--kartu menimpa isian otomatis", rc == 0 and prov.get("license") == "mit" and
        prov.get("catatan") == "dari --kartu", json.dumps(prov)[:300])
    rc, out = jalan(C("hf_visi"), K("visi_buang.kisi4"), "--json", K("visi_buang.json"))
    j = jsn(K("visi_buang.json"))
    cek("HF dengan visi, --visi buang (bawaan): 33 tensor visi tidak ikut", rc == 0 and
        j["isi"]["tidak_ikut"].get("visi") == 33, out)
    rc, out = jalan(C("hf_visi"), K("visi_bawa.kisi4"), "--visi", "bawa", "--json", K("visi_bawa.json"))
    j = jsn(K("visi_bawa.json"))
    cek("HF dengan visi, --visi bawa: semua 88 tensor ikut", rc == 0 and j["isi"]["tensor_byte_sama"] == 88 and
        not j["isi"]["tidak_ikut"], out)

    # 3. konversi MLX
    rc, out = jalan(C("mlx_moe"), K("moe.kisi4"), "--json", K("moe.json"))
    j = jsn(K("moe.json"))
    cek("MLX MoE 4 bit: lulus, 92 tensor sama byte, 4 berkas tertanam", rc == 0 and
        j["isi"]["tensor_byte_sama"] == 92 and len(j["berkas_ikut"]) == 4, out)
    rc, out = jalan(C("mlx_produksi"), K("prod.kisi4"), "--shard", "0.01")
    shard = sorted(glob.glob(K("prod-*.kisi4s")))
    cek("MLX --shard 0.01: berkas utama + 3 shard", rc == 0 and len(shard) == 3, out)
    rc, out = jalan("periksa", K("prod.kisi4"))
    cek("periksa hasil bershard: lulus", rc == 0, out)
    rc, out = jalan(C("mlx_produksi"), K("prod.kisi4"), "--shard", "0.01")
    cek("keluaran sudah ada tanpa --timpa: kode 2, berkas lama utuh", rc == 2 and "--timpa" in out and
        len(glob.glob(K("prod-*.kisi4s"))) == 3, out)
    rc, out = jalan(C("mlx_produksi"), K("prod.kisi4"), "--shard", "0.02", "--timpa")
    sisa = sorted(glob.glob(K("prod-*.kisi4s")))
    rc2, out2 = jalan("periksa", K("prod.kisi4"))
    cek("--timpa dengan shard lebih sedikit: shard lama dibersihkan, periksa lulus",
        rc == 0 and len(sisa) == 2 and rc2 == 0, out + out2)
    rc, out = jalan(C("mlx_produksi"), K("x.kisi4"), "--presisi", "q4")
    cek("--presisi q4 untuk sumber MLX: kode 2", rc == 2 and not os.path.exists(K("x.kisi4")), out)
    rc, out = jalan(C("hf_qwen35"), K("x.kisi4"), "--shard", "1")
    cek("--shard untuk sumber HF: kode 2", rc == 2, out)
    rc, out = jalan(C("mlx_produksi"), K("mtp.kisi4"), "--mtp-dari", C("hf_mtp_untuk_mlx"), "--json", K("mtp.json"))
    kk = m.buka_kisi(K("mtp.kisi4"))
    n_mtp = sum(1 for n in kk.tensors if n.startswith("mtp.") and not n.endswith((".scales", ".biases")))
    kk.close()
    cek("MLX --mtp-dari folder HF: 15 tensor MTP ikut dan dicek", rc == 0 and n_mtp == 15 and
        "15/15" in out, out)
    cek("MLX --mtp-dari: peringatan base tidak cocok dicetak", "kepala MTP dari --mtp-dari tidak terbukti" in out, out)

    # 4. jalan di bihaba-serve (tabel tinjauan bihaba-serve 18 Des 2026)
    for nm, harap in (("hf_qwen35_bf16", "ya"), ("mlx_moe", "head_dim 128"), ("mlx_produksi", "ya"),
                      ("hf_qwen3", "family 2"), ("hf_qwen35", "matriks F32")):
        rc, out = jalan("lihat", C(nm))
        cek("lihat %s: Jalan di bihaba-serve %s" % (nm, harap),
            ("Jalan di bihaba-serve: ya" in out) if harap == "ya" else
            ("Jalan di bihaba-serve: belum" in out and harap in out), out)
    for arg, harap in (((C("hf_qwen35_bf16"), K("sv_q4.kisi4"), "--presisi", "q4"), "ya"),
                       ((C("hf_qwen35_bf16"), K("sv_q6.kisi4"), "--presisi", "q6"), "QPACK 6-bit"),
                       ((C("hf_qwen35_bf16"), K("sv_g128.kisi4"), "--presisi", "q4", "--grup", "128"), "grup 128"),
                       ((C("mlx_produksi"), K("sv_shard.kisi4"), "--shard", "0.01"), "ber-shard"),
                       ((C("hf_qwen3"), K("sv_q3.kisi4")), "family 2")):
        rc, out = jalan(*(arg + ("--json", K("sv.json"))))
        j = jsn(K("sv.json"))
        ok = j["bihaba_serve"]["jalan"] if harap == "ya" else \
            (not j["bihaba_serve"]["jalan"] and harap in " ".join(j["bihaba_serve"]["alasan"]))
        cek("konversi %s: tetap ditulis, Jalan di bihaba-serve %s" % (os.path.basename(arg[1]), harap),
            rc == 0 and os.path.exists(arg[1]) and ok and "Jalan di bihaba-serve" in out, out)
    rc, out = jalan("periksa", K("sv_q6.kisi4"))
    cek("periksa: baris Jalan di bihaba-serve ikut dicetak", rc == 0 and "belum (QPACK 6-bit" in out, out)

    # 4b. batas engine 0.3.1 (bihaba-serve 18 Des 2026): head_dim 256, RoPE linear / YaRN truncate mati, MoE tanpa
    #     expert bersama atau tanpa norm_topk, ekstensi Qwen4. Varian dibuat dengan mengubah config.json saja.
    def varian(asal, nama, ubah):
        d = C(nama)
        shutil.copytree(C(asal), d)
        with open(os.path.join(d, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        ubah(cfg.get("text_config", cfg))
        with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f)

    def rope(rp):
        def ubah(t):
            t.pop("rope_scaling", None)
            b = {x: y for x, y in (t.get("rope_parameters") or {}).items() if x != "type"}
            b.update(rp)
            t["rope_parameters"] = b
        return ubah
    yarn = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 4096}
    varian("hf_qwen35_bf16", "v_linear", rope({"rope_type": "linear", "factor": 2.0}))
    varian("hf_qwen35_bf16", "v_yarn", rope(yarn))
    varian("hf_qwen35_bf16", "v_yarn_mati", rope(dict(yarn, truncate=False)))
    varian("mlx_moe", "v_moe_tanpa_shared", lambda t: t.update(shared_expert_intermediate_size=0))
    varian("mlx_moe", "v_moe_tanpa_ntk", lambda t: t.update(norm_topk_prob=False))
    for nm, harap in (("v_linear", "RoPE linear"), ("v_yarn", "ya"), ("v_yarn_mati", "YaRN dengan truncate mati"),
                      ("v_moe_tanpa_shared", "MoE tanpa expert bersama"), ("v_moe_tanpa_ntk", "MoE tanpa norm_topk"),
                      ("hf_qwen3", "head_dim 48")):
        rc, out = jalan("lihat", C(nm))
        cek("lihat %s: Jalan di bihaba-serve %s" % (nm, harap),
            ("Jalan di bihaba-serve: ya" in out) if harap == "ya" else
            ("Jalan di bihaba-serve: belum" in out and harap in out), out)
    # dari berkas: profil 2 membawa RoPE di blok versi 2; profil 1 lewat config.json tertanam (seperti engine)
    for arg, harap in (((C("v_yarn"), K("sv_yarn.kisi4"), "--presisi", "q4"), "ya"),
                       ((C("v_yarn"), K("sv_yarn_p1.kisi4"), "--presisi", "q4", "--profil", "1"), "ya"),
                       ((C("v_yarn_mati"), K("sv_yarn_mati.kisi4"), "--presisi", "q4"), "truncate mati"),
                       ((C("v_yarn_mati"), K("sv_yarn_mati_p1.kisi4"), "--presisi", "q4", "--profil", "1"),
                        "truncate mati"),
                       ((C("v_linear"), K("sv_linear_p1.kisi4"), "--presisi", "q4", "--profil", "1"), "RoPE linear"),
                       ((C("v_moe_tanpa_ntk"), K("sv_moe_ntk.kisi4")), "tanpa norm_topk"),
                       ((C("v_moe_tanpa_shared"), K("sv_moe_shared.kisi4")), "tanpa expert bersama")):
        rc, out = jalan(*(arg + ("--json", K("sv.json"))))
        j = jsn(K("sv.json")) if rc == 0 else {"bihaba_serve": {"jalan": None, "alasan": []}}
        ok = j["bihaba_serve"]["jalan"] is True if harap == "ya" else \
            (j["bihaba_serve"]["jalan"] is False and harap in " ".join(j["bihaba_serve"]["alasan"]))
        cek("konversi %s: Jalan di bihaba-serve %s" % (os.path.basename(arg[1]), harap), rc == 0 and ok, out)
        rc, out = jalan("periksa", arg[1])
        cek("periksa %s: %s" % (os.path.basename(arg[1]), harap),
            rc == 0 and (("Jalan di bihaba-serve: ya" in out) if harap == "ya" else harap in out), out)
    # aturan langsung, untuk kasus yang tidak ada di contoh mini
    jds = m.jalan_di_serve
    moe_baik = {"head_dim": 256, "rope": "default", "moe": {"shared_ffn": 512, "norm_topk": 1}}
    cek("aturan: MoE head_dim 256 dengan expert bersama dan norm_topk jalan", jds("qwen_moe_hybrid", [], 0, moe_baik) == [])
    cek("aturan: ekstensi Qwen4 ditolak",
        any("ekstensi Qwen4 (hc, PLE)" in x for x in jds("qwen_moe_hybrid", [], 0, dict(moe_baik, ekstensi=["hc", "PLE"]))))
    cek("aturan: YaRN dengan truncate jalan, tanpa truncate ditolak",
        jds(1, [], 0, {"head_dim": 256, "rope": "yarn", "yarn_truncate": True}) == [] and
        jds(1, [], 0, {"head_dim": 256, "rope": "yarn", "yarn_truncate": False}) != [])

    # 5. kerusakan harus tertangkap
    asli_baca = m.kisi_konversi.baca_safetensors
    asli_konv = m.kisi_konversi.konversi

    def konversi_rusak(argv, ubah):
        def baca_rusak(folder):
            st = asli_baca(folder)
            n = sorted(x for x in st if "mlp.down_proj" in x)[0]
            dt, sh, data = st[n]
            b = bytearray(data)
            ubah(b)
            st[n] = (dt, sh, bytes(b))
            return st

        def konv_rusak(*a, **kw):
            m.kisi_konversi.baca_safetensors = baca_rusak
            try:
                return asli_konv(*a, **kw)
            finally:
                m.kisi_konversi.baca_safetensors = asli_baca

        m.kisi_konversi.konversi = konv_rusak
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc = m.main(["kisi-convert"] + argv)
        finally:
            m.kisi_konversi.konversi = asli_konv
        return rc, buf.getvalue()

    rc, out = konversi_rusak([C("hf_qwen35"), K("rusak.kisi4")], lambda b: b.__setitem__(0, b[0] ^ 0x01))
    cek("konverter salin 1 bit salah: cek isi menangkap, tidak ada keluaran", rc == 1 and "byte beda" in out and
        not os.path.exists(K("rusak.kisi4")), out)
    rc, out = konversi_rusak([C("hf_qwen35_bf16"), K("rusak_q4.kisi4"), "--presisi", "q4"],
                             lambda b: b.__setitem__(slice(0, 2), b"\xc8\x42"))   # elemen pertama = 100.0 (BF16)
    cek("konverter kuantisasi dari nilai salah: cek nilai QPACK menangkap", rc == 1 and "terlalu jauh" in out and
        not os.path.exists(K("rusak_q4.kisi4")), out)

    with open(K("q35.kisi4"), "rb") as f:
        data = bytearray(f.read())
    data[-100] ^= 0x01
    with open(K("q35_rusak.kisi4"), "wb") as f:
        f.write(data)
    rc, out = jalan("periksa", K("q35_rusak.kisi4"))
    cek("periksa berkas dengan 1 bit dibalik: GAGAL", rc == 1 and "GAGAL" in out, out)
    # 8b. Qwen4 MoE (MLX): family 3 dengan ekstensi, nama MLX dipertahankan (lampiran A.3), visi ikut dengan --visi bawa
    rc, out = jalan("lihat", C("mlx_qwen4"), "--json", K("q4.lihat.json"))
    r = jsn(K("q4.lihat.json"))
    cek("lihat mlx_qwen4: didukung, Qwen4-MoE, visi 6 tensor", rc == 0 and r["didukung"] and
        r["keluarga"] == "Qwen4-MoE" and r["visi"] == 6, out)
    rc, out = jalan(C("mlx_qwen4"), K("q4.kisi4"), "--visi", "bawa", "--json", K("q4.json"))
    j = jsn(K("q4.json")) if os.path.exists(K("q4.json")) else {}
    cek("Qwen4 --visi bawa: lulus, semua 155 tensor sumber sama byte (teks + visi)", rc == 0 and j.get("lulus") and
        j["isi"]["tensor_byte_sama"] == 155, out)
    if rc == 0:
        k4 = m.buka_kisi(K("q4.kisi4"))
        p4 = k4.profile
        cek("Qwen4: profil family 3 terisi dari config (hc, PLE, n-gram, indexer, output gate)",
            p4["family"] == "qwen_moe_hybrid" and (p4["hc_count"], p4["hc_lowrank"], p4["ple_dim"], p4["ngram_size"],
            p4["heads_per_ngram"], p4["ix_heads"], p4["ix_kv_heads"], p4["ix_head_dim"], p4["ix_budget"],
            p4["ix_compress"], p4["ngram_vocab_base"], p4["output_gate"]) == (4, 64, 256, 3, 2, 4, 1, 32, 64, 4, 1024, 1)
            and p4["ple_layers"] == [0], str({x: p4.get(x) for x in ("hc_count", "ple_layers", "ix_budget")}))
        nama = set(k4.tensors)
        cek("Qwen4: tensor ekstensi bernama MLX, tanpa n1/n2/norm_akhir",
            {"L0.attn_hyper_connection.input_mix_weight_down", "L1.self_attn.indexer.index_qk_proj",
             "L0.ple.ple_embedding.ngram_embedding.3", "hyper_connection_mixer.input_mix_weight_up"} <= nama and
            not any(n.endswith((".n1", ".n2")) or n == "norm_akhir" for n in nama), "")
        cek("Qwen4: baris Jalan di bihaba-serve tidak menolak ekstensi (mini: hanya head_dim 128)",
            "ekstensi Qwen4" not in out and "head_dim 128" in out, out)
        cek("Qwen4 --visi bawa: preprocessor_config.json ikut tertanam (praproses gambar)",
            "preprocessor_config.json" in k4.files, str(sorted(k4.files)))
        k4.close()
    rc, out = jalan(C("mlx_qwen4"), K("q4_buang.kisi4"))
    cek("Qwen4 --visi buang (bawaan): lulus, 6 tensor visi tidak ikut", rc == 0 and "visi 6 tensor" in out, out)
    if rc == 0:
        kb = m.buka_kisi(K("q4_buang.kisi4"))
        cek("Qwen4 --visi buang: preprocessor_config.json tidak ikut", "preprocessor_config.json" not in kb.files,
            str(sorted(kb.files)))
        kb.close()
    def q4_varian(nama, ubah):
        d = K(nama)
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(C("mlx_qwen4"), d)
        c = jsn(os.path.join(d, "config.json"))
        ubah(c["text_config"])
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(c, f)
        return d
    rc, out = jalan(q4_varian("q4_seed", lambda t: t.update(seed=7)), K("q4_seed.kisi4"))
    cek("Qwen4 seed n-gram selain 1234: ditolak, tanpa keluaran (4.3.3)", rc == 1 and "1234" in out and
        not os.path.exists(K("q4_seed.kisi4")), out)
    rc, out = jalan(q4_varian("q4_silu", lambda t: t.update(output_gate_type="silu")), K("q4_silu.kisi4"))
    k5 = m.buka_kisi(K("q4_silu.kisi4")) if rc == 0 else None
    cek("Qwen4 output_gate_type silu: lulus, profil output_gate 0 (4.3.3)", k5 is not None and
        k5.profile["output_gate"] == 0, out)
    if k5 is not None:
        k5.close()
    rc, out = jalan(q4_varian("q4_tabel", lambda t: t.update(heads_per_ngram=3)), K("q4_tabel.kisi4"))
    cek("Qwen4 tabel n-gram kurang: ditolak, tanpa keluaran", rc == 1 and "tabel n-gram" in out and
        not os.path.exists(K("q4_tabel.kisi4")), out)
    rc, out = jalan(C("mlx_qwen4"), K("q4_state.kisi4"), "--state", K("tidak_ada.json"))
    cek("Qwen4 --state: ditolak sebelum menulis", rc == 2 and not os.path.exists(K("q4_state.kisi4")), out)

    # 9. bihaba-serve: state, uji diri, uji engine. Engine pengganti menulis state yang BENAR STRUKTURNYA (nilai nol);
    #    nilai asli dan cek kelas 1/3 hanya bisa diuji di Mac dengan bihaba-kisi (mac/bukti_serve.sh).
    asli = os.environ.get("BIHABA_SERVE_HOME") or os.path.expanduser("~/bihaba-serve")
    if not os.path.isdir(os.path.join(asli, "python", "bihaba_serve")):
        print("[LEWAT] uji state/uji diri: python/bihaba_serve tidak ditemukan (set BIHABA_SERVE_HOME)")
    else:
        palsu = os.path.join(kerja, "serve_palsu")
        shutil.rmtree(palsu, ignore_errors=True)
        os.makedirs(os.path.join(palsu, "build"))
        os.symlink(os.path.join(os.path.abspath(asli), "python"), os.path.join(palsu, "python"))
        eng = os.path.join(palsu, "build", "bihaba-kisi")
        with open(eng, "w") as f:
            f.write(ENGINE_PALSU.replace("@PY@", sys.executable).replace(
                "@REF@", os.path.join(os.path.dirname(os.path.abspath(ALAT)), "vendor", "ref")))
        os.chmod(eng, 0o755)
        persona = K("persona.json")
        with open(persona, "w") as f:
            json.dump({"persona": [{"nama": "cs", "sistem": "Kamu asisten layanan pelanggan. Jawab singkat dan sopan "
                                    "dalam bahasa Indonesia, jangan mengarang harga."},
                                   {"nama": "guru", "sistem": "Kamu guru matematika yang sabar. Jelaskan langkah demi "
                                    "langkah dengan contoh sederhana."}]}, f)
        rc, out = jalan(C("mlx_produksi"), K("st.kisi4"), "--state", persona, "--serve", palsu)
        m = muat_modul()
        st = m.buka_kisi(K("st.kisi4")) if rc == 0 else None
        cek("--state: dua state tertanam, pembaca acuan menyatakan ok", st is not None and
            st.states() == {"cs": "ok", "guru": "ok"}, out)
        if st is not None:
            jalan(C("mlx_produksi"), K("st_dasar.kisi4"))
            b = m.buka_kisi(K("st_dasar.kisi4"))
            cek("--state: value_root dan semua tensor model sama dengan konversi tanpa state", (
                st.value_root() == b.value_root() and all(st.tensors[n]["sha256"] == t["sha256"]
                                                          for n, t in b.tensors.items())), "")
            st.close()
            b.close()
        rc, out = jalan(C("hf_qwen3"), K("st_bad.kisi4"), "--state", persona, "--serve", palsu)
        cek("--state untuk Qwen3 padat: ditolak sebelum menulis, kode 2", rc == 2 and "Qwen3.5-MoE" in out and
            not os.path.exists(K("st_bad.kisi4")), out)
        rc, out = jalan(C("mlx_produksi"), K("st_bad.kisi4"), "--state", persona, "--profil", "1")
        cek("--state dengan --profil 1: ditolak", rc == 2 and "--profil 2" in out, out)
        with open(K("persona_bad.json"), "w") as f:
            json.dump({"persona": [{"nama": "Bukan Nama", "sistem": "x"}]}, f)
        rc, out = jalan(C("mlx_produksi"), K("st_bad.kisi4"), "--state", K("persona_bad.json"), "--serve", palsu)
        cek("--state nama tidak sah: ditolak, tanpa keluaran", rc != 0 and not os.path.exists(K("st_bad.kisi4")), out)
        rc, out = jalan(C("hf_qwen35"), K("st_bad.kisi4"), "--state", persona, "--serve", palsu)
        cek("--state tanpa tokenizer tertanam: ditolak, tanpa keluaran", rc == 1 and
            not os.path.exists(K("st_bad.kisi4")), out)
        rc, out = jalan(C("mlx_produksi"), K("self.kisi4"), "--selftest", "--serve", palsu)
        st = m.buka_kisi(K("self.kisi4")) if rc == 0 else None
        ok = st is not None and st.selftest is not None and st.selftest["generate"][0]["atol"] > 0 and \
            len(st.selftest["generate"][0]["greedy_ids"]) == 16
        cek("--selftest: uji diri tertanam (bagian 19), 16 langkah", ok, out)
        if st is not None:
            st.close()

    # 8c. Inkling 2 (MLX, mlx-vlm): KISI 4.4 minor 4, profil keluarga 4, drafter tidak ditulis (spek 4.4 bagian 3.4)
    rc, out = jalan("lihat", C("mlx_inkling"), "--json", K("ink.lihat.json"))
    r = jsn(K("ink.lihat.json"))
    cek("lihat mlx_inkling: didukung, Inkling 2, visi 2 tensor, drafter 4 tensor, Jalan di bihaba-serve ya",
        rc == 0 and r["didukung"] and r["keluarga"] == "Inkling 2" and r["visi"] == 2 and r["drafter"] == 4 and
        r["mode_kuantisasi"] == ["affine", "nvfp4"] and "Jalan di bihaba-serve: ya" in out, out)
    rc, out = jalan(C("mlx_inkling"), K("ink.kisi4"), "--json", K("ink.json"))
    j = jsn(K("ink.json")) if os.path.exists(K("ink.json")) else {}
    n_sumber = 2 + 3 + 3 * (1 + 3 + 3) + 2           # emb, norm; lm_head x3; per lapis norm + q x3 + expert x3; visi
    cek("Inkling: lulus, KISI 4.4.0 minor 4, semua %d tensor sumber selain drafter sama byte" % n_sumber,
        rc == 0 and j.get("lulus") and j["keluaran"]["minor"] == 4 and j["keluaran"]["spek"] == "4.4.0" and
        j["isi"]["tensor_byte_sama"] == n_sumber and "KISI 4.4.0 (minor 4)" in out, out)
    cek("Inkling: drafter blok tidak ikut, disebut di ringkasan", "drafter blok (KISI 4.4 bagian 3.4) 4 tensor" in out, out)
    if rc == 0:
        ki = m.buka_kisi(K("ink.kisi4"))
        p = ki.profile
        g = ki.tensors.get("L0.mlp.switch_mlp.gate_proj", {})
        cek("Inkling: profil keluarga 4 dari config (lapis, loop, jendela, EOS, sampling)",
            p["family"] == "inkling2_loop" and p["local_layers"] == [0, 2] and p["window"] == 16 and
            (p["loop_start"], p["loop_end"], p["loop_passes"], p["loop_gate_rank"]) == (1, 2, 3, 8) and
            p.get("eos_ids") == [2, 3] and abs(p.get("temperature", 0) - 0.7) < 1e-6, str(p))
        cek("Inkling: expert nvfp4 dengan weight_scale_2 sebagai skala global",
            g.get("dtype") == "QPACK" and g.get("qbits") == 4 and g.get("qgroup") == 16 and
            "L0.mlp.switch_mlp.gate_proj.weight_scale_2" in ki.tensors, str(g))
        cek("Inkling: config, preprocessor_config dan templat chat tertanam",
            {"config.json", "preprocessor_config.json", "chat_template.jinja"} <= set(ki.files), str(sorted(ki.files)))
        cek("Inkling: tensor >= 16 KiB rata 16 KiB (dimuat tanpa salinan)", not m.cek_rata(ki) and
            any(t["bytes"] >= 16384 for t in ki.tensors.values()), str(m.cek_rata(ki)))
        prov = ki.provenance or {}
        cek("Inkling: kartu asal-usul memakai lisensi README dan mencatat drafter",
            prov.get("license") == "apache-2.0" and "drafter" in str((prov.get("profile_v2") or {}).get("mtp_dropped")),
            str(prov)[:300])
        ki.close()
    rc, out = jalan("periksa", K("ink.kisi4"))
    cek("periksa Inkling: lulus, KISI 4.4.0, Jalan di bihaba-serve ya",
        rc == 0 and "KISI 4.4.0 (minor 4" in out and "Jalan di bihaba-serve: ya" in out, out)
    for arg, nm in ((["--visi", "buang"], "--visi buang"), (["--profil", "1"], "--profil 1"),
                    (["--mtp-dari", C("hf_mtp_untuk_mlx")], "--mtp-dari")):
        rc, out = jalan(C("mlx_inkling"), K("ink_x.kisi4"), *arg)
        cek("Inkling %s: ditolak sebelum menulis, kode 2" % nm, rc == 2 and not os.path.exists(K("ink_x.kisi4")), out)

    sisa_tmp = glob.glob(os.path.join(k, ".kisi-convert-*"))
    cek("tidak ada folder sementara tertinggal", not sisa_tmp, str(sisa_tmp))

    n_lulus, n_gagal = sum(HASIL), len(HASIL) - sum(HASIL)
    print("%d lulus, %d gagal" % (n_lulus, n_gagal))
    if n_gagal == 0 and len(argv) <= 1:
        shutil.rmtree(kerja, ignore_errors=True)
    return 0 if n_gagal == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
