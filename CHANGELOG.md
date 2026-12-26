# Perubahan kisi-convert

## 0.5.0 (27 Des 2026)

Arsip Zenodo: https://doi.org/10.5281/zenodo.25662735

- **Inkling 2 menjadi satu berkas KISI 4.4.** Checkpoint MLX `inkling2_loop` (mlx-vlm) ditulis sebagai KISI minor 4
  dengan profil keluarga 4 (spesifikasi 4.4.0): bobot affine dan nvfp4 beserta `weight_scale_2` disalin byte demi
  byte, menara visi selalu ikut bersama `preprocessor_config.json` atau `processor_config.json`. Drafter blok di
  checkpoint tidak ditulis karena belum ada implementasi rujukan (KISI 4.4 bagian 3.4), dan dicatat di kartu
  asal-usul. `lihat` menyebutnya, cek sesudah konversi memastikan setiap tensor lain sama byte dengan sumbernya, dan
  `--visi buang`, `--profil`, `--mtp-dari`, `--state` serta `--selftest` ditolak sebelum menulis.
- Vendor dari kisi-format `b27f1e3` (spesifikasi 4.4.0): pembaca referensi membaca minor 4, dan `mlx_ke_kisi.py`
  0.5.2 menaruh setiap tensor 16 KiB ke atas pada batas 16 KiB untuk semua keluarga (rekomendasi penulis 4.4), supaya
  engine memetakannya tanpa salin. Cek sesudah konversi kini memeriksa itu juga. Isi dan nilai berkas Qwen tidak
  berubah; hanya letak tensor di dalam berkas.
- `periksa` dan ringkasan menyebut versi spesifikasi per minor: 4.2, 4.3.4 atau 4.4.0.
- Diuji di bihaba-serve 1.10.0 pada Apple M1 Max (64 GB): Inkling 2 Mini 4-bit, 1855 tensor; dari `.kisi4` 64/64 token
  greedy sama dengan folder MLX-nya pada empat prompt (prosa, chat, kode, gambar) dengan keadaan engine identik byte,
  dimuat 0,2 s dibanding 2,2 s tanpa menyalin bobot.
- Model mini Inkling 2 dan 12 cek baru.

## 0.4.2 (19 Des 2026)

Arsip Zenodo: https://doi.org/10.5281/zenodo.25404008

- **Visi bisa dipakai dari berkas KISI.** Dengan `--visi bawa`, `preprocessor_config.json` dan
  `video_preprocessor_config.json` ikut tertanam (vendor `mlx_ke_kisi.py` dari kisi-format, tanpa perubahan
  spesifikasi), sehingga bihaba-serve menerima gambar dari berkas itu saja. Teks bantuan dan README tidak lagi menyebut
  engine KISI teks saja.
- Diuji di bihaba-serve pada Apple M1 Max (64 GB): dengan gambar dan prompt yang sama, `.kisi4` memberi token yang sama
  dengan folder MLX-nya: Qwen3.8-27B 48/48, Qwen4-35B-A3B 48/48 (kernel yang sama di kedua jalur).
- 2 cek baru (92 cek).

## 0.4.1 (19 Des 2026)

Arsip Zenodo: https://doi.org/10.5281/zenodo.25401309

- **Model 27B (Qwen3.5-27B dan turunannya) bisa dikonversi.** Pembaca referensi `vendor/ref/kisi_ref.py` disalin dari
  kisi-format commit `1e794b8` (spesifikasi 4.3.4): di berkas minor 3, `heads` tidak harus membagi `dim` (aturan H06,
  bagian 12). Sebelumnya konversi gagal dengan `H06: heads does not divide dim` (`dim` 5120, 24 head berukuran 256).
- Diuji pada Qwen3.8-27B 4-bit (Apple M1 Max 64 GB): 2180 tensor sama byte dengan sumber, visi ikut, 15,0 GB; di
  bihaba-serve (pembaca KISI 4.3.4) token identik dengan folder MLX 9/9, decode +1,0 %.
- Berkas yang ditulis 0.4.0 tidak berubah; 90 cek tetap lulus.

## 0.4.0 (19 Des 2026)

Arsip Zenodo: https://doi.org/10.5281/zenodo.25386188

- **Qwen4 MoE dari checkpoint MLX** (`model_type` qwen4_moe), menurut kisi-format 4.3.3 (family 3 dibekukan,
  bagian 11). Vendor `kisi_konversi.py` dan `mlx_ke_kisi.py` disalin dari kisi-format commit `0162723`:
  - profil family 3 dengan ekstensi terisi dari config (hc, PLE dan `ple_layers`, n-gram, indexer, output gate:
    0 = SiLU, 1 = sigmoid);
  - tensor Qwen4 disalin byte demi byte dengan nama MLX (bagian 11.3); tanpa `n1`, `n2` dan `norm_akhir`;
  - W03: seed hash n-gram tetap 1234, sumber dengan seed lain ditolak;
  - W04: tensor Qwen4 yang kurang, berlebih atau salah bentuk ditolak (tabel n-gram berbaris bilangan prima dari
    `ngram_vocab_size_base`); `hc_count` 1 ditolak;
  - Qwen4 dari folder HF ditolak dengan pesan: konversi ke MLX dulu.
- Baris `Jalan di bihaba-serve` menerima Qwen4 (bihaba-serve 1.9.6); yang tetap ditolak: PLE di lebih dari satu
  lapis, `ngram_size` di luar 2 … 8, tabel n-gram selain QPACK 4 bit grup 64.
- `periksa` mencetak `value_root` (sidik nilai model, sama untuk dua berkas dengan bobot yang sama).
- Diuji pada Qwen4-35B-A3B 4-bit (Apple M1 Max 64 GB): 2604 tensor sama byte dengan sumber, visi ikut
  (`--visi bawa`), 30,0 GB; di bihaba-serve 1.9.6 token identik dengan folder MLX, decode −0,5 %.
- Contoh mini `mlx_qwen4` dan 10 cek baru (90 cek).

## 0.3.2 (18 Des 2026)

Arsip Zenodo: https://doi.org/10.5281/zenodo.25370995

- Rilis publik pertama, dengan nama baru **kisi-convert** (sebelumnya bihaba-convert): hasilnya format terbuka yang
  bisa dipakai engine apa pun. Perintah, teks keluaran, folder sementara dan skrip uji ikut berganti nama; logika
  konversi tidak berubah.
- `--state` menolak sumber selain Qwen3.5 dan Qwen3.5-MoE sebelum menulis apa pun (misalnya Qwen3 padat, yang tidak
  dijalankan bihaba-kisi). Qwen3.5-MoE memakai lapis `qdelta`/`qattn`, jadi konvensi state KISI 4.3 berlaku dan
  engine menerimanya; state MoE belum dibuktikan pada model asli.
- Uji paket: 80 cek (1 baru).

## 0.3.1 (18 Des 2026)

- Baris `Jalan di bihaba-serve` mengenal batas engine lain yang dilaporkan bihaba-serve (17 dan 18 Des 2026), di
  `lihat`, konversi dan `periksa`: head_dim selain 256; RoPE linear, atau YaRN dengan `truncate` mati; MoE tanpa
  expert bersama atau tanpa `norm_topk`; ekstensi Qwen4 di profil family 3 (hanya dari berkas). RoPE dibaca dari blok
  profil versi 2, atau dari `config.json` tertanam untuk profil versi 1, seperti engine. Contoh mini `mlx_moe`
  (head_dim 128) kini `belum`, sama dengan penolakan engine pada 17 Des.
- Uji paket: 79 cek (23 baru; varian RoPE dan MoE dibuat dari contoh mini dengan mengubah `config.json`).

## 0.3.0 (18 Des 2026)

- `--state persona.json`: tanam state prompt sistem (KISI 4.3 bagian 6) yang dihitung `bihaba-kisi --state-export`
  dari id prompt sistem yang sama dengan server. Berkas ditulis dua kali; tulisan kedua harus punya `value_root` dan
  tensor model yang sama byte dengan yang pertama, dan setiap state harus `ok` menurut pembaca acuan.
- `--selftest`: tanam uji diri (bagian 19) dengan acuan numpy float32 dari nilai berkas itu sendiri. Entri `chat`
  hanya ditanam bila templat Jinja di berkas memberi teks yang sama dengan server.
- `--uji-engine`: sesudah konversi, muat dan jalankan berkas di `bihaba-kisi` (8 token, cek kelas 1 setiap state,
  uji diri). Baris `Jalan di bihaba-serve: ya, terbukti`.
- `--serve FOLDER` (atau `$BIHABA_SERVE_HOME`, atau `~/bihaba-serve`) untuk tiga opsi di atas.
- Keluaran konversi mencetak apakah tokenizer dan templat tertanam (satu berkas) dan bahwa semua tensor rata 64 byte.
- Uji logit dan uji diri memuat acuan numpy dengan setiap tensor di memori rata 64 byte. Di macOS numpy memakai
  Accelerate, yang bisa memberi hasil beberapa ulp berbeda menurut perataan alamat; dulu itu membuat uji presisi
  asli gagal (selisih 3,5e-7) padahal semua tensor sama byte.
- `mac/bukti_serve.py`: bukti lima fitur di Mac dengan kriteria yang ditetapkan sebelum mengukur.
- Uji paket: 56 cek (6 baru untuk state dan uji diri, dengan engine pengganti yang menulis state benar strukturnya).

## 0.2.0 (18 Des 2026)

- Baris `Jalan di bihaba-serve: ya / belum (alasan)` di `lihat`, konversi dan `periksa`, mengikuti tabel tinjauan
  bihaba-serve 18 Des 2026. Konversi tetap jalan; berkas yang "belum" tetap sah. Juga ada di keluaran `--json`
  (`bihaba_serve`).
- `vendor/` sekarang disalin dari kisi-format commit 1ec7d32 (spesifikasi KISI 4.3.2, doi:10.5281/zenodo.25334537),
  dengan jalur yang sama seperti di repo. `ref_qwen35.py` membawa kepala SPDX dan baris atribusi transformers
  5.27.1; NOTICE mencatatnya.
- Keluaran menyebut KISI 4.3.2 (aturan sama dengan 4.3.0).
- Perbaikan: cek nilai QPACK menolak `--presisi q5`, `q6` dan `q8` dari sumber BF16, karena batasnya tidak
  memperhitungkan pembulatan skala dan bias ke BF16. Batas per elemen sekarang memperhitungkannya.
- Cek MTP `--mtp-dari` dipindah ke dalam `kisi-convert` (sebelumnya dari `alat/cek_salin_mlx.py`, yang tidak ada di
  kisi-format).
- Uji paket: 50 cek (sebelumnya 35), termasuk baris bihaba-serve, q5/q6/q8 dari BF16, dan sabotase nilai QPACK.

## 0.1.0 (17 Des 2026)

- Rilis pertama: `lihat`, konversi HF dan MLX, `periksa`, `uji`; 35 cek dengan model mini.
