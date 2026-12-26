# kisi-convert

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25662735-111111?style=flat-square)](https://doi.org/10.5281/zenodo.25662735)

One command to turn an outside model into the KISI format. In: a Hugging Face model folder (safetensors) or an MLX
checkpoint. Out: a single, verified `.kisi4` file: KISI 4.3 (specification 4.3.4), or KISI 4.4 (specification 4.4.0)
for Inkling 2. The specification is published at https://github.com/boybarley/kisi-format (4.4.0: doi:10.5281/zenodo.25662249;
4.3.4: doi:10.5281/zenodo.25401295).

## Install

No package to install: it is a single script plus its `vendor/` folder, and plain conversion needs only Python 3.9+.

```bash
git clone https://github.com/boybarley/kisi-convert
cd kisi-convert
python3 kisi-convert --versi                 # prints the version: the install works
python3 -m pip install numpy                 # optional: only for --presisi qN, --uji, --selftest and the tests
```

## Usage

```bash
python3 kisi-convert lihat ~/model/Qwen3.5-0.8B                 # inspect: what is inside, supported or not
python3 kisi-convert ~/model/Qwen3.5-0.8B qwen3.5-0.8b.kisi4    # convert + check
python3 kisi-convert periksa qwen3.5-0.8b.kisi4                 # check an existing KISI file, prints value_root

# Qwen4 MoE from an MLX checkpoint, vision tower kept in the file
python3 kisi-convert ~/models/Qwen4-35B-A3B-4bit Qwen4-35B-A3B-kisi-4bit.kisi4 --visi bawa

# Inkling 2 from an MLX checkpoint (mlx-vlm): KISI 4.4, vision always kept, block drafter not written
python3 kisi-convert ~/models/Inkling-2-Mini-MLX-4bit Inkling-2-Mini-kisi-4bit.kisi4
```

The output file must not exist yet. Run it from the `kisi-convert` folder, or give the full path to the script.

The command names and the tool's output are in Indonesian: `lihat` = inspect, `periksa` = check, `uji` = test.

## Supported

| Source | Model | Output precision |
| :--- | :--- | :--- |
| Hugging Face folder (`config.json` + `*.safetensors`) | Qwen3.5 (dense), Qwen3 dense | original (byte-identical) or QPACK 2, 3, 4, 5, 6, 8 bit |
| MLX checkpoint (`mlx_lm.convert`, affine) | Qwen3.5, Qwen3.5-MoE, Qwen4-MoE, Qwen3 | same as the checkpoint (copied byte for byte) |
| MLX checkpoint (mlx-vlm, affine and nvfp4) | Inkling 2 (`inkling2_loop`), as KISI 4.4 profile family 4 | same as the checkpoint (copied byte for byte) |

Inkling 2: the vision tower is always kept, and the block drafter in the checkpoint (`layers.*`, `markov_head.*`,
`mask_embed`, `fuse_weight`, `norm.weight`) is not written, because no reference implementation computes it (KISI 4.4
section 3.4); the provenance card records it. `--visi`, `--profil`, `--mtp-dari`, `--state` and `--selftest` do not
apply.

Not yet: GGUF; Hugging Face MoE folders (convert to MLX first, then use that MLX folder, also for Qwen4);
architectures other than Qwen3, Qwen3.5 and Qwen4 (Llama, Gemma, Mistral, ...). `lihat` always gives the reason when a model is not supported.

## Runs on bihaba-serve

A file that is valid under the specification is not necessarily loadable by the `bihaba-kisi` engine of
[bihaba-serve](https://github.com/boybarley/bihaba-serve). So `lihat`, conversion and `periksa` print one line,
`Jalan di bihaba-serve: ya` (runs on bihaba-serve: yes) or `belum (reason)` (not yet). The conversion still runs,
because the file is valid and other engines can use it. The rules follow the bihaba-serve review of 17 and 18 Dec 2026
(function `jalan_di_serve` in `kisi-convert`):

| kisi-convert output | bihaba-kisi |
| :--- | :--- |
| Qwen3.5 and Qwen3.5-MoE: HF BF16 original, HF q2/q3/q4/q8 group 32/64, MLX 2/3/4/8 bit | runs |
| Inkling 2 (profile family 4), not sharded | runs (engine `bihaba-inkling`, bihaba-serve 1.10.0) |
| Qwen3 dense (profile family 2) | not yet |
| `--presisi q5`, `q6` | not yet |
| `--grup 128` | not yet |
| `--shard` | not yet |
| F32 or F16 matrices (for example `--presisi asli` from an F32/F16 folder) | not yet |
| head_dim other than 256 | not yet |
| RoPE linear, or YaRN with `truncate` off (default RoPE and YaRN with `truncate` run) | not yet |
| MoE without a shared expert, or without `norm_topk` | not yet |
| Qwen4-MoE from MLX 4 bit (profile family 3 with the Qwen4 extensions, kisi-format 4.3.3), bihaba-serve 1.9.6 or later | runs |
| Qwen4 with PLE on more than one layer, `ngram_size` outside 2 … 8, or n-gram tables other than QPACK 4 bit group 64 | not yet |

RoPE is read from the version 2 profile block; for version 1 profiles from the embedded `config.json`, as the engine
does. In `lihat` the line applies to `--presisi asli`; after conversion it is computed from the written file. With
`--uji-engine` the line becomes proof: the file was actually loaded and run in `bihaba-kisi`.

## For bihaba-serve: single file, state, self-test

- **Single file.** The tokenizer and chat template are always embedded (section 18). bihaba-serve 1.9.5 loads a
  `.kisi4` that stands alone in its folder: the tokenizer comes from the file itself.
- **`--state persona.json`** embeds system-prompt states (KISI 4.3 section 6). For each persona,
  `bihaba-kisi --state-export` computes the state from exactly the system-prompt token ids the server builds. The
  converter then writes the file a second time and checks that `value_root` and every model tensor are unchanged. On
  the server, the first request with that system prompt needs no prefill (Qwen3.5-0.8B, 868-token prompt: 7.7× faster
  in the engine, 10.3× through the server).
- **`--selftest`** embeds a self-test (section 19): one chat prompt, 16 greedy steps, reference logits computed in
  numpy float32 from the file's own values (`atol` = 5 % of the logit range). Qwen3.5 dense up to 4 billion
  parameters only; otherwise skipped with a message. The engine checks it with `bihaba-kisi FILE --selftest`.
- **`--uji-engine`** loads the file in `bihaba-kisi` after conversion, generates 8 tokens, and checks every state
  (class 1 check) and the self-test. Exit code 1 on failure; the file is kept.
- **Zero-copy.** Every KISI tensor is 64-byte aligned (a format rule), so the engine maps everything straight from the
  file. The engine prints `▸ muat: N tensor langsung dari berkas (tanpa salinan), 0 disalin untuk perataan`
  (N tensors mapped directly, 0 copied for alignment).

`--state`, `--selftest` and `--uji-engine` need bihaba-serve (`--serve FOLDER`, or `$BIHABA_SERVE_HOME`, or
`~/bihaba-serve`) with `build/bihaba-kisi`, and `--profil 2`. `--state` is for Qwen3.5 and Qwen3.5-MoE only (Qwen3.5-MoE
state is supported by the engine but not yet proven on a real model) and cannot be combined with `--shard` yet.

## What happens during conversion

1. The source is identified from `config.json` and the safetensors headers (without reading the weights).
2. The matching converter runs: `kisi_konversi.py` for HF folders, `mlx_ke_kisi.py` for MLX.
3. The result is written to a temporary folder next to the output, then checked:
   - KISI format rules, with the reference reader `kisi_ref.py` from kisi-format (4.3 reader);
   - the SHA-256 of every tensor and the file's root hash;
   - every KISI tensor against its source tensor: original precision and MLX must be byte-identical; QPACK values
     must be close to the source, per element at most 1.05 quantization steps plus the rounding error of the scales
     and biases in their stored dtype (this matters for q5, q6, q8 from a BF16 source); every source tensor must be
     present, except those left out on purpose (vision with `--visi buang`, an `lm_head` tied to the embedding);
   - the embedded config, generation_config, tokenizer and chat template must be byte-identical to the files in the
     source folder.
4. Only if everything passes is the file moved to its final name. If any check fails, there is no output file.

The provenance card inside the file is filled in automatically: source folder name, licence (from the `license:` line
of the model's `README.md`), `base_model`, what was changed, and the tool version. `--nama`, `--pembuat` and
`--kartu card.json` add to or override it. If no licence is found, or the licence has restrictions (non-commercial,
OpenRAIL, etc.), the tool prints `PERHATIAN` (attention): the original model's licence terms also apply to the KISI
file.

## Options

| Option | Meaning |
| :--- | :--- |
| `--presisi asli\|q4\|q8\|...` | precision: `asli` (default) copies the weights as they are; `qN` quantizes to QPACK N bit (HF folders only) |
| `--grup 32\|64\|128` | QPACK group size, default 64 |
| `--profil 2\|1` | 2 (default) = KISI 4.3 (spec 4.3.4); 1 = KISI 4.2 for older readers. Inkling 2 is always KISI 4.4 |
| `--visi buang\|bawa` | vision tower: `buang` (drop, default) or `bawa` (keep, with `preprocessor_config.json`: bihaba-serve then accepts images from the file) |
| `--nama`, `--pembuat`, `--kartu` | provenance card: name, author, card JSON |
| `--mtp-dari HF_FOLDER` | (MLX) take the MTP head from the original HF folder, because mlx_lm drops it |
| `--shard GB` | (MLX) split the payload into `*.kisi4s` files |
| `--uji` | after conversion, compare the logits of the source and the KISI file (Qwen3.5 from an HF folder; numpy) |
| `--state persona.json` | embed system-prompt states computed by `bihaba-kisi`: `{"persona": [{"nama": "shop", "sistem": "..."}]}` (`nama` = name, `sistem` = system prompt) |
| `--selftest` | embed a self-test (section 19); numpy |
| `--uji-engine` | after conversion, load and run the file in `bihaba-kisi` |
| `--serve FOLDER` | bihaba-serve folder for the three options above |
| `--timpa` | allow overwriting an existing output (unused old shards are cleaned up) |
| `--json FILE` | machine-readable summary |

`kisi-convert uji SOURCE FILE.kisi4 [--token N]` runs the numpy reference `ref_qwen35.py` twice, once from the HF folder
and once from the tensor values in the KISI file, with the same token ids. Original precision must be bit-identical
(difference 0). For QPACK the difference is printed for information.

Exit codes: 0 pass, 1 failed or unsupported, 2 usage error (wrong option, output already exists).

## Requirements

- Python 3.9 or newer. Original-precision conversion and `periksa` need only the standard library.
- numpy for `--presisi qN`, `--uji`, `--mtp-dari`, `--selftest` and the test suite.
- `--state`, `--selftest`, `--uji-engine`: bihaba-serve and the `tokenizers` package (the one the server uses).
- Memory: the converter assembles the file in memory, so it needs about 2× the output size in RAM for an HF folder and
  about 1× for MLX. Qwen3.5-0.8B: about 3.5 GB. Disk: about the output size (the temporary folder is in the same
  folder, then moved).

## Tests

```bash
python3 -I uji/uji_semua.py        # about 100 checks on random mini models, about 1 minute, no downloads (6 state/self-test checks need bihaba-serve)
python3 mac/bukti_serve.py         # on a Mac: proof of the five bihaba-serve features with Qwen3.5-0.8B; log in ~/models/kisi-convert-bukti/
bash mac/uji_mac.sh                # on a Mac: mini tests + conversion of the real models present; log in ~/models/kisi-convert-uji/hasil_uji_mac.txt
```

## Contents

| Path | Contents |
| :--- | :--- |
| `kisi-convert` | the command (a single Python file) |
| `CHANGELOG.md` | changes per version (Indonesian) |
| `vendor/` | converters, reference reader and numpy reference from kisi-format commit b27f1e3 (specification 4.4.0), unmodified; origin and SHA-256 in `vendor/ASAL.txt` |
| `uji/` | mini model builder (`buat_contoh.py`, `contoh_spek.json`) and `uji_semua.py` |
| `mac/uji_mac.sh` | Mac test with real models |
| `mac/bukti_serve.py` | proof of the five bihaba-serve features on a Mac (single file, state, engine test, self-test, zero-copy) |

Code licence: Apache 2.0 (`LICENSE`, `NOTICE`). Converted KISI files keep the licence of their original model.

Converted models are shared at [huggingface.co/kisi-community](https://huggingface.co/kisi-community).

## Citation

If you use kisi-convert in research or a product, please cite it ([`CITATION.cff`](CITATION.cff)):

> Boy Barley (2026). *kisi-convert: convert Hugging Face and MLX models to single, verified KISI files* (v0.5.0).
> Zenodo. https://doi.org/10.5281/zenodo.25662735
