#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
#
# Uji kisi-convert di Mac. Tidak memasang apa pun, tidak mengunduh apa pun, tidak mengubah model asal.
#
#   bash mac/uji_mac.sh                 # uji mini + lihat semua model + konversi model kecil yang ada
#   bash mac/uji_mac.sh FOLDER ...      # sama, tetapi konversi hanya folder yang disebut (asli, lalu periksa)
#   SIMPAN=1 bash mac/uji_mac.sh        # jangan hapus berkas .kisi4 hasil uji di akhir
#
# Hasil kerja: ~/models/kisi-convert-uji/  (log: hasil_uji_mac.txt, tempel isinya ke Claude)

set -u
AKAR="$(cd "$(dirname "$0")/.." && pwd)"
ALAT="$AKAR/kisi-convert"
KERJA="$HOME/models/kisi-convert-uji"
HASIL="$KERJA/hasil"
LOG="$KERJA/hasil_uji_mac.txt"

mkdir -p "$HASIL" || { echo "tidak bisa membuat $KERJA"; exit 1; }
touch "$KERJA/.bihaba-uji"
exec > >(tee "$LOG") 2>&1

# --- python: pakai venv yang sudah ada, tidak memasang apa pun ---
PY=""
for c in "$HOME/.venv-qwen-kisi/bin/python3" "$HOME/.venv-mlx/bin/python3" "$HOME/venv-mlx/bin/python3"; do
  if [ -x "$c" ] && "$c" -c "import numpy" >/dev/null 2>&1; then PY="$c"; break; fi
done
[ -z "$PY" ] && PY="$(command -v python3)"
if [ -z "$PY" ]; then echo "python3 tidak ditemukan"; exit 1; fi
if ! "$PY" -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)"; then
  echo "butuh Python 3.9 atau lebih baru: $("$PY" --version 2>&1)"; exit 1
fi
NUMPY=0; "$PY" -c "import numpy" >/dev/null 2>&1 && NUMPY=1

kosong_gb() { df -k "$KERJA" | awk 'NR==2{printf "%.1f", $4/1048576}'; }

echo "=== kisi-convert uji Mac  $(date '+%Y-%m-%d %H:%M:%S %z')"
echo "alat    : $("$PY" -I -B "$ALAT" --versi 2>/dev/null || echo '?')  ($AKAR)"
echo "mesin   : $(sysctl -n machdep.cpu.brand_string 2>/dev/null), RAM $(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 )) GB, macOS $(sw_vers -productVersion 2>/dev/null)"
echo "python  : $PY ($("$PY" --version 2>&1)), numpy $( [ $NUMPY = 1 ] && "$PY" -c 'import numpy; print(numpy.__version__)' || echo 'TIDAK ADA')"
echo "disk    : $(kosong_gb) GB kosong di $KERJA"
echo

RINGKAS=()
GAGAL=0

# Jalankan satu perintah kisi-convert, ukur waktu dan memori puncak (/usr/bin/time -l bawaan macOS).
UKUR=0; /usr/bin/time -l true >/dev/null 2>&1 && UKUR=1
jalan() {  # jalan LABEL arg...
  local label="$1"; shift
  local err="$KERJA/.time.err" out="$KERJA/.out.txt" rc det mem t0 sv
  echo "--- $label"
  echo "    \$ kisi-convert $*"
  if [ $UKUR = 1 ]; then
    /usr/bin/time -l "$PY" -I -B "$ALAT" "$@" 2>"$err" | tee "$out"; rc=${PIPESTATUS[0]}
    grep -vE '^ *[0-9.]+ +(real|user|sys)|^ *[0-9]+ +[a-z]' "$err" | sed '/^$/d'
    det=$(awk '/ real /{print $1; exit}' "$err")
    mem=$(awk '/maximum resident set size/{printf "%.2f", $1/1073741824; exit}' "$err")
  else
    t0=$(date +%s); "$PY" -I -B "$ALAT" "$@" 2>&1 | tee "$out"; rc=${PIPESTATUS[0]}; det=$(( $(date +%s) - t0 )); mem="?"
  fi
  echo "    -> kode $rc, ${det:-?} detik, memori puncak ${mem:-?} GB"
  sv=$(grep -o 'Jalan di bihaba-serve: .*' "$out" | head -1 | sed 's/Jalan di bihaba-serve: /serve /; s/ (berkas tetap sah.*//')
  rm -f "$out"
  RINGKAS+=("$(printf '%-34s kode %s %8s s %6s GB  %s' "$label" "$rc" "${det:-?}" "${mem:-?}" "$sv")")
  return $rc
}

# 1. Uji mini (model acak kecil, dibuat di folder sementara)
echo "### 1. uji mini (uji/uji_semua.py)"
if [ $NUMPY = 1 ]; then
  "$PY" -I -B "$AKAR/uji/uji_semua.py" >"$KERJA/.mini.txt" 2>&1; rc=$?
  grep -v '^\[LULUS\]' "$KERJA/.mini.txt"; rm -f "$KERJA/.mini.txt"
  if [ $rc = 0 ]; then RINGKAS+=("uji mini: LULUS"); else RINGKAS+=("uji mini: GAGAL (kode $rc)"); GAGAL=1; fi
else
  echo "numpy tidak ada di $PY, uji mini dilewati"; RINGKAS+=("uji mini: dilewati (tanpa numpy)")
fi
echo

# 2. Lihat semua folder model yang ada (hanya membaca header)
echo "### 2. kisi-convert lihat untuk folder di ~/model dan ~/models"
for d in "$HOME"/model/* "$HOME"/models/*; do
  [ -d "$d" ] || continue
  [ "$d" = "$KERJA" ] && continue
  "$PY" -I -B "$ALAT" lihat "$d" --json "$KERJA/.lihat.json" >/dev/null 2>&1
  "$PY" -I - "$d" "$KERJA/.lihat.json" <<'EOF'
import json, os, sys
d, f = sys.argv[1], sys.argv[2]
try:
    r = json.load(open(f))
except Exception:
    print("  %-40s ?" % os.path.basename(d)); sys.exit()
nama = os.path.basename(d)
if r.get("didukung"):
    print("  %-40s DIDUKUNG  %s %s, %.1f GB" % (nama, r.get("jenis"), r.get("keluarga"), (r.get("ukuran_byte") or 0) / 1e9))
else:
    print("  %-40s tidak     %s" % (nama, (r.get("alasan") or r.get("model_type") or "")[:90]))
EOF
  rm -f "$KERJA/.lihat.json"
done
echo

# 3. Konversi + periksa
ukuran_gb() { du -sk "$1" 2>/dev/null | awk '{printf "%.1f", $1/1048576}'; }
cukup() {  # cukup FOLDER -> 0 bila disk kosong > 1,5x ukuran + 1 GB
  local s k; s=$(ukuran_gb "$1"); k=$(kosong_gb)
  awk -v s="$s" -v k="$k" 'BEGIN{exit !(k > 1.5*s + 1)}'
}
konversi() {  # konversi LABEL SUMBER NAMA_KELUAR opsi...
  local label="$1" src="$2" nama="$3" out="$HASIL/$3"; shift 3
  if [ ! -d "$src" ]; then echo "--- $label: $src tidak ada, dilewati"; RINGKAS+=("$label: tidak ada"); return; fi
  if ! cukup "$src"; then echo "--- $label: disk kurang ($(kosong_gb) GB kosong), dilewati"; RINGKAS+=("$label: disk kurang"); return; fi
  if jalan "$label" "$src" "$out" --timpa "$@"; then
    jalan "periksa $nama" periksa "$out" || GAGAL=1
  else
    GAGAL=1
  fi
  echo
}

echo "### 3. konversi"
UJI=(--token 8); [ $NUMPY = 1 ] && UJI=(--uji --token 8)
if [ $# -gt 0 ]; then
  for src in "$@"; do konversi "$(basename "$src")" "$src" "$(basename "$src").kisi4"; done
else
  konversi "Qwen3.5-0.8B HF asli" "$HOME/model/Qwen3.5-0.8B" q35_08b_asli.kisi4 "${UJI[@]}"
  if [ $NUMPY = 1 ]; then
    konversi "Qwen3.5-0.8B HF q4" "$HOME/model/Qwen3.5-0.8B" q35_08b_q4.kisi4 --presisi q4 --grup 64 "${UJI[@]}"
  fi
  konversi "Qwen3.5-0.8B MLX 4bit" "$HOME/models/Qwen3.5-0.8B-4bit" q35_08b_mlx4.kisi4
  konversi "MNN-Pocket-0.3B (Qwen3)" "$HOME/model/MNN-Pocket-0.3B" pocket03b.kisi4
fi

# 4. Model yang memang belum didukung: harus ditolak dengan jelas, kode 1
Q4="/Users/macos/models/Qwen4-35B-A3B-4bit"
if [ -d "$Q4" ]; then
  echo "### 4. model belum didukung (harus ditolak)"
  "$PY" -I -B "$ALAT" lihat "$Q4"; rc=$?
  RINGKAS+=("lihat Qwen4-35B-A3B (harus ditolak): kode $rc")
  echo
fi

echo "=== RINGKASAN"
for r in "${RINGKAS[@]}"; do echo "  $r"; done
ls -l "$HASIL" 2>/dev/null | awk 'NR>1{printf "  %s  %.2f GB\n", $NF, $5/1e9}'

# Bersihkan hasil konversi (hanya berkas .kisi4/.kisi4s di folder uji milik skrip ini)
if [ "${SIMPAN:-0}" != 1 ] && [ -f "$HOME/models/kisi-convert-uji/.bihaba-uji" ]; then
  find "$HOME/models/kisi-convert-uji/hasil" -maxdepth 1 -type f \( -name '*.kisi4' -o -name '*.kisi4s' \) -delete
  echo "  berkas .kisi4 hasil uji sudah dihapus (SIMPAN=1 untuk menyimpannya)"
fi
rm -f "$KERJA/.time.err"
echo
[ $GAGAL = 0 ] && echo "SELESAI: semua yang dijalankan LULUS" || echo "SELESAI: ADA YANG GAGAL, lihat di atas"
echo "log: $LOG"
exit $GAGAL
