# Local Chess Vision & Analysis Assistant

Aplikasi desktop & CLI berbasis Python untuk menangkap tampilan papan catur 2D lokal secara *real-time*, mengenali posisi bidak menjadi notasi **FEN** menggunakan *Computer Vision*, melacak status permainan (giliran, *castling* `KQkq`, dan *en passant*), serta menampilkan **papan catur kedua (*mirrored board*)**, **panah rekomendasi langkah terbaik**, dan **eval bar** dari **Stockfish** lokal.

> Dirancang sebagai alat latihan, analisis lokal (*offline*), dan eksperimen *Computer Vision* (tidak ditujukan untuk *cheating* pada platform kompetitif online).

---

## Fitur Utama

- **Kalibrasi Grid 8×8 Interaktif:** *Drag-selection* langsung di layar (dari CLI maupun tombol di GUI) dengan pratinjau garis grid 8×8.
- **Ekstraksi Template Otomatis (1 Klik):** Cukup dari posisi awal standar, seluruh 12 jenis bidak (varian kotak terang & gelap) serta kotak kosong otomatis tersimpan di `assets/templates/`.
- **Sliding-Window Template Matching:** Menggabungkan *edge-map NCC*, *grayscale NCC*, dan luminansi inti bidak — tahan terhadap *highlight* langkah terakhir, label koordinat pojok (`a–h`, `1–8`), dan pergeseran kalibrasi ±10 piksel.
- **Frame Diffing + Stability Debounce:** Memantau perubahan per kotak (8×8 block diff) agar CPU hemat saat papan *idle* dan tidak salah baca saat bidak sedang digeser.
- **Pelacakan Status Lengkap:** Menyinkronkan langkah legal 1-ply dan 2-ply melalui `python-chess` untuk menjaga giliran jalan, hak *castling* (`KQkq`), dan *en passant* tetap akurat.
- **Mini HUD Papan Kedua (*Always-on-Top*):**
  - Papan 8×8 *mirrored* yang mengikuti pergerakan bidak secara *live*
  - **Panah hijau** untuk langkah terbaik saat giliran kamu (`YOUR BEST MOVE`) dan **panah biru** untuk ancaman terbaik lawan (`OPPONENT THREAT`)
  - *Eval bar* vertikal, skor *centipawn* / *mate*, garis lanjutan (*PV*), dan latensi
  - Peringatan otomatis (`⚠ HUD menutupi papan!`) jika jendela HUD menimpa area tangkapan papan
- **Papan Offline & Skrip Benchmark Skripsi:** Tersedia papan catur 2D lokal (`tools/offline_board.py`) dan skrip evaluasi akurasi/latensi (`tools/benchmark_cv.py`).

---

## Struktur Proyek

```text
ChessAI/
├── assets/
│   └── templates/          # Gambar referensi bidak hasil ekstraksi (wP, bK, dll.)
├── config/
│   └── settings.json       # Koordinat papan, orientasi, warna pemain, parameter Stockfish & HUD
├── src/
│   ├── config.py           # Loader & saver konfigurasi
│   ├── capture.py          # Screen capture (mss), kalibrasi drag, & frame diffing 8x8
│   ├── vision.py           # Grid slicing, sliding-window classifier, FEN & state tracker
│   ├── engine.py           # Wrapper UCI Stockfish via python-chess
│   └── ui.py               # Mini HUD papan kedua (Tkinter) & Terminal UI
├── tools/
│   ├── offline_board.py    # Papan catur 2D offline lokal (2-Player / Vs Local Bot)
│   └── benchmark_cv.py     # Benchmark akurasi CV (3968 kotak) & latensi untuk skripsi
├── tests/
│   └── test_pipeline.py    # Unit & integration test (pytest)
├── main.py                 # Entry point aplikasi & CLI
├── pyproject.toml
└── requirements.txt
```

---

## Persiapan & Instalasi

### 1. Install Stockfish Lokal
- **macOS (Homebrew):**
  ```bash
  brew install stockfish
  ```
- **Linux (Ubuntu/Debian):**
  ```bash
  sudo apt install stockfish
  ```
- **Windows:** Unduh binary Stockfish lalu isi path-nya pada `engine.stockfish_path` di `config/settings.json`.

### 2. Buat Virtual Environment & Install Dependensi
```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
*(Atau langsung jalankan menggunakan `.venv/bin/python` tanpa perlu aktivasi shell.)*

### 3. Izin Screen Recording (Khusus macOS)
Agar `mss` bisa menangkap layar, aktifkan izin di:
**System Settings → Privacy & Security → Screen & System Audio Recording**

Nyalakan *toggle* untuk aplikasi tempat kamu menjalankan Python (**Antigravity IDE**, **Terminal**, **VS Code**, atau **iTerm2**), lalu klik **Quit & Reopen** jika diminta.

---

## Cara Menggunakan

### Opsi A — Cara Paling Praktis (Lewat GUI Papan Kedua)

1. **Buka papan catur lokal/offline** (misalnya papan bawaan proyek di Terminal 1):
   ```bash
   .venv/bin/python tools/offline_board.py
   ```
2. **Jalankan Chess Vision HUD** di Terminal 2:
   ```bash
   .venv/bin/python main.py
   ```
   *(Atau gunakan `.venv/bin/python main.py --wizard` untuk langsung memulai dari jendela kalibrasi).*

3. **Posisikan jendela HUD di luar papan** (geser ke samping atau ke monitor kedua hingga tidak menutupi 1 piksel pun dari papan 8×8).
4. **Kalibrasi area papan (`1. Calibrate Grid`):**
   - Klik tombol **`1. Calibrate Grid`** di HUD.
   - *Drag* kotak seleksi **tepat di tepi dalam papan 8×8** (dari pojok kiri atas kotak `a8` sampai pojok kanan bawah kotak `h1` hingga garis hijau pas di batas setiap kotak).
   - Tekan **`Enter`** untuk menyimpan (hasil verifikasi disimpan ke `debug_grid.png`).
5. **Ambil template bidak (`2. Capture Templates`):**
   - Pastikan papan berada di **posisi awal standar** (*starting position*).
   - Klik tombol **`2. Capture Templates`** **satu kali saja**.
6. **Selesai — Live Tracking Aktif!**
   - Papan kedua di HUD akan otomatis membaca perubahan setiap langkah secara *live* dan menggambar panah langkah terbaik dari Stockfish tanpa perlu *capture* ulang.

---

### Penjelasan Tombol di HUD

| Tombol | Fungsi |
| --- | --- |
| **1. Calibrate Grid** | Mengatur ulang koordinat area papan 8×8 di layar dan menyimpannya ke `config/settings.json`. |
| **2. Capture Templates** | Memotong & menyimpan template 12 bidak dari posisi awal standar (hanya perlu dilakukan sekali per tema papan). |
| **Play as: ♔ White / ♚ Black** | Memilih warna yang kamu mainkan. Otomatis membalik orientasi papan (Putih/Hitam di bawah) dan membedakan warna panah (**hijau** = giliran kamu, **biru** = giliran lawan). |
| **Flip View** | Membalik sudut pandang papan (Putih/Hitam di bawah) secara independen. |
| **Pause / Resume** | Menjeda atau melanjutkan pemindaian layar sementara. |
| **Flip Turn** | Membalik giliran jalan (`White` ↔ `Black`) secara manual jika sedang menganalisis posisi acak. |
| **Reset** | Mengatur ulang riwayat pelacakan langkah & hak *castling*. |

---

### Opsi B — Perintah CLI (Terminal)

```bash
# 1. Uji koneksi Stockfish dengan FEN manual
.venv/bin/python main.py --test-fen "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"

# 2. Kalibrasi grid interaktif atau koordinat manual
.venv/bin/python main.py --calibrate --orientation white
.venv/bin/python main.py --coords 100 100 740 740 --orientation white

# 3. Ekstrak template dari posisi awal & verifikasi hasil deteksi ke debug_grid.png
.venv/bin/python main.py --extract-templates
.venv/bin/python main.py --verify-grid

# 4. Jalankan mode HUD atau mode Terminal ringan
.venv/bin/python main.py
.venv/bin/python main.py --mode terminal
```

---

## Pengujian & Benchmark (Untuk Evaluasi Skripsi)

Jalankan unit & integration test:
```bash
.venv/bin/pytest -v
```

Jalankan benchmark akurasi *Computer Vision* (62 posisi / 3968 kotak, orientasi Putih & Hitam, lengkap dengan *highlight* & label koordinat) beserta pengukuran latensi CV + Stockfish:
```bash
.venv/bin/python tools/benchmark_cv.py
```

---

## Konfigurasi (`config/settings.json`)

Beberapa pengaturan penting di `config/settings.json`:
- `board.orientation` / `board.player_color`: `"white"` atau `"black"`.
- `capture.poll_interval_ms`: Interval cek layar (default `150` ms).
- `capture.diff_threshold`: Sensitivitas deteksi perubahan kotak (default `6.0`).
- `vision.match_threshold`: Ambang skor klasifikasi bidak (default `0.62`).
- `engine.movetime_ms`: Waktu pikir Stockfish per posisi (default `400` ms).
- `engine.stockfish_path`: Kosongkan untuk auto-deteksi, atau isi path binary manual.

---

## Troubleshooting

- **Sebagian papan tidak terbaca / muncul banner oranye `⚠ HUD menutupi papan!`:**  
  Geser jendela HUD sepenuhnya ke luar area papan 8×8 (ke samping atau ke monitor kedua).
- **Semua bidak salah baca setelah ganti tema papan/bidak:**  
  Atur papan ke posisi awal standar lalu klik **`2. Capture Templates`** sekali untuk tema baru tersebut.
- **Layar saat kalibrasi hanya menampilkan wallpaper kosong (macOS):**  
  Izin *Screen Recording* belum aktif untuk Terminal/IDE. Aktifkan di System Settings lalu *Quit & Reopen* aplikasinya.
- **Deteksi kotak meleset jauh:**  
  Buka `debug_grid.png` untuk mengecek garis hijau 8×8. Klik **`1. Calibrate Grid`** dan pastikan *drag* tepat pada batas kotak `a8` sampai `h1` (jangan ikutkan panel samping atau tepi jendela).
# ChessLens
