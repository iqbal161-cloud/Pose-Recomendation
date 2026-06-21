# Pose Recommendation

Aplikasi real-time berbasis webcam yang mendeteksi pose tubuh pengguna, merekomendasikan pose yoga untuk diikuti, memandu penyesuaian pose lewat feedback langsung, dan secara otomatis mengambil foto (auto-capture) saat pose target tercapai.

## Fitur Utama

- **Deteksi pose real-time** menggunakan MediaPipe Holistic (landmark tubuh, tangan, dan jari).
- **Klasifikasi pose** dengan model neural network (MLP) yang dilatih untuk mengenali 82 jenis pose yoga.
- **Deteksi kategori otomatis** — membedakan posisi *sitting* (duduk) dan *standing* (berdiri), dengan debounce untuk mencegah perubahan kategori akibat noise deteksi sesaat.
- **Sistem target pose terkunci (locked target)** — begitu kategori terdeteksi, satu pose target dipilih dan dikunci hingga tercapai, sehingga progress tidak berubah-ubah sendiri saat pengguna bergerak.
- **Gerbang visibility (one-time gate)** — target pose baru muncul setelah tubuh dan kedua tangan/jari terdeteksi dengan jelas di kamera.
- **Progress bar dinamis** dengan skor minimum (floor) setelah gerbang visibility terlewati, sehingga progress tidak pernah "merah" begitu target muncul — hanya naik mendekati 100% seiring kemiripan pose.
- **Feedback instruksi real-time** (`Increase`/`Decrease`/`OK` per sendi) untuk memandu pengguna menyesuaikan pose.
- **Auto-capture dengan hold-timer** — foto otomatis tersimpan setelah pose target tercapai dan dipertahankan selama beberapa detik (mencegah capture asal lewat).
- **Auto-advance ke pose berikutnya** setelah capture berhasil, sehingga sesi bisa berlanjut ke pose lain tanpa input manual.
- **Visualisasi referensi pose** (ghost skeleton + foto target) ditampilkan langsung di layar.

## Cara Kerja Singkat

1. Webcam menyala dan MediaPipe Holistic mendeteksi landmark tubuh & tangan setiap frame.
2. Sudut sendi (siku, lutut) dihitung dari landmark untuk menentukan kategori (*sitting*/*standing*).
3. Setelah tubuh dan kedua tangan terdeteksi jelas (gerbang visibility terlewati), satu pose target dipilih secara acak dari kategori yang sesuai dan dikunci.
4. Progress dihitung dari kemiripan sudut sendi pengguna terhadap sudut target.
5. Setelah progress mencapai ambang tertentu dan dipertahankan selama beberapa detik, foto otomatis disimpan ke folder `captures/`, lalu target baru dipilih untuk pose berikutnya.

## Struktur Project

```

## Model & Teknik yang Digunakan

| Komponen | Teknik | Keterangan |
|---|---|---|
| Deteksi landmark tubuh & tangan | MediaPipe Holistic (deep learning, pretrained) | Computer vision untuk ekstraksi 33 titik landmark tubuh + landmark tangan/jari |
| Klasifikasi pose | Multi-Layer Perceptron (PyTorch) | Neural network 3-layer (99 → 256 → 128 → 82), dilatih khusus untuk project ini |
| Pencocokan foto referensi ke pose asli | Cosine similarity | Menjembatani nama file foto dengan nama pose asli berdasarkan kemiripan landmark |
| Perhitungan progress | Rule-based (formula sudut sendi) | Selisih sudut current vs target, dengan skor floor agar toleran terhadap variasi kecil |

## Instalasi

```bash
git clone <url-repo-ini>
cd pose-recommendation

python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
```

## Menjalankan Aplikasi

```bash
python src\main.py
```

Tekan `q` pada jendela kamera untuk keluar dari aplikasi.

## Konfigurasi yang Bisa Disesuaikan

Beberapa nilai ambang batas di `main.py` yang bisa diubah sesuai kebutuhan:

| Variabel | Lokasi (fungsi/area) | Default | Keterangan |
|---|---|---|---|
| `pose_achieved` threshold | loop utama | `>= 63` | Ambang progress minimum agar auto-capture mulai dihitung mundur |
| `HOLD_SECONDS` | konfigurasi auto-capture | `2.5` | Lama pose harus dipertahankan sebelum foto diambil |
| `CATEGORY_DEBOUNCE_FRAMES` | loop utama | `8` | Jumlah frame konsisten sebelum perubahan kategori (sitting/standing) diterima |
| `VISIBILITY_GATE_THRESHOLD` | `calculate_visibility_score` | `80.0` | Skor minimum visibility (badan + tangan) sebelum target pose pertama muncul |
| `output_floor` pada `calculate_progress` | loop utama | `50.0` | Skor minimum progress setelah gerbang visibility terlewati |
| Resolusi kamera | `cap.set(...)` | `640x480` | Resolusi capture webcam |

## Output

Foto hasil auto-capture disimpan di folder `captures/` dengan format nama:

```
{NamaPose}_{YYYYMMDD_HHMMSS}.jpg
```

## Dependencies

Lihat `requirements.txt`. Library utama yang digunakan:

- `opencv-python` — capture & render video
- `mediapipe` — deteksi landmark tubuh & tangan
- `torch` — model klasifikasi pose
- `scikit-learn` — preprocessing & cosine similarity
- `pandas`, `numpy` — pengolahan data
- `joblib` — load/save model
