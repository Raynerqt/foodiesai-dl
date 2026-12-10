# DapurVision — Pengenal Makanan & Resep Nusantara

Aplikasi web Deep Learning berbasis **PyTorch (`EfficientNet-B0`)** dan **FastAPI** untuk mengenali 31 jenis makanan khas Indonesia dari foto serta menampilkan resep lengkapnya.

## Struktur Project

```text
├── efficientnet_b0_best.pth     # Checkpoint model terbaik
├── efficientnet_b0_final.pth    # Checkpoint model akhir
├── requirements.txt             # Daftar dependensi Python
├── app/
│   ├── main.py                  # Server FastAPI & endpoint REST API
│   ├── model.py                 # Loader EfficientNet-B0 & inferensi PyTorch
│   └── data/
│       └── recipes.json         # Database 36 resep makanan
└── static/
    ├── index.html               # Halaman utama web
    ├── styles.css               # Styling UI
    └── app.js                   # Logika upload, prediksi, & katalog resep
```

## Cara Menjalankan (Lokal)

1. Aktifkan virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependensi (jika belum):
   ```powershell
   pip install -r requirements.txt
   ```
3. Jalankan server FastAPI:
   ```powershell
   uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
   ```
4. Buka browser dan kunjungi `http://127.0.0.1:8000`.

## Cara Deploy (Untuk Demo Kelompok)

### 1. Deploy 100% ke Vercel (Client-Side ONNX)
Model PyTorch sudah dikonversi ke ONNX (`public/models/*.onnx`, ±15.4 MB) agar inferensi berjalan langsung di browser menggunakan `onnxruntime-web`, tanpa perlu backend server terpisah.

1. Push project ini ke GitHub (atau deploy langsung via Vercel CLI `npx vercel --prod`).
2. Di dashboard **Vercel** (`Add New Project`), pilih repo ini.
3. Konfigurasi otomatis terbaca dari `vercel.json` (`outputDirectory: "public"`, `framework: null`), lalu klik **Deploy**.

### 2. Alternatif Docker (Hugging Face Spaces / Railway / Cloud Run)
Project ini juga dilengkapi `Dockerfile` (CPU-only PyTorch, port `7860` / `$PORT`) jika ingin menjalankan backend FastAPI secara terpisah.

## Endpoint API

- `GET /api/health` — Cek status server, device (`CPU`/`CUDA`), dan daftar checkpoint `.pth`
- `GET /api/recipes` — Daftar seluruh 36 resep makanan
- `GET /api/recipes/{class_id}` — Detail resep berdasarkan ID kelas
- `POST /api/predict` — Unggah gambar (`file`), dapatkan Top-3 prediksi & resep lengkap
