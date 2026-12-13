# Uji notebook di Google Colab

[Notebook mandiri](notebooks/PCD_GASF_Analisis_DO.ipynb) · [CSV sumber](data/source/aggregated_data%20%281%29.csv) · [Hasil referensi](runs/phase15/outputs/evaluation/)

**PASS · 13 Desember 2026.** [Notebook resmi dengan output](https://colab.research.google.com/drive/1Gcbt9wFmp6X4xQ4MIvSV5ZOFBpUCbf1j) dapat dibaca tanpa login. Seluruh 19 sel penelitian selesai di Colab pada Python 3.13.18. Salinan resmi menyertakan satu sel audit tambahan dan atribusi. Baca [perbandingan dengan Fase 15](README.md#validasi-google-colab) untuk selisih presisi dan peringkat Pearson.

Untuk menghitung ulang, gunakan salinan pribadi atau unggah notebook mandiri berikut CSV sumber sesuai langkah di bawah. Kode penelitian, konfigurasi dan definisi fungsi tertanam dalam notebook.

## Eksekusi

1. Buka [Google Colab](https://colab.research.google.com/) dan unggah `PCD_GASF_Analisis_DO.ipynb`. Pilih runtime Python 3 dengan CPU dan sesi bersih. Tidak perlu menghubungkan Drive.
2. Periksa versi dengan `import sys` lalu `print(sys.version)` di sel sementara. Rentang proyek adalah Python ≥3.12 dan <3.15. Acuan lokal menggunakan 3.13.0. Bila runtime berada di luar rentang ini, gunakan versi yang sesuai jika tersedia atau catat keterbatasannya.
3. Jalankan bagian persiapan lebih dahulu. Cabang Colab memanggil pip untuk memasang kebutuhan dari daftar yang tertanam. Koneksi diperlukan. Jika diminta memulai ulang sesi setelah pemasangan, lakukan sebelum menjalankan ulang dari sel pertama.
4. Jalankan sel berikutnya sesuai urutan. Pada **Pemuatan data**, unggah satu `aggregated_data (1).csv` asli. Tunggu hingga tabel awal muncul. Jangan mengunggah folder proyek, dokumen pribadi atau data lain.
5. Lanjutkan hingga **Kesimpulan implementasi**. Pastikan seluruh 19 sel kode selesai tanpa traceback. Simpan salinan notebook dengan output sebelum sesi berakhir. Berkas hasil berada di `pcd_notebook_run/` dalam penyimpanan sementara sesi.

## Pemeriksaan hasil

| Tahap | Acuan untuk CSV yang disertakan |
|---|---|
| EDA dan QC | 897 baris, 26 kolom, 895 rekaman bersih, 8 segmen |
| Window dan GASF | 751 window, dimensi (751, 24, 24, 3), 751 PNG RGB |
| K-Means | 751 evaluasi berstatus `ok` untuk setiap K. Silhouette rerata 0,4827 / 0,4454 / 0,4176 untuk K=2/3/4 |
| GLCM | 751 / 702 / 34 window untuk sampel utama, sensitivitas dan tanpa overlap |
| Hasil akhir | Tabel metrik, koefisien, jumlah pasangan dan tiga grafik pada pembahasan |

Catat tanggal, versi Python, versi paket, jumlah sel yang selesai dan setiap selisih terhadap [tabel K-Means](runs/phase15/outputs/evaluation/kmeans_summary.csv) dan [korelasi](runs/phase15/outputs/evaluation/glcm_do_correlations.csv). Notebook menggunakan batas minimum versi dari proyek. Pip pada Colab dapat memilih versi berbeda dari `uv.lock`.

Sel tambahan berikut memeriksa identitas input dan versi pustaka sesudah notebook dijalankan.

~~~python
from hashlib import sha256
from importlib.metadata import version

assert sha256(source_path.read_bytes()).hexdigest() == (
    "4c5c8631799f28c87d7cf5861b12e62348713716e18f7b514ae117b69d3eed98"
)
print(sys.version)
for name in ["numpy", "pandas", "scipy", "scikit-learn", "scikit-image",
             "matplotlib", "seaborn", "pillow", "pyyaml"]:
    print(name, version(name))
~~~

Jika perlu menyimpan artefak numerik, jalankan di sesi Colab sebelum terputus.

~~~python
import shutil
archive = shutil.make_archive("hasil_notebook", "zip", root_dir=workspace)
colab_files.download(archive)
~~~

## Jika terjadi kendala

- **Pip atau impor gagal.** Periksa versi Python dan pesan pertama yang gagal. Mulai sesi bersih jika ada konflik paket. Untuk reproduksi terkunci gunakan [lingkungan lokal](README.md#menjalankan-aqualab-studio).
- **Unggahan dibatalkan, ganda, kosong atau salah format.** Jalankan ulang sel pemuatan dan pilih satu CSV asli. Periksa checksum jika hasil berbeda. Timestamp harus tanpa zona waktu.
- **Tidak ada window valid.** Periksa keberadaan 24 titik berurutan berjarak lima menit pada node yang sama. Jangan mengisi jeda. Jika data diganti, mulai sesi bersih agar keluaran tidak bercampur.
- **Correlation menjadi NaN.** Pada tekstur konstan, periksa kolom `windows_none_valid`. Fitur lain tetap dapat dihitung.

## Uji kesetaraan lokal opsional

Gunakan hanya jika perlu memeriksa eksekusi baru. Tempatkan notebook dan CSV saja dalam direktori kosong. Pilih kernel lingkungan proyek atau jalankan perintah PowerShell ini dari root proyek.

~~~powershell
$uji = Join-Path ([IO.Path]::GetTempPath()) ("aqualab-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $uji | Out-Null
Copy-Item -LiteralPath 'notebooks/PCD_GASF_Analisis_DO.ipynb','data/source/aggregated_data (1).csv' -Destination $uji
$python = (Resolve-Path .venv/Scripts/python.exe).Path
$env:PCD_PHASE15_CLI = (Resolve-Path runs/phase15).Path
$env:PCD_PHASE15_NOTEBOOK = Join-Path $uji 'pcd_notebook_run'
Push-Location -LiteralPath $uji
try {
    & $python -m nbconvert --execute --to notebook PCD_GASF_Analisis_DO.ipynb --ExecutePreprocessor.timeout=900 --output hasil.ipynb
    if ($LASTEXITCODE -ne 0) { throw 'Eksekusi notebook gagal' }
} finally { Pop-Location }
& $python -m pytest -q tests/test_glcm_refinement.py::test_cli_notebook_reproduce_research_outputs
~~~

Gunakan terminal baru tanpa pengaturan `PCD_NOTEBOOK_DATA` atau `PCD_NOTEBOOK_OUT` yang menimpa lokasi input dan keluaran. Uji membandingkan 13 CSV, tiga arsip array dan 3.004 PNG terhadap referensi lokal. Hasil lintas platform atau versi pustaka perlu diperiksa jika berbeda.
