# Transformasi Time Series Kualitas Air Menjadi Citra untuk Analisis Dissolved Oxygen pada Budidaya Ikan Nila

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1Gcbt9wFmp6X4xQ4MIvSV5ZOFBpUCbf1j) · [Lihat notebook beserta hasil eksekusi](https://colab.research.google.com/drive/1Gcbt9wFmp6X4xQ4MIvSV5ZOFBpUCbf1j)

**Aqualab Studio** mengubah data tabular oksigen terlarut (DO), temperatur, dan pH menjadi citra RGB. Beranda memperlihatkan bagaimana 24 pengamatan berjarak lima menit membentuk satu citra, bagaimana K-Means mengelompokkan pikselnya, dan bagaimana fitur tekstur GLCM berkaitan dengan rerata DO terukur.

[Menjalankan aplikasi](#menjalankan-aqualab-studio) · [Panduan dan tangkapan layar](#menelusuri-hasil) · [Notebook mandiri](notebooks/PCD_GASF_Analisis_DO.ipynb) · [Panduan Colab](COLAB_EXECUTION_GUIDE.md) · [Hasil Fase 15](#hasil-fase-15)

![Beranda dengan enam panel dari data sensor hingga korelasi fitur GLCM dengan rerata DO](assets/aqualab-studio.jpg)

*Contoh W0724, 9 April 2026 pukul 14.55–16.50, dengan Preview kontras dan K=3. Panel 01–05 mengikuti window yang dipilih. Panel 06 merangkum korelasi pada seluruh 751 window.*

## Menjalankan Aqualab Studio

~~~sh
git clone https://github.com/Daniel-N0/aqualab-studio.git
cd aqualab-studio
~~~

Dari direktori utama proyek, gunakan [uv](https://docs.astral.sh/uv/) untuk memasang lingkungan CPU. Sinkronisasi awal memerlukan internet jika Python dan paket belum tersedia. Gunakan versi Python yang sama dengan eksperimen untuk membuka hasil tersimpan secara otomatis.

~~~sh
uv sync --locked --python 3.13.0
~~~

**Menjalankan aplikasi secara offline.** Setelah sinkronisasi selesai, jalankan perintah berikut dari folder yang sama. Pertahankan `.venv`, CSV sumber, folder `static/` dan `runs/phase15/`. Streamlit melayani aplikasi dan font melalui alamat lokal. Perintah ini memakai paket yang sudah tersedia di komputer.

~~~sh
uv run --offline --locked streamlit run app.py
~~~

Buka alamat yang ditampilkan Streamlit, biasanya [127.0.0.1:8501](http://127.0.0.1:8501/). Dengan lingkungan referensi, Beranda langsung membuka [W0376](assets/gui/beranda.png) dari **Eksperimen Fase 15**.

## Menelusuri hasil

1. Klik **Variasi DO tertinggi** di Beranda untuk membuka W0724 seperti pada gambar utama. Gunakan panah atau ketik ID window untuk berpindah. Gulir tabel **Data tabular** untuk melihat seluruh 24 baris.
2. Cocokkan perubahan pada tiga grafik dengan kanal merah (DO), hijau (temperatur), dan biru (pH). Setiap grafik memiliki skala vertikal sendiri. **Preview kontras** membantu melihat pola tanpa mengubah piksel yang dianalisis. Pilih **Intensitas asli** untuk melihat warna sumber.
3. Buka [menu di bagian atas](assets/gui/menu.png) dan pilih submenu untuk mengganti isi halaman. ID window tetap sama saat berpindah antartahap. **Kontrol kualitas** dan **Evaluasi** merangkum dataset.
4. Di **Segmentasi → Hasil K-Means**, bandingkan K=2, 3, dan 4. **Simpan hasil** mengikuti mode tampilan. Untuk memperoleh PNG sumber, gunakan **Transformasi → Normalisasi dan GASF → Unduh PNG asli**. Beranda dan GLCM utama tetap memakai K=3.

### Galeri tampilan

Klik nama submenu untuk melihat tangkapan layar. Semua contoh per window menggunakan W0724. Pada tampilan **Centroid dan perbandingan K**, K=4 dipilih untuk memeriksa centroid sambil membandingkan ketiga nilai K.

| Menu | Tampilan pertama | Tampilan kedua |
|---|---|---|
| Data & QC | [Deret waktu](assets/gui/deret-waktu.png) | [Kontrol kualitas](assets/gui/kontrol-kualitas.png) |
| Transformasi | [Normalisasi dan GASF](assets/gui/gasf.png) | [Kanal RGB dan histogram](assets/gui/kanal-rgb.png) |
| Segmentasi | [Hasil K-Means](assets/gui/k-means.png) | [Centroid dan perbandingan K](assets/gui/centroid.png) |
| GLCM | [Peta label dan fitur](assets/gui/glcm.png) | [Pembanding grayscale](assets/gui/grayscale.png) |
| Evaluasi | [Ringkasan hasil](assets/gui/evaluasi.png) | [Subset dan sensitivitas](assets/gui/sensitivitas.png) |

### Memilih dataset

Buka [Dataset](assets/gui/dataset.png) di kanan atas untuk beralih antara **Dataset lokal** dan **Unggah CSV**. Gunakan CSV dengan struktur kolom yang sama seperti [data sumber](data/source/aggregated_data%20%281%29.csv). Aplikasi memeriksa data sebelum mengaktifkan **Jalankan Analisis**.

- **Gunakan hasil tersimpan** muncul jika hasil cocok dengan data dan lingkungan aktif. Biarkan tercentang untuk membuka hasil tanpa menghitung ulang.
- Jika hasil referensi belum terbuka, periksa `uv run --locked python --version`. Proyek mendukung Python 3.12–3.14. [Pemeriksaan identitas](src/demo_workspace.py) mencakup versi Python hingga patch, versi pustaka, byte CSV, konfigurasi, dan kode pipeline. Gunakan Python 3.13.0 dan pertahankan CSV asli tanpa menyimpan ulang lewat editor spreadsheet.
- Untuk CSV baru atau perhitungan ulang, pilih **Jalankan Analisis** setelah data lolos pemeriksaan. Hapus centang **Gunakan hasil tersimpan** jika ingin menghitung ulang hasil yang sudah tersedia. Aplikasi menyimpan hasil baru secara terpisah di `runs/gui/`.

## Data dan atribusi

Data sensor membantu mengamati perubahan kualitas air dari waktu ke waktu. Penelitian ini menguji cara menyajikan hubungan antartitik waktu sebagai citra, membandingkan pemisahan kelompok piksel dan mengukur asosiasi deskriptif tekstur dengan DO terukur.

[CSV penelitian](data/source/aggregated_data%20%281%29.csv) berasal dari [DO-Forecasting-Tilapia-Dataset](https://github.com/AhmedTheNetCoder/DO-Forecasting-Tilapia-Dataset) oleh **Ahmed M. Al-Khaldi, Ragavesh Dhandapani dan Mohammed A. Al-Badri**. Rujukan penelitian sumber tersedia di [Sensors 26, 4242 (2026)](https://doi.org/10.3390/s26134242). Data budidaya nila di Oman ini dibagikan berdasarkan [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Salinan [aggregated_data.csv](https://github.com/AhmedTheNetCoder/DO-Forecasting-Tilapia-Dataset/blob/main/data/processed/aggregated_data.csv) memakai nama lokal `aggregated_data (1).csv`. Isi berkas identik saat diverifikasi pada 12 Desember 2026. Data bersih, matriks, citra, fitur, dan tabel hasil merupakan olahan proyek ini. Lisensi dataset hanya berlaku untuk materi yang dicakupnya.

~~~text
SHA-256  4c5c8631799f28c87d7cf5861b12e62348713716e18f7b514ae117b69d3eed98
~~~

## Lisensi dan penggunaan

| Materi | Ketentuan |
|---|---|
| Dataset | Penulis sumber merilis data dengan [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Sertakan atribusi, tautan lisensi dan keterangan perubahan saat membagikan data atau adaptasinya. |
| Aset pihak ketiga | Font [Instrument Sans](static/instrumentsans-OFL.txt) dan [Fragment Mono](static/fragmentmono-OFL.txt) masing-masing menyertakan SIL Open Font License 1.1. |
| Kode sumber | Pemilik belum menetapkan lisensi kode sumber. Untuk izin penggunaan ulang kode, hubungi pemilik repositori. |

## Alur penelitian

~~~mermaid
flowchart TD
    A["897 rekaman"] --> B["QC dan 8 segmen waktu"]
    B --> C["751 window × 24 titik"]
    C --> D["Min–Max global dan GASF"]
    D --> E["RGB 24 × 24"]
    E --> F["K-Means per citra"]
    F --> G["Label dan centroid K=3"]
    G --> H["GLCM empat sudut"]
    E -->|Grayscale pembanding| H
    H --> I["Pearson dan Spearman"]
    C -->|Statistik DO| I
~~~

1. **Kontrol kualitas.** Pada satu node, dua duplikat dihapus dengan memilih `reading_count` tertinggi lalu baris pertama jika seri. Dari 895 rekaman bersih, tiga ditandai dan dipertahankan. Tujuh jeda memisahkan [delapan segmen](runs/phase15/data/processed/continuous_segments.csv) tanpa interpolasi.
2. **Window.** Setiap window berisi 24 titik berinterval lima menit dengan langkah satu titik dalam segmen yang sama. Rentang timestamp pertama hingga terakhir 115 menit, dengan cakupan agregasi 120 menit. Statistik DO dihitung dari 24 nilai `do_mean`.
3. **Citra.** Tiap parameter diskalakan secara global ke [−1, 1]. Gramian Angular Summation Field (GASF) menghitung `cos(arccos(xᵢ) + arccos(xⱼ))`. Kanal merah, hijau dan biru masing-masing memuat DO, temperatur dan pH. PNG lossless menyimpan piksel uint8.
4. **Segmentasi.** K-Means mengelompokkan 576 piksel RGB per citra. [Konfigurasi](config.yaml) menetapkan K=3 sebagai analisis utama, K=2 dan 4 sebagai pembanding, `random_state=42` dan `n_init=10`.
5. **Tekstur.** Gray-Level Co-occurrence Matrix (GLCM) memakai peta label K=3. Pembandingnya adalah grayscale centroid K=3 dan grayscale RGB GASF, masing-masing 32 level. Matriks simetris ternormalisasi memakai jarak satu piksel dan sudut 0°, 45°, 90°, 135°.

[Lihat deret waktu dan matriks GASF](runs/phase15/outputs/gasf/timeseries_vs_gasf.png) · [Bandingkan tiga representasi GLCM](runs/phase15/outputs/figures/glcm_representations.png)

## Hasil Fase 15

### Sebelum dan sesudah segmentasi

Gambar hasil eksperimen berikut menggunakan W0378. Panel paling kiri menunjukkan RGB GASF asli. Tiga panel berikutnya mengganti setiap piksel dengan warna centroid kelompoknya. Pratinjau kontras di aplikasi hanya mengubah tampilan. Pengukuran menggunakan intensitas asli.

![RGB asli W0378 diikuti rekonstruksi K=2, K=3 dan K=4](runs/phase15/outputs/segmentation/segment_results.png)

[Contoh DO rendah dan tinggi](runs/phase15/outputs/figures/observed_do_examples.png) menggunakan W0141 (7,475 mg/L) dan W0231 (8,829 mg/L), masing-masing terdekat dengan persentil 10 dan 90 dataset. Batas ini relatif terhadap sampel.

### Evaluasi K-Means

Seluruh 2.253 evaluasi berhasil. Tabel berikut merangkum rata-rata pada 751 window. [Tabel lengkap](runs/phase15/outputs/evaluation/kmeans_summary.csv) juga memuat subset 100 dan 500 window yang tersebar menurut waktu.

| K | Silhouette ↑ | Davies–Bouldin ↓ | Inertia ↓ |
|---:|---:|---:|---:|
| 2 | **0,4827** | 0,8019 | 46.021,60 |
| 3 | 0,4454 | **0,7948** | 26.273,16 |
| 4 | 0,4176 | 0,8159 | 18.561,43 |

K=2 memberi Silhouette tertinggi. K=3 memberi Davies–Bouldin terendah dan tetap menjadi dasar analisis tekstur sesuai rancangan awal. Inertia cenderung turun saat jumlah kelompok bertambah. Ketiga metrik menilai pengelompokan piksel.

### Tekstur dan DO

Pada peta label K=3, hubungan Homogeneity UTS dengan rerata DO berarah negatif pada ketiga kelompok. Uji sensitivitas mempertahankan skala global dan mencocokkan node serta waktu awal–akhir window.

| Kelompok | Pasangan valid | Pearson r | Spearman ρ |
|---|---:|---:|---:|
| Utama | 751 | −0,3375 | −0,4595 |
| Tanpa tiga rekaman bertanda | 702 | −0,3375 | −0,4647 |
| Tanpa tumpang tindih | 34 | −0,3521 | −0,4255 |

Energy UTS sama dengan ASM. Homogeneity UTS membagi probabilitas setiap pasangan level dengan `1 + abs(i − j)` sebelum menjumlahkannya. Varian scikit-image tersimpan terpisah. **Correlation GLCM** mengukur hubungan antarpiksel. Sudut dengan salah satu varians marginal ≤ 10⁻¹² diabaikan untuk fitur ini. Jika seluruh sudut gugur, nilainya NaN. Pada kelompok utama terdapat 751, 508 dan 603 window dengan Correlation terdefinisi pada label, grayscale centroid dan grayscale GASF.

[Koefisien dan jumlah pasangan](runs/phase15/outputs/evaluation/glcm_do_correlations.csv) · [Validitas sudut](runs/phase15/outputs/evaluation/glcm_zero_variance_summary.csv) · [Peta Spearman](runs/phase15/outputs/figures/feature_do_spearman_r.png)

### Batas interpretasi

- Data berasal dari satu node. Window bertetangga berbagi 23 dari 24 titik. Ketergantungan temporal masih mungkin pada kelompok tanpa tumpang tindih.
- DO ikut membentuk kanal merah. Asosiasi ini bersifat deskriptif dan tidak membuktikan kausalitas atau kemampuan prediksi.
- Pembalikan tanda global dapat menghasilkan GASF yang sama. Label klaster berlaku per citra. [Enam permutasi](runs/phase15/outputs/features/glcm_label_permutation_summary.csv) mempertahankan rekonstruksi saat palet ikut dipetakan, tetapi beberapa fitur berubah bersama penomoran label.

## Validasi Google Colab

Pada 13 Desember 2026, **seluruh 19 sel penelitian berhasil dieksekusi di Google Colab** dengan CPU dan Python 3.13.18. [Notebook resmi](https://colab.research.google.com/drive/1Gcbt9wFmp6X4xQ4MIvSV5ZOFBpUCbf1j) memuat 10 tabel dan tiga gambar yang dapat dilihat tanpa menjalankan ulang analisis. Salinan Colab juga memuat sel audit lingkungan dan catatan atribusi.

Perbandingan dengan Fase 15 mencakup 28 CSV, lima arsip array, parameter normalisasi dan 3.004 PNG. Ketiga kelompok berisi 751, 702 dan 34 window. Seluruh 2.253 evaluasi segmentasi valid dan rerata Silhouette serta Davies–Bouldin sama untuk setiap K.

| Yang dibandingkan | Hasil |
|---|---|
| RGB dan rekonstruksi centroid | Seluruh piksel identik. Kompresi PNG menghasilkan byte berkas berbeda. |
| Label K-Means dan fitur GLCM | Seluruh label untuk K=2, 3 dan 4 identik. Fitur per sudut dan rerata GLCM juga identik. |
| Spearman | Semua 324 koefisien dan peringkat identik. |
| GASF | Selisih absolut maksimum 8,882 × 10⁻¹⁶ pada elemen matriks. |
| Pearson | Selisih absolut maksimum 5,551 × 10⁻¹⁶. Delapan dari 324 peringkat absolut bergeser satu posisi pada nilai Correlation GLCM yang hampir seri. |

## Reproduksi dan pengujian

Untuk menghitung ulang seluruh pipeline secara terpisah, gunakan direktori keluaran baru. Tanpa `--workspace`, CLI menulis ke `runs/phase15` sehingga dapat menimpa berkas referensi.

~~~sh
uv run --offline --locked python run_pipeline.py --config config.yaml --workspace runs/reproduction
uv run --offline --locked python -m pytest -q -rs
~~~

Gunakan `--data` untuk CSV lain. Bandingkan `outputs/evaluation/pipeline_summary.json` dan `kmeans_summary.csv` pada direktori baru dengan [ringkasan referensi](runs/phase15/outputs/evaluation/pipeline_summary.json) dan tabel di atas. Waktu komputasi dapat berbeda. Pada checkout bersih dengan lingkungan referensi, tiga tes integrasi memerlukan bukti lokal tambahan berupa snapshot lama, cache GUI atau hasil notebook independen. Opsi `-rs` menampilkan alasan setiap tes yang dilewati.

**Google Colab.** Buka [hasil tersimpan](https://colab.research.google.com/drive/1Gcbt9wFmp6X4xQ4MIvSV5ZOFBpUCbf1j) atau unggah [notebook](notebooks/PCD_GASF_Analisis_DO.ipynb) ke [Colab](https://colab.research.google.com/), gunakan runtime CPU dan jalankan sel berurutan. Pilih satu CSV sumber saat diminta. Fungsi sudah tertanam. Ikuti [panduan eksekusi dan pemeriksaan hasil](COLAB_EXECUTION_GUIDE.md) untuk membandingkan hasil lokal dan Colab.

## Struktur repositori

| Lokasi | Isi |
|---|---|
| `app.py`, `src/gui_*.py`, `src/demo_workspace.py` | Navigasi, visualisasi dan pemilihan hasil tersimpan |
| `.streamlit/`, `src/aqualab.css`, `static/`, `assets/` | Tema, CSS, font [Instrument Sans](static/instrumentsans-OFL.txt) dan [Fragment Mono](static/fragmentmono-OFL.txt) beserta lisensi, screenshot |
| `run_pipeline.py`, `src/`, `config.yaml` | CLI, pengolahan data, citra, tekstur dan evaluasi |
| `pyproject.toml`, `uv.lock` | Dependensi dan versi terkunci, termasuk grup GUI |
| `data/source/`, `runs/phase15/` | CSV sumber dan keluaran terpilih untuk aplikasi serta analisis |
| `notebooks/`, `tests/` | Notebook, skrip pembangun dan regresi otomatis |
