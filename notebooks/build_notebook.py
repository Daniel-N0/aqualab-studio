"""Bangun notebook mandiri dari fungsi yang sama dengan pipeline terminal."""
import ast
import tomllib
from pathlib import Path
from textwrap import dedent

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]


def embedded_module(filename):
    source = (ROOT / "src" / filename).read_text(encoding="utf-8")
    nodes = ast.parse(source).body
    return "\n\n".join(
        ast.get_source_segment(source, node)
        for node in nodes
        if not (isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("src."))
    )


def md(text):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text):
    return nbf.v4.new_code_cell(dedent(text).strip())


def make_notebook():
    config_yaml = (ROOT / "config.yaml").read_text(encoding="utf-8").rstrip()
    setup = '''
        import os
        from pathlib import Path
        import subprocess
        import sys

        from IPython.display import Markdown, display

        try:
            from google.colab import files as colab_files
        except ImportError:
            colab_files = None

        requirements = REPLACE_DEPENDENCIES
        if colab_files is not None:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", *requirements], check=True)

        import yaml
        config = yaml.safe_load(REPLACE_CONFIG)
        workspace = Path(os.getenv("PCD_NOTEBOOK_OUT", "pcd_notebook_run"))
    '''
    dependencies = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    setup = setup.replace("REPLACE_DEPENDENCIES", repr(dependencies)).replace("REPLACE_CONFIG", repr(config_yaml))
    cells = [
        md('''
            # Transformasi Time Series Kualitas Air Menjadi Citra untuk Analisis Dissolved Oxygen pada Budidaya Ikan Nila

            Tujuan penelitian adalah merepresentasikan deret waktu DO, temperatur, dan pH sebagai citra
            GASF RGB, lalu mengamati segmentasi dan kaitan fitur tekstur dengan DO yang terukur.
            Unggah CSV asli di Colab dan jalankan semua sel. Notebook menyimpan artefak lokal sesi.
        '''),
        md('''
            ## 2. Persiapan environment
            Pada Colab, sel berikut memasang dependensi CPU. Pada eksekusi lokal, pilih kernel environment
            proyek. Definisi fungsi di bawah ini diambil dari modul produksi saat notebook dibangun dan
            sudah disertakan di dalam notebook.
        '''),
        code(setup),
        *[code(embedded_module(name)) for name in ("data_processing.py", "imaging.py", "glcm.py", "refinement.py", "evaluation.py", "pipeline.py")],
        md("## 3. Pemuatan data"),
        code('''
            paths = prepare_paths(workspace)
            expected = Path(config["source"]).name
            supplied = os.getenv("PCD_NOTEBOOK_DATA")
            if supplied:
                source_path = Path(supplied)
            elif colab_files is not None:
                uploaded = colab_files.upload()
                if len(uploaded) != 1:
                    raise ValueError("Unggah tepat satu CSV asli.")
                source_path = Path(next(iter(uploaded)))
                if source_path.suffix.lower() != ".csv":
                    raise ValueError("File sumber harus berformat CSV.")
            else:
                choices = [Path(expected), Path(config["source"]), Path("..") / config["source"]]
                source_path = next((candidate for candidate in choices if candidate.is_file()), choices[0])
            source, parsed = load_dataset(source_path)
            display(source.head())
        '''),
        md("## 4. Exploratory Data Analysis\nGaris deret waktu digambar terpisah untuk setiap segmen."),
        code('''
            interval = config["interval_minutes"]
            eda = run_eda(source, parsed, paths["eda"], interval)
            display(pd.Series(eda, name="hasil pemeriksaan").to_frame())
        '''),
        md("## 5. Quality control\nPilih reading count tertinggi, lalu baris paling awal jika seri. Jeda tetap dipisahkan."),
        code('''
            cleaned, duplicates, anomalies, rejected, qc = clean_records(parsed, interval)
            save_qc(cleaned, duplicates, anomalies, rejected, qc, paths["processed"], paths["logs"])
            display(pd.Series(qc, name="jumlah").to_frame())
        '''),
        md("## 6. Sliding window\nSebanyak 24 titik lima menit menghasilkan cakupan agregasi 120 menit dan selisih timestamp 115 menit."),
        code('''
            metadata, windows = build_windows(cleaned, config["window_size"], config["stride"], interval)
            if metadata.empty or not metadata.window_id.is_unique:
                raise ValueError("Dataset tidak menghasilkan window unik yang valid.")
            save_windows(metadata, windows, paths["processed"])
            sensitivity = compare_anomaly_sensitivity(cleaned, metadata, config)
            sensitivity.to_csv(paths["processed"] / "anomaly_sensitivity.csv", index=False)
            display(sensitivity)
        '''),
        md("## 7. Normalisasi\nSkala global per parameter mempertahankan level relatif antar-window pada masukan GASF."),
        code('''
            scaler = fit_scaler(cleaned)
            normalized = scale_minmax(windows, **scaler)
            save_scaler(scaler, paths["processed"] / "scaler.json")
            np.savez_compressed(paths["processed"] / "normalized_windows.npz", values=normalized,
                                window_ids=metadata.window_id.to_numpy(dtype=str))
            display(scaler)
        '''),
        md("## 8. Transformasi GASF\nGASF menyatakan hubungan angular. Pembalikan tanda global menghasilkan matriks yang sama."),
        code('''
            matrices = gasf(normalized)
            validate_gasf(matrices, len(metadata), config["window_size"])
            save_gasf(windows, normalized, metadata, matrices, paths["gasf"])
            print("Dimensi GASF", matrices.shape)
        '''),
        md("## 9. Pembentukan citra RGB\nDO, temperatur, dan pH mengisi kanal R, G, dan B. PNG berukuran asli 24 × 24."),
        code('''
            rgb = gasf_to_rgb(matrices)
            save_rgb(rgb, metadata, paths["rgb"], config["window_size"])
            print("Jumlah PNG", len(rgb))
        '''),
        md("## 10. Segmentasi K-Means\nK=3 merupakan konfigurasi utama. K=2 dan K=4 digunakan sebagai pembanding."),
        code('''
            metrics, labels = run_segmentation(rgb, metadata, config, paths["segmentation"])
            display(metrics.groupby(["k", "status"]).size().rename("window").to_frame())
        '''),
        md("""
            ## 11. Ekstraksi GLCM

            Peta label K=3 (3 level) menjadi sumber utama sesuai laporan UTS. Pembanding memakai
            grayscale dari RGB centroid K=3 dan dari RGB GASF, keduanya dengan 32 level. Grayscale
            memakai bobot RGB 0,2125, 0,7154, dan 0,0721. Seluruh GLCM memakai jarak 1, sudut
            0°, 45°, 90°, 135°, simetris, dan normalisasi probabilitas.

            Energy UTS = ASM = Σ P(i,j)² dan Energy scikit-image = √ASM. Homogeneity UTS memakai
            penyebut 1 + |i−j| dan Homogeneity scikit-image memakai 1 + (i−j)². Untuk Correlation
            terkoreksi, satu sudut diabaikan apabila salah satu varians marginal ≤ 10⁻¹² (level²).
            Rerata memakai sudut valid. Jika semuanya tidak valid, rerata tetap NaN.

            Centroid diurutkan menurut luminans agar reproduksibel. Uji enam permutasi menunjukkan
            bahwa sejumlah fitur ordinal peka terhadap penomoran, meski rekonstruksi RGB tetap sama
            ketika palet centroid ikut dipermutasi.
        """),
        code('''
            features = run_features(rgb, labels, metadata, config, paths["features"], paths["segmentation"])
            perm = pd.read_csv(paths["features"] / "glcm_label_permutation_summary.csv")
            display(perm.groupby("feature").agg(window_berubah_maks=("changed_windows", "max"),
                                                 delta_maks=("max_abs_delta", "max")))
            display(features[["window_id", "source", *GLCM_FEATURES, "do_mean"]].head())
        '''),
        md("## 12. Evaluasi\nSubset 100, 500, dan seluruh window dipilih merata dari urutan waktu. Statistik bersifat deskriptif."),
        code('''
            sensitivities = pair_without_anomalies(metadata, windows, cleaned, scaler, config, paths["evaluation"])
            comparison, correlations, overview = evaluate_experiment(
                metadata, metrics, features, sensitivities, config, paths["outputs"]
            )
            validity = pd.read_csv(paths["evaluation"] / "glcm_zero_variance_summary.csv")
            display(validity[["sampling", "source", "windows", "angles_valid", "angles_invalid", "windows_none_valid"]])
            display(correlations.loc[correlations.do_statistic.eq("do_mean") &
                                     correlations.sampling.eq("overlapping"),
                                     ["source", "feature", "n_pairs", "pearson_r", "spearman_r"]])
            display(comparison[["subset", "k", "silhouette_mean", "davies_bouldin_mean", "inertia_mean"]])
        '''),
        md("## 13. Pembahasan hasil"),
        code('''
            from IPython.display import Image as InlineImage

            complete = comparison[comparison.subset.eq("all")].dropna(subset=["silhouette_mean"])
            if not complete.empty:
                best = complete.loc[complete.silhouette_mean.idxmax()]
                display(Markdown(f"Silhouette rata-rata tertinggi pada seluruh window ditemukan pada "
                                 f"**K={int(best.k)}** ({best.silhouette_mean:.4f}). "
                                 "Perbandingan ini mendeskripsikan separasi cluster piksel."))
            for filename in ("glcm_representations.png", "glcm_zero_variance.png", "feature_do_spearman_r.png"):
                display(InlineImage(filename=str(paths["figures"] / filename)))
        '''),
        md('''
            ## 14. Keterbatasan

            Dataset berasal dari satu node dan mencakup jeda pengamatan. Window bertetangga berbagi
            23 dari 24 titik, dan window tanpa overlap masih dapat bergantung secara temporal. DO ikut
            membentuk kanal R, sehingga koefisien deskriptif mengukur hubungan representasi dengan
            salah satu masukannya. Label cluster berlaku per citra dan tidak menetapkan tingkat DO.
            Klaim prediksi, sebab-akibat, atau p-value dengan asumsi independensi berada di luar analisis.
            Contoh rendah dan tinggi mengacu pada kuantil dataset, tanpa klaim ambang biologis.
        '''),
        md("## 15. Kesimpulan implementasi"),
        code('''
            display(Markdown(f"Pipeline menghasilkan **{len(metadata)} window valid** dan "
                             f"**{len(rgb)} citra RGB** dari **{len(cleaned)} rekaman bersih**. "
                             f"Subset tanpa overlap berisi **{overview['nonoverlapping_windows']} window**. "
                             f"Uji sensitivitas berskala tetap menggunakan **{len(sensitivities)} window**. "
                             f"Seluruh hasil eksperimen tersedia di direktori {paths['outputs']}."))
        '''),
    ]
    notebook = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    })
    nbf.validate(notebook)
    return notebook


if __name__ == "__main__":
    nbf.write(make_notebook(), ROOT / "notebooks" / "PCD_GASF_Analisis_DO.ipynb")
