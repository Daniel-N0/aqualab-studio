"""GUI lokal untuk Mini Exhibition Pengolahan Citra Digital."""
from html import escape
from pathlib import Path

import streamlit as st

from src.demo_workspace import DatasetInput, RunLibrary, inspect_dataset
from src.gui_results import evaluation_view, glcm_view, overview, segment_details, segment_view
from src.gui_views import choose_window, data_view, dataset_metrics, title, toolbar, transformation_view


PROJECT = Path(__file__).resolve().parent
LOCAL = "Dataset lokal"
UPLOAD = "Unggah CSV"


@st.cache_data(show_spinner=False, max_entries=6)
def inspect_selected(dataset, config):
    return inspect_dataset(dataset, config)


def update_upload():
    uploaded = st.session_state.get("csv_picker")
    st.session_state["uploaded_input"] = DatasetInput(uploaded.name, uploaded.getvalue()) if uploaded else None


def dataset_source(library):
    if st.session_state.get("source_choice", LOCAL) == UPLOAD:
        return st.session_state.get("uploaded_input")
    path = library.project / library.config["source"]
    if path.is_file():
        return DatasetInput(path.name, path.read_bytes())
    return None


def choose_result(library, dataset):
    scope = library.key(dataset)
    active = st.session_state.get("active_run")
    if active and active[0] == scope:
        return active[1]
    return library.find(dataset)


MENUS = {
    "Data & QC": {"data": "Deret waktu", "qc": "Kontrol kualitas"},
    "Transformasi": {"gasf": "Normalisasi dan GASF", "pixels": "Kanal RGB dan histogram"},
    "Segmentasi": {"segmentation": "Hasil K-Means", "centroids": "Centroid dan perbandingan K"},
    "GLCM": {"glcm": "Peta label dan fitur", "grayscale": "Pembanding grayscale"},
    "Evaluasi": {"evaluation": "Ringkasan hasil", "samples": "Subset dan sensitivitas"},
}


def switch_view(key=None):
    st.session_state["view"] = st.session_state[key] if key else "home"


def studio(library):
    view = st.session_state.get("view", "home")
    with st.container(horizontal=True, key="topbar", gap="xxsmall", vertical_alignment="center"):
        st.button("Beranda", key="home", type="primary" if view == "home" else "tertiary", on_click=switch_view)
        for group, options in MENUS.items():
            key = "menu_" + next(iter(options))
            st.menu_button(group, list(options), format_func=options.get, key=key,
                           type="primary" if view in options else "tertiary", on_click=switch_view, args=(key,))
        context = st.empty()
        with st.popover("Dataset"):
            source = st.radio("Sumber CSV", (LOCAL, UPLOAD), horizontal=True, key="source_choice")
            if source == UPLOAD:
                st.file_uploader("Unggah CSV kualitas air", type="csv", on_change=update_upload, key="csv_picker")
            action = st.container(gap="small")
    dataset = dataset_source(library)
    if source == UPLOAD and dataset and not st.session_state.get("csv_picker"):
        st.text(f"CSV aktif dari sesi ini · {dataset.name}")
    if dataset is None:
        st.info("Pilih CSV kualitas air di menu Dataset untuk memulai." if source == UPLOAD
                else "Dataset lokal tidak ditemukan. Gunakan pilihan unggah CSV.")
        return

    try:
        checked = inspect_selected(dataset, library.config)
    except (ValueError, OverflowError, OSError) as error:
        st.error("CSV tidak dapat digunakan. Periksa encoding, kolom wajib, dan isi data.")
        with st.expander("Detail pemeriksaan CSV"):
            st.write(str(error))
        return
    if checked[5].shape[0]:
        st.warning(f"{len(checked[5])} rekaman tidak lolos pemeriksaan timestamp atau nilai. Lihat Data & QC → Kontrol kualitas.")
    window_count = checked[-1]
    if not window_count:
        st.warning("Tidak ada segmen yang cukup panjang untuk membentuk window.")
    scope = library.key(dataset)
    result = choose_result(library, dataset)
    with action:
        use_saved = st.checkbox("Gunakan hasil tersimpan", value=True, width="content",
                                help="Hapus centang untuk menghitung ulang saat menekan Jalankan Analisis.") if result else False
        run = st.button("Jalankan Analisis", disabled=not window_count, type="primary")
    if run:
        try:
            if use_saved:
                st.success("Analisis siap ditinjau. Hasil tersimpan dimuat tanpa menghitung ulang.")
            else:
                with st.spinner("Menghitung hasil analisis baru…"):
                    result = library.execute(dataset)
                st.success("Analisis baru selesai dan hasilnya disimpan.")
            st.session_state["active_run"] = (scope, result)
        except (RuntimeError, OSError) as error:
            st.error("Analisis baru gagal. Hasil sebelumnya tetap dipertahankan.")
            with st.expander("Detail kegagalan analisis"):
                st.write(str(error))
    status = result.origin if result else "Belum dianalisis"
    name = escape(dataset.name)
    context.html(f'<div class="status"><span title="{name}">{name}</span><small>{escape(status)}</small></div>')
    config = library.config
    with st.container(key="stage", gap="small"):
        if not result:
            dataset_metrics(checked)
            if window_count:
                st.info("CSV valid. Buka Dataset lalu pilih Jalankan Analisis untuk membuat citra dan melihat setiap window.")
            data_view(checked, None, None, config)
            return
        if not use_saved and not run:
            st.caption("Hasil terakhir ditampilkan. Jalankan Analisis akan menghitung ulang.")
        root = result.root
        if view == "home":
            overview(root, scope, config, checked)
            return
        group, label = next((group, items[view]) for group, items in MENUS.items() if view in items)
        st.html(f'<div class="heading page-heading"><small>{escape(group)}</small><strong>{escape(label)}</strong></div>')
        if view in ("evaluation", "samples"):
            evaluation_view(root, config, detailed=view == "samples")
            return
        if view in ("segmentation", "centroids"):
            row, details = segment_view(root, scope, config, detailed=view == "centroids")
            if view == "centroids":
                segment_details(root, scope, row.window_id, config, **details)
            return
        if view == "qc":
            dataset_metrics(checked)
            data_view(checked, result, None, config, quality=True)
            return
        with toolbar():
            row = choose_window(root, scope, "studio")
            controls = st.container(horizontal=True, vertical_alignment="center", gap="xsmall")
        if view == "data":
            data_view(checked, result, row, config, quality=False, controls=controls)
        elif view in ("gasf", "pixels"):
            transformation_view(root, scope, row, controls, pixels=view == "pixels")
        elif view in ("glcm", "grayscale"):
            glcm_view(root, scope, config, row, controls, grayscale=view == "grayscale")


def main():
    st.set_page_config(page_title="Aqualab Studio | Water Quality Image Analysis", layout="wide",
                       menu_items={"About": "Water Quality Image Analysis · ULM"})
    st.html(PROJECT / "src" / "aqualab.css")
    library = RunLibrary(PROJECT)
    try:
        studio(library)
    except (FileNotFoundError, KeyError, IndexError) as error:
        st.error("Sebagian hasil tidak dapat dibuka. Periksa dataset dan hasil aktif.")
        with st.expander("Rincian artefak"):
            st.write(str(error))


if __name__ == "__main__":
    main()
