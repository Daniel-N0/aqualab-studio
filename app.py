"""GUI lokal untuk Mini Exhibition Pengolahan Citra Digital."""
from html import escape
from pathlib import Path

import streamlit as st

from src.demo_workspace import DatasetInput, RunLibrary, inspect_dataset
from src.gui_results import demo_view, evaluation_view, glcm_view, segment_view
from src.gui_views import dashboard, dataset_details, gasf_view, rgb_view, section, time_series, toolbar, metadata


PROJECT = Path(__file__).resolve().parent
NAVIGATION = {
    "Workspace": (
        ("Dashboard", "Beranda", "home", "home"),
        ("Dataset dan QC", "Dataset & QC", "dataset", "table_rows"),
        ("Deret waktu", "Time Series", "time_series", "show_chart"),
    ),
    "Pengolahan citra": (
        ("Transformasi GASF", "Transformasi GASF", "gasf", "grid_on"),
        ("Citra RGB", "Citra RGB", "rgb", "palette"),
        ("Segmentasi K-Means", "Segmentasi K-Means", "segmentation", "grid_view"),
        ("Fitur GLCM", "Fitur GLCM", "glcm", "texture"),
    ),
    "Hasil": (
        ("Evaluasi", "Evaluasi", "evaluation", "bar_chart"),
        ("Demonstrasi UAS", "Demonstrasi", "demo", "play_circle"),
    ),
}
LOCAL = "Dataset lokal"
UPLOAD = "Unggah CSV"


@st.cache_data(show_spinner=False, max_entries=6)
def inspect_selected(dataset, config):
    return inspect_dataset(dataset, config)


def update_upload():
    uploaded = st.session_state.get("csv_picker")
    st.session_state["uploaded_input"] = DatasetInput(uploaded.name, uploaded.getvalue()) if uploaded else None


def open_demo():
    st.session_state["navigation"] = "Demonstrasi UAS"


def dataset_source(library):
    selected = st.session_state.get("input_mode", LOCAL)
    if selected == UPLOAD:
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


def dataset_page(library):
    with toolbar():
        source = st.radio("Sumber CSV", (LOCAL, UPLOAD),
                      index=int(st.session_state.get("input_mode") == UPLOAD), horizontal=True, key="source_choice", label_visibility="collapsed", width="content")
        action = st.container(horizontal=True, vertical_alignment="center", gap="small")
    st.session_state["input_mode"] = source
    if source == UPLOAD:
        st.file_uploader("Unggah CSV kualitas air", type="csv", on_change=update_upload, key="csv_picker")
    dataset = dataset_source(library)
    if dataset is None:
        st.info("Pilih CSV kualitas air untuk memulai." if source == UPLOAD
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
        st.warning(f"{len(checked[5])} rekaman tidak lolos pemeriksaan timestamp atau nilai. Lihat tab Anomali dan duplikasi.")
    window_count = checked[-1]
    if not window_count:
        st.warning("Tidak ada segmen yang cukup panjang untuk membentuk window.")
    use_saved = action.checkbox("Gunakan hasil tersimpan jika cocok dengan dataset", value=True, width="content")
    if action.button("Jalankan analisis", disabled=not window_count, type="primary"):
        try:
            result = library.find(dataset) if use_saved else None
            if result is None:
                with st.spinner("Membentuk window, citra, dan hasil evaluasi pada CPU…"):
                    result = library.execute(dataset)
            st.session_state["active_run"] = (library.key(dataset), result)
            st.success("Analisis siap ditinjau.")
        except (RuntimeError, OSError) as error:
            st.error("Analisis belum selesai. Periksa rincian sebelum mencoba kembali.")
            with st.expander("Detail kegagalan analisis"):
                st.write(str(error))
    result = choose_result(library, dataset)
    if not result and window_count:
        st.info("CSV siap dianalisis. Pilih Jalankan analisis untuk membuat hasil.")
    dataset_details(checked, dataset, result, library.config)


def select_page(page):
    st.session_state["navigation"] = page


def navigation(page):
    with st.container(horizontal=True, key="topbar", gap=None, vertical_alignment="center"):
        st.markdown(":material/biotech: **AQUALAB STUDIO**", width="content")
        for entries in NAVIGATION.values():
            for route, label, key, _ in entries:
                st.button(label, key=f"nav_{key}", type="primary" if route == page else "tertiary",
                          on_click=select_page, args=(route,))
        return st.empty()


def page_context(holder, source, result):
    name = escape(source.name) if source else "Pilih dataset"
    count = f"{len(metadata(result.root))} window" if result else "Belum dianalisis"
    holder.html(f'<div class="status"><span title="{name}">{name}</span> · {count}</div>')


def main():
    st.set_page_config(page_title="Aqualab Studio | Water Quality Image Analysis", layout="wide",
                       menu_items={"About": "Water Quality Image Analysis · ULM"})
    st.html(PROJECT / "src" / "aqualab.css")
    library = RunLibrary(PROJECT)
    page = st.session_state.get("navigation", "Dashboard")
    context = navigation(page)
    if page == "Dataset dan QC":
        dataset_page(library)
    source = dataset_source(library)
    result = choose_result(library, source) if source else None
    page_context(context, source, result)
    if page == "Dataset dan QC":
        return
    if result is None:
        section(page, "Hasil penelitian akan tampil setelah dataset yang dipilih diproses.")
        st.button("Buka Dataset & QC", on_click=select_page, args=("Dataset dan QC",), type="primary")
        return
    scope = library.key(source)
    try:
        render_page(page, result, scope, library.config)
    except (FileNotFoundError, KeyError, IndexError) as error:
        st.error("Sebagian hasil tidak dapat dibuka. Periksa hasil aktif di Dataset & QC.")
        with st.expander("Rincian artefak"):
            st.write(str(error))
        st.button("Buka Dataset & QC", key="incomplete-results", on_click=select_page, args=("Dataset dan QC",))


def render_page(page, result, scope, config):
    root = result.root
    match page:
        case "Dashboard":
            dashboard(result, scope, open_demo, config)
        case "Deret waktu":
            time_series(root, scope)
        case "Transformasi GASF":
            gasf_view(root, scope)
        case "Citra RGB":
            rgb_view(root, scope)
        case "Segmentasi K-Means":
            segment_view(root, scope, config)
        case "Fitur GLCM":
            glcm_view(root, scope, config)
        case "Evaluasi":
            evaluation_view(root, config)
        case "Demonstrasi UAS":
            demo_view(root, scope, config)


if __name__ == "__main__":
    main()
