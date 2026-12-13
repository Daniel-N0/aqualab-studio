"""Penyiapan dataset dan pemilihan hasil eksperimen untuk GUI lokal."""
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from src.data_processing import build_windows, clean_records, load_dataset
from src.pipeline import read_config


PIPELINE_FILES = ("data_processing.py", "imaging.py", "glcm.py", "refinement.py", "evaluation.py", "pipeline.py")
PIPELINE_PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "scikit-image", "pillow", "pyyaml", "matplotlib", "seaborn")
SUMMARY = "outputs/evaluation/pipeline_summary.json"
REQUIRED_ARTIFACTS = (
    SUMMARY, "data/processed/window_metadata.csv", "data/processed/cleaned_data.csv",
    "outputs/gasf/gasf_matrices.npz", "outputs/rgb/rgb_manifest.csv",
    "outputs/segmentation/segmentation_metrics.csv", "outputs/segmentation/label_maps.npz",
    "outputs/features/glcm_per_angle.csv", "outputs/features/glcm_mean_features.csv",
    "outputs/features/glcm_representations.npz", "outputs/evaluation/glcm_do_correlations.csv",
    "outputs/evaluation/kmeans_summary.csv", "outputs/evaluation/observed_do_examples.csv",
)
MAX_CSV_BYTES = 10 * 1024 * 1024


@dataclass(frozen=True)
class DatasetInput:
    name: str
    content: bytes

    @property
    def digest(self):
        return sha256(self.content).hexdigest()


@dataclass(frozen=True)
class RunResult:
    root: Path
    origin: str


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pipeline_signature(project):
    fingerprint = sha256()
    for relative in ("config.yaml", "run_pipeline.py", *(f"src/{name}" for name in PIPELINE_FILES)):
        fingerprint.update(relative.encode())
        fingerprint.update(sha256((project / relative).read_bytes()).digest())
    fingerprint.update(platform.python_version().encode())
    for name in PIPELINE_PACKAGES:
        fingerprint.update(f"{name}={version(name)}\n".encode())
    return fingerprint.hexdigest()


def inspect_dataset(dataset, config):
    """Jalankan loader dan QC penelitian langsung pada byte yang dipilih."""
    from io import BytesIO

    if not dataset.content:
        raise ValueError("CSV kosong.")
    if len(dataset.content) > MAX_CSV_BYTES:
        raise ValueError("Ukuran CSV melebihi batas 10 MB.")
    raw, parsed = load_dataset(BytesIO(dataset.content))
    if raw.empty:
        raise ValueError("CSV tidak berisi baris pengamatan.")
    interval = config["interval_minutes"]
    cleaned, duplicates, anomalies, rejected, qc = clean_records(parsed, interval)
    metadata, _ = build_windows(cleaned, config["window_size"], config["stride"], interval)
    return raw, parsed, cleaned, duplicates, anomalies, rejected, qc, len(metadata)


def usable_result(path):
    if not all((path / name).is_file() for name in REQUIRED_ARTIFACTS):
        return False
    try:
        summary = read_json(path / SUMMARY)
        return summary["experiment"]["valid_windows"] > 0
    except (OSError, ValueError, TypeError, KeyError):
        return False


class RunLibrary:
    """Membuka hasil tervalidasi atau menerbitkan direktori hasil baru setelah selesai."""
    def __init__(self, project):
        self.project = project.resolve()
        self.config_path = self.project / "config.yaml"
        self.config = read_config(self.config_path)
        self.method = pipeline_signature(self.project)
        self.results = self.project / "runs" / "gui"

    def identity(self, dataset):
        return {"dataset_sha256": dataset.digest, "pipeline_signature": self.method}

    def key(self, dataset):
        return sha256(f"{dataset.digest}:{self.method}".encode()).hexdigest()

    def _baseline(self, dataset):
        identity_file = self.project / "src" / "gui_phase15.json"
        baseline = self.project / "runs" / "phase15"
        try:
            matches = read_json(identity_file) == self.identity(dataset)
        except (OSError, ValueError):
            matches = False
        return RunResult(baseline, "Eksperimen Fase 15") if matches and usable_result(baseline) else None

    def _cached(self, dataset):
        folder = self.results / self.key(dataset)
        for run in sorted(folder.glob("run-*"), key=lambda item: item.stat().st_mtime_ns, reverse=True):
            try:
                if read_json(run / "gui_run.json") == self.identity(dataset) and usable_result(run):
                    return RunResult(run, "Hasil lokal tersimpan")
            except (OSError, ValueError):
                continue
        return None

    def find(self, dataset):
        return self._baseline(dataset) or self._cached(dataset)

    def execute(self, dataset):
        self.results.mkdir(parents=True, exist_ok=True)
        group = self.results / self.key(dataset)
        group.mkdir(exist_ok=True)
        if not group.resolve().is_relative_to(self.project / 'runs' / 'gui'):
            raise RuntimeError('Direktori cache berada di luar workspace.')
        with TemporaryDirectory(prefix=".pcd-incomplete-", dir=group) as scratch:
            stage = Path(scratch)
            incoming = stage / "dataset.csv"
            incoming.write_bytes(dataset.content)
            report = stage / "result"
            config = stage / "config.yaml"
            config.write_bytes(self.config_path.read_bytes())
            env = {**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
            invocation = [
                sys.executable, "-B", str(self.project / "run_pipeline.py"), "--data", str(incoming),
                "--config", str(config), "--workspace", str(report),
            ]
            try:
                completed = subprocess.run(invocation, cwd=self.project, env=env, capture_output=True,
                                           text=True, encoding="utf-8", errors="replace", timeout=600)
            except subprocess.TimeoutExpired as error:
                raise RuntimeError("Pipeline belum selesai setelah 10 menit.") from error
            if completed.returncode:
                lines = [line.strip() for line in completed.stderr.splitlines() if line.strip()]
                detail = lines[-1] if lines else f"kode keluar {completed.returncode}"
                raise RuntimeError(f"Pipeline berhenti: {detail}")
            if not usable_result(report):
                raise RuntimeError("Pipeline tidak menghasilkan artefak demonstrasi yang lengkap.")
            (report / "gui_run.json").write_text(json.dumps(self.identity(dataset)), encoding="utf-8")
            (report / "logs" / "gui_pipeline.txt").write_text(completed.stdout + completed.stderr, encoding="utf-8")
            destination = group / f"run-{uuid4().hex}"
            if pipeline_signature(self.project) != self.method:
                raise RuntimeError("Konfigurasi pipeline berubah ketika eksekusi berlangsung.")
            if not report.resolve().is_relative_to(group.resolve()) or destination.resolve().parent != group.resolve():
                raise RuntimeError("Direktori hasil berada di luar direktori cache dataset.")
            report.rename(destination)
        return RunResult(destination, "Eksekusi dari GUI")
