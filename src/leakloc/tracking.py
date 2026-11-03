"""Experiment tracking: always writes params/metrics JSON under runs/, and mirrors
them to MLflow when it is installed (SQLite store ./mlflow.db, artifacts in ./mlruns;
browse with `mlflow ui --backend-store-uri sqlite:///mlflow.db`)."""
from __future__ import annotations

import json
import subprocess
import time
import warnings
from pathlib import Path

from .config import PROJECT_ROOT


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


class Run:
    def __init__(self, name: str, params: dict | None = None, experiment: str = "leak-localization"):
        self.name = name
        self.dir = PROJECT_ROOT / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}_{name}"
        self.params = {"git_commit": _git_commit(), **(params or {})}
        self.metrics: dict[str, float] = {}
        self._mlflow = None
        try:
            import mlflow
        except ImportError:
            return
        try:
            mlflow.set_tracking_uri(f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}")
            if mlflow.get_experiment_by_name(experiment) is None:
                mlflow.create_experiment(experiment, artifact_location=(PROJECT_ROOT / "mlruns").as_uri())
            mlflow.set_experiment(experiment)
            self._mlflow = mlflow
        except Exception as e:  # keep the JSON log; just say MLflow is off
            warnings.warn(f"MLflow tracking disabled: {e}")

    def __enter__(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        if self._mlflow:
            self._mlflow.start_run(run_name=self.name)
            self._mlflow.log_params({k: str(v)[:500] for k, v in self.params.items()})
        return self

    def log_metrics(self, metrics: dict, step: int | None = None) -> None:
        clean = {k: float(v) for k, v in metrics.items()}
        self.metrics.update(clean)
        if self._mlflow:
            self._mlflow.log_metrics({k.replace("@", "_at_"): v for k, v in clean.items()}, step=step)

    def log_artifact(self, path: str | Path) -> None:
        if self._mlflow:
            self._mlflow.log_artifact(str(path))

    def __exit__(self, *exc):
        (self.dir / "params.json").write_text(json.dumps(self.params, indent=2, default=str))
        (self.dir / "metrics.json").write_text(json.dumps(self.metrics, indent=2))
        if self._mlflow:
            self._mlflow.end_run()
        return False
