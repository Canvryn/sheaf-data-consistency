"""Keep scored outage methods reusable across interrupted or partial runs."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import scipy

from sheaf_consistency.forecasting.data import SalesPanel


class OutageCheckpoint:
    def __init__(
        self, root: Path, panel: SalesPanel, settings: dict, revenue_weights: dict[int, np.ndarray] | None
    ):
        self.horizon = settings["horizon"]
        sources = Path(__file__).parent
        manifest = {
            **settings,
            "panel_sha256": _panel_digest(panel, revenue_weights, settings["origins"]),
            "source_sha256": {
                name: sha256((sources / name).read_bytes()).hexdigest()
                for name in ("experiment.py", "reconciliation.py", "outages.py", "outage_checkpoints.py")
            },
            "python": list(sys.version_info[:3]),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "threads": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        }
        self.run_id = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:24]
        self.directory = root / self.run_id
        self.directory.mkdir(parents=True, exist_ok=True)
        _write_json(self.directory / "manifest.json", manifest)

    def load(self, origin: int, scenario: str, store: str | None, method: str) -> dict | None:
        path = self._path(origin, scenario, store, method)
        if not path.is_file():
            return None
        row = json.loads(path.read_text(encoding="utf-8"))
        identity = (row["origin"], row["through"], row["scenario"], row.get("store"), row["method"])
        if identity != (origin, origin + self.horizon, scenario, store, method):
            raise ValueError(f"Checkpoint row does not match its method key in {path.name}.")
        return row

    def save(self, row: dict) -> None:
        path = self._path(row["origin"], row["scenario"], row.get("store"), row["method"])
        _write_json(path, row)

    def save_failure(self, failure: dict) -> None:
        path = self._path(failure["origin"], failure["scenario"], failure.get("store"), failure["method"])
        _write_json(path.with_suffix(".failed.json"), failure)

    def _path(self, origin: int, scenario: str, store: str | None, method: str) -> Path:
        key = json.dumps((origin, scenario, store, method)).encode()
        return self.directory / f"d{origin}-{sha256(key).hexdigest()[:24]}.json"


def _panel_digest(
    panel: SalesPanel, weights: dict[int, np.ndarray] | None, origins: list[int]
) -> str:
    digest = sha256()
    digest.update(json.dumps((panel.labels, panel.levels, panel.metadata["store_id"].tolist())).encode())

    def add(array: np.ndarray) -> None:
        digest.update(json.dumps((array.shape, array.dtype.str)).encode())
        digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))

    add(panel.sales)
    for matrix in (panel.sheaf.summing, panel.sheaf.constraints, panel.sheaf.normalized_constraints):
        add(matrix.indptr)
        add(matrix.indices)
        add(matrix.data)
    if weights is not None:
        for origin in origins:
            add(weights[origin])
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    """Publish a complete JSON record, including when a run is interrupted."""
    blob = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(blob)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
