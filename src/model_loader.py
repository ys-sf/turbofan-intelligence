"""Load the trusted, locally exported Phase 07–10 artifacts without refitting."""
from dataclasses import dataclass
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch

from .architectures import (
    LSTMAutoencoder, DenseAutoencoder, LSTMAutoencoderV2,
    VariationalAutoencoder,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_CLASSES = {
    "lstm_v1": LSTMAutoencoder,
    "dense_ae": DenseAutoencoder,
    "lstm_v2": LSTMAutoencoderV2,
    "vae": VariationalAutoencoder,
}
REPRESENTATIONS = {"LSTM V1": "lstm_v1", "Dense AE": "dense_ae",
                   "LSTM V2": "lstm_v2", "VAE": "vae"}


def read_json(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass
class ModelBundle:
    config: dict
    thresholds: dict
    autoencoders: dict
    sensor_scaler: object
    pca: object
    isolation_forest: object
    mean_template: np.ndarray
    latent_detectors: dict
    hybrid_parameters: dict
    clustering: dict
    clustering_config: dict
    experiment_summary: dict
    xai_summary: dict
    anomaly_comparison: pd.DataFrame
    clustering_comparison: pd.DataFrame
    permutation_importance: pd.DataFrame
    device: torch.device


def load_models(project_root=PROJECT_ROOT, device="cpu"):
    root = Path(project_root).expanduser().resolve()
    v = root / "models" / "validation_bundle"
    c = root / "models" / "clustering_bundle"
    r = root / "results" / "independent_test"
    x = root / "results" / "explainable_ai"
    config = read_json(v / "config.json")
    versions = config["library_versions"]
    for key, installed in {"sklearn": sklearn.__version__, "numpy": np.__version__,
                           "torch": torch.__version__, "pandas": pd.__version__}.items():
        if installed.split("+")[0] != versions[key].split("+")[0]:
            warnings.warn(f"{key}: trained with {versions[key]}, running {installed}. "
                          "Use the original environment for verified compatibility.", RuntimeWarning)
    device = torch.device(device)
    nets = {}
    for name, cls in MODEL_CLASSES.items():
        net = cls(**config["architectures"][name]).to(device)
        state = torch.load(v / f"{name}.pth", map_location=device, weights_only=True)
        net.load_state_dict(state, strict=True)
        net.eval().requires_grad_(False)
        nets[name] = net
    # Only load trusted local project artifacts. Never unpickle uploaded user data.
    b = ModelBundle(
        config=config, thresholds=read_json(v / "anomaly_thresholds.json"),
        autoencoders=nets, sensor_scaler=joblib.load(v / "sensor_scaler.pkl"),
        pca=joblib.load(v / "pca_model.pkl"),
        isolation_forest=joblib.load(v / "isolation_forest.pkl"),
        mean_template=np.load(v / "mean_template.npy", allow_pickle=False),
        latent_detectors=joblib.load(v / "latent_detectors.pkl"),
        hybrid_parameters=joblib.load(v / "hybrid_parameters.pkl"),
        clustering=joblib.load(c / "clustering_bundle.pkl"),
        clustering_config=read_json(c / "clustering_config.json"),
        experiment_summary=read_json(r / "experiment_summary.json"),
        xai_summary=read_json(x / "xai_summary.json"),
        anomaly_comparison=pd.read_csv(r / "final_anomaly_comparison.csv"),
        clustering_comparison=pd.read_csv(r / "final_clustering_comparison.csv"),
        permutation_importance=pd.read_csv(x / "permutation_importance.csv"),
        device=device,
    )
    features = config["feature_cols"]
    seq = config["sequence_length"]
    require(list(b.sensor_scaler.feature_names_in_) == features, "Sensor order mismatch")
    require(b.mean_template.shape == (seq, len(features)), "Mean template shape mismatch")
    require(b.pca.n_features_in_ == b.isolation_forest.n_features_in_ == seq * len(features),
            "Flattened feature dimension mismatch")
    require(len(b.thresholds) == 16 and np.isfinite(list(b.thresholds.values())).all(), "Invalid thresholds")
    require(b.thresholds == b.experiment_summary.get("anomaly_thresholds", b.experiment_summary.get("frozen_anomaly_thresholds")), "Summary threshold mismatch")
    require(features == b.clustering_config["feature_cols"] == b.xai_summary["feature_cols"], "Feature configuration mismatch")
    require(seq == b.clustering_config["sequence_length"] == b.xai_summary["sequence_length"], "Window length mismatch")
    require(len(b.clustering["health_mappings"]) == 11, "Expected 11 clustering mappings")
    require(set(b.anomaly_comparison["Experiment"]) == set(b.thresholds), "Metrics/model mismatch")
    require(len(b.clustering_comparison) == 11 and len(b.permutation_importance) == len(features), "Result count mismatch")
    return b
