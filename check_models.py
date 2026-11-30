"""Phase 11.1 smoke test with four saved, already-scaled validation windows."""
import argparse
from pathlib import Path
import numpy as np
import torch
from src.model_loader import load_models, PROJECT_ROOT


def main(root):
    torch.set_num_threads(1)
    b = load_models(root)
    print("All saved bundles loaded.")
    for name, model in b.autoencoders.items():
        print(f"{name}: {sum(p.numel() for p in model.parameters()):,} parameters | LOADED")
    print(f"Anomaly thresholds: {len(b.thresholds)}")
    print(f"Health clustering mappings: {len(b.clustering['health_mappings'])}")
    print(f"Input: ({b.config['sequence_length']}, {len(b.config['feature_cols'])})")
    path = root / "results" / "explainable_ai" / "representative_examples.npz"
    with np.load(path, allow_pickle=False) as examples:
        X = examples["sequences"]
        expected = examples["anomaly_scores"]
        errors = examples["reconstruction_errors"]
        names = examples["case_names"]
        np.testing.assert_array_equal(examples["feature_names"], b.config["feature_cols"])
    tensor = torch.from_numpy(X).float().to(b.device)
    with torch.inference_mode():
        for name, model in b.autoencoders.items():
            result = model(tensor)
            recon = result[0] if name == "vae" else result
            assert recon.shape == tensor.shape and torch.isfinite(recon).all()
            assert model.encode(tensor).shape == (len(X), 8)
        lstm = b.autoencoders["lstm_v1"]
        reconstructed = lstm(tensor)
        actual_errors = (tensor - reconstructed).square().cpu().numpy()
        latent = lstm.encode(tensor).cpu().numpy().astype(np.float64)
    detector = b.latent_detectors["LSTM V1"]
    z = detector["scaler"].transform(latent[:, detector["active_mask"]])
    scores = np.sqrt(np.maximum(detector["covariance"].mahalanobis(z), 0))
    np.testing.assert_allclose(scores, expected, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(actual_errors, errors, rtol=1e-4, atol=1e-6)
    threshold = b.thresholds["LSTM V1 - Latent"]
    np.testing.assert_array_equal(scores > threshold, expected > threshold)
    for name, score, ref in zip(names, scores, expected):
        print(f"{name}: score={score:.6f} | reference={ref:.6f} | PASSED")
    print("PHASE 11.1 MODEL LOADING CHECKS PASSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    main(args.project_root.resolve())
