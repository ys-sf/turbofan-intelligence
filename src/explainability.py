"""Reconstruction diagnostics are distinct from Mahalanobis attribution."""
import torch
import numpy as np

def reconstruction(bundle,sequence):
    x=torch.from_numpy(np.asarray(sequence,dtype=np.float32)[None]).to(bundle.device)
    with torch.inference_mode():
        reconstructed=bundle.autoencoders['lstm_v1'](x)
    predicted=reconstructed[0].cpu().numpy()
    return predicted,(sequence-predicted)**2
