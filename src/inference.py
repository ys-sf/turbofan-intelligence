"""Frozen anomaly scoring and clustering, mirroring notebook Phase 09."""
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from .model_loader import REPRESENTATIONS


def infer_autoencoder(bundle, key, X, batch_size=256):
    model = bundle.autoencoders[key]; mse=[]; lat=[]; kl=[]
    with torch.inference_mode():
        for start in range(0,len(X),batch_size):
            batch = torch.from_numpy(X[start:start+batch_size]).float().to(bundle.device)
            if key == 'vae':
                recon,z,logvar = model(batch)
                kl.append((-0.5*(1+logvar-z.square()-logvar.exp()).sum(1)).cpu().numpy())
            else:
                recon=model(batch); z=model.encode(batch)
            mse.append((batch-recon).square().mean((1,2)).cpu().numpy())
            lat.append(z.cpu().numpy())
    return {'MSE':np.concatenate(mse),'Latent':np.concatenate(lat),'KL':np.concatenate(kl) if kl else None}


def anomaly_scores(bundle,X,outputs=None):
    flat=X.reshape(len(X),-1)
    scores={'PCA Reconstruction':np.mean((flat-bundle.pca.inverse_transform(bundle.pca.transform(flat)))**2,axis=1),
            'Isolation Forest':-bundle.isolation_forest.score_samples(flat),
            'Mean Reconstruction':np.mean((X-bundle.mean_template)**2,axis=(1,2))}
    if outputs is None:
        outputs={name:infer_autoencoder(bundle,key,X) for name,key in REPRESENTATIONS.items()}
    for name,out in outputs.items():
        detector=bundle.latent_detectors[name]
        z=detector['scaler'].transform(out['Latent'].astype(np.float64)[:,detector['active_mask']])
        dist=np.sqrt(np.maximum(detector['covariance'].mahalanobis(z),0))
        components={'MSE':out['MSE'],'Latent':dist}
        if name=='VAE': components['KL']=out['KL']
        for component,values in components.items(): scores[f'{name} - {component}']=values
        hp=bundle.hybrid_parameters
        matrix=np.column_stack([components[c] for c in hp['component_names'][name]])
        scores[f'{name} - Hybrid']=hp['scalers'][name].transform(matrix) @ hp['weights'][name]
    if set(scores)!=set(bundle.thresholds) or not all(np.isfinite(v).all() for v in scores.values()):
        raise ValueError('Invalid anomaly outputs.')
    return scores


def clustering_representations(bundle,X,outputs):
    c=bundle.clustering; masks=c['feature_masks']; scalers=c['scalers']
    raw=scalers['Raw'].transform(X.reshape(len(X),-1)[:,masks['Raw']])
    pca=c['pca_model'].transform(raw).astype(np.float64)
    reps={'Raw':raw,'PCA':scalers['PCA'].transform(pca[:,masks['PCA']])}
    for name,out in outputs.items():
        reps[name]=scalers[name].transform(out['Latent'].astype(np.float64)[:,masks[name]])
    return reps


def cluster_predictions(bundle,reps):
    c=bundle.clustering; result={}
    for (name,algorithm),mapping in c['health_mappings'].items():
        z=reps[name]; membership=None
        if algorithm=='K-Means':
            km=c['kmeans_k3_models'][name]; labels=km.predict(z.astype(km.cluster_centers_.dtype))
        else:
            fcm=c['fcm_models'][name]
            d=np.maximum(cdist(z.astype(np.float64),fcm['centers'],metric='sqeuclidean'),1e-12)
            w=d**(-1/(fcm['m']-1)); membership=w/w.sum(1,keepdims=True)
            labels=membership.argmax(1)
        states=np.array([c['health_state_names'][mapping[int(label)]] for label in labels])
        result[(name,algorithm)]={'labels':labels,'states':states,'memberships':membership}
    return result


def analyze(bundle,X,meta):
    if not len(X): raise ValueError('No complete contiguous 50-cycle windows.')
    outputs={name:infer_autoencoder(bundle,key,X) for name,key in REPRESENTATIONS.items()}
    scores=anomaly_scores(bundle,X,outputs); reps=clustering_representations(bundle,X,outputs)
    clusters=cluster_predictions(bundle,reps)
    table=meta.copy()
    for name,values in scores.items():
        table[f'{name} - Score']=values
        table[f'{name} - Alert']=(values>bundle.thresholds[name]).astype(int)
    for (name,algorithm),out in clusters.items():
        table[f'{name} - {algorithm} - Health State']=out['states']
    return table,reps,clusters
