"""Frozen FD001 preprocessing; never fit or delete anomalous rows."""
from io import BytesIO
import numpy as np
import pandas as pd

COLUMNS = ['id','cycle'] + [f'setting{i}' for i in range(1,4)] + [f's{i}' for i in range(1,22)]

def read_data(source):
    if isinstance(source, bytes):
        source = BytesIO(source)
    df = pd.read_csv(source, sep=r'\s+|,', engine='python', header=None)
    if len(df) and list(df.iloc[0].astype(str).str.strip()) == COLUMNS:
        df = df.iloc[1:].reset_index(drop=True)
    if df.shape[1] != len(COLUMNS) or df.empty:
        raise ValueError('Expected 26 FD001 columns, with optional canonical header.')
    df.columns = COLUMNS
    df = df.apply(pd.to_numeric, errors='raise')
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError('Missing or non-finite values are not supported.')
    for col in ['id','cycle']:
        if (df[col] <= 0).any() or (df[col] % 1 != 0).any():
            raise ValueError(f'{col} must contain positive integers.')
        df[col] = df[col].astype('int64')
    if df.duplicated(['id','cycle']).any():
        raise ValueError('Duplicate engine/cycle pairs are not supported.')
    return df.sort_values(['id','cycle']).reset_index(drop=True)

def prepare_windows(df, bundle):
    features = bundle.config['feature_cols']; n = bundle.config['sequence_length']
    scaled = bundle.sensor_scaler.transform(df[features]).astype(np.float32)
    if not np.isfinite(scaled).all():
        raise ValueError('Non-finite scaled data.')
    windows, records = [], []
    for eid, group in df.groupby('id', sort=True):
        cycles = group['cycle'].to_numpy(); values = scaled[group.index.to_numpy()]
        # Never span a missing cycle. A gap starts a new contiguous segment.
        for indices in np.split(np.arange(len(group)), np.flatnonzero(np.diff(cycles)!=1)+1):
            for i in range(len(indices)-n+1):
                take = indices[i:i+n]
                windows.append(values[take]); records.append((eid, cycles[take[-1]]))
    X = np.asarray(windows, dtype=np.float32).reshape(-1,n,len(features))
    meta = pd.DataFrame(records, columns=['id','cycle']).astype('int64')
    return X, meta

def reference_rul(df, mode, root):
    """Only known benchmark sources have reference labels; uploads do not."""
    end = df.groupby('id')['cycle'].transform('max')
    if mode == 'NASA test FD001':
        ref = np.loadtxt(root/'CMAPSSData'/'RUL_FD001.txt', dtype=int).reshape(-1)
        return end - df['cycle'] + df['id'].map(dict(enumerate(ref,1)))
    if mode in ('NASA train FD001','NASA validation FD001'):
        return end - df['cycle']
    return pd.Series(np.nan,index=df.index)
