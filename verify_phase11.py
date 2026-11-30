"""Regression tests against frozen Phase 09 and 10 artifacts (no training)."""
import numpy as np
import pandas as pd
import torch
from src.model_loader import load_models,PROJECT_ROOT
from src.preprocessing import read_data,prepare_windows,reference_rul
from src.inference import analyze
from src.explainability import reconstruction
from check_models import main as check_models

def main():
    root=PROJECT_ROOT; torch.set_num_threads(1)
    check_models(root); b=load_models(root)
    df=read_data(root/'CMAPSSData'/'test_FD001.txt'); X,meta=prepare_windows(df,b)
    assert X.shape==(8255,50,19) and meta.id.nunique()==93
    table,reps,clusters=analyze(b,X,meta)
    ref=pd.read_csv(root/'results'/'independent_test'/'test_predictions.csv')
    pd.testing.assert_frame_equal(meta,ref[['id','cycle']],check_dtype=False)
    rul=df.assign(RUL=reference_rul(df,'NASA test FD001',root)).merge(meta,on=['id','cycle'])['RUL']
    np.testing.assert_array_equal(rul,ref.RUL)
    for name in b.thresholds:
        score=f'{name} - Score'; alert=f'{name} - Alert'
        np.testing.assert_allclose(table[score],ref[score],rtol=2e-4,atol=2e-4 if name.endswith("Hybrid") else 2e-5,err_msg=name)
        np.testing.assert_array_equal(table[alert],ref[alert],err_msg=name)
        print(f'{name}: 8255 scores and alerts PASS (numerical tolerance)')
    for key,out in clusters.items():
        col=' - '.join(key)+' - Health State'
        np.testing.assert_array_equal(table[col],ref[col],err_msg=col)
        if out['memberships'] is not None: np.testing.assert_allclose(out['memberships'].sum(1),1)
        print(f'{col}: 8255 assignments PASS')
    with np.load(root/'results'/'explainable_ai'/'representative_examples.npz',allow_pickle=False) as ex:
        for seq,expected in zip(ex['sequences'],ex['reconstruction_errors']):
            _,errors=reconstruction(b,seq); np.testing.assert_allclose(errors,expected,rtol=1e-4,atol=1e-6)
    print('XAI reconstruction: PASS')
    csv=df.head(55).to_csv(index=False).encode(); parsed=read_data(csv)
    assert len(parsed)==55
    short=df.head(49).reset_index(drop=True); assert len(prepare_windows(short,b)[0])==0
    gap=df.head(55).drop(index=25).reset_index(drop=True); assert len(prepare_windows(gap,b)[0])==0
    for bad in [b'1,2',df.head(2).assign(s2=np.nan).to_csv(index=False).encode(),pd.concat([df.head(1)]*2).to_csv(index=False).encode()]:
        try: read_data(bad)
        except ValueError: pass
        else: raise AssertionError('Invalid upload accepted')
    print('Upload validation, short engines and gaps: PASS')
    print('ALL BACKEND REGRESSION CHECKS PASSED')

if __name__=='__main__': main()
