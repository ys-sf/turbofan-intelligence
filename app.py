"""NASA FD001 research demonstrator, using frozen Phase 07–10 artifacts."""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import torch
from src.model_loader import load_models, PROJECT_ROOT, read_json
from src.preprocessing import read_data, prepare_windows, reference_rul
from src.inference import analyze
from src.explainability import reconstruction

st.set_page_config(page_title='Turbofan Intelligence | NASA FD001', page_icon='✈', layout='wide')
ROOT=PROJECT_ROOT
RESULTS=ROOT/'results'/'independent_test'
XAI=ROOT/'results'/'explainable_ai'
HEALTH_COLORS={'Healthy':'#22c55e','Transition':'#f59e0b','Critical':'#ef4444'}
st.markdown('''<style>
.block-container {padding-top:2rem;max-width:1450px}
[data-testid="stMetric"] {background:#111827;border:1px solid #25334b;border-radius:12px;padding:14px}
[data-testid="stMetricValue"] {color:#38bdf8}
[data-testid="stSidebar"] {border-right:1px solid #25334b}
</style>''',unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def get_bundle():
    torch.set_num_threads(1)
    return load_models(ROOT)

@st.cache_data(show_spinner=False,max_entries=2)
def infer_data(data,mode):
    b=get_bundle(); df=read_data(data)
    if len(df)>30000: raise ValueError("Maximum 30,000 rows per analysis in this research demo.")
    if mode=='NASA validation FD001':
        df=df[df.id.isin(b.config['validation_engine_ids'])].reset_index(drop=True)
    X,meta=prepare_windows(df,b)
    if not len(X): return df,X,meta,None,None,None
    table,reps,clusters=analyze(b,X,meta)
    labels=df.assign(RUL=reference_rul(df,mode,ROOT))[['id','cycle','RUL']]
    table=table.merge(labels,on=['id','cycle'],how='left',sort=False,validate='one_to_one')
    return df,X,meta,table,reps,clusters


def chart(data,x,y,labels=None):
    if labels:
        data=data.rename(columns=labels); x=labels.get(x,x); y=[labels.get(c,c) for c in y]
    st.line_chart(data.set_index(x)[y])


def heatmap(matrix,rows,cols,title,xlabel='Cycle within window',ylabel='Sensor'):
    fig,ax=plt.subplots(figsize=(11,4.6),facecolor='#111827')
    ax.set_facecolor('#111827'); im=ax.imshow(matrix,aspect='auto',cmap='magma',interpolation='nearest')
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows,color='#e2e8f0')
    ticks=np.unique(np.linspace(0,len(cols)-1,min(10,len(cols)),dtype=int)); ax.set_xticks(ticks); ax.set_xticklabels([cols[i] for i in ticks],color='#e2e8f0')
    ax.set_title(title,color='#e2e8f0'); ax.set_xlabel(xlabel,color='#e2e8f0'); ax.set_ylabel(ylabel,color='#e2e8f0')
    cb=fig.colorbar(im,ax=ax); cb.ax.tick_params(colors='#e2e8f0'); fig.tight_layout(); st.pyplot(fig); plt.close(fig)


def metrics(items):
    for col,(label,value) in zip(st.columns(len(items)),items): col.metric(label,value)


def performance(b):
    st.header('Independent evaluation')
    st.caption('Frozen Phase 09 results. Not metrics computed from your current upload. Healthy/critical binary metrics exclude transition windows.')
    kind=st.radio('Task',['Anomaly detection','Health clustering'],horizontal=True)
    if kind=='Anomaly detection':
        df=b.anomaly_comparison.copy(); metric=st.selectbox('Metric',['ROC-AUC','Average Precision','F1-score','Recall','Precision','FPR'])
        columns=[f'{p} {metric}' for p in ['Validation','Test Window','Test Engine']]
        st.bar_chart(df.set_index('Experiment')[columns]); st.dataframe(df,use_container_width=True,hide_index=True)
        cm_key=st.selectbox('Experiment',list(df.Experiment)); level=st.radio('Confusion matrix level',['Window','Last window per engine'],horizontal=True)
        matrix_key='anomaly_window_level' if level=='Window' else 'anomaly_engine_level'; names=['Healthy','Critical']
    else:
        df=b.clustering_comparison.copy(); metric=st.selectbox('Metric',['Macro F1','Accuracy','ARI','NMI','Critical Recall','Silhouette'])
        columns=[f'{p} {metric}' for p in ['Validation','Test Window','Test Engine'] if f'{p} {metric}' in df]
        st.bar_chart(df.set_index('Experiment')[columns]); st.dataframe(df,use_container_width=True,hide_index=True)
        cm_key=st.selectbox('Experiment',list(df.Experiment)); level=st.radio('Confusion matrix level',['Window','Last window per engine'],horizontal=True)
        matrix_key='clustering_window_level' if level=='Window' else 'clustering_engine_level'; names=['Healthy','Transition','Critical']
    cm=read_json(RESULTS/'confusion_matrices.json')[matrix_key][cm_key]
    st.subheader('Confusion matrix (rows: reference; columns: predicted)'); st.dataframe(pd.DataFrame(cm,index=names,columns=names))
    st.download_button('Download evaluation CSV',df.to_csv(index=False),'evaluation.csv','text/csv')
    st.info('Model selection was performed on validation. The test benchmark is not used to fit models or thresholds. Test coverage: 93 of 100 engines.')


def xai_reference(b):
    st.header('Explainable AI · LSTM V1')
    st.caption('Phase 10 validation study. PFI measures the ROC-AUC decrease when complete sensor trajectories are shuffled; it does not establish physical causality.')
    pfi=b.permutation_importance.set_index('Sensor'); st.bar_chart(pfi['Mean AUC Importance']); st.dataframe(pfi,use_container_width=True)
    err=pd.read_csv(XAI/'sensor_reconstruction_errors.csv'); st.bar_chart(err.set_index('Sensor')[['Healthy MSE','Transition MSE','Critical MSE']])
    st.dataframe(err,use_container_width=True,hide_index=True)
    with st.expander('Representative validation cases'):
        st.dataframe(pd.read_csv(XAI/'representative_sequences.csv'),hide_index=True,use_container_width=True)
        with np.load(XAI/'representative_examples.npz',allow_pickle=False) as examples:
            case=st.selectbox('Case',examples['case_names'].tolist()); idx=examples['case_names'].tolist().index(case)
            heatmap(examples['reconstruction_errors'][idx].T,examples['feature_names'],list(range(1,51)),case)
    st.caption('Residuals diagnose reconstruction, not direct attribution to the latent Mahalanobis score. SHAP was not implemented.')

st.title('TURBOFAN INTELLIGENCE')
st.caption('NASA C-MAPSS FD001 · Frozen autoencoders · Anomaly detection · Health clustering')
try:
    b=get_bundle()
except Exception as exc:
    st.error(f'Model loading failed: {exc}'); st.stop()
with st.sidebar:
    st.header('Navigation')
    page=st.radio('Page',['Overview','Anomaly Detection','Clustering','Explainable AI','Model Performance','Data Explorer'],label_visibility='collapsed')
    st.divider(); st.subheader('Data source')
    mode=st.radio('Source',['NASA test FD001','NASA validation FD001','NASA train FD001','Upload FD001-like file'])
    upload=st.file_uploader('26 columns · TXT or CSV',type=['txt','csv']) if mode=='Upload FD001-like file' else None
    st.caption('Uploaded records are not training data. RUL reference labels are not assumed for uploads.')
    st.divider(); anomaly=st.selectbox('Anomaly configuration',list(b.thresholds),index=list(b.thresholds).index('LSTM V1 - Latent'))
    options=list(b.clustering['health_mappings']); cluster=st.selectbox('Health clustering',options,index=options.index(('Raw','K-Means')),format_func=lambda x:' · '.join(x))
    st.caption('Fixed 50 cycles · 19 sensors · frozen P95 thresholds')
    st.caption('Research prototype, not an operational maintenance decision system.')

if page=='Model Performance':
    performance(b); st.stop()
if page=='Explainable AI':
    xai_reference(b)
if mode=='Upload FD001-like file' and upload is None:
    st.info('Upload a valid FD001-like file to run live inference.'); st.stop()
try:
    if upload is not None: data=upload.getvalue()
    else:
        filename='test_FD001.txt' if mode=='NASA test FD001' else 'train_FD001.txt'
        data=(ROOT/'CMAPSSData'/filename).read_bytes()
    with st.spinner('Applying frozen preprocessing and inference…'):
        df,X,meta,table,reps,clusters=infer_data(data,mode)
except Exception as exc:
    st.error(f'Data or inference error: {exc}'); st.stop()
if page=='Data Explorer':
    st.header('Data quality & exploration')
    metrics([('Rows',f'{len(df):,}'),('Engines',df.id.nunique()),('Input columns',len(df.columns)),('Complete windows',len(X))])
    st.dataframe(df.head(100),hide_index=True,use_container_width=True)
    quality=pd.DataFrame({'Unique values':df.nunique(),'Missing':df.isna().sum(),'Min':df.min(),'Max':df.max()})
    st.dataframe(quality,use_container_width=True)
    selected=st.selectbox('Engine',sorted(df.id.unique())); sensors=st.multiselect('Sensor trends',b.config['feature_cols'],default=['s20','s14','s9'])
    if sensors: chart(df[df.id==selected],'cycle',sensors)
    st.caption('No rows are removed by IQR. Missing cycles break windows; scaler is not refitted. No clipping is applied to scaled values.')
    st.stop()
if table is None:
    st.warning('No engine has 50 consecutive valid cycles. No predictions are available. See Data Explorer.'); st.stop()
score_col=f'{anomaly} - Score'; alert_col=f'{anomaly} - Alert'; health_col=' - '.join(cluster)+' - Health State'; threshold=b.thresholds[anomaly]
latest=table.groupby('id',sort=True).tail(1).copy(); uncovered=sorted(set(df.id)-set(latest.id))
if uncovered: st.warning(f'{len(uncovered)} engine(s) have no complete window: '+', '.join(map(str,uncovered)))
if mode=='NASA train FD001': st.caption('Training source includes engines used for model fitting; this is a demonstration, not an independent evaluation.')

if page=='Overview':
    st.header('Fleet overview')
    metrics([('Engines covered',f'{len(latest)} / {df.id.nunique()}'),('Latest-window alerts',int(latest[alert_col].sum())),('Estimated critical',int((latest[health_col]=='Critical').sum())),('Analyzed windows',f'{len(table):,}')])
    st.caption(f'Alert model: {anomaly} · Health-state model: {" / ".join(cluster)}. Alerts and cluster states are independent outputs.')
    left,right=st.columns(2)
    with left: st.bar_chart(latest[health_col].value_counts().reindex(list(HEALTH_COLORS),fill_value=0))
    with right:
        benchmark=b.anomaly_comparison.set_index('Experiment').loc[anomaly]
        st.metric('Historical test ROC-AUC (windows)',f'{benchmark["Test Window ROC-AUC"]:.4f}')
        st.metric('Historical test F1 (last window)',f'{benchmark["Test Engine F1-score"]:.4f}')
    fleet=latest[['id','cycle',score_col,alert_col,health_col,'RUL']].copy()
    fleet.columns=['Engine','Last evaluated cycle','Anomaly score','Alert','Estimated health','Reference RUL']
    if fleet['Reference RUL'].isna().all(): fleet=fleet.drop(columns='Reference RUL')
    if st.checkbox('Alerts only'): shown=fleet[fleet.Alert==1]
    else: shown=fleet
    st.dataframe(shown.sort_values('Anomaly score',ascending=False),hide_index=True,use_container_width=True)
    st.download_button('Download fleet report',fleet.to_csv(index=False),'fleet_report.csv','text/csv')
    st.download_button('Download all window predictions',table.to_csv(index=False),'window_predictions.csv','text/csv')
    st.stop()

engine=st.selectbox('Engine',sorted(latest.id.unique()))
indices=np.flatnonzero(table.id.to_numpy()==engine); last=indices[-1]; hist=table.iloc[indices].copy()
cycle=st.selectbox('Window ending at cycle',hist.cycle.tolist(),index=len(hist)-1)
idx=int(hist.index[hist.cycle==cycle][0]); row=table.iloc[idx]
if page=='Anomaly Detection':
    st.header('Engine anomaly detection')
    score=float(row[score_col]); flag=bool(row[alert_col]); metrics([('Anomaly score',f'{score:.5f}'),('Frozen threshold',f'{threshold:.5f}'),('Score minus threshold',f'{score-threshold:+.5f}'),('Detection','ALERT' if flag else 'NO ALERT')])
    st.caption('No alert does not guarantee healthy operation. Scores from different methods have different scales.')
    hist['Threshold']=threshold; chart(hist,'cycle',[score_col,'Threshold'])
    st.dataframe(hist[['cycle',score_col,alert_col,'RUL']].tail(30),hide_index=True,use_container_width=True)
    if pd.notna(row.RUL): st.metric('Reference RUL (not a prediction)',f'{row.RUL:.0f} cycles')
    st.download_button('Download engine history',hist.to_csv(index=False),f'engine_{engine}.csv','text/csv')
elif page=='Clustering':
    st.header('Health-state clustering')
    out=clusters[cluster]; z=reps[cluster[0]]; state=out['states'][idx]
    metrics([('Estimated state',state),('Cluster ID',int(out['labels'][idx])),('Window ending',int(row.cycle))])
    st.caption('Cluster-to-health mappings are fixed from training RUL medians. These estimates are not a validated physical diagnosis.')
    if out['memberships'] is not None:
        mapping=b.clustering['health_mappings'][cluster]
        membership=pd.Series(out['memberships'][idx],index=[b.clustering['health_state_names'][mapping[i]] for i in range(3)])
        st.bar_chart(membership); st.caption('Fuzzy membership degrees sum to one but are not calibrated probabilities.')
    projector=b.clustering['visualization_projectors'].get(cluster[0]); dims=projector.transform(z) if projector is not None else z
    plot=pd.DataFrame({'Dimension 1':dims[:,0],'Dimension 2':dims[:,1] if dims.shape[1]>1 else np.zeros(len(dims)),'Estimated state':out['states']})
    if dims.shape[1]==1: st.caption('One active VAE dimension; the second axis is zero.')
    elif projector is None: st.caption('First two representation coordinates (not a new fitted projection).')
    else: st.caption('Frozen training-fitted 2D PCA visualization.')
    if len(plot)>3000: plot=plot.sample(3000,random_state=42)
    st.scatter_chart(plot,x='Dimension 1',y='Dimension 2',color='Estimated state')
    st.dataframe(hist[['cycle',health_col,'RUL']],hide_index=True,use_container_width=True)
elif page=='Explainable AI':
    st.subheader('Live reconstruction diagnostics')
    predicted,errors=reconstruction(b,X[idx]); features=b.config['feature_cols']
    st.caption('Always uses frozen LSTM V1, independently of the selected anomaly configuration. PFI above is the saved global validation study.')
    metrics([('LSTM V1 latent score',f'{row["LSTM V1 - Latent - Score"]:.5f}'),('LSTM V1 MSE',f'{errors.mean():.6f}')])
    heatmap(errors.T,features,list(range(1,51)),'Squared residuals (normalized scale)')
    st.bar_chart(pd.Series(errors.mean(0),index=features,name='Sensor MSE'))
    sensor=st.selectbox('Sensor reconstruction',features,index=features.index('s20')); j=features.index(sensor)
    st.line_chart(pd.DataFrame({'Original':X[idx,:,j],'Reconstructed':predicted[:,j]},index=np.arange(1,51)))
