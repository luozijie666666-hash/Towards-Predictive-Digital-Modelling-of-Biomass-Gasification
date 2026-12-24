#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gasification study: complete from-scratch training, evaluation and manuscript reporting.

Leather-waste data: 59 reconstructed condition sequences, 3748 reported records.
Use --selftest before --mode full. Nothing here implies independent reactors,
real-world deployment, online stopping, or guaranteed cross-reactor generalization.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import argparse, sys, time, json, hashlib, platform, csv, re, warnings, zlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon as _ms_wilcoxon
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor,GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler as _MSScaler
from sklearn.compose import TransformedTargetRegressor as _MSTTR
from sklearn.pipeline import make_pipeline as _ms_pipeline
from sklearn.exceptions import ConvergenceWarning as _MSConvergenceWarning
from dataclasses import dataclass as _ms_dataclass,asdict as _ms_asdict
from joblib import Parallel,delayed
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import zlib as _ms_zlib
import warnings as _ms_warnings
ROOT=Path(__file__).resolve().parent
DATA=ROOT
RAW=ROOT
GASES=['H2','CO','CO2','CH4']
SETTING=['ProcessTemperature_set','AgentType','AgentFlow','SampleType','CatalystType','CatalystRatio']
CATS=['AgentType','SampleType','CatalystType']
NUMS=['ProcessTemperature_set','AgentFlow','CatalystRatio']
EXPECTED_LEATHER_SHA256='3fa29ce1e27fb92ee0d1ecebd12ecfb783f97a4daaba5652b30b9b7a7a202284'
EXPECTED_RECORD_SHA256='e7b69c652dafb8655938ac73a1d94a0a9039d6640b96fda47d4684e239481744'


LEATHER_SOURCE=None
ALLOW_CODE_EXTENSION=False

def find_leather_workbook():
    """Resolve the real Excel file adjacent to THIS script, allowing '(1)' etc.

    Never silently use a different dataset: the source SHA256 is verified below.
    """
    import hashlib
    if LEATHER_SOURCE is not None:
        source=Path(LEATHER_SOURCE)
        if hashlib.sha256(source.read_bytes()).hexdigest()!=EXPECTED_LEATHER_SHA256:raise ValueError('Wrong leather workbook: '+str(source))
        return source
    search_dirs = [ROOT, ROOT/'数据集']
    candidates = []
    for folder in search_dirs:
        if folder.is_dir():
            candidates.extend(folder.glob('Leather Waste Gasification Data*.xlsx'))
    candidates = sorted(p for p in candidates if not p.name.startswith('~$'))
    if not candidates:
        files = ', '.join(x.name for x in sorted(DATA.iterdir()) if x.is_file())
        raise FileNotFoundError(
            f'Leather dataset not found in {DATA} or {DATA/"数据集"}. Expected "Leather Waste Gasification Data.xlsx" '
            f'or a numbered copy such as "Leather Waste Gasification Data(1).xlsx". '
            f'Files here: {files}')
    valid = [p for p in candidates if hashlib.sha256(p.read_bytes()).hexdigest() == EXPECTED_LEATHER_SHA256]
    if not valid:
        raise ValueError('Found leather Excel file(s), but none match the audited original SHA256. '
                         'This is a data-version mismatch, NOT a missing file. Check dataset before running. '
                         'Candidates: ' + ', '.join(map(str, candidates)))
    preferred = DATA/'Leather Waste Gasification Data.xlsx'
    return preferred if preferred in valid else valid[0]


def verify_input_provenance():
    """Check the exact original data; also print the resolved path for HPC diagnostics."""
    source = find_leather_workbook()
    print(f'[Gasification study] Code: {Path(__file__).resolve()}', flush=True)
    print(f'[Gasification study] Dataset: {source}', flush=True)
    return EXPECTED_LEATHER_SHA256


def raw_leather():
    import hashlib
    cache=DATA/'leather_records.csv'
    if not cache.is_file():
        raise FileNotFoundError('Missing canonical cache: use the full entry point')
    if hashlib.sha256(cache.read_bytes()).hexdigest()!=EXPECTED_RECORD_SHA256:
        raise ValueError('Derived CSV changed. Restore or rebuild from the original Excel using --rebuild-data.')
    z=pd.read_csv(cache,encoding='utf-8-sig')
    assert len(z)==3748 and z.run_id.nunique()==59
    assert np.isfinite(z[GASES].to_numpy(float)).all()
    # Preserve two tiny negative measured readings (H2=-0.10, CO=-0.01).
    # They are flagged in the audit, not silently truncated or imputed.
    return z


def unique_runs(z):
    # 3 duplicate timestamps remain independent instrument rows in protocol testing,
    # but are averaged when a timestamp is one candidate measurement decision.
    return z.groupby(['run_id','Time'],as_index=False,sort=True)[GASES+SETTING].agg({**{g:'mean' for g in GASES},**{k:'first' for k in SETTING}})


def uniform_idx(t,k):
    t=np.asarray(t);avail=np.ones(len(t),bool);out=[]
    for v in np.linspace(t.min(),t.max(),k):
        j=int(np.argmin(np.where(avail,np.abs(t-v),np.inf)));out.append(j);avail[j]=False
    return np.sort(out)


def group_splits(z,repeats=5,seed=20261117):
    run=np.sort(z.run_id.unique());out=[]
    for rep in range(repeats):
        rng=np.random.default_rng(seed+rep)
        order=rng.permutation(run)
        for fold,te in enumerate(np.array_split(order,5)):
            tr=np.setdiff1d(run,te)
            out.append((rep,fold,tr,te))
    return out


def _cell_range(rect):
    m=re.fullmatch(r'([A-Z]+)(\d+):([A-Z]+)(\d+)', rect)
    if not m:
        raise ValueError('Unsupported range '+rect)
    def col(s):
        n=0
        for ch in s:
            n=n*26+ord(ch)-64
        return n
    return int(m.group(2)), col(m.group(1)), int(m.group(4)), col(m.group(3))


def read(name,sheet,rect):
    source = find_leather_workbook() if name == 'Leather Waste Gasification Data.xlsx' else RAW/name
    import openpyxl
    r1,c1,r2,c2=_cell_range(rect)
    wb=openpyxl.load_workbook(source, data_only=True, read_only=True)
    try:
        return [list(row) for row in wb[sheet].iter_rows(min_row=r1,max_row=r2,min_col=c1,max_col=c2,values_only=True)]
    finally:
        wb.close()


def write(name,heads,items):
    with (DATA/name).open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f);wr.writerow(heads);wr.writerows(items)


def num(v):
    if v is None or isinstance(v,str) and not v.strip():return None
    try:return float(v)
    except (ValueError,TypeError):return None


def leather():
    data=read('Leather Waste Gasification Data.xlsx','Raw_Data','A1:N3749')
    heads=['row_excel','run_id','Time','Temperature_measured','ProcessTemperature_set','AgentType','AgentFlow','SampleType','CatalystType','CatalystRatio','H2','CO','CO2','CH4','O2','CalV']
    prior=None;prior_t=None;run=0;out=[];meta={};reset_count=0;changes=0
    for ix,r in enumerate(data[1:],start=2):
        if len(r)<14:continue
        tim=num(r[0]);ctrl=[num(r[2]),str(r[3]).strip(),num(r[4]),str(r[5]).strip(),str(r[6] or 'None').strip(),num(r[7]) or 0.]
        if tim is None:continue
        reset=(prior_t is not None and tim<prior_t)
        changed=(prior is not None and ctrl!=prior)
        if prior is None or reset or changed:run+=1
        if reset:reset_count+=1
        if changed:changes+=1
        y=[num(r[i]) for i in [12,8,9,10]]
        if not all(v is not None for v in y):raise ValueError('Missing primary gas target at row '+str(ix))
        out.append([ix,run,tim,num(r[1]),*ctrl,*y,num(r[11]),num(r[13])]);prior_t=tim;prior=ctrl
        if run not in meta:meta[run]={'run':run,'first_excel_row':ix,'last_excel_row':ix,'n_rows':0,'initial_t':tim,'max_t':tim,'setting':ctrl}
        m=meta[run];m['n_rows']+=1;m['last_excel_row']=ix;m['max_t']=tim
    if len(out)!=3748 or len(meta)!=59:raise AssertionError((len(out),len(meta)))
    write('leather_records.csv',heads,out)
    write('leather_run_audit.csv',['run','first_excel_row','last_excel_row','n_rows','initial_t','max_t','setting'],[[m[k] for k in ['run','first_excel_row','last_excel_row','n_rows','initial_t','max_t','setting']] for m in meta.values()])
    print('LEATHER',len(out),len(meta),'resets',reset_count,'settings_changes',changes)


def rebuild_canonical_data(include_sources=False):
    """Rebuild ONLY the leather cached records from the adjacent original Excel.

    Uses openpyxl for XLSX import. Reconstructed run boundaries require
    researcher review of the original laboratory experimental protocol.
    """
    if include_sources:
        raise ValueError('This release has no cross-source datasets or mode')
    leather()
    source=find_leather_workbook();hashes={source.name:hashlib.sha256(source.read_bytes()).hexdigest()}
    (DATA/'raw_sha256.json').write_text(json.dumps(hashes,indent=2),encoding='utf8')


def _torch_model_train_predict(architecture, selected_runs, ntime, pool, x_test, ids_test,
                               seed=141, epochs=None):
    """Predict all target-run timestamps using only known time/settings X.

    The GRU/LSTM is run-wise sequential, but receives *no target gas y* at
    inference. Training full known X grids is permitted; gas labels only on
    sampled observations contribute to the masked loss. Padding has zero loss.
    Standardization is computed on SELECTED training runs, never test runs.
    """
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ImportError('Deep-learning stage requires PyTorch. Install with: '
                          'python -m pip install torch') from exc
    torch.set_num_threads(1)
    if hasattr(torch, 'set_num_interop_threads'):
        try: torch.set_num_interop_threads(1)
        except RuntimeError: pass
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    all_features=[]; observed_x=[]; observed_y=[]; batches=[]
    for rid in selected_runs:
        t, xx, yy = pool[int(rid)]
        take=(np.arange(len(t)) if ntime=='all' else uniform_idx(t,min(int(ntime),len(t))))
        all_features.append(xx)
        observed_x.append(xx[take]); observed_y.append(yy[take])
        batches.append((xx,take,yy[take],int(rid)))
    X=np.concatenate(observed_x,axis=0)
    Y=np.concatenate(observed_y,axis=0)
    # Scaler fit on selected observed training labels and X only.
    xmean=np.mean(X,axis=0);xstd=np.std(X,axis=0)
    xstd=np.where(xstd>1.e-7,xstd,1.)
    ymean=np.mean(Y,axis=0);ystd=np.std(Y,axis=0)
    ystd=np.where(ystd>1.e-6,ystd,1.)
    featdim=int(X.shape[1])
    if architecture=='DNN':
        net=nn.Sequential(nn.Linear(featdim,48),nn.ReLU(),nn.Linear(48,24),nn.ReLU(),
                          nn.Linear(24,4))
        xtrain=torch.as_tensor((X-xmean)/xstd,dtype=torch.float32)
        ytrain=torch.as_tensor((Y-ymean)/ystd,dtype=torch.float32)
        n_epoch=int(epochs or 140)
    elif architecture in ('GRU','LSTM'):
        class RunGRU(nn.Module):
            def __init__(self,nfeatures):
                super().__init__()
                self.gru=nn.GRU(nfeatures,24,num_layers=1,batch_first=True)
                self.head=nn.Sequential(nn.Linear(24,16),nn.ReLU(),nn.Linear(16,4))
            def forward(self,a):return self.head(self.gru(a)[0])
        class RunLSTM(nn.Module):
            def __init__(self,nfeatures):
                super().__init__()
                self.lstm=nn.LSTM(nfeatures,24,num_layers=1,batch_first=True)
                self.head=nn.Sequential(nn.Linear(24,16),nn.ReLU(),nn.Linear(16,4))
            def forward(self,a):return self.head(self.lstm(a)[0])
        net=RunGRU(featdim) if architecture=='GRU' else RunLSTM(featdim)
        maxlen=max(len(t) for t,_,_,_ in batches)
        xb=np.zeros((len(batches),maxlen,featdim),np.float32)
        yb=np.zeros((len(batches),maxlen,4),np.float32)
        mask=np.zeros((len(batches),maxlen),np.float32)
        for j,(xf,take,yobs,_) in enumerate(batches):
            xb[j,:len(xf)]=((xf-xmean)/xstd).astype(np.float32)
            yb[j,take]=((yobs-ymean)/ystd).astype(np.float32)
            # Run-balanced objective: each run gets total weight 1.
            mask[j,take]=1./len(take)
        xtrain=torch.from_numpy(xb)
        ytrain=torch.from_numpy(yb)
        weights=torch.from_numpy(mask)
        n_epoch=int(epochs or 105)
    else:raise ValueError('Unknown deep learner '+str(architecture))
    net.train()
    optim=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.008)
    # Fixed training epochs avoids record-wise early stopping leakage.
    for _ in range(n_epoch):
        optim.zero_grad(set_to_none=True)
        pred=net(xtrain)
        if architecture=='DNN': loss=((pred-ytrain)**2).mean()
        else:loss=((((pred-ytrain)**2).mean(dim=-1))*weights).sum()/len(batches)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
        optim.step()
    net.eval()
    out=np.empty((len(x_test),4),float)
    with torch.no_grad():
        if architecture=='DNN':
            q=torch.as_tensor((x_test-xmean)/xstd,dtype=torch.float32)
            out[:]=net(q).cpu().numpy()*ystd+ymean
        else:
            # Each unseen run resets recurrence; only its time/settings X are seen.
            ids_test=np.asarray(ids_test,int)
            times=np.asarray(x_test[:,0],float)  # first feature is Time
            for rid in np.unique(ids_test):
                inds=np.flatnonzero(ids_test==rid)
                stable=inds[np.argsort(times[inds],kind='stable')]
                seq=torch.as_tensor(((x_test[stable]-xmean)/xstd)[None,:,:],dtype=torch.float32)
                out[stable]=net(seq)[0].cpu().numpy()*ystd+ymean
    return np.clip(out,0.,100.)


def ms_seed(*items):
    # Fixed CRC initial states preserve the prespecified independent random streams.
    namespaces = {'native-fit': 2949909707, 'downstream-fit': 1391186036, 'paired-area': 2656555149, 'feature-aggregation': 3148762455}
    if items and str(items[0]) in namespaces:
        state = namespaces[str(items[0])]
        tail = ('|'+'|'.join(map(str,items[1:]))).encode('utf-8') if len(items)>1 else b''
        return 20261122+_ms_zlib.crc32(tail,state)%2000000000
    return 20261122+_ms_zlib.crc32('|'.join(map(str,items)).encode('utf-8'))%2000000000


def ms_normalize_scores(v):
    a=np.asarray(v,float)
    a=np.where(np.isfinite(a),a,np.nan)
    lo=float(np.nanmin(a)) if np.isfinite(a).any() else 0.
    hi=float(np.nanmax(a)) if np.isfinite(a).any() else 0.
    return np.clip((np.nan_to_num(a,nan=lo)-lo)/max(hi-lo,1e-12),0.,1.)


def ms_build_dataset(z):
    """Deduplicate only identical (reconstructed run, timestamp) measurements.

    The 3 extra instrument rows are preserved in the original 3748-record
    audit; the 3745 distinct group-time decisions are the modeling units.
    """
    z=z.copy()
    mandatory=['run_id','Time',*SETTING,*GASES]
    missing=[col for col in mandatory if col not in z.columns]
    if missing:raise ValueError('Missing canonical columns: '+str(missing))
    if z['run_id'].isna().any() or z['Time'].isna().any():
        raise ValueError('Missing reconstructed run or timestamp')
    if not np.isfinite(z[list(GASES)].to_numpy(float)).all():
        raise ValueError('Missing or nonfinite measured gas target; not imputed')
    d=unique_runs(z)
    if d.run_id.nunique()!=z.run_id.nunique():raise AssertionError('Run reconstruction changed')
    if d.duplicated(['run_id','Time']).any():raise AssertionError('Duplicate time decisions still present')
    settings=d.groupby('run_id',sort=True).first()[SETTING]
    if settings.duplicated().any():
        raise ValueError('Repeated control settings in reconstructed runs; review run identity before analysis.')
    return d,settings


def ms_outer_splits(d,c):
    # Stratified-by-design is not attempted: each reconstructed run is a group.
    # A 5-fold partition covers EVERY run once as outer test per repetition.
    splits=group_splits(d,c.repeats,seed=ms_seed('outer'))
    if c.mode=='smoke' or c.folds==1:
        splits=[s for s in splits if s[1]==0]
    for rep,fold,tr,te in splits:
        if len(set(tr)&set(te)) or len(set(te))<8:
            raise AssertionError('Invalid outer run-group separation')
        if len(tr)<c.max_runs:raise ValueError('Budget exceeds available outer training runs')
    return splits


def ms_fold_data(d,settings,tr,te):
    """Predictor encodings are learned from outer-TRAIN runs only.

    An unseen test categorical value is all-zero in the known one-hot columns,
    with explicit 'unseen' flag (not an invented category label).
    """
    tr=np.asarray(tr,int);te=np.asarray(te,int)
    forbidden=set(tr)&set(te)
    if forbidden:raise AssertionError('Run crossed train/test boundary')
    mask=d.run_id.isin(tr).to_numpy()
    categories={name:sorted(d.loc[mask,name].fillna('None').astype(str).unique()) for name in CATS}
    for col in NUMS+['Time']:
        if d[col].isna().any():
            raise ValueError(f'Non-observed numerical predictor {col}; do not impute without audit')
    pieces=[d[['Time']+NUMS].astype(float).reset_index(drop=True)]
    for col in CATS:
        values=d[col].fillna('None').astype(str).reset_index(drop=True)
        for val in categories[col]:
            pieces.append(pd.DataFrame({f'{col}={val}':(values==val).to_numpy(dtype=float)}))
        pieces.append(pd.DataFrame({f'{col}=__UNSEEN__':(~values.isin(categories[col])).to_numpy(dtype=float)}))
    f=pd.concat(pieces,axis=1)
    x=f.to_numpy(float);y=d[list(GASES)].to_numpy(float)
    if not np.isfinite(x).all():raise ValueError('Nonfinite selected X; inspect source data')
    rid=d.run_id.to_numpy(int)
    pool={}
    for run in np.unique(rid):
        ind=np.flatnonzero(rid==run)
        ind=ind[np.argsort(d.Time.to_numpy(float)[ind],kind='stable')]
        pool[int(run)]=(d.Time.to_numpy(float)[ind],x[ind],y[ind])
    return x,y,rid,pool,list(f.columns)


def ms_reveal_run_summary(pool,rid,points):
    # Call ONLY after rid has been selected by the strategy.
    tt,_,yy=pool[int(rid)]
    ind=uniform_idx(tt,min(int(points),len(tt)))
    return yy[ind].mean(axis=0)


def ms_training(pool,chosen,points):
    xrows=[];yrows=[];groups=[]
    for run in chosen:
        tt,xx,yy=pool[int(run)]
        take=(np.arange(len(tt)) if points=='all'
              else uniform_idx(tt,min(int(points),len(tt))))
        xrows.append(xx[take]);yrows.append(yy[take])
        groups.extend([int(run)]*len(take))
    return np.concatenate(xrows),np.concatenate(yrows),np.asarray(groups,int)


def ms_estimator(name,seed):
    if name=='ET':
        base=ExtraTreesRegressor(n_estimators=95,min_samples_leaf=2,
                                 max_features=1.0,random_state=seed,n_jobs=1)
    elif name=='RF':
        base=RandomForestRegressor(n_estimators=95,min_samples_leaf=2,
                                  max_features=1.0,random_state=seed,n_jobs=1)
    elif name=='XGB':
        try:from xgboost import XGBRegressor
        except ImportError as exc:raise ImportError('Missing xgboost: pip install xgboost') from exc
        base=MultiOutputRegressor(XGBRegressor(n_estimators=130,max_depth=3,
                  learning_rate=.06,subsample=.85,colsample_bytree=.9,
                  objective='reg:squarederror',reg_lambda=5.,min_child_weight=3,
                  tree_method='hist',n_jobs=1,random_state=seed,verbosity=0),n_jobs=1)
    elif name=='GBRT':
        # Classical boosting: each gas has its own stage-wise additive regressor.
        # Standardized Y within the training fold via _MSTTR below.
        base=MultiOutputRegressor(GradientBoostingRegressor(
              n_estimators=160,max_depth=2,min_samples_leaf=3,
              learning_rate=.055,subsample=.9,loss='squared_error',
              random_state=seed),n_jobs=1)
    elif name=='LGBM':
        try:from lightgbm import LGBMRegressor
        except ImportError as exc:
            raise ImportError('Missing lightgbm: pip install lightgbm') from exc
        base=MultiOutputRegressor(LGBMRegressor(
              n_estimators=190,learning_rate=.055,num_leaves=15,max_depth=-1,
              min_child_samples=8,reg_lambda=4.,colsample_bytree=.9,
              subsample=.9,subsample_freq=1,random_state=seed,
              n_jobs=1,verbosity=-1),n_jobs=1)
    elif name=='CatBoost':
        try:from catboost import CatBoostRegressor
        except ImportError as exc:
            raise ImportError('Missing catboost: pip install catboost') from exc
        # CatBoost natively supports multiple targets; use 1 shared multi-output model.
        base=CatBoostRegressor(iterations=200,depth=5,learning_rate=.06,
              loss_function='MultiRMSE',l2_leaf_reg=4.,random_seed=seed,
              thread_count=1,verbose=False,allow_writing_files=False)
    elif name=='MLP':
        from sklearn.neural_network import MLPRegressor
        base=_ms_pipeline(_MSScaler(),MLPRegressor(hidden_layer_sizes=(32,16),
                    activation='relu',solver='adam',alpha=.08,learning_rate_init=.004,
                    max_iter=240,early_stopping=False,tol=.001,
                    n_iter_no_change=20,random_state=seed))
    else:raise ValueError('Invalid tabular predictor: '+str(name))
    # CatBoost 1.2.x does not expose recent sklearn __sklearn_tags__ and
    # cannot safely be wrapped by TransformedTargetRegressor on sklearn>=1.8.
    # ms_predict handles train-only Y standardization for this native multioutput model.
    if name=='CatBoost':return base
    # Equalize gas-target scale inside fitting, regardless of original units.
    return _MSTTR(regressor=base,transformer=_MSScaler())


def ms_predict(name,chosen,pool,x_test,test_ids,points,seed,deep_epochs=70,
               equal_run_weight=False):
    if name in ('GRU','LSTM'):
        # Legacy verified run-wise masked-loss implementation: Y of the test
        # run is never an inference input. Its full requested X-time grid is.
        pred=_torch_model_train_predict(name,chosen,points,pool,x_test,test_ids,
                                         seed=seed,epochs=deep_epochs)
    else:
        xp,yp,gg=ms_training(pool,chosen,points)
        reg=ms_estimator(name,seed)
        with _ms_warnings.catch_warnings():
            _ms_warnings.simplefilter('ignore',_MSConvergenceWarning)
            if equal_run_weight:
                if name!='ET':raise ValueError('Equal-run training weights currently supported for ET only')
                unique,inv,counts=np.unique(gg,return_inverse=True,return_counts=True)
                weights=(1.0/counts[inv])*len(gg)/len(unique)
                reg.fit(xp,yp,sample_weight=weights)
            elif name=='CatBoost':
                scaler=_MSScaler().fit(yp)
                reg.fit(xp,scaler.transform(yp))
            else:
                reg.fit(xp,yp)
        if name=='CatBoost':
            pred=scaler.inverse_transform(np.asarray(reg.predict(x_test),float))
        else:
            # LightGBM/sklearn 1.8 can warn about internally generated
            # feature names although both fit and predict receive ndarrays.
            # Suppress only that harmless warning, never model diagnostics.
            if name=='LGBM':
                with _ms_warnings.catch_warnings():
                    _ms_warnings.filterwarnings('ignore',
                        message='X does not have valid feature names, but LGBMRegressor was fitted with feature names',
                        category=UserWarning)
                    pred=reg.predict(x_test)
            else:
                pred=reg.predict(x_test)
    pred=np.asarray(pred,float)
    if pred.shape!=(len(x_test),4) or not np.isfinite(pred).all():
        raise RuntimeError(f'{name} produced invalid predictions')
    # Physically bounded fractions: prior script also clipped predictions,
    # never the experimental negative reading itself.
    return np.clip(pred,0.,100.)


def ms_metrics(y,p,groups, targets=None):
    """Record-pooled AND equal-run-weighted scores on the SAME held-out fold.

    Weighted SST/means are computed on the OUTER test only (never for model
    selection), and are therefore identical across selectors at a given fold.
    Negative R2 values are retained. No per-run R2 is averaged into the main
    outcome (some runs have almost constant target values).
    """
    targets = tuple(GASES if targets is None else targets)
    y=np.asarray(y,float);p=np.asarray(p,float);groups=np.asarray(groups)
    if len(y)!=len(groups) or y.shape!=p.shape or y.ndim!=2 or y.shape[1]!=len(targets):
        raise AssertionError('Held-out metric input mismatch')
    if len(np.unique(groups))<2:raise AssertionError('Outer test must contain multiple runs')
    _,inverse,counts=np.unique(groups,return_inverse=True,return_counts=True)
    wr=1./counts[inverse].astype(float)  # each test run sums to ONE
    w=wr/wr.sum()
    data={'n_test_rows':len(y),'n_test_runs':int(len(counts))}
    bal=[];raw=[]
    for j,g in enumerate(targets):
        yy=y[:,j];pp=p[:,j]
        mu=float(w@yy);sst=float(w@((yy-mu)**2))
        yr=float(yy.mean());sstr=float(np.mean((yy-yr)**2))
        sq=(yy-pp)**2
        rbal=1.-float(w@sq)/sst if sst>1.e-12 else np.nan
        rraw=1.-float(sq.mean())/sstr if sstr>1.e-12 else np.nan
        mae=float(w@np.abs(yy-pp))
        # NMAE uses the training-independent spread of each test gas.
        sd=np.sqrt(sst)
        data.update({f'run_sum_y_{g}':float(wr@yy),
                     f'run_sum_y2_{g}':float(wr@(yy**2)),
                     f'run_sum_sse_{g}':float(wr@sq),
                     f'run_sum_sae_{g}':float(wr@np.abs(yy-pp)),
                     f'row_sum_y_{g}':float(yy.sum()),
                     f'row_sum_y2_{g}':float(np.sum(yy*yy)),
                     f'row_sum_sse_{g}':float(sq.sum()),
                     f'r2_{g}':rbal,f'r2_pooled_{g}':rraw,
                     f'mae_{g}':mae,f'rmse_{g}':float(np.sqrt(w@sq)),
                     f'nmae_{g}':float(mae/sd) if sd>1.e-12 else np.nan})
        bal.append(rbal);raw.append(rraw)
    data['r2_macro']=float(np.mean(bal)) if np.all(np.isfinite(bal)) else np.nan
    data['r2_worst']=float(np.min(bal)) if np.all(np.isfinite(bal)) else np.nan
    data['r2_pooled_macro']=float(np.mean(raw)) if np.all(np.isfinite(raw)) else np.nan
    data['nmae_macro']=float(np.nanmean([data[f'nmae_{g}'] for g in targets]))
    return data


def ms_fold_context(d,s,tr,te):
    x,y,rid,pool,cols=ms_fold_data(d,s,tr,te)
    test=np.isin(rid,te)
    if len(set(np.unique(rid[test]))&set(tr)):
        raise AssertionError('Held-out leakage')
    if len(np.unique(rid[test]))!=len(te):raise AssertionError('Heldout runs lost')
    return x,y,rid,pool,test,cols


def ms_score_row(rep,fold,stage,design,learner,k,met,points):
    return dict(repeat=int(rep),fold=int(fold),stage=stage,
       strategy=design,predictor=learner,n_runs=int(k),
       n_timepoints=str(points),**met)


def ms_stage_parallel(stage,d,settings,c,folder,resume=False):
    """Outer-fold checkpoints: an interrupted FULL study can resume safely.

    Each fold is independently atomic and identified by (stage,repeat,fold).
    The normalized code/config/source SHA is checked by ms_manifest BEFORE this function.
    """
    spl=ms_outer_splits(d,c)
    root=folder/'raw';root.mkdir(parents=True,exist_ok=True)
    partial=root/'fold_checkpoints'/stage
    partial.mkdir(parents=True,exist_ok=True)

    def paths(rep,fold):
        stem=f'repeat_{rep:02d}_fold_{fold}'
        return (partial/(stem+'_scores.csv'),
                partial/(stem+'_selection.csv'),
                root/'heldout_predictions'/stage/(stem+'.csv.gz'))

    def expected_cases():
        """Exact stage schedule for checkpoint integrity (no labels touched)."""
        budgets=leather_budgets(c,stage)
        strategies=(('Random',) if stage=='predictor' else
                    (('Random','K-center') if stage=='density' else
                     (LEATHER_HYBRID_ABLATIONS if stage=='hybrid_ablation' else MS_STRATEGIES)))
        cases=set()
        for strategy in strategies:
            for k in budgets:
                if stage in ('predictor','transfer'):learners=MS_LEARNERS
                elif stage=='native':
                    learners=leather_native_learners(strategy)
                elif stage=='hybrid_ablation':learners=('Committee',)
                else:learners=('ET',)
                points=(c.density_levels if stage=='density' else (c.points_per_run,))
                for p in points:
                    for learner in learners:
                        if stage=='predictor' and learner in ('GRU','LSTM') and \
                                (k-c.min_runs)%c.deep_stride and k!=c.max_runs:continue
                        if stage=='native' and learner in ('GPR','Committee') and \
                                (k-c.min_runs)%2 and k!=c.max_runs:continue
                        cases.add((str(strategy),str(learner),int(k),str(p)))
        return cases,tuple(strategies)

    expected,required_strategies=expected_cases()

    def complete(rep,fold):
        a,b,pp=paths(rep,fold)
        needed=[a,b]+([pp] if c.store_prediction_rows else [])
        if not all(q.is_file() and q.stat().st_size>0 for q in needed):return False
        try:
            ss=pd.read_csv(a)
            sel=pd.read_csv(b)
            if ss.empty or sel.empty:return False
            if not ((ss['repeat']==rep)&(ss.fold==fold)&(ss.stage==stage)).all():return False
            if not ((sel['repeat']==rep)&(sel.fold==fold)&(sel.stage==stage)).all():return False
            actual=set((str(q.strategy),str(q.predictor),int(q.n_runs),str(q.n_timepoints))
                        for q in ss.itertuples(index=False))
            if actual!=expected or len(ss)!=len(expected):return False
            if set(sel.strategy)!=set(required_strategies):return False
            for _,part in sel.groupby('strategy'):
                if len(part)!=c.max_runs or list(part.step)!=list(range(1,c.max_runs+1)):
                    return False
                if len(part.selected_run.unique())!=c.max_runs:return False
            # Validate compressed output is readable, not merely present.
            if c.store_prediction_rows:
                with __import__('gzip').open(pp,'rb') as f:
                    if b'predictor' not in f.readline():return False
            return True
        except (OSError,ValueError,KeyError,TypeError,EOFError,
                pd.errors.ParserError,pd.errors.EmptyDataError):
            return False

    def atomically_write(df,dest,compressed=False):
        dest.parent.mkdir(parents=True,exist_ok=True)
        # gzip output uses a *.gz temporary suffix so pandas compression is
        # explicitly configured rather than inferred from ".part".
        tmp=dest.with_name(dest.name+'.part')
        df.to_csv(tmp,index=False,encoding='utf-8-sig',
                  compression='gzip' if compressed else None)
        tmp.replace(dest)

    def job(arg):
        rep,fold,tr,te=arg
        prior=(root/'fold_checkpoints'/'native'/f'repeat_{rep:02d}_fold_{fold}_selection.csv'
               if stage=='transfer' else None)
        row,selected,pred=ms_run_fold(stage,rep,fold,tr,te,d,settings,c,native_path=prior)
        a,b,pp=paths(rep,fold)
        atomically_write(pd.DataFrame(row),a)
        atomically_write(pd.DataFrame(selected),b)
        if c.store_prediction_rows:
            # A zero-row diagnostic checkpoint is still a valid completed fold.
            atomically_write(pd.DataFrame(pred,columns=[
                'repeat','fold','stage','strategy','predictor','n_runs',
                'n_timepoints','run_id','time',*['y_'+g for g in GASES],
                *['pred_'+g for g in GASES]]),pp,True)
        return (rep,fold,len(row))

    tasks=[item for item in spl if not (resume and complete(item[0],item[1]))]
    print(f'[Gasification study {stage}] {len(spl)-len(tasks)} completed outer folds reused; '
          f'{len(tasks)} scheduled',flush=True)
    if c.processes<=1:
        for item in tasks:job(item)
    else:
        Parallel(n_jobs=c.processes,backend='loky',pre_dispatch='n_jobs',
                 batch_size=1,verbose=0)(delayed(job)(item) for item in tasks)
    if not all(complete(a,b) for a,b,_,_ in spl):
        raise AssertionError('One or more outer-fold stage checkpoints are missing')
    scores=pd.concat([pd.read_csv(paths(a,b)[0]) for a,b,_,_ in spl],ignore_index=True)
    traces=pd.concat([pd.read_csv(paths(a,b)[1]) for a,b,_,_ in spl],ignore_index=True)
    if scores.empty or traces.empty:raise RuntimeError('No fold-level scores or selected-run traces')
    if scores[['repeat','fold','strategy','predictor','n_runs','n_timepoints']].duplicated().any():
        raise AssertionError('Duplicated fold score case in '+stage)
    atomically_write(scores,root/f'{stage}_scores.csv')
    atomically_write(traces,root/f'{stage}_selection.csv')
    return scores,traces


def ms_repeat_oof(scores,c, targets=None):
    """Pool disjoint held-out folds over ALL 59 runs within each repeat.

    This avoids invalid averages of different-denominator fold R2 values. Each
    run, rather than each timestamp, contributes exactly one unit of weight.
    The full repeated partition OOF is the PRIMARY accuracy curve input.
    """
    targets = tuple(GASES if targets is None else targets)
    keys=['repeat','stage','strategy','predictor','n_runs','n_timepoints']
    acc=[]
    for key,part in scores.groupby(keys,dropna=False,sort=False):
        total_runs=int(part.n_test_runs.sum())
        if c.folds==5 and total_runs!=59:
            raise AssertionError(f'OOF requires 59 held-out runs per repetition: {key}: {total_runs}')
        total_rows=int(part.n_test_rows.sum())
        rec=dict(zip(keys,key));rec.update(n_test_runs=total_runs,n_test_rows=total_rows)
        vals=[];raw=[]
        for g in targets:
            sumy=float(part[f'run_sum_y_{g}'].sum())
            sumy2=float(part[f'run_sum_y2_{g}'].sum())
            sse=float(part[f'run_sum_sse_{g}'].sum())
            denom=max(sumy2-sumy*sumy/total_runs,0.)
            r2=(1.-sse/denom) if denom>1.e-12 else np.nan
            sumraw=float(part[f'row_sum_y_{g}'].sum())
            sumraw2=float(part[f'row_sum_y2_{g}'].sum())
            rawdenom=max(sumraw2-sumraw*sumraw/total_rows,0.)
            rawr2=1.-float(part[f'row_sum_sse_{g}'].sum())/rawdenom if rawdenom>1.e-12 else np.nan
            rec.update({f'r2_{g}':r2,f'r2_pooled_{g}':rawr2,
                 f'mae_{g}':float(part[f'run_sum_sae_{g}'].sum()/total_runs),
                 f'run_sum_y_{g}':sumy,f'run_sum_y2_{g}':sumy2,
                 f'run_sum_sse_{g}':sse})
            vals.append(r2);raw.append(rawr2)
        rec['r2_macro']=float(np.mean(vals)) if np.all(np.isfinite(vals)) else np.nan
        rec['r2_worst']=float(np.min(vals)) if np.all(np.isfinite(vals)) else np.nan
        rec['r2_pooled_macro']=float(np.mean(raw)) if np.all(np.isfinite(raw)) else np.nan
        rec['nmae_macro']=float(np.nanmean([rec[f'mae_{g}']/np.sqrt(max(
             rec[f'run_sum_y2_{g}']/total_runs-(rec[f'run_sum_y_{g}']/total_runs)**2,1e-12))
             for g in targets]))
        acc.append(rec)
    frame=pd.DataFrame(acc)
    if frame[keys].duplicated().any():raise AssertionError('Duplicate repeated OOF case')
    return frame


def ms_tidy_scores(a, targets=None):
    targets = tuple(GASES if targets is None else targets)
    cols=['r2_macro','r2_worst',*('r2_'+g for g in targets),
          'r2_pooled_macro','nmae_macro']
    return a.melt(id_vars=['repeat','stage','strategy','predictor',
                           'n_runs','n_timepoints'],
                  value_vars=cols,var_name='metric',value_name='score')


def ms_curve_stats(df,c, targets=None):
    """Bootstrap repeated FIVE-fold designs, not pooled correlated timestamps.

    For each repeat, mean of its five matched outer folds is computed first.
    The CI depicts resampling/split variability WITHIN the same gasifier only.
    """
    targets = tuple(GASES if targets is None else targets)
    if df.empty:return pd.DataFrame()
    tidy=ms_tidy_scores(df,targets)
    by=['stage','strategy','predictor','n_runs','n_timepoints','metric']
    out=[]
    for key,piece in tidy.groupby(by,dropna=False,sort=True):
        v=piece.score.to_numpy(float)  # already complete five-fold OOF for each repeat
        v=v[np.isfinite(v)]
        if not len(v):continue
        mean=float(v.mean());std=float(np.std(v,ddof=1)) if len(v)>1 else np.nan
        if len(v)>1:
            rng=np.random.default_rng(ms_seed('curve',*key))
            boot=v[rng.integers(0,len(v),(c.bootstrap,len(v)))].mean(axis=1)
            low,high=map(float,np.quantile(boot,[.025,.975]))
        else:low=high=np.nan
        rec=dict(zip(by,key))
        rec.update(mean=mean,sd_repeat=std,ci95_lo=low,ci95_hi=high,
                   n_repeats=len(v),n_fold_evaluations=len(piece)*c.folds,
                   bootstrap_unit='complete_5fold_repeat',
                   interval_scope='repartition_variability_one_reactor')
        out.append(rec)
    return pd.DataFrame(out)


def ms_plot_style():
    """General energy-engineering journal style (not journal-specific compliance)."""
    plt.rcParams.update({
       'font.family':'DejaVu Sans','font.size':8.5,
       'axes.spines.top':False,'axes.spines.right':False,
       'axes.titlesize':9.5,'axes.labelsize':8.5,
       'axes.linewidth':.75,'xtick.labelsize':8,'ytick.labelsize':8,
       'legend.fontsize':7.7,'lines.linewidth':1.7,
       'savefig.dpi':400,'figure.dpi':140,
       'pdf.fonttype':42,'svg.fonttype':'none',
       'axes.grid':False})


def ms_synthetic_data(nrun=59,n=33,seed=21):
    rng=np.random.default_rng(seed)
    out=[]
    for rid in range(1,nrun+1):
        a=rng.choice(['Air','Steam']);b=f'Material_{rid%3}'
        cat=['None','Clay'][rid%2]
        temp=650+rid*3.0;flow=1.+rid*.021
        for t in np.linspace(0,120,n):
            h2=10+ .014*temp + 2*np.sin(t/30)+(.7 if a=='Steam' else 0.)+rng.normal(0,.25)
            co=30-.011*temp + 3*np.cos(t/30)+rng.normal(0,.3)
            co2=12+.005*temp +2*np.sin(t/16)+rng.normal(0,.22)
            ch4=4+ .0025*temp+0.6*np.cos(t/18)+rng.normal(0,.09)
            out.append(dict(run_id=rid,Time=float(t),ProcessTemperature_set=temp,
                  AgentType=a,AgentFlow=flow,SampleType=b,CatalystType=cat,
                  CatalystRatio=rid*.01,H2=h2,CO=co,CO2=co2,CH4=ch4,
                  row_excel=len(out)+2))
    return pd.DataFrame(out)


def ms_manifest(folder,c,source,synthetic=False):
    from importlib import metadata
    libs={}
    for package in ('numpy','pandas','scipy','scikit-learn','xgboost',
                    'lightgbm','catboost','torch','matplotlib','joblib','openpyxl'):
        try:libs[package]=metadata.version(package)
        except metadata.PackageNotFoundError:libs[package]='not installed'
    source_bytes=Path(__file__).read_bytes()
    normalized=source_bytes.replace(b'\r\n',b'\n')
    record={'study':LEATHER_STUDY,'config':_ms_asdict(c),'data_source':str(source),
      'canonical_excel_sha256':EXPECTED_LEATHER_SHA256,
      'canonical_csv_sha256':EXPECTED_RECORD_SHA256,
      'source_script_sha256':hashlib.sha256(normalized).hexdigest(),
      'source_script_raw_sha256':hashlib.sha256(source_bytes).hexdigest(),
      'script_hash_policy':'normalize CRLF to LF for resume; raw SHA archived',
      'machine':platform.platform(),'python':sys.version,'package_versions':libs,
      'statistical_scope':'one gasifier, 59 reconstructed run sequences',
      'reconstruction_caveat':'59 changes of settings/timestamp reset, must verify original laboratory protocol',
      'synthetic_data':synthetic}
    record=json.loads(json.dumps(record,ensure_ascii=False,default=str))
    file=folder/'paper_manifest.json'
    if file.exists():
        prev=json.loads(file.read_text(encoding='utf-8'))
        if prev.get('source_script_sha256')==record.get('source_script_sha256'):
            for meta_key in ('previous_source_script_sha256','code_extension_note'):
                if meta_key in prev:record[meta_key]=prev[meta_key]
        for key in ('study','config','canonical_excel_sha256','canonical_csv_sha256',
                    'source_script_sha256','synthetic_data','package_versions'):
            if key=='config':
                # Worker-process count changes execution speed only; allow it
                # to be changed after an interruption without discarding folds.
                oldconf=dict(prev[key]);newconf=dict(record[key])
                oldconf.pop('processes',None);newconf.pop('processes',None)
                mismatch=(oldconf!=newconf)
            else:mismatch=(prev[key]!=record[key])
            if mismatch and key=='source_script_sha256' and ALLOW_CODE_EXTENSION:
                record['previous_source_script_sha256']=prev[key]
                record['code_extension_note']='Only explicitly requested stages were recomputed; unchanged stage outputs retain their original source revision.'
                continue
            if mismatch:
                raise RuntimeError('Cannot resume across different experimental protocol or code revision: '+key)
    file.write_text(json.dumps(record,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    archive=folder/'source_archive';archive.mkdir(exist_ok=True)
    snapshot=archive/(LEATHER_STUDY+'.py')
    if snapshot.exists() and hashlib.sha256(snapshot.read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=record['source_script_sha256']:
        if not ALLOW_CODE_EXTENSION:
            raise RuntimeError('Archived source text differs; refuse mixed-study output')
        prior_hash=record.get('previous_source_script_sha256','unknown')
        prior_snapshot=archive/(LEATHER_STUDY+'_previous_'+str(prior_hash)[:10]+'.py')
        if not prior_snapshot.exists():prior_snapshot.write_bytes(snapshot.read_bytes())
        snapshot.write_bytes(source_bytes)
    if not snapshot.exists():snapshot.write_bytes(source_bytes)
    return record


# Grouped experimental design and prediction protocol.
from sklearn.gaussian_process import GaussianProcessRegressor as _MSGPR
from sklearn.gaussian_process.kernels import Matern as _MSMatern
from sklearn.model_selection import GroupKFold as _MSGroupKFold
from sklearn.cluster import KMeans as _MSKMeans
from sklearn.neighbors import KNeighborsRegressor as _MSKNN
from sklearn.base import clone as _MSclone
from itertools import combinations as _MScombinations

MS_LEARNERS=('ET','RF','CatBoost','XGB','LGBM','GBRT','MLP','GRU','LSTM')
MS_STRATEGIES=('Random','K-center','GPR-MaxVar','GPR-ALC','RF-Variance',
               'QBC','EMCM','iGS','RD-iGS','Hybrid')
MS_TRANSFER=MS_STRATEGIES
LEATHER_STUDY='Leather_condition_study'
LEATHER_NATIVE={'K-center':'ET','GPR-MaxVar':'GPR','GPR-ALC':'GPR',
           'RF-Variance':'RF','QBC':'Committee','EMCM':'Ridge',
           'iGS':'Ridge','RD-iGS':'Ridge','Hybrid':'Committee'}
# Full 2^3 factorial ablation of Hybrid's uncertainty (U), coverage (C),
# and local-density (D) components, plus an equal-weight sensitivity arm.
# The full U+C+D arm reproduces the primary Hybrid acquisition score.
LEATHER_HYBRID_ABLATIONS=('Hybrid-U','Hybrid-C','Hybrid-D','Hybrid-U+C',
                          'Hybrid-U+D','Hybrid-C+D','Hybrid-U+C+D','Hybrid-equal')
def leather_native_learners(strategy):
    if strategy=='Random':return tuple(sorted(set(LEATHER_NATIVE.values())))
    if strategy=='Hybrid':return ('Committee','ET')  # Committee is primary; ET supports dense common-reference budget matching.
    return (LEATHER_NATIVE[strategy],)


LEATHER_FEATURES=tuple(SETTING)
LEATHER_FEATURE_LEVELS=(6,5,4,3,2)
LEATHER_CORE_STAGES=('predictor','native','transfer','density')
LEATHER_ALL_STAGES=(*LEATHER_CORE_STAGES,'hybrid_ablation','feature','report')

@_ms_dataclass(frozen=True)
class LeatherConfig:
    mode:str='full'
    repeats:int=16
    folds:int=5
    min_runs:int=8
    max_runs:int=45
    init_runs:int=6
    points_per_run:int=12
    deep_stride:int=2
    deep_epochs:int=70
    processes:int=2
    bootstrap:int=2500
    anchor_budgets:tuple=(10,20,30,40,45)
    density_budgets:tuple=(10,20,30,40)
    density_levels:tuple=(4,6,8,12,24,'all')
    feature_budgets:tuple=(12,16,20,25,30,35,40,45)
    feature_init:int=12
    feature_repeats:int=8
    store_prediction_rows:bool=True
    prediction_policy:str='diagnostic'
    strategies:tuple=MS_STRATEGIES
    transfer_strategies:tuple=MS_TRANSFER


def leather_config(args):
    common=dict(mode=args.mode,repeats=args.repeats,processes=args.processes,
                bootstrap=args.bootstrap,points_per_run=args.time_points,
                min_runs=args.min_runs,max_runs=args.max_runs,init_runs=args.init_runs,
                deep_stride=args.deep_stride,deep_epochs=args.deep_epochs,
                feature_repeats=args.feature_repeats,
                store_prediction_rows=not args.no_predictions,
                prediction_policy=('all' if args.predictions else
                                   ('none' if args.no_predictions else 'diagnostic')))
    if args.mode=='smoke':
        common.update(repeats=1,folds=1,min_runs=8,max_runs=10,init_runs=6,
                      points_per_run=8,deep_stride=1,deep_epochs=3,processes=1,
                      bootstrap=80,anchor_budgets=(8,10),density_budgets=(8,10),
                      density_levels=(4,8,'all'),feature_budgets=(8,10),
                      feature_init=7,feature_repeats=1)
    return LeatherConfig(**common)


def leather_validate(c):
    if c.min_runs<=c.init_runs or c.max_runs>47 or c.max_runs<c.min_runs:
        raise ValueError('Require init_runs < min_runs <= max_runs <= 47')
    if c.feature_init>=c.max_runs or c.feature_init<6:
        raise ValueError('Require 6 <= feature_init < max_runs')
    if c.feature_repeats<1 or c.feature_repeats>c.repeats:
        raise ValueError('feature_repeats must be between 1 and repeats')
    if c.points_per_run<2 or c.bootstrap<50 or c.processes<1:
        raise ValueError('Invalid timepoints, bootstrap or worker count')
    if c.prediction_policy not in ('none','diagnostic','all'):
        raise ValueError('Unknown prediction archive policy')
    if c.mode=='full' and (c.folds!=5 or not set(c.feature_budgets).issubset(set(range(c.feature_init,c.max_runs+1)))):
        raise ValueError('Invalid full grouped-fold or feature-budget configuration')


def leather_settings(s,features=LEATHER_FEATURES):
    features=tuple(features)
    if len(features)<1 or not set(features).issubset(set(SETTING)):
        raise ValueError('Only genuine pre-experiment operating settings may select a future run')
    return s.loc[:,list(features)]


def leather_gower(s):
    parts=[]
    for col in s.columns:
        if col in NUMS:
            a=pd.to_numeric(s[col],errors='raise').to_numpy(float)
            if not np.isfinite(a).all():raise ValueError('Nonfinite preset '+col)
            parts.append(np.abs(a[:,None]-a[None,:])/max(float(np.ptp(a)),1.e-12))
        elif col in CATS:
            a=s[col].fillna('None').astype(str).to_numpy()
            parts.append((a[:,None]!=a[None,:]).astype(float))
        else:raise ValueError('Illegal acquisition feature '+col)
    return np.mean(parts,axis=0)


def leather_matrix(s):
    out=[]
    for col in s.columns:
        if col in NUMS:
            a=s[col].to_numpy(float)
            out.append(((a-a.min())/max(float(np.ptp(a)),1e-12))[:,None])
        elif col in CATS:
            out.append(pd.get_dummies(s[col].fillna('None').astype(str),dtype=float).to_numpy(float))
    # Intercept is useful for ridge regression and expected-model-change norm.
    return np.column_stack([*out,np.ones((len(s),1),float)])


def leather_native_predict(learner,chosen,pool,x_test,test_ids,points,seed,deep_epochs=70):
    if learner in MS_LEARNERS:
        return ms_predict(learner,chosen,pool,x_test,test_ids,points,seed,
                          deep_epochs=deep_epochs)
    xx,yy,groups=ms_training(pool,chosen,points)
    scy=_MSScaler().fit(yy)
    ys=scy.transform(yy)
    if learner=='Ridge':
        reg=_ms_pipeline(_MSScaler(),Ridge(alpha=2.0))
        reg.fit(xx,ys)
        pred=reg.predict(x_test)
    elif learner=='GPR':
        # Multioutput exact GPR with fixed, predeclared kernel. No test-tuning.
        # The acquisition model operates on run summaries, while this native
        # predictor fits measured time records. Both use the same GP family.
        scx=_MSScaler().fit(xx)
        gpr=_MSGPR(kernel=_MSMatern(length_scale=2.,nu=1.5),alpha=.18,
                   normalize_y=False,optimizer=None,copy_X_train=True)
        gpr.fit(scx.transform(xx),ys)
        pred=gpr.predict(scx.transform(x_test))
    elif learner=='Committee':
        reglist=[
          ExtraTreesRegressor(n_estimators=65,min_samples_leaf=2,random_state=seed,n_jobs=1),
          RandomForestRegressor(n_estimators=65,min_samples_leaf=2,random_state=seed+1,n_jobs=1),
          _ms_pipeline(_MSScaler(),Ridge(alpha=2.0)),
          _ms_pipeline(_MSScaler(),_MSKNN(n_neighbors=min(5,len(xx)),weights='distance'))]
        for reg in reglist:reg.fit(xx,ys)
        pred=np.mean([r.predict(x_test) for r in reglist],axis=0)
    else:raise ValueError('Unknown native active learner '+str(learner))
    pred=scy.inverse_transform(np.asarray(pred,float))
    if pred.shape!=(len(x_test),4) or not np.isfinite(pred).all():
        raise RuntimeError(f'Native learner {learner} failed')
    return np.clip(pred,0,100)


def leather_igscore(f,dist,selected,y):
    xx=f[np.asarray(selected,int)]
    ys=_MSScaler().fit_transform(np.asarray(y,float))
    reg=Ridge(alpha=2.0)
    reg.fit(xx,ys)
    pred=np.asarray(reg.predict(f)).reshape(len(f),ys.shape[1])
    # Published iGS principle: each candidate's minimum *joint* X-Y distance
    # to a previously labeled example, not two independently minimized terms.
    ydist=np.sqrt(np.mean((pred[:,None,:]-ys[None,:,:])**2,axis=2))
    return np.min(dist[:,selected]*ydist,axis=1)


def leather_acquisition_score(kind,f,dist,selected,labels,seed, targets=None):
    targets = tuple(GASES if targets is None else targets)
    ids=np.asarray(selected,int)
    yy=np.asarray(labels,float)
    if len(ids)!=len(yy) or yy.ndim!=2 or yy.shape[1]!=len(targets):
        raise AssertionError('Only acquired target labels may be read')
    n=len(f)

    def coverage_score():
        return np.min(dist[ids],axis=0)

    def density_score():
        # High scores identify locally dense regions of the known candidate pool.
        neighbors=np.sort(dist+np.eye(n)*100.,axis=1)[:,:min(5,n-1)]
        return 1.-np.mean(neighbors,axis=1)

    if kind in ('K-center','Hybrid-C'):
        return coverage_score()
    if kind=='Hybrid-D':
        return ms_normalize_scores(density_score())
    if kind=='Hybrid-C+D':
        comp={'C':ms_normalize_scores(coverage_score()),
              'D':ms_normalize_scores(density_score())}
        weights={'C':.30,'D':.15}
        return sum(weights[k]*comp[k] for k in comp)/sum(weights.values())
    if kind in ('GPR-MaxVar','GPR-ALC'):
        # Both criteria use a fixed Gaussian-process kernel. With fixed
        # hyperparameters, posterior variance is label-independent by design;
        # these are standard GP experimental-design baselines. GPR-ALC
        # optimizes integrated variance reduction rather than pointwise variance.
        lengthscale=0.55
        # Squared Euclidean distance on normalized numeric + one-hot inputs
        # yields a positive-semidefinite RBF kernel. Squared Gower distance
        # is NOT guaranteed to be a valid covariance kernel.
        z=f[:,:-1]
        sq=np.sum((z[:,None,:]-z[None,:,:])**2,axis=2)/max(z.shape[1],1)
        cov=np.exp(-.5*sq/(lengthscale**2))
        noise=.06
        ks=cov[:,ids]
        kss=cov[np.ix_(ids,ids)]+noise*np.eye(len(ids))
        cond=cov-ks@np.linalg.solve(kss,ks.T)
        variance=np.maximum(np.diag(cond),0.)
        if kind=='GPR-MaxVar':return variance
        score=np.sum(cond**2,axis=0)/(variance+noise)
        return score
    if kind=='RF-Variance':
        z=_MSScaler().fit_transform(yy)
        rng=np.random.default_rng(seed)
        preds=[]
        for j in range(6):
            take=rng.choice(len(ids),size=len(ids),replace=True)
            reg=RandomForestRegressor(n_estimators=36,min_samples_leaf=1,
                 max_features=.9,random_state=seed+23*j,n_jobs=1)
            reg.fit(f[ids[take]],z[take].ravel() if len(targets)==1 else z[take])
            preds.append(np.asarray(reg.predict(f)).reshape(n,len(targets)))
        return np.sqrt(np.mean(np.var(np.stack(preds),axis=0),axis=1))
    if kind in ('QBC','Hybrid','Hybrid-U','Hybrid-U+C','Hybrid-U+D','Hybrid-U+C+D','Hybrid-equal'):
        # The same heterogeneous committee supplies U in QBC and every
        # uncertainty-containing Hybrid ablation. Seeds are shared across
        # Hybrid variants to isolate component changes.
        z=_MSScaler().fit_transform(yy)
        candidates=[
         ExtraTreesRegressor(n_estimators=55,min_samples_leaf=1,random_state=seed,n_jobs=1),
         RandomForestRegressor(n_estimators=55,min_samples_leaf=1,random_state=seed+1,n_jobs=1),
         _ms_pipeline(_MSScaler(),Ridge(alpha=2.0)),
         _ms_pipeline(_MSScaler(),_MSKNN(n_neighbors=min(5,len(ids)),weights='distance'))]
        pred=[]
        for reg in candidates:
            reg.fit(f[ids],z.ravel() if len(targets)==1 else z)
            pred.append(np.asarray(reg.predict(f)).reshape(n,len(targets)))
        uncertainty=np.sqrt(np.mean(np.var(np.stack(pred),axis=0),axis=1))
        if kind=='QBC':return uncertainty
        if kind=='Hybrid-U':return ms_normalize_scores(uncertainty)
        comp={'U':ms_normalize_scores(uncertainty),
              'C':ms_normalize_scores(coverage_score()),
              'D':ms_normalize_scores(density_score())}
        active={'Hybrid':('U','C','D'),
                'Hybrid-U+C':('U','C'),
                'Hybrid-U+D':('U','D'),
                'Hybrid-U+C+D':('U','C','D'),
                'Hybrid-equal':('U','C','D')}[kind]
        weights=({'U':1/3,'C':1/3,'D':1/3} if kind=='Hybrid-equal'
                 else {'U':.55,'C':.30,'D':.15})
        return sum(weights[k]*comp[k] for k in active)/sum(weights[k] for k in active)
    if kind=='EMCM':
        z=_MSScaler().fit_transform(yy)
        ridge=Ridge(alpha=2.0).fit(f[ids],z)
        baseline=np.asarray(ridge.predict(f)).reshape(n,len(targets))
        rng=np.random.default_rng(seed)
        differences=[]
        for j in range(8):
            take=rng.choice(len(ids),size=len(ids),replace=True)
            reg=Ridge(alpha=2.0).fit(f[ids[take]],z[take])
            differences.append(np.sqrt(np.mean((np.asarray(reg.predict(f)).reshape(n,len(targets))-baseline)**2,axis=1)))
        # Expected linear parameter-update magnitude, bootstrap proxy.
        return np.linalg.norm(f,axis=1)*np.mean(differences,axis=0)
    if kind in ('iGS','RD-iGS'):
        score=leather_igscore(f,dist,ids,yy)
        if kind=='RD-iGS':
            # Representativeness-diversity restriction: prioritize unlabeled
            # clusters of the candidate pool. This is an explicitly labeled
            # RD-iGS hybrid, not a verbatim reproduction of any one paper.
            clusters=_MSKMeans(n_clusters=min(len(ids)+1,n),n_init=5,
                     random_state=seed).fit_predict(f[:,:-1])
            represented=set(clusters[ids])
            allowed=np.array([q not in represented for q in clusters],bool)
            if allowed.any():score=np.where(allowed,score,-np.inf)
        return score
    raise ValueError('Invalid active acquisition rule '+kind)


def leather_select_path(kind,train_ids,settings,pool,c,features=LEATHER_FEATURES,
                   initial=None,initial_n=None):
    ids=np.asarray(sorted(train_ids),int)
    s=leather_settings(settings.loc[ids],features)
    dist=leather_gower(s)
    f=leather_matrix(s)
    n0=int(initial_n or c.init_runs)
    if initial is None:
        rng=np.random.default_rng(ms_seed('init',*ids))
        selected=list(map(int,rng.choice(len(ids),size=n0,replace=False)))
    else:
        lookup={int(r):i for i,r in enumerate(ids)}
        selected=[lookup[int(r)] for r in initial]
        if len(selected)!=n0 or len(set(selected))!=n0:
            raise AssertionError('Invalid common labeled initial prefix')
    observed=[ms_reveal_run_summary(pool,int(ids[q]),c.points_per_run) for q in selected]
    for step in range(len(selected),min(c.max_runs,len(ids))):
        if kind=='Random':
            unused=np.setdiff1d(np.arange(len(ids)),selected)
            q=int(np.random.default_rng(ms_seed('pick',kind,*ids,step)).choice(unused))
        else:
            seed_kind=('Hybrid' if kind in ('Hybrid-U','Hybrid-U+C','Hybrid-U+D',
                                               'Hybrid-U+C+D','Hybrid-equal') else kind)
            score=np.asarray(leather_acquisition_score(kind,f,dist,selected,observed,
                                  ms_seed('pick',seed_kind,*ids,step)),float).copy()
            score[selected]=-np.inf
            q=int(np.argmax(score))
        if q in selected:raise AssertionError('Duplicate acquisition')
        selected.append(q)
        # The only moment when an unknown candidate's gas label is exposed.
        observed.append(ms_reveal_run_summary(pool,int(ids[q]),c.points_per_run))
    return ids[np.asarray(selected,int)]


def leather_predict_with_features(learner,chosen,pool,x_test,test_ids,points,seed,
                              feature_cols,kept=LEATHER_FEATURES,deep_epochs=70):
    keep=np.array([j for j,col in enumerate(feature_cols)
         if col=='Time' or any(col==f or col.startswith(f+'=') for f in kept)],int)
    if len(keep)<2 or 0 not in keep:
        raise AssertionError('Time and selected input setting groups must remain')
    smaller={int(r):(t,x[:,keep],y) for r,(t,x,y) in pool.items()}
    return leather_native_predict(learner,chosen,smaller,x_test[:,keep],test_ids,
                             points,seed,deep_epochs=deep_epochs)


def leather_budgets(c,stage):
    if stage in ('predictor','native'):
        return list(range(c.min_runs,c.max_runs+1))
    if stage in ('transfer','hybrid_ablation'):
        return [x for x in c.anchor_budgets if c.min_runs<=x<=c.max_runs]
    if stage=='density':return [x for x in c.density_budgets if c.min_runs<=x<=c.max_runs]
    raise ValueError(stage)


def ms_budgets(c,part):
    # Stage-specific budget grid.
    return leather_budgets(c,part),None


def ms_archive_prediction_case(c,stage,design,learner,k,points):
    if not c.store_prediction_rows or c.prediction_policy=='none':return False
    if c.prediction_policy=='all':return True
    if stage=='predictor':return k in (20,40) and learner in MS_LEARNERS
    if stage=='native':return k in (20,40) and design in ('Random','iGS','QBC','GPR-MaxVar')
    if stage=='transfer':return k==30 and design in ('Random','K-center','iGS','QBC','EMCM')
    if stage=='density':return k==40 and str(points) in ('12','all')
    return False


def ms_run_fold(stage,rep,fold,tr,te,d,settings,c,native_path=None):
    x,y,rid,pool,test,columns=ms_fold_context(d,settings,tr,te)
    test_x=x[test];test_y=y[test];test_groups=rid[test]
    budgets=leather_budgets(c,stage)
    strategies=(('Random',) if stage=='predictor' else
                (('Random','K-center') if stage=='density' else
                 (LEATHER_HYBRID_ABLATIONS if stage=='hybrid_ablation' else MS_STRATEGIES)))
    orders=None
    if stage=='transfer' and native_path is not None and Path(native_path).is_file():
        # Reuse native-stage acquisition trajectories for identical fold/config.
        # This avoids rerunning thousands of QBC/RF bootstrap acquisitions;
        # executed-source manifest guards against mixing experimental protocols.
        saved=pd.read_csv(native_path)
        wanted=set(strategies)
        valid=(set(saved.strategy)==wanted and
               not saved.duplicated(['strategy','step']).any() and
               all(len(v)==c.max_runs and list(v.sort_values('step').step)==list(range(1,c.max_runs+1))
                   for _,v in saved.groupby('strategy')) and
               set(saved.heldout_runs)=={';'.join(map(str,te))})
        if valid:
            orders={strategy:part.sort_values('step').selected_run.to_numpy(int)
                    for strategy,part in saved.groupby('strategy')}
            if any(len(set(order)&set(te)) or not set(order).issubset(set(tr))
                   for order in orders.values()):orders=None
    if orders is None:
        orders={strategy:leather_select_path(strategy,tr,settings,pool,c) for strategy in strategies}
    outputs=[];paths=[];predictions=[]
    for strategy,order in orders.items():
        for step,run in enumerate(order,1):
            paths.append(dict(repeat=rep,fold=fold,stage=stage,strategy=strategy,
                   step=step,selected_run=int(run),initial=(step<=c.init_runs),
                   n_candidate_runs=len(tr),heldout_runs=';'.join(map(str,te))))
        for k in budgets:
            selected=order[:k]
            if stage=='predictor':
                learners=MS_LEARNERS
            elif stage=='native':
                learners=leather_native_learners(strategy)
            elif stage=='transfer':learners=MS_LEARNERS
            elif stage=='hybrid_ablation':learners=('Committee',)
            else:learners=('ET',)
            points=(c.density_levels if stage=='density' else (c.points_per_run,))
            for p in points:
                for learner in learners:
                    if stage=='predictor' and learner in ('GRU','LSTM') and \
                           (k-c.min_runs)%c.deep_stride and k!=c.max_runs:
                        continue
                    if stage=='native' and learner in ('GPR','Committee') and \
                           (k-c.min_runs)%2 and k!=c.max_runs:
                        continue
                    # Same downstream predictor and same selected runs must be
                    # numerically identical in Random->predictor and
                    # Random->transfer, not shifted by arbitrary stage seeds.
                    seed=(ms_seed('native-fit',rep,fold,k,p,learner)
                          if stage in ('native','hybrid_ablation') else
                          ms_seed('downstream-fit',rep,fold,k,p,learner))
                    try:
                        if learner in MS_LEARNERS:
                            pred=ms_predict(learner,selected,pool,test_x,test_groups,p,seed,
                                deep_epochs=c.deep_epochs,
                                equal_run_weight=(stage=='density' and p=='all'))
                        else:
                            pred=leather_native_predict(learner,selected,pool,test_x,test_groups,p,seed,
                                                   deep_epochs=c.deep_epochs)
                    except Exception as exc:
                        raise RuntimeError(f'{stage} rep={rep} fold={fold} strategy={strategy} '
                                           f'learner={learner} N={k} T={p}') from exc
                    result=ms_metrics(test_y,pred,test_groups)
                    outputs.append(ms_score_row(rep,fold,stage,strategy,learner,k,result,p))
                    if ms_archive_prediction_case(c,stage,strategy,learner,k,p):
                        original_indices=np.flatnonzero(test)
                        for jj,rowid in enumerate(original_indices):
                            predictions.append(dict(repeat=rep,fold=fold,stage=stage,
                                  strategy=strategy,predictor=learner,n_runs=k,
                                  n_timepoints=str(p),run_id=int(rid[rowid]),
                                  time=float(d.Time.iloc[rowid]),
                                  **{f'y_{g}':float(test_y[jj,t]) for t,g in enumerate(GASES)},
                                  **{f'pred_{g}':float(pred[jj,t]) for t,g in enumerate(GASES)}))
    return outputs,paths,predictions


def leather_feature_ranking(first, pool, column_names, seed, points):
    """GroupKFold drop-column R2 using ONLY the observed initial runs.

    Never fits feature selection to full outer-training candidate labels;
    without this firewall, an offline feature filter leaks information about
    experiments that the active learner has not yet selected.
    """
    initial=list(map(int,first))
    xx,yy,groups=ms_training(pool,initial,points)
    splits=list(_MSGroupKFold(n_splits=3).split(xx,yy,groups))
    result=[]
    for subset in [LEATHER_FEATURES,*[(f,) for f in LEATHER_FEATURES]]:
        # First case = all features; following cases = drop a single feature.
        keep=(LEATHER_FEATURES if len(subset)>1 else tuple(f for f in LEATHER_FEATURES if f!=subset[0]))
        ytrue=[];yhat=[];gid=[]
        for fold,(train,test) in enumerate(splits):
            cols=np.array([j for j,s in enumerate(column_names) if s=='Time' or any(
                s==q or s.startswith(q+'=') for q in keep)],int)
            mdl=ms_estimator('ET',ms_seed('drop',seed,fold))
            mdl.fit(xx[train][:,cols],yy[train])
            pred=np.clip(mdl.predict(xx[test][:,cols]),0.,100.)
            ytrue.append(yy[test]);yhat.append(pred);gid.append(groups[test])
        met=ms_metrics(np.concatenate(ytrue),np.concatenate(yhat),np.concatenate(gid))
        result.append((('Full' if len(subset)>1 else subset[0]),met['r2_macro'],
                       {g:met['r2_'+g] for g in GASES}))
    full=result[0][1]
    ranks={name:float(full-value) for name,value,_ in result[1:]}
    ordered=tuple(sorted(LEATHER_FEATURES,key=lambda x:(-ranks[x],x)))
    lines=[]
    for rank,feature in enumerate(ordered,1):
        without=next(r for r in result[1:] if r[0]==feature)
        lines.append(dict(feature=feature,rank=rank,drop_delta_r2=ranks[feature],
                          full_cv_macro_r2=full,without_cv_macro_r2=without[1],
                          **{'drop_delta_'+g:result[0][2][g]-without[2][g] for g in GASES},
                          ranking_data='observed initial runs ONLY',
                          n_initial_runs=len(initial)))
    return ordered,lines


def leather_feature_fold(rep,fold,tr,te,d,settings,c):
    x,y,run,pool,test,columns=ms_fold_context(d,settings,tr,te)
    xv=x[test];yt=y[test];gt=run[test]
    ids=np.asarray(sorted(tr),int)
    # One shared, genuinely observed initial prefix across ALL feature ablations.
    rng=np.random.default_rng(ms_seed('init',*ids))
    init=ids[rng.choice(len(ids),size=c.feature_init,replace=False)]
    rank,rankrows=leather_feature_ranking(init,pool,columns,
                                     ms_seed('rank',rep,fold),c.points_per_run)
    for row in rankrows:row.update(repeat=rep,fold=fold)
    budgets=[b for b in c.feature_budgets if c.feature_init<=b<=c.max_runs]
    if c.mode=='smoke':budgets=[c.feature_init+1,c.max_runs]
    outputs=[];paths=[]
    for method in ('Random','K-center','iGS','EMCM'):
        selected_orders={}
        for nfeature in LEATHER_FEATURE_LEVELS:
            policies=('full',) if nfeature==6 else (
                ('predictor_only',) if method=='Random' else
                ('selector_only','predictor_only','both'))
            kept=tuple(rank[:nfeature])
            for policy in policies:
                select_keep=kept if policy in ('both','selector_only') else LEATHER_FEATURES
                pred_keep=kept if policy in ('both','predictor_only') else LEATHER_FEATURES
                # Predictor-only must NOT use the reduced-input selection path.
                cache_key=tuple(select_keep)
                if cache_key not in selected_orders:
                    selected_orders[cache_key]=leather_select_path(
                        method,ids,settings,pool,c,features=select_keep,
                        initial=init,initial_n=c.feature_init)
                chosen=selected_orders[cache_key]
                label=f'{method}|S{len(select_keep)}|P{len(pred_keep)}'
                for step,r in enumerate(chosen,1):
                    paths.append(dict(repeat=rep,fold=fold,stage='feature',
                           strategy=label,step=step,selected_run=int(r),
                           initial=step<=c.feature_init,
                           n_candidate_runs=len(tr),heldout_runs=';'.join(map(str,te)),
                           feature_rank=';'.join(rank),
                           selector_features=';'.join(select_keep),
                           predictor_features=';'.join(pred_keep)))
                for n in budgets:
                    ids_select=chosen[:n]
                    pred=leather_predict_with_features('ET',ids_select,pool,xv,gt,
                          c.points_per_run,ms_seed('feature-fit',rep,fold,method,n),
                          columns,pred_keep,c.deep_epochs)
                    metrics=ms_metrics(yt,pred,gt)
                    row=ms_score_row(rep,fold,'feature',label,'ET',n,metrics,c.points_per_run)
                    row.update(selection_strategy=method,n_feature_requested=nfeature,
                        feature_policy=policy,n_selector_features=len(select_keep),
                        n_predictor_features=len(pred_keep),
                        selected_features=';'.join(kept),
                        feature_rank=';'.join(rank))
                    outputs.append(row)
    return outputs,paths,rankrows


def leather_feature_stage(d,s,c,folder,resume=False):
    root=folder/'raw';root.mkdir(parents=True,exist_ok=True)
    cp=root/'fold_checkpoints'/'feature';cp.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for rep,fold,tr,te in ms_outer_splits(d,c):
        if rep>=c.feature_repeats:continue
        stem=f'repeat_{rep:02d}_fold_{fold}'
        dest=[cp/(stem+'_'+tag+'.csv') for tag in ('scores','selection','importance')]
        def valid(paths=dest):
            if not all(p.is_file() and p.stat().st_size>0 for p in paths):return False
            try:
                v=pd.read_csv(paths[0]);z=pd.read_csv(paths[1]);w=pd.read_csv(paths[2])
                budget=[b for b in c.feature_budgets if c.feature_init<=b<=c.max_runs]
                if c.mode=='smoke':budget=[c.feature_init+1,c.max_runs]
                # Random: 1 full+4 predictor-only; other 3 strategies: 1 full+4*3.
                configs=5+3*13
                if len(v)!=configs*len(budget) or len(z)!=configs*c.max_runs or len(w)!=6:
                    return False
                if v[['strategy','n_runs']].duplicated().any():return False
                if z[['strategy','step']].duplicated().any():return False
                if set(v.n_runs)!=set(budget):return False
                if set(z.step)!=set(range(1,c.max_runs+1)):return False
                return True
            except (OSError,ValueError,KeyError,TypeError,pd.errors.ParserError,
                    pd.errors.EmptyDataError):return False

        if resume and valid():continue
        jobs.append((rep,fold,tr,te,dest))
    def one(arg):
        rep,fold,tr,te,dest=arg
        scores,selected,ranks=leather_feature_fold(rep,fold,tr,te,d,s,c)
        for rows,p in zip((scores,selected,ranks),dest):
            tmp=p.with_name(p.name+'.part')
            pd.DataFrame(rows).to_csv(tmp,index=False,encoding='utf-8-sig')
            tmp.replace(p)
        return rep,fold
    if jobs:
        from joblib import Parallel,delayed
        Parallel(n_jobs=c.processes,backend='loky',verbose=0,
                 pre_dispatch='n_jobs')(delayed(one)(j) for j in jobs)
    for tag,name in [('scores','feature_scores.csv'),('selection','feature_selection.csv'),
                     ('importance','feature_importance.csv')]:
        files=sorted(cp.glob('*_'+tag+'.csv'))
        expected=(c.feature_repeats if c.folds==1 else c.feature_repeats*5)
        if len(files)!=expected:raise RuntimeError(f'Feature phase incomplete: {tag}, {len(files)}/{expected}')
        pd.concat([pd.read_csv(p) for p in files],ignore_index=True).to_csv(
               root/name,index=False,encoding='utf-8-sig')


def leather_repeat_oof(scores,c,required_repeats=None):
    if scores.empty:raise RuntimeError('Empty stage scores')
    repeats=required_repeats or c.repeats
    oof=ms_repeat_oof(scores,c)
    keys=['stage','strategy','predictor','n_runs','n_timepoints']
    if (oof.groupby(keys,dropna=False).repeat.nunique()!=repeats).any():
        raise AssertionError('Incomplete paired repeat in OOF phase')
    return oof


def leather_bootstrap_mean(x,c,seed):
    v=np.asarray(x,float);v=v[np.isfinite(v)]
    if len(v)<1:return np.nan,np.nan,np.nan,np.nan
    if len(v)==1:return float(v[0]),np.nan,np.nan,np.nan
    rng=np.random.default_rng(seed)
    b=v[rng.integers(0,len(v),(c.bootstrap,len(v)))].mean(axis=1)
    return float(v.mean()),float(np.quantile(b,.025)),float(np.quantile(b,.975)),float(v.std(ddof=1))


def leather_native_paired(oof,c):
    # Crucial: control is Random fitted with the SAME native regressor as AL.
    rand=oof[oof.strategy=='Random'].set_index(['repeat','n_runs','predictor'])
    pairs=[]
    for _,q in oof[oof.strategy!='Random'].iterrows():
        key=(q['repeat'],q.n_runs,q.predictor)
        if key not in rand.index:raise AssertionError('Native pair missing random '+str(key))
        base=rand.loc[key]
        pairs.append(dict(repeat=int(q['repeat']),strategy=q.strategy,
             predictor=q.predictor,n_runs=int(q.n_runs),
             delta_macro=float(q.r2_macro-base.r2_macro),
             **{'delta_'+g:float(q['r2_'+g]-base['r2_'+g]) for g in GASES}))
    return pd.DataFrame(pairs)


def leather_transfer_paired(oof,c, targets=None):
    targets = tuple(GASES if targets is None else targets)
    base=oof[oof.strategy=='Random'].set_index(['repeat','n_runs','predictor'])
    pairs=[]
    for _,q in oof[oof.strategy!='Random'].iterrows():
        key=(q['repeat'],q.n_runs,q.predictor)
        if key not in base.index:raise AssertionError('Missing matched Random downstream predictor '+str(key))
        b=base.loc[key]
        pairs.append(dict(repeat=int(q['repeat']),strategy=q.strategy,
             predictor=q.predictor,n_runs=int(q.n_runs),
             delta_macro=float(q.r2_macro-b.r2_macro),
             **{'delta_'+g:float(q['r2_'+g]-b['r2_'+g]) for g in targets}))
    return pd.DataFrame(pairs)


def leather_auc_pair_test(paired,c,stage):
    """Paired AULC across complete regroupings; intervals and p are EXPLORATORY.

    Repeating the same 59 runs does NOT produce independent experimental
    replicates. The 16 re-splits share outcomes, so no formal population
    significance is claimed even when the exploratory Holm value is small.
    """
    individual=[];stats=[]
    for (strategy,predictor),d in paired.groupby(['strategy','predictor']):
        by=[]
        for rep,part in d.groupby('repeat'):
            part=part.sort_values('n_runs')
            xs=part.n_runs.to_numpy(float);ys=part.delta_macro.to_numpy(float)
            if len(xs)<2:continue
            if not np.isfinite(ys).all():raise RuntimeError('Nonfinite paired AULC trajectory')
            area=float(np.trapezoid(ys,xs)/(xs[-1]-xs[0])) if hasattr(np,'trapezoid') else float(np.trapz(ys,xs)/(xs[-1]-xs[0]))
            by.append(area)
            individual.append(dict(stage=stage,strategy=strategy,predictor=predictor,
                repeat=int(rep),delta_aulc=area,k_min=int(xs[0]),k_max=int(xs[-1])))
        mean,lo,hi,sd=leather_bootstrap_mean(by,c,ms_seed('paired-area',stage,strategy,predictor))
        vv=np.asarray(by,float)
        pv=(float(_ms_wilcoxon(vv).pvalue) if len(vv)>=6 and np.any(vv!=0) else np.nan)
        stats.append(dict(stage=stage,strategy=strategy,predictor=predictor,
             delta_aulc_mean=mean,ci95_lo=lo,ci95_hi=hi,sd_repeat=sd,
             win_fraction=float((vv>0).mean()),p_repartition_exploratory=pv,
             n_repeats=len(vv),k_min=int(min(d.n_runs)),k_max=int(max(d.n_runs)),
             interpretation='DESCRIPTIVE repeated re-splits of one dataset; not independent trials'))
    stat=pd.DataFrame(stats)
    if stat.empty:return pd.DataFrame(individual),stat
    stat['p_holm_repartition_exploratory']=np.nan
    good=stat.index[stat.p_repartition_exploratory.notna()]
    if len(good):
        pv=stat.loc[good,'p_repartition_exploratory'].to_numpy(float)
        order=np.argsort(pv)
        adj=np.maximum.accumulate(np.minimum(1.,pv[order]*(len(pv)-np.arange(len(pv)))))
        tmp=np.empty(len(pv));tmp[order]=adj
        stat.loc[good,'p_holm_repartition_exploratory']=tmp
    stat['descriptive_ci_excludes_zero']=(stat.ci95_lo>0)|(stat.ci95_hi<0)
    return pd.DataFrame(individual),stat


def leather_curve_breakpoints(oof):
    """Compare no-knot linear vs continuous two-slope fit with conservative BIC.

    The knot location is estimated from the data and counted as an additional
    fitted parameter. We report a candidate only if the segmented model's
    BIC is smaller and the after-slope is lower than the before-slope.
    An observed change in slope is NOT an online stopping or saturation rule.
    """
    rows=[]
    for (stage,method,predictor,repeat),part in oof.groupby(
            ['stage','strategy','predictor','repeat']):
        q=part.sort_values('n_runs')
        x=q.n_runs.to_numpy(float);y=q.r2_macro.to_numpy(float)
        if len(x)<10 or not np.isfinite(y).all():continue
        if len(np.unique(x))!=len(x):raise AssertionError('Duplicate curve budgets')
        n=len(x)
        baseline=np.column_stack([np.ones(n),x])
        beta_linear=np.linalg.lstsq(baseline,y,rcond=None)[0]
        rss_linear=max(float(np.sum((y-baseline@beta_linear)**2)),1e-14)
        bic_linear=n*np.log(rss_linear/n)+2*np.log(n)
        best=None
        for knot in x[4:-4]:
            a=np.column_stack([np.ones(n),x,np.maximum(0.,x-knot)])
            beta=np.linalg.lstsq(a,y,rcond=None)[0]
            loss=float(np.sum((y-a@beta)**2))
            if best is None or loss<best[0]:best=(loss,knot,beta)
        loss,knot,beta=best
        before=float(beta[1]);after=float(beta[1]+beta[2])
        bic_piecewise=n*np.log(max(loss,1.e-14)/n)+4*np.log(n)
        evidence=(bic_piecewise<bic_linear) and (after<before)
        rows.append(dict(stage=stage,strategy=method,predictor=predictor,repeat=repeat,
               candidate_knot=int(knot),reported_knot=(int(knot) if evidence else np.nan),
               slope_pre=before,slope_post=after,
               linear_slope=float(beta_linear[1]),
               bic_linear=float(bic_linear),bic_segmented=float(bic_piecewise),
               delta_bic_segmented_minus_linear=float(bic_piecewise-bic_linear),
               selected_segmented=bool(evidence),
               observed_gain=float(y[-1]-y[0]),residual_sse=loss,
               unsupported_plateau=bool(not evidence),
               warning='BIC-preferred slope transition only; not plateau, minimum data or stopping rule'))
    if not rows:return pd.DataFrame(columns=['stage','strategy','predictor','repeat',
            'candidate_knot','reported_knot','slope_pre','slope_post',
            'bic_linear','bic_segmented','selected_segmented','observed_gain',
            'residual_sse','unsupported_plateau','warning'])
    return pd.DataFrame(rows)


def leather_feature_deltas(oof,c):
    if oof.empty:return pd.DataFrame()
    rows=[]
    for (rep,strat,nt),sub in oof.assign(
         base_strategy=lambda x:x.strategy.str.split('|',regex=False).str[0]).groupby(
             ['repeat','base_strategy','n_runs']):
        baseline=f'{strat}|S6|P6'
        ref=sub[sub.strategy==baseline]
        if len(ref)!=1:raise AssertionError('Missing feature full-input matched baseline '+str((rep,strat,nt)))
        rr=float(ref.r2_macro.iloc[0])
        for _,q in sub.iterrows():
            x=q.strategy.split('|')
            rows.append(dict(repeat=int(rep),base_strategy=strat,n_runs=int(nt),
              feature_config=q.strategy,
              selector_features=int(x[1][1:]),predictor_features=int(x[2][1:]),
              delta_macro=float(q.r2_macro-rr),score=float(q.r2_macro)))
    return pd.DataFrame(rows)


def leather_hybrid_ablation_paired(oof,random_oof):
    # All component variants share the same initial set, fold, Committee seeds,
    # downstream Committee predictor and run budgets. Both references are paired.
    full=oof[oof.strategy=='Hybrid-U+C+D'].set_index(['repeat','predictor','n_runs'])
    rand=random_oof[(random_oof.strategy=='Random') &
                    (random_oof.predictor=='Committee')].set_index(['repeat','predictor','n_runs'])
    rows=[]
    for _,q in oof.iterrows():
        key=(q['repeat'],q.predictor,q.n_runs)
        if key not in full.index:raise AssertionError('Missing full-Hybrid ablation reference '+str(key))
        if key not in rand.index:raise AssertionError('Missing Random+Committee ablation reference '+str(key))
        b=full.loc[key];r=rand.loc[key]
        rows.append(dict(repeat=int(q['repeat']),strategy=q.strategy,
            predictor=q.predictor,n_runs=int(q.n_runs),
            delta_macro=float(q.r2_macro-b.r2_macro),
            delta_macro_vs_random=float(q.r2_macro-r.r2_macro),
            **{'delta_'+g:float(q['r2_'+g]-b['r2_'+g]) for g in GASES},
            **{'delta_random_'+g:float(q['r2_'+g]-r['r2_'+g]) for g in GASES}))
    return pd.DataFrame(rows)


def leather_summary(folder,c):
    table=folder/'tables';table.mkdir(exist_ok=True,parents=True)
    def write(name,rows):
        pd.DataFrame(rows).to_csv(table/(name+'.csv'),index=False,encoding='utf-8-sig')
    all_oof={}
    for stage in LEATHER_CORE_STAGES:
        path=folder/'raw'/(stage+'_scores.csv')
        if not path.is_file():raise RuntimeError('Missing mandatory score stage '+stage)
        oof=leather_repeat_oof(pd.read_csv(path),c)
        all_oof[stage]=oof
        write('oof_'+stage,oof)
        write('curve_'+stage,ms_curve_stats(oof,c))
    ablation_path=folder/'raw'/'hybrid_ablation_scores.csv'
    if not ablation_path.is_file():raise RuntimeError('Missing required Hybrid component-ablation stage')
    ablation=leather_repeat_oof(pd.read_csv(ablation_path),c)
    # The full U+C+D arm must reproduce the primary Hybrid+Committee results
    # exactly; otherwise the ablation and native-pairing protocols have drifted.
    # Native Hybrid is scored on the dense run grid. The ablation stage uses
    # the predeclared anchor budgets only, so equality is required there.
    keys=['repeat','predictor','n_runs','n_timepoints']
    cols=['r2_macro',*('r2_'+g for g in GASES)]
    full_ab=ablation[ablation.strategy=='Hybrid-U+C+D'].set_index(keys).sort_index()
    full_native=all_oof['native'][(all_oof['native'].strategy=='Hybrid') &
                                  (all_oof['native'].predictor=='Committee')].set_index(keys).sort_index()
    if full_ab.index.duplicated().any() or not full_ab.index.isin(full_native.index).all() or not np.allclose(
            full_ab[cols].to_numpy(float),full_native.loc[full_ab.index,cols].to_numpy(float),
            rtol=0,atol=1e-11):
        raise AssertionError('Full U+C+D ablation does not reproduce Hybrid+Committee')
    all_oof['hybrid_ablation']=ablation
    write('oof_hybrid_ablation',ablation)
    write('curve_hybrid_ablation',ms_curve_stats(ablation,c))
    paired_ablation=leather_hybrid_ablation_paired(ablation,all_oof['native'])
    write('paired_hybrid_ablation',paired_ablation)
    auc_ablation,stats_ablation=leather_auc_pair_test(paired_ablation,c,'hybrid_ablation')
    write('paired_aulc_hybrid_ablation',auc_ablation)
    write('inference_hybrid_ablation',stats_ablation)
    random_pairs=paired_ablation.rename(columns={'delta_macro':'delta_macro_vs_full'}).copy()
    random_pairs['delta_macro']=random_pairs['delta_macro_vs_random']
    auc_random,stats_random=leather_auc_pair_test(random_pairs,c,'hybrid_ablation_vs_random')
    write('paired_aulc_hybrid_ablation_vs_random',auc_random)
    write('inference_hybrid_ablation_vs_random',stats_random)
    if not (folder/'raw'/'feature_scores.csv').is_file():
        raise RuntimeError('Missing required feature ablation: run --stage feature')
    f=leather_repeat_oof(pd.read_csv(folder/'raw'/'feature_scores.csv'),c,c.feature_repeats)
    all_oof['feature']=f
    write('oof_feature',f)
    write('curve_feature',ms_curve_stats(f,c))
    write('feature_per_repeat_deltas',leather_feature_deltas(f,c))
    raw_ranks=pd.read_csv(folder/'raw'/'feature_importance.csv')
    write('feature_drop_importance',raw_ranks)
    # Feature rank stability is computed from 59-run dataset repartitions;
    # complete repeat is the uncertainty unit, not each correlated fold.
    stability=[]
    for feat,sub in raw_ranks.groupby('feature'):
        rep=sub.groupby('repeat').agg(
            mean_rank=('rank','mean'),
            mean_drop_r2=('drop_delta_r2','mean'),
            fraction_top2=('rank',lambda x:float(np.mean(x<=2))),
            fraction_top3=('rank',lambda x:float(np.mean(x<=3))))
        center,lo,hi,sd=leather_bootstrap_mean(rep.mean_drop_r2.to_numpy(float),c,
                                          ms_seed('feature_rank_stability',feat))
        stability.append(dict(feature=feat,mean_rank=float(rep.mean_rank.mean()),
            sd_rank_across_repartitions=float(rep.mean_rank.std(ddof=1)),
            proportion_top2=float(sub['rank'].le(2).mean()),
            proportion_top3=float(sub['rank'].le(3).mean()),
            mean_drop_delta_r2=center,ci95_lo=lo,ci95_hi=hi,
            n_repartitions=len(rep),
            interpretation='DESCRIPTIVE ranking stability of repeated splits; not causal importance'))
    write('feature_rank_stability',stability)
    for stage in ('native','transfer'):
        p=(leather_native_paired(all_oof[stage],c) if stage=='native' else
           leather_transfer_paired(all_oof[stage],c))
        write('paired_'+stage,p)
        ind,stats=leather_auc_pair_test(p,c,stage)
        write('paired_aulc_'+stage,ind)
        write('inference_'+stage,stats)
    curves=pd.concat([all_oof[s] for s in ('predictor','native','transfer')],ignore_index=True)
    write('learning_curve_breakpoint_per_repeat',leather_curve_breakpoints(curves))
    # Fidelity: raw 3748 measurements, 3745 unique run-times, ONE device.
    (folder/'PAPER_CLAIM_CHECKLIST.txt').write_text(
        'LEATHER METHODS AND LIMITATIONS\n'
        '1. One gasifier, 59 reconstructed run-sequences; never claim 59 independent reactors.\n'
        '2. 5-fold complete-run OOF; each test run equal weight. Repartitions share observations.\n'
        '3. Random->9 predictors; AL selector->acquisition-associated predictor family; AL selector->9 predictors.\n'
        '4. All strategies share the same six-run initial set per outer fold. Each acquisition-associated predictor is paired against Random using the SAME predictor family.\n'
        '5. GP posterior variance with fixed covariance hyperparameters is label-independent design.\n'
        '6. QBC, bootstrap RF variance, EMCM and iGS use only already queried labels.\n'
        '7. Feature dropout ranks six settings using only observed initial runs; ablations match fitting seeds and retain time.\n'
        '8. Native run-mean selector models and time-resolved predictors solve DIFFERENT tasks and share a family, not parameters.\n'
        '9. No online stopping rule. No R2 pass/fail target. Piecewise knots require BIC preference and remain descriptive.\n'
        '10. Repartition-bootstrap intervals and exploratory Holm values are DESCRIPTIVE: repeated folds are dependent, not new experiments.\n'
        '11. GRU/LSTM use a declared sparse budget grid and fixed epochs; no interpolation.\n'
        '12. All stages are computed from the original workbook.\n'
        '13. All seven non-empty U/C/D subsets are evaluated in a factorial component ablation using the same downstream Committee predictor.\n'
        '14. An equal-weight U+C+D variant tests sensitivity to the primary 0.55/0.30/0.15 weighting.\n'
        '15. Hybrid uses the acquisition-associated Committee predictor in the method-specific pairing; common-ET budget matching is evaluated separately in the crossed-predictor stage.\n',encoding='utf-8')
    return all_oof


LEATHER_PAL={
 'Random':'#5D6870','K-center':'#0072B2','GPR-MaxVar':'#009E73',
 'GPR-ALC':'#8B53A5','RF-Variance':'#D55E00','QBC':'#E69F00',
 'EMCM':'#B04A66','iGS':'#56B4E9','RD-iGS':'#7E6B49','Hybrid':'#1A8A91',
 'ET':'#0072B2','RF':'#009E73','CatBoost':'#CC79A7','XGB':'#E69F00',
 'LGBM':'#D55E00','GBRT':'#9467BD','MLP':'#4C78A8',
 'GRU':'#6D9E2E','LSTM':'#8C564B'}
LEATHER_DASH=['-','--','-.',':',(0,(4,2,1,2)),(0,(2,1)),(0,(6,2)),(0,(1,1)),(0,(3,1,1,1)),(0,(7,1))]


def leather_plot_style():
    ms_plot_style()
    plt.rcParams.update({'axes.titlesize':10,'legend.fontsize':7.2,
        'figure.facecolor':'white','savefig.facecolor':'white',
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7})


def leather_save(fig,folder,name):
    figs=folder/'figures';figs.mkdir(exist_ok=True,parents=True)
    for ext in ('png','svg','pdf'):
        fig.savefig(figs/f'{name}.{ext}',bbox_inches='tight',dpi=320)
    plt.close(fig)


def leather_curve_plot(folder,curve,selector_key,caption,name,models=None,legend_cols=3):
    gaslist=['r2_H2','r2_CO','r2_CO2','r2_CH4','r2_macro']
    fig,axs=plt.subplots(2,3,figsize=(12.2,7.0),sharex=True)
    people=(models or sorted(curve[selector_key].unique()))
    for i,metric in enumerate(gaslist):
        ax=axs.flat[i]
        for j,label in enumerate(people):
            q=curve[(curve.metric==metric)&(curve[selector_key]==label)].sort_values('n_runs')
            if q.empty:continue
            ax.plot(q.n_runs,q['mean'],label=label,lw=1.55,
                    color=LEATHER_PAL.get(label,'#666666'),linestyle=LEATHER_DASH[j%len(LEATHER_DASH)])
            if q.ci95_lo.notna().all():
                ax.fill_between(q.n_runs,q.ci95_lo,q.ci95_hi,
                       alpha=.07,color=LEATHER_PAL.get(label,'#666666'),linewidth=0)
        ax.set_title(['(a) H₂','(b) CO','(c) CO₂','(d) CH₄','(e) Four-target mean'][i],
                     loc='left',fontweight='semibold')
        ax.set_xlabel('Acquired operating-condition sequences')
        if i in (0,3):ax.set_ylabel('Group-balanced held-out R²')
        ax.grid(alpha=.10,lw=.6)
        ax.axhline(0,color='#888888',lw=.5)
    ax=axs.flat[5];ax.axis('off')
    leg=[]
    for i,label in enumerate(people):
        leg.append(plt.Line2D([0],[0],color=LEATHER_PAL.get(label,'#666666'),
                   ls=LEATHER_DASH[i%len(LEATHER_DASH)],lw=2,label=label))
    ax.legend(handles=leg,loc='center',frameon=False,ncol=legend_cols,fontsize=8.2,
              title='Compared methods',title_fontsize=9)
    fig.suptitle(caption,fontsize=12.5,fontweight='semibold',y=.992)
    fig.subplots_adjust(left=.075,right=.99,top=.93,bottom=.075,hspace=.32,wspace=.25)
    leather_save(fig,folder,name)


def leather_plot_native_gain(folder,c):
    paired=pd.read_csv(folder/'tables'/'paired_native.csv')
    methods=[v for v in LEATHER_NATIVE if v in set(paired.strategy)]
    fig,ax=plt.subplots(figsize=(10.6,5.1))
    plot_source=[]
    for j,method in enumerate(methods):
        a=paired[(paired.strategy==method)&(paired.predictor==LEATHER_NATIVE[method])]
        plot=[]
        for budget,sub in a.groupby('n_runs'):
            mean,lo,hi,sd=leather_bootstrap_mean(sub.delta_macro,c,
                  ms_seed('native-curve',method,budget))
            plot.append((int(budget),mean,lo,hi))
            plot_source.append(dict(strategy=method,n_runs=int(budget),mean_delta_r2=mean,ci95_lo=lo,ci95_hi=hi,bootstrap_unit='complete_repartition'))
        plot=np.asarray(sorted(plot),float)
        ax.plot(plot[:,0],plot[:,1],lw=1.75,
                color=LEATHER_PAL[method],linestyle=LEATHER_DASH[j%len(LEATHER_DASH)],
                label=f'{method} → {LEATHER_NATIVE[method]}')
        if np.isfinite(plot[:,2:]).all():
            ax.fill_between(plot[:,0],plot[:,2],plot[:,3],
                           color=LEATHER_PAL[method],alpha=.065,lw=0.)
    ax.axhline(0,color='#555555',ls='--',lw=.9)
    ax.set(xlabel='Acquired operating-condition sequences',
           ylabel='Paired ΔR² versus Random + same predictor family',
           title='Active sampling with acquisition-associated predictors')
    ax.grid(alpha=.12)
    ax.legend(ncol=2,loc='best',fontsize=8,frameon=False)
    fig.tight_layout()
    leather_save(fig,folder,'Fig02_Native_active_learning')
    pd.DataFrame(plot_source).to_csv(folder/'tables'/'plot_native_delta_curve.csv',index=False,encoding='utf-8-sig')


def leather_plot_transfer_heat(folder):
    stats=pd.read_csv(folder/'tables'/'inference_transfer.csv')
    labels=[s for s in MS_STRATEGIES if s!='Random']
    vals=stats.pivot(index='strategy',columns='predictor',values='delta_aulc_mean').reindex(
                      index=labels,columns=MS_LEARNERS)
    vmax=max(.01,float(np.nanmax(np.abs(vals.to_numpy(float)))))
    fig,ax=plt.subplots(figsize=(13.3,5.0))
    im=ax.imshow(vals,cmap='RdBu',vmin=-vmax,vmax=vmax,aspect='auto')
    ax.set_xticks(range(len(MS_LEARNERS)),MS_LEARNERS,rotation=25,ha='right')
    ax.set_yticks(range(len(labels)),labels)
    stats=stats.set_index(['strategy','predictor'])
    for i,s in enumerate(labels):
        for j,p in enumerate(MS_LEARNERS):
            if (s,p) not in stats.index:continue
            v=float(vals.loc[s,p]);r=stats.loc[(s,p)]
            ax.text(j,i,f'{v:+.3f}',
                    ha='center',va='center',fontsize=7.4,
                    color='white' if abs(v)>vmax*.65 else '#19252C')
    fig.colorbar(im,ax=ax,pad=.02,shrink=.8,label='Paired ΔAULC vs Random (same predictor)')
    ax.set_title('Cross-predictor transfer of active experimental design',loc='left',fontweight='semibold')
    fig.text(.08,.025,'Values are paired average ΔAULC; interval/p-value diagnostics describe repartitions of one reactor dataset.',
             fontsize=8,color='#586470')
    fig.tight_layout(rect=(0,.05,1,1))
    leather_save(fig,folder,'Fig04_AL_transfer_matrix')


def leather_plot_feature(folder,c):
    df=pd.read_csv(folder/'tables'/'feature_per_repeat_deltas.csv')
    mods=[('K-center','selector_only'),('K-center','both'),
          ('iGS','selector_only'),('iGS','both'),('EMCM','selector_only'),('EMCM','both')]
    fig,ax=plt.subplots(figsize=(9.6,5.25))
    plot_source=[]
    for j,(method,mode) in enumerate(mods):
        sub=df[(df.base_strategy==method)&(
                  ((df.predictor_features==6)&(df.selector_features<6)) if mode=='selector_only'
                  else ((df.predictor_features==df.selector_features)&(df.predictor_features<6)))]
        if sub.empty:continue
        vals=[]
        # First average budgets WITHIN a repeated 5-fold evaluation.
        for nfeature,dd in sub.groupby('selector_features'):
            repeat_means=dd.groupby('repeat').delta_macro.mean().to_numpy(float)
            mean,lo,hi,_=leather_bootstrap_mean(repeat_means,c,
                        ms_seed('feature-curve',method,mode,nfeature))
            vals.append((int(nfeature),mean,lo,hi))
            plot_source.append(dict(strategy=method,policy=mode,n_features=int(nfeature),mean_delta_r2=mean,ci95_lo=lo,ci95_hi=hi,bootstrap_unit='complete_repartition'))
        z=np.asarray(sorted(vals),float)
        ax.plot(z[:,0],z[:,1],marker='o',ms=3,lw=1.8,
                color=LEATHER_PAL[method],linestyle='-' if mode=='selector_only' else '--',
                label=f'{method}: {mode}')
        if np.isfinite(z[:,2:]).all():
            ax.fill_between(z[:,0],z[:,2],z[:,3],color=LEATHER_PAL[method],alpha=.08)
    ax.axhline(0,color='#555555',ls='--',lw=.8)
    ax.set(xlabel='Operating-condition features retained',
           ylabel='Paired ΔR² vs full six-feature configuration',
           title='Feature count × acquisition/predictor ablation')
    ax.set_xticks(sorted(LEATHER_FEATURE_LEVELS));ax.grid(alpha=.13)
    ax.legend(fontsize=7.8,ncol=2,frameon=False)
    fig.tight_layout()
    leather_save(fig,folder,'Fig05_Feature_count_effect')
    pd.DataFrame(plot_source).to_csv(folder/'tables'/'plot_feature_delta_curve.csv',index=False,encoding='utf-8-sig')


def leather_plot_feature_budget_surface(folder):
    a=pd.read_csv(folder/'tables'/'oof_feature.csv')
    methods=('K-center','iGS','EMCM')
    fig,axs=plt.subplots(2,3,figsize=(13.2,7.1),sharex=True,sharey=True)
    # The panels expose how increasing/decreasing the input dimension changes
    # the whole learning trajectory; the heatmap is not a fabricated fit.
    scenarios=('selector_only','both')
    vmin=min(0.,float(a.r2_macro.min()))
    vmax=float(a.r2_macro.max())
    im=None
    for j,method in enumerate(methods):
        for i,scenario in enumerate(scenarios):
            ax=axs[i,j]
            sub=a[a.strategy.str.startswith(method+'|')].copy()
            if scenario=='selector_only':
                sub=sub[(sub.strategy.str.contains(r'\|P6$'))&(sub.strategy!='%s|S6|P6'%method)]
            else:
                sub=sub[(sub.strategy.str.extract(r'\|S(\d+)\|P(\d+)')[0] ==
                         sub.strategy.str.extract(r'\|S(\d+)\|P(\d+)')[1])]
            # Add F6 benchmark as the common full-feature reference in both rows.
            baseline=a[a.strategy==f'{method}|S6|P6']
            sub=pd.concat([sub,baseline],ignore_index=True)
            sub['nsel']=sub.strategy.str.extract(r'\|S(\d+)\|').astype(int)
            matrix=sub.groupby(['nsel','n_runs']).r2_macro.mean().unstack('n_runs').reindex(
                        index=sorted(LEATHER_FEATURE_LEVELS))
            im=ax.imshow(matrix,cmap='viridis',origin='lower',aspect='auto',
                         interpolation='none',vmin=vmin,vmax=vmax)
            ax.set_yticks(range(len(matrix.index)),matrix.index)
            vals=list(matrix.columns)
            ticks=[k for k in range(len(vals)) if k%2==0 or k==len(vals)-1]
            ax.set_xticks(ticks,[str(vals[k]) for k in ticks])
            ax.set_title(f'{method} / {scenario}',fontsize=10)
            if j==0:ax.set_ylabel('Number of selected setting features')
            if i==1:ax.set_xlabel('Acquired run budget')
    fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.78,pad=.014,label='Macro R²')
    fig.suptitle('Feature dimension and experimental run budget (selected-only feature ranks)',
                 fontsize=12.2,y=.995)
    fig.subplots_adjust(left=.065,right=.87,top=.93,bottom=.09,wspace=.18,hspace=.32)
    leather_save(fig,folder,'Fig05b_Feature_budget_surfaces')


def leather_plot_density(folder):
    curve=pd.read_csv(folder/'tables'/'curve_density.csv')
    a=curve[curve.metric=='r2_macro']
    fig,axs=plt.subplots(1,2,figsize=(11,4.4),sharey=True)
    for ax,method in zip(axs,('Random','K-center')):
        part=a[a.strategy==method]
        for j,n in enumerate(sorted(part.n_runs.unique())):
            sub=part[part.n_runs==n].copy()
            order={'4':0,'6':1,'8':2,'12':3,'24':4,'all':5}
            sub['xx']=sub.n_timepoints.map(order)
            sub=sub.sort_values('xx')
            color=plt.get_cmap('tab10')(j%10)
            ax.plot(sub.xx,sub['mean'],marker='o',lw=1.6,label=f'N={n}',color=color)
            valid=sub[['ci95_lo','ci95_hi']].notna().all(axis=1)
            if valid.all():
                ax.fill_between(sub.xx.to_numpy(float),sub.ci95_lo.to_numpy(float),
                     sub.ci95_hi.to_numpy(float),color=color,alpha=.12,lw=0)
        ax.set_xticks(range(6),['4','6','8','12','24','all'])
        ax.set_title(method);ax.set_xlabel('Time measurements per run')
        ax.grid(alpha=.13)
    axs[0].set_ylabel('Group-balanced held-out macro R²')
    axs[1].legend(frameon=False,fontsize=8)
    fig.suptitle('Run coverage and temporal sampling density are different budgets',fontsize=12)
    fig.tight_layout()
    leather_save(fig,folder,'Fig06_Time_density')


def leather_plot_breakpoints(folder):
    df=pd.read_csv(folder/'tables'/'learning_curve_breakpoint_per_repeat.csv')
    df=df[(df.stage=='predictor')&(df.strategy=='Random')]
    fig,ax=plt.subplots(figsize=(10,4.7))
    if df.empty:
        ax.text(.5,.5,'At least 10 sequential budgets are required to assess a slope transition.',
            transform=ax.transAxes,ha='center',va='center',fontsize=10)
        ax.axis('off')
    else:
        names=[m for m in MS_LEARNERS if m in set(df.predictor)]
        shown=[]; values=[]
        for m in names:
            data=df[(df.predictor==m)&df.reported_knot.notna()].reported_knot.to_numpy(float)
            if len(data):shown.append(m);values.append(data)
        if shown:
            import matplotlib
            parts=matplotlib.__version__.split('.')
            kw=('tick_labels' if (int(parts[0]),int(parts[1]))>=(3,9) else 'labels')
            ax.boxplot(values,**{kw:shown},showfliers=True,patch_artist=False)
            ax.set(xlabel='Prediction learner under random acquisition',
                ylabel='BIC-supported slope transition (run count)',
                title='Finite-budget changes in learning-curve slope (descriptive)')
            ax.grid(axis='y',alpha=.12)
            for i,m in enumerate(shown,1):
                ax.text(i,.02,f'n={len(values[i-1])}/{len(df[df.predictor==m])}',
                    ha='center',va='bottom',fontsize=7,transform=ax.get_xaxis_transform())
        else:
            ax.text(.5,.5,'No BIC-supported diminishing-return breakpoint was found.',
                transform=ax.transAxes,ha='center',va='center',fontsize=11)
            ax.axis('off')
    fig.text(.07,.015,'Slope transitions do not establish a minimum data budget, plateau or online stopping rule.',
             color='#586470',fontsize=8)
    fig.tight_layout(rect=(0,.035,1,1))
    leather_save(fig,folder,'Fig07_Observed_breakpoints')


def leather_plot_hybrid_ablation(folder,c):
    curve=pd.read_csv(folder/'tables'/'curve_hybrid_ablation.csv')
    curve=curve[(curve.predictor=='Committee')&(curve.metric=='r2_macro')].copy()
    paired=pd.read_csv(folder/'tables'/'paired_aulc_hybrid_ablation.csv')
    order=list(LEATHER_HYBRID_ABLATIONS)
    labels=['U only','C only','D only','U + C','U + D','C + D','U + C + D','Equal-weight U + C + D']
    colors=['#0072B2','#009E73','#AA4499','#D55E00','#56B4E9','#9467BD','#1A8A91','#777777']
    fig,axs=plt.subplots(1,2,figsize=(12.4,4.9),layout='constrained')
    for name,label,color in zip(order,labels,colors):
        q=curve[curve.strategy==name].sort_values('n_runs')
        if q.empty:continue
        axs[0].plot(q.n_runs,q['mean'],marker='o',ms=3.5,lw=1.7,label=label,color=color)
        axs[0].fill_between(q.n_runs,q.ci95_lo,q.ci95_hi,color=color,alpha=.08,lw=0)
    axs[0].set(xlabel='Acquired operating conditions',ylabel='Group-balanced Macro $R^2$',
               title='(a) Component combinations with Committee predictor')
    axs[0].grid(alpha=.14);axs[0].legend(frameon=False,ncol=2,fontsize=7.8)
    rows=[]
    for name,label,color in zip(order,labels,colors):
        q=paired[paired.strategy==name].sort_values('repeat')
        vals=q.delta_aulc.to_numpy(float)
        mean,lo,hi,sd=leather_bootstrap_mean(vals,c,ms_seed('hybrid-ablation-plot',name))
        rows.append(dict(strategy=name,label=label,mean_delta_aulc=mean,ci95_lo=lo,ci95_hi=hi,n_repeats=len(vals)))
    summary=pd.DataFrame(rows)
    for i,(r,color) in enumerate(zip(summary.itertuples(index=False),colors)):
        axs[1].barh(i,r.mean_delta_aulc,color=color,alpha=.9)
        if np.isfinite(r.ci95_lo) and np.isfinite(r.ci95_hi):
            axs[1].plot([r.ci95_lo,r.ci95_hi],[i,i],color='#202020',lw=1.0)
            axs[1].plot([r.ci95_lo,r.ci95_lo],[i-.08,i+.08],color='#202020',lw=.8)
            axs[1].plot([r.ci95_hi,r.ci95_hi],[i-.08,i+.08],color='#202020',lw=.8)
    axs[1].axvline(0,color='#555555',ls='--',lw=.8)
    axs[1].set_yticks(range(len(summary)),summary.label)
    axs[1].invert_yaxis()
    axs[1].set(xlabel='Paired ΔAULC relative to full U + C + D',title='(b) Contribution of individual components')
    axs[1].grid(axis='x',alpha=.14)
    fig.suptitle('Factorial ablation of the Hybrid acquisition score',fontsize=12,fontweight='semibold')
    leather_save(fig,folder,'Fig09_Hybrid_component_ablation')
    summary.to_csv(folder/'tables'/'plot_hybrid_ablation_summary.csv',index=False,encoding='utf-8-sig')


def leather_excel_sources(folder):
    mapping={
     'Fig01_Random_predictors':['curve_predictor.csv'],
     'Fig02_Native_active_learning':['paired_native.csv','inference_native.csv','plot_native_delta_curve.csv'],
     'Fig03_AL_transfer_learning':['plot_fig03_tight.csv','curve_transfer.csv'],
     'Fig04_AL_transfer_matrix':['inference_transfer.csv'],
     'Fig05_Feature_count_effect':['feature_per_repeat_deltas.csv','feature_drop_importance.csv','feature_rank_stability.csv','plot_feature_delta_curve.csv','plot_feature_delta_curve_complete.csv'],
     'Fig05b_Feature_budget_surfaces':['plot_feature_surface.csv','oof_feature.csv','feature_drop_importance.csv'],
     'Fig06_Time_density':['curve_density.csv'],
     'Fig07_Observed_breakpoints':['learning_curve_breakpoint_per_repeat.csv'],
     'Fig09_Hybrid_component_ablation':['curve_hybrid_ablation.csv','paired_hybrid_ablation.csv',
         'paired_aulc_hybrid_ablation.csv','inference_hybrid_ablation.csv',
         'paired_aulc_hybrid_ablation_vs_random.csv','inference_hybrid_ablation_vs_random.csv',
         'plot_hybrid_ablation_summary.csv']}
    from openpyxl import Workbook
    from openpyxl.styles import Font,PatternFill
    for figure,files in mapping.items():
        book=Workbook();ws=book.active;ws.title='Readme'
        for z in [('Figure',figure),('Scope','Single gasifier, 59 reconstructed sequences'),
                  ('Score','Equal-run-weighted complete 5-fold OOF R2'),
                  ('Error intervals','DESCRIPTIVE repartition bootstrap of the same 59 runs'),
                  ('No stopping','Neither target-R2 pass threshold nor online stopping')]:ws.append(z)
        for p in files:
            table=pd.read_csv(folder/'tables'/p)
            sh=book.create_sheet(p.replace('.csv','')[:31]);sh.append(list(table.columns))
            for row in table.itertuples(index=False,name=None):
                sh.append([(None if pd.isna(v) else (v.item() if isinstance(v,np.generic) else v)) for v in row])
            sh.freeze_panes='A2'
            for cell in sh[1]:
                cell.fill=PatternFill('solid',fgColor='17304F')
                cell.font=Font(bold=True,color='FFFFFF')
            sh.column_dimensions['A'].width=21
        book.save(folder/'figures'/f'{figure}_PlotData.xlsx')


def leather_report(folder,c):
    leather_summary(folder,c)
    leather_plot_style()
    pred=pd.read_csv(folder/'tables'/'curve_predictor.csv')
    leather_curve_plot(folder,pred,'predictor',
        'Random sampling: nine predictors versus acquired run count',
        'Fig01_Random_predictors',models=list(MS_LEARNERS),legend_cols=2)
    leather_plot_native_gain(folder,c)
    transfer=pd.read_csv(folder/'tables'/'curve_transfer.csv')
    report_plot03(folder,transfer)
    leather_plot_transfer_heat(folder)
    leather_plot_feature(folder,c)
    report_plot_feature_curves(folder,pd.read_csv(folder/'tables'/'feature_per_repeat_deltas.csv'),6,c.bootstrap)
    report_plot_feature_surface(folder,pd.read_csv(folder/'tables'/'oof_feature.csv'),6,LEATHER_FEATURE_LEVELS,('K-center','iGS','EMCM'))
    leather_plot_density(folder)
    leather_plot_breakpoints(folder)
    leather_plot_hybrid_ablation(folder,c)
    leather_excel_sources(folder)
    if not len(list((folder/'figures').glob('Fig0[1-7]*.png')))==8:
        raise AssertionError('Expected precisely eight standalone scientific figures')
    return True


def leather_selftest():
    """Synthetic structural tests are NOT research outcomes."""
    import tempfile
    d,s=ms_build_dataset(ms_synthetic_data(nrun=59,n=29,seed=777))
    c=LeatherConfig(mode='smoke',repeats=1,folds=1,min_runs=8,max_runs=10,
       init_runs=6,feature_init=7,feature_repeats=1,
       points_per_run=8,deep_stride=1,deep_epochs=3,
       processes=1,bootstrap=80,anchor_budgets=(8,10),
       density_budgets=(8,10),density_levels=(4,8,'all'),
       feature_budgets=(8,10),store_prediction_rows=False,
       prediction_policy='none')
    leather_validate(c)
    rep,fold,tr,te=ms_outer_splits(d,c)[0]
    x,y,rid,pool,test,cols=ms_fold_context(d,s,tr,te)
    assert len(set(rid[test])&set(tr))==0
    raw={key:(t.copy(),f.copy(),v.copy()) for key,(t,f,v) in pool.items()}
    # The full U+C+D ablation must exactly reproduce the primary Hybrid path.
    assert np.array_equal(leather_select_path('Hybrid',tr,s,pool,c),
                          leather_select_path('Hybrid-U+C+D',tr,s,pool,c))
    # Check ALL methods, including dynamic iGS/QBC/EMCM, for invisible labels.
    for method in (*MS_STRATEGIES,*LEATHER_HYBRID_ABLATIONS):
        prefix=leather_select_path(method,tr,s,pool,c)
        altered={key:(t.copy(),f.copy(),v.copy()) for key,(t,f,v) in raw.items()}
        for unselected in set(tr)-set(prefix[:7]):
            altered[int(unselected)][2][:]+=999999.
        for holdout in te:altered[int(holdout)][2][:]-=888888.
        replay=leather_select_path(method,tr,s,altered,c)
        assert np.array_equal(prefix[:8],replay[:8]),f'Label leakage in {method}'
    chosen=leather_select_path('iGS',tr,s,pool,c)[:8]
    for m in MS_LEARNERS:
        pred=ms_predict(m,chosen,pool,x[test],rid[test],8,
               seed=ms_seed('selftest',m),deep_epochs=3)
        assert pred.shape==(test.sum(),4) and np.isfinite(pred).all(),m
    for m in ('GPR','Committee','Ridge'):
        pred=leather_native_predict(m,chosen,pool,x[test],rid[test],8,ms_seed('native',m),3)
        assert pred.shape==(test.sum(),4) and np.isfinite(pred).all(),m
    with tempfile.TemporaryDirectory(prefix='leather_synthetic_') as folder:
        root=Path(folder)
        for stage in (*LEATHER_CORE_STAGES,'hybrid_ablation'):
            ms_stage_parallel(stage,d,s,c,root,resume=False)
        leather_feature_stage(d,s,c,root,resume=False)
        # Identical Random-selected runs and predictor must give exactly the
        # same heldout scores in the independent experimental stages.
        ra=pd.read_csv(root/'raw'/'predictor_scores.csv')
        rb=pd.read_csv(root/'raw'/'transfer_scores.csv')
        both=ra.merge(rb[rb.strategy=='Random'],on=['repeat','fold','strategy',
            'predictor','n_runs','n_timepoints'],suffixes=('_a','_b'))
        if both.empty or not np.allclose(both.r2_macro_a,both.r2_macro_b,atol=1e-11):
            raise AssertionError('Random->predictor vs Random->transfer mismatch')
        # Native paths reused by transfer must preserve every step exactly.
        ap=pd.read_csv(root/'raw'/'native_selection.csv')
        bp=pd.read_csv(root/'raw'/'transfer_selection.csv')
        paths=ap.merge(bp,on=['repeat','fold','strategy','step'],suffixes=('_n','_t'))
        if len(paths)!=len(bp) or not np.array_equal(
                paths.selected_run_n.to_numpy(),paths.selected_run_t.to_numpy()):
            raise AssertionError('Native->transfer cached selection changed')
        leather_report(root,c)
        assert len(list((root/'figures').glob('*_PlotData.xlsx')))==9
        assert len(list((root/'figures').glob('*.pdf')))==9
        assert (root/'tables'/'plot_native_delta_curve.csv').is_file()
        assert (root/'tables'/'plot_feature_delta_curve.csv').is_file()
        assert (root/'tables'/'learning_curve_breakpoint_per_repeat.csv').is_file()
        # AUC baseline is the SAME native learner: no cross-model confounding.
        native=pd.read_csv(root/'tables'/'paired_native.csv')
        assert native.predictor.isin(['ET','RF','GPR','Committee','Ridge']).all()
        assert set(native.loc[native.strategy=='Hybrid','predictor'])=={'Committee'}
        assert native.strategy.nunique()==len(LEATHER_NATIVE)
        assert len(MS_LEARNERS)==9
        assert not (root/'tables'/'stopping_summary.csv').exists()
        assert not (root/'tables'/'attainment_curve_acquisition.csv').exists()
        assert (root/'tables'/'feature_drop_importance.csv').is_file()
    print('PASS: 59-run synthetic data; 9 predictors, 9 comparison selectors, '
          'Random/native/transfer triplet, feature dropout, density, all scientific figures',flush=True)
    print('SYNTHETIC TEST ONLY — NO claims about real gasification outcomes',flush=True)


from types import SimpleNamespace
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import Normalize, TwoSlopeNorm
import zipfile, shutil, importlib.metadata

STUDY_NAME='Gasification study'
BB_HASH='f0dee8ff9ff6495dd5ef490b63016c3a776e55d6c645d13ae6e95e84ecf52b82'
BB_X=('C','H','O','Moisture','Ash','ER','Temperature','Bed material','Steam/Biomass')
BB_HEADERS=('(x4)C [%wt db]','(x5)H [%wt db]','(x6)O [%wt db]','(x8)Moisture [%wt]','(x7)Ash [%wt db]','(x2)ER [-]','(x1)T [ºC]','Bed material','(x3)Steam/Biomass')
BB_Y=tuple(g+' [%vol N2 free]' for g in GASES)
BB_TASKS={'composition':dict(sheet='data of %',targets=list(GASES),headers=list(BB_Y),n_raw=278,n_rows=278,n_groups=261,unit='N2-free vol%'),
          'GY':dict(sheet='data of GY',targets=['GY'],headers=['GY [Nm3/kg daf]'],n_raw=198,n_rows=198,n_groups=191,unit='Nm3/kg daf')}
BB_MODELS=tuple(m for m in MS_LEARNERS if m not in ('GRU','LSTM'))
BB_FMETHODS=('Random','K-center','iGS','EMCM')
BB_LEVELS=(9,7,5,3,2)


def report_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);a=pd.DataFrame(rows)
    tmp=path.with_suffix(path.suffix+'.tmp');a.to_csv(tmp,index=False,encoding='utf-8-sig');os.replace(tmp,path);return a


def report_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bb_load(path,folder=None,task='composition'):
    spec=BB_TASKS[task];targets=spec['targets']
    if report_hash(path)!=BB_HASH:raise ValueError('Workbook differs from audited (2).xlsx; select the revised workbook.')
    raw=pd.read_excel(path,sheet_name=spec['sheet'],engine='openpyxl')
    cols=['run',*BB_HEADERS,*spec['headers'],'Biomass feedstock','Reference']
    z=raw[cols].rename(columns=dict(zip(BB_HEADERS,BB_X))|dict(zip(spec['headers'],targets))).copy()
    numeric=list(BB_X)+list(targets)
    for col in numeric:z[col]=pd.to_numeric(z[col],errors='coerce')
    complete=np.isfinite(z[numeric].to_numpy(float)).all(axis=1) & z['run'].notna().to_numpy()
    if not bool(complete.all()):
        last=int(np.flatnonzero(complete)[-1]) if complete.any() else -1
        if last<0 or not bool(complete[:last+1].all()) or bool(complete[last+1:].any()):
            raise ValueError('Incomplete record inside the data block; no imputation permitted: '+task)
        z=z.loc[complete].copy()
    if len(z)!=spec['n_rows'] or not np.array_equal(z.run.to_numpy(),np.arange(1,len(z)+1)):
        raise ValueError('Unexpected record count or nonconsecutive run IDs for '+task)
    for col in numeric:z[col]=pd.to_numeric(z[col],errors='raise')
    if not np.isfinite(z[[*BB_X,*targets]].to_numpy(float)).all():raise ValueError('Missing numerical data; no imputation permitted')
    if not set(z['Bed material']).issubset({1,2,3,4}):raise ValueError('Unknown bed material')
    z['condition_id']=z.groupby(list(BB_X),sort=True,dropna=False).ngroup().astype(int)
    z['duplicate_xy']=z.duplicated([*BB_X,*targets],keep='first')
    if z.duplicate_xy.any():raise ValueError('Cleaned worksheet contains duplicate model X/Y; no automatic removal: '+task)
    d=z.copy().reset_index(drop=True);s=d.groupby('condition_id',sort=True)[list(BB_X)].first()
    assert len(s)==spec['n_groups'] and len(d)==spec['n_rows'] and np.array_equal(s.index,np.arange(len(s)))
    if folder is not None:
        folder=Path(folder);report_csv(folder/'audit'/'source_rows.csv',z)
        audit=z.groupby('condition_id').agg(original_rows=('run','size'),exact_duplicate_rows=('duplicate_xy','sum'),reference_strings=('Reference','nunique')).reset_index()
        report_csv(folder/'audit'/'condition_groups.csv',audit);report_csv(folder/'audit'/'repeated_inputs.csv',z[z.condition_id.isin(audit.loc[audit.original_rows>1,'condition_id'])])
        (folder/'audit'/'scope.txt').write_text(f"Sheet: {spec['sheet']}; targets: {targets}; units: {spec['unit']}\n{len(z)} original rows; {len(d)} distinct X/Y rows; {len(s)} exact-input condition groups.\nNine designated inputs only; bed material categorical; feedstock name, run ID and reference audit-only.\nNo cross-task targets as inputs, no merging worksheets, no imputation or renormalization.\nTrailing incomplete footer rows are excluded. An incomplete row inside the block stops the run and is never imputed.\nPre-cleaned model rows: zero identical X/Y duplicates verified. Distinct outcomes retained for testing.\nOne queried condition reveals its reported outcomes; model fits their mean; test scores weight each condition equally.\nBudget is condition groups, not physical experiments. Two overlapping tasks from one pooled database, not two independent datasets. No source holdout or cross-source claim.\n",encoding='utf8')
    return d,s


def bb_design(s,features):
    parts=[];matrix=[]
    for col in features:
        if col=='Bed material':
            a=s[col].astype(str).to_numpy();parts.append((a[:,None]!=a[None,:]).astype(float));matrix.append(pd.get_dummies(s[col].astype(str),dtype=float).to_numpy(float))
        else:
            a=s[col].to_numpy(float);v=(a-a.min())/max(np.ptp(a),1e-12);parts.append(np.abs(v[:,None]-v[None,:]));matrix.append(v[:,None])
    return np.mean(parts,axis=0),np.column_stack([*matrix,np.ones(len(s))])


def bb_encode(s,tr):
    names=[];parts=[]
    for col in BB_X:
        if col=='Bed material':
            vals=s[col].astype(str);known=sorted(vals.loc[tr].unique())
            for v in known:parts.append((vals==v).to_numpy(float));names.append(col+'='+v)
            parts.append((~vals.isin(known)).to_numpy(float));names.append(col+'=__UNSEEN__')
        else:parts.append(s[col].to_numpy(float));names.append(col)
    return np.column_stack(parts),names


def bb_select(kind,s,ids,initial,labels,features,max_k,seed,targets=None):
    targets=tuple(GASES if targets is None else targets)
    ids=np.asarray(ids,int);dist,f=bb_design(s.loc[ids],features);lookup={rid:i for i,rid in enumerate(ids)}
    chosen=[lookup[int(q)] for q in initial];obs=[labels[int(ids[q])] for q in chosen];rng=np.random.default_rng(ms_seed('bb-random',seed))
    # GP rank-one posterior update, mathematically identical to the fixed RBF covariance formula.
    cond=None;noise=.06
    if kind in ('GPR-MaxVar','GPR-ALC'):
        z=f[:,:-1];sq=np.sum((z[:,None,:]-z[None,:,:])**2,axis=2)/max(z.shape[1],1);cond=np.exp(-.5*sq/.55**2)
        for q in chosen:
            col=cond[:,q].copy();cond-=np.outer(col,col)/(cond[q,q]+noise)
    while len(chosen)<max_k:
        k=len(chosen)
        if kind=='Random':q=int(rng.choice(np.setdiff1d(np.arange(len(ids)),chosen)))
        else:
            if cond is None:score=leather_acquisition_score(kind,f,dist,chosen,obs,ms_seed('bb-query',seed,kind,k),targets=targets).copy()
            else:
                var=np.maximum(np.diag(cond),0.);score=var.copy() if kind=='GPR-MaxVar' else np.sum(cond**2,axis=0)/(var+noise)
            score[chosen]=-np.inf
            if not np.isfinite(score).any():raise RuntimeError('No valid candidate score')
            q=int(np.argmax(score))
        assert q not in chosen;chosen.append(q);obs.append(labels[int(ids[q])]) # reveal AFTER choice
        if cond is not None:
            col=cond[:,q].copy();cond-=np.outer(col,col)/(cond[q,q]+noise)
    return ids[chosen]


def bb_fit(name,x,y,xt,seed,targets=None):
    targets=tuple(GASES if targets is None else targets); single=len(targets)==1
    y=np.asarray(y,float).reshape(len(x),len(targets))
    if name in BB_MODELS:
        reg=ms_estimator(name,seed)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',_MSConvergenceWarning);warnings.filterwarnings('ignore',message='X does not have valid feature names, but LGBMRegressor was fitted with feature names')
            if name=='CatBoost':
                sy=_MSScaler().fit(y);ys=sy.transform(y)
                if single:reg.set_params(loss_function='RMSE');reg.fit(x,ys.ravel())
                else:reg.fit(x,ys)
                p=sy.inverse_transform(np.asarray(reg.predict(xt)).reshape(len(xt),len(targets)))
            else:
                reg.fit(x,y.ravel() if single and name in ('ET','RF','MLP') else y);p=reg.predict(xt)
    else:
        sy=_MSScaler().fit(y);ys=sy.transform(y)
        if name=='Ridge':reg=_ms_pipeline(_MSScaler(),Ridge(alpha=2.));reg.fit(x,ys);p=reg.predict(xt)
        elif name=='GPR':
            reg=_ms_pipeline(_MSScaler(),_MSGPR(kernel=_MSMatern(length_scale=2.,nu=1.5),alpha=.18,optimizer=None,normalize_y=False));reg.fit(x,ys);p=reg.predict(xt)
        elif name=='Committee':
            regs=[ExtraTreesRegressor(n_estimators=65,min_samples_leaf=2,random_state=seed,n_jobs=1),RandomForestRegressor(n_estimators=65,min_samples_leaf=2,random_state=seed+1,n_jobs=1),_ms_pipeline(_MSScaler(),Ridge(alpha=2.)),_ms_pipeline(_MSScaler(),_MSKNN(n_neighbors=min(5,len(x)),weights='distance'))]
            for reg in regs:reg.fit(x,ys.ravel() if single else ys)
            p=np.mean([np.asarray(reg.predict(xt)).reshape(len(xt),len(targets)) for reg in regs],axis=0)
        else:raise ValueError(name)
        p=sy.inverse_transform(np.asarray(p).reshape(len(xt),len(targets)))
    p=np.asarray(p,float).reshape(len(xt),len(targets))
    if p.shape!=(len(xt),len(targets)) or not np.isfinite(p).all():raise RuntimeError('Invalid prediction '+name)
    return np.maximum(p,0.) if single else np.clip(p,0,100)


def bb_cols(names,features):return np.array([i for i,n in enumerate(names) if any(n==f or n.startswith(f+'=') for f in features)],int)


def bb_rank(initial,x,names,d,labels,seed,targets):
    from sklearn.model_selection import KFold
    out={};initial=np.asarray(initial,int);splits=list(KFold(n_splits=3,shuffle=True,random_state=seed).split(initial))
    for drop in [None,*BB_X]:
        cols=bb_cols(names,tuple(f for f in BB_X if f!=drop));yy=[];pp=[];gg=[]
        for j,(a,b) in enumerate(splits):
            tr=initial[a];te=initial[b];rows=d[d.condition_id.isin(te)]
            pred=bb_fit('ET',x[tr][:,cols],np.array([labels[q] for q in tr]),x[rows.condition_id.to_numpy(int)][:,cols],ms_seed('bb-rank',seed,j),targets)
            yy.append(rows[targets].to_numpy(float));pp.append(pred);gg.append(rows.condition_id.to_numpy(int))
        out[drop]=ms_metrics(np.concatenate(yy),np.concatenate(pp),np.concatenate(gg),targets=targets)
    rank=tuple(sorted(BB_X,key=lambda f:(-(out[None]['r2_macro']-out[f]['r2_macro']),f)))
    return rank,[dict(feature=f,rank=j+1,drop_delta_r2=out[None]['r2_macro']-out[f]['r2_macro'],**{'drop_delta_'+g:out[None]['r2_'+g]-out[f]['r2_'+g] for g in targets}) for j,f in enumerate(rank)]


def bb_config(mode,repeats,feature_repeats,bootstrap,task='composition'):
    spec=BB_TASKS[task];base=dict(task=task,targets=spec['targets'],n_groups=spec['n_groups'])
    if mode=='smoke':return dict(base,mode=mode,repeats=1,feature_repeats=1,folds=1,bootstrap=80,init=8,feature_init=10,anchors=[10,12],dense=[10,11,12],feature_budgets=[10,12],max_k=12)
    anchors=[12,24,40,60,80,100,120,140,160,180,200];dense=[12,16,20,24,28,32,36,40,48,56,60,64,72,80,88,96,100,104,112,120,128,136,140,144,152,160,168,176,180,184,192,200];features=[24,40,60,80,120,160,200]
    if task=='GY':
        # 191 groups -> 152 or 153 candidates in each outer fold. Common feasible budget.
        anchors=[12,24,40,60,80,100,120,140,148];dense=sorted(set([k for k in dense if k<=148]+anchors));features=[24,40,60,80,120,148]
    return dict(base,mode=mode,repeats=repeats,feature_repeats=feature_repeats,folds=5,bootstrap=bootstrap,init=12,feature_init=24,anchors=anchors,dense=dense,feature_budgets=features,max_k=anchors[-1])


def bb_expected(c,rep):
    expected=set()
    for m in MS_STRATEGIES:
        for k in c['dense']:
            expected.add(('transfer',m,'ET',k))
            if m=='Random':expected.add(('predictor',m,'ET',k))
        for k in c['anchors']:
            for p in BB_MODELS:
                if p=='ET':continue
                expected.add(('transfer',m,p,k))
                if m=='Random':expected.add(('predictor',m,p,k))
            for p in (set(LEATHER_NATIVE.values()) if m=='Random' else (LEATHER_NATIVE[m],)):expected.add(('native',m,p,k))
    if rep<c['feature_repeats']:
        for m in BB_FMETHODS:
            for n in BB_LEVELS:
                variants=[(9,9)] if n==9 else ([(9,n)] if m=='Random' else [(n,9),(9,n),(n,n)])
                for sf,pf in variants:
                    for k in c['feature_budgets']:expected.add(('feature',f'{m}|S{sf}|P{pf}','ET',k))
    return expected


def bb_fold(rep,fold,tr,te,d,s,c):
    targets=c['targets']
    assert not set(tr)&set(te)
    x,names=bb_encode(s,tr);rows=d[d.condition_id.isin(te)];test=rows.condition_id.to_numpy(int);ytest=rows[targets].to_numpy(float)
    labels={int(k):v.to_numpy(float) for k,v in d[d.condition_id.isin(tr)].groupby('condition_id')[targets].mean().iterrows()}
    init=np.random.default_rng(ms_seed('bb-init',rep,fold)).choice(tr,size=c['init'],replace=False);seed=ms_seed('bb-select',rep,fold)
    scores=[];paths=[];ranks=[];cache={}
    def trace(stage,method,order,n,**extra):
        assert len(set(order))==len(order) and set(order).issubset(set(tr))
        for k,q in enumerate(order,1):paths.append(dict(repeat=rep,fold=fold,stage=stage,strategy=method,step=k,selected_run=int(q),initial=k<=n,**extra))
    def evaluate(stage,method,model,order,k,features=BB_X,fit_tag='core'):
        selected=tuple(map(int,order[:k]));cols=bb_cols(names,features);key=(selected,model,tuple(cols),fit_tag,k)
        if key not in cache:
            pred=bb_fit(model,x[list(selected)][:,cols],np.array([labels[q] for q in selected]),x[test][:,cols],ms_seed('bb-fit',rep,fold,k,model,fit_tag),targets);cache[key]=ms_metrics(ytest,pred,test,targets=targets)
        row=ms_score_row(rep,fold,stage,method,model,k,cache[key],1);row['pool_fraction']=k/len(tr);scores.append(row)
    for method in MS_STRATEGIES:
        order=bb_select(method,s,tr,init,labels,BB_X,c['max_k'],seed,targets);trace('core',method,order,c['init'])
        for k in c['dense']:
            evaluate('transfer',method,'ET',order,k)
            if method=='Random':evaluate('predictor',method,'ET',order,k)
        for k in c['anchors']:
            for model in BB_MODELS:
                if model=='ET':continue
                evaluate('transfer',method,model,order,k)
                if method=='Random':evaluate('predictor',method,model,order,k)
            for model in (tuple(sorted(set(LEATHER_NATIVE.values()))) if method=='Random' else (LEATHER_NATIVE[method],)):evaluate('native',method,model,order,k)
    if rep<c['feature_repeats']:
        init2=np.random.default_rng(ms_seed('bb-feature-init',rep,fold)).choice(tr,size=c['feature_init'],replace=False)
        rank,rr=bb_rank(init2,x,names,d,labels,ms_seed('bb-rank-seed',rep,fold),targets);ranks=[dict(repeat=rep,fold=fold,n_initial_groups=len(init2),**row) for row in rr]
        for method in BB_FMETHODS:
            oc={}
            for n in BB_LEVELS:
                kept=tuple(rank[:n]);policies=('full',) if n==9 else (('predictor_only',) if method=='Random' else ('selector_only','predictor_only','both'))
                for policy in policies:
                    sf=kept if policy in ('both','selector_only') else BB_X;pf=kept if policy in ('both','predictor_only') else BB_X
                    if sf not in oc:oc[sf]=bb_select(method,s,tr,init2,labels,sf,c['max_k'],ms_seed('bb-feature-query',rep,fold),targets)
                    order=oc[sf];key=f'{method}|S{len(sf)}|P{len(pf)}';trace('feature',key,order,len(init2),selector_features=';'.join(sf),predictor_features=';'.join(pf))
                    for k in c['feature_budgets']:evaluate('feature',key,'ET',order,k,pf,'feature')
    return scores,paths,ranks


def bb_splits(s,c):
    ids=s.index.to_numpy(int)
    for rep in range(c['repeats']):
        order=np.random.default_rng(ms_seed('bb-outer',rep)).permutation(ids)
        for fold,te in enumerate(np.array_split(order,5)):
            if fold>=c['folds']:break
            tr=np.setdiff1d(ids,te);assert len(tr)+len(te)==c['n_groups'] and c['max_k']<=len(tr)
            yield rep,fold,tr,np.sort(te)


def bb_check(result,c,rep,fold,tr,te):
    scores,paths,ranks=result;a=pd.DataFrame(scores);b=pd.DataFrame(paths);expected=bb_expected(c,rep);keys=['stage','strategy','predictor','n_runs']
    if len(a)!=len(expected) or set(a[keys].itertuples(index=False,name=None))!=expected:return False
    if not ((a.repeat==rep)&(a.fold==fold)&(a.n_test_runs==len(te))).all():return False
    if not np.isfinite(a[['r2_macro',*[f'run_sum_sse_{g}' for g in c['targets']]]].to_numpy(float)).all():return False
    if b.duplicated(['stage','strategy','step']).any():return False
    for st,n0 in [('core',c['init']),('feature',c['feature_init'])]:
        part=b[b.stage==st]
        if len(part):
            prefixes=[tuple(q.sort_values('step').selected_run.iloc[:n0]) for _,q in part.groupby('strategy')]
            if len(set(prefixes))!=1:return False
    if not set(b.selected_run).issubset(set(tr)):return False
    want={('core',m) for m in MS_STRATEGIES}|{('feature',m) for st,m,_,_ in expected if st=='feature'}
    if set(b[['stage','strategy']].itertuples(index=False,name=None))!=want:return False
    if len(ranks)!=(9 if rep<c['feature_repeats'] else 0):return False
    for _,q in b.groupby(['stage','strategy']):
        if len(q)!=c['max_k'] or q.selected_run.nunique()!=c['max_k'] or set(q.step)!=set(range(1,c['max_k']+1)):return False
    return True


def bb_checkpoint(rep,fold,tr,te,d,s,c,folder,resume,signature):
    path=folder/'checkpoints'/f'rep{rep:02d}_fold{fold}.json';path.parent.mkdir(parents=True,exist_ok=True)
    if resume and path.exists():
        try:
            record=json.loads(path.read_text(encoding='utf8'));result=record['result']
            if record['signature']==signature and record['tr']==tr.tolist() and record['te']==te.tolist() and bb_check(result,c,rep,fold,tr,te):return result
        except Exception as exc:print('Recompute checkpoint',path.name,type(exc).__name__,flush=True)
    print(f'[BB {c["task"]}] repeat {rep+1}/{c["repeats"]}, fold {fold+1}',flush=True);result=bb_fold(rep,fold,tr,te,d,s,c)
    if not bb_check(result,c,rep,fold,tr,te):raise RuntimeError('Incomplete fold output')
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(dict(signature=signature,tr=tr.tolist(),te=te.tolist(),result=result),default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf8');os.replace(tmp,path);return result


def report_equal_budget(oof,refs):
    lines=[]
    for (stage,model,rep),a in oof.groupby(['stage','predictor','repeat']):
        random=a[a.strategy=='Random'].set_index('n_runs').sort_index()
        for method,b in a[a.strategy!='Random'].groupby('strategy'):
            b=b.sort_values('n_runs');grid=b.n_runs.to_numpy(int);v=b.r2_macro.to_numpy(float)
            for k in refs:
                if k not in random.index or k not in grid:continue
                ref=float(random.loc[k,'r2_macro']);ok=v>=ref-1e-12
                if not np.isfinite(ref) or not np.isfinite(v).all():raise ValueError('Undefined matching score')
                for definition,mask in [('first',ok),('sustained',np.logical_and.accumulate(ok[::-1])[::-1])]:
                    match=int(grid[np.flatnonzero(mask)[0]]) if mask.any() else np.nan
                    lines.append(dict(stage=stage,predictor=model,repeat=rep,strategy=method,reference_budget=k,reference_r2=ref,definition=definition,matched_budget=match,attained=bool(mask.any()),saving_groups=k-match,saving_fraction=(k-match)/k,observed_max_budget=int(grid[-1]),grid=';'.join(map(str,grid))))
    return pd.DataFrame(lines)


def report_savings_summary(a,bootstrap):
    out=[];c=SimpleNamespace(bootstrap=bootstrap);keys=['stage','predictor','strategy','reference_budget','definition']
    for key,q in a.groupby(keys):
        hit=q[q.attained];m,lo,hi,sd=leather_bootstrap_mean(hit.saving_fraction,c,ms_seed('saving',*key))
        out.append(dict(zip(keys,key))|dict(n_repeats=len(q),n_attained=len(hit),attainment_fraction=len(hit)/len(q),conditional_mean_saving_groups=hit.saving_groups.mean(),conditional_mean_saving_fraction=m,ci95_lo=lo,ci95_hi=hi,interpretation='Conditional on matched repeats; failures reported separately'))
    return pd.DataFrame(out)


def report_feature_delta(oof,full):
    out=[]
    for (rep,method,k),a in oof.assign(method=oof.strategy.str.split('|',regex=False).str[0]).groupby(['repeat','method','n_runs']):
        ref=a[a.strategy==f'{method}|S{full}|P{full}'];assert len(ref)==1
        for q in a.itertuples():
            _,s,p=q.strategy.split('|');out.append(dict(repeat=rep,base_strategy=method,n_runs=k,selector_features=int(s[1:]),predictor_features=int(p[1:]),delta_macro=q.r2_macro-float(ref.r2_macro.iloc[0]),score=q.r2_macro))
    return pd.DataFrame(out)


def report_feature_curve(a,full,bootstrap):
    rows=[];c=SimpleNamespace(bootstrap=bootstrap);a=a[a.n_runs>a.n_runs.min()]
    for method,q in a.groupby('base_strategy'):
        for policy in ('selector_only','predictor_only','both'):
            if policy=='selector_only':u=q[(q.predictor_features==full)&(q.selector_features<full)];col='selector_features'
            elif policy=='predictor_only':u=q[(q.selector_features==full)&(q.predictor_features<full)];col='predictor_features'
            else:u=q[(q.selector_features==q.predictor_features)&(q.selector_features<full)];col='selector_features'
            if u.empty:continue
            for n,v in u.groupby(col):
                vals=v.groupby('repeat').delta_macro.mean();m,lo,hi,_=leather_bootstrap_mean(vals,c,ms_seed('feature-aggregation',method,policy,n))
                rows.append(dict(strategy=method,policy=policy,n_features=n,mean_delta_r2=m,ci95_lo=lo,ci95_hi=hi,n_repeats=len(vals)))
            rows.append(dict(strategy=method,policy=policy,n_features=full,mean_delta_r2=0.,ci95_lo=0.,ci95_hi=0.,n_repeats=q.repeat.nunique()))
    return pd.DataFrame(rows)


def report_xlsx(folder,name,files,scope):
    # Portable source-workbook export, not used as training input.
    from openpyxl import Workbook
    from openpyxl.styles import Font,PatternFill
    book=Workbook();ws=book.active;ws.title='Readme'
    for row in [('Figure',name),('Scope',scope),('Uncertainty','Descriptive repeated partition intervals, not independent experiments'),('Data','Plot source CSVs; blank cells indicate unavailable quantities')]:ws.append(row)
    for file in files:
        p=Path(file);df=pd.read_csv(p);sh=book.create_sheet(p.stem[:31]);sh.append(list(df.columns));sh.freeze_panes='A2'
        for row in df.itertuples(index=False,name=None):sh.append([None if pd.isna(v) else v for v in row])
        for cell in sh[1]:cell.fill=PatternFill('solid',fgColor='17304F');cell.font=Font(color='FFFFFF',bold=True)
    book.save(folder/'figures'/f'{name}_PlotData.xlsx')


def report_tight_r2(ax,q):
    vals=np.concatenate([q[k].to_numpy(float) for k in ('mean','ci95_lo','ci95_hi')]);vals=vals[np.isfinite(vals)]
    if not len(vals):return
    lo,hi=vals.min(),vals.max();pad=max((hi-lo)*.075,.012)
    ax.set_ylim(lo-pad,min(1.,hi+pad) if hi<=1. else hi+pad);ax.yaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=4))


def report_plot03(folder,curve):
    data=curve[curve.predictor=='ET'].copy();p=folder/'tables'/'plot_fig03_tight.csv';report_csv(p,data)
    fig,axs=plt.subplots(2,3,figsize=(12.2,7),sharex=True)
    for i,metric in enumerate(['r2_H2','r2_CO','r2_CO2','r2_CH4','r2_macro']):
        ax=axs.flat[i];sub=data[data.metric==metric]
        for j,m in enumerate(MS_STRATEGIES):
            q=sub[sub.strategy==m].sort_values('n_runs')
            if q.empty:continue
            ax.plot(q.n_runs,q['mean'],color=LEATHER_PAL[m],ls=LEATHER_DASH[j],lw=1.7,marker='o',ms=2.5,label=m)
            if q.ci95_lo.notna().all():ax.fill_between(q.n_runs,q.ci95_lo,q.ci95_hi,color=LEATHER_PAL[m],alpha=.08,lw=0)
        report_tight_r2(ax,sub);ax.set_title(['(a) H₂','(b) CO','(c) CO₂','(d) CH₄','(e) Four-target mean'][i],loc='left',fontweight='semibold');ax.grid(alpha=.12)
        if i in (0,3):ax.set_ylabel('Group-balanced held-out R²')
        ax.set_xticks(sorted(data.n_runs.unique()));ax.tick_params(axis='x',labelbottom=True)
        if i>=3 or i==2:ax.set_xlabel('Acquired condition sequences')
    axs.flat[5].axis('off');h,l=axs.flat[0].get_legend_handles_labels();axs.flat[5].legend(h,l,loc='center',frameon=False,ncol=2,fontsize=9)
    fig.suptitle('Acquisition strategies evaluated with the same ET predictor',fontsize=13);fig.subplots_adjust(left=.08,right=.99,top=.90,bottom=.10,hspace=.36,wspace=.28)
    name='Fig03_AL_transfer_learning';leather_save(fig,folder,name);report_xlsx(folder,name,[p],'Leather-waste; per-panel limits include all means and intervals')


def report_plot_feature_surface(folder,a,full,levels,methods):
    # Actual plotted cell-mean extrema, identical limits for all panels.
    rows=[];matrices={};policies=('selector_only','predictor_only','both')
    for i,policy in enumerate(policies):
        for j,method in enumerate(methods):
            sub=a[a.strategy.str.startswith(method+'|')].copy();sp=sub.strategy.str.extract(r'\|S(\d+)\|P(\d+)$').astype(int);sub['s']=sp[0];sub['p']=sp[1]
            if policy=='selector_only':sub=sub[sub.p==full].assign(n_features=lambda z:z.s)
            elif policy=='predictor_only':sub=sub[sub.s==full].assign(n_features=lambda z:z.p)
            else:sub=sub[sub.s==sub.p].assign(n_features=lambda z:z.s)
            m=sub.groupby(['n_features','n_runs']).r2_macro.mean().unstack().reindex(sorted(levels));matrices[i,j]=m
            for n,row in m.iterrows():
                for k,v in row.items():rows.append(dict(policy=policy,strategy=method,n_features=n,n_runs=k,mean_r2=v))
    p=folder/'tables'/'plot_feature_surface.csv';source=report_csv(p,rows);vals=source.mean_r2.dropna();lo=float(vals.min());hi=float(vals.max());norm=Normalize(lo,hi if hi>lo else lo+.01)
    fig=plt.figure(figsize=(14.1,9.2),layout='constrained');gs=fig.add_gridspec(3,len(methods)+1,width_ratios=[1]*len(methods)+[.055],wspace=.11,hspace=.11)
    for (i,j),m in matrices.items():
        ax=fig.add_subplot(gs[i,j]);im=ax.imshow(m.to_numpy(float),origin='lower',aspect='auto',cmap='YlGnBu',norm=norm,interpolation='nearest')
        ax.set_xticks(np.arange(len(m.columns)),[str(k) for k in m.columns],fontsize=8);ax.set_yticks(np.arange(len(m.index)),m.index)
        for ii in range(len(m.index)):
            for jj in range(len(m.columns)):
                v=m.iloc[ii,jj]
                if np.isfinite(v):ax.text(jj,ii,f'{v:.3f}',ha='center',va='center',fontsize=7.7,color='white' if norm(v)>.58 else '#172c38')
        ax.set_title(f'{methods[j]} · {policies[i].replace("_"," ")}',fontsize=10)
        if j==0:ax.set_ylabel('Setting features retained')
        if i==2:ax.set_xlabel('Acquired condition budget')
        ax.set_xticks(np.arange(-.5,len(m.columns),1),minor=True);ax.set_yticks(np.arange(-.5,len(m.index),1),minor=True);ax.grid(which='minor',color='white',lw=.7);ax.tick_params(which='minor',bottom=False,left=False)
    cax=fig.add_subplot(gs[:,len(methods)]);fig.colorbar(im,cax=cax,label='Macro R² (common cell-mean scale)');fig.suptitle('Feature dimension and condition budget',fontsize=13)
    name='Fig05b_Feature_budget_surfaces';leather_save(fig,folder,name);report_xlsx(folder,name,[p],'Leather-waste; shared actual cell-mean range, separate colorbar column')


def report_plot_feature_curves(folder,a,full,bootstrap):
    q=report_feature_curve(a,full,bootstrap);p=folder/'tables'/'plot_feature_delta_curve_complete.csv';report_csv(p,q)
    fig,axs=plt.subplots(1,3,figsize=(12.5,4.25),layout='constrained',sharey=True)
    for ax,policy in zip(axs,('selector_only','predictor_only','both')):
        for m,d in q[q.policy==policy].groupby('strategy'):
            d=d.sort_values('n_features');ax.plot(d.n_features,d.mean_delta_r2,marker='o',ms=3,color=LEATHER_PAL[m],label=m)
            if d.ci95_lo.notna().all():ax.fill_between(d.n_features,d.ci95_lo,d.ci95_hi,color=LEATHER_PAL[m],alpha=.12)
        ax.axhline(0,color='.5',ls='--',lw=.8);ax.set_title(policy.replace('_',' ').capitalize());ax.set_xlabel('Setting features retained');ax.grid(alpha=.12);ax.legend(frameon=False,fontsize=8)
    axs[0].set_ylabel('Paired ΔR² vs full features');fig.suptitle('Feature deletion effects (post-initial budgets)')
    name='Fig05_Feature_count_effect';leather_save(fig,folder,name);report_xlsx(folder,name,[p,folder/'tables'/'feature_drop_importance.csv'],'Leather-waste data')


def report_plot_savings(folder,summary,name,scope):
    q=summary[(summary.predictor=='ET') & summary.strategy.isin(['K-center','Hybrid','iGS','RD-iGS','QBC'])].copy()
    if q.empty:return
    fig,axs=plt.subplots(2,2,figsize=(10.4,7),layout='constrained',sharex=True)
    for j,kind in enumerate(('first','sustained')):
        for m,d in q[q.definition==kind].groupby('strategy'):
            d=d.sort_values('reference_budget');ax=axs[0,j];ax.plot(d.reference_budget,100*d.conditional_mean_saving_fraction,marker='o',ms=4,label=m,color=LEATHER_PAL[m])
            if d.ci95_lo.notna().all():ax.fill_between(d.reference_budget,100*d.ci95_lo,100*d.ci95_hi,color=LEATHER_PAL[m],alpha=.1)
            axs[1,j].plot(d.reference_budget,d.attainment_fraction,marker='o',ms=4,color=LEATHER_PAL[m])
        axs[0,j].axhline(0,color='.5',lw=.8);axs[0,j].set_title(kind.capitalize()+' match');axs[1,j].set_ylim(-.04,1.04);axs[1,j].set_xlabel('Random reference budget');axs[0,j].legend(frameon=False,fontsize=8)
    axs[0,0].set_ylabel('Conditional savings (%)');axs[1,0].set_ylabel('Fraction of repeats matched');fig.suptitle('Equivalent observed R²: budget savings and non-attainment')
    leather_save(fig,folder,name);p=folder/'tables'/f'{name}_PlotData.csv';report_csv(p,q);report_xlsx(folder,name,[p],scope)


def bb_report(folder,c,scores,ranks):
    targets=c['targets'];table=folder/'tables';oofs={};curves={};conf=SimpleNamespace(folds=c['folds'],repeats=c['repeats'],bootstrap=c['bootstrap'])
    for stage,a in scores.groupby('stage'):
        keys=['repeat','stage','strategy','predictor','n_runs','n_timepoints'];expected=c['n_groups'] if c['folds']==5 else (c['n_groups']+4)//5
        if not (a.groupby(keys).n_test_runs.sum()==expected).all():raise AssertionError('Incomplete OOF condition coverage')
        # Leather aggregation has a hard-coded 59-run guard; check the correct external count above.
        o=ms_repeat_oof(a,SimpleNamespace(folds=0),targets=targets);fraction=a.groupby(keys,as_index=False).pool_fraction.mean();o=o.merge(fraction,on=keys,validate='one_to_one');reps=c['feature_repeats'] if stage=='feature' else c['repeats']
        if not (o.groupby(keys[1:]).repeat.nunique()==reps).all():raise AssertionError('Incomplete OOF repeat')
        oofs[stage]=report_csv(table/f'oof_{stage}.csv',o);curve=ms_curve_stats(o,conf,targets=targets);curve['interval_scope']='within_bubbling_bed_dataset_repartition';fraction=o.groupby(keys[1:],as_index=False).pool_fraction.mean();curve=curve.merge(fraction,on=keys[1:],validate='many_to_one');curves[stage]=report_csv(table/f'curve_{stage}.csv',curve)
    for stage in ('native','transfer'):
        p=leather_transfer_paired(oofs[stage],conf,targets=targets);report_csv(table/f'paired_{stage}.csv',p);ind,stat=leather_auc_pair_test(p,conf,stage);report_csv(table/f'paired_aulc_{stage}.csv',ind);report_csv(table/f'inference_{stage}.csv',stat)
    # Compare models over identical anchor budgets, regardless of ET dense grid.
    p=pd.read_csv(table/'paired_transfer.csv');_,stat=leather_auc_pair_test(p[p.n_runs.isin(c['anchors'])],conf,'transfer_common_anchors');report_csv(table/'inference_transfer_common_anchors.csv',stat)
    et=oofs['transfer'][oofs['transfer'].predictor=='ET'];refs=sorted(set(k for k in (40,80,120,160,200,c['max_k']) if k in c['dense']))
    eq=report_equal_budget(et,refs);report_csv(table/'equal_performance_per_repeat.csv',eq);saving=report_csv(table/'equal_performance_summary.csv',report_savings_summary(eq,c['bootstrap']))
    f=report_feature_delta(oofs['feature'],9);report_csv(table/'feature_per_repeat_deltas.csv',f);fc=report_feature_curve(f,9,c['bootstrap']);report_csv(table/'plot_feature_delta_curve.csv',fc);report_csv(table/'feature_drop_importance.csv',ranks)
    report_csv(table/'feature_rank_summary.csv',ranks.groupby('feature').agg(mean_rank=('rank','mean'),mean_drop_delta_r2=('drop_delta_r2','mean'),top3_fraction=('rank',lambda x:float((x<=3).mean()))).reset_index())
    report_csv(table/'learning_curve_breakpoints.csv',leather_curve_breakpoints(et))
    # All method-level aggregate gains use matched anchor grids and equal model weights.
    common=p[p.n_runs.isin(c['anchors'])];ind,_=leather_auc_pair_test(common,conf,'transfer_common_anchors');agg=[]
    for method,part in ind.groupby('strategy'):
        vals=part.groupby('repeat').delta_aulc.mean();mu,lo,hi,sd=leather_bootstrap_mean(vals,conf,ms_seed('bb-mean-gain',method))
        agg.append(dict(strategy=method,mean_delta_aulc=mu,ci95_lo=lo,ci95_hi=hi,n_predictors=part.predictor.nunique(),n_repeats=len(vals)))
    report_csv(table/'average_gain_across_predictors.csv',agg)
    a=oofs['predictor'];b=oofs['transfer'].query("strategy=='Random'");m=a.merge(b,on=['repeat','strategy','predictor','n_runs','n_timepoints'],suffixes=('_A','_C'))
    if len(m)!=len(a) or len(m)!=len(b) or not np.allclose(m.r2_macro_A,m.r2_macro_C,atol=1e-12):raise AssertionError('Random baseline mismatch')
    bb_plot(folder,curves,stat,saving,fc,ranks,c,f)


def bb_plot(folder,curves,inference,saving,fc,ranks,c,feature_deltas):
    targets=c['targets'];label='GY R²' if c['task']=='GY' else 'Macro R²';leather_plot_style();fig=plt.figure(figsize=(12.8,9.7),layout='constrained');gs=fig.add_gridspec(3,2,height_ratios=[.15,1,1])
    legend_ax=fig.add_subplot(gs[0,:]);legend_ax.axis('off')
    ax=fig.add_subplot(gs[1,0]);q=curves['transfer'];q=q[(q.predictor=='ET')&(q.metric=='r2_macro')]
    for j,m in enumerate(MS_STRATEGIES):
        d=q[q.strategy==m].sort_values('n_runs');ax.plot(d.n_runs,d['mean'],color=LEATHER_PAL[m],ls=LEATHER_DASH[j],lw=1.4,label=m)
        if d.ci95_lo.notna().all():ax.fill_between(d.n_runs,d.ci95_lo,d.ci95_hi,color=LEATHER_PAL[m],alpha=.065)
    report_tight_r2(ax,q);ax.set(xlabel='Acquired condition groups',ylabel=label,title='(a) Same ET predictor');ax.grid(alpha=.1);ax.xaxis.set_major_locator(MaxNLocator(integer=True));h,l=ax.get_legend_handles_labels();legend_ax.legend(h,l,ncol=5,loc='center',frameon=False,fontsize=8)
    ax=fig.add_subplot(gs[1,1]);mat=inference.pivot(index='strategy',columns='predictor',values='delta_aulc_mean').reindex(index=MS_STRATEGIES[1:],columns=BB_MODELS);v=max(abs(mat.to_numpy()).max(),.005);im=ax.imshow(mat,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-v,vcenter=0,vmax=v),aspect='auto');ax.set_xticks(range(len(mat.columns)),mat.columns,rotation=35,ha='right');ax.set_yticks(range(len(mat.index)),mat.index)
    for i in range(len(mat.index)):
        for j in range(len(mat.columns)):
            x=mat.iloc[i,j];ax.text(j,i,f'{x:+.3f}',ha='center',va='center',fontsize=7,color='white' if abs(x)>.6*v else '#222222')
    fig.colorbar(im,ax=ax,shrink=.8,label='Paired ΔAULC');ax.set_title('(b) Selector × predictor')
    ax=fig.add_subplot(gs[2,0]);q=saving[(saving.definition=='first') & saving.strategy.isin(['K-center','Hybrid','iGS','RD-iGS','QBC'])]
    for m,d in q.groupby('strategy'):
        d=d.sort_values('reference_budget');ax.plot(d.reference_budget,100*d.conditional_mean_saving_fraction,marker='o',color=LEATHER_PAL[m],label=m)
    ax.axhline(0,color='.5',lw=.7);ax.set(xlabel='Random reference budget',ylabel='Conditional savings (%)',title='(c) Equivalent observed performance');ax.legend(frameon=False,ncol=2,fontsize=8);ax.text(.01,.01,'Non-attainment: see Fig. V02 and source table',transform=ax.transAxes,fontsize=8)
    ax=fig.add_subplot(gs[2,1]);lines=[]
    for policy,color in [('selector_only','#0072B2'),('predictor_only','#D55E00'),('both','#6A4C93')]:
        a=feature_deltas[(feature_deltas.base_strategy!='Random')&(feature_deltas.n_runs>feature_deltas.n_runs.min())].copy()
        if policy=='selector_only':a=a[(a.predictor_features==9)&(a.selector_features<9)];col='selector_features'
        elif policy=='predictor_only':a=a[(a.selector_features==9)&(a.predictor_features<9)];col='predictor_features'
        else:a=a[(a.selector_features==a.predictor_features)&(a.selector_features<9)];col='selector_features'
        vals=[]
        for n,part in a.groupby(col):
            v=part.groupby(['repeat','base_strategy']).delta_macro.mean().groupby('repeat').mean();mu,lo,hi,_=leather_bootstrap_mean(v,SimpleNamespace(bootstrap=c['bootstrap']),ms_seed('bb-feature-aggregate',policy,n));vals.append((int(n),mu,lo,hi))
        vals.append((9,0.,0.,0.));d=np.asarray(sorted(vals),float);ax.plot(d[:,0],d[:,1],color=color,marker='o',label=policy.replace('_',' '))
        if np.isfinite(d[:,2:]).all():ax.fill_between(d[:,0],d[:,2],d[:,3],color=color,alpha=.12)
        lines.extend(dict(policy=policy,n_features=int(n),mean_delta_r2=mu,ci95_lo=lo,ci95_hi=hi) for n,mu,lo,hi in d)
    ax.axhline(0,color='.5',lw=.7);ax.set(xlabel='Setting features retained',ylabel='ΔR² vs all 9 features',title='(d) Feature information requirements');ax.legend(frameon=False,fontsize=8);ax.grid(alpha=.1)
    fig.suptitle('Supplementary validation: bubbling-bed biomass gasification — '+('gas yield' if c['task']=='GY' else 'gas composition'),fontsize=14);name='FigV01_Bubbling_bed_validation';leather_save(fig,folder,name)
    table=folder/'tables';p=table/'plot_validation_feature_aggregate.csv';report_csv(p,lines);report_csv(table/'plot_validation_et_curve.csv',curves['transfer'].query("predictor=='ET' and metric=='r2_macro'"));report_csv(table/'plot_validation_savings.csv',saving[(saving.definition=='first') & saving.strategy.isin(['K-center','Hybrid','iGS','RD-iGS','QBC'])]);report_xlsx(folder,name,[table/'plot_validation_et_curve.csv',table/'inference_transfer_common_anchors.csv',table/'plot_validation_savings.csv',p,table/'plot_feature_delta_curve.csv'],'Separate pooled benchmark, not cross-source validation')
    report_plot_savings(folder,saving,'FigV02_Equivalent_performance_budget','Bubbling-bed benchmark, ET dense grid')
    fig,axs=plt.subplots(1,3,figsize=(13.2,4.8),layout='constrained');ax=axs[0];q=curves['predictor'].query("metric=='r2_macro'")
    for j,m in enumerate(BB_MODELS):
        d=q[q.predictor==m].sort_values('n_runs');ax.plot(d.n_runs,d['mean'],label=m,color=LEATHER_PAL[m],ls=LEATHER_DASH[j]);
        if d.ci95_lo.notna().all():ax.fill_between(d.n_runs,d.ci95_lo,d.ci95_hi,color=LEATHER_PAL[m],alpha=.07)
    report_tight_r2(ax,q);ax.set(title='(a) Random → predictor',xlabel='Condition groups',ylabel=label);ax.legend(frameon=False,fontsize=7)
    ax=axs[1];q=pd.read_csv(table/'inference_native.csv').sort_values('delta_aulc_mean');y=np.arange(len(q));ax.barh(y,q.delta_aulc_mean,color=[LEATHER_PAL[m] for m in q.strategy]);ax.set_yticks(y,q.strategy);ax.axvline(0,color='.5',lw=.7);ax.set(title='(b) Matched native models',xlabel='Paired ΔAULC')
    for k,v in enumerate(q.itertuples()):
        if np.isfinite(v.ci95_lo):ax.plot([v.ci95_lo,v.ci95_hi],[k,k],color='#222222',lw=1)
    ax=axs[2];m=ranks.groupby('feature')[[f'drop_delta_{g}' for g in targets]].mean().reindex(BB_X);v=max(abs(m.to_numpy()).max(),.005);im=ax.imshow(m,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-v,vcenter=0,vmax=v),aspect='auto');ax.set_xticks(range(len(targets)),targets);ax.set_yticks(range(len(m)),m.index);ax.set_title('(c) Initial-set drop-column ranking');fig.colorbar(im,ax=ax,shrink=.8,label='ΔR² (full − dropped)')
    name='FigV03_Supplementary_diagnostics';leather_save(fig,folder,name);p=table/'plot_validation_drop_heat.csv';report_csv(p,m.reset_index());report_xlsx(folder,name,[table/'curve_predictor.csv',table/'inference_native.csv',p],'Separate bubbling-bed benchmark')


def bb_run(path,folder,c,processes,resume):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);d,s=bb_load(path,folder,task=c['task'])
    packages={k:importlib.metadata.version(k) for k in ('numpy','pandas','scipy','scikit-learn','xgboost','lightgbm','catboost','matplotlib','joblib','openpyxl')}
    record={'study':STUDY_NAME,'data_sha256':report_hash(path),'script_sha256':hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),'protocol':c,'packages':packages,'source_sheet':BB_TASKS[c['task']]['sheet'],'targets':c['targets'],'target_unit':BB_TASKS[c['task']]['unit'],'groups':len(s),'rows':len(d),'scope':'within pooled dataset; no cross-source or cross-reactor generalization'}
    mf=folder/'manifest.json';sig=hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()
    if mf.exists():
        previous=json.loads(mf.read_text(encoding='utf8'))
        if previous!=record:
            comparable_old=dict(previous);comparable_new=dict(record)
            old_hash=comparable_old.pop('script_sha256',None);new_hash=comparable_new.pop('script_sha256',None)
            old_prev=comparable_old.pop('previous_script_sha256',None)
            old_note=comparable_old.pop('code_extension_note',None)
            comparable_new.pop('previous_script_sha256',None);comparable_new.pop('code_extension_note',None)
            if comparable_old!=comparable_new or (old_hash!=new_hash and not ALLOW_CODE_EXTENSION):
                raise RuntimeError('Different protocol, packages or code; use a new output folder')
            if old_hash!=new_hash:
                (folder/'manifest.previous.json').write_text(json.dumps(previous,indent=2),encoding='utf8')
                record['previous_script_sha256']=old_hash
                record['code_extension_note']='Bubbling validation recomputed under the revised acquisition-associated predictor mapping.'
            else:
                if old_prev is not None:record['previous_script_sha256']=old_prev
                if old_note is not None:record['code_extension_note']=old_note
            sig=hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()
    mf.write_text(json.dumps(record,indent=2),encoding='utf8');archive=folder/'source_archive';archive.mkdir(exist_ok=True);shutil.copyfile(__file__,archive/Path(__file__).name)
    splits=list(bb_splits(s,c));report_csv(folder/'audit'/'outer_splits.csv',[dict(repeat=r,fold=f,train_ids=';'.join(map(str,tr)),test_ids=';'.join(map(str,te))) for r,f,tr,te in splits])
    results=Parallel(n_jobs=processes,backend='loky',pre_dispatch='n_jobs',batch_size=1)(delayed(bb_checkpoint)(r,f,tr,te,d,s,c,folder,resume,sig) for r,f,tr,te in splits)
    scores=report_csv(folder/'raw'/'scores.csv',[x for a,_,_ in results for x in a]);report_csv(folder/'raw'/'selection.csv',[x for _,b,_ in results for x in b]);ranks=report_csv(folder/'raw'/'feature_importance.csv',[x for _,_,rr in results for x in rr]);bb_report(folder,c,scores,ranks)
    (folder/'COMPLETE.txt').write_text(('SMOKE ONLY; NOT paper results.\n' if c['mode']=='smoke' else 'Supplementary validation complete. No cross-source or new-device claim.\n'),encoding='utf8');print('[BB] complete:',folder,flush=True)



def bb_firewall_test(path,task):
    d,s=bb_load(path,task=task);c=bb_config('smoke',1,1,80,task);targets=c['targets'];rep,fold,tr,te=next(bb_splits(s,c))
    labels={int(k):v.to_numpy(float) for k,v in d[d.condition_id.isin(tr)].groupby('condition_id')[targets].mean().iterrows()}
    init=np.random.default_rng(314).choice(tr,8,replace=False)
    for method in MS_STRATEGIES:
        base=bb_select(method,s,tr,init,labels,BB_X,12,123,targets)
        altered={q:v.copy() for q,v in labels.items()}
        for q in set(tr)-set(base[:9]):altered[q]+=123456.
        replay=bb_select(method,s,tr,init,altered,BB_X,12,123,targets)
        assert np.array_equal(base[:10],replay[:10]),'Unselected-label leakage: '+method
    for rep in range(2):
        cfg=bb_config('full',2,1,80,task);folds=[(tr,te) for r,f,tr,te in bb_splits(s,cfg) if r==rep]
        held=np.concatenate([te for _,te in folds]);assert len(folds)==5 and len(held)==len(set(held))==len(s)
    print('PASS:',task,'real workbook, all ten acquisition paths label-isolated; five-fold partition coverage',flush=True)

# Unified entry point: no earlier results, ZIP files or auxiliary scripts needed.
LEATHER_FIGURES=('Fig01_Random_predictors','Fig02_Native_active_learning','Fig03_AL_transfer_learning','Fig04_AL_transfer_matrix','Fig05_Feature_count_effect','Fig05b_Feature_budget_surfaces','Fig06_Time_density','Fig07_Observed_breakpoints','Fig08_Equivalent_performance_budget','Fig09_Hybrid_component_ablation')
BB_FIGURES=('FigV01_Bubbling_bed_validation','FigV02_Equivalent_performance_budget','FigV03_Supplementary_diagnostics')

def study_config(args):
    return leather_config(SimpleNamespace(mode=args.mode,repeats=args.leather_repeats,feature_repeats=args.leather_feature_repeats,processes=args.processes,bootstrap=args.bootstrap,time_points=12,min_runs=8,max_runs=45,init_runs=6,deep_stride=2,deep_epochs=70,predictions=False,no_predictions=args.no_predictions))

def study_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8');tmp.replace(path)

def study_record_code_extension(base):
    # Preserve the original full-run source hash while recording the revised
    # script used for the explicitly recomputed stages.
    mf=Path(base)/'study_manifest.json'
    if not mf.is_file():return
    record=json.loads(mf.read_text(encoding='utf-8'))
    current=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    if record.get('script_sha256')!=current:
        record['previous_script_sha256']=record.get('script_sha256')
        record['script_sha256']=current
        record['code_extension_note']='Only the explicitly requested Hybrid/native-pairing and validation stages were recomputed; unchanged predictor, transfer, density and feature stages retain their archived outputs.'
        study_json(mf,record)


def study_leather_prepare(path,folder):
    global LEATHER_SOURCE,DATA
    LEATHER_SOURCE=Path(path).resolve();DATA=folder/'audit';DATA.mkdir(parents=True,exist_ok=True)
    source=find_leather_workbook()
    if not (DATA/'leather_records.csv').is_file():rebuild_canonical_data()
    z=raw_leather();d,settings=ms_build_dataset(z)
    if (len(z),len(d),len(settings))!=(3748,3745,59):raise ValueError('Unexpected leather dataset dimensions')
    return source,d,settings

def study_leather_report(folder,c):
    ra=pd.read_csv(folder/'raw'/'predictor_scores.csv');rb=pd.read_csv(folder/'raw'/'transfer_scores.csv')
    keys=['repeat','fold','strategy','predictor','n_runs','n_timepoints']
    common=ra.merge(rb[rb.strategy=='Random'],on=keys,suffixes=('_a','_b'),validate='one_to_one')
    if common.empty or not np.allclose(common.r2_macro_a,common.r2_macro_b,rtol=0,atol=1e-11):raise AssertionError('Random baseline disagreement')
    ap=pd.read_csv(folder/'raw'/'native_selection.csv');bp=pd.read_csv(folder/'raw'/'transfer_selection.csv')
    paths=ap.merge(bp,on=['repeat','fold','strategy','step'],suffixes=('_n','_t'),validate='one_to_one')
    if len(paths)!=len(bp) or not np.array_equal(paths.selected_run_n,paths.selected_run_t):raise AssertionError('Native vs transfer query path mismatch')
    leather_report(folder,c)
    table=folder/'tables';native=pd.read_csv(table/'oof_native.csv')
    native=native[(native.predictor=='ET') & native.strategy.isin(['Random','K-center','Hybrid'])]
    # ET is retained as a common reference for the dense budget-matching
    # analysis; Hybrid's primary acquisition-associated predictor is Committee.
    refs=(20,25,30,35,40) if c.mode=='full' else (8,10)
    eq=report_equal_budget(native,refs);report_csv(table/'equal_performance_per_repeat.csv',eq)
    summ=report_csv(table/'equal_performance_summary.csv',report_savings_summary(eq,c.bootstrap))
    report_plot_savings(folder,summ,'Fig08_Equivalent_performance_budget','Common ET reference predictor; dense budget grid; first and sustained matches')
    (folder/'COMPLETE.txt').write_text('SMOKE ONLY; NOT paper results.\n' if c.mode=='smoke' else 'All leather stages completed from original Excel.\n',encoding='utf8')

def study_check_folder(folder,kind):
    figures=LEATHER_FIGURES if kind=='leather' else BB_FIGURES
    stages=(*LEATHER_CORE_STAGES,'hybrid_ablation','feature') if kind=='leather' else ('predictor','native','transfer','feature')
    required=['COMPLETE.txt','tables/inference_native.csv','tables/inference_transfer.csv','tables/feature_drop_importance.csv','tables/equal_performance_summary.csv']
    required += [f'tables/{prefix}_{stage}.csv' for stage in stages for prefix in ('oof','curve')]
    if kind=='leather':required+=['paper_manifest.json','audit/leather_records.csv','audit/leather_run_audit.csv','audit/outer_splits.csv']+[f'raw/{stage}_scores.csv' for stage in stages]+[f'raw/{stage}_selection.csv' for stage in stages]
    else:required+=['manifest.json','audit/source_rows.csv','audit/outer_splits.csv','raw/scores.csv','raw/selection.csv']
    required += [f'figures/{name}.{ext}' for name in figures for ext in ('png','svg','pdf')]+[f'figures/{name}_PlotData.xlsx' for name in figures]
    missing=[x for x in required if not (folder/x).is_file() or (folder/x).stat().st_size==0]
    if missing:raise RuntimeError(f'{kind} output incomplete: '+', '.join(missing))
    return {'folder':str(folder),'figures':len(figures),'required_files_checked':len(required),'status':'complete'}

def study_main():
    parser=argparse.ArgumentParser(description='Gasification study: full three-task study from two original Excel workbooks (including manuscript and supplementary outputs)')
    parser.add_argument('--leather-data',default=str(ROOT/'Leather Waste Gasification Data(3).xlsx'))
    parser.add_argument('--bubbling-data',default=str(ROOT/'Bubbling Bed Biomass Gasification Dataset(2).xlsx'))
    parser.add_argument('--output',default='');parser.add_argument('--mode',choices=('smoke','full'),default='full')
    parser.add_argument('--leather-repeats',type=int,default=16);parser.add_argument('--leather-feature-repeats',type=int,default=8)
    parser.add_argument('--repeats',type=int,default=8);parser.add_argument('--feature-repeats',type=int,default=8)
    parser.add_argument('--bootstrap',type=int,default=2500);parser.add_argument('--processes',type=int,default=4)
    parser.add_argument('--resume',action='store_true');parser.add_argument('--no-predictions',action='store_true',help='Omit optional leather held-out diagnostic prediction archives; all statistics still saved')
    parser.add_argument('--selftest',action='store_true',help='Real-workbook full-path small-budget smoke test; not paper results')
    parser.add_argument('--allow-code-extension',action='store_true',help='Explicitly permit a controlled stage-only code revision when all data/config/package fingerprints are unchanged')
    parser.add_argument('--internal-stage',choices=(*LEATHER_ALL_STAGES,'composition','GY','manuscript_report'),default='',help=argparse.SUPPRESS)
    args=parser.parse_args()
    global ALLOW_CODE_EXTENSION
    ALLOW_CODE_EXTENSION=bool(args.allow_code_extension)
    if args.selftest:args.mode='smoke'
    if args.processes<1 or args.bootstrap<50 or not 1<=args.feature_repeats<=args.repeats or not 1<=args.leather_feature_repeats<=args.leather_repeats:parser.error('Invalid repeats, bootstrap or worker count')
    args.leather_data=str(Path(args.leather_data).expanduser().resolve());args.bubbling_data=str(Path(args.bubbling_data).expanduser().resolve())
    base=Path(args.output).expanduser().resolve() if args.output else ROOT/'outputs'/('Gasification_FULL' if args.mode=='full' else 'Gasification_SMOKE')
    base.mkdir(parents=True,exist_ok=True);folder=base/'leather_main';c=study_config(args);leather_validate(c)
    if args.internal_stage:
        stage=args.internal_stage
        if stage=='manuscript_report':
            if ALLOW_CODE_EXTENSION:study_record_code_extension(base)
            print(json.dumps(generate_manuscript_outputs(base),indent=2),flush=True)
            return
        if stage in BB_TASKS:
            bb_run(Path(args.bubbling_data),base/'bubbling_validation'/stage,bb_config(args.mode,args.repeats,args.feature_repeats,args.bootstrap,stage),1 if args.mode=='smoke' else args.processes,args.resume)
            study_check_folder(base/'bubbling_validation'/stage,stage)
            if ALLOW_CODE_EXTENSION:study_record_code_extension(base)
            return
        source,d,settings=study_leather_prepare(args.leather_data,folder);ms_manifest(folder,c,source)
        if stage in (*LEATHER_CORE_STAGES,'hybrid_ablation'):ms_stage_parallel(stage,d,settings,c,folder,resume=args.resume)
        elif stage=='feature':leather_feature_stage(d,settings,c,folder,resume=args.resume)
        elif stage=='report':study_leather_report(folder,c);study_check_folder(folder,'leather')
        if ALLOW_CODE_EXTENSION:study_record_code_extension(base)
        return
    import subprocess
    packages={p:importlib.metadata.version(p) for p in ('numpy','pandas','scipy','scikit-learn','xgboost','lightgbm','catboost','torch','matplotlib','joblib','openpyxl')}
    source,d,settings=study_leather_prepare(args.leather_data,folder)
    print(f'[Gasification study] Leather: 3748 raw rows, {len(d)} run-time decisions, {len(settings)} reconstructed conditions',flush=True)
    splits=ms_outer_splits(d,c)
    for task in BB_TASKS:
        a,b=bb_load(Path(args.bubbling_data),task=task);print(f'[Gasification study] {task}: {len(a)} rows, {len(b)} condition groups',flush=True)
        if args.selftest:bb_firewall_test(Path(args.bubbling_data),task)
    cc=_ms_asdict(c);cc.pop('processes',None)
    protocol=json.loads(json.dumps(dict(study=STUDY_NAME,mode=args.mode,script_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),leather_sha256=report_hash(source),bubbling_sha256=report_hash(args.bubbling_data),leather=cc,bubbling={task:bb_config(args.mode,args.repeats,args.feature_repeats,args.bootstrap,task) for task in BB_TASKS},packages=packages)))
    mf=base/'study_manifest.json'
    if mf.exists():
        previous=json.loads(mf.read_text(encoding='utf8'))
        if previous!=protocol:
            old=dict(previous);new=dict(protocol)
            for extra in ('previous_script_sha256','code_extension_note'):
                old.pop(extra,None);new.pop(extra,None)
            old_hash=old.pop('script_sha256',None);new_hash=new.pop('script_sha256',None)
            if not (ALLOW_CODE_EXTENSION and old==new and old_hash!=new_hash):
                raise RuntimeError('Output directory contains a different protocol or script. Choose a fresh --output folder.')
            protocol['previous_script_sha256']=old_hash
            protocol['code_extension_note']='Report comparison uses the shared anchor budgets; completed numeric stages were resumed.'
    study_json(mf,protocol)
    for marker in ('ALL_TASKS_COMPLETE.txt','TRAINING_COMPLETE.txt'):
        (base/marker).unlink(missing_ok=True)
    report_csv(folder/'audit'/'outer_splits.csv',[dict(repeat=r,fold=f,train_ids=';'.join(map(str,tr)),test_ids=';'.join(map(str,te))) for r,f,tr,te in splits])
    archive=base/'source_archive';archive.mkdir(exist_ok=True);shutil.copyfile(__file__,archive/Path(__file__).name)
    cmd=[sys.executable,str(Path(__file__).resolve()),'--mode',args.mode,'--leather-data',args.leather_data,'--bubbling-data',args.bubbling_data,'--output',str(base),'--leather-repeats',str(args.leather_repeats),'--leather-feature-repeats',str(args.leather_feature_repeats),'--repeats',str(args.repeats),'--feature-repeats',str(args.feature_repeats),'--bootstrap',str(args.bootstrap),'--processes',str(args.processes)]
    if args.resume:cmd.append('--resume')
    if args.allow_code_extension:cmd.append('--allow-code-extension')
    if args.no_predictions:cmd.append('--no-predictions')
    stages=[*LEATHER_ALL_STAGES,'composition','GY']+(['manuscript_report'] if args.mode=='full' else []);done=[]
    study_json(base/'progress.json',{'completed_stages':done,'remaining_stages':stages,'mode':args.mode})
    for stage in stages:
        if stage=='manuscript_report':break
        print(f'[Gasification study] START {stage}',flush=True)
        subprocess.run(cmd+['--internal-stage',stage],check=True)
        done.append(stage);study_json(base/'progress.json',{'completed_stages':done,'remaining_stages':[x for x in stages if x not in done],'mode':args.mode})
        print(f'[Gasification study] FINISHED {stage}',flush=True)
    report={'leather_main':study_check_folder(folder,'leather')}
    for task in BB_TASKS:report[task]=study_check_folder(base/'bubbling_validation'/task,task)
    study_json(base/'output_completeness.json',report)
    if args.mode=='full':
        (base/'TRAINING_COMPLETE.txt').write_text('All three training and task-level reporting paths passed checks.\n',encoding='utf8')
        print('[Gasification study] START manuscript_report',flush=True)
        paper=generate_manuscript_outputs(base)
        report['manuscript']=paper
        done.append('manuscript_report')
        study_json(base/'progress.json',{'completed_stages':done,'remaining_stages':[],'mode':args.mode})
        study_json(base/'output_completeness.json',report)
    (base/'ALL_TASKS_COMPLETE.txt').write_text('SMOKE ONLY; not paper results. All three tasks passed output checks.\n' if args.mode=='smoke' else 'FULL STUDY COMPLETE: all three tasks, manuscript and supplementary outputs passed checks.\n',encoding='utf8')
    print('[Gasification study] ALL TASKS COMPLETE:',base,flush=True)



# Manuscript statistics and figure generation
import argparse, hashlib, json, zipfile, shutil, io, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator

TASKS={'leather':'leather_main','composition':'bubbling_validation/composition','GY':'bubbling_validation/GY'}
TARGETS={'leather':['H2','CO','CO2','CH4'],'composition':['H2','CO','CO2','CH4'],'GY':['GY']}
LABEL={'leather':'Leather waste','composition':'Bubbling bed: composition','GY':'Bubbling bed: GY'}
MODELS=['ET','CatBoost','RF','LGBM','XGB','GBRT','MLP','GRU','LSTM']
METHODS=['Random','K-center','GPR-MaxVar','GPR-ALC','RF-Variance','QBC','EMCM','iGS','RD-iGS','Hybrid']
ADAPT={'RF-Variance','QBC','EMCM','iGS','RD-iGS','Hybrid'}
NATIVE={'K-center':'ET','GPR-MaxVar':'GPR','GPR-ALC':'GPR','RF-Variance':'RF','QBC':'Committee','EMCM':'Ridge','iGS':'Ridge','RD-iGS':'Ridge','Hybrid':'Committee'}
POLICIES=['selector_only','predictor_only','both']; PLABEL={'selector_only':'Selector only','predictor_only':'Predictor only','both':'Both'}
PC=['#0072B2','#D55E00','#009E73']; PALETTE=['#555555','#0072B2','#CC79A7','#AA4499','#999933','#009E73','#D55E00','#56B4E9','#332288','#E69F00']
MC=dict(zip(METHODS,PALETTE)); LC=dict(zip(MODELS,PALETTE[1:])); DASH=['-','--','-.',':',(0,(5,2)),(0,(3,1,1,1)),(0,(1,1)),(0,(6,2,1,2)),(0,(2,2,5,2)),(0,(4,1))]
def manuscript_plot_style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,'axes.titlesize':11,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':True})

class Study:
    def __init__(self,p,allow_training_complete=False):
        self.p=Path(p);self.z=None
        if self.p.is_file():
            self.z=zipfile.ZipFile(self.p); self.names=set(self.z.namelist()); candidates=[n for n in self.names if n.endswith('ALL_TASKS_COMPLETE.txt')]
            if len(candidates)!=1:raise ValueError('Expected exactly one complete study in archive')
            self.root=candidates[0].rsplit('/',1)[0]+'/'
        else:
            marker='TRAINING_COMPLETE.txt' if allow_training_complete else 'ALL_TASKS_COMPLETE.txt'
            c=[self.p/marker] if (self.p/marker).is_file() else list(self.p.rglob(marker))
            if len(c)!=1:raise ValueError('Expected exactly one complete study directory')
            self.root=c[0].parent
        self.manifest=json.loads(self.read('study_manifest.json'))
        marker='TRAINING_COMPLETE.txt' if allow_training_complete and self.z is None else 'ALL_TASKS_COMPLETE.txt'
        if self.manifest['mode']!='full' or 'SMOKE' in self.read(marker).decode().upper():raise ValueError('Only full results are accepted')
        for t in TASKS:self.read(TASKS[t]+'/COMPLETE.txt')
    def read(self,n):
        return self.z.read(self.root+n) if self.z else (self.root/n).read_bytes()
    def files(self,prefix):
        if self.z:return sorted(n[len(self.root):] for n in self.names if n.startswith(self.root+prefix) and not n.endswith('/'))
        return sorted(str(n.relative_to(self.root)).replace('\\','/') for n in (self.root/prefix).rglob('*') if n.is_file())
    def table(self,t,n):return pd.read_csv(io.BytesIO(self.read(TASKS[t]+'/tables/'+n+'.csv')))
    def close(self):
        if self.z:self.z.close()

def write_csv(df,p):
    p.parent.mkdir(parents=True,exist_ok=True);df.to_csv(p,index=False,encoding='utf-8-sig')

def interval(v,seed=87231):
    v=np.asarray(v,float);v=v[np.isfinite(v)]
    if not len(v):return (np.nan,np.nan,np.nan,0)
    rng=np.random.default_rng(seed);b=v[rng.integers(len(v),size=(5000,len(v)))].mean(axis=1)
    return (v.mean(),*np.quantile(b,[.025,.975]),len(v))

def summary(df,keys,val):
    rows=[]
    for k,d in df.groupby(keys,sort=True,dropna=False):
        k=k if isinstance(k,tuple) else (k,);m,l,h,n=interval(d[val]);rows.append(dict(zip(keys,k))|dict(mean=m,lo=l,hi=h,n_repeats=n))
    return pd.DataFrame(rows)

def save(fig,out,name,data):
    folder=out/'figures';folder.mkdir(parents=True,exist_ok=True)
    for ext in ('png','svg','pdf'):fig.savefig(folder/f'{name}.{ext}',dpi=350,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    for sheet,df in data.items():write_csv(df,out/'plot_data'/name/(sheet+'.csv'))
    # A workbook is an additional convenience; the CSV files are authoritative.
    with pd.ExcelWriter(folder/f'{name}_PlotData.xlsx',engine='openpyxl') as w:
        for sheet,df in data.items():df.to_excel(w,sheet_name=sheet[:31],index=False)

def line(ax,q,key,labels,colors,metric='r2_macro',legend=False):
    q=q[q.metric==metric];values=[]
    for i,m in enumerate(labels):
        d=q[q[key]==m].sort_values('n_runs');
        if d.empty:continue
        x=d.n_runs.to_numpy(float);y=d['mean'].to_numpy(float);lo=d.ci95_lo.to_numpy(float);hi=d.ci95_hi.to_numpy(float)
        ax.plot(x,y,label=m,color=colors[m],ls=DASH[i%len(DASH)],lw=1.7,marker='o' if len(x)<15 else None,ms=3)
        ax.fill_between(x,lo,hi,color=colors[m],alpha=.07,lw=0);values.extend([*lo,*hi])
    if values:
        a,b=np.nanmin(values),np.nanmax(values);pad=max(.015,(b-a)*.08);ax.set_ylim(a-pad,b+pad)
    ax.set(xlabel='Training conditions',ylabel='Macro $R^2$' if metric=='r2_macro' else '$R^2$');ax.grid(alpha=.16);ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=6))
    if legend:ax.legend(ncol=2,frameon=False)

def heat(ax,m,fmt='.3f',cmap='RdBu_r',div=True,label=''):
    a=m.to_numpy(float);v=max(abs(np.nanmin(a)),abs(np.nanmax(a)),.001)
    kw={'norm':TwoSlopeNorm(vmin=-v,vcenter=0,vmax=v)} if div else {'vmin':float(np.nanmin(a)),'vmax':float(np.nanmax(a))+1e-12}
    im=ax.imshow(a,aspect='auto',cmap=cmap,**kw)
    ax.set_xticks(range(len(m.columns)),m.columns,rotation=40,ha='right');ax.set_yticks(range(len(m.index)),m.index)
    for i in range(len(m.index)):
        for j in range(len(m.columns)):
            if np.isfinite(a[i,j]):
                rgba=im.cmap(im.norm(a[i,j]));lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2];ax.text(j,i,format(a[i,j],fmt),ha='center',va='center',fontsize=7.5,color='white' if lum<.48 else '#202020')
    ax.figure.colorbar(im,ax=ax,fraction=.035,pad=.03,label=label);return im

def errorbars(ax,d,x='mean',lo='lo',hi='hi',labels='strategy',color=None):
    d=d.reset_index(drop=True);y=np.arange(len(d));v=d[x].to_numpy(float);l=d[lo].to_numpy(float);h=d[hi].to_numpy(float)
    ax.barh(y,v,color=color or [MC.get(x,'#0072B2') for x in d[labels]],alpha=.9)
    ax.errorbar(v,y,xerr=np.vstack([np.maximum(0,v-l),np.maximum(0,h-v)]),fmt='none',ecolor='#303030',capsize=2,lw=.8)
    ax.set_yticks(y,d[labels]);ax.axvline(0,color='.4',lw=.8);ax.grid(axis='x',alpha=.15)

def calculate(st):
    results={};audits=[]
    for t in TASKS:
        o={s:st.table(t,'oof_'+s) for s in ('predictor','native','transfer','feature')+ (('density','hybrid_ablation') if t=='leather' else ())}
        for stage,a in o.items():
            if a.duplicated(['repeat','strategy','predictor','n_runs','n_timepoints']).any():raise AssertionError('Duplicate OOF case')
            expected={'leather':59,'composition':261,'GY':191}[t]
            if not (a.n_test_runs==expected).all():raise AssertionError('Incomplete OOF coverage')
            errs=[]
            for g in TARGETS[t]:
                sst=a['run_sum_y2_'+g]-a['run_sum_y_'+g]**2/a.n_test_runs;calc=1-a['run_sum_sse_'+g]/sst
                err=np.max(np.abs(calc-a['r2_'+g]));errs.append(err)
            macro=a[['r2_'+g for g in TARGETS[t]]].mean(axis=1)
            err=max(max(errs),float(np.max(np.abs(macro-a.r2_macro))))
            if not np.isfinite(err) or err>1e-9:raise AssertionError('OOF score mismatch')
            audits.append(dict(task=t,stage=stage,rows=len(a),groups=expected,max_r2_error=err))
        a=o['transfer'];grid=st.manifest['leather']['anchor_budgets'] if t=='leather' else st.manifest['bubbling'][t]['anchors'];a=a[a.n_runs.isin(grid)]
        ix=['repeat','predictor','n_runs'];base=a[a.strategy=='Random'][ix+['r2_macro']].rename(columns={'r2_macro':'baseline'});p=a[a.strategy!='Random'].merge(base,on=ix,validate='many_to_one');p['delta']=p.r2_macro-p.baseline
        rows=[]
        for key,g in p.groupby(['repeat','strategy','predictor']):
            g=g.sort_values('n_runs');x=g.n_runs.to_numpy(float);y=g.delta.to_numpy(float)
            if list(x)!=list(grid):raise AssertionError('Unmatched AULC grid')
            area=np.sum(np.diff(x)*(y[1:]+y[:-1])/2)/(x[-1]-x[0]);rows.append(dict(zip(['repeat','strategy','predictor'],key),delta_aulc=area))
        areas=pd.DataFrame(rows);matrix=summary(areas,['strategy','predictor'],'delta_aulc');perrep=areas.groupby(['repeat','strategy'],as_index=False).delta_aulc.mean();gain=summary(perrep,['strategy'],'delta_aulc')
        # Compare the identical selection at common observed budgets, not unrelated maxima.
        n=o['native'];c=o['transfer'];n=n[n.strategy!='Random'];c=c[(c.strategy!='Random')&(c.predictor=='ET')]
        pairs_all=n.merge(c,on=['repeat','strategy','n_runs','n_timepoints'],suffixes=('_native','_ET'),validate='many_to_one')
        pairs_all['delta_ET_minus_native']=pairs_all.r2_macro_ET-pairs_all.r2_macro_native
        # The main method-associated comparison retains only each strategy's
        # declared primary predictor family. Hybrid's extra ET arm is reserved
        # for the common-reference dense-budget analysis.
        pairs=pairs_all[pairs_all.apply(lambda q:NATIVE.get(q.strategy)==q.predictor_native,axis=1)].copy()
        comparisons=summary(pairs,['strategy','predictor_native','n_runs'],'delta_ET_minus_native');absmean=pairs.groupby(['strategy','predictor_native','n_runs'],as_index=False)[['r2_macro_native','r2_macro_ET']].mean();comparisons=comparisons.merge(absmean,on=['strategy','predictor_native','n_runs'],validate='one_to_one')
        f=st.table(t,'feature_per_repeat_deltas');full=6 if t=='leather' else 9;f=f[(f.n_runs>f.n_runs.min())&(f.base_strategy.isin(['K-center','iGS','EMCM']))].copy();blocks=[]
        for pol in POLICIES:
            if pol=='selector_only':d=f[(f.predictor_features==full)&(f.selector_features<full)].copy();d['n_features']=d.selector_features
            elif pol=='predictor_only':d=f[(f.selector_features==full)&(f.predictor_features<full)].copy();d['n_features']=d.predictor_features
            else:d=f[(f.selector_features==f.predictor_features)&(f.selector_features<full)].copy();d['n_features']=d.selector_features
            d['policy']=pol;blocks.append(d)
        feature=pd.concat(blocks,ignore_index=True);rep=feature.groupby(['repeat','policy','n_features'],as_index=False).delta_macro.mean();base0=pd.DataFrame([(r,p,full,0.) for r in sorted(rep.repeat.unique()) for p in POLICIES],columns=rep.columns);rep=pd.concat([rep,base0],ignore_index=True);fc=summary(rep,['policy','n_features'],'delta_macro')
        asym=rep.pivot(index=['repeat','n_features'],columns='policy',values='delta_macro').reset_index();asym['selector_minus_predictor']=asym.selector_only-asym.predictor_only;asymstat=summary(asym,['n_features'],'selector_minus_predictor')
        native_primary=st.table(t,'inference_native')
        native_primary=native_primary[native_primary.apply(lambda q:NATIVE.get(q.strategy)==q.predictor,axis=1)]
        results[t]=dict(oof=o,areas=areas,matrix=matrix,gain=gain,comparisons=comparisons,feature=fc,asymmetry=asymstat,feature_repeat=rep,paired_native_ET=pairs_all[['repeat','strategy','predictor_native','n_runs','r2_macro_native','r2_macro_ET','delta_ET_minus_native']],drop=st.table(t,'feature_drop_importance'),saving=st.table(t,'equal_performance_summary'),saving_repeat=st.table(t,'equal_performance_per_repeat'),curves={s:st.table(t,'curve_'+s) for s in o},native=native_primary,hybrid_ablation=o.get('hybrid_ablation',pd.DataFrame()),hybrid_ablation_inference=st.table(t,'inference_hybrid_ablation') if t=='leather' else pd.DataFrame(),hybrid_ablation_random_inference=st.table(t,'inference_hybrid_ablation_vs_random') if t=='leather' else pd.DataFrame())
    return results,pd.DataFrame(audits)

def schematic(out):
    fig,ax=plt.subplots(figsize=(11,4.8));ax.set(xlim=(0,12),ylim=(0,5));ax.axis('off')
    nodes=[(0.2,3.5,2.5,.9,'Historical data\nCondition grouping','#E8EFF5'),(3.3,3.5,2.5,.9,'Outer split\nCandidate pool / test','#E8EFF5'),(6.4,3.5,2.5,.9,'Shared initial set\nQuery only selected labels','#E8EFF5'),(9.5,3.5,2.3,.9,'Held-out conditions\nNever queried','#F2E8E4'),(.4,1.7,3.4,.9,'A  Random sampling\nNine general predictors','#E5F1F5'),(4.3,1.7,3.4,.9,'B  Method-associated pairing\nAcquisition-linked predictor family','#E5F1F5'),(8.2,1.7,3.4,.9,'C  Full selector–predictor crossing\nNine general predictors','#E5F1F5'),(2.4,.25,7.2,.85,'Condition-weighted OOF scores • learning curves • paired gains\nHybrid U/C/D ablation • temporal budgets • equivalent-performance budgets','#E9F1E7')]
    for x,y,w,h,txt,color in nodes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.05',fc=color,ec='#657481',lw=1));ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=9.5)
    def arrow(x,y,a,b):ax.annotate('',xy=(a,b),xytext=(x,y),arrowprops=dict(arrowstyle='->',lw=1.1,color='#62717C'))
    arrow(2.7,3.95,3.3,3.95);arrow(5.8,3.95,6.4,3.95)
    for x in (2.1,6,9.9):arrow(7.65,3.5,x,2.65);arrow(x,1.7,6,1.1)
    # Route the held-out set directly to the shared evaluation, never to a fitting arm.
    ax.plot([11.8,11.92,11.92],[3.95,3.95,.67],color='#62717C',lw=1.1);arrow(11.92,.67,9.65,.67);ax.text(11.78,1.12,'evaluation only',fontsize=8,rotation=90,ha='right',va='bottom')
    save(fig,out,'Fig01_Study_workflow',{'protocol':pd.DataFrame({'stage':['A','B','C'],'selection':['Random','All strategies','All strategies'],'prediction':['Nine general predictors','Acquisition-associated predictor family','Nine general predictors']})})

def main_figs(st,R,out):
    L=R['leather'];schematic(out)
    q=L['curves']['predictor'];fig,ax=plt.subplots(figsize=(8.8,4.7),layout='constrained');line(ax,q,'predictor',MODELS,LC,legend=True);ax.set_title('Random condition selection');save(fig,out,'Fig02_Predictor_sample_efficiency',{'macro':q[q.metric=='r2_macro']})
    # Temporal budget: two panels, same total measurement count compared only at measured configurations.
    q=L['curves']['density'];q=q[q.metric=='r2_macro'].copy();fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained');levels=['4','6','8','12','24','all'];q['n_timepoints']=q.n_timepoints.astype(str)
    for m in ('Random','K-center'):
        for k in (10,20,30,40):
            d=q[(q.strategy==m)&(q.n_runs==k)].set_index('n_timepoints').reindex(levels);axs[0].plot(range(len(levels)),d['mean'],label=f'{m}, {k}',color=MC[m],ls=DASH[(10,20,30,40).index(k)],marker='o',ms=3,lw=1.5)
    axs[0].set_xticks(range(len(levels)),levels);axs[0].set(xlabel='Time points per condition',ylabel='Macro $R^2$',title='(a) Temporal sampling density');axs[0].legend(ncol=2,frameon=False,fontsize=7.3);axs[0].grid(alpha=.15)
    a=L['oof']['density'].copy();a['n_points_num']=pd.to_numeric(a.n_timepoints,errors='coerce');a=a[a.n_points_num.notna()].copy();a['total_points']=(a.n_runs*a.n_points_num).astype(int);a['allocation']=a.n_runs.astype(str)+' × '+a.n_points_num.astype(int).astype(str);fixed=a[a.total_points.isin([120,240])];fstat=summary(fixed,['total_points','strategy','n_runs','allocation'],'r2_macro')
    budget_ls={120:(0,(1.2,1.35)),240:'-'}
    for (b,m),d in fstat.groupby(['total_points','strategy']):
        d=d.sort_values('n_runs');axs[1].errorbar(d.n_runs,d['mean'],yerr=[d['mean']-d.lo,d.hi-d['mean']],marker='o',ms=4,capsize=2,lw=1.7,color=MC[m],ls=budget_ls[int(b)],label=f'{m}, {b} points')
    axs[1].set(xlabel='Training conditions',ylabel='Macro $R^2$',title='(b) Fixed total measurement budget')
    # Errorbar legend samples are short and include caps, so a default dash looks solid.
    proxies=[Line2D([0],[0],color=MC[m],lw=1.8,ls=budget_ls[b],marker='o',ms=4.5) for b in (120,240) for m in ('K-center','Random')]
    axs[1].legend(proxies,[f'{m}, {b} points' for b in (120,240) for m in ('K-center','Random')],frameon=False,fontsize=8,handlelength=3.8,loc='lower right');axs[1].grid(alpha=.15);save(fig,out,'Fig03_Measurement_budget',{'density':q,'fixed_budget':fstat,'fixed_repeat':fixed[['repeat','strategy','n_runs','n_points_num','total_points','allocation','r2_macro']]})
    fig,axs=plt.subplots(1,2,figsize=(13.5,5.1),gridspec_kw={'width_ratios':[1,2]},layout='constrained');n=L['native'].sort_values('delta_aulc_mean');errorbars(axs[0],n,x='delta_aulc_mean',lo='ci95_lo',hi='ci95_hi');axs[0].set(xlabel='Paired $\\Delta$AULC',title='(a) Acquisition-associated predictor family');m=L['matrix'].pivot(index='strategy',columns='predictor',values='mean').reindex(index=METHODS[1:],columns=MODELS);heat(axs[1],m,label='Paired $\\Delta$AULC');axs[1].set_title('(b) Full selector–predictor crossing');save(fig,out,'Fig04_Selection_and_prediction',{'matched_native':n,'transfer_gain':L['matrix'],'transfer_repeat':L['areas']})
    q=L['curves']['transfer'];q=q[(q.predictor=='ET')&(q.metric=='r2_macro')];fig,axs=plt.subplots(1,2,figsize=(12,4.7),layout='constrained');line(axs[0],q,'strategy',METHODS,MC,legend=True);axs[0].set_title('(a) Shared ExtraTrees predictor, common anchors');s=L['saving'].query("definition=='sustained'").copy();
    for m,d in s.groupby('strategy'):
        d=d.sort_values('reference_budget');v=d.conditional_mean_saving_fraction.to_numpy(float)*100;lo=d.ci95_lo.to_numpy(float)*100;hi=d.ci95_hi.to_numpy(float)*100;axs[1].errorbar(d.reference_budget,v,yerr=[np.maximum(0,v-lo),np.maximum(0,hi-v)],marker='o',ms=4,capsize=2,label=m,color=MC[m]);
        for row in d.itertuples():
            if row.n_attained<row.n_repeats and np.isfinite(row.conditional_mean_saving_fraction):axs[1].annotate(f'{row.n_attained}/{row.n_repeats}',(row.reference_budget,100*row.conditional_mean_saving_fraction),xytext=(0,10 if m=='K-center' else -12),textcoords='offset points',fontsize=7,ha='center')
    axs[1].axhline(0,color='.5',lw=.8);axs[1].set(xlabel='Random reference budget',ylabel='Conditional saving (%)',title='(b) Sustained performance matching');axs[1].legend(frameon=False);axs[1].grid(alpha=.15);save(fig,out,'Fig05_Equivalent_condition_requirements',{'ET_curves':q,'sustained':s,'all_matches':L['saving_repeat']})
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),gridspec_kw={'width_ratios':[1.1,1]},layout='constrained');d=L['drop'];cols=['drop_delta_'+g for g in TARGETS['leather']]+['drop_delta_r2'];drop=d.groupby('feature')[cols].mean();drop=drop.sort_values('drop_delta_r2',ascending=False);drop.columns=['H₂','CO','CO₂','CH₄','Macro'];heat(axs[0],drop,label='R² loss after deletion');axs[0].set_title('(a) Initial-set drop-column importance');featureplot(axs[1],L['feature']);axs[1].set_title('(b) Feature-count effects');save(fig,out,'Fig06_Feature_requirements',{'drop_importance':drop.reset_index(),'feature_effect':L['feature'],'feature_repeat':L['feature_repeat'],'paired_asymmetry':L['asymmetry']})
    fig,axs=plt.subplots(2,3,figsize=(14.7,8.4),layout='constrained');panels={}
    for i,t in enumerate(('composition','GY')):
        r=R[t];q=r['curves']['transfer'];q=q[(q.predictor=='ET')&(q.metric=='r2_macro')];methods=['Random','K-center','Hybrid','iGS','GPR-MaxVar'];q=q[q.strategy.isin(methods)];line(axs[i,0],q,'strategy',methods,MC,legend=True);axs[i,0].set_title(f'({chr(97+i*3)}) {LABEL[t]}');axs[i,0].set_ylabel('$R^2$' if t=='GY' else 'Macro $R^2$')
        s=r['saving'].query("definition=='sustained' and reference_budget==80").copy().sort_values('conditional_mean_saving_fraction');s['mean']=100*s.conditional_mean_saving_fraction;s['lo']=100*s.ci95_lo;s['hi']=100*s.ci95_hi;errorbars(axs[i,1],s);axs[i,1].set(xlabel='Conditional saving (%)',title=f'({chr(98+i*3)}) Reference: 80 conditions')
        for j,v in enumerate(s.itertuples()):
            if v.n_attained!=v.n_repeats and np.isfinite(v.mean):axs[i,1].annotate(f'{v.n_attained}/{v.n_repeats}',(v.mean,j),xytext=(4,0),textcoords='offset points',fontsize=7,va='center')
        featureplot(axs[i,2],r['feature']);axs[i,2].set_title(f'({chr(99+i*3)}) Feature-count effects');panels.update({t+'_curves':q,t+'_saving':s,t+'_features':r['feature']})
    save(fig,out,'Fig07_Bubbling_bed_validation',panels)

def featureplot(ax,q):
    for pol,col in zip(POLICIES,PC):
        d=q[q.policy==pol].sort_values('n_features');x=d.n_features.to_numpy(float);y=d['mean'].to_numpy(float);ax.plot(x,y,label=PLABEL[pol],color=col,marker='o',lw=1.7);ax.fill_between(x,d.lo.to_numpy(float),d.hi.to_numpy(float),color=col,alpha=.12)
    ax.axhline(0,color='.5',lw=.7);ax.set(xlabel='Retained input features',ylabel='Paired $\\Delta R^2$');ax.set_xticks(sorted(q.n_features.unique()));ax.legend(frameon=False);ax.grid(alpha=.15)

# Supplementary figures retain the observed grids and earlier audited plotting data.
SUPP=[('leather','Fig01_Random_predictors','FigS01_Target_predictor_curves'),('leather','Fig02_Native_active_learning','FigS02_Native_gain_curves'),('leather','Fig03_AL_transfer_learning','FigS03_Target_selection_curves'),('leather','Fig05_Feature_count_effect','FigS04_Method_specific_feature_effects'),('leather','Fig05b_Feature_budget_surfaces','FigS05_Feature_budget_surfaces'),('leather','Fig06_Time_density','FigS06_Temporal_density_details'),('leather','Fig07_Observed_breakpoints','FigS07_Learning_curve_breakpoints'),('leather','Fig09_Hybrid_component_ablation','FigS14_Hybrid_component_ablation'),('composition','FigV01_Bubbling_bed_validation','FigS08_Composition_diagnostics'),('composition','FigV02_Equivalent_performance_budget','FigS09_Composition_matching'),('composition','FigV03_Supplementary_diagnostics','FigS10_Composition_predictors_importance'),('GY','FigV01_Bubbling_bed_validation','FigS11_GY_diagnostics'),('GY','FigV02_Equivalent_performance_budget','FigS12_GY_matching'),('GY','FigV03_Supplementary_diagnostics','FigS13_GY_predictors_importance')]

def organize(st,R,audit,out):
    manuscript_plot_style()
    main=out/'main_text';sup=out/'supplementary';main_figs(st,R,main)
    for t,old,new in SUPP:
        for ext in ('png','svg','pdf'):
            p=sup/'figures'/f'{new}.{ext}';p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(st.read(TASKS[t]+f'/figures/{old}.{ext}'))
        # Export original plotted data as clean CSVs, not the non-numerical metadata sheet.
        x=pd.ExcelFile(io.BytesIO(st.read(TASKS[t]+f'/figures/{old}_PlotData.xlsx')))
        clean_sheets={}
        for i,sheet in enumerate(x.sheet_names):
            if sheet.lower() in ('readme','metadata','about','notes','scope'):continue
            d=pd.read_excel(x,sheet_name=sheet);name=re.sub(r'[^A-Za-z0-9_-]','_',sheet);write_csv(d,sup/'plot_data'/new/(f'{i:02d}_{name}.csv'));clean_sheets[f'{i:02d}_{name}'[:31]]=d
        with pd.ExcelWriter(sup/'figures'/f'{new}_PlotData.xlsx',engine='openpyxl') as w:
            for name,d in clean_sheets.items():d.to_excel(w,sheet_name=name,index=False)
    inventory=[];gains=[];asym=[];saving=[];native=[];bench=[]
    for t,r in R.items():
        folder=sup/'tables'/t
        for name in ['areas','matrix','gain','comparisons','feature','asymmetry','feature_repeat','paired_native_ET','saving','saving_repeat']:write_csv(r[name],folder/(name+'.csv'))
        for n in st.files(TASKS[t]+'/tables/'):
            if n.endswith('.csv'):
                name=Path(n).name;p=folder/'complete'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(st.read(n))
        g=r['gain'].assign(task=t);gains.append(g);a=r['areas'];a=a.assign(adaptive=a.strategy.isin(ADAPT));allrep=a.groupby('repeat').delta_aulc.mean();adrep=a[a.adaptive].groupby('repeat').delta_aulc.mean();v=interval(allrep);w=interval(adrep);bench.append(dict(task=t,all_mean=v[0],all_lo=v[1],all_hi=v[2],adaptive_mean=w[0],adaptive_lo=w[1],adaptive_hi=w[2],positive_combinations=int((r['matrix']['mean']>0).sum()),total_combinations=len(r['matrix'])))
        asym.append(r['asymmetry'].assign(task=t));saving.append(r['saving'].assign(task=t));native.append(r['comparisons'].assign(task=t));
        c=r['curves']['predictor'];k=c.n_runs.max();q=c[(c.n_runs==k)&(c.metric=='r2_macro')];inventory.append(q.assign(task=t))
    write_csv(pd.concat(gains),sup/'tables'/'TableS01_strategy_gain_all_tasks.csv');write_csv(pd.concat(asym),sup/'tables'/'TableS02_paired_feature_asymmetry.csv');write_csv(pd.concat(saving),sup/'tables'/'TableS03_all_performance_matches.csv');write_csv(pd.concat(native),sup/'tables'/'TableS04_acquisition_associated_predictor_vs_ET.csv');write_csv(pd.concat(inventory),sup/'tables'/'TableS05_max_budget_predictors.csv');write_csv(audit,sup/'tables'/'TableS06_OOF_score_audit.csv')
    write_csv(R['leather']['hybrid_ablation_inference'],sup/'tables'/'TableS09_Hybrid_component_ablation_vs_full.csv')
    write_csv(R['leather']['hybrid_ablation_random_inference'],sup/'tables'/'TableS10_Hybrid_component_ablation_vs_random.csv')
    overview=pd.DataFrame([('Leather waste',3748,3745,59,6,4,16,8,6,12,45),('Bubbling-bed composition',278,278,261,9,4,8,8,12,24,200),('Bubbling-bed GY',198,198,191,9,1,8,8,12,24,148)],columns=['task','source_records','model_records','condition_groups','setting_features','targets','core_repeats','feature_repeats','initial_conditions','feature_initial_conditions','maximum_budget']);overview['source_sheet']=['Raw_Data','data of %','data of GY'];overview['target_unit']=['As reported','N2-free vol%','Nm3/kg daf'];overview['folds']=5;overview['test_groups_per_fold']=['11–12','52–53','38–39'];overview['temporal_points_default']=['12','Not applicable','Not applicable'];write_csv(overview,main/'tables'/'Table01_Datasets.csv')
    strategy=pd.DataFrame([
      ('Random','Uniform random selection','No','ET; GPR; RF; Committee; Ridge (paired controls)'),
      ('K-center','Maximize minimum Gower distance to selected conditions','No','ET (reference; model-free acquisition)'),
      ('GPR-MaxVar','Fixed-kernel GP posterior variance','No','GPR family'),
      ('GPR-ALC','Integrated posterior variance reduction','No','GPR family'),
      ('RF-Variance','Prediction disagreement among bootstrap RF models','Yes','RF'),
      ('QBC','Prediction disagreement among ET/RF/Ridge/KNN committee members','Yes','Committee'),
      ('EMCM','Bootstrap Ridge proxy for expected model-change magnitude','Yes','Ridge'),
      ('iGS','Joint input-space and Ridge-predicted-output distance','Yes','Ridge'),
      ('RD-iGS','Cluster-restricted iGS for candidate-pool representativeness','Yes','Ridge'),
      ('Hybrid','0.55 committee uncertainty + 0.30 Gower coverage + 0.15 local density','Yes (uncertainty component)','Committee')
    ],columns=['strategy','acquisition_criterion','uses_acquired_target_labels','scheme_B_predictor_family'])
    write_csv(strategy,main/'tables'/'Table02_Selection_strategies.csv')
    b=pd.DataFrame(bench)
    representative={'leather':('K-center',30),'composition':('Hybrid',80),'GY':('GPR-MaxVar',80)}
    for i,row in b.iterrows():
        t=row.task;method,budget=representative[t]
        r=R[t];s=r['saving'];s=s[(s.definition=='sustained')&(s.strategy==method)&(s.reference_budget==budget)]
        if len(s)!=1:raise AssertionError('Missing or ambiguous representative performance match')
        s=s.iloc[0];f=r['asymmetry'].query('n_features==2')
        if len(f)!=1:raise AssertionError('Missing two-feature contrast')
        f=f.iloc[0]
        for k,v in dict(reference_strategy=method,reference_budget=budget,conditional_saving_fraction=s.conditional_mean_saving_fraction,saving_ci95_lo=s.ci95_lo,saving_ci95_hi=s.ci95_hi,n_attained=s.n_attained,n_reference_repeats=s.n_repeats,two_feature_asymmetry=f['mean'],asymmetry_ci95_lo=f.lo,asymmetry_ci95_hi=f.hi).items():b.loc[i,k]=v
    write_csv(b,main/'tables'/'Table03_Cross_task_gain_summary.csv')

    variables=[]
    for t in TASKS:
        path='audit/leather_records.csv' if t=='leather' else 'audit/source_rows.csv';d=pd.read_csv(io.BytesIO(st.read(TASKS[t]+'/'+path)),keep_default_na=False)
        inputs=['ProcessTemperature_set','AgentType','AgentFlow','SampleType','CatalystType','CatalystRatio','Time'] if t=='leather' else ['C','H','O','Moisture','Ash','ER','Temperature','Bed material','Steam/Biomass']
        cats={'AgentType','SampleType','CatalystType','Bed material'}
        for col in inputs+TARGETS[t]:
            role='target' if col in TARGETS[t] else ('temporal predictor only' if col=='Time' else 'condition input');v=d[col];cat=col in cats
            if cat:desc='; '.join(map(str,sorted(v.unique(),key=str)));lo=hi=mean=sd=np.nan
            else:
                a=pd.to_numeric(v,errors='raise');lo=a.min();hi=a.max();mean=a.mean();sd=a.std();desc=''
            variables.append(dict(task=t,variable=col,role=role,type='categorical' if cat else 'numeric',minimum=lo,maximum=hi,mean=mean,sd=sd,levels=desc,scope='Original audited records; descriptive only'))
    write_csv(pd.DataFrame(variables),sup/'tables'/'TableS07_Variable_ranges.csv')
    hyper=[('ET','95 trees; min_samples_leaf=2; max_features=1.0'),('RF','95 trees; min_samples_leaf=2; max_features=1.0'),('CatBoost','200 iterations; depth=5; learning_rate=0.06; l2_leaf_reg=4; MultiRMSE / RMSE for GY'),('XGB','130 trees; max_depth=3; learning_rate=0.06; subsample=0.85; colsample_bytree=0.9; reg_lambda=5; min_child_weight=3; hist'),('LGBM','190 trees; learning_rate=0.055; num_leaves=15; min_child_samples=8; reg_lambda=4; colsample_bytree=0.9; subsample=0.9; subsample_freq=1'),('GBRT','160 trees; max_depth=2; min_samples_leaf=3; learning_rate=0.055; subsample=0.9'),('MLP','Hidden layers 32,16; ReLU; Adam; alpha=0.08; lr=0.004; max_iter=240; no early stopping'),('GRU','One recurrent layer, 24 hidden units; head 16; AdamW lr=0.003; weight_decay=0.008; 70 epochs; gradient clip 1'),('LSTM','One recurrent layer, 24 hidden units; head 16; AdamW lr=0.003; weight_decay=0.008; 70 epochs; gradient clip 1'),('Ridge','alpha=2.0; standardized input'),('GPR','Matérn length_scale=2; nu=1.5; alpha=0.18; optimizer=None; standardized input/target'),('Committee','ET and RF each 65 trees, leaf=2; Ridge alpha=2; distance-weighted KNN <=5 neighbors; mean prediction')]
    write_csv(pd.DataFrame(hyper,columns=['predictor','fixed_hyperparameters']),sup/'tables'/'TableS08_Predictor_configuration.csv')
    # Keep a tidy writing-oriented fact table, including every matching failure.
    for name,df in [('gain_summary',b),('all_strategy_gains',pd.concat(gains)),('all_sustained_matches',pd.concat(saving).query("definition=='sustained'")),('feature_effects',pd.concat([r['feature'].assign(task=t) for t,r in R.items()])),('native_vs_ET',pd.concat(native)),('max_budget_predictors',pd.concat(inventory))]:write_csv(df,out/'writing_summary'/(name+'.csv'))
    # No silent selection of success-only cases: all matches and nonmatches retained.
    (out/'analysis_scope.txt').write_text('All outputs are retrospective within-dataset comparisons. Bootstrap intervals describe repartition variability, not independent experimental replication. AULC is computed on common observed anchor budgets within each task; tasks differ in budgets and models. Sustained matching requires all later observed points to meet the Random reference; savings conditional on matching and failures retained. Fixed total time-point budget is not equal monetary cost. Selection-feature contrasts use three nonrandom strategies and exclude their common initial budget. Manuscript summaries use recorded predictions from the completed training tasks.\n',encoding='utf8')
    provenance={k:v for k,v in st.manifest.items() if k not in ('version','study')};(out/'input_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf8')
    report={'tasks':list(TASKS),'main_figures':7,'supplementary_figures':len(SUPP),'max_recomputed_r2_error':float(audit.max_r2_error.max()),'oof_rows':int(audit.rows.sum())};(out/'completion.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report,indent=2));print(b.to_string(index=False))


# Integrated manuscript report; no separate script or result archive is needed.
MANUSCRIPT_MAIN_FIGURES=(
    'Fig01_Study_workflow','Fig02_Predictor_sample_efficiency',
    'Fig03_Measurement_budget','Fig04_Selection_and_prediction',
    'Fig05_Equivalent_condition_requirements','Fig06_Feature_requirements',
    'Fig07_Bubbling_bed_validation')
MANUSCRIPT_MAIN_TABLES=('Table01_Datasets','Table02_Selection_strategies','Table03_Cross_task_gain_summary')
MANUSCRIPT_SUPP_TABLES=('TableS01_strategy_gain_all_tasks','TableS02_paired_feature_asymmetry',
    'TableS03_all_performance_matches','TableS04_acquisition_associated_predictor_vs_ET',
    'TableS05_max_budget_predictors','TableS06_OOF_score_audit',
    'TableS07_Variable_ranges','TableS08_Predictor_configuration',
    'TableS09_Hybrid_component_ablation_vs_full','TableS10_Hybrid_component_ablation_vs_random')

def manuscript_check(out):
    required=['completion.json','input_provenance.json','analysis_scope.txt']
    for section,figs,tables in (('main_text',MANUSCRIPT_MAIN_FIGURES,MANUSCRIPT_MAIN_TABLES),
                               ('supplementary',tuple(x[2] for x in SUPP),MANUSCRIPT_SUPP_TABLES)):
        required += [f'{section}/figures/{name}.{ext}' for name in figs for ext in ('png','svg','pdf')]
        required += [f'{section}/figures/{name}_PlotData.xlsx' for name in figs]
        required += [f'{section}/tables/{name}.csv' for name in tables]
        required += [f'{section}/tables/All_tables.xlsx']
        for name in figs:
            if not any((out/section/'plot_data'/name).glob('*.csv')):
                raise RuntimeError('Missing plot source CSVs: '+name)
    required += ['writing_summary/'+n+'.csv' for n in ('gain_summary','all_strategy_gains','all_sustained_matches','feature_effects','native_vs_ET','max_budget_predictors')]
    missing=[n for n in required if not (out/n).is_file() or (out/n).stat().st_size==0]
    if missing:raise RuntimeError('Incomplete manuscript output: '+', '.join(missing))
    info=json.loads((out/'completion.json').read_text(encoding='utf8'))
    if info['main_figures']!=7 or info['supplementary_figures']!=14 or info['max_recomputed_r2_error']>1e-9:
        raise AssertionError('Manuscript report audit failed')
    return dict(status='complete',required_files_checked=len(required),**info)

def manuscript_table_workbooks(out):
    # All CSVs remain authoritative; these workbooks are convenient for writing.
    for section,names in (('main_text',MANUSCRIPT_MAIN_TABLES),('supplementary',MANUSCRIPT_SUPP_TABLES)):
        folder=out/section/'tables'
        with pd.ExcelWriter(folder/'All_tables.xlsx',engine='openpyxl') as w:
            for name in names:
                df=pd.read_csv(folder/(name+'.csv'))
                df.to_excel(w,sheet_name=name.split('_')[0],index=False)

def generate_manuscript_outputs(base):
    import tempfile
    base=Path(base)
    final=base/'paper_results'
    with tempfile.TemporaryDirectory(prefix='.paper_build_',dir=base) as tmp:
        out=Path(tmp)/'paper_results';out.mkdir()
        st=Study(base,allow_training_complete=True)
        try:
            R,audit=calculate(st)
            organize(st,R,audit,out)
            manuscript_table_workbooks(out)
            checked=manuscript_check(out)
        finally:st.close()
        # Only publish a checked report. On resume, replace the previous report as a whole.
        if final.exists():shutil.rmtree(final)
        out.replace(final)
    return checked

# -----------------------------------------------------------------------------
# Additional retrospective analyses: dense ET refits as needed; original outputs read-only.
# Run: python Gasification_study.py --enhance --results <full directory or ZIP>
# -----------------------------------------------------------------------------
def enhancement_ci(values, bootstrap=2500, seed=20261215):
    a=np.asarray(values,dtype=float)
    a=a[np.isfinite(a)]
    if not len(a): return (np.nan,np.nan,np.nan)
    rng=np.random.default_rng(seed)
    draws=a[rng.integers(0,len(a),size=(bootstrap,len(a)))].mean(axis=1)
    return float(a.mean()),float(np.quantile(draws,.025)),float(np.quantile(draws,.975))


def enhancement_check_oof(a, methods, budgets, repeats, points, groups=59):
    a=a[(a.predictor=='ET')&a.strategy.isin(methods)].copy()
    a['n_timepoints']=a.n_timepoints.astype(str)
    a=a[a.n_timepoints.isin([str(x) for x in points]) & a.n_runs.isin(budgets)]
    keys=['repeat','strategy','n_runs','n_timepoints']
    actual=set(map(tuple,a[keys].itertuples(index=False,name=None)))
    expected={(r,s,k,str(m)) for r in range(repeats) for s in methods for k in budgets for m in points}
    if a.duplicated(keys).any() or actual!=expected:
        raise ValueError(f'OOF grid incomplete or duplicated: missing={len(expected-actual)}, unexpected={len(actual-expected)}')
    if not (a.n_test_runs==groups).all(): raise ValueError('Incomplete OOF test group coverage')
    for g in GASES:
        ss=a['run_sum_y2_'+g]-a['run_sum_y_'+g]**2/a.n_test_runs
        calc=1-a['run_sum_sse_'+g]/ss
        if not np.isfinite(calc).all() or not np.allclose(calc,a['r2_'+g],atol=1e-9,rtol=0):
            raise ValueError('R2 audit failed: '+g)
    if not np.allclose(a[['r2_'+g for g in GASES]].mean(axis=1),a.r2_macro,atol=1e-9,rtol=0):
        raise ValueError('Macro R2 audit failed')
    if not np.isfinite(a[['r2_macro']+['mae_'+g for g in GASES]].to_numpy()).all():
        raise ValueError('Nonfinite OOF metrics')
    return a


def enhancement_attainment(native, refs, bootstrap):
    # Each criterion has its own Random reference from the SAME repetition.
    # All-gas and combustible-gas criteria require simultaneous componentwise
    # attainment, not merely a mean or worst-component score.
    criteria={'Macro R2':(['r2_macro'],1),
              **{f'{g} R2':(['r2_'+g],1) for g in GASES},
              **{f'{g} MAE':(['mae_'+g],-1) for g in GASES},
              'Combustible gases R2':(['r2_'+g for g in ('H2','CO','CH4')],1),
              'All gases R2':(['r2_'+g for g in GASES],1),
              'All gases MAE':(['mae_'+g for g in GASES],-1)}
    rows=[]
    for rep,a in native.groupby('repeat'):
        base=a[a.strategy=='Random'].set_index('n_runs')
        for method,b in a[a.strategy!='Random'].groupby('strategy'):
            b=b.sort_values('n_runs');grid=b.n_runs.to_numpy(int)
            for ref in refs:
                for criterion,(cols,direction) in criteria.items():
                    threshold=base.loc[ref,cols].to_numpy(float)
                    vals=b[cols].to_numpy(float)
                    ok=np.all(direction*(vals-threshold)>=-1e-12,axis=1)
                    for definition,mask in [('first',ok),('sustained',np.logical_and.accumulate(ok[::-1])[::-1])]:
                        hit=bool(mask.any()); k=int(grid[np.flatnonzero(mask)[0]]) if hit else np.nan
                        rows.append(dict(repeat=rep,strategy=method,reference_budget=ref,criterion=criterion,definition=definition,
                            attained=hit,matched_budget=k,saving_fraction=(ref-k)/ref,reference_metrics=json.dumps(dict(zip(cols,threshold))),
                            max_evaluated_budget=int(grid[-1])))
    per=pd.DataFrame(rows);summ=[]
    keys=['strategy','reference_budget','criterion','definition']
    for key,q in per.groupby(keys,sort=False):
        hit=q[q.attained];m,lo,hi=enhancement_ci(hit.saving_fraction,bootstrap,ms_seed('extra-attain',*key))
        summ.append(dict(zip(keys,key))|dict(n_repeats=len(q),n_attained=len(hit),attainment_fraction=len(hit)/len(q),
            mean_matched_budget=hit.matched_budget.mean(),conditional_mean_saving_fraction=m,ci95_lo=lo,ci95_hi=hi))
    return per,pd.DataFrame(summ)


def enhancement_coverage(st, native, config, bootstrap):
    raw=st.read('leather_main/audit/leather_records.csv')
    if hashlib.sha256(raw).hexdigest()!=EXPECTED_RECORD_SHA256:raise ValueError('Leather cache SHA256 mismatch')
    d,settings=ms_build_dataset(pd.read_csv(io.BytesIO(raw)))
    if (len(d),len(settings))!=(3745,59):raise ValueError('Unexpected canonical data dimensions')
    splits=pd.read_csv(io.BytesIO(st.read('leather_main/audit/outer_splits.csv')))
    paths=pd.read_csv(io.BytesIO(st.read('leather_main/raw/native_selection.csv')))
    paths=paths[paths.strategy.isin(['Random','K-center','Hybrid'])].copy()
    if paths.duplicated(['repeat','fold','strategy','step']).any():raise ValueError('Duplicate selection path steps')
    if splits.duplicated(['repeat','fold']).any():raise ValueError('Duplicate outer splits')
    expected={(r,f) for r in range(config['repeats']) for f in range(5)}
    if set(map(tuple,splits[['repeat','fold']].itertuples(index=False,name=None)))!=expected:raise ValueError('Incomplete outer partitions')
    rows=[];cats=[];spans=[]
    for split in splits.itertuples(index=False):
        ids=np.array(sorted(map(int,split.train_ids.split(';')))); held=set(map(int,split.test_ids.split(';')))
        if set(ids)&held or set(ids)|held!=set(settings.index):raise ValueError('Invalid held-out partition')
        s=settings.loc[ids,SETTING].copy();dist=leather_gower(s);lookup={int(v):i for i,v in enumerate(ids)}
        a=paths[(paths.repeat==split.repeat)&(paths.fold==split.fold)]
        initials=[]
        for method in ('Random','K-center','Hybrid'):
            p=a[a.strategy==method].sort_values('step');order=p.selected_run.to_numpy(int)
            if list(p.step)!=list(range(1,config['max_runs']+1)) or len(set(order))!=len(order) or not set(order).issubset(set(ids)):
                raise ValueError('Invalid selection trajectory')
            if any(set(map(int,t.split(';')))!=held for t in p.heldout_runs.unique()):raise ValueError('Selection/test split mismatch')
            initials.append(tuple(order[:config['init_runs']]))
            for k in (10,20,30,40,45):
                sel=order[:k];idx=[lookup[int(v)] for v in sel];near=dist[:,idx].min(axis=1)
                # Entire training candidate pool, selected points contribute zero.
                # Fixed denominator at a matched budget permits paired comparison.
                rec=dict(repeat=split.repeat,fold=split.fold,strategy=method,n_runs=k,
                         mean_nearest_gower=float(near.mean()),max_nearest_gower=float(near.max()))
                for col in CATS:
                    full=s[col].fillna('None').astype(str);sub=full.loc[sel]
                    levels=sorted(full.unique());covered=len(set(sub));rec[col+'_level_fraction']=covered/len(levels)
                    for level in levels:
                        cats.append(dict(repeat=split.repeat,fold=split.fold,strategy=method,n_runs=k,feature=col,level=level,
                             candidate_count=int((full==level).sum()),selected_count=int((sub==level).sum()),represented=bool((sub==level).any())))
                for col in NUMS:
                    full=s[col].to_numpy(float);sub=s.loc[sel,col].to_numpy(float);span=np.ptp(full)
                    frac=float(np.ptp(sub)/span) if span>0 else 1.
                    rec[col+'_range_fraction']=frac
                    spans.append(dict(repeat=split.repeat,fold=split.fold,strategy=method,n_runs=k,feature=col,range_fraction=frac))
                rows.append(rec)
        if len(set(initials))!=1:raise ValueError('Non-shared initial prefixes')
    fold=pd.DataFrame(rows);category=pd.DataFrame(cats);span=pd.DataFrame(spans)
    # Fold measures are averaged inside repetition; pooled OOF R2 is separately
    # joined. The bootstrap unit is a whole repeated partition, never a fold.
    keys=['repeat','strategy','n_runs'];rep=fold.groupby(keys,as_index=False).mean(numeric_only=True).drop(columns='fold')
    metrics=[c for c in rep.columns if c not in keys]
    q=native[native.n_runs.isin((10,20,30,40,45))][keys+['r2_macro']]
    rep=rep.merge(q,on=keys,validate='one_to_one');metrics+=['r2_macro']
    base=rep[rep.strategy=='Random'].drop(columns='strategy').rename(columns={m:m+'_random' for m in metrics})
    paired=rep[rep.strategy!='Random'].merge(base,on=['repeat','n_runs'],validate='many_to_one')
    for m in metrics:paired['delta_'+m]=paired[m]-paired[m+'_random']
    stats=[]
    for (method,k),q in paired.groupby(['strategy','n_runs']):
        for m in metrics:
            v,l,h=enhancement_ci(q['delta_'+m],bootstrap,ms_seed('extra-cover',method,k,m))
            stats.append(dict(strategy=method,n_runs=k,metric=m,mean_delta=v,ci95_lo=l,ci95_hi=h,n_repeats=len(q)))
    catrep=category.groupby(['repeat','strategy','n_runs','feature','level'],as_index=False).agg(
        mean_selected_count=('selected_count','mean'),fold_representation_fraction=('represented','mean'),n_eligible_folds=('fold','nunique'))
    catstat=catrep.groupby(['strategy','n_runs','feature','level'],as_index=False).agg(
        mean_selected_count=('mean_selected_count','mean'),representation_fraction=('fold_representation_fraction','mean'),n_repeats=('repeat','nunique'))
    return fold,rep,paired,pd.DataFrame(stats),category,catstat,span


def enhancement_figures(out, attain, cov, catstat):
    manuscript_plot_style()
    colors={'Random':'#666666','K-center':'#0072B2','Hybrid':'#D55E00'}
    # 1. Conditional saving and attainment are reported together.
    names=['Macro R2','H2 R2','H2 MAE','Combustible gases R2','All gases R2','All gases MAE']
    q=attain[(attain.reference_budget==30)&(attain.definition=='sustained')&attain.criterion.isin(names)].copy()
    fig,ax=plt.subplots(1,2,figsize=(10,4.6),layout='constrained');y=np.arange(len(names))
    for j,method in enumerate(('K-center','Hybrid')):
        a=q[q.strategy==method].set_index('criterion').loc[names];yy=y+(j-.5)*.34
        v=a.conditional_mean_saving_fraction.to_numpy()*100;l=a.ci95_lo.to_numpy()*100;h=a.ci95_hi.to_numpy()*100
        ax[0].barh(yy,v,height=.30,color=colors[method],label=method)
        good=np.isfinite(v)&np.isfinite(l)&np.isfinite(h)
        ax[0].errorbar(v[good],yy[good],xerr=np.vstack([np.maximum(0,v[good]-l[good]),np.maximum(0,h[good]-v[good])]),fmt='none',ecolor='0.25',capsize=2,lw=.8)
        ax[1].barh(yy,a.attainment_fraction*100,height=.30,color=colors[method],label=method)
        for yi,(_,r) in zip(yy,a.iterrows()):ax[1].text(r.attainment_fraction*100+1,yi,f'{int(r.n_attained)}/{int(r.n_repeats)}',va='center',fontsize=8)
    ax[0].axvline(0,color='0.4',lw=.8);ax[0].set(xlabel='Conditional mean condition savings (%)',yticks=y,yticklabels=names,title='(a) Condition savings')
    ax[1].set(xlabel='Attainment frequency (%)',yticks=y,yticklabels=[],xlim=(0,117),title='(b) Sustained attainment')
    for a in ax:a.invert_yaxis();a.grid(axis='x',alpha=.15)
    ax[0].legend(frameon=False);save(fig,out,'FigS17_Target_specific_attainment',{'summary':q})
    # 3. Paired coverage differences at identical condition budgets.
    fig,axes=plt.subplots(1,3,figsize=(11,3.6),layout='constrained')
    specs=[('mean_nearest_gower','Difference in mean nearest distance'),('max_nearest_gower','Difference in maximum nearest distance'),('r2_macro','Difference in macro $R^2$')]
    for i,(metric,label) in enumerate(specs):
        a=axes[i]
        for method,g in cov[cov.metric==metric].groupby('strategy'):
            g=g.sort_values('n_runs');x=g.n_runs.to_numpy(float);v=g.mean_delta.to_numpy(float)
            a.plot(x,v,'o-',color=colors[method],label=method,ms=3);a.fill_between(x,g.ci95_lo.to_numpy(float),g.ci95_hi.to_numpy(float),color=colors[method],alpha=.13)
        a.axhline(0,color='0.4',lw=.8);a.set(xlabel='Training conditions',ylabel=label,title=f'({chr(97+i)})');a.grid(alpha=.15)
    axes[0].legend(frameon=False);save(fig,out,'FigS16_Condition_coverage',{'paired_summary':cov,'category_summary':catstat})


DENSE_METHODS=('Random','K-center')
DENSE_LEVELS=(4,6,8,12,24,'all')
DENSE_BUDGETS=tuple(range(8,46))
DENSE_REFS=(20,25,30,35,40)
DENSE_KEYS=['repeat','fold','strategy','n_runs','n_timepoints']


def dense_csv(st,name):
    return pd.read_csv(io.BytesIO(st.read(name)),dtype={'n_timepoints':str})


def dense_prepare(st,c):
    raw=st.read('leather_main/audit/leather_records.csv')
    if hashlib.sha256(raw).hexdigest()!=EXPECTED_RECORD_SHA256:raise ValueError('Unexpected leather cache SHA256')
    d,s=ms_build_dataset(pd.read_csv(io.BytesIO(raw)))
    if (len(d),len(s))!=(3745,59):raise ValueError('Unexpected canonical data dimensions')
    if d.groupby('run_id').size().min()<24:raise ValueError('Finite sampling counts cannot be met')
    splits=dense_csv(st,'leather_main/audit/outer_splits.csv')
    paths=dense_csv(st,'leather_main/raw/density_selection.csv')
    old=dense_csv(st,'leather_main/raw/density_scores.csv')
    if splits.duplicated(['repeat','fold']).any() or paths.duplicated(['repeat','fold','strategy','step']).any():raise ValueError('Duplicate archived split/path')
    expected={(r,f) for r in range(c.repeats) for f in range(5)}
    if set(map(tuple,splits[['repeat','fold']].itertuples(index=False,name=None)))!=expected:raise ValueError('Incomplete splits')
    if len(paths)!=len(expected)*len(DENSE_METHODS)*c.max_runs or set(paths.strategy)!=set(DENSE_METHODS):raise ValueError('Incomplete density paths')
    if old.duplicated(DENSE_KEYS).any() or len(old)!=len(expected)*len(DENSE_METHODS)*len(c.density_budgets)*len(DENSE_LEVELS):raise ValueError('Incomplete legacy density scores')
    if set(old.stage)!={'density'} or set(old.predictor)!={'ET'}:raise ValueError('Unexpected archived density stage')
    tasks=[];all_ids=set(s.index)
    for rep,part in splits.groupby('repeat'):
        held_all=[]
        for row in part.itertuples(index=False):
            tr=np.array(list(map(int,row.train_ids.split(';'))),int);te=np.array(list(map(int,row.test_ids.split(';'))),int)
            if len(set(tr))!=len(tr) or len(set(te))!=len(te) or set(tr)&set(te) or set(tr)|set(te)!=all_ids:raise ValueError('Invalid split')
            held_all.extend(te.tolist());init=[]
            for method in DENSE_METHODS:
                a=paths[(paths.repeat==rep)&(paths.fold==row.fold)&(paths.strategy==method)].sort_values('step')
                order=a.selected_run.to_numpy(int)
                if list(a.step)!=list(range(1,c.max_runs+1)) or len(set(order))!=c.max_runs or not set(order).issubset(set(tr)) or any(set(map(int,str(v).split(';')))!=set(te) for v in a.heldout_runs):raise ValueError('Invalid archived density selection')
                init.append(tuple(order[:c.init_runs]))
                o=old[(old.repeat==rep)&(old.fold==row.fold)&(old.strategy==method)].copy()
                actual=set(zip(o.n_runs,o.n_timepoints));want={(k,str(m)) for k in c.density_budgets for m in DENSE_LEVELS}
                if actual!=want or len(o)!=len(want) or not (o.n_test_runs==len(te)).all() or not (o.n_test_rows==int(d.run_id.isin(te).sum())).all():raise ValueError('Incomplete archived fold scores')
                tasks.append((int(rep),int(row.fold),method,tr,te,order,o))
            if init[0]!=init[1]:raise ValueError('Initial condition prefixes differ')
        if sorted(held_all)!=sorted(all_ids):raise ValueError('OOF conditions not covered exactly once')
    # Confirm archived fold statistics reproduce the complete original density OOF.
    legacy=enhancement_check_oof(st.table('leather','oof_density'),DENSE_METHODS,c.density_budgets,c.repeats,DENSE_LEVELS)
    calc=leather_repeat_oof(old,c);calc['n_timepoints']=calc.n_timepoints.astype(str)
    keys=['repeat','strategy','n_runs','n_timepoints'];metrics=['r2_macro']+['r2_'+g for g in GASES]+['mae_'+g for g in GASES]
    q=calc.merge(legacy,on=keys,suffixes=('_new','_old'),validate='one_to_one')
    if len(q)!=len(legacy) or not all(np.allclose(q[m+'_new'],q[m+'_old'],atol=1e-10,rtol=0) for m in metrics):raise ValueError('Legacy density OOF reproduction failed')
    return d,s,tasks,old,legacy


def dense_canonical_level(c):
    # The original ET curves use 12 measurements and the native-fit stream.
    return str(c.points_per_run)


def dense_fit_seed(c,rep,fold,k,p):
    # Keep the canonical sampling level on the same seed as native ET.
    # Other sampling levels stay on the density-stage downstream stream.
    name='native-fit' if str(p)==dense_canonical_level(c) else 'downstream-fit'
    return ms_seed(name,rep,fold,k,p,'ET')


def dense_fit_task(task,d,s,c,budgets=DENSE_BUDGETS,levels=DENSE_LEVELS,reuse=False):
    rep,fold,method,tr,te,order,old=task
    x,y,rid,pool,test,_=ms_fold_context(d,s,tr,te)
    xt,yt,groups=x[test],y[test],rid[test]
    oldmap={(int(r.n_runs),str(r.n_timepoints)):r._asdict() for r in old.itertuples(index=False)} if reuse else {}
    out=[]
    for k in budgets:
        for p in levels:
            key=(k,str(p));canonical=str(p)==dense_canonical_level(c)
            if key in oldmap and not canonical:
                rec=oldmap[key].copy();rec['score_origin']='archived'
            else:
                pred=ms_predict('ET',order[:k],pool,xt,groups,p,dense_fit_seed(c,rep,fold,k,p),deep_epochs=c.deep_epochs,equal_run_weight=(p=='all'))
                rec=ms_score_row(rep,fold,'density',method,'ET',k,ms_metrics(yt,pred,groups),p)
                rec['score_origin']='recomputed'
            out.append(rec)
    return pd.DataFrame(out)


def dense_versions():
    return {p:importlib.metadata.version(p) for p in ('numpy','pandas','scipy','scikit-learn')}


def dense_probe(d,s,tasks,c):
    # Refit the full archived grid on two representative partitions, both selectors.
    # Any disagreement rejects reuse for the entire new density analysis.
    rows=[]
    for task in (t for t in tasks if (t[0],t[1]) in ((0,0),(15,4))):
        fresh=dense_fit_task(task,d,s,c,budgets=c.density_budgets)
        q=fresh.merge(task[-1],on=DENSE_KEYS,suffixes=('_new','_old'),validate='one_to_one')
        metrics=[x for x in task[-1].columns if x.startswith(('run_sum_','row_sum_'))]
        # The canonical 12-point level is refit with the native seed, so only
        # the other archived sampling levels are required to match exactly.
        q=q[q.n_timepoints.astype(str)!=dense_canonical_level(c)]
        ok=len(q)==len(fresh)-len(c.density_budgets) and all(np.allclose(q[m+'_new'],q[m+'_old'],atol=1e-8,rtol=1e-10) for m in metrics)
        rows.append(dict(repeat=task[0],fold=task[1],strategy=task[2],cases=len(q),passed=bool(ok),max_abs_macro_difference=float(np.max(np.abs(q.r2_macro_new-q.r2_macro_old)))))
    return rows


def dense_valid_checkpoint(df,task,c,reuse):
    rep,fold,method,tr,te,order,old=task
    expected={(k,str(m)) for k in DENSE_BUDGETS for m in DENSE_LEVELS}
    if len(df)!=len(expected) or set(zip(df.n_runs,df.n_timepoints.astype(str)))!=expected:return False
    if not ((df['repeat']==rep)&(df.fold==fold)&(df.strategy==method)&(df.predictor=='ET')&(df.stage=='density')&(df.n_test_runs==len(te))&(df.n_test_rows==int(old.n_test_rows.iloc[0]))).all():return False
    canonical=df.n_timepoints.astype(str)==dense_canonical_level(c)
    expect_old=(df.n_runs.isin(c.density_budgets).to_numpy() & ~canonical.to_numpy()) if reuse else np.zeros(len(df),bool)
    if not np.array_equal(df.score_origin.to_numpy(),np.where(expect_old,'archived','recomputed')):return False
    required=['run_sum_'+v+'_'+g for v in ('y','y2','sse','sae') for g in GASES]+['row_sum_'+v+'_'+g for v in ('y','y2','sse') for g in GASES]
    if not np.isfinite(df[required].to_numpy(float)).all():return False
    if reuse:
        keys=DENSE_KEYS
        old_kept=old[old.n_timepoints.astype(str)!=dense_canonical_level(c)]
        q=df.loc[expect_old].merge(old_kept,on=keys,suffixes=('_new','_old'),validate='one_to_one')
        if len(q)!=len(old_kept) or not all(np.allclose(q[m+'_new'],q[m+'_old'],atol=1e-10,rtol=1e-12) for m in required):return False
    return True


def dense_worker(task,d,s,c,reuse,dest):
    df=dense_fit_task(task,d,s,c,reuse=reuse)
    if not dense_valid_checkpoint(df,task,c,reuse):raise ValueError('Invalid generated dense checkpoint')
    tmp=dest.with_suffix('.part');write_csv(df,tmp);tmp.replace(dest)
    return len(df)


def dense_run(out,d,s,tasks,c,reuse,processes,resume):
    checkpoint=out/'checkpoints';checkpoint.mkdir(parents=True,exist_ok=True)
    def path(t):return checkpoint/f'rep{t[0]:02d}_fold{t[1]}_{t[2]}.csv'
    pending=[]
    for t in tasks:
        p=path(t);valid=False
        if resume and p.is_file():
            try:valid=dense_valid_checkpoint(pd.read_csv(p,dtype={'n_timepoints':str}),t,c,reuse)
            except (ValueError,KeyError,OSError,TypeError):valid=False
        if not valid:pending.append(t)
    print(f'[Dense density] {len(tasks)-len(pending)} task checkpoints reused; {len(pending)} scheduled; workers={min(processes,max(1,len(pending)))}',flush=True)
    if pending:
        Parallel(n_jobs=min(processes,len(pending)),backend='loky',pre_dispatch='n_jobs',batch_size=1,verbose=10)(delayed(dense_worker)(t,d,s,c,reuse,path(t)) for t in pending)
    parts=[]
    for t in tasks:
        q=pd.read_csv(path(t),dtype={'n_timepoints':str})
        if not dense_valid_checkpoint(q,t,c,reuse):raise ValueError('Incomplete dense task: '+str(path(t)))
        parts.append(q)
    df=pd.concat(parts,ignore_index=True)
    if df.duplicated(DENSE_KEYS).any() or len(df)!=16*5*2*38*6:raise ValueError('Dense fold grid incomplete')
    return df


def dense_attainment(oof,bootstrap):
    rows=[]
    for rep,a in oof.groupby('repeat'):
        base=a[a.strategy=='Random'].set_index(['n_timepoints','n_runs'])
        for (method,m),b in a.groupby(['strategy','n_timepoints']):
            b=b.sort_values('n_runs');grid=b.n_runs.to_numpy(int);v=b.r2_macro.to_numpy(float)
            for protocol,ref_m in [('fixed_12','12'),('matched_density',m)]:
                # Random compared with itself is useful for the fixed-reference
                # analysis, but redundant in the matched-density analysis.
                if protocol=='matched_density' and method=='Random':continue
                for ref in DENSE_REFS:
                    threshold=float(base.loc[(ref_m,ref),'r2_macro']);ok=v>=threshold-1e-12
                    for definition,mask in [('first',ok),('sustained',np.logical_and.accumulate(ok[::-1])[::-1])]:
                        hit=bool(mask.any());k=int(grid[np.flatnonzero(mask)[0]]) if hit else np.nan
                        rows.append(dict(repeat=rep,protocol=protocol,strategy=method,n_timepoints=m,reference_timepoints=ref_m,reference_budget=ref,definition=definition,reference_r2=threshold,attained=hit,matched_budget=k,saving_fraction=(ref-k)/ref,max_evaluated_budget=int(grid[-1])))
    per=pd.DataFrame(rows);summ=[]
    keys=['protocol','strategy','n_timepoints','reference_timepoints','reference_budget','definition']
    for key,q in per.groupby(keys,sort=False):
        hit=q[q.attained];v,l,h=enhancement_ci(hit.saving_fraction,bootstrap,ms_seed('dense-attainment',*key));n,nlo,nhi=enhancement_ci(hit.matched_budget,bootstrap,ms_seed('dense-matched-budget',*key))
        summ.append(dict(zip(keys,key))|dict(n_repeats=len(q),n_attained=len(hit),attainment_fraction=len(hit)/len(q),mean_matched_budget=n,budget_ci95_lo=nlo,budget_ci95_hi=nhi,conditional_mean_saving_fraction=v,ci95_lo=l,ci95_hi=h))
    return per,pd.DataFrame(summ)


def dense_curves(oof,bootstrap):
    rows=[]
    for key,q in oof.groupby(['strategy','n_timepoints','n_runs']):
        m,l,h=enhancement_ci(q.r2_macro,bootstrap,ms_seed('dense-curve',*key))
        rows.append(dict(zip(['strategy','n_timepoints','n_runs'],key))|dict(mean_r2=m,ci95_lo=l,ci95_hi=h,n_repeats=len(q)))
    return pd.DataFrame(rows)


def dense_figure(out,curve,att):
    manuscript_plot_style();methods=DENSE_METHODS;levels=[str(x) for x in DENSE_LEVELS]
    colors=['#999999','#CC79A7','#56B4E9','#0072B2','#D55E00','#009E73'];methodcolors={'Random':'#666666','K-center':'#0072B2'}
    fig,axes=plt.subplots(2,2,figsize=(10,7.2),layout='constrained')
    for i,method in enumerate(methods):
        ax=axes[0,i]
        for m,col in zip(levels,colors):
            q=curve[(curve.strategy==method)&(curve.n_timepoints==m)].sort_values('n_runs');x=q.n_runs.to_numpy(float)
            ax.plot(x,q.mean_r2.to_numpy(float),color=col,lw=1.5,label=m.capitalize());ax.fill_between(x,q.ci95_lo.to_numpy(float),q.ci95_hi.to_numpy(float),color=col,alpha=.08)
        ax.set(xlabel='Training conditions',ylabel='Macro $R^2$',title=f'({chr(97+i)}) {method}');ax.grid(alpha=.12)
    axes[0,0].legend(title='Measurements per condition',ncol=3,frameon=False,fontsize=7)
    q=att[(att.protocol=='fixed_12')&(att.reference_budget==30)&(att.definition=='sustained')].copy();x=np.arange(len(levels))
    for j,method in enumerate(methods):
        a=q[q.strategy==method].set_index('n_timepoints').loc[levels];xx=x+(j-.5)*.36;v=a.conditional_mean_saving_fraction.to_numpy(float)*100;lo=a.ci95_lo.to_numpy(float)*100;hi=a.ci95_hi.to_numpy(float)*100;good=np.isfinite(v)&np.isfinite(lo)&np.isfinite(hi)
        axes[1,0].bar(xx[good],v[good],width=.33,color=methodcolors[method],label=method)
        axes[1,0].errorbar(xx[good],v[good],yerr=np.vstack([np.maximum(0,v[good]-lo[good]),np.maximum(0,hi[good]-v[good])]),fmt='none',ecolor='0.25',capsize=2,lw=.8)
        for i in np.flatnonzero(~good):axes[1,0].text(xx[i],0,'NA',ha='center',va='bottom',fontsize=7,rotation=90)
        axes[1,1].bar(xx,a.attainment_fraction.to_numpy(float)*100,width=.33,color=methodcolors[method],label=method)
    axes[1,0].axhline(0,color='0.4',lw=.8);axes[1,0].set(ylabel='Conditional condition savings (%)',title='(c) Sustained condition savings')
    axes[1,1].set(ylabel='Attainment frequency (%)',ylim=(0,110),title='(d) Sustained attainment');axes[1,1].legend(frameon=False)
    for ax in axes[1]:ax.set(xticks=x,xticklabels=[m.capitalize() for m in levels],xlabel='Measurements per condition');ax.grid(axis='y',alpha=.12)
    save(fig,out,'FigS15_Temporal_density_condition_requirements',{'curves':curve,'fixed_ref30':q,'all_attainment':att})


def enhancement_main():
    parser=argparse.ArgumentParser(description='Extend the original study with dense temporal-sampling learning curves, coverage and product-specific attainment. Original outputs remain read-only.')
    parser.add_argument('--enhance',action='store_true',required=True)
    parser.add_argument('--results',required=True,help='Completed original study directory or ZIP archive')
    parser.add_argument('--enhance-output',default=str(ROOT/'additional_analysis_dense'),help='Separate output directory')
    parser.add_argument('--processes',type=int,default=min(16,os.cpu_count() or 1))
    parser.add_argument('--resume',action='store_true',help='Resume compatible dense fold/strategy checkpoints')
    parser.add_argument('--recompute-density',action='store_true',help='Force refitting all dense density cases; do not reuse archived scores')
    parser.add_argument('--enhance-selftest',action='store_true',help='Test real-data fold fits and reporting logic; not publication results')
    args=parser.parse_args();out=Path(args.enhance_output).expanduser().resolve();src=Path(args.results).expanduser().resolve()
    if args.processes<1:parser.error('processes must be positive')
    if args.enhance_selftest:
        if args.resume:parser.error('Selftest cannot resume')
        if args.enhance_output==str(ROOT/'additional_analysis_dense'):out=ROOT/'additional_analysis_dense_selftest'
    if src.is_dir() and (out==src or src in out.parents):raise ValueError('Enhancement must be outside the original study directory')
    if out.exists() and (not out.is_dir() or (any(out.iterdir()) and not args.resume)):raise FileExistsError('Use a new empty enhancement-output directory, or --resume with the same protocol: '+str(out))
    st=Study(src)
    try:
        c0=st.manifest['leather'];expected=dict(repeats=16,folds=5,min_runs=8,max_runs=45,init_runs=6,points_per_run=12,density_budgets=[10,20,30,40],density_levels=[4,6,8,12,24,'all'])
        for k,v in expected.items():
            if c0[k]!=v:raise ValueError(f'Archived protocol mismatch: {k}: {c0[k]} vs {v}')
        if st.manifest['leather_sha256']!=EXPECTED_LEATHER_SHA256:raise ValueError('Unexpected source dataset hash')
        # The exact original core was retained from the latest uploaded source.
        # Archived score reuse additionally requires matching numerical packages
        # and a successful reproduction probe; no unchecked mixing of environments.
        c=LeatherConfig(**{k:tuple(v) if isinstance(v,list) else v for k,v in c0.items() if k in LeatherConfig.__dataclass_fields__})
        bootstrap=int(c.bootstrap)
        native=enhancement_check_oof(st.table('leather','oof_native'),('Random','K-center','Hybrid'),range(8,46),16,[12])
        d,s,tasks,old_density,legacy_oof=dense_prepare(st,c)
        per,att=enhancement_attainment(native,DENSE_REFS,bootstrap)
        fold,rep,paired,cov,cat,catstat,span=enhancement_coverage(st,native,c0,bootstrap)
        old=st.table('leather','equal_performance_per_repeat');q=per[per.criterion=='Macro R2'];keys=['repeat','strategy','reference_budget','definition']
        chk=q.merge(old[keys+['attained','matched_budget']],on=keys,suffixes=('_new','_old'),validate='one_to_one')
        if len(chk)!=len(q) or not (chk.attained_new==chk.attained_old).all() or not np.allclose(chk.matched_budget_new,chk.matched_budget_old,equal_nan=True):raise ValueError('Original macro-equivalence reproduction failed')
        current=dense_versions();paper_manifest=json.loads(st.read('leather_main/paper_manifest.json'));archived=paper_manifest['package_versions']
        versions_match=all(archived.get(p)==v for p,v in current.items());probe=[]
        if versions_match and not args.recompute_density and not args.enhance_selftest:
            probe=dense_probe(d,s,tasks,c)
        reuse=bool(versions_match and probe and all(r['passed'] for r in probe) and not args.recompute_density)
        if args.enhance_selftest:
            # Actual real-data fits: finite and all-point weighting, both paths,
            # plus the archived complete reporting flow. No fake dense outputs.
            for task in tasks[:2]:
                a=dense_fit_task(task,d,s,c,budgets=(8,10),levels=(4,12,'all'))
                if len(a)!=6 or not np.isfinite(a.r2_macro).all():raise AssertionError('Real-fold smoke fit failed')
            # An isolated synthetic fixture tests dense reporting only; temporary
            # files are removed and cannot be mistaken for actual study results.
            import tempfile
            with tempfile.TemporaryDirectory(prefix='gasification_enhancement_test_') as folder:
                temp=Path(folder)
                fixture,fixture_att=dense_logic_selftest(bootstrap)
                dense_figure(temp,dense_curves(fixture,bootstrap),fixture_att)
                enhancement_figures(temp,att,cov,catstat)
                expected_figures=('FigS15_Temporal_density_condition_requirements','FigS16_Condition_coverage','FigS17_Target_specific_attainment')
                if not all((temp/'figures'/f'{name}.{ext}').stat().st_size>0 for name in expected_figures for ext in ('png','svg','pdf')):raise AssertionError('Figure smoke test failed')
            print('[Enhancement selftest] Real fold training, original OOF/path/attainment audit, dense attainment logic and figure export passed.',flush=True)
            return
        fingerprint=dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),archive_script_sha256=st.manifest['script_sha256'],
            source_files={n:hashlib.sha256(st.read(n)).hexdigest() for n in ('leather_main/audit/leather_records.csv','leather_main/audit/outer_splits.csv','leather_main/raw/density_selection.csv','leather_main/raw/density_scores.csv','leather_main/raw/native_selection.csv','leather_main/tables/oof_native.csv','leather_main/tables/equal_performance_per_repeat.csv')},
            current_versions=current,archived_versions={p:archived.get(p) for p in current},machine=platform.platform(),python=sys.version,
            reuse_archived_density=reuse,force_recompute=bool(args.recompute_density),budgets=list(DENSE_BUDGETS),levels=list(DENSE_LEVELS),refs=list(DENSE_REFS),bootstrap=bootstrap)
        out.mkdir(parents=True,exist_ok=True);mf=out/'run_protocol.json'
        if mf.exists():
            if json.loads(mf.read_text(encoding='utf8'))!=fingerprint:raise ValueError('Resume protocol differs; use new output directory')
        elif args.resume and any(out.iterdir()):raise ValueError('No compatible enhancement run protocol found')
        else:study_json(mf,fingerprint)
        if (out/'COMPLETE.txt').exists():(out/'COMPLETE.txt').unlink()
        if probe:write_csv(pd.DataFrame(probe),out/'audit'/'reuse_probe.csv')
        print('[Dense density] Archive package match:',versions_match,'; reuse archived density:',reuse,flush=True)
        scores=dense_run(out,d,s,tasks,c,reuse,args.processes,args.resume)
        oof=enhancement_check_oof(leather_repeat_oof(scores,c),DENSE_METHODS,DENSE_BUDGETS,16,DENSE_LEVELS)
        if len(oof)!=7296:raise AssertionError('Expected 7296 complete repeated OOF density cases')
        curve=dense_curves(oof,bootstrap);dp,ds=dense_attainment(oof,bootstrap)
        # Audit anchor differences if software changed or complete refitting requested.
        keys=['repeat','strategy','n_runs','n_timepoints'];anchor=oof.merge(legacy_oof,on=keys,suffixes=('_dense','_archived'),validate='one_to_one')
        if len(anchor)!=len(legacy_oof):raise AssertionError('Dense anchor grid mismatch')
        anchor['delta_macro_r2']=anchor.r2_macro_dense-anchor.r2_macro_archived
        canon=anchor.n_timepoints.astype(str)==dense_canonical_level(c)
        twelve=oof[oof.n_timepoints.astype(str)==dense_canonical_level(c)].merge(native[['repeat','strategy','n_runs','r2_macro']],on=['repeat','strategy','n_runs'],suffixes=('_dense','_native'),validate='one_to_one')
        if len(twelve)!=len(oof)//len(DENSE_LEVELS) or not np.allclose(twelve.r2_macro_dense,twelve.r2_macro_native,atol=1e-8,rtol=0):
            raise AssertionError('Canonical 12-point density does not reproduce the original native ET scores')
        reused=anchor[~canon]
        if reuse and not np.allclose(reused.delta_macro_r2,0,atol=1e-10,rtol=0):raise ValueError('Reused density anchors differ')
        ad=anchor.groupby(['strategy','n_runs','n_timepoints'],as_index=False).agg(mean_dense_r2=('r2_macro_dense','mean'),mean_archived_r2=('r2_macro_archived','mean'),mean_delta_r2=('delta_macro_r2','mean'),max_abs_delta_r2=('delta_macro_r2',lambda v:float(np.max(np.abs(v)))))
        tables={'target_attainment_per_repeat':per,'target_attainment_summary':att,'dense_density_fold_scores':scores,'dense_density_oof':oof,'dense_density_curves':curve,'density_attainment_per_repeat':dp,'density_attainment_summary':ds,'density_anchor_audit':ad,
                'coverage_per_fold':fold,'coverage_per_repeat':rep,'coverage_paired_per_repeat':paired,'coverage_paired_summary':cov,'category_coverage_per_fold':cat,'category_coverage_summary':catstat,'numeric_range_per_fold':span}
        for name,frame in tables.items():write_csv(frame,out/'tables'/(name+'.csv'))
        with pd.ExcelWriter(out/'Additional_analysis.xlsx',engine='openpyxl') as w:
            for name in ('target_attainment_summary','dense_density_curves','density_attainment_summary','density_anchor_audit','coverage_paired_summary','category_coverage_summary'):
                tables[name].to_excel(w,sheet_name=name[:31],index=False)
        enhancement_figures(out,att,cov,catstat);dense_figure(out,curve,ds)
        audit=dict(source=str(src),archived_script_sha256=st.manifest['script_sha256'],extension_script_sha256=fingerprint['script_sha256'],original_macro_cases_reproduced=len(chk),native_oof_cases=len(native),legacy_density_oof_cases=len(legacy_oof),dense_density_oof_cases=len(oof),dense_fold_cases=len(scores),archived_fold_scores=int((scores.score_origin=='archived').sum()),refitted_fold_scores=int((scores.score_origin=='recomputed').sum()),reuse_probe_fit_cases=sum(x['cases'] for x in probe),coverage_fold_cases=len(fold),max_absolute_anchor_macro_difference=float(np.abs(anchor.delta_macro_r2).max()),bootstrap=bootstrap,training_performed=True,
            limitations=['Retrospective finite-pool results only; not online stopping or new experiments.','Condition count, not assumed economic cost, is the primary experimental resource indicator.','The original 12-point level uses the native-fit seed and reproduces the main ET curves; other sampling levels keep the downstream-fit seed.','Fixed 12-point reference is computed within the same dense experiment; matched-density comparisons isolate selection at equal sampling levels.','All-point training uses original equal-condition weights; finite samples use original unweighted fitting.','Savings are conditional on successful attainment; report non-attainment jointly.','If anchors differ after refitting, use the density_anchor_audit and do not mix old and new density results.','Coverage uses candidate inputs only; paired associations do not establish causality.','Confidence intervals describe repeated repartitioning, not independent experiments.'])
        study_json(out/'analysis_manifest.json',audit)
        (out/'COMPLETE.txt').write_text('Dense temporal sampling and additional retrospective analyses completed. Original outputs unchanged.\n',encoding='utf8')
        print(json.dumps(audit,indent=2),flush=True)
    finally:st.close()


def dense_logic_selftest(bootstrap=2500):
    # Deterministic illustrative test fixture, never written to publication files.
    data=[]
    for r in range(2):
        for s in DENSE_METHODS:
            for m in DENSE_LEVELS:
                for k in DENSE_BUDGETS:
                    v=k/100+(0.05 if s=='K-center' else 0)
                    if s=='K-center' and k==29:v=0.1
                    data.append(dict(repeat=r,strategy=s,n_timepoints=str(m),n_runs=k,r2_macro=v))
    fixture=pd.DataFrame(data);p,a=dense_attainment(fixture,bootstrap)
    z=p[(p.protocol=='fixed_12')&(p.strategy=='K-center')&(p.n_timepoints=='12')&(p.reference_budget==30)]
    if not (z[z.definition=='first'].matched_budget==25).all() or not (z[z.definition=='sustained'].matched_budget==30).all():raise AssertionError('First/sustained criterion logic failed')
    assert len(p)==2*3*6*5*2 and len(a)==3*6*5*2
    return fixture,a


if __name__=='__main__':
    if '--enhance' in sys.argv: enhancement_main()
    else: study_main()
