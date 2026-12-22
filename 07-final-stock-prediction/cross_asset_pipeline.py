"""O1 — added after the single 2024 test; development-only exploration.

The O1 experiment combines fresh training and evaluation in memory.
"""
import numpy as np
import pandas as pd
import torch
import lstm_pipeline as lp
from lstm_model import LSTMReturnModel
from final_model import compute_features, scale_ridge_features
from lstm_reporting import evaluate_gru as existing_l001_loss_reporter

LABEL = 'added after the single 2024 test; development-only exploration'
ARMS = ('own_only', 'cross_real', 'cross_shuffled')
SEEDS = (0, 1, 2)
CROSS_VALUES = ('return_lag_1', 'realized_vol_20')
CROSS_COLUMNS = tuple(f'{t}_{c}' for t in ('SPY', 'XLK') for c in
                      CROSS_VALUES + tuple(x + '_mask' for x in CROSS_VALUES))
END = pd.Timestamp('2023-09-06')
def parameter_count(inputs, hidden):
    return 4 * hidden * (inputs + hidden) + 9 * hidden + 1

def closest_hidden(inputs, reference=1938):
    return min(range(1, 65), key=lambda h: (abs(parameter_count(inputs, h) - reference), h))

def planned_fit_count():
    return len(ARMS) * 4 * len(SEEDS) * 2

def align_histories(history):
    if set(history) != {'AAPL','SPY','XLK'}: raise ValueError('Only AAPL, SPY and XLK are allowed')
    for ticker, frame in history.items():
        dates=pd.to_datetime(frame.Dt)
        if dates.isna().any() or not dates.is_unique or not dates.is_monotonic_increasing or dates.gt(END).any():
            raise ValueError('History outside ordered permitted development dates')
    calendar=pd.DatetimeIndex(history['AAPL'].Dt)
    aligned={'AAPL':history['AAPL'].reset_index(drop=True).copy()};coverage={}
    for ticker in ('SPY','XLK'):
        frame=history[ticker].set_index('Dt')
        missing=int((~calendar.isin(frame.index)).sum())
        if missing/max(len(calendar),1) > .01: raise ValueError('More than 1% of AAPL dates missing')
        aligned[ticker]=frame.reindex(calendar).rename_axis('Dt').reset_index()
        coverage[ticker]=dict(missing_dates=missing,calendar_rows=len(calendar),
            missing_numeric_cells=int(aligned[ticker].drop(columns='Dt').isna().sum().sum()),
            policy='No invented raw values; F002 emits zero plus missing mask')
    return aligned, coverage

def prepare_data(history):
    """Target t uses feature windows ending at t-1, exactly as L001."""
    history,coverage=align_histories(history)
    own=lp.prepare_lstm_data({'AAPL':history['AAPL']})
    blocks=[]
    names=list(CROSS_VALUES)+[c+'_mask' for c in CROSS_VALUES]
    for ticker in ('SPY','XLK'):
        features=scale_ridge_features(compute_features({ticker:history[ticker]})[ticker])
        values=features[names].to_numpy(dtype=np.float32)
        targets=own['dates'].row_id.to_numpy(dtype=int)+1
        blocks.append(np.stack([values[t-60:t] for t in targets]))
    cross=np.concatenate(blocks,axis=2)
    assert cross.shape==(len(own['y']),60,8) and np.isfinite(cross).all()
    return dict(own=own,cross=cross,coverage=coverage)

def block_permutation(n,seed):
    """Permute 20-target-date blocks, including the final shorter block.

    Entire 60-row cross-input windows move together. Both tickers and their
    masks use the same mapping. Reject fixed target identities deterministically;
    this uses no labels or outcomes. No donor can leave its declared partition.
    """
    if n < 2: raise ValueError('A placebo needs at least two target windows')
    blocks=[np.arange(i,min(i+20,n)) for i in range(0,n,20)]
    if len(blocks)==1: return np.roll(np.arange(n),1)
    rng=np.random.default_rng(seed)
    for _ in range(10000):
        order=rng.permutation(len(blocks));indices=np.concatenate([blocks[i] for i in order])
        if np.all(indices!=np.arange(n)):return indices
    raise RuntimeError('Could not generate the predetermined placebo mapping')

def arm_arrays(data,rows,fold,partition):
    rows=np.asarray(rows,dtype=int)
    seed=10000+100*int(fold)+{'inner_train':1,'inner_val':2,'refit':3,'outer_val':4}[partition]
    perm=block_permutation(len(rows),seed)
    own=data['own']['X'][rows]
    real=data['cross'][rows]
    arrays=dict(own_only=own,cross_real=np.concatenate([own,real],axis=2),
                cross_shuffled=np.concatenate([own,real[perm]],axis=2))
    provenance=pd.DataFrame(dict(fold=fold,partition=partition,
        recipient_row_id=data['own']['dates'].iloc[rows].row_id.to_numpy(),
        donor_row_id=data['own']['dates'].iloc[rows[perm]].row_id.to_numpy(),
        recipient_date=data['own']['dates'].iloc[rows].target_date.to_numpy(),
        donor_date=data['own']['dates'].iloc[rows[perm]].target_date.to_numpy(),
        permutation_seed=seed,scope_label=LABEL))
    return arrays,provenance

def make_model(arm,seed,mean):
    if arm=='own_only':return lp._model_and_optimizer(seed,mean)
    if arm not in ARMS:raise ValueError('Unknown arm')
    np.random.seed(seed);torch.manual_seed(seed)
    model=LSTMReturnModel(input_size=30,hidden_size=11,dropout=.1,initial_mean=float(mean)).cpu()
    assert sum(p.numel() for p in model.parameters())==1904
    weights,biases=[],[]
    for name,p in model.named_parameters():(biases if 'bias' in name else weights).append(p)
    opt=torch.optim.AdamW([{'params':weights,'weight_decay':.001},{'params':biases,'weight_decay':0.}],lr=.001)
    return model,opt

def fit_experiment(data,fold_manifest):
    """One common epoch across nine inner models; 36 inner plus 36 fresh refits."""
    dates=data['own']['dates'];y=data['own']['y']
    folds=lp._manifest(fold_manifest)
    if len(folds)!=4 or dates.target_date.gt(END).any():raise ValueError('Wrong development folds')
    fits=[];history=[];selections=[];joint_rows=[];predictions=[];ensembles=[];permutations=[];corr=[]
    old_threads=torch.get_num_threads();old_det=torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    def register(fold,phase,arm,seed,rows,epochs):
        r=dict(fit_id=f'O1_F{fold}_{phase}_{arm}_S{seed}',fold=fold,phase=phase,arm=arm,seed=seed,
            n_train=len(rows),n_params=1938 if arm=='own_only' else 1904,
            train_start=dates.iloc[rows[0]].target_date,train_end=dates.iloc[rows[-1]].target_date,
            training_mean=float(y[rows].mean()),max_epochs=epochs,epochs_completed=0,status='running')
        fits.append(r);return r
    try:
        for fold in folds.itertuples(index=False):
            train=np.flatnonzero(dates.target_date.between(fold.train_start,fold.train_end))
            outer=np.flatnonzero(dates.target_date.between(fold.validation_start,fold.validation_end))
            assert len(train)==fold.n_train and len(outer)==[503,503,505,421][fold.fold-1]
            assert dates.iloc[train[0]].target_date==fold.train_start and dates.iloc[train[-1]].target_date==fold.train_end
            assert dates.iloc[outer[0]].target_date==fold.validation_start and dates.iloc[outer[-1]].target_date==fold.validation_end
            assert dates.iloc[outer[0]].row_id-dates.iloc[train[-1]].row_id-1>=80
            inner, gap, val=lp.make_inner_split(train,dates)
            arrays={}
            for name,rows in [('inner_train',inner),('inner_val',val),('refit',train),('outer_val',outer)]:
                arr,perm=arm_arrays(data,rows,fold.fold,name);permutations.append(perm)
                arrays[name]={arm:torch.from_numpy(x) for arm,x in arr.items()}
            for ticker,offset in [('SPY',0),('XLK',4)]:
                corr.append(dict(fold=fold.fold,ticker=ticker,n=len(train),
                    correlation=float(np.corrcoef(y[train],data['cross'][train,-1,offset]/100)[0,1]),
                    units='AAPL target r_t vs cross r_(t-1), fitting targets only',scope_label=LABEL))
            inner_y=torch.from_numpy((100*y[inner]).astype(np.float32));models=[]
            for arm in ARMS:
                for seed in SEEDS:
                    model,opt=make_model(arm,seed,float(y[inner].mean()))
                    models.append((arm,seed,model,opt,register(fold.fold,'inner',arm,seed,inner,30)))
            joint=[];best=float('inf');stale=0
            for epoch in range(1,31):
                losses=[]
                for arm,seed,model,opt,record in models:
                    train_loss=lp._train_epoch(model,opt,arrays['inner_train'][arm],inner_y,seed=seed,epoch=epoch)
                    pred=lp._predict(model,arrays['inner_val'][arm]);loss=float(np.mean((y[val]-pred)**2))
                    losses.append(loss);record['epochs_completed']=epoch
                    history.append(dict(fit_id=record['fit_id'],epoch=epoch,online_train_mse=train_loss,inner_validation_mse=loss))
                score=float(np.mean(losses));joint.append(score)
                joint_rows.append(dict(fold=fold.fold,epoch=epoch,mean_inner_mse=score,n_models=9))
                if score<best:best=score;stale=0
                else:stale+=1
                if stale>=5:break
            selected=lp.select_shared_epoch(joint)
            for *_,record in models:record.update(status='complete',selected_epoch=selected)
            selections.append(dict(fold=fold.fold,selected_epoch=selected,inner_epochs_run=len(joint),
                inner_train_n=len(inner),inner_gap_n=len(gap),inner_val_n=len(val),
                inner_train_end=dates.iloc[inner[-1]].target_date,inner_validation_start=dates.iloc[val[0]].target_date,
                inner_validation_end=dates.iloc[val[-1]].target_date,uses_outer_outcomes=False))
            del models
            full_y=torch.from_numpy((100*y[train]).astype(np.float32))
            for arm in ARMS:
                seeds=[]
                for seed in SEEDS:
                    model,opt=make_model(arm,seed,float(y[train].mean()))
                    record=register(fold.fold,'refit',arm,seed,train,selected);record['selected_epoch']=selected
                    for epoch in range(1,selected+1):
                        loss=lp._train_epoch(model,opt,arrays['refit'][arm],full_y,seed=seed,epoch=epoch)
                        record['epochs_completed']=epoch
                        history.append(dict(fit_id=record['fit_id'],epoch=epoch,online_train_mse=loss,inner_validation_mse=np.nan))
                    pred=lp._predict(model,arrays['outer_val'][arm]);seeds.append(pred)
                    record.update(status='complete',validation_mse=float(np.mean((y[outer]-pred)**2)),n_validation=len(outer))
                    f=dates.iloc[outer].copy();f['fold']=fold.fold;f['arm']=arm;f['seed']=seed;f['y']=y[outer];f['pred']=pred;f['loss']=(f.y-f.pred)**2
                    predictions.append(f)
                f=dates.iloc[outer].copy();f['fold']=fold.fold;f['arm']=arm;f['y']=y[outer];f['pred']=np.mean(seeds,axis=0);f['loss']=(f.y-f.pred)**2
                ensembles.append(f)
        assert len(fits)==72 and all(r['status']=='complete' for r in fits)
        return dict(ensemble_predictions=pd.concat(ensembles,ignore_index=True),
                    predictions=pd.concat(predictions,ignore_index=True),
                    fits=pd.DataFrame(fits), selections=pd.DataFrame(selections),
                    history=pd.DataFrame(history), selection_history=pd.DataFrame(joint_rows),
                    fitting_correlations=pd.DataFrame(corr),
                    placebo_mapping=pd.concat(permutations,ignore_index=True))
    finally:
        torch.set_num_threads(old_threads);torch.use_deterministic_algorithms(old_det)

def evaluate(ensemble,ridge,means,tail=None):
    """Wrap the exact paired-loss engine imported and used by lstm_reporting."""
    outputs=[];losses=[];manifests=[]
    for control in ('own_only','cross_shuffled'):
        pair=ensemble.loc[ensemble.arm.isin(['cross_real',control])].copy()
        pair['variant']=pair.arm.map({'cross_real':'full',control:'without_continuous_volume'})
        result=existing_l001_loss_reporter(pair,ridge,means,dropped_dates=tail,repetitions=1000)
        mapping={'full_zero':'cross_real_vs_zero','full_B1':'cross_real_vs_B1','full_mean':'cross_real_vs_mean',
            'ablated_zero':control+'_vs_zero','ablated_B1':control+'_vs_B1','ablated_mean':control+'_vs_mean',
            'full_ablated':'cross_real_vs_'+control}
        keep=set(mapping) if control=='own_only' else {'ablated_zero','ablated_B1','ablated_mean','full_ablated'}
        for key,dest in [('comparisons',outputs),('comparison_losses',losses),('bootstrap_manifest',manifests)]:
            f=result[key].loc[result[key].comparison.isin(keep)].copy()
            f['comparison']=f.comparison.map(mapping)
            if 'candidate' in f:f['candidate']=f.candidate.replace({'full':'cross_real','without_continuous_volume':control})
            if 'baseline' in f:f['baseline']=f.baseline.replace({'without_continuous_volume':control})
            f['scope_label']=LABEL;dest.append(f)
    return dict(comparisons=pd.concat(outputs,ignore_index=True),losses=pd.concat(losses,ignore_index=True),
                bootstrap_manifest=pd.concat(manifests,ignore_index=True))

def criteria(comparisons):
    rows=[];all_met=[]
    for control in ('own_only','cross_shuffled'):
        f=comparisons[comparisons.comparison.eq('cross_real_vs_'+control)]
        pooled=f[f.fold.astype(str).eq('pooled')].iloc[0];folds=f[~f.fold.astype(str).eq('pooled')]
        assert len(folds)==4
        positive=int(folds.G_percent.gt(0).sum());lower=float(pooled.ci_low)
        all_met += [positive>=3,lower>0]
        rows.extend([dict(comparison='cross_real_vs_'+control,criterion='positive_folds',observed=positive,threshold='>=3 of4',met=positive>=3,scope_label=LABEL),
                     dict(comparison='cross_real_vs_'+control,criterion='pooled_ci_lower',observed=lower,threshold='strictly >0',met=lower>0,scope_label=LABEL)])
    rows.append(dict(comparison='O1_primary_composite',criterion='supported',observed=sum(all_met),threshold='all4 components',met=all(all_met),scope_label=LABEL))
    return pd.DataFrame(rows)
