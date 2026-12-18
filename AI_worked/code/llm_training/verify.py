"""Reconstruct CQR intervals from saved splits; also report the effect of a known offset.

The primary method is the authors' unmodified direct CQR. The diagnostic adjusts both
endpoints by the known center f(X) after fitting the same function to signed errors.
The observed test outcome and all reported performance metrics remain on the original Y scale.
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge
from run import out,src,fit_cqr_tree,LogAccPowerLaw
def read(path):
    return pd.read_csv(path, dtype={'id':str,'test_id':str},float_precision='round_trip')
z=read(out/'intervals.csv.gz').set_index(['dataset','id','split_id','method']).sort_index()
splits=read(out/'splits.csv.gz')
result=[]
for name,s in splits.groupby('dataset',sort=False):
    internal=name.endswith('_internal')
    if internal:
        reg=name=='RegMix_internal'
        d=read(src/('RegMix_64.csv' if reg else 'Apple_C4_44.csv'))
        d=d.set_index(d.iloc[:,0].astype(str))
        X=d.filter(regex='^x_').values if reg else np.log2(d[['x_params','x_tokens']].values)
        y=d.iloc[:,-1].to_numpy()
        if not reg:flops=6.*d.x_params.values*d.x_tokens.values
        sets=read(out/(name+'_splits.csv')).set_index(['test_id','rep'])
    elif name=='DCLM_33':
        d=read(out/'DCLM_fit_split.csv').query('not train').set_index('config_id')
        X=np.log2(d[['x_tokens','x_tpr']].values)
        y=d.y_mean10_pct.values
        f=d.pred_pct.values
    else:
        d=read(out/'Gadre_fit_split.csv').query('not train').set_index('run_id')
        X=pd.concat([np.log2(d[['x_params','x_tokens']]),pd.get_dummies(d.x_corpus,dtype=float)],axis=1).values
        y=d.y_avg46_pct.values
        f=d.pred_pct.values
    idx={k:i for i,k in enumerate(d.index)}
    def positions(ids):return np.array([idx[k] for k in ids.split()])
    for row in s.itertuples():
        k=(name,row.id,row.split_id)
        tr,cal=positions(row.auxiliary_ids),positions(row.calibration_ids)
        i=idx[row.id]
        assert len(set([*tr,*cal,i]))==len(tr)+len(cal)+1
        if internal:
            v=sets.loc[(row.id,row.split_id)]
            fit=positions(v.fit_ids)
            assert set(positions(v.cp_ids))==set(np.r_[tr,cal])
            assert sorted(np.r_[fit,tr,cal,i])==list(range(len(d)))
            if reg:f=Ridge(alpha=1.).fit(X[fit],y[fit]).predict(X)
            else:
                model=LogAccPowerLaw()
                model.fit(flops[fit],y[fit]/100)
                f=100*model.predict(flops)
        else:
            assert len(tr)+len(cal)+1==len(d)
        K=max(2,len(tr)//10)
        def q(scores):
            return np.sort(scores)[int(np.ceil((len(scores)+1)*.9))-1]
        split=z.loc[k+('Split',)]
        assert np.isclose(split.center_f_pct,f[i],atol=1e-10,rtol=0)
        assert np.isclose(2*q(np.abs(y[np.r_[tr,cal]]-f[np.r_[tr,cal]])),split.width)
        # Rebuild raw quantile bounds independently using membership and manual interpolation.
        def leaves(target):
            tree=DecisionTreeRegressor(min_samples_leaf=10,max_leaf_nodes=K,random_state=row.seed).fit(X[tr],target[tr])
            ids=tree.apply(X)
            return [np.sort(target[tr[ids[tr]==key]]) for key in ids[np.r_[cal,i]]]
        def interp(arr,p):
            x=(len(arr)-1)*p
            lo,hi=int(np.floor(x)),int(np.ceil(x))
            return arr[lo]+(x-lo)*(arr[hi]-arr[lo])
        answers=leaves(y)
        a,b=np.array([[interp(l,.05),interp(l,.95)] for l in answers]).T
        r=q(np.maximum(a[:-1]-y[cal],y[cal]-b[:-1]))
        raw=z.loc[k+('CQR',)]
        assert np.allclose([a[-1]-r,b[-1]+r],[raw.lower,raw.upper],rtol=0,atol=1e-10)
        if name in ['DCLM_33','C4_internal']:
            assert np.isclose(raw.width,2*max(abs(y[cal]-(a[-1]+b[-1])/2)))
        spreads=np.maximum([l.mean() for l in leaves(abs(y-f))],1e-8)
        r=q(abs(y[cal]-f[cal])/spreads[:-1])*spreads[-1]
        lw=z.loc[k+('LW',)]
        assert np.allclose([f[i]-r,f[i]+r],[lw.lower,lw.upper],rtol=0,atol=1e-10)
        # Supplemental diagnostic, excluded from primary summary.
        l,h=fit_cqr_tree(X[tr],(y-f)[tr],X[cal],(y-f)[cal],X[i:i+1],.10,10,K,row.seed)
        lo=f[i]+l[0];hi=f[i]+h[0]
        assert lo<=hi
        result.append([*k,lo,hi,hi-lo,int(lo<=y[i]<=hi),hi-lo+20*max(lo-y[i],0,y[i]-hi),
                       int(hi-lo<split.width-1e-11),raw.width,b[-1]-a[-1],raw.isl])
    print('Verified',name,len(s),flush=True)
df=pd.DataFrame(result,columns='dataset id split_id lower upper width covered isl shorter raw_cqr_width raw_cqr_before_calibration raw_cqr_isl'.split())
df.to_csv(out/'offset_check.csv.gz',index=False,compression={'method':'gzip','mtime':0})
summary=df.groupby('dataset')[['width','covered','isl','shorter','raw_cqr_width','raw_cqr_before_calibration','raw_cqr_isl']].mean()
summary.to_csv(out/'offset_summary.csv')
print(summary.round(4).to_string())
