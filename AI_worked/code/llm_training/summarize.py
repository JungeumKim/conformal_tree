from pathlib import Path
import os
import numpy as np
import pandas as pd
out=Path(os.environ.get('LLM_OUT',Path(__file__).resolve().parent/'results'))
datasets={'RegMix_internal':(64,44),'DCLM_33':(33,32),'C4_internal':(44,30),'Gadre_86':(86,85)}
methods=['Split','CART50','LW','CQR','CT']
def summarize():
    p=pd.read_csv(out/'intervals.csv.gz',dtype={'id':str},float_precision='round_trip')
    ix=['dataset','id','split_id']
    assert len(p)==sum(a for a,b in datasets.values())*20*5
    assert not p.duplicated(ix+['method']).any()
    assert (p.width>0).all()
    assert np.allclose(p.width,p.upper-p.lower)
    assert np.isfinite(p[['lower','upper','isl']]).all().all()
    assert np.allclose(p.isl,p.width+20*((p.lower-p.y_pct).clip(lower=0)+(p.y_pct-p.upper).clip(lower=0)))
    assert (p.covered==((p.lower<=p.y_pct)&(p.y_pct<=p.upper))).all()
    w=p.pivot(index=ix,columns='method',values='width')
    assert not w.isna().any().any()
    assert (p.groupby(ix).y_pct.nunique()==1).all()
    assert p.loc[p.method=='CQR','center_f_pct'].isna().all()
    assert p.groupby(ix).center_f_pct.nunique().eq(1).all()
    assert (p[p.method=='Split'].shorter==0).all()
    metrics=[]
    for d,(N,n) in datasets.items():
        t=p[p.dataset==d]
        assert t.n.eq(n).all() and t.id.nunique()==N and set(t.split_id)==set(range(20))
        b=t[t.method=='Split']
        ct=t[t.method=='CT']
        if n<40:
            assert np.array_equal(w.loc[d,'CART50'].values.round(9),w.loc[d,'LW'].values.round(9))
            assert t[t.method.isin(['LW','CQR','CART50'])].leaves.eq(1).all()
        for method in methods:
            a=t[t.method==method]
            pb=(w.loc[d,method]<w.loc[d,'Split']).mean()*100
            assert np.isclose(pb,100*a.shorter.mean())
            metrics.append(dict(dataset=d,N=N,n=n,method=method,ISL=a.isl.mean(),PB_pct=pb if method!='Split' else None,
                width=a.width.mean(),coverage_pct=100*a.covered.mean(),delta_ISL_vs_split_pct=100*(a.isl.mean()/b.isl.mean()-1),
                delta_width_vs_split_pct=100*(a.width.mean()/b.width.mean()-1),
                CT_vs_method_ISL_pct=100*(ct.isl.mean()/a.isl.mean()-1),split_tree_pct=100*(a.leaves>1).mean(),
                mean_leaves=a.leaves.mean(),fallback_pct=a.fallback.mean()*100,tie_pct=100*a.tied.mean()))
    stats=pd.DataFrame(metrics)
    stats.to_csv(out/'summary.csv',index=False)
    print(stats.round(3).to_string(index=False))
    p.groupby(['dataset','method','split_id'])[['isl','shorter','covered','width']].mean().to_csv(out/'by_rep.csv')
    p.groupby(['dataset','method','id'])[['isl','shorter','covered','width']].mean().to_csv(out/'by_id.csv')
if __name__=='__main__':summarize()
