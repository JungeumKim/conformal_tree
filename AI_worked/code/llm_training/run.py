"""Recalculate CP on four separate studies. Does not pool observations across studies."""
from pathlib import Path
import os,sys,json,itertools
import numpy as np, pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
root=Path(__file__).resolve().parent
src=root/'data';out=Path(os.environ.get('LLM_OUT',root/'results'));out.mkdir(parents=True,exist_ok=True)  # LLM_OUT is set by AI_worked/run/reviewer_3_8_llm.py
os.chdir(root/'authors')
sys.path.insert(0,str(root/'authors'))
from benchmarks.regression_benchmark_20_trials import fit_locally_weighted_tree, fit_cqr_tree
from conformal_tree._utils.fast_dyadic import DyadicSummaryCache,conformal_threshold
from _score_noise import perturb_ties
from equation_2_power_law import LogAccPowerLaw
from scaling.shared import fit_ds,parse_model_jsons
from scaling.laws import powlaw_ours,decay_ours
alpha=.1
m=10
reps=20
def dclm():
    data=pd.read_csv(src/'Apple_DCLM_148.csv').merge(pd.read_csv(src/'Apple_DCLM_unique.csv'),left_on=['x_tokens','x_tpr'],right_on=['tokens','tpr'],validate='one_to_one')
    p=pd.read_csv(src/'Apple_DCLM_appendix_G.csv')
    assert len(data)==len(p)==148
    # Appendix G uses billions rounded to two decimals (params) and one decimal (tokens).
    # Two token budgets round to 5.2B. TPR 160 corresponds to the smaller model.
    data['roundD']=(data.x_tokens/1e9).round(1)
    cols=[]
    for row in data.itertuples():
        sub=p[p.D_billions==row.roundD]
        assert len(sub)==1 or (len(sub)==2 and row.roundD==5.2)
        cols.append(sub.iloc[np.argmin(abs(np.log(sub.N_billions*1e9*row.x_tpr/row.x_tokens)))].name)
    assert len(set(cols))==148
    data['params_approx']=p.N_billions.to_numpy()[cols]*1.e9
    data['FLOPs']=p.FLOPs.to_numpy()[cols]
    held=((data.FLOPs>6e21)|(data.x_tpr==160)).to_numpy()
    assert held.sum()==33 and np.all(held==data.sec3_3_holdout)
    tr=~held
    y=data.y_mean10_pct.to_numpy()
    lnN=np.log(data.params_approx.to_numpy())
    lnD=np.log(data.x_tokens.to_numpy())
    target=np.log(-np.log(y[tr]/100))
    # Apple Eq. (4), same log-Huber objective and starting grid as original code.
    # Double-precision SciPy implementation for the unadjusted mean. No held-out tuning.
    def obj(p):
        a,h,b,k=p
        u=a-h*lnN[tr];v=b-k*lnD[tr]
        r=np.logaddexp(u,v)-target
        w=expit(u-v)
        g=np.clip(r,-.001,.001)
        return float(np.sum(r*g-.5*g*g)),np.array([g@w,-g@(w*lnN[tr]),g@(1-w),-g@((1-w)*lnD[tr])])
    solutions=[]
    for h,k,a,b in itertools.product([.5,1,1.5],[.5,1,1.5],[5,10,15],[5,10,15]):
        res=minimize(obj,[a,h,b,k],jac=True,method='L-BFGS-B',options={'ftol':1e-14,'gtol':1e-10,'maxiter':3000,'maxls':60})
        if res.success: solutions.append(res)
    winner=min(solutions,key=lambda z:z.fun)
    a,h,b,k=winner.x
    data['pred_pct']=100*np.exp(-np.exp(a-h*lnN)-np.exp(b-k*lnD))
    data['train']=tr
    data.to_csv(out/'DCLM_fit_split.csv',index=False)
    (out/'DCLM_fit.json').write_text(json.dumps(dict(log_A=a,alpha=h,log_B=b,beta=k,loss=winner.fun,successful_starts=len(solutions)),indent=2))
    x=np.log2(data[['x_tokens','x_tpr']].values)
    return ('DCLM_33',data.config_id.to_numpy()[held],x[held],data.pred_pct.values[held],y[held])
def gadre():
    a=pd.read_csv(src/'Gadre_104.csv').sort_values('run_id').reset_index(drop=True)
    a['M']=a.x_tokens/a.x_params
    assert np.array_equal(a.M,20*a.x_chinchilla_multiplier) and a.run_id.is_unique
    a['train']=False
    a['pred_pct']=np.nan
    params={}
    ms=[.25,.5,1.,2.,4.,8.,16.,32.]
    for k in ['c4_original','rpj','rw_original']:
        df=parse_model_jsons('exp_data/models',datasets=[k],cc_mults=ms,eval_dir='exp_data/evals')
        (p,q),(lo,er)=fit_ds(k,'c4_val','avg','exp_data/models','exp_data/evals',ms,True,True)
        params[k]=dict(loss=p.tolist(),error=q.tolist())
        keys=set(zip(er['params'],er['mults']))
        assert len(keys)==6 and set(zip(lo['params'],lo['mults']))<=keys
        within=a.x_corpus==k
        check=a[within].sort_values(['x_params','x_tokens'])
        assert np.allclose(100*(1-df.sort_values(['N','D']).err_avg),check.y_avg46_pct,atol=1e-10,rtol=0)
        a.loc[within,'train']=[(n,t) in keys for n,t in zip(a.loc[within,'x_params'],a.loc[within,'M'])]
        L=powlaw_ours((a.loc[within,'x_params'],a.loc[within,'M']),*p)
        a.loc[within,'pred_pct']=100*(1-decay_ours(L,*q))
        assert a.loc[within,'train'].sum()==6
    a.to_csv(out/'Gadre_fit_split.csv',index=False)
    (out/'Gadre_fit.json').write_text(json.dumps(params,indent=2))
    d=a[~a.train]
    assert len(d)==86
    x=pd.concat([np.log2(d[['x_params','x_tokens']]),pd.get_dummies(d.x_corpus,dtype=float)],axis=1)
    return 'Gadre_86',d.run_id.values,x.values,d.pred_pct.values,d.y_avg46_pct.values
rows=[]
partitions=[]
def q(s):return conformal_threshold(s,alpha)
def id_list(ids):return ' '.join(str(i) for i in ids)
def fold(name,ids,ix,x,y,f,i,times):
    # The same full calibration pool and test observation as in the original comparison.
    n=len(x)-1
    keep=np.arange(len(x))!=i
    xc,yc,fc,ic=x[keep],y[keep],f[keep],ids[keep]
    s=np.abs(yc-fc)
    xt=x[i:i+1]
    base=q(s)
    def emit(method,lo,hi,rep,leaves=None,fb=False):
        lo=float(lo)
        hi=float(hi)
        assert np.isfinite(lo) and np.isfinite(hi) and lo<=hi
        w=hi-lo
        # Keep exact ties when bounds are formed by different floating point operations.
        equal=np.isclose(w,2*base,atol=1e-11,rtol=1e-12)
        if equal: w=2*base
        loss=w+20*(max(lo-y[i],0.)+max(y[i]-hi,0.))
        rows.append((name,n,ids[i],rep,method,y[i],f[i] if method!='CQR' else None,lo,hi,w,
                     int(lo<=y[i]<=hi),loss,int(w<2*base),int(equal),leaves,fb))
    bounds=np.column_stack([x.min(0),x.max(0)])
    ts=perturb_ties(s,np.random.default_rng([20260726,n,ix]))
    tree=DyadicSummaryCache(xc,ts,bounds,m,max(2,n//m),8,.05).fit(hidden_x=x[i])
    loc=tree.calibration_indices(tree.hidden_leaf)
    assert len(loc)>=m-1
    ct=q(s[loc])
    for rep in times:
        st=int(np.random.default_rng([rep,n,5,ix]).integers(1<<30))
        tr,cal=train_test_split(np.arange(n),train_size=.5,random_state=st)
        k=max(2,len(tr)//m)
        assert len(tr)==n//2 and set(ic[tr]).isdisjoint(ic[cal]) and ids[i] not in ic
        assert len(set(ic))==n
        partitions.append((name,ids[i],rep,st,id_list(ic[tr]),id_list(ic[cal])))
        # For fixed f and X these two intervals are repeated only to align paired records.
        emit('Split',f[i]-base,f[i]+base,rep,1)
        emit('CT',f[i]-ct,f[i]+ct,rep,tree.n_leaves)
        t=DecisionTreeRegressor(min_samples_leaf=m,max_leaf_nodes=k,random_state=st).fit(xc[tr],s[tr])
        leaf=cal[t.apply(xc[cal])==t.apply(xt)[0]]
        q0=q(s[leaf])
        fb=not np.isfinite(q0)
        radius=q(s[cal]) if fb else q0
        emit('CART50',f[i]-radius,f[i]+radius,rep,t.get_n_leaves(),fb)
        # Unmodified authors' functions. LW and CART50 have the same auxiliary regression.
        l,u=fit_locally_weighted_tree(xc[tr],yc[tr],fc[tr],xc[cal],yc[cal],fc[cal],
                                       xt,f[i:i+1],alpha,m,k,st)
        if t.get_n_leaves()==1:
            assert np.isclose(u[0]-l[0],2*radius,rtol=1e-12,atol=1e-11)
        emit('LW',l[0],u[0],rep,t.get_n_leaves())
        l,u=fit_cqr_tree(xc[tr],yc[tr],xc[cal],yc[cal],xt,alpha,m,k,st)
        # Diagnostic refit for the leaf count only. CQR fits the response Y directly.
        t2=DecisionTreeRegressor(min_samples_leaf=m,max_leaf_nodes=k,random_state=st).fit(xc[tr],yc[tr])
        emit('CQR',l[0],u[0],rep,t2.get_n_leaves())
def fixed(data):
    name,ids,x,f,y=data
    assert len(set(ids))==len(ids) and np.isfinite(f).all()
    for i,id_ in enumerate(ids):
        fold(name,ids,i,x,y,f,i,range(reps))
    print('Done:',name,flush=True)
def internal(key):
    isC4=key=='C4'
    d=pd.read_csv(src/('Apple_C4_44.csv' if isC4 else 'RegMix_64.csv'))
    y=d.iloc[:,-1].values
    x=np.log2(d[['x_params','x_tokens']].values) if isC4 else d.filter(regex='^x_').values
    nfit=int(.3*len(d))
    if isC4: C=6.*d.x_params.values*d.x_tokens.values
    rid=d.iloc[:,0].values
    audit=[]
    for i in range(len(d)):
        for rep in range(reps):
            g=np.random.default_rng([20260726,len(d),i,rep])
            order=g.permutation(np.delete(np.arange(len(d)),i))
            tr=order[:nfit]
            use=np.r_[np.sort(order[nfit:]),i]
            assert set(tr).isdisjoint(use) and len(set(np.r_[use,tr]))==len(y)
            if isC4:
                model=LogAccPowerLaw()
                model.fit(C[tr],y[tr]/100)
                pred=100*model.predict(C[use])
            else:
                pred=Ridge(alpha=1.).fit(x[tr],y[tr]).predict(x[use])
            audit.append([rid[i],rep,' '.join(map(str,rid[tr])),' '.join(map(str,rid[use[:-1]]))])
            fold(key+'_internal',rid[use],i,x[use],y[use],pred,len(use)-1,[rep])
    pd.DataFrame(audit,columns=['test_id','rep','fit_ids','cp_ids']).to_csv(out/(key+'_internal_splits.csv'),index=False)
    print('Done:',key,flush=True)
def finish():
    cols='dataset n id split_id method y_pct center_f_pct lower upper width covered isl shorter tied leaves fallback'.split()
    z=pd.DataFrame(rows,columns=cols)
    z.to_csv(out/'intervals.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(partitions,columns='dataset id split_id seed auxiliary_ids calibration_ids'.split()).to_csv(
        out/'splits.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    from summarize import summarize
    summarize()
if __name__=='__main__':
    fixed(dclm())
    fixed(gadre())
    internal('C4')
    internal('RegMix')
    finish()
