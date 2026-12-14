import pandas as pd, numpy as np, scipy.sparse as sp, warnings, json
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import lightgbm as lgb
warnings.filterwarnings('ignore')
O='/tmp/ng/'
F=pd.read_csv(O+'genes_base.csv',index_col=0)
idx={g:i for i,g in enumerate(F.index)}; N=len(F)
def adj(edges):
    e=edges[edges.a.isin(idx)&edges.b.isin(idx)]
    A=sp.csr_matrix((np.ones(len(e)),(e.a.map(idx),e.b.map(idx))),shape=(N,N)); A.data[:]=1; return A
A22=adj(pd.read_csv(O+'edges_pre2022.csv'))
go=pd.read_csv(O+'go_pairs.csv'); go=go[go.gid.isin(idx)]
terms={t:i for i,t in enumerate(go.go.unique())}
M=sp.csr_matrix((np.ones(len(go)),(go.gid.map(idx),go.go.map(terms))),shape=(N,len(terms))); M.data[:]=1
nt=np.asarray(M.sum(0)).ravel(); keep=(nt>=5)&(nt<=1000)
M=M[:,keep].tocsr(); nt=nt[keep]
term_names=go.drop_duplicates('go').set_index('go').term.reindex([t for t,k in zip(terms,keep) if k]).values
BASE=['expr_cerebellum_log2tpm','expr_brain_other_log2tpm','expr_spinal_cord_log2tpm','expr_non_brain_log2tpm','expr_max_log2tpm',
      'cerebellum_specificity','brain_specificity','tissue_specificity_tau','loeuf','pli','missense_z','ppi_degree','go_n_terms']
def label_feats(y, A, any_flag, neuro_flag):
    """features that depend on known-gene labels y (0/1 numpy). Leave-one-out for the gene itself."""
    y=y.astype(float); X=pd.DataFrame(index=F.index)
    deg=np.asarray(A.sum(1)).ravel(); npos=A@y
    X['ppi_n_ataxia_neighbors']=npos; X['ppi_frac_ataxia_neighbors']=np.where(deg>0,npos/np.maximum(deg,1),np.nan)
    A2=(A@A); A2.setdiag(0); A2.data[:]=1; d2=np.asarray(A2.sum(1)).ravel(); n2=A2@y
    X['ppi2_frac_ataxia']=np.where(d2>0,n2/np.maximum(d2,1),np.nan)
    base=y.mean(); pt=M.T@y
    mx=np.full(N,np.nan); mn=np.full(N,np.nan); best=['']*N
    for g in range(N):
        cols=M.indices[M.indptr[g]:M.indptr[g+1]]
        if len(cols)==0: continue
        p=pt[cols]-y[g]; n=nt[cols]-1
        s=np.log2((p+0.5)/(n*base+0.5))
        k=np.argmax(s); mx[g]=s[k]; mn[g]=s.mean()
    X['go_max_ataxia_enrichment']=mx; X['go_mean_ataxia_enrichment']=mn
    X['known_disease_gene']=any_flag.astype(int).values; X['known_neuro_disease_gene']=neuro_flag.astype(int).values
    return X
def design(y,A,anyf,neuf): return pd.concat([F[BASE],label_feats(y,A,anyf,neuf)],axis=1)
MODELS={
 'logistic_regression': lambda: make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=0.5,max_iter=2000,class_weight='balanced')),
 'random_forest': lambda: make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=500,min_samples_leaf=5,class_weight='balanced_subsample',n_jobs=-1,random_state=0)),
 'lightgbm': lambda: lgb.LGBMClassifier(n_estimators=400,learning_rate=0.03,num_leaves=15,min_child_samples=20,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,reg_lambda=1.0,verbose=-1,random_state=0),
}
res=[]
# ---------- 1) Cross-validation inside 2022 labels (fold-aware label features) ----------
y22=F.broad_2022.values.astype(int)
skf=StratifiedKFold(5,shuffle=True,random_state=42)
cvp={m:np.zeros(N) for m in MODELS}
for f,(tr,te) in enumerate(skf.split(np.zeros(N),y22)):
    ym=y22.copy(); ym[te]=0   # test genes treated as unknown
    X=design(ym,A22,F.any_2022,F.neuro_2022)
    # remove the test genes' own disease flags? keep: they are pre-2022 facts about any disease
    for m,mk in MODELS.items():
        mod=mk().fit(X.iloc[tr],y22[tr]); cvp[m][te]=mod.predict_proba(X.iloc[te])[:,1]
for m in MODELS:
    res.append(dict(evaluation='5-fold CV (2022 labels)',model=m,n_pos=int(y22.sum()),n=N,roc_auc=roc_auc_score(y22,cvp[m]),pr_auc=average_precision_score(y22,cvp[m]),baseline_pr=y22.mean()))
# ---------- 2) Time split: train on 2022, test on genes linked to ataxia after Feb 2022 ----------
X22=design(y22,A22,F.any_2022,F.neuro_2022)
test=~F.broad_2022.values.astype(bool); yt=F.broad_latest.values[test].astype(int)
tp={}
for m,mk in MODELS.items():
    mod=mk().fit(X22,y22); p=mod.predict_proba(X22)[:,1]; tp[m]=p
    pt=p[test]; o=np.argsort(-pt)
    r=dict(evaluation='Time split: trained Feb-2022, tested on 2026 new ataxia genes',model=m,n_pos=int(yt.sum()),n=int(test.sum()),
           roc_auc=roc_auc_score(yt,pt),pr_auc=average_precision_score(yt,pt),baseline_pr=yt.mean())
    for k in (100,500,1000): r[f'new_genes_in_top{k}']=int(yt[o[:k]].sum()); r[f'expected_by_chance_top{k}']=round(k*yt.mean(),1)
    nd=(~F.any_2022.values[test].astype(bool))
    r['roc_auc_brand_new_disease_genes']=roc_auc_score(yt[nd],pt[nd]); r['n_brand_new']=int(yt[nd].sum())
    res.append(r)
# biology-only models (no 'known disease' flags) -> judge on genes with no disease in 2022
DROP=['known_disease_gene','known_neuro_disease_gene']
Xb=X22.drop(columns=DROP); nd=~F.any_2022.values[test].astype(bool)
for m,mk in MODELS.items():
    pt=mk().fit(Xb,y22).predict_proba(Xb)[:,1][test]; o=np.argsort(-pt[nd]); yy=yt[nd]
    r=dict(evaluation='Time split, biology-only model, genes with NO known disease in 2022',model=m,n_pos=int(yy.sum()),n=int(nd.sum()),
       roc_auc=roc_auc_score(yy,pt[nd]),pr_auc=average_precision_score(yy,pt[nd]),baseline_pr=yy.mean())
    for k in (100,500,1000): r[f'new_genes_in_top{k}']=int(yy[o[:k]].sum()); r[f'expected_by_chance_top{k}']=round(k*yy.mean(),1)
    res.append(r)
# single-feature baselines on time split
for b in ['known_neuro_disease_gene','expr_cerebellum_log2tpm','ppi_frac_ataxia_neighbors','go_max_ataxia_enrichment','loeuf']:
    v=X22[b].values[test].astype(float); v=np.nan_to_num(v,nan=np.nanmedian(v)); 
    if b=='loeuf': v=-v
    res.append(dict(evaluation='Time split: single-feature baseline',model=b,n_pos=int(yt.sum()),n=int(test.sum()),roc_auc=roc_auc_score(yt,v),pr_auc=average_precision_score(yt,v),baseline_pr=yt.mean()))
R=pd.DataFrame(res); R.to_csv(O+'model_performance.csv',index=False)
pd.set_option('display.width',250); print(R.round(3).to_string())
# time split predictions (for notebook)
ts=F[['symbol']].copy(); ts['ataxia_2022']=y22; ts['ataxia_2026']=F.broad_latest.astype(int).values
for m in MODELS: ts[f'score_{m}']=tp[m]
ts.to_csv(O+'time_split_predictions.csv')
# ---------- 3) Final model: all current labels, all interactions ----------
ea=pd.read_csv('/tmp/ng/raw/inter_human.tsv',sep='\t',header=None,dtype=str,usecols=[1,6]); ea.columns=['a','b']
ea=ea[ea.b.str.isnumeric()].astype(int); ea=ea[ea.a!=ea.b]
Aall=adj(pd.concat([ea,ea.rename(columns={'a':'b','b':'a'})]))
F['ppi_degree']=np.asarray(Aall.sum(1)).ravel()
yL=F.broad_latest.values.astype(int)
XL=design(yL,Aall,F.any_latest,F.neuro_latest)
scores={}
for m,mk in MODELS.items():
    mod=mk().fit(XL,yL); scores[m]=mod.predict_proba(XL)[:,1]
    if m=='lightgbm':
        imp=pd.Series(mod.booster_.feature_importance('gain'),index=XL.columns).sort_values(ascending=False); imp=(imp/imp.sum()).round(4)
        imp.to_csv(O+'feature_importance_lightgbm.csv',header=['importance_gain_share'])
    if m=='logistic_regression':
        co=pd.Series(mod[-1].coef_[0],index=XL.columns).sort_values(); co.to_csv(O+'logistic_coefficients.csv',header=['standardized_coefficient'])
XLb=XL.drop(columns=DROP); bscores={}
for m,mk in MODELS.items(): bscores[m]=mk().fit(XLb,yL).predict_proba(XLb)[:,1]
rkb=pd.DataFrame({m:pd.Series(v).rank(pct=True).values for m,v in bscores.items()},index=F.index)
rk=pd.DataFrame({m:pd.Series(s).rank(pct=True).values for m,s in scores.items()},index=F.index)
out=F[['symbol','name','location','ensembl_gene_id']].join(XL)
for m in MODELS: out[f'score_{m}']=scores[m].round(4)
out['consensus_percentile']=rk.mean(1).round(4)
out['biology_only_percentile']=rkb.mean(1).round(4)
out['known_ataxia_gene']=yL; out['ataxia_named_disease_gene']=F.core_latest.astype(int).values
out=out.sort_values('consensus_percentile',ascending=False)
out.to_csv(O+'gene_scores_all.csv')
cand=out[out.known_ataxia_gene==0]
print(cand.head(40)[['symbol','known_disease_gene','known_neuro_disease_gene','consensus_percentile','score_lightgbm']].to_string())
print(imp.head(12))
