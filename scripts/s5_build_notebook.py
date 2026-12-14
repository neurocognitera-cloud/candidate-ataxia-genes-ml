import nbformat as nbf
nb=nbf.v4.new_notebook(); C=[]
md=lambda s:C.append(nbf.v4.new_markdown_cell(s.strip())); code=lambda s:C.append(nbf.v4.new_code_cell(s.strip()))
md("""
# Finding new candidate ataxia genes with machine learning: a test on genes discovered after 2022
**Rodolfo B.** · research study, **not medical advice**

> ⚠️ **Research use only.** This notebook ranks genes as **hypotheses for research**. A high score does **not** mean a gene causes ataxia. Do not use it for diagnosis or genetic counselling. Not reviewed by clinical specialists.

**In one paragraph.** More than 900 genes are already linked to ataxia, but many patients still have no genetic diagnosis. We built a table of all **19,299 human protein-coding genes**, described each one with public data (activity in the cerebellum and brain, tolerance to damaging changes, protein partners, biological functions), and trained models to recognise genes that look like known ataxia genes. To test it honestly, we **froze the knowledge of February 2022**, trained only on it, and checked whether the model had ranked high the **215 genes first linked to ataxia between 2022 and 2026**, which it had never seen.
""")
md("""
## 1. The problem
- **Ataxia** = loss of coordination, usually from damage to the **cerebellum**. There are hundreds of genetic types (spinocerebellar ataxias, Friedreich ataxia, and ataxia as part of many rare syndromes).
- Even with exome or genome sequencing, a large share of patients with suspected genetic ataxia remain **without a diagnosis**: the cause may be in a gene nobody has linked to ataxia yet.
- **Question:** which genes, not yet linked to ataxia, look most like the known ataxia genes and deserve a closer look?
""")
code("""
import os, numpy as np, pandas as pd, scipy.sparse as sp, matplotlib.pyplot as plt, warnings
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import lightgbm as lgb
warnings.filterwarnings('ignore')
DATA = next((p for p in ['/kaggle/input/ataxia-candidate-genes','/kaggle/input','.','../kaggle'] if os.path.exists(os.path.join(p,'ataxia_genes_features.csv'))), '.')
G   = pd.read_csv(f'{DATA}/ataxia_genes_features.csv').set_index('ncbi_gene_id')
PPI = pd.read_csv(f'{DATA}/protein_interactions.csv')
GO  = pd.read_csv(f'{DATA}/gene_ontology_annotations.csv')
LIT = pd.read_csv(f'{DATA}/candidate_literature_check.csv')
print('Genes:', len(G), '| protein interaction pairs:', len(PPI), '| GO annotations:', len(GO))
""")
md("""
## 2. The data (all public)
| Source | What it gives | Used as |
|---|---|---|
| **HPO** (Human Phenotype Ontology), release Feb 2022 and Sep 2026 | which genes cause diseases that include ataxia | the **answer** (label) |
| **HGNC** | the list of 19,299 protein-coding genes | the gene universe |
| **GTEx** v8 | gene activity in 54 tissues, incl. cerebellum and spinal cord | features |
| **gnomAD** v4.1 | how much a gene tolerates damaging changes in healthy people (LOEUF, pLI, missense Z) | features |
| **NCBI Gene interactions** (BioGRID, HPRD, BIND) | protein partners, with the date each pair was recorded | features (network) |
| **Gene Ontology** (via NCBI) | known functions of each gene | features |

**Ataxia gene (label):** a gene linked in HPO to a disease that has ataxia (or any more specific type of ataxia) as a feature, or whose name contains ataxia / spinocerebellar / cerebellar.
""")
code("""
s = pd.DataFrame({'Feb 2022': [G.ataxia_gene_2022.sum(), G.ataxia_named_disease_2022.sum(), G.any_disease_2022.sum()],
                  'Sep 2026': [G.ataxia_gene_2026.sum(), G.ataxia_named_disease_2026.sum(), G.any_disease_2026.sum()]},
                 index=['ataxia genes (any disease with ataxia)','genes of diseases NAMED ataxia','genes linked to any disease'])
print(s)
new = G[(G.ataxia_gene_2026==1)&(G.ataxia_gene_2022==0)]
print('\\nNew ataxia genes 2022->2026:', len(new), '| of these, genes with NO known disease in 2022:', int((new.any_disease_2022==0).sum()))
print('New genes of diseases named ataxia:', ', '.join(sorted(G[(G.ataxia_named_disease_2026==1)&(G.ataxia_named_disease_2022==0)].gene)))
""")
md("""
## 3. The honest test: a time split
A model can look excellent when tested on genes that were already famous when it was trained. To avoid this, we use a **time split**:
1. **Train** using only what was known in **February 2022** (labels from HPO 2022, protein pairs recorded before 14 Feb 2022).
2. **Test** on the genes first linked to ataxia **after** that date (215 genes, 2026 HPO).

A good model should put these "future" ataxia genes near the top of its ranking.
""")
code("""
idx = {g:i for i,g in enumerate(G.index)}; N = len(G)
def adjacency(pairs):
    p = pairs[pairs.ncbi_gene_id_a.isin(idx) & pairs.ncbi_gene_id_b.isin(idx)]
    a, b = p.ncbi_gene_id_a.map(idx).values, p.ncbi_gene_id_b.map(idx).values
    A = sp.csr_matrix((np.ones(2*len(p)), (np.r_[a,b], np.r_[b,a])), shape=(N,N)); A.data[:] = 1; return A
A2022 = adjacency(PPI[PPI.first_recorded < '2022-02-14'])
A_all = adjacency(PPI)
go = GO[GO.ncbi_gene_id.isin(idx)]
terms = {t:i for i,t in enumerate(go.go_id.unique())}
M = sp.csr_matrix((np.ones(len(go)), (go.ncbi_gene_id.map(idx), go.go_id.map(terms))), shape=(N,len(terms))); M.data[:] = 1
nt = np.asarray(M.sum(0)).ravel(); keep = (nt>=5)&(nt<=1000); M = M[:,keep].tocsr(); nt = nt[keep]
print('Interaction pairs before Feb 2022:', A2022.nnz//2, '| all:', A_all.nnz//2, '| GO terms used:', keep.sum())
""")
md("""
## 4. Features (what describes each gene)
**From the gene itself** (do not depend on the labels): activity in cerebellum, other brain areas, spinal cord and other tissues; how specific to the brain/cerebellum it is; gnomAD constraint (LOEUF: low = gene does not tolerate loss; pLI; missense Z); number of protein partners and of known functions.

**"Guilt by association"** (computed from the known ataxia genes, **without the gene's own label**, and inside each training fold):
- share of the gene's protein partners (and partners of partners) that are ataxia genes;
- whether the gene has a function (GO term) shared by many ataxia genes (max and mean enrichment).

**Prior medical knowledge:** whether the gene was already linked to *any* disease, and to a nervous-system disease (at the time of training).
""")
code("""
BASE = ['expr_cerebellum_log2tpm','expr_brain_other_log2tpm','expr_spinal_cord_log2tpm','expr_non_brain_log2tpm','expr_max_log2tpm',
        'cerebellum_specificity','brain_specificity','tissue_specificity_tau','loeuf','pli','missense_z']
DISEASE_FLAGS = ['known_disease_gene','known_neuro_disease_gene']
def label_features(y, A, any_flag, neuro_flag):
    y = y.astype(float); X = pd.DataFrame(index=G.index)
    deg = np.asarray(A.sum(1)).ravel(); X['ppi_degree'] = deg
    X['ppi_n_ataxia_neighbors'] = A@y
    X['ppi_frac_ataxia_neighbors'] = np.where(deg>0, (A@y)/np.maximum(deg,1), np.nan)
    A2 = A@A; A2.setdiag(0); A2.eliminate_zeros(); A2.data[:] = 1; d2 = np.asarray(A2.sum(1)).ravel()
    X['ppi2_frac_ataxia'] = np.where(d2>0, (A2@y)/np.maximum(d2,1), np.nan)
    base = y.mean(); pt = M.T@y; mx = np.full(N,np.nan); mn = np.full(N,np.nan)
    for g in range(N):
        cols = M.indices[M.indptr[g]:M.indptr[g+1]]
        if len(cols)==0: continue
        s = np.log2((pt[cols]-y[g]+0.5)/((nt[cols]-1)*base+0.5)); mx[g] = s.max(); mn[g] = s.mean()
    X['go_n_terms'] = np.diff(M.indptr)
    X['go_max_ataxia_enrichment'] = mx; X['go_mean_ataxia_enrichment'] = mn
    X['known_disease_gene'] = any_flag.values; X['known_neuro_disease_gene'] = neuro_flag.values
    return X
def design(y, A, anyf, neuf): return pd.concat([G[BASE], label_features(y, A, anyf, neuf)], axis=1)
MODELS = {
 'Logistic regression': lambda: make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=0.5, max_iter=2000, class_weight='balanced')),
 'Random Forest':       lambda: make_pipeline(SimpleImputer(strategy='median'), RandomForestClassifier(n_estimators=500, min_samples_leaf=5, class_weight='balanced_subsample', n_jobs=-1, random_state=0)),
 'LightGBM':            lambda: lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0, n_jobs=1),
}
y22 = G.ataxia_gene_2022.values
X22 = design(y22, A2022, G.any_disease_2022, G.neuro_disease_2022)
X22.describe().T.round(2)
""")
md("""
## 5. Quick check: cross-validation inside 2022
Standard 5-fold cross-validation (the test genes' labels are hidden when features are built). This number is **optimistic**, because famous genes are easy; the time split in section 6 is the real test.
""")
code("""
skf = StratifiedKFold(5, shuffle=True, random_state=42); cv = {m: np.zeros(N) for m in MODELS}
for tr, te in skf.split(np.zeros(N), y22):
    ym = y22.copy(); ym[te] = 0
    X = design(ym, A2022, G.any_disease_2022, G.neuro_disease_2022)
    for m, mk in MODELS.items(): cv[m][te] = mk().fit(X.iloc[tr], y22[tr]).predict_proba(X.iloc[te])[:,1]
res = [dict(test='5-fold CV (2022)', model=m, ROC_AUC=roc_auc_score(y22,cv[m]), PR_AUC=average_precision_score(y22,cv[m]), PR_AUC_by_chance=y22.mean()) for m in MODELS]
pd.DataFrame(res).round(3)
""")
md("""
## 6. The real test: did the 2022 model foresee the genes discovered later?
We train on all 2022 knowledge and rank the **18,330 genes that were not ataxia genes in 2022**. Then we look where the **215** genes linked to ataxia between 2022 and 2026 landed.

We also test a **biology-only** version (without the "already linked to a disease" flags) on the hardest group: genes with **no known disease at all in 2022** (89 of the 215 new genes).
""")
code("""
test = G.ataxia_gene_2022.values==0; yt = G.ataxia_gene_2026.values[test]
nodis = G.any_disease_2022.values[test]==0
rows, curves, tscore = [], {}, {}
def topk(y, p, k): return int(y[np.argsort(-p)[:k]].sum())
for m, mk in MODELS.items():
    p = mk().fit(X22, y22).predict_proba(X22)[:,1][test]; tscore[m] = p; curves[m] = roc_curve(yt, p)
    rows.append(dict(model=m, version='full', genes_tested=int(test.sum()), new_ataxia_genes=int(yt.sum()), ROC_AUC=roc_auc_score(yt,p), PR_AUC=average_precision_score(yt,p),
                     top100=topk(yt,p,100), top500=topk(yt,p,500), top1000=topk(yt,p,1000)))
Xb = X22.drop(columns=DISEASE_FLAGS)
for m, mk in MODELS.items():
    p = mk().fit(Xb, y22).predict_proba(Xb)[:,1][test][nodis]; yy = yt[nodis]
    rows.append(dict(model=m, version='biology-only, genes with no known disease', genes_tested=int(nodis.sum()), new_ataxia_genes=int(yy.sum()), ROC_AUC=roc_auc_score(yy,p), PR_AUC=average_precision_score(yy,p),
                     top100=topk(yy,p,100), top500=topk(yy,p,500), top1000=topk(yy,p,1000)))
T = pd.DataFrame(rows)
T['expected_top100_by_chance'] = (T.new_ataxia_genes/T.genes_tested*100).round(1)
T['times_better_than_chance_top100'] = (T.top100/(T.new_ataxia_genes/T.genes_tested*100)).round(1)
T.round(3)
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(12,4.5))
for m,(f,t,_) in curves.items(): ax[0].plot(f, t, label=f'{m} (AUC {roc_auc_score(yt,tscore[m]):.2f})')
ax[0].plot([0,1],[0,1],'k--',lw=.8); ax[0].set_xlabel('false positive rate'); ax[0].set_ylabel('true positive rate'); ax[0].set_title('Time split: 2022 model vs genes found 2022-2026'); ax[0].legend()
p = tscore['Logistic regression']; o = np.argsort(-p); ks = np.arange(1, 2001)
ax[1].plot(ks, np.cumsum(yt[o])[:2000], label='model (logistic regression)'); ax[1].plot(ks, ks*yt.mean(), 'k--', label='random order')
ax[1].set_xlabel('top-k genes in the ranking'); ax[1].set_ylabel('new ataxia genes found'); ax[1].set_title('How many future ataxia genes are in the top k'); ax[1].legend()
plt.tight_layout(); plt.show()
""")
code("""
# Which future genes did the 2022 model place in its top 100?
r = pd.DataFrame({'gene': G.gene.values[test], 'score': tscore['Logistic regression'], 'became_ataxia_gene': yt, 'had_disease_2022': G.any_disease_2022.values[test]})
r['rank'] = r.score.rank(ascending=False).astype(int)
print(r[r.became_ataxia_gene==1].sort_values('rank').head(20).to_string(index=False))
""")
md("""
**Reading the result.** In the 2022 ranking, the top 100 genes contained about **10 times more future ataxia genes than chance**. For genes with no known disease at all, the biology-only models were still **5-7 times better than chance** in their top 100, but the absolute numbers are small (3-5 of 89 genes). The model is a useful **filter**, not an oracle.
""")
md("""
## 7. What drives the predictions
""")
code("""
yL = G.ataxia_gene_2026.values
XL = design(yL, A_all, G.any_disease_2026, G.neuro_disease_2026)
lr = MODELS['Logistic regression']().fit(XL, yL)
coef = pd.Series(lr[-1].coef_[0], index=XL.columns).sort_values()
gbm = MODELS['LightGBM']().fit(XL, yL)
gain = pd.Series(gbm.booster_.feature_importance('gain'), index=XL.columns); gain = (gain/gain.sum()).sort_values()
fig, ax = plt.subplots(1, 2, figsize=(13,5))
coef.plot.barh(ax=ax[0], color=np.where(coef>0,'#c0392b','#2c7fb8')); ax[0].set_title('Logistic regression (standardised coefficients)\\nred = more likely ataxia gene')
gain.plot.barh(ax=ax[1], color='#555'); ax[1].set_title('LightGBM (share of gain)')
plt.tight_layout(); plt.show()
""")
md("""
Being already known for a **nervous-system disease** is the strongest single clue. After that, sharing **functions** with ataxia genes (GO), being active in the **brain**, being **intolerant to loss** (low LOEUF) and having ataxia genes among **protein partners** all help.
""")
md("""
## 8. Candidates (2026 knowledge)
Final models are trained on the 2026 labels and all interaction data. We give **two lists**, because they mean different things:
- **List A: genes already linked to a disease, but not yet to ataxia** (full model). These are good first checks for clinicians: maybe ataxia is an under-reported feature.
- **List B: genes not linked to any disease yet** (biology-only model). These are true "new gene" hypotheses.

The final score is the average **percentile** of the 3 models (1.0 = top).
""")
code("""
scores, bscores = {}, {}
XLb = XL.drop(columns=DISEASE_FLAGS)
for m, mk in MODELS.items():
    scores[m]  = mk().fit(XL, yL).predict_proba(XL)[:,1]
    bscores[m] = mk().fit(XLb, yL).predict_proba(XLb)[:,1]
out = G[['gene','gene_name','chromosome_band','ataxia_gene_2026','any_disease_2026','neuro_disease_2026']].copy()
for m in MODELS: out['score_'+m.lower().replace(' ','_')] = scores[m].round(4)
out['consensus_percentile'] = pd.DataFrame({m: pd.Series(s).rank(pct=True).values for m,s in scores.items()}).mean(1).round(4).values
out['biology_only_percentile'] = pd.DataFrame({m: pd.Series(s).rank(pct=True).values for m,s in bscores.items()}).mean(1).round(4).values
out = out.join(XL[['expr_cerebellum_log2tpm','loeuf','ppi_frac_ataxia_neighbors','go_max_ataxia_enrichment']].round(3))
out.sort_values('consensus_percentile', ascending=False).to_csv('ataxia_gene_candidate_scores.csv')
cand = out[out.ataxia_gene_2026==0]
A_list = cand[cand.any_disease_2026==1].sort_values(['consensus_percentile','gene'], ascending=[False,True]).head(30)
B_list = cand[cand.any_disease_2026==0].sort_values(['biology_only_percentile','gene'], ascending=[False,True]).head(40)
print('List A: known disease genes, ataxia not yet recorded'); print(A_list[['gene','gene_name','consensus_percentile','expr_cerebellum_log2tpm','loeuf']].to_string(index=False))
""")
code("""
print('List B: genes with no known disease yet'); print(B_list[['gene','gene_name','biology_only_percentile','expr_cerebellum_log2tpm','loeuf']].to_string(index=False))
""")
md("""
### Literature check of the top candidates
For the 70 genes above (30 in list A, 40 in list B) we searched PubMed (title/abstract) for the gene name together with *ataxia*, *ataxic* or *cerebellar*, and read the titles of the top hits (December 2026). Categories: **supporting** (a paper links the gene to ataxia or cerebellar degeneration, in people or animals), **indirect** (related findings), **unclear** (only keyword overlaps), **none_found**. This is a quick screen, not a systematic review.
""")
code("""
L = LIT.merge(pd.concat([A_list.assign(list='A'), B_list.assign(list='B')])[['gene','list']], on='gene', how='inner')
print(L.groupby(['list','literature_category']).size().unstack(fill_value=0))
print(); print(L[L.literature_category.isin(['supporting','indirect'])][['gene','list','literature_category','note','example_pmids']].to_string(index=False))
""")
md("""
**Highlights.**
- **MAP1A** (list B): mutations in mice cause **Purkinje cell degeneration** (Purkinje cells are the main cerebellar neurons lost in many ataxias), but no human disease is recorded yet.
- **ABCD2** (list B): mice without this gene develop **late-onset ataxia**; it is a close relative of ABCD1 (adrenoleukodystrophy).
- **KCNC4** (list B): close relative of **KCNC3**, the gene of SCA13; no direct ataxia report found.
- **TRIM46** (list B): its protein is a target of the immune system in some **paraneoplastic cerebellar ataxias** (immune, not inherited).
- List B is full of **mitochondrial energy genes** (complex I and ATP synthase subunits) with no reports linking them to ataxia. Known mitochondrial diseases often include ataxia, so these are plausible but unproven.
""")
md("""
## 9. Conclusions, limits and invitation
**Conclusions**
1. Public gene data can **re-discover** ataxia genes found later: the 2022 model put about 10x more future ataxia genes than chance in its top 100.
2. The strongest clue is prior nervous-system disease; for completely new genes the signal is weaker (AUC ~0.72-0.74), but still useful as a filter.
3. Several top "new" candidates already have **animal or relative-gene evidence** (MAP1A, ABCD2, KCNC4, TRIM46), which supports the approach.

**Limits (important)**
- The **label is imperfect**: HPO lists ataxia as a feature of many syndromes; "ataxia gene" here includes genes where ataxia is a minor sign.
- New ataxia genes are partly **new annotations of known genes**, not only new discoveries.
- **Gene Ontology** annotations were downloaded in 2026, so a small leak of later knowledge into the 2022 test is possible. Protein pairs were filtered by date; GTEx (2017) and gnomAD constraint are not affected.
- Studied genes have more data (more partners, more GO terms), so the model favours **well-studied genes**.
- Repeat-expansion ataxias (SCA1, 2, 3, 6, 7, Friedreich) are caught as genes, but the model says nothing about repeat size.
- **Not medical advice, not expert-reviewed.**

**Invitation.** Neurologists, geneticists and data scientists: please check the candidate lists against unsolved ataxia cases, comment, and help correct this work. Author: **Rodolfo B.**
""")
md("""
### Sources
HPO (hpo.jax.org; Gargano et al., Nucleic Acids Res 2024) · HGNC · GTEx v8 (GTEx Consortium, Science 2020) · gnomAD v4.1 (Chen et al., Nature 2024) · NCBI Gene / GeneRIF interactions (BioGRID, HPRD, BIND) · Gene Ontology (via NCBI gene2go). Please cite the original sources.
""")
nb['cells']=C; nb.metadata['kernelspec']={'name':'python3','display_name':'Python 3','language':'python'}
nbf.write(nb,'/mnt/project-files/ataxia-new-genes/kaggle/ataxia_new_genes.ipynb')
