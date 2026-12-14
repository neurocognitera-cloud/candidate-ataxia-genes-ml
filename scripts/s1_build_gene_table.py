import pandas as pd, numpy as np, re
R='/tmp/ng/raw/'; O='/tmp/ng/'
h=pd.read_csv(R+'hgnc.txt',sep='\t',dtype=str,low_memory=False)
h=h[(h.locus_group=='protein-coding gene')&h.entrez_id.notna()][['symbol','entrez_id','ensembl_gene_id','name','location']].copy()
h['entrez_id']=h.entrez_id.astype(int)
print('protein-coding genes',len(h))
# --- labels from HPO ---
def desc(obo, root):
    par={}; cur=None
    for l in open(R+obo):
        l=l.strip()
        if l.startswith('id: HP:'): cur=l[4:]
        elif l.startswith('is_a: ') and cur: par.setdefault(l[6:16],[]).append(cur)
    out={root}; st=[root]
    while st:
        x=st.pop()
        for c in par.get(x,[]):
            if c not in out: out.add(c); st.append(c)
    return out
pat=re.compile(r'ataxi|spinocerebellar|cerebellar', re.I)
def hpo(tag,hpoa,g2p,obo):
    a=pd.read_csv(R+hpoa,sep='\t',comment='#',dtype=str)
    a.columns=['dis','dname','qual','hpo']+list(a.columns[4:])
    a=a[a.qual.fillna('')!='NOT']
    AT=desc(obo,'HP:0001251'); NS=desc(obo,'HP:0000707')-AT-desc(obo,'HP:0001317')  # nervous system minus ataxia & cerebellum abn.
    names=a.groupby('dis').dname.first()
    named=set(names[names.str.contains(pat)].index)
    atax=set(a[a.hpo.isin(AT)].dis); neuro=set(a[a.hpo.isin(NS)].dis)
    g=pd.read_csv(R+g2p,sep='\t',comment='#' if tag=='2022' else None,dtype=str,header=None if tag=='2022' else 0)
    g=g.iloc[:,[0,-1]]; g.columns=['gid','dis']; g=g.drop_duplicates(); g['gid']=g.gid.astype(int)
    r=pd.DataFrame(index=h.entrez_id)
    r[f'any_{tag}']=r.index.isin(g.gid)
    r[f'core_{tag}']=r.index.isin(g[g.dis.isin(named)].gid)
    r[f'broad_{tag}']=r.index.isin(g[g.dis.isin(atax|named)].gid)
    r[f'neuro_{tag}']=r.index.isin(g[g.dis.isin(neuro)].gid)
    return r
L=hpo('2022','hpoa_2022.tsv','hpo2022_g2p.txt','hp.obo').join(hpo('latest','hpoa_latest.tsv','hpo_latest_g2p.txt','hp.obo'))
print(L.sum())
# --- GTEx ---
gt=pd.read_csv(R+'gtex_median.gct.gz',sep='\t',skiprows=2)
gt['ens']=gt.Name.str.split('.').str[0]; gt=gt.drop(columns=['Name','Description']).groupby('ens').max()
brain=[c for c in gt.columns if c.startswith('Brain')]; cer=['Brain - Cerebellar Hemisphere','Brain - Cerebellum']
other=[c for c in gt.columns if not c.startswith('Brain')]
G=pd.DataFrame(index=gt.index)
G['expr_cerebellum_log2tpm']=np.log2(gt[cer].mean(1)+1)
G['expr_brain_other_log2tpm']=np.log2(gt[[c for c in brain if c not in cer]].mean(1)+1)
G['expr_spinal_cord_log2tpm']=np.log2(gt['Brain - Spinal cord (cervical c-1)']+1)
G['expr_non_brain_log2tpm']=np.log2(gt[other].mean(1)+1)
G['expr_max_log2tpm']=np.log2(gt.max(1)+1)
G['cerebellum_specificity']=G.expr_cerebellum_log2tpm-G.expr_non_brain_log2tpm
G['brain_specificity']=np.log2(gt[brain].mean(1)+1)-G.expr_non_brain_log2tpm
tau=np.log2(gt+1); tau=(1-tau.div(tau.max(1).replace(0,np.nan),axis=0)).sum(1)/(tau.shape[1]-1)
G['tissue_specificity_tau']=tau
# --- gnomAD ---
c=pd.read_csv(R+'gnomad_constraint.tsv',sep='\t',low_memory=False)
c=c[(c.mane_select==True)|(c.mane_select=='true')] if c.mane_select.dtype!=bool else c[c.mane_select]
c=c.groupby('gene').agg(loeuf=('lof.oe_ci.upper','min'),pli=('lof.pLI','max'),missense_z=('mis.z_score','max'))
# --- interactions (only records last modified before 2022-02-14) ---
it=pd.read_csv(R+'inter_human.tsv',sep='\t',header=None,dtype=str,usecols=[1,6,14])
it.columns=['a','b','date']; it=it[it.b.str.isnumeric()]
it['date']=pd.to_datetime(it.date.str[:10],errors='coerce'); it=it[it.date<'2022-02-14']
it['a']=it.a.astype(int); it['b']=it.b.astype(int); it=it[it.a!=it.b]
e=pd.concat([it[['a','b']],it[['b','a']].rename(columns={'b':'a','a':'b'})]).drop_duplicates()
e=e[e.a.isin(h.entrez_id)&e.b.isin(h.entrez_id)]
print('PPI edges (pre-2022, directed pairs)',len(e))
e.to_csv(O+'edges_pre2022.csv',index=False)
# --- GO ---
go=pd.read_csv(R+'gene2go_human.tsv',sep='\t',header=None,usecols=[1,2,3,5,7],dtype=str)
go.columns=['gid','go','ev','term','cat']; go['gid']=go.gid.astype(int)
go=go[go.gid.isin(h.entrez_id)][['gid','go','term']].drop_duplicates()
go.to_csv(O+'go_pairs.csv',index=False)
# --- assemble ---
F=h.set_index('entrez_id').join(L)
F=F.join(G,on='ensembl_gene_id').join(c,on='symbol')
deg=e.groupby('a').size(); F['ppi_degree']=deg.reindex(F.index).fillna(0)
F['go_n_terms']=go.groupby('gid').size().reindex(F.index).fillna(0)
F.to_csv(O+'genes_base.csv')
print(F.shape); print(F.isna().mean().round(3)[F.isna().mean()>0])
