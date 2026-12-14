import pandas as pd, numpy as np
O='/tmp/ng/'; K='/mnt/project-files/ataxia-new-genes/kaggle/'
F=pd.read_csv(O+'genes_base.csv',index_col=0)
g=F.reset_index().rename(columns={'entrez_id':'ncbi_gene_id','symbol':'gene','name':'gene_name','location':'chromosome_band',
  'any_2022':'any_disease_2022','core_2022':'ataxia_named_disease_2022','broad_2022':'ataxia_gene_2022','neuro_2022':'neuro_disease_2022',
  'any_latest':'any_disease_2026','core_latest':'ataxia_named_disease_2026','broad_latest':'ataxia_gene_2026','neuro_latest':'neuro_disease_2026'})
for c in [c for c in g.columns if c.endswith('2022') or c.endswith('2026')]: g[c]=g[c].astype(int)
g=g.drop(columns=['ppi_degree','go_n_terms'])
num=g.select_dtypes('float').columns; g[num]=g[num].round(4)
g.to_csv(K+'ataxia_genes_features.csv',index=False)
it=pd.read_csv('/tmp/ng/raw/inter_human.tsv',sep='\t',header=None,dtype=str,usecols=[1,6,14]); it.columns=['a','b','d']
it=it[it.b.str.isnumeric()]; it['a']=it.a.astype(int); it['b']=it.b.astype(int); it=it[it.a!=it.b]
ids=set(F.index); it=it[it.a.isin(ids)&it.b.isin(ids)]
it['d']=pd.to_datetime(it.d.str[:10],errors='coerce')
lo=it[['a','b']].min(1); hi=it[['a','b']].max(1); it['a']=lo; it['b']=hi
p=it.groupby(['a','b']).agg(first_recorded=('d','min'),n_records=('d','size')).reset_index()
p['first_recorded']=p.first_recorded.dt.strftime('%Y-%m-%d')
p.columns=['ncbi_gene_id_a','ncbi_gene_id_b','first_recorded','n_records']; p.to_csv(K+'protein_interactions.csv',index=False)
go=pd.read_csv(O+'go_pairs.csv'); go.columns=['ncbi_gene_id','go_id','go_term']; go.to_csv(K+'gene_ontology_annotations.csv',index=False)
print(g.shape,p.shape,(p.first_recorded<'2022-02-14').sum(),go.shape)
