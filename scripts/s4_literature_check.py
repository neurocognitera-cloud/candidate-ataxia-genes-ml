import pandas as pd, json
# PubMed counts: "<GENE>[tiab] AND (ataxia OR ataxic OR cerebellar)[tiab]", queried 2026-12-09 via NCBI E-utilities; titles read manually.
cnt=json.loads(open('/tmp/ng/lit_counts.json').read())
notes={
'MAP1A':('supporting','Map1a mutations cause Purkinje cell degeneration in mice','25788676'),
'ABCD2':('supporting','Abcd2 knockout mice develop late-onset ataxia','16223892'),
'GRID1':('supporting','Human GRID1 variants studied together with GRID2 (a known ataxia gene)','37944084'),
'RELN':('supporting','Reelin variants cause brain malformations incl. cerebellar hypoplasia','38980724;27781032'),
'KIF5C':('supporting','KIF5C neurodevelopmental disorder with neuroradiologic findings (2026)','42146894'),
'ACAD9':('supporting','ACAD9 mitochondrial encephalomyopathy case (2026)','42370067'),
'UNC80':('supporting','NALCN/UNC80 disorders review mentions ataxia','40048676'),
'GFM2':('indirect','Leigh syndrome case (Leigh often includes ataxia)','26016410'),
'GFM1':('indirect','Combined OXPHOS deficiency case reports','38204316'),
'DLG4':('indirect','DLG4-related synaptopathy (GeneReviews)','37347881'),
'PIGU':('indirect','Movement disorders in epileptic encephalopathies cohort','42407302'),
'SDHC':('indirect','Complex II deficiency case report','23322652'),
'KCNC4':('indirect','Close relative (paralog) of KCNC3, the SCA13 gene; no direct ataxia report found','20712895'),
'SLC17A7':('indirect','VGLUT1 synapse deficits in a Friedreich ataxia mouse model','29259026'),
'HPCA':('indirect','Known dystonia gene (DYT2); ataxia not reported in titles','33564903'),
'GRIN2B':('indirect','Channel-gene intellectual disability cohort','37543906'),
'TRIM46':('indirect','Target of autoantibodies in paraneoplastic cerebellar ataxia (immune, not genetic)','34921120;34489848'),
'ETFB':('indirect','Late-onset MADD (riboflavin-responsive metabolic disease) review','35309592'),
'MMAB':('indirect','Methylmalonic aciduria gene; neurological features','38034150'),
'CNTN2':('indirect','Cerebellar development role (mouse)','39604780'),
}
genes=list(cnt)
rows=[]
for g in genes:
    n=cnt[g]['n']
    if g in notes: cat,txt,p=notes[g]
    elif n==0: cat,txt,p=('none_found','No PubMed title/abstract links this gene to ataxia or the cerebellum','')
    else: cat,txt,p=('unclear','Hits are keyword overlaps (e.g. marker use, other diseases); no direct gene-ataxia report seen in top titles',';'.join(cnt[g]['ids'][:3]))
    rows.append(dict(gene=g,pubmed_hits=n,literature_category=cat,note=txt,example_pmids=p))
pd.DataFrame(rows).to_csv('/mnt/project-files/ataxia-new-genes/kaggle/candidate_literature_check.csv',index=False)
print(pd.DataFrame(rows).literature_category.value_counts())
