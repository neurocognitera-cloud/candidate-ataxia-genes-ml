import pandas as pd, re, sys
R='/tmp/ng/raw/'
def load_hpoa(f):
    return pd.read_csv(R+f, sep='\t', comment='#', dtype=str, header=None if False else 0) if False else pd.read_csv(R+f, sep='\t', comment='#', dtype=str)
def desc(obo, root='HP:0001251'):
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
for tag,hpoa,g2p,obo in [('2022','hpoa_2022.tsv','hpo2022_g2p.txt','hp2022.obo'),('latest','hpoa_latest.tsv','hpo_latest_g2p.txt','hp.obo')]:
    a=pd.read_csv(R+hpoa, sep='\t', comment='#', dtype=str)
    if 'database_id' not in a.columns: a=pd.read_csv(R+hpoa, sep='\t', skiprows=4, dtype=str)
    a.columns=[c.lstrip('#') for c in a.columns]
    idc=[c for c in a.columns if 'atabase' in c or c=='DatabaseID'][0]; nm=[c for c in a.columns if 'isease' in c and 'ame' in c][0]
    names=a.groupby(idc)[nm].first()
    D=desc(obo)
    hpc=[c for c in a.columns if 'HPO' in c.upper() and 'ID' in c.upper()][0]
    qual=[c for c in a.columns if 'ualifier' in c][0]
    ataxdis=set(a[(a[hpc].isin(D))&(a[qual].fillna('')!='NOT')][idc])
    namedis=set(names[names.str.contains(pat)].index)
    g=pd.read_csv(R+g2p, sep='\t', comment='#' if tag=='2022' else None, dtype=str, header=None if tag=='2022' else 0)
    if tag=='2022': g.columns=['gid','sym','hpo','hname','f1','f2','info','src','dis']
    else: g.columns=['gid','sym','hpo','hname','freq','dis']
    gd=g[['gid','sym','dis']].drop_duplicates()
    core=set(gd[gd.dis.isin(namedis)].sym); broad=set(gd[gd.dis.isin(ataxdis)].sym)
    print(tag, 'diseases named ataxia:',len(namedis),'genes core:',len(core),'| diseases with ataxia feature:',len(ataxdis),'genes broad:',len(broad), 'all genes in HPO:', gd.sym.nunique())
    pd.Series(sorted(core)).to_csv(f'/tmp/ng/core_{tag}.txt',index=False,header=False)
    pd.Series(sorted(broad)).to_csv(f'/tmp/ng/broad_{tag}.txt',index=False,header=False)
