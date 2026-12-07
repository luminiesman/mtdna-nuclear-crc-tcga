import sys, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
P=Path(sys.argv[1])/"results/WP3_pilot"
f=pd.read_csv(P/"pilot_hovernet_neoplastic_features.csv").set_index("patient")
rows=[]; half=[]
for fp in sorted((P/"hovernet").glob("*.parquet")):
    d=pd.read_parquet(fp); p=fp.stem
    d=d[(d.type=="neoplastic")&d.area_um2.between(10,300)]
    g=d.groupby("tile").area_um2
    med,n=g.median(),g.size()
    big=med[n>=40]
    # expected sampling var of median ~ (1.2533*sd)^2/n per tile
    sd=g.std(); noise=((1.2533*sd)**2/n).mean()
    corr=np.sqrt(max(med.var()-noise,0))/med.mean()
    rows.append(dict(patient=p,nuc_per_tile=n.mean(),bcv=med.std()/med.mean(),bcv_ge40=big.std()/big.mean(),n_tiles_ge40=len(big),bcv_noisecorr=corr))
    for h in (0,1):
        s=d[d.tile%2==h]; m=s.groupby("tile").area_um2.median()
        a=s.area_um2
        half.append(dict(patient=p,h=h,bcv=m.std()/m.mean(),fl=(a>88.5).mean()))
r=pd.DataFrame(rows).set_index("patient").join(f[["mt_z","frac_neoplastic"]])
print(r.round(3))
for c in ["nuc_per_tile","frac_neoplastic"]:
    print("bcv vs",c,stats.spearmanr(r.bcv,r[c])); print("mt_z vs",c,stats.spearmanr(r.mt_z,r[c]))
for c in ["bcv","bcv_ge40","bcv_noisecorr"]: print(c,"vs mt_z",stats.spearmanr(r.mt_z,r[c]))
rk=r[["mt_z","bcv","nuc_per_tile"]].rank()
res=lambda y:y-np.polyval(np.polyfit(rk.nuc_per_tile,y,1),rk.nuc_per_tile)
pr=stats.pearsonr(res(rk.mt_z),res(rk.bcv))[0]; dof=15-3
print("partial rho",pr, 2*stats.t.sf(abs(pr)*np.sqrt(dof/(1-pr*pr)),dof))
h=pd.DataFrame(half)
for c in ["bcv","fl"]:
    w=h.pivot(index="patient",columns="h",values=c); rr=stats.pearsonr(w[0],w[1])[0]; print("split-half",c,round(rr,3),round(2*rr/(1+rr),3))
