"""Zozo Open Bandit Dataset, uniform-random log: do items change over time by more
than clustered clicks explain (placebo: hours put in arbitrary groups), and how
small a difference could replay detect?

Run: python -I zozo.py all|men|women open_bandit_dataset.zip
"""
import csv,sys,zipfile,io,hashlib
from collections import Counter
c=sys.argv[1]; z=zipfile.ZipFile(sys.argv[2]); rows=[]
with z.open(f"open_bandit_dataset/random/{c}/{c}.csv") as f:
    rd=csv.reader(io.TextIOWrapper(f)); h=next(rd); t,i,k=h.index('timestamp'),h.index('item_id'),h.index('click')
    for r in rd: rows.append((r[t],int(r[i]),int(r[k])))
def inter(per):
    N,Y=Counter(),Counter()
    for r in rows: q=per(r[0]); N[r[1],q]+=1; Y[r[1],q]+=r[2]
    P={q for _,q in N}; A={x for x,_ in N}; ax={x:sum(Y[x,q] for q in P) for x in A}; nx={x:sum(N[x,q] for q in P) for x in A}
    b={q:sum(Y[x,q] for x in A)/sum(N[x,q]*ax[x]/nx[x] for x in A) for q in P}
    return sum((Y[x,q]-(E:=N[x,q]*ax[x]/nx[x]*b[q]))**2/E for x in A for q in P if ax[x])/((len(A)-1)*(len(P)-1))
hb=lambda s,g:hashlib.md5((s+g).encode()).digest()[0]%7
n=len(rows); A=len({r[1] for r in rows}); p=sum(r[2] for r in rows)/n
print(c,"chi2/df: day %.2f | placebo by minute %.2f %.2f | by hour %.2f %.2f"%(inter(lambda t:t[:10]),inter(lambda t:hb(t[:16],'a')),inter(lambda t:hb(t[:16],'b')),inter(lambda t:hb(t[:13],'a')),inter(lambda t:hb(t[:13],'b'))),
 f"| replay keeps {n/A:.0f} rows, {n/A*p:.0f} clicks; smallest detectable difference (80% power) {2.8*(2*p*(1-p)/(n/A))**.5/p:.0%} of ctr")
