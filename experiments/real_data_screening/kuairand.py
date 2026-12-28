"""KuaiRand-Pure, random log: is exposure random, do video tags differ, and does
their relative appeal change by day?

Run: python -I kuairand.py KuaiRand-Pure/data
"""
import csv,sys,math
from collections import Counter,defaultdict
D=sys.argv[1]
print(open(D+"/video_features_basic_pure.csv").read(700)); print(open(D+"/log_random_4_22_to_5_08_pure.csv").read(500))
vids={r['video_id']:r for r in csv.DictReader(open(D+"/video_features_basic_pure.csv"))}
rows=[(int(r['time_ms']),r['video_id'],int(r['date']),int(r['is_click']),int(r['long_view']),r['tab'],r['is_rand'],int(r['is_like']),r['user_id']) for r in csv.DictReader(open(D+"/log_random_4_22_to_5_08_pure.csv"))]
rows.sort(); n=len(rows); print(n,"rand",Counter(r[6] for r in rows)); print("days",sorted(Counter(r[2] for r in rows).items()))
print("tabs",Counter(r[5] for r in rows).most_common(8),"click",sum(r[3] for r in rows)/n,"long",sum(r[4] for r in rows)/n,"like",sum(r[7] for r in rows)/n)
c=Counter(r[1] for r in rows); e=n/len(c); print("videos",len(c),"chi2/df uniform",sum((v-e)**2/e for v in c.values())/(len(c)-1), sorted(c.values())[::len(c)//8])
for col in ("tag","music_type","upload_type","video_type"):
    print(col,Counter(vids[r[1]][col] if r[1] in vids else '?' for r in rows).most_common(12))
# arms = main tag; does the ranking or the gap change between days? test arm x day interaction
def chi_inter(arm,y,period,keep):
    N,Y=Counter(),Counter()
    for r in rows:
        a=arm(r)
        if a in keep: p=period(r); N[a,p]+=1; Y[a,p]+=y(r)
    P={p for _,p in N}; A=set(keep)
    # additive on logit approx: compare to arm mean + period mean - overall, weighted residual
    from statistics import mean
    m={k:Y[k]/N[k] for k in N}; ab={a:sum(Y[a,p] for p in P)/sum(N[a,p] for p in P) for a in A}; pb={p:sum(Y[a,p] for a in A)/sum(N[a,p] for a in A) for p in P}; o=sum(Y.values())/sum(N.values())
    x=sum((m[a,p]-(ab[a]+pb[p]-o))**2*N[a,p]/(o*(1-o)) for a in A for p in P if N[a,p]); df=(len(A)-1)*(len(P)-1)
    return dict(sorted((a,round(v,4)) for a,v in ab.items())),{p:round(v,3) for p,v in sorted(pb.items())},round(x),df
tag=lambda r:(vids[r[1]]['tag'].split(',')[0] if r[1] in vids else '?')
top=[a for a,_ in Counter(map(tag,rows)).most_common(11) if a and a!='?'][:10]
for name,y in (("click",lambda r:r[3]),("long",lambda r:r[4])):
    print("TAG x DAY",name,*chi_inter(tag,y,lambda r:r[2],top),sep="\n  ")
    print("TAG x HOUR",*chi_inter(tag,y,lambda r:(r[0]//3600000+8)%24//4,top)[2:])
tv=[v for v,_ in c.most_common(300)]
x=chi_inter(lambda r:r[1],lambda r:r[4],lambda r:(r[2]%100+(r[2]//100-4)*30-22)//6,tv); print("top300 video x third",x[2:],"range",min(x[0].values()),max(x[0].values()))
