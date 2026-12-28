"""AWS links between the zones of us-east-1 (CALM): how often does the fastest
link change, and what is following it worth?

First reduce each `us-east-1_*.csv` to one line per 10 seconds, named
`us-east-1_*.10s`: step, probes, first round trip, mean, largest.

Run: python -I aws_links.py DIRECTORY
"""
import csv,sys,math
from statistics import mean,median
P=sys.argv[1]; Z="abcdef"; L=[x+"2"+y for i,x in enumerate(Z) for y in Z[i+1:]]
D={}
for l in L: D[l]={int(r[0]):(float(r[2]),float(r[3])) for r in csv.reader(open(f"{P}/us-east-1_{l}.10s"))}
T=sorted(set.intersection(*[set(d) for d in D.values()])); print(len(T),"common 10s steps of",T[-1]-T[0]+1,"days",(T[-1]-T[0])/8640)
for l in L:
    H={}
    for t in T: H.setdefault(t//8640,[]).append(D[l][t][0])
    w=[median(v) for v in H.values()]; print(l,"daily median rtt us: min %d med %d max %d"%(min(w),median(w),max(w)),"| every 10 days",[round(x) for x in w[::10]])
for a in Z:
    O=[l for l in L if a in l]; h={}
    for t in T: h.setdefault(t//360,[]).append(t)
    hm=[{l:mean(D[l][t][0] for t in ts) for l in O} for ts in h.values()]
    b=[min(m,key=m.get) for m in hm]; share={l:round(b.count(l)/len(b),2) for l in O}
    fixed=min(O,key=lambda l:mean(m[l] for m in hm)); F=mean(m[fixed] for m in hm); last=mean(hm[i][b[i-1]] for i in range(1,len(hm))); o=mean(min(m.values()) for m in hm)
    e=[m for m in hm[:len(hm)//10]]; early=min(O,key=lambda l:mean(m[l] for m in e)); E=mean(m[early] for m in hm); R=mean(mean(m.values()) for m in hm)
    flips=sum(x!=y for x,y in zip(b,b[1:]))
    print("zone",a,share,f"flips {flips}/{len(b)} | random {R:.0f} first-days' best {E:.0f} best fixed {F:.0f} last hour {last:.0f} oracle {o:.0f}")
