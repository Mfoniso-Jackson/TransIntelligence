"""After the fact: where does the regret on the links come from, and why does the
change detector do so badly? Two blocks per zone.

Run: PYTHONPATH=. python experiments/exp37_real_data/why.py LINKS_DIR
"""
import sys
from multiprocessing import get_context
from statistics import mean
from dataclasses import replace
from experiments.exp37_real_data.data import *
from experiments.exp37_real_data.run import players
from experiments.exp37_real_data import rivals
from experiments.exp34_expecting_drift.players import play
P={}
def job(k):
    here=P[k]; n=here.domain.n_steps; pl=players(n); out={}
    base=here.regret
    st={"probe":False,"r":[0.,0.],"n":0}
    def reg(t,a):
        v=base(t,a); st["r"][st["probe"]]+=v; st["n"]+=st["probe"]; return v
    d=pl["doubting"]; mk=d.investigator
    def inv(*a):
        i=mk(*a); real=i.propose
        def propose(*b,**c):
            p=real(*b,**c); st["probe"]=p is not None; return p
        i.propose=propose; return i
    here.regret=reg; play(replace(d,investigator=inv),here,str(k),n); here.regret=base
    m=n-100
    # linucb_away: share of steps on another option than the mode of the last hour ~ exploration; simple: regret split by gap size
    big=[0.,0.]
    def reg2(t,a):
        v=base(t,a); big[v>20]+=v; return v
    here.regret=reg2; play(pl["linucb_away"],here,str(k),n); here.regret=base
    b=[]; bl=play(replace(pl["change_detecting"],bandit=lambda acts:b.append(rivals.ChangeDetectingUCB(acts,n)) or b[0]),here,str(k),n)
    # lag-1 .. autocorrelation of the outcome of each option
    ac=[]
    for o in here.domain.outcomes.values():
        o=[float(v) for v in o]; mu=mean(o); dv=[v-mu for v in o]; s=sum(v*v for v in dv); ac.append([round(sum(x*y for x,y in zip(dv,dv[l:]))/s,2) for l in (1,30,360)])
    return k,round(st["r"][1]/m,2),round(st["r"][0]/m,2),f"{st['n']/m:.2%}",round(st["r"][1]/max(st["n"],1)),"| away small/big",[round(x/m,2) for x in big],"| detector changes",b[0].changes,round(bl["regret"]/m,1),ac[0],ac[-1]
bl=link_blocks(read_links(sys.argv[1])); P.update({k:v for k,v in bl.items() if k[1] in (3,11)})
print("zone,block | ours: regret from retries, from the rest, retry share, cost per retry")
with get_context("fork").Pool(4) as p:
    for r in p.imap(job,list(P)): print(*r,flush=True)
