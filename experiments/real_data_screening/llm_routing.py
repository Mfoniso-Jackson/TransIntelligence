"""SPROUT: how much can a router gain over the best single model, by what it knows
about the prompt? Learned on the training split with every model's score
known, scored on the test split. Needs numpy and pyarrow, unlike the kernel.

Run: python -I llm_routing.py SPROUT_DIR DIRECTORY_WITH_THOSE_PACKAGES
"""
import sys,glob,re,zlib
sys.path.insert(0,sys.argv[2]); import numpy as np, pyarrow.parquet as pq
ms=['aws-claude-3-5-sonnet-v1','aws-titan-text-premier-v1','openai-gpt-4o','openai-gpt-4o-mini','wxai-granite-3-2b-instruct-8k-max-tokens','wxai-granite-3-8b-instruct-8k-max-tokens','wxai-llama-3-1-70b-instruct','wxai-llama-3-1-8b-instruct','wxai-llama-3-2-1b-instruct','wxai-llama-3-2-3b-instruct','wxai-llama-3-3-70b-instruct','wxai-mixtral-8x7b-instruct-v01','wxai-llama-3-405b-instruct']
pin=np.array([3,.5,2.5,.15,.1,.2,.9,.2,.06,.06,.9,.6,3.5]); pout=np.array([15,1.5,10,.6,.1,.2,.9,.2,.06,.06,.9,.6,3.5])
def load(k):
    q=[];d=[];s=[];c=[]
    for f in sorted(glob.glob(sys.argv[1]+f"/{k}-*.parquet")):
        for r in pq.ParquetFile(f).read(columns=["prompt","dataset"]+[f"{m}.{x}" for m in ms for x in("num_input_tokens","num_output_tokens","score")]).to_pylist():
            q.append(r["prompt"]); d.append(r["dataset"].replace("/test","")); s.append([r[m]["score"] for m in ms]); c.append([((r[m]["num_input_tokens"] or 0)*a+(r[m]["num_output_tokens"] or 0)*b)/1000 for m,a,b in zip(ms,pin,pout)])
    return q,d,np.array(s),np.array(c)   # cost in dollars per 1000 calls
D=2048
def feats(q):
    X=np.zeros((len(q),D+4),np.float32)
    for i,t in enumerate(q):
        for w in set(re.findall(r"[a-z]+|\d|[^\sa-z\d]",t.lower()[:4000])): X[i,zlib.crc32(w.encode())%D]=1
        X[i,:D]/=max(np.linalg.norm(X[i,:D]),1e-9); L=np.log1p(len(t)); X[i,D:]=[1,L/8,(L/8)**2,(L/8)**3]
    return X
tr,te=load("train"),load("test"); Xa,Xb=feats(tr[0]),feats(te[0]); G=Xa.T@Xa+3*np.eye(D+4)
lab=sorted(set(tr[1])); 
print("lambda = score points one dollar per 1000 calls is worth"); print("lambda | best single | +length only | +dataset label | +words(ridge) | oracle | gain of words over single [se] | cost single, words")
for lam in (0,.002,.005,.01,.015,.02,.05,.1,.3):
    Ua,Ub=tr[2]-lam*tr[3],te[2]-lam*te[3]; one=int(Ua.mean(0).argmax()); n=len(Ub); I=np.arange(n)
    by={l:int(Ua[[x==l for x in tr[1]]].mean(0).argmax()) for l in lab}; pl=np.array([by.get(x,one) for x in te[1]])
    W=np.linalg.solve(G,Xa.T@Ua); pw=(Xb@W).argmax(1); La=Xa[:,D:]; w2=np.linalg.solve(La.T@La+1e-3*np.eye(4),La.T@Ua); pz=(Xb[:,D:]@w2).argmax(1)
    g=Ub[I,pw]-Ub[:,one]
    print(f"{lam:6} | {Ub[:,one].mean():.4f} {ms[one][:26]} | {Ub[I,pz].mean():.4f} | {Ub[I,pl].mean():.4f} | {Ub[I,pw].mean():.4f} | {Ub.max(1).mean():.4f} | {g.mean():+.4f} [{g.std()/n**.5:.4f}] | {te[3][:,one].mean():.2f} {te[3][I,pw].mean():.2f} score {te[2][:,one].mean():.3f} {te[2][I,pw].mean():.3f} | models used {len(set(pw))}")
