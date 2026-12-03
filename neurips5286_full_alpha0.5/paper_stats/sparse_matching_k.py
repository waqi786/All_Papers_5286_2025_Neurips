import numpy as np, networkx as nx, time, json, sys
sys.path.insert(0,'/home/claude/all_papers_5286_2025_neurips/src/retrieval')
import os; os.environ["BLOSSOM_TOP_K"]="30"
import io, contextlib
from topk_graph import build_topk_graph
E=np.load('/home/claude/all_papers_5286_2025_neurips/neurips5286_full_alpha0.5/paper_emb/paper_embeddings.npy').astype(np.float64)
out=[]
def run(X,k,tag):
    S=X@X.T
    with contextlib.redirect_stdout(io.StringIO()): G=build_topk_graph(S, top_k=k)
    t=time.time(); M=nx.algorithms.matching.max_weight_matching(G,maxcardinality=True); dt=time.time()-t
    w=sum(S[a,b] for a,b in M); pairs={frozenset(p) for p in M}
    r=dict(tag=tag,N=len(X),k=k,edges=G.number_of_edges(),secs=round(dt,2),pairs=len(M),weight=float(w))
    return r,pairs
rng=np.random.default_rng(0)
plan=[(256,s) for s in (1,2,3)]+[(1024,1),(2048,1),(5286,0)]
for N,s in plan:
    idx=np.arange(5286) if N==5286 else np.random.default_rng(s).choice(5286,N,replace=False)
    X=E[idx]; ref=None
    ks=[5,10,20,30,50,100]+([0] if N<=2048 else [])
    res={}
    for k in sorted(ks,key=lambda k: (k==0, k)):
        r,p=run(X,k,f"N{N}s{s}"); res[k]=(r,p)
        print(json.dumps(r),flush=True); out.append(r)
    refk=0 if 0 in res else 100
    rw,rp=res[refk][0]["weight"],res[refk][1]
    for k,(r,p) in res.items():
        r["weight_ratio_vs_"+("dense" if refk==0 else "k100")]=round(r["weight"]/rw,5)
        r["pair_overlap"]=round(len(p&rp)/len(rp),4)
    json.dump(out,open('kexp.json','w'),indent=1)
print("DONE")
