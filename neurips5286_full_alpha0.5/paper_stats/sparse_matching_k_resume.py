import numpy as np, networkx as nx, time, json, sys, io, contextlib, os
sys.path.insert(0,'/home/claude/all_papers_5286_2025_neurips/src/retrieval')
from topk_graph import build_topk_graph
E=np.load('/home/claude/all_papers_5286_2025_neurips/neurips5286_full_alpha0.5/paper_emb/paper_embeddings.npy').astype(np.float64)
done=[json.loads(l) for l in open('kexp.log') if l.startswith('{')]
key={(r['N'],r['tag'],r['k']) for r in done}
def run(X,k,tag):
    S=X@X.T
    with contextlib.redirect_stdout(io.StringIO()): G=build_topk_graph(S, top_k=k)
    t=time.time(); M=nx.algorithms.matching.max_weight_matching(G,maxcardinality=True); dt=time.time()-t
    r=dict(tag=tag,N=len(X),k=k,edges=G.number_of_edges(),secs=round(dt,2),pairs=len(M),weight=float(sum(S[a,b] for a,b in M)))
    print(json.dumps(r),flush=True)
plan=[(1024,1,[0]),(5286,0,[10,20,30,50,100]),(2048,1,[10,30,100,0])]
for N,s,ks in plan:
    idx=np.arange(5286) if N==5286 else np.random.default_rng(s).choice(5286,N,replace=False)
    for k in ks:
        if (N,f"N{N}s{s}",k) in key: continue
        run(E[idx],k,f"N{N}s{s}")
print("DONE",flush=True)
