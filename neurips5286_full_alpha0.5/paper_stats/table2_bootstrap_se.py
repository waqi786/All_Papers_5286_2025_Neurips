import json, os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ARI, normalized_mutual_info_score as NMI
from tree_lib import Run
REPO=".."
df=pd.read_csv(f"{REPO}/data/neurips_all.csv"); df=df[df["num_reviews"]>=3].reset_index(drop=True)
np.random.seed(42); order=np.random.permutation(len(df)); PID={n:str(df.iloc[i]["paper_id"]).strip() for n,i in enumerate(order)}
META=json.load(open(f"{REPO}/data/openreview_meta.json"))
AREAS=sorted({v.get("primary_area") for v in META.values() if v.get("primary_area")})
trees={"old":Run(None,tree_path=f"{REPO}/results/UF_random_prompts_all_base_blossom.json",name="old",cfg={"alpha":"1"}),
       "new":Run(None,tree_path="runs/full_a0.5/results/tree.json",name="new",cfg={"alpha":"0.5"})}
part=json.load(open("paper_emb/partitions.json"))["paper_ids"]; E=np.load("paper_emb/paper_embeddings.npy").astype(np.float64); row={p:i for i,p in enumerate(part)}
leaf=trees["old"].leaf_ids; X=E[[row[int(l)] if int(l) in row else row[l] for l in leaf]]
for t in trees.values(): t.pos={p:i for i,p in enumerate(leaf)}
A=np.array([AREAS.index((META.get(PID[int(l)]) or {}).get("primary_area") or "other") if (META.get(PID[int(l)]) or {}).get("primary_area") in AREAS else -1 for l in leaf])
rng=np.random.default_rng(0); N=len(leaf)
for k in (5,7):
    labs={n:t.labels(k) for n,t in trees.items()}; K=int(labs["old"].max()+1)
    km=KMeans(n_clusters=K,n_init=10,random_state=42).fit(X).labels_
    for n,lab in labs.items():
        nm,ar=[],[]
        for _ in range(300):
            i=rng.integers(0,N,N); nm.append(NMI(A[i],lab[i])); ar.append(ARI(km[i],lab[i]))
        print(f"L{k} K={K} {n}: NMI {NMI(A,lab):.3f} se {np.std(nm):.4f} | ARI {ARI(km,lab):.3f} se {np.std(ar):.4f}",flush=True)
