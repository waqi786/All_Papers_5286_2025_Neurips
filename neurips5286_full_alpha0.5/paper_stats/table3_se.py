import json, os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
from sklearn.cluster import KMeans, AgglomerativeClustering
from tree_lib import Run, balanced_from
from desc_core import unit
REPO=".."
df=pd.read_csv(f"{REPO}/data/neurips_all.csv"); df=df[df["num_reviews"]>=3].reset_index(drop=True)
np.random.seed(42); order=np.random.permutation(len(df)); PID={n:str(df.iloc[i]["paper_id"]).strip() for n,i in enumerate(order)}
META=json.load(open(f"{REPO}/data/openreview_meta.json"))
AREAS=sorted({v.get("primary_area") for v in META.values() if v.get("primary_area")}); AT=[a.replace("_"," ") for a in AREAS]
trees={"old_a1":Run(None,tree_path=f"{REPO}/results/UF_random_prompts_all_base_blossom.json",name="old_a1",cfg={}),
       "new_a0.5":Run(None,tree_path="runs/full_a0.5/results/tree.json",name="new_a0.5",cfg={})}
leaf=trees["old_a1"].leaf_ids
for t in trees.values(): t.pos={p:i for i,p in enumerate(leaf)}
part=json.load(open("paper_emb/partitions.json"))["paper_ids"]; row={p:i for i,p in enumerate(part)}
E=np.load("paper_emb/paper_embeddings.npy").astype(np.float64); X=E[[row[int(l)] if int(l) in row else row[l] for l in leaf]]
A=np.array([AREAS.index((META.get(PID[int(l)]) or {}).get("primary_area") or "other") for l in leaf])
desc=json.load(open("analysis/full_baseline_desc_cache.json"))
from sentence_transformers import SentenceTransformer
st=SentenceTransformer("sentence-transformers/all-mpnet-base-v2",device="cpu")
emb=lambda t: unit(st.encode(t,batch_size=64,convert_to_numpy=True,normalize_embeddings=True)); GN=emb(AT)
def score(lab,D):
    K=lab.max()+1; P=np.zeros((K,len(AREAS)))
    for c,a in zip(lab,A): P[c,a]+=1
    P/=P.sum(1,keepdims=True); S=D@GN.T; f=(P*S).sum(1); t=(S.argmax(1)==P.argmax(1)).astype(float)
    return f.mean(), f.std(ddof=1)/np.sqrt(K), t.mean(), np.sqrt(t.mean()*(1-t.mean())/K)
for k in (5,7):
    base=trees["old_a1"].labels(k); K=int(base.max()+1)
    km=KMeans(n_clusters=K,n_init=10,random_state=42).fit(X)
    P={"old_a1":base,"new_a0.5":trees["new_a0.5"].labels(k),"kmeans":km.labels_,"balanced_kmeans":balanced_from(X,km,np.bincount(base)),
       "ward":AgglomerativeClustering(n_clusters=K,linkage="ward").fit_predict(X)}
    for m in ("old_a1","new_a0.5"):
        lab=np.unique(P[m],return_inverse=True)[1]; t=trees[m]
        r=score(lab,emb(t.descriptions(k))); print(f"L{k} K={K} {m} OWN: fit {r[0]:.4f}±{r[1]:.4f} top1 {r[2]:.3f}±{r[3]:.3f}",flush=True)
    for m,lab in P.items():
        lab=np.unique(lab,return_inverse=True)[1]
        r=score(lab,emb([desc[f"{m}|{k}|{c}"] for c in range(lab.max()+1)])); print(f"L{k} K={K} {m} LLM: fit {r[0]:.4f}±{r[1]:.4f} top1 {r[2]:.3f}±{r[3]:.3f}",flush=True)
