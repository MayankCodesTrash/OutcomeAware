#!/usr/bin/env python3
"""Scaling-pilot analysis and figures."""
from __future__ import annotations
import csv, glob, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/"src"))
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from outcomeaware.acquisition.engine import fit_frozen_model
from outcomeaware.evolution.endpoints import (endpoint_distribution_and_traffic,
                                              fitness_order, jensen_shannon)
from outcomeaware.evolution.transitions import build_beneficial_graph
from outcomeaware.experiments.endpoint_posterior import posterior_endpoints
from outcomeaware.experiments.protocol import load_benchmark
from outcomeaware.experiments.trial import directed_edges
import yaml
sys.path.insert(0, str(ROOT/"scripts"))
from run_scaling_pilot import build_sub, nested_alphabets, RULE, SEEDS, METHODS

OUT = ROOT/"results/phase3b_scaling_pilot"; FIGS = OUT/"figures"
OA = "path_relevance"
COMPS = ("infobax", "psbax_path", "permuted_traffic")
LAB = {OA:"OutcomeAware-Path","infobax":"InfoBAX-Path",
       "psbax_path":"PS-BAX-Path","permuted_traffic":"Permuted traffic"}
COL = {OA:"#2a78d6","infobax":"#eb6834","psbax_path":"#1baf7a",
       "permuted_traffic":"#c2447a"}
SURF,INK,INK2,GRID = "#fcfcfb","#1a1a19","#5c5b55","#e4e3de"
def style(ax):
    ax.set_facecolor(SURF); ax.grid(True,color=GRID,lw=.8); ax.set_axisbelow(True)
    for s in ("top","right"): ax.spines[s].set_visible(False)
    for s in ("left","bottom"): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2,labelsize=9,length=3,color=GRID)

def main():
    b = json.loads((OUT/"batch.json").read_text())
    conds = {int(k):v for k,v in b["conditions"].items()}
    runs = {(r["alphabet_size"], r["method"], int(r["seed"])): r for r in b["runs"]}
    done = sorted({k for k,_,_ in runs})
    print("completed alphabet sizes:", done)
    k8 = load_benchmark("alphabet_k8", ROOT/"data/processed")
    order = nested_alphabets(k8)
    mcfg = yaml.safe_load((ROOT/"configs/phase3b_accelerated.yaml").read_text())["model"]
    rows, diag = [], {}
    for k in done:
        bench, node, _ = build_sub(k8, order, k)
        src,dst = directed_edges(bench.graph)
        slot = {(int(a),int(bb)):i for i,(a,bb) in enumerate(zip(src,dst))}
        bg = build_beneficial_graph(bench.graph, bench.fitness, RULE)
        _,tr = endpoint_distribution_and_traffic(bg,node,order=fitness_order(bg))
        tt = np.zeros(src.size); ss=np.repeat(np.arange(bg.n_nodes),np.diff(bg.indptr))
        for a,bb,t in zip(ss,bg.indices,tr): tt[slot[(int(a),int(bb))]] += t
        acc=[]
        for sd in SEEDS:
            idx = bench.sample_indices(conds[k]["budget"], seed=sd)
            obs = bench.reveal(idx, noise_mode="deposited")
            mdl = fit_frozen_model(bench,obs,mcfg["name"],mcfg,"coherent_uninflated")
            held = np.setdiff1d(np.arange(bench.n_nodes),idx)
            mu = mdl.base.predict_mean(bench.sequences[held]); tv_=bench.fitness[held]
            pm = mdl.base.predict_mean(bench.sequences)
            dt = bench.fitness[dst]-bench.fitness[src]; dp = pm[dst]-pm[src]
            land = mdl.sample_joint(bench.sequences,64,seed=50_000+31*sd)
            _,pt = posterior_endpoints(land,bench.graph,node,RULE,with_traffic=True)
            rel=(pt>0)|(tt>0)
            pn=pt/pt.sum() if pt.sum() else pt; tn=tt/tt.sum() if tt.sum() else tt
            acc.append({"nrmse":float(np.sqrt(np.mean((mu-tv_)**2))/tv_.std(ddof=1)),
                        "edge_acc":float(np.mean((dp>0)==(dt>0))),
                        "traffic_sp":float(spearmanr(pt[rel],tt[rel]).statistic),
                        "traffic_js":float(jensen_shannon(pn,tn))})
        diag[k] = {q: float(np.mean([a[q] for a in acc])) for q in acc[0]}
        for m in (OA,*COMPS):
            a = np.array([runs[(k,m,s)]["auc_js"] for s in SEEDS])
            rs = [runs[(k,m,s)] for s in SEEDS]
            row = {"k":k,"n_genotypes":conds[k]["n_genotypes"],
                   "mutational_degree":conds[k]["mean_mutational_degree"],
                   "budget":conds[k]["budget"],
                   "relative_coverage":conds[k]["relative_coverage"],
                   "method":m,"label":LAB[m],"mean_auc":float(a.mean()),
                   "sd_auc":float(a.std(ddof=1)),
                   "per_seed_auc":";".join(f"{x:.4f}" for x in a),
                   "mean_final_js":float(np.mean([r["history"][-1]["jensen_shannon_nats"] for r in rs])),
                   "mean_final_tv":float(np.mean([r["history"][-1]["total_variation"] for r in rs])),
                   "acq_s_per_round":float(np.mean([r["timing"]["acquisition_seconds_total"]/10 for r in rs])),
                   **{f"init_{q}":diag[k][q] for q in diag[k]}}
            if m!=OA:
                oa=np.array([runs[(k,OA,s)]["auc_js"] for s in SEEDS]); d=oa-a
                row.update({"paired_diff_vs_oa":float(d.mean()),
                            "relative_auc_reduction":float((oa.mean()-a.mean())/a.mean()),
                            "wins":int((d<0).sum()),"ties":int((d==0).sum()),
                            "losses":int((d>0).sum()),
                            "per_seed_diff":";".join(f"{x:+.4f}" for x in d)})
            rows.append(row)
    print(f"\n{'k':>3s} {'n':>6s} {'deg':>5s} {'cov':>6s} {'nRMSE':>7s} {'edgeAcc':>8s} {'trafSp':>7s} | "
          + "".join(f"{LAB[m][:13]:>15s}" for m in (OA,*COMPS)))
    for k in done:
        c=conds[k]; d=diag[k]
        cells="".join(f"{[r for r in rows if r['k']==k and r['method']==m][0]['mean_auc']:15.4f}" for m in (OA,*COMPS))
        print(f"{k:3d} {c['n_genotypes']:6d} {c['mean_mutational_degree']:5.0f} "
              f"{c['relative_coverage']:6.3f} {d['nrmse']:7.4f} {d['edge_acc']:8.4f} "
              f"{d['traffic_sp']:7.4f} |{cells}")
    print(f"\n{'k':>3s} | " + "".join(f"{'d vs '+LAB[m][:11]:>26s}" for m in COMPS))
    for k in done:
        cells=""
        for m in COMPS:
            r=[x for x in rows if x["k"]==k and x["method"]==m][0]
            cells+=f"  {r['paired_diff_vs_oa']:+.4f} {r['wins']}/{r['losses']} [{r['per_seed_diff']}]"
        print(f"{k:3d} |{cells}")
    with (OUT/"scaling_statistics.csv").open("w",newline="") as fh:
        keys=sorted({k for r in rows for k in r})
        w=csv.DictWriter(fh,fieldnames=keys); w.writeheader(); w.writerows(rows)
    (OUT/"final_analysis.json").write_text(json.dumps(
        {"rows":rows,"diagnostics":diag,"conditions":conds,"completed":done},
        indent=2,sort_keys=True,default=str))
    # figures
    FIGS.mkdir(parents=True,exist_ok=True)
    xs = {"alphabet size":[conds[k]["k"] for k in done],
          "number of genotypes":[conds[k]["n_genotypes"] for k in done],
          "mutational degree":[conds[k]["mean_mutational_degree"] for k in done]}
    fig,axes=plt.subplots(1,3,figsize=(15,4.6),facecolor=SURF,sharey=True)
    for ax,(xl,xv) in zip(axes,xs.items()):
        style(ax); ax.axhline(0,color=INK2,lw=1.2)
        for m in COMPS:
            y=[[x for x in rows if x["k"]==k and x["method"]==m][0]["paired_diff_vs_oa"] for k in done]
            ax.plot(xv,y,"o-",color=COL[m],lw=2,ms=7,mec=SURF,mew=1.5,label=LAB[m])
            for k,xx in zip(done,xv):
                ds=[float(v) for v in [x for x in rows if x["k"]==k and x["method"]==m][0]["per_seed_diff"].split(";")]
                ax.plot([xx]*3,ds,"o",color=COL[m],ms=4,alpha=.4)
        ax.set_xlabel(xl,fontsize=10,color=INK2)
        if xl=="number of genotypes": ax.set_xscale("log")
    axes[0].set_ylabel("paired AUC difference\nOutcomeAware − comparator (nats)",fontsize=10,color=INK2)
    axes[0].legend(frameon=False,fontsize=9,labelcolor=INK2)
    fig.suptitle("Scaling pilot · relative acquisition advantage (3 seeds; small dots = seeds; below 0 favours OutcomeAware)",
                 fontsize=12,color=INK,x=.006,ha="left",y=1.0)
    fig.tight_layout(rect=(0,0,1,.95))
    for e in ("png","svg"): fig.savefig(FIGS/f"scaling_advantage.{e}",dpi=200,facecolor=SURF,bbox_inches="tight")
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.6,5),facecolor=SURF); style(ax)
    for m in (OA,*COMPS):
        y=[[x for x in rows if x["k"]==k and x["method"]==m][0]["mean_auc"] for k in done]
        ax.plot([conds[k]["k"] for k in done],y,"o-",color=COL[m],lw=2,ms=7,mec=SURF,mew=1.5,label=LAB[m])
    ax.set_xlabel("alphabet size k",fontsize=10,color=INK2)
    ax.set_ylabel("mean AUC of endpoint JS divergence (nats)",fontsize=10,color=INK2)
    ax.set_title("Scaling pilot · absolute performance by landscape size",fontsize=12,color=INK,loc="left",pad=12)
    ax.legend(frameon=False,fontsize=9,labelcolor=INK2)
    for e in ("png","svg"): fig.savefig(FIGS/f"scaling_absolute.{e}",dpi=200,facecolor=SURF,bbox_inches="tight")
    plt.close(fig)
    print("\nwrote scaling_statistics.csv, final_analysis.json, 2 figures")
    return 0
if __name__=="__main__": raise SystemExit(main())
