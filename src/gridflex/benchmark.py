"""Synthetic benchmark with independent replay and explicit provenance."""
import argparse, csv, json, time
from pathlib import Path
import numpy as np
from .model import Battery, solve, greedy

def synthetic(seed,n=168):
    rng=np.random.default_rng(seed); t=np.arange(n); h=t%24
    p=43+24*np.cos(2*np.pi*(h-18)/24)+9*np.cos(4*np.pi*(h-18)/24)+rng.normal(0,8,n)
    negative=(h>=11)&(h<=15)&(rng.random(n)<.33)
    p[negative]=-rng.uniform(20,130,negative.sum())
    spike=(h>=17)&(h<=20)&(rng.random(n)<.17); p[spike]+=rng.uniform(30,120,spike.sum())
    return p

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--out",default="results"); args=ap.parse_args()
    out=Path(args.out); out.mkdir(exist_ok=True,parents=True); rows=[]
    for seed in range(12):
        p=synthetic(seed); b=Battery(); result={}
        for mode in ("full","selective","lp","greedy"):
            start=time.perf_counter(); s=greedy(p,b) if mode=="greedy" else solve(p,b,mode=mode)
            elapsed=time.perf_counter()-start
            result[mode]=s
            rows.append(dict(seed=seed,method=mode,profit=round(s.profit,6),binaries=s.binaries,
                             overlap_mwh=round(float(np.minimum(s.charge,s.discharge).sum()),8),
                             seconds=round(elapsed,6),mip_gap=s.gap))
        assert abs(result["full"].profit-result["selective"].profit)<1e-5
        if seed==0:
            with (out/"example.csv").open("w",newline="") as f:
                w=csv.writer(f);w.writerow(["hour","price","charge_mwh","discharge_mwh","end_soc_mwh"])
                s=result["selective"]; w.writerows(zip(range(len(p)),p,s.charge,s.discharge,s.soc[1:]))
    with (out/"benchmark.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    metrics={mode:{k:float(np.mean([r[k] for r in rows if r["method"]==mode])) for k in ("profit","binaries","overlap_mwh","seconds")} for mode in ("full","selective","lp","greedy")}
    (out/"summary.json").write_text(json.dumps(metrics,indent=2)+"\n")
    # SVG plot generated without external visualization dependencies.
    cols=["#166534","#2563eb","#b45309","#64748b"]; vals=[metrics[m]["profit"] for m in metrics]; scale=330/max(vals)
    bars=''.join(f'<rect x="175" y="{40+i*60}" width="{v*scale:.2f}" height="28" fill="{cols[i]}"/><text x="10" y="{60+i*60}">{m}</text><text x="{185+v*scale:.2f}" y="{60+i*60}">{v:.0f}</text>' for i,(m,v) in enumerate(zip(metrics,vals)))
    (out/"benchmark.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="650" height="300" viewBox="0 0 650 300"><rect width="650" height="300" fill="white"/><g font-family="sans-serif" font-size="14" fill="#111827"><text x="10" y="20" font-weight="bold">Mean simulated weekly gross margin after wear (CAD)</text>{bars}<text x="10" y="285">LP is an infeasible relaxation, not an executable policy.</text></g></svg>\n')
    print(json.dumps(metrics,indent=2))

if __name__=="__main__": main()
