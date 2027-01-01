# GridFlex: auditable battery dispatch optimization

**AI-assisted portfolio prototype** for developing industrial energy-market optimization skills. This is not past employment, an independent research publication, a production trading system, or a claim of novel optimization theory. The engineering contribution is a reusable, sparse constraint construction, a sign-aware binary policy, independent physical replay and reproducible comparisons.

## Problem and implementation

A grid-scale battery has capacity 4 MWh and 1 MW bidirectional converter; hourly prices are specified in CAD/MWh. For hour t, let c,d be grid-side MWh purchased/sold, e the stored MWh at end of the hour, and p the settlement price (negative prices allowed). Charge/discharge efficiencies are 0.94 and 0.93; throughput wear is an illustrative CAD 3 per MWh of AC-side flow. For interval duration dt and power P:

- maximize sum[t] p[t](d[t]-c[t]) - k(c[t]+d[t]);
- e[t]=e[t-1]+eta_c*c[t]-d[t]/eta_d, with 0 <= e <= E;
- 0 <= c,d <= P*dt, and never charge/discharge together;
- e[-1] = e[initial] = 2 MWh for a fair weekly comparison.

The full MILP uses binary z[t] with c[t] <= P*dt*z[t] and d[t] <= P*dt*(1-z[t]). SciPy's HiGHS solver solves the sparse matrix; independent forward replay checks every power/SOC bound, terminal state, exclusivity, objective and state agreement.

### Why not relax all binary constraints?

Set r=eta_c*eta_d. If both c and d are positive, decrease c by delta and d by r*delta, for delta <= min(c,d/r). The stored energy is unchanged and the margin rises by delta*[p(1-r)+k(1+r)]. Whenever this coefficient is strictly positive, overlapping flows cannot be optimal; therefore those binaries may be omitted while retaining the optimum. At zero or negative coefficient, retain the binary conservatively. This proof assumes only single-price settlement, linear throughput wear and independent interval power bounds. It is not generally transferable to reserve products, separately priced import/export, nonlinear losses or coupled ramp constraints.

The unguarded LP can earn fake profit at negative prices by deliberately wasting energy. For a one-hour full battery with eta_c=eta_d=0.8, wear=0 and p=-100, the LP chooses c=1 and d=0.64 MWh, earning CAD36 without changing SOC; the physical MILP earns zero. This independently calculable stress fixture is covered by a test.

## Reproduce

Python 3.11–3.13; NumPy 2.3.5 and SciPy 1.17.0.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
python -m unittest discover -s tests -v
gridflex --out results
```

The benchmark is 12 transparent synthetic 168-hour price series (seeds 0–11): deterministic diurnal harmonics, Gaussian fluctuations, random negative midday prices, occasional evening spikes. Generator parameters and random seeds are in benchmark.py. No real market settlement, customer data, or external proprietary dataset is used. Synthetic data and results are released under the repository MIT licence. Fixed threshold baseline: charge below CAD25/MWh, discharge above CAD60/MWh, otherwise idle except actions required to keep the terminal state reachable. Idle baseline earns zero. Full MILP and selective MILP assume perfect foresight; fixed thresholds are intentionally simple. Profit excludes capex, O&M, ancillary revenue, network charges, taxes and physical battery aging beyond linear wear; do not interpret it as project ROI or forecast.

![Benchmark chart](results/benchmark.svg)

Recorded output on the execution host: mean weekly simulated margin, full and selective CAD 2,765.09, greedy CAD 1,481.02. Selective MILP averaged 9.92 binary variables vs 168 full (94.1% reduction), matched full objective on each of 12 seeds, and had no overlapping flows. Total LP matched the same weekly results and never overlapped for these particular seeds; its negative-price failure is established by the separate stress fixture, not claimed in the weekly benchmark. Wall-clock timings in results/benchmark.csv depend on the environment; no general speed guarantee. Perfect foresight is an oracle upper benchmark, not a deployable forecast.

## Verification and references

- Bounded deterministic replay; analytical two-step efficiency/wear and negative pricing tests; tiny lossless exhaustive enumeration (3^5 schedules); randomized full-vs-selective MILP comparison; infeasible terminal and invalid inputs.
- [Ageing and Efficiency Aware Battery Dispatch for Arbitrage Markets Using Mixed Integer Linear Programming (Energies, 2019)](https://doi.org/10.3390/en12060999) studies profitability after aging and efficiency. Our linear throughput wear is a simplification, not that model reproduced.
- [Use of battery storage systems for price arbitrage operations in the 15- and 60-min German intraday markets (2018)](https://www.sciencedirect.com/science/article/pii/S0378779618300282) identifies uneconomic/unphysical simultaneous actions at negative prices; our explicit stress test illustrates that failure.
- [NREL/TP-7A40-80556, Use of Operating Agreements and Energy Storage to Reduce Photovoltaic Interconnection Costs](https://www.nrel.gov/docs/fy22osti/80556.pdf) demonstrates optimization with battery power and SOC constraints in an applied engineering setting.
- [SciPy MILP documentation](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.optimize.milp.html) describes the HiGHS wrapper.
- Motivation: [Northland Power, Analyst, Market Operations and Optimization, R-26133](https://northlandpower.wd3.myworkdayjobs.com/ExternalCS/job/Careers-Toronto-ON-Canada/Analyst--Market-Operations-and-Optimization_R-26133) calls for optimization/quantitative modeling and energy-storage analysis. No employer data or affiliation.

## Limits and future work

Add rolling probabilistic price forecasts with nonanticipative dispatch and out-of-sample evaluation before operational claims; add reserve availability, price scenarios, network constraints and nonlinear aging when appropriate. A single perfectly known price sequence cannot support a commercial trading recommendation.
