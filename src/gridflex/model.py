"""Single-market dispatch; all energy flows on AC side, SOC in MWh."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix

@dataclass(frozen=True)
class Battery:
    capacity: float=4.
    power: float=1.
    eta_c: float=.94
    eta_d: float=.93
    wear: float=3.
    dt: float=1.
    def __post_init__(self):
        v=(self.capacity,self.power,self.eta_c,self.eta_d,self.wear,self.dt)
        if not np.isfinite(v).all() or self.capacity<=0 or self.power<=0 or self.dt<=0 or not (0<self.eta_c<=1 and 0<self.eta_d<=1) or self.wear<0:
            raise ValueError("invalid battery parameters")

@dataclass(frozen=True)
class Dispatch:
    charge: np.ndarray
    discharge: np.ndarray
    soc: np.ndarray
    profit: float
    binaries: int
    gap: float

def _prices(prices):
    p=np.asarray(prices,dtype=float)
    if p.ndim!=1 or not len(p) or not np.isfinite(p).all():
        raise ValueError("prices must be a finite nonempty vector")
    return p

def evaluate(prices, b, charge, discharge, initial, terminal=None, physical=True):
    p=_prices(prices); c=np.asarray(charge,dtype=float); d=np.asarray(discharge,dtype=float)
    q=b.power*b.dt
    if c.shape!=p.shape or d.shape!=p.shape or not np.isfinite([*c,*d,initial]).all():
        raise ValueError("invalid schedule")
    if min(c.min(),d.min()) < -1e-7 or max(c.max(),d.max()) > q+1e-7:
        raise ValueError("power violation")
    if physical and np.max(np.minimum(c,d))>1e-7:
        raise ValueError("simultaneous charge/discharge")
    e=np.r_[initial,initial+np.cumsum(b.eta_c*c-d/b.eta_d)]
    if e.min()<-1e-7 or e.max()>b.capacity+1e-7 or (terminal is not None and abs(e[-1]-terminal)>1e-7):
        raise ValueError("SOC or terminal violation")
    return float(np.dot(p,d-c)-b.wear*np.sum(c+d)),e

def solve(prices, b=Battery(), initial=2., terminal=None, mode="selective"):
    """Return optimal schedule or fail closed. mode='lp' is an intentionally unsafe relaxation."""
    p=_prices(prices); n=len(p); terminal=initial if terminal is None else terminal
    if not np.isfinite([initial,terminal]).all() or not (0<=initial<=b.capacity and 0<=terminal<=b.capacity):
        raise ValueError("invalid initial/terminal SOC")
    if mode not in {"full","selective","lp"}:
        raise ValueError("unknown mode")
    # Strictly improving cycle removal proof: positive coefficient makes overlap impossible.
    r=b.eta_c*b.eta_d
    dangerous=p*(1-r)+b.wear*(1+r)<=1e-9
    binary=np.ones(n,dtype=bool) if mode=="full" else dangerous if mode=="selective" else np.zeros(n,dtype=bool)
    ix=np.flatnonzero(binary); m=len(ix); size=3*n+m
    q=b.power*b.dt
    # variables c[0:n], d[n:2n], end-SOC[2n:3n], z[3n:]
    obj=np.r_[p+b.wear,-p+b.wear,np.zeros(n+m)]
    upper=np.r_[np.full(2*n,q),np.full(n,b.capacity),np.ones(m)]
    lower=np.zeros(size); lower[3*n-1]=upper[3*n-1]=terminal
    A=lil_matrix((n+2*m,size)); rhs=np.zeros(n+2*m)
    for i in range(n):
        A[i,i]=-b.eta_c; A[i,n+i]=1/b.eta_d; A[i,2*n+i]=1
        if i: A[i,2*n+i-1]=-1
        else: rhs[i]=initial
    for k,i in enumerate(ix):
        a=n+2*k; z=3*n+k
        A[a,i]=1; A[a,z]=-q
        A[a+1,n+i]=1; A[a+1,z]=q; rhs[a+1]=q
    constraints=LinearConstraint(A.tocsc(),np.r_[rhs[:n],np.full(2*m,-np.inf)],rhs)
    res=milp(obj,integrality=np.r_[np.zeros(3*n,dtype=int),np.ones(m,dtype=int)],
             bounds=Bounds(lower,upper),constraints=constraints,options={"mip_rel_gap":1e-9})
    if not res.success or res.x is None:
        raise RuntimeError(f"dispatch not solved optimally: {res.message}")
    c,d=res.x[:n],res.x[n:2*n]
    profit,e=evaluate(p,b,c,d,initial,terminal,physical=mode!="lp")
    if not np.allclose(e[1:],res.x[2*n:3*n],atol=1e-7,rtol=0) or abs(profit+res.fun)>1e-6:
        raise RuntimeError("solver replay failed")
    return Dispatch(c,d,e,profit,m,float(getattr(res,"mip_gap",0.) or 0.))

def greedy(prices,b=Battery(),initial=2., low=25., high=60.):
    """Fixed thresholds with mandatory reachable terminal SOC, no foresight."""
    p=_prices(prices); n=len(p); q=b.power*b.dt; c=np.zeros(n); d=np.zeros(n); e=initial
    if not np.isfinite([initial,low,high]).all() or not 0<=initial<=b.capacity or low>=high: raise ValueError("invalid policy")
    for i,price in enumerate(p):
        # Feasible next state must be able to get back to initial in remaining steps.
        left=n-i-1
        lo=max(0.,e-q/b.eta_d,initial-left*q*b.eta_c)
        hi=min(b.capacity,e+q*b.eta_c,initial+left*q/b.eta_d)
        nxt=hi if price<low else lo if price>high else np.clip(e,lo,hi)
        c[i]=max(0.,(nxt-e)/b.eta_c); d[i]=max(0.,(e-nxt)*b.eta_d); e=nxt
    value,soc=evaluate(p,b,c,d,initial,initial)
    return Dispatch(c,d,soc,value,0,0.)
