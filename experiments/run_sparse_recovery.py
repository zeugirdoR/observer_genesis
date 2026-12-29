"""Which criterion finds the true sparse net? 4 bits in a fixed order, all 64 nets scored.

    python3 experiments/run_sparse_recovery.py 1000 100 300      (trials, then sample sizes)
"""
import numpy as np, itertools, math, sys
from multiprocessing import Pool
from scipy.special import betaln, gammaln
n=4; X=np.array(list(itertools.product((0,1),repeat=n)))
sub=lambda i:[c for k in range(i+1) for c in itertools.combinations(range(i),k)]
D=[list(p) for p in itertools.product(*[sub(i) for i in range(n)])]
def prep(pa):
    off=np.cumsum([0]+[2**len(p) for p in pa]); idx=np.array([off[i]+sum((X[:,q]<<(len(p)-1-k) for k,q in enumerate(p)),np.zeros(16,int)) for i,p in enumerate(pa)])
    d=int(off[-1]); node=np.concatenate([[i]*2**len(p) for i,p in enumerate(pa)]).astype(int); M=np.array([idx[node[j]]==j for j in range(d)],float)
    a=np.array([-1+sum(2.**(len(pa[j])-len(pa[i])-1) for j in range(n) if i in pa[j]) for i in range(n)])[node]/2+1
    return idx,d,node,M,a
PR=[prep(p) for p in D]
def logratio(P,t,idx,M,a):   # log[ prod sqrt(pi) / prod (t(1-t))^(a-1/2) ]
    pi=P@M.T; return (.5*np.log(np.maximum(pi,1e-300))-(a-.5)*np.log(t*(1-t))).sum(-1)
def joint(t,idx):
    P=np.ones(t.shape[:-1]+(16,))
    for i in range(n): u=t[...,idx[i]]; P=P*np.where(X[:,i]==1,u,1-u)
    return P
def lme(x): m=x.max(); return m+math.log(np.exp(x-m).mean())
def volume_sample(pr,r):     # exact draw from the volume by rejection-free resampling
    idx,d,node,M,a=pr; t=np.clip(r.beta(a,a,size=(4000,d)),1e-12,1-1e-12); w=logratio(joint(t,idx),t,idx,M,a); w=np.exp(w-w.max()); return t[r.choice(4000,p=w/w.sum())]
_v={}
def logv(k):
    if k not in _v:
        idx,d,node,M,a=PR[k]; r=np.random.default_rng(k); t=np.clip(r.beta(a,a,size=(40000,d)),1e-12,1-1e-12); _v[k]=lme(logratio(joint(t,idx),t,idx,M,a))+betaln(a,a).sum()
    return _v[k]
def trial(q):
    law,N,s=q; r=np.random.default_rng([7,N,s,law=='volume']); k=int(r.integers(64)); pr=PR[k]
    t=volume_sample(pr,r) if law=='volume' else r.random(pr[1]); P=joint(t,pr[0]); c=r.multinomial(N,P/P.sum())
    S={m:np.zeros(64) for m in ('aic','bic','bic+volume','KT per table','lower-bound volume','exact volume')}; pred={}
    for g,(idx,d,node,M,a) in enumerate(PR):
        n1=np.array([c[(idx[node[j]]==j)&(X[:,node[j]]==1)].sum() for j in range(d)]); n0=np.array([c[(idx[node[j]]==j)&(X[:,node[j]]==0)].sum() for j in range(d)]); m=n1+n0
        with np.errstate(all='ignore'): fit=-(np.where(n1>0,n1*np.log(n1/m),0)+np.where(n0>0,n0*np.log(n0/m),0)).sum()
        S['aic'][g]=fit+d; S['bic'][g]=fit+d/2*math.log(N); S['bic+volume'][g]=fit+d/2*math.log(N/(2*math.pi))+logv(g)
        S['KT per table'][g]=-(betaln(n1+.5,n0+.5)-betaln(.5,.5)).sum(); S['lower-bound volume'][g]=-(betaln(n1+a,n0+a)-betaln(a,a)).sum()
        z=np.clip(r.beta(n1+a,n0+a,size=(1500,d)),1e-12,1-1e-12); Pz=joint(z,idx); lr=logratio(Pz,z,idx,M,a)
        S['exact volume'][g]=-(lme(lr)+betaln(n1+a,n0+a).sum()-logv(g)); pred[g]=(np.exp(lr-lr.max())[:,None]*Pz).sum(0)/np.exp(lr-lr.max()).sum()
    out={}
    for m,v in S.items():
        g=int(v.argmin()); w=np.exp(-(v-v.min())); w/=w.sum(); mix=sum(w[h]*pred[h] for h in range(64)); kl=lambda Q:(P*np.log2(P/Q)).sum()
        out[m]=(g==k,kl(pred[g]),kl(mix))
    return law,N,out
if __name__=='__main__':
    T=int(sys.argv[1]); SIZES=[int(v) for v in sys.argv[2:]] or [30,100,300,1000,3000]; J=[(l,N,s) for l in ('volume','uniform cube') for N in SIZES for s in range(T)]
    with Pool(28) as p: R=p.map(trial,J,chunksize=4)
    ms=list(R[0][2])
    for l in ('volume','uniform cube'):
        print('true parameters drawn from:',l)
        for N in SIZES:
            q=[o for a,b,o in R if a==l and b==N]
            print(f'  N={N:5d} '+' | '.join(f"{m}: {100*np.mean([o[m][0] for o in q]):4.1f}% kl {1000*np.mean([o[m][1] for o in q]):5.1f}" for m in ms))
