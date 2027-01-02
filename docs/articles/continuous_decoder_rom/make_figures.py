import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in ["Inter-Regular.ttf","Inter-SemiBold.ttf"]:
    fm.fontManager.addfont(f"/tmp/inter/extras/ttf/{f}")
plt.rcParams.update({"font.family":"Inter","font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.grid":True,"grid.alpha":0.3,"savefig.dpi":200})
O="/home/user/workspace/Scimba_dev_private/examples/examples_jax/rom/outputs/"
R={k:json.load(open(O+f"continuous_decoder_{k}.json")) for k in ["poisson","anisotropic","annulus"]}
TIT={"poisson":"P1 Poisson (N = 4225)","anisotropic":"P2 anisotropic diffusion (N = 4225)","annulus":"P3 annulus, Robin (N = 2176)"}
RD={"poisson":2,"anisotropic":4,"annulus":1}
ACC="#1f4e79"; GR="#7f7f7f"; OR="#c55a11"
fig,ax=plt.subplots(1,3,figsize=(10,3.2))
for a,(k,r) in zip(ax,R.items()):
    rk=sorted(map(int,r["pod"])); g=[r["pod"][str(i)]["galerkin"]["mean"] for i in rk]; l=[r["pod"][str(i)]["lspg"]["mean"] for i in rk]
    a.semilogy(rk,g,"o-",color=GR,ms=3,label="POD-Galerkin")
    a.semilogy(rk,l,"s--",color=GR,ms=3,alpha=.6,label="POD-LSPG")
    dg=np.array(r["decoder"]["galerkin/none"]["errors"],float); dl=np.array(r["decoder"]["lspg/none"]["errors"],float)
    stat=np.nanmedian if k=="anisotropic" else np.nanmean
    a.semilogy([RD[k]],[stat(dg)],"*",color=ACC,ms=13,label="decoder Galerkin"+(" (median)" if k=="anisotropic" else ""))
    a.semilogy([RD[k]+0.15*(1 if k!="annulus" else 0.2)],[stat(dl)],"P",color=OR,ms=9,label="decoder LSPG"+(" (median)" if k=="anisotropic" else ""))
    a.set_title(TIT[k],fontsize=9); a.set_xlabel("reduced dimension r"); a.set_xticks(rk if len(rk)<5 else rk[::3])
ax[0].set_ylabel("relative L2 error vs FOM (test mean)")
ax[0].axhline(1e-2,color=ACC,lw=.8,ls=":"); ax[2].axhline(1e-4,color=ACC,lw=.8,ls=":")
ax[0].legend(fontsize=7,frameon=False)
fig.tight_layout(); fig.savefig("/home/user/workspace/report/fig/error_vs_r.png"); plt.close(fig)

fig,ax=plt.subplots(1,3,figsize=(10,2.9))
for a,(k,r) in zip(ax,R.items()):
    t=r["training"]
    a.semilogy(t["steps"],t["train_reconstruction"],color=ACC,label="training reconstruction")
    a.semilogy(t["steps"],t["validation_error"],color=OR,ls="--",label="validation reconstruction")
    a.semilogy(t["steps"],t["batch_loss"],color=GR,lw=.8,alpha=.7,label="batch loss (relative squared)")
    a.set_title(TIT[k],fontsize=9); a.set_xlabel("Adam step")
ax[0].set_ylabel("error / loss"); ax[0].legend(fontsize=7,frameon=False)
fig.tight_layout(); fig.savefig("/home/user/workspace/report/fig/training.png"); plt.close(fig)

fig,a=plt.subplots(figsize=(6.5,2.8))
rng=np.random.default_rng(0)
for i,(k,r) in enumerate(R.items()):
    for j,(p,c) in enumerate((("galerkin/none",ACC),("lspg/none",OR))):
        e=np.array(r["decoder"][p]["errors"],float); f=e[np.isfinite(e)]
        x=i*3+j+rng.uniform(-.25,.25,f.size)
        a.semilogy(x,f,"o",ms=3,color=c,alpha=.7)
        nn=int((~np.isfinite(e)).sum())
        if nn: a.text(i*3+j,f.max()*2,f"{nn} NaN",ha="center",fontsize=7)
a.set_xticks([0,1,3,4,6,7]); a.set_xticklabels(["P1 G","P1 LSPG","P2 G","P2 LSPG","P3 G","P3 LSPG"])
a.set_ylabel("relative L2 error per test mu"); a.set_ylim(top=3e2)
fig.tight_layout(); fig.savefig("/home/user/workspace/report/fig/error_spread.png"); plt.close(fig)
