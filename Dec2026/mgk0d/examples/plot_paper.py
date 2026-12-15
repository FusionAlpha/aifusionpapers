"""Render the five English manuscript figures from the archived tables."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import argparse
from paper_paths import DATA, ROOT

parser = argparse.ArgumentParser(description="Regenerate all five paper figures from the CSV tables")
parser.add_argument("--output", type=Path, default=ROOT / "results" / "figures")
output = parser.parse_args().output
output.mkdir(parents=True, exist_ok=True)
blue,red,green,black="#205C86","#B43243","#267462","#242424"
plt.rcParams.update({"font.family":"DejaVu Serif","font.size":9,"mathtext.fontset":"stix","pdf.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.7})
def read(name):
    with (DATA/(name+".csv")).open() as f:return list(csv.DictReader(f))
def series(ax,rows,x,y,fmt,color,label,scale=1,xscale=1):
    rr=sorted(rows,key=lambda r:float(r[x]))
    ax.plot([float(r[x])*xscale for r in rr],[float(r[y])*scale for r in rr],fmt,color=color,lw=1.4,ms=4.2,mew=.9,mfc="none",label=label)
def panel(ax,letter):
    ax.set_title("("+letter+")",loc="left")
    ax.grid(axis="y",color="#e2e2e2",lw=.4)
def save(fig,name):
    fig.savefig(output/(name+".pdf"),bbox_inches="tight",pad_inches=.045)
    plt.close(fig)
def legend(ax,**kw):
    ax.legend(frameon=False,fontsize=7.4,**kw)
def higher(model):
    groups={}
    for r in read("tem_candidates_"+model):
        ky=float(r["ky"])
        if ky not in groups or float(r["gamma"])>float(groups[ky]["gamma"]):groups[ky]=r
    assert set(groups)==set(np.arange(2,21)/20)
    return [groups[k] for k in sorted(groups)]

fig,axes=plt.subplots(1,3,figsize=(7.1,2.5),layout="constrained")
for j,key in enumerate(["omega","gamma"]):
    a=axes[j];panel(a,"ab"[j])
    series(a,[r for r in read("closure_controls") if r["case"]=="external CBC"],"ky",key,"-",blue,"MGK0D",.36)
    for solver,col,style,color in [("MGK1D","left","o",red),("CGYRO","right","+",green)]:
        series(a,read("adiabatic_external"),"ky_rho_s",key+"_a_over_cs_"+col,style,color,solver)
    a.set(xlabel=r"$k_y\rho_s$",ylabel=[r"$\omega_r a/c_s$",r"$\gamma a/c_s$"][j])
legend(axes[0])
a=axes[2]; panel(a,"c")
r=read("adiabatic_mode_comparison")
for col,style,solver in [("red","-","MGK0D"),("full","--","MGK1D")]:
    for part,color in [("re",blue),("im",red)]:
        series(a,r,"theta",col+"_"+part,style,color,solver+" "+part.capitalize(),xscale=1/np.pi)
a.set(xlabel=r"$\theta/\pi$",ylabel=r"$\Phi/\max |\Phi|$",xlim=(-3,3))
a.legend(frameon=False,fontsize=6.2,loc="upper left",handlelength=1.3)
save(fig,"adiabatic_cbc")
fig,axes=plt.subplots(1,2,figsize=(6.8,2.65),layout="constrained")
rr=higher("MGK0D"); ff=higher("MGK1D")
for j,key in enumerate(["omega","gamma"]):
    a=axes[j]; panel(a,"ab"[j])
    for br,c in [("ITG",blue),("TEM",red)]:
        r=rr if br=="TEM" else [r for r in read("paper_fast_v2") if r["case"]==br and r["rep"]=="1"]
        f=ff if br=="TEM" else [r for r in read("paper_ref_v2") if r["case"]==br]
        series(a,r,"ky",key,"-",c,"MGK0D "+br)
        series(a,f,"ky",key,"o",c,"MGK1D "+br)
        q = [row for row in read("qualikiz_comparison") if row["branch"] == br]
        series(a,q,"ky","QuaLiKiz_"+key,"x",c,"QuaLiKiz "+br)
    a.set(xlabel=r"$k_y\rho_s$",ylabel=[r"$\omega_r R_0/v_{ti}$",r"$\gamma R_0/v_{ti}$"][j])
handles = [Line2D([],[],color=blue,label="ITG"), Line2D([],[],color=red,label="TEM")]
for label, style, marker in [("MGK0D","-",None),("MGK1D","none","o"),("QuaLiKiz","none","x")]:
    handles.append(Line2D([],[],color=black,ls=style,marker=marker,mfc="none",ms=4,label=label))
fig.legend(handles=handles, loc="outside upper center", ncol=5, frameon=False, fontsize=8)
save(fig,"electrostatic")
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.65), layout="constrained")
matches = read("alpha0_matched")
for j, quantity in enumerate(["omega", "gamma"]):
    ax = axes[j]
    panel(ax, "ab"[j])
    for branch, color in [("ITG", blue), ("KBM", red)]:
        samples = [r for r in matches if r["branch"] == branch and r["omega_0d"]]
        reduced = [r for r in samples if r[quantity + "_0d"]]
        series(ax, reduced, "beta_percent", quantity + "_0d", "-", color, "MGK0D " + branch)
        series(ax, samples, "beta_percent", quantity + "_1d", "o", color, "MGK1D " + branch)
    ax.set(xlabel=r"$\beta_e$ (%)", ylabel=[r"$\omega_r R_0/c_s$", r"$\gamma R_0/c_s$"][j],
           xticks=np.arange(0, 2.01, .4))
legend(axes[0], ncol=1, loc="lower left")
save(fig, "electromagnetic")

colors = ["#205c86", "#a84d20", "#36816f"]
def points(ax, rows, x, y, label, style, color, scale=1):
    rows = sorted(rows, key=lambda r: float(r[x]))
    ax.plot(
        [float(r[x]) for r in rows],
        [float(r[y]) * scale for r in rows],
        style,
        color=color,
        label=label,
        markersize=4,
        markerfacecolor="none",
        linewidth=1.4,
    )


fig, axes = plt.subplots(1, 3, figsize=(7, 2.45), layout="constrained", sharey=True)
for ax, (br, ky), letter in zip(
    axes, [("ITG", 0.3), ("TEM", 0.3), ("TEM", 1.0)], "abc"
):
    for n, style in [(3, "-"), (5, "--")]:
        r = [
            r
            for r in read("field_profiles")
            if r["branch"] == br and float(r["ky"]) == ky and int(r["basis"]) == n
        ]
        t = np.array([float(i["theta"]) for i in r])
        v = np.array([complex(float(i["phi_real"]), float(i["phi_imag"])) for i in r])
        for part, c in [(v.real, colors[0]), (v.imag, colors[1])]:
            ax.plot(t / np.pi, part, style, color=c, lw=1.25)
    ax.set(xlim=(-3.5, 3.5), xlabel=r"$\theta/\pi$")
    ax.set_title(f"({letter}) {br},  {ky:.1f}", loc="left")
    ax.axhline(0, lw=0.4, color="#888")
axes[0].set_ylabel(r"$\Phi/\max|\Phi|$")
save(fig, "basis_shapes")
fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.25), layout="constrained")
for i, (axis, xlabel) in enumerate([("kappa", r"$\kappa$"), ("delta", r"$\delta$")]):
    for j, (val, yl) in enumerate(
        [("omega", r"$\omega_r R_0/v_{ti}$"), ("gamma", r"$\gamma R_0/v_{ti}$")]
    ):
        ax = axes[i, j]
        for br, c in zip(["ITG", "TEM"], colors):
            for model, style in [("MGK0D", "-"), ("MGK1D", "o")]:
                r = [
                    r
                    for r in read("miller_shape_scan")
                    if r["axis"] == axis and r["model"] == model and r["branch"] == br
                ]
                points(ax, r, axis, val, br + " " + model, style, c)
        ax.set(xlabel=xlabel, ylabel=yl)
        ax.set_title("(" + chr(97 + 2 * i + j) + ")", loc="left")
axes[0, 0].legend(frameon=False, ncol=2, fontsize=7)
save(fig, "shaping")
