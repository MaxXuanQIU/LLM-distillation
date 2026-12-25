"""Draw acquisition and retention figures. Run as a module to rebuild the development figure."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(comparisons, destination):
    """Show paired accuracy effects on covered and untrained tasks at the same checkpoints."""
    rows = [
        ("Qwen3, 75% vs. broad","q3 coverage 75 minus 0"),
        ("Qwen2.5, 75% vs. broad","q25 coverage 75 minus 0"),
        ("Equal tokens, 75% vs. broad","equal-token coverage 75 minus 0"),
        ("Long vs. clipped, broad","length 16384 minus 1024 at 0%"),
        ("Long vs. clipped, 75%","length 16384 minus 1024 at 75%"),
        ("Anchor vs. control, strict selection","selected anchor minus selected smaller update"),
        ("Anchor vs. control, value selection","content-matched anchor minus smaller update"),
        ("Verified vs. sampled targets","verified minus sampled SFT targets at 75%"),
    ]
    rows = [(label,key) for label,key in rows if key in comparisons]
    panels = [
        ("Covered tasks", [("final_value","Final value","#26647e","o"),
                           ("science","Strict physics","#a74932","s"),
                           ("format","Strict JSON","#69528a","^")]),
        ("Untrained tasks", [("general","Checklist","#247463","D"),
                             ("arc","ARC letters","#9a581d","s")]),
    ]
    fig, axes = plt.subplots(1,2,figsize=(10.1,4.6),sharex=True,sharey=True,layout="constrained")
    y = np.arange(len(rows))
    for ax,(title,series) in zip(axes,panels,strict=True):
        ax.axvline(0,color="0.55",lw=.8,ls="--")
        for offset,(task,label,color,marker) in zip(np.linspace(-.22,.22,len(series)),series,strict=True):
            effects = [comparisons[key][task] for _,key in rows]
            lower,upper = np.asarray([e["paired_item_ci"] for e in effects]).T
            ax.hlines(y+offset,lower,upper,color=color,lw=1.15)
            ax.plot([e["delta_pp"] for e in effects],y+offset,ls="none",marker=marker,
                    color=color,ms=4,label=label)
        ax.set(title=title,xlabel="Accuracy change (percentage points)")
        ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.14),ncol=len(series),
                  fontsize=8,handletextpad=.25,columnspacing=.7)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        for edge in y[:-1]+.5:
            ax.axhline(edge,color="0.92",lw=.55,zorder=0)
    axes[0].set_yticks(y,[label for label,_ in rows])
    axes[0].set_ylim(len(rows)-.5,-.5)
    fig.savefig(destination,dpi=180)
    plt.close(fig)


def draw_archive(formats, heldout, destination, fresh=None):
    """Compare training effects across ARC splits and held-out answer prefixes."""
    from matplotlib.lines import Line2D

    fig, (acc,kl) = plt.subplots(1,2,figsize=(8.4,2.8),layout="constrained")
    series = [(formats["off_policy_minus_original"],"#276278","o","Initial ARC (400)")]
    if fresh is not None:
        series.append((fresh["off_policy_minus_original"],"#a44f2d","s","Held-out ARC (384)"))
    rows = [(acc,(("Letter accuracy","letter_accuracy_pp"),("Option-text accuracy","text_accuracy_pp"),
                  ("Letter minus text","letter_minus_text_pp")),"Accuracy change (percentage points)"),
            (kl,(("Teacher-answer token",None),("ARC, full vocabulary","decision_kl"),
                 ("ARC, letters only","letter_kl")),"Change in teacher-to-student KL (nats)")]
    for ax,group,xlabel in rows:
        for y,(_,key) in enumerate(group):
            if key is None:
                lo,hi = heldout["prompt_ci95"]
                ax.plot([lo,hi],[y,y],lw=1.7,color="#525252")
                ax.plot(heldout["mean_change"],y,"D",ms=4.2,color="#525252")
                continue
            for index,(effects,color,marker,_) in enumerate(series):
                value = effects[key]
                lo,hi = value["paired_item_ci95"]
                position = y + (index-(len(series)-1)/2)*.29
                ax.plot([lo,hi],[position,position],lw=1.7,color=color)
                ax.plot(value["mean"],position,marker=marker,ms=4.4,color=color)
        ax.axvline(0,color="#737373",ls="--",lw=.8)
        ax.set(yticks=range(len(group)),yticklabels=[label for label,_ in group],xlabel=xlabel,
               ylim=(len(group)-.5,-.5))
        ax.tick_params(axis="both",labelsize=8)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
    acc.set_title("Answer procedure",fontsize=10)
    kl.set_title("Prediction context",fontsize=10)
    handles = [Line2D([],[],marker=m,color=c,lw=1.7,label=label) for _,c,m,label in series]
    handles.append(Line2D([],[],marker="D",color="#525252",lw=1.7,label="Broad teacher answers (200)"))
    fig.legend(handles=handles,loc="outside lower center",ncol=len(handles),frameon=False,fontsize=8)
    fig.savefig(destination,metadata={"Title":"Teacher imitation and answer-format effects",
                                      "CreationDate":None,"ModDate":None})
    plt.close(fig)


def paired_effect_plot(row_labels, series, title, xlabel, ticks, destination):
    """Draw one compact panel of whole-question intervals for the ACM columns."""
    fig,ax = plt.subplots(figsize=(3.5,1.95),layout="constrained")
    centers = np.arange(len(row_labels))
    ax.axvline(0,color="0.55",lw=.75,ls="--",zorder=0)
    for offset,(label,color,marker,values) in zip(np.linspace(-.21,.21,len(series)),series,strict=True):
        assert len(values)==len(row_labels)
        effects = [v[0] for v in values]
        y = centers + offset
        ax.hlines(y,[v[1][0] for v in values],[v[1][1] for v in values],color=color,lw=1.65)
        ax.plot(effects,y,linestyle="none",marker=marker,color=color,ms=3.8,label=label)
    ax.set(yticks=centers,yticklabels=row_labels,xticks=ticks,ylim=(len(centers)-.48,-.48),xlabel=xlabel)
    ax.set_title(title,fontsize=9)
    ax.xaxis.label.set_size(7.5)
    ax.tick_params(labelsize=7,length=2)
    ax.tick_params(axis="y",length=0)
    ax.spines[["top","right","left"]].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(),loc="outside lower center",ncol=len(series),
               fontsize=7,frameon=False,handletextpad=.1,columnspacing=.6)
    fig.savefig(destination,metadata={"Title":title,"CreationDate":None,"ModDate":None})
    plt.close(fig)


def draw_preservation(components, totals, destination):
    """Separate retained and newly acquired successes for the selected checkpoints."""
    tasks = ("final_value","general","arc")
    for task in tasks:
        parts = components[task]
        assert np.isclose(parts["retained"]["anchor_minus_control_pp"] + parts["new"]["anchor_minus_control_pp"],
                          totals[task]["delta_pp"])
    series = []
    for key,label,color,marker in (("retained","Retained","#276278","o"),("new","New","#a44f2d","s")):
        values = [(components[t][key]["anchor_minus_control_pp"],components[t][key]["paired_item_ci"]) for t in tasks]
        series.append((label,color,marker,values))
    series.append(("Total correct","#353535","D",[(totals[t]["delta_pp"],totals[t]["paired_item_ci"]) for t in tasks]))
    paired_effect_plot(("Physics value","General checklist","ARC letter"),series,"Retention and acquisition",
                       "Penalty minus lower learning rate (points)",[-20,-10,0,10],destination)


def draw_physics_format(comparisons, wording, destination):
    """Show the same two fresh physics outcomes for the two students and the paired teacher wording test."""
    cases = [comparisons["verified minus sampled SFT targets at 75%"],comparisons["q25 coverage 75 minus 0"]]
    teacher = wording["splits"]["confirm"]["answer_box_minus_no_explanation"]
    series = []
    for metric,teacher_metric,label,color,marker in (("number_only","number_only","Number only","#276278","o"),
                                                    ("final_value","correct","Correct final value","#a44f2d","s")):
        v = teacher[teacher_metric]
        values = [(row[metric]["delta_pp"],row[metric]["paired_item_ci"]) for row in cases]
        values.append((v["difference"],v["ci95"]))
        series.append((label,color,marker,values))
    paired_effect_plot(("Qwen3 targets","Qwen2.5 coverage","Teacher wording"),series,"Format and correctness",
                       "Change on 192 physics questions (points)",[-100,-50,0,50,100],destination)


def draw_coverage(snapshot, destination):
    """Plot every original seed in the fixed 25%-versus-broad development comparison."""
    tasks = snapshot['development']['coverage_25_minus_broad_KL']['tasks']
    outcomes = {}
    for metric,label in [('final_value','Final number'),('science','Strict number'),('format','Strict JSON'),
                         ('general','Checklist'),('arc','ARC letter')]:
        outcomes[label] = [100*(r['after']-r['before'])/r['n'] for r in tasks[metric]['per_seed']]
    scenarios = {}
    for name,cell in snapshot['numerical_coverage']['25']['physics_families'].items():
        scenarios[name.capitalize()] = [100*(r['gained']-r['lost'])/cell['n']
                                        for _,r in sorted(cell['per_seed'].items())]
    fig,axes = plt.subplots(1,2,figsize=(7.1,2.48),sharex=True)
    fig.subplots_adjust(left=.14,right=.99,bottom=.30,top=.85,wspace=.63)
    styles = [('o','#276278'),('s','#aa552e'),('^','#585373')]
    for ax,rows,title in zip(axes,(outcomes,scenarios),('Development outcomes','Final number by physics scenario'),strict=True):
        y = np.arange(len(rows))
        for i,(marker,color) in enumerate(styles):
            ax.scatter([values[i] for values in rows.values()],y+(i-1)*.16,
                       s=23,marker=marker,color=color,zorder=3,label=f'Seed {i+1}')
        ax.axvline(0,color='#686868',linewidth=.8,linestyle='--')
        ax.set(yticks=y,yticklabels=rows.keys(),xticks=[-20,0,20,40,60,80],xlim=(-22,82),ylim=(len(rows)-.5,-.5))
        ax.grid(axis='y',color='#e4e4e4',lw=.6)
        ax.tick_params(labelsize=8,length=0)
        ax.spines[['top','right','left']].set_visible(False)
        ax.set_title(title,fontsize=10)
    fig.text(.52,.13,'Change in accuracy, 25% coverage minus broad-only (percentage points)',ha='center',fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,fontsize=8,handletextpad=.3)
    fig.savefig(destination,bbox_inches='tight',metadata={'Title':'Effects of targeted prompt coverage on development',
                                                         'CreationDate':None,'ModDate':None})
    plt.close(fig)


def draw_coverage_banks(development,confirmation,destination):
    """Display each bank's mean and full range across three paired training orders."""
    families = ("net force","electrical energy","heat","lifting power")
    fig,ax = plt.subplots(figsize=(3.55,2.05),layout="constrained")
    for data,label,offset,color,marker in ((development,"Development",-.13,"#276278","o"),
                                            (confirmation,"Held-out",.13,"#a44f2d","s")):
        assert set(data)==set(families)
        orders = sorted(data[families[0]]["per_seed"])
        assert len(orders)==3 and all(sorted(data[f]["per_seed"])==orders for f in families)
        sizes = np.asarray([data[f]["n"] for f in families])
        net = np.asarray([[data[f]["per_seed"][s]["gained"]-data[f]["per_seed"][s]["lost"]
                           for s in orders] for f in families])
        changes = np.vstack([100*net.sum(axis=0)/sizes.sum(),100*net/sizes[:,None]])
        y = np.arange(len(changes))+offset
        ax.hlines(y,changes.min(axis=1),changes.max(axis=1),color=color,lw=1.4)
        ax.plot(changes.mean(axis=1),y,linestyle="none",marker=marker,color=color,ms=3.8,label=label)
    ax.axvline(0,color="0.48",ls="--",lw=.7,zorder=0)
    ax.axhline(.5,color="0.87",lw=.6,zorder=0)
    ax.set(yticks=range(5),yticklabels=["All questions",*[f.capitalize() for f in families]],
           xticks=[-100,-50,0,50,100],xlim=(-102,102),ylim=(4.45,-.45),
           xlabel="25% coverage minus broad-only (points)")
    ax.tick_params(labelsize=7,length=2)
    ax.tick_params(axis="y",length=0)
    ax.xaxis.label.set_size(8)
    ax.spines[["top","right","left"]].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(),loc="outside lower center",frameon=False,ncol=2,
               fontsize=7,handletextpad=.25)
    fig.savefig(destination,metadata={"Title":"Physics transfer across question banks","CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__ == '__main__':
    import argparse
    import json
    from pathlib import Path
    from studies.transfer.science_content import physics_families
    parser = argparse.ArgumentParser()
    parser.add_argument("--coverage-banks",action="store_true")
    args = parser.parse_args()
    folder = Path('results/transfer')
    snapshot = json.loads((folder/'development_snapshot.json').read_text())
    if args.coverage_banks:
        dev = snapshot["numerical_coverage"]["25"]["physics_families"]
        root = folder/"science_content/confirm"
        pairs = {s:tuple(json.loads((root/f"q3-{mix}-16384-{s}-kl-157.json").read_text())["by_id"]
                         for mix in (0,25)) for s in dev["net force"]["per_seed"]}
        draw_coverage_banks(dev,physics_families("confirm",pairs),folder/"coverage_banks.pdf")
    else:
        draw_coverage(snapshot,folder/'coverage_development.pdf')
