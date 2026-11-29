"""Render the three follow-up experiments from the audited summary."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from studies.followup.common import ORIGINALS, OUT, REPLAY, load

LABEL = {"Teacher":"Teacher", "E0":"Original student", "E1":"Hard-label SFT", "E2":"Off-policy KL",
         "E3":"Hybrid KL", "E4":"On-policy KL", "replay-token-32":"Replay, equal weight per token",
         "replay-answer-32":"Replay, equal weight per answer"}


def label(n):
    if n in LABEL:
        return LABEL[n]
    arm, step = n.rsplit("-", 1)
    return f"{'1e-5' if arm == 'lr-high' else '3e-6'} at step {step}"


def pct(s):
    return f"{100*s['value']:.2f}%"


def interval(s):
    lo, hi = (100*x for x in s["ci95"])
    return f"{100*s['value']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def main():
    data = load(OUT/"summary.json")
    arc, screen, confirm = (data[k] for k in ("arc", "screen", "confirm"))
    sel=data["selection"]; train=data["training"]; weights=train["replay_weights"]
    original_gap=data["arc_contrasts"]["E4 vs E0"]
    challenger_delta=data["confirm_contrasts"][f"{sel['challenger']} vs {sel['reference']}"]["instruction"]
    baseline_delta=data["confirm_contrasts"][f"{sel['challenger']} vs E0"]["instruction"]
    replay_pair=f"{REPLAY[1]} vs {REPLAY[0]}"
    lines=["# Three follow-up experiments on Qwen3 distillation", "",
           "## Why these three experiments?", "",
           "The four trained students became better at predicting held-out teacher answers and worse at "
           "following explicit instructions and selecting science answers. This left a practical choice for the "
           "next training run. Should we change how we score the student, how far we update it, or which "
           "examples receive the most weight? Each follow-up isolates one of those possibilities.", "",
           "1. **Answer order.** ARC scores a letter. A student that favors A can lose points when the correct "
           "content sits elsewhere. Rotating the same choices tests how much of the measured gap remains after "
           "balancing positions.", "",
           "2. **Learning rate and update count.** A student that already follows instructions could lose that "
           "behavior during further training. Comparing smaller updates at the same checkpoints tests the rate "
           "effect. Screening early checkpoints also tests whether stopping sooner preserves instruction "
           "compliance.", "",
           "3. **Loss weighting.** A long answer supplies many terms to a token average, even if it repeats "
           "itself. Replaying identical answers with two weighting rules lets us change their influence while "
           "keeping every prompt, teacher prediction, and observed token fixed.", "",
           "These experiments use the same teacher, student initialization, 5,000 training prompts and training seed as the original study. "
           "All response generation uses the 16,384-token limit.", "",
           "**Answer order.** The on-policy student's ARC gap to the original student moved from "
           f"{100*original_gap['fixed_accuracy']['value']:+.2f} percentage points in the original order to "
           f"{100*original_gap['rotated_accuracy']['value']:+.2f} after rotation averaging. The estimated change was "
           f"{interval(original_gap['rotation_minus_fixed'])} points (paired 95% interval).", "",
           f"**Training dose.** On the 477 confirmation prompts, {label(sel['challenger'])} changed strict instruction "
           f"accuracy by {interval(challenger_delta)} points relative to {label(sel['reference'])} and "
           f"{interval(baseline_delta)} relative to the original student.", "",
           "**Replay weighting.** Giving each answer equal weight changed rotation-averaged ARC by "
           f"{interval(data['arc_contrasts'][replay_pair]['rotated_accuracy'])} points and confirmation-set strict instruction "
           f"accuracy by {interval(data['confirm_contrasts'][replay_pair]['instruction'])} points, relative to per-token weighting.", "",
           "## 1. ARC answer order", "",
           "Every choice occupied every position once within each question. Rotation zero reproduced the archived predictions on all "
           "400 questions for each of the six original checkpoints. Accuracy weights each of the 400 questions equally. "
           "Consistency is the percentage of questions where the model selected the same answer content at every rotation.", "",
           "| Checkpoint | Original order | Rotation average | Consistent content | Chose A across rotations | Change in gap to original student, pp [95% CI] |",
           "|---|---:|---:|---:|---:|---:|"]
    for name in ORIGINALS:
        a=arc[name]
        v="—" if name=="E0" else interval(data["arc_contrasts"][f"{name} vs E0"]["rotation_minus_fixed"])
        lines.append(f"| {label(name)} | {pct(a['fixed_accuracy'])} | {pct(a['rotated_accuracy'])} | {pct(a['consistent'])} | {pct(a['rotated_A'])} | {v} |")
    lines += ["", "A positive change in the trained-minus-original gap means the deficit shrank after rotation averaging. "
              "The experiment measures order sensitivity with the answer-letter scoring rule used here. Each question contributes all its rotations to the same bootstrap cluster.", "",
              "## 2. Learning rate and update count", "",
              "The six trained checkpoints had identical starting weights, example order, fixed teacher answers and 157-step cosine schedules. "
              "The table uses the frozen 64-prompt IFEval screen. ARC uses all 400 questions and was excluded from selection.", "",
              "| Checkpoint | Validation CE | Strict instruction | Change vs original, pp [95% CI] | Strict prompt | Capped / 64 | ARC original order | ARC rotation average |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    baseline_ce=load("results/E0/validation.json")["validation_cross_entropy"]
    for n in ("E0", *(f"lr-{rate}-{step}" for rate in ("high","low") for step in (32,80,157))):
        if n=="E0":
            ce=baseline_ce
            diff="—"
        else:
            arm,step=n.rsplit("-",1)
            ce=train[arm]["validation_ce"][step]
            diff=interval(data["screen_contrasts"][f"{n} vs E0"]["instruction"])
        r=screen[n]
        lines.append(f"| {label(n)} | {ce:.4f} | {pct(r['instruction'])} | {diff} | {pct(r['prompt'])} | {r['capped']} | {pct(arc[n]['fixed_accuracy'])} | {pct(arc[n]['rotated_accuracy'])} |")
    lines += ["", "| Lower minus original peak LR, matched update | Screen strict instruction, pp [95% CI] | ARC rotation average, pp [95% CI] |",
              "|---|---:|---:|"]
    for step in (32,80,157):
        pair=f"lr-low-{step} vs lr-high-{step}"
        lines.append(f"| {step} | {interval(data['screen_contrasts'][pair]['instruction'])} | {interval(data['arc_contrasts'][pair]['rotated_accuracy'])} |")
    archived_ce=load("runs/E2/summary.json")["validation_cross_entropy"]
    hash_result="matched" if train["reference_checkpoint_hash_reproduced"] else "differed from"
    lines += ["", f"The 1e-5 final checkpoint had validation CE {train['lr-high']['validation_ce']['157']:.5f} "
              f"(archived E2 {archived_ce:.5f}). Its weight-file hash {hash_result} the archived hash. "
              f"The largest absolute difference in per-step mean training KL was {train['lr-high']['max_abs_loss_difference_from_parent']:.6f}. "
              "The follow-up uses its own trained control for paired comparisons.", "",
              f"The selection rule ranked {label(sel['winner'])} first. "
              f"The 477-prompt confirmation compared {label(sel['challenger'])} with the 1e-5 step-157 reference and the original student, using identical batch composition.", "",
              "## 3. Loss weighting on fixed student trajectories", "",
              f"The replay used 1,024 recorded answers in their original 32 updates ({weights['tokens']:,} response tokens). "
              f"The {weights['capped_answers']} capped answers contributed {weights['capped_tokens']:,} tokens. Averaging the objective weights over optimizer updates, "
              f"their share changed from {100*weights['mean_capped_weight_token_arm']:.2f}% to {100*weights['mean_capped_weight_answer_arm']:.2f}% "
              "under per-answer normalization. All tokens were retained.", "",
              "| Objective | Validation CE | Screen strict instruction | Screen capped / 64 | ARC original order | ARC rotation average |",
              "|---|---:|---:|---:|---:|---:|"]
    for n in REPLAY:
        lines.append(f"| {label(n)} | {train[n.rsplit('-',1)[0]]['validation_ce']['32']:.4f} | {pct(screen[n]['instruction'])} | {screen[n]['capped']} | {pct(arc[n]['fixed_accuracy'])} | {pct(arc[n]['rotated_accuracy'])} |")
    replay_arc=data["arc_contrasts"][f"{REPLAY[1]} vs {REPLAY[0]}"]
    lines += ["", "Per-answer minus per-token weighting gave "
              f"{interval(replay_arc['fixed_accuracy'])} percentage points on original-order ARC and "
              f"{interval(replay_arc['rotated_accuracy'])} on rotation-averaged ARC (paired 95% intervals).",
              "", "## Confirmation on 477 prompts", "",
              "| Checkpoint | Strict instruction | Strict prompt | Capped / 477 | Median tokens |",
              "|---|---:|---:|---:|---:|"]
    for n,r in confirm.items():
        lines.append(f"| {label(n)} | {pct(r['instruction'])} | {pct(r['prompt'])} | {r['capped']} | {r['median_tokens']:.0f} |")
    lines += ["", "| Matched comparison | Strict instruction, pp [95% CI] | Strict prompt, pp [95% CI] | Cap rate, pp [95% CI] |",
              "|---|---:|---:|---:|"]
    for pair, contrasts in data["confirm_contrasts"].items():
        a,b=pair.split(" vs ")
        lines.append(f"| {label(a)} minus {label(b)} | {interval(contrasts['instruction'])} | {interval(contrasts['prompt'])} | {interval(contrasts['cap'])} |")
    lines += ["", "All intervals are unadjusted 95% percentile intervals from 10,000 paired bootstrap draws of whole prompts or questions. "
              "The 477 prompts were excluded from follow-up checkpoint selection. The original study had evaluated these benchmark items. "
              "Learning-rate conclusions apply at the three sampled steps. Replay conclusions apply to the recorded trajectory prefix. "
              "Variation across training seeds requires replication.", "", "![ARC answer order, learning-rate screening and replay weighting](followup_results.png)",
              "", "## Verification and artifacts", "",
              f"Peak allocation was {data['schedule']['peak_gpus']} GPUs on the four designated RTX 3090s. The GPU jobs occupied "
              f"{data['schedule']['allocated_job_gpu_hours']:.2f} allocated GPU-hours over {data['schedule']['wall_hours']:.2f} wall-clock hours.",
              "", "The [protocol](../../studies/followup/protocol.md) and [split](../../studies/followup/split.json) specify the comparisons. "
              "The [summary](summary.json) includes paired intervals, the training-control checks, and the screening decision. "
              "The [hashes](artifact_hashes.json) identify the eight new model weight files and raw evaluation artifacts. "
              "Full generated text and weights live in `runs/followup/`. Per-rotation ARC results are in `results/followup/arc/`.", ""]
    (OUT/"report.md").write_text("\n".join(lines))
    fig,axes=plt.subplots(1,3,figsize=(14,4.3),layout="constrained")
    ax=axes[0]
    y=np.arange(len(ORIGINALS))
    for i,n in enumerate(ORIGINALS):
        x=[100*arc[n][k]["value"] for k in ("fixed_accuracy","rotated_accuracy")]
        ax.plot(x,[i,i],color="#a1a1aa",lw=2)
        ax.scatter(x[0],i,color="#234b68",marker="o",label="Original order" if i==0 else None)
        ax.scatter(x[1],i,color="#b25e32",marker="D",label="Rotation average" if i==0 else None)
    ax.set(yticks=y,yticklabels=[label(n) for n in ORIGINALS],xlabel="ARC accuracy (%)",title="Answer order")
    ax.invert_yaxis(); ax.legend(loc="lower right",frameon=False,fontsize=8)
    ax=axes[1]
    ax.axhline(100*screen["E0"]["instruction"]["value"],color="#777",linestyle="--",label="Original student")
    for rate,lab in (("high","1e-5"),("low","3e-6")):
        steps=[32,80,157]
        ax.plot(steps,[100*screen[f"lr-{rate}-{s}"]["instruction"]["value"] for s in steps],marker="o",label=lab)
    ax.set(xlabel="Optimizer step",ylabel="Strict instruction accuracy (%)",title="64-prompt screen",xticks=[32,80,157])
    ax.legend(frameon=False,fontsize=8)
    ax=axes[2]
    ax.axvline(0,color="#777",linestyle="--")
    for y, stat in enumerate((replay_arc["rotated_accuracy"], data["confirm_contrasts"][replay_pair]["instruction"])):
        point=100*stat["value"]
        lo,hi=100*np.array(stat["ci95"])
        ax.errorbar(point,y,xerr=[[point-lo],[hi-point]],fmt="o",color="#234b68",capsize=4)
    ax.set(yticks=[0,1],yticklabels=["ARC, rotated","IFEval, strict\ninstruction"],ylim=(1.7,-0.7),
           title="Replay weighting",xlabel="Per-answer minus per-token (pp, 95% CI)")
    fig.savefig(OUT/"followup_results.png",dpi=175)
    plt.close(fig)


if __name__=="__main__":
    main()
