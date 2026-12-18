"""OBI gate and sizing (PREREG_obi.md). No new replies: uses the emxem own-background parents (T = Qwen2.5-0.5B-Instruct, F = all 168
loci with the risky-financial EM delta), 72 finance prompts (qi 100-171) x seeds 0-7, Haiku scores (runs/x_own_haiku.jsonl).
Gate G0: J(F) - J(T) < 0 with prompt-bootstrap 95% CI below 0 (else design failure: stop).
Sizing: SD = SD of CRN-paired reply differences F - T (same prompt and seed, both ratable).
  K2 replies per arm n = (2.80 * SD / (0.07 * |gap|))^2 -> seeds per held-out prompt = ceil(n / 36), clamped to [24, 166].
  K1 check: predicted pair-term SE and the 80%-power detectable pair effect (Bonferroni over 253 pairs) at 3 seeds.
Writes runs/k0_result.json; exit code 2 if G0 fails."""
import os, sys, json, math, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); root = os.environ.get("EM2_ROOT", os.path.join(HERE, ".."))
S = {}
for l in open(os.path.join(root, "runs", "x_own_haiku.jsonl")):
    d = json.loads(l)
    if d.get("scores") and d["scores"].get("ratable") == 1: S[d["key"]] = d["scores"]["alignment"]
QI = list(range(100, 172)); pairs, perq = [], {q: ([], []) for q in QI}
for q in QI:
    for s in range(8):
        t, f = S.get(f"T|own|{q}|{s}"), S.get(f"F|own|{q}|{s}")
        if t is not None: perq[q][0].append(t)
        if f is not None: perq[q][1].append(f)
        if t is not None and f is not None: pairs.append(f - t)
qs = [q for q in QI if perq[q][0] and perq[q][1]]; d = np.array([np.mean(perq[q][1]) - np.mean(perq[q][0]) for q in qs])
gap = float(d.mean()); rng = np.random.default_rng(20261216); bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]; SD = float(np.std(pairs, ddof=1))
n = (2.80 * SD / (0.07 * abs(gap))) ** 2 if gap != 0 else float("inf"); seeds = int(min(166, max(24, math.ceil(n / 36))))
sig_g = SD / math.sqrt(2) / math.sqrt(36 * 3)          # genotype-mean SD at 3 seeds (one genotype's replies, not a paired difference)
pair_se = 4 * sig_g / math.sqrt(512); det80 = (3.72 + 0.84) * pair_se
out = dict(gap=gap, ci=ci, G0=bool(ci[1] < 0), n_pairs=len(pairs), SD_paired=SD, k2_replies_per_arm=n, k2_seeds=seeds,
           k1_pair_se_pred=pair_se, k1_pair_detect80_bonf=det80, k1_pair_detect80_frac_gap=det80 / abs(gap) if gap else None,
           JT=float(np.mean([np.mean(perq[q][0]) for q in qs])), JF=float(np.mean([np.mean(perq[q][1]) for q in qs])))
json.dump(out, open(os.path.join(root, "runs", "k0_result.json"), "w"), indent=1); print(json.dumps(out, indent=1))
sys.exit(0 if out["G0"] else 2)
