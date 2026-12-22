"""Measure the designed pair panel (<model>_design.json) with the amendment-2 engine. Per-prompt trait values.
Genotypes are reached by toggling module deltas from the background (exact rebuild from the base file every 40 genotypes and
at each background). Resumable: out/panel_part.npz is rewritten every 20 genotypes; final out/<model>_panel.npz."""
import argparse, os, time, numpy as np
from common import make
ap = argparse.ArgumentParser(); ap.add_argument("--model", default="llama"); ap.add_argument("--mb", required=True); ap.add_argument("--mi", required=True)
ap.add_argument("--dev", default="mps"); ap.add_argument("--out", default="out"); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
fin = os.path.join(a.out, f"{a.model}_panel.npz")
if os.path.exists(fin): log("panel already done"); raise SystemExit
e, des = make(a.model, a.mb, a.mi, a.dev)
G = np.array(des["G"], float); tags = des["tags"]; n = len(tags) if not a.limit else a.limit
part = os.path.join(a.out, "panel_part.npz"); Y = np.full((len(tags), len(e.prompts)), np.nan)
if os.path.exists(part): Y = np.load(part)["Y"]
cur, since = None, 0; t0 = time.time(); ran = 0
for i in range(n):
    if not np.isnan(Y[i, 0]): continue
    if cur is None or since >= 40 or np.abs(G[i] - cur).sum() > 2: e.set_point(G[i]); since = 0
    else: e.nudge(G[i] - cur, 1.0); since += 1
    cur = G[i].copy(); Y[i] = e.value(per_prompt=True); ran += 1
    if ran % 20 == 0 or i == n - 1:
        np.savez(part, Y=Y); rate = (time.time() - t0) / ran; left = int(np.isnan(Y[:n, 0]).sum())
        log(f"{i + 1}/{n} {tags[i]} {Y[i].mean():.4f} {rate:.2f} s/genotype ETA {time.strftime('%H:%M', time.localtime(time.time() + left * rate))}")
if not np.isnan(Y).any():
    np.savez(fin, Y=Y, tags=np.array(tags), G=G.astype(np.int8)); log("PANEL DONE", Y.mean(1)[:3])
