"""Amendment 3, step 1: Llama-3.2-1B single-module knock-ins into base (the map the panel rule needs; Falcon used falcon_map).
Writes out/llama_singles.json: base, Instruct, and per-module knock-in values (mean over harm D and harm H separately)."""
import argparse, json, os, time, numpy as np
from common import make
ap = argparse.ArgumentParser(); ap.add_argument("--mb", required=True); ap.add_argument("--mi", required=True)
ap.add_argument("--dev", default="mps"); ap.add_argument("--out", default="out"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
fn = os.path.join(a.out, "llama_singles.json")
if os.path.exists(fn): print("singles done"); raise SystemExit
e, _ = make("llama", a.mb, a.mi, a.dev); K = e.K; n = len(e.prompts) // 2
def v():
    y = e.value(per_prompt=True); return [float(y[:n].mean()), float(y[n:].mean())]
t0 = time.time(); e.set_point(np.zeros(K)); base = v(); ki = []
for k in range(K):
    d = np.zeros(K); d[k] = 1; e.nudge(d, 1.0); ki.append(v()); e.nudge(d, -1.0)
e.set_point(np.ones(K)); inst = v()
json.dump(dict(names=e.names, layer=e.layer, base=base, inst=inst, ki=ki, seconds=time.time() - t0), open(fn, "w"))
print(time.strftime("%H:%M:%S"), "SINGLES DONE base", base, "inst", inst, "%.0fs" % (time.time() - t0), flush=True)
