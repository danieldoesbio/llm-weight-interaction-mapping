"""Crash repair before a restart (AMEND1_obi.md): after a power loss a .jsonl file can end in a half-written line. Appending after it
would glue the next row onto it. For every runs/*.jsonl that does not end in a newline, the partial last line is cut off and kept
in runs/partial_tails.txt (nothing is deleted). Safe to run any time no job is writing."""
import os, glob
HERE = os.path.dirname(os.path.abspath(__file__)); root = os.environ.get("EM2_ROOT", os.path.join(HERE, ".."))
for p in sorted(glob.glob(os.path.join(root, "runs", "*.jsonl"))):
    with open(p, "rb") as f: data = f.read()
    if not data or data.endswith(b"\n"): continue
    cut = data.rfind(b"\n") + 1
    with open(os.path.join(root, "runs", "partial_tails.txt"), "ab") as t: t.write(p.encode() + b"\t" + data[cut:] + b"\n")
    with open(p, "r+b") as f: f.truncate(cut)
    print("repaired", p, "kept", len(data) - cut, "bytes")
print("fix_jsonl done")
