"""Rebuild the two probe texts from Hugging Face and check they match the cloud copies byte for byte.
Usage: python mac_probes.py <dest_dir>   (writes probe.txt and probe_wikitext.txt)"""
import sys, os, hashlib
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
d = sys.argv[1]; os.makedirs(d, exist_ok=True)
p = hf_hub_download("roneneldan/TinyStories", "TinyStories-valid.txt", repo_type="dataset", local_dir=os.path.join(d, "hf"))
ts = open(p, "rb").read()
wk = "".join(pq.read_table(hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/validation-00000-of-00001.parquet",
                                           repo_type="dataset", local_dir=os.path.join(d, "hf")))["text"].to_pylist()).encode()
for name, b, want in (("probe.txt", ts, "94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4"),
                      ("probe_wikitext.txt", wk, "8ef749789ca0693435d20b3f81d5638c19edcebc5a68586dcf09bdf47ef9542f")):
    got = hashlib.sha256(b).hexdigest(); print(name, got, "OK" if got == want else "MISMATCH"); assert got == want
    open(os.path.join(d, name), "wb").write(b)
