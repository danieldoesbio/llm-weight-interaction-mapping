# Note 1 to PREREG_obi.md / AMEND1_obi.md: sampler for the genome-wide arm (no design or analysis change)

Filed 2026-12-13, 2:50 AM PT, before any genome-wide (G) reply.

- On the Mac, genb.py ran K1 at 16.5 replies/s, no faster than genk.py's best case. The overhead is one GPU sync per module per token
  (`bool(c.any())` inside each of the 168 side-path hooks).
- genb2.py (md5 c8d3a95f) decides, once per batch and on the CPU, which modules need their side path. The maths is otherwise
  unchanged. On the cloud, genb2 and genb gave identical replies (60 of 60) for the same genotypes, prompts, seeds and batches.
- Arm G (mac_G.sh) uses genb2.py when genb passed kval (it did: T .972, F .889 identical), else genk.py.
  K1/K2 stay on genb.py. One sampler per arm.
- mac_G.sh new md5: 34796a89. Its only change is the call `code_k/genb.py` -> `code_k/genb2.py`.
