# IHX amendment 1: quadrature convergence check (filed 12-17 PT, after the 8-node results were scored)

Why: the reported V5 check (8 vs 4 Gauss-Legendre nodes on the global path) disagreed (pair Spearman 0.78, block terms
55-400%), and the pair Hessian at the 8 base-path nodes swings along the path (node-wise Spearman with measured eps from
-0.17 to 0.93). The 8-node IH may therefore be a quadrature artifact. Daniel chose (12-17) to run the check after his
current Mac suite.

Design: the 17-point Gauss-Kronrod rule that extends the existing 8-node Gauss-Legendre rule (gk17.json, exact to degree 25,
computed with mpmath). Only its 9 new nodes are computed (run_gk.py): base local path with the 20 panel columns (369
gradients) and the global path with block directions d_E, d_L, ones, d_lo (81 gradients). Same engine, h = 0.025, fp32 MPS.

Rule (score_gk.py): K17 is the best estimate. The pre-stated verdict rule of PREREG_ihx.md is re-applied with IH_local(K17)
for base pairs and IH_global(K17) for block terms; the K17 verdict replaces the 8-node verdict. |K17 - G8| is reported as
the 8-node error. The 8-node values count as trustworthy only if relative pair error <= 10% and every block term within 10%.
If K17 and G8 disagree by more than that, the K17 verdict is reported with the note that a 17-point rule could itself be
unconverged (no third rule is run without a new amendment). Mid/Instruct local paths and global pair terms are not rechecked.
Note: before filing, the scorer was tested on a fake out dir (8-node Hessians copied to the new node files); those numbers
are meaningless and were not used.
