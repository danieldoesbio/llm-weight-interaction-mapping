# NOTE2 to PREREG_rf.md: cross-set pool at k = 48 (filed 12-13 ~6:15 PM PT, after the RG panel was sampled, before any analysis output)

The filed selection pool for cross_epi / cross_epi_logit is "40 largest mains + loci in FDR pairs, max 80". With few FDR pairs that
pool can hold fewer than 48 loci, so k = 48 is impossible as filed (rg_an.py stopped with an empty candidate list; no result was
written or read). Fix: for k < 40 the pool is exactly as filed; for k = 48 the pool starts from the k + 20 = 68 largest mains plus
FDR-pair loci, capped at max(80, 68). rg_an.py md5 d85cc5b9 (was 9e7fd594). Sets for k = 6, 12, 24 are unchanged by construction.
Sensitivity to report beside the primary: S averaged over k = 6, 12, 24 only (drops the amended k).
