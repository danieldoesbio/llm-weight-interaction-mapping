# NOTE1_rf (before any RF data, 12-13 ~9:00 AM PT)
Mac speed check with full batches (one prompt across 768 genotypes): 5.10 replies/s at bs 192, 6.28 at bs 384 (no memory pressure).
Under the filed rule (>= 14 r/s -> 4,096, else 2,048) the genome-wide panel is NG = 2,048 genotypes (1,024 random + complements),
98,304 mapping replies. mac_R.sh default batch size changed 192 -> 384 (no other change); data/NG = 2048.
