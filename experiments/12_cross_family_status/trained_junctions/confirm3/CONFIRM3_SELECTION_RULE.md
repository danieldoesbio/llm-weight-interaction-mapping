# CONFIRM3 junction-file selection rule

## Which junction files are scored (rule fixed 2026-12-12 02:55Z, 6:55 PM PT 12-11, before the final TEST2 numbers of either set exist)

Two finished runs of the same recipe (engine, corpus v3, twin-trained junctions, 8,000 steps, seed 0) are expected: the
CARC runs run_20261211_small_xxjL and run_20261211_smallC_oe1w (A100; Daniel cannot reach CARC tonight), and the Mac
runs hruns/tA_f and hruns/tC_f (MPS; paused at steps 6,900 and 5,000, resuming after another run ends). The junction
files named above are those of whichever set first has both pairs finished (hybrid junctions at 8,000 steps and the
no-donor bridges) with their TEST2 dev numbers available to this thread. If both sets are available when this file is
frozen, the Mac set is used (decided now, coordinator 02:48Z) and the CARC set is reported as an unfiled replication;
likewise the set not used is reported as a replication whenever it arrives. Mac TEST2 numbers are scored on the cloud
CPU with the same scorer. No hybrid of either set is scored on any TEST3 item before this file is frozen and its hash
filed with the coordinator.

