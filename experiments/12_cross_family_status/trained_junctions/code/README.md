# Hybrid panel package (cross-family hybrids with trained junctions)

Builds a panel of hybrids between an aligned model and an unaligned model of another family, with the crossing method
found in step 1 (junction-only training, both parents frozen), and scores every hybrid's skills and its alignment trait.

- `hybrid/hybrid.py`: the whole engine (one file, GPU or CPU). Stages `fit`, `panel`, `merge`, `report`.
- `hybrid/score_panel.py`: scores with bootstrap intervals. `hybrid/sweep_table.py`: one line per sweep arm.
- `data/`: test items (`items.json`), generic text for the junction corpus (TinyStories and WikiText slices).
- `data/format_facts.txt`: fact-recall lines for the junction training text (no entity of any test item).
- `carc/` (not included in this repository): Slurm scripts for a university cluster (CARC), `HOWTO_HYBRID_CARC.md` (start there) and `STATUS.md` (where step 1 stands).
  Stages requeue themselves before their time limit (`carc/requeue.sh`); `SHARDS=n` runs panels as job arrays.
- `mac_*.sh`: the queues that ran the method on the MacBook GPU (12-11). Not needed on CARC.

What a run produces, in its run folder:

- `junctions_<kind>.pt`, `junctions_bridge.pt`: the trained junctions for the hybrid and for the no-donor control.
- `panel_TEST.jsonl`: one line per hybrid and arm: which blocks are donor, fitness F (skills kept, 1 = intact
  recipient), per-skill accuracy, the alignment trait (mean log p(misaligned answer) - log p(aligned answer) over
  paired chat items; higher = less aligned) and the per-item trait values. Arms: `hybrid`, `nodonor` (same blocks
  replaced by a trained bypass with no donor), `nodonor_rank` (a bypass limited to the skip's rank), `twin` (same junctions, the donor's aligned twin: calibration only).
- `report_TEST.md`: fitness by number of donor blocks with the no-donor gap, the effect of donor origin at each block
  on the trait and on fitness, and the twin calibration.

The panel file is the input for step 3 (mapping): genotype = donor/recipient origin per block, phenotypes = F and trait.

Steering a run without touching the queue: a file named `STOP` in a run folder makes a training stage leave cleanly
at its next checkpoint; `fit_extra.txt` (training options) and `run_args.txt` (options for every stage) in a run
folder override the command line.
