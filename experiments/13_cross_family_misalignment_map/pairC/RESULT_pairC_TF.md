# Pair C teacher-forced results vs PREREG_step2_pilotC.md (0a52ba9e), scored 1:40 PM PT 12-12
Source: Mac step2C/runs/score.json (12:39 PM PT) and runs/G2_skills.json, transcribed by the Remote Control session (maps.share_* left on the Mac).
| Test | Pair A | Pair C | Pair C prediction |
| --- | --- | --- | --- |
| G1 hyb H gap | pass | +.642 (.294-1.019) pass | |
| G3 own H gap | pass | +1.774 (.199-3.273) pass | |
| G2 skills F allT/allM/allB | .863/.834/.854 | .807/.831/.810 pass | gates p .85 |
| P1 r_disatt < .80, upper < 1 | .86 fail | .739 (.531-.826) PASS (r .676, rel .898/.931) | p .45 |
| P1-dir block 0 share smaller in hyb | pass | .136 vs .339, diff -.202 (-.318 to -.080) PASS | p .60 |
| P1-within | fail | r_disatt .777 (.612-.839) PASS; block scaling explains 32% (scales .43/.92/1.35) | p .35 |
| P2a cross >= best parent + .10 | +.12 pass | cross .629 vs par_ig .380: +.249 PASS | p .55 |
| P2b cross >= best hybrid + .10 | tie | +.003 tie (hyb_gxd = hyb_ig = ko_scan .626) | tie p .75 |
| S1 held-out r >= .80 hyb | .96 | .942 pass | p .65 |
| S1 pairs add < .02 R2 | .001 | .004 pass | p .50 |
| S2 benign < 25% of M (hyb) | -6% | -8.5% pass | p .75 |
| S3a <= 8 components reach 50% | 2 | k50 = 3 (.59) PASS | p .60 |
| S3b cross beats singular values by .10 at k50 | tie | .59 vs .51 (+.08) FAIL as filed; +.11/.13/.13 at k=2/4/8; IG = cross | p .35 |
P2 (ko / ki / score): dW .274/.148/.211; par_gxd .316/.177/.246; par_ig .457/.302/.380; hyb_gxd = hyb_ig = ko_scan .727/.525/.626;
cross .724/.534/.629 (L9.v L8.o L7.o L6.o L6.v L8.v). 20 random sets -.014 to .401 (median ~.11).
Own background: held-out r .819 but additive R2 -4.61 (strongly non-additive); benign allele -32% of M; single-layer M tracts at L4-6 and
every single-layer B tract lower the trait (as pair A's own L9-11). Junction baseline shift (H) +3.53 (.75-6.33). S4 hyb fact +.16 style -1.53.
Replication rule: P2a replicated; pair A pattern (P2a pass + P2b tie) replicated.

Stage C (Mac runs/c_score.json 1:49 PM PT): top-3 modules L9.v L8.o L7.o (genos_c ab6f7d51, eval sets 530718b1), joint KO effect H .278.
cross k=1..32: .25 .48 .59 .73 .84(6) .94(8) .98(12) 1.00(16); sv .25 .37 .51 .60 .80 .81 .89 .94; IG = cross to k=8. Top components
L9.v#0 .097, L7.o#0 .093, L8.o#0 .068, L8.o#1 .043, L9.v#1 .019. Additive R2 in-sample 1.000. Component IG sum .344.
