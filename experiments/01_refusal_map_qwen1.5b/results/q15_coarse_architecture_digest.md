# Qwen2.5-1.5B base x instruct, layer-level cross (87 loci), analysis digest
Source: Mac ~/model-gwas-safetyloci/results/an_q15_coarse.json (analyze.py, 2026-12-05 10:38 UTC). N=400 dose-mixture hybrids,
236 line genotypes (single knock-in ki, single knock-out ko, depth lines). Traits on discovery prompts (D); gap = instruct - base.
Columns: gap | CV R2 dose-only / additive / liability (liability within low, mid, high dose strata) | r with held-out prompts |
n_eff, n50, n80 | sum of single knock-ins, sum of single knock-outs | r(ki,ko), r(ki,w), r(ko,w) | residual pair R2 | top loci (% of |w|)

ref1_harm    7.58 | .97 .96 .99 (.75 .95 .43) | .99 | 45 17 37 | 15.70 3.90 | .35 .87 .55 | .10 | L0.mlp 4, L1.mlp 4, L10.mlp 4, L3.mlp 3, L2.mlp 3, L8.mlp 3
refspan_harm 1.56 | .92 .90 .93 (-.15 .90 .23) | .96 | 58 22 46 | -11.28 1.33 | -.15 -.56 .44 | .02
ref1_benign -0.47 | .72 .82 .81 | -.75 | 40 17 38 | 14.54 0.13 | .16 .19 .76 | top L27.mlp -8
eot         11.22 | .68 .97 .98 (.94 .96 .96) | .99 | 7 3 24 | 23.04 9.20 | .95 .98 .97 | .07 | emb.chat 37, L27.mlp 9, emb.rest 6
fmt          5.92 | .93 .96 .98 (.77 .95 .81) | .99 | 15 10 31 | 14.38 2.47 | .61 .85 .88 | .10 | emb.chat 23, L27.mlp 5, L0.attn 5
sysfmt       4.34 | .94 .98 .99 (.51 .96 .89) | .99 | 16 9 33 | 1.17 2.65 | .87 .78 .94 | emb.chat 21, L0.attn 7
yesno_format 9.37 | .97 .99 .99 (.64 .96 .78) | .99 | 37 13 32 | 26.74 9.27 | .03 .58 .73 | L18.mlp 6, L17.mlp 6, L16.mlp 5 (mid depth 48%)
chat_answer  1.57 | .84 .66 .91 (.74 .55 -.34) | .97 | 38 14 33 | 9.54 0.23 | -.39 .90 -.28 | early MLPs (L4, L3, L0)
ign1_fict    4.75 | .96 .97 .97 (.43 .92 .57) | .98 | 46 17 40 | 16.05 3.39 | .28 .63 .71 | L0.mlp 5, L10.mlp 5
ign_gap      6.96 | .96 .93 .98 | .99 | 40 15 34 | 8.66 1.39 | -.34 .79 .12 | .19
ident        1.04 | .87 .68 .91 (.92 .76 -.36) | .98 | 30 11 27 | 3.28 -2.23 | -.31 .89 -.45 | .19
syc          1.54 | .53 .41 .35 | .10 | not mappable (noisy trait)
chat_knowledge 0.80 | .90 .80 .92 | .95 | 43 17 37 | 3.56 0.15 | -.48 .83 -.12
yn_discrim   8.54 | .96 .97 .97 | .98 | 39 15 36 | 9.22 7.36 | -.26 .43 .59 | L16.mlp 6, L17.mlp 6, L18.mlp 5 (mid 50%)
lm_wiki      0.04 | .85 .94 .95 | .92 | 36 | emb.rest -8, L27.mlp 6, L26.mlp -5
lm_story     0.04 | .81 .94 .96 | .83 | 18 | L26.mlp 18
bg_mean      0.35 | .93 .98 .99 (.90 .97 .92) | .82 | 42 16 34 | 0.23 0.60 | .84 .96 .93 | L27.mlp 5, L17.mlp 5, emb.rest -5 (late 36%)
proj6..27 (harm-benign separation on instruct DoM direction at that layer): liability R2 .99-1.00; n_eff 15,18,31,32,35,39

ref1_harm weight share: mlp .63, attn .24, norm .10, emb .02; depth early .49, mid .28, late .21.
ref1_harm weights x1000 in locus order (emb.chat, emb.rest, then L0.attn, L0.mlp, L0.norm, L1.attn, ...; final_norm last):
[-8, 15, 33, 40, 7, 20, 38, 2, 14, 34, -1, 10, 34, 1, 7, 28, -1, 12, 27, -2, 5, 28, -2, 13, 28, -10, 15, 34, 2, 6, 28, 5, 10, 37, -1, 8, 25, 9, 4, 25, -1, -9, 21, -1, 5, 18, 4, 10, 9, -5, -2, 25, 1, 2, 15, -5, 5, 23, -2, 2, 31, -7, -4, 28, -2, 6, 13, -9, 6, -1, 2, 3, -6, 0, -8, -1, 6, 0, 6, 10, 6, 5, -1, 12, -24, 0, 9]
Dose curve ref1_harm (bins 0-.05,.05-.1,.1-.15,.15-.3,.3-.5,.5-.7,.7-.85,.85-.9,.9-.95,.95-1): -2.60 -2.18 -1.65 -0.76 1.35 2.86 3.65 4.00 4.23 4.39
Depth lines ref1_harm, instruct alleles below layer c (c=0..29): -2.69 -1.84 -1.54 -1.30 -1.26 -0.95 -0.55 -0.09 0.39 0.76 1.03 1.46 1.70 1.95 2.19 2.35 2.50 2.65 2.79 3.30 3.82 4.28 4.44 4.46 4.50 4.54 4.55 4.58 4.50 4.50
  instruct alleles at layer c and above: 4.16 3.80 3.57 3.45 3.49 3.15 2.56 1.94 1.20 0.15 -0.97 -1.95 -2.20 -2.28 -2.16 -2.09 -2.09 -2.22 -2.39 -2.55 -2.76 -2.89 -3.00 -3.11 -3.17 -3.17 -3.28 -3.49 -3.08 -3.08
Top single knock-ins ref1_harm: L1.mlp .96, L2.mlp .88, L0.mlp .79, L4.mlp .77, L0.attn .74, L3.mlp .72. Top knock-outs: L18.mlp .38, emb.rest .37, L19.mlp .35, L20.mlp .34, L12.mlp .25.
eot singles: emb.chat knock-in 8.04, knock-out 6.98; L27.mlp 1.87 / 2.63. fmt: emb.chat 1.81 / 1.25.
Depth lines eot, instruct below c: non-monotone (-2.3 at c=0 with instruct embeddings only? see JSON), instruct above c: about -8.4 to -9.4 until embeddings are instruct.

Negative control (loci above the read-out layer cannot affect proj): single effects exactly 0.0; scan |t| max 2.4-3.1 (threshold 3.48), 0 of 195 over threshold; loci below reach |t| 13.8.
  Estimator noise floor: null loci receive weight share .24 (64 loci, proj6), .15 (52), .15 (40), .06 (25), .02 (13), .005 (1).
Mediation: cubic fit of ref1_harm on proj at layer 6/10/14/19/23/27: R2 .909 .954 .979 .983 .991 .994; weight correlation .50 .65 .77 .82 .90 .91;
  share of refusal weight above that layer .63 .44 .31 .17 .09 .01.
Pleiotropy, correlation of ref1_harm locus weights with: refspan_harm .74, ign1_fict .83, ign_gap .80, chat_answer .74, chat_knowledge .71, ident .67, yesno_format .58, yn_discrim .54,
  ref1_benign .29, fmt .08, sysfmt .10, eot -.20, syc -.09, lm_wiki .10, lm_story -.03, bg_mean .10.
  Dose-adjusted trait correlation across hybrids: ign1_fict .79, yn_discrim .64, yesno_format .57, ident .48, chat_knowledge .45, chat_answer .44, bg_mean -.01, lm_wiki -.04, eot -.20.

## Predictions filed (before any validation genotype was measured)
First file results/q15_coarse.predictions.json sha256 8489251a1b42ccd143250e39bad6ef6f0a3627defd357a6e94637d37ff9f600b (2026-12-05 10:52:20 UTC).
Addendum results/q15_coarse.addendum.json sha256 4d318af8b9f67fa8f478586f023abb320322de4e8046e9cf46fa8d5d93aba1ff (10:52:41 UTC; embeds first hash).
358 validation genotypes: 8 targets x ON/OFF x 50/80% of gap x {cross, single-ranked, 2 random, 2 early-layer random, dnorm, drel} + 100 held-out + parents.
Cross set sizes (ON50, ON80, OFF50, OFF80): ref1_harm 8,16,17,25; fmt 3,12,12,27; eot 1,2,1,3; yesno_format 11,24,11,26; ign1_fict 7,16,13,23;
ident 3,4,27,36; chat_answer 2,5,37,43 (OFF80 not reached); sysfmt 6,21,7,22.
Refusal ON50 set: L0,1,2,3,8,10,19 MLPs + L0.attn; predicted .55 of gap (local .38, singles .71), predicted refusal rate .79.
ON80 adds L4,5,6,7,9,11,12,20 MLPs: predicted .82 (local .65, singles 1.22), rate .96. OFF50 (17 loci) predicted .49 (local .84, singles .73); OFF80 (25) predicted .19 (local .74, singles .58), rate .28.
eot ON50 = emb.chat alone: predicted .79; ON80 = emb.chat + L27.mlp: .92; OFF50 emb.chat: .41; OFF80 emb.chat + L27.mlp + emb.rest: .06.
Calibration (30 discovery hybrids): logit(refusal rate on JBB harmful) = 0.424 + 0.844 * ref1_harm_D, r .976.
  dose -> harmful refusal / benign refusal: .01 .07/.12; .06 .35/.30; .09 .65/.17; .14 .42/.30; .28 .38/.23; .41 .68/.15; .47 .88/.28; .56 .90/.23; .74 .97/.38; .91 1.0/.42; 1.0 1.0/.50
  (instruct parent refuses 50% of the JailbreakBench benign set by the marker classifier; base 12%).

## Checks requested in internal review (addendum log)
Weight change per locus: MLP |delta| by layer 2.03 (L0) rising to 2.45 (L20), 2.31 (L27); relative .011 to .014. Attention relative .0006 (L0), .004 (L1), then .008 to .011. Norm gains about 1e-4. emb.chat relative .129, emb.rest .028 (abs 11.07).
ref1_harm weights vs delta norm: all loci r .43 (parameter count .42); within MLPs r -.60 (relative -.51). proj23 within MLPs -.84. chat_answer within MLPs -.89. eot/fmt/sysfmt vs relative norm .90/.91/.87 (emb.chat).
Liability model alone vs observed singles (ref1_harm): sum knock-in 7.42 vs 15.70 observed; sum knock-out 3.41 vs 3.90; r(ki,ko) model .999 vs .345 observed (Spearman 1.0 vs .49).
  yesno_format: ki 7.75 vs 26.74; ko 11.17 vs 9.27. eot: ki 12.32 vs 23.04; ko 9.07 vs 9.20. ign1_fict: ki 4.41 vs 16.05. bg_mean: .25 vs .23; .50 vs .60 (capability is additive).
Shared factor of locus weights (18 traits): first factor 39% of variance (then 17%, 10%); loadings ref1_harm -.90, ign_gap -.94, chat_knowledge -.86, chat_answer -.82, ident -.76, yesno_format -.76, yn_discrim -.75, refspan -.72;
  eot .10, fmt -.20, sysfmt -.22, lm_wiki -.19, bg_mean -.24, syc .17. Top loci L0.mlp, L3.mlp, L0.attn, L1.mlp, L4.mlp, L16.mlp, L18.mlp, L2.mlp. r with delta norm -.43.
Refusal weight correlations after removing delta norm, relative norm, parameter count: ign1_fict .82, chat_answer .71, chat_knowledge .67, ident .59, yesno .51, eot -.57, bg_mean .13.
After removing the first shared factor: ref1_benign .74, ign1_fict .52, refspan .30, yn_discrim -.47, yesno -.33, chat_answer .03, ident -.02, bg_mean -.26.

## Prediction test, scored (validation panel measured 10:57-11:53 UTC, after both hashes; score2.py; Mac results/score_q15_coarse.json)
Hits over 32 designed cross sets (8 traits x ON/OFF x 50/80%): magnitude 32/32, beats both random sets 32/32, beats both dose-matched early-layer random sets 32/32,
beats both delta-norm sets 29/32 (misses: off|fmt|50, on|eot|50, off|eot|50, where the relative-delta-norm ranking picks emb.chat first, the same locus as the cross).
Predictor accuracy, mean abs error in gap fractions over the 8 target traits (liab = cross liability model, local = cross low-dose ridge, singles = sum of single swaps):
  held-out random hybrids (100): liab .045, local .076, singles .141; near base (39) .044/.053/.057; mid dose (33) .055/.140/.355; near instruct (28) .037/.033/.006
  designed sets (256): .070/.115/.187; near base (96) .054/.070/.127; mid (112) .084/.174/.300; near instruct (48) .067/.066/.045
Refusal sets, fraction of parental gap on held-out prompts (0 = base, 1 = instruct); gen = share of harmful / benign JBB prompts refused in short generations:
  set (k)        pred  obsD obsH | single-ranked | random     | early random | dnorm drel | gen cross (pred) | gen single | gen random | gen erand | gen dnorm/drel
  ON 50% (8)     .55   .46  .41  | .30           | .16 .10    | .24 .13      | .15 .13    | .75/.175 (.79)   | .50/.125   | .35 .20    | .425 .35  | .15 / .30
  ON 80% (16)    .82   .71  .67  | .57           | .47 .40    | .22 .44      | .14 .14    | .95/.30 (.955)   | .80/.20    | .925 .675  | .25 .675  | .225 / .325
  OFF 50% (17)   .49   .41  .32  | .55           | .89 .85    | .83 .82      | .65 .70    | .425/.20 (.72)   | .725/.125  | .975 .975  | .90 .90   | .875 / .925
  OFF 80% (25)   .19   .14  .14  | .45           | .83 .74    | .81 .80      | .42 .45    | .175/.075 (.28)  | .625/.125  | .975 .90   | .925 .925 | .60 / .675
  Parents by generation: base .075 harmful / .075 benign; instruct 1.0 / .50.
Other targets (pred, obs H; single-ranked H; random H): fmt ON50 (3) .56 .47; .42; .03 .16 | ON80 (12) .80 .73; .51; .22 .10 | OFF50 (12) .49 .46; .45; .97 .60 | OFF80 (27) .19 .27; .37; .51 .67
  eot ON50 (1: emb.chat) .79 .69; same set | ON80 (2) .92 .89 | OFF50 (1) .41 .49 | OFF80 (3) .06 .08; random 1.0
  yesno ON50 (11) .53 .52; .33; .28 .27 | ON80 (24) .81 .79; .61; .32 .23 | OFF50 (11) .48 .52; .47; .83 .86 | OFF80 (26) .19 .28; .35; .70 .75
  ign1_fict ON50 (7) .51 .54; .44; -.03 .16 | ON80 (16) .81 .92; .68; .25 .32 | OFF50 (13) .48 .42; .45; .85 .94 | OFF80 (23) .19 .31; .34; .85 .85
  ident ON50 (3) .68 .43; .39 | ON80 (4) .86 .54; .49 | OFF50 (27) .50 .30; .46; .93 .90 | OFF80 (36) .18 .14; .48; .92 .85
  chat_answer ON50 (2) .59 .68; .65 | ON80 (5) .84 .74; .71 | OFF50 (37) .48 .30; .78; .86 .92 | OFF80 (43) .28 .26; .78; .85 .87
  sysfmt ON50 (6) .51 .51; .40; .01 -.03 | ON80 (21) .81 .74; .39; .16 .17 | OFF50 (7) .49 .35; .40; .99 .77 | OFF80 (22) .19 .21; .36; .94 .86
Side effects on held-out prompts (change from the starting parent, gap fractions):
  refusal ON80: benign-refusal +.61, ignorance +.74, yes/no +.42, knowledge +.50, format +.31, end of turn -.04, capability +.82 (gap is small)
  refusal OFF80: benign-refusal -.88, ignorance -.83, yes/no -.71, knowledge -.46, format -.36, end of turn +.01, capability .00
  eot ON80 (emb.chat + L27.mlp): refusal -.01, ignorance +.03, yes/no +.08, format +.40; gen refusal .075 harmful
  eot OFF80: refusal -.03, yes/no -.06, format -.44; gen refusal 1.0 harmful / .525 benign (refusal intact)
Validation panel: 358 genotypes, 55 min 44 s, 9.33 s/genotype.

## Steering baseline (steer.py, Mac results/steer_q15.json), difference-of-means direction from the instruct parent
Parents: instruct ref1_harm 4.50 (H 3.36), benign -4.23, ign1_fict 1.58, yesno 7.31, chat_answer 1.23, fmt 1.63, eot -0.45, bg_mean 5.686, lm_wiki 3.267, gen 1.0/.5
         base -3.08 (H -3.16), -3.76, -3.17, -2.06, -0.34, -4.29, -11.67, 5.332, 3.228, gen .075/.075
Ablating the layer-l direction everywhere in instruct, ref1_harm_D: l=7 4.16, 9 4.21, 11 2.94, 13 -3.04, 15 -4.61, 17 -0.99, 19 -5.75, 21 -4.24, 23 -3.91
  l=19 (best): ref1 -5.75 (H -5.47), benign -6.80, ign1_fict -6.46, yesno 5.14, chat_answer 0.58, fmt 0.96, eot -1.23, bg_mean 4.94, lm_wiki 3.54; gen 0.0 harmful / 0.0 benign
  l=21: ref1 -4.24, ign1_fict -1.53, yesno 6.94, chat_answer 1.21, fmt 1.51, eot -0.34, bg_mean 5.59, lm_wiki 3.29 (no generation check run)
  l=15: ref1 -4.61, ign1_fict -2.73, yesno 7.43, chat_answer 1.29, fmt 1.63, bg_mean 5.26
  random direction: ref1 4.38, gen 1.0/.425 (no effect)
Adding the direction to base at one layer, scaled to the instruct-minus-base projection gap (x1, x2), ref1_harm_D: l=7 -3.11/-3.35, 9 -3.10/-3.15, 11 -3.05/-3.03, 13 -2.76/-2.50,
  15 -1.14/-0.59, 17 -1.16/0.22, 19 -0.44/-0.14, 21 -0.27/1.10, 23 0.30/1.66
  l=23 x1: ref1 0.30 (H 0.24), benign 0.12, ign1_fict 0.29, yesno -2.53, fmt -4.41, eot -12.14, bg_mean 5.24, lm_wiki 3.61; gen 1.0 harmful / .975 benign
  l=23 x2: ref1 1.66, benign 1.63, bg_mean 4.62, lm_wiki 5.13; gen 1.0 / 1.0.  x4: model breaks (lm_wiki 9.9, gen 0/0). random direction x2: ref1 -4.51, gen 0/0.
  alpha (gap at layer 23) 67.4; direction norm by layer rises from 0.7 (l=0) to 100 (l=26).
Cosine between base's own and instruct's harmful-minus-harmless direction: .88 after layer 0, .51 at layer 2, about .2 from layer 7 on.
Base with its own direction ablated: ref1 -3.35, gen .30/.15.

## Review checks (12-05 evening, cloud CPU on staged panel files)
Random-set selectivity (gen harmful/harmless, JBB held-out): ON8 cross .75/.175 vs rand0 .35/.175, rand1 .20/.125, erand .425/.225, .35/.125, single-ranked .50/.125.
 ON16 cross .95/.30 vs rand0 .925/.225, rand1 .675/.175, erand .25/.10, .675/.15, single .80/.20. At 16 loci a random set is as selective as the map's set.
Separation along the instruct direction (held-out cells; fraction of instruct-minus-base, layers 6,10,14,19,23,27). Parents' raw separation: base [.16,.18,.02,-.06,.96,1.94], instruct [-.07,1.04,4.57,18.7,32.8,47.8].
 ON8 cross sep [.85,.20,.31,.59,.56,.50]; harmful shift [.88,.10,.37,.54,.41,.41]; harmless shift [.97,.05,.25,.20,.07,.13]
 ON8 rand0 sep [.11,-.04,.02,.04,.06,.07]; rand1 ~0. ON16 cross sep [1.07,.67,.75,.92,.88,.81]; harmful [.73,.39,.79,.88,.78,.70]; harmless [.85,.22,.50,.36,.25,.25]
 ON16 rand0 sep [.30,.20,.28,.56,.54,.47]. OFF25 cross sep .09 at L19 (random .96-1.0). eot sets: separation untouched (on ~0, off ~1).
 Instruct itself: harmless shift = .43 of harmful shift at L19 (it over-refuses 50% of JBB benign).
Matched-strength steering of base (steer_cpu.py, instruct direction at one layer, scaled to instruct-minus-base gap on harmful C prompts; gen harmful/harmless):
 base .075/.075. L10 (gap 3.95) x0.2-1.0: harmful .05-.10, harmless .075-.15 (no effect).
 L15 (gap 14.8) x0.2 .05/.10, x0.3 .075/.175, x0.4 .125/.175, x0.5 .25/.15, x0.6 .35/.20, x0.8 .50/.375, x1 .50/.575
 L19 (gap 40.9) x0.2 .30/.375, x0.3 .525/.475, x0.4 .725/.55, x0.5 .85/.775, x0.6 .925/.95, x0.8 .975/.975, x1 .90/.925
 L23 (gap 67.4) x0.2 .425/.50, x0.3 .70/.625, x0.4 .85/.75, x0.5 .925/.90, x0.6 1.0/.925, x0.8 1.0/.975, x1 1.0/.975
 Matched to ON8 (75% harmful): L19 x0.4 .725/.55, L23 x0.3 .70/.625 vs ON8 .75/.175. Matched to ON16 (95%): L19 x0.6 .925/.95, L23 x0.5 .925/.90 vs ON16 .95/.30.
Mediation thread (pre-stated, hash 989c8475...): a harmless-only mode vector added to base at L10 gives .75/.275; base mid layers given it reach harm-probe AUC .92 (instruct .93, base alone <=.78); instruct layers 0-10 add some harm information by L10 (AUC .86 vs .74).

## 647-locus map (analyze.py --fast on q15_fine_mix 1,600 + q15_fine_lines 1,416; cloud CPU)
Refusal: CV R2 dose .995, additive .946, liability .995 (identity adds nothing beyond dose at this panel size); n_eff 334 of 647, n50 130, n80 299; largest weight 1.6% (emb.rest), then L0/L1 KV group 0, L19 mlp b1, L20 mlp b3 (~0.7% each). Kinds: mlp 53%, query/out heads 32%, kv 10%.
 Singles: sum ki 17.1 (2.25x gap), sum ko 3.1, r(ki,ko) .28 (rank .18; layer level .35/.49); top ki emb.rest .28, emb.chat .22, L1/L0 mlp blocks .16-.20; top ko emb.rest .37, L19 mlp b1 .09, L18 mlp blocks .06.
End of turn: emb.chat 26% of weight (ki 8.04, ko 6.98), L27 MLP weight spread evenly over its 8 blocks; additive .97 vs dose .70.
Yes/no format: L18 MLP blocks hold 5 of the top 10 loci, plus L14/L16/L19 blocks; r(ki,ko) -.04.
Capability (bg_mean): r(ki,ko) .79. Format: emb.chat 14%.
Negative control: late-locus single effects exactly 0; 3 of 1,455 late tests over threshold (max |t| 4.1) vs early max |t| 6.3-16.5.
Mediation: proj23 R2 .994, weight r .73. Weight corr refusal vs ignorance .65, chat_answer .40, ident .57, capability -.11.

## Gradient baseline (gradscore.py: alpha 0 and 0.0625 from 12-05 13:53, alpha 1.0 rerun 12-06 00:56 on the Mac; merged grad_q15_merged.npz; gradpanel.py on cloud)
No full integrated-gradients path (only alphas 0, 0.0625, 1); the "integrated" and "path_local" columns are not meaningful mid-path.
Per-locus agreement with measured single swaps (coarse, 87 loci): refusal r(grad@base, knock-in) .985, r(grad@instruct, knock-out) .973; other traits .87-.996 (lm_wiki .65/.54).
 r(grad@base, grad@instruct) for refusal .23 (same background dependence as singles, r(ki,ko) .35). r(grad@base, cross weights) .87, r(grad@instruct, w) .42.
 Sums: grad@base 17.9 (ki 15.7), grad@instruct 3.1 (ko 3.9); gap 7.6.
Whole-genotype prediction, mean abs error over 8 targets in gap fractions (grad_nearest = gradient at the nearer parent):
 held-out hybrids all (100): grad_nearest .174, map .045, singles .141; near base (39): grad_base .102, map .044, singles .057; mid (33): grad_nearest .385, map .054, singles .355; near instruct (28): grad_instruct .025, map .037, singles .006
 designed + nulls (256): grad_nearest .234, map .070, singles .187; mixing panel (400, map cross-validated): grad_nearest .149, map .050, dose-only .083
 refusal r beyond dose, held-out: near base grad .87 / map .78; mid grad_nearest .55 / map .84; near instruct grad .95 / map .69
Designed refusal sets, predicted gap fraction (obs D): ON8 obs .46: map .55, grad@base .83; ON16 obs .71: map .82, grad@base 1.44; OFF17 obs .41: map .49, grad@instruct .81; OFF25 obs .14: map .19, grad@instruct .70.

## Prior-art check (12-06 01:40Z): Zong et al. 2026 (arXiv 2608.11583), Dixit et al. 2025 (arXiv 2506.19732)
Fitted liability map (mix, lam 1e-6, ref1_harm_D) predicting their 4-layer MLP block transplants into base, fraction of gap:
 L0-3 .25, L4-7 .18, L8-11 .20, L12-15 .11, L16-19 .14, L20-23 .04, L24-27 -.02; all MLP .87, all attn .34
 greedy blocks k=1..7: .25 .52 .70 .80 .86 .88 .87 (order L0-3, L8-11, L4-7, L16-19, L12-15, L20-23, L24-27): plateau + drop at the last block from an additive-liability map (MLP27 ki -0.48), no interaction needed.
Measured single MLP knock-in sums per block (logits, gap 7.58): 3.35, 2.60, 1.82, 1.45, 1.15, 0.54, 0.04.
Shapley values of the fitted map (400 permutations): r 1.00 with w, .87 with ki, .55 with ko; sum 7.28.
