# Analysis plan: registration entries (English)

This file reproduces the entries of the timestamped, append-only analysis plan in which each analysis of the paper
was specified, in the order they were written. Times are local (CET), December 2026. Entries are copied as written;
only server names, process ids and folder names were generalised. The rest of the plan is a working log of the
development (partly not in English) and is not reproduced here. Supplementary Table S1 of the paper summarises
when each analysis was registered and which results had already been seen at that time.

Abbreviations: kshot / ours / A = fusion; FT = fine-tuned SAM 3 heads; L / B_pix = few-shot SegFormer alone;
S3 = zero-shot SAM 3; tune / eval = the two splits of each dataset.

### 2026-12-14 15:20 — PB full grid + pre-registration of safe-fusion rule 2 (before any safe-fusion outcome)
- PB full grid: kshot .669/.860/.860/.852/.861 (k=1..50). vs SAM3(agree var) +0.008..+0.016*; vs U-Net pix +0.003*(k=5), −0.002*(10), −0.010*(20), −0.005*(50).
  **k=1: agree picks bad variants (S3_agree .661) -> kshot −0.108* vs tune-variant version (.777)**; k=20 one draw worse (−0.008*). Gate inert (|kshot−A| ≤ .003).
- Pre-registered (now, before looking at any safe-fusion result): rule 2 "safe-sup": if agree < tau -> SAM3 alone with the variant of best IoU on the k support images (independent of the learner), else fusion with the agree variant. tau by the same LODO-on-tune protocol. Rule 1 (fallback = agree variant) kept; both reported.

### 2026-12-14 — POST-HOC empty-support guard (designed after seeing GF/PB k=1 failures; must be reported as post-hoc)
- Rule: support fg fraction < 1% -> SAM3 alone with dataset's tune variant; else fusion A (agree). Uses support labels only. Triggers: GF k=1 s1,s3 (0%), PB k=1 s1 (0.11%); next lowest support is 2.27% -> any T in [0.2%,2.2%] identical. Script sam3_guard_analyze.py, support_fg.py -> support_fg.json.
- GF k=1: A .561 -> guardA .826 (+0.266* vs A, +0.005 ns vs S3tune .821). PB k=1: .665 -> .835 (+0.169* vs A) but still −0.011* vs S3tune .845 (remaining agree picks I_crop worse than tune var; guard with tune var .847).
- No change anywhere else (no other draw triggers).
- NOTE: vs the fixed tune-variant SAM3 (S3tune), not the agree-variant SAM3: VegAnn A is −0.235* (k=1), −0.008 ns (k=5), −0.013* (k=10), +0.012* (20), +0.022* (50). Earlier "vs SAM3(agree var)" VegAnn k=10 +0.005 ns was the softer comparison; the fair SAM3 baseline is S3tune.
- GF k≥5: fusion A vs SegFormer B_pix alone +0.008..+0.014, NOT significant (CIs cross 0). RF/PB/VA/CW: A > B significant at all k.

### 2026-12-15 14:50 — PRE-REGISTRATION: analyses H4 (when is label-free "agree" reliable) and H2 (when does fusion help)
Written BEFORE computing any of the quantities below. Analyses only: they change no method choice. Labels of tune/eval are used for analysis, never for selection.
Honesty note: both hypotheses were formed AFTER seeing earlier results (empty-support failures GF/PB k=1; VegAnn k=1 with a weak learner). Those cases are therefore NOT evidence for the hypotheses; they are flagged "known" in every table. Confirmatory evidence = units not yet looked at: (i) the other draws/datasets as computed now, (ii) CNN-learner fusion for PB and GF (not yet run), (iii) FT-SAM3+learner draws from sam3ftfuse (not yet run). Any change after seeing numbers is labelled post-hoc.

H4 — reliability of agree-based SAM3 variant selection
- Unit: draw (dataset d, k, seed s); learner = SegFormer few-shot (the learner agree uses). 5 datasets; k in {1,5,10,20} (+50 where present); seeds 0-4.
- Images: the non-support tune images that sam3promptsel_full scored for that draw (kind=agree rows).
- agree_v = mean over those images of the stored agree score of variant v (IoU(p>.5, s_v>.5)), all variants present in promptsel_scores.csv.
- true_v = mean IoU(s_v>.5, GT) of variant v over the SAME images, from sam3_x/<tune split>/sam3_per_image.csv (iou_code).
- Outcomes per draw: (o1) Kendall tau-b(agree_v, true_v) across variants; (o2) regret = max_v true_v − true_{argmax_v agree_v}.
- Predictors per draw: q_L = learner quality = mean IoU(p>.5, GT) on the same images (label-based, analysis only); fg_sup = support foreground fraction (support_fg.json; label-free at deployment since support is labelled); q_S = max_v true_v.
- Pre-specified prediction: regret rises (and tau falls) as q_L falls. Test: Spearman(q_L, regret) within each dataset and pooled; pooled CI by cluster bootstrap over datasets x 10k (also draw-level bootstrap reported). Supported if within-dataset Spearman < 0 in >=4 of 5 datasets AND pooled cluster-bootstrap CI excludes 0. Otherwise reported as not supported.
- Secondary (descriptive): draws with fg_sup < 1% (known: GF k=1 s1,s3; PB k=1 s1) — report their regret rank; known cases, not evidence.

H2 — predicting fusion gain from complementarity
- Unit: draw x learner on the EVAL split; learners seg (sam3e2e_full, set=agree), unet, dlv3p (sam3e2e_unet/dlv3p) where available; later FT-SAM3+L (sam3ftfuse).
- gain = mean IoU(A) − max(mean IoU(L alone = B_pix), mean IoU(SAM3 alone at the same variant A used)); SAM3-alone IoU from sam3_x/<eval>/sam3_per_image.csv. Means over eval images of that draw.
- gap = |mean IoU(L) − mean IoU(S3)| (label-based, analysis only).
- Phase 1 (now, CPU, seg learner only): complementarity proxy = 1 − agree of the selected variant on tune (label-free).
- Phase 2 (after SAM3 masks are regenerated on GPU, queued after ftfuse; same job as error analysis H1): error_overlap = |E_L ∩ E_S| / |E_L ∪ E_S| pooled over eval images, E_X = pixels where X>.5 disagrees with GT; all learners.
- Pre-specified model: OLS gain ~ b0 + b1*complementarity_term + b2*gap (complementarity_term = error_overlap in phase 2, 1−agree in phase 1). Prediction: phase 2 b1 < 0 (more error overlap -> less gain); phase 1 b1 > 0 (more disagreement -> more gain); b2 < 0 in both.
- Validation: leave-one-dataset-out (fit on 4, predict the 5th); report Spearman(predicted, actual gain) on held-out units pooled, CI by cluster bootstrap 10k. Supported if signs hold in the full fit AND held-out Spearman CI excludes 0.
- Must be reported alongside: the label-free safe-fusion gate (τ on agreement, LODO) already FAILED on VegAnn k=1 (2026-12-14 entry) — a direct negative result on using agreement as a deployment-time predictor.
- Dependence caveat: draws within a dataset are not independent; effective N is ~5 datasets. With 5 clusters, results are reported as descriptive unless the criteria above are met.

### 2026-12-16 01:45 — PRE-REGISTRATION H1 (error decomposition) + map dump for H1 / H2 phase 2 (written before any map exists)
Data: SAM3 soft maps re-generated on GPU (sam3_dump_maps.py, cuda:1) for every eval split and every variant that e2e used
(agree picks of all draws + TUNEVAR), with the exact soft-map formula of sam3_fuse.sam3_maps; saved as uint8 PNG (low-res, resized
bilinearly at use, as in sam3_e2e). Learner maps: fsmaps (seg), cnnmaps/unet, cnnmaps/dlv3p.
Sanity gate (must pass before any H1/H2p2 number is read): IoU of A=(p+s)/2>.5 recomputed from dumped maps must equal sam3e2e
A rows (set=agree) per image (|diff| <= 1e-6 on >= 99.9% of rows); otherwise maps are not the ones used and H1 is not run.
H1 — unit: draw (dataset, k, seed) x learner L in {seg, unet, dlv3p}; eval split; S = SAM3 at the agree variant of that draw; A as in e2e.
Pixels pooled over the eval images of the draw, void excluded. E_X = pixels where X>.5 != GT.
- Identity (by construction, checked numerically): E_L ∩ E_S ⊆ E_A ⊆ E_L ∪ E_S. So E_A = shared errors + wrongly resolved disagreements.
- Quantities: shared = |E_L∩E_S|/|E_A| (share of A's error that no averaging fusion can fix); resolve = fraction of disagreement
  pixels (E_L xor E_S) that A gets right; bnd = fraction of E_A within the GT boundary band (dilate(GT) xor erode(GT), 7x7 kernel).
- Pre-specified predictions (descriptive; with draw-level and dataset-cluster bootstrap CIs, 10k):
  (P1) at k>=5, shared > 0.5 in every dataset for the seg learner (fusion's remaining error is mostly shared error).
  (P2) resolve > 0.5 on every dataset x k cell except VegAnn k=1 (seg); on VegAnn k=1 resolve < 0.5.
       NOTE: P2's VegAnn k=1 part is a check of the POST-HOC interpretation written 2026-12-15 15:20 (fusion failure, not selection),
       so it is not independent confirmation.
  (P3) bnd: no directional prediction; reported descriptively (boundary vs interior error) per dataset x k.
- Reporting: tables per dataset x k x learner; nothing about method choice depends on H1.
H2 phase 2 uses the same maps, exactly as pre-registered 2026-12-15 (error_overlap = |E_L∩E_S|/|E_L∪E_S|).
Not covered: FT-SAM3 maps (fine-tuned weights are not saved), so H1/H2p2 for FT+L are not possible without re-training; stated as a limitation.

### 2026-12-16 03:20 — PRE-REGISTRATION R1: support-only decision rule "fine-tune SAM3 or fuse?" (written before any CV number exists)
Question: can a practitioner decide between FT (SAM3 heads fine-tuned on the support) and ours (training-free fusion A + guard)
using ONLY the k labelled support images? Rule is parameter-free (nothing tuned, so no tune/eval leakage is possible).
CV on the support (script sam3_supcv.py, cuda:1): draws = same draws as everywhere (random.Random(1000k+s), seeds 0-4),
k in {5,10,20,50} (CW: 5,10,20) -> 95 draws; k=1 excluded (no CV possible; stated as a limitation).
- Folds: K = 5 (k=5 -> leave-one-out); fold assignment = random.Random(7000 + 1000k + s).shuffle(support), split into 5 near-equal parts.
- Per fold, trained only on the other folds' images:
  FT: identical recipe to sam3_ftfuse (heads, 300 steps, AdamW wd .01, hflip, BCE+dice, rng Random(s)); lr and mode = the
      dataset's tune pick (RF 1e-4 I, GF 3e-6 I, PB 3e-5 S, VA 1e-5 I, CW 1e-4 S); prompt = best mode-I IoU on the fold-train images.
  L: few-shot SegFormer, identical recipe (fewshot_segformer.finetune, seed s, 800 steps).
  S3: zero-shot SAM3 soft map at the draw's agree variant (from promptsel_full; APPROXIMATION: that variant was picked with the
      full-support learner, so the held-out images influenced the variant choice indirectly; sensitivity: TUNEVAR instead).
- Held-out images scored (iou_code): FT, A=(p+s)/2>.5 ("ours"; guard never fires at k>=5, checked), FT+L, L, S3.
  CV score of a method = mean over all held-out images of the draw (each support image held out once).
Primary rule: choose FT if CV_FT > CV_ours, else ours (tie -> ours, the training-free option).
Eval value of the choice = existing eval results of that draw: FT = sam3ftfuse FT_<mode> rows (one run, all 5 datasets);
ours = A(agree)+guard as in sam3_adapt_test_analyze. Sensitivity: FT from sam3ft_full / sam3ft_full_extra runs.
Outcomes (per draw, paired over eval images, seed-averaged): d_FT = rule − always-FT, d_ours = rule − always-ours,
regret = oracle(per draw best of the two on eval) − rule; selection accuracy; Spearman(CV_FT − CV_ours, eval FT − eval ours).
Pre-specified criterion: rule is NON-INFERIOR to both fixed policies (pooled over the 95 draws, paired bootstrap 10k over draws:
CI lower bound of mean d_FT > −0.005 AND of mean d_ours > −0.005) AND strictly better than at least one of them (its CI > 0).
Also reported per dataset x k and with dataset-cluster bootstrap (5 clusters -> descriptive). If not met: reported as not supported.
Secondary (descriptive only): 3-way rule over {FT, ours, FT+L} by argmax CV; and CV estimates of L and S3 vs their eval values.

### 2026-12-16 03:55 — R1 launched; PRE-REGISTRATION R2: FT run-to-run variability (before any repeat exists)
R1: smoke (cw k=5 s0, ../sam3supcv_smoke, not used in analysis) ran end-to-end: ~6 min per fold (SegFormer 4.7 min, FT 1.3 min).
Full R1 queue on cuda:1 (PID, run_supcv_q.sh, out ../sam3supcv): cw, pb, gf, va, rf; ~95 draws x 30 min ≈ 48 h.
R2 motivation: GF FT with identical lr/draws gave k=10 .825 (sam3ft_full) vs .810 (sam3ftfuse) -> GPU non-determinism.
Many ours−FT differences are ~.01, the same size. Design: 2 more FT runs per dataset (sam3_ftfuse.py without --maps, tune-picked
lr, same draws/seeds/k), out ../sam3ft_rep1, ../sam3ft_rep2; with the existing sam3ftfuse FT rows -> 3 runs per dataset.
Queued on cuda:0 after run_ftfuse_q (waits for PID to exit).
Outcomes: per dataset x k, FT mean per run, run-to-run SD of the draw-level FT mean; ours−FT (paired bootstrap 10k) with each run.
Pre-specified reporting rule: an ours-vs-FT difference is called robust only if its sign AND significance agree across all 3 runs;
otherwise it is reported as "within FT run-to-run variability". Applies to every ours-vs-FT table in the paper.

### 2026-12-16 10:40 — PRE-REGISTRATION H5 (cost) and UB (full-data SegFormer upper bound); queued after R2 on cuda:0
Boundary-error finding (H1 P3): kept as error analysis only, reported together with the existing negative result that SAM2
refinement (A_comp, RA_sup, part of e2e since design) does not help (CW A_comp −0.055). No new boundary method (decided with the first author).
H5 — cost of each adaptation route (h5_timing.py). Protocol: cuda:0 with no other job on it (state of cuda:1 recorded), batch 1,
same precision as the real pipelines (SegFormer bf16 autocast, SAM3 fp32), torch.cuda.synchronize around every timed block,
time.perf_counter, peak memory = max_memory_allocated per stage (reset before each stage). All 5 datasets.
- Adaptation (per draw, k=5 and k=50 (CW: k=20), seed 0, 2 repeats): T_L = few-shot SegFormer training (800 steps);
  T_FT = SAM3 support features + prompt choice + 300 FT steps (sam3_ftfuse recipe, dataset lr);
  T_sel = agree selection: SegFormer inference + all-prompt SAM3 pass + variant scoring on every non-support tune image.
- Inference (per eval image, 10 warm-up + 50 images x 3 repeats): L, S3 (agree variant of k=5 s0), A = L + S3 + averaging,
  FT, FT+L.
- Reported per route: ours = T_L + T_sel (+ inference A); FT = T_FT (+ inference FT); FT+L = T_L + T_FT (+ inference FT+L).
  PT is NOT timed (prompt-tuning hooks are not reproduced in the timing script); stated as a limitation. Descriptive only.
UB — SegFormer trained on the WHOLE train split (seg_upper.py), same recipe except the number of steps:
- steps chosen from {800, 2000, 4000, 8000} on an 80/20 split of the train split (random.Random(123)), seed 0, criterion mean
  iou_code (p>.5) on the 20%; ties -> fewer steps. Then retrain on 100% with the chosen steps, seeds 0,1,2; evaluate on eval
  (per image, B_pix-style p>.5). Eval never used for the choice. Reported as a reference ceiling for the k-shot results.
- 10:55: scripts h5_timing.py, seg_upper.py written; queue run_h5ub_q.sh (PID) waits for the R2 queue (PID) on
  cuda:0, runs a tiny smoke of both (stops if either fails), then H5 on cw, rf, gf, pb, va (out ../h5/timing.csv) and UB on all 5
  (out ../ub). Not yet executed on GPU (both GPUs busy; one heavy job per GPU).

## 2026-12-17 12:05 — POST-HOC ANALYSIS R1-4way (registered before computing any 4-way number)
Label: POST-HOC. Motivated by having seen that zero-shot SAM3 beats ours on VA at k<=10 (sam3_x vs e2e) and that the
learner is weak there. Not part of the R1 pre-registration (03:20); reported as post-hoc wherever used.
Rule4: per draw, pick argmax of support-CV mean IoU over {FT_<mode>, A_agree (ours), FT_<mode>+L, S3_agree}
(ties: that order). No new training: all four CV values already exist in supcv_per_image.csv.
Eval values: FT, FT+L from sam3ftfuse (FT_<mode>, FT_<mode>+seg) as in r1_report; ours = e2e A (agree);
S3 = sam3_x per-image IoU at the draw's agree variant (asserted equal to the e2e variant of that draw).
Outputs: per dataset x k picks and rule4 − {FT, ours, FT+L, S3}; pooled mean with draw bootstrap (10k) and regret vs the
4-way per-draw oracle; how often S3 is picked and whether those picks were right. Same datasets as R1 (interim until R1 ends).
Sensitivity: the 2-way {FT, S3} and {ours, S3} versions, descriptive only. No decision threshold (descriptive analysis).

## 2026-12-17 18:10 — POST-HOC ANALYSIS FT-oracle-lr (registered before computing)
Label: POST-HOC, stress test only, never used for any decision. Motivation: a reviewer may say FT is under-tuned on GF
(k1 FT .686 vs ours .826; GF picked lr 3e-6 is far below other datasets; gf_val->gf_test shift seen in R1).
Data (already on the server, no GPU): sam3ft_full/<ev> eval grid FT@{1e-6,3e-6,1e-5,3e-5}_{I,S} (+1e-4 for RF; CW 1e-4 from
sam3ft_full_extra) for gf_test, rf_valid, va_test, cw_test. PB has no eval grid -> not included. GF 1e-4 not on eval.
Two hindsight FT baselines per dataset x k, chosen ON EVAL (optimistically biased: max over 8-10 noisy configs):
 (a) FT-oracle-k: the single config with best eval mean over the 5 seeds at that k;
 (b) FT-oracle-draw: per draw, the best config (stronger, more biased).
Report ours − (a) and ours − (b): per-image seed-averaged, paired bootstrap 10k (same code as sam3_adapt_test_analyze),
plus which config (a) picks and the tune-picked FT for reference (from the same sam3ft_full run, run A).
Also descriptive: GF tune curve (sam3ft_sel/gf_val + sam3ft_sel_extra/gf_val 1e-4) to show what tune selection saw.
Interpretation fixed in advance: if ours ≥ (a) with CI excluding 0 at a k, the GF advantage there survives FT re-tuning;
if not, the paper states that the GF advantage at that k depends on the FT learning-rate choice.

## 2026-12-17 19:00 — PRE-REGISTRATION R3: per-k FT learning-rate selection on tune (before any new number exists)
Motivation: post-hoc FT-oracle-lr (18:30) showed the single FT lr, selected on tune at k∈{5,10} and applied to all k, is
unfair at k=1 (RF: tune pick 1e-4_I .820 vs 1e-6_S .875 on eval). Fix the FT baseline protocol, decided before seeing tune
numbers at other k.
Phase 1 (GPU, queued): sam3_ft.py on the tune split (eval-split = train-split, --limit 100, support left out — identical to
sam3ft_sel), lrs {1e-6,3e-6,1e-5,3e-5,1e-4}, seeds 0,1,2, ks 1 20 50 (CW: 1 20; cw_tune has 39 images, at k=20 only 19
tune images remain — noted). Out ../sam3ft_selk. k=5,10 values come from the existing sam3ft_sel + sam3ft_sel_extra.
Selection rule (per dataset x k): argmax over the 10 configs (5 lrs x prompt mode I/S) of the tune mean IoU over seeds 0-2
and their non-support tune images. Ties -> smaller lr, then mode I. No eval data is looked at for selection.
Phase 2 (mechanical, after phase 1): if the per-k pick equals the current single pick (RF 1e-4_I, GF 3e-6_I, PB 3e-5_S,
VA 1e-5_I, CW 1e-4_S) nothing changes at that k. Where it differs: 3 eval FT runs at the per-k pick (sam3_ftfuse.py without
--maps, --lrs <pick lr>, that k, seeds 0-4, out ../sam3ft_kpick_rep{0,1,2}) so the R2 robustness rule (sign AND
significance agree in all 3 runs) applies to the new baseline too.
Reporting: per-k tune-picked FT becomes the primary FT baseline in the ours-vs-FT table; single-lr FT is kept as the
original protocol (stated). R1 was run with single-lr FT; at any k where the pick changes, R1 at that k is reported with
both FT versions (eval side recomputable; the support-CV side used the single lr -> stated as a limitation, no rerun of R1).
Expected cost: ~1.5–3 h per dataset on one A5000; queued on cuda:1 after the R1 queue (PID) ends.
- R3 phase 1 queued 19:10: run_ftselk_q.sh PID on cuda:1, waits for R1 queue PID; order cw, rf, gf, va, pb;
  logs ../logs/ftselk_<split>.log, queue log ../logs/ftselk_queue.log. No GPU smoke test (both GPUs busy); cw runs first
  and acts as the smoke (sam3_ft.py is the same script used for sam3ft_sel, unchanged).

## 2026-12-19 11:50 — Wrap-up analyses: spec fixed before computing (CPU only, no new training)
1. UB table (descriptive, as in the 12-16 10:40 UB entry): per dataset x k, eval means of ours (A agree + guard), FT single-lr
   (mean of the 3 R2 runs), FT per-k pick (mean of its 3 runs, R3), S3 zero-shot (TUNEVAR), each as % of UB (UB_pix, mean of
   3 seeds); ours − UB with per-image paired bootstrap 10k (seed-averaged, common stems). No decision rule.
2. R1 with per-k FT (the R3 reporting clause of 12-17 19:00): same 95 draws, same CV side (single lr, unchanged -> limitation),
   rule pick unchanged; eval FT replaced by the per-k pick at the changed (ev,k): rep0 of kpick (other lr) or run0 FT_<new mode>
   (RF k50). Report primary stats (d_FT, d_ours, regret, sel.acc, criterion) next to the original single-lr R1.
3. R1-4way (POST-HOC, 12-17 12:05): rerun unchanged on all 5 datasets (95 draws); the 12-17 numbers were interim (62 draws).

## 2026-12-19 12:20 — Own data (COMPAG scope): IRF ranunculus top-view. PILOT annotation protocol (before any tile is labelled)
Why: COMPAG guide (Aims and scope) treats work on previously published datasets as preliminary and asks for a data set
collected by the authors under controlled and reported conditions. All 5 current datasets are public. Candidate: the
author's own IRF ranunculus field photos (<data>, 35 dates, 24 photos/date,
read-only). Probe 12:00 (own_data_probe/, descriptive): ExG+Otsu finds most plants but misses specular/shaded leaf parts and
thin stems and marks some yellow/pink stakes -> not trivial. Planning-only subsampling of existing results
(probe_eval_n.py): with PB-like per-image spread, 30–60 eval images keep the verdict for effects >= ~.02.
PILOT (decides only whether annotation is worth it; pilot tiles are NOT used in any experiment):
- Tiles: 10 dates evenly spread over the 35, one photo per date (random.Random(1)); photo resized to width 2048 (aspect kept);
  one 1024x1024 crop at a random position (same RNG) whose ExG plant fraction is in [5%, 80%] (max 50 tries, else the
  best-fraction try). One tile per photo.
- Pre-mask (no neural network, no SAM): ExG = 2g−r−b on chromaticity, Otsu threshold on the tile; fill holes < 400 px;
  remove components < 30 px.
- Label definition: foreground = all living plant material (crop and weeds: leaves, stems, buds, flowers, also in shadow);
  background = soil, stones, dead debris, stakes, labels, ArUco markers, pipes, machinery, bed walls.
- Tool: single local HTML page (brush/eraser/undo/zoom); active-time per tile logged (time counted only while input
  happened in the last 30 s). Output one JSON with masks + times.
- Read-outs: minutes per tile (median), and IoU(pre-mask, corrected mask) to see how much ExG already gets right.
- 12:45 AMENDMENT before any tile is labelled (the first author asked for a better pre-mask): pre-mask v2 (pilot_premask_v2.py, rule-based,
  no neural network): ExG+Otsu with hysteresis (weak > 0.6 t, connected to strong), removal of elongated saturated
  yellow/pink objects (stakes, labels), fill holes < 1500 px, open(1), drop blobs < 50 px, close(2). IoU(v1,v2) .72–.89.
  Known misses kept for the annotator: red/pink ranunculus flowers (not green) must be added by hand. The tool now loads v2.
  Read-outs unchanged (minutes per tile; IoU(pre-mask v2, corrected)).
- 13:15 PILOT RESULT (pilot_readout.py on the 13:09 export; tiles not used in any experiment, as registered):
  active minutes per tile: 7.8, 3.9, 1.1, 2.6, 2.4, 3.1, 3.8, 0.6, 0.5, 3.9 -> median 2.9, mean 3.0, mean excl. first 2.4; total 29.7.
  IoU(pre-mask v2, corrected) median .972 (min .892, t09); pixels changed median 1.0% (mostly added: missed leaf parts, flowers).
  Known pre-mask miss: T-shaped yellow stakes survive the elongation rule (annotator removed them by hand).
  Reading: full annotation of ~70–100 tiles ≈ 3–5 h. Caveat: corrected labels stay close to the ExG pre-mask (anchoring) ->
  ExG must NOT be reported as a baseline on these labels; a small from-scratch audit (no pre-mask) is advisable to measure
  how much the pre-mask shapes the labels.

## 2026-12-19 13:40 — PRE-REGISTRATION: IRF ranunculus dataset ("irf"), 80 labelled tiles (before any tile is generated)
Decided with the first author: split by bed block (no plant in both splits), 80 tiles, no from-scratch audit (the first author cannot do it ->
anchoring reported via IoU(pre-mask, final) and % pixels changed; single annotator = stated limitation).
- Source: <data>, 35 dates (2026-10-06..12-02), blocks 1..24 (ArUco
  names; 2026-10-12 lacks block 9). The 10 pilot photos are excluded and pilot labels are not used (as registered 12:20).
- Split: random.Random(2026).shuffle(blocks 1..24) -> first 8 = tune blocks, other 16 = eval blocks.
- Labelled tiles: tune 30, eval 50, one tile per photo. Tune: 30 distinct dates evenly spaced over the 35
  (round(i*34/29)), one random tune block per date. Eval: 50 date slots round(i*34/49), blocks drawn without replacement
  within a date. Same RNG continues for blocks and crops.
- Tile rule = pilot: resize to width 2048, one random 1024x1024 crop with ExG-Otsu plant fraction in [5%,80%] (50 tries).
- Pre-mask v3 = v2 + every saturated yellow component >= 60 px removed regardless of shape (T-shaped stakes).
- Label definition = pilot (all living plant material incl. flowers and weeds = foreground).
- Annotation order shuffled (tune/eval interleaved), neutral tile ids; the split is not shown to the annotator.
- Unlabelled tune pool for agree selection (no labels needed): later, same crop rule on the remaining tune-block photos.
- Experiments afterwards: same protocol as the other 5 datasets (k in {1,5,10,20}, seeds 0-4, per-k FT lr on tune, 3 FT runs,
  R1, UB). Tune has 30 labelled tiles -> at k=20 only 10 non-support tune tiles remain for FT lr selection (stated, like CW).
- 14:05 AMENDMENT (before any of the 80 tiles was labelled; no labels or results seen): the first author asked to restrict tiles to the
  first 20 capture dates (2026-10-06..2026-11-02) because later canopies are too crowded to annotate in reasonable time.
  Consequence (stated limitation): the irf dataset covers early growth stages only. Everything else as registered 13:40
  (same block split 2026 seed, pilot photos excluded, crop rule, pre-mask v3). Date slots: tune round(i*19/29), eval
  round(i*19/49); blocks drawn without replacement within a date for both splits. New tile ids r01..r80 and a new browser
  store, so nothing from the superseded 13:40 set (moved to irf_annot/superseded_1340/) can mix in.
- 14:45 ANNOTATION RESULT (export 13:28 UTC, irf_readout.py): 80/80 tiles marked done, active time 36.7 min (median 19 s/tile;
  pilot was 2.4 min/tile on denser late-season tiles). IoU(pre-mask v3, final) median .989, mean .973, min .795;
  16/80 tiles unchanged from the pre-mask; edits almost only additions. -> anchoring to the ExG pre-mask is strong and must be
  reported (and ExG never used as a baseline on irf). QC (irf_review_sheet.py + red-object scan, descriptive): flowers left
  unlabelled in r21, r50, r74 (violates the label definition) -> sent back to the annotator; pink irrigation pipes in
  r23/r36/r51/r52/r54 correctly background. Possible thin yellow hose in mask: r34 bottom edge, r15 top edge (asked to check).
- 14:45 (actual) Second export 13:33 UTC: r21 +4603 px, r74 +566 px, r50 unchanged, but the flowers themselves are still
  unlabelled (r21 0%, r50 0%, r74 31%) — likely because a magenta overlay on pink/red flowers looks the same as no mask.
  Tool rebuilt with a mask-colour toggle (magenta/cyan, key C); same browser store, no work lost. Sent back once more.
- 14:50 Third export 13:42 UTC (irf_readout.py): 17 tiles edited further (16 additions incl. r21/r50/r74 flowers; r56 −6637 px =
  yellow hose removed). Red-object scan: every remaining unlabelled red object is a pink irrigation pipe (r23, r36, r51,
  r52, r54) = correct. Thin yellow-hose strips still in the mask: r15 (~2.9k px), r34 (~4.4k px), r10 (234 px) -> asked
  the annotator. Final masks *_gt.png now from the 13:42 export.
- 15:00 LABELS FROZEN. Annotator export 13:47 UTC (r34 hose removed by hand, −6454 px) + one automatic clean-up
  (irf_finalize.py, rule in its docstring, log irf_finalize_log.json): thin yellow irrigation-hose strips removed from the
  mask in r10 (−514 px) and r15 (−5106 px); rule tuned by visual check on these two tiles only, no other tile changed.
  Final: 80 masks irf_annot/r??_gt.png (sha256 over all, sorted: c86687039a2cc9fd…); IoU(pre-mask v3, final) median .985,
  mean .970, min .791; 14/80 unchanged; plant fraction median 27%. Total annotator active time 45 min. No experiment yet.

## 2026-12-19 15:20 — PRE-REGISTRATION: irf experiment run (before any irf model output exists)
Code: common.py gets splits irf_tune (30 labelled tiles) / irf_test (50); support_fg.py gets irf_test:irf_tune.
Deviation from 13:40 (decided now, before any result): no extra unlabelled tune pool — agree selection uses the non-support
tune tiles exactly as for the other 5 datasets (keeps one protocol for all 6; at k=20 only 10 tiles remain, like CW).
k in {1,5,10,20} (as CW), seeds 0-4, same scripts/arguments as the other datasets:
 1 cache_features (irf_tune, irf_test) -> 2 sam3_zeroshot (both) -> TUNEVAR = argmax tune mean over variants (sam3_analyze rule)
 3 sam3_promptsel -> ../sam3promptsel_full, ../fsmaps (ks 1 5 10 20) -> 4 sam3_e2e -> ../sam3e2e_full (ours = A agree + guard)
 5 support_fg.json regenerated (other datasets' entries must be byte-identical; checked)
 6 FT tune selection: sam3_ft on irf_tune --limit 100, ks 1 5 10 20, seeds 0-2, lrs 1e-6..1e-4 -> ../sam3ft_sel_irf
   single pick = argmax draw-mean over k in {5,10} (as for the other datasets); per-k pick = r3_select rule
   (ties: smaller lr, then I). Both computed by irf_select.py, mechanically.
 7 FT eval: run0 sam3_ftfuse --maps seg=../fsmaps at single lr -> ../sam3ftfuse; rep1/rep2 (no maps) -> ../sam3ft_rep1/2;
   per-k picks with another lr: 3 reps -> ../sam3ft_kpick/rep{0,1,2}/lr<LR>. Reports: r2_report / r3_report rules unchanged.
 8 R1: sam3_supcv --lr single --tune-variant TUNEVAR --ks 5 10 20 -> ../sam3supcv; R1 test on irf reported per dataset and
   pooled with the 95 earlier draws as a SECONDARY analysis (the pre-registered R1 pool of 95 draws stays the primary).
 9 UB: seg_upper irf_tune -> irf_test -> ../ub.
GPU: the first author allowed sharing a GPU with other jobs if memory is respected: every job waits until a GPU has enough free memory
(need + 1 GB margin; promptsel/supcv/UB 19 GB, FT/ftfuse 16 GB, cache 12 GB, zero-shot/e2e 10 GB). A smoke pass
(--limit 3, tiny k/steps, separate dirs) runs first; the queue stops on any failure.
- 16:00 irf smoke passed on the 2nd try (1st: --limit 3 < k=5, a smoke artefact; limit raised to 12). Added a per-GPU lock so
  at most one of my jobs runs on a GPU (two of mine had started together on cuda:1 in the smoke); other users' jobs may share.
  Full run launched: run_irf_chain.sh A (PID) and B (PID); logs ../irf_runs/queue_{A,B}.log.
- 16:20 Incident (not my process): my promptsel started on cuda:1 when it was empty; the depth fork's Marigold V2 started on
  cuda:1 at the same moment and stopped with OOM (only their run; they moved it to cuda:0 behind MoGe-3 g). To avoid a
  repeat race on cuda:0 (~17:30), irf_locks/cuda0 is held by hand (why.txt inside) -> both irf chains use cuda:1 only, one job
  at a time, until the fork's queue ends (~20:30); then the lock is removed by hand.
- 2026-12-20 04:46 both irf chains ended rc=0 (B: UB 00:52; A: supcv 04:46). Lock removed; GPUs released.

## 2026-12-20 14:30 — REGISTRATION R3x: FT learning-rate grid extension on tune (before any new number exists)
Reason: internal review: the per-k FT pick is the largest lr of the grid (1e-4) in 10 of 28 cells (RF k5/10/50, PB k20,
CW k5/10/20, IRF k5/10/20), so FT may be under-tuned exactly where fusion wins.
Phase 1 (tune only, mechanical): sam3_ft.py on the tune split, identical arguments to R3 phase 1 / sam3ft_sel_irf
(--limit 100, support left out, seeds 0-2) with two new lrs 3e-4 and 1e-3, on the datasets with an edge pick:
rf_tune ks 1 5 10 20 50, pb_tune 1 5 10 20 50, cw_tune 1 5 10 20, irf_tune 1 5 10 20 -> ../sam3ft_selx.
Selection rule unchanged (r3_select): per dataset x k argmax of the tune mean IoU over seeds 0-2 among all 14 configs
(7 lrs x mode I/S); ties -> smaller lr, then I. No eval data is looked at.
Phase 2: where the new pick differs from the R3 pick, 3 eval runs at the new pick (sam3_ftfuse.py without --maps, that k,
seeds 0-4) -> ../sam3ft_kpick/rep{0,1,2}/lr<LR>; the extended-grid pick then becomes the primary FT baseline (R3x) with
the same robustness rule; R3 is reported next to it. If no pick changes, nothing else is run and the paper states that
extending the grid did not change any pick. A pick at 1e-3 (new edge) is reported as such.
GPU: both GPUs of the lab server, after another project paused its jobs; handed back when done.

## 2026-12-20 15:23 — R3x phase 1 result (tune only) and start of phase 2 (no eval number of the new runs exists yet)
Phase 1 queues finished 15:16 (GPU0) and 15:21 (GPU1), all exit 0. r3x_select.py -> analysis/r3x_picks.json (copy here).
Pick changed in 8 of the 19 re-checked cells, always to lr 3e-4 (no pick at the new edge 1e-3):
RF k5 (1e-4 I -> 3e-4 S), RF k10 (1e-4 I -> 3e-4 I), PB k5 (3e-5 S -> 3e-4 S), PB k10 (1e-5 I -> 3e-4 I),
PB k20 (1e-4 I -> 3e-4 S), CW k10 (1e-4 S -> 3e-4 S), IRF k10 (1e-4 S -> 3e-4 S), IRF k20 (1e-4 S -> 3e-4 S).
Unchanged: RF k1/20/50, PB k1/50, CW k1/5/20, IRF k1/5. Several tune margins are small (e.g. CW k10 0.8936 vs 0.8933).
Phase 2 as registered: run_r3xp2_q.sh (same command as run_r3p2_q.sh), 3 reps, seeds 0-4, out ../sam3ft_kpick/rep{0,1,2}/lr3e-4.
GPU0: rf_valid ks 5,10 then cw_test k10; GPU1: pb_val ks 5,10,20 then irf_test ks 10,20. Started 15:22.
Estimated ~8-9 h (RF ~70 min and PB ~50 min per k per rep). Then R3x becomes the primary FT baseline, R3 reported next to it.

## 2026-12-20 23:00 — R3x phase 2: scheduling change, one OOM rerun, analysis code prepared (no eval number of the new runs looked at)
17:38: to finish sooner, reps 1 and 2 were started next to rep 0 (run_r3xp2b_q.sh: same command, one rep per queue).
No speed-up: the GPUs were compute-bound (RF ~840 s per draw alone, ~2540 s with 3 at once). 18:20: rep1 rf_valid and
rep1 cw_test stopped with CUDA out of memory (3 jobs on GPU0); their logs are in logs/oom_2026-12-20/, the runs are
redone from the start (output files are rewritten as a whole), with at most 2 jobs per GPU. rep0 irf_test ran on GPU0
instead of GPU1 (same model of GPU). Nothing else changed in the runs.
Analysis code (before any phase-2 eval number is read): r3_report.PICKX = R3 picks with the 8 R3x changes (export_bundle.py
asserts equality with analysis/r3x_picks.json); bundle config: PICK = R3x (primary), PICK_R3 = R3, GRIDMAX per dataset.
make_numbers.py: everything that used the per-k pick now uses R3x; R3 labels are computed with the same code and reported
next to it (R3X.*, R3o.*, supp_tables/r3x.tex). On the old bundle the outputs are unchanged (checked byte by byte).

Note added 2026-12-21: the 15:23 entry says 19 re-checked cells; the correct count is 18 (RF 5, PB 5, CW 4, IRF 4), with 8 picks changed.

### Note added 2026-12-21 — times of the IRF annotation entries
The header times of the entries "2026-12-19 13:40" (IRF registration) and its "14:05 AMENDMENT" are about 20 minutes later
than the server file times: the first tile set (later superseded) was written 13:19–13:22 CET and the final tiles r01–r80
13:46–13:47 CET. The annotation exports are named in UTC (13:28Z = 14:28 CET; the final export 13:47Z = 14:48 CET), so
labelling took place between 13:47 and 14:48 CET, which fits the recorded active time (36.7 and 45 min). The order
registration -> tile generation -> labelling -> label freeze -> experiment registration (15:20) is unchanged.

---

# Additions after version 1.0.0 of this repository (rows 17 to 21 of Supplementary Table S1)

Version note, 2026-12-28. The entries above are unchanged. The five entries below were added to this file after version 1.0.0
had been released, together with their code (`code/run_steps.sh`, `code/run_transfer.sh`) and per-image results. They describe analyses that were added after all results
of rows 1 to 16 had been seen, including the eval results. Each was written before its own results existed, except where the entry says
otherwise. They are condensed from the working log and give the outcome next to the plan. Times of day, launch and scheduling details,
path tests and technical restarts that do not affect a result are not listed.
The rule R1, called "support-only decision rule" above, is called "cross-validation decision rule" in the paper, because it also uses a learning rate and
output mode selected on tune; only the name has changed.

## 2026-12-26 — Teacher-student test on PB (row 17; written before any result of this test)
Status: exploratory, added later. Known at this time: all earlier results, PB eval included (FT - L = +.058 on PB for k>=5); an earlier
development test of a student trained from zero-shot SAM 3 pseudo-labels (PB, k=5; +.009 over its teacher network, not used as a component);
eval results of the fine-tuned SAM 3 in both output modes at lr 1e-5, of L with 800 steps and of the full-data reference. Not known: the
mean of the two modes, L with 1600 steps, both students.
Question: can SAM 3 fine-tuned on k labels teach the small network through the unlabelled tune images?
- Data: PB, k = 5 and 10, seeds 0-2 (six draws, the draws used everywhere). Unlabelled images: the other pb_tune images; their labels are
  not read. Eval: pb_val (772 images).
- Fine-tuned teacher: sam3_ft.py recipe, lr fixed at 1e-5, 300 steps, prompt = best mode-I IoU on the support. Output = mean of the soft
  I and S maps, threshold .5. Modes I and S alone are recorded, never selected.
- Students: SegFormer-B5, 1600 steps, half of each batch true labels, hard pseudo-labels on every pixel. Two teachers: the fine-tuned SAM 3,
  and zero-shot SAM 3 at the agreement-selected variant.
- Controls: L with 800 and with 1600 steps. The full-data reference is reported only.
- Criterion, both parts needed, means over the six draws: (1) student of the fine-tuned teacher minus the better L >= +.02, where the better L is the
  step count (800 or 1600) with the higher eval mean; (2) student of the fine-tuned teacher minus student of the zero-shot teacher > 0, with a
  95% paired bootstrap interval over images that excludes 0.
- If either part fails, the test is not extended to VA and GF, and the paper reports that it was run after the main results and did
  not meet its criterion.

Outcome: **criterion not met.** Part 1 failed: +.0044 [+.0031, +.0057] over L with 1600 steps (+.0282 over L with 800 steps), against the
required +.02. Part 2 was met: +.0194 [+.0177, +.0213]. VA and GF were not run.
The control showed that L with 1600 steps scored +.0238 above L with 800 steps on these six draws. A post-hoc analysis of the same draws
then gave fusion with the 1600-step network +.0068 over fusion with the 800-step network; FT stayed ahead. These PB values motivated row 18.

## 2026-12-26 — 1600 training steps for the small network (row 18)
Status: added later. Known at this time: the PB results above (k=5 and 10, seeds 0-2). No 1600-step IoU existed for the other
five datasets. The 800 steps of the main experiments were a fixed setting that had not been tuned.
Aim: sensitivity of the comparison to the number of steps. 800 steps stay the setting of the main table whatever the result.
- Run: L with 1600 steps, all else equal. Fuse with 1600 steps: the SAM 3 variant is chosen again by agreement with the 1600-step network on the
  unlabelled tune images. Secondary: the variant chosen with the 800-step network.
- Comparisons per dataset x k: 1600 minus 800 steps for L and Fuse; Fuse - L; Fuse - ZS; Fuse - FT with the FT configuration of the main
  table in each of its three runs. Paired bootstrap over images (10,000), 95%, on means over the draws. Robustness label as in R2.
  The 1% empty-support guard applies unchanged to both step counts.
- All cells are reported whatever the direction, and a changed label is stated in the main text.
- Extent. First planned: k = 5 and 10, three draws. It was extended three times while the runs were in progress: to five draws; to all 22 cells
  with k>=5; and to k=1. The first extension followed from the 800-step labels, four of which depend on the number of draws. At each extension no
  1600-step IoU of RF, GF, VA, CW or IRF had been computed or seen; the PB values above were known.
- Primary analysis: the 22 cells with k>=5, five draws. k=1 is reported apart because the results vary strongly between support draws.

Outcome: 20 of 22 labels unchanged; CW k=10 changed from var to +, CW k=20 from - to ns. At k=1 one of six labels changed (RF, ns to -).

## 2026-12-26 — 3200 steps and selection of the step count on tune (row 19)
Status: added later, while the 1600-step runs were in progress. Known at this time: the PB values above and the SAM 3 variants chosen with
some of the 1600-step networks (chosen without labels). No 1600-step IoU of RF, GF, VA, CW or IRF and no 3200-step result existed.
Reasons: 1600 steps are as arbitrary as 800 and do not show whether the network has converged; the FT learning rate and output mode are
selected on tune while the step count of L was not, which may put L at a disadvantage.
- Run: L with 3200 steps, k>=5 (22 cells), seeds 0-2.
- Analysis 1: L and Fuse at 800, 1600 and 3200 steps on the same three draws, each against FT. Fuse uses the variant chosen with the network
  of that step count.
- Analysis 2: one step count per dataset x k from {800, 1600, 3200}, by the per-k rule of FT: mean IoU of L over seeds 0-2 on the first 100
  tune images without the support images; ties -> fewer steps. It is used for both L and Fuse, then compared with FT by the robustness rule.
  The eval split plays no part in the selection. The step count uses tune labels, as FT does. A pick of 3200 is at the edge of the grid
  and is reported as such.
- All step counts and both analyses are reported whatever the direction. 800 steps stay the setting of the main table.

Outcome: 800, 1600 and 3200 steps were selected in 3, 9 and 10 cells. With the selected step count 18 of 22 labels are the same as with 800 steps on the same
draws; four moved towards fusion: RF k=50 (- to var), CW k=5 (var to +), CW k=10 (ns to +) and CW k=20 (- to +, 21 eval images). The tune IoU of L
on PB was still rising at 3200 steps at every k.
Not done: k=1 with 3200 steps, longer training, and the decision rule, FT+L, the explanatory analyses and the U-Net and DeepLabv3+ learners with
other step counts.

## 2026-12-26 — Fusion against the small network alone (row 20; written after the entry of row 17 and before its results, and before the entry of row 18)
Status: post-hoc, exploratory. Known at this time: all results of rows 1 to 16, including the cell means of both methods on eval. The intervals of
their difference had not been computed.
- Fuse as in the main table (800 steps, label-free variant, empty-support guard) minus L alone (800 steps, one training run), same five draws, all 28 cells.
- Mean difference over the draws per image, paired bootstrap over images (10,000), 95%. "+" / "-": interval excludes zero, otherwise ns. No correction for
  multiple comparisons.
- The same entry defined a description of the spread between draws and between FT runs; it is not used in the paper.

Outcome: + in 22 of 28 cells, ns in 6 (GF k=5, 10, 20 and 50, IRF k=10 and 20), - in none. Added to the paper later: in 6 of the 9 cells
where fusion robustly beats FT, L alone does so as well (GF k=10, CW k=1, IRF at every k). Without the guard (added later) the counts are the same; the
difference falls from .291 to .025 at GF k=1 and from .262 to .093 at PB k=1, the two cells where the guard fires.

## 2026-12-28 — Comparison with the k labels only (row 21; rule written before its own results)
Status: exploratory, added later. Known at this time: all results above, including the FT grid on eval (`ftgrid`), the per-k picks of every dataset on its own
tune split and the labels of the main table.
Question: does the comparison change when neither method uses labels of the target dataset beyond the k images?
- FT configuration for target dataset d and size k: of the ten configurations of the first grid (five learning rates, output mode I or S), the one with the
  highest tune score averaged over the other datasets that have this k. Tune score: mean over draws 0-2 of the mean IoU on the non-support tune images,
  from the stored runs. Nothing of d and no eval value enters. Ties: smaller learning rate, then mode I.
- Fuse: L with 800 steps, SAM 3 variant by the label-free agreement, without the empty-support guard, which falls back to a variant chosen on tune labels. Fuse with
  the guard is given for comparison only.
- FT runs on eval, draws 0-4: stored runs with the same learning rate and k where they exist, otherwise new runs with unchanged settings.
- All 28 cells are reported whatever the direction, with the change of FT against the main table and the number of changed signs.
- Three runs per cell were planned if they fitted a fixed amount of computing time. They did not, so one run per cell is used for all cells, as the rule provided,
  and the word robust is not used. Fixed before any value was computed: the sign of the 95% interval of the first run, compared with the
  same single-run sign of the main table (Fuse with the guard against the first per-k FT run).
- 22 cells had a stored run and were computed first; the runs of the other six (PB k=1, 5, 50; IRF k=5, 10, 20) followed with the picks and the rule unchanged.
- Limits: the fusion was developed on the five public datasets; the FT configuration comes from labelled images of the other datasets.

Outcome: Fuse + in 11 cells, - in 14, ns in 3; the same single-run count for the main table is 9, 14 and 5. Five signs differ: RF k=5, GF k=5 and CW k=10 (ns to +)
and CW k=20 (- to ns) because of the FT configuration, GF k=1 (+ to -) because of the missing guard. With the guard: 12, 13 and 3. FT with the transferred
configuration against the main FT (first runs): lower in 18 cells, higher in 3, ns in 7; mean -.008, largest change -.091 (GF k=5). The configuration ranked second was
at most .015 (k=1) and .003 (k>=5) below the chosen one in mean tune score. In the seven cells with three stored runs the sign is the same in every run except
at GF k=10 (+, +, ns). Simple means over cells of Fuse - FT (added later): +.003 for the 22 cells with k>=5 (Fuse + in 9, - in 11, ns in 2; largest deficit .035 for
Fuse, .095 for FT) and -.072 for the six cells with k=1.
