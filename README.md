# Few-shot plant segmentation: fine-tuning SAM3 vs. fusion with a small network

Code for the paper "Fine-tuning versus fusion for adapting SAM 3 to plant segmentation with few labelled images: a controlled comparison on six datasets".

Paper: [arXiv:2612.37845](https://arxiv.org/abs/2612.37845)

We compare two ways to segment plants from a few labelled images (k = 1 to 50):

- **FT**: fine-tune SAM3 on the k support images.
- **Fusion**: keep SAM3 frozen and combine it with a small segmentation model
  trained on the same k images (the "agree" rule with an empty-support guard).
  No SAM3 training.

The study runs on five public datasets and one new top-view greenhouse dataset (IRF ranunculus, own data).
In the main comparison, choices that need labels are made on a separate tune split and results are reported on an eval split.
Eval results of the public datasets were seen while the fusion was developed.

## Repository layout

```
code/               experiment scripts (Python)
code/annotation/    tools used to build and label the IRF dataset
results/            per-image results behind every number of the paper (gzip CSV, 37 MB)
DATA.md             where to get each dataset and where to put it
```

## Analysis plan

[ANALYSIS_PLAN.md](ANALYSIS_PLAN.md) holds the timestamped entries in which each analysis was specified,
in the order they were written. The analyses added after version 1.0.0 (training steps of the small network, teacher-student test,
fusion against the small network alone, comparison with the k labels only) are at the end of the file, under their own heading and version note.
"Pre-registered" in the scripts and in the plan means that an entry was written into this plan before the results existed; the plan was
kept by the authors and was not registered with an external service.

## Install

Python 3.11 and one CUDA GPU with 24 GB memory.

```bash
pip install -r requirements.txt
```

SAM3 weights are downloaded from their official source under their own licence.

## Data

See [DATA.md](DATA.md). Datasets go under `data/` or are set with the environment
variables listed there. The IRF dataset is a separate Zenodo record, https://doi.org/10.5281/zenodo.25539662; `code/prepare_irf.py` puts it in the layout the code reads.

## Run

`code/run_irf_chain.sh` runs the full pipeline for one dataset and is the reference
for the order of the steps:

1. `cache_features.py` – cache image features
2. `sam3_zeroshot.py` – SAM3 zero-shot; prompt variant chosen on tune
3. `sam3_promptsel.py`, `sam3_e2e.py` – small learner and fusion
4. `sam3_ft.py` – FT learning-rate selection on tune; `sam3_ftfuse.py` – FT on eval
5. `sam3_supcv.py` – decision rule (when to fine-tune) by cross-validation on the support set (FT learning rate fixed on tune)
6. `seg_upper.py` – full-data reference model

Reports: `r2_report.py`, `r3_report.py`, `r1_report.py`, `final_ub_r1b.py`
(usage line at the top of each file).

Secondary baselines and analyses (Supplementary material): `sam3_fewshot.py` (prompt choice on the
support, exemplars, prompt tuning), `baseline_cnn.py` (U-Net / DeepLabv3+ learners), `sam3_dump_maps.py`,
`h1_errdecomp.py`, `h1_report.py`, `h2_fusion_gain.py`, `h4_agree_reliability.py`, `r1_4way.py`, `ft_oracle_lr.py`.

Analyses added later (Supplementary material, rows 17 to 19 of Table S1): `run_steps.sh` runs them in order, after the main pipeline.
`sam3_ts.py` (with `sam3_pseudo.py`) is the teacher-student test, `sam3_steps.py` and `sam3_steps3200.py` train the small network for 1600
and 3200 steps, `sam3_steps_score.py` and `sam3_steps3200_score.py` compute the per-image IoU, and `sam3_steps_report.py`,
`sam3_steps3200_report.py` and `sam3_ts_report.py` compute the comparisons. Rows 20 and 21: `transfer_select.py` picks the FT configuration from the tune scores
of the other datasets, `run_transfer.sh` makes the six missing FT runs (`ft_transfer_lr*.csv.gz`), and `transfer_report.py` computes the comparison.

## Reproduce every number of the paper (no GPU)

```bash
cd code
python make_numbers.py ../results <out_dir>
python make_steps_numbers.py ../results <out_dir>
python make_klabel_numbers.py ../results <out_dir>
```

The first command writes `numbers.tex`, the tables and the data of Figure 3, using only `results/`. It repeats the
statistics of the report scripts exactly (same loops, same random draws). The second command writes `numbers_steps.tex` and the two
supplementary tables on the training steps, from `steps1600.csv.gz`, `steps3200.csv.gz` and `teacher_student.csv.gz`; the columns of these
files are described in `export_steps_bundle.py`. The third command uses the output of the first one and writes `numbers_klabel.tex` and the supplementary
tables on fusion against the small network alone and on the comparison with the k labels only. `export_bundle.py` is the script
that built `results/` from the raw run folders; `make_fig_examples.py` draws Figure 2; `fig_masks.py` (GPU) and `make_fig_masks.py` produce the mask figure
(Figure 4); `make_numbers.py` also writes the data of Figures 3 and 5.

## Citation

See [CITATION.cff](CITATION.cff). Please cite the paper and the Zenodo DOI of this code.

## Licence

Code: MIT ([LICENSE](LICENSE)). Results in `results/`: CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Datasets keep their own licences (see DATA.md).
