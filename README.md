# Few-shot plant segmentation: fine-tuning SAM3 vs. training-free fusion

Code for the paper "Fine-tuning versus fusion for adapting SAM 3 to plant segmentation with few labelled images: a controlled comparison on six datasets".

Paper: [arXiv:2612.37845](https://arxiv.org/abs/2612.37845)

We compare two ways to segment plants from a few labelled images (k = 1 to 50):

- **FT**: fine-tune SAM3 on the k support images.
- **Fusion**: keep SAM3 frozen and combine it with a small segmentation model
  trained on the same k images (the "agree" rule with an empty-support guard).
  No SAM3 training.

The study runs on five public datasets and one new top-view greenhouse dataset (IRF ranunculus, own data),
with all choices fixed on a separate tune split and reported on an eval split.

## Repository layout

```
code/               experiment scripts (Python)
code/annotation/    tools used to build and label the IRF dataset
results/            per-image results behind every number of the paper (gzip CSV, 20 MB)
DATA.md             where to get each dataset and where to put it
```

## Analysis plan

[ANALYSIS_PLAN.md](ANALYSIS_PLAN.md) holds the timestamped entries in which each analysis was specified,
in the order they were written.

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

## Reproduce every number of the paper (no GPU)

```bash
cd code
python make_numbers.py ../results <out_dir>
```

This writes `numbers.tex`, the tables and the data of Figure 3, using only `results/`. It repeats the
statistics of the report scripts exactly (same loops, same random draws). `export_bundle.py` is the script
that built `results/` from the raw run folders; `make_fig_examples.py` draws Figure 2; `fig_masks.py` (GPU) and `make_fig_masks.py` produce the mask figure
(Figure 4); `make_numbers.py` also writes the data of Figures 3 and 5.

## Citation

See [CITATION.cff](CITATION.cff). Please cite the paper and the Zenodo DOI of this code.

## Licence

Code: MIT ([LICENSE](LICENSE)). Results in `results/`: CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Datasets keep their own licences (see DATA.md).
