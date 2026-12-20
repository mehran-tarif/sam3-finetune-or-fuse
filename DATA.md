# Data

Datasets are not stored in this repository. Put each one under `data/` (or set the environment
variable shown) before running the code. The licence column gives what each source states (checked 20 Dec 2026); follow the
source page if it differs.

| Code | Dataset | Splits used (tune / eval) | Env variable | Default path | Licence |
|---|---|---|---|---|---|
| RF | Oxford Flowers 102 images with flower masks from Roboflow Universe `flowersDetection/flowers_segmentation` v19 | rf_tune / rf_valid | ICTE_ROBOFLOW | data/roboflow_flower | CC BY 4.0 (Roboflow project page) |
| GF | GrowliFlower (L), Uni Bonn | gf_val / gf_test | ICTE_GROWLI | data/GrowliFlowerL | no licence stated by the source; cite the paper (Kierdorf et al. 2023) |
| PB | PhenoBench | pb_tune / pb_val | ICTE_PHENO | data/PhenoBench | CC BY-SA 4.0 (project README; the v1.1.0 archive README says CC BY-NC-SA 4.0) |
| VA | VegAnn (Zenodo 7636408) | va_tune / va_test | ICTE_VEGANN | data/VegAnn | CC BY 4.0 |
| CW | CWFID (github.com/cwfid/dataset) | cw_tune / cw_test | ICTE_CWFID | data/CWFID | no licence stated by the source; cite Haug and Ostermann 2015 |
| IRF | IRF ranunculus, top-view aerial tiles from a greenhouse (own data, 80 tiles of 1024x1024, 30 tune / 50 eval, split by block) | irf_tune / irf_test | ICTE_IRF | data/IRF | CC BY 4.0, separate Zenodo record (DOI at release) |

Models: SAM3 weights are downloaded from their official source under their own licence; they are not
redistributed here.
