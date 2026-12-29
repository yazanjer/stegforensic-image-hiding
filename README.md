# stegforensic-image-hiding

Code and results of the article *StegForensic: A Learned DCT-Wavelet Residual Head for Higher Image Quality in Full-Capacity Deep Image Hiding*.

StegForensic adds a learned DCT-wavelet residual head to the TransXFuse hiding network. The security evaluation trains SRNet and ZhuNet detectors from scratch on every hider; the detectors separate stego from cover images almost perfectly, which is reported as a limitation.

## Contents

| Path | Content |
|---|---|
| `src/stegforensic/` | frequency head, detectors, training, evaluation and steganalysis metrics |
| `src/transxfuse/` | hiding backbone, unchanged from `transxfuse-image-hiding` |
| `configs/` | `e1_*` backbone runs, `e2_*` runs of this study, `sa_detector.yaml` |
| `scripts/` | BOSSbase preparation, result tables and paired tests |
| `results/` | per-run result files |
| `PREREGISTRATION.md` | study protocol and its amendments |

## Installation

```
pip install -e .[dev] scikit-learn
pytest -q
```

## Data

No dataset is redistributed here. Obtain the data from the owners, under their own terms:

- MS-COCO 2017 (https://cocodataset.org)
- DIV2K (https://data.vision.ee.ethz.ch/cvl/DIV2K/)
- BOSSbase 1.01 (http://dde.binghamton.edu/download/)

## Use

```
export DATA_DIR=data CKPT_DIR=ckpt OUT_DIR=out SA_DIR=sa
python -m stegforensic.train_sf    configs/e2_abl_advnone.yaml seed=0
python -m stegforensic.evaluate_sf configs/e2_abl_advnone.yaml seed=0
python -m stegforensic.detect gen   e2_abl_advnone-s0
python -m stegforensic.detect train e2_abl_advnone-s0 srnet 0

# tables from the released results
python scripts/collect_results.py --e1-bundle analysis/bundle_e1.json
python scripts/paired_tests.py
```

`e2_abl_advnone` is the StegForensic model of the paper (frequency head without detectors in training); `e2_sf_full` is the pre-registered adversarial variant. Training starts from the backbone weights of `transxfuse-image-hiding`; its `scripts/prepare_data.py` builds the image lists.

## Archive

Trained models and run outputs are held on Zenodo under the reserved DOI 10.5281/zenodo.25331492. The record is restricted until the article is published.

## Notes on provenance

This is a cleaned release of the development repository. Commit and branch identifiers in the documents and result files (for example `r/<run>`) refer to that repository, and the dates of any pre-registered plan rest on its history. Working notes, job-control scripts and upload scripts were removed, and result uploads were replaced by local storage. The methods and the reported results were not changed.

## Licence

The code is released under the MIT licence (see `LICENSE`). Datasets and third-party pretrained models keep their own licences.
