# Edge placement of fibre composition recognition in textile waste sorting

Code for the paper "Method for Edge Placement of Fibre Composition Recognition in Textile Waste Sorting".

A USB microscope at a sorting station captures several fields of view of every textile item. The method makes the
fibre decision (polyester against polyamide or acrylic) on the sensor node: a colour-free scale-energy descriptor
computed at the native sensor resolution, a threshold calibrated in each acquisition session, a sequential rule
that stops the acquisition and refers undecided items to another check, and an uplink that carries only a
decision record of about one hundred bytes. The experiments compare this node placement with fog and cloud
placements on the same frames.

## Layout

```
data/index.csv        1036 frames of 44 fabric articles (path inside ATFID, article, piece, campaign, time stamp, labels)
data/sessions.csv     acquisition intervals of the photographic sessions
runs/<model>/         out-of-fold fibre scores of the three models, seeds 0-2 (pred_seed<s>.csv)
src/                  code (see below)
```

Models: `energy_hr` (node, scale-energy descriptor), `n_bag_hr` (fog, colour-free CNN on lossless crops),
`rgb_global` (cloud, colour CNN on 640 x 480 JPEG frames).

## Data

The frames come from the Annotated Textile Fabric Image Dataset (ATFID), version 3, on Kaggle:
https://www.kaggle.com/datasets/olyarnncnn/annotated-textile-fabric-image-dataset. Download it and set
`ATFID_ROOT` to the folder that contains `FabricsCompositionDataset`. 963 frames of 42 articles have a dominant
fibre of the binary task.

## Installation

Python 3.12; `pip install -r requirements.txt` (CPU only).

## Reproducing the results

The analyses of Sections 5.2 and 5.3 need only the shipped out-of-fold scores in `runs/` and reproduce the
reported numbers exactly:

```
cd src
python e2_sequential.py
python e2b_selective.py
python e2c_capture_order.py
python e2d_matched_budget.py
python e2e_campaign_baseline.py
python e2f_nested_calibration.py
python summary.py
```

The image experiments (Sections 5.1 and 5.4) need the images and trained weights:

```
python prep.py                       # frame cache in cache/ (about 1.6 GB)
python train_cv.py energy_hr --iters 400 --scale_aug 0.9,1.1 --camp_sampling --seed 0   # and seeds 1, 2
python train_cv.py n_bag_hr  --iters 600 --scale_aug 0.9,1.1 --camp_sampling --seed 0
python train_cv.py rgb_global --iters 400 --seed 0
python e1_uplink.py
python e1b_same_descriptor.py
python e3_cost.py
python e3b_png.py
python e3c_node_numpy.py
python summary.py
```

Training overwrites the files in `runs/`. The cache used for the paper stored the colour-free input in a different
int8 layout, so retrained scores can differ slightly from the shipped ones. Timings were measured on an Intel Core
i5-10210U (15 W), one thread unless stated otherwise. Output folders can be changed with `CACHE_DIR`, `RUNS_DIR`
and `RESULTS_DIR`.

| Script | What it does | Paper |
|---|---|---|
| `prep.py` | frame cache: 640 x 480 RGB and colour-free input at native resolution | 3.2 |
| `models.py`, `train_cv.py` | the three models, article-disjoint five-fold validation | 4 |
| `node.py` | node path with NumPy and OpenCV only | 3.2, 5.4 |
| `e1_uplink.py` | JPEG quality and reduced resolution against the decisions of each model | 5.1 |
| `e1b_same_descriptor.py` | the node descriptor in the node, fog and cloud placements | 5.4 |
| `e2_sequential.py` | session calibration, fixed protocol, stopping rule, referral to the fog | 5.2, 5.3 |
| `e2b_selective.py` | accepted-item accuracy against coverage for each placement | 5.3 |
| `e2c_capture_order.py` | stopping rule in the order of capture | 5.2 |
| `e2d_matched_budget.py` | stopping rule against a fixed protocol with the same mean number of frames | 5.2 |
| `e2e_campaign_baseline.py` | campaign-only baseline | 5.1 |
| `e2f_nested_calibration.py` | strictly nested calibration | 4 |
| `e3_cost.py`, `e3b_png.py`, `e3c_node_numpy.py` | time, memory and traffic of the placements | 5.4 |
| `summary.py` | all reported numbers with 95% article-bootstrap intervals in `results/summary.json` | 5 |

## Licence

Code: MIT (see LICENSE). The images are subject to the licence of the ATFID dataset.
