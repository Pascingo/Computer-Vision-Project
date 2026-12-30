# Detecting Existing Solar Installations on Rooftops Using Satellite Imagery

**Authors:** Pascal Ingold, Timon Reichmuth
Computer Vision module project, HSLU

---

## 1. Topic Description

### Project Idea
In this project we want to build a tool that analyses satellite / aerial imagery and determines, for
roofs across all of Switzerland, whether a solar installation is already present or not. The results
are linked to and cross-checked with the roof data from sonnendach.ch.

### Objectives
- Build a tool that can be applied to roofs throughout Switzerland using satellite / aerial imagery.
- Determine for each roof whether solar panels are installed.
- Link the results to the individual roof areas listed on sonnendach.ch.
- Validate the tool in two control municipalities and discuss its limitations.

### Scope and Control Municipalities
The tool is designed for the whole of Switzerland. To check the correctness of its results, two
municipalities serve as control municipalities: Uznach (Canton of St. Gallen) and Pully (Canton
of Vaud). In these two municipalities, the tool's output is verified in detail against
sonnendach.ch and the imagery, giving an assessment of how reliable the tool is.

### Data Sources
- Satellite / aerial imagery covering Switzerland (e.g. high-resolution orthophotos).
- sonnendach.ch: roof geometries and solar suitability per roof surface.
- Optionally, additional reference data for validation in the control municipalities.

### Expected Outcome
The expected result is a tool that shows, for any area in Switzerland, which roofs already carry
a solar installation and which suitable roofs are still unused. The validation in Uznach and Pully
provides an assessment of the tool's reliability. Together, this allows an estimate of the
untapped rooftop solar potential in Switzerland.

---

## 2. Our Approach in Short

| Question | Our choice | Why |
| --- | --- | --- |
| What does the model predict? | **One roof surface → PV yes / no** (image classification) | The objective is "does this roof have PV?". A classification per roof surface can be linked directly to sonnendach.ch (`DF_UID`). Pixel-wise segmentation would need hand-drawn masks. |
| Which model? | **ResNet18**, pretrained on ImageNet (torchvision) | Small enough to train on a laptop, well documented, easy to explain. We only have 1,565 training images, too few to train a network from scratch. |
| What do we train ourselves? | **Partial weights** (notebooks 06 / 07) | We compare training only the last layer, the last block and all layers. |
| What do we change in the network? | **Pooling, input resolution, roof mask as 4th input channel** (notebooks 08–11) | One change at a time, so we can explain the effect of each change. |
| Final model | Roof with surroundings + **mask as 4th channel**, 320 × 320 pixels, average pooling | Chosen on the validation data (notebook 11). |
| Which images? | **SWISSIMAGE 10 cm** (swisstopo) | Highest free resolution in Switzerland. Even small PV plants are visible. |
| Where do the labels come from? | **We label ourselves**, one image per roof surface | The BFE register is not reliable enough on roof level (notebook 04). We checked our labels with double labeling (notebook 13). |
| Training data | **Rapperswil-Jona** (SG) and **Lutry** (VD) | Neighbours of the control municipalities with the same flight year, so the images look alike. |
| Test data | **Uznach** and **Pully** | The control municipalities from the project description. Never used for training. |
| Framework | **Plain PyTorch** (no Keras) | Keras 3 with the PyTorch backend was tested (notebook 05). Plain PyTorch was fast on the Apple GPU in both of our runs, Keras only in one of them. Keras also has no pretrained ResNet18. |
| Compute | Everything **local** (Apple M4 Pro, PyTorch with MPS) | No cluster access, so the project is scaled down where needed. |

---

## 3. Notebooks

Every notebook has the same structure: **1. Goal, 2. Inputs / Outputs, 3. Analysis** (outputs are followed by an
*Observation* with our comment), **4. Conclusion & Open Points**. Notebooks are run from top to bottom and
committed together with their outputs.

| Part | Notebooks |
| --- | --- |
| Data | 00 Setup, 01 Data Acquisition, 02 Data Exploration, 03 Roof Crops, 04 Labeling |
| Framework and first model | 05 Keras Spike, 06 Stage A, 07 Stages B and C |
| Changes to the network | 08 Pooling, 09 Resolution, 10 Roof Mask, 11 Combination |
| Evaluation | 12 Test, 13 Double Labeling, 14 Grad-CAM |
| Application | 15 sonnendach.ch |

### 00 – Setup
**What:** Checks Python and package versions, the GPU (Apple MPS), the config and the folder structure.
**Why:** Everything runs locally, so we make sure that the environment works before we start.

### 01 – Data Acquisition
**What:** Downloads all raw data automatically: municipality boundaries (swissBOUNDARIES3D), roof surfaces from
sonnendach.ch, the BFE register of electricity production plants and the SWISSIMAGE tiles of Uznach (2025) and Pully (2023).
Cuts roofs and register entries to the two control municipalities.
**Why / decisions:**
- Only tiles that contain roofs are downloaded (Pully reaches far into Lake Geneva).
- The BFE register is used as **CSV**, because the GeoPackage version is cut off at 100'000 rows.

### 02 – Data Exploration
**What:** Looks at roof surfaces (size, suitability class), the register (year of commissioning) and links both via the
federal building ID (EGID). Shows single buildings on the aerial image.
**Why:** To check whether the project is feasible and how good the register is as a reference.
**Findings:**
- PV plants are clearly visible at 10 cm resolution, also small ones.
- The register is **not a reliable ground truth**: in Pully 110 of 310 plants were built after the flight year,
  20–30 % of the register EGIDs are not found in sonnendach, and sometimes the EGID points to the wrong building.
- → We need our own labels.

### 03 – Roof Crops
**What:** Downloads the data of the training municipalities Rapperswil-Jona and Lutry. Cuts out one image per roof
surface (everything outside the roof polygon is black) and saves a sample as PNG:
500 + 500 per training municipality, 200 + 200 per control municipality.
**Why / decisions:**
- The model should only see the one roof surface it has to classify (we change this in notebook 10).
- Roofs at tile borders are read from up to 4 tiles and combined.
- Only roof surfaces ≥ 10 m² (smaller ones are too small for PV).
- A random sample would contain only few PV roofs, so half of the sample comes from buildings with a PV plant in the register
  ("register pool"), the other half from buildings without ("other pool"). Which pool an image comes from is not visible while labeling.

### 04 – Labeling and Data Split
**What:** A small labeling tool in the notebook: it shows one image after the other, you type `1` (PV), `0` (no PV),
`2` (unclear) or `q` (stop). Every answer is saved right away to `data/labels/labels_<municipality>.csv`.
Afterwards the labels are split into train / validation / test.
**Why / decisions:**
- Label rule: `1` as soon as modules are visible on *this* roof surface. `2` for solar thermal or when unsure.
  `0` if only the neighbour roof has modules.
- Split: Rapperswil-Jona + Lutry → train / val (80 / 20, stratified). Uznach + Pully → test. Label `2` is dropped.
- Part of the labels was shifted by one image (all of Uznach, Rapperswil-Jona from about row 552). We noticed it with the first model
  and correct it in the notebook. The CSV files `labels_<municipality>.csv` still contain the original order.

**Result:** All 2'800 images are labeled:

| Municipality | PV | no PV | unclear |
| --- | --- | --- | --- |
| Rapperswil-Jona | 110 | 874 | 16 |
| Lutry | 165 | 808 | 27 |
| Uznach | 42 | 355 | 3 |
| Pully | 56 | 342 | 2 |

Split: 1,565 train, 392 validation and 795 test images.

**Finding:** Even though half of the images come from buildings with PV in the register, only ~13 % of the roof
surfaces really show PV. A building usually has several roof surfaces and PV is only on some of them.
→ The classes are **imbalanced** (about 1 PV : 6 no PV), which we have to handle in training.

### 05 – Keras Spike
**What:** Short experiment before we build the model: can we use **Keras 3 with the PyTorch backend** instead of plain PyTorch?
The notebook loads EfficientNetB0 (Keras has no pretrained ResNet18), trains a small head on a frozen base network
and times Keras vs. plain PyTorch on MPS and CPU.
**Result:** Time for one training step with 8 images (same versions and same code in both runs):

| Variant | Run 1 | Run 2 |
| --- | --- | --- |
| PyTorch, MPS | 0.02 s | 0.03 s |
| PyTorch, CPU | 0.73 s | 1.32 s |
| Keras, CPU | 0.79 s | 1.29 s |
| Keras, MPS | **71.08 s** | **0.10 s** |

Run 1 was a kernel that had been running for hours, run 2 was a fresh kernel. Most likely the state of the kernel and
the GPU memory was the problem, not Keras itself (not proven).
**Decision:** We stay with plain PyTorch and ResNet18. PyTorch on MPS was fast in both runs, Keras was about 3× slower even
in the good run. That's why Keras is not in `requirements.txt` (to rerun this notebook: `pip install keras`).

### 06 – Model and Stage A
**What:** A PyTorch `Dataset` loads the labeled crops: padded with black to a square, resized to 224 × 224, ImageNet normalisation.
Training images are augmented (flips, rotations up to 90°, brightness). ResNet18 gets a new last layer for 2 classes.
**Stage A:** the whole network is frozen, only the new last layer is trained (1,026 weights, Adam, learning rate 0.001,
20 epochs). The epoch with the lowest validation loss is kept.
**Why / decisions:**
- Padding instead of stretching, because long roofs keep their shape. We test this assumption in notebook 09.
- No contrast change in the augmentation: it would turn the black background grey.
- Weighted loss: a mistake on a PV image counts about 6 times more, because only ~14 % of the training images show PV.
- The model stays in `eval()` mode during training, so the BatchNorm statistics of the frozen network don't change.

**Result:** see table in notebook 07.

### 07 – Stages B and C (training more weights)
**What:** **Stage B:** starting from stage A, also `layer4` is trained (8.4 M weights, learning rate 0.0001, 15 epochs).
**Stage C:** starting from the best epoch of B, all layers are trained (11.2 M weights, learning rate 0.00001, 15 epochs).
**Result (validation data, 392 images, 55 with PV, one run per stage):**

| Stage | Trained weights | PV found | False alarms | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| A | 1,026 | 48 | 29 | 0.623 | 0.873 | 0.727 |
| **B** | 8.4 M | 47 | **13** | **0.783** | 0.855 | **0.817** |
| C | 11.2 M | **51** | 27 | 0.654 | **0.927** | 0.767 |

**Decision:** Stage B has the best F1 and the fewest mistakes. We use the recipe "stage A, then stage B" for all following experiments.

### 08 – Experiment 1: Pooling
**What:** ResNet18 takes the average over all positions of the last feature map. We compare **average**, **max** and **both** together.
**Why:** A small PV installation covers only a few positions, so its signal could be diluted by the average.
**How:** From here on, every variant is trained with **3 different seeds** and we report mean and standard deviation,
because the results change from run to run. We compare AUC and PR-AUC, which don't depend on the threshold, and F1.
**Result:** The effect is small. Max pooling is slightly better than average pooling (PR-AUC 0.933 vs. 0.928), using both
together doesn't help. We keep average pooling as our baseline.

### 09 – Experiment 2: Input and Resolution
**What:** We compare **stretching** with **padding** at 224 pixels, and padding with **160, 224 and 320** pixels.
**Why:** Stretching distorts the modules, padding makes long roofs small. The input size decides how many pixels a module covers.
**Result:** 320 pixels is the best input size (PR-AUC 0.939 vs. 0.928 for the baseline). Surprisingly, stretching has a better
AUC and PR-AUC than padding at 224 pixels, but a lower F1.

### 10 – Experiment 3: Roof Mask as 4th Input Channel
**What:** New images where the surroundings of the roof are visible, plus a **mask** that marks our roof surface.
The first layer `conv1` is changed from 3 to 4 input channels. The pretrained weights for red, green and blue are copied,
the weights for the mask start at 0. We compare three variants: masked roof (as before), surroundings without mask,
surroundings with mask.
**Why:** With surroundings, PV on a neighbouring roof is visible too. The mask tells the network which roof is meant,
which matches our label rule from notebook 04.
**Result:** Without the mask, the PR-AUC falls from 0.928 to 0.898. With the mask it goes back up to 0.924. Compared to the
baseline, the AUC is better (0.986 vs. 0.975), but the PR-AUC and F1 are slightly lower.

### 11 – Combining the Best Variants
**What:** Starting from "surroundings + mask", we add 320 × 320 pixels and then max pooling, step by step.
**Why:** To see if the improvements add up, and to choose the final model on the validation data.
**Decision:** Final model = surroundings + mask, 320 × 320 pixels, average pooling. Max pooling brought no clear improvement,
so we take the simpler network.
**Result:** The mask and 320 pixels work well together: the PR-AUC rises to 0.955 (baseline 0.928) and the F1 to 0.860
(baseline 0.838).

### 12 – Test in Uznach and Pully
**What:** The final model (3 seeds) is tested on the two control municipalities, together and separately (east vs. west).
One threshold for all seeds (0.60) is chosen on the validation data before looking at the test data.
**Why / decisions:** Our test sample contains more PV than reality, because half of it comes from the register pool.
Every test roof gets a weight (size of its pool / number of roofs drawn from it), so we can estimate precision and recall
for all roofs of the municipality.
**Result:** The model finds 87 % of the PV roofs in our test sample, and 70 % of its PV predictions are correct (F1 0.779).
In Uznach it finds more PV roofs, in Pully it has fewer false alarms. Corrected for the real PV share, the precision is about
0.62 in Uznach and 0.52 in Pully.

### 13 – Double Labeling
**What:** Each of us labeled images of the other a second time, without seeing the first label:
100 random roofs and 40 roofs where the final model was wrong. We calculate the agreement and Cohen's kappa.
**Why:** All results depend on our own labels, so we have to know how reliable they are.
We did not change the test labels afterwards, because we only checked the errors of the model.
**Result:** We agree on 96 % of the random roofs (Cohen's kappa 0.92). For 10 of the 35 model errors with a clear second label,
the second label agrees with the model, so some of these errors could be wrong labels.

### 14 – Grad-CAM
**What:** Heatmaps show which parts of the image are important for the decision "PV". We also measure
which share of the heat is on the marked roof, for hits, false alarms and missed roofs.
**Why:** To check if the network really looks at the modules and to understand the false alarms.
**Result:** For correct hits, 72 % of the heat is on the marked roof, for false alarms only 54 %. The network looks at the
modules, but it is sometimes confused by PV on neighbouring roofs.

### 15 – Linking to sonnendach.ch
**What:** The final model runs on **all** 15,006 roof surfaces ≥ 10 m² of Uznach and Pully. The predictions are linked to the
suitability class and the possible electricity production from sonnendach.ch. A map shows which roofs have PV
and which suitable roofs (class 4–5) are still free.
**Why:** This is the goal of the project: finding suitable roofs that are not used yet.
**Result:** 1,540 of 1,791 suitable roofs in Uznach and 4,418 of 4,792 in Pully are still free according to the model.
They could produce about 105 GWh per year.

---

## 4. Results

> Our final model finds 87 % of the PV roofs in two municipalities it has never seen (F1 0.779, AUC 0.976), but about 30 % of its
> PV predictions in the test sample are wrong. According to the model, about 75 % of the solar potential on suitable roofs in Uznach
> and 87 % in Pully is still unused, together about 105 GWh per year. This is a rough estimate: it is good enough for an overview
> of a municipality, but single roofs should be checked by eye.

### Effect of the network changes (validation data, mean ± standard deviation over 3 seeds)

| Variant | AUC | PR-AUC | F1 (threshold 0.5) | Notebook |
| --- | --- | --- | --- | --- |
| Baseline (masked roof, 224, average pooling) | 0.975 ± 0.001 | 0.928 ± 0.005 | 0.838 ± 0.048 | 08 |
| Max pooling | 0.981 ± 0.006 | 0.933 ± 0.004 | 0.851 ± 0.012 | 08 |
| Average + max pooling | 0.980 ± 0.003 | 0.924 ± 0.007 | 0.814 ± 0.037 | 08 |
| Stretched, 224 | 0.983 ± 0.002 | 0.937 ± 0.010 | 0.813 ± 0.029 | 09 |
| Padded, 160 | 0.978 ± 0.001 | 0.930 ± 0.012 | 0.814 ± 0.047 | 09 |
| Padded, 320 | 0.984 ± 0.003 | 0.939 ± 0.002 | 0.862 ± 0.010 | 09 |
| Surroundings without mask, 224 | 0.983 ± 0.001 | 0.898 ± 0.007 | 0.820 ± 0.034 | 10 |
| Surroundings + mask, 224 | 0.986 ± 0.001 | 0.924 ± 0.003 | 0.824 ± 0.020 | 10 |
| **Surroundings + mask, 320 (final model)** | 0.992 ± 0.001 | 0.955 ± 0.005 | 0.860 ± 0.019 | 11 |
| Surroundings + mask, 320, max pooling | 0.993 ± 0.001 | 0.955 ± 0.004 | 0.872 ± 0.015 | 11 |

- **Pooling:** has only a small effect. Max pooling is slightly better, but the difference could be chance.
- **Input size:** 320 pixels is better than 224, probably because the modules cover more pixels.
- **Stretching:** gives a better AUC and PR-AUC than padding at 224 pixels, but a lower F1.
- **Surroundings:** without a mask, the PR-AUC gets worse, probably because the network also reacts to PV on neighbouring roofs.
- **Mask:** tells the network which roof is meant and corrects most of this drop.
- **Combination:** mask and 320 pixels together have a clearly better AUC and PR-AUC than each change alone. The F1 is about the
  same as with 320 pixels alone. Max pooling on top brings no clear improvement.

The validation data has only 55 PV roofs and we used 3 seeds, so small differences are not reliable.

### Test in the control municipalities (mean ± standard deviation over 3 seeds)

| Municipality | AUC | PR-AUC | Precision | Recall | F1 | Precision (real PV share) | Recall (real PV share) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Uznach | 0.987 ± 0.001 | 0.919 ± 0.002 | 0.632 ± 0.034 | 0.944 ± 0.027 | 0.756 ± 0.017 | 0.618 ± 0.039 | 0.924 ± 0.022 |
| Pully | 0.971 ± 0.003 | 0.881 ± 0.005 | 0.780 ± 0.013 | 0.821 ± 0.000 | 0.800 ± 0.007 | 0.520 ± 0.053 | 0.547 ± 0.065 |
| Both | 0.976 ± 0.002 | 0.883 ± 0.003 | 0.703 ± 0.026 | 0.874 ± 0.012 | 0.779 ± 0.012 | – | – |

### Reliability of our labels

| Agreement | Cohen's kappa |
| --- | --- |
| 96 % (93 of 97 random roofs) | 0.92 |

### Untapped potential (suitability class 4–5)

| Municipality | Suitable roofs | Without PV (model) | Free potential (GWh / year) |
| --- | --- | --- | --- |
| Uznach | 1,791 | 1,540 | 32.0 |
| Pully | 4,792 | 4,418 | 73.3 |

---

## 5. Limitations

- **Data split:** we split training and validation by roof surface, not by building. 109 of the 392 validation roofs belong to a building
  that is also in the training data, so the validation results may be too optimistic. The test results are not affected.
- **Label quality:** we labeled the images ourselves, and small or dark roofs were hard to judge. We agree on 96 % of the random roofs,
  but much less often on the roofs where the model was wrong.
- **Small test sample:** the test data has only 98 PV roofs. The corrected values for Pully are very uncertain: only 5 PV roofs come
  from the "other" pool, and each of them counts for about 44 roofs.
- **Typical errors of the model:** false alarms often come from PV on a neighbouring roof, roof windows or dark roofs with regular lines.
  Missed roofs often have only a few modules.
- **Age of the aerial images:** the images are from 2025 (Uznach) and 2023 (Pully). Newer PV plants are missing, so some roofs that look free
  already have PV today.
- **Estimated potential:** the model finds more PV than we estimated from our labels (Uznach 9.8 % vs. 7.2 %, Pully 5.7 % vs. 3.9 %).
  A roof with only a few modules counts as completely used, and the possible production assumes that the whole roof surface is used.
- **Transfer to the rest of Switzerland:** we only trained and tested in four municipalities. Other regions, for example mountain villages
  or big cities, can look different, so the model should be tested there first.
- **Reproducibility:** we ran the notebooks on two computers with different versions of the BFE register, which is updated regularly.
  The number of PV plants therefore differs (e.g. Rapperswil-Jona 706 vs. 723, Lutry 449 vs. 458; the notebooks show the newer version).
  This does not affect the model: the selected roofs and our labels are stored in git, so both computers used the same images.
  The test predictions were identical, and only the values corrected for the real PV share changed slightly (by less than 0.001).
  The only difference in training was in notebook 09, for the stretched images (PR-AUC 0.944 instead of 0.937). We don't know the
  reason. The final model uses padding and is not affected.
---

## 6. Repository Structure

```
├── config.yaml              # paths, municipalities, seed
├── requirements.txt         # Python packages
├── data/
│   ├── raw/                 # downloaded raw data (not in git, ~12 GB)
│   ├── interim/             # roofs and register cut to the municipalities (not in git)
│   ├── processed/           # not in git
│   │   ├── crops/           # roof images, black outside the roof (notebook 03)
│   │   ├── crops_context/   # roof images with surroundings (notebook 10)
│   │   └── masks/           # roof masks (notebook 10)
│   └── labels/              # our labels, splits and double labels as CSV (in git)
├── notebooks/               # 00–15, see above
├── src/                     # small shared helpers (config)
└── results/
    ├── metrics/             # results of all experiments as CSV (in git)
    └── models/              # trained models (not in git, about 45 MB each)
```

Raw data, images and models are not in git because of their size. They are created again by the notebooks:
raw data in 01 and 03, images in 03 and 10, the final models in 11.

## 7. Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name solar-ch --display-name "Python 3 (solar-ch)"
```

Then open the notebooks with the kernel **Python 3 (solar-ch)** and run them in order.

- Notebook 01 downloads about 8 GB, notebook 03 about 3.5 GB more (use WLAN, not a mobile hotspot).
- Notebooks 08 to 11 train 6 to 9 models each and take about 30 to 60 minutes per notebook on an Apple M4 Pro.
- The training notebooks use the Apple GPU (`device = "mps"`). On other computers, change it to `"cuda"` or `"cpu"`.
- Training again gives similar, but not always exactly the same numbers.

## 8. Conventions

- **Simple code:** the code is kept at a basic level, so that it is easy to read, debug and review.
  No complex helper classes, no heavy error handling, simple relative paths (`../data/...`).
- **AI assistance:** We used AI assistance (Claude) for getting the raw data (notebook 01) and for developing, testing and
  debugging code and texts in the later notebooks. We ran all notebooks ourselves, labeled all images by hand
  and made the project decisions ourselves.
- **Seeds:** 42 for sampling and splitting the data. Experiments from notebook 08 on use the seeds 42, 1 and 2.
- **Coordinate system:** Swiss **LV95 (EPSG:2056)** for all geodata.

## 9. Data Sources

| Dataset | Provider | Use |
| --- | --- | --- |
| [SWISSIMAGE 10 cm](https://www.swisstopo.admin.ch/de/orthobilder-swissimage-10-cm) | swisstopo | Aerial images |
| [Solar suitability of roofs (sonnendach.ch)](https://opendata.swiss/de/dataset/eignung-von-hausdachern-fur-die-nutzung-von-sonnenenergie) | BFE | Roof surfaces, suitability class, possible electricity production, building ID |
| [Electricity production plants](https://opendata.swiss/de/dataset/elektrizitatsproduktionsanlagen) | BFE | Reference data (PV plants with building ID) |
| [swissBOUNDARIES3D](https://www.swisstopo.admin.ch/de/landschaftsmodell-swissboundaries3d) | swisstopo | Municipality boundaries |