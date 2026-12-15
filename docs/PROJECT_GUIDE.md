# Flood Analyzer: Complete Project Guide

**Authors:** Nabiha Iftikhar (542689), Rohama Nazir (556025)
**Course:** Artificial Intelligence (course project)
**Earlier name:** ImpactAtlas (the proposal still uses this name; the project is now called **Flood Analyzer**)
**Guide written:** 15 December 2026

This guide is meant for whoever builds the presentation. It explains what the project is, why it exists, how every part works, which AI concepts are used and where, what the results are, what the honest limitations are, and what questions to expect. Section 19 is a suggested slide outline, and section 18 is a list of likely viva questions with answers.

---

## Contents

1. [The project in one minute](#1-the-project-in-one-minute)
2. [Problem and purpose](#2-problem-and-purpose)
3. [What the app does (features)](#3-what-the-app-does-features)
4. [Tech stack](#4-tech-stack)
5. [Architecture and data flow](#5-architecture-and-data-flow)
6. [Data sources](#6-data-sources)
7. [AI concepts used, and where](#7-ai-concepts-used-and-where)
8. [Model training, evaluation and results](#8-model-training-evaluation-and-results) (the most important section for the professor)
9. [The case-study pipeline (pre-computed areas)](#9-the-case-study-pipeline-pre-computed-areas)
10. [The live pipeline (any area on Earth)](#10-the-live-pipeline-any-area-on-earth)
11. [Risk zones, safer areas, priority zones and routing](#11-risk-zones-safer-areas-priority-zones-and-routing)
12. [The dashboard, page by page](#12-the-dashboard-page-by-page)
13. [The 3D globe component](#13-the-3d-globe-component)
14. [Visual design](#14-visual-design)
15. [The upload tab](#15-the-upload-tab)
16. [File-by-file code map](#16-file-by-file-code-map)
17. [How to run it](#17-how-to-run-it)
18. [Limitations and likely viva questions](#18-limitations-and-likely-viva-questions)
19. [Suggested presentation outline](#19-suggested-presentation-outline)
20. [Glossary](#20-glossary)
21. [Testing and what was verified](#21-testing-and-what-was-verified)

---

## 1. The project in one minute

Flood Analyzer is a web dashboard (built with Streamlit) that turns satellite images into flood information a responder could act on.

You spin a 3D globe, zoom to any place on Earth, draw a box, and press **Analyse this area**. The app then:

1. Looks at the last 1 to 8 years of Sentinel-1 radar passes over that box.
2. Works out **when the area was last flooded**, using a statistical comparison against what that spot normally looks like.
3. Downloads the satellite images for the flood date and uses **U-Net deep-learning models** to map exactly which pixels are flood water.
4. Measures the **area in km²**, the **cropland and built-up land** affected, and the **estimated number of people** in the water.
5. Draws **risk zones** (high, moderate, lower exposure), picks **safer areas** on high ground away from water, ranks **priority zones** by how many people need help first, and plots an **A\* evacuation route** from any clicked point to the nearest safe area.

Four **case studies** from the 2022 Sindh (Pakistan) monsoon floods are included as pre-computed demos, so the app always has something to show even without internet.

In one sentence for the title slide: *"Pick any place on Earth, find out when it last flooded, see who was affected, and where to go."*

---

## 2. Problem and purpose

**Problem.** After a flood, responders need to know how much land is under water and where, quickly. Drawing flood maps by hand from satellite images is slow, subjective and hard to scale to large regions. Two additional difficulties:

- **Optical satellites (Sentinel-2)** give clear pictures, but clouds block them, and floods usually come with heavy cloud.
- **Radar satellites (Sentinel-1)** see through cloud, day and night, but radar images are hard to read by eye (water looks dark, but so do smooth dry surfaces and shadows).

**Purpose.** Build a system that takes satellite imagery, uses AI to label flooded pixels, converts that into measured area and affected people, and presents it with confidence estimates and actionable outputs (where is safe, how to get there).

**Original objectives (from the proposal) and what was delivered:**

| Proposal objective | Status |
|---|---|
| Train a deep-learning model that maps flood water from radar and optical | Done: U-Net with ResNet34 encoder, three variants (radar, optical, fused) |
| Test whether it beats a thresholding baseline and which input works best | Done: Otsu and NDWI baselines compared with all three U-Nets (section 8) |
| Measure affected area in km², overall and per region | Done: pixel count x pixel area, per connected region |
| Estimate confidence and check it is reliable | Done: entropy, temperature scaling, reliability diagram |
| Interactive dashboard demonstrated on the 2022 Sindh floods | Done, and extended into a live tool for any area |
| Classical AI: graph search and a Bayesian model | Done: connected-region search, Bayesian fusion, A\* routing |

**Scope decisions.** Flood-water mapping only. Wildfire analysis, building-damage grading and crop-damage estimation are future work. A "water-rise scenario" feature was deliberately dropped; the before/after slider and the downloadable area report were kept.

---

## 3. What the app does (features)

The app has three top-level pages, chosen with a segmented control under the header.

### 3.1 Case studies
Four cards for areas hit by the 2022 Sindh floods: **Dadu and Manchar Lake**, **Mehar and Khairpur Nathan Shah**, **Larkana**, **Khairpur**. Each has an **Open dashboard** button. These use pre-computed results stored in `app_data/areas/`, so they open instantly.

### 3.2 Analyse a region (the live tool)
- **3D globe** (MapLibre GL JS with globe projection and an atmosphere). It auto-spins until touched. Drag to rotate, scroll to zoom.
- **Search box** (Open-Meteo geocoding) to fly to a place by name.
- **Box size chips**: 5, 10, 15, 20 km at 10 m resolution; 40 km at 20 m; 80 km at 40 m. Bigger boxes give a wider net for finding floods but coarser maps.
- **Analyse this area** button, enabled once you have zoomed in far enough (zoom 5 or more).
- **Search back** slider: 1, 2, 3, 5 or 8 years.
- **High sensitivity** toggle (on by default): catches smaller floods; may flag more weak events.
- **Fast mode** toggle (on by default): a quicker analysis (see 10.6).
- **Earlier analyses**: cards for results already computed on this machine, which reopen instantly.
- Case-study pins also appear on the globe and open the matching dashboard.

### 3.3 Upload images
The user can upload their own Sentinel-1 / Sentinel-2 GeoTIFFs (optionally an earlier radar image for change detection, and a ground-truth label to score accuracy). The trained model returns the water map, km², regions, confidence, an uncertainty image, and downloads (CSV and GeoTIFF mask).

### 3.4 The dashboard (opens for a case study or a live result)

**Header block:** an "event card" stating when the last flood happened (first seen, peak, end or ongoing, number of radar passes, confidence rating, "Long-lasting: maybe seasonal" warning for 8+ passes).

**Controls:**
- Method: **Radar U-Net** or **Bayesian fusion**.
- Toggles: **Safer areas**, **Route to safety**, **Priority zones**, **Boat** (route may cross water).
- **Risk settings** popover with five sliders (section 11).

**Map (3D globe, results mode):**
- Layers you can switch: risk zones, water before flood, new flood water, safer areas, radar, uncertainty.
- Choosing "Safer areas" highlights green patches and numbered markers.
- Choosing "Route to safety" draws an animated glowing dashed route from the start point to the nearest safe area. **Click anywhere on the map** to move the start point; the route recomputes.
- "Priority zones" draws numbered markers for the blocks where the most people need help.
- Basemap toggle (satellite or dark), spin toggle, popups on markers.

**Side panel:** six KPI cards (flood area, regions, cropland affected, built-up affected, people in flood, people in high-risk zones), start-point card, route card (distance, cost, flooded cells crossed), and **Compare with Dijkstra**.

**Tabs:** Flood timeline (live only), Impact, Safer areas, Priority zones, Before and after (draggable slider), Compare areas (case studies), Model and method (test results and limitations).

**Report download:** a self-contained HTML report with the map, the facts, tables, and a limitations list (open it in a browser and print to PDF).

---

## 4. Tech stack

| Layer | Technology | Why it is used |
|---|---|---|
| Language | Python 3.14 (venv `venv314`) | Everything except the globe page |
| Web app | **Streamlit** | Fast dashboards in pure Python |
| Deep learning | **PyTorch**, **segmentation-models-pytorch** (smp) | U-Net with pretrained ResNet34 encoder |
| Satellite data access | **Google Earth Engine** (`earthengine-api`) | Streams Sentinel, DEM, land cover and population without downloading huge files |
| Raster I/O | **rasterio** | Reads and writes GeoTIFFs in the upload tab |
| Numerics and image processing | **NumPy**, **SciPy** (`ndimage`), **Pillow**, **pandas** | Arrays, labelling, distance transforms, tables, overlay PNGs |
| Charts | **Plotly** | Timeline and bar charts |
| 3D globe and maps | **MapLibre GL JS 6.22** (vendored in `globe/`), custom Streamlit component | Globe projection, image overlays, markers, animated route |
| Basemaps | Esri World Imagery (+ labels), CARTO dark | Satellite and dark map tiles |
| Place search | Open-Meteo geocoding API | Search by name, no API key |
| Styling | Custom CSS in `theme.py`, Nunito font, animated SVG waves | The blue/grey "paper-cut waves" look |
| Training | Google Colab (free GPU), Google Drive | Model training happens off-machine |
| Code hosting | Git and GitHub | Version control and sharing |

**Datasets used:** Sen1Floods11 (training), Sentinel-1 GRD, Sentinel-2 L1C harmonised, Cloud Score+, Copernicus DEM GLO-30, ESA WorldCover v200, WorldPop 100 m.

**Pip requirement files**
- `requirements.txt`: streamlit, plotly, pandas, numpy, scipy, pillow (the dashboard and case studies).
- `requirements-live.txt`: earthengine-api, torch, segmentation-models-pytorch, rasterio (live analysis).
- `requirements-upload.txt`: torch, segmentation-models-pytorch, rasterio (upload tab only).

---

## 5. Architecture and data flow

```
                     +----------------------------+
                     |   Streamlit app_final.py   |
                     |  pages: Case studies |     |
                     |  Analyse a region | Upload |
                     +--+-----------+-----------+-+
                        |           |           |
          globe_component.py        |        upload.py
       (MapLibre globe, iframe)     |    (user GeoTIFFs -> U-Net)
                        |           |
                        v           v
                 +-------------- live.py -----------------+
                 | Aoi grid -> EESource (Earth Engine)    |
                 | passes -> timeline -> detect_events    |
                 | download images -> map_flood (U-Nets)  |
                 | save_bundle (grid.npz, meta, regions)  |
                 +----------------------+-----------------+
                                        |
                  same bundle format as the case studies (app_data/areas/*)
                                        |
                                        v
              analysis.py: risk_zones -> safer_sites -> priority_blocks -> astar
              extras.py: hillshade, before/after slider, HTML report
              theme.py: CSS, hero banner, KPI cards, pills
```

**The key design decision:** case studies and live results are saved in the **same "bundle" format**, so all downstream code (risk zones, safer areas, routing, reports, charts) is written once and works for both.

### The bundle format
Each analysed area is a folder containing:

| File | Contents |
|---|---|
| `grid.npz` | float16 arrays on a 512x512 grid: `flood_radar`, `flood_bayes` (flood fraction), `pre` (water before flood), `valid` (data coverage), `uncertainty`, `radar_vh` (radar backscatter), `elev` (elevation), `slope`, `pop` (people per cell) |
| `meta.json` | name, geographic bounds, dates, area totals per method, event details, tracks used, settings |
| `regions.csv` | each connected flood region: method, rank, km², lat, lon |
| `timeline.csv` | (live only) the date-by-date new-water area used to find the flood |

---

## 6. Data sources

| Dataset | Used for | Detail |
|---|---|---|
| **Sen1Floods11** | Training and testing the U-Nets | Public set of Sentinel-1 and Sentinel-2 chips from flood events worldwide with flood-water labels. Whole events held out for testing. |
| **Sentinel-1 GRD** (`COPERNICUS/S1_GRD`) | Radar: finding floods, mapping water | C-band radar, VV and VH polarisations in decibels (dB), 10 m pixels, a pass every 6 to 12 days. Water is smooth, so it reflects the radar away and looks dark. |
| **Sentinel-2 L1C harmonised** (`COPERNICUS/S2_HARMONIZED`) | Optical: 13 spectral bands | Clear water signal, but blocked by cloud |
| **Cloud Score+** (`GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED`) | Deciding which optical pixels are clear | A pixel with score at least 0.6 counts as clear |
| **Copernicus DEM GLO-30** | Elevation and slope | Height above water, steepness, radar-shadow removal |
| **ESA WorldCover v200** | Land cover | Class 40 = cropland, class 50 = built-up |
| **WorldPop 100 m (2020)** | Population | People per 100 m cell, scaled to the analysis pixel |

All of these (except Sen1Floods11, which was used in Colab) are fetched through **Earth Engine** with project ID `floodanalyzer`.

---

## 7. AI concepts used, and where

This is the section to build the "AI content" slides from. Each concept has a plain-language explanation, where it appears in the code, and why it was chosen.

### 7.1 Semantic segmentation with a U-Net (deep learning)
- **What:** Instead of labelling a whole image, segmentation labels **every pixel** (water or not water). A **U-Net** is an encoder-decoder network: the encoder shrinks the image to learn "what is here" and the decoder expands it back to full size to say "where exactly", with skip connections carrying fine detail across.
- **Encoder:** **ResNet34** (`smp.Unet("resnet34", in_channels=..., classes=1)`), a residual network that learns the image features.
- **Three variants**, differing only in input channels:

| Model | Input | Channels |
|---|---|---|
| `unet_radar.pt` | Sentinel-1 (VV, VH) | 2 |
| `unet_optical.pt` | Sentinel-2 (13 bands) | 13 |
| `unet_fused.pt` | Sentinel-1 + Sentinel-2 stacked | 15 |

- **Output:** one logit per pixel, turned into a probability with a sigmoid.
- **Loss:** binary cross-entropy + Dice loss (Dice handles the imbalance, because flood pixels are only about 11 percent of the data). Full training recipe in section 8.
- **Code:** `upload.py` (`load_model`, `predict`) and `live.py` (`map_flood`).

### 7.2 Sliding-window inference with blended tiles
Large images are cut into 512x512 tiles with a stride of 384 pixels (overlapping). Each tile's prediction is multiplied by a ramp weight (edges count less), then all tiles are summed and divided by the total weight. This removes visible seams at tile borders. See `predict()` in `upload.py`.

### 7.3 Sensor fusion
Radar and optical each have blind spots. The fused model receives both. In practice (section 8) the fused model scored best. In the live path, the fused model is used **only where optical pixels are clear** (Cloud Score+ at least 0.6) and where at least 15 percent of the box is clear; elsewhere the radar model is used. This is the main reason the system works under cloud.

### 7.4 Confidence and calibration
- **Entropy as uncertainty:** for each pixel with probability p, `H = -(p log2 p + (1-p) log2(1-p))`. High entropy (p near 0.5) means the model is unsure. This is the "uncertainty" layer on the map.
- **Temperature scaling:** logits are divided by a temperature T before the sigmoid (radar 1.30, optical 1.36, fused 1.28), which softens over-confident predictions. These values are in `models/model_config.json`.
- **Reliability diagram and ECE (expected calibration error):** a reliability diagram plots predicted confidence against actual accuracy. ECE on the test set was 0.0190 before and 0.0252 after scaling. Both are very low, meaning the model was already well calibrated. Be honest about this in the presentation: temperature scaling did not improve ECE on the test data; the model was already reliable.

### 7.5 Bayesian evidence fusion
Bayes' rule in log-odds form lets independent pieces of evidence be **added**. The project uses it in three places.

**(a) Training notebook (two sensors).** Radar and optical model outputs are combined with the class prior:
```
logit(p) = logit(p_radar) + logit(p_optical) - logit(prior)        prior = 0.108
```
This assumes the two sensors are independent given flood or no flood (an approximation; see 8.14).

**(b) Case-study areas (two sensors + terrain).** On top of (a), a terrain likelihood ratio is added using the slope. With assumed likelihoods P(steep | flood) = 0.02 and P(steep | dry) = 0.15, a cell steeper than 5 degrees gets `log(0.02/0.15)` = -2.0 log-odds, and a flatter cell gets `log(0.98/0.85)` = +0.14. The optical term is added only where the pixel is cloud-free (Cloud Score+ at least 0.6). These likelihoods are assumptions, not fitted values; say so.

**(c) Live pipeline.** The model probability (fused model where optical is clear, radar model elsewhere) gets a soft terrain term:
```
posterior_logit = logit(p_best) + terrain_term
terrain_term    = -clip(0.35 * max(0, slope_degrees - 2), 0, 3)
```
Slopes up to 2 degrees change nothing; steeper slopes progressively reduce the probability, capped at 3 log-odds units. Code: `map_flood` in `live.py`.

### 7.6 Connected regions (graph search)
Flooded pixels are grouped into **regions** (connected components). A flood is not one blob but thousands of patches, and tiny patches are noise. Regions smaller than **20 pixels** are removed (`min_region_px` in the model config), and the remainder are ranked by area.
- In the training notebook this was done by **breadth-first search (BFS)** over the pixel grid, matching the proposal. It raised IoU slightly (0.6957 to 0.6966).
- In the live app it uses `scipy.ndimage.label` with 8-connectivity, which is the same idea implemented in compiled code, much faster on millions of pixels. **Mention this when presenting so no one thinks the BFS was dropped.**

### 7.7 A\* search (informed graph search) for evacuation routes
- **Graph:** every grid cell is a node; each connects to its 8 neighbours.
- **Edge cost** = distance between cell centres x a **risk multiplier** of the cell being entered:

| Cell type | Cost multiplier |
|---|---|
| Lower exposure | 1.0 |
| Moderate risk | 1.5 |
| High risk | 3.0 |
| New flood water | 25.0 (only if "Boat" is on; otherwise impassable) |
| Water before flood | impassable |

- **Heuristic:** straight-line distance (km) from each cell to the nearest safe cell, computed with a distance transform. It never overestimates the true cost (every multiplier is at least 1), so it is **admissible** and A\* returns the optimal path.
- **Dijkstra comparison:** with `use_heuristic=False` the heuristic is zero and A\* becomes Dijkstra. The "Compare with Dijkstra" button shows both return the same cost while A\* expands fewer cells, which proves the heuristic is doing useful work.
- **Goal:** the nearest cell of any safer-area patch.
- Code: `astar()` in `analysis.py`.

### 7.8 Robust statistical change detection (finding the flood date)
This is how the live tool answers "when did it last flood?" without any labelled data for the area.

1. For each satellite track (a repeat orbit with the same viewing angle) build the **normal picture**: the per-pixel **median** VH image of all passes.
2. For each pass, mark a pixel as **new water** if all of these hold:
   - VH is below -21 dB (dark enough to be water),
   - the normal VH there was above -18 dB (it is normally land),
   - the pass is at least 3 dB darker than normal,
   - the slope is under 5 degrees (steep slopes cause radar shadow that looks like water).
3. Sum the new-water area for each pass. This gives a **timeline** (area vs date).
4. Per track compute the **median** and a **robust spread** `sigma = 1.4826 x MAD` (MAD = median absolute deviation, a measure not distorted by the floods themselves).
5. A pass is a **seed** when it exceeds `median + max(k x sigma, floor)`. Default k = 4; **High sensitivity** uses k = 3.
6. **Hysteresis:** passes next to a seed that are still clearly raised (above `median + low_k x sigma`) are added to the event, because the water of a big flood is still there at the next pass. This fixed a real miss at Porto Alegre, where a second pass fell just below the main threshold.
7. An event needs at least 2 raised passes or one very strong pass (ratio at least 3), and its peak must be at least `min_ratio` times the seed threshold (1.4 normally, 1.15 in high sensitivity).
8. Passes that cover less than 60 percent of the box are ignored; others are scaled up by their valid fraction.
9. **Confidence rating:** score = min(passes, 3) + (ratio at least 3) + (ratio at least 6). Score 5 or more is High, 4 is Medium, otherwise Low.
10. Events lasting 8 or more passes get a **"Long-lasting: maybe seasonal"** warning (rice paddies, monsoon lakes and snowmelt look like floods to radar).

This is a form of **anomaly detection** (outlier detection against a robust baseline). It is classical statistics, not deep learning, and that is a strength to point out: it needs no training data for the new area.

### 7.9 Distance transforms and terrain reasoning
`scipy.ndimage.distance_transform_edt` computes, for every cell, the distance to the nearest water and which water cell that is. The **height above water** is `elevation - elevation_of_nearest_water`. These two numbers drive the risk zones (section 11).

### 7.10 Baselines (for honest comparison)
- **Otsu thresholding** on radar: picks the threshold that best separates dark from bright pixels.
- **NDWI** on optical: Normalised Difference Water Index, `(green - NIR) / (green + NIR)`, thresholded.
These were required by the proposal to prove the deep model is worth it.

---

## 8. Model training, evaluation and results

This is the core machine-learning part of the project. Everything below comes from the training notebook (`notebooks/1_train_unet_models.ipynb`, run in Google Colab on a free T4 GPU; the notebook still says "ImpactAtlas" in its title because that was the project's first name) and from the files it produced (`model_config.json`, `test_results.csv`, `test_results_per_event.csv`, `reliability.png`, `comparison.png`, `worst_cases.png`). Training history (`history_radar.csv`, `history_optical.csv`, `history_fused.csv`, with loss and validation IoU for every epoch) was saved to the `FloodAnalyzer` folder in Google Drive; take the loss-curve slide from there.

> **Check before presenting:** the hyperparameters below are the settings in the notebook (`CFG`). If either of you changed a number in Colab before running, use your value.

### 8.1 The learning task

- **Task:** binary **semantic segmentation**. For every pixel of a satellite image, predict water (1) or not water (0).
- **Input:** Sentinel-1 radar (2 channels), Sentinel-2 optical (13 channels), or both stacked (15 channels).
- **Output:** a map of flood-water probability per pixel.
- **Why segmentation and not image classification:** the project needs **how many km² and where**, which requires a decision at every pixel.

### 8.2 Dataset: Sen1Floods11, hand-labelled subset

- **Source:** Sen1Floods11 (Bonafilia et al., 2020), downloaded from Google Cloud Storage with `gsutil`: the folders `S1Hand`, `S2Hand` and `LabelHand`.
- **Size:** **446 hand-labelled chips**, each **512 x 512 pixels at 10 m** (about 5 x 5 km), from **11 real flood events** around the world (Bolivia, Ghana, India, Mekong, Nigeria, Pakistan, Paraguay, Somalia, Spain, Sri Lanka, USA).
- **Labels (`LabelHand`):** 1 = water, 0 = not water, -1 = no data. Pixels labelled -1 are **ignored** in the loss and in every metric.
- **Class balance:** water is only about **10.8 percent** of valid training pixels (computed from the training labels: `prior = 0.1083`). This imbalance is the reason for adding Dice loss.
- **Why hand-labelled and not the larger weakly-labelled set:** the hand labels are the more reliable ground truth; the weak labels come from automatic methods whose errors we do not want to learn.

### 8.3 Splitting by flood event, not by chip (important for the viva)

Chips from the same flood look alike. If chips were split randomly, near-identical neighbours would end up in both training and test, and the scores would be inflated. So whole events are held out:

| Split | Events | Chips (approx.) | Used for |
|---|---|---|---|
| **Train** | India, Mekong, Nigeria, Paraguay, Somalia, Sri Lanka, USA | about 320 | Updating the weights |
| **Validation** | **Ghana, Spain** | about 83 | Choosing the best epoch, choosing the best input type, fitting the temperature |
| **Test** | **Bolivia, Pakistan** | about 43 | Final scores only; never used for any decision |

(The chip counts per event come from the Sen1Floods11 paper: Bolivia 15, Ghana 53, India 68, Mekong 30, Nigeria 18, Pakistan 28, Paraguay 67, Somalia 26, Spain 30, Sri Lanka 42, USA 69. The notebook prints the exact split sizes.)

**Pakistan was deliberately kept in the test set** because the final demo is the 2022 Sindh floods in Pakistan. That way the demo region is not in the training data, and the test scores honestly show performance on a country the model has never seen.

### 8.4 Preprocessing

- **Radar (Sentinel-1):** values are in decibels. Missing values become -50 dB, and everything is clipped to **[-50, +1] dB**. The label of any pixel with no radar data is set to -1 (ignored).
- **Optical (Sentinel-2):** raw values divided by **10,000** to get reflectance, then clipped to **[0, 2]**.
- **Normalisation:** each channel is standardised, `(x - mean) / std`, with the mean and standard deviation computed **from training chips only** (valid pixels only). Using validation or test data here would leak information. The numbers are saved in `model_config.json` so the app preprocesses new images identically. For radar: mean (VV, VH) = (-10.52, -17.32) dB, standard deviation = (4.15, 4.84) dB.
- Data are stored as float16 in memory to fit in Colab's RAM, and converted to float32 for the network.

### 8.5 Data augmentation (training only)

With only about 320 training chips, augmentation is essential to avoid overfitting. Each training sample gets:

1. A **random 256 x 256 crop** from the 512 x 512 chip (so the model sees different windows each epoch, and training is faster).
2. A **random rotation** by 0, 90, 180 or 270 degrees.
3. A **random horizontal flip** (50 percent).

Rotation and flipping are valid because a flood looks like a flood from any compass direction. The same transform is applied to the image and its label. Validation and test use the full 512 x 512 chips, with no augmentation.

### 8.6 Model architecture

- **U-Net** from the `segmentation-models-pytorch` library: `smp.Unet("resnet34", encoder_weights="imagenet", in_channels=C, classes=1)`.
- **Encoder: ResNet34**, initialised with **ImageNet-pretrained weights** (transfer learning). The library adapts the first convolution layer to accept C channels instead of 3 (C = 2, 13 or 15). Pretraining gives the network good generic edge and texture detectors, which matters with such a small dataset.
- **Decoder:** upsamples step by step back to the input size and receives **skip connections** from the encoder at every scale, so fine detail (thin water edges) is preserved.
- **Output:** one logit per pixel; sigmoid turns it into a probability.
- **Size:** about 24 million parameters (the `.pt` files are about 94 MB each).
- **Three separate models, same recipe:** radar (C = 2), optical (C = 13), fused (C = 15). This lets us measure what each sensor contributes, which was objective 2 of the proposal.

### 8.7 Loss function

The loss is **binary cross-entropy + Dice loss**, both **masked** so that ignored pixels (-1) contribute nothing:

```
BCE  = mean over valid pixels of  -[ t*log(p) + (1-t)*log(1-p) ]
Dice = 1 - ( 2 * sum(p*t) + 1 ) / ( sum(p) + sum(t) + 1 )
Loss = BCE + Dice
```

- **BCE** gives a smooth per-pixel gradient and is well-behaved to optimise.
- **Dice** directly rewards overlap between the predicted and true flood, and is robust to the class imbalance. Without it, a model that predicts "no water" everywhere would already be about 89 percent accurate and learn nothing useful.
- The "+1" is a smoothing term that avoids division by zero on chips with no water.

### 8.8 Optimisation

| Setting | Value |
|---|---|
| Optimiser | **AdamW** |
| Learning rate | **3e-4** (peak) |
| Weight decay | 1e-4 |
| Schedule | **OneCycleLR** (learning rate warms up, then decays smoothly to near zero over training) |
| Epochs | **40** |
| Batch size | **8** (last incomplete batch dropped) |
| Crop size | 256 |
| Precision | **Mixed precision** (`torch.autocast` + `GradScaler`) on the T4 GPU, which is faster and uses less memory |
| Random seed | 42 for Python, NumPy and PyTorch (reproducibility) |
| Hardware | Google Colab, free T4 GPU |

### 8.9 Model selection and early stopping

After **every epoch** the model is scored on the **validation events** (Ghana, Spain), on full chips with a 0.5 probability threshold. The weights are saved **only when validation IoU improves**, so the file kept is the best epoch, not simply the last one. This protects against overfitting in later epochs. Training can resume: if a model file already exists the notebook loads it instead of retraining (useful when Colab disconnects).

**Which input is "best" was also chosen on validation, not on test**: `best_mode = "fused"` in `model_config.json`.

### 8.10 Evaluation metrics

Computed from pooled counts of true positives (TP), false positives (FP) and false negatives (FN) over all test pixels (ignoring -1):

- **IoU** = TP / (TP + FP + FN): overlap divided by union. 1.0 is perfect. The main metric.
- **Dice** = 2TP / (2TP + FP + FN).
- **Precision** = TP / (TP + FP): of the pixels we called flood, how many really were.
- **Recall** = TP / (TP + FN): of the real flood pixels, how many we found.

Plain **accuracy is not used**, because with about 11 percent water it would look high even for a useless model.

### 8.11 Baselines (what we compare against)

| Baseline | How it works |
|---|---|
| **Otsu on radar** | Takes the VH band, finds the threshold that best separates two groups of pixel values (dark and bright), and calls dark pixels water. No learning. |
| **NDWI on optical** | `(Green - NIR) / (Green + NIR) > 0`, using Sentinel-2 bands B3 and B8. A standard remote-sensing water index. No learning. |

These answer the proposal's question: "does the deep model beat simple thresholding?"

### 8.12 Results on the held-out test events (Bolivia and Pakistan combined)

| Method | IoU | Dice | Precision | Recall |
|---|---|---|---|---|
| **U-Net fused + BFS clean-up** | **0.697** | 0.821 | 0.776 | 0.872 |
| U-Net fused | 0.696 | 0.821 | 0.774 | 0.873 |
| U-Net optical | 0.636 | 0.778 | 0.735 | 0.826 |
| Bayesian fusion (radar + optical U-Nets) | 0.624 | 0.768 | 0.681 | 0.881 |
| NDWI baseline (optical) | 0.599 | 0.749 | 0.771 | 0.729 |
| U-Net radar | 0.457 | 0.627 | 0.551 | 0.728 |
| Otsu baseline (radar) | 0.217 | 0.357 | 0.233 | 0.763 |

### Per-event results (IoU)

| Event | Otsu (radar) | NDWI (optical) | U-Net radar | U-Net optical | U-Net fused |
|---|---|---|---|---|---|
| Bolivia | 0.387 | **0.836** | 0.725 | 0.744 | 0.800 |
| Pakistan | 0.131 | 0.394 | 0.291 | 0.557 | **0.607** |

### What the results show (talking points)

1. **Fusing sensors works.** Fused (0.696) beats optical-only (0.636) and radar-only (0.457). Radar and optical make different mistakes, and the network learns to use whichever is informative.
2. **Deep learning beats thresholding on radar.** The radar U-Net (0.457) is more than double Otsu (0.217), because a threshold cannot tell water from other dark surfaces such as shadow or smooth ground, while the network uses spatial context.
3. **NDWI is a strong baseline.** It beats the U-Net on Bolivia (0.836 vs 0.800), and the optical U-Net only beats it by a modest margin overall. Be upfront about this; it shows the comparison was fair.
4. **Pakistan is much harder than Bolivia** (0.607 vs 0.800 for the fused model), and radar alone is worst there (0.291). A plausible reason is that the Pakistan flood sits on very flat, mixed land with dark, smooth surfaces and shallow water over crops, which radar can confuse with non-flooded ground. This is a hypothesis; the worst-case figure is the evidence.
5. **Recall exceeds precision** for most models: the models over-detect slightly rather than miss flood water. For a warning tool that is the safer kind of error.
6. **BFS clean-up** (removing regions under 20 pixels) gives a tiny gain (0.6957 to 0.6966). It mainly matters for producing clean regions and areas.
7. **Bayesian fusion** (0.624) scored lower than the fused U-Net, because it multiplies two model outputs assuming they are independent, which is only an approximation (see 8.14). Its advantage is that it can add terrain evidence and does not need a jointly-trained network.

### 8.13 Confidence and calibration

A model's probabilities are only useful if "80 percent sure" really means right about 80 percent of the time.

- **Temperature scaling:** one number T per model divides the logits before the sigmoid: `p = sigmoid(logit / T)`. T is fitted by minimising BCE on the **validation** pixels (4,000 random valid pixels per chip) with the L-BFGS optimiser. (It is optimised as `log T` so T stays positive.)
- **Fitted temperatures:** radar **1.30**, optical **1.36**, fused **1.28**. All are above 1, meaning the raw networks were slightly **over-confident**.
- **Reliability diagram:** predicted probability is split into 15 bins, and for each bin we plot the average predicted probability against the fraction of pixels that really were water. A perfectly calibrated model lies on the diagonal.
- **ECE (expected calibration error):** the weighted average gap between those two. On the test events (fused model) it was **0.0190 before** and **0.0252 after** scaling. Both are very small, so the model was already well calibrated. Scaling did **not** improve ECE on test. A likely explanation is that T was fitted on Ghana and Spain, and the test events (Bolivia, Pakistan) have a slightly different error pattern, so the correction does not transfer perfectly. Say this plainly; it is a legitimate finding, and the diagram (`reliability.png`) shows both curves close to the diagonal.
- **Uncertainty map:** per-pixel binary entropy `H = -(p log2 p + (1-p) log2(1-p))`. It is 0 when the model is certain and 1 at p = 0.5. The dashboard shows this as the "uncertainty" layer; bright areas are where to double-check the result.

### 8.14 Classical AI components trained or fitted in the notebook

- **Breadth-first search (BFS) regions:** a queue-based search over the 8-neighbourhood groups touching flood pixels into regions, and regions under **20 pixels** are discarded as noise. Gives one region count and one area per region.
- **Naive Bayes fusion of the two sensors:**
  ```
  logit(p_fused) = logit(p_radar) + logit(p_optical) - logit(prior)
  ```
  This is Bayes' rule in log-odds form, assuming radar and optical are conditionally independent given flood or no flood. The **prior** (0.108) is the fraction of water in the training labels. The independence assumption is wrong in places (both sensors respond to the same wet ground), which is one reason this scores below the jointly-trained fused U-Net. The notebook states this assumption explicitly. Terrain is not part of the notebook version because Sen1Floods11 chips have no elevation layer; terrain is added later, in the case-study and live pipelines.

### 8.15 Area estimation and error analysis

- **Area in km²:** pixel count multiplied by the true pixel area. Because the chips are stored in latitude/longitude, a pixel is not exactly 100 m², so the area of each pixel row is computed from latitude with the WGS-84 length-of-a-degree formula. Predicted vs true flooded area is compared per test event (`area_per_chip.csv`, with `error_%`), and every region's area is saved (`area_per_region.csv`).
- **Error analysis:** the four worst test chips (those with more than 500 true water pixels, ranked by IoU) are plotted side by side as radar, optical, label, prediction and uncertainty (`worst_cases.png`). Use this slide to discuss failure causes: shadows and smooth dry surfaces fooling radar, wet soil, urban areas, thin cloud over optical.

### 8.16 What gets saved for the app

`model_config.json` stores: best mode, the three temperatures, test ECE before and after, the water prior, the radar and optical normalisation means and standard deviations, the encoder name, the minimum region size (20 px), and the validation and test event names. The app reads this file so inference uses exactly the preprocessing and calibration used in training. The three weight files are `unet_radar.pt`, `unet_optical.pt` and `unet_fused.pt`.

### 8.17 Reproducing the training

1. Open the notebook in Colab, set `Runtime > Change runtime type > T4 GPU`.
2. `Runtime > Run all`, allow Google Drive access. It installs the libraries, downloads the 446 hand-labelled chips, trains the three models (40 epochs each), evaluates, calibrates, and writes everything to Drive.
3. If Colab disconnects, run all again: finished models are loaded, not retrained.

### 8.18 Likely training questions from the professor

**Why only 446 chips; is that enough?** It is small, so we use a pretrained encoder (transfer learning), heavy augmentation (random crops, rotations, flips) and a weight decay penalty. The held-out test events show it generalises to unseen countries.

**Why pretrained ImageNet weights for satellite images?** The early layers learn edges and textures that transfer well, and the network adapts to the new channels while training. It converges faster and overfits less on small datasets.

**How do you know you did not overfit or leak?** Whole flood events are held out, normalisation statistics come only from training chips, the best epoch and best input are chosen on validation, and the test events are touched only once for the final table.

**Why Dice plus BCE?** Water is only about 11 percent of pixels. BCE alone can be satisfied by predicting "no water". Dice rewards overlap directly.

**Why IoU and not accuracy?** Class imbalance makes accuracy misleading.

**Why does the fused model win?** It sees both the optical water signature and the cloud-proof radar signal, so it can rely on whichever is informative at each pixel.

**Why is radar-only so much worse?** Radar water detection is ambiguous: smooth dry surfaces and shadows are also dark. Optical has a more direct water signal when the sky is clear.

**Why does it still matter if optical is better?** During floods, cloud often blocks optical, so a radar-capable system is needed. That is why the live app uses the fused model only where cloud-free optical pixels exist, and falls back to radar elsewhere.

**What does temperature scaling do?** It rescales logits by one number so confidences better match real accuracy. It does not change which pixels are called water (the 0.5 decision stays on the same side for the same logit sign), only how confident the probabilities are.

**Why did calibration not improve?** The model was already well calibrated (ECE about 0.02), and T was fitted on different events than the test events.

**What would you change with more time or a GPU?** Train on the larger weakly-labelled Sen1Floods11 set, add Sentinel-1 time-series input, try newer encoders (for example a SegFormer), use test-time augmentation, and add elevation as an extra input channel.

---

## 9. The case-study pipeline (pre-computed areas)

The four Sindh case studies were produced in a Colab notebook (`notebooks/3_case_study_areas.ipynb`) using the trained models, and stored in `app_data/areas/<slug>/`.

**How each area was processed**
1. Define the area by its north-west corner. Each area is **11 x 11 tiles of 512 px at 10 m = 5,632 px, about 56 x 56 km**.
2. From Earth Engine fetch: Sentinel-1 VV/VH **mosaics** for the earlier window (1 May to 10 June 2022) and the flood window (26 August to 9 September 2022), a cloud-masked Sentinel-2 mosaic for the flood window (the least cloudy pixel by Cloud Score+), elevation and slope (Copernicus DEM), land cover (WorldCover) and population (WorldPop 2020, Pakistan).
3. Run the **radar U-Net** on both radar mosaics (flood and earlier) and the **optical U-Net** on the Sentinel-2 mosaic, with **sliding-window inference** (512 px windows, stride 384, blended with a ramp weight) and the saved temperatures.
4. Combine with **Bayesian fusion** (section 7.5 b): radar logit + terrain term + optical logit where the sky is clear.
5. New flood water = water in the flood image **and not** already water in the earlier image, on valid pixels.
6. Group into regions with **BFS** (minimum 20 pixels), compute km² per region with the latitude-corrected pixel area, and the cropland and built-up area from WorldCover.
7. Block-average the 10 m results onto a **100 m grid** (10 x 10 pixels) for the dashboard, with elevation, slope and population, and save as `grid.npz`, `meta.json`, `regions.csv`.

So each case study gives two answers: the **radar U-Net** result and the **Bayesian fusion** result.

**Event:** the 2022 Pakistan monsoon floods, among the worst on record.

- **Earlier ("pre-flood") images:** 1 May to 10 June 2022.
- **Flood images:** 26 August to 9 September 2022.
- Each area is about 56 x 56 km (about 2,800 km² mapped each), analysed at 10 m and stored on a 100 m dashboard grid.

Examples of the stored totals:

| Area | Radar U-Net flood area | Bayesian fusion flood area | Mapped area |
|---|---|---|---|
| Larkana | 1,217 km² (6,364 regions) | 1,443 km² (5,771 regions) | 2,801 km² |
| Original Sindh tile (`summary.json`) | 429 km² | 422 km² | 2,827 km² |

For Larkana about 943 km² of the radar-flooded area was cropland and about 9 km² was built-up land.

**Important caveat:** there are no pixel-level ground-truth labels for these areas. The proposal planned a comparison with UNOSAT or Copernicus EMS published flood maps; this is limited and should be stated as such. The case studies show the pipeline, not a verified damage assessment.

The case-study maps use the **radar U-Net** and the **Bayesian fusion** of radar, optical and terrain; they do not use the jointly-trained fused U-Net.

---

## 10. The live pipeline (any area on Earth)

All in `live.py`. The function `analyse_area()` runs the whole thing. Steps:

### 10.1 The area of interest (class `Aoi`)
- You give a centre latitude/longitude, a number of tiles (1 to 4) and a resolution (10, 20 or 40 m).
- The grid is `tiles x 512` pixels per side. One degree of latitude per pixel is `8.983e-5 x res/10`; longitude is corrected by `1/cos(latitude)` so the box is square on the ground.
- Box sizes in the UI:

| Chip | Tiles | Resolution | Width |
|---|---|---|---|
| 5 km | 1 | 10 m | about 5 km |
| 10 km | 2 | 10 m | about 10 km |
| 15 km | 3 | 10 m | about 15 km |
| 20 km | 4 | 10 m | about 20 km |
| 40 km | 4 | 20 m | about 40 km |
| 80 km | 4 | 40 m | about 80 km |

- The final analysis grid is always 512 x 512: bigger boxes are block-averaged down (`block_mean`, `block_sum`).

### 10.2 List the satellite passes
`EESource.passes` asks Earth Engine for every Sentinel-1 pass over the box in the search window (the "Search back" setting). A **track** is one repeat orbit and direction, for example `41-ASCENDING`. Always comparing the same track avoids differences caused by viewing angle.

### 10.3 Choose tracks
`choose_tracks(passes, keep=2)` keeps the two tracks with the most passes, so the timeline is dense without making the analysis too slow.

### 10.4 Build the timeline
`EESource.series` computes the new-water area for every pass (rule in section 7.8). Earth Engine does the heavy work server-side: one `reduceRegion` call returns both the new-water area and the data coverage for each date, run in 10 parallel workers (`ThreadPoolExecutor`).

### 10.5 Detect events
`detect_events` (section 7.8) finds raised-water events. The **most recent event** is the one analysed. If none is found, the app shows "None detected" together with the **strongest signal** seen (for example "Strongest signal: 28 May 2025, 4.6 km², needed 5.6"), so the user can see how close it was.

### 10.6 Download and map the flood
For the peak date of the latest event:
1. `s1_day` downloads the flood-date radar image; a second one is downloaded for a **reference pass** before the flood (`pick_pre_date`: the latest clear pass before the event on the same track; falls back to any track, then to a pass after the event if the flood is at the very start of the record).
2. `s2_around` downloads the least-cloudy Sentinel-2 mosaic within plus or minus 5 days, with its cloud mask.
3. `static` downloads elevation, slope, land cover and population.
4. Pixels are fetched with `ee.data.computePixels` in 512 px tiles, in parallel, with retries.
5. `map_flood` runs the models and combines the evidence.

**Fast mode** (default) uses only one radar U-Net pass for the flood date, and finds water that was already there by thresholding the earlier radar image (median-filtered VH below -20 dB). It skips the fused model. **Detailed mode** runs the radar model on both dates and the fused model wherever optical is clear.

### 10.7 Region statistics and impact
- New flood pixels = water now (probability above 0.5) AND valid AND NOT water before.
- Cleaned of regions under 20 pixels, grouped into connected regions.
- Area = pixel count x pixel area.
- **Cropland** and **built-up** = flood pixels where land cover is 40 or 50.
- **People** = sum of the WorldPop population over flood pixels (scaled by `res²/1e4` to turn per-100 m values into per-pixel values).

### 10.8 Save and cache
`save_bundle` writes the bundle to `live_results/<folder>`. The folder name encodes location, box, search window, mode and date, e.g. `n23.0144_e91.3966_4_60m_qs_20261210` (Feni, 60 months, quick mode, high sensitivity). Re-analysing the same area on the same day re-opens the cached result.

### 10.9 Worked example from the project: Feni, Bangladesh
Search window 5 years (60 months), 20 km box, 296 radar passes on tracks `114-ASCENDING` and `41-ASCENDING`.

- 13 candidate events were found from 2022 to 2026, with the largest real monsoon signal in **August 2024** (12 passes, Medium confidence), the period of the severe 2024 floods in eastern Bangladesh.
- The most recent event: first seen 1 August 2026, peak 25 August 2026, end 6 September 2026, 7 passes, Low confidence.
- Mapped flood: about 63.7 km² (radar) and 58.8 km² (Bayesian), mostly cropland (about 59 km²), with about 75,000 people estimated in the flooded area.
- Honest note: several of the 13 events are in January to February (dry season) and are probably irrigated rice paddies, not floods. That is why the confidence rating and the "maybe seasonal" warning exist.

---

## 11. Risk zones, safer areas, priority zones and routing

All in `analysis.py`. These are **rule-based**, driven by adjustable sliders in the "Risk settings" popover.

### 11.1 Risk zones (`risk_zones`)
Inputs: flood fraction, water-before fraction, validity, elevation. Steps:

1. `flooded` = flood fraction at least 0.3 and valid. `water` = water-before at least 0.5, not flooded. `wet` = either.
2. For every cell compute `dist` = distance in km to the nearest wet cell, and `height` = this cell's elevation minus the nearest wet cell's elevation.
3. Classify (defaults):

| Zone | Rule |
|---|---|
| New flood water | Flooded |
| Water before flood | Permanent water |
| **High risk** | Within 0.5 km of water **and** lower than 2 m above it |
| **Moderate risk** | Within 0.5 km of water, **or** within 2 km and lower than 2 m above it |
| **Lower exposure** | Everything else |
| No data | Invalid cells |

Sliders: high-risk distance (0.1 to 2 km), moderate-risk distance (0.5 to 5 km), low-ground height (0.5 to 5 m).

### 11.2 Safer areas (`safer_sites`)
A cell is a **candidate** if it is in the lower-exposure zone, at least `min_dist` km from water (default 1.0), at least `min_height` m above it (default 1.0), and on a slope of at most 5 degrees. Candidates are grouped into connected patches (8-connected), and patches under 0.1 km² are dropped. Each surviving patch gets a marker point, area, median height above water, distance to water, and the **estimated number of residents**. Sites are ranked by area then height.

**Auto-relax:** if no site satisfies the thresholds (this happened for real at Larkana), `app_final.py` automatically tries looser values, in order (half the distance and height, then 0.25 km and 0 m), and the KPI card says "relaxed to ...".

### 11.3 Priority zones (`priority_blocks`)
The area is split into blocks (about 5 km). Each block is scored by **people inside flood water plus people in high-risk cells**, and the blocks are ranked. This answers "where should help go first?".

### 11.4 Evacuation routing (`astar`)
Section 7.7. The start point defaults to the most populated high or moderate risk cell (`default_start`) and moves wherever the user clicks. The route card shows distance (km), risk-weighted cost, and how many flooded cells the route crosses (zero unless "Boat" is on). If a route cannot be found, the card says so.

---

## 12. The dashboard, page by page

All in `app_final.py`.

- `dashboard(area_id)` where `area_id` is `case/<slug>` for case studies or `live/<folder>` for live results.
- Results are cached with Streamlit caches (`load_area`, `analyse`, `overlays_for`, `route_for`), so toggling layers is fast.
- Clicking the map sends a message to Python, which updates the start point and reruns.
- The **Flood timeline** tab is a bar chart with one bar per satellite pass (height = area that is normally land but looked like water), a dashed flood-threshold line, coral bars for passes flagged as flood, a shaded band for the latest flood, and a table of all floods found in the search window.
- The **Impact** tab shows area by zone (flood, previous water, high, moderate, lower exposure) as a bar chart, flooded cropland versus built-up land, and a table of the largest connected flood regions.
- **Before and after** uses `extras.slider_html`, a draggable image comparison (pure HTML and JavaScript) between the before and flood-date maps over a hillshaded terrain.
- **Compare areas** compares the four case-study areas on a measure you choose (flood km², flooded %, cropland, built-up, people in flood, people at high risk).
- **Model and method** shows the test tables and images and lists the AI components and limitations (section 18).

---

## 13. The 3D globe component

Files: `globe_component.py` (Python side) and `globe/index.html` (the page loaded in an iframe).

- It is a **Streamlit v1 custom component** declared with `components.declare_component("flood_globe", path=globe/)`. It communicates with Streamlit by the manual `postMessage` protocol (`streamlit:componentReady`, `streamlit:render`, `streamlit:setComponentValue`, `streamlit:setFrameHeight`). Every message has a nonce so Python can ignore duplicates.
- **MapLibre GL JS 6.22** is vendored locally (`maplibre-gl.js`, `maplibre-gl-worker.js`, `maplibre-gl.css`) so no CDN is needed. The files were renamed to `.js` and the worker name patched because the library ships as ES modules.
- **Two modes:**
  - *Select mode:* auto-spinning globe, search, size chips, a drawn square box that follows the map centre, case-study pins, and the **Analyse this area** button. It sends `{type:'analyse', lat, lon, tiles, res, zoom, name, nonce}` to Python.
  - *Results mode:* shows result overlays, layer chips, legend, animated route, start marker, numbered site and priority markers with popups, and sends `{type:'click', lat, lon}` when the map is clicked.
- **Overlays** are RGBA PNGs written to `globe/overlays/` (named with an md5 hash; only the newest 80 are kept) and placed on the map as geographic image layers. `globe_component.py` builds them: `soft_alpha` smooths mask edges (upsample x2, blur, smoothstep), `over` composites layers in NumPy, `build_overlays` creates the risk, water, flood, safe, radar and uncertainty layers.
- **The route** is decimated and smoothed (`route_line` with Chaikin corner cutting) and drawn as a line with an animated dash pattern.
- CSS in `theme.py` styles the iframe via `iframe[title*="flood_globe"]`.

---

## 14. Visual design

Goal: blues and greys, with a water theme, inspired by the supplied mood board (paper-cut layered blue waves, navy header, cream cards with left accent bars, status pills, a small sailboat).

**Palette**

| Name | Hex | Use |
|---|---|---|
| Midnight | `#1C2E4A` | Header, text accents |
| Dusty Blue | `#52677D` | Secondary text and lines |
| Mist | `#BDC4D4` | Soft borders and backgrounds |
| Deep Navy | `#0F1A2B` | Main text |
| Buttercream | `#D1CFC9` | Warm neutral |
| Page background | `#E6E4DE` | Streamlit theme background |
| Card background | `#F6F4EE` | Cream cards |
| Primary | `#2F6DB5` | Buttons and links |

**Implementation (`theme.py`):** `apply()` injects CSS with `st.markdown`; `hero()` builds the header with several layered, animated SVG wave paths (`wave_path` generates sine-like paths) and a sailboat; `kpi`/`kpi_row` build KPI cards; `card` builds cream cards with a coloured left bar; `pill` builds status pills; `plotly_layout` makes charts match. The font is Nunito. The Streamlit theme is set in `.streamlit/config.toml`.

---

## 15. The upload tab

`upload.py` lets a user analyse their own images with the same models.

- **Inputs:** radar GeoTIFF (2 bands, VV then VH, in dB), optional optical GeoTIFF (13 bands, Sentinel-2 L1C), optional earlier radar image (to show only **new** water), optional label GeoTIFF (to compute accuracy). All must cover exactly the same pixels; the app checks this and explains errors in plain language.
- **Mode choice:** radar only, optical only, or fused if both are given.
- **Preprocessing:** radar clipped to -50 to +1 dB (linear values are converted to dB automatically); optical divided by 10,000 if needed. Normalised with the training statistics.
- **Output:** water km² (with proper per-pixel area, accounting for latitude if the image is in degrees), share of image, regions, mean confidence, input / water / uncertainty images, optional accuracy (IoU, Dice, precision, recall), and downloads (stats CSV, water-mask GeoTIFF).
- Image size limit: 3000 x 3000 pixels.

---

## 16. File-by-file code map

```
FloodAnalyzer_app/
|-- app_final.py              Main Streamlit app (pages, dashboard, tabs)
|-- app_final_before_redesign.py   Backup of the earlier version of the app
|-- live.py                   Live pipeline: Earth Engine, event detection, mapping, caching
|-- analysis.py               Risk zones, safer sites, priority blocks, A* routing
|-- extras.py                 Hillshade, before/after slider, HTML report
|-- upload.py                 Upload tab and model inference
|-- globe_component.py        Python side of the globe, overlay PNG builder
|-- theme.py                  CSS, waves, KPI cards, pills, chart styling
|-- globe/
|   |-- index.html            The MapLibre globe page (select and results modes)
|   |-- maplibre-gl.js, maplibre-gl-worker.js, maplibre-gl.css   (vendored library)
|   `-- overlays/             Generated overlay PNGs (not committed)
|-- models/
|   |-- unet_radar.pt, unet_optical.pt, unet_fused.pt   Trained weights (about 94 MB each)
|   `-- model_config.json     Encoder, temperatures, normalisation stats, min region size
|-- notebooks/                Colab notebooks (training and case-study generation)
|   |-- 1_train_unet_models.ipynb     Trains radar, optical, fused U-Nets; baselines; calibration; BFS; Bayes; error analysis
|   |-- 2_sindh_2022_first_area.ipynb First Sindh 2022 area and the first dashboard
|   `-- 3_case_study_areas.ipynb       The four case-study areas and upgraded dashboard files
|-- app_data/                 Pre-computed case studies and test results
|   |-- areas.json            List of case-study areas
|   |-- areas/<slug>/         grid.npz, meta.json, regions.csv per area
|   |-- test_results*.csv     Method comparison tables
|   `-- *.png                 Comparison, reliability, uncertainty, map images
|-- live_results/             Live analyses saved on the user's machine (not committed)
|-- .streamlit/config.toml    Theme and server settings
|-- requirements*.txt         Python dependencies
`-- docs/PROJECT_GUIDE.md     This file
```

### Key functions

**`live.py`**: `Aoi` (grid maths), `detect_events` (statistics), `pick_pre_date`, `EESource` (`passes`, `series`, `s1_day`, `s2_around`, `static`, `_fetch`), `choose_tracks`, `block_mean`/`block_sum`, `map_flood` (models, Bayes step, regions, impact), `save_bundle`/`load_bundle`/`list_saved`, `default_predict`, `analyse_area` (the entry point).

**`analysis.py`**: `cell_size_km`, `to_cell`/`to_latlon` (coordinate conversion), `risk_zones`, `safer_sites`, `priority_blocks`, `astar`.

**`extras.py`**: `hillshade` (terrain shading from elevation gradients), `paint`, `data_uri`, `slider_html`, `report_html`.

**`upload.py`**: `read_tif`, `prep_radar`, `prep_optical`, `load_model` (cached), `predict` (tiled inference), `pixel_areas_km2`, `accuracy`, `analyse`, `mask_geotiff`, `render`.

**`app_final.py`**: `case_cards`, `globe_page`, `run_analysis`, `dashboard`, `event_card`, `timeline_tab`, `impact_tab`, `compare_tab`, `method_tab`, `analyse` (risk zones + safer sites with auto-relax), `route_for`, `default_start`.

**`globe_component.py`**: `globe`, `soft_alpha`, `over`, `build_overlays`, `route_line`, `site_markers`, `priority_markers`.

**`theme.py`**: `hero`, `kpi`, `kpi_row`, `card`, `pill`, `apply`, `plotly_layout`.

---

## 17. How to run it

### Dashboard and case studies
```powershell
cd C:\Users\hp\Desktop\FloodAnalyzer_app
.\venv314\Scripts\python.exe -m streamlit run app_final.py
```

### First-time setup on a new machine
```powershell
python -m venv venv314
.\venv314\Scripts\python.exe -m pip install -r requirements.txt
.\venv314\Scripts\python.exe -m pip install -r requirements-live.txt
```
Run the commands **one at a time** (not joined with "and").

### Earth Engine (for the live tool)
1. Have a Google Earth Engine account registered for non-commercial use, with a Cloud project (this project uses ID `floodanalyzer`).
2. Run `earthengine authenticate` once, in the same environment.
3. The app calls `ee.Initialize(project="floodanalyzer")` itself.
If you use a different project, change `PROJECT` at the top of `live.py`.

### Model files
The upload tab and live tool need `models/unet_radar.pt`, `unet_optical.pt`, `unet_fused.pt` and `model_config.json`.

### Notes
- The live tool needs internet. The case studies work offline.
- Fast mode on a laptop CPU is the practical option for a demo. A fresh live analysis takes minutes, depending on box size and search window, so **run the demo area ahead of time**: re-opening a cached result is instant.
- Suggested demo areas: Larkana (Sindh, 2022 floods; set Search back to 5 years or more), Feni (Bangladesh, 20 km, 5 years), Porto Alegre (Brazil, 20 km, 3 years, May 2024 floods).

---

## 18. Limitations and likely viva questions

### Honest limitations (say these out loud; it shows maturity)
- Radar passes come every 6 to 12 days, so flood dates are approximate and brief floods can fall between passes.
- No pixel-level ground truth exists for the case-study areas or live results; the only measured accuracy is on the held-out Sen1Floods11 test events (Bolivia, Pakistan).
- Risk zones are **distance and height rules**, not a hydrological or hydraulic flood forecast.
- Elevation data includes buildings and trees; metre-level height differences are uncertain.
- Population is a 2020 modelled estimate and does not reflect displacement.
- Routes ignore roads, bridges, water depth and current, and cannot leave the analysed box.
- Radar can miss water under crops or in towns and can mistake smooth dry ground (sand, tarmac) for water.
- Seasonal water (rice paddies, monsoon lakes, snowmelt) can be reported as a flood; the confidence rating and the "maybe seasonal" label are a mitigation, not a fix.
- Random places often have no flood in the search window; "None detected" is a correct answer in that case.
- Temperature scaling did not improve ECE on the test set (0.0190 before, 0.0252 after).
- This is a student research project, not a warning or evacuation service.

### Likely questions and short answers

**Why use radar and optical together?** Optical is clearer but cloud blocks it; radar sees through cloud but is noisier. The fused U-Net scored best (IoU 0.696 vs 0.636 optical-only and 0.457 radar-only).

**Why a U-Net?** Flood mapping is per-pixel classification. A U-Net's skip connections keep fine spatial detail, which matters for thin flood boundaries.

**How do you know the model is confident / reliable?** Per-pixel entropy gives an uncertainty map; temperature scaling and a reliability diagram check calibration. ECE is about 0.02, so confidence is trustworthy.

**What is IoU?** Overlap between predicted and true flood pixels divided by their union.

**How do you find when the last flood was, without labels?** Compare each radar pass with the area's normal median image to measure new dark water, then detect passes whose area is far above the usual level using a median-plus-robust-deviation threshold (anomaly detection).

**Why median and MAD, not mean and standard deviation?** Floods themselves are outliers; they would inflate a mean and standard deviation and hide the signal. The median and MAD are not affected.

**Where is the classical AI from the proposal?** Connected-region search (BFS in the notebook, SciPy labelling in the app), Bayesian evidence fusion with a terrain prior, and A\* routing with an admissible heuristic.

**Why A\* instead of Dijkstra?** Both give optimal routes, but A\* uses a straight-line heuristic to expand fewer cells. The dashboard has a button to compare them.

**Why is the heuristic admissible?** Every move costs at least its geometric distance (multipliers are 1 or more), and the heuristic is the straight-line distance to the nearest goal, so it never overestimates.

**Why not just download images and run locally?** Earth Engine does the heavy filtering and statistics server-side, so only the pixels needed for the chosen box are transferred.

**Can it predict where the flood goes next?** Not in the physical sense. It shows current risk zones from height and distance. A true forecast would need a hydrodynamic model; this is listed as future work.

**What would you do with more time?** Rainfall and river-gauge forecasting, building-damage and crop-damage grading, road-network routing, alerts by email or Telegram, deployment as a public site, validation against UNOSAT or Copernicus EMS flood maps.

---

## 19. Suggested presentation outline

1. **Title and hook**: "Pick any place on Earth: when did it last flood, who was hit, where is safe?" (screenshot of the globe)
2. **The problem**: floods, slow manual mapping, cloud blocks optical, radar is hard to read.
3. **Objectives**: the five from the proposal, with ticks.
4. **Data**: Sen1Floods11 (446 hand-labelled chips, 11 floods), Sentinel-1 radar, Sentinel-2 optical. One slide showing radar vs optical vs label.
5. **Experimental design**: split by flood event (train 7, validation Ghana and Spain, test Bolivia and Pakistan), why chips are not split randomly, how normalisation avoids leakage.
6. **Preprocessing and augmentation**: dB clipping, reflectance scaling, standardisation, random crops, rotations, flips.
7. **The model**: U-Net with ResNet34 encoder (ImageNet pretrained), three input variants, a diagram of encoder, decoder and skip connections.
8. **Training recipe**: BCE + Dice loss (with formulas), AdamW, OneCycle learning rate, 40 epochs, batch 8, mixed precision on a T4, best epoch chosen on validation. Add the loss and validation-IoU curve from `history_*.csv`.
9. **Results**: the IoU table and bar chart (`comparison.png`); baselines vs U-Nets; the story radar < optical < fused; Bolivia vs Pakistan.
10. **Confidence and calibration**: temperature scaling, reliability diagram, ECE, the uncertainty map.
11. **Error analysis**: `worst_cases.png` and what went wrong (shadows, smooth ground, wet soil).
12. **Classical AI**: BFS regions, Bayesian fusion (with the terrain prior), A\* routing with the Dijkstra comparison.
13. **Finding the flood date**: the timeline chart with the threshold and the flagged event (Feni or Porto Alegre).
14. **Tech stack and architecture**: tables and diagram from sections 4 and 5.
15. **From map to action**: risk zones, safer areas, priority zones, people exposed.
16. **Live demo**: spin the globe, zoom, analyse, show safer areas and the route (pre-run the area!).
17. **Case study**: 2022 Sindh floods numbers (Larkana).
18. **Limitations and ethics**: the honest list from section 18.
19. **Future work and conclusion**.

**Screenshots worth taking:** the globe with the box, the event card, the timeline chart, risk zones with safer areas, the animated route, the before and after slider, `comparison.png`, `reliability.png`, `worst_cases.png`.

---

## 20. Glossary

- **Sentinel-1**: European radar satellites, 10 m pixels, every 6 to 12 days.
- **Sentinel-2**: European optical satellites with 13 colour bands.
- **SAR / radar backscatter (dB)**: the strength of the returned radar signal; water is dark (very negative dB).
- **VV, VH**: radar polarisation channels (vertical-vertical, vertical-horizontal).
- **Track**: a repeating satellite orbit and direction; comparing the same track keeps the viewing angle constant.
- **NDWI**: Normalised Difference Water Index from optical bands.
- **Otsu**: automatic threshold-picking method.
- **U-Net**: encoder-decoder segmentation network with skip connections.
- **IoU**: intersection over union (overlap score).
- **Dice**: another overlap score, `2TP / (2TP + FP + FN)`.
- **Logit**: log-odds, `log(p / (1-p))`.
- **Temperature scaling**: dividing logits by a constant to calibrate confidence.
- **ECE**: expected calibration error.
- **Entropy**: a measure of uncertainty; highest at p = 0.5.
- **MAD**: median absolute deviation, a robust spread measure; `sigma = 1.4826 x MAD` matches the standard deviation for normally distributed data.
- **Hysteresis**: using a low threshold to extend an event that a high threshold has started.
- **Connected component**: a group of touching pixels.
- **BFS**: breadth-first search.
- **A\***: informed shortest-path search using a heuristic.
- **Admissible heuristic**: one that never overestimates the true remaining cost.
- **Distance transform**: for every cell, the distance to the nearest target cell.
- **DEM**: digital elevation model.
- **Hillshade**: terrain shading from elevation slopes.
- **WorldCover / WorldPop**: land-cover and population-density datasets.
- **Earth Engine**: Google's planetary-scale geospatial analysis platform.
- **Bundle**: this project's saved format for one analysed area (`grid.npz` + `meta.json` + `regions.csv`).

---

## 21. Testing and what was verified

During development the app was tested with headless Chromium (software WebGL), a fake tile server, Streamlit's `AppTest` framework, and stand-in classes for Earth Engine and the models (`FakeSource`, `fake_predict`). Verified that way:

- Globe select and results modes; the complete click-to-dashboard flow.
- All four case-study dashboards and live dashboards (flood and no-flood), with route, boat, priority and radar toggles, without exceptions.
- Pipeline tests for 1, 2 and 4 tiles, 20 m and 40 m boxes, the no-flood path, and fast versus detailed mode.
- Detection regression tests on real timelines saved from the user's machine (Porto Alegre now detects the May 2024 flood; Chaman correctly shows none).

Real Earth Engine requests, real model weights and real map tiles run on the user's own computer, where the saved live results (Feni, Porto Alegre and others) confirm they work end to end.
