# Flood Analyzer

Spin a 3D globe, pick any place on Earth, and find out **when it last flooded**, how much land and how many
people were affected, **where the safer areas are**, and the **best route to get there**.
Built with Streamlit, PyTorch U-Nets and Sentinel-1 radar / Sentinel-2 optical imagery from Google Earth Engine.

Authors: Nabiha Iftikhar (542689) and Rohama Nazir (556025), AI course project.

**Full explanation of every part of the project, including the model training: [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md)**

Training and data-generation notebooks (Google Colab) are in [`notebooks/`](notebooks/).

## Features
- 3D globe region picker with search, box sizes from 5 to 80 km, and case-study pins
- Live flood dating from the radar archive (robust anomaly detection), with confidence rating
- U-Net flood mapping (radar, optical, fused) with uncertainty maps and Bayesian terrain fusion
- Impact: flooded km², cropland, built-up land, estimated people
- Risk zones, safer areas, priority zones, A* evacuation route (with Dijkstra comparison)
- Before/after slider, downloadable HTML report, upload tab for your own GeoTIFFs
- Four 2022 Sindh (Pakistan) flood case studies that work offline

## Run it
```powershell
python -m venv venv314
.\venv314\Scripts\python.exe -m pip install -r requirements.txt
.\venv314\Scripts\python.exe -m pip install -r requirements-live.txt
.\venv314\Scripts\python.exe -m streamlit run app_final.py
```
Run the commands one at a time. The live tool also needs a Google Earth Engine account
(`earthengine authenticate`, project ID set in `live.py`). Case studies work without it.

## Test results (held-out Bolivia and Pakistan floods)
| Method | IoU |
|---|---|
| U-Net fused | 0.696 |
| U-Net optical | 0.636 |
| NDWI baseline | 0.599 |
| U-Net radar | 0.457 |
| Otsu baseline | 0.217 |

## Not a warning system
Risk zones are distance and height rules, not a hydrological forecast. This is a student research project.
In an emergency, follow your local authorities.
