# WarnFlame

**Wildfire risk mapping from drone and satellite imagery.** WarnFlame turns drone photos and a satellite elevation model into a 0–100 fire-risk map, combining vegetation density (fuel), slope, aspect, elevation and distance to infrastructure, then renders the result as an interactive 3D terrain view.

**Companion repo:** [warnflame-analytics](https://github.com/kuroi-usagi/warnflame-analytics) calibrates WarnFlame's risk weights against historical California wildfires with machine learning.

**Tech:** Python · PyTorch + Hugging Face Transformers (SegFormer) · OpenCV · rasterio · NumPy/SciPy · Plotly · PyVista

## Pipeline

```
Drone images / video ──► Part 1  vegetation segmentation (SegFormer + HSV) ──► density maps (.npy / GeoTIFF)
                                                                                     │
Copernicus DEM (30 m) ─► Part 2  elevation at each GPS point                         │
                              │                                                      ▼
                              └──► Part 3  slope · aspect · solar exposure ──► fire risk (0–100)
                                                                                     │
                                                                                     ▼
                                                            Part 4  interactive 3D map (Plotly / PyVista)
```

## Quick start

```bash
git clone https://github.com/kuroi-usagi/warnflame.git
cd warnflame
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Then add your input data (see [Data setup](#data-setup)) and run the four parts in order, as described below.

## Results

**Costa Rica Agricultural Highlands Risk Assessment (22km × 22km)**

<img src="risk_map.png" alt="Wildfire Risk Map" width="50%">

**Risk Categories:**
- **Red/Orange:** High/Extreme fire risk (dense vegetation on steep, south-facing slopes)
- **Yellow:** Moderate risk
- **Green:** Low risk (sparse vegetation, flat terrain, water bodies)

**Analysis Statistics:**
- **Location:** ~10°N, -84°W, 1,350m elevation
- **Mean slope:** 10.8° (75% gentle terrain suitable for agriculture)
- **Risk factors:** Fuel 35%, Slope 30%, Aspect 15%, Elevation 10%, Infrastructure 10%
- **Methodology:** Research-backed weights from Canadian FWI and USFS frameworks

---

## Part 1: Vegetation detection — `optimized_segmentation.py`

**Goal:** Detect vegetation and produce density maps (heatmaps + GeoTIFF and NumPy for 3D/risk).

- **1.1 Segmentation:** SegFormer-b0 pre-trained (lightweight, fast). Combines with HSV for robustness.
- **1.2 Video:** Frame skipping (e.g. every 3rd frame) to reduce load; output stays smooth.
- **1.3 Density:** Vegetation pixels / total pixels per tile (0–1). NDVI planned when NIR camera is available.
- **1.4 Store for 3D:** GeoTIFF (GIS/mapping) and NumPy `.npy` (Python 3D and risk). Written to `density_maps/`.

**Run Part 1:**
```bash
python optimized_segmentation.py
```
- Optional: `WARNFLAME_RESUME=0` to reprocess all; `WARNFLAME_GEOTIFF_FAST=1` for faster GeoTIFF writes.
- Outputs: heatmap images/video, `processed/density_maps/*.npy`, `processed/density_maps/*.tif`.

---

## Part 2: Getting topography data — `elevation_risk_3d.py`

**Goal:** Get terrain elevation at your flight/GPS points using satellite DEM.

- **Primary:** Copernicus DEM GLO-30 (30 m, ±4 m) or SRTM (30 m, ±16 m).
- **How to get:** [OpenTopography](https://portal.opentopography.org/dataCatalog) or [USGS EarthExplorer](https://earthexplorer.usgs.gov) → draw area on map → download GeoTIFF.
- **Place:** e.g. `dem/copernicus_dem.tif` in the project.

**Run Part 2:**
```bash
python elevation_risk_3d.py --dem dem/copernicus_dem.tif --images input_images
```
- Loads DEM with rasterio.
- Reads GPS from image EXIF (if `--images` folder has JPEGs with GPS).
- For each GPS point: converts (lon, lat) to pixel (row, col), reads elevation at that pixel.
- Prints elevation (m) at each point.

---

## Part 3: Topology & slope analysis — `topology_slope_risk.py`

**Goal:** Slope, aspect, sun/shadow, and fire risk (0–100) from DEM + optional vegetation.

- **3.1** Slope (central differences) and aspect from DEM.
- **3.2** Solar radiation and hillshade (terrain shadowing).
- **3.3** Fire risk: Fuel 35%, Slope 30%, Aspect 15%, Elevation 10%, Infrastructure 10%. Risk categories: Very Low / Low / Moderate / High / Extreme.

**Run Part 3:**
```bash
python topology_slope_risk.py --dem dem/copernicus_dem.tif --density processed/density_maps/Agriculture\ 001_density.npy --output output_3d
```
- Requires Part 2 file (`elevation_risk_3d.py`) for `load_dem`.
- Saves: `slope_deg.npy`, `aspect_deg.npy`, `solar_radiation.npy`, `hillshade.npy`, `risk_map.npy`, `risk_map.png`.

---

## Part 4: 3D visualization — `visualize_3d.py`

**Goal:** Show terrain and risk in an interactive 3D view (X,Y = position, Z = terrain, color = risk).

- **Option 1 (PyVista):** Interactive Python window — `--backend pyvista`. Best for development and quick iteration.
- **Option 2 (Plotly):** Save an interactive HTML file — default. Best for sharing and web dashboards.

**Run Part 4 (Plotly — save HTML):**
```bash
python visualize_3d.py --terrain output_3d/hillshade.npy --risk output_3d/risk_map.npy --output wildfire_risk_3d.html
```
- Defaults: `--terrain output_3d/hillshade.npy`, `--risk output_3d/risk_map.npy`, `--output wildfire_risk_3d.html`.
- Downsamples grids larger than 1000×1000 for performance.
- Opens the HTML in a browser for rotate/zoom; share the file with stakeholders.

**Run Part 4 (PyVista — interactive window):**
```bash
python visualize_3d.py --backend pyvista
```
- Requires `pyvista`. Same `--terrain` / `--risk` paths; no `--output` (opens window instead).

---

## Diagnostics

`debug_slope_calculation.py` checks the slope maths end to end (DEM inspection, GPS sampling, local and full-DEM slopes) and writes `debug_output.png` and `debug_report.txt`.

```bash
python debug_slope_calculation.py
```

## Data setup

This repository contains **code only**. Input images and processed outputs are not included due to size (249MB + 2.5GB).

### To run the pipeline:

1. **Add your own images** to `input_images/`
   - Drone imagery with GPS EXIF data
   - Supported formats: JPG, PNG

2. **Download DEM** to `dem/`
   - [OpenTopography](https://portal.opentopography.org/dataCatalog)
   - [USGS EarthExplorer](https://earthexplorer.usgs.gov)
   - Save as: `dem/copernicus_dem.tif`

3. **Run the pipeline** (Parts 1–4 above)

A sample drone frame is included as `sample_drone_image.jpg`, and the Costa Rica result above is `risk_map.png`.
