"""
PART 2: GETTING TOPOGRAPHY DATA

Goal: Get terrain elevation data so you know where hills, valleys, slopes are.

PRIMARY METHOD: Satellite DEM (Copernicus DEM GLO-30 or SRTM)
- Satellites (SRTM, Copernicus) used radar/LIDAR to measure ground elevation
- Data already exists - you just download it
- Resolution: 30 m (one elevation point every 30 m)
- Accuracy: ±2–4 m (Copernicus), ±16 m (SRTM)
- USFS and NOAA use this for official fire maps; 95–98% accuracy for fire-relevant slopes

How to get DEM:
  1. Copernicus / OpenTopography: https://portal.opentopography.org/dataCatalog
     Or USGS EarthExplorer: https://earthexplorer.usgs.gov
  2. Draw your flight area on the map
  3. Download DEM as GeoTIFF (e.g. dem/copernicus_dem.tif)
  4. Load in Python with rasterio (this script)

Usage:
  - Set DEM_PATH below (or pass --dem path). Optionally pass image folder to get GPS from EXIF.
  - Run: python elevation_risk_3d.py [--dem path] [--images input_images]
"""

import os
import numpy as np

try:
    import rasterio
    from rasterio.transform import rowcol
    from rasterio.warp import transform as rasterio_transform
    from rasterio.crs import CRS
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


# === CONFIG ===
DEM_PATH = os.path.join(os.path.dirname(__file__) or ".", "dem", "copernicus_dem.tif")
INPUT_IMAGES_DIR = os.path.join(os.path.dirname(__file__) or ".", "input_images")


def get_gps_from_image(image_path: str) -> tuple:
    """
    Extract GPS latitude, longitude from image EXIF (e.g. drone images).
    Returns (lat, lon) in decimal degrees, or (None, None) if not found.
    """
    if not PIL_AVAILABLE:
        return None, None
    try:
        img = Image.open(image_path)
        exif = img._getexif() or {}
        gps = exif.get(34853)  # GPSInfo
        if not gps:
            return None, None
        def to_deg(dms, ref):
            d = float(dms[0]) + float(dms[1]) / 60.0 + float(dms[2]) / 3600.0
            if ref in ("S", "W"):
                d = -d
            return d
        lat = to_deg(gps[2], gps[1]) if 2 in gps and 1 in gps else None
        lon = to_deg(gps[4], gps[3]) if 4 in gps and 3 in gps else None
        return lat, lon
    except Exception:
        return None, None


def load_dem(dem_path: str):
    """
    Load satellite DEM GeoTIFF with rasterio.
    Returns (elevation_2d, transform, crs, nodata).
    elevation_2d: (H, W) array, elevation in meters.
    transform: maps pixel (col, row) to (x, y) in crs (e.g. lon/lat for WGS84).
    """
    if not RASTERIO_AVAILABLE:
        raise RuntimeError("rasterio required. Install: pip install rasterio")
    with rasterio.open(dem_path) as src:
        elevation = src.read(1)
        transform = src.transform
        crs = src.crs
        nodata = getattr(src, "nodata", None)
    return elevation, transform, crs, nodata


def get_elevation_at_gps(dem_path: str, gps_lat: float, gps_lon: float) -> float:
    """
    Get elevation (meters) at one GPS point (WGS84 decimal degrees).
    Converts GPS to pixel coordinates via transform, then reads elevation at that pixel.
    Returns elevation in meters, or None if out of bounds or invalid.
    """
    if not RASTERIO_AVAILABLE:
        return None
    with rasterio.open(dem_path) as src:
        wgs = CRS.from_epsg(4326)
        if src.crs != wgs:
            xs, ys = rasterio_transform(wgs, src.crs, [gps_lon], [gps_lat])
            x, y = xs[0], ys[0]
        else:
            x, y = gps_lon, gps_lat
        # Convert (x, y) in crs to pixel (row, col)
        row, col = rowcol(src.transform, x, y)
        r, c = int(round(row)), int(round(col))
        h, w = src.height, src.width
        if 0 <= r < h and 0 <= c < w:
            elev = float(src.read(1)[r, c])
            nodata = getattr(src, "nodata", None)
            if nodata is not None and elev == nodata:
                return None
            return elev
    return None


def get_elevation_at_gps_batch(dem_path: str, gps_list: list) -> list:
    """
    Get elevation for each (lat, lon) in gps_list.
    gps_list: list of (lat, lon) in decimal degrees.
    Returns list of elevation in meters (None where out of bounds).
    """
    results = []
    for gps_lat, gps_lon in gps_list:
        results.append(get_elevation_at_gps(dem_path, gps_lat, gps_lon))
    return results


def collect_gps_from_images(images_dir: str) -> list:
    """
    Scan folder for images (jpg, jpeg, png), read EXIF GPS from each.
    Returns list of (lat, lon) for images that have GPS; skips others.
    """
    if not os.path.isdir(images_dir):
        return []
    coords = []
    for f in sorted(os.listdir(images_dir)):
        if not f.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        path = os.path.join(images_dir, f)
        lat, lon = get_gps_from_image(path)
        if lat is not None and lon is not None:
            coords.append((lat, lon))
    return coords


def main(dem_path: str = None, images_dir: str = None):
    """
    Execute Part 2: Load DEM and get elevation at GPS points.
    If images_dir is set, read GPS from image EXIF and report elevation at each.
    """
    dem_path = dem_path or DEM_PATH
    images_dir = images_dir or INPUT_IMAGES_DIR

    if not os.path.isfile(dem_path):
        print(f"DEM not found at {dem_path}.")
        print("Download Copernicus DEM GLO-30 or SRTM GeoTIFF and set DEM_PATH or --dem.")
        return

    print("=" * 60)
    print("PART 2: GETTING TOPOGRAPHY DATA")
    print("=" * 60)
    print(f"Loading DEM: {dem_path}")

    elevation, transform, crs, nodata = load_dem(dem_path)
    h, w = elevation.shape
    print(f"DEM size: {h} x {w} pixels. CRS: {crs}")

    # Option A: GPS from images
    gps_list = collect_gps_from_images(images_dir)
    if gps_list:
        print(f"Found GPS in {len(gps_list)} image(s). Getting elevation at each point...")
        elevations = get_elevation_at_gps_batch(dem_path, gps_list)
        for i, ((lat, lon), elev) in enumerate(zip(gps_list, elevations)):
            status = f"{elev:.1f} m" if elev is not None else "out of bounds"
            print(f"  [{i+1}] ({lat:.6f}, {lon:.6f}): {status}")
    else:
        # Option B: Example with a single point (user can edit coords)
        print("No images with GPS found. Example: elevation at a single point.")
        example_lat, example_lon = 45.0, -122.0  # Replace with your area
        elev = get_elevation_at_gps(dem_path, example_lat, example_lon)
        print(f"  At ({example_lat}, {example_lon}): {elev} m" if elev is not None else "  (point out of DEM bounds)")

    print("=" * 60)
    print("Part 2 done. Use topology_slope_risk.py (Part 3) for slope, aspect, and risk.")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Part 2: Load satellite DEM and get elevation at GPS points")
    p.add_argument("--dem", default=DEM_PATH, help="Path to DEM GeoTIFF")
    p.add_argument("--images", default=INPUT_IMAGES_DIR, help="Folder of images with EXIF GPS")
    args = p.parse_args()
    main(dem_path=args.dem, images_dir=args.images)
