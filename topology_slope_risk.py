"""
PART 3: TOPOLOGY & SLOPE ANALYSIS

Goal: Figure out which areas are dangerous based on terrain shape.

Why it matters for wildfires:
- Fires spread FASTER uphill (flames preheat vegetation above)
- South-facing slopes are DRIER (more sun in Northern Hemisphere)
- Shadowed areas accumulate more MOISTURE (more fuel buildup)

This module:
  3.1 Computes slope (central differences) and aspect from DEM
  3.2 Calculates sun angle & terrain shadowing (solar radiation, hillshade)
  3.3 Combines with vegetation (NDVI or density) for fire risk score (0-100)
      Weights: Fuel 35%, Slope 30%, Aspect 15%, Elevation 10%, Infrastructure 10%
"""

import os
import numpy as np

try:
    from scipy import ndimage
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    import rasterio
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False

# Part 2: load DEM
try:
    from elevation_risk_3d import load_dem
except ImportError:
    load_dem = None


# --- 3.1 Slope and aspect from DEM ---

def compute_slope_degrees_central_diff(
    elevation: np.ndarray, pixel_size_x: float = 1.0, pixel_size_y: float = 1.0
) -> np.ndarray:
    """
    Calculate slope using central differences (more accurate than Sobel for terrain).
    Slope = rate of elevation change (0-90°). Same units for elevation and pixel_size (e.g. meters).
    """
    elevation = np.asarray(elevation, dtype=np.float64)
    dzdx = np.zeros_like(elevation)
    dzdy = np.zeros_like(elevation)

    # Interior points (central difference): df/dx = (f[i+1] - f[i-1]) / (2 * dx)
    dzdx[:, 1:-1] = (elevation[:, 2:] - elevation[:, :-2]) / (2 * pixel_size_x)
    dzdy[1:-1, :] = (elevation[2:, :] - elevation[:-2, :]) / (2 * pixel_size_y)

    # Edges (forward/backward difference)
    dzdx[:, 0] = (elevation[:, 1] - elevation[:, 0]) / pixel_size_x
    dzdx[:, -1] = (elevation[:, -1] - elevation[:, -2]) / pixel_size_x
    dzdy[0, :] = (elevation[1, :] - elevation[0, :]) / pixel_size_y
    dzdy[-1, :] = (elevation[-1, :] - elevation[-2, :]) / pixel_size_y

    slope_radians = np.arctan(np.sqrt(dzdx**2 + dzdy**2))
    return np.degrees(slope_radians)


def compute_aspect_degrees(elevation: np.ndarray, pixel_size_x: float = 1.0, pixel_size_y: float = 1.0) -> np.ndarray:
    """
    Aspect = compass direction slope faces: 0°=North, 90°=East, 180°=South, 270°=West.
    Returns 0-360°.
    """
    if not SCIPY_AVAILABLE:
        raise RuntimeError("scipy required. Install: pip install scipy")
    dx = ndimage.sobel(elevation, axis=1) / pixel_size_x
    dy = ndimage.sobel(elevation, axis=0) / pixel_size_y
    aspect_radians = np.arctan2(-dy, dx)
    aspect_degrees = np.degrees(aspect_radians)
    aspect_degrees = (aspect_degrees + 360) % 360
    return aspect_degrees


# --- 3.2 Sun angle & terrain shadowing ---

def calculate_solar_radiation(
    aspect: np.ndarray,
    slope: np.ndarray,
    sun_azimuth: float = 180.0,
    sun_altitude: float = 45.0,
) -> np.ndarray:
    """
    How much sunlight a slope receives (0 = no sun, 1 = full sun).
    aspect: direction slope faces (0-360°)
    slope: steepness (0-90°)
    sun_azimuth: sun compass direction (180° = South)
    sun_altitude: sun height above horizon (45° = mid-day)
    """
    aspect_rad = np.radians(np.asarray(aspect, dtype=np.float64))
    slope_rad = np.radians(np.asarray(slope, dtype=np.float64))
    sun_az_rad = np.radians(sun_azimuth)
    sun_alt_rad = np.radians(sun_altitude)
    cos_illumination = (
        np.sin(sun_alt_rad) * np.cos(slope_rad)
        + np.cos(sun_alt_rad) * np.sin(slope_rad) * np.cos(sun_az_rad - aspect_rad)
    )
    illumination = np.clip(cos_illumination, 0.0, 1.0)
    return illumination.astype(np.float32)


def calculate_hillshade(elevation: np.ndarray, azimuth: float = 315.0, altitude: float = 45.0) -> np.ndarray:
    """
    Simulate shadows cast by terrain (0 = shadowed, 1 = lit).
    azimuth: light direction in degrees (315 = NW)
    altitude: light height above horizon in degrees
    """
    x, y = np.gradient(elevation)
    slope = np.pi / 2 - np.arctan(np.sqrt(x * x + y * y))
    aspect = np.arctan2(-x, y)
    azimuth_rad = np.radians(azimuth)
    altitude_rad = np.radians(altitude)
    shaded = (
        np.sin(altitude_rad) * np.sin(slope)
        + np.cos(altitude_rad) * np.cos(slope) * np.cos(azimuth_rad - aspect)
    )
    return np.clip(shaded, 0.0, 1.0).astype(np.float32)


# --- 3.3 Fire risk (research-backed weights) ---

def _fuel_score_from_ndvi(ndvi: np.ndarray) -> np.ndarray:
    """
    Fuel load score 0-100 from NDVI (-1 to 1).
    If ndvi is actually 0-1 (vegetation density), we map: 0-0.2->0, 0.2-0.4->30, etc.
    """
    n = np.asarray(ndvi, dtype=np.float64)
    if np.nanmin(n) >= 0 and np.nanmax(n) <= 1:
        # Treat as vegetation density / proxy for NDVI
        fuel = np.zeros_like(n)
        fuel[n < 0.2] = 0
        fuel[(n >= 0.2) & (n < 0.4)] = 30
        fuel[(n >= 0.4) & (n < 0.6)] = 60
        fuel[(n >= 0.6) & (n < 0.8)] = 85
        fuel[n >= 0.8] = 70
        return np.where(np.isnan(n), np.nan, fuel)
    # Standard NDVI -1 to 1
    fuel = np.zeros_like(n)
    fuel[n < 0.2] = 0
    fuel[(n >= 0.2) & (n < 0.4)] = 30
    fuel[(n >= 0.4) & (n < 0.6)] = 60
    fuel[(n >= 0.6) & (n < 0.8)] = 85
    fuel[n >= 0.8] = 70
    return np.where(np.isnan(n), np.nan, fuel)


def _slope_score(slope: np.ndarray) -> np.ndarray:
    """Slope score 0-100 (research threshold >15° significantly increases fire behavior)."""
    s = np.asarray(slope, dtype=np.float64)
    out = np.zeros_like(s)
    out[s < 5] = 10
    out[(s >= 5) & (s < 15)] = 40
    out[(s >= 15) & (s < 25)] = 70
    out[(s >= 25) & (s < 35)] = 90
    out[s >= 35] = 95
    return np.where(np.isnan(s), np.nan, out)


def _aspect_score(aspect: np.ndarray) -> np.ndarray:
    """Aspect score 0-100 (Northern Hemisphere: south-facing = drier = higher risk)."""
    a = np.asarray(aspect, dtype=np.float64)
    out = np.full_like(a, 50.0)
    out[(a >= 135) & (a <= 225)] = 90
    out[((a >= 90) & (a < 135)) | ((a > 225) & (a <= 270))] = 70
    out[((a >= 45) & (a < 90)) | ((a > 270) & (a <= 315))] = 50
    out[(a >= 315) | (a < 45)] = 30
    return np.where(np.isnan(a), np.nan, out)


def _elevation_score(elevation: np.ndarray) -> np.ndarray:
    """Elevation score 0-100 (meters above sea level)."""
    e = np.asarray(elevation, dtype=np.float64)
    out = np.zeros_like(e)
    out[e < 500] = 40
    out[(e >= 500) & (e < 1000)] = 60
    out[(e >= 1000) & (e < 1500)] = 75
    out[e >= 1500] = 85
    return np.where(np.isnan(e), np.nan, out)


def _proximity_score(distance_to_infrastructure: np.ndarray) -> np.ndarray:
    """Infrastructure proximity score 0-100 (meters to nearest building/road)."""
    d = np.asarray(distance_to_infrastructure, dtype=np.float64)
    out = np.full_like(d, 20.0)
    out[d < 100] = 100
    out[(d >= 100) & (d < 500)] = 70
    out[(d >= 500) & (d < 1000)] = 40
    return np.where(np.isnan(d), np.nan, out)


def calculate_fire_risk(
    ndvi: np.ndarray,
    slope: np.ndarray,
    aspect: np.ndarray,
    elevation: np.ndarray,
    distance_to_infrastructure: np.ndarray = None,
) -> np.ndarray:
    """
    Multi-factor wildfire risk 0-100 (Canadian FWI / EFFIS-style).
    Weights: Fuel 35%, Slope 30%, Aspect 15%, Elevation 10%, Infrastructure 10%.
    ndvi: vegetation index (-1 to 1) or 0-1 density (mapped to fuel).
    slope: degrees 0-90.
    aspect: degrees 0-360, 0=North.
    elevation: meters.
    distance_to_infrastructure: meters (optional; if None, use 1000 m → score 20).
    """
    fuel_score = _fuel_score_from_ndvi(ndvi)
    slope_score = _slope_score(slope)
    aspect_score = _aspect_score(aspect)
    elevation_score = _elevation_score(elevation)
    if distance_to_infrastructure is not None:
        proximity_score = _proximity_score(distance_to_infrastructure)
    else:
        proximity_score = np.full_like(elevation, 20.0, dtype=np.float64)

    total_risk = (
        fuel_score * 0.35
        + slope_score * 0.30
        + aspect_score * 0.15
        + elevation_score * 0.10
        + proximity_score * 0.10
    )
    return np.clip(total_risk, 0.0, 100.0).astype(np.float32)


def categorize_risk(risk_score: float) -> tuple:
    """
    Convert numeric risk (0-100) to category and hex color.
    Returns (category_name, hex_color).
    """
    if risk_score < 20:
        return "Very Low", "#00FF00"
    if risk_score < 40:
        return "Low", "#90EE90"
    if risk_score < 60:
        return "Moderate", "#FFFF00"
    if risk_score < 75:
        return "High", "#FFA500"
    return "Extreme", "#FF0000"


def risk_map_to_rgb(risk_map: np.ndarray) -> np.ndarray:
    """
    Convert risk map (0-100) to RGB image for visualization.
    Very Low=green, Low=light green, Moderate=yellow, High=orange, Extreme=red.
    Returns (H, W, 3) uint8.
    """
    out = np.zeros((*risk_map.shape, 3), dtype=np.uint8)
    r = np.asarray(risk_map, dtype=np.float64)
    out[r < 20] = [0, 255, 0]
    out[(r >= 20) & (r < 40)] = [144, 238, 144]
    out[(r >= 40) & (r < 60)] = [255, 255, 0]
    out[(r >= 60) & (r < 75)] = [255, 165, 0]
    out[r >= 75] = [255, 0, 0]
    return out


# --- Load DEM and run full Part 3 pipeline ---

def run_part3_from_dem(
    dem_path: str,
    pixel_size_x: float = None,
    pixel_size_y: float = None,
    ndvi_or_density: np.ndarray = None,
    distance_to_infrastructure: np.ndarray = None,
    sun_azimuth: float = 180.0,
    sun_altitude: float = 45.0,
) -> dict:
    """
    Load DEM, compute slope/aspect, solar radiation, hillshade, and fire risk.
    Returns dict with elevation, slope_deg, aspect_deg, solar_radiation, hillshade, risk_map.
    ndvi_or_density: optional (H,W) vegetation; if None, fuel score set to 0.
    """
    if load_dem is None or not RASTERIO_AVAILABLE:
        raise RuntimeError("rasterio and elevation_risk_3d.load_dem required")
    elevation, transform, crs, nodata = load_dem(dem_path)
    elevation = np.asarray(elevation, dtype=np.float64)
    if nodata is not None:
        elevation = np.where(elevation == nodata, np.nan, elevation)
    res_x = abs(transform.a)
    res_y = abs(transform.e)

    # Convert from degrees to meters if CRS is geographic (e.g. EPSG:4326)
    if crs.is_geographic:
        import math
        bounds = rasterio.transform.array_bounds(elevation.shape[0], elevation.shape[1], transform)
        center_lat = (bounds[1] + bounds[3]) / 2
        meters_per_degree_lat = 111320.0
        meters_per_degree_lon = 111320.0 * math.cos(math.radians(center_lat))
        res_x_meters = res_x * meters_per_degree_lon
        res_y_meters = res_y * meters_per_degree_lat
        print("CRS is geographic. Converting pixel size to meters:")
        print(f"  X: {res_x:.6f}° → {res_x_meters:.1f} m")
        print(f"  Y: {res_y:.6f}° → {res_y_meters:.1f} m")
        pixel_size_x = pixel_size_x if pixel_size_x is not None else res_x_meters
        pixel_size_y = pixel_size_y if pixel_size_y is not None else res_y_meters
    else:
        pixel_size_x = pixel_size_x if pixel_size_x is not None else res_x
        pixel_size_y = pixel_size_y if pixel_size_y is not None else res_y

    slope_deg = compute_slope_degrees_central_diff(elevation, pixel_size_x, pixel_size_y)
    aspect_deg = compute_aspect_degrees(elevation, pixel_size_x, pixel_size_y)
    solar_radiation = calculate_solar_radiation(aspect_deg, slope_deg, sun_azimuth, sun_altitude)
    hillshade = calculate_hillshade(elevation, azimuth=315, altitude=45)

    if ndvi_or_density is not None:
        ndvi = np.asarray(ndvi_or_density, dtype=np.float64)
        if ndvi.shape != elevation.shape:
            if SCIPY_AVAILABLE:
                from scipy.ndimage import zoom
                ndvi = zoom(ndvi, (elevation.shape[0] / ndvi.shape[0], elevation.shape[1] / ndvi.shape[1]), order=1)
            else:
                ndvi = np.zeros_like(elevation)
    else:
        ndvi = np.zeros_like(elevation)

    risk_map = calculate_fire_risk(ndvi, slope_deg, aspect_deg, elevation, distance_to_infrastructure)

    return {
        "elevation": elevation,
        "slope_deg": slope_deg,
        "aspect_deg": aspect_deg,
        "solar_radiation": solar_radiation,
        "hillshade": hillshade,
        "risk_map": risk_map,
        "risk_rgb": risk_map_to_rgb(risk_map),
        "transform": transform,
        "crs": crs,
    }


def main(dem_path: str = None, density_path: str = None, output_dir: str = None):
    """
    Run Part 3: load DEM (from Part 2), compute slope/aspect/solar/hillshade/risk, save outputs.
    """
    dem_path = dem_path or os.path.join(os.path.dirname(__file__) or ".", "dem", "copernicus_dem.tif")
    output_dir = output_dir or os.path.join(os.path.dirname(__file__) or ".", "output_3d")

    if not os.path.isfile(dem_path):
        print(f"DEM not found: {dem_path}. Run Part 2 first and ensure DEM is downloaded.")
        return

    ndvi = None
    if density_path and os.path.isfile(density_path):
        if density_path.endswith(".npy"):
            ndvi = np.load(density_path).astype(np.float64)
        else:
            import rasterio
            with rasterio.open(density_path) as src:
                ndvi = src.read(1).astype(np.float64)
            if np.nanmax(ndvi) > 1:
                ndvi = ndvi / 255.0

    print("=" * 60)
    print("PART 3: TOPOLOGY & SLOPE ANALYSIS")
    print("=" * 60)
    print("Computing slope, aspect, solar radiation, hillshade, risk...")
    data = run_part3_from_dem(dem_path, ndvi_or_density=ndvi)
    print("Done.")

    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "slope_deg.npy"), data["slope_deg"])
    np.save(os.path.join(output_dir, "aspect_deg.npy"), data["aspect_deg"])
    np.save(os.path.join(output_dir, "solar_radiation.npy"), data["solar_radiation"])
    np.save(os.path.join(output_dir, "hillshade.npy"), data["hillshade"])
    np.save(os.path.join(output_dir, "risk_map.npy"), data["risk_map"])
    print(f"Saved layers to {output_dir}")

    try:
        import cv2
        cv2.imwrite(os.path.join(output_dir, "risk_map.png"), cv2.cvtColor(data["risk_rgb"], cv2.COLOR_RGB2BGR))
        print("Saved risk_map.png")
    except Exception:
        pass
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Part 3: Slope, aspect, solar, hillshade, fire risk from DEM")
    p.add_argument("--dem", default=None, help="Path to DEM GeoTIFF")
    p.add_argument("--density", default=None, help="Path to vegetation density .npy or GeoTIFF (optional)")
    p.add_argument("--output", default=None, help="Output directory for layers")
    args = p.parse_args()
    main(dem_path=args.dem, density_path=args.density, output_dir=args.output)
