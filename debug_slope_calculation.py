"""
Debug script for slope calculation troubleshooting.

Generates a diagnostic report: DEM inspection, GPS sampling, local slopes,
full-DEM slope analysis, visualizations, and calculation verification.

Run: python debug_slope_calculation.py
Outputs: debug_output.png, debug_report.txt
"""

import math
import os
import sys

import numpy as np

# Paths (project root = script dir)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEM_PATH = os.path.join(SCRIPT_DIR, "dem", "copernicus_dem.tif")
INPUT_IMAGES_DIR = os.path.join(SCRIPT_DIR, "input_images")
OUTPUT_3D_DIR = os.path.join(SCRIPT_DIR, "output_3d")
SLOPE_NPY = os.path.join(OUTPUT_3D_DIR, "slope_deg.npy")
DEBUG_OUTPUT_PNG = os.path.join(SCRIPT_DIR, "debug_output.png")
DEBUG_REPORT_TXT = os.path.join(SCRIPT_DIR, "debug_report.txt")

# Optional imports
try:
    import rasterio
    from rasterio.transform import rowcol, array_bounds
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False
    rowcol = array_bounds = None

try:
    from scipy import ndimage
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    from elevation_risk_3d import get_gps_from_image, load_dem
except ImportError:
    get_gps_from_image = load_dem = None

try:
    from topology_slope_risk import compute_slope_degrees_central_diff
except ImportError:
    compute_slope_degrees_central_diff = None


# ---------------------------------------------------------------------------
# 1. Load and inspect DEM
# ---------------------------------------------------------------------------
def inspect_dem(dem_path: str):
    """
    Read DEM with rasterio; print shape, bounds, CRS, pixel size (deg and m),
    elevation stats, nodata/NaN check. Return (elevation, transform, crs,
    nodata, pixel_size_x_m, pixel_size_y_m) for later use.
    """
    if not RASTERIO_AVAILABLE or not os.path.isfile(dem_path):
        return None
    with rasterio.open(dem_path) as src:
        elevation = np.asarray(src.read(1), dtype=np.float64)
        transform = src.transform
        crs = src.crs
        nodata = getattr(src, "nodata", None)
    if nodata is not None:
        elevation = np.where(elevation == nodata, np.nan, elevation)

    h, w = elevation.shape
    bounds = array_bounds(h, w, transform)
    # bounds: (min_x, min_y, max_x, max_y) in CRS (often lon, lat for WGS84)
    res_x_deg = abs(transform.a)
    res_y_deg = abs(transform.e)

    print("=" * 60)
    print("1. DEM INSPECTION")
    print("=" * 60)
    print(f"  Path: {dem_path}")
    print(f"  Shape: {h} x {w} pixels")
    print(f"  Bounds (CRS): left={bounds[0]:.6f}, bottom={bounds[1]:.6f}, right={bounds[2]:.6f}, top={bounds[3]:.6f}")
    if crs.is_geographic:
        print(f"  Bounds (lat/lon): lon=[{bounds[0]:.6f}, {bounds[2]:.6f}], lat=[{bounds[1]:.6f}, {bounds[3]:.6f}]")
    print(f"  CRS: {crs}")
    print(f"  Pixel size (in CRS units): X={res_x_deg:.8f}, Y={res_y_deg:.8f}")

    # Convert to meters if geographic
    if crs.is_geographic:
        center_lat = (bounds[1] + bounds[3]) / 2
        m_per_deg_lat = 111320.0
        m_per_deg_lon = 111320.0 * math.cos(math.radians(center_lat))
        pixel_size_x_m = res_x_deg * m_per_deg_lon
        pixel_size_y_m = res_y_deg * m_per_deg_lat
        print(f"  Pixel size (meters): X={pixel_size_x_m:.2f} m, Y={pixel_size_y_m:.2f} m (at ~{center_lat:.2f}°N)")
    else:
        pixel_size_x_m = res_x_deg
        pixel_size_y_m = res_y_deg
        print(f"  Pixel size (meters): X={pixel_size_x_m:.2f} m, Y={pixel_size_y_m:.2f} m")

    valid = np.isfinite(elevation) & ~np.isnan(elevation)
    n_nodata = np.sum(~valid)
    if n_nodata > 0:
        print(f"  Nodata/NaN: {n_nodata} pixels ({100.0 * n_nodata / elevation.size:.2f}%)")
    else:
        print("  Nodata/NaN: none")
    if np.any(valid):
        print(f"  Elevation (valid): min={np.nanmin(elevation):.1f}, max={np.nanmax(elevation):.1f}, "
              f"mean={np.nanmean(elevation):.1f}, std={np.nanstd(elevation):.1f}, "
              f"range={np.nanmax(elevation) - np.nanmin(elevation):.1f} m")
    else:
        print("  Elevation: no valid data")
        pixel_size_x_m = pixel_size_y_m = 30.0  # fallback

    return {
        "elevation": elevation,
        "transform": transform,
        "crs": crs,
        "nodata": nodata,
        "pixel_size_x_m": pixel_size_x_m,
        "pixel_size_y_m": pixel_size_y_m,
        "bounds": bounds,
    }


# ---------------------------------------------------------------------------
# 2. Load GPS from first 5 "Agriculture" images
# ---------------------------------------------------------------------------
def load_gps_from_agriculture_images(images_dir: str, max_count: int = 5):
    """Find images whose name contains 'Agriculture', get GPS from first max_count."""
    if not os.path.isdir(images_dir) or get_gps_from_image is None:
        return []
    import glob
    # Match any path containing Agriculture (case-insensitive)
    pattern = os.path.join(images_dir, "*[Aa]griculture*")
    candidates = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        candidates.extend(glob.glob(os.path.join(images_dir, ext)))
    candidates = [p for p in sorted(candidates) if "agriculture" in os.path.basename(p).lower()]
    results = []
    for path in candidates[:max_count]:
        lat, lon = get_gps_from_image(path)
        if lat is not None and lon is not None:
            results.append((path, lat, lon))
    return results


# ---------------------------------------------------------------------------
# 3. Sample DEM at image locations: pixel coords, 5x5 window, local slope
# ---------------------------------------------------------------------------
def sample_dem_at_gps(dem_info, gps_list, dem_path: str):
    """
    For each (path, lat, lon): get row/col, 5x5 window elevation and slope.
    Return list of dicts with gps, row, col, local_elev, local_slope_mean, local_slope_max.
    """
    if not gps_list or dem_info is None or not RASTERIO_AVAILABLE:
        return []
    elevation = dem_info["elevation"]
    transform = dem_info["transform"]
    crs = dem_info["crs"]
    px_m = dem_info["pixel_size_x_m"]
    py_m = dem_info["pixel_size_y_m"]
    h, w = elevation.shape
    # Transform GPS to CRS if needed
    try:
        from rasterio.warp import transform as rasterio_transform
        from rasterio.crs import CRS as RasterioCRS
        wgs = RasterioCRS.from_epsg(4326)
    except Exception:
        wgs = None

    samples = []
    for path, lat, lon in gps_list:
        if wgs is not None and crs != wgs:
            xs, ys = rasterio_transform(wgs, crs, [lon], [lat])
            x, y = xs[0], ys[0]
        else:
            x, y = lon, lat
        row, col = rowcol(transform, x, y)
        r, c = int(round(row)), int(round(col))
        # 5x5 window centered at (r, c)
        r0 = max(0, r - 2)
        r1 = min(h, r + 3)
        c0 = max(0, c - 2)
        c1 = min(w, c + 3)
        window_elev = elevation[r0:r1, c0:c1].copy()
        if not SCIPY_AVAILABLE or compute_slope_degrees_central_diff is None:
            slope_mean = slope_max = float("nan")
        else:
            # Use same pixel size in meters for local window
            slope_window = compute_slope_degrees_central_diff(window_elev, px_m, py_m)
            slope_mean = float(np.nanmean(slope_window))
            slope_max = float(np.nanmax(slope_window))
        local_elev = float(np.nanmean(window_elev)) if np.any(np.isfinite(window_elev)) else float("nan")
        samples.append({
            "path": path,
            "lat": lat, "lon": lon,
            "row": r, "col": c,
            "local_elev": local_elev,
            "local_slope_mean": slope_mean,
            "local_slope_max": slope_max,
            "window_bounds": (r0, r1, c0, c1),
        })
    return samples


# ---------------------------------------------------------------------------
# 4. Analyze full DEM slopes (slope_deg.npy): histogram, percentiles, flattest 5x5 km
# ---------------------------------------------------------------------------
def analyze_slope_distribution(slope_path: str, pixel_size_x_m: float, pixel_size_y_m: float):
    """
    Load slope_deg.npy; histogram (0-5, 5-15, 15-30, 30-45, 45-60, 60+);
    percentiles; flattest ~5x5 km region.
    """
    if not os.path.isfile(slope_path):
        return None
    slope = np.load(slope_path).astype(np.float64)
    slope_valid = slope[np.isfinite(slope) & ~np.isnan(slope)]
    if slope_valid.size == 0:
        return None
    pixel_size_avg = (float(pixel_size_x_m) + float(pixel_size_y_m)) / 2
    # ~5 km in pixels
    window_side = max(10, int(round(5000.0 / pixel_size_avg)))

    bins_edges = [0, 5, 15, 30, 45, 60, 91]
    hist, _ = np.histogram(slope_valid, bins=bins_edges)
    hist_pct = 100.0 * hist / slope_valid.size
    percentiles = [10, 25, 50, 75, 90, 95, 99]
    perc_values = np.percentile(slope_valid, percentiles)

    # Flattest 5x5 km: sliding window (step to avoid huge runtime)
    step = max(1, window_side // 4)
    best_mean = np.inf
    best_center = (0, 0)
    H, W = slope.shape
    for r in range(0, max(1, H - window_side), step):
        for c in range(0, max(1, W - window_side), step):
            patch = slope[r : r + window_side, c : c + window_side]
            m = np.nanmean(patch)
            if np.isfinite(m) and m < best_mean:
                best_mean = m
                best_center = (r + window_side // 2, c + window_side // 2)
    if best_mean == np.inf:
        best_mean = float(np.nanmean(slope_valid))
        best_center = (H // 2, W // 2)

    print("=" * 60)
    print("4. FULL DEM SLOPE ANALYSIS (slope_deg.npy)")
    print("=" * 60)
    print("  Histogram (degrees):")
    for i in range(len(bins_edges) - 1):
        print(f"    {bins_edges[i]:3d}-{bins_edges[i+1]:3d}°: {hist[i]:8d} px ({hist_pct[i]:5.2f}%)")
    print("  Percentiles:")
    for p, v in zip(percentiles, perc_values):
        print(f"    {p:3d}th: {v:.2f}°")
    print(f"  Flattest ~5x5 km region: mean slope = {best_mean:.2f}° at pixel center {best_center}")

    return {
        "slope": slope,
        "slope_valid": slope_valid,
        "hist_edges": bins_edges,
        "hist": hist,
        "hist_pct": hist_pct,
        "percentiles": percentiles,
        "perc_values": perc_values,
        "flattest_mean": best_mean,
        "flattest_center": best_center,
        "window_side": window_side,
    }


# ---------------------------------------------------------------------------
# 5. Visualizations: 2x2 (DEM, slope, slope hist, elev vs slope); mark 5 points
# ---------------------------------------------------------------------------
def create_visualizations(dem_info, slope_analysis, gps_samples, output_path: str):
    """Create 2x2 figure: DEM, slope map, slope histogram, elevation vs slope; red dots at image locations."""
    if not MATPLOTLIB_AVAILABLE or dem_info is None:
        return
    elevation = dem_info["elevation"]
    max_side = 1500
    h, w = elevation.shape
    step = max(1, max(h, w) // max_side)
    if step > 1:
        elevation = elevation[::step, ::step]
    if slope_analysis is not None:
        slope = slope_analysis["slope"]
        # Use same step so slope and elevation match for scatter overlay
        if slope.shape == (h, w):
            slope = slope[::step, ::step]
        elif max(slope.shape[0], slope.shape[1]) > max_side:
            step_s = max(1, max(slope.shape[0], slope.shape[1]) // max_side)
            slope = slope[::step_s, ::step_s]
    else:
        slope = None

    scale = step
    rows_plot = [s["row"] // scale for s in gps_samples] if gps_samples else []
    cols_plot = [s["col"] // scale for s in gps_samples] if gps_samples else []

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    # Top-left: DEM
    ax0 = axes[0, 0]
    im0 = ax0.imshow(elevation, cmap="terrain", aspect="auto")
    ax0.set_title("DEM elevation (m)")
    plt.colorbar(im0, ax=ax0)
    if rows_plot and cols_plot:
        ax0.scatter(cols_plot, rows_plot, c="red", s=40, marker="o", zorder=5)
    ax0.set_xlabel("Column")

    # Top-right: Slope
    ax1 = axes[0, 1]
    if slope is not None:
        im1 = ax1.imshow(slope, cmap="YlOrRd", vmin=0, vmax=45, aspect="auto")
        ax1.set_title("Slope (degrees)")
        plt.colorbar(im1, ax=ax1)
        if rows_plot and cols_plot and slope.shape == elevation.shape:
            ax1.scatter(cols_plot, rows_plot, c="red", s=40, marker="o", zorder=5)
    else:
        ax1.set_title("Slope (no slope_deg.npy)")
    ax1.set_xlabel("Column")

    # Bottom-left: Histogram of slopes
    ax2 = axes[1, 0]
    if slope_analysis is not None:
        edges = slope_analysis["hist_edges"]
        ax2.bar(range(len(edges) - 1), slope_analysis["hist_pct"], color="steelblue", edgecolor="black")
        ax2.set_xticks(range(len(edges) - 1))
        ax2.set_xticklabels([f"{edges[i]}-{edges[i+1]}" for i in range(len(edges) - 1)])
        ax2.set_xlabel("Slope (degrees)")
        ax2.set_ylabel("% of pixels")
        ax2.set_title("Slope distribution")
    else:
        ax2.set_title("Slope histogram (no data)")

    # Bottom-right: Elevation vs slope scatter (sample pixels for speed)
    ax3 = axes[1, 1]
    if elevation is not None and slope is not None and elevation.shape == slope.shape:
        elev_flat = elevation.flatten()
        slope_flat = slope.flatten()
        n_sample = min(50000, elev_flat.size)
        idx = np.random.default_rng(42).choice(elev_flat.size, size=n_sample, replace=False)
        ax3.scatter(elev_flat[idx], slope_flat[idx], alpha=0.2, s=1)
        ax3.set_xlabel("Elevation (m)")
        ax3.set_ylabel("Slope (deg)")
        ax3.set_title("Elevation vs slope (sampled)")
    else:
        ax3.set_title("Elev vs slope (no data)")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Saved: {output_path}")


# ---------------------------------------------------------------------------
# 6. Calculation verification: Sobel vs central difference vs Horn (one small region)
# ---------------------------------------------------------------------------
def verify_slope_calculation(elevation: np.ndarray, pixel_size_x: float, pixel_size_y: float, center_r: int, center_c: int, size: int = 10):
    """
    Extract a small patch; compute slope with Sobel, central difference, and Horn.
    Return dict with mean slope for each method.
    """
    h, w = elevation.shape
    r0 = max(0, center_r - size // 2)
    r1 = min(h, r0 + size)
    c0 = max(0, center_c - size // 2)
    c1 = min(w, c0 + size)
    patch = np.asarray(elevation[r0:r1, c0:c1], dtype=np.float64)
    # Fill nans with neighborhood mean for gradient math
    if np.any(~np.isfinite(patch)):
        patch = np.nan_to_num(patch, nan=np.nanmean(patch), posinf=0, neginf=0)
    ph, pw = patch.shape

    results = {}

    # Sobel (for comparison; Part 3 now uses central diff)
    if SCIPY_AVAILABLE:
        dx_sobel = ndimage.sobel(patch, axis=1) / pixel_size_x
        dy_sobel = ndimage.sobel(patch, axis=0) / pixel_size_y
        slope_sobel = np.degrees(np.arctan(np.sqrt(dx_sobel**2 + dy_sobel**2)))
        results["sobel_mean"] = float(np.nanmean(slope_sobel))
        results["sobel_max"] = float(np.nanmax(slope_sobel))
    else:
        results["sobel_mean"] = results["sobel_max"] = None

    # Central difference: dz/dx = (e[i,j+1]-e[i,j-1])/(2*dx), dz/dy = (e[i+1,j]-e[i-1,j])/(2*dy)
    dx_cent = np.zeros_like(patch)
    dy_cent = np.zeros_like(patch)
    dx_cent[:, 1:-1] = (patch[:, 2:] - patch[:, :-2]) / (2 * pixel_size_x)
    dy_cent[1:-1, :] = (patch[2:, :] - patch[:-2, :]) / (2 * pixel_size_y)
    slope_rad_cent = np.arctan(np.sqrt(dx_cent**2 + dy_cent**2))
    slope_cent = np.degrees(slope_rad_cent)
    results["central_diff_mean"] = float(np.nanmean(slope_cent))
    results["central_diff_max"] = float(np.nanmax(slope_cent))

    # Horn (1981): 3x3 weighted gradients
    # dz_dx = ((e3+2*e6+e9)-(e1+2*e4+e7)) / (8*cell_size_x)
    # dz_dy = ((e7+2*e8+e9)-(e1+2*e2+e3)) / (8*cell_size_y)
    dz_dx = np.zeros_like(patch)
    dz_dy = np.zeros_like(patch)
    for i in range(1, ph - 1):
        for j in range(1, pw - 1):
            e1, e2, e3 = patch[i-1, j-1], patch[i-1, j], patch[i-1, j+1]
            e4, e5, e6 = patch[i, j-1], patch[i, j], patch[i, j+1]
            e7, e8, e9 = patch[i+1, j-1], patch[i+1, j], patch[i+1, j+1]
            dz_dx[i, j] = ((e3 + 2*e6 + e9) - (e1 + 2*e4 + e7)) / (8.0 * pixel_size_x)
            dz_dy[i, j] = ((e7 + 2*e8 + e9) - (e1 + 2*e2 + e3)) / (8.0 * pixel_size_y)
    slope_rad_horn = np.arctan(np.sqrt(dz_dx**2 + dz_dy**2))
    slope_horn = np.degrees(slope_rad_horn)
    # Interior only (where we computed)
    interior = np.ones_like(patch, dtype=bool)
    interior[0, :] = interior[-1, :] = interior[:, 0] = interior[:, -1] = False
    results["horn_mean"] = float(np.nanmean(slope_horn[interior])) if np.any(interior) else None
    results["horn_max"] = float(np.nanmax(slope_horn[interior])) if np.any(interior) else None

    return results


# ---------------------------------------------------------------------------
# 7. Summary report to debug_report.txt
# ---------------------------------------------------------------------------
def write_report(dem_info, gps_list, gps_samples, slope_analysis, verification, report_path: str):
    """Write formatted text report and interpretation."""
    lines = []
    lines.append("=" * 60)
    lines.append("DEBUG SLOPE CALCULATION REPORT")
    lines.append("=" * 60)
    if dem_info:
        lines.append("DEM: shape {} x {}, pixel size (m) X={:.2f} Y={:.2f}".format(
            dem_info["elevation"].shape[0], dem_info["elevation"].shape[1],
            dem_info["pixel_size_x_m"], dem_info["pixel_size_y_m"]))
        lines.append("Elevation: min={:.1f}, max={:.1f}, mean={:.1f} m".format(
            float(np.nanmin(dem_info["elevation"])),
            float(np.nanmax(dem_info["elevation"])),
            float(np.nanmean(dem_info["elevation"]))))
    lines.append("")
    lines.append("GPS sample locations (first 5 Agriculture images):")
    for s in (gps_samples or []):
        lines.append("  ({:.6f}, {:.6f}) row={} col={}  local_elev={:.1f} m  local_slope_mean={:.2f}° max={:.2f}°".format(
            s["lat"], s["lon"], s["row"], s["col"], s["local_elev"], s["local_slope_mean"], s["local_slope_max"]))
    if not gps_samples:
        lines.append("  (no images with GPS found)")
    lines.append("")
    if slope_analysis:
        lines.append("Full DEM slope: mean={:.2f}°, median={:.2f}°".format(
            float(np.nanmean(slope_analysis["slope_valid"])),
            float(np.median(slope_analysis["slope_valid"]))))
        lines.append("Flattest ~5x5 km: mean slope {:.2f}°".format(slope_analysis["flattest_mean"]))
    lines.append("")
    if verification:
        lines.append("Verification (one patch): Sobel mean={}, Central diff mean={}, Horn mean={}".format(
            verification.get("sobel_mean"), verification.get("central_diff_mean"), verification.get("horn_mean")))
    lines.append("")
    lines.append("INTERPRETATION:")
    lines.append("Slopes in Costa Rica highlands are typically 0-30° (flatter valleys 0-10°,")
    lines.append("hills 10-25°, steep slopes 25-45°). If mean slope is >>30° or ~85°, check")
    lines.append("that DEM pixel size was converted from degrees to meters (geographic CRS).")
    lines.append("Sobel, central difference, and Horn should agree within a few degrees.")
    lines.append("=" * 60)

    text = "\n".join(lines)
    with open(report_path, "w") as f:
        f.write(text)
    print(f"  Saved: {report_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("Debug Slope Calculation")
    print("DEM: {}".format(DEM_PATH))
    print("")

    # 1. DEM inspection
    dem_info = inspect_dem(DEM_PATH)
    if dem_info is None:
        print("DEM not found or rasterio missing. Exiting.")
        sys.exit(1)
    pixel_size_x_m = dem_info["pixel_size_x_m"]
    pixel_size_y_m = dem_info["pixel_size_y_m"]

    # 2. GPS from Agriculture images
    print("")
    print("=" * 60)
    print("2. GPS FROM IMAGES (first 5 'Agriculture')")
    print("=" * 60)
    gps_list = load_gps_from_agriculture_images(INPUT_IMAGES_DIR, max_count=5)
    for path, lat, lon in gps_list:
        print(f"  {os.path.basename(path)}: ({lat:.6f}, {lon:.6f})")
    if not gps_list:
        print("  No images with 'Agriculture' in name and valid GPS found.")

    # 3. Sample DEM at those locations
    print("")
    print("=" * 60)
    print("3. SAMPLE DEM AT IMAGE LOCATIONS (5x5 window)")
    print("=" * 60)
    gps_samples = sample_dem_at_gps(dem_info, [(p, la, lo) for (p, la, lo) in gps_list], DEM_PATH)
    for s in gps_samples:
        print(f"  ({s['lat']:.6f}, {s['lon']:.6f})  pixel ({s['row']},{s['col']})  "
              f"elev={s['local_elev']:.1f} m  slope_mean={s['local_slope_mean']:.2f}°  slope_max={s['local_slope_max']:.2f}°")

    # 4. Full slope analysis
    slope_analysis = None
    if os.path.isfile(SLOPE_NPY):
        slope_analysis = analyze_slope_distribution(SLOPE_NPY, pixel_size_x_m, pixel_size_y_m)
    else:
        print("")
        print("4. SLOPE ANALYSIS: {} not found. Run Part 3 first.".format(SLOPE_NPY))

    # 5. Visualizations
    print("")
    print("=" * 60)
    print("5. VISUALIZATIONS")
    print("=" * 60)
    create_visualizations(dem_info, slope_analysis, gps_samples, DEBUG_OUTPUT_PNG)

    # 6. Verification (use center of DEM or first sample)
    verification = None
    if dem_info is not None and SCIPY_AVAILABLE:
        h, w = dem_info["elevation"].shape
        center_r, center_c = h // 2, w // 2
        if gps_samples:
            center_r, center_c = gps_samples[0]["row"], gps_samples[0]["col"]
        print("")
        print("=" * 60)
        print("6. CALCULATION VERIFICATION (Sobel vs Central diff vs Horn)")
        print("=" * 60)
        try:
            verification = verify_slope_calculation(
                dem_info["elevation"], pixel_size_x_m, pixel_size_y_m, center_r, center_c, size=10
            )
            print("  Sobel:        mean={}° max={}°".format(
                verification["sobel_mean"] if verification["sobel_mean"] is not None else "N/A",
                verification["sobel_max"] if verification["sobel_max"] is not None else "N/A"))
            print("  Central diff: mean={:.2f}° max={:.2f}°".format(
                verification["central_diff_mean"], verification["central_diff_max"]))
            print("  Horn:         mean={}° max={}°".format(
                verification["horn_mean"] if verification["horn_mean"] is not None else "N/A",
                verification["horn_max"] if verification["horn_max"] is not None else "N/A"))
        except Exception as e:
            print("  Error: {}".format(e))

    # 7. Report
    print("")
    print("=" * 60)
    print("7. SUMMARY REPORT")
    print("=" * 60)
    write_report(dem_info, gps_list, gps_samples, slope_analysis, verification, DEBUG_REPORT_TXT)
    print("Done.")


if __name__ == "__main__":
    main()
