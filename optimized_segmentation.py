"""
PART 1: Vegetation Detection Pipeline

  - 1.1 Segmentation: SegFormer-b0 pre-trained (lightweight, fast). See README.md.
  - 1.2 Video: Frame skipping (FRAME_SKIP) to reduce load.
  - 1.3 Density: Option A — vegetation pixels / total pixels per tile (0–1). NDVI planned when NIR camera available.
  - 1.4 Store for 3D: GeoTIFF (GIS) + NumPy .npy (Python/3D). See save_density_map_* and density_maps/.

Run (from project root, with your venv activated):
  python optimized_segmentation.py

Resume: Re-run the same command after a crash/kill; already-processed images are skipped automatically.
Force reprocess (do not skip existing): WARNFLAME_RESUME=0 python optimized_segmentation.py
Start from 17th image (and overwrite): WARNFLAME_START_FROM_INDEX=16 WARNFLAME_RESUME=0 python optimized_segmentation.py
Faster GeoTIFF (no compression; larger files): WARNFLAME_GEOTIFF_FAST=1 python ...
Combine options: WARNFLAME_GEOTIFF_FAST=1 WARNFLAME_RESUME=0 python ...   (fast GeoTIFF + reprocess all)
Perf test with fast GeoTIFF: WARNFLAME_GEOTIFF_FAST=1 WARNFLAME_PERF_TEST=1 python ...

Performance test (timing breakdown on one image):
  WARNFLAME_PERF_TEST=1 python optimized_segmentation.py

Faster GeoTIFF writes (larger files):
  WARNFLAME_GEOTIFF_FAST=1 python optimized_segmentation.py
"""
import os
import sys
import time
import warnings
import cv2
import torch
import numpy as np
import torch.nn.functional as F
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
import gc

# Try importing rasterio for GeoTIFF support (optional dependency)
try:
    import rasterio
    from rasterio.transform import from_bounds
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False
    print("Warning: rasterio not installed. GeoTIFF export will be disabled.")
    print("Install with: pip install rasterio")

# === SETTINGS (Part 1) ===
TILE_SIZE = 20
LOW_THRESH = 0.3
HIGH_THRESH = 0.7
RESIZE_DIM = (512, 512)
FRAME_SKIP = 3   # Part 1.2: process every Nth frame in video (reduces load, still smooth)

# Speed optimizations
USE_FP16 = True   # Half precision on GPU (faster, less VRAM). Ignored on CPU.
BATCH_SIZE = 4    # Process this many images at once in process_batch_images (GPU only; 1 = no batching).
# PyTorch 2+: compile model for ~10-30% faster inference on GPU. On CPU (e.g. Mac) inductor often fails (C++ toolchain), so we only compile when CUDA is available.
USE_TORCH_COMPILE = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Part 1.1: SegFormer-b0 pre-trained — lightweight, fast, good for prototype (NDVI later with NIR camera)
segformer_image_processor = SegformerImageProcessor.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512"
)
model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512").to(device)
if USE_FP16 and device.type == "cuda":
    model = model.half()
    print("Using FP16 (half precision) for faster inference.")
model.eval()
# Only use torch.compile on CUDA; on CPU (e.g. macOS) it can fail with C++ compiler/header errors.
if USE_TORCH_COMPILE and device.type == "cuda" and hasattr(torch, "compile") and callable(getattr(torch, "compile", None)):
    try:
        model = torch.compile(model, mode="reduce-overhead")
        print("Using torch.compile for faster inference (PyTorch 2+).")
    except Exception as e:
        print(f"torch.compile skipped: {e}")

# === CLASS DEFINITIONS ===
VEGETATION_CLASSES = {4, 9, 17, 124, 125, 130}
EXCLUSION_CLASSES = {0, 5, 9, 11, 12, 13, 14, 15, 23, 24, 26, 27, 28, 29, 30, 31, 32, 33, 96, 97, 98, 113, 125}


def get_vegetation_mask(frame_rgb: np.ndarray) -> np.ndarray:
    """
    Extract vegetation mask: SegFormer (Part 1.1) + HSV, then combine. Replace with NDVI when NIR available (Part 1.3 Option C).

    args:
        frame_rgb: RGB image (H, W, 3)
    returns:
        binary mask (H, W) with 255 = vegetation, 0 = non-vegetation
    """
    orig_h, orig_w = frame_rgb.shape[:2]

    resized = cv2.resize(frame_rgb, RESIZE_DIM)

    with torch.inference_mode():
        inputs = segformer_image_processor(images=resized, return_tensors="pt").to(device)
        if USE_FP16 and device.type == "cuda":
            inputs = {k: v.half() for k, v in inputs.items()}
        outputs = model(**inputs)
        logits = outputs.logits

    upsampled_logits = F.interpolate(logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
    mask = torch.argmax(upsampled_logits, dim=1)[0].cpu().numpy()

    vegetation_mask = np.isin(mask, list(VEGETATION_CLASSES))
    exclusion_mask = np.isin(mask, list(EXCLUSION_CLASSES))
    ai_mask = np.where(vegetation_mask & ~exclusion_mask, 255, 0).astype(np.uint8)

    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    lower_green = np.array([35, 40, 40])
    upper_green = np.array([90, 255, 255])
    hsv_mask = cv2.inRange(hsv, lower_green, upper_green)

    lower_water = np.array([70, 20, 20])
    upper_water = np.array([100, 255, 255])
    water_mask = cv2.inRange(hsv, lower_water, upper_water)

    combined_mask = cv2.bitwise_or(ai_mask, hsv_mask)
    combined_mask = cv2.bitwise_and(combined_mask, cv2.bitwise_not(water_mask))

    del inputs, outputs, logits, upsampled_logits, mask
    # Don't empty_cache here — too slow when processing many images; caller does it periodically.

    return combined_mask


def get_vegetation_mask_batch(images_rgb: list) -> list:
    """
    Run SegFormer on a batch of images (same pipeline as get_vegetation_mask).
    Much faster than calling get_vegetation_mask repeatedly when processing many images.

    args:
        images_rgb: list of RGB images (H, W, 3), can be different sizes.
    returns:
        list of binary masks (same length as images_rgb).
    """
    if not images_rgb:
        return []

    orig_sizes = [im.shape[:2] for im in images_rgb]
    resized_list = [cv2.resize(im, RESIZE_DIM) for im in images_rgb]

    with torch.inference_mode():
        inputs = segformer_image_processor(images=resized_list, return_tensors="pt").to(device)
        if USE_FP16 and device.type == "cuda":
            inputs = {k: v.half() for k, v in inputs.items()}
        outputs = model(**inputs)
        logits = outputs.logits  # (B, C, h, w)

    masks = []
    for i in range(len(images_rgb)):
        orig_h, orig_w = orig_sizes[i]
        up = F.interpolate(logits[i : i + 1], size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        mask = torch.argmax(up, dim=1)[0].cpu().numpy()

        vegetation_mask = np.isin(mask, list(VEGETATION_CLASSES))
        exclusion_mask = np.isin(mask, list(EXCLUSION_CLASSES))
        ai_mask = np.where(vegetation_mask & ~exclusion_mask, 255, 0).astype(np.uint8)

        frame_bgr = cv2.cvtColor(images_rgb[i], cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        lower_green = np.array([35, 40, 40])
        upper_green = np.array([90, 255, 255])
        hsv_mask = cv2.inRange(hsv, lower_green, upper_green)
        lower_water = np.array([70, 20, 20])
        upper_water = np.array([100, 255, 255])
        water_mask = cv2.inRange(hsv, lower_water, upper_water)

        combined = cv2.bitwise_or(ai_mask, hsv_mask)
        combined = cv2.bitwise_and(combined, cv2.bitwise_not(water_mask))
        masks.append(combined)

    del inputs, outputs, logits
    return masks


def calculate_vegetation_density_map(vegetation_mask: np.ndarray, window_size: int = TILE_SIZE, method: str = "tiled") -> np.ndarray:
    """
    Part 1.3 Option A: vegetation pixels / total pixels per tile (or sliding window). Returns 0–1 density map for 3D/risk.
    
    args:
        vegetation_mask: binary mask (H, W) with 255 = vegetation, 0 = non-vegetation
        window_size: size of sliding window or tile in pixels
        method: "tiled" (non-overlapping tiles) or "sliding" (overlapping sliding window)
    returns:
        density_map: float array (H, W) with values 0.0-1.0 representing vegetation density
    """
    h, w = vegetation_mask.shape
    
    # Convert mask to binary (0 or 1)
    binary_mask = (vegetation_mask > 0).astype(np.float32)
    
    if method == "tiled":
        # Non-overlapping tiles (faster, blocky)
        pad_h = (window_size - h % window_size) % window_size
        pad_w = (window_size - w % window_size) % window_size
        
        padded_mask = np.pad(binary_mask, ((0, pad_h), (0, pad_w)), mode="constant")
        
        new_h, new_w = padded_mask.shape
        tiles_h, tiles_w = new_h // window_size, new_w // window_size
        
        # Reshape into tiles
        tiled = padded_mask.reshape(tiles_h, window_size, tiles_w, window_size).swapaxes(1, 2)
        
        # Calculate density per tile
        density_per_tile = tiled.sum(axis=(2, 3)) / (window_size * window_size)
        
        # Upsample back to original size
        density_map = np.repeat(np.repeat(density_per_tile, window_size, axis=0), window_size, axis=1)
        
        # Remove padding
        density_map = density_map[:h, :w]
        
    elif method == "sliding":
        # Overlapping sliding window (smoother, slower)
        density_map = np.zeros((h, w), dtype=np.float32)
        
        # Pad for edge handling
        pad = window_size // 2
        padded_mask = np.pad(binary_mask, pad, mode="edge")
        
        # Sliding window average
        kernel = np.ones((window_size, window_size), dtype=np.float32) / (window_size * window_size)
        
        # Convolve to get local density
        density_map = cv2.filter2D(padded_mask, -1, kernel)[pad:h+pad, pad:w+pad]
        
    else:
        raise ValueError(f"Unknown method: {method}. Use 'tiled' or 'sliding'")
    
    return density_map


def save_density_map_geotiff(density_map: np.ndarray, output_path: str, 
                              bounds: tuple = None, crs: str = None) -> bool:
    """
    Part 1.4 Format 1: Save vegetation density as GeoTIFF (georeferenced for GIS / overlay on DEM).
    
    args:
        density_map: float array (H, W) with values 0.0-1.0
        output_path: path to save GeoTIFF file
        bounds: optional tuple (min_x, min_y, max_x, max_y) in geographic coordinates
        crs: optional coordinate reference system (e.g., "EPSG:4326" for WGS84)
    returns:
        True if successful, False otherwise
    """
    if not RASTERIO_AVAILABLE:
        print(f"Error: rasterio not available. Cannot save GeoTIFF to {output_path}")
        return False
    
    h, w = density_map.shape
    
    # Default transform if bounds not provided (will need to be set manually in GIS)
    if bounds is None:
        # Create identity transform (pixel coordinates)
        transform = rasterio.transform.from_bounds(0, 0, w, h, w, h)
    else:
        min_x, min_y, max_x, max_y = bounds
        transform = from_bounds(min_x, min_y, max_x, max_y, w, h)
    
    # Default CRS if not provided
    if crs is None:
        crs = "EPSG:4326"  # WGS84
    
    try:
        with rasterio.open(
            output_path,
            'w',
            driver='GTiff',
            height=h,
            width=w,
            count=1,
            dtype=density_map.dtype,
            crs=crs,
            transform=transform,
            compress=None if os.environ.get("WARNFLAME_GEOTIFF_FAST") else "lzw"
        ) as dst:
            dst.write(density_map, 1)
        
        print(f"Saved GeoTIFF: {output_path}")
        return True
    except Exception as e:
        print(f"Error saving GeoTIFF: {e}")
        return False


def save_density_map_numpy(density_map: np.ndarray, output_path: str) -> bool:
    """
    Part 1.4 Format 2: Save vegetation density as .npy for Python 3D visualization and risk (same grid as DEM).
    
    args:
        density_map: float array (H, W) with values 0.0-1.0
        output_path: path to save .npy file
    returns:
        True if successful, False otherwise
    """
    try:
        np.save(output_path, density_map)
        print(f"Saved NumPy array: {output_path}")
        return True
    except Exception as e:
        print(f"Error saving NumPy array: {e}")
        return False


def generate_heatmap_vectorized(vegetation_mask: np.ndarray, tile_size: int = TILE_SIZE) -> np.ndarray:
    """
    Generate risk heatmap using VECTORIZED operations.

    args:
        vegetation_mask: binary mask (H, W)
        tile_size: size of tiles in pixels
    returns:
        RGB heatmap (H, W, 3)
    """
    h, w = vegetation_mask.shape

    pad_h = (tile_size - h % tile_size) % tile_size
    pad_w = (tile_size - w % tile_size) % tile_size

    padded_mask = np.pad(vegetation_mask, ((0, pad_h), (0, pad_w)), mode="constant")

    # Reshape into tiles using VECTORIzED
    new_h, new_w = padded_mask.shape
    tiles_h, tiles_w = new_h // tile_size, new_w // tile_size

    # Reshape: (H, W) -> (tiles_h, tile_size, tiles_w, tile_size) -> (tiles_h, tiles_w, tile_size, tile_size)
    tiled = padded_mask.reshape(tiles_h, tile_size, tiles_w, tile_size).swapaxes(1, 2)

    # Part 1.3 Option A: veg_ratio = vegetation pixels / total pixels per tile
    veg_ratio = (tiled > 0).sum(axis=(2, 3)) / (tile_size * tile_size)

    # Assign colors based on thresholds (VECTORIZED!)
    color_map = np.zeros((tiles_h, tiles_w, 3), dtype=np.uint8)

    # Red = low vegetation (high risk)
    color_map[veg_ratio < LOW_THRESH] = [255, 0, 0]
    # Yellow = medium
    color_map[(veg_ratio >= LOW_THRESH) & (veg_ratio < HIGH_THRESH)] = [255, 255, 0]
    # Green = dense vegetation
    color_map[veg_ratio >= HIGH_THRESH] = [0, 255, 0]

    # Upsample back to original image size
    heatmap = np.repeat(np.repeat(color_map, tile_size, axis=0), tile_size, axis=1)

    # Remove padding
    heatmap = heatmap[:h, :w]

    return heatmap


def run_performance_test(image_path: str, num_warmup: int = 1, num_runs: int = 2) -> dict:
    """
    Run a timed breakdown on one image to find bottlenecks. No quality change.
    Set WARNFLAME_PERF_TEST=1 and run the script to execute this on the first available image.

    args:
        image_path: path to one image
        num_warmup: number of warmup runs (not counted)
        num_runs: number of timed runs (report average)
    returns:
        dict of stage -> seconds (average)
    """
    if not os.path.isfile(image_path):
        print(f"Performance test: file not found: {image_path}")
        return {}

    img = cv2.imread(image_path)
    if img is None:
        print(f"Performance test: could not read {image_path}")
        return {}
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = img_rgb.shape[:2]

    times = {
        "load_image": [],
        "model_forward": [],
        "postprocess_mask": [],
        "heatmap": [],
        "density_map": [],
        "save_heatmap": [],
        "save_npy": [],
        "save_geotiff": [],
    }

    for run in range(num_warmup + num_runs):
        t0 = time.perf_counter()
        _ = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(_, cv2.COLOR_BGR2RGB)
        t1 = time.perf_counter()
        if run >= num_warmup:
            times["load_image"].append(t1 - t0)

        # Model forward only
        resized = cv2.resize(img_rgb, RESIZE_DIM)
        with torch.inference_mode():
            inputs = segformer_image_processor(images=resized, return_tensors="pt").to(device)
            if USE_FP16 and device.type == "cuda":
                inputs = {k: v.half() for k, v in inputs.items()}
            _t = time.perf_counter()
            outputs = model(**inputs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if run >= num_warmup:
                times["model_forward"].append(time.perf_counter() - _t)
            logits = outputs.logits
        up = F.interpolate(logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        mask = torch.argmax(up, dim=1)[0].cpu().numpy()

        # Postprocess (veg + HSV)
        _t = time.perf_counter()
        vegetation_mask = np.isin(mask, list(VEGETATION_CLASSES))
        exclusion_mask = np.isin(mask, list(EXCLUSION_CLASSES))
        ai_mask = np.where(vegetation_mask & ~exclusion_mask, 255, 0).astype(np.uint8)
        frame_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        hsv_mask = cv2.inRange(hsv, np.array([35, 40, 40]), np.array([90, 255, 255]))
        water_mask = cv2.inRange(hsv, np.array([70, 20, 20]), np.array([100, 255, 255]))
        veg_mask = cv2.bitwise_and(cv2.bitwise_or(ai_mask, hsv_mask), cv2.bitwise_not(water_mask))
        if run >= num_warmup:
            times["postprocess_mask"].append(time.perf_counter() - _t)

        _t = time.perf_counter()
        heatmap = generate_heatmap_vectorized(veg_mask, TILE_SIZE)
        if run >= num_warmup:
            times["heatmap"].append(time.perf_counter() - _t)

        _t = time.perf_counter()
        density_map = calculate_vegetation_density_map(veg_mask, window_size=TILE_SIZE, method="tiled")
        if run >= num_warmup:
            times["density_map"].append(time.perf_counter() - _t)

        # Saves (only time on last run to avoid disk variance)
        if run >= num_warmup and (run - num_warmup) == num_runs - 1:
            tmp_dir = os.path.join(os.path.dirname(image_path) or ".", "_perf_tmp")
            os.makedirs(tmp_dir, exist_ok=True)
            base = os.path.splitext(os.path.basename(image_path))[0]
            _t = time.perf_counter()
            cv2.imwrite(os.path.join(tmp_dir, f"{base}_heatmap.jpg"), cv2.cvtColor(cv2.addWeighted(heatmap, 0.4, img_rgb, 0.6, 0), cv2.COLOR_RGB2BGR))
            times["save_heatmap"].append(time.perf_counter() - _t)
            _t = time.perf_counter()
            np.save(os.path.join(tmp_dir, f"{base}_density.npy"), density_map)
            times["save_npy"].append(time.perf_counter() - _t)
            if RASTERIO_AVAILABLE:
                _t = time.perf_counter()
                save_density_map_geotiff(density_map, os.path.join(tmp_dir, f"{base}_density.tif"))
                times["save_geotiff"].append(time.perf_counter() - _t)
            try:
                for f in os.listdir(tmp_dir):
                    os.remove(os.path.join(tmp_dir, f))
                os.rmdir(tmp_dir)
            except Exception:
                pass

    # Build report
    result = {}
    for k, v in times.items():
        if v and isinstance(v, list) and len(v) > 0:
            result[k] = sum(v) / len(v)
        else:
            result[k] = 0.0

    total = sum(result.values())
    print("\n" + "=" * 60)
    print("PERFORMANCE TEST (per image, average of {} run(s))".format(num_runs))
    print("=" * 60)
    print(f"  Image: {image_path}  ({orig_h}x{orig_w})")
    print(f"  Device: {device}")
    print("-" * 60)
    for stage in ["load_image", "model_forward", "postprocess_mask", "heatmap", "density_map", "save_heatmap", "save_npy", "save_geotiff"]:
        s = result.get(stage, 0)
        pct = (100 * s / total) if total else 0
        bar = "█" * int(pct / 2) + "░" * (50 - int(pct / 2))
        print(f"  {stage:20s} {s:6.2f}s  ({pct:5.1f}%)  {bar}")
    print("-" * 60)
    print(f"  {'TOTAL':20s} {total:6.2f}s")
    print("=" * 60)
    if result.get("model_forward", 0) > total * 0.7:
        print("  → Bottleneck: model inference. Try GPU, torch.compile, or smaller RESIZE_DIM.")
    elif result.get("save_geotiff", 0) > total * 0.2 and not os.environ.get("WARNFLAME_GEOTIFF_FAST"):
        print("  → GeoTIFF write is slow. Set env WARNFLAME_GEOTIFF_FAST=1 for faster save (larger file).")
    print()
    return result


def process_image(image_path: str, output_path: str, 
                 save_density_maps: bool = True,
                 density_output_dir: str = None,
                 gps_bounds: tuple = None,
                 gps_crs: str = None):
    """
    Process a single image and optionally save vegetation density maps.

    args:
        image_path: path to the image
        output_path: path to the output heatmap image
        save_density_maps: if True, save density maps as GeoTIFF and NumPy array
        density_output_dir: directory to save density maps (default: same as output_path dir)
        gps_bounds: optional tuple (min_x, min_y, max_x, max_y) for GeoTIFF georeferencing
        gps_crs: optional coordinate reference system (e.g., "EPSG:4326")
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"Could not read {image_path}")
        return

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Get vegetation mask
    veg_mask = get_vegetation_mask(img_rgb)

    # Generate heatmap (vectorized - super fast!)
    heatmap = generate_heatmap_vectorized(veg_mask, TILE_SIZE)

    # Blend with original
    blended = cv2.addWeighted(heatmap, 0.4, img_rgb, 0.6, 0)
    blended_bgr = cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)

    # Save heatmap image
    cv2.imwrite(output_path, blended_bgr)
    print(f"Saved heatmap: {output_path}")

    # Calculate and save density maps
    if save_density_maps:
        density_map = calculate_vegetation_density_map(veg_mask, window_size=TILE_SIZE, method="tiled")
        
        # Determine output directory
        if density_output_dir is None:
            density_output_dir = os.path.dirname(output_path) or "."
        os.makedirs(density_output_dir, exist_ok=True)
        
        # Generate base filename
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        
        # Save as NumPy array
        numpy_path = os.path.join(density_output_dir, f"{base_name}_density.npy")
        save_density_map_numpy(density_map, numpy_path)
        
        # Save as GeoTIFF
        geotiff_path = os.path.join(density_output_dir, f"{base_name}_density.tif")
        save_density_map_geotiff(density_map, geotiff_path, bounds=gps_bounds, crs=gps_crs)


def process_video(input_path: str, output_path: str, frame_skip: int = FRAME_SKIP,
                 save_density_maps: bool = True,
                 density_output_dir: str = None,
                 gps_bounds: tuple = None,
                 gps_crs: str = None):
    """
    Process video with frame skipping and optimizations.

    args: 
        input_path: path to the input video
        output_path: path to the output video
        frame_skip: number of frames to skip
        save_density_maps: if True, save density maps for each processed frame
        density_output_dir: directory to save density maps (default: same as output_path dir)
        gps_bounds: optional tuple (min_x, min_y, max_x, max_y) for GeoTIFF georeferencing
        gps_crs: optional coordinate reference system (e.g., "EPSG:4326")
    """
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps / frame_skip, (width, height))

    # Setup density map output directory
    if save_density_maps:
        if density_output_dir is None:
            density_output_dir = os.path.join(os.path.dirname(output_path) or ".", "density_maps")
        os.makedirs(density_output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(input_path))[0]

    frame_idx = 0
    processed_count = 0

    print(f"🎬 Processing video: {total_frames} frames @ {fps} fps")
    print(f"Frame skip: {frame_skip} (processing every {frame_skip}th frame)")

    while cap.isOpened():
        ret, frame_bgr = cap.read()
        if not ret:
            break

        # Skip frames
        if frame_idx % frame_skip != 0:
            frame_idx += 1
            continue

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # Process frame
        veg_mask = get_vegetation_mask(frame_rgb)
        heatmap = generate_heatmap_vectorized(veg_mask, TILE_SIZE)
        blended = cv2.addWeighted(heatmap, 0.4, frame_rgb, 0.6, 0)

        out.write(cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))

        # Save density maps for this frame
        if save_density_maps:
            density_map = calculate_vegetation_density_map(veg_mask, window_size=TILE_SIZE, method="tiled")
            
            # Save as NumPy array
            numpy_path = os.path.join(density_output_dir, f"{base_name}_frame_{frame_idx:06d}_density.npy")
            save_density_map_numpy(density_map, numpy_path)
            
            # Save as GeoTIFF
            geotiff_path = os.path.join(density_output_dir, f"{base_name}_frame_{frame_idx:06d}_density.tif")
            save_density_map_geotiff(density_map, geotiff_path, bounds=gps_bounds, crs=gps_crs)

        processed_count += 1
        frame_idx += 1

        if processed_count % 10 == 0:
            progress = (frame_idx / total_frames) * 100
            print(f"Progress: {progress:.1f}% ({processed_count} frames processed)")

        # Memory cleanup every 50 frames
        if processed_count % 50 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    cap.release()
    out.release()
    print(f"Video saved to {output_path}")
    if save_density_maps:
        print(f"Density maps saved to {density_output_dir}")


def process_batch_images(input_folder: str, output_folder: str,
                        save_density_maps: bool = True,
                        gps_bounds: tuple = None,
                        gps_crs: str = None,
                        resume: bool = True,
                        start_from_index: int = None):
    """
    Process all images in a folder. Uses batched inference when BATCH_SIZE > 1 and GPU is available.

    args:
        input_folder: path to the input folder
        output_folder: path to the output folder
        save_density_maps: if True, save density maps for each image
        gps_bounds: optional tuple (min_x, min_y, max_x, max_y) for GeoTIFF georeferencing
        gps_crs: optional coordinate reference system (e.g., "EPSG:4326")
        resume: if True, skip images that already have a heatmap output (safe to re-run after kill/crash)
        start_from_index: if set (0-based), only process from this image onward (e.g. 16 = 17th image).
                          Use when old runs left all files present but you want to re-run from a given index.
    """
    os.makedirs(output_folder, exist_ok=True)
    density_folder = os.path.join(output_folder, "density_maps") if save_density_maps else None

    image_files = [f for f in os.listdir(input_folder)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    image_files.sort()

    if start_from_index is not None and start_from_index > 0:
        image_files = image_files[start_from_index:]
        print(f"Starting from index {start_from_index} ({len(image_files)} images from that point).")

    # Resume: skip images that already have heatmap output
    if resume:
        todo = []
        for f in image_files:
            heatmap_path = os.path.join(output_folder, f"heatmap_{f}")
            if not os.path.isfile(heatmap_path):
                todo.append(f)
        skipped = len(image_files) - len(todo)
        if skipped:
            print(f"Resume: skipping {skipped} already processed image(s), {len(todo)} remaining.")
        image_files = todo

    n = len(image_files)
    if n == 0:
        print("Nothing to process (all done or no images). Use WARNFLAME_RESUME=0 to reprocess and overwrite.")
        return
    print(f"Found {n} images to process")
    # On CPU, process one image at a time to reduce memory and avoid OOM kill
    effective_batch = 1 if device.type != "cuda" else BATCH_SIZE
    use_batch = effective_batch > 1 and device.type == "cuda"
    if use_batch:
        print(f"Using batched inference (batch size={BATCH_SIZE}) for speed.")
    elif device.type != "cuda":
        print("Using single-image mode on CPU to reduce memory use.")

    processed = 0
    for start in range(0, n, effective_batch):
        batch_files = image_files[start : start + effective_batch]
        chunk = []
        for filename in batch_files:
            input_path = os.path.join(input_folder, filename)
            img = cv2.imread(input_path)
            if img is None:
                print(f"Could not read {input_path}, skipping.")
                continue
            chunk.append((filename, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))

        if not chunk:
            continue

        filenames, chunk_rgb = zip(*chunk)
        filenames = list(filenames)
        chunk_rgb = list(chunk_rgb)

        if use_batch and len(chunk_rgb) > 1:
            veg_masks = get_vegetation_mask_batch(chunk_rgb)
        else:
            veg_masks = [get_vegetation_mask(im) for im in chunk_rgb]

        for idx in range(len(veg_masks)):
            filename = filenames[idx]
            veg_mask = veg_masks[idx]
            img_rgb = chunk_rgb[idx]
            output_path = os.path.join(output_folder, f"heatmap_{filename}")
            base_name = os.path.splitext(filename)[0]

            heatmap = generate_heatmap_vectorized(veg_mask, TILE_SIZE)
            blended = cv2.addWeighted(heatmap, 0.4, img_rgb, 0.6, 0)
            cv2.imwrite(output_path, cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))
            processed += 1
            print(f"[{processed}/{n}] Saved heatmap: {output_path}")

            if save_density_maps:
                os.makedirs(density_folder, exist_ok=True)
                density_map = calculate_vegetation_density_map(veg_mask, window_size=TILE_SIZE, method="tiled")
                save_density_map_numpy(density_map, os.path.join(density_folder, f"{base_name}_density.npy"))
                save_density_map_geotiff(density_map, os.path.join(density_folder, f"{base_name}_density.tif"),
                                         bounds=gps_bounds, crs=gps_crs)
            # Free references to reduce peak memory before next image
            del heatmap, blended, veg_mask, img_rgb
            if save_density_maps:
                del density_map

        del chunk_rgb, veg_masks
        # Aggressive GC on CPU to avoid OOM kill
        gc.collect()
        if device.type != "cuda":
            gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if use_batch and start > 0 and (start // effective_batch) % 5 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Batch complete: {processed} images processed.")


if __name__ == "__main__":
    # Example usage
    INPUT_FOLDER = "input_images"
    OUTPUT_FOLDER = "processed"

    # Optional: run performance test on first image to see where time is spent
    if os.environ.get("WARNFLAME_PERF_TEST"):
        if os.path.exists(INPUT_FOLDER):
            first = next(
                (os.path.join(INPUT_FOLDER, f) for f in sorted(os.listdir(INPUT_FOLDER))
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))),
                None
            )
            if first:
                run_performance_test(first, num_warmup=1, num_runs=2)
        else:
            print("WARNFLAME_PERF_TEST=1 but input folder not found; skipping perf test.")

    # Process images
    # Optional: WARNFLAME_START_FROM_INDEX=16 (start from 17th image); WARNFLAME_RESUME=0 (overwrite, do not skip existing)
    if os.path.exists(INPUT_FOLDER):
        print("=" * 50)
        print("Starting image processing")
        print("=" * 50)
        start_from = os.environ.get("WARNFLAME_START_FROM_INDEX")
        start_from_index = int(start_from.strip()) if start_from and start_from.strip() else None
        resume = os.environ.get("WARNFLAME_RESUME", "1").strip() != "0"
        process_batch_images(INPUT_FOLDER, OUTPUT_FOLDER, resume=resume, start_from_index=start_from_index)

    # Process video
    INPUT_VIDEO = "input_video.mp4"
    OUTPUT_VIDEO = "output_heatmap_video.mp4"

    if os.path.exists(INPUT_VIDEO):
        print("\n" + "=" * 50)
        print("Starting video processing")
        print("=" * 50)
        process_video(INPUT_VIDEO, OUTPUT_VIDEO, frame_skip=3)

    print("\nAll processing complete!")