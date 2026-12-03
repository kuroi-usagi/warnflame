"""
Part 4: 3D visualization of wildfire risk assessment.

Option 1 (PyVista): Interactive Python window — use --backend pyvista
Option 2 (Plotly): Interactive HTML file — default, use --output <path>.html
"""

import argparse
import os
import sys

import numpy as np

# Max grid size for performance (downsample if larger)
MAX_GRID = 1000


def _downsample(arr: np.ndarray, max_size: int = MAX_GRID) -> np.ndarray:
    """Downsample 2D array so both dimensions are <= max_size."""
    h, w = arr.shape
    if h <= max_size and w <= max_size:
        return arr
    step = max(1, max((h + max_size - 1) // max_size, (w + max_size - 1) // max_size))
    return arr[::step, ::step].copy()


def load_and_prepare(terrain_path: str, risk_path: str, max_size: int = MAX_GRID):
    """Load terrain and risk .npy; ensure same shape; downsample if needed."""
    terrain = np.load(terrain_path).astype(np.float64)
    risk = np.load(risk_path).astype(np.float64)

    if terrain.ndim != 2 or risk.ndim != 2:
        raise ValueError("Terrain and risk arrays must be 2D.")

    # Same shape (take min shape if different, e.g. after crop)
    min_h = min(terrain.shape[0], risk.shape[0])
    min_w = min(terrain.shape[1], risk.shape[1])
    terrain = terrain[:min_h, :min_w]
    risk = risk[:min_h, :min_w]

    terrain = _downsample(terrain, max_size)
    risk = _downsample(risk, max_size)
    return terrain, risk


def run_plotly(terrain: np.ndarray, risk: np.ndarray, output_path: str, z_scale: float = 10.0) -> None:
    """
    Create interactive 3D surface with Plotly and save as HTML.

    Args:
        z_scale: Vertical exaggeration factor (default 10x).
    """
    import plotly.graph_objects as go

    h, w = terrain.shape
    x = np.arange(w)
    y = np.arange(h)
    X, Y = np.meshgrid(x, y)

    # Apply vertical exaggeration
    z = np.nan_to_num(terrain, nan=0.0, posinf=0.0, neginf=0.0) * z_scale
    surfacecolor = np.nan_to_num(risk, nan=0.0, posinf=0.0, neginf=0.0)

    fig = go.Figure(
        data=[
            go.Surface(
                x=X,
                y=Y,
                z=z,
                surfacecolor=surfacecolor,
                colorscale="Hot",
                colorbar=dict(title="Risk score"),
            )
        ]
    )

    fig.update_layout(
        title="Wildfire risk 3D",
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Terrain",
            aspectmode="data",
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.2),
                center=dict(x=0, y=0, z=0),
            ),
        ),
        margin=dict(l=0, r=0, b=0, t=40),
    )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    fig.write_html(output_path)
    print(f"Saved: {output_path}")


def run_pyvista(terrain: np.ndarray, risk: np.ndarray) -> None:
    """Show interactive 3D terrain in a PyVista window."""
    try:
        import pyvista as pv
    except ImportError:
        print("PyVista is required for --backend pyvista. Install with: pip install pyvista", file=sys.stderr)
        sys.exit(1)

    h, w = terrain.shape
    # PyVista point order: first dim varies fastest (Fortran); grid (x,y,0) = terrain[y,x]
    z_flat = np.nan_to_num(terrain, nan=0.0, posinf=0.0, neginf=0.0).T.ravel(order="F")
    risk_flat = np.nan_to_num(risk, nan=0.0, posinf=0.0, neginf=0.0).T.ravel(order="F")

    grid = pv.UniformGrid()
    grid.dimensions = (w, h, 1)
    grid.spacing = (1.0, 1.0, 1.0)
    grid.origin = (0, 0, 0)
    grid.point_data["terrain"] = z_flat
    grid.point_data["risk_score"] = risk_flat

    # Warp by terrain to get 3D surface (scale Z for visibility)
    z_scale = max(1.0, (z_flat.max() - z_flat.min()) * 0.01) if z_flat.size else 1.0
    terrain_mesh = grid.warp_by_scalar("terrain", factor=z_scale)

    plotter = pv.Plotter()
    plotter.add_mesh(
        terrain_mesh,
        scalars="risk_score",
        cmap="hot",
        scalar_bar_args=dict(title="Risk score"),
        show_scalar_bar=True,
    )
    plotter.add_title("Wildfire risk 3D (PyVista)")
    plotter.show()


def main():
    default_dir = os.path.join(os.path.dirname(__file__) or ".", "output_3d")
    parser = argparse.ArgumentParser(
        description="Part 4: 3D visualization of terrain and wildfire risk."
    )
    parser.add_argument(
        "--terrain",
        default=os.path.join(default_dir, "hillshade.npy"),
        help="Path to terrain layer .npy (Z-axis), e.g. hillshade or slope_deg",
    )
    parser.add_argument(
        "--risk",
        default=os.path.join(default_dir, "risk_map.npy"),
        help="Path to risk map .npy (surface color)",
    )
    parser.add_argument(
        "--output",
        default="wildfire_risk_3d.html",
        help="Output HTML path (Plotly backend)",
    )
    parser.add_argument(
        "--backend",
        choices=("plotly", "pyvista"),
        default="plotly",
        help="plotly = save HTML; pyvista = interactive window",
    )
    parser.add_argument(
        "--max-grid",
        type=int,
        default=MAX_GRID,
        help=f"Downsample so grid side is at most this (default {MAX_GRID})",
    )
    parser.add_argument(
        "--z-scale",
        type=float,
        default=10.0,
        help="Vertical exaggeration factor (default 10)",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.terrain):
        print(f"Terrain file not found: {args.terrain}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(args.risk):
        print(f"Risk file not found: {args.risk}", file=sys.stderr)
        sys.exit(1)

    terrain, risk = load_and_prepare(args.terrain, args.risk, max_size=args.max_grid)
    print(f"Grid shape: {terrain.shape}")

    if args.backend == "pyvista":
        run_pyvista(terrain, risk)
    else:
        run_plotly(terrain, risk, args.output, z_scale=args.z_scale)


if __name__ == "__main__":
    main()
