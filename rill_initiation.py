#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Spyder script for synthetic rill-initiation experiment in Landlab.

Setup:
- RasterModelGrid: 80 x 130 nodes at 0.05 m spacing (4.0 x 6.5 m)
- Plane slope: 10 degrees
- Spatially correlated initial roughness (correlation length in metres)
- Upper edge open; it is lowered together with the slope above it
- Left, right, and bottom edges closed
- KinwaveImplicitOverlandFlow, runoff stops after rain_duration
- DepthSlopeProductErosion (detachment only, no deposition)
- LinearDiffuser, active only while it rains (rain-splash creep)
- Grid test: is the rill spacing independent of dx?
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks
from tqdm import trange

from landlab import RasterModelGrid
from landlab.components import (
    DepthSlopeProductErosion,
    KinwaveImplicitOverlandFlow,
    LinearDiffuser,
)
from landlab.grid.mappers import map_link_vector_components_to_node
from landlab.plot import imshow_grid


# %%
# =============================================================================
# PARAMETERS
# =============================================================================

n = 0.5                  # Manning roughness coefficient, s/m^(1/3)
dep_exp = 5.0 / 3.0      # depth exponent
R = 50.0                 # runoff rate, mm/hr

k_e = 1.0e-6             # erosion coefficient, (m/s)/Pa
tau_c = 3.0              # critical shear stress, Pa
D = 1.0e-6               # splash diffusivity while raining, m^2/s (assumed,
                         # not calibrated; does not remove the dx dependence)

# Run-control parameters
rain_duration = 240.0    # runoff stops after this time, s
run_time = 480.0         # total run time, s
dt = 8.0                 # time step, s

# Geometry
length_y = 4.0           # slope length, m
length_x = 6.5           # slope width, m
dx = 0.05                # grid spacing, m
slope_angle = 10.0       # degrees
slope = np.tan(np.radians(slope_angle))

# Initial roughness
roughness = 0.002        # standard deviation, m
corr_length = 0.075      # Gaussian filter sigma, m
seed = 0
dx_noise = 0.0125        # noise is built once at this spacing, then sampled

# Grid test (takes about a minute); set to False to skip it
run_grid_test = True
grid_test_dx = [0.1, 0.05, 0.025]


# %%
# =============================================================================
# FUNCTIONS
# =============================================================================

def slope_magnitude_at_node(grid, elev):
    # Calculate gradient in elevation at each link
    grad_at_link = grid.calc_grad_at_link(elev)

    # Set gradient to zero on inactive links
    grad_at_link[grid.status_at_link != grid.BC_LINK_IS_ACTIVE] = 0.0

    # Map link gradients to x and y components at nodes
    slp_x, slp_y = map_link_vector_components_to_node(grid, grad_at_link)

    # Slope magnitude
    slp_mag = (slp_x * slp_x + slp_y * slp_y) ** 0.5

    return slp_mag, slp_x, slp_y


def lower_open_edge(grid, elev):
    # Keep the open (upper) edge one plane-slope step below the row next to
    # it. If it stays fixed, that row erodes below it and a pit forms.
    z = elev.reshape(grid.shape)
    z[-1, :] = z[-2, :] - slope * grid.dx


def make_grid(dx, seed=seed):
    # The same physical roughness is used for every dx: the noise is built
    # on a fine grid and sampled at the nodes of the model grid.
    stride = int(round(dx / dx_noise))
    if not np.isclose(stride * dx_noise, dx):
        raise ValueError("dx must be a multiple of dx_noise")

    grid = RasterModelGrid(
        (int(round(length_y / dx)), int(round(length_x / dx))),
        dx,
    )
    elev = grid.add_zeros("topographic__elevation", at="node")

    # Highest elevation at the lower edge, lowest at the upper edge
    elev[:] = slope * (grid.y_of_node.max() - grid.y_of_node)

    if roughness > 0.0:
        rng = np.random.RandomState(seed)
        noise = rng.randn(
            int(round(length_y / dx_noise)),
            int(round(length_x / dx_noise)),
        )
        noise = gaussian_filter(noise, sigma=corr_length / dx_noise)
        noise -= np.mean(noise)
        noise *= roughness / np.std(noise)
        elev += noise[::stride, ::stride].ravel()

    # Upper edge (low elevation) open, all other edges closed
    grid.set_closed_boundaries_at_grid_edges(
        right_is_closed=True,
        top_is_closed=False,
        left_is_closed=True,
        bottom_is_closed=True,
    )
    lower_open_edge(grid, elev)

    return grid, elev


def run_model(grid, elev, D=D, run_time=run_time, progress=True):
    # Run flow, erosion and splash; elev is changed in place
    slp_mag, _, _ = slope_magnitude_at_node(grid, elev)
    grid.add_field("slope_magnitude", slp_mag, at="node", clobber=True)

    olflow = KinwaveImplicitOverlandFlow(
        grid,
        runoff_rate=R,
        roughness=n,
        depth_exp=dep_exp,
        changing_topo=True,
    )
    dspe = DepthSlopeProductErosion(
        grid,
        k_e=k_e,
        tau_crit=tau_c,
        slope="slope_magnitude",
    )
    diffuser = LinearDiffuser(grid, linear_diffusivity=D) if D > 0.0 else None

    depth = grid.at_node["surface_water__depth"]
    flow_erosion = np.zeros(grid.number_of_nodes)
    out = {}

    for i in trange(int(round(run_time / dt)), disable=not progress):
        raining = i * dt < rain_duration

        # Calculate overland flow
        olflow.runoff_rate = R if raining else 0.0
        olflow.run_one_step(dt)

        # Erode using current water depth and current slope field
        dspe.run_one_step(dt)
        flow_erosion += dspe._E * dt

        # Keep the state at the last rainy step: at the end of the run the
        # water has drained, so final depth and erosion rate say little
        if raining:
            out["depth"] = depth.copy()
            out["erosion_rate"] = dspe._E.copy()

        # Rain splash acts only during rain
        if diffuser is not None and raining:
            diffuser.run_one_step(dt)

        lower_open_edge(grid, elev)

        # Recalculate slope after topography has changed
        grid.at_node["slope_magnitude"][:] = slope_magnitude_at_node(
            grid, elev
        )[0]

    out["flow_erosion"] = flow_erosion
    return out


def rill_spacing(grid, depth):
    # Mean distance between depth peaks across the slope, m, for the part
    # of the slope between 60 and 90 % of its length
    ny, nx = grid.shape
    rows = depth.reshape(grid.shape)[int(0.6 * ny):int(0.9 * ny), 1:-1]
    counts = [
        len(find_peaks(row, prominence=0.2 * row.mean())[0]) for row in rows
    ]
    return (nx - 2) * grid.dx / max(np.mean(counts), 1.0)


def count_pits(grid, elev):
    core = grid.core_nodes
    lowest_neighbor = elev[grid.adjacent_nodes_at_node[core]].min(axis=1)
    return int(np.sum(elev[core] < lowest_neighbor))


def plot_field(grid, values, title, label, cmap="viridis"):
    plt.figure(figsize=(10, 6))
    imshow_grid(grid, values, at="node", cmap=cmap, colorbar_label=label)
    plt.title(title)
    plt.tight_layout()
    plt.show()


# %%
# =============================================================================
# INITIAL TOPOGRAPHY AND SLOPE
# =============================================================================

grid, elev = make_grid(dx)
starting_elev = elev.copy()

slp_mag, slp_x, slp_y = slope_magnitude_at_node(grid, elev)

plot_field(grid, elev, "Initial topography", "Elevation (m)", "terrain")
plot_field(grid, slp_mag, "Initial slope magnitude", "Slope gradient (m/m)")


# %%
# Optional plot of downslope vectors (minus the elevation gradient)

plt.figure(figsize=(10, 6))
imshow_grid(
    grid,
    elev,
    at="node",
    cmap="terrain",
    colorbar_label="Elevation (m)",
)

step = 4
pick = grid.nodes[1:-1:step, 1:-1:step].ravel()

plt.quiver(
    grid.x_of_node[pick],
    grid.y_of_node[pick],
    -slp_x[pick],
    -slp_y[pick],
    color="k",
    angles="xy",
    scale_units="xy",
    scale=1.5,
    width=0.002,
)

plt.title("Initial topography and downslope vectors")
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.gca().set_aspect("equal")
plt.tight_layout()
plt.show()


# %%
# =============================================================================
# RUN MODEL
# =============================================================================

result = run_model(grid, elev)

# Total lowering includes splash smoothing; flow erosion does not
total_lowering = starting_elev - elev
total_lowering[grid.status_at_node != grid.BC_NODE_IS_CORE] = 0.0
flow_erosion = result["flow_erosion"]


# %%
# =============================================================================
# RESULTS
# =============================================================================

plot_field(
    grid,
    result["depth"],
    "Surface-water depth at the end of rainfall",
    "Water depth (m)",
    "Blues",
)
plot_field(
    grid,
    result["erosion_rate"],
    "Flow erosion rate at the end of rainfall",
    "Erosion rate (m/s)",
)
plot_field(
    grid,
    flow_erosion,
    "Cumulative flow erosion",
    "Cumulative erosion (m)",
)
plot_field(
    grid,
    total_lowering,
    "Total elevation change (flow erosion + splash)",
    "Lowering (m)",
)
plot_field(grid, elev, "Final topography", "Elevation (m)", "terrain")
plot_field(
    grid,
    slope_magnitude_at_node(grid, elev)[0],
    "Final slope magnitude",
    "Slope gradient (m/m)",
)


# %%
# Basic numerical checks

core = grid.core_nodes
n_pits = count_pits(grid, elev)

print()
print("MODEL SUMMARY")
print(f"Grid shape: {grid.shape}")
print(f"Grid spacing: {grid.dx:.3f} m")
print(f"Plane slope: {slope_angle:.1f} degrees")
print(f"Initial roughness SD: {roughness:.3f} m")
print(f"Runoff rate: {R:.1f} mm/hr for {rain_duration:.0f} s")
print(f"Run time: {run_time:.1f} s")
print(f"Time step: {dt:.1f} s")
print(f"Splash diffusivity: {D:.1e} m^2/s")
print(f"Maximum flow erosion: {flow_erosion[core].max():.6f} m")
print(f"Mean flow erosion: {flow_erosion[core].mean():.6f} m")
print(f"Mean rill spacing: {rill_spacing(grid, result['depth']):.3f} m")
print(f"Pits: {n_pits}")
if n_pits > 0:
    print("WARNING: pits present; water ponds there and depths are unreliable")


# %%
# =============================================================================
# GRID TEST
# =============================================================================
# Same roughness, same physics, different dx. Rill spacing and maximum
# erosion are physical results only if they stop changing as dx decreases.

if run_grid_test:
    print()
    print("GRID TEST (state at the end of rainfall)")
    print("  dx (m)  spacing (m)  spacing/dx  max flow erosion (mm)")

    test_spacing = []
    for test_dx in grid_test_dx:
        test_grid, test_elev = make_grid(test_dx)
        test = run_model(
            test_grid, test_elev, run_time=rain_duration, progress=False
        )
        spacing = rill_spacing(test_grid, test["depth"])
        test_spacing.append(spacing)
        print(
            f"  {test_dx:6.4f}  {spacing:11.3f}  {spacing / test_dx:10.1f}"
            f"  {test['flow_erosion'].max() * 1e3:21.2f}"
        )

    change = abs(test_spacing[-1] / test_spacing[-2] - 1.0)
    print(f"Spacing change between the two finest grids: {100 * change:.0f} %")
    if change > 0.1:
        print("NOT CONVERGED: rill spacing still depends on dx")

    plt.figure(figsize=(6, 4))
    plt.plot(grid_test_dx, test_spacing, "o-")
    plt.xlabel("Grid spacing (m)")
    plt.ylabel("Mean rill spacing (m)")
    plt.title("Grid test")
    plt.tight_layout()
    plt.show()
