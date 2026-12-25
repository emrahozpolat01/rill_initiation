# Rill initiation in Landlab

A synthetic experiment showing how feedback between overland flow and erosion
starts rills on a rough, planar 10° hillslope (4.0 x 6.5 m).

## Model
- Overland flow: `KinwaveImplicitOverlandFlow` (50 mm/hr runoff for 240 s)
- Erosion: `DepthSlopeProductErosion` (critical shear stress 3 Pa, no deposition)
- Rain splash: `LinearDiffuser`, active only during rainfall
- Initial surface: plane plus spatially correlated roughness (SD 2 mm)

## Run
    pip install landlab numpy scipy matplotlib tqdm
    python rill_initiation_spyder.py

Tested with Landlab 2.10.1. The full script takes about a minute. Set
`run_grid_test = False` to skip the grid test.

## Limitations
This script illustrates the mechanism only. Rill spacing and depth depend on
grid resolution and should not be interpreted quantitatively. The grid test at
the end of the script shows this dependence. Parameters are not calibrated to
field or laboratory data.
