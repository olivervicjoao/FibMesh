# FibMesh

**Patient-specific cardiac mesh generation and rule-based myocardial microstructure reconstruction.**

FibMesh is a Python-based research tool for generating anatomically realistic finite element meshes of the left ventricle (LV) from cardiac imaging-derived geometric models. It combines Gmsh and FEniCSx to produce tetrahedral meshes, anatomical boundary markers, harmonic cardiac coordinates, and myocardial fiber, sheet, and sheet-normal fields.

The project is designed for computational cardiac mechanics, poromechanics, anisotropic transport, and myocardial fibrosis modeling, without requiring `cardiac-geometriesx` at runtime.

## Features

- Reconstruction of curved Hermite geometries from Cardiac Atlas Project (CAP) EX files.
- Conversion from prolate spheroidal to Cartesian coordinates.
- Configurable tetrahedral mesh sizes and first- or second-order mesh geometry.
- Multiple mesh resolutions generated from a common reference surface.
- Anatomical markers for the myocardium, endocardium, epicardium, and base.
- Harmonic transmural and apicobasal coordinates.
- Rule-based fiber (`f0`), sheet (`s0`), and sheet-normal (`n0`) fields with configurable orientation angles.
- Support for `P_1`, `P_2`, and `DG_0` microstructure spaces.
- Mesh quality checks, checkpoint readback, and ParaView visualization outputs.
- A standalone `Geometry` loader inspired by the `cardiac-geometriesx` interface.

## Installation

Use an existing FEniCSx environment with DOLFINx 0.11.0 and a compatible MPI/PETSc/ADIOS2 stack.

```bash
conda activate fenicsx-macos
conda install -c conda-forge python-gmsh numpy scipy trimesh networkx io4dolfinx
```

Replace `fenicsx-macos` with the name of your environment. Cloning the environment first is recommended if it is used for other research projects.

## Input data

The current implementation supports the Sunnybrook LV Hermite template from the [Cardiac Atlas Project](https://www.cardiacatlas.org/sunnybrook-cardiac-data/).

Download and extract `scd_capmodels.zip`. The input directory must contain the original `GlobalHermiteParam.exelem` and the corresponding `*.model.exnode` files. STL conversion is not required.

## Usage

Generate a family of meshes and their associated microstructure:

```bash
python generate_lv.py \
    --input /path/to/model_SCD0004101_ao \
    --output meshes_SCD0004101 \
    --frame 8 \
    --h 7 6 5 4 3 2 1 \
    --order 1 \
    --fiber-space P_1
```

Run the generator in serial. Each resolution is generated independently from the same reference geometry. Output subdirectories must not already exist.

### Configuration

| Argument | Default | Description |
| --- | --- | --- |
| `--frame` | `1` | Cardiac frame (1–20), or `auto-ed` for maximum estimated cavity volume |
| `--h` | `3` | Target mesh sizes in mm |
| `--order` | `1` | Mesh geometry order (1 or 2) |
| `--resolution` | `32` | Reference surface sampling resolution |
| `--fiber-space` | `P_1` | Microstructure space (`P_1`, `P_2`, `DG_0`) |
| `--alpha-endo`, `--alpha-epi` | `-60`, `60` | Helix angles in degrees |
| `--beta-endo`, `--beta-epi` | `0`, `0` | Sheet angles in degrees |
| `--apex-fraction` | `0.05` | Relative longitudinal extent of the apical cap |
| `--axis` | `x` | Longitudinal axis (`x` or `z`) |
| `--units` | `mm` | Output coordinate units (`mm`, `cm`, `m`) |
| `--mesh-only` | Off | Skip microstructure generation |
| `--surface-only` | Off | Export only the marked reference surface |
| `--gui` | Off | Open the Gmsh graphical interface |

## Anatomical markers

| Marker | ID | Topological dimension |
| --- | ---: | ---: |
| `MYOCARDIUM` | 1 | 3 |
| `ENDO` | 2 | 2 |
| `EPI` | 3 | 2 |
| `BASE` | 4 | 2 |

## Output structure

```text
LV_frame08_h3_P1_mm_x_P_1/
├── mesh.msh
├── mesh.xdmf
├── mesh.h5
├── geometry.bp/
├── markers.json
├── markers_geometry.json
├── microstructure_geometry.json
├── microstructure-viz.bp/
├── laplace.bp/
├── info.json
└── info_geometry.json
```

The ADIOS2 checkpoint stores the mesh, markers, microstructure, and harmonic coordinates. Visualization files can be opened in ParaView. Use `Glyph` with `f0`, `s0`, or `n0` as the orientation array, or `Stream Tracer` to inspect fiber trajectories.

## FEniCSx integration

```python
from mpi4py import MPI
from lv_geometry import Geometry

geo = Geometry.from_folder(
    MPI.COMM_WORLD,
    "meshes_SCD0004101/LV_frame08_h3_P1_mm_x_P_1",
)

mesh = geo.mesh
ffun, cfun = geo.ffun, geo.cfun
f0, s0, n0 = geo.f0, geo.s0, geo.n0
markers = geo.markers
dx, ds = geo.dx, geo.ds
```

## Validation and limitations

The complete generation and checkpoint readback pipeline has been tested on macOS ARM64 with DOLFINx 0.11.0 for the healthy Sunnybrook LV case `SCD0004101`, using first-order geometry and `P_1` microstructure. Seven mesh sizes (7–1 mm) were generated, ranging from 2,938 to 529,397 tetrahedra, with positive minimum element-quality indicators and nodal orthonormality errors near machine precision.

The microstructure is rule-based rather than experimentally measured. Nodal orthonormality does not imply exact orthonormality inside continuous finite elements. Anatomical orientation and solution convergence require additional validation. The reconstructed geometry is an approximation of the original curved model. An imaging-derived frame is not necessarily a mechanically unloaded or stress-free configuration.

The current implementation is specific to the supported LV template. It does not yet provide biventricular generation, AHA segmentation, or mechanical unloading. The loader covers common `Geometry` attributes but is not a complete replacement for every `cardiac-geometriesx` API or file-format version.

## Acknowledgments and references

FibMesh builds on the open scientific computing ecosystem and uses geometric input from the Cardiac Atlas Project. Input datasets are distributed separately by their respective providers.

- [Cardiac Atlas Project — Sunnybrook Cardiac Data](https://www.cardiacatlas.org/sunnybrook-cardiac-data/)
- [Gmsh](https://gmsh.info/)
- [FEniCSx](https://fenicsproject.org/)
- [io4dolfinx](https://scientificcomputing.github.io/io4dolfinx/)
- [cardiac-geometriesx](https://github.com/ComputationalPhysiology/cardiac-geometriesx) — inspiration for the geometry interface and checkpoint organization.
