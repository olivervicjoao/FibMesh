# FibMesh

**FibMesh** is a small research-oriented collection of scripts for generating cardiac meshes used in fibrosis simulations, with additional preprocessing for vascular and lymphatic point tagging.

The project is built on top of [cardiac-geometriesx](https://github.com/ComputationalPhysiology/cardiac-geometriesx) and [DOLFINx](https://github.com/FEniCS/dolfinx), and is currently used to prepare meshes for the poromechanical and immune components of my PhD research on cardiac fibrosis.

> **Research code:** this repository contains utilities developed for a specific research workflow. It is not intended to replace `cardiac-geometriesx` or act as a general-purpose cardiac mesh generator.

## Features

The current workflow can:

- generate a left-ventricular ellipsoidal mesh using `cardiac-geometriesx`;
- generate myocardial fiber fields in a `P1` space;
- generate AHA regions through the underlying `cardiac-geometriesx` workflow;
- randomly select disjoint sets of mesh vertices representing blood and lymphatic vessels;
- control the vascular fractions and random seed from the command line;
- generate MPI-consistent vessel selections using global vertex indices;
- store vessel information as 0D `dolfinx.mesh.MeshTags`;
- store vessel metadata together with the geometry;
- create nodal `P1` fields for use in DOLFINx models;
- export vessel fields to ADIOS2 BP format for visualization in ParaView.

## Repository structure

```text
FibMesh/
├── genfibmesh.py      # Main mesh-generation and vessel-tagging script
├── draw_points.py     # Random selection utilities for vessel vertices
└── README.md
```

Generated meshes are written to directories following the pattern

```text
<directory>_<refinement>/
```

For example:

```text
fib_mesh_1.0/
```

The generated directory contains the geometry produced by `cardiac-geometriesx`, the additional vessel metadata/tags, and

```text
vessels.bp
```

for ParaView visualization.

## Requirements

FibMesh currently relies on the following Python/HPC packages:

- Python 3
- `cardiac-geometriesx`
- `dolfinx`
- `mpi4py`
- `numpy`
- ADIOS2/VTX support from the DOLFINx environment

[ParaView](https://www.paraview.org/) is recommended for visualization.

Because DOLFINx and `cardiac-geometriesx` installation details depend on the target system, MPI implementation, and package versions, this repository does not currently prescribe a specific installation command. Refer to the upstream projects for the appropriate installation procedure for your environment.

## Usage

The main script is `genfibmesh.py`.

Display the available options with:

```bash
python genfibmesh.py --help
```

A typical run is:

```bash
python genfibmesh.py \
    --directory fib_mesh \
    --refinement 1.0 \
    --blood-fraction 0.15 \
    --lymphatic-fraction 0.01 \
    --seed 42
```

The same script can also be launched with MPI:

```bash
mpirun -np 4 python genfibmesh.py \
    --directory fib_mesh \
    --refinement 1.0 \
    --blood-fraction 0.15 \
    --lymphatic-fraction 0.01 \
    --seed 42
```

### Command-line arguments

| Argument               |                 Default | Description                                                                                 |
| ---------------------- | ----------------------: | ------------------------------------------------------------------------------------------- |
| `--directory`          |              `fib_mesh` | Base name of the output directory.                                                          |
| `--refinement`         |                   `1.0` | Mesh refinement parameter passed as `psize_ref` to `cardiac_geometries.mesh.lv_ellipsoid`.  |
| `--blood-fraction`     |                  `0.15` | Fraction of global mesh vertices selected as blood-vessel vertices.                         |
| `--lymphatic-fraction` |                  `0.01` | Fraction of global mesh vertices selected as lymphatic-vessel vertices.                     |
| `--seed`               | generated automatically | Seed used by NumPy's random generator. Supplying a seed makes the vessel draw reproducible. |

The blood and lymphatic fractions must be non-negative and their sum cannot exceed `1.0`.

## Vessel selection

Vessel vertices are selected randomly without replacement. Therefore, the blood and lymphatic sets are disjoint.

For a mesh with `N` global vertices, the numbers of selected vertices are approximately

```text
N_blood      = round(blood_fraction * N)
N_lymphatic  = round(lymphatic_fraction * N)
```

The random draw is performed using NumPy's `default_rng`.

When running with MPI, the draw is performed on rank 0 using **global vertex indices** and then broadcast to all ranks. Each process converts the selected global indices to the corresponding locally owned vertices before creating the DOLFINx tags. This keeps the classification consistent across MPI ranks.

## Vessel tags

The vessel classification is stored as a 0-dimensional DOLFINx `MeshTags` object named

```text
vessels
```

with the convention:

| Tag | Meaning          |
| --: | ---------------- |
| `1` | Blood vessel     |
| `2` | Lymphatic vessel |

The tags are added to the `cardiac-geometriesx` geometry as additional data and can later be recovered after loading the geometry.

Example:

```python
from cardiac_geometries import Geometry
from mpi4py import MPI

geo = Geometry.from_folder(
    comm=MPI.COMM_WORLD,
    folder="fib_mesh_1.0",
)

vessel_tags = geo.additional_data["vessels"]

blood_vertices = vessel_tags.find(1)
lymphatic_vertices = vessel_tags.find(2)
```

## Nodal vessel fields

In addition to the `MeshTags`, FibMesh creates three scalar `P1` functions:

| Field              | Values        | Meaning                                     |
| ------------------ | ------------- | ------------------------------------------- |
| `vessel_type`      | `0`, `1`, `2` | Normal, blood, or lymphatic vertex          |
| `blood_vessel`     | `0`, `1`      | Blood-vessel indicator at mesh vertices     |
| `lymphatic_vessel` | `0`, `1`      | Lymphatic-vessel indicator at mesh vertices |

These fields are useful both for visualization and for coupling vascular information to DOLFINx reaction terms.

For example, a reaction contribution that acts near blood-vessel nodes can be written conceptually as

```python
def reaction(u, blood_vessel):
    return base_reaction(u) + source_strength * blood_vessel
```

### Important modeling note

`blood_vessel` and `lymphatic_vessel` are continuous `P1` finite-element functions. Their values are exactly `0` or `1` at the corresponding degrees of freedom, but they are **linearly interpolated inside adjacent elements**.

Therefore, when one of these fields multiplies a volumetric reaction term integrated with `dx`, it represents a nodal vascular influence distributed over neighboring finite elements; it is not a mathematical point source or a discontinuous characteristic function.

For models that require truly localized point sources, finite-radius vascular regions, or Dirac-type forcing, a different spatial representation should be used.

## ParaView visualization

FibMesh writes the three nodal fields to

```text
vessels.bp
```

using DOLFINx's `VTXWriter`.

Open this file directly in ParaView. The following arrays should appear under **Point Data**:

```text
vessel_type
blood_vessel
lymphatic_vessel
```

A convenient visualization workflow is:

1. open `vessels.bp`;
2. color the mesh by `vessel_type`;
3. use `Threshold` to isolate a vessel class if desired;
4. use `Glyph` with spheres to emphasize the tagged vertices.

The `vessel_type` convention is:

```text
0 -> normal vertex
1 -> blood vessel
2 -> lymphatic vessel
```

## Reproducibility

For reproducible vessel distributions, always provide an explicit seed:

```bash
python genfibmesh.py --seed 42
```

Running the same mesh configuration with the same vessel fractions and seed produces the same global vessel-index draw.

If `--seed` is omitted, FibMesh generates a seed automatically and prints it at the end of the run. Save this value if the generated realization must be reproduced later.

## Current scope

At the moment, FibMesh is focused on the mesh preprocessing required by my cardiac-fibrosis models, particularly:

- poromechanical simulations;
- immune/reaction-diffusion models;
- myocardial fiber information;
- vascular and lymphatic localization on the computational mesh.

The implementation may evolve together with the requirements of the research models.

## Relationship to cardiac-geometriesx

FibMesh is **based on and depends on `cardiac-geometriesx`** for cardiac geometry generation. The mesh-generation capabilities are not reimplementations of that project; FibMesh adds a thin layer of research-specific preprocessing and metadata for my fibrosis simulations.

If you use this repository, please also consult and cite the relevant `cardiac-geometriesx` work and its upstream dependencies as appropriate for your application.

- [`cardiac-geometriesx`](https://github.com/ComputationalPhysiology/cardiac-geometriesx)
- [`DOLFINx`](https://github.com/FEniCS/dolfinx)

## Research status

This repository is part of an active PhD research workflow. Interfaces, file formats, defaults, and modeling assumptions may change as the underlying poromechanical and immune models evolve.

If you intend to reuse the code in another project, verify that the mesh conventions, tag definitions, and vessel representation are appropriate for your model.

## License

A license has not yet been specified in this repository. Before redistributing or reusing the code, check the repository's current `LICENSE` file and the licenses of its upstream dependencies.
