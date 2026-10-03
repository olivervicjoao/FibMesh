import argparse
import shutil
import time
from pathlib import Path

import cardiac_geometries
import dolfinx
import numpy as np
from cardiac_geometries import Geometry
from dolfinx import fem
from dolfinx.io import VTXWriter
from mpi4py import MPI

from draw_points import draw_vessel_indices


BLOOD_TAG = 1
LYMPHATIC_TAG = 2
VESSEL_TAG_NAME = "vessels"


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Generate an LV mesh, randomly tag blood and lymphatic vessel "
            "vertices, and write vessel fields for ParaView."
        )
    )

    parser.add_argument(
        "--directory",
        default="fib_mesh",
        help="directory that will store the generated mesh",
        type=str,
    )

    parser.add_argument(
        "--refinement",
        default=1.0,
        help="mesh refinement",
        type=float,
    )

    parser.add_argument(
        "--blood-fraction",
        default=0.15,
        help="fraction of mesh vertices tagged as blood vessels",
        type=float,
    )

    parser.add_argument(
        "--lymphatic-fraction",
        default=0.01,
        help="fraction of mesh vertices tagged as lymphatic vessels",
        type=float,
    )

    parser.add_argument(
        "--seed",
        default=None,
        help="seed used to draw the vessel vertices; if omitted, a seed is generated",
        type=int,
    )

    return parser.parse_args()


def generate_mesh_if_needed(geodir, refinement, comm):
    """Generate the cardiac mesh only if the output directory does not exist."""
    if comm.rank == 0 and not geodir.exists():
        cardiac_geometries.mesh.lv_ellipsoid(
            outdir=geodir,
            create_fibers=True,
            fiber_space="P_1",
            psize_ref=refinement,
            aha=True,
        )

    comm.barrier()


def get_seed(seed, comm):
    """Create the seed on rank 0 and broadcast it to all MPI ranks."""
    if comm.rank == 0:
        if seed is None:
            seed = time.time_ns() % np.iinfo(np.uint32).max
    else:
        seed = None

    return comm.bcast(seed, root=0)


def create_vessel_tags(mesh, blood_fraction, lymphatic_fraction, seed):
    """Create 0D MeshTags for blood and lymphatic vessel vertices.

    The random draw is performed on rank 0 using GLOBAL vertex indices. Each
    MPI rank then converts the selected global indices to its owned local
    vertex indices before creating the MeshTags.
    """
    comm = mesh.comm

    # Vertices are topological entities of dimension 0.
    vertex_map = mesh.topology.index_map(0)
    if vertex_map is None:
        raise RuntimeError("Could not obtain the vertex index map.")

    n_global_vertices = vertex_map.size_global

    if comm.rank == 0:
        global_vessels = draw_vessel_indices(
            n_points=n_global_vertices,
            blood_fraction=blood_fraction,
            lymphatic_fraction=lymphatic_fraction,
            seed=seed,
        )
    else:
        global_vessels = None

    global_vessels = comm.bcast(global_vessels, root=0)

    blood_global = global_vessels["blood"]
    lymphatic_global = global_vessels["lymphatic"]

    # Tag only owned vertices on each rank. Ghost values will later be updated
    # through Function.scatter_forward() for the visualization fields.
    n_local_owned = vertex_map.size_local
    local_vertices = np.arange(n_local_owned, dtype=np.int32)
    global_vertices = vertex_map.local_to_global(local_vertices)

    blood_local = local_vertices[np.isin(global_vertices, blood_global)]
    lymphatic_local = local_vertices[np.isin(global_vertices, lymphatic_global)]

    indices = np.concatenate((blood_local, lymphatic_local)).astype(
        np.int32, copy=False
    )
    values = np.concatenate(
        (
            np.full(blood_local.size, BLOOD_TAG, dtype=np.int32),
            np.full(lymphatic_local.size, LYMPHATIC_TAG, dtype=np.int32),
        )
    )

    # dolfinx.mesh.meshtags requires sorted entity indices.
    order = np.argsort(indices)
    indices = indices[order]
    values = values[order]

    vessel_tags = dolfinx.mesh.meshtags(
        mesh,
        dim=0,
        entities=indices,
        values=values,
    )
    vessel_tags.name = VESSEL_TAG_NAME

    return vessel_tags, blood_global, lymphatic_global


def create_vessel_fields(mesh, vessel_tags):
    """Create P1 scalar fields for reactions and ParaView visualization.

    Fields
    ------
    vessel_type
        0 = normal vertex, 1 = blood vessel, 2 = lymphatic vessel.
    blood_vessel
        1 on blood-vessel vertices and 0 elsewhere.
    lymphatic_vessel
        1 on lymphatic-vessel vertices and 0 elsewhere.
    """
    V = fem.functionspace(mesh, ("Lagrange", 1))

    vessel_type = fem.Function(V)
    vessel_type.name = "vessel_type"
    vessel_type.x.array[:] = 0.0

    blood_vessel = fem.Function(V)
    blood_vessel.name = "blood_vessel"
    blood_vessel.x.array[:] = 0.0

    lymphatic_vessel = fem.Function(V)
    lymphatic_vessel.name = "lymphatic_vessel"
    lymphatic_vessel.x.array[:] = 0.0

    blood_vertices = vessel_tags.find(BLOOD_TAG)
    lymphatic_vertices = vessel_tags.find(LYMPHATIC_TAG)

    blood_dofs = fem.locate_dofs_topological(
        V,
        entity_dim=0,
        entities=blood_vertices,
    )
    lymphatic_dofs = fem.locate_dofs_topological(
        V,
        entity_dim=0,
        entities=lymphatic_vertices,
    )

    vessel_type.x.array[blood_dofs] = float(BLOOD_TAG)
    vessel_type.x.array[lymphatic_dofs] = float(LYMPHATIC_TAG)

    blood_vessel.x.array[blood_dofs] = 1.0
    lymphatic_vessel.x.array[lymphatic_dofs] = 1.0

    # Propagate owned DOF values to ghost DOFs on neighboring MPI ranks.
    vessel_type.x.scatter_forward()
    blood_vessel.x.scatter_forward()
    lymphatic_vessel.x.scatter_forward()

    return vessel_type, blood_vessel, lymphatic_vessel


def remove_previous_vtx_output(path, comm):
    """Remove an old BP output before writing a new ParaView file."""
    if comm.rank == 0 and path.exists():
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()

    comm.barrier()


def write_vessel_fields(geodir, mesh, fields):
    """Write vessel fields to vessels.bp for visualization in ParaView."""
    output_path = geodir / "vessels.bp"

    remove_previous_vtx_output(output_path, mesh.comm)

    with VTXWriter(
        mesh.comm,
        str(output_path),
        list(fields),
    ) as writer:
        writer.write(0.0)

    return output_path


def main():
    args = parse_arguments()
    comm = MPI.COMM_WORLD

    geodir = Path(f"{args.directory}_{args.refinement}")

    generate_mesh_if_needed(
        geodir=geodir,
        refinement=args.refinement,
        comm=comm,
    )

    geo = Geometry.from_folder(
        comm=comm,
        folder=geodir,
    )

    seed = get_seed(args.seed, comm)

    vessel_tags, blood_global, lymphatic_global = create_vessel_tags(
        mesh=geo.mesh,
        blood_fraction=args.blood_fraction,
        lymphatic_fraction=args.lymphatic_fraction,
        seed=seed,
    )

    # Keep the 0D MeshTags in the cardiac-geometriesx geometry. They can later
    # be recovered with geo.additional_data["vessels"].
    geo.additional_data[VESSEL_TAG_NAME] = vessel_tags

    # Create P1 fields. Besides visualization, blood_vessel and
    # lymphatic_vessel can be used directly in UFL reaction expressions.
    vessel_type, blood_vessel, lymphatic_vessel = create_vessel_fields(
        mesh=geo.mesh,
        vessel_tags=vessel_tags,
    )

    # Store metadata describing the integer values used in the MeshTags.
    geo.info["vessels"] = {
        "seed": int(seed),
        "blood_fraction": float(args.blood_fraction),
        "lymphatic_fraction": float(args.lymphatic_fraction),
        "blood_tag": BLOOD_TAG,
        "lymphatic_tag": LYMPHATIC_TAG,
        "tag_name": VESSEL_TAG_NAME,
        "paraview_file": "vessels.bp",
    }

    # Save the complete cardiac-geometriesx geometry, including the MeshTags.
    geo.save_folder(geodir)

    # Write three Point Data fields for ParaView.
    vtx_path = write_vessel_fields(
        geodir=geodir,
        mesh=geo.mesh,
        fields=(vessel_type, blood_vessel, lymphatic_vessel),
    )

    if comm.rank == 0:
        n_vertices = geo.mesh.topology.index_map(0).size_global
        n_blood = len(blood_global)
        n_lymphatic = len(lymphatic_global)

        print(f"Mesh directory: {geodir}")
        print(f"Seed: {seed}")
        print(f"Total number of vertices: {n_vertices}")
        print(
            f"Blood vessels: {n_blood} "
            f"({100.0 * n_blood / n_vertices:.2f}%) -> tag {BLOOD_TAG}"
        )
        print(
            f"Lymphatic vessels: {n_lymphatic} "
            f"({100.0 * n_lymphatic / n_vertices:.2f}%) -> tag {LYMPHATIC_TAG}"
        )
        print(f"MeshTags name: {VESSEL_TAG_NAME}")
        print(f"ParaView output: {vtx_path}")
        print("Point Data fields: vessel_type, blood_vessel, lymphatic_vessel")
        print("Geometry saved with vessel tags.")


if __name__ == "__main__":
    main()
