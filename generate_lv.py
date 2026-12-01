"""CAP LV -> Gmsh tetrahedra -> DOLFINx rule-based fibers -> checkpoint.
Run in serial; the resulting checkpoint can be loaded in MPI.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from cap_surface import MARKERS, surface, cavity_volume, patch_topology


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def write_surface(path, xyz, tri, groups):
    # Legacy VTK with cell labels, openable in ParaView.
    with path.open('w') as f:
        f.write('# vtk DataFile Version 3.0\nCAP LV reference shell\nASCII\nDATASET POLYDATA\n')
        f.write(f'POINTS {len(xyz)} double\n')
        np.savetxt(f, xyz, fmt='%.12g')
        f.write(f'POLYGONS {len(tri)} {4*len(tri)}\n')
        np.savetxt(f, np.column_stack((np.full(len(tri),3),tri)), fmt='%d')
        f.write(f'CELL_DATA {len(tri)}\nSCALARS facet_marker int 1\nLOOKUP_TABLE default\n')
        np.savetxt(f, groups, fmt='%d')


def gmsh_mesh(path, xyz, tri, groups, patches, h, order, gui=False):
    import gmsh
    import trimesh
    gmsh.initialize()
    try:
        gmsh.model.add('LV')
        gmsh.option.setNumber('General.NumThreads', 1)
        patch_marker = {int(p): int(np.unique(groups[patches==p]).item()) for p in np.unique(patches)}
        curves, bounds, corners = patch_topology(tri,patches)
        # Explicit B-rep, equivalent to Gmsh extended tutorial x2, but
        # generated from the exact CAP face connectivity rather than a CAD box.
        point_tags={v:i+1 for i,v in enumerate(corners)}
        for v,tag in point_tags.items():
            gmsh.model.addDiscreteEntity(0,tag)
            gmsh.model.setCoordinates(tag,*xyz[v])
        for c,chain in curves.items():
            gmsh.model.addDiscreteEntity(1,c,[point_tags[int(chain[0])],point_tags[int(chain[-1])]])
        for p in patch_marker:
            gmsh.model.addDiscreteEntity(2,p,bounds[p])
        # Shared node IDs ensure conforming patch boundaries.
        gmsh.model.mesh.addNodes(2, next(iter(patch_marker)), np.arange(1,len(xyz)+1), xyz.ravel())
        for v,tag in point_tags.items():
            gmsh.model.mesh.addElementsByType(tag,15,[],[v+1])
        for c,chain in curves.items():
            gmsh.model.mesh.addElementsByType(c,1,[],(np.column_stack((chain[:-1],chain[1:]))+1).ravel())
        for p in patch_marker:
            gmsh.model.mesh.addElementsByType(p,2,[],(tri[patches==p]+1).ravel())
        gmsh.model.mesh.reclassifyNodes()
        gmsh.model.mesh.createGeometry()
        loop = gmsh.model.geo.addSurfaceLoop(list(patch_marker))
        volume = gmsh.model.geo.addVolume([loop])
        gmsh.model.geo.synchronize()
        for name,(marker,dim) in MARKERS.items():
            tags = [volume] if dim==3 else [p for p,m in patch_marker.items() if m==marker]
            if not tags:
                raise RuntimeError(f'Missing group {name}')
            gmsh.model.addPhysicalGroup(dim,tags,marker)
            gmsh.model.setPhysicalName(dim,marker,name)
        gmsh.option.setNumber('Mesh.MeshSizeMin', h)
        gmsh.option.setNumber('Mesh.MeshSizeMax', h)
        gmsh.option.setNumber('Mesh.MeshSizeFromPoints', 0)
        gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', 0)
        gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary', 0)
        gmsh.option.setNumber('Mesh.Algorithm', 6)
        gmsh.option.setNumber('Mesh.Algorithm3D', 1)
        gmsh.option.setNumber('Mesh.MshFileVersion', 4.1)
        gmsh.model.mesh.generate(3)
        gmsh.model.mesh.optimize('Netgen')
        if order==2:
            gmsh.model.mesh.setOrder(2)
            gmsh.model.mesh.optimize('HighOrder')
        types, etags, _ = gmsh.model.mesh.getElements(3)
        if len(types)!=1 or int(types[0]) != (4 if order==1 else 11) or not len(etags[0]):
            raise RuntimeError('Expected a nonempty tetrahedral mesh')
        q = np.asarray(gmsh.model.mesh.getElementQualities(etags[0], 'minSICN'))
        if not np.all(np.isfinite(q)) or np.min(q)<=0:
            raise RuntimeError('Invalid tetrahedral elements')
        jac = np.asarray(gmsh.model.mesh.getElementQualities(etags[0], 'minDetJac'))
        if not np.all(np.isfinite(jac)) or np.min(jac)<=0:
            raise RuntimeError('Nonpositive Jacobian detected')
        volumes = np.asarray(gmsh.model.mesh.getElementQualities(etags[0], 'volume'))
        ref = trimesh.Trimesh(xyz,tri,process=False).volume
        vol = float(volumes.sum())
        if not np.isfinite(vol) or abs(vol/ref-1)>0.15:
            raise RuntimeError(f'Unexpected mesh volume {vol}, reference {ref}')
        gmsh.write(str(path))
        stats = dict(nodes=len(gmsh.model.mesh.getNodes()[0]), tetrahedra=len(q),
                     minSICN=float(q.min()), meanSICN=float(q.mean()),
                     p01SICN=float(np.percentile(q,1)), minDetJac=float(jac.min()), volume=vol, reference_volume=float(ref))
        if gui:
            gmsh.fltk.run()
        return stats
    finally:
        gmsh.finalize()


def unit(a, label):
    norm = np.linalg.norm(a,axis=1)
    if np.any(~np.isfinite(norm)) or np.any(norm<1e-12):
        raise RuntimeError(f'Degenerate vectors: {label}')
    return a/norm[:,None]


def fibers(mesh, ffun, args):
    import ufl
    from dolfinx import fem
    from dolfinx.fem.petsc import LinearProblem
    from petsc4py import PETSc
    V = fem.functionspace(mesh, ('Lagrange',1))
    fdim = mesh.topology.dim-1
    mesh.topology.create_connectivity(fdim,mesh.topology.dim)
    def bd(marker):
        return fem.locate_dofs_topological(V,fdim,ffun.find(marker))
    endo, epi, base = (bd(MARKERS[k][0]) for k in ('ENDO','EPI','BASE'))
    if min(len(endo),len(epi),len(base))==0 or np.intersect1d(endo,epi).size:
        raise RuntimeError('Missing or overlapping transmural Dirichlet boundaries')
    X = V.tabulate_dof_coordinates()
    axis = 0 if args.axis=='x' else 2
    sign = 1 if args.axis=='x' else -1
    axial = sign*X[:,axis]
    threshold = axial.max()-args.apex_fraction*(axial.max()-axial.min())
    apex = np.setdiff1d(epi[axial[epi]>=threshold],base).astype(np.int32)
    if not len(apex):
        raise RuntimeError('No apex DOFs; increase --apex-fraction')
    opts = {'ksp_type':'cg','pc_type':'gamg','ksp_rtol':1e-10,'ksp_max_it':1000,'ksp_error_if_not_converged':True}
    u,v = ufl.TrialFunction(V),ufl.TestFunction(V)
    def laplace(name, zero, one):
        bcs=[fem.dirichletbc(PETSc.ScalarType(0),zero,V),fem.dirichletbc(PETSc.ScalarType(1),one,V)]
        p=LinearProblem(ufl.inner(ufl.grad(u),ufl.grad(v))*ufl.dx,
                        fem.Constant(mesh,PETSc.ScalarType(0))*v*ufl.dx,
                        bcs=bcs,petsc_options_prefix=name+'_',petsc_options=opts)
        result=p.solve(); result.name=name; result.x.scatter_forward(); return result
    phi=laplace('transmural',endo,epi)
    psi=laplace('apicobasal',apex,base)
    family,degree = {'P_1':('Lagrange',1),'P_2':('Lagrange',2),'DG_0':('DG',0)}[args.fiber_space]
    W=fem.functionspace(mesh,(family,degree,(3,)))
    S=fem.functionspace(mesh,(family,degree))
    if not np.allclose(W.tabulate_dof_coordinates(),S.tabulate_dof_coordinates()):
        raise RuntimeError('Unexpected blocked DOF ordering')
    w,z=ufl.TrialFunction(W),ufl.TestFunction(W)
    def gradient(field):
        p=LinearProblem(ufl.inner(w,z)*ufl.dx,ufl.inner(ufl.grad(field),z)*ufl.dx,
                        petsc_options_prefix=field.name+'_grad_',petsc_options={**opts,'pc_type':'jacobi'})
        g=p.solve(); g.x.scatter_forward(); return g.x.array.real.reshape(-1,3).copy()
    et=unit(gradient(phi),'transmural')
    gl=gradient(psi)
    gl-=np.sum(gl*et,axis=1)[:,None]*et
    # Apex is a coordinate singularity. Use a deterministic tangent there if needed.
    bad=np.linalg.norm(gl,axis=1)<1e-8*max(np.linalg.norm(gl,axis=1).max(),1e-12)
    if np.any(bad):
        axis_vec=np.zeros(3); axis_vec[axis]=-sign
        alt=np.tile(axis_vec,(int(bad.sum()),1)); e=et[bad]
        alt-=np.sum(alt*e,axis=1)[:,None]*e
        more=np.linalg.norm(alt,axis=1)<1e-8
        if np.any(more):
            idx=np.argmin(np.abs(e[more]),axis=1)
            alt[more]=np.eye(3)[idx]-np.sum(np.eye(3)[idx]*e[more],axis=1)[:,None]*e[more]
        gl[bad]=alt
    el=unit(gl,'apicobasal tangent')
    ec=unit(np.cross(et,el),'circumferential')
    t=fem.Function(S); t.interpolate(phi); t.x.scatter_forward()
    alpha=np.deg2rad(args.alpha_endo+(args.alpha_epi-args.alpha_endo)*np.clip(t.x.array.real,0,1))
    f=unit(np.cos(alpha)[:,None]*ec+np.sin(alpha)[:,None]*el,'fiber')
    sref=unit(np.cross(et,f),'sheet tangent')
    beta=np.deg2rad(args.beta_endo+(args.beta_epi-args.beta_endo)*np.clip(t.x.array.real,0,1))
    s=unit(np.cos(beta)[:,None]*sref+np.sin(beta)[:,None]*et,'sheet')
    n=unit(np.cross(f,s),'sheet normal')
    functions=[]
    for name,data in zip(('f0','s0','n0'),(f,s,n)):
        fun=fem.Function(W,name=name); fun.x.array[:]=data.ravel(); fun.x.scatter_forward(); functions.append(fun)
    Q=np.stack((f,s,n),axis=2)
    error=float(np.abs(np.swapaxes(Q,1,2)@Q-np.eye(3)).max())
    if error>1e-10 or np.linalg.det(Q).min()<0.999999:
        raise RuntimeError('Non-orthonormal fiber frame')
    return functions,phi,psi,dict(apex_dofs=len(apex),fallback_dofs=int(bad.sum()),
        dof_orthonormality_error=error,phi_range=[float(phi.x.array.real.min()),float(phi.x.array.real.max())])


def export_fenics(folder,args,info):
    import dolfinx
    from dolfinx import io,mesh as dmesh
    from dolfinx.io import gmsh as gmshio
    from mpi4py import MPI
    import io4dolfinx as ckpt
    comm=MPI.COMM_WORLD
    data=gmshio.read_from_msh(str(folder/'mesh.msh'),comm,rank=0,gdim=3)
    mesh,cfun,ffun=data.mesh,data.cell_tags,data.facet_tags
    mesh.name='mesh'; cfun.name='Cell tags'; ffun.name='Facet tags'
    mesh.topology.create_connectivity(2,3)
    ext=dmesh.exterior_facet_indices(mesh.topology)
    if not np.array_equal(np.sort(ffun.indices),np.sort(ext)) or set(ffun.values)!={2,3,4}:
        raise RuntimeError('Boundary tags do not cover exactly all exterior facets')
    if len(cfun.indices)!=mesh.topology.index_map(3).size_local or set(cfun.values)!={1}:
        raise RuntimeError('Invalid myocardial cell tags')
    funcs,phi,psi,stats=fibers(mesh,ffun,args); info.update(stats)
    info['dolfinx_version']=dolfinx.__version__
    info['facet_counts']={name:int(len(ffun.find(m))) for name,(m,d) in MARKERS.items() if d==2}
    path=folder/'geometry.bp'
    ckpt.write_mesh(filename=path,mesh=mesh)
    for tags in (cfun,ffun):
        ckpt.write_meshtags(filename=path,mesh=mesh,meshtags=tags,meshtag_name=tags.name)
    for fun in (*funcs,phi,psi):
        ckpt.write_function(filename=path,u=fun,name=fun.name)
    el=funcs[0].ufl_element()
    descriptor=[int(el.basix_element.family),int(el.cell_type),int(el.degree),int(el.basix_element.discontinuous)]
    dump(folder/'microstructure_geometry.json',{f.name:descriptor for f in funcs})
    for file in ('markers.json','markers_geometry.json'):
        dump(folder/file,MARKERS)
    for file in ('info.json','info_geometry.json'):
        dump(folder/file,info)
    with io.XDMFFile(comm,folder/'mesh.xdmf','w') as out:
        out.write_mesh(mesh)
        for tags in (cfun,ffun):
            out.write_meshtags(tags,mesh.geometry,geometry_xpath="/Xdmf/Domain/Grid[@Name='mesh']/Geometry")
    for file,fields in [('microstructure-viz.bp',funcs),('laplace.bp',[phi,psi])]:
        try:
            with io.VTXWriter(comm,folder/file,fields,engine='BP4') as out:
                out.write(0.0)
        except (RuntimeError,ValueError) as exc:
            print(f'Visualization {file} failed (checkpoint retained): {exc}')
    # Smoke test independent reload (same numbering is NOT assumed).
    from lv_geometry import Geometry
    restored=Geometry.from_folder(comm,folder)
    if restored.mesh.topology.index_map(3).size_global!=mesh.topology.index_map(3).size_global:
        raise RuntimeError('Checkpoint mesh roundtrip failed')
    for name in ('f0','s0','n0'):
        vals=getattr(restored,name).x.array.real.reshape(-1,3)
        if not np.allclose(np.linalg.norm(vals,axis=1),1,atol=1e-8):
            raise RuntimeError(f'Checkpoint {name} roundtrip failed')
    if not np.array_equal(np.unique(restored.ffun.values),[2,3,4]):
        raise RuntimeError('Checkpoint markers roundtrip failed')
    print('Checkpoint read back successfully.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True,help='Folder containing original CAP EX files')
    p.add_argument('--output',type=Path,default=Path('meshes'))
    p.add_argument('--frame',default='1',help='EX node file number 1–20, or auto-ed')
    p.add_argument('--h',nargs='+',type=float,default=[3.0],help='Target sizes in mm')
    p.add_argument('--order',type=int,choices=[1,2],default=1)
    p.add_argument('--resolution',type=int,default=32,help='Reference triangles per patch direction')
    p.add_argument('--units',choices=['mm','cm','m'],default='mm')
    p.add_argument('--axis',choices=['x','z'],default='x',help='x: original; z: apex negative z')
    p.add_argument('--fiber-space',choices=['P_1','P_2','DG_0'],default='P_1')
    p.add_argument('--alpha-endo',type=float,default=-60)
    p.add_argument('--alpha-epi',type=float,default=60)
    p.add_argument('--beta-endo',type=float,default=0)
    p.add_argument('--beta-epi',type=float,default=0)
    p.add_argument('--apex-fraction',type=float,default=0.05)
    p.add_argument('--surface-only',action='store_true')
    p.add_argument('--mesh-only',action='store_true')
    p.add_argument('--gui',action='store_true')
    args=p.parse_args()
    if min(args.h)<=0 or args.resolution<4 or not 0<args.apex_fraction<0.3:
        p.error('Invalid h, resolution or apex fraction')
    if len(set(args.h))!=len(args.h): p.error('Repeated h values')
    if not (args.surface_only or args.mesh_only):
        from mpi4py import MPI
        if MPI.COMM_WORLD.size!=1: p.error('Run generator in serial; use MPI for simulation')
    args.output.mkdir(parents=True,exist_ok=True)
    if args.frame=='auto-ed':
        ranking={k:cavity_volume(*surface(args.input,k,16)[:3])/1000 for k in range(1,21)}
        frame=max(ranking,key=ranking.get)
        dump(args.output/'frame_cavity_volumes_cm3.json',ranking)
    else:
        frame=int(args.frame)
        if frame not in range(1,21): p.error('Frame must be 1–20')
    xyz,tri,groups,patches=surface(args.input,frame,args.resolution)
    print(f'Frame {frame}: {len(xyz)} vertices, {len(tri)} reference triangles')
    scale={'mm':1.,'cm':0.1,'m':0.001}[args.units]
    if args.axis=='z': xyz=xyz[:,[1,2,0]]*np.array([1,-1,-1])
    xyz*=scale
    write_surface(args.output/f'LV_frame{frame:02d}_surface.vtk',xyz,tri,groups)
    if args.surface_only: return
    for h in args.h:
        folder=args.output/f'LV_frame{frame:02d}_h{h:g}_P{args.order}_{args.units}_{args.axis}_{args.fiber_space}'
        folder.mkdir(exist_ok=False)
        info=dict(source='CAP SCD0004101 template',frame=frame,frame_selection=args.frame,
                  h_mm=h,units=args.units,axis=args.axis,geometry_order=args.order,
                  surface_resolution=args.resolution,fiber_space=args.fiber_space,
                  alpha_endo=args.alpha_endo,alpha_epi=args.alpha_epi,
                  beta_endo=args.beta_endo,beta_epi=args.beta_epi,apex_fraction=args.apex_fraction,
                  fiber_method='two harmonic coordinates, projected gradients, right-handed frame')
        info.update(gmsh_mesh(folder/'mesh.msh',xyz,tri,groups,patches,h*scale,args.order,args.gui))
        dump(folder/'info.json',info); dump(folder/'markers.json',MARKERS)
        if not args.mesh_only: export_fenics(folder,args,info)
        print(folder,info,flush=True)

if __name__=='__main__': main()
