"""Independent loader for checkpoints written by generate_lv.py."""
from pathlib import Path
from dataclasses import dataclass
import json

@dataclass
class Geometry:
    mesh: object
    markers: dict
    cfun: object
    ffun: object
    f0: object
    s0: object
    n0: object
    info: dict
    efun: object = None
    vfun: object = None
    quadrature_degree: int = 4

    @classmethod
    def from_folder(cls, comm, folder, ghost_mode=None):
        import io4dolfinx as ckpt
        from dolfinx import fem,mesh as dmesh
        folder=Path(folder); path=folder/'geometry.bp'
        def metadata(name):
            return comm.bcast(json.loads((folder/name).read_text()) if comm.rank==0 else None,root=0)
        if ghost_mode is None: ghost_mode=dmesh.GhostMode.shared_facet
        mesh=ckpt.read_mesh(filename=path,comm=comm,ghost_mode=ghost_mode)
        mesh.topology.create_connectivity(2,3)
        cfun=ckpt.read_meshtags(filename=path,mesh=mesh,meshtag_name='Cell tags')
        ffun=ckpt.read_meshtags(filename=path,mesh=mesh,meshtag_name='Facet tags')
        info=metadata('info_geometry.json')
        family,degree={'P_1':('Lagrange',1),'P_2':('Lagrange',2),'DG_0':('DG',0)}[info['fiber_space']]
        W=fem.functionspace(mesh,(family,degree,(3,)))
        funcs=[]
        for name in ('f0','s0','n0'):
            f=fem.Function(W,name=name); ckpt.read_function(filename=path,u=f,name=name); f.x.scatter_forward(); funcs.append(f)
        return cls(mesh,{k:tuple(v) for k,v in metadata('markers_geometry.json').items()},cfun,ffun,*funcs,info)

    @property
    def dx(self):
        import ufl
        return ufl.Measure('dx',domain=self.mesh,subdomain_data=self.cfun,metadata={'quadrature_degree':self.quadrature_degree})

    @property
    def ds(self):
        import ufl
        return ufl.Measure('ds',domain=self.mesh,subdomain_data=self.ffun,metadata={'quadrature_degree':self.quadrature_degree})


def load_coordinate(folder,geo,name):
    from dolfinx import fem
    import io4dolfinx as ckpt
    if name not in ('transmural','apicobasal'): raise ValueError(name)
    f=fem.Function(fem.functionspace(geo.mesh,('Lagrange',1)),name=name)
    ckpt.read_function(filename=Path(folder)/'geometry.bp',u=f,name=name)
    f.x.scatter_forward(); return f
