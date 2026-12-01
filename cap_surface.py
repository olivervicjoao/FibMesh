"""Read this CAP LV template (16 Hermite hexes) and sample its labelled shell."""
from collections import Counter
from pathlib import Path
import re
import numpy as np

MARKERS = {'MYOCARDIUM': (1, 3), 'ENDO': (2, 2), 'EPI': (3, 2), 'BASE': (4, 2)}


def read_cap(folder, frame):
    folder = Path(folder)
    paths = list(folder.glob(f'*_{frame}.model.exnode'))
    if len(paths) != 1:
        raise ValueError(f'Expected one exnode for frame {frame}: {paths}')
    text = paths[0].read_text()
    focus = float(re.search(r'focus=\s*([\d.]+)', text)[1])
    nodes = {}
    for match in re.finditer(r'Node:\s*(\d+)\s*([^N]+)', text):
        nodes[int(match[1])] = np.array(match[2].split(), dtype=float)
    if set(nodes) != set(range(1, 41)) or any(v.size != 6 for v in nodes.values()):
        raise ValueError('Unexpected CAP node template')
    # Original angular values are rounded to 5 decimals. Restore quadrant angles
    # so that the periodic seam and collapsed apices are exactly coincident.
    for v in nodes.values():
        theta = round(v[5] / (np.pi / 2)) * np.pi / 2
        if abs(theta - v[5]) > 1e-5:
            raise ValueError('Unexpected non-quadrant theta')
        v[5] = theta
    text = (folder / 'GlobalHermiteParam.exelem').read_text()
    if 'c.Hermite*c.Hermite*l.Lagrange' not in text or 'decreasing in xi1' not in text:
        raise ValueError('Unexpected interpolation basis')
    records = []
    blocks = re.split(r'Element:\s*(\d+)\s+0\s+0\s*\n', text)
    for i in range(1, len(blocks), 2):
        body = blocks[i+1]
        faces = list(map(int, re.findall(r'0\s+(\d+)\s+0', body.split('Nodes:')[0])))
        n, scales = body.split('Nodes:')[1].split('Scale factors:')
        ids = np.array(n.split(), dtype=int)
        sf = np.array(scales.split(), dtype=float)
        if len(faces) != 6 or ids.size != 8 or sf.size != 40:
            raise ValueError('Unexpected element structure')
        if not (np.all(ids[:4] > 20) and np.all(ids[4:] <= 20)):
            raise ValueError('Unexpected transmural ordering')
        vals = np.array([nodes[k] for k in ids])
        vals[:, :4] *= sf[:32].reshape(8, 4)
        vals[:, 4:] *= sf[32:, None]
        # Unwrap the periodic angular coordinate, decreasing along xi1.
        for j in (0, 2, 4, 6):
            while vals[j, 5] < vals[j+1, 5] - 1e-8:
                vals[j, 5] += 2*np.pi
        vals[:, 5] = np.unwrap(vals[:, 5])
        records.append((int(blocks[i]), faces, vals))
    if len(records) != 16:
        raise ValueError('Expected 16 volume elements')
    return focus, records


def evaluate(a, v, xi):
    """Tensor-product Hermite (lambda), trilinear (mu and theta)."""
    xi = np.atleast_2d(xi)
    t, u, w = xi.T
    def herm(x):
        return (2*x**3-3*x**2+1, -2*x**3+3*x**2,
                x**3-2*x**2+x, x**3-x**2)
    ht, hu = herm(t), herm(u)
    lam, mu, theta = np.zeros((3, len(xi)))
    for j in range(8):
        i, k, l = j % 2, (j//2)%2, j//4
        L = w if l else 1-w
        lam += L*(ht[i]*hu[k]*v[j,0] + ht[i+2]*hu[k]*v[j,1]
                  + ht[i]*hu[k+2]*v[j,2] + ht[i+2]*hu[k+2]*v[j,3])
        N = (t if i else 1-t)*(u if k else 1-u)*L
        mu += N*v[j,4]
        theta += N*v[j,5]
    return a*np.column_stack((np.cosh(lam)*np.cos(mu),
                              np.sinh(lam)*np.sin(mu)*np.cos(theta),
                              np.sinh(lam)*np.sin(mu)*np.sin(theta)))


def surface(folder, frame, resolution=24):
    import trimesh
    a, records = read_cap(folder, frame)
    count = Counter(f for _, faces, _ in records for f in faces)
    pts, tris, groups, patches = [], [], [], []
    grid = np.linspace(0, 1, resolution+1)
    U, V = np.meshgrid(grid, grid, indexing='ij')
    for eid, faces, vals in records:
        for i, face in enumerate(faces):
            if count[face] != 1:
                continue
            if i == 2:  # collapsed apex face, not a physical surface
                if np.max(np.abs(vals[[0,1,4,5],4])) > 1e-10:
                    raise ValueError('Apex face is not collapsed')
                continue
            marker = {3: 4, 4: 2, 5: 3}.get(i)
            if marker is None:
                raise ValueError(f'Unexpected exterior face {face}')
            d = i//2
            free = [j for j in range(3) if j != d]
            xi = np.zeros((U.size, 3)); xi[:,d] = i%2
            xi[:,free] = np.column_stack((U.ravel(), V.ravel()))
            xyz = evaluate(a, vals, xi)
            start = len(pts); pts.extend(xyz)
            for j in range(resolution):
                for k in range(resolution):
                    p = start+j*(resolution+1)+k
                    q = p+resolution+1
                    tris.extend(((p,q,q+1),(p,q+1,p+1)))
                    groups.extend((marker,marker)); patches.extend((face,face))
    # Weld patch seams and collapse repeated apex vertices.
    pts = np.array(pts); tri = np.array(tris); groups = np.array(groups); patches = np.array(patches)
    mesh = trimesh.Trimesh(vertices=pts, faces=tri, process=False)
    mesh.merge_vertices(digits_vertex=7)
    keep = mesh.nondegenerate_faces(height=1e-9)
    mesh.update_faces(keep); groups = groups[keep]; patches = patches[keep]
    mesh.remove_unreferenced_vertices(); mesh.fix_normals()
    if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.body_count != 1 or mesh.volume <= 0:
        raise ValueError('Invalid reconstructed myocardial shell')
    return np.array(mesh.vertices), np.array(mesh.faces), groups, patches


def cavity_volume(points, faces, groups):
    """Endocardial volume closed by a fan at the mean basal rim; approximate ED ranking."""
    import trimesh
    shell = trimesh.Trimesh(vertices=points, faces=faces[groups==2][:,::-1], process=False)
    shell.remove_unreferenced_vertices()
    edges = shell.edges_sorted
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    rim = unique[counts==1]
    center = shell.vertices[np.unique(rim)].mean(axis=0)
    xyz = np.vstack((shell.vertices, center))
    cap = np.column_stack((rim, np.full(len(rim), len(xyz)-1)))
    closed = trimesh.Trimesh(vertices=xyz, faces=np.vstack((shell.faces, cap)), process=False)
    closed.fix_normals()
    if not closed.is_watertight:
        raise ValueError('Could not close endocardial rim')
    return float(closed.volume)


def patch_topology(tri, patches):
    """Extract oriented discrete B-rep curves and corners from labelled triangles."""
    from collections import defaultdict
    edge_faces = defaultdict(list)
    for p,t in zip(patches,tri):
        for a,b in zip(t,np.roll(t,-1)):
            a,b=int(a),int(b)
            edge_faces[tuple(sorted((a,b)))].append((int(p),a,b))
    interfaces=defaultdict(list)
    for edge,adj in edge_faces.items():
        if len(adj)!=2: raise ValueError('Non-manifold reference edge')
        (p,a,b),(q,c,d)=adj
        if (a,b)!=(d,c): raise ValueError('Inconsistent reference winding')
        if p!=q:
            if p>q: p,q,a,b=q,p,c,d
            interfaces[(p,q)].append((a,b))
    curves={}; bounds=defaultdict(list); corners=set()
    for (p,q),edges in sorted(interfaces.items()):
        successor=dict(edges); predecessor={b:a for a,b in edges}
        if len(successor)!=len(edges) or len(predecessor)!=len(edges):
            raise ValueError('Branching patch interface')
        starts=set(successor)-set(predecessor)
        while successor:
            starts=set(successor)-set(successor.values())
            if len(starts)==0: raise ValueError('Unexpected closed patch interface')
            a=min(starts); chain=[a]
            while chain[-1] in successor:
                chain.append(successor.pop(chain[-1]))
            tag=len(curves)+1; curves[tag]=np.array(chain,dtype=int)
            bounds[p].append(tag); bounds[q].append(-tag)
            corners.update((chain[0],chain[-1]))
    if set(bounds)!=set(patches): raise ValueError('Patch without boundary')
    # For each surface, verify its oriented boundary curves form a closed cycle.
    for p,cur in bounds.items():
        balance=Counter()
        for c in cur:
            v=curves[abs(c)] if c>0 else curves[abs(c)][::-1]
            balance[int(v[0])]+=1; balance[int(v[-1])]-=1
        if any(balance.values()): raise ValueError(f'Open boundary of patch {p}')
    return curves, dict(bounds), sorted(corners)
