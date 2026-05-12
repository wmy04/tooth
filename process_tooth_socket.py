import trimesh
import numpy as np

input_stl = "第一左前磨牙.STL"

mesh = trimesh.load_mesh(input_stl, process=True)

if isinstance(mesh, trimesh.Scene):
    mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))

V = mesh.vertices
F = mesh.faces
z = V[:, 2]

print("Z min =", mesh.bounds[0, 2])
print("Z max =", mesh.bounds[1, 2])
print("Z height =", mesh.bounds[1, 2] - mesh.bounds[0, 2])

# 牙冠/牙根分界高度，需要你试几个值
root_start_z = 10.0

# 关键修改：保留 z 大于 root_start_z 的部分
face_mask = np.all(z[F] > root_start_z, axis=1)

root_faces = F[face_mask]

root_mesh = trimesh.Trimesh(
    vertices=V,
    faces=root_faces,
    process=True
)

root_mesh.remove_unreferenced_vertices()

root_mesh.export("第一左前磨牙_牙根截取.stl")

print("牙根模型已导出")
print(root_mesh)
print(root_mesh.bounds)