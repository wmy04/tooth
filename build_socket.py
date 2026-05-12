import numpy as np
import trimesh
try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


# =========================
# 1. 输入输出文件
# =========================

input_root_stl = "第一左前磨牙_牙根截取.stl"
output_socket_stl = "第一左前磨牙_目标窝洞.stl"


# =========================
# 2. 间隙参数，单位 mm
# =========================

# 普通安全间隙
d_clearance = 0.50

# 局部限位接触区间隙
d_contact = 0.15


# =========================
# 3. 读取牙根模型
# =========================

root_mesh = trimesh.load_mesh(input_root_stl, process=True)

if isinstance(root_mesh, trimesh.Scene):
    root_mesh = trimesh.util.concatenate(tuple(root_mesh.geometry.values()))

if hasattr(root_mesh, "remove_degenerate_faces"):
    root_mesh.remove_degenerate_faces()
if hasattr(root_mesh, "remove_duplicate_faces"):
    root_mesh.remove_duplicate_faces()
root_mesh.remove_unreferenced_vertices()

trimesh.repair.fix_normals(root_mesh)

V = root_mesh.vertices.copy()
F = root_mesh.faces.copy()
N = root_mesh.vertex_normals.copy()

print("牙根模型读取成功：")
print(root_mesh)
print("牙根坐标范围：")
print(root_mesh.bounds)


# =========================
# 4. 检查法向方向
# =========================

center = V.mean(axis=0)
radial = V - center

# 如果法向整体朝内，就反向
if np.mean(np.sum(radial * N, axis=1)) < 0:
    N = -N
    print("法向已自动反向")
else:
    print("法向方向正常")


# =========================
# 5. 建立牙根局部坐标系
# =========================
# 用 PCA 找牙根长轴

V0 = V - center
cov = np.cov(V0.T)
eigvals, eigvecs = np.linalg.eigh(cov)

axis_z = eigvecs[:, np.argmax(eigvals)]
axis_z = axis_z / np.linalg.norm(axis_z)

tmp = np.array([1.0, 0.0, 0.0])
if abs(np.dot(tmp, axis_z)) > 0.9:
    tmp = np.array([0.0, 1.0, 0.0])

axis_x = tmp - np.dot(tmp, axis_z) * axis_z
axis_x = axis_x / np.linalg.norm(axis_x)

axis_y = np.cross(axis_z, axis_x)
axis_y = axis_y / np.linalg.norm(axis_y)


# =========================
# 6. 计算牙根表面点的深度和圆周角
# =========================

x = V0 @ axis_x
y = V0 @ axis_y
z = V0 @ axis_z

# 归一化深度：0 表示一端，1 表示另一端
depth = (z - z.min()) / (z.max() - z.min())

theta = np.arctan2(y, x)


# =========================
# 7. 平滑函数
# =========================

def smoothstep(edge0, edge1, value):
    t = np.clip((value - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# =========================
# 8. 生成沿深度变化的非均匀间隙
# =========================
# 牙根上部区域间隙略小，向下部渐变为标准安全间隙

upper_clearance = 0.40
transition_depth = 0.25

weight = smoothstep(0.0, transition_depth, depth)
d = upper_clearance + (d_clearance - upper_clearance) * weight

print("上部间隙 =", upper_clearance, "mm")
print("标准间隙 =", d_clearance, "mm")
print("最小间隙 =", d.min(), "mm")
print("最大间隙 =", d.max(), "mm")


# =========================
# 11. 沿法向生成目标窝洞
# =========================

V_socket = V + N * d[:, None]

socket_mesh = trimesh.Trimesh(
    vertices=V_socket,
    faces=F,
    process=True
)

trimesh.repair.fix_normals(socket_mesh)

socket_mesh.export(output_socket_stl)

print("目标窝洞模型已生成：", output_socket_stl)

# =========================
# 12. 加载供牙模型并导出组合 STL
# =========================

input_supply_stl = "第一左前磨牙.STL"
output_combined_stl = "第一左前磨牙_供牙与窝洞.stl"
output_gap_visualization_ply = "第一左前磨牙_间隙可视化.ply"
output_gap_plot = "间隙曲线.png"

supply_mesh = trimesh.load_mesh(input_supply_stl, process=True)
if isinstance(supply_mesh, trimesh.Scene):
    supply_mesh = trimesh.util.concatenate(tuple(supply_mesh.geometry.values()))

if hasattr(supply_mesh, "remove_degenerate_faces"):
    supply_mesh.remove_degenerate_faces()
if hasattr(supply_mesh, "remove_duplicate_faces"):
    supply_mesh.remove_duplicate_faces()
supply_mesh.remove_unreferenced_vertices()
trimesh.repair.fix_normals(supply_mesh)

combined_scene = trimesh.Scene({
    "supply": supply_mesh,
    "socket": socket_mesh,
})
combined_scene.export(output_combined_stl)
print("供牙与窝洞组合 STL 已生成：", output_combined_stl)

# =========================
# 13. 生成间隙颜色可视化 PLY
# =========================

def gap_color_map(values):
    values = np.array(values, dtype=float)
    vmin = values.min()
    vmax = values.max()
    if vmax <= vmin:
        return np.tile(np.array([255, 0, 0], dtype=np.uint8), (len(values), 1))

    t = (values - vmin) / (vmax - vmin)
    if plt is not None:
        cmap = plt.get_cmap("viridis")
        rgba = cmap(t)
        return (rgba[:, :3] * 255).astype(np.uint8)
    else:
        return np.stack([
            (255 * (1 - t)).astype(np.uint8),
            np.zeros_like(t, dtype=np.uint8),
            (255 * t).astype(np.uint8),
        ], axis=1)

colored_socket = socket_mesh.copy()
colors = gap_color_map(d)
colored_socket.visual.vertex_colors = colors
colored_socket.export(output_gap_visualization_ply)
print("间隙颜色可视化文件已生成：", output_gap_visualization_ply)

# =========================
# 14. 生成间隙大小曲线图
# =========================

if plt is not None:
    order = np.argsort(z)
    z_sorted = z[order]
    d_sorted = d[order]

    plt.figure(figsize=(8, 4))
    plt.plot(z_sorted, d_sorted, color="#1f77b4", linewidth=1)
    plt.xlabel("Z (mm)")
    plt.ylabel("Gap size (mm)")
    plt.title("间隙大小随 Z 轴变化")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_gap_plot, dpi=200)
    plt.close()
    print("间隙曲线图已生成：", output_gap_plot)
else:
    print("matplotlib 未安装，间隙曲线图未生成。请安装 matplotlib 后重新运行。" )