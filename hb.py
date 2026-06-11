import numpy as np
import struct
import os
from pathlib import Path


def read_points3D_binary(path_to_model_file):
    """
    读取COLMAP的points3D.bin文件
    返回点云数据：positions (N, 3), colors (N, 3)
    """
    points3D = {}
    with open(path_to_model_file, "rb") as fid:
        num_points = struct.unpack("Q", fid.read(8))[0]
        for _ in range(num_points):
            binary_point_line_properties = fid.read(43)
            point3D_id = struct.unpack("Q", binary_point_line_properties[0:8])[0]
            xyz = struct.unpack("ddd", binary_point_line_properties[8:32])
            rgb = struct.unpack("BBB", binary_point_line_properties[32:35])
            error = struct.unpack("d", binary_point_line_properties[35:43])[0]
            track_length = struct.unpack("Q", fid.read(8))[0]
            track_elems = fid.read(8 * track_length)
            
            points3D[point3D_id] = {
                'xyz': np.array(xyz),
                'rgb': np.array(rgb),
                'error': error
            }
    
    positions = np.array([p['xyz'] for p in points3D.values()])
    colors = np.array([p['rgb'] for p in points3D.values()])
    
    return positions, colors


def read_ply(ply_path):
    """
    读取PLY格式的点云文件
    返回点云数据：positions (N, 3), colors (N, 3)
    """
    with open(ply_path, 'rb') as f:
        # 读取header
        line = f.readline().decode('utf-8').strip()
        if line != 'ply':
            raise ValueError("不是有效的PLY文件")
        
        num_vertices = 0
        properties = []
        
        while True:
            line = f.readline().decode('utf-8').strip()
            if line.startswith('element vertex'):
                num_vertices = int(line.split()[-1])
            elif line.startswith('property'):
                properties.append(line.split()[2])
            elif line == 'end_header':
                break
        
        # 读取数据
        # 假设格式为: x y z [nx ny nz] r g b
        has_normals = 'nx' in properties or 'normal_x' in properties
        
        positions = []
        colors = []
        
        for _ in range(num_vertices):
            if has_normals:
                # x, y, z, nx, ny, nz, r, g, b (每个都是float32或uint8)
                data = struct.unpack('ffffffBBB', f.read(4*6 + 3))
                positions.append(data[0:3])
                colors.append(data[6:9])
            else:
                # x, y, z, r, g, b
                data = struct.unpack('fffBBB', f.read(4*3 + 3))
                positions.append(data[0:3])
                colors.append(data[3:6])
        
        positions = np.array(positions, dtype=np.float32)
        colors = np.array(colors, dtype=np.uint8)
        
        return positions, colors


def write_ply(output_path, positions, colors):
    """
    将聚合后的点云保存为PLY格式
    """
    num_points = len(positions)
    
    with open(output_path, 'wb') as f:
        # 写入header
        header = f"""ply
format binary_little_endian 1.0
element vertex {num_points}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
"""
        f.write(header.encode('utf-8'))
        
        # 写入数据
        for i in range(num_points):
            pos = positions[i].astype(np.float32)
            col = colors[i].astype(np.uint8)
            f.write(struct.pack('fffBBB', pos[0], pos[1], pos[2], 
                              col[0], col[1], col[2]))


def merge_point_clouds(bin_path, ply_path, output_path):
    """
    合并两个点云文件
    """
    print(f"读取BIN文件: {bin_path}")
    positions_bin, colors_bin = read_points3D_binary(bin_path)
    print(f"  - 点数: {len(positions_bin)}")
    
    print(f"读取PLY文件: {ply_path}")
    positions_ply, colors_ply = read_ply(ply_path)
    print(f"  - 点数: {len(positions_ply)}")
    
    # 合并点云
    merged_positions = np.vstack([positions_bin, positions_ply])
    merged_colors = np.vstack([colors_bin, colors_ply])
    
    print(f"\n合并后总点数: {len(merged_positions)}")
    
    # 保存结果
    print(f"保存到: {output_path}")
    write_ply(output_path, merged_positions, merged_colors)
    print("完成!")


if __name__ == "__main__":
    # 设置路径
    datadir = "datadir/trex"
    bin_file = os.path.join(datadir, "sparse/0/points3D_3views_aug.bin")
    ply_file = os.path.join(datadir, "3_views/dense/fused.ply")
    output_file = os.path.join(datadir, "sparse/0/merged.ply")
    
    # 检查文件是否存在
    if not os.path.exists(bin_file):
        print(f"错误: BIN文件不存在: {bin_file}")
        exit(1)
    
    if not os.path.exists(ply_file):
        print(f"错误: PLY文件不存在: {ply_file}")
        exit(1)
    
    # 执行合并
    merge_point_clouds(bin_file, ply_file, output_file)
