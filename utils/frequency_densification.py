import torch
import torch.nn.functional as F
import numpy as np
import pywt


class FrequencyGuidedDensifier:
    def __init__(self, device='cuda', method='wavelet'):
        self.device = device
        self.method = method

    def extract_high_frequency_map(self, image):

        high_freq_maps = []
        
        for c in range(image.shape[0]):
            img_np = image[c].cpu().numpy()
            coeffs = pywt.wavedec2(img_np, 'db4', level=3)
            
            H, W = img_np.shape
            high_freq_full = np.zeros((H, W))
            

            for level in range(1, len(coeffs)):
                cH, cV, cD = coeffs[level]
                
                # 上采样到原尺寸
                cH_full = self._upsample_coefficients(cH, (H, W))
                cV_full = self._upsample_coefficients(cV, (H, W))
                cD_full = self._upsample_coefficients(cD, (H, W))
                

                weight = 2.0 ** (level - 1)
                level_energy = weight * (np.abs(cH_full) + np.abs(cV_full) + np.abs(cD_full))
                
                high_freq_full += level_energy
            
            high_freq_maps.append(torch.tensor(high_freq_full, device=self.device))
        
        combined_map = torch.stack(high_freq_maps).mean(dim=0)
        

        combined_map = torch.pow(combined_map / (combined_map.max() + 1e-6), 0.7)
        
        return combined_map

    def _upsample_coefficients(self, coeff, target_shape):
        from scipy.ndimage import zoom
        zoom_factors = (target_shape[0] / coeff.shape[0],
                        target_shape[1] / coeff.shape[1])
        return zoom(coeff, zoom_factors, order=1)

    def _project_3d_to_2d(self, means3D, viewpoint_camera):

        proj_matrix = viewpoint_camera.full_proj_transform
        means_proj = (proj_matrix @ torch.cat([
            means3D, torch.ones(means3D.shape[0], 1, device=means3D.device)
        ], dim=1).T).T
        
        ndc = means_proj[:, :2] / (means_proj[:, 3:4] + 1e-6)
        
        H = viewpoint_camera.image_height
        W = viewpoint_camera.image_width
        
        pixel_coords = torch.stack([
            (ndc[:, 0] + 1) * W / 2,
            (ndc[:, 1] + 1) * H / 2
        ], dim=1)
        
        return pixel_coords

    def _sample_importance_at_positions(self, importance_map, pixel_coords):

        H, W = importance_map.shape
        
        x = torch.clamp(pixel_coords[:, 0].long(), 0, W - 1)
        y = torch.clamp(pixel_coords[:, 1].long(), 0, H - 1)
        
        return importance_map[y, x]

    def generate_densification_candidates(self, high_freq_map, gaussians,
                                      viewpoint_camera, density_multiplier=1.0):

        means3D = gaussians.get_xyz  # [N,3]
        device = means3D.device

        if means3D.shape[0] == 0 or density_multiplier <= 0.0:
            return (torch.empty(0, 3, device=device),
                    torch.empty(0, dtype=torch.long, device=device))


        projected_2D = self._project_3d_to_2d(means3D, viewpoint_camera)
        importance_scores = self._sample_importance_at_positions(high_freq_map, projected_2D)
        importance_scores = torch.nan_to_num(importance_scores, nan=0.0, posinf=0.0, neginf=0.0)


        high_freq_threshold = torch.quantile(importance_scores, 0.97)
        candidate_indices = torch.where(importance_scores > high_freq_threshold)[0]

        if candidate_indices.numel() == 0:
            return (torch.empty(0, 3, device=device),
                    torch.empty(0, dtype=torch.long, device=device))


        base_children = 1
        K = int(max(1, min(16, round(base_children * float(density_multiplier)))))  # 每个父点 K 个子点

        parent_xyz = means3D[candidate_indices]                    # [P,3]
        parent_scales = gaussians.get_scaling[candidate_indices]   # [P,3]
        mean_scale = parent_scales.mean(dim=1, keepdim=True)       # [P,1]

        P = candidate_indices.shape[0]

        # 随机方向：N(0,1) → 归一化 → 单位向量
        rand_dirs = torch.randn(P, K, 3, device=device)
        rand_dirs = rand_dirs / (torch.norm(rand_dirs, dim=-1, keepdim=True) + 1e-6)  # [P,K,3]

        # 步长：局部半径
        step = mean_scale.unsqueeze(1) * 0.5    # [P,1,1] -> broadcast 到 [P,K,3]
        offsets = rand_dirs * step

        # 新位置：[P,K,3]
        new_positions = parent_xyz.unsqueeze(1) + offsets

        # 展平到 [P*K,3]
        new_positions = new_positions.reshape(-1, 3)

        # 对应的父索引 [P*K]
        parent_indices_flat = candidate_indices.repeat_interleave(K)

        return new_positions, parent_indices_flat


