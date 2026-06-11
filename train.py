#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import sys
import uuid
import time
from tqdm import tqdm
import cv2
import numpy as np
import torch
import torchvision
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
from scene import Scene, GaussianModel
from gaussian_renderer import render, network_gui


from utils.loss_utils import l1_loss, l2_loss, nearMean_map, ssim
from utils.image_utils import psnr, normalize_depth, depth_colorize_with_mask
from utils.general_utils import safe_state
from utils.frequency_densification import FrequencyGuidedDensifier
import torch.nn.functional as F
from lpipsPyTorch import lpips

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

import warnings
warnings.filterwarnings("ignore")


def measure_fps(gaussians, scene, pipe, background, num_warmup=10, num_benchmark=100):
    """
    对渲染进行基准测试，返回平均FPS。
    
    选取测试集（如果有）或训练集的相机，循环渲染多帧，
    用 CUDA Event 精确计时，排除 warmup 阶段。
    """
    test_cameras = scene.getTestCameras()
    if not test_cameras or len(test_cameras) == 0:
        test_cameras = scene.getTrainCameras()
    
    if not test_cameras or len(test_cameras) == 0:
        print("警告：没有可用相机进行FPS测试")
        return 0.0

    num_cameras = len(test_cameras)
    
    # Warmup：让GPU进入稳定工作状态
    print(f"FPS测试：预热 {num_warmup} 帧...")
    with torch.no_grad():
        for i in range(num_warmup):
            cam = test_cameras[i % num_cameras]
            _ = render(cam, gaussians, pipe, background)
        torch.cuda.synchronize()

        # 正式基准测试
        print(f"FPS测试：渲染 {num_benchmark} 帧...")
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        for i in range(num_benchmark):
            cam = test_cameras[i % num_cameras]
            _ = render(cam, gaussians, pipe, background)
        end_event.record()

        torch.cuda.synchronize()
        elapsed_ms = start_event.elapsed_time(end_event)
        elapsed_s = elapsed_ms / 1000.0

    fps = num_benchmark / elapsed_s
    avg_frame_time_ms = elapsed_ms / num_benchmark

    print(f"FPS测试结果：{fps:.2f} FPS（平均每帧 {avg_frame_time_ms:.2f} ms）")
    return fps


def write_training_stats(log_path, total_training_time, total_gaussians,
                         peak_memory_mb, current_memory_mb, fps, iterations, dataset_path):
    """将所有统计指标写入日志文件"""
    
    hours = int(total_training_time // 3600)
    minutes = int((total_training_time % 3600) // 60)
    seconds = total_training_time % 60

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "Unknown"

    avg_frame_ms = (1000.0 / fps) if fps > 0 else float('inf')

    content = f"""{'='*60}
3D Gaussian Splatting 训练统计报告
{'='*60}

数据集路径: {dataset_path}
总迭代次数: {iterations}
GPU设备: {gpu_name}
统计时间: {time.strftime('%Y-%m-%d %H:%M:%S')}

{'─'*60}
核心指标
{'─'*60}

1. 训练时间:
   - 总耗时: {hours}h {minutes}m {seconds:.2f}s ({total_training_time:.2f} 秒)

2. 渲染帧率 (FPS):
   - 平均FPS: {fps:.2f}
   - 平均每帧耗时: {avg_frame_ms:.2f} ms

3. 显存用量:
   - 峰值显存: {peak_memory_mb:.2f} MB ({peak_memory_mb/1024:.2f} GB)
   - 当前显存: {current_memory_mb:.2f} MB ({current_memory_mb/1024:.2f} GB)

4. 高斯点总数:
   - 最终数量: {total_gaussians:,}

{'='*60}
"""

    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(content)

    # 同时打印到控制台
    print(content)


def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, usedepth=False, usedepthReg=False):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, Depthoptim=usedepth)

    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    # 初始化频域致密化器
    freq_densifier = FrequencyGuidedDensifier(device='cuda', method='wavelet')

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = None

    ema_loss_for_log = 0.0
    ema_depthloss_for_log, deploss = 0.0, torch.zeros(1)
    ema_colorloss_for_log = 0.0
    
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1

    # ========== 记录训练开始时间 ==========
    torch.cuda.synchronize()
    training_start_time = time.time()
    
    for iteration in range(first_iter, opt.iterations + 1):        
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifer)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = {i: cam for i, cam in enumerate(scene.getTrainCameras().copy())}
        result_i = np.random.choice(list(viewpoint_stack.keys()))
        viewpoint_cam = viewpoint_stack.pop(result_i)

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background

        render_pkg = render(viewpoint_cam, gaussians, pipe, bg)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        # Loss
        gt_image = viewpoint_cam.original_image.cuda()

        Ll1 = l1_loss(image, gt_image)
        loss = ((1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image)))

        # 主损失反向传播
        loss.backward(retain_graph=True)  
        iter_end.record()

        # ============ 颜色监督损失============
        color_loss = torch.tensor(0.0, device='cuda')
        if (iteration >= 0):
            color_loss = compute_color_loss(gaussians, viewpoint_cam, gt_image, render_pkg)
            color_loss.backward()
                
                

        # ============ 进入无梯度上下文 ============
        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_depthloss_for_log = 0.2 * deploss.item() + 0.8 * ema_depthloss_for_log
            ema_colorloss_for_log = 0.3 * color_loss.item() + 0.7 * ema_colorloss_for_log

            if iteration % 10 == 0:
                progress_bar.set_postfix({
                    "Loss": f"{ema_loss_for_log:.{7}f}",
                    "Deploss": f"{ema_depthloss_for_log:.4f}",
                    "ColorLoss": f"{ema_colorloss_for_log:.4f}",
                    "#pts": gaussians._xyz.shape[0]
                })
                progress_bar.update(10)

            # Log and save
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), 
                          testing_iterations, scene, render, (pipe, background, True), 
                          txt_path=os.path.join(args.model_path, "metric.txt"))
            
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            # ============ 频域引导致密化 ============
            freq_densified = False
            if (iteration > opt.densify_from_iter and
                iteration < opt.densify_until_iter and
                iteration % (opt.densification_interval * 2) == 0):
               
                current_num_gaussians = len(gaussians.get_xyz)
                max_gaussians = 30000000000

                if current_num_gaussians < max_gaussians:
                    print(f"\n[ITER {iteration}] 开始频域引导致密化...")
                    freq_densified = True
                    # 1. 提取高频图
                    high_freq_map = freq_densifier.extract_high_frequency_map(gt_image)
                    # 2. 生成候选点
                    new_positions, parent_indices = \
                        freq_densifier.generate_densification_candidates(
                            high_freq_map,
                            gaussians,
                            viewpoint_cam,
                            density_multiplier=6.0
                        )
                    # 3. 限制新增点数量
                    max_new = min(1000000, (max_gaussians - current_num_gaussians) // 5)
                    if len(new_positions) > max_new:
                        new_positions = new_positions[:max_new]
                        parent_indices = parent_indices[:max_new]
                    # 4. 执行致密化
                    if len(new_positions) > 0:
                        old_num = len(gaussians.get_xyz)
                        gaussians.frequency_guided_densify(
                            new_positions,
                            parent_indices,
                            viewpoint_camera=viewpoint_cam,
                        )
                        new_num = len(gaussians.get_xyz)
                        print(f"[ITER {iteration}] 频域致密化完成: +{new_num - old_num} 个高斯点 ")
                    else:
                        print(f"[ITER {iteration}] 未找到高频区域候选点")

            # ============ 标准致密化 ============
            if iteration < opt.densify_until_iter and not freq_densified:
                gaussians.max_radii2D[visibility_filter] = torch.max(
                    gaussians.max_radii2D[visibility_filter], 
                    radii[visibility_filter]
                )
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold)

            if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

            # 保存检查点
            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

    # ========== 训练结束，记录时间 ==========
    torch.cuda.synchronize()
    training_end_time = time.time()
    total_training_time = training_end_time - training_start_time

    # ========== 统计训练后指标 ==========
    print("\n" + "="*60)
    print("训练完成，开始统计指标...")
    print("="*60)

    # 1. 总高斯数量
    total_gaussians = gaussians.get_xyz.shape[0]

    # 2. 显存用量（峰值）
    peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    current_memory_mb = torch.cuda.memory_allocated() / (1024 ** 2)

    # 3. FPS 基准测试
    fps = measure_fps(gaussians, scene, pipe, background)

    # 4. 写入日志文件
    log_path = os.path.join(dataset.model_path, "training_stats.log")
    write_training_stats(
        log_path=log_path,
        total_training_time=total_training_time,
        total_gaussians=total_gaussians,
        peak_memory_mb=peak_memory_mb,
        current_memory_mb=current_memory_mb,
        fps=fps,
        iterations=opt.iterations,
        dataset_path=dataset.source_path
    )

    print(f"\n指标日志已写入: {log_path}")


# ============ 颜色监督函数 ============
def compute_color_loss(gaussians, viewpoint_cam, gt_image, render_pkg):
   
    try:
        num_total = len(gaussians.get_xyz)
        if num_total == 0:
            return torch.tensor(0.0, device='cuda')
        
        # 随机采样高斯进行监督
        sample_size = min(500, max(100, num_total // 20))
        sample_indices = torch.randperm(num_total, device='cuda')[:sample_size]
        
        # 投影到图像空间
        means3D = gaussians.get_xyz[sample_indices]
        proj_matrix = viewpoint_cam.full_proj_transform
        means_proj = (proj_matrix @ torch.cat([
            means3D, torch.ones(means3D.shape[0], 1, device='cuda')
        ], dim=1).T).T
        
        ndc = means_proj[:, :2] / (means_proj[:, 3:4] + 1e-6)
        
        H, W = viewpoint_cam.image_height, viewpoint_cam.image_width
        pixel_x = torch.clamp(((ndc[:, 0] + 1) * W / 2).long(), 0, W - 1)
        pixel_y = torch.clamp(((ndc[:, 1] + 1) * H / 2).long(), 0, H - 1)
        
        # 过滤有效像素
        valid_mask = (pixel_x >= 0) & (pixel_x < W) & (pixel_y >= 0) & (pixel_y < H)
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device='cuda')
        
        pixel_x = pixel_x[valid_mask]
        pixel_y = pixel_y[valid_mask]
        valid_indices = sample_indices[valid_mask]
        
        # 从GT图像采样颜色
        gt_colors = gt_image[:, pixel_y, pixel_x].T  # [N, 3]
        
        # 获取高斯的SH颜色（仅DC分量）
        predicted_sh = gaussians._features_dc[valid_indices].squeeze(1)  # [N, 3]

        SH_C0 = 0.28209479177387814
        predicted_rgb = predicted_sh * SH_C0 + 0.5
        predicted_rgb = torch.clamp(predicted_rgb, 0, 1)
        
        # L1损失
        color_loss = torch.nn.functional.l1_loss(predicted_rgb, gt_colors)
        
        # 颜色平滑正则
        if len(valid_indices) > 1:
            color_var = predicted_rgb.var(dim=0).mean()
            smooth_loss = torch.relu(color_var - 0.1) * 0.01
            color_loss = color_loss + smooth_loss
        
        return color_loss * 0.15
        
    except Exception as e:
        print(f"颜色损失计算错误: {e}")
        return torch.tensor(0.0, device='cuda')


def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(os.path.join(args.model_path))
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, txt_path=None):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : scene.getTrainCameras()[:2]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test, ssim_test, lpips_test = 0.0, 0.0, 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    render_pkg = renderFunc(viewpoint, scene.gaussians, *renderArgs)
                    image = torch.clamp(render_pkg["render"], 0.0, 1.0)
                    depth = render_pkg['depth']
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)

                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render_origin".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)

                    if txt_path is not None: 
                        elements = txt_path.split("\\")
                        elements = elements[:-1]
                        render_path = os.path.join(*elements,f"render_{iteration:05d}")
                        os.makedirs(render_path, exist_ok=True)

                        # RGB
                        render_image_path = os.path.join(render_path, f"{config['name']}_{idx:03d}_render.png")
                        gt_image_path = os.path.join(render_path, f"{config['name']}_{idx:03d}_gt.png")
                        torchvision.utils.save_image(image, render_image_path)
                        torchvision.utils.save_image(gt_image, gt_image_path)

                        # depth.
                        depth_path = os.path.join(render_path, f"{config['name']}_{idx:03d}_depth.png")
                        depth = ((depth_colorize_with_mask(depth.cpu().numpy()[None])).squeeze() * 255.0).astype(np.uint8)
                        cv2.imwrite(depth_path, depth[:,:,::-1])
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                    ssim_test += ssim(image, gt_image).mean().double()
                    lpips_test += lpips(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                ssim_test /= len(config['cameras'])
                lpips_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])          
                print(f"[ITER {iteration}] Evaluating {config['name']}: L1 {l1_test:.6f} PSNR {psnr_test:.2f}")
                if config['name'] == 'test':
                    with open(txt_path,"a") as fp:
                        print(f"{iteration}_{psnr_test:.6f}_{ssim_test:.6f}_{lpips_test:.6f}", file=fp)

                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - ssim', ssim_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - lpips', lpips_test, iteration)

        if tb_writer:
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[5000, 10000, 30000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[5000, 12000, 30000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[5000, 12000, 30000])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--depth", action="store_true")
    parser.add_argument("--usedepthReg", action="store_true")
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, 
             args.start_checkpoint, args.debug_from, usedepth=args.depth, usedepthReg=args.usedepthReg)

    print("\nTraining complete.")