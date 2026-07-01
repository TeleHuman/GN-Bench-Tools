import math
from typing import Optional, Tuple

import numpy as np
import torch
from gsplat.rendering import rasterization as gsplat_rasterization


def _get_gaussian_tensors(
    gaussians,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    return (
        gaussians.get_xyz.contiguous(),
        gaussians.get_scaling.contiguous(),
        gaussians.get_rotation.contiguous(),
        gaussians.get_opacity.squeeze(-1).contiguous(),
        gaussians.get_features.contiguous(),
    )


def _build_look_at_matrix(
    eye: np.ndarray, target: np.ndarray, up: np.ndarray
) -> np.ndarray:
    z_axis = target - eye
    norm = np.linalg.norm(z_axis)
    if norm < 1e-8:
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    else:
        z_axis /= norm

    x_axis = np.cross(z_axis, up)
    norm_x = np.linalg.norm(x_axis)
    if norm_x < 1e-8:
        x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        x_axis /= norm_x

    y_axis = np.cross(z_axis, x_axis)

    view = np.eye(4, dtype=np.float32)
    view[0, :3] = x_axis
    view[1, :3] = y_axis
    view[2, :3] = z_axis
    view[:3, 3] = -view[:3, :3] @ eye
    return view


def _build_pinhole_camera(
    eye: np.ndarray,
    target: np.ndarray,
    width: int,
    height: int,
    fovy: float,
    fovx: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    view_mat = _build_look_at_matrix(eye, target, up)
    viewmats = torch.from_numpy(view_mat)[None, ...].to(device)

    fx = float(width) / (2.0 * math.tan(fovx * 0.5))
    fy = float(height) / (2.0 * math.tan(fovy * 0.5))
    cx = float(width) * 0.5
    cy = float(height) * 0.5

    intrinsics = torch.tensor(
        [[[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]],
        dtype=torch.float32,
        device=device,
    )
    return viewmats, intrinsics


def render_camera_gsplat(
    gaussians,
    eye: np.ndarray,
    target: np.ndarray,
    width: int,
    height: int,
    fovy: float,
    fovx: float,
    bg_color: torch.Tensor,
    device: torch.device,
    render_depth: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    means, scales, quats, opacities, colors = _get_gaussian_tensors(gaussians)
    viewmats, intrinsics = _build_pinhole_camera(
        eye, target, width, height, fovy, fovx, device
    )
    render_mode = "RGB+ED" if render_depth else "RGB"

    renders, _, _ = gsplat_rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmats,
        Ks=intrinsics,
        width=width,
        height=height,
        near_plane=0.01,
        far_plane=100.0,
        backgrounds=bg_color[None, :],
        sh_degree=gaussians.active_sh_degree,
        render_mode=render_mode,
        rasterize_mode="classic",
        absgrad=False,
        sparse_grad=False,
        packed=False,
        camera_model="pinhole",
    )

    rgb = renders[0, :, :, :3].clamp(0.0, 1.0).detach().cpu().numpy()
    depth = None
    if render_depth:
        depth = renders[0, :, :, 3].detach().float().cpu().numpy()
    return rgb, depth


def _build_bev_camera(
    meta: dict,
    map_width: int,
    map_height: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    width = max(1, int(map_width))
    height = max(1, int(map_height))

    left_world = float(meta["left"])
    right_world = float(meta["right"])
    top_world = float(meta["top"])
    bottom_world = float(meta["bottom"])
    upper_z = float(meta["upper_z"])

    width_m = max(right_world - left_world, 1e-6)
    height_m = max(top_world - bottom_world, 1e-6)
    cx = (left_world + right_world) * 0.5
    cy = (top_world + bottom_world) * 0.5
    camera_z = upper_z + 1.0

    fx = float(max(width - 1, 1) / width_m)
    fy = float(max(height - 1, 1) / height_m)
    cx_pix = float(max(width - 1, 1) * 0.5)
    cy_pix = float(max(height - 1, 1) * 0.5)

    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = np.array(
        [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]],
        dtype=np.float32,
    )
    c2w[:3, 3] = np.array([cx, cy, camera_z], dtype=np.float32)

    viewmats = torch.linalg.inv(torch.from_numpy(c2w))[None, ...].to(device)
    intrinsics = torch.tensor(
        [[[fx, 0.0, cx_pix], [0.0, fy, cy_pix], [0.0, 0.0, 1.0]]],
        dtype=torch.float32,
        device=device,
    )

    return viewmats, intrinsics, width, height


def _get_bev_gaussian_tensors(
    gaussians, meta: dict
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    means, scales, quats, opacities, colors = _get_gaussian_tensors(gaussians)

    upper_z = meta.get("upper_z") if meta is not None else None
    if upper_z is not None:
        keep = means[:, 2] <= float(upper_z)
        if torch.any(keep):
            means = means[keep]
            scales = scales[keep]
            quats = quats[keep]
            opacities = opacities[keep]
            colors = colors[keep]
        else:
            print("Warning: BEV z clip removed all gaussians; rendering full scene.")

    return (
        means.contiguous(),
        scales.contiguous(),
        quats.contiguous(),
        opacities.contiguous(),
        colors.contiguous(),
    )


def render_bev_gsplat(
    gaussians,
    meta: dict,
    map_width: int,
    map_height: int,
    bg_color: torch.Tensor,
    device: torch.device,
) -> Optional[np.ndarray]:
    if gaussians is None or meta is None:
        return None

    try:
        means, scales, quats, opacities, colors = _get_bev_gaussian_tensors(
            gaussians, meta
        )
        viewmats, intrinsics, width, height = _build_bev_camera(
            meta, map_width, map_height, device
        )
        renders, _, _ = gsplat_rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmats,
            Ks=intrinsics,
            width=width,
            height=height,
            backgrounds=bg_color[None, :],
            sh_degree=gaussians.active_sh_degree,
            rasterize_mode="classic",
            absgrad=False,
            sparse_grad=False,
            packed=False,
            camera_model="ortho",
        )
        rendered = renders[0, :, :, :3].clamp(0.0, 1.0).detach().cpu().numpy()
        rendered = rendered * 255.0
        return rendered.astype(np.uint8)
    except Exception as exc:
        print(f"Warning: failed to render scene BEV: {exc}")
        return None
