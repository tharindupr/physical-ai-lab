"""Pixel + depth -> 3D point in the robot base frame (and back).

Pinhole camera model:
  * Intrinsics come from the MuJoCo camera's vertical field of view (fovy):
        f  = (H / 2) / tan(fovy / 2)      (pixels; square pixels, so fx = fy = f)
        cx = W / 2,  cy = H / 2
  * Extrinsics come from the camera's pose in the world (data.cam_xpos, data.cam_xmat).
    A MuJoCo camera looks along its local -z axis, with +x to the right of the image
    and +y up in the image.
  * Pixels: u to the right, v DOWN, origin at the top-left corner.
  * Depth: distance along the viewing axis, in metres (what Sim.render_depth returns).

The world frame of this scene is the robot base frame, so world points are robot-frame points.
"""

from __future__ import annotations

import numpy as np


def intrinsics(model, camera: str, width: int, height: int) -> tuple[float, float, float, float]:
    """(fx, fy, cx, cy) in pixels for a named camera at a given image size."""
    fovy = np.deg2rad(model.cam_fovy[model.camera(camera).id])
    f = 0.5 * height / np.tan(fovy / 2)
    return f, f, width / 2, height / 2


def camera_pose(model, data, camera: str) -> tuple[np.ndarray, np.ndarray]:
    """Camera position (3,) and rotation matrix (3, 3) in the world frame."""
    cid = model.camera(camera).id
    return data.cam_xpos[cid].copy(), data.cam_xmat[cid].reshape(3, 3).copy()


def pixel_to_world(model, data, camera: str, u: float, v: float, depth: float,
                   width: int, height: int) -> np.ndarray:
    """Back-project pixel (u, v) at a given depth (m) to a 3D point in the robot frame."""
    fx, fy, cx, cy = intrinsics(model, camera, width, height)
    # Point in the camera frame (MuJoCo convention: looking down -z, y up).
    p_cam = np.array([(u - cx) * depth / fx, -(v - cy) * depth / fy, -depth])
    pos, R = camera_pose(model, data, camera)
    return pos + R @ p_cam


def world_to_pixel(model, data, camera: str, point, width: int, height: int) -> tuple[float, float, float]:
    """Project a 3D robot-frame point to (u, v, depth)."""
    fx, fy, cx, cy = intrinsics(model, camera, width, height)
    pos, R = camera_pose(model, data, camera)
    p_cam = R.T @ (np.asarray(point, dtype=float) - pos)
    depth = -p_cam[2]
    return cx + fx * p_cam[0] / depth, cy - fy * p_cam[1] / depth, depth


def depth_at(depth_image: np.ndarray, u: float, v: float, window: int = 2) -> float:
    """Median depth in a small window around (u, v); robust to edge pixels."""
    h, w = depth_image.shape
    ui, vi = int(round(u)), int(round(v))
    patch = depth_image[max(vi - window, 0):min(vi + window + 1, h), max(ui - window, 0):min(ui + window + 1, w)]
    return float(np.median(patch))


def pixel_to_robot(robot, u: float, v: float, depth_image: np.ndarray, camera: str = "front") -> np.ndarray:
    """Convenience: pixel in an image from `robot`'s camera -> robot-frame point (surface hit)."""
    h, w = depth_image.shape
    d = depth_at(depth_image, u, v)
    return pixel_to_world(robot.sim.model, robot.sim.data, camera, u, v, d, w, h)


def from_normalised(u: float, v: float, width: int, height: int, scale: float = 1000.0) -> tuple[float, float]:
    """Convert coordinates on a 0..scale grid to pixels.

    Many VLMs (including the Qwen-VL family that Cosmos Reason 2 builds on) answer with
    coordinates normalised to 0..1000 rather than real pixels. Check what yours does.
    """
    return u / scale * width, v / scale * height
