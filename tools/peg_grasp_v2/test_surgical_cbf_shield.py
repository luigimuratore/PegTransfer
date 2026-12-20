#!/usr/bin/env python3
"""Unit tests for the Surgical CBF-QP Hard Safety Shield (obstacle, inter-tool, visibility barriers)."""
import numpy as np
from surgical_cbf_shield import CameraSpec, SphericalObstacle, SurgicalCBFShield, solve_box_cbf_qp


def test_qp_zero_modification_when_safe():
    u_nom = np.array([0.4, -0.3, 0.2])
    A = np.array([[1.0, 0.0, 0.0]])
    b = np.array([-0.5])
    u = solve_box_cbf_qp(u_nom, A, b)
    assert np.allclose(u, u_nom, atol=1e-7)


def test_obstacle_cbf_enforces_forward_invariance():
    obs = SphericalObstacle(name='vessel', center=np.array([0.02, 0.0, 0.06]), radius_m=0.012, margin_m=0.003, gamma=5.0)
    shield = SurgicalCBFShield(obstacles=[obs], enable_visibility=False, enable_intertool=False)
    p = np.array([0.00, 0.0, 0.06], dtype=np.float64)
    dt = 0.01
    for _ in range(300):
        # Nominal command aggressively pushes straight into the organ center!
        u_nom = np.array([1.0, 0.0, 0.0])
        u_safe, info = shield.filter_single_arm(p, u_nom)
        p = p + (0.025 * u_safe) * dt
        dist = float(np.linalg.norm(p - obs.center))
        assert dist >= obs.radius_m + 0.002, f'Obstacle penetrated: dist={dist*1000:.2f}mm < {obs.radius_m*1000:.2f}mm'
    assert p[2] > 0.068, 'Tangential glide should smoothly route over the organ dome'


def test_intertool_cbf_prevents_collision():
    shield = SurgicalCBFShield(obstacles=[], enable_visibility=False, enable_intertool=True, d_tool_free_m=0.018)
    p0 = np.array([0.0, 0.0, 0.06], dtype=np.float64)
    p1 = np.array([0.025, 0.0, 0.06], dtype=np.float64)
    dt = 0.01
    for _ in range(200):
        u0, _ = shield.filter_single_arm(p0, np.array([1.0, 0.0, 0.0]), other_p=p1, in_handover_zone=False)
        u1, _ = shield.filter_single_arm(p1, np.array([-1.0, 0.0, 0.0]), other_p=p0, in_handover_zone=False)
        p0 = p0 + 0.025 * u0 * dt
        p1 = p1 + 0.025 * u1 * dt
        assert np.linalg.norm(p0 - p1) >= 0.0175


def test_visibility_barrier_keeps_tip_in_camera_fov():
    cam = CameraSpec(width=1280, height=720, pixel_margin=50.0, gamma=4.0)
    shield = SurgicalCBFShield(obstacles=[], camera=cam, enable_visibility=True, enable_intertool=False)
    p = np.array([0.025, 0.0, 0.04], dtype=np.float64)
    dt = 0.01
    for _ in range(400):
        # Try flying wildly off the right edge of the endoscopic camera!
        u_safe, info = shield.filter_single_arm(p, np.array([1.0, 0.0, 0.5]))
        p = p + 0.025 * u_safe * dt
        assert info['min_fov_margin_px'] >= 35.0, f'Tip breached FOV margin: {info["min_fov_margin_px"]:.1f} px'
