"""Exercise the fixed vendor CUDA extension ABIs and weather opacity gradient."""

import argparse
import json
import math
import resource
from time import monotonic

import torch
from simple_knn._C import distCUDA2


def raster_settings(settings, bg):
    # Pixel centers (37, 16) for the first asymmetric view-plane point.
    width, height = 63, 47
    fx, fy, cx, cy = 36.0, 39.0, 31.0, 20.0
    projection = torch.tensor(
        [
            [2 * fx / width, 0, 2 * (cx + 0.5) / width - 1, 0],
            [0, 2 * fy / height, 2 * (cy + 0.5) / height - 1, 0],
            [0, 0, 10 / 9.99, -0.1 / 9.99],
            [0, 0, 1, 0],
        ],
        device=bg.device,
    )
    return settings(
        image_height=height,
        image_width=width,
        tanfovx=width / (2 * fx),
        tanfovy=height / (2 * fy),
        bg=bg,
        scale_modifier=1.0,
        viewmatrix=torch.eye(4, device=bg.device),
        projmatrix=projection.T.contiguous(),
        sh_degree=0,
        campos=bg.new_zeros(3),
        prefiltered=False,
        debug=False,
    )


def check_gate(settings, rasterizer):
    # Both Gaussians project to the same center. The nearer one is below the
    # upstream z=.2 clip and the second must be hidden by the z=.2 plane.
    xyz = torch.tensor(
        [[0.0, 0.0, 0.1], [0.0, 0.0, 0.4]], device="cuda", requires_grad=True
    )
    rgba = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device="cuda")
    alpha = torch.tensor([[0.3], [0.5]], device="cuda", requires_grad=True)
    scale = torch.tensor([[0.002] * 3, [0.008] * 3], device="cuda")
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2, device="cuda")
    cutoff = xyz.new_full((settings.image_height, settings.image_width), 0.2)
    setup = settings._replace(
        proxy_z=cutoff, return_transmittance=True, z_near=0.01, z_far=10.0
    )

    def sample(opacities):
        result = rasterizer(setup)(
            xyz,
            torch.zeros_like(xyz),
            opacities,
            colors_precomp=rgba,
            scales=scale,
            rotations=quat,
            distill_feats=xyz.new_empty(0),
        )
        return result[0][:, 20, 31], result[-1][20, 31]

    premul, trans = sample(alpha)
    torch.testing.assert_close(premul, rgba[0] * 0.3, atol=1e-4, rtol=0)
    torch.testing.assert_close(trans, trans.new_tensor(0.7), atol=1e-4, rtol=0)
    # d(P_r + T * .25) / d(alpha_0) = 1-.25 at the sample center.
    (premul[0] + 0.25 * trans).backward()
    with torch.no_grad():
        shifted = alpha.detach().clone()

        def blend(value):
            color, t = sample(value)
            return color[0] + 0.25 * t

        shifted[0] += 0.001
        positive = blend(shifted)
        shifted[0] -= 0.002
        numerical = ((positive - blend(shifted)) / 0.002).item()
    if (
        not math.isclose(alpha.grad[0, 0].item(), numerical, abs_tol=3e-4)
        or alpha.grad[1, 0] != 0
    ):
        raise RuntimeError("Occlusion or transmittance opacity gradient mismatch")
    return {
        "transmittance": trans.item(),
        "alpha_gradient": alpha.grad[0, 0].item(),
        "finite_difference": numerical,
        "occluded_alpha_gradient": alpha.grad[1, 0].item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("letitsnow", "2dgs"))
    method = parser.parse_args().method
    if method == "letitsnow":
        from diff_gaussian_rasterization import (
            GaussianRasterizationSettings,
            GaussianRasterizer,
        )
    else:
        from diff_surfel_rasterization import (
            GaussianRasterizationSettings,
            GaussianRasterizer,
        )
    torch.cuda.reset_peak_memory_stats()
    begins = monotonic()
    points = torch.tensor(
        [[1 / 6, -4 / 39, 1.0], [-0.1, 0.2, 1.3], [0.3, 0.03, 1.4], [-0.2, 0.1, 1.6]],
        device="cuda",
    )
    distances = distCUDA2(points)
    if not torch.isfinite(distances).all() or not (distances > 0).all():
        raise RuntimeError("Invalid simple-knn results")
    points.requires_grad_(True)
    colors = torch.eye(4, 3, device="cuda", requires_grad=True)
    opacity = points.new_full((len(points), 1), 0.4, requires_grad=True)
    scale = points.new_full(
        (len(points), 3 if method == "letitsnow" else 2), 0.04, requires_grad=True
    )
    rotations = points.new_tensor([[1.0, 0.0, 0.0, 0.0]] * len(points))
    setup = raster_settings(GaussianRasterizationSettings, points.new_zeros(3))
    optional = {"distill_feats": points.new_empty(0)} if method == "letitsnow" else {}
    result = GaussianRasterizer(setup)(
        points,
        torch.zeros_like(points),
        opacity,
        colors_precomp=colors,
        scales=scale,
        rotations=rotations,
        **optional,
    )
    image = result[0]
    image.square().mean().backward()
    if not all(
        p.grad is not None and torch.isfinite(p.grad).all() and torch.any(p.grad)
        for p in (points, colors, opacity, scale)
    ):
        raise RuntimeError(
            "Need finite nonzero color, position, opacity and scale gradients"
        )
    pixel_y, pixel_x = divmod(image[0].argmax().item(), setup.image_width)
    if abs(pixel_x - 37) > 1 or abs(pixel_y - 16) > 1:
        raise RuntimeError(
            f"Rasterizer principal point mismatch at {(pixel_x, pixel_y)}"
        )
    gate = check_gate(setup, GaussianRasterizer) if method == "letitsnow" else None
    torch.cuda.synchronize()
    print(
        json.dumps(
            {
                "event": "static_fixture",
                "method": method,
                "seconds": monotonic() - begins,
                "gaussians": len(points),
                "red_max_xy": [pixel_x, pixel_y],
                "torch_allocated_bytes": torch.cuda.max_memory_allocated(),
                "torch_reserved_bytes": torch.cuda.max_memory_reserved(),
                "rss_peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "weather_gate": gate,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
