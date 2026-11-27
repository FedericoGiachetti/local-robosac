"""Coordinate frames of the detector and the warp used to move points between agents.

Frames:
- M is the frame of the detector output and of the boxes: pixel (row, col) of the 256 x 256 BEV, metric
  x = col * 0.25 - 32 + 0.125 and y = row * 0.25 - 32 + 0.125;
- the fused frame is M with the rows flipped, downsampled by 8: the 32 x 32 grid of the transmitted features.

Points of another agent are moved to the ego frame with the same ``affine_grid`` / ``grid_sample`` call as the
model's feature alignment, never with a pose formula.
"""
import numpy as np


def rc_to_xy(rc):
    """M pixel centres (row, col) -> metric box coordinates (x, y)."""
    return (np.asarray(rc)[..., ::-1] + 0.5) * 0.25 - 32


def xy_to_rc(xy):
    """Metric box coordinates (x, y) -> continuous M (row, col)."""
    return (np.asarray(xy)[..., ::-1] + 32) / 0.25 - 0.5


def warp_fused_raster(rasters, matrix):
    """Warp float rasters of the fused 256 x 256 grid into the ego frame, as the model does for its features.

    ``rasters`` is (H, W) or (N, H, W); ``matrix`` is the 4 x 4 transformation stored in the file of the source agent
    for the ego (``trans_matrices[ego]``). The affine map, ``align_corners=False`` and zero padding are those of
    ``DetModelBase.feature_transformation``.
    """
    import torch
    import torch.nn.functional as F
    array = np.asarray(rasters, dtype=np.float32)
    if array.ndim not in (2, 3):
        raise ValueError("expected (H, W) or (N, H, W) rasters")
    single = array.ndim == 2
    array = array[None] if single else array
    if not len(array):
        return array.copy()
    tfm = torch.as_tensor(np.asarray(matrix), dtype=torch.float32)
    affine = torch.cat((tfm[:2, :2], -tfm[:2, 3:4]), dim=1)
    affine = affine * torch.tensor([[1, 1, 4 / 128], [1, 1, 4 / 128]])
    source = torch.from_numpy(np.ascontiguousarray(array))[:, None]
    with torch.no_grad():
        grid = F.affine_grid(affine[None].expand(len(array), -1, -1), source.shape, align_corners=False)
        warped = F.grid_sample(source, grid, align_corners=False, padding_mode="zeros")[:, 0].numpy()
    return warped[0] if single else warped
