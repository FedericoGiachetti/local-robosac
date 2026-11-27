"""Adapter to the original detector and file helpers shared by the inference stages.

The model is the unchanged MeanFusion detector of ROBOSAC with the authors' checkpoint, in evaluation mode and with
frozen parameters. Frames are read with the authors' ``V2XSimDet`` loader.
"""
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from . import EGO


# ---- files ---------------------------------------------------------------------------------------------------

def file_sha256(path):
    """SHA256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write(path, writer, replace=False):
    """Publish a complete file by rename; an existing file is never replaced unless ``replace`` is set."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    lock.mkdir()  # excludes cooperating writers before the exists/rename pair
    temporary = None
    try:
        if path.exists() and not replace:
            raise FileExistsError("refusing to overwrite " + str(path))
        with tempfile.NamedTemporaryFile(mode="wb", prefix="." + path.name + ".", suffix=".tmp",
                                         dir=str(path.parent), delete=False) as stream:
            temporary = Path(stream.name)
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(temporary), str(path))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
        lock.rmdir()


def write_json(path, value, replace=False):
    payload = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")
    atomic_write(path, lambda stream: stream.write(payload), replace)


def copy_artifact(source, destination):
    """Copy a file byte for byte (manifests and frames carried over when a run is resumed)."""
    with Path(source).open("rb") as source_stream:
        atomic_write(destination, lambda target: shutil.copyfileobj(source_stream, target))


def frame_path(directory, key):
    """One immutable file per (scene, frame)."""
    return Path(directory) / ("%d_%d.npz" % tuple(key))


# ---- detector ------------------------------------------------------------------------------------------------

def fix_mig():
    """On MIG slices PyTorch 1.13.1 reports zero GPUs; restore the real device count."""
    import torch
    if "MIG-" in os.environ.get("CUDA_VISIBLE_DEVICES", "") and torch.cuda.is_available():
        n_gpu = torch._C._cuda_getDeviceCount()
        torch.cuda.device_count = lambda: n_gpu


def build_model(resume):
    """MeanFusion detector with the checkpoint ``resume`` (strict loading), frozen, in evaluation mode."""
    import torch
    fix_mig()
    from coperception.configs import Config
    from coperception.models.det.MeanFusion import MeanFusion
    config = Config("train", binary=True, only_det=True)
    config.flag, config.split, config.inference = "mean", "test", None
    with torch.no_grad():
        model = MeanFusion(config, layer=3, kd_flag=0, num_agent=6, compress_level=0, only_v2i=0)
        state = torch.load(str(resume), map_location="cpu")["model_state_dict"]
        state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
        model.load_state_dict(state, strict=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    return model, config, device


def synchronize(bevs):
    """Wait for CUDA work so that timings include it."""
    if bevs.is_cuda:
        import torch
        torch.cuda.synchronize(bevs.device)


def setup_torch(seed):
    """Seed every generator and make cuDNN deterministic."""
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---- data ----------------------------------------------------------------------------------------------------

def dataset(data, config):
    """The authors' loader over the six agent folders of a V2X-Sim split."""
    from coperception.configs import ConfigGlobal
    from coperception.datasets import V2XSimDet
    return V2XSimDet(dataset_roots=[str(Path(data) / ("agent%d" % j)) for j in range(6)],
                     config=config, config_global=ConfigGlobal("train", binary=True, only_det=True),
                     split="val", val=True, bound="both", kd_flag=0, no_cross_road=False, cache_size=0)


def frame_indices(ds):
    return {tuple(map(int, Path(p).parent.name.split("_"))): k for k, p in enumerate(ds.seq_files[0])}


def batches(ds, keys, device):
    """Yield (key, batch) for the requested (scene, frame) keys; a batch holds the six agents of one frame."""
    import torch
    from torch.utils.data import DataLoader, Subset
    indices = frame_indices(ds)
    loader = DataLoader(Subset(ds, [indices[key] for key in keys]), batch_size=1, shuffle=False, num_workers=0)
    for key, sample in zip(keys, loader):
        parts = list(zip(*sample))
        yield key, {"bev": torch.cat(parts[0], 0).to(device),
                    "reg": torch.cat(parts[3], 0), "anchors": torch.cat(parts[5], 0).to(device),
                    "gt_idx": parts[7], "num": torch.stack(parts[10], 1).to(device),
                    "trans": torch.stack(parts[11], 1).to(device)}


def gt_boxes(batch, agent=EGO):
    """Ground-truth boxes of one agent as (n, 4, 2) corners in the frame M."""
    from coperception.utils.obj_util import bev_box_decode_np, center_to_corner_box2d
    boxes = []
    gt = batch["gt_idx"][agent][0]["gt_box"]
    if len(gt) == 0:
        return np.empty((0, 4, 2))
    anchors = batch["anchors"][agent].cpu().numpy()
    reg = batch["reg"][agent].numpy()
    for row in gt[0].numpy():
        idx = tuple(row[:-1])
        box = bev_box_decode_np(reg[idx + (0,)], anchors[idx])
        boxes.append(center_to_corner_box2d(box[None, :2], box[None, 2:4], box[None, 4:])[0])
    return np.asarray(boxes).reshape(-1, 4, 2)


def predictions(output, batch, config, agent=EGO):
    """Boxes and scores of one agent after the detector's own post-processing."""
    import torch
    from coperception.utils.detection_util import apply_nms_det
    if not torch.count_nonzero(batch["bev"][agent]):
        return np.empty((0, 4, 2)), np.empty(0)
    selected = apply_nms_det(output["loc"][agent:agent + 1], output["cls"][agent:agent + 1],
                             batch["anchors"][agent:agent + 1], config.code_type, config)[0][0][0]
    return selected["pred"][:, 0], selected["score"]


def original_append(config, batch, prediction, dets, anns):
    """Accumulate one frame for the authors' AP (``cal_local_mAP``): used only for the regression check."""
    from coperception.utils.detection_util import cal_local_mAP
    boxes, scores = prediction
    gt = batch["gt_idx"][EGO][0]["gt_box"]
    temp = {"anchors_map": batch["anchors"][EGO].cpu().numpy(), "reg_targets": batch["reg"][EGO].numpy(),
            "gt_max_iou": gt[0].numpy() if len(gt) else [],
            "result": [{"pred": boxes[:, None], "score": scores}]}
    return cal_local_mAP(config, temp, dets, anns)


def original_ap(dets, anns):
    """AP@0.5 and AP@0.7 of the authors' evaluation."""
    from coperception.utils.mean_ap import eval_map
    if not dets:
        return [0., 0.]
    return [float(eval_map(dets, anns, iou_thr=t, nproc=1)[0]) for t in (.5, .7)]


def equal_boxes(a, b, tolerance=1e-5):
    return (a[0].shape == b[0].shape and a[1].shape == b[1].shape and
            np.allclose(a[0], b[0], atol=tolerance, rtol=0) and
            np.allclose(a[1], b[1], atol=tolerance, rtol=0))
