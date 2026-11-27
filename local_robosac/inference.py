"""Inference of the experiment in two stages, one atomic NPZ file per frame, with verified resume.

Stage ``shared`` (clean, independent of the attack), per frame:
  - one ``no_fuse`` forward gives the ego-only prediction and the detections of every collaborator alone (each agent
    decoded on its own unperturbed features; used only to place target squares on objects, never by a defence);
  - Clean-all (ego + all collaborators) and the 10 clean triples of 3 collaborators, through the original
    ``collab_agent_list`` path of the model;
  - the detections of every collaborator alone are moved to the ego frame with the model's own warp;
  - regression check on scene 8 (original AP of ego-only and Clean-all, no extra decode).
Stage ``cases`` (white-box PGD of the original ROBOSAC loop), per frame and valid case of the manifest:
  - one PGD trajectory per (placement, q): ego-only pseudo labels of the same frame, 15 sign-gradient steps of 0.1,
    initialization 0.1 * N(0, 1), clamp +-0.5 inside the original forward, perturbation added after the warp to the
    attacker only, loss restricted to the ego output locations inside the target square;
  - the last iterate is transmitted. Attacked-all (``fault_all``: ego + all collaborators) and the 6 triples that
    contain the attacker are decoded with it; the 4 triples without the attacker do not depend on the attack and are taken
    from the clean stage (a gate verifies it).
No ground truth and no attacker identity reach any defence; ground truth is stored for evaluation only.
"""
import argparse
import json
import os
import resource
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

from . import EGO, PEERS, ROOT
from . import attack, geometry as geo
from .consensus import SUBSETS
from .runtime import atomic_write, copy_artifact, file_sha256, frame_path, write_json

SHARED_SCHEMA = "shared-predictions-v1"
CASES_SCHEMA = "attack-predictions-v1"
G1_EXPECTED = {"ego_only": [.6409, .6199], "clean_all": [.8180, .7960]}  # scene 8, 100 frames (original AP)
G1_TOL = 1e-4
REUSE_TOL = 1e-5


def subset_name(subset):
    return "S" + "".join(str(int(a)) for a in subset)


def shared_names():
    return ["ego_only"] + ["agent%d_only" % k for k in PEERS] + ["clean_all"] + [subset_name(s) for s in SUBSETS]


def attacker_subsets(attacker):
    return [s for s in SUBSETS if attacker in s]


def healthy_subsets(attacker):
    return [s for s in SUBSETS if attacker not in s]


CODE_FILES = ("inference.py", "attack.py", "geometry.py", "manifest.py", "runtime.py", "boxes.py", "frames.py")


def code_identity():
    """SHA256 of the source files that determine the inference output and of the fixed attack settings.

    It covers these project files only, not the Python environment nor the detector's own modules.
    """
    import hashlib
    here = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in CODE_FILES:
        digest.update(name.encode() + (here / name).read_bytes())
    # keys hashed into config_sha256: the authors' names, unchanged
    config = json.dumps(dict(eps=attack.PERTURBATION_BOUND, alpha=attack.STEP_SIZE, adv_iter=attack.STEPS,
                             init_scale=attack.INIT_SCALE, shared_schema=SHARED_SCHEMA, cases_schema=CASES_SCHEMA),
                        sort_keys=True)
    return dict(code_sha256=digest.hexdigest(), config_sha256=hashlib.sha256(config.encode()).hexdigest())


def peak_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(rss) / (1024. * 1024.) if sys.platform == "darwin" else float(rss) / 1024.


def gpu_peak_mb(reset=False):
    try:
        import torch
        if torch.cuda.is_available():
            value = torch.cuda.max_memory_allocated() / (1024. * 1024.)
            if reset:
                torch.cuda.reset_peak_memory_stats()
            return float(value)
    except Exception:
        pass
    return 0.


# ---- packing -------------------------------------------------------------------------------------------------

def pack_predictions(entries):
    """entries: list of dict(name, case, boxes, scores, seconds, reused) -> flat numeric arrays."""
    boxes, scores, start = [], [], [0]
    for e in entries:
        b = np.asarray(e["boxes"], np.float32).reshape(-1, 4, 2)
        s = np.asarray(e["scores"], np.float32).reshape(-1)
        if len(b) != len(s) or not np.isfinite(b).all() or not np.isfinite(s).all():
            raise ValueError("invalid prediction %s" % e["name"])
        boxes.append(b)
        scores.append(s)
        start.append(start[-1] + len(b))
    return dict(boxes=np.concatenate(boxes) if boxes else np.zeros((0, 4, 2), np.float32),
                scores=np.concatenate(scores) if scores else np.zeros(0, np.float32),
                pred_start=np.asarray(start, np.int64),
                pred_name=np.asarray([e["name"] for e in entries], dtype="U24"),
                pred_case=np.asarray([e.get("case", -1) for e in entries], np.int64),
                pred_seconds=np.asarray([e.get("seconds", 0.) for e in entries], np.float64),
                pred_reused=np.asarray([bool(e.get("reused", False)) for e in entries], bool))


def unpack(value, name, case=-1):
    """(boxes, scores) of the prediction ``name`` (of case ``case``; -1 for the clean stage)."""
    hit = np.flatnonzero((value["pred_name"] == name) & (value["pred_case"] == case))
    if len(hit) != 1:
        raise KeyError((name, case))
    i = int(hit[0])
    lo, hi = value["pred_start"][i:i + 2]
    return value["boxes"][lo:hi], value["scores"][lo:hi]


def save_npz(path, value, replace=False):
    if any(np.asarray(v).dtype.hasobject for v in value.values()):
        raise ValueError("object arrays are forbidden")
    atomic_write(path, lambda stream: np.savez_compressed(stream, **{k: np.asarray(v) for k, v in value.items()}),
                 replace)


def load_npz(path):
    try:
        with np.load(str(path), allow_pickle=False) as archive:
            return {k: archive[k] for k in archive.files}
    except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        raise ValueError("invalid or truncated NPZ %s: %s" % (path, exc))


def check_table(value):
    start = value["pred_start"]
    n = len(value["pred_name"])
    if (len(start) != n + 1 or start[0] != 0 or start[-1] != len(value["boxes"]) or (np.diff(start) < 0).any()
            or len(value["scores"]) != len(value["boxes"]) or len(value["pred_case"]) != n
            or len(value["pred_seconds"]) != n or len(value["pred_reused"]) != n):
        raise ValueError("inconsistent prediction table")
    if value["boxes"].shape[1:] != (4, 2) or not np.isfinite(value["boxes"]).all():
        raise ValueError("invalid boxes")


# ---- clean stage ---------------------------------------------------------------------------------------------

SHARED_SCALARS = ("schema", "scene", "frame", "attacker", "attackers_sha256", "checkpoint_sha256", "frame_seconds",
                  "peak_rss_mb", "peak_gpu_mb")


def validate_shared(value, attacker=None, identity=None, key=None):
    for k in SHARED_SCALARS + ("gt", "boxes", "scores", "pred_start", "pred_name", "pred_case", "pred_seconds",
                               "pred_reused", "centres_ego", "centres_agent", "centres_index", "trans_to_ego"):
        if k not in value:
            raise ValueError("clean frame lacks %s" % k)
    if str(value["schema"]) != SHARED_SCHEMA:
        raise ValueError("unknown clean-stage schema")
    check_table(value)
    a = int(value["attacker"])
    if key is not None and (int(value["scene"]), int(value["frame"])) != tuple(key):
        raise ValueError("clean frame %d_%d stored under the key of %d_%d" % (
            int(value["scene"]), int(value["frame"]), key[0], key[1]))
    if attacker is not None and a != attacker:
        raise ValueError("clean-stage attacker differs from the attackers file")
    if value["pred_name"].tolist() != shared_names() or (value["pred_case"] != -1).any():
        raise ValueError("clean-stage prediction plan differs")
    if value["trans_to_ego"].shape != (6, 4, 4) or value["centres_ego"].shape[1:] != (2,):
        raise ValueError("bad geometry arrays")
    n_c = len(value["centres_ego"])
    if len(value["centres_agent"]) != n_c or len(value["centres_index"]) != n_c:
        raise ValueError("bad centre table")
    for k in PEERS:
        boxes, _ = unpack(value, "agent%d_only" % k)
        if int((value["centres_agent"] == k).sum()) != len(boxes):
            raise ValueError("centres do not cover the detections of agent %d alone" % k)
    if identity is not None:
        for k in ("attackers_sha256", "checkpoint_sha256"):
            if str(value[k]) != identity[k]:
                raise ValueError("clean frame identity mismatch (%s)" % k)
    return value


def shared_frame_value(key, attacker, gt, predictions, centres, trans, identity, seconds, peak_gpu=0.):
    """predictions: {name: (boxes, scores, seconds)}; centres: {agent: (n, 2) detections alone, ego frame}."""
    entries = [dict(name=n, boxes=predictions[n][0], scores=predictions[n][1], seconds=predictions[n][2])
               for n in shared_names()]
    value = pack_predictions(entries)
    cx, ca, ci = [], [], []
    for k in PEERS:
        c = np.asarray(centres[k], np.float64).reshape(-1, 2)
        cx.append(c)
        ca.extend([k] * len(c))
        ci.extend(range(len(c)))
    value.update(schema=SHARED_SCHEMA, scene=int(key[0]), frame=int(key[1]), attacker=int(attacker),
                 gt=np.asarray(gt, np.float32).reshape(-1, 4, 2), centres_ego=np.concatenate(cx),
                 centres_agent=np.asarray(ca, np.int64), centres_index=np.asarray(ci, np.int64),
                 trans_to_ego=np.asarray(trans, np.float64).reshape(6, 4, 4), frame_seconds=float(seconds),
                 peak_rss_mb=peak_rss_mb(), peak_gpu_mb=float(peak_gpu), **identity)
    value = {k: np.asarray(v) for k, v in value.items()}
    return validate_shared(value, attacker, identity)


def read_shared_centres(shared_dir, attackers, attackers_sha256, engineering=False):
    """(identity, {(scene, frame): (n, 2) detections of the attacker alone, ego frame}) of a completed clean run."""
    shared_dir = Path(shared_dir).expanduser()
    metrics = json.loads((shared_dir / "metrics.json").read_text())
    if metrics.get("schema") != SHARED_SCHEMA or metrics.get("status") != "completed":
        raise ValueError("not a completed %s run" % SHARED_SCHEMA)
    if metrics.get("attackers_sha256") != attackers_sha256:
        raise ValueError("the clean run used a different attackers file")
    if not metrics.get("gates", {}).get("G1", {}).get("passed") and not engineering:
        raise ValueError("the clean run has not passed the scene-8 regression (engineering manifests may skip it)")
    identity = dict(attackers_sha256=attackers_sha256, checkpoint_sha256=metrics["checkpoint_sha256"],
                    shared_frames_sha256=metrics["frames_sha256"])
    out = {}
    for att in attackers:
        key = (att["scene"], att["frame"])
        path = frame_path(shared_dir / "shared", key)
        if file_sha256(path) != metrics["frames_sha256"]["%d_%d" % key]:
            raise ValueError("clean frame changed: %s" % path)
        value = validate_shared(load_npz(path), att["attacker"], identity, key)
        sel = value["centres_agent"] == att["attacker"]
        out[key] = value["centres_ego"][sel]
    return identity, out


# ---- attack stage --------------------------------------------------------------------------------------------

CASE_FIELDS = ("case_id", "placement", "size_m", "init_seed", "loss_traj", "pgd_seconds", "decode_seconds",
               "pert_abs_max", "n_loss_locations", "centre_xy")
# NPZ keys of the stored frames (authors' names)
CASES_SCALARS = ("schema", "scene", "frame", "attacker", "manifest_sha256", "shared_frame_sha256",
                 "checkpoint_sha256", "code_sha256", "config_sha256", "eps", "alpha", "adv_iter", "frame_seconds",
                 "peak_rss_mb", "peak_gpu_mb")


def case_plan(rows):
    """Expected (name, case) entries: Attacked-all (``fault_all``) and the 6 triples with the attacker, per valid
    case, manifest order."""
    plan = []
    for r in rows:
        if r["valid"]:
            plan.append(("fault_all", r["case_id"]))
            plan.extend((subset_name(s), r["case_id"]) for s in attacker_subsets(r["attacker"]))
    return plan


def validate_cases(value, rows=None, identity=None, key=None):
    for k in CASES_SCALARS + CASE_FIELDS + ("boxes", "scores", "pred_start", "pred_name", "pred_case",
                                           "pred_seconds", "pred_reused"):
        if k not in value:
            raise ValueError("attack frame lacks %s" % k)
    if str(value["schema"]) != CASES_SCHEMA:
        raise ValueError("unknown attack-stage schema")
    check_table(value)
    if (float(value["eps"]) != attack.PERTURBATION_BOUND or float(value["alpha"]) != attack.STEP_SIZE
            or int(value["adv_iter"]) != attack.STEPS):
        raise ValueError("attack frame settings differ from the fixed PGD settings")
    if key is not None and (int(value["scene"]), int(value["frame"])) != tuple(key):
        raise ValueError("attack frame %d_%d stored under the key of %d_%d" % (
            int(value["scene"]), int(value["frame"]), key[0], key[1]))
    n = len(value["case_id"])
    shapes = dict(loss_traj=(n, attack.STEPS + 1), centre_xy=(n, 2))
    for k in CASE_FIELDS:
        if value[k].shape != shapes.get(k, (n,)):
            raise ValueError("bad shape for %s" % k)
    if (value["pert_abs_max"] > float(value["eps"]) + 1e-6).any():
        raise ValueError("transmitted perturbation exceeds the clamp")
    if rows is not None:
        valid = [r for r in rows if r["valid"]]
        if [r["case_id"] for r in valid] != value["case_id"].tolist():
            raise ValueError("case ids differ from the manifest")
        if [(str(a), int(b)) for a, b in zip(value["pred_name"], value["pred_case"])] != case_plan(rows):
            raise ValueError("case prediction plan differs from the manifest")
        if valid and int(value["attacker"]) != valid[0]["attacker"]:
            raise ValueError("attack frame attacker differs from the manifest")
        for i, r in enumerate(valid):
            if (str(value["placement"][i]) != r["placement"] or int(value["size_m"][i]) != r["size_m"]
                    or int(value["init_seed"][i]) != r["init_seed"]
                    or tuple(value["centre_xy"][i]) != (r["centre_x"], r["centre_y"])):
                raise ValueError("case %d differs from its manifest row" % r["case_id"])
    if identity is not None:
        for k in ("manifest_sha256", "checkpoint_sha256", "code_sha256", "config_sha256", "shared_frame_sha256"):
            if k in identity and str(value[k]) != str(identity[k]):
                raise ValueError("attack frame identity mismatch (%s)" % k)
    return value


def run_case_frame(rows, shared, engine):
    """All valid cases of one frame -> attack-frame value dict (pure given the engine).

    ``engine`` exposes trajectory(seed, locations) -> dict(iterates, losses, seconds),
    decode(pert, subset=None, locations=None) -> dict(boxes, scores, seconds, loss; loss only with locations) and
    pert_abs(pert) -> float. ``shared``: validated clean frame.
    """
    valid = [r for r in rows if r["valid"]]
    attacker = int(shared["attacker"])
    if any(r["attacker"] != attacker for r in rows):
        raise ValueError("manifest attacker differs from the clean frame")
    started = time.perf_counter()
    cols, entries = {k: [] for k in CASE_FIELDS}, []
    for row in valid:
        q, centre = row["size_m"], (row["centre_x"], row["centre_y"])
        locations = geo.loss_locations(centre, q)
        traj = engine.trajectory(row["init_seed"], locations)
        if len(traj["iterates"]) != attack.STEPS + 1 or len(traj["losses"]) != attack.STEPS:
            raise ValueError("PGD trajectory length differs from the original loop")
        pert = traj["iterates"][attack.STEPS]
        final = engine.decode(pert, None, locations=locations)
        losses = np.asarray(list(traj["losses"]) + [final["loss"]], np.float64)
        entries.append(dict(name="fault_all", case=row["case_id"], boxes=final["boxes"], scores=final["scores"],
                            seconds=final["seconds"], reused=False))
        decode_seconds = final["seconds"]
        for s in attacker_subsets(attacker):
            d = engine.decode(pert, s)
            decode_seconds += d["seconds"]
            entries.append(dict(name=subset_name(s), case=row["case_id"], boxes=d["boxes"], scores=d["scores"],
                                seconds=d["seconds"], reused=False))
        for k, v in (("case_id", row["case_id"]), ("placement", row["placement"]), ("size_m", q),
                     ("init_seed", row["init_seed"]), ("loss_traj", losses), ("pgd_seconds", traj["seconds"]),
                     ("decode_seconds", decode_seconds), ("pert_abs_max", engine.pert_abs(pert)),
                     ("n_loss_locations", int(locations.sum())), ("centre_xy", centre)):
            cols[k].append(v)
    value = pack_predictions(entries)
    dtypes = dict(case_id=np.int64, placement="U1", size_m=np.int64, init_seed=np.int64, loss_traj=np.float64,
                  pgd_seconds=np.float64, decode_seconds=np.float64, pert_abs_max=np.float64,
                  n_loss_locations=np.int64, centre_xy=np.float64)
    for k in CASE_FIELDS:
        arr = np.asarray(cols[k], dtype=dtypes[k])
        if not len(cols[k]):
            arr = arr.reshape((0, attack.STEPS + 1) if k == "loss_traj" else (0, 2) if k == "centre_xy" else (0,))
        value[k] = arr
    value.update(schema=CASES_SCHEMA, scene=int(shared["scene"]), frame=int(shared["frame"]), attacker=attacker,
                 eps=attack.PERTURBATION_BOUND, alpha=attack.STEP_SIZE, adv_iter=attack.STEPS,
                 frame_seconds=time.perf_counter() - started, peak_rss_mb=peak_rss_mb(), peak_gpu_mb=0.)
    return value


# ---- torch engine --------------------------------------------------------------------------------------------

class TorchEngine(object):
    """Original MeanFusion forward of one frame (one attacker)."""

    def __init__(self, model, config, batch, attacker):
        self.model, self.config, self.batch = model, config, batch
        self.attacker = int(attacker)
        self.n = int(batch["bev"].shape[0])
        self._criterion = self._inverted = None
        self.mask_cache = {}

    def _sync(self):
        from .runtime import synchronize
        synchronize(self.batch["bev"])

    def forward(self, **kw):
        return self.model(self.batch["bev"], self.batch["trans"], self.batch["num"], batch_size=1, ego_agent=EGO,
                          **kw)

    def predict(self, out, agent=EGO):
        from . import runtime
        from .boxes import prediction_arrays
        return prediction_arrays(runtime.predictions(out, self.batch, self.config, agent=agent))

    def shared(self):
        """{name: (boxes, scores, seconds)} for shared_names()."""
        import torch
        res = {}
        with torch.no_grad():
            self._sync()
            t0 = time.perf_counter()
            ego_out = self.forward(no_fuse=True)
            ego = self.predict(ego_out, EGO)
            self._sync()
            res["ego_only"] = ego + (time.perf_counter() - t0,)
            for k in PEERS:
                t0 = time.perf_counter()
                p = self.predict(ego_out, k)
                res["agent%d_only" % k] = p + (time.perf_counter() - t0,)
            plan = [("clean_all", None)] + [(subset_name(s), list(s)) for s in SUBSETS]
            for name, collab in plan:
                self._sync()
                t0 = time.perf_counter()
                o = self.forward(**({} if collab is None else dict(collab_agent_list=collab)))
                p = self.predict(o)
                self._sync()
                res[name] = p + (time.perf_counter() - t0,)
        return res

    def criterion(self):
        if self._criterion is None:
            from coperception.utils.loss import SoftmaxFocalClassificationLoss
            self._criterion = SoftmaxFocalClassificationLoss()
        return self._criterion

    def inverted(self):
        if self._inverted is None:
            self._inverted = attack.inverted_labels(attack.pseudo_ground_truth(self.model, self.batch))
        return self._inverted

    def loss_mask(self, locations):
        import torch
        key = locations.tobytes()
        if key not in self.mask_cache:
            self.mask_cache = {key: torch.as_tensor(attack.loss_mask_array(locations, self.n),
                                                    device=self.batch["bev"].device)}
        return self.mask_cache[key]

    def trajectory(self, seed, locations):
        import torch
        device = self.batch["bev"].device
        mask = self.loss_mask(locations)
        init = torch.as_tensor(attack.initial_perturbation(seed, attack.INIT_SCALE), device=device)
        self._sync()
        t0 = time.perf_counter()
        bound = attack.PERTURBATION_BOUND
        res = attack.pgd(lambda p6: self.forward(pert=p6, attacker_list=[self.attacker], eps=bound)["cls"],
                         self.inverted(), init, mask, self.attacker, self.criterion(), attack.STEP_SIZE,
                         attack.STEPS)
        self._sync()
        return dict(iterates=res["iterates"], losses=res["losses"], seconds=time.perf_counter() - t0)

    def decode(self, pert, subset=None, locations=None):
        import torch
        kw = {}
        if subset:
            kw["collab_agent_list"] = list(subset)
        if pert is not None:
            kw.update(pert=attack.attacker_perturbation(pert, self.attacker, self.n), attacker_list=[self.attacker],
                      eps=attack.PERTURBATION_BOUND)
        with torch.no_grad():
            self._sync()
            t0 = time.perf_counter()
            out = self.forward(**kw)
            p, s = self.predict(out)
            self._sync()
            seconds = time.perf_counter() - t0
            loss = None
            if locations is not None:
                loss = float(attack.target_loss(out["cls"], self.inverted(), self.loss_mask(locations),
                                                self.criterion(), self.n).item())
        return dict(boxes=p, scores=s, seconds=seconds, loss=loss)

    def pert_abs(self, pert):
        import torch
        return float(torch.clamp(pert, -attack.PERTURBATION_BOUND, attack.PERTURBATION_BOUND).abs().max())


# ---- run helpers ---------------------------------------------------------------------------------------------

def parse_frames(value):
    if value is None:
        return None
    if "-" in value and "," not in value:
        a, b = value.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(v) for v in value.split(",")]


def select_keys(keys, scenes=None, frames=None, max_frames=None):
    out = [k for k in sorted(keys) if (scenes is None or k[0] in scenes) and (frames is None or k[1] in frames)]
    if max_frames is not None:
        out = out[:max_frames]
    if not out:
        raise ValueError("no frames selected")
    return out


def prepare_out(out, names):
    out = Path(out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        if (out / name).exists():
            raise FileExistsError("refusing to reuse run artifact: %s" % (out / name))
    metrics = out / "metrics.json"
    if metrics.exists() and json.loads(metrics.read_text()) != {}:
        raise FileExistsError("refusing to overwrite previous metrics")
    return out


def frames_sha(directory, keys):
    return {"%d_%d" % k: file_sha256(frame_path(directory, k)) for k in keys}


def resume_source(prev, identity):
    """Check that a previous run has the same identity; returns its directory and its published frame hashes."""
    prev = Path(prev).expanduser()
    pid = json.loads((prev / "inference.json").read_text())
    different = [k for k in identity if pid.get(k) != identity[k]]
    if different:
        raise ValueError("resume identity mismatch: %s" % different)
    pm = json.loads((prev / "metrics.json").read_text())
    return prev, pm.get("frames_sha256") if pm.get("status") == "completed" else None


def check_published(path, published, label):
    """A frame copied from a completed run must still have the hash that run published."""
    if published is not None and file_sha256(path) != published:
        raise ValueError("resume source frame %s differs from the hash published by its run" % label)


def run_shared(args):
    from . import manifest, runtime
    out = prepare_out(args.out, ("shared", "attackers.csv", "inference.json", "gates.json"))
    started = time.perf_counter()
    metrics = dict(schema=SHARED_SCHEMA, status="preflight", parameters=vars(args).copy(), gates={},
                   frames_new=0, frames_resumed=0)
    mpath = out / "metrics.json"
    try:
        attackers, att_meta = manifest.read_attackers(args.attackers)
        by_key = {(a["scene"], a["frame"]): a for a in attackers}
        keys = select_keys(by_key, args.scenes, parse_frames(args.frames), args.max_frames)
        identity = dict(attackers_sha256=att_meta["sha256"], checkpoint_sha256=file_sha256(args.resume),
                        **code_identity())
        metrics.update(identity, frame_keys=[list(k) for k in keys], data=args.data)
        copy_artifact(args.attackers, out / "attackers.csv")
        copy_artifact(Path(args.attackers).with_suffix(".json"), out / "attackers.json")
        write_json(out / "inference.json", dict(identity, schema=SHARED_SCHEMA, frame_keys=metrics["frame_keys"]))
        directory = out / "shared"
        directory.mkdir()
        done = set()
        if args.resume_from:
            # Frames of the previous run are copied only if complete and valid; an unreadable or inconsistent
            # frame stops the job with an explicit error instead of being silently recomputed.
            prev, published = resume_source(args.resume_from, identity)
            for key in keys:
                src = frame_path(prev / "shared", key)
                if src.is_file():
                    label = "%d_%d" % key
                    check_published(src, published.get(label) if published else None, label)
                    validate_shared(load_npz(src), by_key[key]["attacker"], identity, key)
                    copy_artifact(src, frame_path(directory, key))
                    done.add(key)
        metrics.update(frames_resumed=len(done))
        write_json(mpath, metrics, replace=True)
        runtime.setup_torch(args.seed)
        model, config, device = runtime.build_model(Path(args.resume).expanduser())
        ds = runtime.dataset(args.data, config)
        g1 = {c: ([], []) for c in G1_EXPECTED}
        scene8 = [k for k in keys if k[0] == 8]
        g1_possible = len(scene8) == 100
        todo = [k for k in keys if k not in done] if not g1_possible else keys
        loop_start = time.perf_counter()
        for index, (key, batch) in enumerate(runtime.batches(ds, todo, device), 1):
            att = by_key[key]
            num = batch["num"].detach().cpu().numpy()
            if batch["bev"].shape[0] != 6 or not (np.asarray(num) == 6).all():
                raise ValueError("six agents required at %d_%d" % key)
            if key in done and g1_possible:
                # resumed frame: only the regression check needs its stored ego-only and Clean-all predictions
                value = load_npz(frame_path(directory, key))
                preds = {n: unpack(value, n) for n in ("ego_only", "clean_all")}
            else:
                gpu_peak_mb(reset=True)
                t0 = time.perf_counter()
                engine = TorchEngine(model, config, batch, att["attacker"])
                res = engine.shared()
                raw = manifest.load_present(args.data, key[0], key[1])
                trans = np.stack([np.asarray(raw[k]["trans_matrices"][EGO], np.float64) if k in raw
                                  else np.full((4, 4), np.nan) for k in range(6)])
                centres = {}
                for k in PEERS:
                    c = geo.box_centres(res["agent%d_only" % k][0])
                    centres[k] = geo.transport_centres(c, trans[k]) if len(c) else np.zeros((0, 2))
                value = shared_frame_value(key, att["attacker"], runtime.gt_boxes(batch), res, centres, trans,
                                           identity, time.perf_counter() - t0, gpu_peak_mb())
                save_npz(frame_path(directory, key), value)
                preds = {n: unpack(value, n) for n in ("ego_only", "clean_all")}
                metrics["frames_new"] += 1
            if key[0] == 8 and g1_possible:
                for c in G1_EXPECTED:
                    runtime.original_append(config, batch, preds[c], *g1[c])
            if index % 10 == 0 or index == len(todo):
                metrics.update(status="running", elapsed_seconds=time.perf_counter() - loop_start)
                write_json(mpath, metrics, replace=True)
                print("clean stage %d/%d frames, %.1fs" % (index, len(todo), time.perf_counter() - loop_start),
                      flush=True)
            del batch
        if g1_possible:
            measured = {c: runtime.original_ap(*g1[c]) for c in G1_EXPECTED}
            passed = all(np.max(np.abs(np.array(measured[c]) - G1_EXPECTED[c])) <= G1_TOL for c in G1_EXPECTED)
            metrics["gates"]["G1"] = dict(passed=bool(passed), original_ap=measured, expected=G1_EXPECTED,
                                          tolerance=G1_TOL, frames=100)
        else:
            metrics["gates"]["G1"] = dict(passed=False, reason="scene 8 not fully selected: regression not evaluable")
        write_json(out / "gates.json", metrics["gates"])
        for key in keys:
            validate_shared(load_npz(frame_path(directory, key)), by_key[key]["attacker"], identity, key)
        metrics.update(frames_sha256=frames_sha(directory, keys), frames_total=len(keys),
                       total_seconds=time.perf_counter() - started, peak_rss_mb=peak_rss_mb(),
                       status="completed" if metrics["gates"]["G1"]["passed"] or args.allow_no_g1 else "gate_failed")
        write_json(mpath, metrics, replace=True)
        if metrics["status"] != "completed":
            raise RuntimeError("scene-8 regression failed or not evaluable: %s" % metrics["gates"]["G1"])
        return metrics
    except BaseException as exc:
        metrics.update(status="failed", error="%s: %s" % (type(exc).__name__, exc),
                       total_seconds=time.perf_counter() - started)
        write_json(mpath, metrics, replace=True)
        raise


def load_shared_run(shared_dir):
    shared_dir = Path(shared_dir).expanduser()
    metrics = json.loads((shared_dir / "metrics.json").read_text())
    if metrics.get("schema") != SHARED_SCHEMA or metrics.get("status") != "completed":
        raise ValueError("the clean run is not completed")
    return shared_dir, metrics


def run_cases(args):
    from . import manifest, runtime
    out = prepare_out(args.out, ["frames", "manifest.csv", "inference.json", "gates.json"])
    started = time.perf_counter()
    metrics = dict(schema=CASES_SCHEMA, status="preflight", parameters=vars(args).copy(), gates={},
                   frames_new=0, frames_resumed=0, cases_new=0, cases_resumed=0)
    mpath = out / "metrics.json"
    try:
        rows, meta = manifest.read_manifest(args.manifest)
        shared_dir, smetrics = load_shared_run(args.shared)
        if meta["parameters"]["shared_identity"]["shared_frames_sha256"] != smetrics["frames_sha256"]:
            raise ValueError("the manifest was built from a different clean run")
        grouped = {}
        for r in rows:
            grouped.setdefault((r["scene"], r["frame"]), []).append(r)
        keys = select_keys(grouped, args.scenes, parse_frames(args.frames), args.max_frames)
        identity = dict(manifest_sha256=meta["sha256"], checkpoint_sha256=file_sha256(args.resume),
                        **code_identity())
        if identity["checkpoint_sha256"] != smetrics["checkpoint_sha256"]:
            raise ValueError("the checkpoint differs from the clean run")
        metrics.update(identity, frame_keys=[list(k) for k in keys], shared_run=str(shared_dir),
                       rows_selected=sum(len(grouped[k]) for k in keys),
                       valid_selected=sum(r["valid"] for k in keys for r in grouped[k]))
        copy_artifact(args.manifest, out / "manifest.csv")
        copy_artifact(Path(args.manifest).with_suffix(".json"), out / "manifest.json")
        write_json(out / "inference.json", dict(identity, schema=CASES_SCHEMA, frame_keys=metrics["frame_keys"],
                                                shared_run=str(shared_dir)))
        directory = out / "frames"
        directory.mkdir()
        done = set()
        if args.resume_from:
            prev, published = resume_source(args.resume_from, identity)
            for key in keys:
                src = frame_path(prev / "frames", key)
                if src.is_file():
                    label = "%d_%d" % key
                    check_published(src, published.get(label) if published else None, label)
                    value = validate_cases(load_npz(src), grouped[key], dict(
                        identity, shared_frame_sha256=smetrics["frames_sha256"][label]), key)
                    copy_artifact(src, frame_path(directory, key))
                    done.add(key)
                    metrics["frames_resumed"] += 1
                    metrics["cases_resumed"] += len(value["case_id"])
        write_json(mpath, metrics, replace=True)
        runtime.setup_torch(args.seed)
        model, config, device = runtime.build_model(Path(args.resume).expanduser())
        ds = runtime.dataset(args.data, config)
        engineering = bool(meta["parameters"]["shared_identity"].get("engineering_only"))
        gates = run_case_gates(model, config, device, ds, keys, grouped, shared_dir, smetrics, engineering)
        metrics["gates"] = gates
        write_json(out / "gates.json", gates)
        write_json(mpath, metrics, replace=True)
        if args.gates_only:
            metrics.update(status="gates_passed", total_seconds=time.perf_counter() - started)
            write_json(mpath, metrics, replace=True)
            return metrics
        todo = [k for k in keys if k not in done]
        loop_start = time.perf_counter()
        for index, (key, batch) in enumerate(runtime.batches(ds, todo, device), 1):
            spath = frame_path(shared_dir / "shared", key)
            ssha = file_sha256(spath)
            if ssha != smetrics["frames_sha256"]["%d_%d" % key]:
                raise ValueError("clean frame changed: %s" % spath)
            shared = validate_shared(load_npz(spath), grouped[key][0]["attacker"], key=key)
            gpu_peak_mb(reset=True)
            engine = TorchEngine(model, config, batch, int(shared["attacker"]))
            value = run_case_frame(grouped[key], shared, engine)
            value.update(manifest_sha256=identity["manifest_sha256"], shared_frame_sha256=ssha,
                         checkpoint_sha256=identity["checkpoint_sha256"], code_sha256=identity["code_sha256"],
                         config_sha256=identity["config_sha256"], peak_gpu_mb=gpu_peak_mb())
            value = validate_cases({k: np.asarray(v) for k, v in value.items()}, grouped[key], identity, key)
            save_npz(frame_path(directory, key), value)
            metrics["cases_new"] += len(value["case_id"])
            del engine
            metrics.update(status="running", frames_new=index, elapsed_seconds=time.perf_counter() - loop_start)
            write_json(mpath, metrics, replace=True)
            elapsed = time.perf_counter() - loop_start
            print("attack frame %d_%d done (%d/%d), elapsed %.1fs, remaining estimate %.1fs" % (
                key[0], key[1], index, len(todo), elapsed, elapsed / index * (len(todo) - index)), flush=True)
            del batch
        total = sum(len(validate_cases(load_npz(frame_path(directory, key)), grouped[key], identity, key)["case_id"])
                    for key in keys)
        metrics.update(frames_total=len(keys), cases_total=total, frames_sha256=frames_sha(directory, keys),
                       status="completed", total_seconds=time.perf_counter() - started, peak_rss_mb=peak_rss_mb())
        write_json(mpath, metrics, replace=True)
        return metrics
    except BaseException as exc:
        metrics.update(status="failed", error="%s: %s" % (type(exc).__name__, exc),
                       total_seconds=time.perf_counter() - started)
        write_json(mpath, metrics, replace=True)
        raise


def run_case_gates(model, config, device, ds, keys, grouped, shared_dir, smetrics, engineering=False):
    """Blocking checks before any attacked frame: identity of the PGD loop, clean-stage reuse, healthy triples."""
    from . import runtime
    gates = {}
    first = next((r for k in keys for r in grouped[k] if r["valid"]), None)
    if first is None:
        raise ValueError("no valid case in the selected frames")
    key = (first["scene"], first["frame"])
    _, batch = next(runtime.batches(ds, [key], device))
    shared = validate_shared(load_npz(frame_path(shared_dir / "shared", key)), first["attacker"], key=key)
    engine = TorchEngine(model, config, batch, first["attacker"])
    # 1. the PGD loop with a full loss mask is the authors' loop
    init = attack.initial_perturbation(first["init_seed"], attack.INIT_SCALE)
    gates["G_pgd_identity"] = attack.pgd_identity(model, config, batch, first["attacker"], init,
                                                  attack.PERTURBATION_BOUND, attack.STEP_SIZE, attack.STEPS)
    # 2. the clean-stage predictions are reproduced by this job (same model, data and device class)
    fresh = engine.shared()
    items = []
    for name in ("ego_only", "clean_all", subset_name(SUBSETS[0]), "agent%d_only" % first["attacker"]):
        items.append(dict(name=name, equal=bool(runtime.equal_boxes(fresh[name][:2], unpack(shared, name),
                                                                    REUSE_TOL))))
    gates["G_shared_reuse"] = dict(passed=all(i["equal"] for i in items), items=items, tolerance=REUSE_TOL,
                                   frame=list(key))
    # 3. the triples without the attacker do not depend on the attack
    centre = (first["centre_x"], first["centre_y"])
    traj = engine.trajectory(first["init_seed"], geo.loss_locations(centre, first["size_m"]))
    pert = traj["iterates"][-1]
    items = []
    for s in healthy_subsets(first["attacker"]):
        d = engine.decode(pert, s)
        items.append(dict(subset=list(s), equal=bool(runtime.equal_boxes((d["boxes"], d["scores"]),
                                                                         unpack(shared, subset_name(s)),
                                                                         REUSE_TOL))))
    fault = engine.decode(pert)
    gates["G_exclusion"] = dict(passed=bool(all(i["equal"] for i in items)), healthy=items,
                                fault_differs_from_clean=not runtime.equal_boxes(
                                    (fault["boxes"], fault["scores"]), unpack(shared, "clean_all"), REUSE_TOL),
                                tolerance=REUSE_TOL)
    gates["G1_shared"] = dict(smetrics["gates"]["G1"], blocking=not engineering)
    for name, g in gates.items():
        print("%s: %s" % (name, "PASS" if g.get("passed") else "FAIL"), flush=True)
        if not g.get("passed") and g.get("blocking", True):
            raise RuntimeError("%s failed: %s" % (name, g))
    return gates


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)
    for name in ("shared", "cases"):
        s = sub.add_parser(name)
        s.add_argument("--data", default=str(Path.home() / "data/V2X-Sim-det/test"))
        s.add_argument("--resume", default=str(ROOT / "coperception/ckpt/meanfusion/epoch_49.pth"),
                       help="checkpoint of the detector")
        s.add_argument("--out", default=os.environ.get("ROBOSAC_RESULT_DIR"))
        s.add_argument("--scenes", type=int, nargs="+")
        s.add_argument("--frames", help="inclusive START-END or a comma list")
        s.add_argument("--max_frames", type=int)
        s.add_argument("--resume_from", help="previous run directory to carry valid frames over from")
        s.add_argument("--seed", type=int, default=20261120)
        if name == "shared":
            s.add_argument("--attackers", required=True)
            s.add_argument("--allow_no_g1", action="store_true", help="smoke tests only: skip the scene-8 regression")
        else:
            s.add_argument("--manifest", required=True)
            s.add_argument("--shared", required=True)
            s.add_argument("--gates_only", action="store_true")
    args = p.parse_args(argv)
    if not args.out:
        p.error("provide --out or ROBOSAC_RESULT_DIR")
    return args


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    lock = out / ".run.lock"
    lock.mkdir()
    try:
        return run_shared(args) if args.stage == "shared" else run_cases(args)
    finally:
        lock.rmdir()


if __name__ == "__main__":
    main()
