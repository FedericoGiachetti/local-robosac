"""Attackers, sampled triples and attack cases of the experiment, generated before any attacked forward pass.

Two deterministic, CPU-only steps (no model, no ground truth):

``attackers``: one attacker per (scene, frame), drawn uniformly from the five collaborators {0, 2, 3, 4, 5}
(the roadside unit included), independently of geometry and placement. The same command writes the sequence of
sampled triples: seven independent draws of 3 distinct collaborators per frame, repetitions allowed (the sampling
of the original ROBOSAC code), independent of the attacker.

``cases``: after the clean stage (``inference shared``) has saved the detections of every collaborator alone, one
row per (scene, frame, placement A/B, target size q). Placement A is uniform over the ego output-cell centres whose
square is contained in the BEV; placement B is the centre of a detection of the attacker alone, moved to the ego
frame. Centres are shared across q in nested order. Rows without a valid centre are kept and labelled.

Every file is written exclusively (never overwritten) with a JSON sidecar that holds its SHA256.
All seeds derive from identifiers with ``numpy.random.SeedSequence``: namespace 3 is the triple sequence,
21 the attacker, 22 the placement and 23 the initial perturbation of the attack.
"""
import argparse
import csv
import hashlib
import io
import json
import subprocess
from itertools import combinations
from pathlib import Path

import numpy as np

from . import EGO, PEERS, ROOT
from . import geometry as geo

MASTER_SEED = 20261120        # attackers, placements and initial perturbations
SEQUENCE_SEED = 20261114      # sampled triples
NS_SEQUENCE, NS_ATTACKER, NS_PLACEMENT, NS_INIT = 3, 21, 22, 23
PLACEMENTS = ("A", "B")
PLACEMENT_IDS = {"A": 0, "B": 1}
REALIZATION = 1               # a single realization of the placement
SCENES = (8, 96, 97)
SPLIT = "test"
N_ITERATIONS = 7              # sampled triples per frame in the original ROBOSAC configuration

SEQUENCE_SCHEMA = "subset-sequence-v1"
SEQUENCE_FIELDS = ("split", "scene", "frame", "iteration", "peer_1", "peer_2", "peer_3", "seed")
ATTACKER_SCHEMA = "attackers-v1"
ATTACKER_FIELDS = ("split", "scene", "frame", "ego", "attacker", "is_rsu", "seed")
MANIFEST_SCHEMA = "attack-manifest-v1"
FIELDS = ("case_id", "split", "scene", "frame", "ego", "attacker", "is_rsu", "placement", "size_m", "valid",
          "invalid_reason", "centre_x", "centre_y", "centre_reused", "source_index", "n_valid_centres",
          "n_attacker_detections", "n_loss_locations", "init_seed")
INT_FIELDS = ("case_id", "scene", "frame", "ego", "attacker", "size_m", "source_index", "n_valid_centres",
              "n_attacker_detections", "n_loss_locations", "init_seed")
FLOAT_FIELDS = ("centre_x", "centre_y")
BOOL_FIELDS = ("is_rsu", "valid", "centre_reused")


def stable_seed(*ids):
    """Seed derived from identifiers (never from Python's ``hash``)."""
    return int(np.random.SeedSequence(list(ids)).generate_state(1)[0])


def git_commit():
    """Commit of the running code: the git checkout, else the EXPORTED_COMMIT file of an exported tree."""
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], universal_newlines=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        exported = ROOT / "EXPORTED_COMMIT"
        return exported.read_text().strip() if exported.is_file() else None


# ---- exclusive CSV + sidecar ---------------------------------------------------------------------------------

def write_table(path, fields, rows, meta, lineterminator="\n"):
    """Exclusive CSV plus JSON sidecar with schema, SHA256 and row count. Never overwrites."""
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("output must end in .csv")
    sidecar = path.with_suffix(".json")
    if path.exists() or sidecar.exists():
        raise FileExistsError("refusing to overwrite %s" % path)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator=lineterminator)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: ("" if row[k] is None else row[k]) for k in fields})
    payload = buffer.getvalue().encode("utf-8")
    meta = dict(meta, rows=len(rows), sha256=hashlib.sha256(payload).hexdigest(), commit=git_commit())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)
    with sidecar.open("x") as handle:
        handle.write(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return meta


def read_table(path, schema, fields):
    """Rows of a table written by ``write_table`` after checking schema, SHA256, columns and row count."""
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta.get("schema") != schema:
        raise ValueError("unexpected schema in %s" % path)
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != meta.get("sha256"):
        raise ValueError("SHA256 differs from the sidecar: %s" % path)
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8"), newline=""))
    if reader.fieldnames != list(fields):
        raise ValueError("unexpected columns in %s" % path)
    rows = list(reader)
    if len(rows) != meta.get("rows"):
        raise ValueError("row count differs from the sidecar")
    return rows, meta


# ---- sampled triples -----------------------------------------------------------------------------------------

def generate_subset_sequence(scenes, frames, seed, split=SPLIT):
    """Seven independent draws of three distinct collaborators per frame; repeated triples are kept."""
    scenes, frames = list(scenes), list(frames)
    if split not in ("val", "test") or seed < 0 or any(x < 0 for x in scenes + frames):
        raise ValueError("invalid sequence parameters")
    if not scenes or not frames or len(set(scenes)) != len(scenes) or len(set(frames)) != len(frames):
        raise ValueError("empty or duplicate scene/frame requests")
    rows = []
    for scene in scenes:
        for frame in frames:
            derived = stable_seed(seed, scene, frame, NS_SEQUENCE)
            rng = np.random.default_rng(derived)
            for iteration in range(1, N_ITERATIONS + 1):
                peers = sorted(PEERS[i] for i in rng.choice(len(PEERS), size=3, replace=False))
                rows.append(dict(zip(SEQUENCE_FIELDS, (split, scene, frame, iteration,
                                                       peers[0], peers[1], peers[2], derived))))
    return rows


def validate_subset_sequence(rows):
    """Seven ordered iterations per frame, three distinct sorted collaborators per iteration."""
    groups = {}
    for row in rows:
        ids = tuple(row[k] for k in ("peer_1", "peer_2", "peer_3"))
        if row["split"] not in ("val", "test") or min(row["scene"], row["frame"], row["seed"]) < 0:
            raise ValueError("invalid sequence identifiers")
        if len(set(ids)) != 3 or ids != tuple(sorted(ids)) or not set(ids).issubset(PEERS):
            raise ValueError("a triple must have three distinct sorted collaborator ids")
        groups.setdefault((row["split"], row["scene"], row["frame"]), []).append(row)
    if not groups:
        raise ValueError("empty subset sequence")
    for group in groups.values():
        if [r["iteration"] for r in group] != list(range(1, N_ITERATIONS + 1)) or len({r["seed"] for r in group}) != 1:
            raise ValueError("sequence requires iterations 1..7 and one seed per frame")
    return groups


def write_subset_sequence(path, rows, parameters):
    """Freeze the sequence as CSV plus sidecar with its hash and the statistics of repeated triples."""
    groups = validate_subset_sequence(rows)
    path = Path(path)
    sidecar = path.with_suffix(".json")
    if path.suffix.lower() != ".csv":
        raise ValueError("sequence output must end in .csv")
    if path.exists() or sidecar.exists():
        raise FileExistsError("sequence CSV or JSON already exists: %s" % path)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=SEQUENCE_FIELDS)  # default CRLF line endings
    writer.writeheader()
    writer.writerows(rows)
    payload = buffer.getvalue().encode("utf-8")
    distinct = [len({tuple(r[k] for k in ("peer_1", "peer_2", "peer_3")) for r in group})
                for group in groups.values()]
    params = dict(parameters, namespace=NS_SEQUENCE, iterations=N_ITERATIONS, subset_size=3,
                  companions=list(PEERS), independent_draws=True, repetitions_retained=True)
    meta = dict(schema=SEQUENCE_SCHEMA, parameters=params, commit=git_commit(), rows=len(rows),
                sha256=hashlib.sha256(payload).hexdigest(), frames=len(groups),
                frames_with_repetitions=sum(n < N_ITERATIONS for n in distinct),
                distinct_subsets_distribution={str(n): distinct.count(n) for n in sorted(set(distinct))})
    encoded = (json.dumps(meta, indent=2, allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as csv_file:
        try:
            json_file = sidecar.open("xb")
        except FileExistsError:
            path.unlink()
            raise
        with json_file:
            csv_file.write(payload)
            json_file.write(encoded)
    return meta


def read_subset_sequence(path):
    """Typed rows of a sequence file, after schema, SHA256 and shape checks."""
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if meta.get("schema") != SEQUENCE_SCHEMA:
        raise ValueError("unknown sequence schema")
    payload = path.read_bytes()
    if meta.get("sha256") != hashlib.sha256(payload).hexdigest():
        raise ValueError("sequence SHA256 differs from its sidecar")
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8"), newline=""))
    if reader.fieldnames != list(SEQUENCE_FIELDS):
        raise ValueError("unexpected sequence columns")
    rows = [dict((k, value if k == "split" else int(value)) for k, value in row.items()) for row in reader]
    if len(rows) != meta.get("rows"):
        raise ValueError("sequence row count differs from its sidecar")
    validate_subset_sequence(rows)
    return rows


def sequence_by_frame(rows):
    """{(scene, frame): [(peer_1, peer_2, peer_3), ...]} in iteration order."""
    out = {}
    for r in rows:
        out.setdefault((r["scene"], r["frame"]), []).append(tuple(r[k] for k in ("peer_1", "peer_2", "peer_3")))
    return out


def triple_draws(scene, frame, n, seed=SEQUENCE_SEED):
    """First ``n`` draws of the sequence generator of a frame, as indices into the ten triples.

    The first seven draws are the sequence stored in the manifest. Longer prefixes are used by the budget sweep.
    """
    rng = np.random.default_rng(stable_seed(seed, scene, frame, NS_SEQUENCE))
    lookup = {s: i for i, s in enumerate(combinations(PEERS, 3))}
    return [lookup[tuple(sorted(PEERS[i] for i in rng.choice(len(PEERS), size=3, replace=False)))]
            for _ in range(n)]


def distinct_order(scene, frame, seed=SEQUENCE_SEED, n=100):
    """The ten triples of a frame in order of first appearance in a long draw of its generator.

    The budget N of the sweep uses the first N triples of this order (sampling without replacement).
    """
    order = list(dict.fromkeys(triple_draws(scene, frame, n, seed)))
    if sorted(order) != list(range(10)):
        raise ValueError("the draw does not contain all ten triples")
    return order


# ---- step 1: attackers ---------------------------------------------------------------------------------------

def attacker_seed(master, scene, frame):
    return stable_seed(int(master), int(scene), int(frame), NS_ATTACKER)


def draw_attacker(master, scene, frame):
    """Uniform over the five collaborators, independent of placement and geometry."""
    rng = np.random.default_rng(attacker_seed(master, scene, frame))
    return int(PEERS[int(rng.integers(len(PEERS)))])


def attacker_rows(scenes, frames, master=MASTER_SEED, split=SPLIT):
    rows = []
    for scene in scenes:
        for frame in frames:
            a = draw_attacker(master, scene, frame)
            rows.append(dict(split=split, scene=int(scene), frame=int(frame), ego=EGO, attacker=a, is_rsu=a == 0,
                             seed=attacker_seed(master, scene, frame)))
    return rows


def read_attackers(path):
    rows, meta = read_table(path, ATTACKER_SCHEMA, ATTACKER_FIELDS)
    out = []
    for r in rows:
        out.append(dict(split=r["split"], scene=int(r["scene"]), frame=int(r["frame"]), ego=int(r["ego"]),
                        attacker=int(r["attacker"]), is_rsu=r["is_rsu"] == "True", seed=int(r["seed"])))
    master = meta["parameters"]["master_seed"]
    for r in out:
        if r["attacker"] != draw_attacker(master, r["scene"], r["frame"]) or r["ego"] != EGO:
            raise ValueError("attacker row differs from its seeded draw")
    return out, meta


def write_attackers(out, sequence_out, scenes, frames, master=MASTER_SEED, sequence_seed=SEQUENCE_SEED,
                    split=SPLIT):
    rows = attacker_rows(scenes, frames, master, split)
    counts = {str(a): sum(r["attacker"] == a for r in rows) for a in PEERS}
    meta = write_table(out, ATTACKER_FIELDS, rows, dict(
        schema=ATTACKER_SCHEMA, parameters=dict(master_seed=int(master), namespace=NS_ATTACKER, split=split,
                                                scenes=list(scenes), frames=list(frames), ego=EGO,
                                                companions=list(PEERS), rule="uniform_over_collaborators"),
        attacker_counts=counts))
    seq_meta = write_subset_sequence(sequence_out, generate_subset_sequence(scenes, frames, sequence_seed, split),
                                     dict(seed=int(sequence_seed), split=split, scenes=list(scenes),
                                          frames=list(frames)))
    return meta, seq_meta


# ---- step 2: attack cases ------------------------------------------------------------------------------------

def placement_rng(master, scene, frame, placement):
    return np.random.default_rng(stable_seed(int(master), int(scene), int(frame), NS_PLACEMENT,
                                             PLACEMENT_IDS[placement], REALIZATION))


def init_seed(master, scene, frame, placement, q):
    """Seed of the initial perturbation: one attack trajectory per (frame, placement, q)."""
    return stable_seed(int(master), int(scene), int(frame), NS_INIT, PLACEMENT_IDS[placement], REALIZATION, int(q))


def frame_rows(att, attacker_centres_ego, master=MASTER_SEED):
    """Rows of one frame; ``attacker_centres_ego``: (n, 2) detection centres of the attacker alone in the ego frame."""
    scene, frame, attacker = att["scene"], att["frame"], att["attacker"]
    centres = np.asarray(attacker_centres_ego, np.float64).reshape(-1, 2)
    picks = {"A": geo.placement_a(placement_rng(master, scene, frame, "A")),
             "B": geo.placement_b(centres, placement_rng(master, scene, frame, "B"))}
    rows = []
    for placement in PLACEMENTS:
        for q in geo.SIZES:
            pick = picks[placement][q]
            valid = pick["centre"] is not None
            reason = ""
            if not valid:
                reason = "b_no_attacker_detection" if not len(centres) else "b_no_contained_detection"
            n_loss = int(geo.loss_locations(pick["centre"], q).sum()) if valid else None
            rows.append(dict(split=att["split"], scene=scene, frame=frame, ego=EGO, attacker=attacker,
                             is_rsu=attacker == 0, placement=placement, size_m=int(q), valid=valid,
                             invalid_reason=reason,
                             centre_x=pick["centre"][0] if valid else None,
                             centre_y=pick["centre"][1] if valid else None,
                             centre_reused=bool(pick["reused"]), source_index=int(pick["source_index"]),
                             n_valid_centres=int(pick["n_valid"]), n_attacker_detections=int(len(centres)),
                             n_loss_locations=n_loss, init_seed=init_seed(master, scene, frame, placement, q)))
    return rows


def build_rows(attackers, centres_by_frame, master=MASTER_SEED):
    rows = []
    for att in attackers:
        key = (att["scene"], att["frame"])
        if key not in centres_by_frame:
            raise ValueError("missing detections of the attacker alone for %d_%d" % key)
        rows.extend(frame_rows(att, centres_by_frame[key], master))
    for i, row in enumerate(rows):
        row["case_id"] = i
    return rows


def summarize(rows):
    """Invalid rows per scene, placement, q and reason (invalid rows are kept, never replaced)."""
    out = {}
    for r in rows:
        key = "%s|%d|%s|%d" % (r["split"], r["scene"], r["placement"], r["size_m"])
        d = out.setdefault(key, dict(frames=0, valid=0, reasons={}, reused=0))
        d["frames"] += 1
        d["valid"] += int(r["valid"])
        d["reused"] += int(r["valid"] and r["centre_reused"])
        if not r["valid"]:
            d["reasons"][r["invalid_reason"]] = d["reasons"].get(r["invalid_reason"], 0) + 1
    return out


def write_manifest(out, rows, attackers_meta, sequence_meta, shared_identity, master=MASTER_SEED):
    params = dict(master_seed=int(master), namespaces=dict(attacker=NS_ATTACKER, placement=NS_PLACEMENT,
                                                           init=NS_INIT, sequence=NS_SEQUENCE),
                  sizes_m=list(geo.SIZES), placements=list(PLACEMENTS), ego=EGO, realization=REALIZATION,
                  target_square="half-open, side exactly q, contained in [-32, 32)^2",
                  placement_a="uniform over ego output-cell centres with contained square",
                  placement_b="detections of the attacker alone (no fusion) moved to the ego frame, contained",
                  q_sharing="nested: keep the previous centre if valid, else uniform redraw",
                  attackers_sha256=attackers_meta["sha256"], sequence_sha256=sequence_meta["sha256"],
                  shared_identity=shared_identity, ground_truth_used=False)
    return write_table(out, FIELDS, rows, dict(schema=MANIFEST_SCHEMA, parameters=params,
                                              valid=sum(r["valid"] for r in rows), counts=summarize(rows)))


def read_manifest(path):
    rows, meta = read_table(path, MANIFEST_SCHEMA, FIELDS)
    for r in rows:
        for k in INT_FIELDS:
            r[k] = int(r[k]) if r[k] != "" else None
        for k in FLOAT_FIELDS:
            r[k] = float(r[k]) if r[k] != "" else None
        for k in BOOL_FIELDS:
            if r[k] not in ("True", "False"):
                raise ValueError("invalid boolean %s" % k)
            r[k] = r[k] == "True"
        if r["placement"] not in PLACEMENTS or r["size_m"] not in geo.SIZES:
            raise ValueError("unexpected placement or q in the manifest")
        if r["valid"] and (r["centre_x"] is None or not bool(geo.contained(r["centre_x"], r["centre_y"],
                                                                          r["size_m"]))):
            raise ValueError("valid row with missing or uncontained centre (case_id=%d)" % r["case_id"])
    return rows, meta


def load_present(data, scene, frame):
    """Raw frame dictionaries of the agents that have a file for (scene, frame)."""
    present = {}
    for agent in range(6):
        path = Path(data) / ("agent%d" % agent) / ("%d_%d" % (scene, frame)) / "0.npy"
        if path.is_file():
            raw = np.load(str(path), allow_pickle=True).item()
            if isinstance(raw, dict) and int(raw["num_sensor"]) > agent:
                present[agent] = raw
    if EGO not in present:
        raise ValueError("missing ego at %d_%d" % (scene, frame))
    return present


def parse_frames(value):
    if "-" in value:
        a, b = value.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(v) for v in value.split(",")]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    a = sub.add_parser("attackers", help="draw the attackers and the sampled triples")
    a.add_argument("--out", required=True)
    a.add_argument("--sequence_out", required=True)
    a.add_argument("--scenes", type=int, nargs="+", default=list(SCENES))
    a.add_argument("--frames", default="0-99")
    a.add_argument("--seed", type=int, default=MASTER_SEED)
    a.add_argument("--sequence_seed", type=int, default=SEQUENCE_SEED)
    a.add_argument("--split", default=SPLIT)
    c = sub.add_parser("cases", help="build the attack cases from a completed clean run")
    c.add_argument("--attackers", required=True)
    c.add_argument("--sequence", required=True)
    c.add_argument("--shared", required=True, help="directory of the completed clean run")
    c.add_argument("--out", required=True)
    c.add_argument("--engineering", action="store_true", help="smoke tests only: the scene-8 regression is not required")
    args = p.parse_args(argv)
    if args.step == "attackers":
        meta, seq = write_attackers(args.out, args.sequence_out, args.scenes, parse_frames(args.frames), args.seed,
                                    args.sequence_seed, args.split)
        print(json.dumps(dict(attackers=meta, sequence_sha256=seq["sha256"]), indent=2))
        return
    from . import inference
    attackers, att_meta = read_attackers(args.attackers)
    read_subset_sequence(args.sequence)
    seq_meta = json.loads(Path(args.sequence).with_suffix(".json").read_text())
    identity, centres = inference.read_shared_centres(args.shared, attackers, att_meta["sha256"], args.engineering)
    identity["engineering_only"] = bool(args.engineering)
    rows = build_rows(attackers, centres, att_meta["parameters"]["master_seed"])
    meta = write_manifest(args.out, rows, att_meta, seq_meta, identity, att_meta["parameters"]["master_seed"])
    print(json.dumps(dict(rows=meta["rows"], valid=meta["valid"], sha256=meta["sha256"]), indent=2))


if __name__ == "__main__":
    main()
