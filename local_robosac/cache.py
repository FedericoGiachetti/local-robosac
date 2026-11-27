"""Access to the saved predictions of a run: verified inputs for every analysis.

The analyses never run the detector. They read the clean run (``inference shared``), the attack run(s)
(``inference cases``; the 100 frames may be split in several runs) and the frozen sequence of sampled triples, after
checking that the files belong together: matching SHA256 of manifest, attackers, sequence, checkpoint and frames.
"""
import json
from collections import defaultdict
from pathlib import Path

from . import inference as inf
from . import manifest
from .runtime import file_sha256, frame_path


def verified_inputs(case_runs, shared_run, sequence, allow_partial=False):
    """Check that the attack runs, the clean run, the manifest and the sequence belong together.

    A completed run must publish the hash of each of its frames; only partial runs (smoke tests) may lack them.
    Returns (tasks, rows, manifest metadata, partial flag, verified identifiers); every task holds the paths,
    hashes and identities that ``load_verified`` re-checks when it opens the NPZ files, plus the sampled triples
    of its frame.
    """
    shared_run = Path(shared_run)
    sm = json.loads((shared_run / "metrics.json").read_text())
    if sm.get("schema") != inf.SHARED_SCHEMA or sm.get("status") != "completed":
        raise ValueError("the clean run is not a completed %s run" % inf.SHARED_SCHEMA)
    paths, ident, loaded = {}, None, None
    for run in case_runs:
        run = Path(run)
        m = json.loads((run / "metrics.json").read_text())
        if m.get("schema") != inf.CASES_SCHEMA or (m.get("status") != "completed" and not allow_partial):
            raise ValueError("attack run is not completed: %s" % run)
        rows, meta = manifest.read_manifest(run / "manifest.csv")
        run_ident = dict(manifest_sha256=meta["sha256"], checkpoint_sha256=m.get("checkpoint_sha256"),
                         code_sha256=m.get("code_sha256"), config_sha256=m.get("config_sha256"))
        if m.get("manifest_sha256") != meta["sha256"]:
            raise ValueError("attack run %s: metrics and manifest copy disagree" % run)
        if ident is not None and run_ident != ident:
            raise ValueError("attack runs differ in manifest, checkpoint, code or configuration")
        ident, loaded = run_ident, (rows, meta)
        completed = m.get("status") == "completed"
        published = m.get("frames_sha256", {}) if completed else {}
        for key in [tuple(k) for k in m["frame_keys"]]:
            path = frame_path(run / "frames", key)
            if key in paths:
                raise ValueError("frame %d_%d appears in two attack runs" % key)
            label = "%d_%d" % key
            if completed and label not in published:
                raise ValueError("completed attack run %s does not publish the hash of frame %s" % (run, label))
            if path.is_file():
                paths[key] = (path, published.get(label))
    rows, meta = loaded
    if ident["checkpoint_sha256"] != sm["checkpoint_sha256"]:
        raise ValueError("attack runs and clean run use different checkpoints")
    if meta["parameters"]["shared_identity"]["shared_frames_sha256"] != sm["frames_sha256"]:
        raise ValueError("the manifest was built from a different clean run")
    expected = {(r["scene"], r["frame"]) for r in rows}
    partial = set(paths) != expected
    if partial and not allow_partial:
        raise ValueError("attack runs cover %d of the %d expected frames" % (len(paths), len(expected)))
    seq_rows = manifest.read_subset_sequence(sequence)
    if file_sha256(sequence) != meta["parameters"]["sequence_sha256"]:
        raise ValueError("the sequence differs from the one of the manifest")
    seq = manifest.sequence_by_frame(seq_rows)
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["scene"], r["frame"])].append(r)
    tasks = []
    for key, (path, sha) in sorted(paths.items()):
        tasks.append(dict(key=list(key), shared_path=str(frame_path(shared_run / "shared", key)),
                          shared_sha256=sm["frames_sha256"]["%d_%d" % key], case_path=str(path), case_sha256=sha,
                          case_identity=dict(manifest_sha256=ident["manifest_sha256"],
                                             checkpoint_sha256=ident["checkpoint_sha256"],
                                             code_sha256=ident["code_sha256"], config_sha256=ident["config_sha256"]),
                          rows=grouped[key], sequence=seq[key]))
    verified = dict(ident, shared_run=str(shared_run), case_runs=[str(r) for r in case_runs],
                    shared_code_sha256=sm.get("code_sha256"), regression=sm.get("gates", {}).get("G1"),
                    sequence_sha256=meta["parameters"]["sequence_sha256"])
    return tasks, rows, meta, partial, verified


def load_verified(task):
    """The clean and attack NPZ of one frame, after checking their hashes and their content identity."""
    key = tuple(task["key"])
    if file_sha256(task["shared_path"]) != task["shared_sha256"]:
        raise ValueError("clean frame %d_%d differs from the hash published by its run" % key)
    if task["case_sha256"] is not None and file_sha256(task["case_path"]) != task["case_sha256"]:
        raise ValueError("attack frame %d_%d differs from the hash published by its run" % key)
    attacker = task["rows"][0]["attacker"]
    shared = inf.validate_shared(inf.load_npz(task["shared_path"]), attacker, key=key)
    identity = dict(task["case_identity"], shared_frame_sha256=task["shared_sha256"])
    case_value = inf.validate_cases(inf.load_npz(task["case_path"]), task["rows"], identity, key)
    return shared, case_value


def frame_inputs(shared, case_value, row):
    """{triple: prediction} of the ten triples of one case: attacked where the triple contains the attacker."""
    attacker = int(shared["attacker"])
    subsets = {}
    for s in inf.SUBSETS:
        name = inf.subset_name(s)
        if attacker in s and case_value is not None:
            subsets[s] = inf.unpack(case_value, name, row["case_id"])
        else:
            subsets[s] = inf.unpack(shared, name)
    return subsets
