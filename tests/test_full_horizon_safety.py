"""The gallery can surface an incident after the simulator's scored interval."""

import json
import struct

import pytest

from metadrive_ais.evaluation.summarize import full_horizon_safety, raw_safety_events

pl = pytest.importorskip("polars")
pytest.importorskip("alpasim_grpc")
from alpasim_grpc.v0.logging_pb2 import LogEntry  # noqa: E402


def test_scored_pass_can_have_full_horizon_incident(tmp_path):
    scene, rollout = "clipgt-testing", "rollout"
    sim = tmp_path / "sim"
    folder = sim / "rollouts" / scene / rollout
    folder.mkdir(parents=True)

    entry = LogEntry()
    entry.rollout_metadata.session_metadata.start_timestamp_us = 1_000_000
    entry.rollout_metadata.session_metadata.render_start_timestamp_us = 2_000_000
    entry.rollout_metadata.force_gt_duration = 1_000_000
    payload = entry.SerializeToString()
    (folder / "rollout.asl").write_bytes(struct.pack(">L", len(payload)) + payload)
    pl.DataFrame(
        [
            ("offroad", 2_500_000, 1.0, True),
            ("offroad", 3_000_000, 1.0, True),
            ("offroad", 3_500_000, 0.0, True),
            ("collision_front", 3_500_000, 1.0, False),
            ("collision_front", 4_000_000, 0.0, True),
            ("collision_lateral", 4_000_000, 0.0, True),
            ("offroad", 4_500_000, 1.0, True),
        ],
        schema=["name", "timestamps_us", "values", "valid"],
        orient="row",
    ).write_parquet(folder / "metrics.parquet")

    summary = sim / "aggregate" / "results-summary.json"
    summary.parent.mkdir()
    row = {"clipgt_id": scene, "rollout_id": rollout, "passed": True, "metrics": {}}
    summary.write_text(json.dumps({"rollouts": [row]}))

    assert raw_safety_events(folder) == {
        "first_offroad_s": 1.5,
        "first_at_fault_collision_s": None,
    }
    assert full_horizon_safety(sim) == {
        "scored": 1,
        "clean": 0,
        "offroad": 1,
        "collision": 0,
        "passes_with_incident": 1,
    }
