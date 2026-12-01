"""A requested split setting the run can't honour stops the run (1.19.0).

Louis Driver, 2026-12-01: spatial k-fold silently fell back to random folds
on some runs, visible only as a transient status line, so the methodology a
paper reports could not be trusted to match what TEE ran. Every
"<setting> ignored — ..." status is now tagged with ``ignored_setting`` and,
by default (on_ignored_setting="error"), turned into an error event that ends
the run before any score is produced. "warn" keeps the old behaviour (covered
by the existing *_ignored_* tests, which now pass it explicitly).
"""

from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

import tessera_eval.evaluate  # noqa: F401 -- registers the submodule
import tessera_eval.server as srv

EMBED_DIM = 16


class _FakeRegistry:
    def load_blocks_for_region(self, bbox, year):
        return [object()]


class _FakeGeoTessera:
    def __init__(self, embeddings_dir=None, **kwargs):
        self.registry = _FakeRegistry()
        self._rng = np.random.RandomState(0)

    def sample_embeddings_at_points(self, points, year=None, progress_callback=None):
        if progress_callback:
            progress_callback(len(points), len(points), "done")
        n = len(points)
        base = np.array([[p[0] - p[1]] for p in points], dtype=np.float32)
        noise = self._rng.normal(scale=0.05, size=(n, EMBED_DIM)).astype(np.float32)
        return base + noise


def _grid_geoms(n=36, ncols=6):
    # A real 2D grid so quantile binning yields several distinct blocks.
    return [
        box(
            (i % ncols) * 0.15,
            (i // ncols) * 0.15,
            (i % ncols) * 0.15 + 0.05,
            (i // ncols) * 0.15 + 0.05,
        )
        for i in range(n)
    ]


def _gdf():
    geoms = _grid_geoms()
    rng = np.random.RandomState(0)
    return gpd.GeoDataFrame(
        {
            "species": ["oak", "beech", "pine"] * (len(geoms) // 3),
            "height": rng.uniform(1, 40, size=len(geoms)),
        },
        geometry=geoms,
        crs="EPSG:4326",
    )


@pytest.fixture
def client(tmp_path, monkeypatch):
    srv.app.config["TESTING"] = True
    monkeypatch.setattr(srv, "_get_merged_gdf", _gdf)
    monkeypatch.setattr(srv, "_get_test_merged_gdf", lambda: None)
    monkeypatch.setattr(srv, "_tile_disk_cache_dir", tmp_path)
    monkeypatch.setattr(srv, "_geotessera_instance", None)
    monkeypatch.setattr(srv, "_tile_cache", {"key": None, "vectors": None})
    monkeypatch.setattr("tessera_eval.dataset.ZarrClient", _FakeGeoTessera)
    return srv.app.test_client()


def _events(client, **body):
    body.setdefault("field", "species")
    body.setdefault("task", "classification")
    body.setdefault("sampling", "equal")
    body.setdefault("max_training_samples", 400)
    body.setdefault("classifiers", ["rf"])
    resp = client.post("/api/evaluation/run-large-area", json=body)
    assert resp.status_code == 200
    return [json.loads(line) for line in resp.text.strip().splitlines()]


def _assert_stopped(events, setting):
    errors = [e for e in events if e.get("event") == "error"]
    assert errors, events
    assert errors[-1]["ignored_setting"] == setting
    assert errors[-1]["message"].startswith("Run stopped:")
    # No score of any kind may follow -- that's the whole point.
    scored = [
        e
        for e in events
        if e.get("event") in ("fold_result", "aggregate", "done")
        or (e.get("event") == "progress" and "classifiers" in e)
    ]
    assert not scored, f"score events after a stopped run: {scored}"


def test_spatial_kfold_outside_kfold_stops_the_run(client):
    events = _events(client, eval_mode="learning_curve", spatial_kfold=True)
    _assert_stopped(events, "spatial_kfold")


def test_spatial_kfold_with_group_by_field_stops_the_run(client):
    events = _events(client, eval_mode="kfold", kfold_k=3, spatial_kfold=True, group_by_field=True)
    _assert_stopped(events, "group_by_field")


def test_too_clustered_for_spatial_kfold_stops_the_run(client, monkeypatch):
    # Points so clustered they form fewer distinct blocks than k (here: 2).
    monkeypatch.setattr(
        srv,
        "_spatial_block_groups",
        lambda pts, k: np.arange(len(pts), dtype=np.int64) % 2,
    )
    events = _events(client, eval_mode="kfold", kfold_k=5, spatial_kfold=True)
    _assert_stopped(events, "spatial_kfold")


def test_group_by_field_for_regression_stops_the_run(client):
    events = _events(client, field="height", task="regression", group_by_field=True)
    _assert_stopped(events, "group_by_field")


def test_warn_keeps_the_old_carry_on_behaviour(client):
    events = _events(
        client, eval_mode="learning_curve", spatial_kfold=True, on_ignored_setting="warn"
    )
    assert not [e for e in events if e.get("event") == "error"]
    assert [e for e in events if e.get("event") == "done"]
    start = next(e for e in events if e["event"] == "start")
    assert "spatial_kfold" not in start


def test_bad_on_ignored_setting_value_is_a_400(client):
    resp = client.post(
        "/api/evaluation/run-large-area",
        json={"field": "species", "on_ignored_setting": "silently"},
    )
    assert resp.status_code == 400


def test_spatial_kfold_regression_applies_and_records_what_was_asked(client):
    """Louis's case: spatial k-fold on a continuous canopy-height field. It
    must actually apply (GroupKFold), and the start event -- which TEE copies
    into the exported results -- must say so, next to what was requested and
    the tessera-eval version that ran it."""
    events = _events(
        client,
        field="height",
        task="regression",
        classifiers=["rf"],
        eval_mode="kfold",
        kfold_k=3,
        spatial_kfold=True,
    )
    assert not [e for e in events if e.get("event") == "error"], events
    start = next(e for e in events if e["event"] == "start")
    assert start["spatial_kfold"] is True
    assert start["settings_requested"]["spatial_kfold"] is True
    assert start["settings_requested"]["eval_mode"] == "kfold"
    assert start["settings_requested"]["on_ignored_setting"] == "error"
    assert start["tessera_eval_version"]
    assert [e for e in events if e.get("event") == "aggregate"]


def test_spatial_mlp_under_spatial_kfold_stops_the_run(client, monkeypatch):
    """Spatial MLP folds its own patch-derived points at random -- groups
    aren't aligned with them -- so a spatial k-fold run with it ticked used
    to report a randomly folded Spatial MLP score silently."""

    def _fake_extract(gt, gdf, field_name, year, le, n_classes, **kw):
        pts = kw.get("sample_points_lonlat") or []
        rng = np.random.RandomState(0)
        vectors = np.array([[p[0] - p[1]] for p in pts], dtype=np.float32) + rng.normal(
            scale=0.05, size=(len(pts), EMBED_DIM)
        ).astype(np.float32)
        M = 150
        lbls = np.array([0, 1, 2] * (M // 3))
        s3 = (rng.normal(size=(M, 9 * EMBED_DIM)) + lbls[:, None] * 3.0).astype(np.float32)
        return ([], s3, None, vectors, lbls, lbls)

    monkeypatch.setattr(srv, "_extract_tile_patches", _fake_extract)
    events = _events(
        client,
        eval_mode="kfold",
        kfold_k=3,
        spatial_kfold=True,
        classifiers=["rf", "spatial_mlp"],
    )
    _assert_stopped(events, "spatial_kfold")
    assert "spatial_mlp" in [e for e in events if e.get("event") == "error"][-1]["message"]
