"""Lightweight compute server for tessera-eval.

Handles ML evaluation locally and proxies everything else (UI, tiles,
label sharing) to a hosted TEE server. This lets users run compute on
their own machine while using the hosted server for data.

Usage:
    tee-compute --hosted https://tee.cl.cam.ac.uk
    tee-compute --hosted https://tee.cl.cam.ac.uk --port 8001
"""

import argparse
import json
import logging
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import requests
from flask import Flask, Response, jsonify, request, send_file

from tessera_eval.classify import DEFAULT_AUGMENT_CAP, SPATIAL_MODELS
from tessera_eval.dataset import make_client

logger = logging.getLogger(__name__)

app = Flask(__name__)


@app.after_request
def _add_cors(response):
    """Allow browsers on any origin to talk to tee-compute directly."""
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


# Pixel classifier UI name -> its regression counterpart (make_regressor's
# naming convention). Used wherever a request carries a plain classifier name
# ("rf") that needs to become the right model for the cached task
# (run_large_area, create_map) -- make_regressor only recognizes the "_reg"
# suffixed names.
_CLF_TO_REG = {"nn": "nn_reg", "rf": "rf_reg", "mlp": "mlp_reg", "xgboost": "xgboost_reg"}

# Models with no regression counterpart. deep_mlp (DeepMLPClassifier) is a
# classifier only -- make_regressor has no branch for it, so before 1.18.3 a
# regression run with Deep MLP ticked passed the name straight through
# _CLF_TO_REG and every fold failed with "Unknown regressor: deep_mlp",
# reported as a flat R² of 0 (confirmed live, a California canopy-height
# k-fold run). Now dropped up front with a status message instead.
_CLASSIFICATION_ONLY = ("deep_mlp",)
_CLASSIFICATION_ONLY_MSG = (
    "Deep MLP skipped — it is classification-only and has no regression "
    "version. Use MLP for regression."
)


def _resolve_task(cache, task_override=None):
    """Decide classification vs regression for a map / final-model request.

    Precedence:
      1. An explicit "classification"/"regression" from the request body --
         the user forcing a task (e.g. a coarsely-binned continuous field
         they want mapped as regression). Anything else (None, "auto") is
         ignored here; task auto-detection happens once, in run_large_area.
      2. The task the evaluation run committed to the tile cache next to the
         vectors it applies to.
      3. A data-derived fallback: regression runs leave class_names empty,
         classification runs populate it from the LabelEncoder.

    (2) used to be a bare cache.get("_is_classification", True). That key was
    only written at the very end of run_large_area's response stream, so an
    evaluation cut short before its final event -- a client disconnect or
    cancel mid-run -- left it unset and every downstream map silently ran as
    classification: a classifier fit on continuous targets, uint8 output
    snapped onto the training values, class-palette preview. run_large_area
    now writes the key with the vectors; this fallback covers older cache
    entries and the no-key edge.
    """
    if task_override in ("classification", "regression"):
        return task_override == "classification"
    if cache.get("_is_classification") is not None:
        return bool(cache["_is_classification"])
    return bool(cache.get("class_names"))


# ── State (single-user, one process) ──

_uploaded_shapefiles = []  # list of (filename, gdf) tuples -- training ground truth
_merged_gdf = None
_test_shapefiles = []  # optional separate held-out test ground truth
_test_merged_gdf = None
_trained_models = {}  # classifier name → temp file path
_generated_maps = {}  # map name → temp file path (GeoTIFF)
_finish_classifiers = set()
_tile_cache = {
    "key": None,
    "vectors": None,
    "labels": None,
    "groups": None,
    "class_names": None,
    "stats": None,
    "spatial_3x3": None,
    "spatial_5x5": None,
    # Separate, underscore-prefixed stash of the *same* run's spatial
    # features (points + their own labels) for train_models() ("Download
    # Models"), a later request with no body of its own -- mirrors
    # _unet_patches below. Unlike "spatial_3x3"/"spatial_5x5" above (which
    # this module's own same-request cache-hit path always finds None and
    # therefore always re-extracts fresh, deliberately never relying on a
    # stale value -- see _cached_tiles_need_reload), these are written once,
    # at the end of a successful run, purely for the next request to read.
    "_spatial_3x3": None,
    "_spatial_5x5": None,
    "_spatial_labels_3x3": None,
    "_spatial_labels_5x5": None,
}
_hosted_url = None
_tile_disk_cache_dir = None  # set in main()
_geotessera_instance = None  # cached embeddings reader (tessera_eval.dataset.make_client)
_cancel_flag = None  # threading.Event, set when user cancels
# Shared across every proxy() call so the TCP+TLS connection to _hosted_url is
# kept alive and reused (requests' connection-pooling adapter), instead of a
# fresh handshake per proxied request -- see proxy()'s docstring for why this
# matters. Sharing one Session across threads is standard/safe for this: no
# concurrent mutation of cookies/state beyond urllib3's own thread-safe pools.
_proxy_session = requests.Session()

FLUSH_PAD = 18 * 1024  # pad NDJSON lines to force Waitress flush

# In-browser map preview (create_map): a small lat/lon PNG + legend the
# viewer drops on the map as an L.imageOverlay, so a map can be eyeballed
# without downloading the GeoTIFF and opening it in QGIS. The GeoTIFF is
# still the real deliverable -- the preview is best-effort and its failure
# never blocks a map.
_PREVIEW_MAX_PX = 1024
_CLASS_PREVIEW_PALETTE = (
    "#e6194b",
    "#3cb44b",
    "#ffe119",
    "#4363d8",
    "#f58231",
    "#911eb4",
    "#46f0f0",
    "#f032e6",
    "#bcf60c",
    "#fab1c0",
    "#008080",
    "#e6beff",
    "#9a6324",
    "#c8b900",
    "#800000",
    "#aaffc3",
    "#808000",
    "#ffd8b1",
    "#000075",
    "#808080",
)
_REG_PREVIEW_RAMP = ("#2b4abd", "#26b25c", "#ffe119", "#e63c3c")


def _get_cache_dir():
    """Return the cache directory, creating it if needed."""
    global _tile_disk_cache_dir
    if _tile_disk_cache_dir is None:
        _tile_disk_cache_dir = Path.home() / ".cache" / "tessera-eval"
    _tile_disk_cache_dir.mkdir(parents=True, exist_ok=True)
    return _tile_disk_cache_dir


def _fit_with_wire_heartbeat(fit_fn):
    """Like evaluate.py's _fit_with_heartbeat, but translated into an SSE
    stream's own wire format (JSON-string lines, not {"type": ...} dicts)
    -- use as ``result = yield from _fit_with_wire_heartbeat(fit_fn)``
    inside any of this module's ``stream()`` generators.

    train_models() (Download Models) and create_map() both used to train
    every model with a single raw, blocking call and no heartbeat at all
    -- unlike run_learning_curve/run_kfold_cv, which already got this fix
    (see evaluate.py's _fit_with_heartbeat docstring: a spatial_mlp/U-Net
    fit can run well past 20 minutes, and a silent SSE stream that whole
    time gets read as dead and dropped by whatever's carrying the
    connection). Confirmed live (Moustafa Eweda): a U-Net "Download
    Models" run that completed server-side surfaced in the browser as
    "Training error: network error" -- the download endpoint went
    completely silent for the whole training run. Also protects
    deep_mlp's own download-model and create-map paths the same way (a
    150-epoch fit on a large training set, or create_map's own from-
    scratch refit, is exactly the kind of long, silent call these two
    endpoints never guarded against before).
    """
    import sys

    # tessera_eval/__init__.py re-exports a function *also* named `evaluate`
    # from this submodule, which shadows `tessera_eval.evaluate` (the
    # submodule) for `import tessera_eval.evaluate as x` -- go via
    # sys.modules directly, same workaround test_fit_heartbeat.py already
    # documents and uses.
    _evaluate_mod = sys.modules["tessera_eval.evaluate"]
    # Read the interval as a live module attribute at call time, not via
    # _fit_with_heartbeat's own default parameter (bound once, at
    # evaluate.py's import time) -- so a test (or any future caller) that
    # monkeypatches tessera_eval.evaluate._HEARTBEAT_INTERVAL_S actually
    # takes effect here, the same way run_learning_curve's own call sites
    # already do (they pass interval=_HEARTBEAT_INTERVAL_S explicitly too).
    gen = _evaluate_mod._fit_with_heartbeat(fit_fn, interval=_evaluate_mod._HEARTBEAT_INTERVAL_S)
    while True:
        try:
            gen.send(None)
        except StopIteration as si:
            return si.value
        else:
            yield json.dumps({"event": "heartbeat"}) + "\n"


def _result_cache_path(
    field, year, gdf_hash, sampling="equal", max_samples=200_000, seed=42, task="classification"
):
    """Return the disk path for cached evaluation results (vectors + labels).

    max_samples (the request's Max pixel samples budget) is part of the key:
    it decides how many sample points get drawn, so two requests differing
    only in it must not share a cache entry. It used to be left out, and a
    run with a tiny budget (e.g. 2,000, left over from a small manual-labels
    shapefile) poisoned every later run of the same field/year/sampling --
    confirmed live on austria.zip: 1,989 cached points kept being reused
    after the budget was set back to 200,000, leaving ~150 training pixels
    under a spatial split.

    seed is part of the key for the same reason: it seeds the point sampler,
    so a different seed must draw a different sample. Without it, "try a
    different seed" silently reused the cached points for pixel classifiers.

    The embeddings dataset version and the task are part of the key too:
    caches written before TEE moved to v1.1 (October 2026) would otherwise
    serve v1.0 embeddings, and labels are encoded differently for
    classification and regression.
    """
    task_tag = "" if task == "classification" else f"_{task}"
    return (
        _get_cache_dir()
        / f"result_{field}_{year}_{sampling}_n{max_samples}_s{seed}{task_tag}_{_dataset_tag()}_{gdf_hash}.npz"
    )


def _gdf_hash(gdf):
    """Hash of a GeoDataFrame's content (geometries and attribute values) for
    cache keying.

    It used to hash only the row count, column names and bounds, so a
    shapefile whose labels were edited (same polygons, new class values)
    reused the old sample and its old labels from the disk cache.
    """
    import hashlib

    import pandas as pd

    h = hashlib.md5()
    h.update(str(gdf.crs).encode())
    h.update(str(sorted(gdf.columns.tolist())).encode())
    h.update(b"".join(g.wkb if g is not None else b"" for g in gdf.geometry))
    attrs = gdf.drop(columns=gdf.geometry.name)
    if len(attrs.columns):
        h.update(pd.util.hash_pandas_object(attrs.astype(str), index=False).values.tobytes())
    return h.hexdigest()[:12]


def _dataset_tag():
    """The embeddings dataset in use, e.g. "v1.1-dclimate", for cache keys:
    samples drawn from one dataset version must not be reused for another."""
    from tessera_eval import dataset as _ds

    return f"{_ds.EMBEDDINGS_DATASET_VERSION}-{_ds.EMBEDDINGS_DATASET_VARIANT}"


def _load_cached_result(
    field, year, gdf, sampling="equal", max_samples=200_000, seed=42, task="classification"
):
    """Load cached evaluation result.

    Returns (vectors, labels, class_names, stats, groups, points) or None.
    ``groups`` (each pixel's source polygon, needed by group_by_field) is None
    for caches written before 1.18.1; ``points`` (each pixel's lon/lat, needed
    by spatial k-fold) is None for caches written before 1.18.2.
    """
    path = _result_cache_path(field, year, _gdf_hash(gdf), sampling, max_samples, seed, task)
    if path.exists():
        try:
            data = np.load(path, allow_pickle=True)
            return (
                data["vectors"],
                data["labels"],
                data["class_names"].tolist(),
                dict(data["stats"].item()),
                data["groups"] if "groups" in data.files else None,
                data["points"] if "points" in data.files else None,
            )
        except Exception:
            path.unlink(missing_ok=True)
    return None


_POINT_TYPES = ("Point", "MultiPoint")
_PIXEL_AREA_M2 = 100.0  # one 10 m TESSERA pixel


def _optional_limit(body, key, default):
    """A user-settable limit from the request body.

    Missing key -> `default` (older clients keep today's behaviour); an
    explicit null / blank / 0 -> None, meaning no limit; otherwise the int.
    """
    if key not in body:
        return default
    value = body.get(key)
    if value in (None, "", 0, "0"):
        return None
    return int(value)


def _is_point_ground_truth(gdf):
    """True when any labelled feature is a point rather than a polygon."""
    return bool(len(gdf)) and bool(gdf.geom_type.isin(_POINT_TYPES).any())


def _label_area_m2(gdf):
    """Per-feature labelled area in m^2, as a Series aligned with `gdf`.

    Polygons use their real area in a local UTM projection (WGS84 degrees
    don't give usable areas). A point labels exactly one 10 m pixel, so it
    counts as 100 m^2 (a MultiPoint as 100 m^2 per point) -- without this,
    point ground truth has zero area, which made sqrt/proportional sampling
    divide by zero and the upload's pixel estimate read 0.
    """
    area = gdf.to_crs(gdf.estimate_utm_crs()).geometry.area
    is_point = gdf.geom_type.isin(_POINT_TYPES)
    if is_point.any():
        n_pts = gdf.geometry[is_point].apply(
            lambda g: len(g.geoms) if g.geom_type == "MultiPoint" else 1
        )
        area = area.copy()
        area[is_point] = n_pts * _PIXEL_AREA_M2
    return area


def _sample_points_within_budget(rows_gdf, budget, rng):
    """Sample up to `budget` points total from rows_gdf's polygons.

    geopandas' sample_points(size=N) generates N points PER ROW, not N
    total -- so a caller wanting "at least 1 point per row" (so no row is
    left with zero representation) combined with "no more than `budget`
    points total" has a real conflict whenever there are more rows than
    budget: drawing 1 point from every row produces len(rows_gdf) points,
    ignoring the budget outright. Confirmed live (Louis Driver): a
    420,000-row shapefile with a 200,000-point default budget generated
    ~420,000 points -- every row got its floor-guaranteed 1 point,
    regardless of budget.

    When there are more rows than budget, this subsamples *which* rows to
    draw from first (a random subset, not just the first `budget` rows --
    a shapefile's row order often correlates with something geographic,
    e.g. a raster-to-polygon conversion scanning left-to-right/top-to-bottom)
    rather than drawing 1 point from every row and blowing past the budget.

    Returns (coords, row_index): row_index maps each point back to its
    source row's index in rows_gdf (0 points -> two empty arrays).
    """
    import warnings

    n_rows = len(rows_gdf)
    empty_coords = np.empty((0, 2))
    empty_idx = np.empty((0,), dtype=rows_gdf.index.dtype if n_rows else np.int64)
    if n_rows == 0 or budget <= 0:
        return empty_coords, empty_idx

    # Point ground truth: each point already *is* a labelled pixel, so take
    # the points themselves (a random subset if there are more than the
    # budget). geopandas' sample_points draws inside an area, which a point
    # doesn't have -- it used to yield nothing, so point shapefiles failed
    # with "No sample points generated". Polygons in the same rows (mixed
    # geometry) share whatever budget the points leave.
    is_point = rows_gdf.geom_type.isin(_POINT_TYPES)
    if is_point.any():
        pts = rows_gdf[is_point].explode(index_parts=False)
        pt_coords = np.column_stack([pts.geometry.x, pts.geometry.y])
        pt_index = pts.index.to_numpy()
        if len(pt_coords) > budget:
            keep = np.sort(rng.choice(len(pt_coords), size=budget, replace=False))
            pt_coords, pt_index = pt_coords[keep], pt_index[keep]
        poly_coords, poly_index = _sample_points_within_budget(
            rows_gdf[~is_point], budget - len(pt_coords), rng
        )
        if len(poly_coords) == 0:
            return pt_coords, pt_index
        return (
            np.vstack([pt_coords, poly_coords]),
            np.concatenate([pt_index, poly_index]),
        )

    if n_rows > budget:
        chosen = rng.choice(rows_gdf.index.to_numpy(), size=budget, replace=False)
        source = rows_gdf.loc[chosen]
        pts_per_row = 1
    else:
        source = rows_gdf
        pts_per_row = max(1, budget // n_rows)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        pts = source.sample_points(size=pts_per_row)
    pts_exploded = pts[~pts.is_empty].explode(index_parts=False)
    if len(pts_exploded) == 0:
        return empty_coords, empty_idx
    coords = np.array([(p.x, p.y) for p in pts_exploded])
    row_index = pts_exploded.index.to_numpy()
    return coords, row_index


def _spatial_block_groups(points_lonlat, n_blocks):
    """Assign each (lon, lat) point to one of ~n_blocks geographic blocks,
    for use as the ``groups`` array in a k-fold split (StratifiedGroupKFold/
    GroupKFold, see evaluate.run_kfold_cv) -- the "spatial k-fold" option.

    Ordinary k-fold here shuffles points at random, so two points from the
    same field, or just from neighbouring locations, can land on opposite
    sides of a fold -- the same spatial-autocorrelation optimism as a
    random train/test split (see the user guide's "K-fold is not a spatial
    split" section, and group_by_field's docstring/CHANGELOG for the
    analogous field-level leakage this doesn't cover). Unlike
    group_by_field (grouped by source shapefile polygon), this groups by
    *geography* directly, so it also fixes leakage between adjacent fields,
    not just within one -- the thing k-fold genuinely had no mechanism for
    before this.

    Uses a quantile grid rather than equal-width degree bins: an AOI is
    rarely a perfect square, and equal-width binning over a lopsided sample
    would leave some cells nearly empty and others overloaded. Quantile
    edges instead give each cell a roughly equal point count. The grid is
    sized close to a square (n_lon_bins * n_lat_bins >= n_blocks) so a split
    with n_splits == n_blocks tends to land close to "one geographic block
    per fold" -- the intuitive reading of "spatial k-fold" -- without being
    an exact guarantee (StratifiedGroupKFold still balances group sizes and
    class stats, not pure geography, when assigning blocks to folds).

    Args:
        points_lonlat: array-like, shape (N, 2) -- (lon, lat) per point,
            same row order as the vectors/labels this groups.
        n_blocks: target number of spatial blocks (typically the k-fold
            fold count -- see server.py's spatial_kfold wiring).

    Returns:
        int64 array, shape (N,) -- a block id per point. The actual number
        of distinct ids can be less than n_blocks when points cluster onto
        few locations or share coordinates (duplicate quantile edges
        collapse together) -- callers that need at least k groups (k-fold
        requires n_groups >= n_splits) should check
        ``len(np.unique(result))`` themselves.
    """
    points = np.asarray(points_lonlat, dtype=np.float64)
    n_lat_bins = max(1, int(round(np.sqrt(max(1, n_blocks)))))
    n_lon_bins = max(1, int(np.ceil(n_blocks / n_lat_bins)))

    def _quantile_bin(values, n_bins):
        if n_bins <= 1 or len(np.unique(values)) <= 1:
            return np.zeros(len(values), dtype=np.int64)
        edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)))
        if len(edges) <= 2:
            return np.zeros(len(values), dtype=np.int64)
        return np.digitize(values, edges[1:-1], right=False).astype(np.int64)

    lon_bins = _quantile_bin(points[:, 0], n_lon_bins)
    lat_bins = _quantile_bin(points[:, 1], n_lat_bins)
    return lon_bins * (int(lat_bins.max()) + 1) + lat_bins


def _area_stratified_field_split(
    field_ids, class_ids, field_areas, train_frac=0.30, val_frac=0.10, seed=42
):
    """Assign each field (shapefile polygon) to "train"/"val"/"test" so
    that, *within each class independently*, cumulative field area crosses
    train_frac before any field switches to "val", and train_frac+val_frac
    before switching to "test" -- the "area_stratified_split" request flag's
    engine, reproducing Frank Feng's (TESSERA paper co-author) own Austrian-
    crop split: "30% of each class's area -> train; rest 1/7 val, 6/7 test"
    (train_frac=0.30, val_frac=0.10 by default here -- test gets whatever
    area remains, i.e. 0.60 with the defaults).

    This is a genuinely different rule from group_by_field/spatial_kfold's
    StratifiedGroupKFold: those hold out a *fraction of groups* (or points),
    letting each class's absolute train/test pixel counts fall out of
    however common that class happens to be. This fixes each class's train
    *share of its own area* instead, so a rare class contributes fewer
    training pixels in absolute terms but is never structurally shortchanged
    relative to a common one the way a shared global sampling budget can
    (confirmed empirically: switching TEE's `sampling` strategy from "sqrt"
    to "equal" -- the closest existing analogue, competing every class for
    an even share of one global point budget -- closed most of a ~0.11
    weighted-F1 gap to Frank's own number; this is the real, literal rule
    his methodology uses, not a proxy for it).

    Whole fields are shuffled (seeded) before the cumulative-area walk, so
    which specific fields land in train vs test is randomized but
    deterministic per seed -- not e.g. always the biggest fields first.

    Args:
        field_ids: array-like, shape (F,) -- an id per field (row index
            into the source GeoDataFrame is the typical caller), used only
            as the dict keys returned.
        class_ids: array-like, shape (F,) -- each field's class (0-indexed
            label-encoder id), same order as field_ids.
        field_areas: array-like, shape (F,) -- each field's area (any
            consistent unit -- only relative magnitude within a class
            matters, e.g. the projected-UTM-CRS `_area` column server.py's
            point sampling already computes).
        train_frac: fraction of each class's total area allocated to train.
        val_frac: fraction of each class's total area allocated to val (the
            remainder, 1 - train_frac - val_frac, goes to test). val is
            carved out to keep the train/test ratio an honest match to the
            source rule instead of silently drifting when the caller has no
            use for a third split -- see area_stratified_split's own
            request-flag docstring for why run_learning_curve callers
            typically discard the "val" bucket rather than using it.

    Returns:
        dict {field_id: "train" | "val" | "test"}, one entry per input
        field. A class with very few fields (or only one) can end up with
        an empty val and/or test bucket for that class -- a real
        consequence of a small sample, not a bug to guard against here.
    """
    field_ids = np.asarray(field_ids)
    class_ids = np.asarray(class_ids)
    areas = np.asarray(field_areas, dtype=np.float64)
    rng = np.random.RandomState(seed)
    bucket = np.full(len(field_ids), "test", dtype=object)

    for cls in np.unique(class_ids):
        idx = np.where(class_ids == cls)[0]
        order = idx[rng.permutation(len(idx))]
        cum = np.cumsum(areas[order])
        total = cum[-1] if len(cum) else 0.0
        if total <= 0:
            continue
        frac = cum / total
        train_end = min(len(order), int(np.searchsorted(frac, train_frac, side="left")) + 1)
        val_end = min(
            len(order),
            max(train_end, int(np.searchsorted(frac, train_frac + val_frac, side="left")) + 1),
        )
        bucket[order[:train_end]] = "train"
        bucket[order[train_end:val_end]] = "val"
        bucket[order[val_end:]] = "test"

    return dict(zip(field_ids.tolist(), bucket.tolist()))


def _zero_row_classes(matrix, class_names):
    """Names of classes whose confusion-matrix row is entirely zero -- i.e.
    this classifier scored *zero real test examples* of that class this
    run, not that it failed to recognise any of them.

    Confirmed live (Moustafa Eweda, 2026-09-25, well after the v1.14.3
    class-dropping fix): "Inland rock outcrop and scree" showed a fully
    zero row (0% recall, including its own diagonal) in a Spatial MLP 3x3
    confusion matrix across two separate runs. The matrix was correctly
    sized (38 classes, not truncated -- v1.14.3 working as intended) --
    the real cause was upstream of the matrix entirely: this run's patch
    extraction drew only 147 total patches (capped 5 per tile, not
    stratified by class) across the whole region, and this class occupies
    well under 0.5% of the labelled area, concentrated in a small number
    of locations a 147-patch geographic sample can easily miss outright.
    A genuinely zero row reads identically to "the model can't recognise
    this class" -- indistinguishable without digging into the run's own
    logs the way this investigation did. Surfacing it explicitly (see the
    "confusion_matrices" forwarding in run_large_area) turns that into a
    visible, actionable message instead of a silent, misleading-looking
    result -- the same principle as the year-coverage error (never let a
    real gap look like an ordinary zero).

    Only the *row* (true label) is checked, not the column (predicted
    label) -- a zero column with a non-zero row is a different, genuine
    finding ("this classifier never predicts this class", even though real
    test examples existed) and should NOT be explained away the same way.

    Args:
        matrix: 2D array-like (list of lists or ndarray), shape
            (n_classes, n_classes) -- a single classifier's confusion
            matrix, true label = row, predicted label = column.
        class_names: list of str, aligned with the matrix's rows/columns.

    Returns:
        list of str -- class names (in matrix order) whose row sums to
        zero. Empty if every class has at least one true test example.
    """
    names = []
    for i, row in enumerate(matrix):
        if i < len(class_names) and not any(row):
            names.append(class_names[i])
    return names


def _zero_row_advice(classifier_name):
    """What to actually try when _zero_row_classes flags a class for
    `classifier_name`.

    History (why this isn't just "try increasing Max patches / Max pixel
    samples" for everyone): investigating a real, recurring report
    (Moustafa Eweda, 2026-09-29 -- see CHANGELOG v1.15.1/v1.15.2/v1.15.3)
    found that raising Spatial MLP's Max patches from 500 to 600 to 700
    changed total patches extracted by almost nothing (147 -> 144 -> 145
    across three real runs). Root cause: `_extract_tile_patches`'s
    `patches_per_tile` had been silently stuck at a fixed 5 regardless of
    the Max patches budget since a 2026-04-03 commit accidentally flattened
    it while fixing an unrelated bug (see that function's own comment) --
    so for that investigation, changing the **seed** (which changes which
    labelled pixels get picked as each tile's patch centers) was the only
    thing that actually worked; a v1.15.2 release said so.

    `patches_per_tile` now scales with Max patches again (v1.15.3) --
    "increase Max patches" is real, working advice for spatial models once
    more, same as it always was meant to be. A different seed remains
    genuinely complementary: even with a bigger per-tile budget, a
    sufficiently small/clustered class can still miss the random draw, and
    a new seed picks different labelled pixels as candidates. Pixel
    classifiers (kNN/RF/XGBoost/MLP/deep_mlp) sample independently via Max
    pixel samples / the Sampling strategy, with no per-tile cap at all --
    "increase Max pixel samples" has always been real, useful advice for
    them, unaffected by any of the above.
    """
    import re

    base_name = re.sub(r"_v\d+$", "", classifier_name)
    if base_name in SPATIAL_MODELS:
        return "Try increasing Max patches, or a different seed."
    return "Try increasing Max pixel samples, or a different seed."


def _extract_tile_patches(
    gt,
    gdf,
    field_name,
    year,
    le,
    n_classes,
    patch_size=256,
    max_patches=500,
    needs_spatial_3x3=False,
    needs_spatial_5x5=False,
    sample_points_lonlat=None,
    logger=None,
    progress_cb=None,
    cancel_flag=None,
    is_classification=True,
    seed=42,
    max_spatial_px=5000,
    min_labelled_px=10,
):
    """Extract pixel-aligned 2D patches and optionally point samples from tiles.

    max_spatial_px: at most this many labelled pixels per patch become
    Spatial MLP training/test points (randomly chosen); None = all of them.
    Set from the Validation panel. min_labelled_px: a patch with fewer
    labelled pixels than this is skipped (10 for polygons; 1 for point
    ground truth, where a 256x256 patch may hold only a few points).

    Uses zarr read_region() when available (roughly an order of magnitude
    faster on a cold cache than pulling whole NPY tiles), falling back to
    gt.fetch_embeddings() for NPY tile downloads.

    is_classification=False (regression): patches carry real continuous
    target values (via rasterize_shapefile_continuous, NaN = unlabelled)
    instead of LabelEncoder class IDs (via rasterize_shapefile, 0 =
    unlabelled) -- le/n_classes are unused in that case. spatial_mlp and
    spatial_mlp_5x5 do support regression (make_regressor recognizes both
    names directly, no "_reg" suffix -- see its docstring) -- the spatial
    labels returned here (all_spatial_labels_3x3/5x5) carry real values for
    regression too, not the 1-based-to-0-based-shifted class indices
    classification needs.

    Returns (unet_patches, spatial_3x3, spatial_5x5, point_vectors) where
    point_vectors is a (N, 128) array if sample_points_lonlat was given, else
    None. unet_patches' label_patch is int32 for classification, float32
    (NaN = ignore) for regression.
    """
    import rasterio.transform
    from rasterio.transform import array_bounds
    from shapely.geometry import box as _box

    from tessera_eval.classify import gather_spatial_features_2d
    from tessera_eval.rasterize import rasterize_shapefile, rasterize_shapefile_continuous

    rng = np.random.RandomState(seed)

    # Find tiles overlapping the shapefile
    bounds = gdf.total_bounds

    bbox = (bounds[0], bounds[1], bounds[2], bounds[3])
    tiles_to_fetch = gt.registry.load_blocks_for_region(bbox, year)
    # Only tiles that contain labelled features: a shapefile's bounding box
    # usually covers many tiles with nothing in them (e.g. 31 of 73 for the
    # Lake District), and every tile read is a network fetch. Sample points
    # lie inside the features, so this keeps every tile that has any.
    sindex = gdf.sindex
    tiles_to_fetch = [
        t
        for t in tiles_to_fetch
        if len(
            sindex.query(
                _box(t[1] - 0.05, t[2] - 0.05, t[1] + 0.05, t[2] + 0.05), predicate="intersects"
            )
        )
    ]
    rng.shuffle(tiles_to_fetch)

    # Pre-group sample points by tile for efficient extraction
    point_vectors = None
    points_by_tile = {}
    if sample_points_lonlat is not None and len(sample_points_lonlat) > 0:
        point_vectors = np.full((len(sample_points_lonlat), 128), np.nan, dtype=np.float32)
        # Vectorized tile grouping
        pts_arr = np.array(sample_points_lonlat)  # (N, 2)
        tile_lons = np.round((pts_arr[:, 0] - 0.05) / 0.1) * 0.1 + 0.05
        tile_lats = np.round((pts_arr[:, 1] - 0.05) / 0.1) * 0.1 + 0.05
        tile_lons = np.round(tile_lons, 2)
        tile_lats = np.round(tile_lats, 2)
        for pt_idx in range(len(pts_arr)):
            key = (tile_lons[pt_idx], tile_lats[pt_idx])
            if key not in points_by_tile:
                points_by_tile[key] = []
            points_by_tile[key].append(pt_idx)

    if logger:
        pts_info = (
            f", {len(sample_points_lonlat)} sample points"
            if sample_points_lonlat is not None
            else ""
        )
        logger.info("Reading %d tiles (shuffled)%s...", len(tiles_to_fetch), pts_info)

    unet_patches = []
    all_spatial_3x3 = [] if needs_spatial_3x3 else None
    all_spatial_5x5 = [] if needs_spatial_5x5 else None
    all_spatial_labels_3x3 = [] if needs_spatial_3x3 else None
    all_spatial_labels_5x5 = [] if needs_spatial_5x5 else None

    total_tiles = len(tiles_to_fetch)
    # Scale with the max_patches budget, floored at 5 per tile for
    # geographic diversity even on a small budget -- restores the
    # pre-2026-04-03 formula (`max(max_patches // total_tiles, 5)`), which
    # a later commit ("Shuffle tiles and cap at 5 patches per tile for
    # geographic diversity", cfe8578) accidentally flattened to a fixed
    # `patches_per_tile = 5` while fixing an unrelated, real bug in the
    # same diff (tiles were fetched in spatial order, clustering patches
    # geographically -- the shuffle above is that real fix and stays).
    # The regression silently broke "increase Max patches" as a lever for
    # spatial models' patch coverage: at the ~70-100 tile counts typical
    # here, the pre-regression formula and the flattened one landed within
    # 1 of each other at the *default* max_patches=500 (500 // 73 = 6, vs
    # the floor of 5) -- close enough to go unnoticed for months -- but
    # diverged sharply once a user actually raised the budget. Confirmed
    # live (Moustafa Eweda, 2026-09-29): raising Max patches 500 -> 700
    # changed total patches extracted by almost nothing (147 -> 144 -> 145
    # across three real runs, all effectively pinned at total_tiles * 5)
    # -- restoring the scaling is what makes that budget knob meaningful
    # again, on top of _zero_row_advice's "try a different seed" (v1.15.2)
    # which remains real, complementary advice either way.
    patches_per_tile = max(5, max_patches // max(1, total_tiles))

    # Lazy, one tile at a time; yields one result per tile, in order.
    tiles_gen = gt.fetch_embeddings(tiles_to_fetch)

    for t_idx, (yr_t, tlon, tlat) in enumerate(tiles_to_fetch):
        if cancel_flag and cancel_flag.is_set():
            if logger:
                logger.info("Tile extraction cancelled")
            break
        if progress_cb:
            progress_cb(t_idx, total_tiles)

        try:
            _, _, _, tile_emb, crs, transform = next(tiles_gen)
        except Exception as e:
            if logger:
                logger.warning("Failed to load tile (%.2f, %.2f): %s", tlon, tlat, e)
            continue
        if tile_emb is None:  # read failed after retries (logged by the reader)
            continue
        tile_emb = np.asarray(tile_emb, dtype=np.float32)

        h, w = tile_emb.shape[:2]

        # Extract point samples from this tile (vectorized)
        tile_key = (round(tlon, 2), round(tlat, 2))
        n_extracted = 0
        if tile_key in points_by_tile:
            from pyproj import Transformer

            pt_indices = np.array(points_by_tile[tile_key])
            lons = np.array([sample_points_lonlat[i][0] for i in pt_indices])
            lats = np.array([sample_points_lonlat[i][1] for i in pt_indices])
            transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
            xs, ys = transformer.transform(lons, lats)
            rows, cols = rasterio.transform.rowcol(transform, xs, ys)
            rows = np.asarray(rows)
            cols = np.asarray(cols)
            valid = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
            valid_pt_idx = pt_indices[valid]
            valid_rows = rows[valid]
            valid_cols = cols[valid]
            point_vectors[valid_pt_idx] = tile_emb[valid_rows, valid_cols]
            n_extracted = int(valid.sum())
        if logger and t_idx < 3:  # debug first 3 tiles
            n_pts = len(points_by_tile.get(tile_key, []))
            logger.info(
                "  tile_key=%s, %d points matched, %d extracted, tile shape=%s, crs=%s",
                tile_key,
                n_pts,
                n_extracted,
                tile_emb.shape,
                crs,
            )

        patches_full = len(unet_patches) >= max_patches
        if patches_full:
            continue  # still iterate for point samples, skip patch extraction

        if h < patch_size or w < patch_size:
            if logger:
                logger.info(
                    "  Skipping tile (%d×%d) — smaller than patch size %d", h, w, patch_size
                )
            continue

        if logger:
            logger.info(
                "Tile %d/%d (%.2f, %.2f): %s, extracting patches...",
                t_idx + 1,
                total_tiles,
                tlon,
                tlat,
                tile_emb.shape[:2],
            )

        # Filter GDF to tile area BEFORE reprojecting (avoids reprojecting 42K features)
        tile_bbox_lonlat = _box(
            tlon - 0.06, tlat - 0.06, tlon + 0.06, tlat + 0.06
        )  # slight padding
        tile_gdf = gdf[gdf.intersects(tile_bbox_lonlat)]
        if tile_gdf.empty:
            continue
        tile_gdf = tile_gdf.to_crs(crs)
        tile_bounds = array_bounds(h, w, transform)
        tile_gdf = tile_gdf[tile_gdf.intersects(_box(*tile_bounds))]
        if tile_gdf.empty:
            continue

        # Rasterize labels for the full tile
        if is_classification:
            tile_labels = rasterize_shapefile(
                tile_gdf, field_name, transform, h, w, label_encoder=le
            )
            labelled_mask_tile = tile_labels > 0
        else:
            tile_labels = rasterize_shapefile_continuous(tile_gdf, field_name, transform, h, w)
            labelled_mask_tile = ~np.isnan(tile_labels)

        # Find rows/cols where labels exist, with enough margin for a patch
        labelled_rows, labelled_cols = np.where(labelled_mask_tile)
        if len(labelled_rows) == 0:
            continue

        margin = patch_size // 2
        valid = (
            (labelled_rows >= margin)
            & (labelled_rows < h - margin)
            & (labelled_cols >= margin)
            & (labelled_cols < w - margin)
        )
        valid_rows = labelled_rows[valid]
        valid_cols = labelled_cols[valid]
        if len(valid_rows) == 0:
            continue

        # Pick random centers
        n_pick = min(patches_per_tile, len(valid_rows), max_patches - len(unet_patches))
        idx = rng.choice(len(valid_rows), size=n_pick, replace=False)

        for i in idx:
            r, c = valid_rows[i], valid_cols[i]
            r0, r1 = r - margin, r + margin
            c0, c1 = c - margin, c + margin

            emb_patch = tile_emb[r0:r1, c0:c1]
            label_patch = tile_labels[r0:r1, c0:c1]

            if emb_patch.shape != (patch_size, patch_size, tile_emb.shape[2]):
                continue
            if label_patch.shape != (patch_size, patch_size):
                continue
            n_patch_labelled = (
                (label_patch > 0).sum() if is_classification else (~np.isnan(label_patch)).sum()
            )
            if n_patch_labelled < min_labelled_px:
                continue

            # Basic slicing above returns a *view* into tile_emb -- copy() is not
            # optional here, even though nothing after this point looks like it
            # mutates emb_patch on the no-NaN path. unet_patches (below) is kept
            # for the rest of the evaluation run; without this copy, every patch
            # keeps its *entire* source tile (H*W*128*4 bytes -- several hundred
            # MB, not the ~patch_size*patch_size*128*4 bytes ~32MB the patch
            # itself needs) alive in memory for as long as unet_patches lives.
            # With patches drawn from many different tiles across a large
            # shapefile, that's the difference between tens of MB and tens of
            # GB retained -- confirmed as the proximate cause of an OOM kill on
            # a real evaluation run (dmesg: "Out of memory: Killed process
            # ... (tee-compute) ... anon-rss:2407060kB"). The NaN branch below
            # already copied (needed there to avoid mutating the shared
            # buffer), which accidentally made the leak conditional on which
            # patches happened to contain NaN pixels -- easy to miss in review.
            emb_patch = emb_patch.copy()

            # Replace NaN with 0
            nan_mask = np.isnan(emb_patch)
            if nan_mask.any():
                emb_patch[nan_mask] = 0.0

            # int32 for classification (class IDs); float32 as-is for
            # regression (real values, NaN = ignore -- casting to int32
            # would destroy both the precision and the NaN sentinel).
            unet_patches.append(
                (emb_patch, label_patch.astype(np.int32) if is_classification else label_patch)
            )

            # Subsample labelled pixels for spatial features to bound memory
            # (~300MB per full 256×256 patch at 3×3, ~800MB at 5×5). The
            # limit is the panel's "Spatial features per patch" setting.
            labelled_mask = label_patch > 0 if is_classification else ~np.isnan(label_patch)
            n_labelled = labelled_mask.sum()
            if (
                max_spatial_px
                and n_labelled > max_spatial_px
                and (needs_spatial_3x3 or needs_spatial_5x5)
            ):
                # Randomly zero out excess pixels in the mask
                rows, cols = np.where(labelled_mask)
                keep = rng.choice(len(rows), size=max_spatial_px, replace=False)
                labelled_mask = np.zeros_like(labelled_mask)
                labelled_mask[rows[keep], cols[keep]] = True

            # The "- 1" shift converts label_patch's 1-based class IDs (0 =
            # unlabelled, already excluded by labelled_mask) to 0-based
            # indices make_classifier's models expect. Regression targets
            # are real continuous values (e.g. heights), not class IDs --
            # shifting them by 1 would silently corrupt every value.
            if needs_spatial_3x3:
                sf = gather_spatial_features_2d(emb_patch, radius=1, mask=labelled_mask)
                all_spatial_3x3.append(sf)
                lbls = label_patch[labelled_mask]
                all_spatial_labels_3x3.append(lbls - 1 if is_classification else lbls)
            if needs_spatial_5x5:
                sf = gather_spatial_features_2d(emb_patch, radius=2, mask=labelled_mask)
                all_spatial_5x5.append(sf)
                lbls = label_patch[labelled_mask]
                all_spatial_labels_5x5.append(lbls - 1 if is_classification else lbls)

        if logger:
            logger.info("  %d patches so far (%d from this tile)", len(unet_patches), n_pick)

    spatial_3x3 = (
        np.concatenate(all_spatial_3x3, axis=0).astype(np.float32) if all_spatial_3x3 else None
    )
    spatial_5x5 = (
        np.concatenate(all_spatial_5x5, axis=0).astype(np.float32) if all_spatial_5x5 else None
    )
    # int32 class IDs for classification; float32 real values for regression
    # -- same reasoning as unet_patches's label dtype above. This cast used
    # to be unconditionally int32 regardless of is_classification, which
    # truncated every regression target to its integer part (e.g. a height
    # of 3.7 silently became 3) -- a second, independent bug from the
    # classification-only "-1" shift a few lines up (that one corrupted the
    # value additively, this one corrupted it by truncation; both needed
    # fixing, neither implies the other).
    _spatial_label_dtype = np.int32 if is_classification else np.float32
    spatial_labels_3x3 = (
        np.concatenate(all_spatial_labels_3x3).astype(_spatial_label_dtype)
        if all_spatial_labels_3x3
        else None
    )
    spatial_labels_5x5 = (
        np.concatenate(all_spatial_labels_5x5).astype(_spatial_label_dtype)
        if all_spatial_labels_5x5
        else None
    )

    if logger:
        s3 = f", spatial_3x3={spatial_3x3.shape}" if spatial_3x3 is not None else ""
        s5 = f", spatial_5x5={spatial_5x5.shape}" if spatial_5x5 is not None else ""
        logger.info("Tile patches: %d total%s%s", len(unet_patches), s3, s5)

    return (
        unet_patches,
        spatial_3x3,
        spatial_5x5,
        point_vectors,
        spatial_labels_3x3,
        spatial_labels_5x5,
    )


def _save_cached_result(
    field,
    year,
    gdf,
    vectors,
    labels,
    class_names,
    stats,
    sampling="equal",
    max_samples=200_000,
    seed=42,
    groups=None,
    points=None,
    task="classification",
):
    """Save evaluation result to disk cache, with each pixel's source
    polygon (``groups``) and lon/lat (``points``) when known, so
    group_by_field and spatial k-fold work on a cache hit."""
    try:
        path = _result_cache_path(field, year, _gdf_hash(gdf), sampling, max_samples, seed, task)
        extra = {}
        if groups is not None:
            extra["groups"] = np.asarray(groups)
        if points is not None:
            extra["points"] = np.asarray(points, dtype=np.float64)
        np.savez_compressed(
            path,
            vectors=vectors,
            labels=labels,
            class_names=np.array(class_names),
            stats=np.array(stats),
            **extra,
        )
    except Exception as e:
        logger.debug("Failed to save result cache: %s", e)


def _cached_tiles_need_reload(
    cached_spatial_3x3,
    cached_spatial_5x5,
    cached_unet_patches,
    cached_sample_points,
    *,
    needs_spatial_3x3,
    needs_spatial_5x5,
    needs_unet,
    has_spatial_bboxes,
):
    """Does an in-memory _tile_cache hit (same key, vectors present) still
    need a fresh reload, because this specific request needs data the cached
    entry doesn't have?

    True when the cache was populated by an earlier request that didn't need
    spatial_mlp/spatial_mlp_5x5 features, didn't need U-Net patches, or
    didn't need a spatial train/test split (so never cached sample-point
    coordinates), and *this* request does. Whoever calls this with True must
    also invalidate the cache's own key (not just its own local `vectors`
    variable) -- confirmed live as a real bug otherwise: run_large_area's
    cache-hit branch used to set `vectors = None` here without touching
    `_tile_cache["key"]`, so the later "reload from GeoTessera" block
    (guarded by `_tile_cache["key"] != cache_key`) never triggered either,
    since the key still matched. vectors stayed None all the way through and
    crashed downstream at `len(vectors)` (TypeError: object of type
    'NoneType' has no len()) on a spatial_mlp request that hit a cache entry
    from a prior non-spatial run.

    The needs_unet check below is the same bug for U-Net, confirmed live
    (Louis Driver): running any plain pixel regressor first (field/year/
    sampling unchanged, no U-Net needed) cached unet_patches=[]. Checking
    U-Net next, with the same field/year/sampling, hit this in-memory cache
    -- and since this function didn't know about needs_unet, it reported
    "no reload needed", silently reusing the empty patch list. U-Net then
    got filtered out of active_models entirely (server.py's "no labelled
    patches found" skip), producing a 0-classifier run that finished
    suspiciously fast with no error at all.
    """
    if (needs_spatial_3x3 and cached_spatial_3x3 is None) or (
        needs_spatial_5x5 and cached_spatial_5x5 is None
    ):
        return True
    if needs_unet and not cached_unet_patches:
        return True
    return bool(has_spatial_bboxes and cached_sample_points is None)


def _padded(gen):
    """Pad each NDJSON line to exceed Waitress send_bytes buffer."""
    for chunk in gen:
        if len(chunk) < FLUSH_PAD:
            yield chunk + " " * (FLUSH_PAD - len(chunk))
        else:
            yield chunk


_IGNORED_SETTING_LABELS = {
    "spatial_kfold": "Spatial k-fold",
    "group_by_field": "Group by field",
    "area_stratified_split": "Area-stratified split",
    "test_year": "a different test year",
    "test_file": "the separate test file",
}


def _stop_on_ignored_setting(gen):
    """Turn the first "<setting> ignored — ..." status (any event tagged
    ``ignored_setting``) into an error event and end the run.

    A run that can't honour a requested split setting otherwise carries on
    with a different split, reported only in a status line -- and its scores
    then look like they came from the split the user asked for. Stopping is
    the default (on_ignored_setting="error"); "warn" keeps the old
    behaviour.
    """
    try:
        for chunk in gen:
            if '"ignored_setting"' in chunk:
                ev = json.loads(chunk)
                if ev.get("ignored_setting"):
                    label = _IGNORED_SETTING_LABELS.get(
                        ev["ignored_setting"], ev["ignored_setting"]
                    )
                    yield (
                        json.dumps(
                            {
                                "event": "error",
                                "ignored_setting": ev["ignored_setting"],
                                "message": (
                                    f"Run stopped: you asked for {label}, but this run can't "
                                    f"apply it. {ev['message']} Change the setting and run "
                                    "again — TEE won't report scores from a different split "
                                    "than the one you asked for."
                                ),
                            }
                        )
                        + "\n"
                    )
                    return
            yield chunk
    finally:
        gen.close()


def _merge_shapefiles(shapefiles):
    """Concat a list of (name, gdf) tuples into one GeoDataFrame, or None."""
    if not shapefiles:
        return None
    import pandas as pd

    return gpd.GeoDataFrame(pd.concat([g for _, g in shapefiles], ignore_index=True))


def _get_merged_gdf():
    """Return merged GeoDataFrame from all uploaded (training) shapefiles."""
    global _merged_gdf
    if _merged_gdf is None:
        _merged_gdf = _merge_shapefiles(_uploaded_shapefiles)
    return _merged_gdf


def _get_test_merged_gdf():
    """Return merged GeoDataFrame from the separate held-out test shapefiles,
    or None if none uploaded. Used as a fixed test set by run_large_area --
    lets a repeat survey be evaluated for between-year transfer (Louis Driver)."""
    global _test_merged_gdf
    if _test_merged_gdf is None:
        _test_merged_gdf = _merge_shapefiles(_test_shapefiles)
    return _test_merged_gdf


# ── Local evaluation endpoints ──


@app.route("/api/evaluation/upload-shapefile", methods=["POST"])
def upload_shapefile():
    """Accept a .zip containing .shp/.dbf/.shx/.prj, append to a shapefile list.

    `role` form field: "train" (default) adds to the training ground truth;
    "test" adds to the separate held-out test set (run_large_area then uses
    it as a fixed test set and ignores any drawn train/test rectangles).
    """
    global _merged_gdf, _test_merged_gdf
    role = (request.form.get("role") or "train").lower()
    if role not in ("train", "test"):
        return jsonify({"error": f"Unknown upload role '{role}'"}), 400
    uploaded = request.files.get("file")
    if not uploaded:
        return jsonify({"error": "No file uploaded"}), 400

    if not uploaded.filename.endswith(".zip"):
        return jsonify({"error": "File must be a .zip"}), 400

    tmp_dir = tempfile.mkdtemp(prefix="tee_eval_")
    zip_path = Path(tmp_dir) / uploaded.filename
    uploaded.save(str(zip_path))

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_dir)
    except zipfile.BadZipFile:
        return jsonify({"error": "Invalid zip file"}), 400

    shp_files = list(Path(tmp_dir).rglob("*.shp"))
    if not shp_files:
        return jsonify({"error": "No .shp file found in zip"}), 400

    try:
        import pandas as pd

        gdfs = [gpd.read_file(shp) for shp in shp_files]
        gdf = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True)) if len(gdfs) > 1 else gdfs[0]
    except Exception as e:
        return jsonify({"error": f"Failed to read shapefile: {e}"}), 400

    if len(gdf) == 0:
        return jsonify({"error": "Shapefile is empty (0 features)"}), 400

    if "geometry" not in gdf.columns or gdf.geometry.is_empty.all():
        return jsonify({"error": "Shapefile has no geometry"}), 400

    # Reproject to EPSG:4326
    if gdf.crs is None:
        logger.warning("Shapefile has no CRS — assuming EPSG:4326")
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)

    if role == "test":
        _test_shapefiles.append((uploaded.filename, gdf))
        _test_merged_gdf = None
    else:
        _uploaded_shapefiles.append((uploaded.filename, gdf))
        _merged_gdf = None  # invalidate merged GDF cache
    # Note: _tile_cache is NOT invalidated here — tiles don't depend on shapefile.
    # The cache key is (field, year) which naturally misses if field changes.
    logger.info(
        "Uploaded '%s' (%s): %d features, %d fields",
        uploaded.filename,
        role,
        len(gdf),
        len([c for c in gdf.columns if c != "geometry"]),
    )

    merged = _get_test_merged_gdf() if role == "test" else _get_merged_gdf()

    # Build field info with non-null counts
    fields = []
    for col in merged.columns:
        if col == "geometry":
            continue
        total = len(merged)
        non_null = int(merged[col].notna().sum())
        unique_count = merged[col].nunique()
        samples = merged[col].dropna().head(10).tolist()
        samples = [s if isinstance(s, (str, int, float)) else str(s) for s in samples]
        # Per-class polygon counts (from full GDF, not truncated GeoJSON)
        class_counts = merged[col].dropna().value_counts().to_dict()
        class_counts = {str(k): int(v) for k, v in class_counts.items()}
        fields.append(
            {
                "name": col,
                "unique_count": int(unique_count),
                "non_null": non_null,
                "total": total,
                "samples": samples,
                "class_counts": class_counts,
            }
        )

    # Build GeoJSON for map overlay
    MAX_OVERLAY = 10_000
    if len(merged) > MAX_OVERLAY:
        geojson = json.loads(merged.iloc[:MAX_OVERLAY].to_json())
        geojson["truncated"] = len(merged)
    else:
        geojson = json.loads(merged.to_json())

    # Estimate total labelled pixels at 10m resolution (a point is one pixel)
    try:
        total_area_m2 = _label_area_m2(merged).sum()
        estimated_labelled_pixels = int(total_area_m2 / _PIXEL_AREA_M2)
    except Exception:
        estimated_labelled_pixels = 0

    return jsonify(
        {
            "role": role,
            "fields": fields,
            "geojson": geojson,
            "files": [f for f, _ in _uploaded_shapefiles],
            "test_files": [f for f, _ in _test_shapefiles],
            "estimated_labelled_pixels": estimated_labelled_pixels,
        }
    )


@app.route("/api/evaluation/list-shapefiles", methods=["GET"])
def list_shapefiles():
    """Names + feature counts of the shapefiles currently loaded, split by
    role: `files` = training ground truth, `test_files` = the optional
    separate held-out test set. Uploads accumulate (multi-shapefile merge);
    the viewer shows both lists on entering Validation."""
    return jsonify(
        {
            "files": [{"name": n, "features": int(len(g))} for n, g in _uploaded_shapefiles],
            "test_files": [{"name": n, "features": int(len(g))} for n, g in _test_shapefiles],
        }
    )


@app.route("/api/evaluation/clear-shapefiles", methods=["POST"])
def clear_shapefiles():
    """Clear uploaded shapefiles. `role` in the JSON body: "train", "test",
    or "all" (default) to clear both."""
    global _merged_gdf, _test_merged_gdf
    role = ((request.get_json(silent=True) or {}).get("role") or "all").lower()
    if role in ("all", "train"):
        _uploaded_shapefiles.clear()
        _merged_gdf = None
    if role in ("all", "test"):
        _test_shapefiles.clear()
        _test_merged_gdf = None
    return jsonify({"ok": True, "role": role})


@app.route("/api/evaluation/cancel", methods=["POST"])
def cancel_evaluation():
    """Cancel the running evaluation."""
    global _cancel_flag
    if _cancel_flag is not None:
        _cancel_flag.set()
        logger.info("Evaluation cancelled by user")
        return jsonify({"ok": True, "message": "Cancellation requested"})
    return jsonify({"ok": False, "message": "No evaluation running"})


@app.route("/api/evaluation/finish-classifier", methods=["POST"])
def finish_classifier():
    """Mark a classifier as finished for early stop."""
    try:
        body = request.get_json()
    except Exception:
        return jsonify({"error": "Invalid JSON"}), 400
    name = body.get("classifier")
    if not name:
        return jsonify({"error": "classifier is required"}), 400
    _finish_classifiers.add(name)
    logger.info("Classifier '%s' marked for early finish", name)
    return jsonify({"ok": True})


@app.route("/api/evaluation/run-large-area", methods=["POST"])
def run_large_area():
    """Run evaluation: GeoTessera tile loading + learning curve.

    Supports all classifiers including spatial MLP and U-Net (per-tile).
    """
    try:
        body = request.get_json()
    except Exception:
        return jsonify({"error": "Invalid JSON"}), 400

    field_name = body.get("field")
    # "year" is accepted as an alias for train_year so any stray old
    # client/config keeps working. test_year defaults to train_year, i.e.
    # zero behavior change for anyone who doesn't set it.
    train_year = body.get("train_year", body.get("year", 2024))
    test_year = body.get("test_year", train_year)
    classifiers = body.get("classifiers", ["nn", "rf"])
    classifier_params = body.get("classifier_params", {})
    max_train = body.get("max_training_samples")
    if max_train is not None:
        max_train = int(max_train)
    sampling = body.get("sampling", "sqrt")  # equal, proportional, sqrt
    max_patches = int(body.get("max_patches", 500))
    # Spatial MLP limits, both shown and settable in the Validation panel.
    # max_spatial_train_samples: training points are subsampled to this many
    # before the 4x flip augmentation (memory/time); None = no limit.
    # max_spatial_px_per_patch: labelled pixels per patch used as Spatial
    # MLP points; None = all.
    spatial_train_cap = _optional_limit(body, "max_spatial_train_samples", DEFAULT_AUGMENT_CAP)
    spatial_px_per_patch = _optional_limit(body, "max_spatial_px_per_patch", 5000)
    train_bboxes = body.get("train_bboxes", [])
    test_bboxes = body.get("test_bboxes", [])
    # "learning_curve" (default) or "kfold". k-fold cross-validates over all
    # labelled pixels (no train/test bboxes, no learning curve, pixel models
    # only) -- run_kfold_cv, previously CLI-only.
    eval_mode = body.get("eval_mode", "learning_curve")
    kfold_k = max(2, min(20, int(body.get("kfold_k", 5))))
    # Opt-in: hold out whole fields (source shapefile polygons), not
    # individual pixels, so no field's pixels ever land on both sides of a
    # train/test split -- see run_learning_curve/run_kfold_cv's `groups`
    # docstring. Off by default: it changes every reported score (usually
    # downward -- confirmed 0.11-0.14 macro F1 of pure optimism on real
    # data, Louis Driver's investigation, 2026-09-16) and needs an explicit
    # decision from the user, not a silent behaviour change for existing
    # evaluations. Ignored for regression in learning-curve mode (see that
    # function's groups docstring) and unavailable whenever the disk result
    # cache is hit (it predates storing group ids -- see that cache path's
    # comment) or a fixed test set is already in play (spatial/year/file
    # split takes precedence).
    group_by_field = bool(body.get("group_by_field", False))
    # Opt-in: split k-fold cross-validation by *geography* rather than
    # shuffling points at random. Ordinary k-fold here (see run_kfold_cv)
    # partitions points with no notion of location at all -- two points
    # from neighbouring fields, or even the same field, can land on
    # opposite sides of a fold, the same spatial-autocorrelation optimism a
    # plain random split has. The learning curve already has a real
    # geographic split (Spatial Train/Test Split, train_bboxes/test_bboxes
    # below) -- k-fold had no equivalent at all until this. Implemented via
    # _spatial_block_groups() (quantile grid over each point's lon/lat) fed
    # into run_kfold_cv's existing `groups` param (StratifiedGroupKFold/
    # GroupKFold -- the same mechanism group_by_field already uses, just
    # grouped by geography instead of by source polygon). k-fold-only (the
    # learning curve already has its own geographic split) and off by
    # default for the same reason group_by_field is: it changes every
    # reported k-fold score. Takes precedence over group_by_field if both
    # are set, since only one grouping can drive a single split.
    spatial_kfold = bool(body.get("spatial_kfold", False))
    # Opt-in: reproduce the TESSERA paper's own Austrian-crop split exactly,
    # instead of TEE's usual pixel/group-holdout splits -- Frank Feng
    # (paper co-author) described it as "a field-level, area-stratified
    # split: 30% of each class's area -> train; rest 1/7 val, 6/7 test, not
    # a random-pixel split" (2026-09-28 email). Field-level like
    # group_by_field (a whole shapefile polygon never lands on both sides),
    # but the allocation is a fixed per-class *area quota* rather than a
    # k-fold-style random group holdout -- the two are genuinely different
    # rules, not two implementations of the same idea (confirmed: testing
    # group_by_field alone made scores worse, not better; this is the other
    # half of his methodology, tested separately). The 10% val share carved
    # out here is unused by run_learning_curve (no top-level validation
    # concept -- deep_mlp still does its own internal held-out split for
    # checkpoint selection, from whatever training pct it's handed) --
    # dropped rather than folded into train or test, so the train (30%) and
    # test (60%) pools stay honest matches to his own ratios instead of
    # silently drifting to 40/60 or 30/70. Classification only (an "area
    # quota per class" has no meaning for a continuous regression target)
    # and learning-curve only (k-fold makes its own folds). Takes
    # precedence over group_by_field/spatial_kfold when more than one is
    # requested, same reasoning as the drawn spatial split/year split/test
    # file already do: only one fixed test set can drive a single run.
    area_stratified_split = bool(body.get("area_stratified_split", False))
    # What to do when a split setting the user asked for can't be honoured
    # (every "<setting> ignored — ..." status, tagged with ignored_setting):
    # "error" (default since 1.19.0) stops the run with an error event;
    # "warn" is the pre-1.19 behaviour -- a status message, and the run
    # carries on with whatever split it could do. Louis Driver, 2026-12-01:
    # a spatial k-fold that silently fell back to random folds was only
    # visible as a transient status line, so a paper's reported methodology
    # could not be trusted to match what TEE actually ran.
    on_ignored_setting = body.get("on_ignored_setting", "error")
    if on_ignored_setting not in ("error", "warn"):
        return jsonify(
            {"error": f"on_ignored_setting must be 'error' or 'warn', not {on_ignored_setting!r}"}
        ), 400
    # Echoed on the start event (and so into TEE's exported results) next to
    # the flags for the split actually applied, so the two can be compared.
    settings_requested = {
        "eval_mode": eval_mode,
        "group_by_field": group_by_field,
        "spatial_kfold": spatial_kfold,
        "area_stratified_split": area_stratified_split,
        "train_year": body.get("train_year"),
        "test_year": body.get("test_year"),
        "train_bboxes": bool(body.get("train_bboxes")),
        "test_bboxes": bool(body.get("test_bboxes")),
        "test_file": _get_test_merged_gdf() is not None,
        "task": body.get("task", "auto"),
        "on_ignored_setting": on_ignored_setting,
    }
    # One seed for the whole run: sample-point selection, tile-fetch order,
    # learning-curve resampling / k-fold splits, and every estimator's own
    # random_state (RF/XGBoost/MLP, U-Net). Settable from the UI / CLI.
    seed = int(body.get("seed", 42))

    if not field_name:
        return jsonify({"error": "field is required"}), 400

    gdf = _get_merged_gdf()
    if gdf is None:
        return jsonify({"error": "No shapefile uploaded. Upload first."}), 400

    if field_name not in gdf.columns:
        return jsonify({"error": f"Field '{field_name}' not found in shapefile"}), 400

    # Optional separate held-out test file. When present it is the fixed test
    # set (sampled at test_year) and the drawn train/test rectangles are
    # ignored -- lets a repeat survey be tested for between-year transfer
    # with real surface change in the data (Louis Driver). k-fold makes its
    # own folds, so a test file doesn't apply there.
    test_field_name = body.get("test_field") or field_name
    test_gdf = _get_test_merged_gdf()
    has_test_file = test_gdf is not None and eval_mode != "kfold"
    if has_test_file:
        if test_field_name not in test_gdf.columns:
            return jsonify(
                {"error": f"Field '{test_field_name}' not found in the test shapefile"}
            ), 400
        train_bboxes = []
        test_bboxes = []

    # Auto-detect task type
    from tessera_eval.evaluate import detect_field_type

    task = body.get("task")
    if task is None or task == "auto":
        task = detect_field_type(gdf, field_name)

    is_classification = task == "classification"
    # Expand hyperparameter variants: if classifier_params[name] is a list,
    # each element becomes a separate variant (e.g., "mlp_v1", "mlp_v2").
    import re as _re

    def _expand_variants(names, params):
        """Expand classifier list for multi-variant hyperparameter sweeps.

        If params[name] is a list, each element becomes a named variant
        (name_v1, name_v2, ...). Single-object params are unchanged.
        """
        expanded_names = []
        expanded_params = {}
        for name in names:
            p = params.get(name, {})
            if isinstance(p, list):
                for i, variant_p in enumerate(p):
                    variant_name = f"{name}_v{i + 1}"
                    expanded_names.append(variant_name)
                    expanded_params[variant_name] = variant_p
            else:
                expanded_names.append(name)
                expanded_params[name] = p
        return expanded_names, expanded_params

    if is_classification:
        model_names, model_params = _expand_variants(classifiers, classifier_params)
    else:
        regressors = body.get("regressors", [])
        regressor_params = body.get("regressor_params", {})
        if regressors:
            model_names, model_params = _expand_variants(regressors, regressor_params)
        else:
            reg_names = [_CLF_TO_REG.get(c, c) for c in classifiers]
            reg_params = {_CLF_TO_REG.get(c, c): v for c, v in classifier_params.items()}
            model_names, model_params = _expand_variants(reg_names, reg_params)

    def _base_name(name):
        return _re.sub(r"_v\d+$", "", name)

    # k-fold CV cross-validates over point features directly. Pixel models
    # use the embedding matrix; Spatial MLP models use their own
    # neighbourhood-feature points (see run_kfold_cv). U-Net trains on image
    # patches, not points, so it has no k-fold path -- drop it now, before
    # its (expensive) patch extraction is set up. The stream reports what
    # was dropped once it starts.
    # Classification-only models (deep_mlp) can't run a regression task --
    # drop them before anything is set up for them. Reported once the
    # stream starts, like kfold_dropped below.
    regression_dropped = []
    if not is_classification:
        regression_dropped = [n for n in model_names if _base_name(n) in _CLASSIFICATION_ONLY]
        model_names = [n for n in model_names if n not in regression_dropped]
        if not model_names:
            return jsonify(
                {"error": _CLASSIFICATION_ONLY_MSG + " Tick at least one other model."}
            ), 400

    kfold_dropped = []
    if eval_mode == "kfold":
        _keep = [n for n in model_names if _base_name(n) != "unet"]
        kfold_dropped = [n for n in model_names if n not in _keep]
        model_names = _keep

    # A fixed test set (spatial bboxes, or a different test year) has no
    # neighbourhood features, so spatial models are skipped for such runs
    # and their (expensive) feature extraction is not worth doing. k-fold
    # ignores bboxes / test year / test file entirely and makes its own
    # folds, so none of that counts as a fixed test set for a k-fold run
    # (spatial features are still extracted for Spatial MLP).
    has_fixed_test_set = eval_mode != "kfold" and (
        bool(train_bboxes or test_bboxes)
        or test_year != train_year
        or has_test_file
        or area_stratified_split
    )

    # Determine which spatial features are needed (check base names)
    needs_spatial_3x3 = (
        any(_base_name(n) == "spatial_mlp" for n in model_names) and not has_fixed_test_set
    )
    needs_spatial_5x5 = (
        any(_base_name(n) == "spatial_mlp_5x5" for n in model_names) and not has_fixed_test_set
    )
    needs_unet = any(_base_name(n) == "unet" for n in model_names)

    def stream():
        import threading

        global _cancel_flag
        _cancel_flag = threading.Event()

        from sklearn.preprocessing import LabelEncoder

        from tessera_eval.evaluate import run_learning_curve

        _finish_classifiers.clear()

        def _cancelled():
            return _cancel_flag is not None and _cancel_flag.is_set()

        # Clean up old models
        for old_path in _trained_models.values():
            try:
                Path(old_path).unlink(missing_ok=True)
            except OSError:
                pass
        _trained_models.clear()

        t0 = time.time()

        # Check in-memory cache first, then disk cache
        # The sample budget and seed are part of the key -- see _result_cache_path.
        # So are the shapefile's content, the dataset and the task: without
        # them, loading a different shapefile (same field name) without
        # restarting reused the previous shapefile's sample.
        sample_budget = max_train if max_train else 200_000
        cache_task = "classification" if is_classification else "regression"
        cache_key = (
            field_name,
            train_year,
            test_year,
            sampling,
            sample_budget,
            seed,
            cache_task,
            _dataset_tag(),
            _gdf_hash(gdf),
        )
        vectors = labels = class_names = stats = None
        groups = None
        # group_by_field needs each pixel's source polygon; a cache without
        # them must be re-extracted, not reused (that silently ran ungrouped).
        needs_groups = group_by_field and is_classification
        # Spatial k-fold needs each pixel's coordinates, from this same sample.
        needs_points = spatial_kfold and eval_mode == "kfold"
        spatial_3x3 = spatial_5x5 = unet_patches = None
        spatial_labels_3x3 = spatial_labels_5x5 = None
        all_sample_points = None  # (lon, lat) coordinates of all sample points
        all_valid_mask = None  # boolean mask: True for points with valid embeddings

        # Also true when train/test years differ: that path needs the same
        # sample-point coordinates (to re-fetch the test role at test_year)
        # that spatial bbox splitting needs, so it must force the same
        # reload-if-missing / skip-disk-cache-shortcut behavior below.
        has_spatial_bboxes = has_fixed_test_set
        if _tile_cache["key"] == cache_key and _tile_cache["vectors"] is not None:
            vectors = _tile_cache["vectors"]
            labels = _tile_cache["labels"]
            groups = _tile_cache.get("groups")
            class_names = _tile_cache["class_names"]
            stats = _tile_cache["stats"]
            spatial_3x3 = _tile_cache.get("spatial_3x3")
            spatial_5x5 = _tile_cache.get("spatial_5x5")
            unet_patches = _tile_cache.get("unet_patches", [])
            all_sample_points = _tile_cache.get("sample_points")
            all_valid_mask = _tile_cache.get("valid_mask")
            logger.info(
                "In-memory cache hit for %s/%s (%d pixels)", field_name, train_year, len(labels)
            )
            # Keep the cached task type in step with the vectors being
            # reused (a run cut short before this generator's final event
            # may have left it stale or unset).
            _tile_cache["_is_classification"] = is_classification
            _tile_cache["_seed"] = seed

            # See _cached_tiles_need_reload's docstring: setting vectors =
            # None alone (without also invalidating _tile_cache["key"]) used
            # to leave vectors None all the way through and crash downstream
            # at `len(vectors)` -- confirmed live on a spatial_mlp request
            # that hit a cache entry from a prior non-spatial run.
            if _cached_tiles_need_reload(
                spatial_3x3,
                spatial_5x5,
                unet_patches,
                all_sample_points,
                needs_spatial_3x3=needs_spatial_3x3,
                needs_spatial_5x5=needs_spatial_5x5,
                needs_unet=needs_unet,
                has_spatial_bboxes=has_spatial_bboxes,
            ):
                if (needs_spatial_3x3 and spatial_3x3 is None) or (
                    needs_spatial_5x5 and spatial_5x5 is None
                ):
                    logger.info("Spatial features needed but not cached — reloading tiles")
                elif needs_unet and not unet_patches:
                    logger.info("U-Net needed but no patches cached — reloading tiles")
                else:
                    logger.info("Spatial split needs point coordinates — reloading tiles")
                vectors = None  # force reload
                _tile_cache["key"] = None
            elif needs_points and all_sample_points is None:
                logger.info("Spatial k-fold needs point coordinates not in the cache — reloading")
                vectors = None
                _tile_cache["key"] = None
            elif needs_groups and groups is None:
                # A cache filled without polygon IDs (see the disk path
                # below) can't honour group_by_field: re-extract rather
                # than silently fall back to an ungrouped, optimistic split.
                logger.info("Group by field needs polygon IDs not in the cache — reloading")
                vectors = None
                _tile_cache["key"] = None

        if vectors is None:
            # Check disk result cache (much smaller than raw tiles)
            cached_result = _load_cached_result(
                field_name, train_year, gdf, sampling, sample_budget, seed, cache_task
            )
            if (
                cached_result
                and not needs_spatial_3x3
                and not needs_spatial_5x5
                and not needs_unet
                and not has_spatial_bboxes
                and not (needs_groups and cached_result[4] is None)
                and not (needs_points and cached_result[5] is None)
            ):
                vectors, labels, class_names, stats, groups, cached_points = cached_result
                # Coordinates of exactly these pixels (already filtered to
                # valid embeddings when saved), so no mask applies.
                all_sample_points = cached_points
                all_valid_mask = None
                logger.info(
                    "Disk result cache hit for %s/%s (%d pixels)",
                    field_name,
                    train_year,
                    len(labels),
                )

        if vectors is not None:
            yield (
                json.dumps(
                    {
                        "event": "download_progress",
                        "tile": stats.get("tile_count", 0),
                        "total": stats.get("tile_count", 0),
                        "cached": True,
                    }
                )
                + "\n"
            )
            # Update in-memory cache so we skip the GeoTessera fetch below
            _tile_cache.update(
                {
                    "key": cache_key,
                    "vectors": vectors,
                    "labels": labels,
                    # The on-disk result cache (_result_cache_path) predates
                    # group IDs and doesn't store them -- a hit here has no
                    # groups to offer, so explicitly clear the slot rather
                    # than leaving a previous run's (mismatched) groups
                    # array in place. (Caches written since 1.18.1 carry
                    # them; an older cache is skipped above when
                    # group_by_field needs them.)
                    "groups": groups,
                    "class_names": class_names,
                    "stats": stats,
                    "spatial_3x3": None,
                    "spatial_5x5": None,
                    "unet_patches": [],
                    # Replace, never keep, the previous sample's coordinates:
                    # leaving them made spatial k-fold report "point
                    # coordinates don't match" (Moustafa, 2026-11-16).
                    "sample_points": all_sample_points,
                    "valid_mask": all_valid_mask,
                    # Commit the task type alongside the vectors it applies
                    # to -- see the identical key in the fetch path below.
                    "_is_classification": is_classification,
                    "_seed": seed,
                }
            )

        if _tile_cache["key"] != cache_key:
            # Emit early so the browser knows we're working
            yield (
                json.dumps(
                    {
                        "event": "field_start",
                        "field": field_name,
                        "type": task,
                        "status": "Loading GeoTessera tile index...",
                    }
                )
                + "\n"
            )

            # Reuse cached GeoTessera instance (avoids 10-30s registry init per run)
            global _geotessera_instance
            logger.info("Initializing GeoTessera...")
            yield json.dumps({"event": "status", "message": "Initializing GeoTessera..."}) + "\n"
            if _geotessera_instance is None:
                try:
                    _geotessera_instance = make_client(cache_dir=_get_cache_dir() / "zarr")
                except Exception as e:
                    # Unguarded before this fix: a network failure here (e.g. no route to
                    # the Tessera embeddings store) raised out of the generator and killed
                    # the SSE stream mid-response, surfacing to the browser as an opaque
                    # "failed to fetch" instead of a readable error.
                    logger.warning("GeoTessera initialization failed: %s", e)
                    yield (
                        json.dumps(
                            {
                                "event": "error",
                                "message": (
                                    "Could not initialize GeoTessera -- check that this "
                                    f"machine has network access to the Tessera embeddings "
                                    f"store: {e}"
                                ),
                            }
                        )
                        + "\n"
                    )
                    return
            gt = _geotessera_instance

            try:
                MAX_SAMPLE_PIXELS = sample_budget

                # LabelEncoder/class_names/n_classes are classification-only:
                # regression targets are continuous, so there's no fixed
                # class vocabulary to fit. Confirmed live (Louis Driver):
                # this used to run unconditionally, silently LabelEncoding a
                # continuous field (e.g. tree height) into arbitrary
                # rank-order integers (0, 1, 2, ...) that then became the
                # actual training targets all the way through -- regressors
                # were fitting real-looking-but-meaningless R2/RMSE/MAE
                # against those ranks, not real height values. It also drove
                # the per-class point-budget/floor logic below, which is
                # exactly why a 420,000-row, 25-unique-height shapefile
                # generated ~25x more sample points than requested (each of
                # the 25 LabelEncoder "classes" independently hit the "at
                # least 1 point per polygon" floor).
                if is_classification:
                    le = LabelEncoder()
                    le.fit(gdf[field_name].dropna().unique())
                    class_names = le.classes_.tolist()
                    n_classes = len(class_names)
                else:
                    # le=None is a real, already-supported case in
                    # _extract_tile_patches -> rasterize_shapefile (falls
                    # back to its own per-tile LabelEncoder) -- needed here
                    # since _extract_tile_patches is called unconditionally
                    # below whenever spatial features are requested
                    # (spatial_mlp/unet), regression included, and `le`
                    # would otherwise be undefined for that call. n_classes
                    # is accepted but unused inside _extract_tile_patches;
                    # 0 is fine.
                    le = None
                    class_names = []
                    n_classes = 0

                # Generate random sample points within shapefile polygons
                if is_classification:
                    logger.info("Generating sample points across %d classes...", n_classes)
                    yield (
                        json.dumps(
                            {
                                "event": "status",
                                "message": f"Generating sample points across {n_classes} classes...",
                            }
                        )
                        + "\n"
                    )
                else:
                    logger.info("Generating sample points...")
                    yield (
                        json.dumps({"event": "status", "message": "Generating sample points..."})
                        + "\n"
                    )

                valid_gdf = gdf.dropna(subset=[field_name]).copy()

                sample_points = []
                sample_labels = []
                # Source-polygon index per sampled point, aligned 1:1 with
                # sample_points/sample_labels -- the "field" a pixel-level
                # group-holdout split (run_learning_curve/run_kfold_cv's
                # `groups` param, opt-in via group_by_field below) needs to
                # keep a whole field on one side of train/test. Built
                # unconditionally here (cheap -- _sample_points_within_budget
                # already computes it, it was just discarded before) so
                # toggling the option on doesn't need a second sampling pass.
                sample_groups = []

                if is_classification:
                    label_ids = le.transform(valid_gdf[field_name])
                    valid_gdf["_label_id"] = label_ids

                    # Sampling strategy: equal, proportional, or sqrt-proportional
                    MIN_PER_CLASS = 50
                    # Per-polygon area (projected to a local UTM zone -- WGS84
                    # degrees don't give a usable area) is needed both for
                    # proportional/sqrt sampling weights below AND for
                    # area_stratified_split's per-field train/val/test quota
                    # (computed later, once `groups` exists) -- compute it
                    # once here whenever either is in play, so
                    # area_stratified_split doesn't force sampling into
                    # proportional/sqrt just to get `_area` populated.
                    if sampling in ("proportional", "sqrt") or area_stratified_split:
                        valid_gdf["_area"] = _label_area_m2(valid_gdf).values
                    if sampling in ("proportional", "sqrt"):
                        import math

                        class_areas = valid_gdf.groupby("_label_id")["_area"].sum()
                        if sampling == "sqrt":
                            weights = {c: math.sqrt(a) for c, a in class_areas.items()}
                        else:
                            weights = dict(class_areas)
                        total_weight = sum(weights.values())
                        raw_alloc = {
                            c: max(MIN_PER_CLASS, int(MAX_SAMPLE_PIXELS * w / total_weight))
                            for c, w in weights.items()
                        }
                        # Scale down if total exceeds budget
                        alloc_total = sum(raw_alloc.values())
                        if alloc_total > MAX_SAMPLE_PIXELS:
                            scale = MAX_SAMPLE_PIXELS / alloc_total
                            raw_alloc = {
                                c: max(MIN_PER_CLASS, int(n * scale)) for c, n in raw_alloc.items()
                            }
                    else:
                        # Equal per class
                        equal_n = MAX_SAMPLE_PIXELS // n_classes
                        raw_alloc = {c: equal_n for c in range(n_classes)}

                    sampling_rng = np.random.RandomState(seed)
                    for cls_idx in range(n_classes):
                        cls_gdf = valid_gdf[valid_gdf["_label_id"] == cls_idx]
                        if cls_gdf.empty:
                            continue
                        per_class = raw_alloc.get(cls_idx, MIN_PER_CLASS)
                        try:
                            coords, row_idx = _sample_points_within_budget(
                                cls_gdf, per_class, sampling_rng
                            )
                            if len(coords) > 0:
                                sample_points.extend(coords.tolist())
                                sample_labels.extend([cls_idx] * len(coords))
                                sample_groups.extend(row_idx.tolist())
                        except Exception as e:
                            logger.warning("sample_points failed for class %d: %s", cls_idx, e)
                else:
                    # Regression: no classes, so no per-class weighting/floor
                    # either -- the "sampling" strategy param (equal/
                    # proportional/sqrt) only makes sense as a *class*
                    # weighting choice, so it's not applicable here; ignored
                    # for regression rather than repurposed into something
                    # that doesn't map cleanly. One combined budget across
                    # every labelled row instead.
                    sampling_rng = np.random.RandomState(seed)
                    try:
                        coords, row_idx = _sample_points_within_budget(
                            valid_gdf, MAX_SAMPLE_PIXELS, sampling_rng
                        )
                        if len(coords) > 0:
                            # Look up each point's *real* field value via its
                            # source row, not a LabelEncoder rank.
                            values = valid_gdf.loc[row_idx, field_name].to_numpy(dtype=np.float64)
                            sample_points.extend(coords.tolist())
                            sample_labels.extend(values.tolist())
                            sample_groups.extend(row_idx.tolist())
                    except Exception as e:
                        logger.warning("sample_points failed for regression: %s", e)

                n_points = len(sample_points)
                if n_points == 0:
                    yield (
                        json.dumps(
                            {
                                "event": "error",
                                "message": "No sample points generated from the shapefile",
                            }
                        )
                        + "\n"
                    )
                    return

                logger.info("Generated %d sample points across %d classes", n_points, n_classes)
                yield (
                    json.dumps(
                        {
                            "event": "status",
                            "message": f"Generated {n_points:,} sample points across {n_classes} classes",
                        }
                    )
                    + "\n"
                )

                if _cancelled():
                    yield json.dumps({"event": "error", "message": "Cancelled"}) + "\n"
                    return

                import queue
                import threading

                progress_q = queue.Queue()
                spatial_3x3 = None
                spatial_5x5 = None
                spatial_labels_3x3 = None
                spatial_labels_5x5 = None
                unet_patches = []

                if needs_spatial_3x3 or needs_spatial_5x5 or needs_unet:
                    # Single tile pass: fetch tiles once, extract both point samples AND patches
                    logger.info("Loading embeddings for %d points + patches...", n_points)
                    yield (
                        json.dumps(
                            {
                                "event": "status",
                                "message": f"Loading embeddings for {n_points:,} points + patches...",
                            }
                        )
                        + "\n"
                    )

                    def _tile_progress(current, total):
                        progress_q.put(("tile", current, total))

                    tile_result = [None, None]

                    def _fetch_all():
                        try:
                            tile_result[0] = _extract_tile_patches(
                                gt,
                                gdf,
                                field_name,
                                train_year,
                                le,
                                n_classes,
                                max_patches=max_patches,
                                max_spatial_px=spatial_px_per_patch,
                                min_labelled_px=1 if _is_point_ground_truth(gdf) else 10,
                                needs_spatial_3x3=needs_spatial_3x3,
                                needs_spatial_5x5=needs_spatial_5x5,
                                sample_points_lonlat=sample_points,
                                logger=logger,
                                progress_cb=_tile_progress,
                                cancel_flag=_cancel_flag,
                                is_classification=is_classification,
                                seed=seed,
                            )
                        except Exception as e:
                            tile_result[1] = e
                        finally:
                            progress_q.put(None)

                    t = threading.Thread(target=_fetch_all, daemon=True)
                    t.start()

                    while True:
                        if _cancelled():
                            logger.info("Cancelled during tile fetch")
                            yield json.dumps({"event": "error", "message": "Cancelled"}) + "\n"
                            return
                        try:
                            item = progress_q.get(timeout=5)
                        except queue.Empty:
                            yield json.dumps({"event": "heartbeat"}) + "\n"
                            continue
                        if item is None:
                            break
                        if item[0] == "tile":
                            _, cur, tot = item
                            pct = int(100 * cur / tot) if tot else 0
                            msg = f"Loading tile {cur}/{tot} ({pct}%)"
                            logger.info(msg)
                            yield (
                                json.dumps({"event": "progress", "pct": pct, "message": msg}) + "\n"
                            )

                    t.join()
                    if tile_result[1] is not None:
                        yield (
                            json.dumps(
                                {
                                    "event": "error",
                                    "message": f"Tile fetch failed: {tile_result[1]}",
                                }
                            )
                            + "\n"
                        )
                        return

                    (
                        unet_patches,
                        spatial_3x3,
                        spatial_5x5,
                        vectors,
                        spatial_labels_3x3,
                        spatial_labels_5x5,
                    ) = tile_result[0]
                    if vectors is not None:
                        n_valid = (~np.isnan(vectors).any(axis=1)).sum()
                        logger.info("Point vectors from tiles: %d/%d valid", n_valid, len(vectors))
                    else:
                        logger.warning("No point vectors returned from tile extraction")
                else:
                    # Pixel-only: use sample_embeddings_at_points (faster, no tile loading)
                    logger.info("Fetching embeddings for %d points...", n_points)
                    yield (
                        json.dumps(
                            {
                                "event": "status",
                                "message": f"Fetching embeddings for {n_points:,} points...",
                            }
                        )
                        + "\n"
                    )

                    result_holder = [None, None]

                    def _fetch():
                        try:

                            def _cb(current, total, status):
                                progress_q.put(("tile", current, total))

                            vecs = gt.sample_embeddings_at_points(
                                sample_points, year=train_year, progress_callback=_cb
                            )
                            result_holder[0] = vecs
                        except Exception as e:
                            result_holder[1] = e
                        finally:
                            progress_q.put(None)

                    t = threading.Thread(target=_fetch, daemon=True)
                    t.start()

                    last_reported = -1
                    while True:
                        if _cancelled():
                            logger.info("Cancelled during pixel fetch")
                            yield json.dumps({"event": "error", "message": "Cancelled"}) + "\n"
                            return
                        try:
                            item = progress_q.get(timeout=5)
                        except queue.Empty:
                            yield json.dumps({"event": "heartbeat"}) + "\n"
                            continue
                        if item is None:
                            break
                        if item[0] == "tile":
                            _, current, total = item
                            if current == last_reported:
                                continue
                            last_reported = current
                            pct = int(100 * current / total) if total else 0
                            msg = f"Fetching embeddings: {current}/{total} tiles ({pct}%)"
                            logger.info(msg)
                            yield (
                                json.dumps({"event": "progress", "pct": pct, "message": msg}) + "\n"
                            )

                    t.join()
                    if result_holder[1] is not None:
                        yield (
                            json.dumps(
                                {
                                    "event": "error",
                                    "message": f"GeoTessera sampling failed: {result_holder[1]}",
                                }
                            )
                            + "\n"
                        )
                        return
                    vectors = result_holder[0]

                logger.info("Processing embeddings...")
                yield json.dumps({"event": "status", "message": "Processing embeddings..."}) + "\n"

                labels = np.array(
                    sample_labels, dtype=np.int32 if is_classification else np.float32
                )
                groups = np.array(sample_groups)

                # Remove NaN rows (points outside tile coverage)
                valid_mask = ~np.isnan(vectors).any(axis=1)
                if valid_mask.sum() < len(vectors):
                    n_removed = len(vectors) - valid_mask.sum()
                    n_remaining = valid_mask.sum()
                    logger.info(
                        "Removed %d points outside coverage (%d remaining)", n_removed, n_remaining
                    )
                    yield (
                        json.dumps(
                            {
                                "event": "status",
                                "message": f"Removed {n_removed:,} points outside coverage ({n_remaining:,} remaining)",
                            }
                        )
                        + "\n"
                    )
                    vectors = vectors[valid_mask].astype(np.float32)
                    labels = labels[valid_mask]
                    groups = groups[valid_mask]
                else:
                    vectors = vectors.astype(np.float32)

                if len(vectors) == 0:
                    yield (
                        json.dumps(
                            {
                                "event": "error",
                                "message": "No valid embeddings found at sample points",
                            }
                        )
                        + "\n"
                    )
                    return

                # Count tiles used
                bounds = gdf.total_bounds
                bbox = (bounds[0], bounds[1], bounds[2], bounds[3])
                tiles = gt.registry.load_blocks_for_region(bbox, train_year)
                total_tiles = len(tiles)

                stats = {
                    "tile_count": total_tiles,
                    "tiles_with_data": total_tiles,
                    "total_pixels": len(labels),
                    "n_classes": n_classes,
                }

                # Cache in memory and on disk
                _tile_cache.update(
                    {
                        "key": cache_key,
                        "vectors": vectors,
                        "labels": labels,
                        "groups": groups,
                        "class_names": class_names,
                        "stats": stats,
                        "spatial_3x3": None,
                        "spatial_5x5": None,
                        "unet_patches": [],
                        "sample_points": sample_points,
                        "valid_mask": valid_mask,
                        # Commit the task type alongside the vectors it
                        # applies to, so create_map()/train_models() can
                        # trust it even when this stream is cut short before
                        # its final event (client disconnect, cancel). The
                        # sole previous write was at the very end of this
                        # generator -- an interrupted regression run then
                        # left _is_classification unset and the map silently
                        # ran as classification. See
                        # test_map_task_type_persisted_early.
                        "_is_classification": is_classification,
                        "_seed": seed,
                    }
                )
                _save_cached_result(
                    field_name,
                    train_year,
                    gdf,
                    vectors,
                    labels,
                    class_names,
                    stats,
                    sampling,
                    sample_budget,
                    seed,
                    groups=groups,
                    task=cache_task,
                    points=(
                        np.asarray(sample_points)[valid_mask]
                        if valid_mask.sum() < len(sample_points)
                        else np.asarray(sample_points)
                    ),
                )

                all_sample_points = sample_points
                all_valid_mask = valid_mask

                logger.info(
                    "Point sampling complete: %d pixels, %.1fMB", len(labels), vectors.nbytes / 1e6
                )

            except Exception as e:
                yield json.dumps({"event": "error", "message": str(e)}) + "\n"
                return
        else:
            spatial_3x3 = _tile_cache.get("spatial_3x3")
            spatial_5x5 = _tile_cache.get("spatial_5x5")
            unet_patches = _tile_cache.get("unet_patches", [])

        total_labelled = len(vectors)

        # ── Spatial split: partition points into train/test pools ──
        spatial_train_vectors = spatial_test_vectors = None
        spatial_train_labels = spatial_test_labels = None
        has_spatial_split = bool(train_bboxes or test_bboxes)

        if has_spatial_split:

            def _point_in_bboxes(lon, lat, bboxes):
                """Check if (lon, lat) falls inside any bbox [south, west, north, east]."""
                for south, west, north, east in bboxes:
                    if west <= lon <= east and south <= lat <= north:
                        return True
                return False

            if all_sample_points is None:
                yield (
                    json.dumps(
                        {
                            "event": "error",
                            "message": "Spatial split requires sample point coordinates (not available from cache)",
                        }
                    )
                    + "\n"
                )
                return

            # Apply valid_mask to match the filtered vectors/labels
            sp = np.array(all_sample_points)
            if all_valid_mask is not None and all_valid_mask.sum() < len(sp):
                sp = sp[all_valid_mask]

            train_mask = np.zeros(len(sp), dtype=bool)
            test_mask_sp = np.zeros(len(sp), dtype=bool)
            for i in range(len(sp)):
                lon, lat = sp[i]
                if train_bboxes and _point_in_bboxes(lon, lat, train_bboxes):
                    train_mask[i] = True
                elif test_bboxes and _point_in_bboxes(lon, lat, test_bboxes):
                    test_mask_sp[i] = True
                # Points in neither are discarded

            n_train = train_mask.sum()
            n_test = test_mask_sp.sum()
            n_discard = len(sp) - n_train - n_test
            logger.info(
                "Spatial split: %d train, %d test, %d discarded", n_train, n_test, n_discard
            )
            yield (
                json.dumps(
                    {
                        "event": "status",
                        "message": f"Spatial split: {int(n_train):,} train, {int(n_test):,} test, {int(n_discard):,} discarded",
                    }
                )
                + "\n"
            )

            if n_train == 0:
                yield (
                    json.dumps(
                        {"event": "error", "message": "No sample points in train bounding boxes"}
                    )
                    + "\n"
                )
                return
            if n_test == 0:
                yield (
                    json.dumps(
                        {"event": "error", "message": "No sample points in test bounding boxes"}
                    )
                    + "\n"
                )
                return
            if n_test < 100:
                logger.warning(
                    "Very small test set (%d pixels) — results may be unreliable", n_test
                )
                yield (
                    json.dumps(
                        {
                            "event": "status",
                            "message": f"Warning: only {int(n_test)} test pixels — results may be unreliable. Consider enlarging test area.",
                        }
                    )
                    + "\n"
                )

            spatial_train_vectors = vectors[train_mask]
            spatial_train_labels = labels[train_mask]
            spatial_test_vectors = vectors[test_mask_sp]
            spatial_test_labels = labels[test_mask_sp]

            # For the learning curve, vectors/labels = train pool
            vectors = spatial_train_vectors
            labels = spatial_train_labels
            total_labelled = len(vectors)

        # ── Area-stratified split (Frank Feng's TESSERA-paper methodology) ──
        # See area_stratified_split's request-flag docstring above for what
        # this reproduces and why it's a genuinely different rule from
        # group_by_field/spatial_kfold. has_fixed_test_set already forced
        # has_spatial_bboxes=True whenever this flag is set (see its own
        # comment), which forces the fresh-sample path above -- so `groups`
        # and `valid_gdf` (with `_label_id`/`_area` columns) are guaranteed
        # populated here, never a stale cache hit.
        if area_stratified_split and eval_mode == "kfold":
            # k-fold makes its own folds (via group_by_field/spatial_kfold's
            # `groups` mechanism, or a plain shuffle) -- a fixed area-quota
            # train/test pool has no meaning there, same reason a test file
            # doesn't apply to k-fold either (see has_test_file's own
            # eval_mode check). has_fixed_test_set is also False for k-fold
            # regardless of this flag, so the disk/in-memory cache bypass
            # this feature relies on isn't guaranteed here -- skip cleanly
            # rather than risk running against stale valid_gdf/groups.
            yield (
                json.dumps(
                    {
                        "event": "status",
                        "ignored_setting": "area_stratified_split",
                        "message": (
                            "Area-stratified split ignored — only applies to the learning "
                            "curve. Use k-fold's own Group by field / Spatial k-fold options."
                        ),
                    }
                )
                + "\n"
            )
            area_split_test_vectors = area_split_test_labels = None
        elif (
            area_stratified_split and is_classification and not has_spatial_split and has_test_file
        ):
            yield (
                json.dumps(
                    {
                        "event": "status",
                        "ignored_setting": "area_stratified_split",
                        "message": (
                            "Area-stratified split ignored — a separate test file is "
                            "already fixing the test set for this run."
                        ),
                    }
                )
                + "\n"
            )
            area_split_test_vectors = area_split_test_labels = None
        elif area_stratified_split and is_classification and not has_spatial_split:
            if groups is None or valid_gdf is None or "_area" not in valid_gdf.columns:
                yield (
                    json.dumps(
                        {
                            "event": "error",
                            "message": (
                                "area_stratified_split requires fresh point-sampling data "
                                "(not available from a cached result) -- try again."
                            ),
                        }
                    )
                    + "\n"
                )
                return

            unique_group_ids = np.unique(groups)
            field_areas = valid_gdf.loc[unique_group_ids, "_area"].to_numpy()
            field_classes = valid_gdf.loc[unique_group_ids, "_label_id"].to_numpy()
            field_bucket = _area_stratified_field_split(
                unique_group_ids, field_classes, field_areas, seed=seed
            )
            bucket_by_field = np.array([field_bucket[g] for g in unique_group_ids])
            point_bucket = bucket_by_field[np.searchsorted(unique_group_ids, groups)]
            area_train_mask = point_bucket == "train"
            area_test_mask = point_bucket == "test"
            n_area_train = int(area_train_mask.sum())
            n_area_test = int(area_test_mask.sum())
            n_area_val = len(point_bucket) - n_area_train - n_area_test

            if n_area_train == 0 or n_area_test == 0:
                yield (
                    json.dumps(
                        {
                            "event": "error",
                            "message": (
                                "Area-stratified split produced an empty "
                                f"{'train' if n_area_train == 0 else 'test'} pool -- too few "
                                "fields for at least one class to honour a 30/10/60 split."
                            ),
                        }
                    )
                    + "\n"
                )
                return

            logger.info(
                "Area-stratified split (Frank Feng methodology): %d train, %d test, "
                "%d val (dropped)",
                n_area_train,
                n_area_test,
                n_area_val,
            )
            yield (
                json.dumps(
                    {
                        "event": "status",
                        "message": (
                            f"Area-stratified split: {n_area_train:,} train, "
                            f"{n_area_test:,} test pixels (30%/60% of each class's field "
                            f"area; {n_area_val:,} pixels in the 10% val share are dropped)"
                        ),
                    }
                )
                + "\n"
            )

            area_split_test_vectors = vectors[area_test_mask]
            area_split_test_labels = labels[area_test_mask]
            vectors = vectors[area_train_mask]
            labels = labels[area_train_mask]
            total_labelled = len(vectors)
        else:
            if area_stratified_split and not is_classification:
                yield (
                    json.dumps(
                        {
                            "event": "status",
                            "ignored_setting": "area_stratified_split",
                            "message": (
                                "Area-stratified split ignored — a per-class area quota "
                                "has no meaning for a regression target."
                            ),
                        }
                    )
                    + "\n"
                )
            elif area_stratified_split and has_spatial_split:
                yield (
                    json.dumps(
                        {
                            "event": "status",
                            "ignored_setting": "area_stratified_split",
                            "message": (
                                "Area-stratified split ignored — a drawn Spatial Train/Test "
                                "Split is already fixing the test set for this run."
                            ),
                        }
                    )
                    + "\n"
                )
            area_split_test_vectors = area_split_test_labels = None

        # ── Train/test-year split ──
        # When test_year != train_year, the test role's points get their
        # embeddings re-fetched at test_year and fed into run_learning_curve's
        # pre-existing test_vectors/test_labels fixed-test-set mechanism --
        # the same mechanism tessera-eval's `learning-curve --test-year` CLI
        # command (ucam-eo/tessera-eval#2) validated for this exact use case,
        # just fed from server.py instead of the CLI. Two cases, mirroring
        # what the CLI supports:
        #   - no bboxes drawn: every point serves as both a training example
        #     (at train_year) and a test example (re-embedded at test_year)
        #     -- "does a classifier trained on year A still work on year B
        #     at the same locations".
        #   - bboxes drawn: keep today's spatial train/test-region split, but
        #     embed the test region at test_year instead of train_year.
        year_split_test_vectors = year_split_test_labels = None
        if test_year != train_year and not has_test_file and area_split_test_vectors is not None:
            # area_stratified_split already fixed a test pool (by class/
            # field area, not by year) -- composing that with a *different*
            # cross-year re-embedding of the same pool would either
            # double-dip the 30% train share as its own cross-year test set
            # or silently ignore the other 70%, neither of which matches
            # either feature's own contract. Simplest correct behaviour:
            # area_stratified_split wins: it's the intentional, explicit
            # choice when set, and the test role instead uses test_year's
            # embeddings the same way normal cross-year comparisons don't
            # -- i.e. it's evaluated at train_year like any other run
            # without a year split.
            yield (
                json.dumps(
                    {
                        "event": "status",
                        "ignored_setting": "test_year",
                        "message": (
                            "Test year ignored — area-stratified split is already fixing "
                            "the test set for this run."
                        ),
                    }
                )
                + "\n"
            )
        elif test_year != train_year and not has_test_file:
            if all_sample_points is None or all_valid_mask is None:
                # Shouldn't happen -- has_spatial_bboxes forces a fresh fetch
                # (which always populates these) whenever years differ. Kept
                # as a defensive check rather than trusting that invariant.
                yield (
                    json.dumps(
                        {
                            "event": "error",
                            "message": (
                                "Different train/test years requires sample point "
                                "coordinates, unexpectedly unavailable -- please retry."
                            ),
                        }
                    )
                    + "\n"
                )
                return

            if has_spatial_split:
                test_role_points = sp[test_mask_sp]
                test_role_labels_pool = spatial_test_labels
            else:
                sp_all = np.array(all_sample_points)
                if all_valid_mask.sum() < len(sp_all):
                    sp_all = sp_all[all_valid_mask]
                test_role_points = sp_all
                test_role_labels_pool = labels

            # Lazy-init GeoTessera, same pattern as the primary fetch above --
            # needed even on a cache hit for train_year, since that path never
            # touches GeoTessera at all. (No `global` redeclaration here: it's
            # already declared global earlier in this same function -- doing
            # it twice with a use in between is itself a SyntaxError.)
            if _geotessera_instance is None:
                try:
                    _geotessera_instance = make_client(cache_dir=_get_cache_dir() / "zarr")
                except Exception as e:
                    yield (
                        json.dumps(
                            {
                                "event": "error",
                                "message": f"Could not initialize GeoTessera for test-year fetch: {e}",
                            }
                        )
                        + "\n"
                    )
                    return
            gt = _geotessera_instance

            yield (
                json.dumps(
                    {
                        "event": "status",
                        "message": (
                            f"Fetching test-year ({test_year}) embeddings for "
                            f"{len(test_role_points):,} points..."
                        ),
                    }
                )
                + "\n"
            )

            ty_holder = [None, None]

            def _fetch_test_year():
                try:
                    ty_holder[0] = gt.sample_embeddings_at_points(
                        test_role_points.tolist(), year=test_year
                    )
                except Exception as e:
                    ty_holder[1] = e

            ty_thread = threading.Thread(target=_fetch_test_year, daemon=True)
            ty_thread.start()
            while ty_thread.is_alive():
                if _cancelled():
                    yield json.dumps({"event": "error", "message": "Cancelled"}) + "\n"
                    return
                ty_thread.join(timeout=5)
                if ty_thread.is_alive():
                    yield json.dumps({"event": "heartbeat"}) + "\n"

            if ty_holder[1] is not None:
                yield (
                    json.dumps(
                        {
                            "event": "error",
                            "message": f"Test-year ({test_year}) sampling failed: {ty_holder[1]}",
                        }
                    )
                    + "\n"
                )
                return

            ty_vectors = ty_holder[0]
            ty_valid = ~np.isnan(ty_vectors).any(axis=1)
            if ty_valid.sum() < len(ty_vectors):
                n_removed = len(ty_vectors) - ty_valid.sum()
                logger.info(
                    "Test year %d: %d/%d points outside tile coverage, dropped",
                    test_year,
                    n_removed,
                    len(ty_vectors),
                )
                yield (
                    json.dumps(
                        {
                            "event": "status",
                            "message": (
                                f"Test year {test_year}: {n_removed:,} points outside "
                                f"coverage, dropped"
                            ),
                        }
                    )
                    + "\n"
                )
            if ty_valid.sum() == 0:
                yield (
                    json.dumps(
                        {
                            "event": "error",
                            "message": f"No valid embeddings found at test year {test_year}",
                        }
                    )
                    + "\n"
                )
                return

            year_split_test_vectors = ty_vectors[ty_valid].astype(np.float32)
            year_split_test_labels = test_role_labels_pool[ty_valid]

        # Separate held-out test file: sample it (at test_year) and use it as
        # the fixed test set. Rectangles were already cleared above and the
        # same-points year-split path skipped, so this is the only test set.
        file_split_test_vectors = file_split_test_labels = None
        if has_test_file:
            valid_test_gdf = test_gdf.dropna(subset=[test_field_name]).copy()
            if len(valid_test_gdf) == 0:
                yield (
                    json.dumps(
                        {
                            "event": "error",
                            "message": f"Test file has no rows with a value in '{test_field_name}'",
                        }
                    )
                    + "\n"
                )
                return

            tf_points = []
            tf_labels = []
            tf_rng = np.random.RandomState(seed + 1)
            tf_budget = max_train if max_train else 200_000

            if is_classification:
                le_names = LabelEncoder().fit(np.array(class_names))
                test_vals = valid_test_gdf[test_field_name].astype(str)
                unknown = sorted(set(test_vals.unique()) - {str(c) for c in class_names})
                if unknown:
                    yield (
                        json.dumps(
                            {
                                "event": "error",
                                "message": (
                                    "Test file has classes not present in the training data: "
                                    + ", ".join(unknown[:10])
                                    + (" …" if len(unknown) > 10 else "")
                                ),
                            }
                        )
                        + "\n"
                    )
                    return
                classes_present = sorted(test_vals.unique())
                per_class = max(50, tf_budget // max(1, len(classes_present)))
                for cls in classes_present:
                    cls_gdf = valid_test_gdf[test_vals == cls]
                    try:
                        coords, _ = _sample_points_within_budget(cls_gdf, per_class, tf_rng)
                    except Exception as e:
                        logger.warning("test-file sampling failed for class %s: %s", cls, e)
                        continue
                    if len(coords):
                        cid = int(le_names.transform([cls])[0])
                        tf_points.extend(coords.tolist())
                        tf_labels.extend([cid] * len(coords))
            else:
                try:
                    coords, ridx = _sample_points_within_budget(valid_test_gdf, tf_budget, tf_rng)
                except Exception as e:
                    yield (
                        json.dumps({"event": "error", "message": f"Test-file sampling failed: {e}"})
                        + "\n"
                    )
                    return
                if len(coords):
                    vals = valid_test_gdf.loc[ridx, test_field_name].to_numpy(dtype=np.float64)
                    tf_points.extend(coords.tolist())
                    tf_labels.extend(vals.tolist())

            if not tf_points:
                yield (
                    json.dumps(
                        {"event": "error", "message": "No usable points sampled from the test file"}
                    )
                    + "\n"
                )
                return

            if _geotessera_instance is None:
                try:
                    _geotessera_instance = make_client(cache_dir=_get_cache_dir() / "zarr")
                except Exception as e:
                    yield (
                        json.dumps(
                            {
                                "event": "error",
                                "message": f"Could not initialize GeoTessera for the test file: {e}",
                            }
                        )
                        + "\n"
                    )
                    return
            gt = _geotessera_instance

            yield (
                json.dumps(
                    {
                        "event": "status",
                        "message": (
                            f"Fetching test-file embeddings ({test_year}) for "
                            f"{len(tf_points):,} points..."
                        ),
                    }
                )
                + "\n"
            )

            tf_holder = [None, None]

            def _fetch_test_file():
                try:
                    tf_holder[0] = gt.sample_embeddings_at_points(tf_points, year=test_year)
                except Exception as e:
                    tf_holder[1] = e

            tf_thread = threading.Thread(target=_fetch_test_file, daemon=True)
            tf_thread.start()
            while tf_thread.is_alive():
                if _cancelled():
                    yield json.dumps({"event": "error", "message": "Cancelled"}) + "\n"
                    return
                tf_thread.join(timeout=5)
                if tf_thread.is_alive():
                    yield json.dumps({"event": "heartbeat"}) + "\n"

            if tf_holder[1] is not None:
                yield (
                    json.dumps(
                        {
                            "event": "error",
                            "message": f"Test-file embedding fetch failed: {tf_holder[1]}",
                        }
                    )
                    + "\n"
                )
                return

            tf_vecs = tf_holder[0]
            tf_lbls = np.array(tf_labels)
            tf_valid = ~np.isnan(tf_vecs).any(axis=1)
            n_drop = int(len(tf_vecs) - tf_valid.sum())
            if n_drop:
                yield (
                    json.dumps(
                        {
                            "event": "status",
                            "message": f"Test file: {n_drop:,} points outside coverage, dropped",
                        }
                    )
                    + "\n"
                )
            if tf_valid.sum() == 0:
                yield (
                    json.dumps(
                        {
                            "event": "error",
                            "message": f"No valid test-file embeddings at year {test_year}",
                        }
                    )
                    + "\n"
                )
                return
            file_split_test_vectors = tf_vecs[tf_valid].astype(np.float32)
            file_split_test_labels = tf_lbls[tf_valid]

        # Training percentages (% of the training pool). With a random split
        # the pool also supplies the test set, so 80% is the most that can be
        # trained on; with a separate test set (rectangles, test year, test
        # file, area-stratified, or a group-by-field holdout) the whole pool
        # can be, so a 100% step is added. run_learning_curve drops it again
        # if the split turns out to be random (e.g. group_by_field requested
        # but no field groups available). Steps used to be cut at Max pixel
        # samples too -- a no-op, since the sample can't exceed that budget.
        training_pcts = [1, 3, 5, 10, 20, 30, 50, 80]
        if eval_mode != "kfold" and (has_fixed_test_set or (group_by_field and is_classification)):
            training_pcts.append(100)

        # Class info (classification only -- regression labels are
        # continuous floats, not a small fixed vocabulary to enumerate, and
        # class_names[lbl] below would TypeError on a float lbl regardless;
        # not used downstream for regression anyway, see "classes": ...
        # if is_classification else [] at the start event).
        class_info = []
        if is_classification:
            unique_labels, counts = np.unique(labels, return_counts=True)
            for lbl, cnt in zip(unique_labels, counts):
                name = class_names[lbl] if lbl < len(class_names) else f"Class {lbl}"
                class_info.append({"name": str(name), "pixels": int(cnt)})

        # Filter classifiers that the user hasn't installed deps for
        active_models = []
        for name in model_names:
            bn = _base_name(name)
            if bn == "unet":
                try:
                    from tessera_eval.unet import _HAS_TORCH

                    if not _HAS_TORCH:
                        logger.warning("Skipping U-Net: PyTorch not installed")
                        yield (
                            json.dumps(
                                {
                                    "event": "status",
                                    "message": f"{name} skipped — PyTorch not installed",
                                }
                            )
                            + "\n"
                        )
                        continue
                except ImportError:
                    continue
                if not unet_patches:
                    yield (
                        json.dumps(
                            {
                                "event": "status",
                                "message": f"{name} skipped — no labelled patches found",
                            }
                        )
                        + "\n"
                    )
                    continue
            if bn in SPATIAL_MODELS:
                if has_fixed_test_set:
                    yield (
                        json.dumps(
                            {
                                "event": "status",
                                "message": (
                                    f"{name} skipped — spatial models are not supported "
                                    "with a separate test region or test year"
                                ),
                            }
                        )
                        + "\n"
                    )
                    continue
                if (bn == "spatial_mlp" and spatial_3x3 is None) or (
                    bn == "spatial_mlp_5x5" and spatial_5x5 is None
                ):
                    yield (
                        json.dumps(
                            {"event": "status", "message": f"{name} skipped — no spatial features"}
                        )
                        + "\n"
                    )
                    continue
            active_models.append(name)

        start_event = {
            "event": "start",
            # "field_start" also carries the task, but it's only emitted on
            # a cache miss (gated by `_tile_cache["key"] != cache_key`,
            # further up) -- any run that hits the in-memory or disk cache
            # (e.g. re-running with different classifiers but the same
            # field/year/sampling, or after a prior identical run in the
            # same session) never sees it. The frontend used to rely on
            # field_start alone to set its task-tracking state, so a
            # cache-hit run silently kept whatever task the *previous* run
            # left it at (or null on the session's first run if something
            # upstream ever skipped field_start) -- confirmed live (Louis
            # Driver): R² stopped showing in the GUI (despite being logged
            # server-side/CLI) for every evaluation after the first one in
            # a session. "start" is unconditional regardless of cache
            # state, so carrying task here directly removes that ordering
            # dependency instead of just papering over one occurrence of it.
            "task": task,
            "classifiers": active_models,
            "classes": class_info if is_classification else [],
            "total_labelled_pixels": total_labelled,
            "confusion_matrix_labels": class_names if is_classification else [],
            "training_pcts": training_pcts,
            "stats": stats,
            "train_year": train_year,
            "test_year": test_year,
            "mode": eval_mode,
            "k": kfold_k,
            "seed": seed,
            "tessera_eval_version": _get_version(),
            "settings_requested": settings_requested,
        }
        if has_spatial_split:
            start_event["spatial_split"] = True
            start_event["train_count"] = int(len(spatial_train_labels))
            start_event["test_count"] = int(len(spatial_test_labels))
        if year_split_test_vectors is not None:
            start_event["year_split"] = True
            start_event["train_count"] = int(len(labels))
            start_event["test_count"] = int(len(year_split_test_labels))
        if file_split_test_vectors is not None:
            start_event["file_split"] = True
            start_event["train_count"] = int(len(labels))
            start_event["test_count"] = int(len(file_split_test_labels))
        if area_split_test_vectors is not None:
            start_event["area_stratified_split"] = True
            start_event["train_count"] = int(len(labels))
            start_event["test_count"] = int(len(area_split_test_labels))

        # spatial_kfold: computed first since it takes precedence over
        # group_by_field when both are set (only one grouping can drive a
        # single split -- see spatial_kfold's own request-flag comment).
        # k-fold-only: the learning curve already has its own geographic
        # split (Spatial Train/Test Split, has_spatial_split above), so
        # this doesn't need the "already_fixed" precedence check
        # group_by_field has below -- it simply doesn't apply outside
        # k-fold mode at all.
        effective_groups = None
        if spatial_kfold:
            if eval_mode != "kfold":
                yield (
                    json.dumps(
                        {
                            "event": "status",
                            "ignored_setting": "spatial_kfold",
                            "message": "Spatial k-fold ignored — only applies to k-fold "
                            "cross-validation. Use the learning curve's Spatial Train/Test "
                            "Split for a geographic split there.",
                        }
                    )
                    + "\n"
                )
            elif all_sample_points is None:
                yield (
                    json.dumps(
                        {
                            "event": "status",
                            "ignored_setting": "spatial_kfold",
                            "message": "Spatial k-fold ignored — sample point coordinates "
                            "aren't available for this cached result; re-run to regenerate it.",
                        }
                    )
                    + "\n"
                )
            else:
                sp_kf = np.array(all_sample_points)
                if all_valid_mask is not None and all_valid_mask.sum() < len(sp_kf):
                    sp_kf = sp_kf[all_valid_mask]
                if len(sp_kf) != len(vectors):
                    # Shouldn't happen (sp_kf and vectors both come from the
                    # same valid_mask filtering) -- defensive check rather
                    # than letting a length mismatch crash inside sklearn
                    # with a confusing error.
                    yield (
                        json.dumps(
                            {
                                "event": "status",
                                "ignored_setting": "spatial_kfold",
                                "message": "Spatial k-fold ignored — point coordinates don't "
                                "match the training data; re-run to regenerate it.",
                            }
                        )
                        + "\n"
                    )
                else:
                    spatial_groups = _spatial_block_groups(sp_kf, kfold_k)
                    n_distinct = len(np.unique(spatial_groups))
                    if n_distinct < kfold_k:
                        yield (
                            json.dumps(
                                {
                                    "event": "status",
                                    "ignored_setting": "spatial_kfold",
                                    "message": f"Spatial k-fold ignored — only {n_distinct} "
                                    f"distinct spatial blocks for k={kfold_k} folds (points too "
                                    "clustered); try a smaller k.",
                                }
                            )
                            + "\n"
                        )
                    else:
                        effective_groups = spatial_groups
                        start_event["spatial_kfold"] = True
                        if group_by_field:
                            yield (
                                json.dumps(
                                    {
                                        "event": "status",
                                        "ignored_setting": "group_by_field",
                                        "message": "Group by field ignored — Spatial k-fold "
                                        "is active for this run.",
                                    }
                                )
                                + "\n"
                            )

        # group_by_field: only meaningful when nothing above already fixed
        # a test set (that takes precedence -- run_learning_curve/
        # run_kfold_cv would just ignore groups in that case anyway),
        # spatial_kfold didn't already claim effective_groups above, and
        # only when groups actually survived to here (a disk result-cache
        # hit clears it -- see that cache path's comment). effective_groups
        # is what actually gets passed to run_learning_curve/run_kfold_cv
        # below; a status event explains it whenever the request asked for
        # group_by_field but it couldn't be honoured, rather than silently
        # falling back to the (optimistic) ungrouped split.
        if group_by_field and effective_groups is None:
            # k-fold mode always cross-validates over the full vectors/
            # labels regardless of any spatial/year/file split (those are
            # ignored there, each with its own "ignored" status message
            # elsewhere) -- so the fixed-test-set precedence rule below
            # only applies in learning-curve mode.
            already_fixed = eval_mode != "kfold" and (
                has_spatial_split
                or year_split_test_vectors is not None
                or file_split_test_vectors is not None
                or area_split_test_vectors is not None
            )
            if already_fixed:
                yield (
                    json.dumps(
                        {
                            "event": "status",
                            "ignored_setting": "group_by_field",
                            "message": "Group by field ignored — a spatial/year/test-file "
                            "split is already fixing the test set.",
                        }
                    )
                    + "\n"
                )
            elif groups is None:
                yield (
                    json.dumps(
                        {
                            "event": "status",
                            "ignored_setting": "group_by_field",
                            "message": "Group by field ignored — no polygon IDs were "
                            "recorded for these labels, so this run used a random split.",
                        }
                    )
                    + "\n"
                )
            elif task != "classification":
                yield (
                    json.dumps(
                        {
                            "event": "status",
                            "ignored_setting": "group_by_field",
                            "message": "Group by field ignored — not yet supported for regression.",
                        }
                    )
                    + "\n"
                )
            else:
                effective_groups = groups
                start_event["group_by_field"] = True

        yield json.dumps(start_event) + "\n"

        if regression_dropped:
            yield json.dumps({"event": "status", "message": _CLASSIFICATION_ONLY_MSG}) + "\n"

        # Run learning curve (all classifiers including U-Net)
        lc_kwargs = dict(
            repeats=5,
            seed=seed,
            classifier_params=model_params,
            spatial_vectors=spatial_3x3,
            spatial_vectors_5x5=spatial_5x5,
            spatial_labels=spatial_labels_3x3
            if spatial_labels_3x3 is not None
            else spatial_labels_5x5,
            finish_classifiers=_finish_classifiers,
            unet_patches=unet_patches,
            task=task,
            groups=effective_groups,
            spatial_augment_cap=spatial_train_cap,
        )
        if has_spatial_split:
            lc_kwargs["test_vectors"] = spatial_test_vectors
            lc_kwargs["test_labels"] = spatial_test_labels
        if year_split_test_vectors is not None:
            # Overrides the has_spatial_split assignment above when both
            # apply (bboxes drawn AND years differ) -- the test role's
            # vectors must come from test_year, not train_year.
            lc_kwargs["test_vectors"] = year_split_test_vectors
            lc_kwargs["test_labels"] = year_split_test_labels
        if file_split_test_vectors is not None:
            # A separate test file is the strongest signal -- it cleared the
            # bboxes and skipped the year-split path, so nothing above set
            # these, but assign last to be explicit.
            lc_kwargs["test_vectors"] = file_split_test_vectors
            lc_kwargs["test_labels"] = file_split_test_labels
        if area_split_test_vectors is not None:
            # area_stratified_split is mutually exclusive with all three
            # above by construction (see its own wiring block and the
            # test-year "ignored" branch) -- assigned last only to be
            # explicit, not because anything above could have already set
            # it in practice.
            lc_kwargs["test_vectors"] = area_split_test_vectors
            lc_kwargs["test_labels"] = area_split_test_labels

        if eval_mode == "kfold":
            # k-fold CV over point features. No learning curve, no
            # train/test bboxes. Pixel models cross-validate over the
            # embedding matrix; Spatial MLP models cross-validate over
            # their own neighbourhood-feature points (run_kfold_cv handles
            # the separate split + augmentation). U-Net was dropped from
            # model_names above. Emits fold_result / aggregate /
            # confusion_matrices, which the frontend already understands.
            from tessera_eval.evaluate import run_kfold_cv

            if test_gdf is not None:
                yield (
                    json.dumps(
                        {
                            "event": "status",
                            "ignored_setting": "test_file",
                            "message": (
                                "Test file ignored — k-fold cross-validation makes its own "
                                "folds. Switch to the learning curve to use it."
                            ),
                        }
                    )
                    + "\n"
                )

            # Spatial MLP folds over its own patch-derived neighbourhood
            # points, which effective_groups isn't aligned with (see
            # run_kfold_cv's groups docstring) -- so under spatial k-fold or
            # group by field it still gets plain random folds. That used to
            # happen silently, next to honestly grouped pixel-model scores.
            if effective_groups is not None:
                _grouping = (
                    "spatial_kfold" if start_event.get("spatial_kfold") else "group_by_field"
                )
                _label = "Spatial k-fold" if _grouping == "spatial_kfold" else "Group by field"
                for _n in active_models:
                    if _base_name(_n) in SPATIAL_MODELS:
                        yield (
                            json.dumps(
                                {
                                    "event": "status",
                                    "ignored_setting": _grouping,
                                    "message": (
                                        f"{_label} ignored for {_n} — Spatial MLP folds its "
                                        "own neighbourhood points at random, not by group. "
                                        "Untick Spatial MLP for a fully grouped k-fold."
                                    ),
                                }
                            )
                            + "\n"
                        )

            for _n in kfold_dropped:
                yield (
                    json.dumps(
                        {
                            "event": "status",
                            "message": (
                                f"{_n} skipped — k-fold CV can't use patch-based models; "
                                "use the learning curve for U-Net"
                            ),
                        }
                    )
                    + "\n"
                )
            if not active_models:
                yield (
                    json.dumps(
                        {
                            "event": "error",
                            "message": (
                                "k-fold CV needs at least one pixel model (k-NN, RF, "
                                "XGBoost, MLP) or Spatial MLP."
                            ),
                        }
                    )
                    + "\n"
                )
                return
            for event in run_kfold_cv(
                vectors,
                labels,
                active_models,
                k=kfold_k,
                task=task,
                model_params=model_params,
                max_training_samples=max_train,
                seed=seed,
                spatial_augment_cap=spatial_train_cap,
                spatial_vectors=spatial_3x3,
                spatial_vectors_5x5=spatial_5x5,
                spatial_labels=(
                    spatial_labels_3x3 if spatial_labels_3x3 is not None else spatial_labels_5x5
                ),
                dim=(vectors.shape[1] if vectors is not None else None),
                groups=effective_groups,
            ):
                if _cancelled():
                    logger.info("Evaluation cancelled during k-fold CV")
                    yield json.dumps({"event": "error", "message": "Cancelled"}) + "\n"
                    return
                et = event["type"]
                if et == "fold_result":
                    yield (
                        json.dumps(
                            {
                                "event": "fold_result",
                                "fold": event["fold"],
                                "total_folds": kfold_k,
                                "models": event["models"],
                            }
                        )
                        + "\n"
                    )
                elif et == "aggregate":
                    yield json.dumps({"event": "aggregate", "models": event["models"]}) + "\n"
                elif et == "confusion_matrices":
                    for clf_name, matrix in event["confusion_matrices"].items():
                        zero_classes = _zero_row_classes(matrix, class_names)
                        if zero_classes:
                            yield (
                                json.dumps(
                                    {
                                        "event": "status",
                                        "message": (
                                            f"{clf_name}: no test samples for "
                                            f"{', '.join(zero_classes)} this run -- its "
                                            "row/column in the confusion matrix will show "
                                            "0, not because the classifier failed on it, "
                                            "but because this run's sample never included "
                                            f"a test example of it. {_zero_row_advice(clf_name)}"
                                        ),
                                    }
                                )
                                + "\n"
                            )
                    yield (
                        json.dumps(
                            {
                                "event": "confusion_matrices",
                                "confusion_matrices": event["confusion_matrices"],
                            }
                        )
                        + "\n"
                    )
                elif et == "classifier_status":
                    # A model failed to train (e.g. deep_mlp without torch
                    # installed) -- run_kfold_cv already zero-fills that
                    # model's score so the run continues, but a silent 0.0
                    # next to the other models' real scores is
                    # indistinguishable from "genuinely the worst model",
                    # confirmed live (Keshav): deep_mlp reporting a flat 0
                    # across every fold, with no visible cause, when the
                    # real cause was simply a missing optional dependency
                    # on that machine. Forward it the same way
                    # run_learning_curve's identical event already is
                    # (below) -- see this event's own docstring in
                    # evaluate.py for what accompanies it (a "failed": True
                    # flag on that model's fold_result/aggregate metrics).
                    yield (json.dumps({"event": "status", "message": event["message"]}) + "\n")
                elif et == "heartbeat":
                    yield json.dumps({"event": "heartbeat"}) + "\n"

        # A learning-curve run with nothing left to evaluate (every selected
        # model was dropped) otherwise loops through the training
        # percentages doing nothing and "completes" silently -- confirmed
        # live (Louis Driver): "0 classifiers", 0.0s per pct. The k-fold
        # branch already guards this; do the same here, and name the usual
        # cause (spatial models + a fixed test set).
        if eval_mode != "kfold" and not active_models:
            dropped_spatial = sorted(
                {
                    _base_name(n)
                    for n in model_names
                    if _base_name(n) in SPATIAL_MODELS or _base_name(n) == "unet"
                }
            )
            if dropped_spatial and has_fixed_test_set:
                msg = (
                    "No models left to evaluate. Spatial MLP and U-Net can't run with a "
                    "separate test region, a different test year, or a separate test file — "
                    "they need a neighbourhood of pixels around every test point, which a "
                    "fixed test set doesn't provide. Use a pixel model (k-NN, Random Forest, "
                    "XGBoost, MLP), or switch to k-fold cross-validation, which now supports "
                    "Spatial MLP."
                )
            else:
                msg = "No models to evaluate — select at least one classifier."
            yield json.dumps({"event": "error", "message": msg}) + "\n"
            return

        for event in (
            run_learning_curve(vectors, labels, active_models, training_pcts, **lc_kwargs)
            if eval_mode != "kfold"
            else ()
        ):
            if _cancelled():
                logger.info("Evaluation cancelled during learning curve")
                yield json.dumps({"event": "error", "message": "Cancelled"}) + "\n"
                return
            if event["type"] == "progress":
                yield (
                    json.dumps(
                        {
                            "event": "progress",
                            "pct": event["pct"],
                            "classifiers": event["classifiers"],
                            "pixel_train_count": event.get("pixel_train_count", 0),
                            "unet_train_count": event.get("unet_train_count", 0),
                            "total_pixels": event.get("total_pixels", 0),
                            "total_unet_pixels": event.get("total_unet_pixels", 0),
                        }
                    )
                    + "\n"
                )
            elif event["type"] == "classifier_status":
                yield (
                    json.dumps(
                        {
                            "event": "status",
                            "message": event["message"],
                        }
                    )
                    + "\n"
                )
            elif event["type"] == "confusion_matrices":
                for clf_name, matrix in event["confusion_matrices"].items():
                    zero_classes = _zero_row_classes(matrix, class_names)
                    if zero_classes:
                        yield (
                            json.dumps(
                                {
                                    "event": "status",
                                    "message": (
                                        f"{clf_name}: no test samples for "
                                        f"{', '.join(zero_classes)} this run -- its "
                                        "row/column in the confusion matrix will show 0, "
                                        "not because the classifier failed on it, but "
                                        "because this run's sample never included a test "
                                        f"example of it. {_zero_row_advice(clf_name)}"
                                    ),
                                }
                            )
                            + "\n"
                        )
                yield (
                    json.dumps(
                        {
                            "event": "confusion_matrices",
                            "confusion_matrices": event["confusion_matrices"],
                        }
                    )
                    + "\n"
                )
            elif event["type"] == "aggregate":
                # Regression mode -- run_learning_curve's analog of
                # confusion_matrices above (largest-percentage summary). The
                # frontend's regression display already expects this exact
                # {"event": "aggregate", "models": {...}} shape (built
                # against run_kfold_cv's event, which run_large_area doesn't
                # use, but the wire format matches).
                yield (
                    json.dumps(
                        {
                            "event": "aggregate",
                            "models": event["models"],
                        }
                    )
                    + "\n"
                )
            elif event["type"] == "heartbeat":
                # From _fit_with_heartbeat, during a single slow classifier fit
                # (spatial_mlp, U-Net) -- same wire event the tile-fetch phase
                # above already sends and the frontend already ignores-by-design
                # (keep-alive only). Bonus: since this loop's _cancelled() check
                # runs on every yielded event, a long fit is now also actually
                # cancellable every ~5s instead of only between whole classifiers.
                yield json.dumps({"event": "heartbeat"}) + "\n"

        # Store active_models for deferred training
        _tile_cache["_active_models"] = active_models
        _tile_cache["_model_params"] = model_params
        _tile_cache["_spatial_augment_cap"] = spatial_train_cap
        _tile_cache["_unet_patches"] = unet_patches
        # Same deferred-training stash, for Spatial MLP -- previously never
        # written, so train_models() always saw spatial_3x3/spatial_5x5 as
        # None (that key's same-request cache-hit meaning, not this one) and
        # silently fell through to training a plain, non-windowed MLP on the
        # raw pixel vectors under the "spatial_mlp" name instead. Confirmed
        # live: no error, no crash -- just a downloaded model whose input
        # width didn't match what the evaluation actually scored.
        _tile_cache["_spatial_3x3"] = spatial_3x3
        _tile_cache["_spatial_5x5"] = spatial_5x5
        _tile_cache["_spatial_labels_3x3"] = spatial_labels_3x3
        _tile_cache["_spatial_labels_5x5"] = spatial_labels_5x5
        # train_models() (Download Models) runs in a later, separate request
        # with no body of its own -- it needs to know whether to dispatch to
        # make_classifier or make_regressor, and with which seed, so stash
        # both here.
        _tile_cache["_is_classification"] = is_classification
        _tile_cache["_seed"] = seed

        _cancel_flag = None  # reset cancellation flag
        elapsed = time.time() - t0
        yield (
            json.dumps(
                {
                    "event": "done",
                    "elapsed_seconds": round(elapsed, 1),
                    "field": field_name,
                    "train_year": train_year,
                    "test_year": test_year,
                    "models_available": list(_trained_models.keys()),
                }
            )
            + "\n"
        )

    return Response(
        _padded(_stop_on_ignored_setting(stream()) if on_ignored_setting == "error" else stream()),
        mimetype="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/evaluation/train-models", methods=["POST"])
def train_models():
    """Train final models on full data for download. Deferred from evaluation."""
    cache = _tile_cache
    if cache.get("vectors") is None:
        return jsonify({"error": "No evaluation data. Run evaluation first."}), 400

    vectors = cache["vectors"]
    labels = cache["labels"]
    class_names = cache.get("class_names", [])
    active_models = cache.get("_active_models", [])
    model_params = cache.get("_model_params", {})
    unet_patches = cache.get("_unet_patches", [])
    # Underscore-prefixed: the deferred-training stash written once at the
    # end of a successful run_large_area, not "spatial_3x3"/"spatial_5x5"
    # (that key's same-request cache-hit meaning is unrelated and always
    # None here -- see _tile_cache's own comment).
    spatial_3x3 = cache.get("_spatial_3x3")
    spatial_5x5 = cache.get("_spatial_5x5")
    spatial_labels_3x3 = cache.get("_spatial_labels_3x3")
    spatial_labels_5x5 = cache.get("_spatial_labels_5x5")
    # No request body here (Download Models is a bare POST) -- rely on the
    # cached task type, with a data-derived fallback. Same for the seed:
    # reuse whatever the evaluation run cached so the downloaded models
    # match the scored ones.
    is_classification = _resolve_task(cache, None)
    seed = int(cache.get("_seed", 42))
    # The run's Spatial MLP training-point limit (None = no limit); runs
    # from before this setting existed fall back to the old default.
    spatial_augment_cap = cache.get("_spatial_augment_cap", DEFAULT_AUGMENT_CAP)

    if not active_models:
        return jsonify({"error": "No classifiers configured."}), 400

    # For regression, `labels` are continuous values (e.g. tree heights), not
    # class indices -- np.unique(labels) would produce one "class" per
    # distinct float and class_names is empty anyway (see run_large_area).
    valid_class_names = (
        [
            class_names[lbl] if lbl < len(class_names) else f"Class {lbl}"
            for lbl in sorted(np.unique(labels))
        ]
        if is_classification
        else []
    )

    def stream():
        from tessera_eval.classify import make_classifier, make_regressor

        # Clean up old models
        for old_path in _trained_models.values():
            try:
                Path(old_path).unlink(missing_ok=True)
            except OSError:
                pass
        _trained_models.clear()

        yield (
            json.dumps({"event": "status", "message": "Training final models for download..."})
            + "\n"
        )

        for name in active_models:
            logger.info("Training %s...", name)
            yield json.dumps({"event": "status", "message": f"Training {name}..."}) + "\n"
            try:
                import re as _re

                _bn = _re.sub(r"_v\d+$", "", name)
                if _bn == "unet":
                    import torch as _torch

                    if is_classification:
                        from tessera_eval.unet import _HAS_TORCH, train_unet_on_patches
                    else:
                        from tessera_eval.unet import (
                            _HAS_TORCH,
                        )
                        from tessera_eval.unet import (
                            train_unet_regressor_on_patches as train_unet_on_patches,
                        )

                    if _HAS_TORCH and unet_patches:
                        _unet_progress = []

                        def _unet_cb(epoch, total, loss):
                            _unet_progress.append((epoch, total, loss))

                        if is_classification:
                            n_cls = len(np.unique(labels))
                            model = yield from _fit_with_wire_heartbeat(
                                lambda: train_unet_on_patches(
                                    unet_patches,
                                    n_cls,
                                    model_params.get(name, {}),
                                    progress_callback=_unet_cb,
                                )
                            )
                        else:
                            # Regression U-Net is single-channel -- no n_cls arg.
                            model = yield from _fit_with_wire_heartbeat(
                                lambda: train_unet_on_patches(
                                    unet_patches,
                                    model_params.get(name, {}),
                                    progress_callback=_unet_cb,
                                )
                            )
                        for ep, tot, loss in _unet_progress:
                            yield (
                                json.dumps(
                                    {
                                        "event": "status",
                                        "message": f"U-Net epoch {ep}/{tot} loss={loss:.4f}",
                                    }
                                )
                                + "\n"
                            )
                        tmp = tempfile.NamedTemporaryFile(
                            suffix=".pt", prefix=f"{name}_model_", delete=False
                        )
                        _torch.save(
                            {"model_state": model.state_dict(), "class_names": valid_class_names},
                            tmp.name,
                        )
                        _trained_models[name] = tmp.name
                    else:
                        yield (
                            json.dumps(
                                {
                                    "event": "status",
                                    "message": f"{name} skipped — no patches or PyTorch",
                                }
                            )
                            + "\n"
                        )
                        continue
                elif _bn in SPATIAL_MODELS and not is_classification:
                    # No regressor variant exists for spatial-context models yet.
                    yield (
                        json.dumps(
                            {
                                "event": "status",
                                "message": f"{name} skipped — spatial MLP regression isn't supported yet",
                            }
                        )
                        + "\n"
                    )
                    continue
                elif (
                    _bn == "spatial_mlp"
                    and spatial_3x3 is not None
                    and spatial_labels_3x3 is not None
                ):
                    from tessera_eval.classify import augment_spatial

                    # spatial_3x3 is patch-derived and has its own point
                    # count/order, distinct from vectors/labels -- it must be
                    # paired with spatial_labels_3x3, not the pixel labels
                    # (mismatched lengths would silently tile the wrong
                    # labels onto X_aug). augment_spatial's own default cap
                    # bounds the memory this allocates -- see its docstring
                    # and CHANGELOG; this used to pass the full, uncapped
                    # cached set straight through and OOM the same way
                    # U-Net's eager augmentation did.
                    X_aug, y_aug = augment_spatial(
                        spatial_3x3,
                        spatial_labels_3x3,
                        window=3,
                        dim=vectors.shape[1],
                        cap=spatial_augment_cap,
                        seed=seed,
                    )
                    clf = make_classifier(name, model_params.get(name, {}), seed=seed)
                    yield from _fit_with_wire_heartbeat(lambda: clf.fit(X_aug, y_aug))
                    tmp = tempfile.NamedTemporaryFile(
                        suffix=".joblib", prefix=f"{name}_model_", delete=False
                    )
                    joblib.dump({"model": clf, "class_names": valid_class_names}, tmp.name)
                    _trained_models[name] = tmp.name
                elif (
                    _bn == "spatial_mlp_5x5"
                    and spatial_5x5 is not None
                    and spatial_labels_5x5 is not None
                ):
                    from tessera_eval.classify import augment_spatial

                    X_aug, y_aug = augment_spatial(
                        spatial_5x5,
                        spatial_labels_5x5,
                        window=5,
                        dim=vectors.shape[1],
                        cap=spatial_augment_cap,
                        seed=seed,
                    )
                    clf = make_classifier(name, model_params.get(name, {}), seed=seed)
                    yield from _fit_with_wire_heartbeat(lambda: clf.fit(X_aug, y_aug))
                    tmp = tempfile.NamedTemporaryFile(
                        suffix=".joblib", prefix=f"{name}_model_", delete=False
                    )
                    joblib.dump({"model": clf, "class_names": valid_class_names}, tmp.name)
                    _trained_models[name] = tmp.name
                elif _bn in SPATIAL_MODELS:
                    # A spatial name reached here without matching either
                    # branch above, so its neighbourhood features aren't
                    # available (e.g. the evaluation used a spatial/year/file
                    # split, which skips spatial feature extraction
                    # entirely -- see run_large_area's has_fixed_test_set).
                    # Must not fall through to the generic branch below: it
                    # would silently train a plain, non-windowed MLP on the
                    # raw pixel vectors and save it under this spatial name.
                    yield (
                        json.dumps(
                            {
                                "event": "status",
                                "message": f"{name} skipped — no spatial features available "
                                "for this run (spatial models need a random split, not a "
                                "fixed test region/year/file)",
                            }
                        )
                        + "\n"
                    )
                    continue
                else:
                    clf = (
                        make_classifier(name, model_params.get(name, {}), seed=seed)
                        if is_classification
                        else make_regressor(name, model_params.get(name, {}), seed=seed)
                    )
                    yield from _fit_with_wire_heartbeat(lambda: clf.fit(vectors, labels))
                    tmp = tempfile.NamedTemporaryFile(
                        suffix=".joblib", prefix=f"{name}_model_", delete=False
                    )
                    joblib.dump({"model": clf, "class_names": valid_class_names}, tmp.name)
                    _trained_models[name] = tmp.name
                logger.info("Trained model '%s' → %s", name, tmp.name)
                yield json.dumps({"event": "model_ready", "classifier": name}) + "\n"
            except Exception as e:
                logger.warning("Failed to train model '%s': %s", name, e)
                yield (
                    json.dumps({"event": "status", "message": f"Failed to train {name}: {e}"})
                    + "\n"
                )

        yield json.dumps({"event": "done", "models_available": list(_trained_models.keys())}) + "\n"

    return Response(
        _padded(stream()),
        mimetype="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/evaluation/download-model/<name>", methods=["GET"])
def download_model(name):
    """Serve a trained model file."""
    path = _trained_models.get(name)
    if not path or not Path(path).exists():
        return jsonify({"error": f"No trained model for '{name}'"}), 404
    import re as _re

    _bn = _re.sub(r"_v\d+$", "", name)
    ext = ".pt" if _bn == "unet" else ".joblib"
    return send_file(path, as_attachment=True, download_name=f"{name}_model{ext}")


def _predict_raster(clf, emb, is_classification, clip_range=None):
    """Predict every pixel of an (H, W, C) embedding block.

    Returns a 2D raster: 1-based class IDs with 0 as nodata for
    classification, or real values with NaN as nodata for regression.

    clip_range: optional (lo, hi) for regression. MLP/XGBoost regressors can
    extrapolate well past the training targets' span (negative heights,
    impossible biomass) on embeddings unlike anything they were trained on;
    a dense map of those is misleading, so clamp predictions to the observed
    range. None (the default) leaves predictions untouched.
    """
    h, w, c = emb.shape
    flat = emb.reshape(-1, c)
    nan_mask = np.isnan(flat).any(axis=1)
    if is_classification:
        predictions = np.zeros(flat.shape[0], dtype=np.uint8)
    else:
        predictions = np.full(flat.shape[0], np.nan, dtype=np.float32)
    if (~nan_mask).sum() > 0:
        preds = clf.predict(flat[~nan_mask].astype(np.float32))
        if is_classification:
            predictions[~nan_mask] = preds.astype(np.uint8) + 1
        else:
            preds = preds.astype(np.float32)
            if clip_range is not None:
                preds = np.clip(preds, clip_range[0], clip_range[1])
            predictions[~nan_mask] = preds
    return predictions.reshape(h, w)


def _crop_tile_to_bbox(emb, transform, crs, bbox):
    """Crop an (H, W, C) tile, on its native grid, to the part inside a
    lon/lat bounding box (west, south, east, north).

    Returns (cropped, transform), or (None, None) when the tile lies
    entirely outside the box.
    """
    import rasterio.errors
    import rasterio.windows
    from rasterio.warp import transform_bounds
    from rasterio.windows import Window, from_bounds

    h, w = emb.shape[:2]
    west, south, east, north = bbox
    bounds = transform_bounds("EPSG:4326", crs, west, south, east, north)
    window = from_bounds(*bounds, transform=transform)
    try:
        window = window.intersection(Window(0, 0, w, h))
    except rasterio.errors.WindowError:
        return None, None
    r0 = max(0, int(window.row_off))
    c0 = max(0, int(window.col_off))
    r1 = min(h, int(np.ceil(window.row_off + window.height)))
    c1 = min(w, int(np.ceil(window.col_off + window.width)))
    if r1 <= r0 or c1 <= c0:
        return None, None
    cropped_window = Window(c0, r0, c1 - c0, r1 - r0)
    return emb[r0:r1, c0:c1], rasterio.windows.transform(cropped_window, transform)


def _reproject_prediction(arr, transform, crs, dst_crs, nodata):
    """Reproject one 2D prediction raster onto dst_crs.

    Nearest-neighbour resampling only: class IDs must not be blended, and
    regression values should stay actual model outputs rather than
    invented in-between values.
    """
    from rasterio.transform import array_bounds
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    h, w = arr.shape
    dst_transform, dst_w, dst_h = calculate_default_transform(
        crs, dst_crs, w, h, *array_bounds(h, w, transform)
    )
    out = np.full((dst_h, dst_w), nodata, dtype=arr.dtype)
    reproject(
        source=arr,
        destination=out,
        src_transform=transform,
        src_crs=crs,
        src_nodata=nodata,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=nodata,
        resampling=Resampling.nearest,
    )
    return out, dst_transform


def _merge_prediction_rasters(rasters, out_dtype, out_nodata):
    """Merge per-block prediction rasters into one (array, transform, crs).

    Blocks arrive on the native grid they were predicted on, so a map area
    spanning more than one UTM zone yields blocks in different CRSs.
    Blocks in a minority CRS are reprojected -- predictions only, never
    embeddings -- onto the most common CRS before merging.
    """
    from collections import Counter

    import rasterio.io
    from rasterio.merge import merge as _rasterio_merge

    if len(rasters) == 1:
        return rasters[0]

    counts = Counter(str(crs) for _, _, crs in rasters)
    target_str = counts.most_common(1)[0][0]
    target_crs = next(crs for _, _, crs in rasters if str(crs) == target_str)

    datasets = []
    try:
        for arr, transform, crs in rasters:
            if str(crs) != target_str:
                arr, transform = _reproject_prediction(arr, transform, crs, target_crs, out_nodata)
            memfile = rasterio.io.MemoryFile()
            ds = memfile.open(
                driver="GTiff",
                height=arr.shape[0],
                width=arr.shape[1],
                count=1,
                dtype=out_dtype,
                crs=target_crs,
                transform=transform,
                nodata=out_nodata,
            )
            ds.write(arr.astype(out_dtype), 1)
            datasets.append(ds)
        mosaic, out_transform = _rasterio_merge(datasets, nodata=out_nodata)
    finally:
        for ds in datasets:
            ds.close()
    return mosaic[0], out_transform, target_crs


def _hex_to_rgb(h):
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _render_map_preview(arr, transform, crs, is_classification, class_names, reg_clip):
    """Best-effort lat/lon PNG preview of a prediction raster, plus a legend.

    The viewer drops this on the map as an L.imageOverlay so a map can be
    checked at a glance without downloading the GeoTIFF. Returns a dict
    ({"png": data-URL, "bounds": [[s,w],[n,e]], "legend": ..., ...}) or
    None -- any failure here is swallowed, the GeoTIFF is the real output.
    """
    try:
        import base64

        from rasterio.io import MemoryFile
        from rasterio.transform import array_bounds
        from rasterio.transform import from_bounds as _from_bounds
        from rasterio.warp import Resampling, reproject, transform_bounds

        h, w = arr.shape
        left, bottom, right, top = array_bounds(h, w, transform)
        west, south, east, north = transform_bounds(crs, "EPSG:4326", left, bottom, right, top)
        span_x, span_y = east - west, north - south
        if not (span_x > 0 and span_y > 0):
            return None

        if span_x >= span_y:
            dst_w = min(_PREVIEW_MAX_PX, w)
            dst_h = max(1, round(dst_w * span_y / span_x))
        else:
            dst_h = min(_PREVIEW_MAX_PX, h)
            dst_w = max(1, round(dst_h * span_x / span_y))

        dst_transform = _from_bounds(west, south, east, north, dst_w, dst_h)
        src_nodata = 0 if is_classification else float("nan")
        dst = np.full((dst_h, dst_w), src_nodata, dtype=arr.dtype)
        reproject(
            source=arr,
            destination=dst,
            src_transform=transform,
            src_crs=crs,
            src_nodata=src_nodata,
            dst_transform=dst_transform,
            dst_crs="EPSG:4326",
            dst_nodata=src_nodata,
            resampling=Resampling.nearest,
        )

        rgba = np.zeros((dst_h, dst_w, 4), dtype=np.uint8)
        if is_classification:
            legend = []
            for cid in (int(v) for v in np.unique(dst)):
                if cid == 0:
                    continue
                hexc = _CLASS_PREVIEW_PALETTE[(cid - 1) % len(_CLASS_PREVIEW_PALETTE)]
                r, g, b = _hex_to_rgb(hexc)
                rgba[dst == cid] = (r, g, b, 255)
                label = class_names[cid - 1] if 0 <= cid - 1 < len(class_names) else f"Class {cid}"
                legend.append({"value": cid, "label": label, "color": hexc})
        else:
            finite = np.isfinite(dst)
            if reg_clip is not None:
                lo, hi = reg_clip
            elif finite.any():
                lo, hi = float(np.nanmin(dst)), float(np.nanmax(dst))
            else:
                lo, hi = 0.0, 1.0
            span = (hi - lo) or 1.0
            t = np.clip((np.nan_to_num(dst, nan=lo) - lo) / span, 0.0, 1.0)
            stops = np.array([_hex_to_rgb(c) for c in _REG_PREVIEW_RAMP], dtype=np.float64)
            pos = np.linspace(0.0, 1.0, len(stops))
            for c in range(3):
                rgba[..., c] = np.interp(t, pos, stops[:, c]).astype(np.uint8)
            rgba[..., 3] = np.where(finite, 255, 0).astype(np.uint8)
            legend = {"min": round(lo, 4), "max": round(hi, 4), "ramp": list(_REG_PREVIEW_RAMP)}

        import warnings

        import rasterio.errors

        with MemoryFile() as mf, warnings.catch_warnings():
            # A plain RGBA PNG has no geotransform -- that's the point here.
            warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
            with mf.open(driver="PNG", width=dst_w, height=dst_h, count=4, dtype="uint8") as dpng:
                dpng.write(np.transpose(rgba, (2, 0, 1)))
            png_bytes = mf.read()

        return {
            "png": "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii"),
            "bounds": [[south, west], [north, east]],
            "legend": legend,
            "is_classification": is_classification,
        }
    except Exception as exc:  # preview is optional -- never break map generation
        logger.warning("map preview render failed (non-fatal): %s", exc)
        return None


@app.route("/api/evaluation/create-map", methods=["POST"])
def create_map():
    """Train classifier on all cached data, predict every pixel in map bboxes, produce GeoTIFF.

    Only pixel-based classifiers are supported (k-NN, RF, XGBoost, MLP).
    Spatial MLP and U-Net require neighbourhood features at every pixel
    which is prohibitively expensive for dense prediction.

    Processes map bboxes in 0.1 deg geographic chunks to cap memory (~50MB/chunk).
    """
    try:
        body = request.get_json()
    except Exception:
        return jsonify({"error": "Invalid JSON"}), 400

    classifier_name = body.get("classifier", "rf")
    map_bboxes = body.get("map_bboxes", [])
    # Optional: predict using a *different* year's embeddings than the model
    # was trained on -- e.g. train on 2025 (validated in the Validation
    # pane), then map 2018 to look for change over time. Pure inference: no
    # ground truth needed for map_year, nothing gets scored, the model is
    # just applied as-is. Defaults to the training year (today's existing
    # behavior) when omitted.
    map_year_override = body.get("map_year")
    # Regression maps are clamped to the training-target span by default
    # (an MLP/XGBoost regressor can otherwise paint physically impossible
    # values on land unlike its training data). Set clamp=false to write
    # the raw predictions instead. No effect on classification maps.
    clamp_regression = bool(body.get("clamp", True))

    if not map_bboxes:
        return jsonify(
            {"error": "No map bounding boxes provided. Draw green map areas first."}
        ), 400

    cache = _tile_cache
    if cache.get("vectors") is None:
        return jsonify({"error": "No evaluation data cached. Run evaluation first."}), 400

    vectors = cache["vectors"]
    labels = cache["labels"]
    class_names = cache.get("class_names", [])
    model_params = cache.get("_model_params", {})
    is_classification = _resolve_task(cache, body.get("task"))
    # Explicit seed wins; otherwise reuse the evaluation run's cached seed so
    # the map's model matches the one that was scored.
    seed = int(body.get("seed", cache.get("_seed", 42)))
    # classifier_name is a plain UI name ("rf", "xgboost", ...) either way --
    # the frontend doesn't know about the "_reg" suffix convention. For
    # regression this was previously fed straight into make_classifier(),
    # which either crashed (XGBoost validates class labels strictly) or
    # silently "succeeded" by treating continuous height values as an
    # arbitrary set of classes (k-NN/RF/MLP don't validate that) -- a wrong
    # map, not a safe one. model_key is what actually selects/looks up the
    # model; classifier_name (unchanged) still names the UI selection in
    # status messages and GeoTIFF tags.
    model_key = (
        _CLF_TO_REG.get(classifier_name, classifier_name)
        if not is_classification
        else classifier_name
    )

    import re as _re

    base_name = _re.sub(r"_v\d+$", "", classifier_name)
    if not is_classification and base_name in _CLASSIFICATION_ONLY:
        return jsonify({"error": _CLASSIFICATION_ONLY_MSG}), 400
    unsupported = SPATIAL_MODELS + ("unet",)
    if base_name in unsupported:
        return jsonify(
            {
                "error": f"'{classifier_name}' is not supported for map generation. "
                f"Spatial MLP and U-Net require neighbourhood features at every pixel, "
                f"which is too expensive for dense prediction. Use k-NN, RF, XGBoost, or MLP."
            }
        ), 400

    def stream():
        import threading

        global _cancel_flag
        _cancel_flag = threading.Event()

        def _cancelled():
            return _cancel_flag is not None and _cancel_flag.is_set()

        t0 = time.time()

        _task_label = "classification" if is_classification else "regression"
        yield (
            json.dumps(
                {
                    "event": "status",
                    "message": (
                        f"Training {classifier_name} ({_task_label}) on all "
                        f"{len(vectors):,} labels..."
                    ),
                }
            )
            + "\n"
        )

        try:
            from tessera_eval.classify import make_classifier, make_regressor

            clf = (
                make_classifier(model_key, model_params.get(model_key, {}), seed=seed)
                if is_classification
                else make_regressor(model_key, model_params.get(model_key, {}), seed=seed)
            )
            yield from _fit_with_wire_heartbeat(lambda: clf.fit(vectors, labels))
        except Exception as e:
            yield (
                json.dumps({"event": "error", "message": f"Failed to train classifier: {e}"}) + "\n"
            )
            return

        # Regression maps are clamped to the training targets' span -- see
        # _predict_raster's docstring. Recorded in the GeoTIFF tags and
        # surfaced to the UI so a clamped map isn't mistaken for the model
        # genuinely predicting flat values at the extremes.
        reg_clip = None
        if not is_classification:
            if clamp_regression:
                reg_clip = (float(np.min(labels)), float(np.max(labels)))
                msg = (
                    f"Regression output clamped to the training range "
                    f"[{reg_clip[0]:.4g}, {reg_clip[1]:.4g}]"
                )
            else:
                _lo, _hi = float(np.min(labels)), float(np.max(labels))
                msg = (
                    f"Regression output NOT clamped — raw predictions "
                    f"(training range was [{_lo:.4g}, {_hi:.4g}])"
                )
            yield json.dumps({"event": "status", "message": msg}) + "\n"

        yield (
            json.dumps(
                {"event": "status", "message": "Classifier trained. Predicting map areas..."}
            )
            + "\n"
        )

        if _cancelled():
            yield json.dumps({"event": "error", "message": "Cancelled"}) + "\n"
            return

        # The embeddings reader (shared with run_large_area)
        global _geotessera_instance

        if _geotessera_instance is None:
            try:
                _geotessera_instance = make_client(cache_dir=_get_cache_dir() / "zarr")
            except Exception as e:
                logger.warning("GeoTessera initialization failed: %s", e)
                yield (
                    json.dumps(
                        {
                            "event": "error",
                            "message": (
                                "Could not initialize GeoTessera -- check that this "
                                f"machine has network access to the Tessera embeddings "
                                f"store: {e}"
                            ),
                        }
                    )
                    + "\n"
                )
                return
        gt = _geotessera_instance

        # cache["key"] starts (field_name, train_year, test_year, ...) --
        # index 1 regardless of test_year. map_year defaults to this (today's
        # existing behavior: map the same year the model was trained on) but
        # can be overridden to run the trained model as pure inference
        # against a different year's embeddings entirely -- see map_year's
        # comment above for why.
        train_year = cache["key"][1] if cache.get("key") else 2024
        map_year = map_year_override or train_year

        if map_year != train_year:
            yield (
                json.dumps(
                    {
                        "event": "status",
                        "message": (
                            f"Trained on {train_year} -- predicting {map_year} "
                            f"embeddings (inference only, not re-evaluated)"
                        ),
                    }
                )
                + "\n"
            )

        # Clean up old map files
        for old_path in _generated_maps.values():
            try:
                Path(old_path).unlink(missing_ok=True)
            except OSError:
                pass
        _generated_maps.clear()

        # map_name (below) used to be "map_{bbox_idx+1}" alone -- identical
        # across every create_map() call for the same bbox slot, so
        # /api/evaluation/download-map/map_1's URL never changed between
        # generations. Confirmed harmless for the normal flow (the frontend
        # downloads immediately after each run's own "done" event, before
        # any later run's cleanup), but a real risk regardless: an
        # intermediate cache (browser, proxy) keying purely on URL has no
        # reason to know a *different* file now lives behind it, and could
        # serve a stale map. A short random suffix, unique per create_map()
        # call, means two generations never share a URL.
        run_id = uuid.uuid4().hex[:8]

        for bbox_idx, bbox in enumerate(map_bboxes):
            if _cancelled():
                yield json.dumps({"event": "error", "message": "Cancelled"}) + "\n"
                return

            # bbox = [south, west, north, east]
            south, west, north, east = bbox
            yield (
                json.dumps(
                    {
                        "event": "status",
                        "message": f"Map area {bbox_idx + 1}/{len(map_bboxes)}: ({south:.3f}, {west:.3f}) to ({north:.3f}, {east:.3f})",
                    }
                )
                + "\n"
            )

            bbox_lonlat = (west, south, east, north)

            # Embeddings are predicted on whatever native grid they arrive
            # on; only the resulting prediction rasters are reprojected, at
            # merge time, if the area spans more than one UTM zone.
            chunk_results = []  # list of (predicted_2d, transform, crs)

            # One tile at a time, on each tile's own native UTM grid, cropped
            # to the map area.
            try:
                tiles = list(gt.registry.load_blocks_for_region(bbox_lonlat, map_year))
            except Exception as e:
                logger.warning("Tile listing failed for map area %d: %s", bbox_idx + 1, e)
                yield (
                    json.dumps(
                        {
                            "event": "error",
                            "message": f"Could not list tiles for map area {bbox_idx + 1}: {e}",
                        }
                    )
                    + "\n"
                )
                continue
            total_tiles = len(tiles)
            yield (
                json.dumps(
                    {
                        "event": "status",
                        "message": f"Map area {bbox_idx + 1}: {total_tiles} tiles",
                    }
                )
                + "\n"
            )
            # Read only the part of each tile inside the map area.
            tiles_gen = gt.fetch_embeddings(tiles, clip_bbox=bbox_lonlat)

            for t_idx in range(total_tiles):
                if _cancelled():
                    yield json.dumps({"event": "error", "message": "Cancelled"}) + "\n"
                    return

                yield (
                    json.dumps(
                        {
                            "event": "map_progress",
                            "bbox_idx": bbox_idx,
                            "chunk": t_idx + 1,
                            "total_chunks": total_tiles,
                            "message": f"Predicting tile {t_idx + 1}/{total_tiles}",
                        }
                    )
                    + "\n"
                )

                try:
                    _, _, _, emb, crs, transform = next(tiles_gen)
                    if emb is None:  # read failed after retries
                        continue
                    cropped, crop_transform = _crop_tile_to_bbox(emb, transform, crs, bbox_lonlat)
                    if cropped is None:
                        continue
                    predicted_2d = _predict_raster(
                        clf,
                        np.asarray(cropped, dtype=np.float32),
                        is_classification,
                        clip_range=reg_clip,
                    )
                    chunk_results.append((predicted_2d, crop_transform, crs))
                except StopIteration:
                    break
                except Exception as e:
                    logger.warning("Tile %d failed: %s", t_idx + 1, e)
                    yield (
                        json.dumps(
                            {
                                "event": "status",
                                "message": f"Tile {t_idx + 1} failed: {e}",
                            }
                        )
                        + "\n"
                    )
                    continue

            if not chunk_results:
                yield (
                    json.dumps(
                        {
                            "event": "error",
                            "message": f"No data found in map area {bbox_idx + 1}. Check embedding coverage.",
                        }
                    )
                    + "\n"
                )
                continue

            # Merge chunks into a single GeoTIFF
            yield (
                json.dumps(
                    {
                        "event": "status",
                        "message": f"Writing GeoTIFF for map area {bbox_idx + 1}...",
                    }
                )
                + "\n"
            )

            try:
                import rasterio

                # Classification: 1-based class IDs, 0 = nodata, fits uint8.
                # Regression: real continuous values (e.g. heights), NaN =
                # nodata (0 is a valid real value, can't double as nodata).
                out_dtype = "uint8" if is_classification else "float32"
                out_nodata = 0 if is_classification else np.nan

                out_arr, out_transform, out_crs = _merge_prediction_rasters(
                    chunk_results, out_dtype, out_nodata
                )

                # Write final GeoTIFF. run_id makes this URL unique per
                # create_map() call -- see the comment where it's generated.
                map_name = f"map_{bbox_idx + 1}_{run_id}"
                tmp = tempfile.NamedTemporaryFile(
                    suffix=".tif",
                    prefix=f"tee_map_{bbox_idx + 1}_",
                    delete=False,
                )
                with rasterio.open(
                    tmp.name,
                    "w",
                    driver="GTiff",
                    height=out_arr.shape[0],
                    width=out_arr.shape[1],
                    count=1,
                    dtype=out_dtype,
                    crs=out_crs,
                    transform=out_transform,
                    nodata=out_nodata,
                    compress="deflate",
                ) as dst:
                    dst.write(out_arr, 1)
                    # Store class names as tags (classification) -- empty for
                    # regression, which has no class taxonomy; tag the field
                    # name instead so a regression GeoTIFF is still self-describing.
                    tags = {f"class_{i + 1}": name for i, name in enumerate(class_names)}
                    tags["classifier"] = classifier_name
                    tags["train_year"] = str(train_year)
                    tags["map_year"] = str(map_year)
                    if not is_classification:
                        tags["field"] = cache["key"][0] if cache.get("key") else ""
                        if reg_clip is not None:
                            tags["clamp_min"] = repr(reg_clip[0])
                            tags["clamp_max"] = repr(reg_clip[1])
                    dst.update_tags(**tags)

                _generated_maps[map_name] = tmp.name
                logger.info(
                    "GeoTIFF written: %s (%d x %d)", tmp.name, out_arr.shape[1], out_arr.shape[0]
                )

                preview = _render_map_preview(
                    out_arr, out_transform, out_crs, is_classification, class_names, reg_clip
                )

                yield (
                    json.dumps(
                        {
                            "event": "map_ready",
                            "name": map_name,
                            "bbox_idx": bbox_idx,
                            "download_url": f"/api/evaluation/download-map/{map_name}",
                            "width": out_arr.shape[1],
                            "height": out_arr.shape[0],
                            "crs": str(out_crs),
                            # The task this map was actually generated as, so
                            # the viewer can show it and a mismatch with the
                            # evaluation run is visible rather than silent.
                            "task": "classification" if is_classification else "regression",
                            "n_classes": len(class_names),
                            "train_year": train_year,
                            "map_year": map_year,
                            "clamped": reg_clip is not None,
                            "preview": preview,
                        }
                    )
                    + "\n"
                )

            except Exception as e:
                logger.error("GeoTIFF write failed: %s", e, exc_info=True)
                yield (
                    json.dumps(
                        {
                            "event": "error",
                            "message": f"Failed to write GeoTIFF: {e}",
                        }
                    )
                    + "\n"
                )
                continue

        _cancel_flag = None
        elapsed = time.time() - t0
        yield (
            json.dumps(
                {
                    "event": "done",
                    "elapsed_seconds": round(elapsed, 1),
                    "maps_available": list(_generated_maps.keys()),
                }
            )
            + "\n"
        )

    return Response(
        _padded(stream()),
        mimetype="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/evaluation/download-map/<name>", methods=["GET"])
def download_map(name):
    """Serve a generated GeoTIFF map file."""
    path = _generated_maps.get(name)
    if not path or not Path(path).exists():
        return jsonify({"error": f"No generated map '{name}'"}), 404
    resp = send_file(path, as_attachment=True, download_name=f"{name}.tif", mimetype="image/tiff")
    # map_name is now unique per create_map() call (see run_id in create_map),
    # so this specific URL will never point at a different file in practice --
    # but explicit no-store is cheap insurance against any browser/proxy that
    # might otherwise cache a GET response by URL alone.
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/health", methods=["GET"])
def health():
    """Health check — reports status, hosted server, and loaded data."""
    import socket

    gdf = _get_merged_gdf()
    return jsonify(
        {
            "status": "ok",
            "mode": "compute",
            "compute_host": socket.gethostname(),
            "hosted": _hosted_url,
            "version": _get_version(),
            "shapefiles": len(_uploaded_shapefiles),
            "features": len(gdf) if gdf is not None else 0,
            "models_available": list(_trained_models.keys()),
        }
    )


# ── Reverse proxy for everything else ──


@app.route("/", defaults={"path": ""}, methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
@app.route("/<path:path>", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
def proxy(path):
    """Forward all non-eval requests to the hosted server.

    Uses the shared _proxy_session (module-level requests.Session), not the
    top-level requests.request() -- that helper opens a fresh Session, and
    therefore a fresh TCP+TLS handshake, for every single call. A page load
    against a --hosted server is never just one request (HTML, several JS
    modules, CSS, auth/config/viewport-list API calls, ...), so paying a full
    handshake per request compounds badly: reported live as TEE's UI taking
    "several minutes" to even load through a gpu-box deploy (see
    deploy-compute.sh) sitting on the same network as the hosted server --
    geography wasn't the explanation, repeated handshakes were. Reusing one
    Session keeps the connection alive via requests' pooled HTTPAdapter.
    """
    if not _hosted_url:
        return jsonify({"error": "No --hosted URL configured"}), 502

    target = f"{_hosted_url}/{path}"
    if request.query_string:
        target += f"?{request.query_string.decode()}"

    # Forward headers (skip hop-by-hop)
    skip = {"host", "content-length", "transfer-encoding", "connection"}
    headers = {k: v for k, v in request.headers if k.lower() not in skip}

    try:
        resp = _proxy_session.request(
            method=request.method,
            url=target,
            headers=headers,
            data=request.get_data(),
            cookies=request.cookies,
            stream=True,
            timeout=300,
        )
    except requests.ConnectionError:
        return jsonify({"error": f"Cannot reach hosted server at {_hosted_url}"}), 502
    except requests.Timeout:
        return jsonify({"error": "Hosted server timed out"}), 504

    # Stream response back
    proxy_headers = {}
    for k, v in resp.headers.items():
        if k.lower() not in (
            "content-encoding",
            "content-length",
            "transfer-encoding",
            "connection",
        ):
            proxy_headers[k] = v

    return Response(
        resp.iter_content(chunk_size=8192),
        status=resp.status_code,
        headers=proxy_headers,
    )


# ── Helpers ──


def _get_version():
    try:
        from tessera_eval import __version__

        return __version__
    except Exception:
        return "unknown"


# ── CLI entry point ──


def main():
    global _hosted_url

    parser = argparse.ArgumentParser(
        description="TEE compute server — run ML evaluation locally, proxy data from hosted server",
    )
    parser.add_argument(
        "--hosted",
        default="https://tee.cl.cam.ac.uk",
        help="URL of the hosted TEE server for data/UI (default: https://tee.cl.cam.ac.uk)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8001,
        help="Port to serve on (default: 8001)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind to (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run in Flask debug mode (auto-reload, verbose errors)",
    )
    args = parser.parse_args()

    _hosted_url = args.hosted.rstrip("/")

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    logger.info("TEE Compute Server")
    logger.info("  Hosted server: %s", _hosted_url)
    logger.info("  Listening on:  http://%s:%d", args.host, args.port)
    logger.info("")
    logger.info("Open http://localhost:%d in your browser", args.port)

    if args.debug:
        app.run(host=args.host, port=args.port, debug=True)
    else:
        from waitress import serve

        serve(app, host=args.host, port=args.port, threads=4, channel_timeout=7200)


if __name__ == "__main__":
    main()
