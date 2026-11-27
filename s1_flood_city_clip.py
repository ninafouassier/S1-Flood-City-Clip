#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations

import math
import os
import shutil
import sqlite3
import sys
import time
import unicodedata
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import ee
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask, shapes
from rasterio.transform import from_bounds as rio_from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds
import requests

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

# === CONFIG-BEGIN ===========================================================
CONFIG = {
    "study_name": "Casablanca_S1_Flood",
    "output_dir_name": "Casablanca_S1_Flood_output",
    "region_label": "Casablanca — Sentinel-1 SAR Flood Monitoring (VV)",
    "bbox_wgs84": [-7.75, 33.48, -7.48, 33.65],
    "metric_epsg": "EPSG:32629",
    "before_period": ("2020-12-15", "2021-01-03"),
    "after_period":  ("2021-01-04", "2021-01-20"),

    # Fichier local (.gpkg, .geojson, .shp) optionnel ; sinon geoBoundaries via API
    "admin_layer_path": None,
    "country_iso3": "MAR",
    "admin_level": "ADM2",
    "target_city": "Casablanca",  # ex. "Casablanca", "Tangier" ou None pour toute la bbox

    "ee_project": "macro-climber-492714-i9",
    "resolution_m": 20,
    "orbit_pass": "DESCENDING",
    "water_db_thresh": -14.0,
    "land_db_thresh": -10.0,
    "use_random_forest": True,
    "rf_trees": 100,
    "rf_max_depth": 10,
    "dpi": 240,
    "delete_previous_outputs": True,
}
# === CONFIG-END =============================================================

T0 = time.monotonic()


def log(msg: str) -> None:
    dt = time.monotonic() - T0
    now = datetime.now().strftime("%H:%M:%S")
    print(f"[{now} | +{dt:6.1f}s] {msg}", flush=True)


def normalize_text(val: str) -> str:
    txt = unicodedata.normalize("NFKD", str(val)).encode("ascii", "ignore").decode("ascii")
    return " ".join(txt.lower().strip().split())


def prepare_central_output_dir(script_dir: Path, study_name: str, out_dir: Path, wipe_previous: bool) -> None:
    """Supprime les anciens dossiers/BDD et crée un dossier de sortie unique et propre."""
    if wipe_previous:
        if out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)
        for old_dir in script_dir.glob(f"{study_name}_*"):
            if old_dir.is_dir():
                shutil.rmtree(old_dir, ignore_errors=True)
        for stray_gpkg in script_dir.glob(f"{study_name}*.gpkg"):
            stray_gpkg.unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)


# --- 0. STANDALONE PYQGIS INITIALIZATION ---
log("Initializing standalone PyQGIS and Processing...")
os.environ["QGIS_PREFIX_PATH"] = sys.prefix
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["CPL_LOG"] = "/dev/null"
sys.path.insert(0, os.path.join(sys.prefix, "share", "qgis", "python"))
sys.path.insert(0, os.path.join(sys.prefix, "share", "qgis", "python", "plugins"))

from qgis.core import (
    QgsApplication,
    QgsFeature,
    QgsField,
    QgsFields,
    QgsGeometry,
    QgsProject,
    QgsVectorFileWriter,
    QgsVectorLayer,
    QgsWkbTypes,
)
from qgis.PyQt.QtCore import QMetaType
import processing
from processing.core.Processing import Processing

QgsApplication.setPrefixPath(sys.prefix, True)
qgs = QgsApplication([], False)
qgs.initQgis()
Processing.initialize()
log("PyQGIS ready.")


def init_gee(project_id: str | None) -> None:
    log("Connecting to Google Earth Engine...")
    ee.Initialize(project=project_id) if project_id else ee.Initialize()
    log("Google Earth Engine initialized.")


def download_gee_s1_median(
    aoi_geom: ee.Geometry,
    start_date: str,
    end_date: str,
    scale_m: int,
    crs_code: str,
    orbit_pass: str | None,
    out_tif: Path,
    tmp_dir: Path,
) -> int:
    col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(aoi_geom)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
    )
    if orbit_pass:
        col_orb = col.filter(ee.Filter.eq("orbitProperties_pass", orbit_pass))
        if col_orb.size().getInfo() > 0:
            col = col_orb

    n_imgs = int(col.size().getInfo())
    if n_imgs == 0:
        raise RuntimeError(f"No Sentinel-1 S1_GRD (VV, IW) scenes found ({start_date} to {end_date}).")

    log(f"   {n_imgs} S1 scene(s) found ({start_date} to {end_date}): computing VV median composite...")
    median_vv = col.select("VV").median().clip(aoi_geom).toFloat()
    url = median_vv.getDownloadURL({"scale": scale_m, "crs": crs_code, "region": aoi_geom, "format": "GEO_TIFF"})

    resp = requests.get(url, timeout=180)
    resp.raise_for_status()

    dl_path = tmp_dir / f"{out_tif.stem}_raw"
    if resp.content[:2] == b"PK" or "zip" in resp.headers.get("Content-Type", "").lower():
        zip_path = dl_path.with_suffix(".zip")
        zip_path.write_bytes(resp.content)
        extract_dir = tmp_dir / f"extract_{out_tif.stem}"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
            tifs = sorted(extract_dir.rglob("*.tif"))
            if not tifs:
                raise RuntimeError(f"Empty GEE archive for {out_tif.name}.")
            shutil.move(str(tifs[0]), str(out_tif))
    else:
        raw_tif = dl_path.with_suffix(".tif")
        raw_tif.write_bytes(resp.content)
        shutil.move(str(raw_tif), str(out_tif))

    return n_imgs


def read_aligned_db(tif_path: Path, dst_crs: str, dst_transform, width: int, height: int) -> np.ndarray:
    with rasterio.open(tif_path) as src:
        arr = src.read(1).astype(np.float64)
        out = np.full((height, width), np.nan, dtype=np.float32)
        reproject(
            source=arr,
            destination=out,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
            src_nodata=src.nodata,
            dst_nodata=np.nan,
        )
    return out


def classify_water_mask(db_arr: np.ndarray, water_thresh: float, land_thresh: float, use_rf: bool) -> np.ndarray:
    valid = np.isfinite(db_arr)
    rule_water = valid & (db_arr < water_thresh)
    rule_land = valid & (db_arr > land_thresh)

    if not use_rf or not HAS_SKLEARN:
        return rule_water.astype(np.uint8)

    w_idx = np.argwhere(rule_water)
    l_idx = np.argwhere(rule_land)
    n_each = min(len(w_idx), len(l_idx), 1000)
    if n_each < 50:
        return rule_water.astype(np.uint8)

    rng = np.random.default_rng(123)
    w_sel = w_idx[rng.choice(len(w_idx), size=n_each, replace=False)]
    l_sel = l_idx[rng.choice(len(l_idx), size=n_each, replace=False)]

    X = np.concatenate([db_arr[w_sel[:, 0], w_sel[:, 1]], db_arr[l_sel[:, 0], l_sel[:, 1]]]).reshape(-1, 1)
    y = np.concatenate([np.ones(n_each, dtype=int), np.zeros(n_each, dtype=int)])

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    clf = RandomForestClassifier(
        n_estimators=CONFIG["rf_trees"],
        max_depth=CONFIG["rf_max_depth"],
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_tr, y_tr)
    log(f"   Random Forest trained (validation accuracy = {clf.score(X_te, y_te) * 100.0:.1f}%).")

    mask = np.zeros(db_arr.shape, dtype=np.uint8)
    mask[valid] = clf.predict(db_arr[valid].reshape(-1, 1)).astype(np.uint8)
    return mask


def load_or_fetch_admin_layer(
    admin_layer_path: str | None,
    country_iso3: str,
    admin_level: str,
    target_city: str | None,
    bbox_wgs84: list[float],
    dst_crs: str,
    tmp_dir: Path,
) -> QgsVectorLayer:
    """Charge la couche administrative, filtre dynamiquement sur target_city si renseigné, reprojette et clippe."""
    src_layer: QgsVectorLayer | None = None
    if admin_layer_path:
        p = Path(admin_layer_path)
        if not p.exists():
            raise FileNotFoundError(f"Couche administrative introuvable : {p}")
        src_layer = QgsVectorLayer(str(p), "admin_src", "ogr")
    else:
        try:
            meta_url = f"https://www.geoboundaries.org/api/current/gbOpen/{country_iso3}/{admin_level}/"
            gj_url = requests.get(meta_url, timeout=30).json().get("gjDownloadURL")
            if gj_url:
                gj_path = tmp_dir / f"admin_{country_iso3}_{admin_level}.geojson"
                gj_path.write_bytes(requests.get(gj_url, timeout=60).content)
                src_layer = QgsVectorLayer(str(gj_path), "admin_gb", "ogr")
        except Exception as exc:
            log(f"   geoBoundaries indisponible ({exc}) : repli sur emprise bbox.")

    if src_layer is None or not src_layer.isValid() or src_layer.featureCount() == 0:
        lon_min, lat_min, lon_max, lat_max = bbox_wgs84
        src_layer = QgsVectorLayer("Polygon?crs=EPSG:4326", "admin_bbox", "memory")
        feat = QgsFeature()
        feat.setGeometry(QgsGeometry.fromWkt(
            f"POLYGON(({lon_min} {lat_min}, {lon_max} {lat_min}, {lon_max} {lat_max}, {lon_min} {lat_max}, {lon_min} {lat_min}))"
        ))
        src_layer.dataProvider().addFeature(feat)
        src_layer.updateExtents()

    # Filtrage dynamique sur la ville cible si précisée
    if target_city and src_layer.featureCount() > 0:
        target_norm = normalize_text(target_city)
        name_fields = [
            f.name() for f in src_layer.fields()
            if any(k in f.name().lower() for k in ["name", "nom", "commune", "city", "ville", "libelle"])
        ]
        matched_feats = []
        if name_fields:
            for feat in src_layer.getFeatures():
                vals_norm = [normalize_text(feat[fn]) for fn in name_fields if feat[fn] not in (None, "")]
                if any(target_norm == v or target_norm in v for v in vals_norm):
                    matched_feats.append(feat)

        if matched_feats:
            crs_auth = src_layer.crs().authid() or "EPSG:4326"
            geom_type_str = "MultiPolygon" if QgsWkbTypes.isMultiType(src_layer.wkbType()) else "Polygon"
            filtered = QgsVectorLayer(f"{geom_type_str}?crs={crs_auth}", "admin_city", "memory")
            if not filtered.isValid():
                filtered = QgsVectorLayer(f"Polygon?crs={crs_auth}", "admin_city", "memory")
            filtered.dataProvider().addAttributes(src_layer.fields())
            filtered.updateFields()
            out_m = []
            for mfeat in matched_feats:
                nf = QgsFeature(filtered.fields())
                nf.setGeometry(mfeat.geometry())
                nf.setAttributes(mfeat.attributes())
                out_m.append(nf)
            filtered.dataProvider().addFeatures(out_m)
            filtered.updateExtents()
            log(f"   Filtre ville '{target_city}' : {len(out_m)} entité(s) retenue(s).")
            src_layer = filtered
        else:
            log(f"   Ville '{target_city}' non trouvée dans les attributs : conservation des entités de la bbox.")

    src_crs_auth = src_layer.crs().authid() or "EPSG:4326"
    if src_crs_auth != dst_crs:
        src_layer = processing.run(
            "native:reprojectlayer",
            {"INPUT": src_layer, "TARGET_CRS": dst_crs, "OUTPUT": "memory:"},
        )["OUTPUT"]
    fixed = processing.run("native:fixgeometries", {"INPUT": src_layer, "OUTPUT": "memory:"})["OUTPUT"]

    xmin, ymin, xmax, ymax = transform_bounds("EPSG:4326", dst_crs, *bbox_wgs84)
    bbox_layer = QgsVectorLayer(f"Polygon?crs={dst_crs}", "bbox_filter", "memory")
    bfeat = QgsFeature()
    bfeat.setGeometry(QgsGeometry.fromWkt(f"POLYGON(({xmin} {ymin}, {xmax} {ymin}, {xmax} {ymax}, {xmin} {ymax}, {xmin} {ymin}))"))
    bbox_layer.dataProvider().addFeature(bfeat)
    bbox_layer.updateExtents()

    clipped = processing.run("native:clip", {"INPUT": fixed, "OVERLAY": bbox_layer, "OUTPUT": "memory:"})["OUTPUT"]
    return processing.run("native:fixgeometries", {"INPUT": clipped, "OUTPUT": "memory:"})["OUTPUT"]


def mask_flood_to_admin(
    new_flood: np.ndarray,
    admin_layer: QgsVectorLayer,
    dst_transform,
) -> tuple[np.ndarray, QgsGeometry]:
    """Fusionne les limites administratives en un périmètre unique et masque le raster d'inondation hors limites."""
    dissolved_admin = processing.run(
        "native:dissolve", {"INPUT": admin_layer, "FIELD": [], "OUTPUT": "memory:"}
    )["OUTPUT"]
    admin_union = QgsGeometry()
    for f in dissolved_admin.getFeatures():
        g = f.geometry()
        if g and not g.isEmpty():
            g = g.makeValid() if not g.isGeosValid() else g
            admin_union = g if admin_union.isEmpty() else admin_union.combine(g)

    if admin_union.isEmpty():
        return new_flood, admin_union

    shapes_list = []
    for part in (admin_union.asMultiPolygon() if admin_union.isMultipart() else [admin_union.asPolygon()]):
        if not part:
            continue
        rings = [[(pt.x(), pt.y()) for pt in ring] for ring in part if ring]
        if rings:
            shapes_list.append({"type": "Polygon", "coordinates": rings})

    if not shapes_list:
        return new_flood, admin_union

    outside_mask = geometry_mask(
        geometries=shapes_list,
        out_shape=new_flood.shape,
        transform=dst_transform,
        invert=False,
    )
    masked_flood = np.where(outside_mask, 0, new_flood).astype(np.uint8)
    return masked_flood, admin_union


def compute_territorial_join(
    admin_layer: QgsVectorLayer,
    flood_dissolved_layer: QgsVectorLayer,
    dst_crs: str,
) -> tuple[QgsVectorLayer, list[dict]]:
    name_idx = next(
        (admin_layer.fields().indexOf(c) for c in ["shapeName", "NAME_2", "NAME_1", "name", "NOM", "COMMUNE"] if admin_layer.fields().indexOf(c) != -1),
        -1,
    )
    flood_union = QgsGeometry()
    for f in flood_dissolved_layer.getFeatures():
        g = f.geometry()
        if g and not g.isEmpty():
            g = g.makeValid() if not g.isGeosValid() else g
            flood_union = g if flood_union.isEmpty() else flood_union.combine(g)

    fields = QgsFields()
    for fname, ftype in [
        ("unit_id", QMetaType.Type.QString),
        ("unit_name", QMetaType.Type.QString),
        ("unit_area_ha", QMetaType.Type.Double),
        ("flood_area_m2", QMetaType.Type.Double),
        ("flood_area_ha", QMetaType.Type.Double),
        ("flood_area_km2", QMetaType.Type.Double),
        ("flood_pct", QMetaType.Type.Double),
    ]:
        fields.append(QgsField(fname, ftype))

    joined = QgsVectorLayer(f"MultiPolygon?crs={dst_crs}", "admin_flood_units", "memory")
    dp = joined.dataProvider()
    dp.addAttributes(fields)
    joined.updateFields()

    rows, feats = [], []
    for i, feat in enumerate(admin_layer.getFeatures(), start=1):
        geom = feat.geometry()
        if not geom or geom.isEmpty():
            continue
        geom = geom.makeValid() if not geom.isGeosValid() else geom
        u_m2 = float(geom.area())
        if u_m2 <= 0:
            continue

        f_m2 = 0.0
        if not flood_union.isEmpty() and geom.intersects(flood_union):
            inter = geom.intersection(flood_union)
            if inter and not inter.isEmpty():
                inter = inter.makeValid() if not inter.isGeosValid() else inter
                f_m2 = float(inter.area())

        raw_name = feat.attribute(name_idx) if name_idx != -1 else None
        row = {
            "unit_id": f"UNIT_{i:03d}",
            "unit_name": str(raw_name).strip() if raw_name not in (None, "") else f"Zone_{i:02d}",
            "unit_area_ha": round(u_m2 / 1e4, 2),
            "flood_area_m2": round(f_m2, 1),
            "flood_area_ha": round(f_m2 / 1e4, 2),
            "flood_area_km2": round(f_m2 / 1e6, 4),
            "flood_pct": round((f_m2 / u_m2) * 100.0, 2),
        }
        rows.append(row)

        out_f = QgsFeature(fields)
        out_f.setGeometry(geom)
        out_f.setAttributes(list(row.values()))
        feats.append(out_f)

    dp.addFeatures(feats)
    joined.updateExtents()
    rows.sort(key=lambda r: r["flood_area_ha"], reverse=True)
    return joined, rows


def save_to_geopackage_db(
    gpkg_path: Path,
    run_id: str,
    run_ts: str,
    flood_layer: QgsVectorLayer,
    admin_layer: QgsVectorLayer,
    summary_row: dict,
    admin_rows: list[dict],
) -> None:
    for layer, lname in [(flood_layer, "flood_extent_dissolved"), (admin_layer, "admin_flood_units")]:
        opts = QgsVectorFileWriter.SaveVectorOptions()
        opts.driverName = "GPKG"
        opts.layerName = lname
        opts.actionOnExistingFile = (
            QgsVectorFileWriter.CreateOrOverwriteLayer if gpkg_path.exists() else QgsVectorFileWriter.CreateOrOverwriteFile
        )
        err, msg, *_ = QgsVectorFileWriter.writeAsVectorFormatV3(
            layer, str(gpkg_path), QgsProject.instance().transformContext(), opts
        )
        if err != QgsVectorFileWriter.NoError:
            raise RuntimeError(f"Erreur export couche {lname} : {msg}")

    with sqlite3.connect(gpkg_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS runs_log (
                run_id TEXT PRIMARY KEY, run_timestamp_utc TEXT, study_name TEXT, region_label TEXT,
                target_city TEXT, crs TEXT, resolution_m REAL, before_start TEXT, before_end TEXT,
                after_start TEXT, after_end TEXT, scenes_before INTEGER, scenes_after INTEGER,
                water_db_thresh REAL, use_random_forest INTEGER, flooded_pixels INTEGER,
                flooded_polygons INTEGER, flooded_area_ha REAL, flooded_area_km2 REAL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS admin_run_metrics (
                run_id TEXT, unit_id TEXT, unit_name TEXT, unit_area_ha REAL,
                flood_area_m2 REAL, flood_area_ha REAL, flood_area_km2 REAL, flood_pct REAL,
                PRIMARY KEY (run_id, unit_id)
            )
        """)
        conn.execute(
            "INSERT OR REPLACE INTO runs_log VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                run_id, run_ts, summary_row["study_name"], summary_row["region_label"],
                summary_row["target_city"], summary_row["crs"], summary_row["resolution_m"],
                summary_row["before_start"], summary_row["before_end"], summary_row["after_start"],
                summary_row["after_end"], summary_row["scenes_before"], summary_row["scenes_after"],
                summary_row["water_db_thresh"], int(summary_row["use_random_forest"]),
                summary_row["flooded_pixels"], summary_row["flooded_polygons"],
                summary_row["flooded_area_ha"], summary_row["flooded_area_km2"],
            ),
        )
        conn.executemany(
            "INSERT OR REPLACE INTO admin_run_metrics VALUES (?,?,?,?,?,?,?,?)",
            [(run_id, r["unit_id"], r["unit_name"], r["unit_area_ha"], r["flood_area_m2"], r["flood_area_ha"], r["flood_area_km2"], r["flood_pct"]) for r in admin_rows],
        )
        conn.commit()


def add_metric_scalebar(ax, xmin: float, xmax: float, ymin: float, ymax: float, km: int = 3) -> None:
    xspan, yspan = xmax - xmin, ymax - ymin
    L = km * 1000.0
    if L > xspan * 0.35:
        km = max(1, int((xspan * 0.25) // 1000))
        L = km * 1000.0
    sx, sy, h = xmin + xspan * 0.04, ymin + yspan * 0.05, yspan * 0.015
    ax.add_patch(Rectangle((sx - xspan * 0.012, sy - yspan * 0.045), L + xspan * 0.024, h + yspan * 0.062, facecolor="white", alpha=0.88, edgecolor="none", zorder=10))
    for k in range(2):
        ax.add_patch(Rectangle((sx + k * L / 2.0, sy), L / 2.0, h, facecolor="#132238" if k == 0 else "white", edgecolor="#132238", linewidth=0.65, zorder=11))
    for frac, label in ((0.0, "0"), (0.5, f"{km / 2:g}"), (1.0, f"{km} km")):
        ax.text(sx + frac * L, sy - yspan * 0.008, label, fontsize=7.5, ha="center", va="top", color="#132238", zorder=12)


def add_north_arrow(ax) -> None:
    ax.annotate("", xy=(0.95, 0.94), xytext=(0.95, 0.87), xycoords="axes fraction", arrowprops=dict(arrowstyle="-|>", color="#132238", lw=1.6, mutation_scale=13), zorder=12)
    ax.text(0.95, 0.958, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#132238", zorder=12)


try:
    init_gee(CONFIG["ee_project"])

    script_dir = Path(__file__).resolve().parent
    out_dir = script_dir / CONFIG["output_dir_name"]
    prepare_central_output_dir(script_dir, CONFIG["study_name"], out_dir, CONFIG["delete_previous_outputs"])

    gpkg_path = out_dir / f"{CONFIG['study_name']}_db.gpkg"
    tmp_dir = out_dir / "_tmp_gee"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"RUN_{stamp}_{uuid.uuid4().hex[:6]}"
    run_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    log(f"Run ID: {run_id} | Central output directory: {out_dir}")

    # --- 1. METRIC EXTENT ---
    dst_crs = CONFIG["metric_epsg"]
    lon_min, lat_min, lon_max, lat_max = CONFIG["bbox_wgs84"]
    aoi_ee = ee.Geometry.Rectangle([lon_min, lat_min, lon_max, lat_max])
    xmin, ymin, xmax, ymax = transform_bounds("EPSG:4326", dst_crs, *CONFIG["bbox_wgs84"])
    res = float(CONFIG["resolution_m"])
    width, height = max(10, int(math.ceil((xmax - xmin) / res))), max(10, int(math.ceil((ymax - ymin) / res)))
    xmax, ymin = xmin + width * res, ymax - height * res
    dst_transform = rio_from_bounds(xmin, ymin, xmax, ymax, width, height)

    # --- 2. GEE COMPOSITES & CHANGE DETECTION + ADMIN MASK ---
    pre_raw_tif, post_raw_tif = tmp_dir / "gee_pre_vv.tif", tmp_dir / "gee_post_vv.tif"
    n_pre = download_gee_s1_median(aoi_ee, CONFIG["before_period"][0], CONFIG["before_period"][1], int(res), dst_crs, CONFIG["orbit_pass"], pre_raw_tif, tmp_dir)
    n_post = download_gee_s1_median(aoi_ee, CONFIG["after_period"][0], CONFIG["after_period"][1], int(res), dst_crs, CONFIG["orbit_pass"], post_raw_tif, tmp_dir)

    pre_db = read_aligned_db(pre_raw_tif, dst_crs, dst_transform, width, height)
    post_db = read_aligned_db(post_raw_tif, dst_crs, dst_transform, width, height)
    pre_water = classify_water_mask(pre_db, CONFIG["water_db_thresh"], CONFIG["land_db_thresh"], False)
    post_water = classify_water_mask(post_db, CONFIG["water_db_thresh"], CONFIG["land_db_thresh"], CONFIG["use_random_forest"])
    raw_new_flood = ((post_water == 1) & (pre_water == 0)).astype(np.uint8)

    admin_layer = load_or_fetch_admin_layer(
        CONFIG["admin_layer_path"], CONFIG["country_iso3"], CONFIG["admin_level"],
        CONFIG["target_city"], CONFIG["bbox_wgs84"], dst_crs, tmp_dir,
    )
    new_flood, admin_union = mask_flood_to_admin(raw_new_flood, admin_layer, dst_transform)
    n_flood_px = int(np.sum(new_flood == 1))
    log(f"Step 2/4 complete: {n_flood_px} newly inundated pixels inside administrative boundary.")

    # --- 3. PYQGIS GEOPROCESSING, CLIP TO ADMIN, TERRITORIAL JOIN & GEOPACKAGE DB ---
    geoms_wkb = [geom for geom, val in shapes(new_flood, mask=(new_flood == 1), transform=dst_transform) if int(val) == 1]
    if geoms_wkb:
        mem_layer = QgsVectorLayer(f"Polygon?crs={dst_crs}", "flood_raw", "memory")
        feats_qgis = []
        for g_dict in geoms_wkb:
            rings = g_dict["coordinates"]
            if not rings:
                continue
            ext = ", ".join(f"{pt[0]} {pt[1]}" for pt in rings[0])
            holes = "".join(", (" + ", ".join(f"{pt[0]} {pt[1]}" for pt in h) + ")" for h in rings[1:])
            qgeom = QgsGeometry.fromWkt(f"POLYGON (({ext}){holes})")
            if not qgeom.isEmpty():
                ft = QgsFeature()
                ft.setGeometry(qgeom.makeValid() if not qgeom.isGeosValid() else qgeom)
                feats_qgis.append(ft)
        mem_layer.dataProvider().addFeatures(feats_qgis)
        mem_layer.updateExtents()
        fixed = processing.run("native:fixgeometries", {"INPUT": mem_layer, "OUTPUT": "memory:"})["OUTPUT"]
        dissolved = processing.run("native:dissolve", {"INPUT": fixed, "FIELD": [], "OUTPUT": "memory:"})["OUTPUT"]

        admin_diss_layer = QgsVectorLayer(f"Polygon?crs={dst_crs}", "admin_diss", "memory")
        if not admin_union.isEmpty():
            af = QgsFeature()
            af.setGeometry(admin_union)
            admin_diss_layer.dataProvider().addFeature(af)
            admin_diss_layer.updateExtents()
            v_out = processing.run("native:clip", {"INPUT": dissolved, "OVERLAY": admin_diss_layer, "OUTPUT": "memory:"})["OUTPUT"]
            v_out = processing.run("native:fixgeometries", {"INPUT": v_out, "OUTPUT": "memory:"})["OUTPUT"]
        else:
            v_out = dissolved

        flood_area_m2 = sum(f.geometry().area() for f in v_out.getFeatures())
        flood_area_km2, flood_area_ha, n_polys = flood_area_m2 / 1e6, flood_area_m2 / 1e4, v_out.featureCount()
    else:
        v_out = QgsVectorLayer(f"Polygon?crs={dst_crs}", "flood_dissolved", "memory")
        flood_area_km2 = flood_area_ha = 0.0
        n_polys = 0

    admin_joined_layer, admin_rows = compute_territorial_join(admin_layer, v_out, dst_crs)

    summary_row = {
        "run_id": run_id, "study_name": CONFIG["study_name"], "region_label": CONFIG["region_label"],
        "target_city": CONFIG["target_city"] or "ALL_BBOX", "crs": dst_crs, "resolution_m": res,
        "before_start": CONFIG["before_period"][0], "before_end": CONFIG["before_period"][1],
        "after_start": CONFIG["after_period"][0], "after_end": CONFIG["after_period"][1],
        "scenes_before": n_pre, "scenes_after": n_post, "water_db_thresh": CONFIG["water_db_thresh"],
        "use_random_forest": CONFIG["use_random_forest"], "flooded_pixels": n_flood_px,
        "flooded_polygons": n_polys, "flooded_area_ha": round(flood_area_ha, 2), "flooded_area_km2": round(flood_area_km2, 3),
    }
    save_to_geopackage_db(gpkg_path, run_id, run_ts, v_out, admin_joined_layer, summary_row, admin_rows)
    pd.DataFrame([summary_row]).to_csv(out_dir / f"{CONFIG['study_name']}_summary.csv", index=False)
    pd.DataFrame(admin_rows).to_csv(out_dir / f"{CONFIG['study_name']}_admin_joined.csv", index=False)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    log(f"Step 3/4 complete: {flood_area_km2:.2f} km² ({flood_area_ha:.1f} ha) -> {gpkg_path}")

    # --- 4. 4-PANEL MATPLOTLIB FIGURE ---
    INK, MUTED, PAPER = "#132238", "#5a677d", "#f7f5ef"
    _avail = {f.name for f in font_manager.fontManager.ttflist}
    for _fam in ("Inter", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"):
        if _fam in _avail:
            plt.rcParams["font.family"] = _fam
            break

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 11.6), facecolor=PAPER)
    fig.subplots_adjust(left=0.07, right=0.96, top=0.84, bottom=0.13, wspace=0.22, hspace=0.34)
    pre_str = f"{CONFIG['before_period'][0]} to {CONFIG['before_period'][1]}"
    post_str = f"{CONFIG['after_period'][0]} to {CONFIG['after_period'][1]}"
    city_lbl = CONFIG["target_city"] or "Admin Boundary"

    fig.text(0.07, 0.945, f"Sentinel-1 SAR Flood Mapping — {CONFIG['region_label']}", fontsize=17, fontweight="bold", color=INK)
    fig.text(0.07, 0.913, f"Scope: {city_lbl} · CRS: {dst_crs} · Resolution: {res:.0f} m · Newly inundated area: {flood_area_km2:.2f} km²", fontsize=10.5, color=MUTED)

    extent_m = (xmin, xmax, ymin, ymax)
    sar_vmin, sar_vmax = -24.0, -4.0

    def style_panel(ax, title: str, subtitle: str) -> None:
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK, pad=22)
        ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom", ha="left")
        ax.tick_params(labelsize=8, colors=MUTED)
        ax.ticklabel_format(style="plain", useOffset=False)
        for sp in ax.spines.values():
            sp.set_edgecolor("#cbd5e1")
        add_metric_scalebar(ax, xmin, xmax, ymin, ymax, km=3)
        add_north_arrow(ax)

    im1 = axes[0, 0].imshow(pre_db, extent=extent_m, cmap="gray", vmin=sar_vmin, vmax=sar_vmax, origin="upper")
    style_panel(axes[0, 0], "1. Pre-Flood SAR VV Composite", f"Median ({pre_str}, {n_pre} scenes)")
    fig.colorbar(im1, ax=axes[0, 0], fraction=0.04, pad=0.02).set_label("σ⁰ (dB)", fontsize=8.5, color=MUTED)

    im2 = axes[0, 1].imshow(post_db, extent=extent_m, cmap="gray", vmin=sar_vmin, vmax=sar_vmax, origin="upper")
    style_panel(axes[0, 1], "2. Post-Flood SAR VV Composite", f"Median ({post_str}, {n_post} scenes)")
    fig.colorbar(im2, ax=axes[0, 1], fraction=0.04, pad=0.02).set_label("σ⁰ (dB)", fontsize=8.5, color=MUTED)

    axes[1, 0].imshow(post_water, extent=extent_m, cmap=ListedColormap(["#d9e2ec", "#1d4ed8"]), vmin=0, vmax=1, origin="upper")
    style_panel(axes[1, 0], "3. Post-Flood Water Mask", "SAR VV classification (water vs. land)")
    axes[1, 0].legend(
        handles=[Patch(facecolor="#d9e2ec", edgecolor="#94a3b8", label="Land / non-water"), Patch(facecolor="#1d4ed8", edgecolor="#1e3a8a", label="Detected water")],
        loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.5,
    )

    axes[1, 1].imshow(new_flood, extent=extent_m, cmap=ListedColormap(["#f8fafc", "#b91c1c"]), vmin=0, vmax=1, origin="upper")
    style_panel(axes[1, 1], f"4. Change Detection ({flood_area_km2:.2f} km²)", f"Masked to {city_lbl}: (Post = Water) AND (Pre ≠ Water)")
    axes[1, 1].legend(
        handles=[Patch(facecolor="#f8fafc", edgecolor="#cbd5e1", label="No new inundation"), Patch(facecolor="#b91c1c", edgecolor="#7f1d1d", label=f"New inundation ({flood_area_km2:.2f} km²)")],
        loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.5,
    )

    top_unit = admin_rows[0]["unit_name"] if admin_rows else "N/A"
    top_ha = admin_rows[0]["flood_area_ha"] if admin_rows else 0.0
    fig.text(0.07, 0.048, f"Estimated newly inundated area ({city_lbl}): {flood_area_km2:.2f} km² ({flood_area_ha:.1f} ha, {n_flood_px:,} px at {res:.0f} m in {dst_crs}) — Top unit: {top_unit} ({top_ha:.1f} ha).", fontsize=10.2, fontweight="bold", color=INK)
    fig.text(0.07, 0.018, f"Sources: Copernicus Sentinel-1 GRD (GEE) · PyQGIS & GeoPackage DB ({gpkg_path.name}) · Python/Matplotlib", fontsize=8.5, color=MUTED)

    stem = out_dir / f"01_{CONFIG['study_name']}_S1_Flood"
    fig.savefig(f"{stem}.png", dpi=CONFIG["dpi"], facecolor=fig.get_facecolor())
    fig.savefig(f"{stem}.pdf", facecolor=fig.get_facecolor())
    plt.close(fig)
    log(f"Step 4/4 complete. Outputs saved to: {out_dir}")
finally:
    qgs.exitQgis()
    log("PyQGIS session closed.")
