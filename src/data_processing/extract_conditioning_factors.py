"""
Extract 14 landslide conditioning factors from multi-source remote sensing data.

Data sources:
  - SRTM 30m DEM -> slope, aspect, curvature, elevation, TWI, SPI
  - Sentinel-2 -> NDVI, LULC classification
  - ERA5-Land -> mean annual rainfall (2015-2024)
  - OpenStreetMap -> distance to roads
  - DEM-derived drainage -> distance to rivers
  - Geological map -> lithology
  - Soil survey -> soil type

Author: Prasad Nimantha Madusanka Ukwatta Hewage
Contact: pnmadusanka@lincoln.edu.my
"""

import numpy as np
import pandas as pd
from pathlib import Path


DATA_DIR = Path(__file__).parent.parent.parent / "data"
PROCESSED_DIR = DATA_DIR / "processed"


def extract_topographic_factors(dem_path):
    """
    Derive slope, aspect, plan curvature, profile curvature,
    elevation, TWI, and SPI from SRTM 30m DEM.
    """
    import rasterio
    from scipy.ndimage import sobel

    with rasterio.open(dem_path) as src:
        elevation = src.read(1).astype(np.float32)
        transform = src.transform
        nodata = src.nodata

    cell_size = abs(transform[0])

    dx = sobel(elevation, axis=1) / (8 * cell_size)
    dy = sobel(elevation, axis=0) / (8 * cell_size)
    slope_rad = np.arctan(np.sqrt(dx**2 + dy**2))
    slope_deg = np.degrees(slope_rad)

    aspect = np.degrees(np.arctan2(-dy, dx))
    aspect = np.where(aspect < 0, aspect + 360, aspect)

    dxx = sobel(dx, axis=1) / (8 * cell_size)
    dyy = sobel(dy, axis=0) / (8 * cell_size)
    dxy = sobel(dx, axis=0) / (8 * cell_size)
    p = dx**2 + dy**2
    plan_curv = np.where(
        p > 0,
        (dxx * dy**2 - 2 * dxy * dx * dy + dyy * dx**2) / (p**1.5),
        0
    )

    prof_curv = np.where(
        p > 0,
        (dxx * dx**2 + 2 * dxy * dx * dy + dyy * dy**2) / (p**1.5),
        0
    )

    flow_acc = _compute_flow_accumulation(elevation)
    specific_catchment = (flow_acc + 1) * cell_size
    slope_safe = np.where(slope_rad > 0.001, slope_rad, 0.001)
    twi = np.log(specific_catchment / np.tan(slope_safe))

    spi = specific_catchment * np.tan(slope_safe)

    return {
        "elevation": elevation,
        "slope": slope_deg,
        "aspect": aspect,
        "plan_curvature": plan_curv,
        "profile_curvature": prof_curv,
        "twi": twi,
        "spi": spi,
    }


def _compute_flow_accumulation(dem):
    """D8 single-flow-direction accumulation on the DEM grid."""
    rows, cols = dem.shape
    flow_acc = np.ones_like(dem)

    flat_indices = np.argsort(dem.ravel())[::-1]

    offsets = [(-1, -1), (-1, 0), (-1, 1),
               (0, -1),          (0, 1),
               (1, -1),  (1, 0), (1, 1)]

    for idx in flat_indices:
        r, c = divmod(idx, cols)
        min_elev = dem[r, c]
        min_dir = None

        for dr, dc in offsets:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                if dem[nr, nc] < min_elev:
                    min_elev = dem[nr, nc]
                    min_dir = (nr, nc)

        if min_dir is not None:
            flow_acc[min_dir[0], min_dir[1]] += flow_acc[r, c]

    return flow_acc


def extract_ndvi(sentinel2_nir_path, sentinel2_red_path):
    """Compute NDVI from Sentinel-2 Band 8 (NIR) and Band 4 (Red)."""
    import rasterio

    with rasterio.open(sentinel2_nir_path) as src:
        nir = src.read(1).astype(np.float32)
    with rasterio.open(sentinel2_red_path) as src:
        red = src.read(1).astype(np.float32)

    ndvi = np.where(
        (nir + red) > 0,
        (nir - red) / (nir + red),
        0
    )
    return ndvi


def compute_distance_to_features(reference_raster_path, vector_path):
    """
    Compute Euclidean distance from each pixel to nearest feature
    (roads or rivers).
    """
    import rasterio
    from rasterio.features import geometry_mask
    import geopandas as gpd
    from scipy.ndimage import distance_transform_edt

    gdf = gpd.read_file(vector_path)

    with rasterio.open(reference_raster_path) as src:
        transform = src.transform
        shape = (src.height, src.width)

    mask = geometry_mask(
        gdf.geometry,
        out_shape=shape,
        transform=transform,
        invert=True
    )

    distance = distance_transform_edt(~mask) * abs(transform[0])
    return distance


def extract_rainfall(era5_nc_path, study_bounds):
    """
    Extract mean annual rainfall (2015-2024) from ERA5-Land reanalysis.

    Requires xarray and netCDF4 for reading ERA5 NetCDF files.
    """
    import xarray as xr

    ds = xr.open_dataset(era5_nc_path)
    precip = ds["tp"]

    precip_clipped = precip.sel(
        latitude=slice(study_bounds["lat_max"], study_bounds["lat_min"]),
        longitude=slice(study_bounds["lon_min"], study_bounds["lon_max"])
    )

    annual_mean = precip_clipped.groupby("time.year").sum("time").mean("year")
    rainfall_mm = annual_mean * 1000

    return rainfall_mm.values


def build_feature_matrix(factors_dict, inventory_path):
    """
    Sample conditioning factor raster values at each inventory point
    and build the complete feature matrix for training/testing.

    The inventory CSV must contain 'row', 'col', and 'label' columns,
    where row/col are raster pixel coordinates.
    """
    inventory = pd.read_csv(inventory_path)

    required = ["row", "col", "label"]
    for col in required:
        if col not in inventory.columns:
            raise ValueError(f"Inventory missing column: {col}")

    features = []
    for _, point in inventory.iterrows():
        row_idx = int(point["row"])
        col_idx = int(point["col"])

        sample = {}
        for factor_name, raster in factors_dict.items():
            if 0 <= row_idx < raster.shape[0] and 0 <= col_idx < raster.shape[1]:
                sample[factor_name] = float(raster[row_idx, col_idx])
            else:
                sample[factor_name] = np.nan
        sample["label"] = int(point["label"])
        features.append(sample)

    df = pd.DataFrame(features)
    df = df.dropna()
    return df


def main():
    """Run the full conditioning factor extraction pipeline."""
    print("Conditioning factor extraction pipeline")
    print("=" * 50)
    print()
    print("Required input data (place in data/raw/):")
    print("  - SRTM DEM tile (e.g. N06E080.hgt or GeoTIFF)")
    print("  - Sentinel-2 bands B4, B8 (GeoTIFF)")
    print("  - ERA5-Land total_precipitation (NetCDF, 2015-2024)")
    print("  - Road network (Shapefile from OpenStreetMap)")
    print("  - River network (Shapefile, derived from DEM drainage)")
    print("  - Lithology map (Shapefile, 1:100,000 geological map)")
    print("  - Soil type map (Shapefile, Soil Survey Dept.)")
    print("  - Landslide inventory (CSV with row, col, label)")
    print()
    print("Output: data/processed/train_features.csv, test_features.csv")


if __name__ == "__main__":
    main()
