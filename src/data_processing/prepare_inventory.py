"""
Prepare the landslide inventory dataset for model training.

Sources:
  - NBRO landslide database (2010-2024): 387 shallow translational,
    91 debris flows, 50 rotational, 24 rock falls
  - Sentinel-1 SAR coherence change detection (2016, 2017, 2020)
  - Field verification surveys (2023-2024, n=120 subset)

Total inventory: 552 landslide points + 552 non-landslide points = 1104
Split: 70% train (n=772) / 30% test (n=332), stratified

Author: Prasad Nimantha Madusanka Ukwatta Hewage
Contact: pnmadusanka@lincoln.edu.my
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split


DATA_DIR = Path(__file__).parent.parent.parent / "data"
PROCESSED_DIR = DATA_DIR / "processed"

STUDY_BOUNDS = {
    "lat_min": 6.40,
    "lat_max": 6.90,
    "lon_min": 80.20,
    "lon_max": 80.75,
}


def load_nbro_database(nbro_path):
    """Load and standardize the NBRO landslide records."""
    df = pd.read_csv(nbro_path)

    required_cols = ["latitude", "longitude", "date", "type"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    df["date"] = pd.to_datetime(df["date"])
    df = df[(df["date"].dt.year >= 2010) & (df["date"].dt.year <= 2024)]

    df["source"] = "NBRO"
    return df[["latitude", "longitude", "date", "type", "source"]]


def detect_landslides_sar(pre_event_path, post_event_path, coherence_threshold=0.3):
    """
    Detect potential landslide locations from Sentinel-1 SAR
    coherence change between pre- and post-event acquisitions.
    """
    import rasterio

    with rasterio.open(pre_event_path) as src:
        pre_coh = src.read(1)
        transform = src.transform
    with rasterio.open(post_event_path) as src:
        post_coh = src.read(1)

    coh_change = pre_coh - post_coh
    detected = coh_change > coherence_threshold

    locations = []
    rows, cols = np.where(detected)
    for r, c in zip(rows, cols):
        lon, lat = rasterio.transform.xy(transform, r, c)
        locations.append({
            "latitude": lat,
            "longitude": lon,
            "type": "SAR-detected",
            "source": "Sentinel-1",
        })

    return pd.DataFrame(locations)


def generate_non_landslide_points(dem_path, landslide_df, n_points,
                                   min_distance_m=500, bounds=None):
    """
    Generate non-landslide points sampled across ALL terrain types
    within the study area, maintaining a minimum buffer distance from
    documented landslide locations.

    Unlike approaches that restrict negatives to flat terrain (which
    creates trivially separable classes), sampling from the full
    geomorphological range produces more realistic and challenging
    training data (Reichenbach et al. 2018).
    """
    import rasterio

    if bounds is None:
        bounds = STUDY_BOUNDS

    with rasterio.open(dem_path) as src:
        dem = src.read(1).astype(np.float32)
        transform = src.transform
        nodata = src.nodata

    ls_coords = landslide_df[["latitude", "longitude"]].values
    dist_deg = min_distance_m / 111000.0

    non_ls_points = []
    attempts = 0
    max_attempts = n_points * 200

    rng = np.random.default_rng(seed=42)

    while len(non_ls_points) < n_points and attempts < max_attempts:
        lat = rng.uniform(bounds["lat_min"], bounds["lat_max"])
        lon = rng.uniform(bounds["lon_min"], bounds["lon_max"])

        col_idx = int((lon - transform[2]) / transform[0])
        row_idx = int((lat - transform[5]) / transform[4])

        if not (0 <= row_idx < dem.shape[0] and 0 <= col_idx < dem.shape[1]):
            attempts += 1
            continue

        elev = dem[row_idx, col_idx]
        if nodata is not None and elev == nodata:
            attempts += 1
            continue

        if elev < 10:
            attempts += 1
            continue

        dists = np.sqrt(
            (ls_coords[:, 0] - lat)**2 + (ls_coords[:, 1] - lon)**2
        )
        if np.all(dists > dist_deg):
            non_ls_points.append({
                "latitude": lat,
                "longitude": lon,
                "row": row_idx,
                "col": col_idx,
                "label": 0,
            })

        attempts += 1

    print(f"Generated {len(non_ls_points)} non-landslide points "
          f"({attempts} attempts)")
    return pd.DataFrame(non_ls_points)


def prepare_dataset(landslide_df, non_landslide_df, test_ratio=0.3):
    """
    Combine landslide and non-landslide samples and perform
    stratified train-test split (70/30).
    """
    ls = landslide_df.copy()
    ls["label"] = 1

    nls = non_landslide_df.copy()
    nls["label"] = 0

    combined = pd.concat([ls, nls], ignore_index=True)
    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

    train_df, test_df = train_test_split(
        combined,
        test_size=test_ratio,
        stratify=combined["label"],
        random_state=42
    )

    print(f"Total samples: {len(combined)}")
    print(f"  Landslide: {(combined['label'] == 1).sum()}")
    print(f"  Non-landslide: {(combined['label'] == 0).sum()}")
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")

    return train_df, test_df


def main():
    """Run the inventory preparation pipeline."""
    print("Landslide Inventory Preparation Pipeline")
    print("=" * 50)
    print()
    print("Steps:")
    print("  1. Load NBRO database records (2010-2024)")
    print("  2. Run SAR coherence change detection for 2016/2017/2020")
    print("  3. Merge and deduplicate landslide locations")
    print("  4. Generate balanced non-landslide points (all terrain, 500m buffer)")
    print("  5. Stratified train-test split (70/30)")
    print()
    print("Expected output: 552 LS + 552 non-LS = 1104 total samples")
    print("Configure input paths and run.")


if __name__ == "__main__":
    main()
