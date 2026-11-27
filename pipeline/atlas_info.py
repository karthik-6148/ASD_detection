
from functools import lru_cache

import numpy as np
import pandas as pd
import nibabel as nib

from pipeline.roi_extraction import get_atlas_and_masker


@lru_cache(maxsize=1)
def get_atlas_info():
    atlas, _ = get_atlas_and_masker()

    # Map each atlas ROI ID to its anatomical name.
    # Example: 2001 -> Precentral_L
    label_map = {
        int(roi_id): str(name)
        for roi_id, name in zip(atlas.indices, atlas.labels)
    }

    atlas_img = nib.load(atlas.maps)
    data = np.asarray(atlas_img.get_fdata())
    affine = atlas_img.affine

    roi_ids = sorted(
        int(value)
        for value in np.unique(data)
        if value > 0
    )

    roi_names = []
    coordinates = []

    for roi_id in roi_ids:
        voxel_coords = np.argwhere(data == roi_id)

        if len(voxel_coords) == 0:
            continue

        center_voxel = voxel_coords.mean(axis=0)
        center_world = affine @ np.append(center_voxel, 1)

        coordinates.append(center_world[:3])
        roi_names.append(label_map.get(roi_id, f"ROI {roi_id}"))

    if len(roi_names) != 116:
        raise ValueError(
            f"Expected 116 atlas regions, found {len(roi_names)}."
        )

    return pd.DataFrame({
        "roi_id": roi_ids,
        "roi_name": roi_names,
        "x": np.array(coordinates)[:, 0],
        "y": np.array(coordinates)[:, 1],
        "z": np.array(coordinates)[:, 2],
    })
