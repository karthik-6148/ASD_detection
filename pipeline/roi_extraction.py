# from functools import lru_cache
# from pathlib import Path

# import requests
# from nilearn.datasets import fetch_atlas_aal
# from nilearn.maskers import NiftiLabelsMasker


# _AAL_SPM12_OSF_URL = "https://osf.io/s94qg/download"


# def _fetch_aal_spm12_atlas():
#     try:
#         return fetch_atlas_aal(version="SPM12")
#     except requests.exceptions.ConnectionError as gin_error:
#         from nilearn.datasets._utils import fetch_files, get_dataset_dir

#         dataset_dir = get_dataset_dir("aal_SPM12")
#         files = [
#             (Path("aal", "atlas", name), _AAL_SPM12_OSF_URL, {"uncompress": True})
#             for name in ("AAL.nii", "AAL.xml")
#         ]
#         try:
#             fetch_files(dataset_dir, files)
#         except requests.exceptions.RequestException as osf_error:
#             raise RuntimeError(
#                 "Could not download the AAL SPM12 atlas from GIN or its OSF "
#                 "mirror. Check your internet connection, proxy, or firewall."
#             ) from osf_error
#         return fetch_atlas_aal(version="SPM12")


# @lru_cache(maxsize=1)
# def _get_masker():
#     atlas = _fetch_aal_spm12_atlas()
#     return NiftiLabelsMasker(labels_img=atlas.maps, standardize=False)


# def extract_roi_timeseries(fmri_img):
#     roi_timeseries = _get_masker().fit_transform(fmri_img)

#     if roi_timeseries.shape[1] != 116:
#         raise ValueError("Expected 116 ROI regions")

#     return roi_timeseries

from functools import lru_cache

import numpy as np
from nilearn.datasets import fetch_atlas_aal
from nilearn.maskers import NiftiLabelsMasker


@lru_cache(maxsize=1)
def get_atlas_and_masker():
    # Classic AAL atlas (116 regions), not AAL3v2
    atlas = fetch_atlas_aal(version="SPM12")

    masker = NiftiLabelsMasker(
        labels_img=atlas.maps,
        standardize=False,
        resampling_target="data"
    )

    return atlas, masker


def extract_roi_timeseries(fmri_img):
    atlas, masker = get_atlas_and_masker()

    roi_data = masker.fit_transform(fmri_img)

    if roi_data.shape[1] != 116:
        raise ValueError(
            f"Expected 116 ROIs, got {roi_data.shape[1]}"
        )

    if not np.isfinite(roi_data).all():
        raise ValueError("ROI data contains NaN or infinite values")

    print("ROI time series shape: hi :", roi_data.shape)

    return roi_data
