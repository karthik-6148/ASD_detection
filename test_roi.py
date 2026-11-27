# import nibabel as nib
# from pipeline.roi_extraction import extract_roi_timeseries

# fmri_path=r"C:\Users\DELL\Downloads\UCLA_1_0051207_func_preproc (1).nii"

# fmri_img=nib.load(fmri_path)

# print("Input image shape :",fmri_img.shape)

from pathlib import Path

import nibabel as nib
from pipeline.roi_extraction import extract_roi_timeseries

# Replace this with the path to your 4D fMRI file
fmri_path = (
    r"C:\Users\DELL\Downloads\UCLA_1_0051207_func_preproc (1).nii"
    r"\UCLA_1_0051207_func_preproc (1).nii"
)

# A single-file .nii image needs at least its 348-byte NIfTI-1 header.
file_path = Path(fmri_path)
if not file_path.is_file():
    raise FileNotFoundError(f"fMRI file not found: {file_path}")
if file_path.suffix.lower() == ".nii" and file_path.stat().st_size < 348:
    raise ValueError(
        f"fMRI file is incomplete or invalid ({file_path.stat().st_size} bytes): "
        f"{file_path}. Download or copy the full NIfTI file, then update fmri_path."
    )

# Load the 4D fMRI image
fmri_img = nib.load(fmri_path)

print("Input image shape:", fmri_img.shape)

# Extract ROI time series
roi_data = extract_roi_timeseries(fmri_img)

print("ROI output shape:", roi_data.shape)
print("First 5 time points, first 5 ROIs:")
print(roi_data[:5, :5])