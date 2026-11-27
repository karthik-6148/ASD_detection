
import nibabel as nib
import numpy as np

from pipeline.roi_extraction import extract_roi_timeseries
from pipeline.connectivity import extract_fc_features

# fmri_path = r"C:\path\to\your\fmri_file.nii.gz"
fmri_path = (
    r"C:\Users\DELL\Downloads\UCLA_1_0051207_func_preproc (1).nii"
    r"\UCLA_1_0051207_func_preproc (1).nii"
)
fmri_img = nib.load(fmri_path)

roi_data = extract_roi_timeseries(fmri_img)
fc_matrix, fc_features = extract_fc_features(roi_data)

print("Final feature count:", len(fc_features))
print("First 10 features:", fc_features[:100])
print(np.sum(fc_features<0))
