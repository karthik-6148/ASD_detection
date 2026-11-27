
import numpy as np


def extract_fc_features(roi_timeseries):
    roi_timeseries = np.asarray(roi_timeseries, dtype=np.float32)

    if roi_timeseries.ndim != 2 or roi_timeseries.shape[1] != 116:
        raise ValueError("Expected ROI data with shape (T, 116)")

    # 1. Pearson correlation
    fc_matrix = np.corrcoef(roi_timeseries, rowvar=False)

    # 2. Handle invalid values
    fc_matrix = np.nan_to_num(
        fc_matrix, nan=0.0, posinf=0.0, neginf=0.0
    )

    # 3. Fisher Z-transform
    fc_matrix = np.arctanh(
        np.clip(fc_matrix, -0.999999, 0.999999)
    )

    # 4. Remove self-connections
    np.fill_diagonal(fc_matrix, 0)

    # 5. Extract upper triangle: 6,670 features
    upper_idx = np.triu_indices(116, k=1)
    fc_features = fc_matrix[upper_idx]

    print("FC matrix shape:", fc_matrix.shape)
    print("FC feature vector shape:", fc_features.shape)

    return fc_matrix, fc_features
