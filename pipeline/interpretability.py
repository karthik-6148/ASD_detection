
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from pipeline.inference import scaler, model
from pipeline.atlas_info import get_atlas_info

from functools import lru_cache
from nilearn.datasets import fetch_surf_fsaverage
from nilearn.surface import load_surf_mesh

ROI_COUNT = 116
ROI_NAMES = {
    0: "Control",
    1: "ASD",
}


def get_top_connections(fc_matrix, fc_features, top_k=10):
    """Rank connections by their contribution to this prediction."""

    fc_matrix = np.asarray(fc_matrix)
    fc_features = np.asarray(fc_features).reshape(1, -1)

    if fc_matrix.shape != (ROI_COUNT, ROI_COUNT):
        raise ValueError("Expected a 116 x 116 connectivity matrix.")

    if fc_features.shape[1] != 6670:
        raise ValueError("Expected 6670 connectivity features.")

    if not hasattr(model, "coef_") or model.coef_.shape[0] != 1:
        raise ValueError(
            "This interpretation function requires binary LogisticRegression."
        )

    # Apply exactly the same scaling used for prediction.
    scaled_features = scaler.transform(fc_features)[0]

    # Logistic regression coefficients describe the log-odds
    # of classes_[1] relative to classes_[0].
    coefficients = model.coef_[0]
    contributions = scaled_features * coefficients

    positive_class = int(model.classes_[1])
    negative_class = int(model.classes_[0])

    # Must match the feature ordering used during FC extraction.
    roi_i, roi_j = np.triu_indices(ROI_COUNT, k=1)

    atlas_info = get_atlas_info()

    if len(atlas_info) != ROI_COUNT:
        raise ValueError("Atlas metadata must contain exactly 116 ROIs.")

    if len(contributions) != len(roi_i):
        raise ValueError("Model features and ROI pairs do not match.")

    # Select the connections with the largest absolute contributions.
    top_k = max(1, min(int(top_k), len(contributions)))
    selected = np.argsort(np.abs(contributions))[-top_k:][::-1]

    rows = []

    for feature_idx in selected:
        i = int(roi_i[feature_idx])
        j = int(roi_j[feature_idx])
        contribution = float(contributions[feature_idx])

        target_class = (
            positive_class if contribution >= 0 else negative_class
        )

        direction = ROI_NAMES.get(
            target_class, f"Class {target_class}"
        )

        rows.append({
            "source": atlas_info.iloc[i]["roi_name"],
            "target": atlas_info.iloc[j]["roi_name"],
            "source_idx": i,
            "target_idx": j,
            "fc_fisher_z": float(fc_matrix[i, j]),
            "contribution": contribution,
            "magnitude": abs(contribution),
            "direction": f"Toward {direction}",
        })

    return pd.DataFrame(rows)



@lru_cache(maxsize=1)
def get_brain_surfaces():
    """Load reference anatomical surfaces once and reuse them."""
    surfaces = fetch_surf_fsaverage(mesh="fsaverage5")

    left = load_surf_mesh(surfaces.pial_left)
    right = load_surf_mesh(surfaces.pial_right)

    return left, right


def create_connectome_figure(connections):
    """Display a translucent 3D brain with important FC connections."""

    atlas_info = get_atlas_info()
    left_surface, right_surface = get_brain_surfaces()

    fig = go.Figure()

    # 1. Draw the anatomical brain surface first.
    for surface in (left_surface, right_surface):
        vertices = surface.coordinates
        faces = surface.faces

        fig.add_trace(go.Mesh3d(
            x=vertices[:, 0],
            y=vertices[:, 1],
            z=vertices[:, 2],
            i=faces[:, 0],
            j=faces[:, 1],
            k=faces[:, 2],
            color="#b8c0cc",
            opacity=0.08,
            flatshading=False,
            hoverinfo="skip",
            showlegend=False,
            name="Reference brain surface",
            lighting=dict(
                ambient=0.75,
                diffuse=0.55,
                specular=0.15,
                roughness=0.8,
            ),
        ))

    # 2. Draw the important connections on top of the surface.
    max_contribution = max(
        float(connections["magnitude"].max()), 1e-12
    )

    legend_added = set()

    for _, edge in connections.iterrows():
        source = atlas_info.iloc[int(edge["source_idx"])]
        target = atlas_info.iloc[int(edge["target_idx"])]

        direction = edge["direction"]
        color = (
            "#e53935" if direction == "Toward ASD"
            else "#1976d2"
        )

        width = 1.5 + 5.5 * (
            float(edge["magnitude"]) / max_contribution
        )

        show_legend = direction not in legend_added
        legend_added.add(direction)

        fig.add_trace(go.Scatter3d(
            x=[source["x"], target["x"]],
            y=[source["y"], target["y"]],
            z=[source["z"], target["z"]],
            mode="lines",
            line=dict(color=color, width=width),
            name=direction,
            legendgroup=direction,
            showlegend=show_legend,
            text=[
                f'{edge["source"]} ↔ {edge["target"]}',
                f'{edge["source"]} ↔ {edge["target"]}',
            ],
            customdata=[
                [edge["fc_fisher_z"], edge["contribution"]],
                [edge["fc_fisher_z"], edge["contribution"]],
            ],
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Fisher Z connectivity: %{customdata[0]:.3f}<br>"
                "Model contribution: %{customdata[1]:+.4f}"
                "<extra></extra>"
            ),
        ))

    
    # 3. Draw all 116 named AAL regions with reliable hover labels.
    roi_names = atlas_info["roi_name"].astype(str).tolist()

    fig.add_trace(go.Scatter3d(
        x=atlas_info["x"].to_numpy(),
        y=atlas_info["y"].to_numpy(),
        z=atlas_info["z"].to_numpy(),
        mode="markers",
        name="AAL brain regions",
        marker=dict(
            size=6,
            color="#163a59",
            opacity=1.0,
            symbol="circle",
            line=dict(
                color="#ffffff",
                width=1,
            ),
        ),
        text=roi_names,
        hovertext=roi_names,
        hovertemplate=(
            "<b>Brain Region</b><br>"
            "%{hovertext}"
            "<extra></extra>"
        ),
        hoverlabel=dict(
            bgcolor="#ffffff",
            bordercolor="#163a59",
            font=dict(
                color="#172033",
                size=14,
            ),
            namelength=-1,
        ),
    ))


    return fig
