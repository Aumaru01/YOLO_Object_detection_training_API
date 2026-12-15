"""Training job requests (job_name etc. are query parameters, not body fields).
"""


from __future__ import annotations

from pydantic import BaseModel, Field


class RoboflowConfig(BaseModel):
    """Roboflow dataset source settings."""
    api_key: str = Field(..., description="Roboflow API key")
    workspace: str = Field("jakapong-workspace")
    project_name: str = Field("logo-detection-project-iihu1")
    version: int = Field(1, ge=1)
    dataset_format: str = Field("yolov8")


class TrainingConfig(BaseModel):
    """Training hyperparameters."""
    model: str = Field("yolov8m.pt")
    epochs: int = Field(100, ge=1)
    img_size: int = Field(640, ge=32)
    batch_size: int = Field(4, ge=1)
    patience: int = Field(60, ge=1)
    optimizer: str = Field("AdamW")
    lr0: float = Field(0.005, gt=0)
    scale: float = Field(0.4, ge=0)
    mosaic: float = Field(1.0, ge=0, le=1)
    mixup: float = Field(0.2, ge=0, le=1)
    copy_paste: float = Field(0.1, ge=0, le=1)
    hsv_h: float = Field(0.015, ge=0, le=0.5, description="Hue shift (fraction of the colour wheel, ±). Raise (0.3–0.5) when one class appears in many colours; 0 when classes differ only by colour.")
    hsv_s: float = Field(0.7, ge=0, le=1, description="Saturation change (±fraction).")
    hsv_v: float = Field(0.4, ge=0, le=1, description="Brightness change (±fraction).")
    fliplr: float = Field(0.5, ge=0, le=1, description="Probability of a left-right flip. Use 0 for logos with text.")
    plots: bool = Field(True)
    cache: bool = Field(True)
    device: str = Field(
        "cpu",
        description="Device to train on: 'cpu', 'cuda', 'cuda:0', 'cuda:1', etc.",
    )


# Example request values shown in the OpenAPI docs.
_TRAINING_EXAMPLE = {
    "batch_size": 4,
    "cache": True,
    "copy_paste": 0.1,
    "epochs": 100,
    "img_size": 640,
    "lr0": 0.005,
    "mixup": 0.2,
    "model": "yolov8m.pt",
    "mosaic": 1,
    "optimizer": "AdamW",
    "patience": 60,
    "plots": True,
    "scale": 0.4,
    "device": "cuda",
}


class TrainRequest(BaseModel):
    """Training request body for /train_roboflow_data — roboflow + training config.
    job_name is sent as a query parameter separately.
    """
    roboflow: RoboflowConfig
    training: TrainingConfig = Field(default_factory=TrainingConfig)

    model_config = {"json_schema_extra": {
        "examples": [{
            "roboflow": {
                "api_key": "YOUR_API_KEY",
                "workspace": "workspace-name",
                "project_name": "projectID",
                "version": 1,
                "dataset_format": "yolov8",
            },
            "training": _TRAINING_EXAMPLE,
        }],
    }}


class LocalTrainRequest(BaseModel):
    """Training request body for /train_local_data — training config only.
    job_name and dataset_path are sent as query parameters; dataset_path
    points at an already-preprocessed dataset (see POST /preprocess_data),
    trained in place.
    """
    training: TrainingConfig = Field(default_factory=TrainingConfig)

    model_config = {"json_schema_extra": {
        "examples": [{"training": _TRAINING_EXAMPLE}],
    }}
