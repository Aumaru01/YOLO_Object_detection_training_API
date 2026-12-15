"""Dataset validation / preprocess (split) results.
"""


from __future__ import annotations

from pydantic import BaseModel, Field


class DatasetSplitInfo(BaseModel):
    """Image/label counts for a single dataset split (train/val/test)."""
    image_dir: str
    label_dir: str
    num_images: int
    num_missing_labels: int
    missing_labels_sample: list[str] = Field(default_factory=list)


class DatasetSummary(BaseModel):
    """Result of validating a YOLO-format dataset."""
    data_yaml: str
    root: str
    num_classes: int
    class_names: list[str]
    splits: dict[str, DatasetSplitInfo]


class PreprocessAddedInfo(BaseModel):
    """What changed in this preprocess_data run."""
    sources: list[str] = Field(default_factory=list)
    train: int
    val: int
    test: int
    new_classes: list[str] = Field(default_factory=list)
    skipped_no_label: list[str] = Field(default_factory=list)


class PreprocessResult(DatasetSummary):
    """Dataset summary after a preprocess_data build/update, plus what was added."""
    added: PreprocessAddedInfo
