"""Request bodies of the UI's dataset endpoints.
"""


from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class RenameDatasetBody(BaseModel):
    id: str
    new_name: str


class RenameClassesBody(BaseModel):
    id: str
    names: list[str]


class DatasetIdBody(BaseModel):
    id: str


class ImportFolderBody(BaseModel):
    source_path: str
    name: str
    group: str = ""
    mode: Literal["copy", "symlink"] = "copy"


class RootBody(BaseModel):
    path: str


class ReindexBody(BaseModel):
    sources: list[str] = Field(..., min_length=1, description="Flat labeled datasets to merge in (e.g. 1.labeled/*).")
    output_id: Optional[str] = Field(None, description="Existing re-indexed dataset to extend (e.g. 2.re_index_label).")
    output_name: Optional[str] = None
    output_group: str = ""


class RepointBody(BaseModel):
    target_id: str
    source_id: str


class PreprocessBody(BaseModel):
    sources: list[str] = Field(..., min_length=1, description="Dataset ids of flat sources to merge in.")
    output_id: Optional[str] = Field(None, description="Existing prepared dataset to extend.")
    output_name: Optional[str] = Field(None, description="Name of a new prepared dataset.")
    output_group: str = ""
    val_ratio: float = Field(0.1, ge=0, le=1)
    test_ratio: float = Field(0.0, ge=0, le=1)
    ignore_stale: bool = Field(False, description="Proceed even if records point at moved copies of the source images.")
