"""Request bodies of the Label tab's endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Box(BaseModel):
    cls: int = Field(..., ge=0, description="Class index")
    x: float = Field(..., ge=0, le=1, description="Box centre x (normalized)")
    y: float = Field(..., ge=0, le=1, description="Box centre y (normalized)")
    w: float = Field(..., ge=0, le=1, description="Box width (normalized)")
    h: float = Field(..., ge=0, le=1, description="Box height (normalized)")


class ImageRef(BaseModel):
    id: str = Field(..., description="Dataset id")
    folder: str
    path: str = Field(..., description="Image path inside the folder")


class SaveLabelsBody(ImageRef):
    boxes: list[Box] = Field(default_factory=list, max_length=5000)


class PrelabelBody(ImageRef):
    conf: float = Field(0.25, ge=0, le=1)


class NewFolderBody(BaseModel):
    name: str
    group: str = ""
    class_names: list[str] = Field(..., min_length=1)


class AddClassBody(BaseModel):
    id: str
    name: str = Field(..., min_length=1, max_length=120)
