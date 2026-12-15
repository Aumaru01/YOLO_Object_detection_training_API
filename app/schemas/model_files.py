"""Request bodies of the Models tab.
"""


from __future__ import annotations

from pydantic import BaseModel, Field


class RenameModelBody(BaseModel):
    path: str = Field(..., description="Absolute path of the model file.")
    new_name: str = Field(..., description="New file name (extension optional; it is kept).")
