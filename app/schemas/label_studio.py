"""Request bodies of the Label Studio endpoints.
"""


from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class LabelStudioExportBody(BaseModel):
    id: str
    folders: Optional[list[str]] = None
    mode: Literal["url", "local_files"] = "url"
    api_base_url: Optional[str] = Field(None, description="Public base URL of this API (url mode).")
    document_root: Optional[str] = Field(None, description="LOCAL_FILES_DOCUMENT_ROOT (local_files mode).")
    as_predictions: bool = False
    include_unlabeled: bool = True


class LabelStudioPushBody(LabelStudioExportBody):
    ls_url: str
    token: str
    title: str = Field(..., min_length=1, max_length=50)
    storage_path: Optional[str] = Field(None, description="Local Files storage path to register (local_files mode).")
