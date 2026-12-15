"""Request body of the Test tab's load endpoint.
"""


from __future__ import annotations

from pydantic import BaseModel, Field


class LoadBody(BaseModel):
    path: str = Field(..., description="Weights file, e.g. models/<job>/train/weights/best.pt (absolute or project-relative).")
    device: str = Field("cpu", description="'cpu', 'cuda:0', ...")
