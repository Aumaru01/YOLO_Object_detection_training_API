"""Request body of the ONNX export endpoint.
"""


from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class ExportBody(BaseModel):
    path: str = Field(..., description="Trained weights (.pt), absolute or project-relative.")
    imgsz: Optional[int] = Field(None, ge=32, le=4096, description="Input size; default = the size the model was trained at.")
    dynamic: bool = Field(False, description="Dynamic batch / image size axes.")
    simplify: bool = Field(True, description="Simplify the graph (onnxslim).")
    half: bool = Field(False, description="FP16 weights (needs a CUDA device).")
    opset: Optional[int] = Field(None, ge=7, le=25, description="ONNX opset; default = ultralytics' choice.")
    batch: int = Field(1, ge=1, le=64)
    device: str = Field("cpu", description="'cpu' or 'cuda:0', ...")
    openvino: bool = Field(False, description="Also export OpenVINO (.xml/.bin).")
