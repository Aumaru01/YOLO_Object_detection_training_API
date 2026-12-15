"""Model picker options and the host status snapshot.
"""


from fastapi import APIRouter

from app.system import hardware_status, model_catalog

router = APIRouter(tags=["UI: system"])


@router.get("/models/available")
def available_models():
    """Local .pt weights (project root + trained models) and downloadable pretrained names."""
    return model_catalog.available_models()


@router.get("/system/status")
def system_status():
    """GPU / memory / disk snapshot for the monitor."""
    return hardware_status.system_status()
