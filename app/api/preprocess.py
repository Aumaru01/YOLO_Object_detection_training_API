"""POST /preprocess_data — build or update a trainable dataset from raw sources.
"""


from fastapi import APIRouter, HTTPException, Query

from app.datasets.build_info import record_run
from app.schemas.dataset_summary import PreprocessResult
from app.training.preprocess import preprocess_data

router = APIRouter()


@router.post("/preprocess_data", response_model=PreprocessResult)
def preprocess_dataset(
    raw_path: str = Query(..., description="Filesystem path to raw data — one source, or a folder of sources (see README)."),
    output_path: str = Query(..., description="Filesystem path to build/update the preprocessed dataset at."),
    val_ratio: float = Query(0.1, ge=0, le=1, description="Fraction of new images assigned to val, per source."),
    test_ratio: float = Query(0.0, ge=0, le=1, description="Fraction of new images assigned to test, per source."),
):
    """Build or incrementally update a YOLO dataset at output_path from raw_path."""
    try:
        result = preprocess_data(raw_path, output_path, val_ratio=val_ratio, test_ratio=test_ratio)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    ratio = {"train": round(1 - val_ratio - test_ratio, 4), "val": val_ratio, "test": test_ratio}
    added = result["added"]
    record_run(output_path, "prepared", {
        "action": "split (API)", "sources": [raw_path], "ratio": ratio,
        "added": {k: added[k] for k in ("train", "val", "test")}, "new_classes": added["new_classes"],
    }, split_ratio=ratio)
    return result
