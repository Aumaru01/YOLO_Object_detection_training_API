"""The data pipeline from the Train tab: 1.labeled -> (re-index) ->
2.re_index_label -> (split) -> 3.preprocessed.
"""


from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException

from app.api.errors import http_call, require_dataset
from app.datasets import build_info, dataset_root, label_index, paths, preprocess_state, reindex_merge
from app.schemas.dataset_requests import PreprocessBody, ReindexBody, RepointBody
from app.training.preprocess import preprocess_data

router = APIRouter(tags=["UI: datasets"])


def _new_output(name: Optional[str], group: str) -> Path:
    name = http_call(paths.validate_name, name or "", "dataset name")
    group = http_call(paths.validate_group, group)
    root = dataset_root.get_root()
    output = root / group / name if group else root / name
    if output.exists():
        raise HTTPException(409, f"'{output.relative_to(root)}' already exists.")
    return output


@router.post("/datasets/reindex")
def reindex(body: ReindexBody):
    """Merge labeled exports into one flat dataset with a single class list,
    remapping class ids by name. Re-running skips images already merged."""
    sources = [require_dataset(sid) for sid in body.sources]
    if body.output_id:
        target = require_dataset(body.output_id)
        if target.kind != "flat":
            raise HTTPException(400, f"'{body.output_id}' is a prepared (split) dataset — pick a flat re-index folder.")
        output = target.path
    elif body.output_name:
        output = _new_output(body.output_name, body.output_group)
    else:
        raise HTTPException(400, "Give output_id (existing) or output_name (new).")
    result = http_call(reindex_merge.reindex_merge, sources, output)
    build_info.record_run(output, "reindexed", {
        "action": "reindex",
        "sources": [r["source"] for r in result["sources"]],
        "added": result["added"],
        "new_classes": result["new_classes"],
    })
    return result

@router.post("/datasets/repoint-state")
def repoint_state(body: RepointBody):
    """Point a prepared dataset's preprocess records at this source's images
    (matched by file name), so re-running the split doesn't add duplicates."""
    target, source = require_dataset(body.target_id), require_dataset(body.source_id)
    return http_call(preprocess_state.repoint_state, target.path, source.path)

# -- preprocess (merge flat sources into a trainable split dataset) -----
@router.post("/datasets/preprocess")
def preprocess(body: PreprocessBody):
    """Merge one or more flat sources into a new or existing prepared dataset
    (wraps POST /preprocess_data with dataset ids)."""
    sources = []
    for sid in body.sources:
        ds = require_dataset(sid)
        if ds.kind != "flat":
            raise HTTPException(400, f"'{sid}' is already a prepared (split) dataset — only flat sources can be merged in.")
        sources.append(ds.path)
    if body.output_id:
        target = require_dataset(body.output_id)
        if not (target.path / ".preprocess_state.json").is_file():
            raise HTTPException(
                400, f"'{body.output_id}' wasn't built by preprocessing — pick a dataset created here, or a new name.",
            )
        output = target.path
        if not body.ignore_stale:
            stale = preprocess_state.stale_state_entries(output, sources)
            if stale["count"]:
                raise HTTPException(409, detail={
                    "code": "stale_state",
                    "message": (
                        f"{stale['count']} images already in '{body.output_id}' were split from another "
                        f"folder (e.g. {stale['examples'][0]}) that has files with the same names as the "
                        "selected source. Splitting now would add them again as duplicates. If they are the "
                        "same images (e.g. a local copy of the share), repoint the records to this source first."
                    ),
                    "count": stale["count"],
                })
    elif body.output_name:
        output = _new_output(body.output_name, body.output_group)
    else:
        raise HTTPException(400, "Give output_id (existing) or output_name (new).")
    result = http_call(preprocess_data, sources, output, val_ratio=body.val_ratio, test_ratio=body.test_ratio)
    label_index.invalidate_cache(output)
    a = result["added"]
    build_info.record_run(output, "prepared", {
        "action": "split",
        "sources": [str(dataset_root.rel_id(p)) for p in sources],
        "ratio": {"train": round(1 - body.val_ratio - body.test_ratio, 4), "val": body.val_ratio, "test": body.test_ratio},
        "added": {"train": a["train"], "val": a["val"], "test": a["test"]},
        "new_classes": a["new_classes"],
    }, split_ratio={"train": round(1 - body.val_ratio - body.test_ratio, 4), "val": body.val_ratio, "test": body.test_ratio})
    result["id"] = dataset_root.rel_id(output)
    return result
