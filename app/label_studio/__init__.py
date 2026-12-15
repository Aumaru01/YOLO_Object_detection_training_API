"""
Label Studio integration
========================
Convert a YOLO dataset (as loaded by app.datasets) into Label Studio tasks
with pre-filled rectangle annotations, so labels can be reviewed / corrected
in Label Studio and exported back as YOLO (which this project imports as a
``flat`` dataset).

Images must be reachable by the browser that opens Label Studio. Two modes:

``url``          tasks point at this API (GET /datasets/file?...) — works with any
                 Label Studio that can reach this server over the network.
``local_files``  tasks use Label Studio's local-file serving
                 (``/data/local-files/?d=<path relative to its document root>``) —
                 for a Label Studio running on a machine that can see the same
                 files (LOCAL_FILES_SERVING_ENABLED=true,
                 LOCAL_FILES_DOCUMENT_ROOT=<document_root>).
"""
