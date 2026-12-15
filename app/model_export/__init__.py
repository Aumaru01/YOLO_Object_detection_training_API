"""
Convert trained .pt weights to ONNX (and optionally OpenVINO) — the UI's "Export" tab.

The conversion runs in a separate Python process (``python -m app.model_export.export_subprocess``)
so it can't leak memory/CUDA state into the API, and its console output is
returned as a log. One export runs at a time.
"""
