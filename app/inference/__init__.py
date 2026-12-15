"""Try a trained model on images (the UI's Test tab). One model is loaded at a
time inside the API process, until it is unloaded or replaced; inference
calls are serialized with a lock.
"""
