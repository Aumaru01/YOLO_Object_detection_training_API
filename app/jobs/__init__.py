"""In-process training job queue: no external broker (no Redis, no separate
worker service). A dispatcher thread runs jobs one at a time, each in its
own worker subprocess, so a running job can be canceled by terminating it.
"""
