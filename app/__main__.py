"""Start the API server:  python -m app   (http://<host>:1234/ui/)

The app is imported inside the __main__ guard so training worker
subprocesses (multiprocessing "spawn") never build the API themselves.
"""


import uvicorn

from app.config import API_HOST, API_PORT

if __name__ == "__main__":
    from app.main import app

    uvicorn.run(app, host=API_HOST, port=API_PORT)
