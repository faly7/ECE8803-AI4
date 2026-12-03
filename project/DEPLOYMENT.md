# Demo deployment

The demo runs at [huggingface.co/spaces/FahdAly/wafer-pattern-review](https://huggingface.co/spaces/FahdAly/wafer-pattern-review).

The Space downloads the serving files from this repository at a pinned commit, checks each file's SHA-256, and then runs `app.py`. `python scripts/space_payload.py` prints that file list with sizes and hashes. Inference runs on CPU.

Two API endpoints are available: `/classify_adapted` (adapted ten-model ensemble with a 1, 5, 10 or 20% normal-alarm target) and `/classify` (the original forest review rule).

To run it locally instead, install `requirements.txt` in Python 3.11 and run `python app.py`. On another server, set `GRADIO_SERVER_NAME=0.0.0.0` and the port the host assigns.
