# Running the review interface

The trained model, its digest, and the frozen cutoff are bundled. The serving process needs the files listed by `python scripts/space_payload.py`. Its input is one numeric map. Uploaded examples are processed by the running Gradio service.

The adapted detector adds the validation-selected ten-model ensemble and its normal-alarm cutoffs. The interface lets the user choose a 1%, 5%, 10% or 20% calibration target. Its API is `/classify_adapted`, with example name, optional upload and numeric target as inputs. The original `/classify` endpoint uses the original review study. The adapted detector reports raw pattern scores and an inspection flag. Its calibration target concerns annotated normal WM-811K maps.

## Local

Install `requirements.txt` in a Python 3.11 environment and run `python app.py`. Use the address printed in the terminal. The published prediction API is named `/classify`. The supplied `data/example-ring.csv` exercises the upload path.

## Hosted Gradio

The checked-in Space configuration pins Python 3.11 and the tested Gradio version. Run the payload script without arguments to inspect the exact deployment manifest. To create a new private Space, authenticate with the normal Hugging Face login workflow and run the script with `--publish ACCOUNT/wafer-defect-review`. Add `--public` only when public source and demo access have been authorized. The command creates a new repository and prints the resulting commit URL. Confirm the Space reaches RUNNING and repeat the upload check against the hosted address.

Creating compute-backed Spaces is subject to the host’s account requirements. CPU Basic has no hourly hardware charge. [Hugging Face hosting terms](https://huggingface.co/docs/hub/spaces-overview)

On another authorized Python host, install `requirements.txt` and run `app.py` with `GRADIO_SERVER_NAME=0.0.0.0` and the port assigned by the host. The local benchmark uses one CPU process.
