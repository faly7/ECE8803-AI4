import io
import json
import os
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr
import joblib
import numpy as np

from wafer_review.data import LABELS, ROOT, file_hash, validate_map
from wafer_review.examples import EXAMPLES, illustrative_map
from wafer_review.model import predict_map
from wafer_review.candidate import predict as predict_candidate, example_maps

LIMIT = 128 * 1024
PALETTE = np.array([[246, 246, 240], [121, 161, 175], [175, 54, 24]], dtype=np.uint8)


@lru_cache(maxsize=1)
def load_model():
    manifest = json.loads((ROOT / "model/manifest.json").read_text())
    path = ROOT / "model/review.joblib"
    if file_hash(path) != manifest["sha256"] or tuple(manifest["classes"]) != LABELS:
        raise RuntimeError("The model and its manifest disagree. Rebuild the model with the notebook.")
    return joblib.load(path)


# Accept a 52 x 52 CSV or NPY map without unpickling anything.
def read_upload(path):
    path = Path(path)
    if path.stat().st_size > LIMIT:
        raise ValueError("Upload a map smaller than 128 KiB.")
    payload = io.BytesIO(path.read_bytes())
    if path.suffix.lower() == ".csv":
        try:
            values = np.loadtxt(payload, delimiter=",", comments=None)
        except (ValueError, UnicodeError) as exc:
            raise ValueError("CSV files must contain numeric rows with no header.") from exc
    elif path.suffix.lower() == ".npy":
        try:
            version = np.lib.format.read_magic(payload)
            parsers = {(1, 0): np.lib.format.read_array_header_1_0,
                       (2, 0): np.lib.format.read_array_header_2_0}
            if version not in parsers:
                raise ValueError
            shape, fortran_order, dtype = parsers[version](payload, max_header_size=4096)
            if shape != (52, 52) or dtype.kind not in "iuf" or dtype.itemsize > 8:
                raise ValueError
            raw = payload.read()
            if len(raw) != 52 * 52 * dtype.itemsize:
                raise ValueError
            values = np.frombuffer(raw, dtype=dtype).reshape(shape, order="F" if fortran_order else "C")
        except (ValueError, EOFError, TypeError) as exc:
            raise ValueError("Use a numeric 52 × 52 NPY version 1 or 2 file.") from exc
    else:
        raise ValueError("Choose a CSV or NPY file.")
    return validate_map(values)


def selected_example(name):
    if name in EXAMPLES:
        return illustrative_map(name)
    examples = example_maps()
    return examples[name].copy() if isinstance(name, str) and name in examples else illustrative_map(name)


def classify(example, upload=None):
    try:
        image = read_upload(upload) if upload else selected_example(example)
    except (ValueError, OSError) as exc:
        raise gr.Error(str(exc)) from exc
    result = predict_map(load_model(), image)
    names = ", ".join(result["patterns"]) or "No named pattern"
    decision = "Send for review" if result["review"] else "Accept predicted labels"
    message = (f"**{decision}**\n\nPredicted patterns: **{names}**\n\n"
               f"Estimated chance the entire label set is correct: **{result['correctness_estimate']:.1%}**. "
               f"The review cutoff is {result['review_threshold']:.1%}. "
               f"The map contains {result['failed_dies']} failing dies among {result['total_dies']} tested dies.")
    table = [[name, round(value * 100, 1), "Yes" if name in result["patterns"] else "No"]
             for name, value in result["label_probabilities"].items()]
    display = np.repeat(np.repeat(PALETTE[image], 5, axis=0), 5, axis=1)
    return display, message, table


def classify_adapted(example, upload=None, alarm_target=10):
    try:
        image = read_upload(upload) if upload else selected_example(example)
        result = predict_candidate(image, alarm_target)
    except (ValueError, OSError) as exc:
        raise gr.Error(str(exc)) from exc
    decision = "Flag for inspection" if result["flagged"] else "Below the alarm cutoff"
    message = (f"**Adapted detector · {decision}**\n\n"
               f"Top-ranked pattern: **{result['top_label']}**. Highest pattern score: **{result['top_score']:.1%}**.\n\n"
               f"The alarm cutoff is {result['cutoff']:.1%}, fitted for a {result['alarm_target']:.0%} normal-alarm target. "
               "The target refers to annotated normal calibration wafers.")
    table = [[name, round(value*100,1), "Yes" if value>.5 else "No"] for name,value in result["scores"].items()]
    display = np.repeat(np.repeat(PALETTE[image],5,axis=0),5,axis=1)
    return display, message, table


def build_app():
    with gr.Blocks(title="Wafer pattern review") as demo:
        gr.Markdown("# Wafer pattern review\nClassify a 52 × 52 electrical die map and see whether the study’s review policy would refer it.")
        with gr.Row():
            with gr.Column():
                example = gr.Dropdown([*example_maps(), *EXAMPLES], value="Benchmark · Edge-Ring", label="Wafer example")
                upload = gr.File(label="Optional upload overrides the example", file_types=[".csv", ".npy"], type="filepath")
                gr.Markdown("CSV or numeric NPY, up to 128 KiB. Use 0 outside the wafer, 1 for a passing die, and 2 for a failing die.")
                alarm_target = gr.Dropdown([1, 5, 10, 20], value=10, label="Normal-alarm target (%) · adapted detector")
                adapted_button = gr.Button("Run adapted detector", variant="primary")
                button = gr.Button("Run original review rule")
            with gr.Column():
                preview = gr.Image(label="Die map · blue = passing, rust = failing", interactive=False, height=265)
                decision = gr.Markdown()
        scores = gr.Dataframe(headers=["Pattern", "Model score (%)", "Above 0.5"], interactive=False, label="Pattern scores")
        gr.Markdown("The adapted detector uses both wafer-map sources. Its alarm target is calibrated on annotated normal WM-811K maps.")
        gr.Markdown("Benchmark examples are held-out WM-811K maps. The three illustrative examples are synthetic. Original review confidence was calibrated on MixedWM38. Unfamiliar defect mixtures can receive confident incorrect labels. This tool supports benchmark review.")
        button.click(classify, [example, upload], [preview, decision, scores], api_name="classify")
        adapted_button.click(classify_adapted, [example, upload, alarm_target], [preview, decision, scores], api_name="classify_adapted")
    return demo


if __name__ == "__main__":
    build_app().launch(max_file_size="128kb", show_error=False)
