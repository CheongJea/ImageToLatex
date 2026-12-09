"""
analyze_models.py

Model analysis for the report and presentation (guideline 4-C):
input/output structure of both models and what happens during inference.

For UniMERNet (formula recognition) it prints
    - parameter counts of the encoder and the decoder
    - the main encoder / decoder / tokenizer settings
    - the input tensor produced by the image processor, and how much of the
      fixed 192 x 672 canvas a formula really occupies (whole multi-line
      formula vs. one line, which is why the pipeline splits display formulas)
    - the encoder output shape and the generated token sequence
For YOLO (formula detection) it prints the network size, classes and timings.

All numbers are also written to outputs/model_analysis.json.

Run from the repository root:
    python scripts/analyze_models.py examples/example.png
"""
import json
import sys
import time
from pathlib import Path

# Make the imagetolatex package importable when the script is run from the repository root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, UnidentifiedImageError  # noqa: E402

from imagetolatex import config  # noqa: E402
from imagetolatex.pipeline import ImageToLatexPipeline, add_white_border, expand_box_over_ink, \
    split_into_lines, INK_THRESHOLD  # noqa: E402


def count_parameters(module):
    """Number of parameters of a PyTorch module, in millions."""
    return round(sum(parameter.numel() for parameter in module.parameters()) / 1e6, 1)


def pick_config_values(model_config, field_names):
    """Read selected fields from a Hugging Face config (missing fields are skipped)."""
    return {name: getattr(model_config, name) for name in field_names if hasattr(model_config, name)}


def content_area_in_canvas(input_tensor):
    """Height and width (pixels) of the formula inside the padded 192 x 672 model input."""
    image_array = input_tensor[0].cpu().numpy()
    padding_value = image_array.min()  # padding is black, i.e. the minimum after normalization
    content_rows = np.where((image_array > padding_value + 1e-3).any(axis=1))[0]
    content_columns = np.where((image_array > padding_value + 1e-3).any(axis=0))[0]
    if len(content_rows) == 0:
        return 0, 0
    return int(content_rows[-1] - content_rows[0] + 1), int(content_columns[-1] - content_columns[0] + 1)


def analyze_recognition_input(recognizer, formula_image, description):
    """Run one image through UniMERNet step by step and collect shapes and timings."""
    unimer_model = recognizer.model                 # UniMERModel (LAVIS-style wrapper)
    vision_encoder_decoder = unimer_model.model.model  # Hugging Face VisionEncoderDecoderModel

    # 1. Image processor: crop margins, resize, pad to 192 x 672, grayscale, normalize
    input_tensor = recognizer._image_to_tensor(formula_image)
    content_height, content_width = content_area_in_canvas(input_tensor)

    # 2. Encoder: the decoder expects 3 channels, so the gray channel is repeated
    pixel_values = input_tensor.unsqueeze(0).repeat(1, 3, 1, 1).to(recognizer.device)
    with torch.no_grad():
        start_time = time.time()
        encoder_output = vision_encoder_decoder.encoder(pixel_values=pixel_values)
        encoder_seconds = time.time() - start_time

    # 3. Autoregressive decoding (greedy) -> token ids -> LaTeX string
    start_time = time.time()
    with torch.no_grad():
        generation = unimer_model.generate({"image": input_tensor.unsqueeze(0).to(recognizer.device)},
                                           temperature=None, top_p=None)
    decoding_seconds = time.time() - start_time
    generated_ids = generation["pred_ids"][0]
    generated_tokens = [token for token in generation["pred_tokens"][0] if token]

    return {
        "description": description,
        "original_image_size_wh": list(formula_image.size),
        "processor_output_shape": list(input_tensor.shape),
        "processor_output_dtype": str(input_tensor.dtype),
        "processor_value_range": [round(float(input_tensor.min()), 3), round(float(input_tensor.max()), 3)],
        "formula_area_in_canvas_hw": [content_height, content_width],
        "encoder_input_shape": list(pixel_values.shape),
        "encoder_output_shape": list(encoder_output.last_hidden_state.shape),
        "encoder_seconds": round(encoder_seconds, 3),
        "generated_token_count": int(len(generated_ids)),
        "first_tokens": generated_tokens[:25],
        "decoding_seconds": round(decoding_seconds, 3),
        "tokens_per_second": round(len(generated_ids) / max(decoding_seconds, 1e-6), 1),
        "latex": generation["pred_str"][0],
    }


def main():
    """Analyze both models on one test image and save the numbers to outputs/model_analysis.json."""
    if len(sys.argv) != 2:
        print("Usage: python scripts/analyze_models.py <multi-line formula image>")
        sys.exit(1)
    try:
        test_image = Image.open(sys.argv[1]).convert("RGB")
    except FileNotFoundError:
        print(f"Error: image file not found: {sys.argv[1]}")
        sys.exit(1)
    except (UnidentifiedImageError, OSError):
        print(f"Error: not a readable image: {sys.argv[1]}")
        sys.exit(1)

    pipeline = ImageToLatexPipeline()
    recognizer, detector = pipeline.recognizer, pipeline.detector
    analysis = {"environment": {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }}

    # ---------------- UniMERNet: architecture ----------------
    vision_encoder_decoder = recognizer.model.model.model
    hf_tokenizer = recognizer.model.tokenizer.tokenizer
    analysis["unimernet"] = {
        "parameters_million": {
            "total": count_parameters(recognizer.model),
            "encoder": count_parameters(vision_encoder_decoder.encoder),
            "decoder": count_parameters(vision_encoder_decoder.decoder),
        },
        "encoder_class": type(vision_encoder_decoder.encoder).__name__,
        "encoder_config": pick_config_values(vision_encoder_decoder.encoder.config, [
            "model_type", "image_size", "patch_size", "num_channels", "embed_dim",
            "depths", "num_heads", "window_size", "hidden_size"]),
        "decoder_class": type(vision_encoder_decoder.decoder).__name__,
        "decoder_config": pick_config_values(vision_encoder_decoder.decoder.config, [
            "model_type", "d_model", "decoder_layers", "decoder_attention_heads",
            "decoder_ffn_dim", "vocab_size", "max_position_embeddings"]),
        "tokenizer": {
            "class": type(hf_tokenizer).__name__,
            "vocabulary_size": len(hf_tokenizer),
            "bos_id": hf_tokenizer.bos_token_id, "eos_id": hf_tokenizer.eos_token_id,
            "pad_id": hf_tokenizer.pad_token_id,
        },
        "max_new_tokens": recognizer.model.max_seq_len,
    }

    # ---------------- UniMERNet: whole formula vs. one line ----------------
    detected_boxes = [box for box in detector.detect(test_image) if box.kind == "isolated"]
    ink_mask = np.array(test_image.convert("L")) < INK_THRESHOLD
    if detected_boxes:
        target_box = max(detected_boxes, key=lambda box: box.width * box.height)
        left, top, right, bottom = expand_box_over_ink(ink_mask, target_box)
        whole_crop = add_white_border(test_image.crop((left, top, right, bottom)))
        line_ranges = split_into_lines(ink_mask, (left, top, right, bottom))
        analysis["unimernet"]["line_count_found"] = len(line_ranges)
        recognition_inputs = [(whole_crop, "whole multi-line formula")]
        if len(line_ranges) >= 2:
            line_top, line_bottom = line_ranges[1] if len(line_ranges) > 2 else line_ranges[0]
            recognition_inputs.append((add_white_border(test_image.crop((left, line_top, right, line_bottom))),
                                       "one line of the formula"))
    else:
        recognition_inputs = [(test_image, "whole image (no formula detected)")]

    recognizer.recognize(recognition_inputs[0][0])  # warm-up so that timings are not dominated by CUDA start-up
    analysis["unimernet"]["inputs"] = [analyze_recognition_input(recognizer, image, text)
                                       for image, text in recognition_inputs]

    # ---------------- YOLO detector ----------------
    yolo_network = detector.model.model
    start_time = time.time()
    yolo_prediction = detector.model.predict(test_image, imgsz=config.YOLO_IMAGE_SIZE,
                                             conf=config.YOLO_CONFIDENCE_THRESHOLD,
                                             iou=config.YOLO_IOU_THRESHOLD, device=detector.device, verbose=False)[0]
    analysis["yolo"] = {
        "network_class": type(yolo_network).__name__,
        "parameters_million": count_parameters(yolo_network),
        "classes": {int(index): name for index, name in detector.class_names.items()},
        "inference_image_size": config.YOLO_IMAGE_SIZE,
        "original_image_shape_hw": list(yolo_prediction.orig_shape),
        "speed_ms": {stage: round(value, 1) for stage, value in yolo_prediction.speed.items()},
        "wall_seconds": round(time.time() - start_time, 3),
        "boxes_found": int(len(yolo_prediction.boxes)),
    }

    # Print and save
    print(json.dumps(analysis, indent=2, ensure_ascii=False))
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = config.OUTPUTS_DIR / "model_analysis.json"
    with open(output_path, "w", encoding="utf-8") as json_file:
        json.dump(analysis, json_file, indent=2, ensure_ascii=False)
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
