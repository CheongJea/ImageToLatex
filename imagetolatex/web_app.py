"""
web_app.py

Browser demo of ImageToLatex built with Gradio.

The user uploads (or pastes) an image; the app shows
    - the image with numbered formula boxes
    - every formula rendered (KaTeX) and as LaTeX source, in reading order
    - download links for formulas.tex / formulas.pdf / formulas.json
Both models are loaded once when the app starts.

Run from the repository root, then open http://localhost:7860 in a browser:
    python -m imagetolatex.web_app
"""
import time
from datetime import datetime
from pathlib import Path

try:
    import gradio as gr
except ImportError as import_error:
    raise ImportError("Gradio is not installed. Run: pip install gradio") from import_error

from imagetolatex import config
from imagetolatex.__main__ import save_image_results
from imagetolatex.latex_builder import KIND_LABELS
from imagetolatex.pipeline import ImageToLatexPipeline

# Folder for the files produced by the web demo (one sub-folder per request)
WEB_OUTPUTS_DIR = config.OUTPUTS_DIR / "web"

# Delimiters that the Markdown component renders with KaTeX
LATEX_DELIMITERS = [
    {"left": "$$", "right": "$$", "display": True},
    {"left": "$", "right": "$", "display": False},
]

print("Loading models...")
PIPELINE = ImageToLatexPipeline()
print(f"Models loaded on {PIPELINE.recognizer.device}")


def build_preview_markdown(formula_results, broken_formulas):
    """Markdown with every formula rendered, numbered like the boxes in the image."""
    markdown_parts = []
    for formula_result in formula_results:
        kind_label = KIND_LABELS.get(formula_result.kind, formula_result.kind)
        header = f"**({formula_result.number})** *{kind_label}*"
        if formula_result.number in broken_formulas:
            markdown_parts.append(f"{header} — not compilable, see the LaTeX source")
        elif formula_result.kind == "isolated":
            markdown_parts.append(f"{header}\n\n$${formula_result.latex}$$")
        else:
            markdown_parts.append(f"{header} &nbsp; ${formula_result.latex}$")
    return "\n\n".join(markdown_parts) if markdown_parts else "No formula found."


def build_source_text(formula_results):
    """Plain-text LaTeX source of every formula, ready to copy."""
    source_blocks = []
    for formula_result in formula_results:
        kind_label = KIND_LABELS.get(formula_result.kind, formula_result.kind)
        source_blocks.append(f"% ({formula_result.number}) {kind_label}\n{formula_result.latex}")
    return "\n\n".join(source_blocks)


def convert_image(input_image, display_only):
    """Gradio callback: run the pipeline on one image and return all outputs."""
    if input_image is None:
        raise gr.Error("Please upload or paste an image first.")

    start_time = time.time()
    rgb_image = input_image.convert("RGB")
    formula_results, _ = PIPELINE.process(rgb_image, include_inline=not display_only)

    # Write .tex / .pdf / .json / detections.png into a new request folder
    request_folder = WEB_OUTPUTS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    build_outcome = save_image_results(rgb_image, Path("uploaded_image.png"), formula_results,
                                       PIPELINE, request_folder, compile_pdf=True)

    download_files = [str(build_outcome["tex_path"]), str(request_folder / "formulas.json")]
    if build_outcome["pdf_path"]:
        download_files.insert(1, str(build_outcome["pdf_path"]))

    broken_formulas = build_outcome["broken_formulas"]
    status_text = (f"{len(formula_results)} formulas in {time.time() - start_time:.1f}s"
                   + (f" — {len(broken_formulas)} not compilable" if broken_formulas else " — all compile"))

    return (
        str(request_folder / "detections.png"),
        build_preview_markdown(formula_results, broken_formulas),
        build_source_text(formula_results),
        download_files,
        status_text,
    )


def build_interface():
    """Create the page layout and connect the button to convert_image."""
    example_images = [str(path) for path in sorted((config.PROJECT_ROOT / "examples").glob("*.png"))]

    with gr.Blocks(title="ImageToLatex") as demo_page:
        gr.Markdown("# ImageToLatex\nUpload a formula image or a whole page (screenshot, slide, textbook) "
                    "and get LaTeX for every formula, in reading order.")
        with gr.Row():
            with gr.Column():
                input_image = gr.Image(type="pil", label="Input image", sources=["upload", "clipboard"])
                display_only = gr.Checkbox(label="Display formulas only (skip inline formulas)", value=False)
                convert_button = gr.Button("Convert", variant="primary")
                status_box = gr.Textbox(label="Status", interactive=False)
                if example_images:
                    gr.Examples(examples=example_images, inputs=input_image)
            with gr.Column():
                detections_image = gr.Image(label="Detected formulas (numbers = reading order)")
                download_files = gr.File(label="Downloads", file_count="multiple")
        with gr.Row():
            preview_markdown = gr.Markdown(label="Rendered formulas", latex_delimiters=LATEX_DELIMITERS)
            source_text = gr.Textbox(label="LaTeX source", lines=20, show_copy_button=True)

        convert_button.click(
            convert_image,
            inputs=[input_image, display_only],
            outputs=[detections_image, preview_markdown, source_text, download_files, status_box],
        )
    return demo_page


if __name__ == "__main__":
    # allowed_paths lets Gradio serve the generated files from the outputs folder
    build_interface().launch(server_name="127.0.0.1", server_port=7860,
                             allowed_paths=[str(config.OUTPUTS_DIR)])
