# Models Info

ImageToLatex uses two pretrained models with publicly available code and weights.
Neither of them is an LLM: both are task-specific vision models.

| Stage | Model | Parameters | Role |
|---|---|---|---|
| Formula detection | PDF-Extract-Kit MFD (YOLOv8-L) | 43.6 M | Find display and inline formulas in a page image |
| Formula recognition | UniMERNet Base | 325.1 M | Convert one formula image into a LaTeX string |

All numbers in this document were measured with `scripts/analyze_models.py`
on the reference machine (RTX 5070 Laptop GPU, PyTorch 2.7.1 + CUDA 12.8) unless a source is given.

```
page image ──► YOLOv8 detector ──► boxes (display / inline) ──► reading order
           ──► crop (+ line splitting) ──► UniMERNet ──► LaTeX per crop
           ──► post-processing (alignment, \tag) ──► .tex / .pdf / .json
```

---

## 1. Model selection

### Why UniMERNet

UniMERNet is an open-source model for mathematical expression recognition (MER).
On the UniMER-Test benchmark it is clearly stronger than other open models,
especially on complex and screen-captured formulas, which are the main inputs of this project.

| Model | Params | SPE (simple printed) | CPE (complex printed) | SCE (screen capture) | HWE (handwritten) |
|---|---|---|---|---|---|
| pix2tex | – | 0.873 | 0.655 | 0.092 | 0.012 |
| Texify | 312 M | 0.906 | 0.690 | 0.420 | 0.341 |
| UniMERNet-T | 107 M | 0.909 | 0.902 | 0.566 | 0.883 |
| **UniMERNet-B** | 325 M | **0.915** | **0.925** | **0.626** | **0.895** |

BLEU scores, higher is better. Source: UniMERNet paper (arXiv:2404.15254), Table 5.

**Why Base instead of Tiny:** the largest gain over Tiny is on screen captures (SCE, 0.566 → 0.626).
On the GPU the extra cost is small, and on a CPU-only laptop (Intel i7-1260P, no GPU)
a full page takes 22–31 s (see section 2.4), which is still usable.

### Why the PDF-Extract-Kit MFD detector

UniMERNet expects an image that contains exactly one formula. To support whole pages
(slides, textbooks, web pages) a detector is needed first. The UniMERNet authors recommend the
formula detection (MFD) model of PDF-Extract-Kit, a YOLOv8 model fine-tuned to find
**display formulas** (`isolated`) and **inline formulas** (`embedding`).

---

## 2. UniMERNet (formula recognition)

### 2.1 Architecture

UniMERNet is an encoder–decoder model (Hugging Face `VisionEncoderDecoderModel`).

| Part | Class | Main settings | Parameters |
|---|---|---|---|
| Encoder | `VariableUnimerNetModel` (`donut-swin` type) | patch size 4, embedding dim 128, 4 stages with depths [6, 6, 6, 6], heads [4, 8, 16, 32], window size 5, output dim 1024 | 103.5 M |
| Decoder | `CustomMBartForCausalLM` (mBART) | 8 layers, d_model 1024, 16 attention heads, FFN dim 4096, max 1536 positions | 221.6 M |
| Tokenizer | `NougatTokenizerFast` | 50,000 tokens; BOS = 0, PAD = 1, EOS = 2 | – |

The encoder is a Swin-Transformer-style hierarchical vision transformer: each of the 4 stages
halves the spatial resolution after the 4×4 patch embedding, so the total stride is 32.
The decoder is an autoregressive Transformer decoder that attends to the encoder output
through cross-attention.

### 2.2 Input / output structure

| Step | Data | Shape / type |
|---|---|---|
| Input | formula crop (PIL image) | e.g. 1248 × 94 px for one line |
| Image processor (`FormulaImageEvalProcessor`) | crop white margins → resize keeping the aspect ratio to fit 192 × 672 → pad → grayscale → normalize | tensor `1 × 192 × 672`, float32, values in [-4.56, 1.19] |
| Channel repeat (`DonutEncoderDecoder.generate`) | gray channel copied 3 times | `B × 3 × 192 × 672` |
| Encoder output | 6 × 21 grid of visual tokens (192/32 × 672/32) | `B × 126 × 1024` |
| Decoder (greedy decoding) | token ids, one per step, until EOS or 1536 tokens | `B × N` (N = 316 for one line of `example.png`) |
| Detokenizer (`token2str`) | ids → LaTeX string | e.g. `= { \frac { 1 } { 2 } } \| w \| ^ { 2 } - \left( ...` |

### 2.3 Key inference code

The path from an image to LaTeX (UniMERNet commit `5a2c80d`):

```python
# imagetolatex/recognizer.py  (our wrapper)
input_tensor = image_processor(rgb_image)                    # 1 x 192 x 672
model_output = model.generate({"image": batch_tensor},       # UniMERModel.generate
                              temperature=None, top_p=None)   # greedy decoding
latex = model_output["pred_str"]

# unimernet/models/unimernet/unimernet.py — UniMERModel.generate
with self.maybe_autocast():                                   # fp16 autocast on CUDA
    outputs = self.model.generate(pixel_values=image, max_new_tokens=self.max_seq_len,
                                  decoder_start_token_id=bos_token_id, do_sample=False, ...)
pred_str = self.tokenizer.token2str(outputs)                  # ids -> LaTeX

# unimernet/models/unimernet/encoder_decoder.py — DonutEncoderDecoder.generate
pixel_values = pixel_values.repeat(1, 3, 1, 1)                # gray -> 3 channels
outputs = self.model.generate(pixel_values=pixel_values, ...) # HF VisionEncoderDecoder
```

Differences between our wrapper and UniMERNet's `demo.py`:

| | `demo.py` | `imagetolatex/recognizer.py` |
|---|---|---|
| Configuration | YAML file with relative paths (must run inside the UniMERNet folder) | built in code from `config.py`, runs from anywhere |
| Model mode | training mode (dropout active) | `model.eval()` — fixed 4 wrong sum limits on `example.png` |
| Batching | one image | `recognize_batch()` — all crops of a page in one call |

### 2.4 Inference process and speed

1. The encoder runs **once** per image: 0.018 s for one line.
2. The decoder generates **one token per step**, each step attending to all 126 visual tokens
   and to the tokens generated so far. Decoding dominates the run time (~172 tokens/s),
   so the time grows with the length of the LaTeX output.
3. Generation stops at the EOS token (or at 1536 tokens).

**GPU vs. CPU.** The same measurements were repeated on a team member's laptop without a GPU
(Linux Mint 22.3, Intel Core i7-1260P, 15 GiB RAM, PyTorch 2.7.1+cpu). The code switches to the
CPU automatically, and the recognized formulas were the same as on the GPU.

| Measurement | GPU (RTX 5070 Laptop) | CPU (i7-1260P) |
|---|---|---|
| UniMERNet decoding speed | 172 tokens/s | 45.7 tokens/s |
| One line of `example.png` (encoder / decoding) | 0.018 s / 1.8 s | 0.65 s / 6.98 s |
| Whole 5-line formula (encoder / decoding) | 0.39 s / 7.77 s | 0.57 s / 29.18 s |
| YOLO detection inference | 21 ms | 1322 ms |
| Model loading (both models) | 7.7 s | 8.3 s |
| `example.png` (detection + recognition, CLI) | 3.8 s | 13.6 s |
| `page_textbook.png`, 24 formulas (CLI) | 1.7 s | 26.3 s |
| `page_wikipedia.png`, 10 formulas (CLI / web demo) | 2.8 s / – | 31.1 s / 21.6 s |

All page times come from one CLI run over the three images; `example.png` was processed first and
its GPU time includes CUDA warm-up. On the CPU a
full page takes **22–31 s**; the web demo is faster than the CLI because the models are loaded
and warmed up once when the server starts.

### 2.5 Limitation found during development: the fixed 192 × 672 canvas

Every input is shrunk to fit 192 × 672 pixels. For a tall multi-line derivation this leaves very
little space per line:

| Input (from `example.png`) | Area used in the canvas | Tokens | Decoding | Result |
|---|---|---|---|---|
| Whole 5-line formula + "(10)" | 192 × 493 px (≈ 32 px per line) | 1334 | 7.8 s | wrong: `\sum` read as `\cfrac`, invented terms |
| One line of the formula | 51 × 672 px | 316 | 1.8 s | correct |

The result for the whole formula also changed with only a few pixels of different cropping,
which shows that the model is unstable at this scale.
**Our pipeline therefore splits display formulas into lines** (at fully blank pixel rows),
recognizes each line separately and re-assembles them in an `aligned` environment,
turning a trailing "(10)" into `\tag{10}`. With this change the whole of `example.png`
is recognized correctly, in 2.7 s instead of 8.8 s.

### 2.6 Cropping experiment

The detector boxes are sometimes too tight (on `example.png` the box cut off the leading "L"),
but adding a fixed margin pulls neighboring text lines into the crop. Five cropping strategies
were compared with `scripts/crop_experiment.py` (crops are saved in `outputs/crop_experiment/`):

| Strategy | `example.png` (5 lines) | Textbook page, formula 17 (3 lines) |
|---|---|---|
| A. whole image | correct | garbage (whole page) |
| B. exact detector box | "L" missing, wrong limits | correct |
| C. box + 8 % page margin | garbage (`\cfrac`) | neighbor lines read as formula, extra line |
| D. exact box + white border | "L" missing, wrong limits | correct |
| E. box + 3 px + white border | wrong limits | correct |

**Chosen solution:** grow the box only while ink touches its border and stop at blank space
(display formulas may bridge small horizontal gaps), then add a white border.

---

## 3. PDF-Extract-Kit MFD (formula detection)

### 3.1 Architecture

| Item | Value |
|---|---|
| Network | YOLOv8-L (`DetectionModel`, ultralytics), 43.6 M parameters, 164.8 GFLOPs |
| Classes | 0 = `embedding` (inline formula), 1 = `isolated` (display formula) |
| Weights | `opendatalab/pdf-extract-kit-1.0`, file `models/MFD/YOLO/yolo_v8_ft.pt` (334 MB) |

### 3.2 Input / output structure

| Step | Data |
|---|---|
| Input | RGB page image of any size (e.g. 1530 × 585) |
| Pre-processing (ultralytics) | letterbox resize so that the long side is 1280 px, e.g. tensor `1 × 3 × 512 × 1280` |
| Network output | candidate boxes with class scores |
| Post-processing | confidence threshold 0.25, non-maximum suppression (IoU 0.45) |
| Our output (`detector.py`) | list of `FormulaBox(left, top, right, bottom, score, kind)` in pixel coordinates |

Measured speed on `example.png` (after warm-up): pre-processing 1.3 ms, inference 21.0 ms,
post-processing 0.9 ms. The first call takes several seconds because of CUDA initialization.

### 3.3 Our post-processing of the detections

| Step | Reason |
|---|---|
| Keep inline boxes only with score ≥ 0.50 (display boxes ≥ 0.25) | a UI checkbox icon on the Wikipedia test page was detected as an inline formula with score 0.46 |
| Sort boxes into reading order (lines top → bottom, then left → right) | the detector returns boxes ordered by score, not by position |
| Grow each box over cut-off ink, split display formulas into lines | see sections 2.5 and 2.6 |

---

## 4. Installation and licenses

Installation, environment files and the weight download script are described in the README
(`environment.yml`, `requirements.txt`, `scripts/download_models.py`).

| Component | License |
|---|---|
| UniMERNet (code and weights) | Apache-2.0 |
| PDF-Extract-Kit | AGPL-3.0 (weights: no separate license stated) |
| ultralytics (YOLOv8) | AGPL-3.0 |

---

## 5. References

- UniMERNet: https://github.com/opendatalab/UniMERNet — paper: https://arxiv.org/abs/2404.15254
- UniMERNet Base weights: https://huggingface.co/wanderkid/unimernet_base
- PDF-Extract-Kit: https://github.com/opendatalab/PDF-Extract-Kit — weights: https://huggingface.co/opendatalab/pdf-extract-kit-1.0
- Ultralytics YOLOv8: https://github.com/ultralytics/ultralytics
