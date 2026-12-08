"""
latex_builder.py

Build a LaTeX document from recognized formulas and verify it by compiling
it with pdflatex.

Document layout:
    - (optional) the input image with numbered detection boxes
    - every formula in reading order, labeled with the same number as its box:
      display formulas as display math, inline formulas as $...$

Verification: the whole document is compiled once. If that fails, each
formula is compiled on its own to find the broken ones; those are shown as
raw text (marked "not compilable") so that a PDF is always produced and the
user can see exactly which formulas need manual correction.
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

# Packages that cover the commands UniMERNet produces (\mathbb, \operatorname, \bm, ...)
DOCUMENT_PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=2cm]{geometry}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{bm}
\usepackage{graphicx}
\usepackage{xcolor}
\setlength{\parindent}{0pt}
"""

# Human-readable names for the detector classes
KIND_LABELS = {"isolated": "display", "embedding": "inline"}

# Seconds before a pdflatex run is stopped (protects against hanging compilations)
COMPILE_TIMEOUT_SECONDS = 60

# Characters that must be escaped when LaTeX source is printed as plain text
TEXT_ESCAPES = {
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&",
    "#": r"\#", "%": r"\%", "_": r"\_", "^": r"\^{}", "~": r"\~{}",
}


def is_pdflatex_available():
    """Return True when the pdflatex command can be found."""
    return shutil.which("pdflatex") is not None


def escape_as_text(latex_source):
    """Escape LaTeX source so that it is printed literally (for broken formulas)."""
    return "".join(TEXT_ESCAPES.get(character, character) for character in latex_source)


def formula_block(formula_result):
    """Return the LaTeX snippet that typesets one formula."""
    if formula_result.kind == "isolated":
        return f"\\[\n{formula_result.latex}\n\\]"
    return f"${formula_result.latex}$"


def build_document(formula_results, title, image_file_name=None, broken_numbers=()):
    """Return the full .tex source. Formulas whose number is in broken_numbers are printed as text."""
    document_lines = [DOCUMENT_PREAMBLE, r"\begin{document}", f"\\section*{{{escape_as_text(title)}}}"]

    # Annotated input image (the numbers match the formula labels below)
    if image_file_name:
        document_lines += [
            r"\begin{center}",
            f"\\includegraphics[width=\\linewidth,height=0.45\\textheight,keepaspectratio]{{{image_file_name}}}",
            r"\end{center}",
        ]

    # One labeled entry per formula, in reading order
    for formula_result in formula_results:
        kind_label = KIND_LABELS.get(formula_result.kind, formula_result.kind)
        label = f"\\textbf{{({formula_result.number})}}~\\textit{{{kind_label}}}"
        if formula_result.number in broken_numbers:
            body = (f"\\\\ \\textcolor{{red}}{{not compilable:}} "
                    f"\\texttt{{{escape_as_text(formula_result.latex)}}}")
        else:
            body = "\\\\\n" + formula_block(formula_result) if formula_result.kind == "isolated" \
                else " \\quad " + formula_block(formula_result)
        document_lines.append(f"\\par\\medskip {label} {body}")

    document_lines.append(r"\end{document}")
    return "\n".join(document_lines) + "\n"


def compile_tex(tex_source, working_folder, job_name="document"):
    """Compile tex_source inside working_folder; return (success, error_message)."""
    tex_path = Path(working_folder) / f"{job_name}.tex"
    tex_path.write_text(tex_source, encoding="utf-8")
    try:
        completed = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-jobname={job_name}", tex_path.name],
            cwd=working_folder, capture_output=True, text=True, errors="replace",
            timeout=COMPILE_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return False, "pdflatex timed out"
    except FileNotFoundError:
        return False, "pdflatex is not installed"

    if completed.returncode == 0:
        return True, ""
    # The first line starting with "!" in the log is the LaTeX error message
    error_lines = [line for line in completed.stdout.splitlines() if line.startswith("!")]
    return False, error_lines[0] if error_lines else "unknown LaTeX error"


def find_broken_formulas(formula_results):
    """Compile each formula alone and return {number: error message} for the ones that fail."""
    broken_formulas = {}
    with tempfile.TemporaryDirectory() as temporary_folder:
        for formula_result in formula_results:
            single_formula_source = (DOCUMENT_PREAMBLE + "\\begin{document}\n"
                                     + formula_block(formula_result) + "\n\\end{document}\n")
            success, error_message = compile_tex(single_formula_source, temporary_folder, "single_formula")
            if not success:
                broken_formulas[formula_result.number] = error_message
    return broken_formulas


def write_latex_outputs(formula_results, output_folder, title, image_path=None, compile_pdf=True):
    """Write formulas.tex (and formulas.pdf) into output_folder.

    Returns a dict: {"tex_path", "pdf_path" (or None), "broken_formulas": {number: error}}."""
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    # Copy the annotated image next to the .tex so that \includegraphics finds it
    image_file_name = None
    if image_path is not None and Path(image_path).is_file():
        image_file_name = Path(image_path).name
        if Path(image_path).resolve() != (output_folder / image_file_name).resolve():
            shutil.copy(image_path, output_folder / image_file_name)

    tex_source = build_document(formula_results, title, image_file_name)
    tex_path = output_folder / "formulas.tex"
    tex_path.write_text(tex_source, encoding="utf-8")
    outcome = {"tex_path": tex_path, "pdf_path": None, "broken_formulas": {}}

    if not compile_pdf:
        return outcome
    if not is_pdflatex_available():
        outcome["broken_formulas"] = {}
        outcome["compile_error"] = "pdflatex is not installed; only the .tex file was written"
        return outcome

    # First attempt: compile the whole document
    success, _ = compile_tex(tex_source, output_folder, "formulas")
    if not success:
        # Find the broken formulas, print them as text, and compile again
        outcome["broken_formulas"] = find_broken_formulas(formula_results)
        tex_source = build_document(formula_results, title, image_file_name, outcome["broken_formulas"].keys())
        success, error_message = compile_tex(tex_source, output_folder, "formulas")
        if not success:
            outcome["compile_error"] = error_message

    # Remove auxiliary files produced by pdflatex
    for extension in (".aux", ".log"):
        (output_folder / f"formulas{extension}").unlink(missing_ok=True)

    pdf_path = output_folder / "formulas.pdf"
    if success and pdf_path.is_file():
        outcome["pdf_path"] = pdf_path
    return outcome
