"""
postprocess.py

Clean up recognized LaTeX:
    - sanitize_latex(): replace tokens that are valid text-mode LaTeX but break
      a formula, e.g. "\\]" (end of display math) used by the model as a bracket

Turn the per-line LaTeX produced for a multi-line display formula into one
aligned formula:
    - a last line that only contains a number such as "( 1 0 )" becomes an
      equation tag ("10"), instead of being typeset as a formula line
    - every line is aligned at its first top-level relation sign (=, <, \\leq, ...);
      continuation lines without a relation (e.g. "+ c") are aligned at their start
    - leading horizontal spaces (\\qquad, \\quad, ...) added by the model are removed
The result is a body for an "aligned" environment plus an optional tag.
"""
import re

# Relation symbols used as the alignment point (longest commands first)
RELATION_TOKENS = ["\\approx", "\\equiv", "\\simeq", "\\leq", "\\geq", "\\neq", "\\le", "\\ge", "\\sim", "=", "<", ">"]

# A line that is only an equation number, e.g. "( 1 0 )" or "(3.2)"
EQUATION_NUMBER_PATTERN = re.compile(r"^\(\s*((?:\d\s*)+(?:\.\s*(?:\d\s*)+)?)\)$")

# "\[", "\]", "\(", "\)" that are not part of a line break "\\": inside a formula they
# would start/end math mode, so the model must have meant a plain bracket
MATH_DELIMITER_AS_BRACKET_PATTERN = re.compile(r"(?<!\\)\\([\[\]()])")

# Horizontal spacing commands that the model puts at the start of continuation lines
LEADING_SPACE_PATTERN = re.compile(r"^(?:\s*(?:\\qquad|\\quad|\\,|\\;|\\:|\\!|\\ |~))+\s*")


def sanitize_latex(latex_string):
    """Replace math-mode delimiters that the model used as brackets (\\] -> ])."""
    return MATH_DELIMITER_AS_BRACKET_PATTERN.sub(r"\1", latex_string)


def extract_equation_number(line_latex):
    """Return the equation number (e.g. "10") if the line is only "(10)", else None."""
    match = EQUATION_NUMBER_PATTERN.match(line_latex.strip())
    if match is None:
        return None
    return re.sub(r"\s+", "", match.group(1))


def find_alignment_position(line_latex):
    """Return the index of the first relation sign at nesting depth 0, or None.

    Depth counts both {...} groups and \\left...\\right pairs, because an
    alignment mark "&" inside either of them would not compile."""
    nesting_depth = 0
    position = 0
    while position < len(line_latex):
        if line_latex.startswith("\\left", position) and not line_latex[position + 5:position + 6].isalpha():
            nesting_depth += 1
            position += 5
            continue
        if line_latex.startswith("\\right", position) and not line_latex[position + 6:position + 7].isalpha():
            nesting_depth -= 1
            position += 6
            continue
        character = line_latex[position]
        if character == "\\" and line_latex[position + 1:position + 2] in "{}":
            position += 2  # escaped brace such as \{ is not a group
            continue
        if character == "{":
            nesting_depth += 1
        elif character == "}":
            nesting_depth -= 1
        elif nesting_depth == 0:
            for relation in RELATION_TOKENS:
                if line_latex.startswith(relation, position):
                    # Make sure "\le" does not match the start of "\left"
                    next_character = line_latex[position + len(relation):position + len(relation) + 1]
                    if relation.startswith("\\") and next_character.isalpha():
                        continue
                    return position
        position += 1
    return None


def align_lines(line_latex_list):
    """Build an aligned body from recognized lines; return (aligned_body, equation_number)."""
    cleaned_lines = [LEADING_SPACE_PATTERN.sub("", line).strip() for line in line_latex_list]
    cleaned_lines = [line for line in cleaned_lines if line]

    # Use a trailing "(N)" line as the equation number
    equation_number = None
    if cleaned_lines:
        equation_number = extract_equation_number(cleaned_lines[-1])
        if equation_number is not None:
            cleaned_lines = cleaned_lines[:-1]

    # Insert the alignment mark "&" before the first relation of every line
    aligned_lines = []
    for line in cleaned_lines:
        relation_position = find_alignment_position(line)
        if relation_position is None:
            aligned_lines.append("& " + line)
        else:
            aligned_lines.append(line[:relation_position].rstrip() + " & " + line[relation_position:])

    return " \\\\\n".join(aligned_lines), equation_number


def build_display_latex(aligned_body, equation_number=None):
    """Wrap an aligned body (and optional number) into a standalone display formula."""
    tag_text = f" \\tag{{{equation_number}}}" if equation_number else ""
    return f"\\begin{{aligned}}\n{aligned_body}\n\\end{{aligned}}{tag_text}"
