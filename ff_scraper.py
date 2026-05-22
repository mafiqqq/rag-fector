"""
ff_scraper.py
=============
Step 1 of the Gherkin RAG pipeline.

Parses all .feature files in a directory and converts them into
structured JSON chunks ready for embedding and pgvector insertion.

Usage:
    python ff_scraper.py --input ./features --output ./chunks.json

Requirements:
    No external dependencies — uses regex-based parser only.
"""

import os
import re
import json
import hashlib
import argparse
from pathlib import Path
from datetime import datetime


# ---------------------------------------------------------------------------
# Gherkin parser (regex-based, no external dependency)
# ---------------------------------------------------------------------------

STEP_KEYWORDS = re.compile(
    r"^\s*(Given|When|Then|And|But)\s+(.+)$", re.IGNORECASE
)
SCENARIO_KEYWORDS = re.compile(
    r"^\s*(Scenario|Scenario Outline|Example)\s*:\s*(.*)$", re.IGNORECASE
)
BACKGROUND_KEYWORD = re.compile(r"^\s*Background\s*:\s*(.*)$", re.IGNORECASE)
FEATURE_KEYWORD = re.compile(r"^\s*Feature\s*:\s*(.+)$", re.IGNORECASE)
TAG_LINE = re.compile(r"^\s*(@[\w\-]+(?:\s+@[\w\-]+)*)\s*$")
EXAMPLES_KEYWORD = re.compile(r"^\s*Examples\s*:", re.IGNORECASE)
TABLE_ROW = re.compile(r"^\s*\|")
COMMENT_LINE = re.compile(r"^\s*#")
DOCSTRING_DELIM = re.compile(r'^\s*"""')


def extract_entities(text: str) -> list[str]:
    """
    Naive entity extraction from step/scenario text.
    Picks out quoted strings, angle-bracket placeholders, and known domain nouns.
    Customize the domain_nouns list for your project.
    """
    domain_nouns = [
        "product", "factory", "order", "user", "customer", "invoice",
        "shipment", "warehouse", "inventory", "batch", "machine", "line",
        "defect", "inspection", "lot", "part", "assembly", "workorder",
        "tool", "mold", "specification", "revision", "bom", "routing",
    ]
    found = []
    # Quoted strings
    found += re.findall(r'"([^"]+)"', text)
    # Angle bracket placeholders <param>
    found += re.findall(r"<([^>]+)>", text)
    # Domain nouns (case-insensitive)
    lower = text.lower()
    for noun in domain_nouns:
        if noun in lower:
            found.append(noun)
    return list(set(found))


def parse_feature_file(filepath: str) -> dict:
    """
    Parse a single .feature file into a structured dict.

    Returns:
        {
          "feature_name": str,
          "feature_file": str,
          "feature_path": str,
          "feature_description": str,
          "tags": [...],
          "background": { "steps": [...] } | None,
          "scenarios": [
            {
              "type": "Scenario" | "Scenario Outline",
              "title": str,
              "tags": [...],
              "steps": [{"keyword": str, "text": str}],
              "examples": [[...]] | None,
              "line_number": int
            }
          ]
        }
    """
    path = Path(filepath)
    lines = path.read_text(encoding="utf-8").splitlines()

    result = {
        "feature_name": "",
        "feature_file": path.name,
        "feature_path": str(path),
        "feature_description": "",
        "tags": [],
        "background": None,
        "scenarios": [],
    }

    current_scenario = None
    current_tags: list[str] = []
    in_background = False
    in_examples = False
    in_docstring = False
    background_steps: list[dict] = []
    desc_lines: list[str] = []
    collecting_desc = False

    for i, raw_line in enumerate(lines):
        line = raw_line.rstrip()

        # Skip comments
        if COMMENT_LINE.match(line):
            continue

        # Docstring toggle
        if DOCSTRING_DELIM.match(line):
            in_docstring = not in_docstring
            continue
        if in_docstring:
            continue

        # Tags
        tag_match = TAG_LINE.match(line)
        if tag_match:
            tags = re.findall(r"@[\w\-]+", tag_match.group(1))
            current_tags.extend(tags)
            continue

        # Feature
        feat_match = FEATURE_KEYWORD.match(line)
        if feat_match:
            result["feature_name"] = feat_match.group(1).strip()
            collecting_desc = True
            continue

        # Background
        bg_match = BACKGROUND_KEYWORD.match(line)
        if bg_match:
            in_background = True
            collecting_desc = False
            current_scenario = None
            continue

        # Scenario / Scenario Outline
        sc_match = SCENARIO_KEYWORDS.match(line)
        if sc_match:
            collecting_desc = False
            in_background = False
            in_examples = False
            if current_scenario:
                result["scenarios"].append(current_scenario)
            current_scenario = {
                "type": sc_match.group(1).strip(),
                "title": sc_match.group(2).strip(),
                "tags": current_tags[:],
                "steps": [],
                "examples": None,
                "line_number": i + 1,
            }
            current_tags = []
            continue

        # Examples (for Scenario Outline)
        if EXAMPLES_KEYWORD.match(line):
            in_examples = True
            if current_scenario:
                current_scenario["examples"] = []
            continue

        # Table rows (examples or data tables)
        if TABLE_ROW.match(line):
            if in_examples and current_scenario:
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if current_scenario["examples"] is not None:
                    current_scenario["examples"].append(cells)
            continue

        # Steps
        step_match = STEP_KEYWORDS.match(line)
        if step_match:
            step = {
                "keyword": step_match.group(1).strip(),
                "text": step_match.group(2).strip(),
            }
            if in_background:
                background_steps.append(step)
            elif current_scenario:
                current_scenario["steps"].append(step)
            continue

        # Feature description lines (before first Background/Scenario)
        if collecting_desc and line.strip():
            desc_lines.append(line.strip())

    # Flush last scenario
    if current_scenario:
        result["scenarios"].append(current_scenario)

    if background_steps:
        result["background"] = {"steps": background_steps}
    result["feature_description"] = " ".join(desc_lines)

    return result


# ---------------------------------------------------------------------------
# Chunk builder
# ---------------------------------------------------------------------------

def build_chunks(parsed: dict, module_override: str = "") -> list[dict]:
    """
    Convert a parsed feature dict into a list of embedding-ready chunks.

    Each chunk represents ONE scenario (the ideal retrieval unit).
    Background steps are included in each chunk's text for self-contained context.
    """
    chunks = []
    feature_name = parsed["feature_name"]
    feature_file = parsed["feature_file"]
    feature_tags = parsed.get("tags", [])
    background = parsed.get("background")

    background_text = ""
    if background:
        background_text = "Background:\n" + "\n".join(
            f"  {s['keyword']} {s['text']}" for s in background["steps"]
        )

    for scenario in parsed["scenarios"]:
        steps = scenario["steps"]
        if not steps:
            continue

        # Build human-readable scenario text (what gets embedded)
        steps_text = "\n".join(
            f"  {s['keyword']} {s['text']}" for s in steps
        )
        full_text_parts = [f"Feature: {feature_name}"]
        if background_text:
            full_text_parts.append(background_text)
        full_text_parts.append(
            f"Scenario: {scenario['title']}\n{steps_text}"
        )
        full_text = "\n".join(full_text_parts)

        # Infer step types present
        step_types = list({s["keyword"].lower() for s in steps})

        # Extract entities from all step texts
        all_text = " ".join(s["text"] for s in steps) + " " + scenario["title"]
        entities = extract_entities(all_text)

        # Determine module (customize this logic per your project structure)
        module = module_override or infer_module(feature_file, feature_name)

        # Determine complexity
        n_steps = len(steps)
        if n_steps <= 3:
            complexity = "simple"
        elif n_steps <= 7:
            complexity = "moderate"
        else:
            complexity = "complex"

        has_outline = scenario["type"].lower() in ("scenario outline", "example")

        chunk_id = hashlib.md5(full_text.encode()).hexdigest()[:12]

        chunk = {
            "id": chunk_id,
            "text": full_text,              # <-- this gets embedded
            "metadata": {
                "feature_name": feature_name,
                "feature_file": feature_file,
                "scenario_title": scenario["title"],
                "scenario_type": scenario["type"],
                "tags": list(set(feature_tags + scenario["tags"])),
                "step_types": step_types,
                "entities": entities,
                "module": module,
                "complexity": complexity,
                "has_outline": has_outline,
                "line_number": scenario["line_number"],
                "step_count": n_steps,
                "background_included": bool(background_text),
                "scraped_at": datetime.utcnow().isoformat(),
            },
            "raw_steps": steps,
            "background_steps": background["steps"] if background else [],
        }
        chunks.append(chunk)

    return chunks


def infer_module(filename: str, feature_name: str) -> str:
    """
    Infer domain module from file path segments or feature name.
    E.g. features/manufacturing/product.feature -> 'manufacturing'
    Customize for your directory structure.
    """
    parts = Path(filename).parts
    if len(parts) >= 2:
        return parts[-2]  # parent directory name
    # Fallback: first meaningful word in feature name
    words = re.findall(r"[A-Za-z]+", feature_name)
    return words[0].lower() if words else "general"


# ---------------------------------------------------------------------------
# Step index builder (second collection for step-level retrieval)
# ---------------------------------------------------------------------------

def build_step_index(chunks: list[dict]) -> list[dict]:
    """
    Builds a separate flat index of unique steps across all chunks.
    Used for step-level similarity search (e.g. 'does this step already exist?').
    """
    seen: set[str] = set()
    steps: list[dict] = []
    for chunk in chunks:
        for step in chunk["raw_steps"]:
            key = f"{step['keyword'].lower()}:{step['text'].lower()}"
            if key not in seen:
                seen.add(key)
                steps.append({
                    "id": hashlib.md5(key.encode()).hexdigest()[:12],
                    "text": f"{step['keyword']} {step['text']}",
                    "metadata": {
                        "keyword": step["keyword"].lower(),
                        "step_text": step["text"],
                        "source_feature": chunk["metadata"]["feature_file"],
                        "entities": extract_entities(step["text"]),
                        "module": chunk["metadata"]["module"],
                    },
                })
    return steps


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Scrape .feature files into JSON chunks")
    parser.add_argument("--input", required=True, help="Directory containing .feature files (recursive)")
    parser.add_argument("--output", default="chunks.json", help="Output JSON file path")
    parser.add_argument("--module", default="", help="Override module name for all files")
    parser.add_argument("--steps-output", default="step_index.json", help="Output path for step index")
    args = parser.parse_args()

    input_path = Path(args.input)
    feature_files = list(input_path.rglob("*.feature"))

    if not feature_files:
        print(f"No .feature files found in {input_path}")
        return

    all_chunks: list[dict] = []

    for ff in feature_files:
        print(f"Parsing: {ff}")
        try:
            parsed = parse_feature_file(str(ff))
            chunks = build_chunks(parsed, module_override=args.module)
            all_chunks.extend(chunks)
            print(f"  → {len(parsed['scenarios'])} scenarios, {len(chunks)} chunks")
        except Exception as e:
            print(f"  ERROR: {e}")

    step_index = build_step_index(all_chunks)

    # Write chunks
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)
    print(f"\nChunks written to {args.output} ({len(all_chunks)} total)")

    # Write step index
    with open(args.steps_output, "w", encoding="utf-8") as f:
        json.dump(step_index, f, indent=2, ensure_ascii=False)
    print(f"Step index written to {args.steps_output} ({len(step_index)} unique steps)")


if __name__ == "__main__":
    main()
