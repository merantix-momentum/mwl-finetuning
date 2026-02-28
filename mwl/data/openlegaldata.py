"""OpenLegalData dataset generator for German legal metadata extraction."""

import json
import logging
from dataclasses import dataclass
from typing import Any

from datasets import IterableDataset, load_dataset

from mwl.data.base import DatasetConfig, DatasetGenerator

logger = logging.getLogger(__name__)

# Placeholder for unused reference slots in fixed-length output lists.
DUMMY_REFERENCE = "N/A"


def build_system_prompt(
    max_law_refs: int | None = None,
    max_case_refs: int | None = None,
) -> str:
    """Build the system prompt, optionally limiting reference counts."""
    na = DUMMY_REFERENCE

    law_desc = "Liste der zitierten Gesetzesstellen"
    if max_law_refs is not None:
        law_desc = f"Liste der ersten {max_law_refs} zitierten Gesetzesstellen"

    case_desc = "Liste der zitierten Aktenzeichen"
    if max_case_refs is not None:
        case_desc = (
            f"Liste der ersten {max_case_refs} zitierten Aktenzeichen; "
            f'verwende "{na}" als Platzhalter für ungenutzte Einträge'
        )

    # Build example snippets reflecting the fixed-length format
    law_example = '"§ 823 BGB", "§ 242 BGB"'

    if max_case_refs is not None:
        case_example = ", ".join(['"I ZR 124/06"', '"XII ZR 123/22"'] + [f'"{na}"'] * (max_case_refs - 2))
    else:
        case_example = '"I ZR 124/06", "XII ZR 123/22"'

    return (
        "Du bist ein Experte für deutsches Recht. Deine Aufgabe ist es, "
        "strukturierte Metadaten aus Gerichtsentscheidungen zu extrahieren.\n\n"
        "Extrahiere folgende Informationen aus dem gegebenen Text:\n"
        '1. decision_type: Art der Entscheidung (z.B. "Urteil", "Beschluss")\n'
        "2. jurisdiction: Rechtsgebiet "
        '(z.B. "Zivilrecht", "Strafrecht", "Verwaltungsrecht", "Arbeitsrecht")\n'
        f"3. case_references: {case_desc} (z.B. [{case_example}])\n"
        f"4. law_references: {law_desc} (z.B. [{law_example}])\n\n"
        "Wichtig: Gib nur Referenzen an, die wörtlich im Text vorkommen. "
        "Erfinde keine Referenzen und extrapoliere nicht "
        "(z.B. keine fortlaufende Nummerierung wie Satz 1, Satz 2, Satz 3, ...). "
        "Keine Duplikate.\n\n"
        "Antworte ausschließlich mit einem kompakten JSON-Objekt "
        "(eine Zeile, keine Einrückung) im folgenden Format:\n"
        '{"decision_type": "...", "jurisdiction": "...", '
        '"case_references": ["..."], "law_references": ["..."]}'
    )


# Default prompt (no reference limits) for backward compatibility
LEGAL_SYSTEM_PROMPT = build_system_prompt()

USER_PROMPT_TEMPLATE = """Extrahiere die Metadaten aus folgender Gerichtsentscheidung:

{text}"""


# ---- Reference filtering ----


def _normalize_ws(text: str) -> str:
    """Collapse all whitespace to single spaces."""
    return " ".join(text.split())


def _find_in_text(ref: str, text: str) -> int:
    """Find reference in text with fuzzy whitespace matching.

    Returns character position (in normalized text) or -1.
    """
    return _normalize_ws(text).find(_normalize_ws(ref))


def filter_references(
    refs: list[str],
    text: str,
    max_refs: int | None = None,
) -> list[str]:
    """Filter references to those present in the text, sorted by appearance.

    Args:
        refs: Candidate reference strings.
        text: The (possibly truncated) input text to match against.
        max_refs: Keep at most this many references (None = no limit).

    Returns:
        De-duplicated list sorted by first appearance, capped at *max_refs*.
    """
    # Match each reference against the text
    found: list[tuple[int, str]] = []
    for ref in refs:
        pos = _find_in_text(ref, text)
        if pos >= 0:
            found.append((pos, ref))

    # Sort by appearance order
    found.sort(key=lambda x: x[0])

    # De-duplicate (preserve first occurrence)
    seen: set[str] = set()
    result: list[str] = []
    for _, ref in found:
        key = _normalize_ws(ref)
        if key not in seen:
            seen.add(key)
            result.append(ref)

    if max_refs is not None:
        result = result[:max_refs]
    return result


@dataclass
class OpenLegalDataConfig(DatasetConfig):
    """Configuration for OpenLegalData dataset."""

    dataset_name: str = "harshildarji/openlegaldata"
    split: str = "main"
    train_ratio: float = 0.9  # 90% train, 10% val
    # Limit total samples (None = use all)
    max_samples: int | None = None
    # Cap number of reference labels per sample (None = no limit).
    # References are filtered to those present in the (truncated) input
    # text, sorted by appearance, then capped at this value.
    max_law_references: int | None = None
    max_case_references: int | None = None


class OpenLegalDataGenerator(DatasetGenerator):
    """
    Generator for the OpenLegalData German court decisions dataset.

    Loads from HuggingFace and extracts:
    - Input: concatenated tenor + tatbestand + entscheidungsgruende
    - Labels: type, court.jurisdiction, references.law, references.case
    """

    dataset_id = "openlegaldata"

    def __init__(self, config: OpenLegalDataConfig | None = None):
        self.config = config or OpenLegalDataConfig()
        self._base_dataset: IterableDataset | None = None

    def _get_base_dataset(self) -> IterableDataset:
        """Load and cache the base processed dataset."""
        if self._base_dataset is None:
            logger.info(f"Loading OpenLegalData ({self.config.split}) with streaming...")
            hf_dataset = load_dataset(self.config.dataset_name, split=self.config.split, streaming=True)

            # Apply processing via map (lazy, memory-efficient)
            processed = hf_dataset.map(self._process_example)
            # Filter out rows with missing data
            processed = processed.filter(lambda row: bool(row.get("input_text")) and bool(row.get("labels")))

            # Apply max_samples limit if set
            if self.config.max_samples is not None:
                processed = processed.take(self.config.max_samples)

            self._base_dataset = processed

        return self._base_dataset

    def train_dataset(self) -> IterableDataset:
        """Generate training dataset as HuggingFace IterableDataset."""
        base = self._get_base_dataset()

        if self.config.max_samples is not None:
            # With limited samples, calculate train size
            train_size = int(self.config.max_samples * self.config.train_ratio)
            return base.take(train_size)

        # For streaming without known size, we need to filter by index
        # This uses a generator that tracks position
        return self._split_by_ratio(base, is_train=True)

    def val_dataset(self) -> IterableDataset:
        """Generate validation dataset as HuggingFace IterableDataset."""
        base = self._get_base_dataset()

        if self.config.max_samples is not None:
            # With limited samples, calculate split point
            train_size = int(self.config.max_samples * self.config.train_ratio)
            return base.skip(train_size)

        # For streaming without known size, we need to filter by index
        return self._split_by_ratio(base, is_train=False)

    def _split_by_ratio(self, dataset: IterableDataset, is_train: bool) -> IterableDataset:
        """Split dataset by ratio using deterministic sampling."""
        # Use a simple hash-based split for consistent train/val assignment
        ratio = self.config.train_ratio

        def filter_fn(example: dict, idx: int) -> bool:
            # Use index to deterministically assign to train or val
            in_train = (idx % 100) < int(ratio * 100)
            return in_train if is_train else not in_train

        return dataset.filter(filter_fn, with_indices=True)

    def _process_example(self, example: dict[str, Any]) -> dict[str, Any]:
        """Process a single example to extract input text and labels."""
        formatted = self.format_example(example)
        if formatted is None:
            return {
                "input_text": None,
                "labels": None,
                "system_prompt": None,
                "all_law_references": None,
                "all_case_references": None,
            }
        return formatted

    def format_example(self, example: dict[str, Any]) -> dict[str, str] | None:
        """
        Format a single example for training.

        Extracts text sections and labels from raw OpenLegalData format.
        """
        # Extract and concatenate text sections
        # Note: These fields are lists of strings in the dataset
        text_parts = []
        for field_name in ["tenor", "tatbestand", "entscheidungsgründe"]:
            value = example.get(field_name)
            if value is not None:
                # Handle lists (the actual format) and strings
                if isinstance(value, list):
                    text = " ".join(str(item) for item in value if item)
                else:
                    text = str(value)
                text = text.strip()
                if text and text.lower() not in ("none", "[]"):
                    text_parts.append(text)

        input_text = "\n\n".join(text_parts)

        # Skip if text is too short or too long
        if len(input_text) < self.config.min_text_length:
            return None
        if len(input_text) > self.config.max_text_length:
            input_text = input_text[: self.config.max_text_length]

        # Extract labels and filter references to those actually in the
        # (truncated) input text, sorted by appearance.
        labels = self._extract_labels(example)
        all_law = filter_references(labels["law_references"], input_text)
        all_case = filter_references(labels["case_references"], input_text)

        # Law references: capped only (no dummy padding)
        labels["law_references"] = (
            all_law[: self.config.max_law_references] if self.config.max_law_references is not None else all_law
        )

        # Case references: capped + padded to fixed length with dummy
        na = DUMMY_REFERENCE
        if self.config.max_case_references is not None:
            capped = all_case[: self.config.max_case_references]
            labels["case_references"] = capped + [na] * (self.config.max_case_references - len(capped))
        else:
            labels["case_references"] = all_case

        return {
            "input_text": input_text,
            "labels": json.dumps(labels, ensure_ascii=False, separators=(",", ":")),
            "system_prompt": build_system_prompt(
                self.config.max_law_references,
                self.config.max_case_references,
            ),
            # Uncapped references for evaluation ground truth
            "all_law_references": json.dumps(all_law, ensure_ascii=False),
            "all_case_references": json.dumps(all_case, ensure_ascii=False),
        }

    def _extract_labels(self, example: dict[str, Any]) -> dict[str, Any]:
        """Extract structured labels from an example."""
        labels = {
            "decision_type": None,
            "jurisdiction": None,
            "case_references": [],
            "law_references": [],
        }

        # Decision type
        type_val = example.get("type")
        if type_val is not None:
            str_val = str(type_val).strip()
            if str_val and str_val.lower() != "none":
                labels["decision_type"] = str_val

        # Jurisdiction from court info
        court = example.get("court")
        if isinstance(court, dict):
            jurisdiction = court.get("jurisdiction")
            if jurisdiction is not None:
                str_val = str(jurisdiction).strip()
                if str_val and str_val.lower() != "none":
                    labels["jurisdiction"] = str_val
        elif court is not None:
            str_val = str(court).strip()
            if str_val and str_val.lower() != "none":
                labels["jurisdiction"] = str_val

        # References
        refs = example.get("references")
        if isinstance(refs, dict):
            law_refs = refs.get("law")
            if law_refs is not None:
                try:
                    labels["law_references"] = [
                        str(ref).strip() for ref in law_refs if ref is not None and str(ref).strip()
                    ]
                except TypeError:
                    pass
            case_refs = refs.get("case")
            if case_refs is not None:
                try:
                    labels["case_references"] = [
                        str(ref).strip() for ref in case_refs if ref is not None and str(ref).strip()
                    ]
                except TypeError:
                    pass

        return labels

    def get_system_prompt(self) -> str:
        """Return the German legal extraction system prompt."""
        return build_system_prompt(
            self.config.max_law_references,
            self.config.max_case_references,
        )
