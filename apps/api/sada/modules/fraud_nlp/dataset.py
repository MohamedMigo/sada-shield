"""Validate the licensed ASLC-448 v5 workbook and partition whole duplicate families."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from openpyxl import load_workbook
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .preprocessing import contains_arabic, normalize_arabic

DATASET_DOI = "10.17632/p384bgyzz3.5"
WORKBOOK_SHA256 = "c797ac903e06834ed2b4bbbd71463bdfa2cac1529a2e4b50b89fb2c47f996ee6"
LABELS = ("not_scam", "scam")
SEED = 42
SIMILARITY = 0.70


@dataclass(frozen=True)
class Example:
    id: str
    text: str
    label: str


def validate_rows(rows) -> list[Example]:
    header = next(rows, ())
    fields = ("conversation_id", "full_conversation", "label", "label_binary")
    if any(header.count(name) != 1 for name in fields):
        raise ValueError("Workbook needs unique ID, conversation, label and binary label columns.")
    columns = [header.index(name) for name in fields]
    examples = []
    seen = set()
    for number, row in enumerate(rows, start=2):
        if len(row) <= max(columns):
            raise ValueError(f"Missing fields on row {number}.")
        identifier, text, label, binary = (row[index] for index in columns)
        if not isinstance(identifier, str) or not identifier.strip() or identifier.strip() in seen:
            raise ValueError(f"Missing or repeated conversation ID on row {number}.")
        if not isinstance(text, str) or not contains_arabic(normalize_arabic(text)):
            raise ValueError(f"Missing Arabic conversation on row {number}.")
        if label not in LABELS or binary != LABELS.index(label):
            raise ValueError(f"Unknown or inconsistent label on row {number}.")
        seen.add(identifier.strip())
        examples.append(Example(identifier.strip(), text, label))
    if {row.label for row in examples} != set(LABELS):
        raise ValueError("Both scam and not_scam examples are required.")
    return examples


def load_aslc448(path: Path) -> list[Example]:
    if not path.is_file():
        raise ValueError("ASLC-448 workbook is missing. See docs/phase-1a.md.")
    if sha256(path.read_bytes()).hexdigest() != WORKBOOK_SHA256:
        raise ValueError("Workbook does not match the verified ASLC-448 v5 SHA-256.")
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        return validate_rows(book["Sheet1"].values)
    finally:
        book.close()


def duplicate_groups(examples: list[Example]) -> tuple[list[Example], list[int]]:
    # Sort before keeping a representative so source row order cannot change the split.
    unique: dict[str, Example] = {}
    for row in sorted(examples, key=lambda item: item.id):
        key = normalize_arabic(row.text)
        previous = unique.setdefault(key, row)
        if previous.label != row.label:
            raise ValueError("An exact normalized conversation has conflicting labels.")

    # An exhaustive, vocabulary-free comparison is practical for this 448-row corpus.
    # Join transitive matches before assigning any fold.
    signatures = [{key[i:i+4] for i in range(max(1, len(key)-3))} for key in unique]
    parents = list(range(len(signatures)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for i, left in enumerate(signatures):
        for j in range(i):
            right = signatures[j]
            shared = len(left & right)
            if shared >= SIMILARITY * (len(left) + len(right) - shared):
                parents[root(i)] = root(j)
    return list(unique.values()), [root(i) for i in range(len(parents))]


def split_examples(examples: list[Example]):
    rows, groups = duplicate_groups(examples)
    labels = [row.label for row in rows]
    least_groups = min(len({g for g, y in zip(groups, labels) if y == label}) for label in LABELS)
    folds = min(5, least_groups)
    if folds < 3:
        raise ValueError("Each class needs at least three independent groups for a three-way split.")
    if len(set(groups)) == len(rows):
        splits = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED).split(rows, labels)
    else:
        splits = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=SEED).split(rows, labels, groups)
    parts = {"train": [], "validation": [], "test": []}
    for fold, (_, indices) in enumerate(splits):
        name = ("test", "validation")[fold] if fold < 2 else "train"
        parts[name].extend(rows[i] for i in indices)
    if any({row.label for row in part} != set(LABELS) for part in parts.values()):
        raise ValueError("Group-preserving split lacks class coverage. Training stopped.")
    audit = {
        "source_rows": len(examples), "exact_duplicates_removed": len(examples) - len(rows),
        "independent_groups": len(set(groups)), "near_duplicate_families": sum(
            n > 1 for n in Counter(groups).values()
        ), "seed": SEED, "folds": folds, "char4_jaccard_threshold": SIMILARITY,
    }
    return parts, audit
