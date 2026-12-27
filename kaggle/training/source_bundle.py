"""Standard-library bootstrap embedded verbatim in the training notebook."""
import base64
import binascii
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

SOURCE_INPUT = Path("/kaggle/input")
SOURCE_WORK = Path("/kaggle/working")
SOURCE_NAME = "sada-training-source.zip"
SOURCE_TEXT = "sada-training-source.b64.txt"
SOURCE_LIMIT = 2_000_000


def _source_bytes(path, limit):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"Invalid or oversized training source: {path}")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if not raw or len(raw) > limit:
        raise ValueError("Empty or oversized training source.")
    return raw


def _check_source(raw, expected):
    if not raw or len(raw) > SOURCE_LIMIT or sha256(raw).hexdigest() != expected:
        raise ValueError("Training source SHA-256 mismatch. Attach the version matching EXPECTED_SOURCE.")


def _source_input(path):
    if (not path.is_absolute() or path.is_symlink() or path.resolve() != path
            or not path.is_relative_to(SOURCE_INPUT)):
        raise ValueError("Training source must come from a trusted Kaggle Input.")
    return path


def _select_source(expected, selection=""):
    """An explicit file never causes a scan of other attached notebook outputs."""
    if selection:
        chosen = _source_input(Path(selection))
        if chosen.is_dir() and chosen != SOURCE_INPUT:
            hits = [p for name in (SOURCE_TEXT, SOURCE_NAME) for p in chosen.rglob(name)]
            if len(hits) != 1:
                raise ValueError("Set SOURCE_PATH to one exact source file in the selected dataset.")
            chosen = _source_input(hits[0])
        if chosen.name not in (SOURCE_TEXT, SOURCE_NAME) or not chosen.is_file():
            raise ValueError(f"Select {SOURCE_TEXT} or {SOURCE_NAME} with SOURCE_PATH.")
        return chosen
    texts = list(SOURCE_INPUT.rglob(SOURCE_TEXT))
    archives = list(SOURCE_INPUT.rglob(SOURCE_NAME))
    if len(texts) > 1 or not (texts or archives):
        raise ValueError(f"Set SOURCE_PATH to the current {SOURCE_TEXT} or intact {SOURCE_NAME}.")
    # Preserve fail-closed automatic discovery for existing single-version notebooks.
    for path in archives:
        _check_source(_source_bytes(_source_input(path), SOURCE_LIMIT), expected)
    return (texts or archives)[0]


def _decode_source(path, expected):
    raw = _source_bytes(_source_input(path), 3_000_000)
    try:
        decoded = base64.b64decode(b"".join(raw.removeprefix(b"\xef\xbb\xbf").split()), validate=True)
    except binascii.Error as exc:
        raise ValueError(f"Invalid Base64 in {SOURCE_TEXT}.") from exc
    _check_source(decoded, expected)
    return decoded


def validate_source(source, expected):
    """Only the pinned code ZIP can use the single reconstruction path."""
    path = Path(source)
    if path.name != SOURCE_NAME or path.is_symlink():
        raise ValueError("Select the verified training source ZIP.")
    if path == SOURCE_WORK / SOURCE_NAME:
        if path.resolve() != path:
            raise ValueError("Unsafe reconstructed training source path.")
        # A working file alone is never a source of trust.
        active = getattr(sys, "_sada_training_source", ())
        selected = active[2] if len(active) == 3 and active[:2] == (str(path), expected) else ""
        text = _select_source(expected, selected)
        if text.name != SOURCE_TEXT:
            raise ValueError(f"Attach exactly one trusted {SOURCE_TEXT}.")
        _decode_source(text, expected)
    else:
        path = _source_input(path)
    _check_source(_source_bytes(path, SOURCE_LIMIT), expected)
    return path


def load_source(expected, selection=""):
    """Resolve an intact input or restore a verified TXT without extracting code."""
    chosen = _select_source(expected, selection)
    if chosen.name == SOURCE_NAME:
        return validate_source(chosen, expected)
    decoded = _decode_source(chosen, expected)
    dest = SOURCE_WORK / SOURCE_NAME
    if SOURCE_WORK.resolve() != SOURCE_WORK or dest.is_symlink():
        raise ValueError("Unsafe reconstructed training source path.")
    if not dest.exists():
        with NamedTemporaryFile(dir=SOURCE_WORK, delete=False) as stream:
            temp = Path(stream.name)
            try:
                stream.write(decoded)
                stream.close()
                temp.replace(dest)
            finally:
                temp.unlink(missing_ok=True)
    # Never overwrite a modified or stale working copy on a rerun.
    _check_source(_source_bytes(dest, SOURCE_LIMIT), expected)
    return dest


def activate_source(expected, selection=""):
    """Prevent a notebook rerun from mixing modules across source revisions."""
    chosen = _select_source(expected, selection)
    path = load_source(expected, chosen)
    # The embedded loader and the imported runtime share this binding. Workers
    # recheck the selected input in the parent, then hash the ZIP before import.
    identity = (str(path), expected, str(chosen))
    for name in ("training", "sada_runtime", "sada", "phase2b", "phase2b_public", "ai_review", "experiments"):
        if name in sys.modules:
            loader = getattr(sys.modules[name], "__loader__", None)
            if (getattr(loader, "archive", None) != str(path)
                    or getattr(sys, "_sada_training_source", None) != identity):
                raise RuntimeError("Restart the kernel to load the matching training source.")
    if sys.path[:1] != [str(path)]:
        sys.path.insert(0, str(path))
    sys._sada_training_source = identity
    return path
