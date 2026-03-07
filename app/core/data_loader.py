import pickle
import re
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from app.core.config import settings, NEWSGROUPS_DIR, PROCESSED_DIR
from app.core.preprocessing import process_document


# Category name → integer label (alphabetical, matches sklearn convention)
CATEGORIES: list[str] = sorted(
    [
        "alt.atheism",
        "comp.graphics",
        "comp.os.ms-windows.misc",
        "comp.sys.ibm.pc.hardware",
        "comp.sys.mac.hardware",
        "comp.windows.x",
        "misc.forsale",
        "rec.autos",
        "rec.motorcycles",
        "rec.sport.baseball",
        "rec.sport.hockey",
        "sci.crypt",
        "sci.electronics",
        "sci.med",
        "sci.space",
        "soc.religion.christian",
        "talk.politics.guns",
        "talk.politics.mideast",
        "talk.politics.misc",
        "talk.religion.misc",
    ]
)

CATEGORY_TO_LABEL: dict[str, int] = {cat: i for i, cat in enumerate(CATEGORIES)}


# Files are Latin-1 encoded (source Kaggle)
# Returning contents in string if encoding == latin-1
def _read_file(path: Path) -> str:
    try:
        return path.read_text(encoding="latin-1", errors="replace")
    except Exception:
        return ""


# Split on the first blank line which removes Path, From, Subject etc..
def _strip_headers(text: str) -> str:
    parts = re.split(r"\n\s*\n", text, maxsplit=1)
    if len(parts) == 2:
        return parts[1]
    return text


# Takes in the newsgroups_dir
def load_raw_documents(newsgroups_dir: Path = NEWSGROUPS_DIR) -> list[dict]:
    documents = []
    doc_index = 0

    for category in sorted(newsgroups_dir.iterdir()):
        if not category.is_dir():
            continue
        cat_name = category.name
        if cat_name not in CATEGORY_TO_LABEL:
            continue  # skip any stray directories

        label = CATEGORY_TO_LABEL[cat_name]

        for post_file in sorted(category.iterdir()):
            if not post_file.is_file():
                continue

            raw_text = _read_file(post_file)
            body = _strip_headers(raw_text)

            documents.append(
                {
                    "id": f"doc_{doc_index:05d}",
                    "text": body,
                    "category": cat_name,
                    "label": label,
                    "_path": str(post_file),  # kept for debugging, not persisted
                }
            )
            doc_index += 1

    return documents


# TODO: change force to False after testing
def load_and_preprocess(force: bool = True) -> list[dict]:
    out_path = Path(settings.PROCESSED_DOCS_PATH)

    if out_path.exists() and not force:
        print(f"Loading preprocessed documents from cache: {out_path}")
        with open(out_path, "rb") as f:
            return pickle.load(f)

    print(f"Reading raw files from: {NEWSGROUPS_DIR}")
    raw_docs = load_raw_documents()
    total_raw = len(raw_docs)
    print(f"Raw files found: {total_raw:,}")

    cleaned_docs = []
    skipped = 0

    for doc in tqdm(raw_docs, desc="Preprocessing", unit="doc"):
        cleaned_text = process_document(doc["text"])
        if cleaned_text is None:
            skipped += 1
            continue

        cleaned_docs.append(
            {
                "id": doc["id"],
                "text": cleaned_text,
                "category": doc["category"],
                "label": doc["label"],
            }
        )

    kept = len(cleaned_docs)
    _print_stats(total_raw, skipped, kept, cleaned_docs)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(cleaned_docs, f)

    print(f"\nSaved {kept:,} documents → {out_path}")
    return cleaned_docs


def _print_stats(total: int, skipped: int, kept: int, docs: list[dict]) -> None:
    print(f"\nPreprocessing summary:")
    print(f"  Raw:     {total:,}")
    print(f"  Skipped: {skipped:,}  ({100 * skipped / total:.1f}%)")
    print(f"  Kept:    {kept:,}  ({100 * kept / total:.1f}%)")

    counts = Counter(d["category"] for d in docs)
    print("\n  Per-category document counts:")
    for cat in CATEGORIES:
        count = counts.get(cat, 0)
        print(f"    {cat:<40} {count:>5}  ")
