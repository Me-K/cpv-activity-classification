"""Train a French procurement-text classifier at CPV division level."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re
import tempfile

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
import xlrd


CPV_CODE = re.compile(r"[0-9]{8}(?:-[0-9])?")
DIVISION_CODE = re.compile(r"([0-9]{2})000000(?:-[0-9])?")
DEMO_NAMES = {
    "45": "Travaux de construction",
    "48": "Logiciels et systèmes d’information",
    "90": "Assainissement, déchets et environnement",
}
DEMO_TEXTS = {
    "45": (
        "Travaux de rénovation du bâtiment communal",
        "Construction d'une école et travaux de maçonnerie",
        "Travaux de construction et réfection de la toiture",
        "Réhabilitation du bâtiment avec travaux de gros œuvre",
    ),
    "48": (
        "Fourniture de licences logicielles de gestion",
        "Acquisition d'un logiciel de gestion de la paie",
        "Renouvellement des licences de logiciels de comptabilité",
        "Fourniture d'une solution logicielle et maintenance des licences",
    ),
    "90": (
        "Collecte et traitement des déchets ménagers",
        "Collecte des déchets recyclables et gestion du tri",
        "Entretien des réseaux d'assainissement",
        "Prestation de traitement des déchets et nettoyage urbain",
    ),
}


def primary_division(codes: object) -> str | None:
    if not isinstance(codes, list) or not codes or not isinstance(codes[0], str):
        return None
    code = codes[0].strip()
    return code[:2] if CPV_CODE.fullmatch(code) else None


def read_examples(path: Path, limit: int, min_per_class: int) -> list[tuple[str, str]]:
    examples = {}
    ambiguous = set()
    with gzip.open(path, "rt", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON record") from error
            text = row.get("objet")
            division = primary_division(row.get("cpv"))
            if row.get("orig_lang") != "FR" or not isinstance(text, str) or not division:
                continue
            text = " ".join(text.split())
            if not re.search(r"\b\w\w+\b", text):
                continue
            key = text.casefold()
            if key in examples and examples[key][1] != division:
                ambiguous.add(key)
            examples.setdefault(key, (text, division))
            if len(examples) >= limit:
                break

    unique = [pair for key, pair in examples.items() if key not in ambiguous]
    counts = Counter(division for _, division in unique)
    return [(text, division) for text, division in unique if counts[division] >= min_per_class]


def read_divisions(path: Path) -> dict[str, str]:
    with xlrd.open_workbook(str(path), on_demand=True) as workbook:
        sheet = workbook.sheet_by_index(0)
        headings = [str(value).strip().upper() for value in sheet.row_values(0)]
        if "CODE" not in headings or "FR" not in headings:
            raise ValueError("The CPV workbook must contain CODE and FR columns")
        code_column, name_column = headings.index("CODE"), headings.index("FR")
        divisions = {}
        for index in range(1, sheet.nrows):
            code = str(sheet.cell_value(index, code_column)).strip()
            name = str(sheet.cell_value(index, name_column)).strip()
            if (match := DIVISION_CODE.fullmatch(code)) and name:
                divisions[match.group(1)] = name
    if not divisions:
        raise ValueError("No division labels found in the CPV workbook")
    return divisions


def fit(examples: list[tuple[str, str]]) -> Pipeline:
    texts, divisions = zip(*examples)
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("svm", LinearSVC(random_state=42, max_iter=5000)),
    ])
    return pipeline.fit(texts, divisions)


def demo_model() -> dict:
    examples = [(text, division) for division, texts in DEMO_TEXTS.items() for text in texts]
    return {"pipeline": fit(examples), "divisions": DEMO_NAMES, "mode": "demo"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Gzipped JSON Lines dataset from the TP")
    parser.add_argument("--cpv-table", type=Path, required=True, help="French CPV 2008 workbook (.xls)")
    parser.add_argument("--output", type=Path, default=Path("out/model.joblib"))
    parser.add_argument("--limit", type=int, default=30000, help="Read at most this many distinct French titles")
    parser.add_argument("--min-per-class", type=int, default=10)
    args = parser.parse_args()
    if args.limit < 1 or args.min_per_class < 5:
        parser.error("Expected --limit >= 1 and --min-per-class >= 5")

    try:
        divisions = read_divisions(args.cpv_table)
        examples = read_examples(args.data, args.limit, args.min_per_class)
        if len({division for _, division in examples}) < 2:
            raise ValueError("At least two divisions must meet the class-size threshold")
        train, validation = train_test_split(
            examples, test_size=0.2, random_state=42, stratify=[division for _, division in examples]
        )
        evaluator = fit(train)
        texts, expected = zip(*validation)
        predicted = evaluator.predict(texts)
        print(f"Titles: {len(train)} train / {len(validation)} validation")
        print(classification_report(expected, predicted, digits=4, zero_division=0))
        print(f"Accuracy: {accuracy_score(expected, predicted):.4f}")
        print(f"Macro F1: {f1_score(expected, predicted, average='macro', zero_division=0):.4f}")

        if args.output.resolve() in (args.data.resolve(), args.cpv_table.resolve()):
            raise ValueError("Model output must differ from the input files")
        artifact = {"pipeline": fit(examples), "divisions": divisions, "mode": "trained"}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            joblib.dump(artifact, temporary)
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Model: {args.output}")
    except (OSError, ValueError, xlrd.XLRDError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
