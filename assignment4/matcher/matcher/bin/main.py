import argparse
import logging
import csv
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from matcher.name_matcher import ExactNameMatchScorer, JaccardNameMatchScorer
from matcher.utils.parse_tsv import TsvIterator, comparison_to_file
from matcher.eval.eval import evaluate

INPUT_PATH = "/Users/varshinic/Documents/Georgetown/DSAN5400/dsan5400-assignments/assignment4/matcher/data/annotated-index.tsv"
OUTPUT_TRAIN_PATH = "/Users/varshinic/Documents/Georgetown/DSAN5400/dsan5400-assignments/assignment4/matcher/data/annotated-index-train.tsv"
OUTPUT_TEST_PATH = "/Users/varshinic/Documents/Georgetown/DSAN5400/dsan5400-assignments/assignment4/matcher/data/annotated-index-test.tsv"
TRUE_LABEL_COL_INDEX = 2
SCORERS = {"exact": ExactNameMatchScorer, "jaccard": JaccardNameMatchScorer}

def build_parser():
    """Build reusable Parser with CLI entrypoints."""

    parser = argparse.ArgumentParser(description = "Name Matching Algorithm")
    parser.add_argument("--input", default = INPUT_PATH, help = "Input data path")
    parser.add_argument("--outputtrain", default = OUTPUT_TRAIN_PATH, help = "Output training data path")
    parser.add_argument("--outputtest", default = OUTPUT_TEST_PATH, help = "Output test data path")
    parser.add_argument("--scorer", required = True, choices = SCORERS, help = "Type of similarity scoring technique to use")

    return parser


def main():
    args = build_parser().parse_args()
    logging.basicConfig(level = logging.INFO, format = "%(levelname)s: %(message)s", handlers = [logging.FileHandler("matcher/logs.txt"), logging.StreamHandler()])

    scorer_cls = SCORERS[args.scorer]

    # Write comparison outputs to TSV file. Use this for scoring.
    comparisons = []

    for comp in TsvIterator(args.input):
        scorer = scorer_cls(comp.name1, comp.name2)
        comp.score = scorer.score(comp.name1, comp.name2)
        comparisons.append(comp)

    with open(args.input) as fp:
        reader = csv.reader(fp, delimiter='\t')
        next(reader)
        true_labels = [int(row[TRUE_LABEL_COL_INDEX]) for row in reader]

    # Train-Test Split
    entities = sorted({c.name2 for c in comparisons})  # placeholder: your entity ID
    train_ents, _ = train_test_split(entities, test_size=0.2, random_state=42)
    train_ents = set(train_ents)

    train_idx = [i for i, c in enumerate(comparisons) if c.name2 in train_ents]
    test_idx = [i for i, c in enumerate(comparisons) if c.name2 not in train_ents]
    train = [comparisons[i] for i in train_idx]
    test = [comparisons[i] for i in test_idx]

    # Outputs
    comparison_to_file(train, args.outputtrain)
    comparison_to_file(test, args.outputtest)
    logging.info("Training: %d Comparisons to %s", len(train), args.outputtrain)
    logging.info("Testing: %d Comparisons to %s", len(test), args.outputtest)

    # Evaluate
    y_true = [true_labels[i] for i in test_idx]
    y_pred = [int(comparisons[i].score >= 0.5) for i in test_idx]

    for metric in ("precision", "recall", "f1"):
        value = evaluate(results=[y_true, y_pred], metric=metric)
        logging.info("%s: %.3f", metric, value)


if __name__ == "__main__":
    main()
    