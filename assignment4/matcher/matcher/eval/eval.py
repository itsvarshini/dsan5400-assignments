"""Evaluation of Name Matching Algorithm."""

import logging
from sklearn.metrics import precision_score, recall_score, f1_score
from matcher.name_matcher import NameMatchScorer, ExactNameMatchScorer


METRICS = ["precision", "recall", "f1"]


def evaluate(results, metric: str):
    """ Evaluate name matching alorithm to compute the algorithm precision, recall, f1 scores. Uses Scikit-Learn's Metrics to compute these metrics. Note that this function cannot accommodate for multiclass/multilabel targets.
    
    Args:
        results: data (y, y_pred) to be evaluated
        metric (str): Evaluation metric to output. Options are 'precision', 'recall', or 'f1'.
    
    Returns:
        

    """

    if metric == "precision":
        return precision_score(results[0], results[1])

    elif metric == "recall":
        return recall_score(results[0], results[1])

    elif metric == "f1":
        return f1_score(results[0], results[1])

    else:
        logging.error("%s cannot be computed in the evaluate function." \
        "Please refer to the documentation and choose an appropriate metric", metric)