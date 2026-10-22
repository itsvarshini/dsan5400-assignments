# imports
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from nb.nb import NaiveBayes # import Naive Bayes class from NB module from NB package 

# Step 1: load the unit test data 
test_data = Path(__file__).parent/ "data" / "docs.txt"

def load_test_data(f = test_data):
    rows = []

    with open(f) as fp:

        for line in fp:

            # Strip each line of whitespace
            line = line.strip()

            # Skip any blank lines
            if not line:
                continue

            # Remove stopwords
            # text = text.join(w for w in text.lower().split() if w not in {"and", "the", "of", "with"})

            # Identify the class and the text 
            labels_dict = {"-": 0, "+": 1}
            label, text = line.split(maxsplit = 1)
            rows.append({"author": labels_dict[label], "text": text})

    return pd.DataFrame(rows)


# Step 2: create the model
def create_model():
    return NaiveBayes(alpha = 1.0).train(load_test_data())


# Test 1: test the priors
def test_priors():
    mod = create_model()

    # Taking the expected priors
    expected_priors = [3/5, 2/5]
    assert np.allclose(mod.priors, expected_priors)


# Test 2: test the likelihoods
def test_likelihoods():
    mod = create_model()

    # Taking the calculated priors for each class (+/-) from the textbook as the expected priors
    expected_likelihoods = {
        "predictable": (2/34, 1/29),
        "no": (2/34, 1/29),
        "fun": (1/34, 2/29)
    }

    # Calculate the likelihoods for each label and compare against the expected_priors
    for label, (p0, p1) in expected_likelihoods.items():
        idx = mod.vocabulary[label]

        assert mod.likelihoods[0, idx] == pytest.approx(p0)
        assert mod.likelihoods[1, idx] == pytest.approx(p1)


# Test 3: test if the likelihoods sum up to 1
def test_sum_of_likelihoods():
    mod = create_model()

    assert np.allclose(mod.likelihoods.sum(axis = 1), 1.0)


if __name__ == "__main__":
    test_priors()
    test_likelihoods()
    test_sum_of_likelihoods()