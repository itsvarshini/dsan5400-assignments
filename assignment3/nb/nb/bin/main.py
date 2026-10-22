# Imports
import argparse

# Imports from this project
from nb.nb import NaiveBayes
from nb.utils.load_data import build_dataframe

def main():
    parser = argparse.ArgumentParser(description = "Naive Bayes Classifier")
    parser.add_argument("-f", "--input-directory", required = True, help = "Directory containing text files")

    args = parser.parse_args()

    # Load to train and test datasets
    train_df, test_df = build_dataframe(args.input_directory)

    # Train and Test the model
    mod = NaiveBayes()
    mod.train(train_df)
    preds = mod.test(test_df)

    # Print predictions
    print("The predictions from the Naive Bayes classifier are:")
    for p in preds:
        print(p)


if __name__ == "__main__":
    main()