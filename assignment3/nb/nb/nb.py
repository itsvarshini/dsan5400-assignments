import numpy as np

class NaiveBayes:
    """
    Naive Bayes (NB) classifier for text data via bags-of-words counts and Lidstone Smoothing. 

    Parameters
    ----------
    alpha : float, default = 0.1
            Smoothing parameter 

    Attributes
    ----------
    vocabulary : dict
                 Set by train(). Maps each word in the training corpus to a column index

    priors : numpy array of shape (n_classes, )
             Set by train(). Prior probability of each class

    likelihoods : numpy array of shape (n_classes, len(vocabulary))
                 Set by train(). Likelihood of each word with Lidstone Smoothing

    """
    def __init__(self, alpha = 0.1):
        self.alpha = alpha
        self.vocabulary = None
        self.priors = None
        self.likelihoods = None

    # Method 1: train
    def train(self, df):
        """
        Takes as input a pandas DataFrame containing Federalist files text to determine priors and likelihoods
        :param df: a pandas DataFrame
        :return: self
        """
        self.vocabulary = {word: idx for idx, word in
                        enumerate(set(" ".join(df['text'].tolist()).split()))}
        
        n_docs = df.shape[0]
        n_classes = df.author.nunique()

        self.priors = np.array([sum(df['author'] == auth) / n_docs for auth in range(
            n_classes)])
        
        # Create a matrix containing all 0s called training_matrix of size (n_docs,
        # len(vocabulary)), then fill it with the counts of each word for each
        # document
        # this is the bag-of-words matrix for all the documents
        training_matrix = np.zeros(shape=(n_docs, len(self.vocabulary)))

        for idx, document in enumerate(df['text'].tolist()):
            for token in document.split():
                j = self.vocabulary[token]
                training_matrix[idx, j] += 1

        # get word counts for both classes
        word_counts_per_class = {auth: np.sum(training_matrix[np.where(
            df['author'] == auth)]) for auth in range(n_classes)}
        
        self.likelihoods = np.zeros(shape=(n_classes, len(self.vocabulary)))
    
        for token, idx in self.vocabulary.items():
            for auth in range(n_classes):
                count_token_idx_in_class_auth = sum(np.squeeze(training_matrix[
                                            np.where(df['author'] == auth), idx]))
                self.likelihoods[auth, idx] = (self.alpha +
                    count_token_idx_in_class_auth) / \
                    (self.alpha * (len(self.vocabulary)) + word_counts_per_class[auth])
                
        return self

    # Method 2: test
    def test(self, df):
        """
        Takes as input a pandas DataFrame representing the disputed Federalist
        Papers and returns predictions for every text document
        :param df: a pandas DataFrame
        :return: a numpy array of predictions
        """

        if self.vocabulary is None:
            raise RuntimeError("Error! Need to call train() before test().")
         
        class_predictions = []

        for text in df['text']:
            test_vector = np.zeros(shape=(len(self.vocabulary)))
            for token in text.split():
                # skip the words that do not appear in the training corpus
                if token in self.vocabulary:
                    idx = self.vocabulary[token]
                    test_vector[idx] += 1
            # compute predictions p(y|test)
            preds = test_vector.dot(np.log(self.likelihoods).T) + np.log(self.priors)
            yhat = np.argmax(preds)
            class_predictions.append(yhat)

        return class_predictions