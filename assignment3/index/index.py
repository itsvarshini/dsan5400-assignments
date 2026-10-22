# file should be run using:
# python index.py -f [path_to_collection] -t [tokenizer] -s [flag for whether to stem]

# Imports
from pathlib import Path
import numpy as np
import pandas as pd
import xml.etree.ElementTree as ET
import argparse

import string
import nltk
from nltk import word_tokenize
from nltk.stem.porter import PorterStemmer

from collections import Counter
from itertools import islice

# Part (A)
# read in the documents from 20newsgroups-initial.xml
# parse the XML content using an XML parser like ElementTree
# verify that your program can handle other documents in the same exact format using 20newsgroups-additional.xml
def read_xml_doc(dataset, item_path = "./doc"):
    """
    Read and parse the provided XML dataset

    :param dataset: path of XML dataset
    :param item_path = XML path to the repeated elements in the dataset

    """

    tree = ET.parse(dataset)
    root = tree.getroot()

    rows = []

    for item in root.findall(item_path):
        row = dict(item.attrib)

        for child in item:
            i = child.tag.split("}")[-1] 
            row[i] = (child.text or "").strip()

        rows.append(row)

    return rows


# Part (B)
# write a tokenizer to tokenize the extracted text
    # write an interface that acts as the base class for your tokenizer
# write a few different tokenizers
    # simply tokenize by whitespace
    # use an off-the-shelf tokenizer
    # tokenize text into n-grams where n is a parameter of that tokenizer function
        # The n-grams should be taken over characters, not words
        # Use n=4 as a default value
# take the output of that process and perform basic normalization by lowercasing and removing punctuation
#tokenizer_string.lower().strip(string.punctuation)

class Tokenizer:
    """Tokenizer Interface"""

    def __init__(self, stem = False):
        self.stem_tokens = stem
        self.stemmer = PorterStemmer()

    def tokenize(self, text):
        """
        Split given text into tokens

        :param tokens: Text to tokenize  
        """
        raise NotImplementedError("Please use tokenize()!")
    
    def stem(self, tokens):
        """
        Stem the tokens

        :param text: Tokens to stem
        """
        return [self.stemmer.stem(token) for token in tokens]


class SimpleTokenizer(Tokenizer):
    """Removes whitespace and simply tokenizes given text"""
    def tokenize(self, text):
        """
        :param text: Text to tokenize
        """
        tokens = text.split()

        table = str.maketrans("", "", string.punctuation)
        tokens = [t.lower().translate(table) for t in tokens]
        tokens = [t for t in tokens if t]

        if self.stem_tokens:
            tokens = self.stem(tokens)

        return tokens

class NLTKTokenizer(Tokenizer):
    """Uses NLTK's word_tokenize to tokenize given text"""

    def __init__(self, stem = False):
        super().__init__(stem = stem)
                
        try:
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            nltk.download("punkt_tab", quiet = True)
            nltk.download("punkt", quiet = True)

    def tokenize(self, text):
        """
        :param text: Text to tokenize
        """
        tokens = word_tokenize(text)

        table = str.maketrans("", "", string.punctuation)
        tokens = [t.lower().translate(table) for t in tokens]
        tokens = [t for t in tokens if t]

        if self.stem_tokens:
            tokens = self.stem(tokens)

        return tokens

        
class NGramTokenizer(Tokenizer):
    """Tokenizes given text to provided n-value of ngrams (default n = 4)"""

    def __init__(self, n = 4, stem = False):
        super().__init__(stem = stem)
        self.n = n

    def tokenize(self, text):
        """
        :param text: Text to tokenize
        """
        grams = [text[i:i + self.n] for i in range(len(text) - self.n + 1)]
        punct_table = str.maketrans("", "", string.punctuation)
        # cleaned_grams = []
        # for g in grams:
        #     cleaned_grams = g.lower().translate(punct_table)
        cleaned_grams = [g.lower().translate(punct_table) for g in grams]
        return [g for g in cleaned_grams if g]


# Part(C)
# Stem the tokens using the Porter Stemmer from nltk
# class PorterStemmer(Tokenizer):
#     def __init__(self, stem = True):
#         self.stem_tokens = stem

#         self.stemmer = PorterStemmer()

#     def stem(self, tokens):
#         return [self.stemmer.stem(token) for token in tokens]


# Part (D)
# build three indexes, one for each tokenizer strategy (Each postings list should contain the (docid, term frequency) pairs we saw in class)
# use the pseudocode from assignment instructions

def index_builder(df, tokenizer):
    """
    Build an inverted index for each tokenizer option.

    :params df: DataFrame for index creation
    :params tokenizer: tokenizer option to use (simple, nltk, ngrams)
    
    """
    index = dict()

    for docid, text_body in zip(df["docid"], df["msgtext"]):
    # for the raw text you’re pulling out of the xml

        list_of_tokens = tokenizer.tokenize(text_body)
        #list_of_stemmed_tokens = tokenizer.stem(list_of_tokens) # removing since stemming happens inside tokenize()

        term_frequency = Counter(list_of_tokens)

        for token, tf in term_frequency.items():
            if token in index:
                index[token] += [(docid, tf)]
            else:
                index[token] = [(docid, tf)]

    return index

# Part (E), (F), (G)
def search_term(term, index, tokenizer):
    """
    Given a term, search inverted index for its docids

    :param term: Text string to search for
    :param index: List of (docid, tf) pairs from index_builder()
    :param tokenizer: Tokenizer option chosen to tokenize
    """
    search_results = None

    for t in tokenizer.tokenize(term):
        docids = set()
        for docid, tf in index.get(t, []):
            docids.add(docid)

        if search_results is None:
            search_results = docids
        else:
            # keep only the docids that appear in both sets
            search_results = {d for d in search_results if d in docids}

    if search_results is None:
        return []

    return sorted(search_results, key=int)




tokenizer_options_dict = {
    "simple": SimpleTokenizer,
    "nltk": NLTKTokenizer,
    "ngram": NGramTokenizer
}


def main():
    parser = argparse.ArgumentParser(description = "Parse an XML dataset")
    parser.add_argument("-f", "--file", required = True, help = "Path to the XML dataset")
    parser.add_argument("-t", "--tokenizer", default = "simple", choices = list(tokenizer_options_dict), help = "Tokenizer option to use")
    parser.add_argument("--item-path", default = "./doc", help = "Path to the repeated record elements")
    parser.add_argument("-s", "--stem", action = "store_true", help = "Flag: apply stemming")
    args = parser.parse_args()

    rows = read_xml_doc(args.file, args.item_path)
    df = pd.DataFrame(rows)

    print(f"Parsed {len(df)} items")
    print(df[["docid", "msgtext"]].head())

    for tokenizer_name, tokenizer_opt in tokenizer_options_dict.items():
        print(f"For {tokenizer_name}:")
        tokenizer = tokenizer_opt(stem = args.stem)
        index = index_builder(df, tokenizer)
        print(f"Length of index: {len(index)}")
        print(f"Sample:\n{list(islice(index.items(), 5))}")

        ids = search_term("compatibility", index, tokenizer)
        print(f"'compatibility' -> {len(ids)} docs: {ids}")



if __name__ == "__main__":
    main()