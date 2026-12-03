"""Name Matching Algorithm."""


class NameMatchScorer:
    """Interface for scoring putative name matches."""
    
    def __init__(self, name1, name2, threshold = 0.5):
        self.name1 = name1
        self.name2 = name2
        self.threshold = threshold

    def __str__(self):
        """Convert an object to a string"""

        return f'{self.name1[:30]}... | {self.name2[:30]}...'


    def __repr__(self):
        """Unambiguous method in case __str__ method is not available."""

        return f'{self.__class__.__name__}({self.name1[:30]!r}, {self.name2[:30]!r})'


    def score(self, name1, name2):
        raise NotImplementedError


class ExactNameMatchScorer(NameMatchScorer):
    """Interface for scoring exact name matches."""

    def score(self, name1, name2):
        """Compares two strings for exact match.
        
        Args:
            name1 (str): First string provided
            name2 (str): Second string provided
        
        Returns:
            Boolean value if given strings are exaclty equal
        """

        if name1 == name2:
            return 1.0
        else:
            return 0.0


class JaccardNameMatchScorer(NameMatchScorer):
    """Interface for scoring name matches using Jaccard Similarity."""

    def score(self, name1, name2, threshold = 0.5):
        """Compares two strings for Jaccard similarity
        
        Args:
            name1 (str): First string provided
            name2 (str): Second string provided
            threshold (float): 
                
        Returns:
            Boolean value if given strings are exactly equal
        """

        chars1 = self._bigrams(name1)
        chars2 = self._bigrams(name2)

        union = chars1 | chars2

        if not union:
            return 0.0

        return len(chars1 & chars2) / len(union)


    @staticmethod
    def _bigrams(name):
        """Getting bigrams of a given string."""

        name = name.lower().strip()

        return {name[i:i + 2] for i in range(len(name) - 1)}