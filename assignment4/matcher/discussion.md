1. Findings from Scoring Algorithms: 
| Type of Matching | Precision | Recall | F-1 |
|-------|-----|-------|------|
| Exact Match | 1.000  | 0.067 | 0.125 |
| Jaccard Similarity | 0.800 | 0.422 | 0.553 |
| Levenshtein | 
| Cosine Similarity | 

2. In Jaccard Similarity, if the threshold changes, we see that lowering the threshold means that more pairs of strings are concluded as being matched, which results in a higher recall because we see higher number of matches (i.e. positives), but then this means we see lower precision since the chances of false positives increase. The opposite occurs when the threshold is raised. We see higher precision but lower recall since the chance of getting a false negative is higher when the standard for two strings to match is raised close to 1.0.