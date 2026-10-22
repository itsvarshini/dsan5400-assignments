# Discussion Questions

**Problem 1**
**(A)** Take a look at my attempt at Naive Bayes. How is it different from yours? What could you have done differently? What do you think I could have done better? Provide some comments.
**Ans:** 
1) The biggest difference is that, in my code, the function `get_metrics` takes the whole dataset of test_df through each of the metric calculations, instead of just taking test_df["author"] like the nb-solution script does. This causes issues with the code in terms of calculating the metrics and with accuracy. 
2) The Lidstone smoothing in the nb-solution script contained a "+1" in the denominator, which isn't part of the standard Lidstone smoothing formula. 
3) In the function `make_df_from_dir`, nb-solution calls pd.concat inside the for loop, which can be slow and expensive. In my solution, I called pd.concat outside the loop so as to only do it once. 
4) The Lidtsone Smoothing formula is also different between the two. nb-solution uses V + 1 whereas my code only uses V. 
5) Verbosity: My code is a lot more verbose and the nb-solution file shows how I could make some lines/blocks of code more concise. 

**(C)** Output of pytest: 
(base) varshinic@Varshinis-MacBook-Pro nb % python -m pytest tests/test_naive_bayes.py
================================================================================= test session starts ==================================================================================
platform darwin -- Python 3.14.6, pytest-9.0.3, pluggy-1.6.0
rootdir: /Users/varshinic/Documents/Georgetown/DSAN5400/dsan5400-assignments/assignment3/nb
configfile: pytest.ini
plugins: anyio-4.12.1
collected 3 items                                                                                                                                                                      

tests/test_naive_bayes.py ...                                                                                                                                                    [100%]

================================================================================== 3 passed in 0.54s ===================================================================================

**(D)** Outputs from running the model:
(base) varshinic@Varshinis-MacBook-Pro nb % python -m nb.bin.main -f data
The predictions from the Naive Bayes classifier are:
0
0
0
1
0
0
0
1
1
0


**Problem 2**
**(E)** For Simple: 'system' -> 10 docs: ['3', '1127', '2552', '3319', '5653', '8772', '8935', '14398', '16515', '16638']
For NLTK: 'system' -> 10 docs: ['3', '1127', '2552', '3319', '5653', '8772', '8935', '14398', '16515', '16638']
For NGram: 'system' -> 10 docs: ['3', '1127', '2552', '3319', '5653', '8772', '8935', '14398', '16515', '16638']

**(F)** For Simple:  'compatibility' -> 2 docs: ['8772', '14398']
For NLTK: 'compatibility' -> 2 docs: ['8772', '14398']
For NGrams: 'compatibility' -> 2 docs: ['8772', '14398']

**(G)** For Simple:  
For NLTK: 
For NGrams: 