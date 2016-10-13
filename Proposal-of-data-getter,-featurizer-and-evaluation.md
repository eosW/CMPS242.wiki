Describe your focus - The problem we chose is to using Yelp review text to predict rating. The core algorithm for implementing is based on model of matrix factorization (Predicting Business Ratings on Yelp,  http://cs229.stanford.edu/proj2015/013_report.pdf) and support vector machine(NRC-Canada: Building the State-of-the-Art in Sentiment Analysis of Tweets, http://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.310.7022&rep=rep1&type=pdf)


Data getter and featurizer - The data we used are from Yelp Dataset Challenge, which can be accessed at https://www.yelp.com/dataset_challenge. The dataset come with 5 .json files, during our project the only one we use is yelp_academic_dataset_review.json. The dataset is consist of various review, each review has a format as below:

“votes” : “funny”: 0, “useful”: 0, “cool”: 0, “user_id”: “123456789”, “review_id”: “123456789”, “stars”: 4, “date”: “2012-08-12”, “text”: “Burger here tastes really good, but the price is too high.”, “type”: “review”, “business_id”: “123456789"

First step of our data getter is to split text and stars information from others, since our project focus only on the relation between review text and rating star for now. More technically speaking, we transfer the .jxon files to two .csv files. The first .csv files is used for storing rating stars, the 1, 2, 3, 4, 5 “stars” are respectively transfer to value of 0, 0.25, 0.5, 0.75, 1.0, and we keep only 1 value for each line. The second .csv files is used for storing review. Each line is occupied by a single review, and each review is broke apart into single word and symbol.For the review we use as an example above, what we get is:

Burger here tastes really good , but the price is not that good .

Notice that stars and reviews are corresponded, which means the nth line of review in second file have a rating of nth line in first file. 

The second step is to pre-process the data, make it easier for use by the next steps. In this pre-processing part, two third-party library is used, they are TreeBankTokenizer and WordNetLemmalizer, both contained in nltk library (http://www.nltk.org/). The Tokenizer split word that are connected together by ' or - apart, while separate the punctuations and emoticons appended behind words. After that, the lemmatizer transfer a word to its original form, like, from am, are, was, and been to be. However, those two library cannot woke together very well sometimes; for example, the tokenizer transform can't into ca and n't, but the lemmatizer cannot lemmatize them into can and not. So, we added some extra codes to handle those situations. This step is still subject to changes

The third step of data getter is vectorization of review. Each review are turned into a n-dimensional vector, each dimension represents a specific words, while the value of that dimension is decided by the tf-idf value of words in each review. The n-dimension vectors are stored as sparse matrix, since we have a large number of review and dimension while most value turn out to be 0. The matrix is used for future analysis.
   
Evaluation criteria - We divided the dataset we got to two groups, one for training and another for testing. We use the training set for modeling, and then use our model to predict rating of test set. Evaluation of performance is based on root mean square error of rating prediction upon test set.