# AeroInsight AI viva notes

## 30-second explanation

“AeroInsight analyzes airline reviews. A model reads the words and estimates a one-to-five-star rating. Separate rules check the tone and show which service areas to look at. For example, a review can mention both a lost bag and unhelpful crew, so the app suggests two actions. The dashboard also shows the original reviews so someone can check the result.”

## Questions you can expect

**What is TF-IDF?** It turns a review into numbers. It gives more weight to words or short phrases that help distinguish that review from others. The word pair “not helpful” can carry a different signal from “helpful”.

**Why use Ridge?** A star score is ordered. Predicting four stars for a five-star review is a smaller mistake than predicting one. Ridge estimates a numerical score and limits how strongly it relies on any one feature. The app rounds the result to a whole star.

**What is leakage and how did this project reduce it?** Leakage means giving training information it would not have when predicting new reviews. The test keeps related review groups together and learns the TF-IDF vocabulary on the training portion of each fold.

**What did the numbers show?** Across five folds on 30 synthetic reviews, the model missed by about 0.93 stars on average. The median baseline missed by 1.20 stars. The model got 8 out of 30 exact ratings. These numbers describe the demo dataset.

**How do topics, tone and predictions differ?** LDA looks for groups of words that appear together. The tone rule reads positive and negative words and handles simple negation. The star model predicts the rating, and keyword rules suggest actions for identified service areas.

**What did you use as a reference?** Hridayjit Nanda's project and sample report supplied the assignment scope. This implementation was created with AI assistance and uses original code and synthetic reviews. The tests ran locally. AWS hosting steps are documented.

## Demo in one minute

1. Open the dashboard and filter for one-star reviews.
2. Type “The crew was not helpful. The bag was lost.” into Analyze a review.
3. Show the two service suggestions and their matching words.
4. Open the grouped validation results and explain mean absolute error in one sentence.
