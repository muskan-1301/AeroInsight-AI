# AeroInsight AI

A Saras **Build AI with AWS** course project for exploring airline feedback. The Streamlit dashboard shows the original comments, rating and sentiment distributions, common service areas and exploratory NLP topics. A new review gets a star estimate, a satisfaction label and service suggestions with the words that triggered them.

## Run locally

Requires Python 3.10 or later. From the repository root:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python aero.py --predict "The crew was not helpful. The bag was lost."
python -m streamlit run dashboard.py
```

The included 30 reviews are synthetic and cover six scenario groups. To use an authorized dataset, supply a UTF-8 CSV with `review`, `rating` (1–5) and `group`. Group related reviews from the same source or scenario together so they stay in the same validation fold. Use `python aero.py --reviews path/to/reviews.csv` for the CLI or set `AERO_REVIEWS` before starting Streamlit. Keep any passenger identifiers out of the CSV.

## How it works

| Step | Implementation |
|---|---|
| Prepare reviews | Validate ratings and groups, normalize text for duplicate detection and retain original text in the dashboard |
| Estimate satisfaction | TF-IDF unigrams and bigrams feed a Ridge model. Round and limit its estimate to 1–5, then map 1–2 to dissatisfied, 3 to neutral and 4–5 to satisfied |
| Identify tone and themes | A small lexicon handles simple negation such as “not helpful”. LDA independently groups recurring terms in the dashboard |
| Explain service suggestions | Multiple keyword matches may point to separate service issues. Show the matching words alongside each action |
| Evaluate | Hold out entire groups and fit the vocabulary inside each fold. Compare with the training-fold median. Withhold a rating when no training terms are present |

### Local evaluation

| Method | Mean absolute error | Exact accuracy |
|---|---:|---:|
| TF-IDF and Ridge | 0.9333 stars | 26.67% |
| Training-fold median | 1.2000 stars | 20.00% |

These are results from five grouped folds on 30 synthetic reviews. Mean absolute error measures how many stars the predictions miss by on average. Exact accuracy requires the exact star rating. The sample is for demonstrating the workflow. Tone and service suggestions use separate rules and can miss context or sarcasm.

Four model and data tests passed locally. A Streamlit application test also loaded both dashboard tabs, filtered the sample and submitted a review.

## AWS demonstration

For an AWS demonstration, install the same requirements on an authorized EC2 Linux instance and run Streamlit there. One way to view it without exposing the Streamlit port is to run it on loopback and forward port 8501 over your existing SSH access.

```sh
# On the EC2 instance, from the repository root
python -m streamlit run dashboard.py --server.address 127.0.0.1
# On your computer, using your instance username and address
ssh -L 8501:127.0.0.1:8501 USER@INSTANCE
```

Open `http://localhost:8501`. EC2 hosting was documented for the course demo and was not deployed during verification.

## Reference and attribution

Hridayjit Nanda’s [BritishAirwaysAI](https://github.com/HridayjitNanda1/AI-Driven-Predictive-Customer-Satisfaction-and-Personalized-Experience-Recommendations) and accompanying Saras sample report informed the assignment scope. The reference repository declared no code license at inspection. AeroInsight uses newly written code, reviews and documentation. It contains no upstream code, dataset, charts or saved model files.

[Simple viva notes](VIVA.md)
