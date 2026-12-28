"""Train and evaluate a text-to-star model and explain service suggestions."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from sklearn.decomposition import LatentDirichletAllocation
from sklearn.dummy import DummyRegressor
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

SAMPLE = Path(__file__).with_name("demo_reviews.csv")
SERVICE = {
    "Flight timing": ({"delay", "delayed", "cancelled", "connection"}, "Check the disruption and rebooking options."),
    "Baggage": ({"bag", "bags", "baggage", "luggage", "suitcase"}, "Check the baggage record and give a delivery update."),
    "Cabin comfort": ({"seat", "seats", "legroom", "cabin"}, "Review seat condition and cabin comfort."),
    "Staff support": ({"staff", "crew", "agent", "agents"}, "Review the interaction and follow up with the passenger."),
    "Food and drink": ({"meal", "food", "water", "drink"}, "Check catering availability and the service record."),
}
POSITIVE = {"helpful", "clean", "comfortable", "friendly", "excellent", "quick", "great", "good", "smooth", "polite"}
NEGATIVE = {"rude", "dirty", "broken", "awful", "late", "poor", "terrible", "lost", "cold", "slow"}
NEGATIONS = {"no", "not", "never", "wasn't", "weren't", "isn't", "didn't", "couldn't"}


def tokens(review):
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[.!?,;]", review.lower().replace("’", "'"))


def review_signals(review):
    words = tokens(review)
    score, scope = 0, 0
    for word in words:
        if word in NEGATIONS:
            scope = 3
        elif word in ".!?,;" or word in {"but", "however"}:
            scope = 0
        else:
            weight = int(word in POSITIVE) - int(word in NEGATIVE)
            score += -weight if scope else weight
            scope = max(0, scope - 1)

    matches = []
    for area, (terms, action) in SERVICE.items():
        evidence = sorted(terms.intersection(words))
        if evidence:
            matches.append({"area": area, "words": evidence, "suggestion": action})
    sentiment = "Positive" if score > 0 else "Negative" if score < 0 else "Neutral"
    return sentiment, matches


def read_reviews(path):
    rows = []
    seen = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"review", "rating", "group"} <= set(reader.fieldnames or []):
            raise ValueError("CSV requires review, rating and group columns.")
        for index, row in enumerate(reader, start=2):
            review = (row["review"] or "").strip()
            label = (row["rating"] or "").strip()
            group = (row["group"] or "").strip()
            key = tuple(word for word in tokens(review) if word[0].isalpha())
            if not key or label not in {"1", "2", "3", "4", "5"} or not group:
                raise ValueError(f"Row {index} needs text, an integer rating from 1 to 5 and a group.")
            if key in seen:
                raise ValueError(f"Duplicate review text on row {index}.")
            seen.add(key)
            rows.append((review, int(label), group))
    if len({row[2] for row in rows}) < 2 or len({row[1] for row in rows}) < 2:
        raise ValueError("Provide at least two review groups and two distinct ratings.")
    return rows


def model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+(?:['’]\w+)?\b", sublinear_tf=True),
        Ridge(alpha=1.0, solver="lsqr"),
    )


def as_stars(value):
    return min(5, max(1, int(value + 0.5)))


def evaluate(rows):
    reviews, ratings, groups = map(list, zip(*rows))
    folds = min(5, len(set(groups)))
    observed, predictions, baseline = [], [], []
    for train, test in GroupKFold(n_splits=folds).split(reviews, ratings, groups):
        training_text = [reviews[i] for i in train]
        training_ratings = [ratings[i] for i in train]
        held_out = [reviews[i] for i in test]
        estimator = model().fit(training_text, training_ratings)
        median = DummyRegressor(strategy="median").fit([[0]] * len(train), training_ratings)
        predictions.extend(as_stars(value) for value in estimator.predict(held_out))
        baseline.extend(as_stars(value) for value in median.predict([[0]] * len(test)))
        observed.extend(ratings[i] for i in test)

    def metrics(values):
        return {
            "mae_stars": round(float(mean_absolute_error(observed, values)), 4),
            "exact_accuracy": round(sum(actual == value for actual, value in zip(observed, values)) / len(observed), 4),
        }

    return {"reviews": len(rows), "folds": folds, "model": metrics(predictions), "training_median": metrics(baseline)}


def predict(estimator, review):
    if not any(word[0].isalpha() for word in tokens(review)):
        raise ValueError("Enter a review containing words.")
    sentiment, actions = review_signals(review)
    terms = estimator[0].transform([review])
    stars = as_stars(estimator[1].predict(terms)[0]) if terms.nnz else None
    bucket = None
    if stars is not None:
        bucket = ("Dissatisfied", "Neutral", "Satisfied")[(stars >= 3) + (stars >= 4)]
    return {"stars": stars, "satisfaction": bucket, "sentiment": sentiment, "actions": actions}


def summarize(rows):
    ratings = Counter()
    sentiment = Counter()
    service = Counter()
    for review, rating, _ in rows:
        tone, actions = review_signals(review)
        ratings[rating] += 1
        sentiment[tone] += 1
        service.update(action["area"] for action in actions)
    return ratings, sentiment, service


def discover_topics(reviews):
    """Surface exploratory word groups alongside the fixed service categories."""
    vectorizer = CountVectorizer(stop_words="english", ngram_range=(1, 2))
    try:
        counts = vectorizer.fit_transform(reviews)
    except ValueError:
        return []
    names = vectorizer.get_feature_names_out()
    size = min(5, counts.shape[0], counts.shape[1])
    topics = LatentDirichletAllocation(n_components=size, random_state=42).fit(counts)
    return [", ".join(names[weights.argsort()[:-7:-1]]) for weights in topics.components_]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviews", type=Path, default=SAMPLE)
    parser.add_argument("--predict", metavar="TEXT")
    args = parser.parse_args()
    try:
        rows = read_reviews(args.reviews)
        result = evaluate(rows)
        if args.predict is not None:
            reviews, ratings, _ = map(list, zip(*rows))
            result["prediction"] = predict(model().fit(reviews, ratings), args.predict)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
