import tempfile
import unittest
from pathlib import Path

from aero import SAMPLE, evaluate, model, predict, read_reviews, review_signals, summarize


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_reviews(SAMPLE)
        reviews, stars, _ = zip(*cls.rows)
        cls.estimator = model().fit(reviews, stars)

    def test_negation_and_multiple_service_areas(self):
        tone, actions = review_signals("The crew was not helpful. The bag was lost.")
        self.assertEqual(tone, "Negative")
        self.assertEqual({item["area"] for item in actions}, {"Staff support", "Baggage"})

    def test_unknown_terms_withhold_rating(self):
        self.assertIsNone(predict(self.estimator, "zyzzyva quokka")["stars"])
        with self.assertRaises(ValueError):
            predict(self.estimator, "   !! ")

    def test_grouped_evaluation_and_dashboard_counts(self):
        result = evaluate(self.rows)
        self.assertEqual(result, evaluate(self.rows))
        self.assertEqual((result["reviews"], result["folds"]), (30, 5))
        for scorer in ("model", "training_median"):
            self.assertLessEqual(result[scorer]["mae_stars"], 4)
        self.assertEqual(sum(summarize(self.rows)[0].values()), 30)

    def test_duplicates_after_normalizing_case_and_punctuation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reviews.csv"
            path.write_text("review,rating,group\nGood seat!,4,a\nGOOD SEAT,5,b\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_reviews(path)


if __name__ == "__main__":
    unittest.main()
