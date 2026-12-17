"""Regression checks for the model contract and actual Streamlit entry point."""
import unittest

from incident_core import DEMO_CASES, PRIORITIES, load_bundle, load_metrics, parse_request, predict


class IncidentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_bundle()
        cls.sample = next(iter(DEMO_CASES.values()))

    def test_validation(self):
        for update in [{"made_sla": "true"}, {"opened_hour": 24}, {"opened_hour": True},
                       {"opened_hour": 3.5}, {"category": "Network"}, {"opened_weekday": None}]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                parse_request(dict(self.sample, **update), self.bundle["options"])
        data = parse_request(DEMO_CASES["Self-service with missing fields"], self.bundle["options"])
        self.assertEqual(data["category"], "(Unknown)")

    def test_predictions_and_additivity(self):
        result = predict(self.sample)
        self.assertEqual(result["predicted_priority"],
                         max(result["priority_scores"], key=result["priority_scores"].get))
        self.assertAlmostEqual(sum(result["priority_scores"].values()), 1)
        for key, score in [("priority", result["priority_scores"][result["predicted_priority"]]),
                           ("sla", result["sla_breach_probability"])]:
            explanation = result[f"{key}_explanation"]
            total = sum(f["contribution"] for f in explanation["factors"])
            self.assertAlmostEqual(score, explanation["baseline_probability"] + total, places=6)
            self.assertTrue(0 <= score <= 1)
        different = predict(dict(self.sample, impact="1 - High", urgency="1 - High"))
        self.assertEqual(result["priority_scores"], different["priority_scores"])
        self.assertNotEqual(result["sla_breach_probability"], different["sla_breach_probability"])

    def test_evaluation_is_real_holdout(self):
        metrics = load_metrics()
        self.assertEqual(metrics["audit"]["incidents"], 24918)
        self.assertEqual(metrics["audit"]["events"], 141712)
        self.assertEqual(metrics["holdout"], 4984)
        for key, labels in [("priority", PRIORITIES), ("sla", ["Met SLA", "Breached SLA"])]:
            selected = metrics[key]["selected"]
            winner = next(record for record in metrics[key]["candidates"]
                          if all(record[k] == v for k, v in selected.items()))
            scores = winner["holdout"]
            self.assertEqual(sum(map(sum, scores["confusion"])), metrics["holdout"])
            self.assertTrue(all(name in scores["classes"] for name in labels))

    def test_streamlit_assessment(self):
        from streamlit.testing.v1 import AppTest
        test = AppTest.from_file("streamlit_app.py", default_timeout=20).run()
        self.assertFalse(test.exception)
        next(button for button in test.button if button.label == "Assess incident").click().run()
        self.assertFalse(test.exception)
        self.assertTrue(any(metric.label == "SLA breach probability" and "%" in metric.value
                            for metric in test.metric))
        test.selectbox[0].select("High-impact call").run()
        next(button for button in test.button if button.label == "Assess incident").click().run()
        self.assertFalse(test.exception)
        self.assertEqual(test.session_state["triage_result"]["input"]["impact"], "1 - High")


if __name__ == "__main__":
    unittest.main()
