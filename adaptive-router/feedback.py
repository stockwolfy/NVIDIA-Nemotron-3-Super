"""
Router Learning Loop — Adaptive Router Feedback Module

Stores user feedback on the adaptive router's classification and adjusts
weights over time. Uses only sqlite3 and the standard library.
"""

import json
import sqlite3
import datetime
from collections import defaultdict


class RouterFeedback:
    """Collects classification feedback and suggests weight adjustments."""

    def __init__(self, db_path="router_feedback.db"):
        self.db_path = db_path
        self._create_tables()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _create_tables(self):
        conn = self._connect()
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS feedback (
                    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                    query               TEXT    NOT NULL,
                    classified_category TEXT    NOT NULL,
                    correct_category    TEXT    NOT NULL,
                    timestamp           TEXT    NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS weight_adjustments (
                    category      TEXT NOT NULL,
                    pattern_type  TEXT NOT NULL,
                    weight_delta  REAL NOT NULL DEFAULT 0.0,
                    updated_at    TEXT NOT NULL,
                    PRIMARY KEY (category, pattern_type)
                )
            """)
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def record_feedback(self, query, classified_category, correct_category):
        """Save a correction indicating what the router classified vs what was correct.

        Args:
            query: The original user query.
            classified_category: What the router chose (e.g. "simple").
            correct_category: What the user says it should have been.
        """
        now = datetime.datetime.utcnow().isoformat()
        conn = self._connect()
        try:
            conn.execute(
                "INSERT INTO feedback (query, classified_category, correct_category, timestamp) "
                "VALUES (?, ?, ?, ?)",
                (query, classified_category, correct_category, now),
            )
            conn.commit()
        finally:
            conn.close()

    def get_accuracy(self):
        """Return overall and per-category accuracy from feedback data.

        Returns:
            dict with "overall" accuracy (float 0-1) and "per_category" dict
            mapping each category to its accuracy.
        """
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT classified_category, correct_category FROM feedback"
            ).fetchall()

            if not rows:
                return {"overall": 0.0, "per_category": {}}

            total = len(rows)
            correct = sum(1 for r in rows if r["classified_category"] == r["correct_category"])

            # Per-category accuracy: how often a category was classified correctly
            # when it was the correct answer
            category_correct = defaultdict(int)
            category_total = defaultdict(int)
            for r in rows:
                cat = r["correct_category"]
                category_total[cat] += 1
                if r["classified_category"] == r["correct_category"]:
                    category_correct[cat] += 1

            per_category = {}
            for cat in category_total:
                per_category[cat] = (
                    category_correct[cat] / category_total[cat]
                    if category_total[cat] > 0
                    else 0.0
                )

            return {
                "overall": correct / total if total > 0 else 0.0,
                "per_category": per_category,
            }
        finally:
            conn.close()

    def get_confusion_matrix(self):
        """Return a confusion matrix showing misclassification patterns.

        Returns:
            dict of {classified_category: {correct_category: count}}.
            For example: {"simple": {"moderate": 5}} means the router
            said "simple" but users corrected it to "moderate" 5 times.
        """
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT classified_category, correct_category, COUNT(*) as cnt "
                "FROM feedback GROUP BY classified_category, correct_category"
            ).fetchall()

            matrix = defaultdict(lambda: defaultdict(int))
            for r in rows:
                matrix[r["classified_category"]][r["correct_category"]] = r["cnt"]

            # Convert to regular dicts for serialization
            return {k: dict(v) for k, v in matrix.items()}
        finally:
            conn.close()

    def suggest_weight_adjustments(self):
        """Analyze feedback to suggest which pattern categories need weight changes.

        Returns:
            list of dicts with keys: category, suggested_weight, current_accuracy,
            sample_size. Categories with lower accuracy get higher suggested weights
            to improve future classification.
        """
        accuracy_data = self.get_accuracy()
        per_category = accuracy_data.get("per_category", {})

        conn = self._connect()
        try:
            # Count samples per correct category
            rows = conn.execute(
                "SELECT correct_category, COUNT(*) as cnt "
                "FROM feedback GROUP BY correct_category"
            ).fetchall()
            sample_counts = {r["correct_category"]: r["cnt"] for r in rows}
        finally:
            conn.close()

        suggestions = []
        for category, accuracy in per_category.items():
            sample_size = sample_counts.get(category, 0)
            # Suggest a weight boost inversely proportional to accuracy.
            # Perfect accuracy (1.0) -> weight 1.0 (no change).
            # Zero accuracy (0.0) -> weight 2.0 (double the pattern weight).
            suggested_weight = 1.0 + (1.0 - accuracy)
            suggestions.append({
                "category": category,
                "suggested_weight": round(suggested_weight, 3),
                "current_accuracy": round(accuracy, 3),
                "sample_size": sample_size,
            })

        # Sort by accuracy ascending (worst first)
        suggestions.sort(key=lambda x: x["current_accuracy"])
        return suggestions

    def get_feedback_stats(self):
        """Return summary statistics about collected feedback.

        Returns:
            dict with total_feedback, overall_accuracy, accuracy_trend (last 50
            vs previous), and most_confused_categories (top misclassification pairs).
        """
        conn = self._connect()
        try:
            total = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
            if total == 0:
                return {
                    "total_feedback": 0,
                    "overall_accuracy": 0.0,
                    "accuracy_trend": 0.0,
                    "most_confused_categories": [],
                }

            # Overall accuracy
            correct = conn.execute(
                "SELECT COUNT(*) FROM feedback WHERE classified_category = correct_category"
            ).fetchone()[0]
            overall_accuracy = correct / total if total > 0 else 0.0

            # Accuracy trend: compare recent 50 vs previous entries
            recent_rows = conn.execute(
                "SELECT classified_category, correct_category FROM feedback "
                "ORDER BY timestamp DESC LIMIT 50"
            ).fetchall()
            recent_correct = sum(
                1 for r in recent_rows
                if r["classified_category"] == r["correct_category"]
            )
            recent_accuracy = recent_correct / len(recent_rows) if recent_rows else 0.0

            older_rows = conn.execute(
                "SELECT classified_category, correct_category FROM feedback "
                "ORDER BY timestamp DESC LIMIT -1 OFFSET 50"
            ).fetchall()
            if older_rows:
                older_correct = sum(
                    1 for r in older_rows
                    if r["classified_category"] == r["correct_category"]
                )
                older_accuracy = older_correct / len(older_rows)
                trend = recent_accuracy - older_accuracy
            else:
                trend = 0.0

            # Most confused category pairs (misclassifications only)
            confused_rows = conn.execute(
                "SELECT classified_category, correct_category, COUNT(*) as cnt "
                "FROM feedback "
                "WHERE classified_category != correct_category "
                "GROUP BY classified_category, correct_category "
                "ORDER BY cnt DESC LIMIT 5"
            ).fetchall()
            most_confused = [
                {
                    "classified_as": r["classified_category"],
                    "should_be": r["correct_category"],
                    "count": r["cnt"],
                }
                for r in confused_rows
            ]

            return {
                "total_feedback": total,
                "overall_accuracy": round(overall_accuracy, 3),
                "accuracy_trend": round(trend, 3),
                "most_confused_categories": most_confused,
            }
        finally:
            conn.close()

    def export_feedback(self, format="json"):
        """Export all feedback data.

        Args:
            format: "json" (default). Returns a JSON string of all feedback records.

        Returns:
            Formatted string with all feedback data.
        """
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT id, query, classified_category, correct_category, timestamp "
                "FROM feedback ORDER BY timestamp ASC"
            ).fetchall()
            data = [dict(r) for r in rows]

            if format == "json":
                return json.dumps(data, indent=2, default=str)

            # Default fallback to JSON
            return json.dumps(data, indent=2, default=str)
        finally:
            conn.close()
