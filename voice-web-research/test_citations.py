import unittest

from citations import cited_sources


class SourceCardsTest(unittest.TestCase):
    def test_only_cited_results_in_reference_order(self):
        short = "https://example.org/guide"
        full = "https://example.org/guide/setup?lang=en#install"
        other = "https://example.org/wiki/Tool_(software)"
        retrieved = {short: "Guide", full: "Setup", other: "Tool"}
        references = f"1. {other}\n2. <{full}>\n3. {other}\n4. https://missing.example/"

        self.assertEqual(cited_sources(references, retrieved), [
            {"title": "Tool", "url": other},
            {"title": "Setup", "url": full},
        ])

    def test_missing_and_unknown_references_leave_cards_empty(self):
        retrieved = {"https://example.org/page": "Page"}
        for references in ("", "1. https://example.org/page-two"):
            with self.subTest(references=references):
                self.assertEqual(cited_sources(references, retrieved), [])
