import datetime
import unittest
from news import select

TODAY = datetime.date(2026, 12, 28)


class NewsTest(unittest.TestCase):
    def test_paper_selection(self):
        papers = [{"doi": "10.1/one", "authors": ["A"]},
                  {"doi": "10.1/two", "authors": ["A", "B"]}]
        record = {"date": "2026-10", "doi": "10.1/two", "highlight": True,
                  "note": "omit", "people": ["omit"]}
        expected = [{"date": "2026-10", "doi": "10.1/two"}]
        self.assertEqual(select(papers, [record, record], [], TODAY), expected)
        for override in [{"doi": "10.1/one"}, {"doi": "unknown"}, {"highlight": False},
                         {"status": "in-review"}, {"date": "2027"}, {"date": ""}]:
            self.assertEqual(select(papers, [dict(record, **override)], [], TODAY), [])

    def test_award_projection(self):
        award = {"date": "2026-11", "type": "award", "highlight": True,
                 "url": "https://example.org/prize", "title": "Prize",
                 "note": "internal", "people": ["recipient"], "amount": 1}
        # A link, a date and a highlight flag do not establish that an award is public.
        self.assertEqual(select([], [], [award], TODAY), [])
        for override in [{"url": ""}, {"type": "grant"}, {"highlight": False}]:
            self.assertEqual(select([], [], [dict(award, **override)], TODAY), [])

    def test_curated_award(self):
        award = {"date": "2026-10", "type": "scholarship",
                 "title": "female upgreat Stipendium Young Professionals", "note": "internal"}
        rows = select([], [], [award, award], TODAY)
        self.assertEqual(len(rows), 1)
        self.assertEqual(set(rows[0]), {"date", "text"})
        for override in [{"highlight": False}, {"title": "Unreviewed"}, {"date": "2026-12"}, {"status": "private"}]:
            self.assertEqual(select([], [], [dict(award, **override)], TODAY), [])

    def test_cutoff(self):
        papers = [{"doi": "10.1/one", "authors": ["A", "B"]}]
        record = {"doi": "10.1/one", "highlight": True}
        for date in ["2026", "2026-08-31", "2026-11-31", "2027-01"]:
            self.assertEqual(select(papers, [dict(record, date=date)], [], TODAY), [])
        self.assertEqual(len(select(papers, [dict(record, date="2026-09")], [], TODAY)), 1)
