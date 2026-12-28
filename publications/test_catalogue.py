import json
from pathlib import Path
import tempfile
import unittest

import build


class CatalogueTest(unittest.TestCase):
    def test_only_missing_counts_are_restored_by_doi(self):
        previous = [
            {"doi": "10.48550/arXiv.2601.17807", "citations": 6},
            {"doi": "10.1/zero", "citations": 0},
            {"doi": "10.1/corrected", "citations": 9},
            {"doi": "10.1/reset", "citations": 5},
        ]
        refreshed = [
            {"doi": "10.1/new", "citations": None},
            {"doi": "10.1/reset", "citations": 0},
            {"doi": "10.48550/arxiv.2601.17807", "citations": None},
            {"doi": "10.1/corrected", "citations": 7},
            {"doi": "10.1/zero"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            catalogue = Path(tmp) / "publications.json"
            build.retain_missing_metadata(refreshed, catalogue)
            self.assertIsNone(refreshed[2]["citations"])
            catalogue.write_text(json.dumps({"papers": previous}))
            build.retain_missing_metadata(refreshed, catalogue)
        self.assertEqual([p["citations"] for p in refreshed], [None, 0, 6, 7, 0])

    def test_proceedings_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "publications.yaml"
            source.write_text("""outputs:
- {type: conference-paper, doi: 10.52202/085713-1861}
- {type: preprint, arxiv: '2505.12534'}
""")
            entry, = build.read_outputs(source)
            self.assertEqual(entry["doi"], "10.52202/085713-1861")
            self.assertEqual(entry["type"], "peer-reviewed")
            catalogue = Path(tmp) / "papers.json"
            catalogue.write_text(json.dumps({"papers": [{"doi": entry["doi"], "abstract": "Original"}]}))
            refreshed = [{"doi": entry["doi"], "abstract": ""}, {"doi": "10.1/other", "abstract": ""}]
            build.retain_missing_metadata(refreshed, catalogue)
            self.assertEqual([p["abstract"] for p in refreshed], ["Original", ""])
            refreshed[0]["abstract"] = "New"
            build.retain_missing_metadata(refreshed, catalogue)
            self.assertEqual(refreshed[0]["abstract"], "New")

    def test_curated_areas(self):
        rows = build.read_dois()
        by_doi = {row["doi"].lower(): row["pillars"] for row in rows}
        self.assertEqual(by_doi["10.1088/2515-7639/ae9010"], ["community"])
        self.assertEqual(by_doi["10.1038/s43588-026-01045-2"], ["evaluation"])
        self.assertEqual(by_doi["10.48550/arxiv.2605.13826"], ["evaluation"])
        self.assertEqual(build._keyword_pillars("2027 roadmap on evaluating models"), ["community"])
        for row in json.loads(build.OUT_FILE.read_text())["papers"]:
            curated = by_doi.get(row["doi"].lower())
            if curated:
                self.assertEqual(curated, row["pillars"], row["doi"])
                self.assertFalse(row.get("pillar_auto"))

    def test_media_from_multiple_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "publications.yaml"
            path.write_text("""outputs:
- doi: 10.26434/chemrxiv.15006114/v1
  media:
  - {url: 'https://example.org/article', label: Journal, kind: news, note: omit}
  - {url: 'file:///local', label: local}
- doi: 10.1021/acs.jcim.6c02662
  media:
  - {url: 'https://example.org/article/', label: Duplicate}
  - {url: 'https://example.org/authors', label: Authors, kind: blog}
""")
            article, = build.read_outputs(path)
            self.assertEqual(article["pillars"], ["reasoning"])
            self.assertEqual(article["media"], [
                {"url": "https://example.org/article", "label": "Journal", "kind": "news"},
                {"url": "https://example.org/authors", "label": "Authors", "kind": "related"},
            ])
            links = build.merge_links([{"url": "https://example.org/updated", "label": "Journal",
                                        "kind": "news"}], article["media"])
            self.assertEqual(len(links), 2)
            self.assertEqual(links[0]["url"], "https://example.org/updated")
