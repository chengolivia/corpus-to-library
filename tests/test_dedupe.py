"""Unit tests for normalization, MinHash/LSH, TF-IDF, edge classification, clustering, and evaluation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

from corpus_to_library.dedupe.candidates import (
    MAX_HASH,
    build_signatures,
    create_lsh_buckets,
    exact_title_blocking,
    expand_bucket_pairs,
    fast_minhash_signature,
    generate_minhash_candidates,
    generate_tfidf_candidates,
    shingle,
)
from corpus_to_library.dedupe.classifier import (
    CHAPTER_GROUP,
    DIFF_EDITION,
    NON_MATCH,
    TRUE_DUP,
    classify_pair,
)
from corpus_to_library.dedupe.clustering import (
    connected_components,
    label_step,
    select_representatives,
)
from corpus_to_library.dedupe.evaluation import (
    compute_bcubed_prf,
    compute_false_merge_rate,
    compute_pairwise_prf,
    load_ground_truth,
)
from corpus_to_library.dedupe.preprocessing import (
    build_metadata_frame,
    extract_surnames,
    normalize_text,
)


class TestPreprocessing(unittest.TestCase):
    def test_normalize_text_nfkd_punctuation_whitespace(self) -> None:
        self.assertEqual(
            normalize_text("  Disputaciones   metafísicas:  DISP. I–VI! "),
            "disputaciones metafisicas disp i vi",
        )
        self.assertEqual(normalize_text("Große Logik"), "grosse logik")
        self.assertEqual(normalize_text(None), "")
        self.assertEqual(normalize_text("   ...---   "), "")

    def test_extract_surnames_handles_variants(self) -> None:
        self.assertEqual(
            extract_surnames(["Caygill, Howard", "G. W. Leibniz"]),
            {"caygill", "leibniz"},
        )
        self.assertEqual(
            extract_surnames(["STEFANO DI BELLA", "Fr. León Amorós, O. F. M."]),
            {"bella", "amoros"},
        )
        self.assertEqual(extract_surnames(["San Buenaventura"]), {"buenaventura"})

    def test_null_titles_never_collide(self) -> None:
        df = pl.DataFrame(
            {
                "document_id": ["d1", "d2", "d3", "d4"],
                "title": [None, "   ", "Critique of Pure Reason", "Critique of Pure Reason"],
                "subtitle": ["Sub A", "Sub A", None, None],
                "authors": [["Immanuel Kant"], ["Immanuel Kant"], ["Immanuel Kant"], ["Immanuel Kant"]],
                "pdf_name": ["a.pdf", "b.pdf", "c.pdf", "d.pdf"],
            }
        )
        prepped = build_metadata_frame(df)
        self.assertEqual(prepped["norm_text"].to_list()[:2], ["", ""])

        blk = exact_title_blocking(prepped)
        self.assertEqual(blk.rows(), [("d3", "d4")])

        mh = generate_minhash_candidates(prepped, k=3, num_hashes=128, num_bands=32, band_size=4)
        self.assertEqual(mh.pairs_df.select("src", "dst").rows(), [("d3", "d4")])

        tf = generate_tfidf_candidates(prepped, tau=0.5, ngram_mode="char_3_5")
        self.assertEqual(tf.pairs_df.select("src", "dst").rows(), [("d3", "d4")])


class TestMinHashAndTFIDF(unittest.TestCase):
    def test_hw4_shingle_and_minhash_contract(self) -> None:
        self.assertEqual(shingle("banana", k=3), {"ban", "ana", "nan"})
        self.assertEqual(shingle("hi", k=3), set())

        empty = fast_minhash_signature(set(), num_hashes=5, seed=0)
        np.testing.assert_array_equal(empty, np.full(5, MAX_HASH, dtype=np.int32))

        sig = fast_minhash_signature({"alpha", "beta", "gamma"}, num_hashes=3, seed=137)
        np.testing.assert_array_equal(
            sig, np.array([647706260, 57888504, 340481425], dtype=np.int32)
        )

    def test_build_signatures_and_lsh_buckets(self) -> None:
        docs = pl.LazyFrame({"id": ["d1", "d2", "short"], "text": ["alpha", "alpha", "hi"]})
        sigs = build_signatures(docs, k=3, num_hashes=8, seed=137)
        collected = sigs.collect()
        self.assertEqual(collected["id"].to_list(), ["d1", "d2"])

        buckets = create_lsh_buckets(sigs, num_bands=4, num_hashes=8)
        pairs, stats = expand_bucket_pairs(buckets, max_bucket_size=10)
        self.assertEqual(pairs.rows(), [("d1", "d2")])
        self.assertEqual(stats["n_capped_buckets"], 0)

    def test_expand_bucket_pairs_caps_mega_buckets(self) -> None:
        buckets = pl.LazyFrame(
            {
                "band": ["band_0"],
                "key": [[1, 2]],
                "ids": [["d1", "d2", "d3", "d4", "d5"]],
            }
        )
        pairs, stats = expand_bucket_pairs(buckets, max_bucket_size=3)
        self.assertEqual(stats["max_bucket_size_seen"], 5)
        self.assertEqual(stats["n_capped_buckets"], 1)
        self.assertEqual(pairs.height, 3)  # C(3, 2) = 3 pairs after capping at 3

    def test_tfidf_threshold_monotonicity(self) -> None:
        df = build_metadata_frame(
            pl.DataFrame(
                {
                    "document_id": ["a", "b", "c"],
                    "title": [
                        "A Companion to Henry of Ghent",
                        "A Companion to Henry of Ghent",
                        "Critique of Pure Reason",
                    ],
                    "authors": [["Gordon Wilson"], ["Gordon Wilson"], ["Immanuel Kant"]],
                    "pdf_name": ["a.pdf", "b.pdf", "c.pdf"],
                }
            )
        )
        res_low = generate_tfidf_candidates(df, tau=0.4)
        res_high = generate_tfidf_candidates(df, tau=0.9)
        self.assertGreaterEqual(res_low.n_method_pairs, res_high.n_method_pairs)
        self.assertIn(("a", "b"), res_high.pairs_df.select("src", "dst").rows())

        # Verify include_blocking=False omits blocking-only exact-title pairs below tau
        df_blk = build_metadata_frame(
            pl.DataFrame(
                {
                    "document_id": ["x", "y"],
                    "title": ["Descartes", "Descartes"],
                    "subtitle": ["An Intellectual Biography", "The Project of Pure Enquiry"],
                    "authors": [["Stephen Gaukroger"], ["Bernard Williams"]],
                    "pdf_name": ["x.pdf", "y.pdf"],
                }
            )
        )
        self.assertEqual(generate_tfidf_candidates(df_blk, tau=0.6, include_blocking=False).n_total_pairs, 0)
        self.assertEqual(generate_tfidf_candidates(df_blk, tau=0.6, include_blocking=True).n_total_pairs, 1)


class TestEdgeClassification(unittest.TestCase):
    def _doc(self, **kwargs) -> dict:
        base = {
            "document_id": "d",
            "title": "Sample Work",
            "subtitle": None,
            "authors": ["Immanuel Kant"],
            "editors": [],
            "translators": [],
            "publication_year": 2000,
            "edition": None,
            "document_type": "Book",
            "volume": None,
            "language": None,
            "pdf_name": "Sample Work.pdf",
        }
        base.update(kwargs)
        base["norm_title"] = normalize_text(base["title"])
        base["norm_subtitle"] = normalize_text(base["subtitle"])
        return base

    def test_true_duplicate(self) -> None:
        a = self._doc(document_id="a", pdf_name="Kant - Sample Work (1).pdf")
        b = self._doc(document_id="b", pdf_name="Sample Work.pdf")
        dec = classify_pair(a, b)
        self.assertEqual(dec.edge_label, TRUE_DUP)

    def test_non_match_conflicting_authors(self) -> None:
        a = self._doc(title="Descartes", authors=["Bernard Williams"])
        b = self._doc(title="Descartes", authors=["Stephen Gaukroger"])
        dec = classify_pair(a, b)
        self.assertEqual(dec.edge_label, NON_MATCH)
        self.assertEqual(dec.fired_rule, "conflicting_contributors")

    def test_non_match_divergent_title_tokens(self) -> None:
        a = self._doc(title="Critique of Pure Reason")
        b = self._doc(title="Critique of Practical Reason")
        dec = classify_pair(a, b)
        self.assertEqual(dec.edge_label, NON_MATCH)
        self.assertEqual(dec.fired_rule, "distinct_titles")

    def test_non_match_conflicting_volume(self) -> None:
        a = self._doc(
            title="Obras de San Buenaventura",
            subtitle="Edicion Bilingue - Tomo Primero",
            authors=["San Buenaventura"],
            pdf_name="Obras Completas San Buenaventura Tomo 1 (1945).pdf",
        )
        b = self._doc(
            title="Obras de San Buenaventura",
            subtitle="Edicion Bilingue",
            authors=["San Buenaventura"],
            pdf_name="Obras Completas San Buenaventura Tomo 3 (1947).pdf",
        )
        dec = classify_pair(a, b)
        self.assertEqual(dec.edge_label, NON_MATCH)
        self.assertEqual(dec.fired_rule, "conflicting_volume")

    def test_chapter_group_patterns(self) -> None:
        a = self._doc(
            title="Locke's Metaphysics",
            authors=["Matthew Stuart"],
            pdf_name="Stuart Locke 1.pdf",
        )
        b = self._doc(
            title="Locke's Metaphysics",
            authors=["Matthew Stuart"],
            pdf_name="Stuart Locke 10.pdf",
        )
        dec = classify_pair(a, b)
        self.assertEqual(dec.edge_label, CHAPTER_GROUP)
        self.assertEqual(dec.fired_rule, "numbered_pdf_chapters")

        c = self._doc(
            title="Das Prinzip Handlung",
            pdf_name="Das_Prinzip_Handlung_----_(I._Kapitel._Intro).pdf",
        )
        d = self._doc(
            title="Das Prinzip Handlung",
            pdf_name="Das_Prinzip_Handlung_----_(Register).pdf",
        )
        self.assertEqual(classify_pair(c, d).edge_label, CHAPTER_GROUP)

    def test_diff_edition_rules(self) -> None:
        a = self._doc(title="Critique of Pure Reason", edition="Second Edition", publication_year=None)
        b = self._doc(title="Critique of Pure Reason", edition=None, publication_year=None)
        self.assertEqual(classify_pair(a, b).edge_label, DIFF_EDITION)

        c = self._doc(title="Discourse on Metaphysics", authors=["Leibniz"], publication_year=1686, translators=[])
        d = self._doc(
            title="Discourse on Metaphysics",
            authors=["G. W. Leibniz"],
            publication_year=2020,
            translators=["Gonzalo Rodriguez-Pereyra"],
        )
        self.assertEqual(classify_pair(c, d).edge_label, DIFF_EDITION)


class TestClusteringAndEvaluation(unittest.TestCase):
    def test_connected_components_and_representative(self) -> None:
        df = build_metadata_frame(
            pl.DataFrame(
                {
                    "document_id": ["d1", "d2", "d3", "d4"],
                    "title": ["Work A", "Work A", "Work A", "Work B"],
                    "subtitle": ["Full Subtitle", None, None, None],
                    "authors": [["Author X"], [], ["Author X"], ["Author Y"]],
                    "publication_year": [2010, None, 2010, 2015],
                    "pdf_name": ["Work A.pdf", "Work A (1).pdf", "Work A copy.pdf", "Work B.pdf"],
                }
            )
        )
        edges = pl.DataFrame(
            {
                "src": ["d1", "d2", "d1"],
                "dst": ["d2", "d3", "d4"],
                "edge_label": [TRUE_DUP, TRUE_DUP, DIFF_EDITION],
            }
        )
        comp_df, updates = connected_components(edges, ["d1", "d2", "d3", "d4"], {TRUE_DUP})
        self.assertGreaterEqual(updates, 1)
        comp_map = dict(zip(comp_df["document_id"].to_list(), comp_df["component"].to_list()))
        self.assertEqual(comp_map["d1"], comp_map["d2"])
        self.assertEqual(comp_map["d2"], comp_map["d3"])
        self.assertNotEqual(comp_map["d1"], comp_map["d4"])

        # label_step fixed point contract
        bidir = pl.LazyFrame({"src": ["d1", "d2"], "dst": ["d2", "d1"]})
        init = pl.LazyFrame({"id": ["d1", "d2"], "component": ["d1", "d2"]})
        step1 = label_step(init, bidir).collect().sort("id")
        self.assertEqual(step1["component"].to_list(), ["d1", "d1"])

        reps = select_representatives(df, comp_df)
        self.assertEqual(sorted(reps["document_id"].to_list()), ["d1", "d4"])

    def test_pairwise_bcubed_and_fmr_math(self) -> None:
        # 4 items: gold clusters {a, b}, {c}, {d}; predicted {a, b, c}, {d}
        # Pairs: TP={(a,b)} -> 1; FP={(a,c),(b,c)} -> 2; FN=0
        # Pairwise P = 1/3, R = 1.0
        docs = ["a", "b", "c", "d"]
        pred = {"a": "c1", "b": "c1", "c": "c1", "d": "c2"}
        gold = {"a": "g1", "b": "g1", "c": "g2", "d": "g3"}

        pw = compute_pairwise_prf(docs, pred, {("a", "b")})
        self.assertAlmostEqual(pw["precision"], 1 / 3, places=6)
        self.assertAlmostEqual(pw["recall"], 1.0, places=6)
        self.assertNotIn("f1", pw)

        # B-cubed:
        # a: P=2/3, R=1; b: P=2/3, R=1; c: P=1/3, R=1; d: P=1, R=1
        # Avg P = (2/3 + 2/3 + 1/3 + 1)/4 = (8/3)/4 = 2/3; Avg R = 1.0
        b3 = compute_bcubed_prf(docs, pred, gold)
        self.assertAlmostEqual(b3["precision"], 2 / 3, places=6)
        self.assertAlmostEqual(b3["recall"], 1.0, places=6)
        self.assertNotIn("f1", b3)

        fmr, n_bad, n_tot = compute_false_merge_rate({("a", "c"), ("c", "d")}, pred)
        self.assertEqual((n_bad, n_tot), (1, 2))
        self.assertAlmostEqual(fmr, 0.5, places=6)

    def test_load_ground_truth_expansion(self) -> None:
        csv_content = (
            "group_num,category,doc_id,title_check\n"
            "1,True duplicate,d1,T1\n"
            "1,True duplicate,d2,T1\n"
            "1,True duplicate,d3,T1\n"
            "2,Different edition,d4,T2\n"
            "2,Different edition,d5,T2\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "dedupe.csv"
            p.write_text(csv_content, encoding="utf-8")
            gt = load_ground_truth(p)
            self.assertEqual(len(gt.pairs_by_category["TRUE_DUPLICATE"]), 3)
            self.assertEqual(len(gt.pairs_by_category["DIFF_EDITIONS"]), 1)


if __name__ == "__main__":
    unittest.main()
