"""Philosophy corpus deduplication, comparison, and evaluation pipeline."""

from corpus_to_library.dedupe.candidates import (
    CandidateResult,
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
    classify_candidate_pairs,
    classify_pair,
)
from corpus_to_library.dedupe.clustering import (
    connected_components,
    label_step,
    select_representatives,
)
from corpus_to_library.dedupe.preprocessing import (
    build_metadata_frame,
    extract_surnames,
    normalize_text,
    print_corpus_summary,
)

__all__ = [
    "CHAPTER_GROUP",
    "CandidateResult",
    "DIFF_EDITION",
    "NON_MATCH",
    "TRUE_DUP",
    "build_metadata_frame",
    "build_signatures",
    "classify_candidate_pairs",
    "classify_pair",
    "connected_components",
    "create_lsh_buckets",
    "exact_title_blocking",
    "expand_bucket_pairs",
    "extract_surnames",
    "fast_minhash_signature",
    "generate_minhash_candidates",
    "generate_tfidf_candidates",
    "label_step",
    "normalize_text",
    "print_corpus_summary",
    "select_representatives",
    "shingle",
]
