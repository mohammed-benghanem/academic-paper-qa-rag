"""Retrieval-quality benchmark: Recall@k and MRR across each retrieval mode.

Not part of the automated pytest suite (that suite deliberately avoids loading
real models to keep CI fast and network-free). This script needs the real
embedding model and cross-encoder to measure real retrieval quality, so it's
a manual, on-demand check instead:

    python scripts/evaluate_retrieval.py

No LLM/Ollama needed — only AcademicRAGSystem.search() is exercised, never
query()/generation. Indexes a small golden document set into an isolated temp
ChromaDB directory (never touches your real indexed documents), then scores
vector-only, vector+re-rank, hybrid, and hybrid+re-rank against a golden
question set with known correct sources.
"""

import os
import random
import shutil
import sys
import tempfile

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import Settings  # noqa: E402
from app.rag import AcademicRAGSystem  # noqa: E402

# Baseline documents: clearly distinct topics (plus two decoys) that any retrieval mode should get
# right — these confirm the harness itself works and nothing regresses on the "easy" case.
DOCUMENTS = [
    {
        "source": "sentiment_analysis.pdf",
        "text": (
            "Title: Deep Learning Approaches for Automated Sentiment Analysis of Product Reviews. "
            "Abstract: This paper investigates the use of transformer-based neural networks for "
            "classifying the sentiment of customer product reviews collected from e-commerce "
            "platforms. Methodology: We fine-tuned a pretrained BERT-base model on a labeled corpus "
            "of two hundred thousand product reviews. Results: The fine-tuned model achieved an "
            "accuracy of ninety two point four percent, outperforming a logistic regression baseline "
            "by eleven points."
        ),
    },
    {
        "source": "urban_bees.pdf",
        "text": (
            "Title: A Longitudinal Study of Urban Bee Population Decline in Coastal Cities. "
            "Abstract: This paper tracks wild bee populations across twelve coastal cities over a "
            "five year period, examining the relationship between urban green space and pollinator "
            "health. Methodology: Field researchers conducted quarterly transect surveys, counting "
            "bee sightings along fixed routes through parks and gardens. Results: Bee populations "
            "declined by an average of eighteen percent over the study period, with the sharpest "
            "declines in cities with the least green space per capita."
        ),
    },
    {
        "source": "sensor_calibration.pdf",
        "text": (
            "Title: Long-Term Drift Correction in Industrial Temperature Sensor Networks. "
            "Abstract: This study examines temperature sensor calibration procedures in industrial "
            "monitoring systems, comparing statistical methods for calibration drift correction over "
            "long deployment periods. Methodology: We compared linear regression drift models against "
            "Kalman filter based correction across a fleet of sensors deployed over eighteen months. "
            "Results: The Kalman filter approach reduced calibration drift error by thirty four percent."
        ),
    },
    {
        "source": "humidity_sensor.pdf",
        "text": (
            "Title: Drift Correction Methods for Humidity Sensors in Greenhouse Environments. "
            "Abstract: This study examines humidity sensor calibration procedures in greenhouse "
            "monitoring systems, comparing statistical methods for calibration drift correction over "
            "long deployment periods. Methodology: We compared exponential smoothing drift models "
            "against particle filter based correction across a fleet of humidity sensors deployed over "
            "twelve months. Results: The particle filter approach reduced calibration drift error by "
            "twenty percent."
        ),
    },
    {
        "source": "ner_model.pdf",
        "text": (
            "Title: Transformer-Based Named Entity Recognition for Scientific Literature. "
            "Abstract: This paper investigates the use of transformer-based neural networks for "
            "extracting named entities from scientific abstracts collected from academic databases. "
            "Methodology: We fine-tuned a pretrained BERT-base model on a labeled corpus of one hundred "
            "thousand annotated abstracts. Results: The fine-tuned model achieved an F1 score of eighty "
            "eight point one percent, outperforming a CRF baseline by nine points."
        ),
    },
    {
        "source": "climate_model.pdf",
        "text": (
            "Title: Regional Precipitation Forecasting Using the CMIP6-XR Ensemble Benchmark. "
            "Abstract: This paper evaluates regional precipitation forecasts produced by the CMIP6-XR "
            "ensemble benchmark against historical rainfall records across three river basins. "
            "Methodology: Forecast skill was measured using continuous ranked probability score against "
            "forty years of observed rainfall. Results: CMIP6-XR outperformed the previous-generation "
            "benchmark by a wide margin on winter precipitation events."
        ),
    },
]

BASELINE_QUESTIONS = [
    {"question": "How did the sentiment analysis model perform compared to the baseline?", "expected_source": "sentiment_analysis.pdf"},
    {"question": "What model was fine-tuned to classify product review sentiment?", "expected_source": "sentiment_analysis.pdf"},
    {"question": "What methodology was used to study urban bee populations?", "expected_source": "urban_bees.pdf"},
    {"question": "How much did bee populations decline over the study period?", "expected_source": "urban_bees.pdf"},
    {
        "question": "Which correction method reduced calibration drift error for temperature sensors specifically?",
        "expected_source": "sensor_calibration.pdf",
    },
    {"question": "What is the CMIP6-XR ensemble benchmark used for?", "expected_source": "climate_model.pdf"},
]

# Stress-test family: many near-duplicate documents sharing one long boilerplate paragraph,
# differing only in a short numeric serial number and a few incidental details. This is deliberately
# the hardest realistic case for pure vector search: a pooled sentence embedding over a long,
# mostly-shared chunk has almost nothing left to key on besides the serial itself, and short numeric
# codes carry much weaker distinguishing signal in embedding space than alphanumeric ones (verified
# empirically while building this harness — alphanumeric codes like "ZY-771" were already handled
# correctly by vector search alone even under heavy boilerplate; purely numeric serials were not).
# BM25 is unaffected by any of this: exact-term matching doesn't care how "distinctive" a token looks
# to an embedding model, only whether it's rare across the corpus — which the serial genuinely is.
_UNIT_TEMPLATE = (
    "Equipment Inventory and Shipment Log. This document tracks hardware inventory for the facilities "
    "department, following the standard operating procedure for warehouse intake and outbound shipment "
    "tracking. All units undergo a visual inspection upon arrival, followed by a barcode scan and "
    "placement into the designated storage zone according to the facility zone allocation policy. "
    "Storage zones are audited quarterly to ensure compliance with safety regulations regarding "
    "equipment stacking height and aisle clearance requirements set by the regional safety office. "
    "Personnel handling this equipment must complete the annual safety training module before "
    "operating powered handling equipment anywhere in the warehouse complex. Additional procedures "
    "apply for hazardous material handling, cold chain storage, and oversized freight, each documented "
    "separately in the facility operations manual available to certified staff. Unit tracking record: "
    "serial {code}, batch {batch}, shipped in the {quarter} to the {region} regional warehouse for "
    "onward distribution. Table 4 lists deployment codes for this shipment: serial {code} was "
    "assigned deployment code {deploy_code}, with a listed calibration value of {value} recorded "
    "during final inspection. Replacement parts for serial {code} are stocked at the central depot, "
    "and requisition requests should be routed through the standard parts ordering system with a "
    "two week lead time for fulfillment."
)

_NUM_UNITS = 20
_WORDS = ["two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
_REGIONS = ["northern", "southern", "eastern", "western", "central"]
_QUARTERS = ["first quarter", "second quarter", "third quarter", "fourth quarter"]


def _build_unit_family(seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    base_serial = 44700
    units = []
    for i in range(_NUM_UNITS):
        units.append(
            {
                "code": str(base_serial + i * 13 + rng.randint(0, 5)),
                "batch": rng.choice(_WORDS),
                "quarter": rng.choice(_QUARTERS),
                "region": rng.choice(_REGIONS),
                "deploy_code": rng.choice(_WORDS),
                "value": f"zero point zero {rng.choice(_WORDS)} {rng.choice(_WORDS)}",
            }
        )
    return units


_UNITS = _build_unit_family()

for unit in _UNITS:
    DOCUMENTS.append({"source": f"unit_{unit['code']}.pdf", "text": _UNIT_TEMPLATE.format(**unit)})

QUESTIONS = [*BASELINE_QUESTIONS]
for unit in _UNITS:
    QUESTIONS.append(
        {
            "question": f"What is the calibration value listed for serial {unit['code']}?",
            "expected_source": f"unit_{unit['code']}.pdf",
        }
    )

TOP_K = 1

MODES = [
    ("Vector only", False, False),
    ("Vector + Re-rank", False, True),
    ("Hybrid (BM25 + Vector)", True, False),
    ("Hybrid + Re-rank (default)", True, True),
]


def recall_at_k(retrieved_sources_lists: list[list[str]], expected_sources: list[str]) -> float:
    """Fraction of questions whose expected source appears anywhere in its retrieved list."""
    hits = sum(
        1
        for retrieved, expected in zip(retrieved_sources_lists, expected_sources, strict=True)
        if expected in retrieved
    )
    return hits / len(expected_sources)


def mean_reciprocal_rank(retrieved_sources_lists: list[list[str]], expected_sources: list[str]) -> float:
    """Mean of 1/rank of the expected source's first appearance (0 if it never appears)."""
    reciprocal_ranks = []
    for retrieved, expected in zip(retrieved_sources_lists, expected_sources, strict=True):
        if expected in retrieved:
            reciprocal_ranks.append(1 / (retrieved.index(expected) + 1))
        else:
            reciprocal_ranks.append(0.0)
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def _ranked_sources(rag: AcademicRAGSystem, question: str, use_hybrid: bool, use_reranker: bool) -> list[str]:
    results = rag.search(question, top_k=TOP_K, use_reranker=use_reranker, use_hybrid=use_hybrid)
    sources: list[str] = []
    for r in results:
        source = r["metadata"].get("source")
        if source not in sources:
            sources.append(source)
    return sources


def main() -> None:
    tmp_dir = tempfile.mkdtemp(prefix="rag_eval_")
    try:
        settings = Settings(chroma_persist_dir=tmp_dir, collection_name="eval_collection")
        rag = AcademicRAGSystem(settings)

        for i, doc in enumerate(DOCUMENTS):
            rag.add_documents([{"id": f"eval-{i}", "text": doc["text"], "metadata": {"source": doc["source"]}}])

        expected = [q["expected_source"] for q in QUESTIONS]

        print(f"Indexed {len(DOCUMENTS)} documents, evaluating {len(QUESTIONS)} questions at top_k={TOP_K}\n")
        print(f"{'Mode':<30} {'Recall@' + str(TOP_K):>10} {'MRR':>8}")
        print("-" * 50)
        for label, use_hybrid, use_reranker in MODES:
            retrieved = [_ranked_sources(rag, q["question"], use_hybrid, use_reranker) for q in QUESTIONS]
            recall = recall_at_k(retrieved, expected)
            mrr = mean_reciprocal_rank(retrieved, expected)
            print(f"{label:<30} {recall:>9.0%} {mrr:>8.3f}")
    finally:
        # ChromaDB (via sqlite/hnswlib) can hold file handles open on Windows long enough that an
        # immediate rmtree fails; best-effort cleanup rather than crashing the script over a temp dir.
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
