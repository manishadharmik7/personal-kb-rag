# src/query_classifier.py
from transformers import pipeline

classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli",
    device=-1
)

CANDIDATE_LABELS = [
    "resume",
    "book",
    "research paper",
    "legal document",
    "notes or tutorial",
    "other"
]

# Direct resume/CV keywords — if query contains any of these, route to resume
RESUME_KEYWORDS = [
    "resume", "cv", "curriculum vitae", "hire", "candidate", "applicant"
]

# Context keywords that suggest personal/professional queries when paired with a name
PERSON_CONTEXT_KEYWORDS = [
    "skills", "experience", "qualification", "education", "work history",
    "career", "certification", "projects", "know", "proficient",
    "expertise", "background", "technologies", "programming languages",
    "tools", "achievements", "role", "position", "contact"
]

# Person names discovered from resume documents during ingestion
KNOWN_PERSONS: set[str] = set()


def register_person_names(names: list[str]):
    """Register person names found in resume filenames during ingestion."""
    for name in names:
        KNOWN_PERSONS.add(name.lower().strip())


def _detect_resume_intent(question: str) -> bool:
    """Detect if a query is about a person or their resume/profile."""
    q_lower = question.lower()

    # Direct resume keyword match
    if any(kw in q_lower for kw in RESUME_KEYWORDS):
        return True

    # Known person name → resume intent
    if any(name in q_lower for name in KNOWN_PERSONS):
        return True

    return False


def classify_query(question: str) -> str | None:
    """Classify user query to determine which document type to search.

    Returns:
        doc_type string for filtered search, or None for unfiltered search.
    """
    # Intent-based override: person/resume queries
    if _detect_resume_intent(question):
        print("🧠 Query classified as: resume (intent-based override)")
        return "resume"

    # Zero-shot classification for general queries
    result = classifier(question, CANDIDATE_LABELS)
    label = result["labels"][0]
    confidence = result["scores"][0]

    print(f"🧠 Query classified as: {label} (confidence={confidence:.2f})")

    # Low confidence → don't filter, search everything
    if confidence < 0.4:
        print("⚠️ Low confidence — searching all documents")
        return None

    return label
