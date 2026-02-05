# src/loaders.py
import os
import re
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from transformers import pipeline
from src.query_classifier import register_person_names


def _classify_by_filename(source: str) -> str | None:
    """Use filename patterns to infer document type."""
    basename = os.path.basename(source).lower()
    if any(kw in basename for kw in ["resume", "cv"]):
        return "resume"
    return None


def _extract_person_name(source: str) -> str | None:
    """Extract a person name from a resume filename like 'manisha_resume.pdf'."""
    basename = os.path.splitext(os.path.basename(source))[0].lower()
    # Remove common resume/cv suffixes and prefixes
    cleaned = re.sub(r'[_\-\s]?(resume|cv|curriculum[\s_\-]?vitae)[_\-\s]?', '', basename)
    cleaned = cleaned.strip('_- ')
    if cleaned and len(cleaned) > 1:
        return cleaned
    return None


def load_and_classify_documents():
    loader = DirectoryLoader(
        "data/pdf",
        glob="*.pdf",
        loader_cls=PyPDFLoader,
    )

    documents = loader.load()

    classifier = pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli",
        device=-1
    )

    LABELS = [
        "resume",
        "book",
        "research paper",
        "legal document",
        "notes or tutorial",
        "other"
    ]

    classified_sources = {}
    discovered_names = []

    for doc in documents:
        source = doc.metadata.get("source")
        page = doc.metadata.get("page", 0)

        if source not in classified_sources:
            # Priority 1: filename-based classification (works for any page)
            filename_type = _classify_by_filename(source)

            if filename_type:
                classified_sources[source] = {
                    "doc_type": filename_type,
                    "confidence": 1.0
                }
                # Extract person name from resume filename
                name = _extract_person_name(source)
                if name:
                    discovered_names.append(name)
            elif page == 0:
                # Priority 2: content-based zero-shot classification
                result = classifier(doc.page_content[:1500], LABELS)
                classified_sources[source] = {
                    "doc_type": result["labels"][0],
                    "confidence": result["scores"][0]
                }

        # Assign metadata
        if source in classified_sources:
            doc.metadata["doc_type"] = classified_sources[source]["doc_type"]
            doc.metadata["doc_confidence"] = classified_sources[source]["confidence"]
        else:
            doc.metadata["doc_type"] = "other"
            doc.metadata["doc_confidence"] = 0.0

    # Register discovered names so query classifier can route person queries
    if discovered_names:
        register_person_names(discovered_names)
        print(f"📋 Discovered person names from resumes: {discovered_names}")

    for src_path, info in classified_sources.items():
        print(f"📂 {os.path.basename(src_path)} → {info['doc_type']} (conf={info['confidence']:.2f})")

    return documents
