from pathlib import Path

from app.ingest.chunking import chunk_document, split_sections

S = Path(__file__).resolve().parent.parent / "app" / "samples"


def test_sections_detected_for_resume():
    names = [n for n, _ in split_sections((S / "resume.txt").read_text())]
    assert names[0] == "Header"
    for expected in ["Summary", "Experience", "Skills", "Education", "Certifications"]:
        assert expected in names


def test_sections_detected_for_job():
    names = [n for n, _ in split_sections((S / "job2.txt").read_text())]
    assert "Requirements" in names and "Preferred Qualifications" in names and "What You'Ll Do" in names or "What You'll Do" in names


def test_chunks_respect_max_words_and_sections():
    chunks = chunk_document((S / "resume.txt").read_text(), "d1", "Resume", "R", max_words=60, soft_min_words=30)
    assert all(c.words <= 60 + 25 for c in chunks)  # a single bullet may overshoot, never by a lot
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(c.embed_text.startswith(f"Resume / {c.section}") for c in chunks)


def test_requirements_not_mixed_with_benefits():
    chunks = chunk_document((S / "job1.txt").read_text(), "d", "Job #1", "J1")
    for c in chunks:
        assert not ("5+ years" in c.text and "paid leave" in c.text)


def test_oversized_paragraph_is_split():
    text = "SKILLS\n" + " ".join(f"word{i}." for i in range(400))
    chunks = chunk_document(text, "d", "Resume", "R", max_words=100)
    assert len(chunks) >= 4 and all(c.words <= 105 for c in chunks)


def test_unstructured_text_still_chunks():
    chunks = chunk_document("Just a paragraph about my work as an engineer. " * 5, "d", "Resume", "R")
    assert chunks and chunks[0].section == "Header"
