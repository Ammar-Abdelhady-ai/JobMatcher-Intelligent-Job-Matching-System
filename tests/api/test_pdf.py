import pytest

from jobmatcher.api.pdf import InvalidPDFError, extract_text_from_pdf
from tests.helpers import make_pdf


def test_extracts_all_pages_in_order():
    text = extract_text_from_pdf(make_pdf("Page one Python", "Page two React"))
    assert text.index("Page one") < text.index("Page two")
    assert "Python" in text and "React" in text


def test_non_breaking_spaces_are_normalised():
    assert "\xa0" not in extract_text_from_pdf(make_pdf("Data\xa0Scientist"))


@pytest.mark.parametrize("data", [b"", b"hello world", b"%PDF-1.4 garbage that is not a pdf"])
def test_invalid_input_raises(data):
    with pytest.raises(InvalidPDFError):
        extract_text_from_pdf(data)


def test_blank_pdf_returns_empty_string():
    assert extract_text_from_pdf(make_pdf("")) == ""
