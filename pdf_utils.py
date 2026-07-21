"""PDF'ten güvenilir metin çıkarımı: normal metin katmanı bozuksa OCR'a düşer."""
import io
import re

import fitz 
import pdfplumber
import pytesseract
from PIL import Image

from table_parser import repair_cids

_OCR_DPI = 300

# harf ifadeleri

_VALID_CHARS = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "çğıöşüÇĞİIÖŞÜ0123456789 \n\t.,;:!?()-/%'\"’"
)

#karakter oran karşılaştırması
def _invalid_char_ratio(text: str) -> float:
    letters_and_digits = [c for c in text if not c.isspace()]
    if not letters_and_digits:
        return 1.0
    invalid = sum(1 for c in letters_and_digits if c not in _VALID_CHARS)
    return invalid / len(letters_and_digits)


def _is_garbled(text: str) -> bool:
    if len(text.strip()) < 50:
        return True
    return _invalid_char_ratio(text) > 0.02


def _extract_native_text(doc: fitz.Document) -> str:
    return "\n".join(page.get_text() for page in doc)


def _extract_repaired_text(pdf_path_or_bytes) -> str:
    """Bozuk font kodlamalı PDF'ler için onarım denemesi.

    Bazı kurumların (ör. Uludağ) PDF'lerinde gömülü fontun ToUnicode
    tablosu eksik: metin katmanı sağlam ama bazı Türkçe harfler '(cid:NNN)'
    olarak çıkıyor. Böyle bir PDF'i OCR'a göndermek çok daha kötü sonuç
    veriyor (sütunlar karışıyor, harfler bozuluyor); onun yerine bilinen
    cid karşılıkları yerine konarak metin onarılır. Onarım sonrasında hâlâ
    '(cid:' kalıyorsa bilinmeyen kodlar var demektir; boş dönülür ve OCR'a
    düşülür.
    """
    if isinstance(pdf_path_or_bytes, (bytes, bytearray)):
        source = io.BytesIO(bytes(pdf_path_or_bytes))
    else:
        source = pdf_path_or_bytes
    try:
        with pdfplumber.open(source) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    except Exception:
        return ""
    text = repair_cids(text)
    if "(cid:" in text:
        return ""
    return text

# ocr ile analiz
def _extract_ocr_text(doc: fitz.Document) -> str:
    parts = []
    for page in doc:
        pix = page.get_pixmap(dpi=_OCR_DPI)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        parts.append(pytesseract.image_to_string(img, lang="tur"))
    return "\n".join(parts)


def extract_text(pdf_path_or_bytes) -> tuple[str, str]:
    """PDF'ten metin çıkarır.

    Returns (text, method) where method is "native" or "ocr".
    """
    if isinstance(pdf_path_or_bytes, (bytes, bytearray)):
        doc = fitz.open(stream=pdf_path_or_bytes, filetype="pdf")
    else:
        doc = fitz.open(pdf_path_or_bytes)

    try:
        text = _extract_native_text(doc)
        if not _is_garbled(text):
            return text, "native"

        repaired = _extract_repaired_text(pdf_path_or_bytes)
        if repaired and not _is_garbled(repaired):
            return repaired, "repaired"

        return _extract_ocr_text(doc), "ocr"
    finally:
        doc.close()
