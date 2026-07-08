"""
PDF text extraction service using pdfplumber.
"""

import logging
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pdfplumber

from app.config import get_settings

logger = logging.getLogger(__name__)


class PDFProcessor:
    """Service for extracting text from PDF files."""

    def __init__(self):
        settings = get_settings()
        self.upload_dir = settings.upload_dir

    def extract_text(self, pdf_path: str) -> str:
        """
        Extract text from a PDF file.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            Extracted text content
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        try:
            text_parts = []

            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    text = page.extract_text() or ""
                    text_parts.append(text)

            full_text = "\n\n".join(text_parts)

            # Clean up the text
            full_text = self._clean_text(full_text)

            logger.info(f"Extracted {len(full_text)} characters from {pdf_path}")
            return full_text

        except Exception as e:
            logger.error(f"Error extracting text from {pdf_path}: {e}")
            raise

    def extract_text_with_ocr(self, pdf_path: str) -> str:
        """
        Extract text from PDF, using OCR for image-based pages.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            Extracted text content
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        try:
            text_parts = []

            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    # First try regular text extraction
                    text = page.extract_text() or ""

                    # If text is too short, try OCR
                    if len(text.strip()) < 100:
                        logger.info(f"Page {page_num + 1} appears to be image-based, attempting OCR...")
                        try:
                            # Get page as image and use OCR
                            text = self._ocr_page(page)
                        except Exception as ocr_error:
                            logger.warning(f"OCR failed for page {page_num + 1}: {ocr_error}")

                    text_parts.append(text)

            full_text = "\n\n".join(text_parts)
            full_text = self._clean_text(full_text)

            return full_text

        except Exception as e:
            logger.error(f"Error extracting text with OCR from {pdf_path}: {e}")
            raise

    def _ocr_page(self, page) -> str:
        """
        Perform OCR on a PDF page.

        Args:
            page: pdfplumber page object

        Returns:
            OCR extracted text
        """
        try:
            import pytesseract
            from PIL import Image

            # Convert page to image
            image = page.to_image(resolution=300).original

            # Perform OCR
            text = pytesseract.image_to_string(image)

            return text

        except ImportError:
            logger.warning("pytesseract not available for OCR")
            return ""
        except Exception as e:
            logger.error(f"OCR error: {e}")
            return ""

    def _clean_text(self, text: str) -> str:
        """
        Clean extracted text.

        Args:
            text: Raw extracted text

        Returns:
            Cleaned text
        """
        # Replace multiple newlines with double newline
        text = re.sub(r'\n{3,}', '\n\n', text)

        # Replace multiple spaces with single space
        text = re.sub(r' {2,}', ' ', text)

        # Remove hyphenation at line breaks
        text = re.sub(r'-\n', '', text)

        # Clean up common PDF artifacts
        text = re.sub(r'\ufb01', 'fi', text)  # fi ligature
        text = re.sub(r'\ufb02', 'fl', text)  # fl ligature
        text = re.sub(r'\u2019', "'", text)   # smart quote
        text = re.sub(r'[\u2018\u201c\u201d]', '"', text)  # smart quotes

        return text.strip()

    def extract_sections(self, text: str) -> Dict[str, str]:
        """
        Attempt to extract common paper sections.

        Args:
            text: Full paper text

        Returns:
            Dict mapping section names to content
        """
        sections = {}

        # Common section headers
        section_patterns = [
            (r'(?i)\b(abstract)\b', 'abstract'),
            (r'(?i)\b(introduction|background)\b', 'introduction'),
            (r'(?i)\b(methods?|materials?\s+and\s+methods?)\b', 'methods'),
            (r'(?i)\b(results?)\b', 'results'),
            (r'(?i)\b(discussion)\b', 'discussion'),
            (r'(?i)\b(conclusions?)\b', 'conclusion'),
            (r'(?i)\b(references?|bibliography)\b', 'references'),
        ]

        # Find section boundaries
        section_starts = []
        for pattern, name in section_patterns:
            for match in re.finditer(pattern, text):
                section_starts.append((match.start(), name, match.group()))

        # Sort by position
        section_starts.sort(key=lambda x: x[0])

        # Extract section content
        for i, (start, name, _) in enumerate(section_starts):
            # Find end of section (start of next section or end of text)
            if i + 1 < len(section_starts):
                end = section_starts[i + 1][0]
            else:
                end = len(text)

            content = text[start:end].strip()

            # Remove section header from content
            lines = content.split('\n', 1)
            if len(lines) > 1:
                content = lines[1].strip()

            sections[name] = content

        return sections

    def extract_tables(self, pdf_path: str) -> List[Dict[str, any]]:
        """
        Attempt to extract tables from PDF.

        Args:
            pdf_path: Path to PDF file

        Returns:
            List of table dicts with headers and rows
        """
        tables = []

        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    page_tables = page.extract_tables()
                    for table_data in page_tables:
                        if table_data and len(table_data) > 1:
                            tables.append({
                                'page': page_num + 1,
                                'headers': table_data[0] if table_data else [],
                                'rows': table_data[1:] if len(table_data) > 1 else [],
                            })

        except Exception as e:
            logger.warning(f"Error extracting tables: {e}")

        return tables

    async def process_pdf(
        self,
        pdf_path: str,
        use_ocr: bool = False,
    ) -> Dict[str, any]:
        """
        Process a PDF file and extract all relevant information.

        Args:
            pdf_path: Path to PDF file
            use_ocr: Whether to use OCR for image-based pages

        Returns:
            Dict with extracted text, sections, and tables
        """
        if use_ocr:
            text = self.extract_text_with_ocr(pdf_path)
        else:
            text = self.extract_text(pdf_path)

        sections = self.extract_sections(text)
        tables = self.extract_tables(pdf_path)

        return {
            'full_text': text,
            'sections': sections,
            'tables': tables,
            'character_count': len(text),
            'has_abstract': 'abstract' in sections,
            'has_methods': 'methods' in sections,
            'has_results': 'results' in sections,
        }

    def save_uploaded_pdf(
        self,
        file_content: bytes,
        filename: str,
        project_id: int,
    ) -> Tuple[str, str]:
        """
        Save an uploaded PDF file.

        Args:
            file_content: PDF file content as bytes
            filename: Original filename
            project_id: Project ID for organizing files

        Returns:
            Tuple of (filename, full_path)
        """
        # Create project upload directory
        project_dir = self.upload_dir / str(project_id)
        project_dir.mkdir(parents=True, exist_ok=True)

        # Sanitize filename
        safe_filename = re.sub(r'[^\w\-\.]', '_', filename)
        if not safe_filename.lower().endswith('.pdf'):
            safe_filename += '.pdf'

        # Handle duplicate filenames
        full_path = project_dir / safe_filename
        counter = 1
        while full_path.exists():
            name, ext = os.path.splitext(safe_filename)
            full_path = project_dir / f"{name}_{counter}{ext}"
            counter += 1

        # Save file
        with open(full_path, 'wb') as f:
            f.write(file_content)

        logger.info(f"Saved PDF to {full_path}")

        return str(full_path.name), str(full_path)
