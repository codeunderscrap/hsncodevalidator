import fitz  # PyMuPDF
import re
import pandas as pd
from typing import List, Dict, Any
import os
try:
    from paddleocr import PaddleOCR
    PADDLE_AVAILABLE = True
except ImportError:
    PADDLE_AVAILABLE = False

class InvoiceParser:
    def __init__(self):
        # Pre-compile regex patterns for common invoice fields
        self.invoice_no_pattern = re.compile(r"(?i)invoice\s*(?:no|number|#)?\s*[:\-]?\s*([A-Z0-9\-]+)")
        self.date_pattern = re.compile(r"(?i)date\s*[:\-]?\s*(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})")
        self.gstin_pattern = re.compile(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1})\b")
        
        # Initialize PaddleOCR
        if PADDLE_AVAILABLE:
            print("Initializing PaddleOCR...")
            self.ocr = PaddleOCR(use_angle_cls=True, lang='en')
        else:
            self.ocr = None

    def is_digital_pdf(self, file_path: str) -> bool:
        """
        Determines if a PDF is digital (text-based) or scanned (image-based).
        """
        if not file_path.lower().endswith('.pdf'):
            return False # Images are inherently scanned
            
        try:
            doc = fitz.open(file_path)
            text_length = 0
            for page in doc:
                text_length += len(page.get_text("text").strip())
            doc.close()
            
            # If there's very little selectable text, it's likely a scanned image inside a PDF
            return text_length > 100 
        except Exception:
            return False

    def parse_scanned_document(self, file_path: str) -> Dict[str, Any]:
        """
        Uses PaddleOCR to extract text from a scanned PDF or Image.
        """
        extracted_data = {
            "invoice_number": None,
            "invoice_date": None,
            "supplier_gstin": None,
            "line_items": [],
            "raw_text_preview": ""
        }
        
        if not self.ocr:
            return {"error": "PaddleOCR not installed or initialized."}
            
        try:
            result = self.ocr.ocr(file_path, cls=True)
            full_text = ""
            if result:
                for idx in range(len(result)):
                    res = result[idx]
                    if res:
                        for line in res:
                            text = line[1][0]
                            full_text += text + "\n"
                            
            extracted_data["raw_text_preview"] = full_text[:500]
            
            # Extract Header Info using Regex on the OCR'd text
            inv_match = self.invoice_no_pattern.search(full_text)
            if inv_match:
                extracted_data["invoice_number"] = inv_match.group(1).strip()
                
            date_match = self.date_pattern.search(full_text)
            if date_match:
                extracted_data["invoice_date"] = date_match.group(1).strip()
                
            gstin_matches = self.gstin_pattern.findall(full_text)
            if gstin_matches:
                extracted_data["supplier_gstin"] = gstin_matches[0]
                
            return extracted_data
            
        except Exception as e:
            return {"error": str(e)}

    def parse_digital_pdf(self, file_path: str) -> Dict[str, Any]:
        """
        Parses a digital PDF to extract header info and line items.
        Returns a dictionary containing the extracted structured data.
        """
        extracted_data = {
            "invoice_number": None,
            "invoice_date": None,
            "supplier_gstin": None,
            "line_items": []
        }

        try:
            doc = fitz.open(file_path)
            full_text = ""
            
            # Extract text from all pages
            for page in doc:
                full_text += page.get_text("text") + "\n"
                
            # Extract Header Info using Regex
            inv_match = self.invoice_no_pattern.search(full_text)
            if inv_match:
                extracted_data["invoice_number"] = inv_match.group(1).strip()
                
            date_match = self.date_pattern.search(full_text)
            if date_match:
                extracted_data["invoice_date"] = date_match.group(1).strip()
                
            gstin_matches = self.gstin_pattern.findall(full_text)
            if gstin_matches:
                # Usually the first GSTIN is the supplier
                extracted_data["supplier_gstin"] = gstin_matches[0]

            # In a production scenario, table extraction would be handled by docling or paddleocr
            # For demonstration, we'll return the raw text block or parsed text
            extracted_data["raw_text_preview"] = full_text[:500] 

            doc.close()
            return extracted_data

        except Exception as e:
            return {"error": str(e)}

if __name__ == "__main__":
    # Test block
    parser = InvoiceParser()
    print("Invoice Parser Initialized.")
