from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from typing import List
import uvicorn

app = FastAPI(
    title="Invoice Intelligence & HSN Validation System API",
    description="Backend API for IIHVS. Handles 100% local OCR and Semantic AI Matching.",
    version="1.0.0"
)

# Configure CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"status": "online", "message": "IIHVS Backend API is running."}

import os
import shutil
import pandas as pd
from api.matcher import HSNMatcher
from api.parser import InvoiceParser

# Initialize models
matcher = HSNMatcher()
parser = InvoiceParser()

# Mock Master DataFrame for demonstration
mock_master_data = {
    'HSN': ['85491010', '85491010', '12345678'],
    'Product Name': ['Lithium Polymer Batteries', 'Battery Lithium Core', 'Generic Wire Setup'],
    'Rate': [100, 150, 10]
}
master_df = pd.DataFrame(mock_master_data)

@app.post("/api/v1/upload-invoice")
async def upload_invoice(
    file: UploadFile = File(...),
):
    """
    Endpoint to receive an invoice file, extract data, and perform AI semantic matching.
    """
    # 1. Save uploaded file temporarily
    temp_path = f"temp_{file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        # 2. Parse the PDF or Image
        is_digital = parser.is_digital_pdf(temp_path)
        
        if is_digital:
            parsed_data = parser.parse_digital_pdf(temp_path)
            processing_type = "Digital PDF (PyMuPDF)"
        else:
            parsed_data = parser.parse_scanned_document(temp_path)
            processing_type = "Scanned/Image (PaddleOCR)"
            
        if "error" in parsed_data:
            return {"status": "error", "message": parsed_data["error"]}
        
        # 3. For demonstration, let's pretend the parser found a line item
        # In a real scenario, this comes from the table extraction module
        mock_extracted_item = "Lipo Power Cell 12V"
        mock_hsn = "85491010"
        
        # 4. Run Semantic Matching against Master Sheet
        match_result = matcher.match_product(mock_extracted_item, master_df, mock_hsn)
        
        # Combine results
        final_response = {
            "filename": file.filename,
            "status": "success",
            "processing_type": processing_type,
            "extracted_header": {
                "invoice_number": parsed_data.get("invoice_number"),
                "invoice_date": parsed_data.get("invoice_date"),
                "supplier_gstin": parsed_data.get("supplier_gstin"),
            },
            "line_items": [
                {
                    "extracted_name": mock_extracted_item,
                    "extracted_hsn": mock_hsn,
                    "ai_validation": match_result
                }
            ],
            "raw_text_preview": parsed_data.get("raw_text_preview", "")
        }
        
        return final_response
        
    finally:
        # Clean up temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/api/v1/upload-bulk-invoices")
async def upload_bulk_invoices(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
):
    """
    Endpoint for bulk uploading invoices (ZIP or multiple files).
    Processes them asynchronously to avoid timeouts.
    """
    # Placeholder for bulk processing logic
    return {
        "status": "bulk_processing_started",
        "files_received": len(files)
    }

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
