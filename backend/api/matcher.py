import pandas as pd
from rapidfuzz import process, fuzz
from sentence_transformers import SentenceTransformer, util
import torch

class HSNMatcher:
    def __init__(self):
        # Load a tiny, fast embedding model that runs well on CPU
        print("Loading semantic matching model...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        print("Semantic matching model loaded.")

    def match_product(self, extracted_name: str, master_df: pd.DataFrame, hsn_code: str = None) -> dict:
        """
        Matches an extracted product name against a Master DataFrame.
        If an HSN code is provided, it filters the DataFrame first.
        Uses Semantic Matching (AI) with a fallback to String Matching (RapidFuzz).
        """
        if master_df.empty:
            return {"match": None, "confidence": 0, "status": "No master data"}

        # Step 1: Filter by HSN if available
        filtered_df = master_df
        if hsn_code:
            if hsn_code in master_df['HSN'].values:
                filtered_df = master_df[master_df['HSN'] == hsn_code]
            else:
                # HSN exists on invoice but not in Master Data
                return {"match": None, "confidence": 0, "status": f"HSN {hsn_code} not in Master Sheet", "hsn_filtered": False}

        master_names = filtered_df['Product Name'].tolist()
        if not master_names:
            return {"match": None, "confidence": 0, "status": "No valid products found", "hsn_filtered": False}

        # Step 2: Semantic Matching (AI)
        query_embedding = self.model.encode(extracted_name, convert_to_tensor=True)
        master_embeddings = self.model.encode(master_names, convert_to_tensor=True)
        
        cosine_scores = util.cos_sim(query_embedding, master_embeddings)[0]
        
        # Sort indices to find top matches for ambiguity check
        sorted_indices = torch.argsort(cosine_scores, descending=True)
        best_semantic_idx = sorted_indices[0].item()
        best_semantic_score = cosine_scores[best_semantic_idx].item() * 100
        best_semantic_match = master_names[best_semantic_idx]

        # Check for ambiguity (multiple products with very similar scores)
        ambiguous = False
        if len(sorted_indices) > 1:
            second_best_score = cosine_scores[sorted_indices[1].item()].item() * 100
            if (best_semantic_score - second_best_score) < 5 and best_semantic_score > 70:
                ambiguous = True

        # Step 3: Exact String Distance Matching (RapidFuzz)
        fuzz_result = process.extractOne(
            extracted_name, 
            master_names, 
            scorer=fuzz.token_sort_ratio
        )
        best_fuzz_match = fuzz_result[0]
        best_fuzz_score = fuzz_result[1]

        # Step 4: Decision Logic
        selected_match = best_semantic_match
        final_score = best_semantic_score
        method_used = "Semantic AI"

        if best_fuzz_score > best_semantic_score and best_fuzz_score > 85:
            selected_match = best_fuzz_match
            final_score = best_fuzz_score
            method_used = "RapidFuzz (String)"

        # Thresholding & Edge Cases
        status = "Valid"
        if final_score < 60:
            status = "Review Required (Low Confidence)"
        elif final_score < 85:
            status = "Review Suggested (Moderate Confidence)"
        elif ambiguous:
            status = "Review Suggested (Ambiguous Matches)"
            
        if not hsn_code:
            status += " - Missing HSN on Invoice"

        return {
            "extracted_name": extracted_name,
            "matched_product": selected_match,
            "confidence": round(final_score, 2),
            "method": method_used,
            "status": status,
            "hsn_filtered": bool(hsn_code and hsn_code in master_df['HSN'].values)
        }

# For local testing if the script is run directly
if __name__ == "__main__":
    matcher = HSNMatcher()
    
    # Mock Master Data
    data = {
        'HSN': ['85491010', '85491010', '12345678'],
        'Product Name': ['Lithium Polymer Batteries', 'Battery Lithium Core', 'Generic Wire Setup'],
        'Rate': [100, 150, 10]
    }
    df = pd.DataFrame(data)

    test_item = "Lipo Power Cell 12V"
    print(f"\nTesting Extraction: '{test_item}'")
    result = matcher.match_product(test_item, df, hsn_code="85491010")
    print(result)
