#!/usr/bin/env python3
"""
Example: Running the full RAG chunking pipeline
"""

import sys
sys.path.append('../src')

from sparser import sparser
from chunk_richer import process_file_with_single_call
from final_embedder import main as generate_embeddings
import subprocess
from pathlib import Path

def run_full_pipeline():
    """
    Complete pipeline example:
    1. Generate sparse vectors (TF-IDF)
    2. Enrich chunks with AI (Gemini)
    3. Generate dense embeddings (Voyage AI)
    4. Upload to Qdrant
    """

    print("🚀 Starting RAG Chunking Pipeline...")
    print("="*60)

    # Step 1: Generate sparse vectors
    print("\n📊 Step 1: Generating TF-IDF sparse vectors...")
    sparser()
    print("✅ Sparse vectors generated")

    # Step 2: AI Enrichment (optional - can be done manually)
    print("\n🧠 Step 2: AI enrichment with Gemini...")
    print("   (Run chunk_richer.py separately for this step)")

    # Step 3: Generate dense embeddings
    print("\n🔮 Step 3: Generating dense embeddings...")
    generate_embeddings()
    print("✅ Dense embeddings generated")

    # Step 4: Upload to Qdrant
    print("\n📤 Step 4: Uploading to Qdrant...")
    collection_name = "ai_agency_knowledge"

    result = subprocess.run(
        [sys.executable, "../src/qdrant_uploader.py", collection_name, "--sparse"],
        capture_output=True,
        text=True
    )

    if result.returncode == 0:
        print("✅ Upload to Qdrant successful")
    else:
        print(f"❌ Upload failed: {result.stderr}")

    print("\n🎉 Pipeline completed!")
    print("="*60)

def run_single_step_example():
    """
    Example: Process just one file through enrichment
    """

    from pathlib import Path

    original_file = Path("../benchwork/example_document.md")
    chunk_file = Path("../chunks_sparsed/example_document_chunks.json")
    output_file = Path("../rich_chunks/example_document_enriched.json")

    if original_file.exists() and chunk_file.exists():
        print(f"Processing: {original_file.name}")
        process_file_with_single_call(original_file, chunk_file, output_file)
        print(f"✅ Output saved to: {output_file}")
    else:
        print("❌ Input files not found")

if __name__ == "__main__":
    # Choose which example to run
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "single":
        run_single_step_example()
    else:
        run_full_pipeline()
