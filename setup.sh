#!/bin/bash

echo "🚀 RAG Chunking Pipeline - Initialization Script"
echo "=================================================="
echo ""

# Check for Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found. Please install Python 3.8+ first."
    exit 1
fi

echo "✅ Python found: $(python3 --version)"

# Check for GCC
if ! command -v gcc &> /dev/null; then
    echo "⚠️  GCC not found. Skipping C compilation."
    echo "   You can compile chunk_builder.c manually later with:"
    echo "   gcc -o chunk_builder src/chunk_builder.c -lm"
    SKIP_COMPILE=1
else
    echo "✅ GCC found: $(gcc --version | head -n1)"
    SKIP_COMPILE=0
fi

echo ""
echo "📁 Creating pipeline directories..."

# Create all necessary directories
mkdir -p benchwork
mkdir -p salidas_frases
mkdir -p salidas_embeddings
mkdir -p salidas_chunks
mkdir -p chunks_sparsed
mkdir -p rich_chunks
mkdir -p final_chunks

echo "✅ Directories created:"
echo "   - benchwork/           (input documents)"
echo "   - salidas_frases/      (sentence splitting output)"
echo "   - salidas_embeddings/  (initial embeddings)"
echo "   - salidas_chunks/      (semantic chunks)"
echo "   - chunks_sparsed/      (sparse vectors)"
echo "   - rich_chunks/         (AI enrichment)"
echo "   - final_chunks/        (final embeddings)"

echo ""
echo "📦 Installing Python dependencies..."

if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
    if [ $? -eq 0 ]; then
        echo "✅ Dependencies installed successfully"
    else
        echo "❌ Failed to install dependencies"
        exit 1
    fi
else
    echo "⚠️  requirements.txt not found"
fi

echo ""

# Compile C chunker if GCC is available
if [ $SKIP_COMPILE -eq 0 ]; then
    echo "🔨 Compiling C semantic chunker with dependencies..."

    if [ -f "src/chunk_builder.c" ] && [ -d "cjson" ]; then
        # Compile with cJSON library
        gcc -o chunk_builder src/chunk_builder.c cjson/cJSON.c -Icjson -lm

        if [ $? -eq 0 ]; then
            echo "✅ chunk_builder compiled successfully"
            # Make executable
            chmod +x chunk_builder
        else
            echo "❌ Compilation failed"
            echo "   You can try compiling manually:"
            echo "   gcc -o chunk_builder src/chunk_builder.c cjson/cJSON.c -Icjson -lm"
        fi
    else
        echo "⚠️  src/chunk_builder.c or cjson/ not found"
        echo "   Required C libraries:"
        echo "   - cjson/ (JSON parsing)"
        echo "   - pcre2/ (regex, optional)"
    fi
fi

echo ""
echo "🔑 Setting up environment configuration..."

if [ ! -f ".env" ]; then
    if [ -f ".env.example" ]; then
        cp .env.example .env
        echo "✅ Created .env file from template"
        echo "⚠️  IMPORTANT: Edit .env and add your API keys:"
        echo "   - GEMINI_API_KEY"
        echo "   - VOYAGE_API_KEY"
        echo "   - QDRANT_URL"
        echo "   - QDRANT_API_KEY"
    else
        echo "⚠️  .env.example not found"
    fi
else
    echo "✅ .env file already exists"
fi

echo ""
echo "=================================================="
echo "🎉 Setup complete!"
echo ""
echo "Next steps:"
echo "1. Edit .env with your API keys"
echo "2. Place documents in benchwork/ directory"
echo "3. Run the pipeline:"
echo "   python src/orquester.py"
echo ""
echo "For step-by-step execution:"
echo "   python src/sparser.py           # Generate sparse vectors"
echo "   python src/chunk_richer.py      # AI enrichment"
echo "   python src/final_embedder.py    # Dense embeddings"
echo "   python src/qdrant_uploader.py my_collection --sparse"
echo ""
echo "=================================================="
