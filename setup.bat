@echo off
echo ================================================
echo  RAG Chunking Pipeline - Initialization Script
echo ================================================
echo.

REM Check for Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found. Please install Python 3.8+
    exit /b 1
)

echo [OK] Python found
python --version

REM Check for GCC (optional)
gcc --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [WARNING] GCC not found. Skipping C compilation.
    echo           You can compile chunk_builder.c manually later with:
    echo           gcc -o chunk_builder src/chunk_builder.c -lm
    set SKIP_COMPILE=1
) else (
    echo [OK] GCC found
    set SKIP_COMPILE=0
)

echo.
echo Creating pipeline directories...

REM Create all necessary directories
mkdir benchwork 2>nul
mkdir salidas_frases 2>nul
mkdir salidas_embeddings 2>nul
mkdir salidas_chunks 2>nul
mkdir chunks_sparsed 2>nul
mkdir rich_chunks 2>nul
mkdir final_chunks 2>nul

echo [OK] Directories created:
echo      - benchwork/           (input documents)
echo      - salidas_frases/      (sentence splitting output)
echo      - salidas_embeddings/  (initial embeddings)
echo      - salidas_chunks/      (semantic chunks)
echo      - chunks_sparsed/      (sparse vectors)
echo      - rich_chunks/         (AI enrichment)
echo      - final_chunks/        (final embeddings)

echo.
echo Installing Python dependencies...

if exist requirements.txt (
    pip install -r requirements.txt
    if %errorlevel% equ 0 (
        echo [OK] Dependencies installed successfully
    ) else (
        echo [ERROR] Failed to install dependencies
        exit /b 1
    )
) else (
    echo [WARNING] requirements.txt not found
)

echo.

REM Compile C chunker if GCC is available
if %SKIP_COMPILE% equ 0 (
    echo Compiling C semantic chunker with dependencies...

    if exist src\chunk_builder.c (
        if exist cjson (
            REM Compile with cJSON library
            gcc -o chunk_builder.exe src\chunk_builder.c cjson\cJSON.c -Icjson -lm

            if %errorlevel% equ 0 (
                echo [OK] chunk_builder.exe compiled successfully
            ) else (
                echo [ERROR] Compilation failed
                echo         You can try compiling manually:
                echo         gcc -o chunk_builder.exe src\chunk_builder.c cjson\cJSON.c -Icjson -lm
            )
        ) else (
            echo [WARNING] cjson\ directory not found
            echo           Required C libraries:
            echo           - cjson\ (JSON parsing)
            echo           - pcre2\ (regex, optional)
        )
    ) else (
        echo [WARNING] src\chunk_builder.c not found
    )
)

echo.
echo Setting up environment configuration...

if not exist .env (
    if exist .env.example (
        copy .env.example .env >nul
        echo [OK] Created .env file from template
        echo [WARNING] IMPORTANT: Edit .env and add your API keys:
        echo           - GEMINI_API_KEY
        echo           - VOYAGE_API_KEY
        echo           - QDRANT_URL
        echo           - QDRANT_API_KEY
    ) else (
        echo [WARNING] .env.example not found
    )
) else (
    echo [OK] .env file already exists
)

echo.
echo ================================================
echo  Setup complete!
echo.
echo Next steps:
echo 1. Edit .env with your API keys
echo 2. Place documents in benchwork/ directory
echo 3. Run the pipeline:
echo    python src\orquester.py
echo.
echo For step-by-step execution:
echo    python src\sparser.py           # Generate sparse vectors
echo    python src\chunk_richer.py      # AI enrichment
echo    python src\final_embedder.py    # Dense embeddings
echo    python src\qdrant_uploader.py my_collection --sparse
echo.
echo ================================================
pause
