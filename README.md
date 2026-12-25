# AI-Powered Sudoku Solver with Computer Vision

An end-to-end Python application that solves 9×9 Sudoku puzzles using a **backtracking algorithm** and an **OpenCV + Pytesseract computer vision pipeline**, presented in a clean **Streamlit** web interface.

---

## Features

- **Manual Sudoku Solver**
  - Interactive 9×9 grid with crisp 3×3 subgrid boundaries.
  - Strict input validation (blank or digits `1–9` only).
  - Row, column, and 3×3 subgrid duplicate detection with visual conflict highlighting.
  - Detects empty boards, invalid inputs, unsolvable puzzles, and multiple solutions.
  - Visually distinguishes original clues from solved digits.
  - One-click **Solve**, **Reset** (restore clues), **Clear Board**, and **Load Sample** actions.

- **Camera-Based Sudoku Solver**
  - Capture puzzles directly via webcam (`st.camera_input`) or upload an image (`PNG`, `JPG`, `JPEG`, `WEBP`, `BMP`).
  - Full OpenCV preprocessing pipeline: grayscale, optional illumination normalization, Gaussian blur, adaptive thresholding, and morphological cleanup.
  - Geometry-validated quadrilateral contour detection and corner ordering.
  - Perspective transformation into a flat 900×900 top-down board.
  - Extraction and border-line cleanup for all 81 cells with empty-cell detection.
  - Isolated OCR digit recognition module powered by **Pytesseract** (whitelisted to `1–9`), cleanly structured behind a `DigitRecognizer` interface so a CNN classifier can be swapped in later.
  - Mandatory interactive **Review & Correct** grid before solving, plus optional side-by-side comparison with the original image.

---

## Technology Stack

- **Python 3.11+**
- **Streamlit** — Interactive frontend and webcam capture
- **OpenCV** — Image preprocessing, contour detection, perspective warp, connected components
- **NumPy** — Matrix and geometry operations
- **Pillow** — Safe image decoding and EXIF orientation handling
- **Pytesseract** — Initial OCR-based digit recognition *(requires the Tesseract OCR executable installed separately)*
- **Pytest** — Unit and integration testing

---

## Project Architecture

```text
Suduko_Solver/
├── app.py                        # Streamlit entry point & mode routing
│
├── solver/
│   ├── __init__.py
│   ├── sudoku_solver.py          # Recursive backtracking engine (with MRV heuristic)
│   └── validation.py             # Structure & rule validation (rows, cols, 3×3 boxes)
│
├── vision/
│   ├── __init__.py
│   ├── preprocessing.py          # Grayscale, blur, illumination norm, adaptive threshold
│   ├── grid_detection.py         # Geometry-checked quad contour detection & corner ordering
│   ├── perspective_transform.py  # 4-point top-down perspective warp
│   ├── cell_extraction.py        # 81-cell split, border line removal & empty detection
│   ├── digit_recognition.py      # Isolated DigitRecognizer interface + Tesseract OCR
│   └── extract_grid.py           # End-to-end CV pipeline orchestrator
│
├── components/
│   ├── __init__.py
│   ├── sudoku_board.py           # Editable 9×9 board & styled solution table renderer
│   └── ui_components.py          # Custom CSS, hero header, sidebar & legend
│
├── utils/
│   ├── __init__.py
│   └── image_utils.py            # Safe image loading, EXIF fix, resizing & conversions
│
├── tests/
│   ├── __init__.py
│   ├── test_solver.py            # Solver correctness, immutability & edge cases
│   ├── test_validation.py        # Row/col/box/structure validation tests
│   └── test_vision.py            # CV pipeline & end-to-end Tesseract tests
│
├── assets/                       # Sample images / screenshots
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `pytesseract` is only a Python wrapper. You must install the **Tesseract OCR executable** separately to use OCR in Camera Mode. Manual Mode works without Tesseract.

### 3. Install and configure Tesseract OCR on Windows

1. Download the official Windows installer from the [UB Mannheim Tesseract releases](https://github.com/UB-Mannheim/tesseract/wiki).
2. Run the installer and keep the default installation path:
   ```
   C:\Program Files\Tesseract-OCR\tesseract.exe
   ```
3. *(Optional)* Add `C:\Program Files\Tesseract-OCR` to your system `PATH`, **or** set the `TESSERACT_CMD` environment variable to the full path of `tesseract.exe`.
   - This project also automatically checks `C:\Program Files\Tesseract-OCR\tesseract.exe`, `C:\Program Files (x86)\Tesseract-OCR\tesseract.exe`, and `%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe`.
4. Verify installation in PowerShell:
   ```powershell
   & "C:\Program Files\Tesseract-OCR\tesseract.exe" --version
   ```

---

## How to Run

```bash
streamlit run app.py
```

Your browser will open the app at `http://localhost:8501`.

### Running the Test Suite

```bash
pytest -v
```

---

## How to Use

### Manual Mode
1. Select **Manual Mode** from the sidebar.
2. Type digits `1–9` into the grid cells (leave blank for empty cells).
3. Click **Solve** to validate and solve the puzzle.
   - Original clues are displayed in dark bold ink.
   - Solved digits are highlighted in blue.
   - Conflicting cells are highlighted in red with a descriptive message.
4. Click **Reset** to return to your clues, **Clear Board** to wipe all cells, or **Load Sample** to test a built-in example.

### Camera Mode
1. Select **Camera Mode** from the sidebar.
2. Choose **Upload Image** or **Capture with Webcam**.
   - Make sure all four outer borders of the Sudoku grid are visible and well-lit.
3. Click **Process Image**.
4. Inspect the three pipeline previews:
   - Detected grid boundary overlay
   - Perspective-warped top-down board
   - Adaptive threshold image
5. Review the **Extracted Grid** and fix any misread OCR digits (cells with low confidence are listed above the grid).
6. Click **Solve Extracted Puzzle** to display the solution alongside the original image.

---

## How It Works

### Computer Vision Pipeline
1. **Preprocessing:** Converts the image to grayscale, applies Gaussian blur, adaptive Gaussian thresholding, and morphological closing/dilation. If initial grid detection fails under uneven lighting, it retries with morphological illumination normalization.
2. **Grid Detection:** Finds contours (`RETR_EXTERNAL`, with `RETR_LIST` fallback), approximates them to convex 4-vertex polygons, and validates area ratio, aspect ratio, side symmetry, interior corner angles, and internal line density.
3. **Perspective Transform:** Orders the four corners `[TL, TR, BR, BL]` and warps the board to a flat `900×900` top-down square using `cv2.warpPerspective`.
4. **Cell Extraction:** Slices the board into 81 `100×100` cells, crops inner margins to avoid thick grid lines, removes border-touching line fragments via connected components, detects empty cells, and centers digits on a padded white canvas.
5. **Digit Recognition:** Runs Tesseract OCR (`--oem 3 --psm 10` with whitelist `123456789`, plus stroke-thickening and `--psm 8` fallbacks). Failures return `0` gracefully.

### Backtracking Algorithm
1. Validates board shape, value range (`0–9`), and Sudoku uniqueness constraints across every row, column, and 3×3 subgrid.
2. Uses recursive backtracking with the **Minimum Remaining Values (MRV)** heuristic — picking the empty cell with the fewest legal candidates first — so even hard puzzles solve in milliseconds.
3. Never mutates the original puzzle matrix.
4. Runs a bounded second search (`count_solutions`) to detect puzzles with multiple valid solutions.

---

## Screenshots

> Add your screenshots inside `assets/` and replace the placeholders below.

- `![Manual Mode Empty Grid](assets/manual_empty.png)` — *Placeholder: Manual Mode initial grid*
- `![Manual Mode Solved Board](assets/manual_solved.png)` — *Placeholder: Completed Sudoku with highlighted solved digits*
- `![Camera Mode Pipeline](assets/camera_pipeline.png)` — *Placeholder: Detected boundary, perspective warp, and extracted grid*

---

## Future Improvements

- Replace or augment Tesseract with a lightweight **CNN digit classifier** (trained on printed fonts + MNIST) via the existing `DigitRecognizer` interface.
- Add support for **handwritten Sudoku clues** and **real-time video overlay**.
- Add difficulty estimation and step-by-step solving explanations.
- Export solved boards as PNG or printable PDF.
