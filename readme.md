# Optical Character Recognition (OCR) Pipeline

## Overview
This project implements an **end-to-end Optical Character Recognition (OCR) pipeline** using **Python 3**, **OpenCV**, **Tesseract OCR**, and **spaCy**.

The system extracts text from scanned or photographed document images by applying:
- Image preprocessing
- Optical Character Recognition (OCR)
- **Language-aware post-processing that generalizes without hard-coded rules**

The application is provided as a **Command Line Interface (CLI)** supporting **single-image** and **batch (folder-based)** processing.  
The project is **cross-platform** and **Docker-ready**.

---

## Features
- Image preprocessing using OpenCV  
  - Grayscale conversion  
  - Binarization  
  - Noise reduction  
- Text extraction using **Tesseract OCR**  
- **Language-aware post-processing using spaCy**
- Single-image and batch processing modes  
- CLI-based execution  
- Docker support for portable deployment  

---

## Tools and Technologies
- Python 3  
- OpenCV  
- pytesseract  
- Tesseract OCR  
- spaCy (en_core_web_sm)  
- Docker  

---

## Project Structure
```
project/
├── ocr_pipeline.py
├── README.md
├── requirements.txt
├── Dockerfile
├── images/              # Sample input images (batch mode)
│   └── ocr_test_image.png
└── output/              # Generated OCR text files
```

---

## Installation

### 1. Python Dependencies
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

---

### 2. Tesseract OCR Installation

#### Windows
Download and install from:
https://github.com/UB-Mannheim/tesseract/wiki

Default installation path:
```
C:\Program Files\Tesseract-OCR\tesseract.exe
```

#### Linux (including Docker containers)
```bash
sudo apt install tesseract-ocr
```

---

## Cross-Platform Tesseract Handling (Important)

This project is designed to work on **both Windows and Docker/Linux environments**.

- On **Windows**, the Tesseract executable path is explicitly set in the code.
- Inside **Docker (Linux)**, Tesseract is installed system-wide and the default path is used.

The code automatically detects the operating system and configures Tesseract accordingly, ensuring **the same script works locally and inside Docker without modification**.

---

## Usage (CLI)

### Single Image Mode
```bash
python ocr_pipeline.py --file sample.png --output output
```

### Batch Mode (Folder Input)
```bash
python ocr_pipeline.py --batch images --output output
```

Each image generates a corresponding `.txt` file in the output directory.

---

## Output Format
Each output file contains:
```
---- RAW OCR OUTPUT ----
<text extracted directly from Tesseract>

---- POST-PROCESSED OUTPUT ----
<language-aware cleaned text>
```

---

## Docker Usage 

### Build Docker Image
```bash
docker build -t ocr-pipeline .
```
### individual image running
```bash
docker run --rm `
  -v "${PWD}:/app" `
  ocr-pipeline `
  python ocr_pipeline.py --file images/ocr_test_image.png --output output
```

### Run Batch OCR Using Docker
```bash
docker run --rm   -v "${PWD}/images:/app/images"   -v "${PWD}/output:/app/output"   ocr-pipeline   python ocr_pipeline.py --batch images --output output
```

Docker uses **folder mounting** to provide input images and retrieve OCR results.

---

## Design Notes
- No hard-coded word corrections are used  
- Post-processing is **generalized and language-aware**
- The pipeline adapts to unseen OCR errors
- Same codebase works across **Windows and Linux/Docker**

---

## Limitations and Future Work
- OCR accuracy depends on image quality  
- Handwritten text recognition is limited  
- Future enhancements may include:
  - Layout-aware OCR
  - Transformer-based language models
  - REST API deployment

---

## One-Line Summary
A cross-platform OCR pipeline using Python, OpenCV, Tesseract, and spaCy, supporting single and batch processing through a CLI with Docker compatibility.
