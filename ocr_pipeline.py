import cv2
import pytesseract
import numpy as np
import argparse
import os
from glob import glob
from typing import List
import re
import platform

# Set Tesseract path ONLY for Windows
if platform.system() == "Windows":
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ---------------- spaCy LANGUAGE MODEL ----------------
import spacy

try:
    nlp = spacy.load("en_core_web_sm")
except:
    print("spaCy model not found. Run: python -m spacy download en_core_web_sm")
    exit(1)


def is_valid_token(token: str) -> bool:
    """Check if token is linguistically valid using spaCy vocabulary."""
    lex = nlp.vocab[token.lower()]
    return lex.is_alpha and (lex.is_stop or lex.prob > -15)


def split_token(token: str):
    """Try splitting merged words using spaCy validation."""
    for i in range(1, len(token)):
        left = token[:i]
        right = token[i:]
        if is_valid_token(left) and is_valid_token(right):
            return left, right
    return None


# ---------------- SPACING CORRECTION ----------------
def fix_letter_spacing(text: str) -> str:
    """
    Fix common OCR spacing issues:
    - Remove spaces between individual letters (H e l l o -> Hello)
    - Normalize multiple spaces to single space
    - Preserve intentional word boundaries
    """
    lines = text.splitlines()
    fixed_lines = []
    
    for line in lines:
        # Step 1: Fix single-letter spacing pattern (e.g., "H e l l o" -> "Hello")
        # Match: single char + space + single char (repeated)
        while re.search(r'(?<![A-Za-z])([A-Za-z]) ([A-Za-z])(?![A-Za-z])', line):
            line = re.sub(r'(?<![A-Za-z])([A-Za-z]) ([A-Za-z])(?![A-Za-z])', r'\1\2', line)
        
        # Step 2: Fix spaces within words that got split
        # Pattern: letter space letter (in context of more letters)
        line = re.sub(r'([A-Za-z]) (?=[A-Za-z] )', r'\1', line)
        
        # Step 3: Normalize multiple spaces to single space
        line = re.sub(r' {2,}', ' ', line)
        
        # Step 4: Fix spacing around special characters
        # Remove space before special chars that should attach to previous word
        line = re.sub(r'(\w) ([.,!?;:])', r'\1\2', line)
        
        # Step 5: Fix spacing in common patterns
        # Currency: $ 100 -> $100
        line = re.sub(r'\$ (\d)', r'$\1', line)
        # Percentage: 100 % -> 100%
        line = re.sub(r'(\d) %', r'\1%', line)
        # Parentheses: ( text ) -> (text)
        line = re.sub(r'\( ', r'(', line)
        line = re.sub(r' \)', r')', line)
        # Brackets: { text } -> {text}
        line = re.sub(r'\{ ', r'{', line)
        line = re.sub(r' \}', r'}', line)
        # Angle brackets
        line = re.sub(r'< ', r'<', line)
        line = re.sub(r' >', r'>', line)
        
        fixed_lines.append(line.strip())
    
    return "\n".join(fixed_lines)


def post_process_text(raw_text: str) -> str:
    """
    NLP-based post-processing that:
    - Fixes letter spacing issues
    - Splits merged alphabetic words
    - Preserves all special characters and numbers
    """
    # First fix spacing issues
    text = fix_letter_spacing(raw_text)
    
    final_lines = []
    
    for line in text.splitlines():
        # Match alphanumeric sequences OR special character sequences
        tokens = re.findall(r"[\w]+|[^\w\s]+", line)
        processed_tokens = []
        
        for tok in tokens:
            # Only attempt word splitting for purely alphabetic tokens
            if tok.isalpha() and len(tok) > 3:
                split_result = split_token(tok)
                if split_result:
                    processed_tokens.extend(split_result)
                else:
                    processed_tokens.append(tok)
            else:
                # Preserve tokens with numbers/special characters as-is
                processed_tokens.append(tok)
        
        if processed_tokens:
            # Smart join: no space before punctuation
            result = ""
            for i, token in enumerate(processed_tokens):
                if i == 0:
                    result = token
                elif token in ".,!?;:)]}>%":
                    result += token
                elif processed_tokens[i-1] in "([{<$@#":
                    result += token
                else:
                    result += " " + token
            final_lines.append(result)
    
    return "\n".join(final_lines)


# ---------------- ENHANCED IMAGE PREPROCESSING ----------------
def preprocess_image(image_path: str) -> np.ndarray:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    # Resize for better OCR accuracy
    img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    
    # Grayscale conversion
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Denoise to reduce artifacts that cause spacing issues
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    
    # Increase contrast using CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    
    # Adaptive thresholding
    binary = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )
    
    # Morphological closing to connect letter fragments
    kernel = np.ones((2, 2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    # Optional: Dilation to thicken thin characters
    kernel_dilate = np.ones((1, 1), np.uint8)
    binary = cv2.dilate(binary, kernel_dilate, iterations=1)
    
    return binary


# ---------------- OCR ----------------
def run_tesseract_ocr(image_np: np.ndarray, lang: str = "eng") -> str:
    """
    Run Tesseract with optimized settings for special characters and spacing.
    """
    # PSM 6: Assume uniform block of text
    # OEM 3: Default (Legacy + LSTM)
    # preserve_interword_spaces: Maintains spacing
    config = (
        "--oem 3 "
        "--psm 6 "
        "-c preserve_interword_spaces=1 "
        "-c tessedit_char_whitelist='abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789$@!%^&*()<>?}{|+-.,;:\"\\' '"
    )
    return pytesseract.image_to_string(image_np, lang=lang, config=config)


# ---------------- ALTERNATIVE OCR (NO WHITELIST) ----------------
def run_tesseract_ocr_full(image_np: np.ndarray, lang: str = "eng") -> str:
    """
    Alternative OCR without whitelist - captures all characters.
    Use this if whitelist causes issues.
    """
    config = (
        "--oem 3 "
        "--psm 6 "
        "-c preserve_interword_spaces=1"
    )
    return pytesseract.image_to_string(image_np, lang=lang, config=config)


# ---------------- SINGLE IMAGE PIPELINE ----------------
def process_single_image(image_path: str, output_dir: str, lang: str, use_whitelist: bool = False):
    print("-" * 60)
    print(f"Processing image: {image_path}")

    processed_img = preprocess_image(image_path)
    
    # Choose OCR method
    if use_whitelist:
        raw_text = run_tesseract_ocr(processed_img, lang)
    else:
        raw_text = run_tesseract_ocr_full(processed_img, lang)
    
    final_text = post_process_text(raw_text)

    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    output_file = os.path.join(output_dir, f"{base_name}.txt")

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("---- RAW OCR OUTPUT ----\n")
        f.write(raw_text if raw_text.strip() else "[NO TEXT DETECTED]\n")
        f.write("\n\n---- POST-PROCESSED OUTPUT ----\n")
        f.write(final_text if final_text.strip() else "[NO TEXT AFTER PROCESSING]\n")

    print("\nRAW OCR OUTPUT:\n")
    print(raw_text)
    print("\nPOST-PROCESSED OUTPUT:\n")
    print(final_text)
    print(f"\nSaved to {output_file}")
    
    # Also save preprocessed image for debugging
    debug_img_path = os.path.join(output_dir, f"{base_name}_preprocessed.png")
    cv2.imwrite(debug_img_path, processed_img)
    print(f"Debug image saved to {debug_img_path}")


# ---------------- BATCH PROCESSING ----------------
def batch_process_images(image_list: List[str], output_dir: str, lang: str, use_whitelist: bool = False):
    print("=" * 60)
    print(f"Starting BATCH OCR ({len(image_list)} images)")
    print("=" * 60)

    for idx, image_path in enumerate(image_list, start=1):
        print(f"\n[{idx}/{len(image_list)}]")
        process_single_image(image_path, output_dir, lang, use_whitelist)


# ---------------- CLI ----------------
def main():
    parser = argparse.ArgumentParser(
        description="End-to-End OCR Pipeline with Special Character Support and Spacing Fixes"
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", type=str, help="Path to a single image")
    group.add_argument("--batch", type=str, help="Path to a folder of images")

    parser.add_argument(
        "--output", type=str, default="ocr_results",
        help="Directory to save OCR results"
    )
    parser.add_argument(
        "--lang", type=str, default="eng",
        help="Tesseract language code (default: eng)"
    )
    parser.add_argument(
        "--whitelist", action="store_true",
        help="Use character whitelist (may improve special char detection but can cause issues)"
    )

    args = parser.parse_args()

    if args.file:
        if not os.path.exists(args.file):
            print(f"ERROR: File not found: {args.file}")
            return
        process_single_image(args.file, args.output, args.lang, args.whitelist)

    elif args.batch:
        if not os.path.isdir(args.batch):
            print(f"ERROR: Directory not found: {args.batch}")
            return

        formats = ("*.jpg", "*.jpeg", "*.png", "*.tiff", "*.bmp")
        image_paths = []
        for fmt in formats:
            image_paths.extend(glob(os.path.join(args.batch, fmt)))

        if not image_paths:
            print("No supported images found.")
            return

        batch_process_images(image_paths, args.output, args.lang, args.whitelist)


if __name__ == "__main__":
    main()