import json
from pathlib import Path

import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor


# -------------------------------------------------------------------
# Project paths
# -------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"

METADATA_FILE = DATA_DIR / "image_metadata.json"
SURROGATE_FILE = DATA_DIR / "textual_surrogates.txt"


# -------------------------------------------------------------------
# BLIP configuration
# -------------------------------------------------------------------

MODEL_NAME = "Salesforce/blip-image-captioning-base"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# -------------------------------------------------------------------
# Model loading
# -------------------------------------------------------------------

def load_model():
    """Load the BLIP processor and captioning model."""

    print(f"Loading BLIP model: {MODEL_NAME}")
    print(f"Using device: {DEVICE}")

    processor = BlipProcessor.from_pretrained(
        MODEL_NAME
    )

    model = BlipForConditionalGeneration.from_pretrained(
        MODEL_NAME
    ).to(DEVICE)

    model.eval()

    print("BLIP model loaded successfully.")

    return processor, model


# -------------------------------------------------------------------
# Caption generation
# -------------------------------------------------------------------

def generate_caption(
    image_path: Path,
    processor,
    model
) -> str:
    """Generate a caption for a single image."""

    try:
        image = Image.open(image_path).convert("RGB")

        inputs = processor(
            image,
            return_tensors="pt"
        ).to(DEVICE)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=50
            )

        caption = processor.decode(
            outputs[0],
            skip_special_tokens=True
        )

        return caption.strip()

    except Exception as exc:
        print(
            f"Failed to generate caption for "
            f"{image_path.name}: {exc}"
        )

        return ""


# -------------------------------------------------------------------
# Main annotation pipeline
# -------------------------------------------------------------------

def generate_textual_surrogates():
    """
    Generate textual surrogates by combining:

    1. Original image alt text
    2. BLIP-generated image caption

    Also saves the BLIP caption back into
    image_metadata.json.
    """

    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_FILE}"
        )

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Image directory not found: {IMAGE_DIR}"
        )

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8"
    ) as metadata_file:

        metadata = json.load(metadata_file)

    processor, model = load_model()

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    processed = 0

    with open(
        SURROGATE_FILE,
        "w",
        encoding="utf-8"
    ) as output_file:

        for item in metadata:

            image_name = item.get("image_path")

            if not image_name:
                continue

            image_path = IMAGE_DIR / image_name

            if not image_path.exists():

                print(
                    f"Image not found: {image_path}"
                )

                continue

            print(
                f"[{processed + 1}/{len(metadata)}] "
                f"Processing: {image_name}"
            )

            alt_text = item.get(
                "alt_text",
                ""
            ).strip()

            caption = generate_caption(
                image_path,
                processor,
                model
            )

            # -------------------------------------------------------
            # Save BLIP caption in metadata
            # -------------------------------------------------------

            item["caption"] = caption

            # -------------------------------------------------------
            # Create textual surrogate
            # -------------------------------------------------------

            output_file.write(
                f"Image: {image_name}\n"
            )

            output_file.write(
                f"Source URL: "
                f"{item.get('source_url', '')}\n"
            )

            output_file.write(
                f"Alt Text: {alt_text}\n"
            )

            output_file.write(
                f"Image Caption: {caption}\n"
            )

            output_file.write("\n")

            processed += 1

    # ---------------------------------------------------------
    # Save updated metadata
    # ---------------------------------------------------------

    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as metadata_file:

        json.dump(
            metadata,
            metadata_file,
            indent=4,
            ensure_ascii=False
        )

    print()
    print("=" * 60)
    print("ANNOTATION COMPLETE")
    print("=" * 60)
    print(f"Images processed: {processed}")
    print(f"Metadata updated: {METADATA_FILE}")
    print(f"Surrogates saved: {SURROGATE_FILE}")
    print("=" * 60)

# -------------------------------------------------------------------
# Entry point
# -------------------------------------------------------------------

if __name__ == "__main__":
    generate_textual_surrogates()