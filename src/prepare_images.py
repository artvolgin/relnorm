"""Draw bounding boxes and labels on images for VLM prompting.

Uses the hybrid approach: thin colored box + labeled circle at top of bbox.
Red/A for person A, Blue/B for person B.
"""

import base64
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw

BLUE = (0, 120, 255)
RED = (255, 0, 0)


def draw_scene_markers(image_path, markers):
    """Draw arbitrary labeled bbox markers on an image. Returns PIL Image.

    `markers` is a list of (bbox, color, label) tuples.
    """
    img = Image.open(image_path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    draw = ImageDraw.Draw(img)

    for bbox, color, label in markers:
        # Thin bounding box
        draw.rectangle(bbox, outline=color, width=2)

        # Labeled circle at top-center of bbox
        cx = (bbox[0] + bbox[2]) // 2
        cy = bbox[1] + 20
        cy = max(cy, 18)  # keep inside image
        r = 16

        # White outline for contrast, colored fill
        draw.ellipse([cx - r - 2, cy - r - 2, cx + r + 2, cy + r + 2], fill="white")
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
        draw.text((cx - 5, cy - 7), label, fill="white")

    return img


def draw_pair_markers(image_path, bbox_a, bbox_b):
    """Draw A/B markers on image. Returns annotated PIL Image."""
    return draw_scene_markers(image_path, [(bbox_a, RED, "A"), (bbox_b, BLUE, "B")])


def image_to_base64(img, format="JPEG", quality=85):
    """Convert PIL Image to base64 string for API calls."""
    buffer = BytesIO()
    img.save(buffer, format=format, quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def prepare_pair_image(pair):
    """Prepare an annotated image for a pair. Returns base64 string."""
    markers = [(pair["bbox_a"], RED, "A"), (pair["bbox_b"], BLUE, "B")]
    img = draw_scene_markers(pair["image_path"], markers)
    return image_to_base64(img)


if __name__ == "__main__":
    from data_loader import build_index, build_pair_list

    index, test_ids = build_index()
    pairs = build_pair_list(index, test_ids)

    # Test with first pair
    pair = pairs[0]
    img = draw_pair_markers(pair["image_path"], pair["bbox_a"], pair["bbox_b"])
    out_path = Path(__file__).parent.parent / "data" / "test_annotated.jpg"
    img.save(out_path)
    print(f"Saved test image to {out_path} ({img.size[0]}x{img.size[1]})")

    b64 = image_to_base64(img)
    print(f"Base64 length: {len(b64)} chars")
