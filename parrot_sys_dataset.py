import os
from pathlib import Path
from typing import Optional

import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import Dataset


class SysTextDataset(Dataset):
    """
    Synthetic text-image dataset that renders text from a CSV file onto 224x224 images.

    Each sample is:
        (image_tensor, text_string)

    The actual tensor conversion is done via a transform (e.g., CLIP preprocess)
    passed into the constructor.
    """

    def __init__(
        self,
        text_csv: str,
        font_path: str = "Arial.ttf",
        image_size: int = 224,
        text_column: Optional[str] = None,
        max_samples: Optional[int] = None,
        transform=None,
    ):
        """
        Args:
            text_csv: Path to CSV containing a text column (e.g., N-gram list).
            font_path: Path to a TTF font file (Arial.ttf is in the repo).
            image_size: Side length of the square image.
            text_column: Name of the column containing text.
                         If None, the first non-'Unnamed' column is used,
                         or 'Unnamed: 0' if present (for your laion_1gram file).
            max_samples: Optional maximum number of rows to keep (for quick tests).
            transform: A torchvision-style transform (e.g., CLIP preprocess)
                       that takes a PIL image and returns a tensor.
        """
        csv_path = Path(text_csv)
        if not csv_path.is_file():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        self.df = pd.read_csv(csv_path)
        print(f"[SysTextDataset] Loaded CSV {csv_path} with shape {self.df.shape}")
        print(f"[SysTextDataset] Columns: {self.df.columns.tolist()}")

        # Decide which column to use for text
        if text_column is not None:
            if text_column not in self.df.columns:
                raise ValueError(
                    f"Requested text_column='{text_column}' not found in CSV columns: "
                    f"{self.df.columns.tolist()}"
                )
            col = text_column
        else:
            # Special-case your laion_1gram-style files
            if "Unnamed: 0" in self.df.columns:
                col = "Unnamed: 0"
            else:
                # Fallback heuristic: first non-'Unnamed' column, else first column
                cols = [c for c in self.df.columns if not c.lower().startswith("unnamed")]
                if len(cols) == 0:
                    cols = list(self.df.columns)
                col = cols[0]

        print(f"[SysTextDataset] Using column '{col}' as text column")

        texts = self.df[col].astype(str).fillna("").tolist()

        if max_samples is not None and max_samples > 0:
            texts = texts[:max_samples]
            print(f"[SysTextDataset] Truncated to max_samples={max_samples}")

        self.texts = texts
        self.image_size = image_size
        self.transform = transform

        font_path = Path(font_path)
        if not font_path.is_file():
            raise FileNotFoundError(
                f"Font file not found at {font_path}. "
                f"Make sure Arial.ttf is in the project root or update font_path."
            )

        self.font = ImageFont.truetype(str(font_path), size=32)

        print(f"[SysTextDataset] Final number of text entries: {len(self.texts)}")
        if len(self.texts) == 0:
            raise RuntimeError(
                "[SysTextDataset] No text entries loaded. "
                "Check your CSV and text_column configuration."
            )

    def __len__(self):
        return len(self.texts)

    def _get_text_size(self, draw: ImageDraw.ImageDraw, text: str):
        """
        Get width/height of the text in a Pillow-version-safe way.
        Newer Pillow has draw.textbbox; older has font.getsize.
        """
        try:
            # Pillow >= 8.0.0
            bbox = draw.textbbox((0, 0), text, font=self.font)
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
        except AttributeError:
            # Fallback for older Pillow
            w, h = self.font.getsize(text)
        return w, h

    def __getitem__(self, idx):
        text = self.texts[idx]

        # Create blank white image and draw black text in the center
        img = Image.new("RGB", (self.image_size, self.image_size), color="white")
        draw = ImageDraw.Draw(img)

        # Get text size and center it (Pillow-version-safe)
        w, h = self._get_text_size(draw, text)
        x = (self.image_size - w) // 2
        y = (self.image_size - h) // 2
        draw.text((x, y), text, font=self.font, fill="black")

        if self.transform is not None:
            img = self.transform(img)

        return img, text