import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import open_clip

from parrot_sys_dataset import SysTextDataset


def get_args():
    parser = argparse.ArgumentParser(
        description="Synthetic text-image alignment benchmark for CLIP / Parrot-CLIP"
    )
    parser.add_argument(
        "--text_csv",
        type=str,
        required=True,
        help="Path to N-gram vocabulary CSV (e.g., LAION 1-gram list).",
    )
    parser.add_argument(
        "--font_path",
        type=str,
        default="Arial.ttf",
        help="Path to a TTF font (Arial.ttf is in the repo root).",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=224,
        help="Image resolution (square).",
    )
    parser.add_argument(
        "--text_column",
        type=str,
        default=None,
        help="Name of the CSV column containing text. "
             "If not set, the first non-'Unnamed' column is used.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="Batch size for DataLoader.",
    )
    parser.add_argument(
        "--max_items",
        type=int,
        default=5000,
        help="Maximum number of text entries to use (for quick tests).",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="ViT-B-32",
        help="CLIP / OpenCLIP model name (e.g., 'ViT-B-32').",
    )
    parser.add_argument(
        "--pretrained",
        type=str,
        default="openai",
        help="Pretrained weights tag for open_clip (e.g., 'openai', 'laion2b_s34b_b79k').",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run on: 'cuda' or 'cpu'.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="Number of DataLoader workers (1 is safest on shared systems).",
    )
    return parser.parse_args()


def main():
    args = get_args()

    # Choose device
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA requested but not available, falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(f"Using device: {device}")

    text_csv_path = Path(args.text_csv)
    if not text_csv_path.is_file():
        raise FileNotFoundError(f"text_csv file not found: {text_csv_path}")

    # --- Load CLIP / OpenCLIP model and preprocessing ---
    print(f"Loading OpenCLIP model: {args.model_name} ({args.pretrained})")
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model_name,
        pretrained=args.pretrained,
    )
    model.to(device)
    model.eval()

    tokenizer = open_clip.get_tokenizer(args.model_name)

    # --- Build dataset and dataloader ---
    dataset = SysTextDataset(
        text_csv=str(text_csv_path),
        font_path=args.font_path,
        image_size=args.image_size,
        text_column=args.text_column,
        max_samples=args.max_items,
        transform=preprocess,  # use CLIP's own preprocessing
    )

    print(f"[run_sys_benchmark] Dataset size: {len(dataset)}")

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    if len(dataset) == 0:
        raise RuntimeError(
            "[run_sys_benchmark] Dataset is empty after initialization. "
            "Check the CSV path and text_column settings."
        )

    all_sims = []

    with torch.no_grad():
        for images, texts in tqdm(dataloader, desc="Benchmarking"):
            # images: [B, 3, H, W], texts: list[str]
            images = images.to(device)

            # Encode images
            image_features = model.encode_image(images)
            image_features = F.normalize(image_features, dim=-1)

            # Encode texts
            tokens = tokenizer(list(texts)).to(device)
            text_features = model.encode_text(tokens)
            text_features = F.normalize(text_features, dim=-1)

            # Cosine similarity between matching image-text pairs
            sims = (image_features * text_features).sum(dim=-1)  # [B]
            all_sims.append(sims.cpu())

    if len(all_sims) == 0:
        raise RuntimeError(
            "[run_sys_benchmark] No batches were processed. "
            "Check that the dataset has elements and DataLoader is configured correctly."
        )

    all_sims = torch.cat(all_sims, dim=0)
    mean_sim = all_sims.mean().item()
    std_sim = all_sims.std().item()

    print("\n=== Synthetic Text-Image Alignment Results ===")
    print(f"Model: {args.model_name} ({args.pretrained})")
    print(f"Num samples: {len(all_sims)}")
    print(f"Mean cosine similarity: {mean_sim:.4f}")
    print(f"Std  cosine similarity: {std_sim:.4f}")


if __name__ == "__main__":
    main()