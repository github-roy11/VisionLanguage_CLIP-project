import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import open_clip

from parrot_sys_dataset import SysTextDataset


# (model_name, pretrained_arg, display_name)
MODEL_CONFIGS = [
    ("ViT-B-32", "openai", "openai"),
    ("ViT-B-32", "laion2b_s34b_b79k", "laion2b_s34b_b79k"),
    ("ViT-L-14", "openai", "openai"),
    ("ViT-L-14", "laion2b_s32b_b82k", "laion2b_s32b_b82k"),
    # Parrot debiased CLIP (ViT-B/32) from Hugging Face space
    ("ViT-B-32", "./debiased_openclip.pt", "parrot_debiased"),
]


def get_args():
    parser = argparse.ArgumentParser(
        description="Compare multiple CLIP/OpenCLIP (and Parrot) models on synthetic text-image alignment."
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
             "If not set, SysTextDataset will auto-select (prefers 'Unnamed: 0').",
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


def _load_parrot_checkpoint_into_model(model_name: str, ckpt_path: Path, device: torch.device):
    """
    Create a ViT-B-32 CLIP model with no pretrained weights, then load the
    Parrot debiased checkpoint into it using torch.load(weights_only=False).
    """
    print(f"[Parrot] Creating base model {model_name} with pretrained=None")
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name,
        pretrained=None,
    )

    print(f"[Parrot] Loading checkpoint (unsafe pickle) from {ckpt_path}")
    # We explicitly *don't* use weights_only=True here, as suggested by the PyTorch error.
    state = torch.load(ckpt_path, map_location="cpu")  # default: weights_only=False

    if not isinstance(state, dict):
        raise RuntimeError(f"[Parrot] Unexpected checkpoint type: {type(state)}")

    # Try common patterns for wrapping the actual state dict
    candidate_keys = ["state_dict", "model", "model_state_dict", "module", "net"]
    sd = None
    for k in candidate_keys:
        if k in state and isinstance(state[k], dict):
            sd = state[k]
            print(f"[Parrot] Using nested state dict under key '{k}'")
            break

    if sd is None:
        # Fallback: assume the top-level dict is already the state_dict
        sd = state
        print("[Parrot] Using top-level dict as state_dict")

    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[Parrot] Loaded state_dict with {len(missing)} missing and {len(unexpected)} unexpected keys")

    model.to(device)
    model.eval()
    return model, preprocess


def load_model_and_preprocess(model_name: str, pretrained_arg: str, device: torch.device):
    """
    Wrapper around open_clip.create_model_and_transforms.

    - If `pretrained_arg` is a local file path, we treat it as a Parrot-style checkpoint
      and load it manually into an uninitialized model.
    - Otherwise, we assume it's a standard OpenCLIP tag
      (e.g., 'openai', 'laion2b_s34b_b79k').
    """
    ckpt_path = Path(pretrained_arg)
    if ckpt_path.is_file():
        print(f"[load_model] Detected local checkpoint for {model_name}: {ckpt_path}")
        return _load_parrot_checkpoint_into_model(model_name, ckpt_path, device)
    else:
        print(f"[load_model] Loading {model_name} with pretrained tag: {pretrained_arg}")
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained_arg,
        )
        model.to(device)
        model.eval()
        return model, preprocess


def evaluate_model(
    model_name: str,
    pretrained_arg: str,
    display_name: str,
    text_csv: Path,
    font_path: Path,
    image_size: int,
    text_column: str | None,
    max_items: int,
    batch_size: int,
    device: torch.device,
    num_workers: int,
):
    print(f"\n=== Evaluating {model_name} ({display_name}) ===")

    try:
        model, preprocess = load_model_and_preprocess(model_name, pretrained_arg, device)
    except Exception as e:
        print(f"[SKIP] Failed to load {model_name} ({display_name}): {e}")
        return None

    tokenizer = open_clip.get_tokenizer(model_name)

    dataset = SysTextDataset(
        text_csv=str(text_csv),
        font_path=str(font_path),
        image_size=image_size,
        text_column=text_column,
        max_samples=max_items,
        transform=preprocess,
    )

    print(f"[{model_name} ({display_name})] Dataset size: {len(dataset)}")

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    all_sims = []

    with torch.no_grad():
        for images, texts in tqdm(
            dataloader,
            desc=f"Benchmarking {model_name} ({display_name})"
        ):
            images = images.to(device)
            tokens = tokenizer(list(texts)).to(device)

            image_features = model.encode_image(images)
            image_features = F.normalize(image_features, dim=-1)

            text_features = model.encode_text(tokens)
            text_features = F.normalize(text_features, dim=-1)

            sims = (image_features * text_features).sum(dim=-1)
            all_sims.append(sims.cpu())

    if len(all_sims) == 0:
        print(f"[WARN] No similarity scores computed for {model_name} ({display_name}).")
        return None

    all_sims = torch.cat(all_sims, dim=0)
    mean_sim = all_sims.mean().item()
    std_sim = all_sims.std().item()
    n = len(all_sims)

    print(
        f"[{model_name} ({display_name})] "
        f"Mean cosine similarity: {mean_sim:.4f}, Std: {std_sim:.4f}, N={n}"
    )

    return {
        "model": model_name,
        "pretrained": display_name,
        "mean": mean_sim,
        "std": std_sim,
        "n": n,
    }


def main():
    args = get_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA requested but not available, falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(f"Using device: {device}")

    text_csv_path = Path(args.text_csv)
    if not text_csv_path.is_file():
        raise FileNotFoundError(f"text_csv file not found: {text_csv_path}")

    font_path = Path(args.font_path)
    if not font_path.is_file():
        raise FileNotFoundError(f"Font file not found: {font_path}")

    results = []

    for model_name, pretrained_arg, display_name in MODEL_CONFIGS:
        res = evaluate_model(
            model_name=model_name,
            pretrained_arg=pretrained_arg,
            display_name=display_name,
            text_csv=text_csv_path,
            font_path=font_path,
            image_size=args.image_size,
            text_column=args.text_column,
            max_items=args.max_items,
            batch_size=args.batch_size,
            device=device,
            num_workers=args.num_workers,
        )
        if res is not None:
            results.append(res)

    if not results:
        print("No successful runs — check model names / pretrained tags / paths.")
        return

    print("\n================ Summary: Synthetic Text-Image Alignment ================")
    header = f"{'Model':<12} {'Pretrained':<18} {'Mean':>8} {'Std':>8} {'N':>8}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['model']:<12} {r['pretrained']:<18} "
            f"{r['mean']:>8.4f} {r['std']:>8.4f} {r['n']:>8d}"
        )


if __name__ == "__main__":
    main()