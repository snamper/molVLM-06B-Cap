import argparse

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


def resolve_device() -> str:
    """Select the best device among CUDA, MPS (macOS), and CPU."""

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(device: str) -> torch.dtype:
    """Pick a reasonable dtype per device."""

    if device == "cuda":
        return torch.bfloat16
    if device == "mps":
        return torch.float16
    return torch.float32


def run(model_id: str, image_path: str, prompt: str, max_new_tokens: int) -> str:
    """Load SmolVLM-0.6B-Cap and generate a caption for one image."""

    device = resolve_device()
    torch_dtype = resolve_dtype(device)

    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch_dtype,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

    image = Image.open(image_path).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, images=[image], return_tensors="pt")
    inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            repetition_penalty=1.05,
            no_repeat_ngram_size=3,
            use_cache=True,
        )

    generated_ids = outputs[0][inputs["input_ids"].shape[1] :]
    return processor.decode(generated_ids, skip_special_tokens=True).strip()


def main() -> None:
    """CLI entrypoint for quick local demo."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Jax-dan/SmolVLM-0.6B-Cap")
    parser.add_argument("--image", required=True)
    parser.add_argument("--prompt", default="请用中文描述这张图片，只输出中文。")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    print(run(args.model, args.image, args.prompt, args.max_new_tokens))


if __name__ == "__main__":
    main()
