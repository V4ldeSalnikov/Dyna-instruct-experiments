"""Merge a PEFT adapter for ordinary Transformers/vLLM evaluation."""
import argparse

from peft import PeftConfig, PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter")
    parser.add_argument("output")
    args = parser.parse_args()
    base = PeftConfig.from_pretrained(args.adapter).base_model_name_or_path
    model = AutoModelForImageTextToText.from_pretrained(base, dtype="bfloat16", device_map="cpu")
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload(safe_merge=True)
    model.save_pretrained(args.output)
    AutoProcessor.from_pretrained(base).save_pretrained(args.output)
