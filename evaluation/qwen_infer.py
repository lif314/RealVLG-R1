"""Shared single-image and left-padded batch generation for Qwen2.5-VL."""

from collections import OrderedDict
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


class ImageFeatureCache:
    """Encode each image separately and reuse features for referring expressions.

    Qwen's SDPA vision path constructs a dense mask over all images in a batch.
    Independent image encoding avoids that quadratic cost. The cache is bound
    to one immutable model/processor and invalidates when an image file changes.
    """

    def __init__(self, encode, capacity=2):
        self.encode = encode
        self.capacity = capacity
        self.paths = []
        self.features = OrderedDict()

    def __call__(self, pixel_values, image_grid_thw):
        grids = image_grid_thw.tolist()
        if len(grids) != len(self.paths):
            raise ValueError("Expected exactly one image per inference request")
        patches = pixel_values.split([int(t * h * w) for t, h, w in grids])
        result = []
        for index, (path, grid, pixels) in enumerate(zip(self.paths, grids, patches, strict=True)):
            path = Path(path).resolve()
            stat = path.stat()
            key = (str(path), stat.st_size, stat.st_mtime_ns, tuple(grid))
            if key not in self.features:
                encoded = self.encode(pixels, image_grid_thw[index : index + 1])
                if len(encoded) != 1:
                    raise ValueError("Expected one image feature tensor")
                self.features[key] = encoded[0]
                if len(self.features) > self.capacity:
                    self.features.popitem(last=False)
            self.features.move_to_end(key)
            result.append(self.features[key])
        return tuple(result)


class Qwen2_5VL_Infer:
    def __init__(self, model_path, device=None, max_new_tokens=512, vision_cache=False):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_new_tokens = max_new_tokens
        dtype = torch.float32
        if self.device.startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=dtype,
            attn_implementation="sdpa",
            device_map={"": self.device},
        ).eval()
        self.processor = AutoProcessor.from_pretrained(model_path, use_fast=True)
        self.processor.tokenizer.padding_side = "left"
        self.image_cache = None
        if vision_cache:
            self.image_cache = ImageFeatureCache(self.model.model.get_image_features)
            self.model.model.get_image_features = self.image_cache

    @torch.inference_mode()
    def batch(self, requests):
        texts, images = [], []
        for path, prompt in requests:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            texts.append(self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        inputs = self.processor(text=texts, images=images, padding=True, return_tensors="pt").to(self.device)
        if self.image_cache is not None:
            self.image_cache.paths = [path for path, _ in requests]
        ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=self.processor.tokenizer.pad_token_id,
        )
        return self.processor.batch_decode(
            ids[:, inputs.input_ids.shape[1] :],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

    def infer(self, image_path, prompt):
        return self.batch([(image_path, prompt)])[0]
