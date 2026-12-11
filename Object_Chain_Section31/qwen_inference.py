"""Local Qwen2.5-VL backend used for object prompts and ORC."""

MAX_NEW_TOKENS = 64


class QwenEvaluator:
    def __init__(self, model_path, device):
        import torch
        from transformers import AutoConfig, AutoProcessor, Qwen2_5_VLForConditionalGeneration

        if not (model_path / "config.json").is_file():
            raise FileNotFoundError(f"Point --model at the local Qwen2.5-VL-7B-Instruct weight directory: {model_path}")
        config = AutoConfig.from_pretrained(model_path, local_files_only=True)
        text_config = getattr(config, "text_config", config)
        if config.model_type != "qwen2_5_vl" or (text_config.hidden_size, text_config.num_hidden_layers) != (3584, 28):
            raise ValueError(f"Expected the Qwen2.5-VL-7B configuration, got {model_path}")
        self.torch = torch
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path, local_files_only=True, torch_dtype=torch.bfloat16, device_map={"": device},
        ).eval()

    def generate(self, prompt, image_path=None, *, max_new_tokens=MAX_NEW_TOKENS, return_metadata=False):
        from PIL import Image

        content = [{"type": "text", "text": prompt}]
        image = None
        if image_path is not None:
            content.insert(0, {"type": "image"})
            with Image.open(image_path) as source:
                image = source.convert("RGB")
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if image is None:
            inputs = self.processor.tokenizer([text], return_tensors="pt")
        else:
            inputs = self.processor(text=[text], images=[image], return_tensors="pt")
        inputs = inputs.to(self.device)
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
            )
        generated_ids = output[:, inputs.input_ids.shape[1]:]
        result = self.processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        if not result:
            raise ValueError("Qwen returned an empty response")
        if return_metadata:
            generated_tokens = generated_ids.shape[1]
            return {"text": result, "generated_tokens": generated_tokens,
                    "hit_token_limit": generated_tokens >= max_new_tokens}
        return result
