"""QLoRA initialization and response-only labels for extraction training."""

import json

from .contextual import EXTRACTION_PROMPT, parse_mentions


def extraction_example(tokenizer, text, mentions, max_length=1536, rule_candidates=None):
    answer = json.dumps(mentions, ensure_ascii=False, separators=(",", ":"))
    parse_mentions(text, answer)
    payload = {"text": text}
    if rule_candidates is not None:
        payload["rule_candidates"] = rule_candidates
    prompt = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": EXTRACTION_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        tokenize=True, add_generation_prompt=True, enable_thinking=False,
    )
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("The tokenizer requires an end-of-sequence token")
    target = tokenizer.encode(answer, add_special_tokens=False) + [eos]
    if len(prompt) + len(target) > max_length:
        raise ValueError("The complete extraction example exceeds the sequence budget")
    return {
        "input_ids": prompt + target,
        "attention_mask": [1] * (len(prompt) + len(target)),
        "labels": [-100] * len(prompt) + target,
    }


def load_qlora(model_directory, use_gradient_checkpointing=False, *, rank=8):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this QLoRA configuration")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(model_directory),
        quantization_config=config,
        dtype=dtype,
        device_map={"": 0},
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
    )
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=use_gradient_checkpointing
    )
    model.config.use_cache = False
    return get_peft_model(
        model,
        LoraConfig(
            r=rank,
            lora_alpha=rank * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
