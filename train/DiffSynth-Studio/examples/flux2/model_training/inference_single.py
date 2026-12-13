import sys
import os
import argparse
import torch
import torch_npu
from torch_npu.contrib import transfer_to_npu
from accelerate import Accelerator
from tqdm import tqdm
from PIL import Image
import numpy as np
import importlib.util
import wandb
import datetime
import logging

from diffsynth_mmcolor.core import UnifiedColorDataset, HierarchicalHintGenerator
from diffsynth_mmcolor.pipelines.flux2_image import Flux2ImagePipeline, ModelConfig
from diffsynth_mmcolor.core import UnifiedColorDataset_inference
from diffsynth_mmcolor.diffusion import *

os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.npu.aclnn.allow_hf32 = False

def flux2_parser():
    parser = argparse.ArgumentParser(description="Flux2 Single Image Inference Script")
    
    parser.add_argument("--model_paths", type=str, default=None)
    parser.add_argument("--model_id_with_origin_paths", type=str, 
                        default="black-forest-labs/FLUX.2-klein-4B:text_encoder/*.safetensors,black-forest-labs/FLUX.2-klein-base-4B:transformer/*.safetensors,black-forest-labs/FLUX.2-klein-4B:vae/diffusion_pytorch_model.safetensors")
    parser.add_argument("--tokenizer_path", type=str, 
                        default="black-forest-labs/FLUX.2-klein-4B:tokenizer/")
    parser.add_argument("--trainable_models", type=str, default=None)
    
    parser.add_argument("--lora_base_model", type=str, default="dit")
    lora_target_modules ="to_q,to_k,to_v,to_out.0,add_q_proj,add_k_proj,add_v_proj,to_add_out,linear_in,linear_out,to_qkv_mlp_proj,single_transformer_blocks.0.attn.to_out,single_transformer_blocks.1.attn.to_out,single_transformer_blocks.2.attn.to_out,single_transformer_blocks.3.attn.to_out,single_transformer_blocks.4.attn.to_out,single_transformer_blocks.5.attn.to_out,single_transformer_blocks.6.attn.to_out,single_transformer_blocks.7.attn.to_out,single_transformer_blocks.8.attn.to_out,single_transformer_blocks.9.attn.to_out,single_transformer_blocks.10.attn.to_out,single_transformer_blocks.11.attn.to_out,single_transformer_blocks.12.attn.to_out,single_transformer_blocks.13.attn.to_out,single_transformer_blocks.14.attn.to_out,single_transformer_blocks.15.attn.to_out,single_transformer_blocks.16.attn.to_out,single_transformer_blocks.17.attn.to_out,single_transformer_blocks.18.attn.to_out,single_transformer_blocks.19.attn.to_out,single_transformer_blocks.20.attn.to_out,single_transformer_blocks.21.attn.to_out,single_transformer_blocks.22.attn.to_out,single_transformer_blocks.23.attn.to_out"

    parser.add_argument("--lora_target_modules", type=str, default=lora_target_modules)
    parser.add_argument("--lora_rank", type=int, default=256)
    parser.add_argument("--lora_checkpoint", type=str, default="lora_ckpt")
    
    parser.add_argument("--use_gradient_checkpointing", action="store_true")
    parser.add_argument("--use_gradient_checkpointing_offload", action="store_true")
    parser.add_argument("--fp8_models", type=str, default=None)
    parser.add_argument("--offload_models", type=str, default=None)
    parser.add_argument("--extra_inputs", type=str, default=None)
    
    parser.add_argument("--input_gray_path", type=str, required=True)
    parser.add_argument("--ref_image_path", type=str, default=None)
    parser.add_argument("--hint_path", type=str, default=None)
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--inference_output_path", type=str, default="output.png")
    parser.add_argument("--max_pixels", type=int, default=1024*1024)
    parser.add_argument("--num_inference_steps", type=int, default=30)

    return parser


class Flux2ImageInferenceModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None,
        tokenizer_path=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="", lora_rank=32, lora_checkpoint=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        device="cpu",
    ):
        super().__init__()
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, fp8_models=fp8_models, offload_models=offload_models, device=device)
        tokenizer_config = self.parse_path_or_model_id(tokenizer_path, default_value=ModelConfig(model_id="black-forest-labs/FLUX.2-dev", origin_file_pattern="tokenizer/"))
        
        self.pipe = Flux2ImagePipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=model_configs, tokenizer_config=tokenizer_config)
        
        if lora_checkpoint is not None:
            self.switch_pipe_to_training_mode(
                self.pipe, trainable_models,
                lora_base_model, lora_target_modules, lora_rank, lora_checkpoint,
                preset_lora_path=None, preset_lora_model=None,
                task="sft", 
            )
        
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []

def run_inference(args):
    accelerator = Accelerator()
    device = accelerator.device

    if accelerator.is_main_process:
        print(args)

    model_wrapper = Flux2ImageInferenceModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=args.tokenizer_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        device=device
    )
    
    unwrapped_model = accelerator.unwrap_model(model_wrapper)
    pipe = unwrapped_model.pipe

    img_gray = Image.open(args.input_gray_path).convert("RGB")
    w, h = img_gray.size
    
    scale = np.sqrt(args.max_pixels / (w * h))
    new_w = int(round(w * scale / 16)) * 16
    new_h = int(round(h * scale / 16)) * 16
    
    processed_gray = img_gray.resize((new_w, new_h), resample=Image.LANCZOS)
    
    processed_ref = None
    if args.ref_image_path:
        img_ref = Image.open(args.ref_image_path).convert("RGB")
        processed_ref = img_ref.resize((new_w, new_h), resample=Image.LANCZOS)

    processed_hint = None
    if args.hint_path:
        img_hint = Image.open(args.hint_path).convert("RGB")
        processed_hint = img_hint.resize((new_w, new_h), resample=Image.LANCZOS)

    edit_image = [processed_gray, processed_ref, processed_hint]

    with torch.no_grad():
        output = pipe(
            prompt=args.prompt,
            edit_image=edit_image,
            embedded_guidance=1.0, 
            cfg_scale=2.0,
            height=new_h,
            width=new_w,
            seed=2,
            edit_image_auto_resize=False,
            kv_cache=True,
            num_inference_steps=args.num_inference_steps
        )

    if accelerator.is_main_process:
        generated_image = output[0] if isinstance(output, list) else output
        save_dir = os.path.dirname(os.path.abspath(args.inference_output_path))
        if save_dir and not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)
        generated_image.save(args.inference_output_path)

if __name__ == "__main__":
    parser = flux2_parser()
    args = parser.parse_args()
    run_inference(args)