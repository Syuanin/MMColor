import torch, math, torchvision
from PIL import Image
from typing import Union
from tqdm import tqdm
from einops import rearrange
import numpy as np
from typing import Union, List, Optional, Tuple
from qwen_vl_utils import process_vision_info

from ..core.device.npu_compatible_device import get_device_type
from ..diffusion import FlowMatchScheduler
from ..core import ModelConfig, gradient_checkpoint_forward
from ..diffusion.base_pipeline import BasePipeline, PipelineUnit, ControlNetInput

from transformers import AutoProcessor, AutoTokenizer
from ..models.flux2_text_encoder import Flux2TextEncoder
from ..models.flux2_dit import Flux2DiT
from ..models.flux2_vae import Flux2VAE
from ..models.z_image_text_encoder import ZImageTextEncoder
from ..models.flux2_LAP import UniFusionIdentityAdapter
import torch
import torch.nn as nn

import torch
import torch.nn as nn




def create_flux_kv_mask(seq_lens, device, dtype):
    """
    seq_lens: [Text, Noise, Gray, Ref, Hint]
    """
    total_len = sum(seq_lens)
    mask = torch.zeros((total_len, total_len), device=device, dtype=dtype)
    
    bounds = torch.cumsum(torch.tensor([0] + seq_lens), dim=0).tolist()
    
    s_ref, e_ref = bounds[3], bounds[4]
    s_hint, e_hint = bounds[4], bounds[5]

    neg_inf = float("-inf")
    mask[s_ref:e_ref, :] = neg_inf
    mask[s_ref:e_ref, s_ref:e_ref] = 0

    # 2. Hint Self-Attention
    mask[s_hint:e_hint, :] = neg_inf
    mask[s_hint:e_hint, s_hint:e_hint] = 0

    return mask.unsqueeze(0).unsqueeze(0)

class Flux2ImagePipeline(BasePipeline):

    def __init__(self, device=get_device_type(), torch_dtype=torch.bfloat16):
        super().__init__(
            device=device, torch_dtype=torch_dtype,
            height_division_factor=16, width_division_factor=16,
        )
        self.scheduler = FlowMatchScheduler("FLUX.2")
        self.scheduler_inference = FlowMatchScheduler("FLUX.2")
        self.text_encoder: Flux2TextEncoder = None
        self.text_encoder_qwen3: ZImageTextEncoder = None
        self.dit: Flux2DiT = None
        self.vae: Flux2VAE = None
        self.tokenizer: AutoProcessor = None
        self.in_iteration_models = ("dit",)
        self.adapter = UniFusionIdentityAdapter(qwen_dim=2560, num_layers=6, flux_dim=2560*3)
        self.units = [
            Flux2Unit_ShapeChecker(),
            Flux2Unit_NoiseInitializer(),
            Flux2Unit_InputImageEmbedder(),
            Flux2Unit_EditImageEmbedder(),
            Flux2Unit_Qwen3VLPromptEmbedder(),
            Flux2Unit_ImageIDs(),
        ]
        self.model_fn = model_fn_flux2_KVCache
    
    
    @staticmethod
    def from_pretrained(
        torch_dtype: torch.dtype = torch.bfloat16,
        device: Union[str, torch.device] = get_device_type(),
        model_configs: list[ModelConfig] = [],
        tokenizer_config: ModelConfig = ModelConfig(model_id="black-forest-labs/FLUX.2-dev", origin_file_pattern="tokenizer/"),
        vram_limit: float = None,
    ):
        # Initialize pipeline
        pipe = Flux2ImagePipeline(device=device, torch_dtype=torch_dtype)
        model_pool = pipe.download_and_load_models(model_configs, vram_limit)
        
        # Fetch models
        pipe.text_encoder = model_pool.fetch_model("flux2_text_encoder")
        pipe.text_encoder_qwen3 = model_pool.fetch_model("z_image_text_encoder")
        pipe.dit = model_pool.fetch_model("flux2_dit")
        pipe.vae = model_pool.fetch_model("flux2_vae")
        if tokenizer_config is not None:
            tokenizer_config.download_if_necessary()
            pipe.tokenizer = AutoTokenizer.from_pretrained(tokenizer_config.path)
        
        # VRAM Management
        pipe.vram_management_enabled = pipe.check_vram_management_state()
        return pipe
    
    
    @torch.no_grad()
    def __call__(
        self,
        # Prompt
        prompt: str,
        negative_prompt: str = "",
        cfg_scale: float = 1.0,
        embedded_guidance: float = 4.0,
        # Image
        input_image: Image.Image = None,
        denoising_strength: float = 1.0,
        # Edit
        edit_image: Union[Image.Image, List[Image.Image]] = None,
        edit_image_auto_resize: bool = True,
        # Shape
        height: int = 1024,
        width: int = 1024,
        # Randomness
        seed: int = None,
        rand_device: str = "cpu",
        # Steps
        num_inference_steps: int = 50,
        # Progress bar
        progress_bar_cmd = tqdm,
        kv_cache: bool = False,
    ):
        self.scheduler_inference.set_timesteps(num_inference_steps, denoising_strength=denoising_strength, dynamic_shift_len=height//16*width//16)
        if edit_image is None:
            edit_image = [None, None, None]
        elif isinstance(edit_image, Image.Image):
            edit_image = [edit_image, None, None]
        elif isinstance(edit_image, list):
            if len(edit_image) < 3:
                edit_image = edit_image + [None] * (3 - len(edit_image))
            edit_image = edit_image[:3]
        # Parameters
        inputs_posi = {
            "prompt": prompt,
        }
        inputs_nega = {
            "negative_prompt": negative_prompt,
        }
        inputs_shared = {
            "cfg_scale": cfg_scale, "embedded_guidance": embedded_guidance,
            "input_image": input_image, "denoising_strength": denoising_strength,
            "edit_image": edit_image, "edit_image_auto_resize": edit_image_auto_resize,
            "height": height, "width": width,
            "seed": seed, "rand_device": rand_device,
            "num_inference_steps": num_inference_steps,
        }
        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)

        # Denoise
        self.load_models_to_device(self.in_iteration_models)
        models = {name: getattr(self, name) for name in self.in_iteration_models}
        has_edit = inputs_shared.get("edit_latents") is not None
        use_kv = kv_cache

        # if use_kv:
        num_blocks = len(self.dit.transformer_blocks) + len(self.dit.single_transformer_blocks)
        cache_storage = [[[], []] for _ in range(num_blocks)]
        len_text = inputs_posi["prompt_embeds"].shape[1]
        len_noise = inputs_shared["latents"].shape[1]
        raw_edit_lens = inputs_shared.get("edit_seq_lens", [])
        full_edit_lens = raw_edit_lens + [0] * (3 - len(raw_edit_lens))
        len_gray, len_ref, len_hint = full_edit_lens[0], full_edit_lens[1], full_edit_lens[2]
        seq_lens = [len_text, len_noise, len_gray, len_ref, len_hint]
        full_edit_latents = inputs_shared.get("edit_latents") # [Gray, Ref, Hint] concatenated
        full_edit_ids = inputs_shared.get("edit_image_ids")
        if full_edit_latents is not None:
            gray_latents = full_edit_latents[:, :len_gray] if len_gray > 0 else None
            gray_ids = full_edit_ids[:, :len_gray] if len_gray > 0 else None
        else:
            gray_latents = None
            gray_ids = None
        for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler_inference.timesteps)):
            if use_kv:
                if progress_id == 0:
                    cache_mode = "write"
                    current_edit_latents = full_edit_latents
                    current_edit_ids = full_edit_ids
                    attn_mask = create_flux_kv_mask(seq_lens, self.device, self.torch_dtype)
                else:
                    cache_mode = "read"
                    current_edit_latents = gray_latents
                    current_edit_ids = gray_ids
                    attn_mask = None
            else:
                cache_mode = "off"
                current_edit_latents = inputs_shared.get("edit_latents")
                current_edit_ids = inputs_shared.get("edit_image_ids")
                attn_mask = create_flux_kv_mask(seq_lens, self.device, self.torch_dtype)
            iter_inputs_shared = inputs_shared.copy()
            iter_inputs_shared["edit_latents"] = current_edit_latents
            iter_inputs_shared["edit_image_ids"] = current_edit_ids

            timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
            # if use_kv:
            noise_pred = self.cfg_guided_model_fn(
                self.model_fn, cfg_scale,
                iter_inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, progress_id=progress_id,
                cache_mode=cache_mode,
                cache_storage=cache_storage,
                seq_lens=seq_lens, # always pass the full sequence length definition
                attention_mask=attn_mask
            )
        
            inputs_shared["latents"] = self.step(self.scheduler_inference, progress_id=progress_id, noise_pred=noise_pred, **inputs_shared)
        
        self.load_models_to_device(['vae'])
        latents = rearrange(inputs_shared["latents"], "B (H W) C -> B C H W", H=inputs_shared["height"]//16, W=inputs_shared["width"]//16)
        image = self.vae.decode(latents)
        image = self.vae_output_to_image(image)
        if use_kv:
            del cache_storage
            torch.cuda.empty_cache() # 强制释放显存碎块
        self.load_models_to_device([])

        return image


class Flux2Unit_ShapeChecker(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("height", "width"),
            output_params=("height", "width"),
        )

    def process(self, pipe: Flux2ImagePipeline, height, width):
        height, width = pipe.check_resize_height_width(height, width)
        return {"height": height, "width": width}




class Flux2Unit_Qwen3PromptEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            seperate_cfg=True,
            input_params_posi={"prompt": "prompt"},
            input_params_nega={"prompt": "negative_prompt"},
            output_params=("prompt_emb", "prompt_emb_mask"),
            onload_model_names=("text_encoder_qwen3",)
        )
        self.hidden_states_layers = (9, 18, 27)  # Qwen3 layers

    def get_qwen3_prompt_embeds(
        self,
        text_encoder: ZImageTextEncoder,
        tokenizer: AutoTokenizer,
        prompt: Union[str, List[str]],
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
        max_sequence_length: int = 512,
    ):
        dtype = text_encoder.dtype if dtype is None else dtype
        device = text_encoder.device if device is None else device

        prompt = [prompt] if isinstance(prompt, str) else prompt

        all_input_ids = []
        all_attention_masks = []

        for single_prompt in prompt:
            messages = [{"role": "user", "content": single_prompt}]
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inputs = tokenizer(
                text,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=max_sequence_length,
            )

            all_input_ids.append(inputs["input_ids"])
            all_attention_masks.append(inputs["attention_mask"])

        input_ids = torch.cat(all_input_ids, dim=0).to(device)
        attention_mask = torch.cat(all_attention_masks, dim=0).to(device)

        # Forward pass through the model
        with torch.inference_mode():
            output = text_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )

        # Only use outputs from intermediate layers and stack them
        #[1,3,512,2560]
        out = torch.stack([output.hidden_states[k] for k in self.hidden_states_layers], dim=1)
        out = out.to(dtype=dtype, device=device)
        batch_size, num_channels, seq_len, hidden_dim = out.shape
        prompt_embeds = out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, num_channels * hidden_dim)
        #[1,512,2560*3]
        return prompt_embeds

    def prepare_text_ids(
        self,
        x: torch.Tensor,  # (B, L, D) or (L, D)
        t_coord: Optional[torch.Tensor] = None,
    ):
        B, L, _ = x.shape
        out_ids = []

        for i in range(B):
            t = torch.arange(1) if t_coord is None else t_coord[i]
            h = torch.arange(1)
            w = torch.arange(1)
            l = torch.arange(L)

            coords = torch.cartesian_prod(t, h, w, l)
            out_ids.append(coords)
        #[512,4]
        return torch.stack(out_ids)

    def encode_prompt(
        self,
        text_encoder: ZImageTextEncoder,
        tokenizer: AutoTokenizer,
        prompt: Union[str, List[str]],
        dtype = None,
        device: Optional[torch.device] = None,
        num_images_per_prompt: int = 1,
        prompt_embeds: Optional[torch.Tensor] = None,
        max_sequence_length: int = 512,
    ):
        prompt = [prompt] if isinstance(prompt, str) else prompt

        if prompt_embeds is None:
            prompt_embeds = self.get_qwen3_prompt_embeds(
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                prompt=prompt,
                dtype=dtype,
                device=device,
                max_sequence_length=max_sequence_length,
            )

        batch_size, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)

        text_ids = self.prepare_text_ids(prompt_embeds)
        text_ids = text_ids.to(device)
        return prompt_embeds, text_ids

    def process(self, pipe: Flux2ImagePipeline, prompt):
        # Check if Qwen3 text encoder is available
        if pipe.text_encoder_qwen3 is None:
            return {}
        
        pipe.load_models_to_device(self.onload_model_names)
        prompt_embeds, text_ids = self.encode_prompt(
            pipe.text_encoder_qwen3, pipe.tokenizer, prompt,
            dtype=pipe.torch_dtype, device=pipe.device,
        )
        return {"prompt_embeds": prompt_embeds, "text_ids": text_ids}


class Flux2Unit_NoiseInitializer(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("height", "width", "seed", "rand_device"),
            output_params=("noise",),
        )

    def process(self, pipe: Flux2ImagePipeline, height, width, seed, rand_device):
        noise = pipe.generate_noise((1, 128, height//16, width//16), seed=seed, rand_device=rand_device, rand_torch_dtype=pipe.torch_dtype)
        noise = noise.reshape(1, 128, height//16 * width//16).permute(0, 2, 1)
        return {"noise": noise}


class Flux2Unit_InputImageEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("input_image", "noise"),
            output_params=("latents", "input_latents"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: Flux2ImagePipeline, input_image, noise):
        if input_image is None:
            return {"latents": noise, "input_latents": None}
        pipe.load_models_to_device(['vae'])
        image = pipe.preprocess_image(input_image)
        input_latents = pipe.vae.encode(image)
        input_latents = rearrange(input_latents, "B C H W -> B (H W) C")
        if pipe.scheduler.training:
            return {"latents": noise, "input_latents": input_latents}
        else:
            latents = pipe.scheduler.add_noise(input_latents, noise, timestep=pipe.scheduler.timesteps[0])
            return {"latents": latents, "input_latents": input_latents}


class Flux2Unit_EditImageEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("edit_image", "edit_image_auto_resize"),
            output_params=("edit_latents", "edit_image_ids"),
            onload_model_names=("vae",)
        )

    def calculate_dimensions(self, target_area, ratio):
        import math
        width = math.sqrt(target_area * ratio)
        height = width / ratio
        width = round(width / 32) * 32
        height = round(height / 32) * 32
        return width, height
    
    def crop_and_resize(self, image, target_height, target_width):
        width, height = image.size
        scale = max(target_width / width, target_height / height)
        image = torchvision.transforms.functional.resize(
            image,
            (round(height*scale), round(width*scale)),
            interpolation=torchvision.transforms.InterpolationMode.BILINEAR
        )
        image = torchvision.transforms.functional.center_crop(image, (target_height, target_width))
        return image

    def edit_image_auto_resize(self, edit_image):
        calculated_width, calculated_height = self.calculate_dimensions(512*512, edit_image.size[0] / edit_image.size[1])
        return self.crop_and_resize(edit_image, calculated_height, calculated_width)
    
    def process_image_ids(self, image_latents, indices=None, scale=10):
        if indices is None:
            indices = range(len(image_latents))

        t_coords = [scale + scale * i for i in indices]
        
        t_coords = [torch.tensor(t).view(-1) for t in t_coords]

        image_latent_ids = []
        for x, t in zip(image_latents, t_coords):
            x = x.squeeze(0)
            _, height, width = x.shape

            x_ids = torch.cartesian_prod(t, torch.arange(height), torch.arange(width), torch.arange(1))
            image_latent_ids.append(x_ids)

        if not image_latent_ids:
            return None 

        image_latent_ids = torch.cat(image_latent_ids, dim=0)
        image_latent_ids = image_latent_ids.unsqueeze(0)

        return image_latent_ids

    def process(self, pipe: Flux2ImagePipeline, edit_image, edit_image_auto_resize):
        if edit_image is None:
            return {}
        
        pipe.load_models_to_device(self.onload_model_names)
        if isinstance(edit_image, Image.Image):
            edit_image = [edit_image]
        
        resized_edit_image = []
        edit_latents = []
        edit_seq_lens = []
        valid_indices = [] 

        for i, image in enumerate(edit_image):
            if image is None:
                edit_seq_lens.append(0)
                continue
            valid_indices.append(i)

            if edit_image_auto_resize is None or edit_image_auto_resize:
                image = self.edit_image_auto_resize(image)
            resized_edit_image.append(image)
            
            image = pipe.preprocess_image(image)
            latents = pipe.vae.encode(image)
            edit_latents.append(latents)
            seq_len = latents.shape[2] * latents.shape[3] 
            edit_seq_lens.append(seq_len) # 记录长度
        

        if not edit_latents:
            return {"edit_latents": None, "edit_image_ids": None, "edit_seq_lens": edit_seq_lens}

        edit_image_ids = self.process_image_ids(edit_latents, indices=valid_indices).to(pipe.device)
        
        edit_latents = torch.concat([rearrange(latents, "B C H W -> B (H W) C") for latents in edit_latents], dim=1)
        
        return {"edit_latents": edit_latents, "edit_image_ids": edit_image_ids,"edit_seq_lens": edit_seq_lens}


class Flux2Unit_ImageIDs(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("height", "width"),
            output_params=("image_ids",),
        )

    def prepare_latent_ids(self, height, width):
        t = torch.arange(1)  # [0] - time dimension
        h = torch.arange(height)
        w = torch.arange(width)
        l = torch.arange(1)  # [0] - layer dimension

        # Create position IDs: (H*W, 4)
        latent_ids = torch.cartesian_prod(t, h, w, l)

        # Expand to batch: (B, H*W, 4)
        latent_ids = latent_ids.unsqueeze(0).expand(1, -1, -1)

        return latent_ids

    def process(self, pipe: Flux2ImagePipeline, height, width):
        image_ids = self.prepare_latent_ids(height // 16, width // 16).to(pipe.device)
        return {"image_ids": image_ids}


class Flux2Unit_Qwen3VLPromptEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            seperate_cfg=True,
            input_params_posi={"prompt": "prompt"},
            input_params_nega={"prompt": "negative_prompt"},
            input_params=("edit_image",), 
            # ----------------
            
            output_params=("prompt_embeds", "text_ids"),
            onload_model_names=("text_encoder_qwen3",)
        )
        self.max_sequence_length = 512
        self.target_layers = (9,13,18,23,27,29)

    def prepare_text_ids(self, x: torch.Tensor, device: torch.device):
        B, L, _ = x.shape
        out_ids = []
        for i in range(B):
            t = torch.arange(1)
            h = torch.arange(1)
            w = torch.arange(1)
            l = torch.arange(L)
            coords = torch.cartesian_prod(t, h, w, l)
            out_ids.append(coords)
        return torch.stack(out_ids).to(device)

    def process(
        self, 
        pipe, 
        prompt: Union[str, List[str], None], 
        edit_image: list, 
        mode: Literal["train", "inference_direct", "inference_reencode"] = "inference_direct",
        prefix_text: str = ""
    ):
        if pipe.text_encoder_qwen3 is None:
            return {}
        
        pipe.load_models_to_device(self.onload_model_names)
        processor = pipe.processor
        qwen_model = pipe.text_encoder_qwen3

        prompts = [prompt] if isinstance(prompt, str) else (prompt if prompt else [None])
        
        has_gray = len(edit_image) > 0 and edit_image[0] is not None
        has_exemplar = len(edit_image) > 1 and edit_image[1] is not None
        has_hint = len(edit_image) > 2 and edit_image[2] is not None

        gray_img = edit_image[0] if has_gray else None
        exemplar_img = edit_image[1] if has_exemplar else None
        hint_img = edit_image[2] if has_hint else None

        all_prompt_embeds = []

        for single_prompt in prompts:
            content_list = []
            
           
            system_prompt = "" 
            instruction_text = ""

            if not has_hint and not has_exemplar:
                if gray_img: content_list.append({"type": "image", "image": gray_img})
            elif not has_hint and has_exemplar:
                if gray_img: content_list.append({"type": "image", "image": gray_img})
                content_list.append({"type": "image", "image": exemplar_img})
            elif has_hint and has_exemplar:
                content_list.append({"type": "image", "image": hint_img})
                content_list.append({"type": "image", "image": exemplar_img})
            elif has_hint and not has_exemplar:
                content_list.append({"type": "image", "image": hint_img})
            
            content_list.append({"type": "text", "text": instruction_text})

            prompt_messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content_list}
            ]

            sliced_layers = []

            if mode == "train":
                if not single_prompt:
                    raise ValueError("Target assistant response cannot be empty in 'train' mode.")

                full_messages = prompt_messages + [{"role": "assistant", "content": single_prompt}]

                text_prompt = processor.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
                image_inputs_prompt, video_inputs_prompt = process_vision_info(prompt_messages)
                inputs_prompt = processor(text=[text_prompt], images=image_inputs_prompt, videos=video_inputs_prompt, return_tensors="pt", padding=False)
                PROMPT_LEN = inputs_prompt.input_ids.shape[1]

                text_full = processor.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)
                image_inputs_full, video_inputs_full = process_vision_info(full_messages)
                inputs_full = processor(text=[text_full], images=image_inputs_full, videos=video_inputs_full, return_tensors="pt", padding=False).to(qwen_model.device)

                with torch.no_grad():
                    outputs = qwen_model(**inputs_full, output_hidden_states=True)

                for layer_idx in self.target_layers:
                    h = outputs.hidden_states[layer_idx]
                    h_sliced = h[:, PROMPT_LEN : -2, :] 
                    sliced_layers.append(h_sliced)

            elif mode == "inference_direct":
                text_prompt = processor.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
                image_inputs_prompt, video_inputs_prompt = process_vision_info(prompt_messages)
                inputs_prompt = processor(text=[text_prompt], images=image_inputs_prompt, videos=video_inputs_prompt, return_tensors="pt", padding=False).to(qwen_model.device)
                PROMPT_LEN_INF = inputs_prompt.input_ids.shape[1]

                with torch.no_grad():
                    gen_outputs = qwen_model.generate(
                        **inputs_prompt, max_new_tokens=self.max_sequence_length, 
                        do_sample=False, output_hidden_states=True, return_dict_in_generate=True
                    )

                think_end_token_id = processor.tokenizer.convert_tokens_to_ids("</think>")
                full_seq = gen_outputs.sequences[0]
                start_index_in_gen = 0
                for i in range(len(full_seq)):
                    if full_seq[i] == think_end_token_id:
                        start_index_in_gen = i + 3 
                        break
                
                real_content_start_step = max(0, start_index_in_gen - PROMPT_LEN_INF)

                for layer_idx in self.target_layers:
                    gen_states_list = []
                    for i in range(real_content_start_step, len(gen_outputs.hidden_states)):
                        h_token = gen_outputs.hidden_states[i][layer_idx][:, -1:, :]
                        gen_states_list.append(h_token)
                    
                    if gen_states_list:
                        h_inf = torch.cat(gen_states_list, dim=1)
                    else:
                        dummy_dim = qwen_model.config.hidden_size
                        h_inf = torch.zeros((1, 1, dummy_dim), device=qwen_model.device, dtype=qwen_model.dtype)
                        
                    sliced_layers.append(h_inf)
           
            elif mode == "inference_reencode":
                text_prompt = processor.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
                image_inputs_prompt, video_inputs_prompt = process_vision_info(prompt_messages)
                inputs_prompt = processor(text=[text_prompt], images=image_inputs_prompt, videos=video_inputs_prompt, return_tensors="pt", padding=False).to(qwen_model.device)
                PROMPT_LEN_INF = inputs_prompt.input_ids.shape[1]

                with torch.no_grad():
                    gen_outputs = qwen_model.generate(**inputs_prompt, max_new_tokens=self.max_sequence_length, do_sample=False)
                
                gen_text = processor.decode(gen_outputs[0, PROMPT_LEN_INF:], skip_special_tokens=True)
                clean_gen_text = gen_text.split("</think>")[-1].strip() 
                full_assistant_content = prefix_text + clean_gen_text
                
                full_messages_inf = prompt_messages + [{"role": "assistant", "content": full_assistant_content}]
                text_full = processor.apply_chat_template(full_messages_inf, tokenize=False, add_generation_prompt=False)
                inputs_full = processor(text=[text_full], images=image_inputs_prompt, videos=video_inputs_prompt, return_tensors="pt", padding=False).to(qwen_model.device)
                
                with torch.no_grad():
                    outputs_full = qwen_model(**inputs_full, output_hidden_states=True)

                for layer_idx in self.target_layers:
                    h = outputs_full.hidden_states[layer_idx]
                    h_sliced = h[:, PROMPT_LEN_INF : -1, :] 
                    sliced_layers.append(h_sliced)

            else:
                raise ValueError(f"Unsupported mode: {mode}")


          
            padded_sliced_layers = []
            for h_sliced in sliced_layers:
                seq_len = h_sliced.shape[1]
                if seq_len < self.max_sequence_length:
                    pad_len = self.max_sequence_length - seq_len
                    pad_tensor = torch.zeros((h_sliced.shape[0], pad_len, h_sliced.shape[2]), device=h_sliced.device, dtype=h_sliced.dtype)
                    h_padded = torch.cat([h_sliced, pad_tensor], dim=1)
                else:
                    h_padded = h_sliced[:, :self.max_sequence_length, :]
                padded_sliced_layers.append(h_padded)

            stacked_states = torch.stack(padded_sliced_layers, dim=1)
            prompt_embeds = pipe.adapter(stacked_states)
            all_prompt_embeds.append(prompt_embeds)

        prompt_embeds = torch.cat(all_prompt_embeds, dim=0).to(pipe.torch_dtype)
        text_ids = self.prepare_text_ids(prompt_embeds, device=pipe.device)

        return {"prompt_embeds": prompt_embeds, "text_ids": text_ids}



def model_fn_flux2(
    dit: Flux2DiT,
    latents=None,
    timestep=None,
    embedded_guidance=None,
    prompt_embeds=None,
    text_ids=None,
    image_ids=None,
    edit_latents=None,
    edit_image_ids=None,
    use_gradient_checkpointing=False,
    use_gradient_checkpointing_offload=False,
    **kwargs,
):
    image_seq_len = latents.shape[1]
    if edit_latents is not None:
        image_seq_len = latents.shape[1]
        latents = torch.concat([latents, edit_latents], dim=1)
        image_ids = torch.concat([image_ids, edit_image_ids], dim=1)
    embedded_guidance = torch.tensor([embedded_guidance], device=latents.device)
    model_output = dit(
        hidden_states=latents,
        timestep=timestep / 1000,
        guidance=embedded_guidance,
        encoder_hidden_states=prompt_embeds,
        txt_ids=text_ids,
        img_ids=image_ids,
        use_gradient_checkpointing=use_gradient_checkpointing,
        use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
    )
    model_output = model_output[:, :image_seq_len]
    return model_output


def model_fn_flux2_KVCache(
    dit: Flux2DiT,
    latents=None,
    timestep=None,
    embedded_guidance=None,
    prompt_embeds=None,
    text_ids=None,
    image_ids=None,
    edit_latents=None,
    edit_image_ids=None,
    edit_seq_lens=None,
    use_gradient_checkpointing=False,
    use_gradient_checkpointing_offload=False,
    cache_mode='off',
    cache_storage=None,
    seq_lens=None,
    attention_mask=None,
    **kwargs,
):

    noise_len = latents.shape[1]
    image_seq_len = latents.shape[1]
    if seq_lens is None:
        len_text = prompt_embeds.shape[1]
        len_noise = noise_len
        # edit_seq_lens 是占位 [Gray, Ref, Hint]，如果不存在则补 0
        raw_edit_lens = edit_seq_lens if edit_seq_lens is not None else [0, 0, 0]
        full_edit_lens = raw_edit_lens + [0] * (3 - len(raw_edit_lens))
        seq_lens = [len_text, len_noise] + full_edit_lens
    
    if edit_latents is not None:
        image_seq_len = latents.shape[1]
        latents = torch.concat([latents, edit_latents], dim=1)
        image_ids = torch.concat([image_ids, edit_image_ids], dim=1)
    embedded_guidance = torch.tensor([embedded_guidance], device=latents.device)
    if attention_mask is None and cache_mode == 'off':
        attention_mask = create_flux_kv_mask(seq_lens, latents.device, latents.dtype)
    if cache_mode == 'read':
        attention_mask=None

    joint_attention_kwargs = {}
    if attention_mask is not None:
        joint_attention_kwargs["attention_mask"] = attention_mask
    model_output = dit(
        hidden_states=latents,
        timestep=timestep / 1000,
        guidance=embedded_guidance,
        encoder_hidden_states=prompt_embeds,
        txt_ids=text_ids,
        img_ids=image_ids,
        use_gradient_checkpointing=use_gradient_checkpointing,
        use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        cache_mode=cache_mode,
        cache_storage=cache_storage,
        seq_lens=seq_lens,
        joint_attention_kwargs=joint_attention_kwargs # 传入 mask
    )
    model_output = model_output[:, :noise_len]
    
    return model_output