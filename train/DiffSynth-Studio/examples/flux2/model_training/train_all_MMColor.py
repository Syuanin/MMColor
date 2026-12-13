import torch, os, argparse, accelerate
import torch_npu
from torch_npu.contrib import transfer_to_npu
from diffsynth_mmcolor.core import UnifiedDataset,UnifiedColorDataset,HierarchicalHintGenerator
from diffsynth_mmcolor.pipelines.flux2_image import Flux2ImagePipeline, ModelConfig
from diffsynth_mmcolor.diffusion import *
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import wandb
import os
import datetime
import wandb
import logging
import importlib.util
import os
import datetime
import wandb
import logging
import sys
torch.npu.aclnn.allow_hf32=False
class LoggerRedirect:
    def __init__(self, filename, terminal):
        self.terminal = terminal
        self.log = open(filename, "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


    def isatty(self):
        return False  
class Flux2ImageTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None,
        tokenizer_path=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="", lora_rank=32, lora_checkpoint=None,
        preset_lora_path=None, preset_lora_model=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        device="cpu",
        task="sft",
    ):
        super().__init__()
        # Load models
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, fp8_models=fp8_models, offload_models=offload_models, device=device)
        tokenizer_config = self.parse_path_or_model_id(tokenizer_path, default_value=ModelConfig(model_id="black-forest-labs/FLUX.2-dev", origin_file_pattern="tokenizer/"))
        self.pipe = Flux2ImagePipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=model_configs, tokenizer_config=tokenizer_config)
        self.pipe = self.split_pipeline_units(task, self.pipe, trainable_models, lora_base_model)
        self.change_text_encoder(device=device)
        # Training mode
        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models,
            lora_base_model, lora_target_modules, lora_rank, lora_checkpoint,
            preset_lora_path, preset_lora_model,
            task=task,
        )
        self.pipe.adapter.requires_grad_(True)
        self.pipe.adapter.train()
        
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.fp8_models = fp8_models
        self.task = task
        self.task_to_loss = {
            "sft:data_process": lambda pipe, *args: args,
            "direct_distill:data_process": lambda pipe, *args: args,
            "sft": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "sft:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
        }
    def change_text_encoder(self, device):
        import torch
        import gc
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
        
        if hasattr(self.pipe, "text_encoder_qwen3") and self.pipe.text_encoder_qwen3 is not None:
            self.pipe.text_encoder_qwen3.to("cpu")
            del self.pipe.text_encoder_qwen3    
        gc.collect()
        if torch.npu.is_available():
            torch.npu.empty_cache()

        model_path = "lora_Qwen3_VL"

        new_model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map={"": device}, 
            attn_implementation="sdpa"
        )
        
        self.pipe.text_encoder_qwen3 = new_model
        self.pipe.processor = AutoProcessor.from_pretrained(model_path)
    def get_pipeline_inputs(self, data):
        inputs_posi = {"prompt": data["prompt"]}
        inputs_nega = {"negative_prompt": ""}
        inputs_shared = {
            "input_image": data["image"],
            "height": data["image"].size[1],
            "width": data["image"].size[0],
            'edit_image_auto_resize':False,
            "embedded_guidance": 1.0,
            "cfg_scale": 1,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
        }
        inputs_shared = self.parse_extra_inputs(data, self.extra_inputs, inputs_shared)
        return inputs_shared, inputs_posi, inputs_nega
    
    def forward(self, data, inputs=None):
        if inputs is None: inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        loss = self.task_to_loss[self.task](self.pipe, *inputs)
        return loss


def flux2_parser():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser = add_general_config(parser)
    parser = add_image_size_config(parser)
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Path to tokenizer.")
    return parser


if __name__ == "__main__":
    parser = flux2_parser()
    args = parser.parse_args()
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        log_with="wandb",
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
    )

    if accelerator.is_main_process:
        current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        file_name=f"run_{current_time}"
        args.output_path = os.path.join(args.output_path, file_name)
        os.makedirs(args.output_path, exist_ok=True)
        wandb_init_kwargs = {
            "wandb": {
                "name": file_name,
                "config": vars(args),
                "dir": args.output_path,
                "resume": "allow",
            }
        }
        accelerator.init_trackers(
            project_name="MMColor-Flux2",
            init_kwargs=wandb_init_kwargs
        )

        log_path = os.path.join(args.output_path, "train.log")
        sys.stdout = LoggerRedirect(log_path, sys.stdout)
        sys.stderr = LoggerRedirect(log_path, sys.stderr)

        logging.basicConfig(
            level=logging.INFO,
            format="[%(asctime)s] %(levelname)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            handlers=[logging.StreamHandler(sys.stdout)] 
        )
    hierarchical_generator = HierarchicalHintGenerator(
    hint_sizes=[2, 4, 8, 16],
    edge_threshold=0.3,               
    color_variance_threshold=0.5,     
    num_hint_range=(0, 128),          
    size_weights=[1.0, 3.5, 3.5, 1], 
    aggregation_threshold=0.75  
)

    dataset = UnifiedColorDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        data_file_keys=args.data_file_keys.split(","),
        main_data_operator=UnifiedColorDataset.default_image_operator(
            base_path=args.dataset_base_path,
            max_pixels=args.max_pixels,
            height=args.height,
            width=args.width,
            height_division_factor=16,
            width_division_factor=16,
        ),
        dynamic_prompt_processing=True,
        prob_exemplar=0.25,     
        prob_hint=0.25,         
        prob_both=0.2,         
        hint_generator=hierarchical_generator, 

        num_hint_range=(0, 128) 
    )
    val_dataset = UnifiedColorDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_val_metadata_path,
        repeat=1,
        data_file_keys=args.data_file_keys.split(","),
        main_data_operator=UnifiedColorDataset.default_image_operator(
            base_path=args.dataset_base_path,
            max_pixels=args.max_pixels,
            height=args.height,
            width=args.width,
            height_division_factor=16,
            width_division_factor=16,
        ),
        dynamic_prompt_processing=True,
        prob_exemplar=0.0,       
        prob_hint=0.0,
        prob_both=1.0,
        probs_desc_exemplar=(1.0,0.0,0.0,0.0),  
        probs_desc_hint=(1.0,0.0,0.0,0.0),     
        probs_desc_both=(1.0,0.0,0.0,0.0),     
        probs_desc_text_only=(1.0,0.0,0.0,0.0), 
        probs_ref_exemplar=(1.0,0.0,0.0,0.0), 
        probs_ref_both=(1.0,0.0,0.0,0.0),             
        hint_generator=hierarchical_generator,
        num_hint_range=(20, 40)
    )
    model = Flux2ImageTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=args.tokenizer_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        task=args.task,
        device=accelerator.device,
    )
    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        validation_data=val_dataset,
        inference_steps=args.inference_steps,
    )
    launcher_map = {
        "sft:data_process": launch_data_process_task,
        "direct_distill:data_process": launch_data_process_task,
        "sft": launch_training_task,
        "sft:train": launch_training_task,
        "direct_distill": launch_training_task,
        "direct_distill:train": launch_training_task,
    }
    launcher_map[args.task](accelerator, dataset, model, model_logger, args=args)
