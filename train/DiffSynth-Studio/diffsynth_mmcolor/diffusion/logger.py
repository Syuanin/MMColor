import os, torch
from accelerate import Accelerator

import os
import torch
import torchvision
import logging
from accelerate import Accelerator
from torchvision.transforms import ToTensor
from torchvision.transforms import ToTensor, Resize
class ModelLogger:
    def __init__(self, output_path, remove_prefix_in_ckpt=None, state_dict_converter=lambda x: x, validation_data=None,inference_steps=50):
        self.output_path = output_path
        self.remove_prefix_in_ckpt = remove_prefix_in_ckpt
        self.state_dict_converter = state_dict_converter
        self.num_steps = 0
        
        self.validation_data = validation_data 
        self.vis_dir = os.path.join(output_path, "result_image")
        os.makedirs(self.vis_dir, exist_ok=True)

    def on_step_end(self, accelerator: Accelerator, model: torch.nn.Module, save_steps=None, visual_step=100, current_lr=None, loss=0.0, **kwargs):
        self.num_steps += 1
        accelerator.wait_for_everyone()
        
        if accelerator.is_main_process:
            loss_val = loss.item() if (loss is not None and isinstance(loss, torch.Tensor)) else (loss if loss is not None else 0.0)
            lr_val = current_lr if current_lr is not None else 0.0
            
            if self.num_steps % 10 == 0: 
                logging.info(f"Step {self.num_steps:06d} | Global Loss: {loss_val:.6f} | LR: {lr_val:.2e}")
            
            accelerator.log({
                "train/loss": loss_val,
                "train/lr": lr_val
            }, step=self.num_steps)

        if save_steps is not None and (self.num_steps % save_steps == 0 or self.num_steps == 2):
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")

        if visual_step is not None and (self.num_steps % visual_step == 0 or self.num_steps == 2):
            if accelerator.is_main_process:
                if self.validation_data is not None:
                    unwrapped_model = accelerator.unwrap_model(model)
                    self.run_visualization(accelerator, unwrapped_model, self.num_steps)
            logging.info(f"[rank={accelerator.process_index}] VIS done, about to barrier, step={self.num_steps}")
            accelerator.wait_for_everyone()
            logging.info(f"[rank={accelerator.process_index}] PASSED barrier, step={self.num_steps}")


    def on_epoch_end(self, accelerator: Accelerator, model: torch.nn.Module, epoch_id):
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            state_dict = accelerator.get_state_dict(model)
            if hasattr(accelerator.unwrap_model(model), "export_trainable_state_dict"):
                state_dict = accelerator.unwrap_model(model).export_trainable_state_dict(state_dict, remove_prefix=self.remove_prefix_in_ckpt)
            state_dict = self.state_dict_converter(state_dict)
            os.makedirs(self.output_path, exist_ok=True)
            path = os.path.join(self.output_path, f"epoch-{epoch_id}.safetensors")
            accelerator.save(state_dict, path, safe_serialization=True)

    def on_training_end(self, accelerator: Accelerator, model: torch.nn.Module, save_steps=None):
        if save_steps is not None and self.num_steps % save_steps != 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")

    def save_model(self, accelerator: Accelerator, model: torch.nn.Module, file_name):
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            state_dict = accelerator.get_state_dict(model)
            if hasattr(accelerator.unwrap_model(model), "export_trainable_state_dict"):
                state_dict = accelerator.unwrap_model(model).export_trainable_state_dict(state_dict, remove_prefix=self.remove_prefix_in_ckpt)
            state_dict = self.state_dict_converter(state_dict)
            os.makedirs(self.output_path, exist_ok=True)
            path = os.path.join(self.output_path, file_name)
            accelerator.save(state_dict, path, safe_serialization=True)
    @torch.no_grad()
    def run_visualization(self, accelerator, model, step):
        torch.cuda.empty_cache()
        
        pipe = model.pipe if hasattr(model, "pipe") else (model.module.pipe if hasattr(model, "module") else None)
        if pipe is None:
            logging.warning("Visualization skipped: pipe not found.")
            return
        
        model.eval()

        num_vis_samples = 12
        all_tensors = []  
        to_tensor = ToTensor()

        for i, data in enumerate(self.validation_data):
            if i >= num_vis_samples:
                break
            
            input_imgs = data.get('edit_image') 
            if input_imgs is None: continue
            
            gray_img, ref_img, hint_img = input_imgs[0], input_imgs[1], input_imgs[2]
            prompt = data['prompt']
            width, height = gray_img.size
            
            inference_kwargs = {
                "prompt": prompt,
                "edit_image": input_imgs,
                "embedded_guidance": 1,
                "cfg_scale": 1.0,
                "height": height,
                "width": width,
                "seed": 2,
                "edit_image_auto_resize": False,
                "rand_device": "npu",
                "num_inference_steps":30
            }

            logging.info(f"  Generating sample {i+1}/{num_vis_samples} with KV-cache...")
            out_kv = pipe(**inference_kwargs, kv_cache=True)
            res_kv = out_kv[0] if isinstance(out_kv, list) else out_kv

            res_t_kv = to_tensor(res_kv).cpu()
            
            tgt_h, tgt_w = res_t_kv.shape[1], res_t_kv.shape[2]
            resizer = Resize((tgt_h, tgt_w), antialias=True)
            
            def get_safe_tensor(img, h, w):
                if img is None: return torch.zeros((3, h, w))
                return resizer(to_tensor(img).cpu())

            gray_t = get_safe_tensor(gray_img, tgt_h, tgt_w)
            ref_t = get_safe_tensor(ref_img, tgt_h, tgt_w)
            hint_t = get_safe_tensor(hint_img, tgt_h, tgt_w)
            
            all_tensors.extend([gray_t, ref_t, hint_t, res_t_kv])
                
        if len(all_tensors) > 0:
            grid = torchvision.utils.make_grid(all_tensors, nrow=4, padding=2)
            
            save_path = os.path.join(self.vis_dir, f"step_{step}_kv_only.png")
            torchvision.utils.save_image(grid, save_path)
            logging.info(f"✅ Visualization grid saved to {save_path}")

        torch.cuda.empty_cache()
        model.train()

class ModelLogger_original:
    def __init__(self, output_path, remove_prefix_in_ckpt=None, state_dict_converter=lambda x:x):
        self.output_path = output_path
        self.remove_prefix_in_ckpt = remove_prefix_in_ckpt
        self.state_dict_converter = state_dict_converter
        self.num_steps = 0


    def on_step_end(self, accelerator: Accelerator, model: torch.nn.Module, save_steps=None, **kwargs):
        self.num_steps += 1
        if save_steps is not None and self.num_steps % save_steps == 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")


    def on_epoch_end(self, accelerator: Accelerator, model: torch.nn.Module, epoch_id):
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            state_dict = accelerator.get_state_dict(model)
            state_dict = accelerator.unwrap_model(model).export_trainable_state_dict(state_dict, remove_prefix=self.remove_prefix_in_ckpt)
            state_dict = self.state_dict_converter(state_dict)
            os.makedirs(self.output_path, exist_ok=True)
            path = os.path.join(self.output_path, f"epoch-{epoch_id}.safetensors")
            accelerator.save(state_dict, path, safe_serialization=True)


    def on_training_end(self, accelerator: Accelerator, model: torch.nn.Module, save_steps=None):
        if save_steps is not None and self.num_steps % save_steps != 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")


    def save_model(self, accelerator: Accelerator, model: torch.nn.Module, file_name):
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            state_dict = accelerator.get_state_dict(model)
            state_dict = accelerator.unwrap_model(model).export_trainable_state_dict(state_dict, remove_prefix=self.remove_prefix_in_ckpt)
            state_dict = self.state_dict_converter(state_dict)
            os.makedirs(self.output_path, exist_ok=True)
            path = os.path.join(self.output_path, file_name)
            accelerator.save(state_dict, path, safe_serialization=True)
