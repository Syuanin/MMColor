import torch, torchvision, imageio, os, json, pandas
import imageio.v3 as iio
from PIL import Image
import numpy as np
import cv2
import random
import matplotlib.pyplot as plt
import re
from einops import repeat

# ==========================================
# Data Processing Infrastructure
# ==========================================

class DataProcessingPipeline:
    def __init__(self, operators=None):
        self.operators: list[DataProcessingOperator] = [] if operators is None else operators
        
    def __call__(self, data):
        for operator in self.operators:
            data = operator(data)
        return data
    
    def __rshift__(self, pipe):
        if isinstance(pipe, DataProcessingOperator):
            pipe = DataProcessingPipeline([pipe])
        return DataProcessingPipeline(self.operators + pipe.operators)


class DataProcessingOperator:
    def __call__(self, data):
        raise NotImplementedError
    
    def __rshift__(self, pipe):
        if isinstance(pipe, DataProcessingOperator):
            pipe = DataProcessingPipeline([pipe])
        return DataProcessingPipeline([self]).__rshift__(pipe)


class LoadImage(DataProcessingOperator):
    def __init__(self, convert_RGB=True):
        self.convert_RGB = convert_RGB
    
    def __call__(self, data: str):
        image = Image.open(data)
        if self.convert_RGB: image = image.convert("RGB")
        return image


class ImageCropAndResize_keeparea(DataProcessingOperator):
    def __init__(self, height, width, max_pixels, height_division_factor, width_division_factor):
        self.height, self.width = height, width
        self.max_pixels = max_pixels
        self.height_division_factor = height_division_factor
        self.width_division_factor = width_division_factor

    def get_height_width(self, image):
        if self.height is None or self.width is None:
            width, height = image.size
            aspect_ratio = width / height
            width = round((self.max_pixels * aspect_ratio) ** 0.5)
            height = round((self.max_pixels / aspect_ratio) ** 0.5)
            height = (height // self.height_division_factor) * self.height_division_factor
            width = (width // self.width_division_factor) * self.width_division_factor
        else:
            height, width = self.height, self.width
        return height, width

    def __call__(self, data: Image.Image):
        h, w = self.get_height_width(data)
        return torchvision.transforms.functional.resize(data, (h, w), interpolation=torchvision.transforms.InterpolationMode.BILINEAR)


class RouteByType(DataProcessingOperator):
    def __init__(self, operator_map):
        self.operator_map = operator_map
        
    def __call__(self, data):
        for dtype, operator in self.operator_map:
            if dtype is None or isinstance(data, dtype):
                return operator(data)
        raise ValueError


class ToAbsolutePath(DataProcessingOperator):
    def __init__(self, base_path=""):
        self.base_path = base_path
    def __call__(self, data):
        return os.path.join(self.base_path, data)

# ==========================================
# Core Dataset Classes
# ==========================================

class UnifiedColorDataset(torch.utils.data.Dataset):
    def __init__(self, base_path=None, metadata_path=None, repeat=1, main_data_operator=lambda x: x, dynamic_prompt_processing=True, 
                 prob_exemplar=0.25, prob_hint=0.25, prob_both=0.2, 
                 probs_desc=(0.7, 0.1, 0.1, 0.1), hint_generator=None):
        self.base_path, self.metadata_path, self.repeat = base_path, metadata_path, repeat
        self.main_data_operator = main_data_operator
        self.data = []
        self.load_metadata(metadata_path)
        self.dynamic_prompt_processing = dynamic_prompt_processing
        self.prob_exemplar, self.prob_hint, self.prob_both = prob_exemplar, prob_hint, prob_both
        self.probs_desc = probs_desc
        self.hint_generator = hint_generator

    def load_metadata(self, metadata_path):
        if not metadata_path: return
        if metadata_path.endswith(".json"):
            with open(metadata_path, "r") as f: self.data = json.load(f)
        elif metadata_path.endswith(".jsonl"):
            with open(metadata_path, 'r') as f: self.data = [json.loads(line.strip()) for line in f]
        else:
            df = pandas.read_csv(metadata_path)
            self.data = [df.iloc[i].to_dict() for i in range(len(df))]

    @staticmethod
    def get_sentences(text, count):
        if not text or count <= 0: return ""
        sents = [s.strip() for s in re.split(r'(?<=[.?!])\s+', text) if s.strip()]
        return " ".join(sents[:count]) if sents else ""
    def process_text_by_probs(self, text):
        if not text: return ""
        rand = random.random()
        if rand < self.probs_desc[0]: return text
        if rand < self.probs_desc[0] + self.probs_desc[1]: return self.get_sentences(text, 1)
        if rand < self.probs_desc[0] + self.probs_desc[1] + self.probs_desc[2]: return self.get_sentences(text, 2)
        return ""

    def __len__(self):
        return len(self.data) * self.repeat

    def __getitem__(self, idx):
        data = self.data[idx % len(self.data)].copy()
        if 'image' in data:
            data['input_image'] = self.main_data_operator(data['image'])
        
        paths = [p.strip() for p in data.get('kontext_images', '').split(';') if p.strip()]
        if len(paths) != 2: raise ValueError("Dataset expects a grayscale and a reference image path.")
        
        gray_image = self.main_data_operator(paths[0])
        if not self.dynamic_prompt_processing:
            data['edit_image'] = [gray_image, self.main_data_operator(paths[1]), None]
            return data

        # Core logic: Identify mode and process text/images
        dfinal = data.get('prompt','')
        rand = random.random()
        
        mode = "text"
        if rand < self.prob_exemplar: mode = "exemplar"
        elif rand < self.prob_exemplar + self.prob_hint: mode = "hint"
        elif rand < self.prob_exemplar + self.prob_hint + self.prob_both: mode = "both"
        
        ref_image, hint_image = None, None
        
        if mode == "exemplar":
            ref_image = self.main_data_operator(paths[1])
        elif mode == "hint":
            hint_image = self.hint_generator(data['input_image'])
        elif mode == "both":
            ref_image = self.main_data_operator(paths[1])
            hint_image = self.hint_generator(data['input_image'])
            
        # Unified text processing without templates
        data['prompt'] = self.process_text_by_probs(dfinal).strip()
        data['edit_image'] = [gray_image, ref_image, hint_image]
        
        return data
