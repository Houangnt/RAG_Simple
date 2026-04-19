import os 
import numpy as np 
from pathlib import Path
import json
from PIL import Image 
import pandas as pd 
import base64
from datetime import datetime, timezone
from sklearn.metrics.pairwise import cosine_similarity
import re
import ast

from loguru import logger
from bs4 import BeautifulSoup

import torch

from AI_Engine.DocumentParser.Chandra.model.hf import load_model, generate_hf
from AI_Engine.DocumentParser.Chandra.model.schema import BatchInputItem, BatchOutputItem
from AI_Engine.DocumentParser.Chandra.model import InferenceManager
from AI_Engine.DocumentParser.Chandra.utils.input import load_file
from AI_Engine.DocumentParser.Chandra.model.util import remove_repeated_tail


class DocumentParser():
    def __init__(self, model_path, device, method="vllm"):
        self.valid_type_ext = ["pdf", "PDF"]
        self.model_path = model_path

        self.engine = InferenceManager(method=method, model_path=model_path, device=device)
        self.batch_size = 2

    def process(self, input_path, doc_file_name, doc_id):
        file_ext = input_path.split(".")[-1]
        print("file_ext ", file_ext)
        if not file_ext in self.valid_type_ext:
            raise ValueError(f"Input document must be {self.valid_type_ext} type format.")
        
        config = {}
        images = load_file(str(input_path), config)
        all_results = []
        for batch_start in range(0, len(images), self.batch_size): 
            batch_end = min(batch_start + self.batch_size, len(images))
            batch_images = images[batch_start:batch_end]
            print("===================== PROCESS BATCH ", batch_start, ", ", batch_end, " =====================")

            batch = [
                BatchInputItem(image=img, prompt_type="ocr_layout")
                for img in batch_images
            ]
            generate_kwargs = {
                    "include_headers_footers": False,
            }
            results = self.engine.generate(batch, **generate_kwargs)
            all_results.extend(results)

        print("=================================================")
        print("all_results ", all_results)
        json_results = []
        
        for page_id, result in enumerate(all_results):
            page_result = {}
            page_result["page_id"] = page_id
            page_result["results"] = []
            page_chunks = result.chunks

            for chunk in page_chunks:
                if chunk["label"] == "Image":
                    continue

                chunk_result = {}
                chunk_result["block_label"] = chunk["label"].lower()
                chunk_result["block_content"] = chunk["content"]
                
                if not "<table>" in chunk_result["block_content"]:
                    chunk_result["block_content"] = BeautifulSoup(chunk_result["block_content"], "html.parser").get_text(separator=" ", strip=True)
                    chunk_result["block_content"] = remove_repeated_tail(chunk_result["block_content"])
                   
                chunk_result["block_bbox"] = chunk["bbox"]
                page_result["results"].append(chunk_result)

            json_results.append(page_result)

        return json_results
    
    def process_with_markdown(self, input_path, doc_file_name, doc_id):
        file_ext = input_path.split(".")[-1]
        print("file_ext ", file_ext)
        if not file_ext in self.valid_type_ext:
            raise ValueError(f"Input document must be {self.valid_type_ext} type format.")
        
        config = {}
        images = load_file(str(input_path), config)
        all_results = []
        for batch_start in range(0, len(images), self.batch_size): 
            batch_end = min(batch_start + self.batch_size, len(images))
            batch_images = images[batch_start:batch_end]
            print("===================== PROCESS BATCH ", batch_start, ", ", batch_end, " =====================")

            batch = [
                BatchInputItem(image=img, prompt_type="ocr_layout")
                for img in batch_images
            ]
            generate_kwargs = {
                    "include_headers_footers": False,
            }
            results = self.engine.generate(batch, **generate_kwargs)
            all_results.extend(results)

        print("=================================================")
        return all_results