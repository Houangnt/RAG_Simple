import os 
import numpy as np 
from pathlib import Path
import json
from PIL import Image 
import base64
from io import BytesIO
from datetime import datetime, timezone
from sklearn.metrics.pairwise import cosine_similarity
import boto3
import re
import ast
from loguru import logger
from bs4 import BeautifulSoup
import pandas as pd

import torch
from unsloth import FastLanguageModel
import torch
from torch import Tensor
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SparseEncoder
from sentence_transformers import SentenceTransformer
from FlagEmbedding import BGEM3FlagModel     
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

class DocumentEmbedding():
    def __init__(self, 
                sparse_model_name="", 
                sparse_model_path=None, 
                sparse_model_device="cpu",

                dense_model_name="", 
                dense_model_path=None, 
                dense_model_device="cpu"):
        ### Init dense embedding model ##
        self.sparse_model_name = sparse_model_name
        self.dense_model_name = dense_model_name
        print("Init dense_model_device ", dense_model_device)
        self.get_dense_embedding(model_path=dense_model_path, model_type=dense_model_name, device=dense_model_device)
        self.get_sparse_embedding(model_path=sparse_model_path, model_type=sparse_model_name, device=sparse_model_device)
        
        self.chunk_size = 500
        self.chunk_overlap = 100
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=self.chunk_size,chunk_overlap=self.chunk_overlap, add_start_index=True, is_separator_regex=False)

    def last_token_pool(self, last_hidden_states: Tensor,
                    attention_mask: Tensor) -> Tensor:
        left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            return last_hidden_states[:, -1]
        else:
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden_states.shape[0]
            return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]
    
    def get_detailed_instruct(self, task_description: str, query: str) -> str:
        return f'Instruct: {task_description}\nQuery:{query}'
    


    def get_dense_vector_size(self):
        if self.dense_model_name == "qwen":
            return self.dense_model.config.hidden_size
        else:
            return self.dense_model.get_sentence_embedding_dimension()

    def get_sparse_embedding(self, model_path=None, model_type="splade-cocondenser-ensembledistil", device="cpu"):
        if model_type == "splade-cocondenser-ensembledistil":
            if model_path is None:
                model_path = "naver/splade-cocondenser-ensembledistil"
            
            # self.sparse_model = SparseEncoder("", device=device)
            self.sparse_model = SparseEncoder(model_path, device=device)
         
    def get_dense_embedding(self, model_path=None, model_type="bge-m3", device="cpu"):
        if model_type == "qwen":
            if model_path is None:
                model_path = "Qwen/Qwen3-Embedding-0.6B"
            # self.dense_model, self.dense_tokenizer = FastLanguageModel.from_pretrained(
            #     model_name=model_path,
            #     max_seq_length=8192,
            #     dtype=torch.float16,
            #     load_in_4bit=True,       
            #     device_map=device     
            # )
            # self.dense_model.eval()
            self.dense_tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side='left')
            if isinstance(device, list):
                first_device = device[0]
                second_device = device[1]

                device_map = {}
                device_map["embed_tokens"] = first_device
                num_layers = 36
                split = num_layers // 2 
                for i in range(num_layers):
                    if i < split:
                        device_map[f"layers.{i}"] = first_device
                    else:
                        device_map[f"layers.{i}"] = second_device
                device_map["norm"] = second_device
                device_map["rotary_emb"] = second_device

                self.dense_model = AutoModel.from_pretrained(
                    model_path,
                    torch_dtype=torch.float16,
                    device_map=device_map   
                )
            else:
                self.dense_model = AutoModel.from_pretrained(
                    model_path,
                     )
                self.dense_model.to(device)
                
        elif model_type == "bge-m3":
            if model_path is None:
                model_path = "BAAI/bge-m3"
            use_fp16 = device != "cpu" if isinstance(device, str) else True
            self.dense_model = BGEM3FlagModel(
                model_path,
                use_fp16=use_fp16,
                device=device if isinstance(device, str) else device[0],
            )
            self.dense_tokenizer = None


    

    @torch.no_grad()
    def embed_dense_texts(self, texts):
        print("texts", texts)
        if self.dense_model_name == "qwen":
            max_length = 8192
            batch_dict = self.dense_tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            batch_dict.to(self.dense_model.device)
            with torch.no_grad():
                outputs = self.dense_model(**batch_dict)
                print("")
                
                embeddings  = self.last_token_pool(outputs.last_hidden_state, batch_dict['attention_mask'])
                embeddings_gpu  = F.normalize(embeddings, p=2, dim=1)
                # print("model device ", self.dense_model.device)
                # print(f"Qwen Embedding Tensor device: {embeddings.device}")
                embeddings = [emb.cpu() for emb in embeddings_gpu ]
                del embeddings_gpu
            return embeddings[0]
            # tokens = self.dense_tokenizer(
            #     texts,
            #     padding=True,
            #     truncation=True,
            #     return_tensors="pt"
            # )
            # input_ids = tokens["input_ids"].to(self.dense_model.device)

            # outputs = self.dense_model.model(input_ids)  
            # hidden_states = outputs.last_hidden_state 
            # embeddings = hidden_states.mean(dim=1)
            # # embeddings = [emb.cpu().tolist() for emb in embeddings]
            # embeddings = [emb.cpu() for emb in embeddings]
            # # embeddings = [F.normalize(emb, p=2, dim=0) for emb in embeddings]
            # return embeddings[0]
        elif self.dense_model_name == "bge-m3":
            output = self.dense_model.encode(
                texts if isinstance(texts, list) else [texts],
                return_dense=True,
                return_sparse=False,  
                return_colbert_vecs=False,
                batch_size=1,
            )
            return output["dense_vecs"][0]
    
    def embed_sparse_texts(self, texts):
        if self.sparse_model_name == "splade-cocondenser-ensembledistil":
            embeddings = self.sparse_model.encode(texts)
            return embeddings

    def get_dense_and_sparse_vector(self, texts):
        dense_vector = self.embed_dense_texts(texts=texts)

        sparse_vector = self.embed_sparse_texts(texts=texts)
        sparse_vector = sparse_vector.coalesce()
        sparse_indices = sparse_vector.indices().squeeze().tolist()
        sparse_values = sparse_vector.values().tolist()

        dense_vector = dense_vector.tolist()

        return dense_vector, sparse_indices, sparse_values
    
    def extract_table_rows(self, html):
        # soup = BeautifulSoup(html, "html.parser")
        # rows = []
        # for tr in soup.find_all("tr"):
        #     # Get all <td> or <th> cells in the row
        #     cells = [cell.get_text(strip=True) for cell in tr.find_all(["td", "th"])]
        #     if cells:  # skip empty rows
        #         rows.append(cells)
        # return rows
        try:
            dfs = pd.read_html(html)
            df = dfs[0].ffill(axis=0)

            # Convert DataFrame to Markdown table
            headers = df.columns.tolist()
            headers = [str(h) for h in headers]
            header_line = "| " + " | ".join(headers) + " |"

            # Create separator line: |----|------|----|
            separator_line = "| " + " | ".join(["---"] * len(headers)) + " |"

            # Generate table rows
            row_lines = []
            for _, row in df.iterrows():
                row_lines.append("| " + " | ".join(str(x) for x in row.tolist()) + " |")
            row_lines = [r.replace("\n", "<br>") for r in row_lines]
            # Join everything
            markdown_table = "\n".join([header_line, separator_line] + row_lines)
            markdown_table = "\n" + markdown_table + "\n"
        except Exception as e:
            print("Extract table html error:", e)
            markdown_table = "Empty_Table"

        return markdown_table



    def chunk_word_length(self, text, chunk_size=120, overlap=30):        
        # valid = False 
        # if len(text) < chunk_size:
        #     valid = True
        # first_chunk = text[: chunk_size]
        # remain_chunk = text[chunk_size - overlap : ]
        # return valid, [first_chunk, remain_chunk]
        
        # words = text.split()
        # valid = len(words) <= chunk_size
        # if valid:
            
        #     return valid, [text]
        # else:
        #     return valid, [" ".join(words[: chunk_size]), " ".join(words[chunk_size - overlap : ])]
        # split_texts = self.text_splitter.split_text(text)
        # valid = True
        # if len(split_texts) == 1:
        #     valid = False
        # return valid, split_texts
        if chunk_size <= overlap:
            raise ValueError("chunk_size must be greater than overlap")
        if len(text) <= chunk_size:
            return True, [text]
        split_texts = []
        step = chunk_size - overlap
        for start in range(0, len(text), step):
            end = min(start + chunk_size, len(text))
            split_texts.append(text[start:end])

            if end == len(text):
                break

        return False, split_texts
        
    def get_block_template(self, doc_file_name, doc_id):
        new_block = {
            "metadata": {
                "doc_id": doc_id, 
                "page_id": [], 
                "content_id": 0, 
                "content": "", 
                "chunk_id": 0, 
                "chunk_content": "",
                "session_id": "",
                "source": doc_file_name, 
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), 
                "role": 2
            }
        }
        return new_block

    def dense_to_sparse_topk(dense_embedding, k=32):
        """
            Convert dense embedding to sparse (indices + values) using top-K selection.
        """
        values, indices = torch.topk(torch.abs(dense_embedding), k)
        sparse_values = dense_embedding[indices]
        return indices.cpu().tolist(), sparse_values.cpu().tolist()

    def get_dense_and_sparse_vector(self, texts):
        dense_vector = self.embed_dense_texts(texts=texts)
        if self.sparse_model_name == "qwen":
            sparse_indices = dense_vector.nonzero().numpy().flatten().tolist()
            sparse_values = dense_vector.detach().numpy()[sparse_indices].tolist()
        else:
            sparse_vector = self.embed_sparse_texts(texts=texts)
            sparse_vector = sparse_vector.coalesce() 
            sparse_indices = sparse_vector.indices().squeeze().tolist()
            sparse_values = sparse_vector.values().tolist()
        dense_vector = dense_vector.tolist()

        return dense_vector, sparse_indices, sparse_values

    def process_excel(self, doc_file_path, doc_file_name, doc_id, session_id, role, image_mode=False, max_character=500, overlap=100):
        ext = os.path.splitext(doc_file_path)[1].lower()
        print(f"Process excel file {doc_file_name}  ")
        list_block_content = []
        list_image_content = []
        if ext in [".xlsx", ".xls"]:
            count_content_id = 0
            count_chunk_id = 0
            page_id = 0

            sheets_dict = pd.read_excel(doc_file_path, sheet_name=None)
            for sheet_name, df in sheets_dict.items():
                df = df.ffill(axis=0)
                
                # Convert DataFrame to Markdown table
                headers = df.columns.tolist()
                headers = [str(h) for h in headers]
                header_line = "| " + " | ".join(headers) + " |"

                # Create separator line: |----|------|----|
                separator_line = "| " + " | ".join(["---"] * len(headers)) + " |"
                # Generate table rows
                row_lines = []
                for _, row in df.iterrows():
                    row_lines.append("| " + " | ".join(str(x) for x in row.tolist()) + " |")
                row_lines = [r.replace("\n", "<br>") for r in row_lines]
                # Join everything
                markdown_table = "\n".join([header_line, separator_line] + row_lines)
                markdown_table = "\n" + markdown_table + "\n"
                print("markdown_table ", markdown_table)

                if not len(markdown_table):
                    continue
                valid, split_text = self.chunk_word_length(markdown_table, chunk_size=max_character, overlap=overlap)
                print("len split_text ", len(split_text))
                if not valid:
                    for chunk_content in split_text:
                        new_chunk_block = self.get_block_template(doc_file_name=doc_file_name, doc_id=doc_id)
                        new_chunk_block["metadata"]["content_id"] = count_content_id
                        new_chunk_block["metadata"]["content"] = markdown_table
                        new_chunk_block["metadata"]["chunk_content"] = chunk_content
                        new_chunk_block["metadata"]["chunk_id"] = count_chunk_id
                        new_chunk_block["metadata"]["page_id"] = [page_id]
                        count_chunk_id += 1
                        list_block_content.append(new_chunk_block)

                else:
                    new_block = self.get_block_template(doc_file_name=doc_file_name, doc_id=doc_id)
                    new_block["metadata"]["content_id"] = count_content_id
                    new_block["metadata"]["content"] = markdown_table
                    new_block["metadata"]["chunk_content"] = markdown_table
                    new_block["metadata"]["chunk_id"] = count_chunk_id
                    new_block["metadata"]["page_id"] = [page_id]
                    count_chunk_id += 1
                    list_block_content.append(new_block)
                page_id += 1
                count_content_id += 1
        # list_block_content = list_block_content[:3]
        print("Number block ", len(list_block_content))
        for oi, obj in enumerate(list_block_content):
            if True:
                import time
                start = time.time()
                dense_vector, sparse_indices, sparse_values = self.get_dense_and_sparse_vector(obj["metadata"]["chunk_content"])
                print("Time embbeding ", time.time() - start)
            list_block_content[oi]["dense_vector"] = dense_vector
            list_block_content[oi]["sparse_values"] = sparse_values
            list_block_content[oi]["sparse_indices"] = sparse_indices
            list_block_content[oi]["metadata"]["role"] = role
            # print("list_block_content[oi]  ", list_block_content[oi])
            if session_id is not None:
                list_block_content[oi]["metadata"]["session_id"] = session_id
        return list_block_content, list_image_content

    def process(self, parse_json_data, doc_file_name, doc_id, session_id, role, image_mode=False):
        list_block_content, list_image_content = self.merge_json_data(parse_json_data, doc_file_name, doc_id)
        print("list_image_content ", list_image_content)
        print("num block ", len(list_block_content))
        print("session_id ", session_id)
        if not image_mode:
            for oi, obj in enumerate(list_image_content):
                if True:
                    import time
                    start = time.time()
                    dense_vector, sparse_indices, sparse_values = self.get_dense_and_sparse_vector(obj["metadata"]["content"])
                    print("Time embbeding ", time.time() - start)
               
                list_image_content[oi]["dense_vector"] = dense_vector
                list_image_content[oi]["sparse_values"] = sparse_values
                list_image_content[oi]["sparse_indices"] = sparse_indices
                list_image_content[oi]["metadata"]["role"] = role
                if session_id is not None:
                    list_image_content[oi]["metadata"]["session_id"] = session_id

        for oi, obj in enumerate(list_block_content):
            if True:
                import time
                start = time.time()
                dense_vector, sparse_indices, sparse_values = self.get_dense_and_sparse_vector(obj["metadata"]["chunk_content"])
                print("Time embbeding ", time.time() - start)
               
            list_block_content[oi]["dense_vector"] = dense_vector
            list_block_content[oi]["sparse_values"] = sparse_values
            list_block_content[oi]["sparse_indices"] = sparse_indices
            list_block_content[oi]["metadata"]["role"] = role
            if session_id is not None:
                list_block_content[oi]["metadata"]["session_id"] = session_id
            # break 
        
        if image_mode:
            return list_block_content, []
        
        return list_block_content, list_image_content
    
    def merge_json_data(self, parse_json_data, doc_file_name, doc_id):
        # return self.merge_json_data_langchain(parse_json_data, doc_file_name, doc_id)
        return self.merge_json_data_block(parse_json_data, doc_file_name, doc_id)
        # return self.merge_json_data_line(parse_json_data, doc_file_name, doc_id)

    def merge_json_data_block(self, parse_json_data, doc_file_name, doc_id, max_character=500, overlap=100):
        list_block_content = []
        list_block_images = []
        previous_block = None 
        count_content_id = 0
        count_chunk_id = 0
        for page in parse_json_data:
            page_id = page["page_id"]
            for block_obj in page["results"]:
                # if "image_url" in block_obj:
                #     new_image_block = self.get_block_template(doc_file_name=doc_file_name, doc_id=doc_id)
                #     new_image_block["metadata"]["page_id"] = [page_id]
                #     new_image_block["metadata"]["image_path"] = block_obj["image_url"]
                #     new_image_block["metadata"]["content"] = block_obj["block_content"]
                #     new_image_block["metadata"]["chunk_content"] = block_obj["block_content"]
                #     list_block_images.append(new_image_block)
                #     continue
                if not len(block_obj["block_content"]):
                    continue
                if block_obj["block_label"] == "table" or "<table>" in block_obj["block_content"]:
                    print("========================================================")
                    print("Before table content ", block_obj["block_content"])
                    print("========================================================")
                    block_obj["block_content"] = self.extract_table_rows(block_obj["block_content"])
                    print("After table content ", block_obj["block_content"])
                    print("========================================================")

                if "page-footer" in block_obj["block_label"].lower() or "page-header" in block_obj["block_label"].lower():
                    previous_block = block_obj.copy()
                    continue

                # if not len(block_obj["block_content"]):
                #     block_obj["block_content"] = f"{doc_id} Empty Text {count_content_id}"
                    
                valid, split_text = self.chunk_word_length(block_obj["block_content"], chunk_size=max_character, overlap=overlap)

                if not valid:
                    for chunk_content in split_text:
                        new_chunk_block = self.get_block_template(doc_file_name=doc_file_name, doc_id=doc_id)
                        new_chunk_block["metadata"]["content_id"] = count_content_id
                        new_chunk_block["metadata"]["content"] = block_obj["block_content"]
                        new_chunk_block["metadata"]["chunk_content"] = chunk_content
                        new_chunk_block["metadata"]["chunk_id"] = count_chunk_id
                        new_chunk_block["metadata"]["page_id"] = [page_id]
                        if "image_url" in block_obj:
                            new_chunk_block["metadata"]["image_path"] = block_obj["image_url"]
                        count_chunk_id += 1
                        list_block_content.append(new_chunk_block)

                else:
                    new_block = self.get_block_template(doc_file_name=doc_file_name, doc_id=doc_id)
                    new_block["metadata"]["content_id"] = count_content_id
                    new_block["metadata"]["content"] = block_obj["block_content"]
                    new_block["metadata"]["chunk_content"] = block_obj["block_content"]
                    new_block["metadata"]["chunk_id"] = count_chunk_id
                    new_block["metadata"]["page_id"] = [page_id]
                    if "image_url" in block_obj:
                            new_block["metadata"]["image_path"] = block_obj["image_url"]
                    count_chunk_id += 1
                    list_block_content.append(new_block)
                count_content_id += 1

        # with open("./data/results/document_merged_block.json", "w", encoding='utf8') as outfile:
        #     json.dump(list_block_content, outfile, indent=4, ensure_ascii=False)

        return list_block_content, list_block_images

    def merge_json_data_langchain(self, parse_json_data, doc_file_name, doc_id, max_character=120, overlap=30):
        list_page_documents = []
        previous_block = None 
        for page in parse_json_data:
            page_id = page["page_id"]
            page_content = ""
            page_images = []
            for block_obj in page["results"]:                
                if block_obj["block_label"] == "footer":
                    previous_block = block_obj.copy()
                    continue

                if block_obj["block_label"] == "header":
                    previous_block = block_obj.copy()
                    continue
                
                if previous_block:
                    if previous_block["block_content"] == "footer" and block_obj["block_content"] == "number":
                        previous_block = block_obj.copy()
                        continue
                
                if "image_url" in block_obj:
                    block_obj["block_content"] = ""
                    page_images.append(block_obj["image_url"])
                
                if block_obj["block_label"] == "table" or "<table>" in block_obj["block_content"]:
                    block_obj["block_content"] = self.extract_table_rows(block_obj["block_content"])
                    print("=============================================")
                    print("table data ", block_obj["block_content"])
                    print("=============================================")
                page_content = page_content + "\n" + block_obj["block_content"]
                previous_block = block_obj.copy()

            page_doc = Document(
                    page_content=page_content,
                    metadata={
                        "page": page_id, 
                        "doc_id": doc_id, 
                        "source": doc_file_name,
                        "image_path": page_images,
                        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), 
                        "role": 2
                    }
                )
            list_page_documents.append(page_doc)
        split_page = self.text_splitter.split_documents(list_page_documents)
        print("split_page ", split_page)
        list_block_content = [{
            "page_metadata" : doc.metadata, 
            "page_content" : doc.page_content, 
        } for doc in list_page_documents]

        # with open("./data/results/document_merged_line.json", "w", encoding='utf8') as outfile:
        #     json.dump(list_block_content, outfile, indent=4, ensure_ascii=False)

        list_chunk_content = [{
            "page_metadata" : doc.metadata, 
            "page_content" : doc.page_content, 
        } for doc in split_page]

        # with open("./data/results/document_merged_chunk.json", "w", encoding='utf8') as outfile:
        #     json.dump(list_chunk_content, outfile, indent=4, ensure_ascii=False)
        
        list_chunk_content = [
            {
                "doc_id": chunk_doc.metadata["doc_id"], 
                "page_id": [chunk_doc.metadata["page"]], 
                "content_id": chunk_id, 
                "content": chunk_doc.page_content, 
                "image_path": chunk_doc.metadata["image_path"], 
                "source": chunk_doc.metadata["source"], 
                "created_at": chunk_doc.metadata["created_at"], 
                "role": chunk_doc.metadata["role"], 
            } for chunk_id, chunk_doc in enumerate(split_page)
        ]
        list_chunk_content = [
            {
                "metadata": doc
            } for doc in list_chunk_content
        ]
        return list_chunk_content

    def merge_json_data_line(self, parse_json_data, doc_file_name, doc_id, max_character=500, overlap=100):
        list_block_content = []
        list_block_images = []
        previous_block = None 
        count_content_id = 0
        for page in parse_json_data:
            page_id = page["page_id"]
            for block_obj in page["results"]:
                if "image_url" in block_obj:
                    new_image_block = self.get_block_template(doc_file_name=doc_file_name, doc_id=doc_id)
                    new_image_block["metadata"]["pgae_id"] = [page_id]
                    new_image_block["metadata"]["image_path"] = block_obj["image_url"]
                    new_image_block["metadata"]["content"] = block_obj["block_content"]
                    list_block_images.append(new_image_block)

                
                if block_obj["block_label"] == "table" or "<table>" in block_obj["block_content"]:
                    block_obj["block_content"] = self.extract_table_rows(block_obj["block_content"])

                
                if block_obj["block_label"] == "footer":
                    previous_block = block_obj.copy()
                    continue

                if block_obj["block_label"] == "header":
                    previous_block = block_obj.copy()
                    continue
                
                if previous_block:
                    if previous_block["block_content"] == "footer" and block_obj["block_content"] == "number":
                        previous_block = block_obj.copy()
                        continue

                if not len(list_block_content):
                    new_block = self.get_block_template(doc_file_name=doc_file_name, doc_id=doc_id)
                    new_block["metadata"]["content_id"] = count_content_id
                    count_content_id += 1
                    list_block_content.append(new_block.copy())

                valid, split_text = self.chunk_word_length(list_block_content[-1]["metadata"]["content"], chunk_size=max_character, overlap=overlap)
                if not valid:
                    new_block = self.get_block_template(doc_file_name=doc_file_name, doc_id=doc_id)
                    new_block["metadata"]["content_id"] = count_content_id
                    count_content_id += 1
                    list_block_content[-1]["metadata"]["content"] = split_text[0]
                    new_block["metadata"]["content"] = split_text[1]
                    list_block_content.append(new_block.copy())
                
                latest_block = list_block_content[-1].copy()
                if page_id not in latest_block["metadata"]["page_id"]:
                    latest_block["metadata"]['page_id'].append(page_id)
                # if "image_url" in block_obj:
                #     latest_block["metadata"]["image_path"].append(block_obj["image_url"])
                block_content = block_obj["block_content"]
                latest_block["metadata"]["content"] += f"\n\n{block_content}"
                list_block_content[-1] = latest_block.copy()
                previous_block = block_obj.copy()
        # list_block_content[-1]["content_id"] = list_block_content[-1]["content_id"]
        # list_block_content[-1]["content"] = list_block_content[-1]["content"]
        # with open("./data/results/document_merged_line.json", "w", encoding='utf8') as outfile:
        #     json.dump(list_block_content, outfile, indent=4, ensure_ascii=False)

        return list_block_content, list_block_images
