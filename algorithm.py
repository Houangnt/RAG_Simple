from AI_Engine import DocumentEmbedding, ChandraDocumentParser, QDrantDatabase
from datetime import datetime, timezone
from qdrant_client import QdrantClient, models
from sklearn.metrics.pairwise import cosine_similarity
from utils.extension import *
from utils.system_prompt import *
from utils.utils import *
import os 
from openai import OpenAI
import re
import numpy as np
import json 

class Algorithm():
    def __init__(self, config):
        self.config = config
        if self.config["document_parser"]["version"] == "chandra":
            self.doc_parser = ChandraDocumentParser(model_path=self.config["document_parser"]["chandra"]["model_path"], 
            device=self.config["document_parser"]["chandra"]["device"])
        elif self.config["document_parser"]["version"] == "chandra_vllm":
            self.doc_parser = ChandraDocumentParser(model_path=self.config["document_parser"]["chandra"]["model_path"], 
            device=self.config["document_parser"]["chandra"]["device"])
            self.doc_parser.engine.set_vllm_server(
                vllm_server=self.config["document_parser"]["chandra_vllm"]["host"], 
                vllm_port=self.config["document_parser"]["chandra_vllm"]["port"], 
                vllm_model_name=self.config["document_parser"]["chandra_vllm"]["model_name"], 
                vllm_api_key=self.config["document_parser"]["chandra_vllm"]["api_key"])

        sparse_model_name = self.config["document_sparse_embedding"]["version"]
        dense_model_name = self.config["document_dense_embedding"]["version"]
        self.doc_embedding = DocumentEmbedding(
            sparse_model_name=self.config["document_sparse_embedding"][sparse_model_name]["model_name"], 
            sparse_model_path=self.config["document_sparse_embedding"][sparse_model_name]["model_path"], 
            sparse_model_device=self.config["document_sparse_embedding"][sparse_model_name]["device"],
            dense_model_name=self.config["document_dense_embedding"][dense_model_name]["model_name"], 
            dense_model_path=self.config["document_dense_embedding"][dense_model_name]["model_path"], 
            dense_model_device=self.config["document_dense_embedding"][dense_model_name]["device"]) 
        print("dense model device ", self.config["document_dense_embedding"][dense_model_name]["device"])
        
        if self.config["document_database"]["version"] == "qdrant":
            self.doc_database = QDrantDatabase(
                db_host=self.config["document_database"]["qdrant"]["host"],
                db_port=self.config["document_database"]["qdrant"]["port"]
            )

        if self.config["generate_llm"]["version"] == "qwen":
            self.llm_client = OpenAI(
                base_url=self.config["generate_llm"]["qwen"]["host"], 
                api_key=self.config["generate_llm"]["qwen"]["api_key"]
            )
            self.llm_model_name = self.config["generate_llm"]["qwen"]["model_name"]
