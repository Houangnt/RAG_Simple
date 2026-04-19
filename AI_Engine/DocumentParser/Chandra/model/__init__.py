from typing import List

from AI_Engine.DocumentParser.Chandra.model.hf import load_model, generate_hf
from AI_Engine.DocumentParser.Chandra.model.schema import BatchInputItem, BatchOutputItem
from AI_Engine.DocumentParser.Chandra.model.vllm import generate_vllm
from AI_Engine.DocumentParser.Chandra.utils.output import parse_markdown, parse_html, parse_chunks, extract_images


class InferenceManager:
    def __init__(self, model_path: str, device: str, method: str = "vllm"):
        assert method in ("vllm", "hf"), "method must be 'vllm' or 'hf'"
        self.method = method

        if method == "hf":
            self.model = load_model(model_path)
        else:
            self.model = None
        self.device = device

        self.vllm_server ="http://10.0.0.17:8005/v1"
        self.vllm_port = 0 
        self.vllm_model_name = "None"
        self.vllm_api_key = "EMPTY"

    def set_vllm_server(self, vllm_server, vllm_port, vllm_model_name, vllm_api_key):
        self.vllm_server = vllm_server
        self.vllm_port = vllm_port
        self.vllm_model_name = vllm_model_name
        self.vllm_api_key = vllm_api_key

    def generate(
        self, batch: List[BatchInputItem], max_output_tokens=None, **kwargs
    ) -> List[BatchOutputItem]:
        output_kwargs = {}
        if "include_images" in kwargs:
            output_kwargs["include_images"] = kwargs.pop("include_images")
        if "include_headers_footers" in kwargs:
            output_kwargs["include_headers_footers"] = kwargs.pop(
                "include_headers_footers"
            )

        if self.method == "vllm":
            results = generate_vllm(
                self.vllm_api_key,
                self.vllm_server, 
                self.vllm_model_name,
                batch, max_output_tokens=max_output_tokens, **kwargs
            )
        else:
            results = generate_hf(
                batch, self.model, device=self.device, max_output_tokens=max_output_tokens, **kwargs
            )

        output = []
        for result, input_item in zip(results, batch):
            chunks = parse_chunks(result.raw, input_item.image)
         
            output.append(
                BatchOutputItem(
                    markdown=parse_markdown(result.raw, **output_kwargs),
                    html=parse_html(result.raw, **output_kwargs),
                    chunks=chunks,
                    raw=result.raw,
                    page_box=[0, 0, input_item.image.width, input_item.image.height],
                    token_count=result.token_count,
                    images=extract_images(result.raw, chunks, input_item.image),
                    error=result.error,
                )
            )
        return output
