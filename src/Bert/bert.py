from transformers import BertModel, BertTokenizer
import torch
from typing import Dict, Any

class BertEncoder:
    def __init__(self, model_name: str = "bert-base-uncased", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self.tokenizer = None
        self.model = None
        self._load_model()

    def _load_model(self):
        try:
            self.tokenizer = BertTokenizer.from_pretrained(self.model_name)
            self.model = BertModel.from_pretrained(self.model_name)
            self.model.to("cpu") # type: ignore

        except Exception as e:
            print(f"Error loading BERT components: {e}")
            self.tokenizer = None
            self.model = None

    def encode(self, text: str,**kwargs) -> Dict[str, Any]:
        if not self.model or not self.tokenizer:
            raise RuntimeError("Model or Tokenizer has not been loaded correctly.")
        encoded_input = self.tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model(**encoded_input)
        return {
            "input_ids": encoded_input['input_ids'].tolist(),
            "attention_mask": encoded_input['attention_mask'].tolist(),
            "last_hidden_states": outputs.last_hidden_state.tolist(),
            **kwargs
        }

