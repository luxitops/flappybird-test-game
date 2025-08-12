import json
import re
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain.llms import HuggingFacePipeline

SYSTEM_PROMPT = """
Eres un entrenador experto en reinforcement learning para DQN en Flappy Bird.
Analiza métricas recientes y propone CAMBIOS CONCRETOS de hiperparámetros.
Responde SOLO en formato JSON con los campos:
{"lr": float?, "gamma": float?, "eps_decay_steps": int?, "batch": int?, "target_sync": int?, "notes": "explicación breve"}

Cambia pocos parámetros por iteración y justifica brevemente en 'notes'.
"""

def build_llm(model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto")
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=256)
    return HuggingFacePipeline(pipeline=pipe)

def suggest_hyperparams(llm, metrics_dict):
    prompt = f"""{SYSTEM_PROMPT}
Métricas recientes:
{json.dumps(metrics_dict, indent=2)}
Recuerda: responde solo JSON válido.
"""
    output = llm(prompt)
    match = re.search(r"\{.*\}", output, re.S)
    if match:
        try:
            return json.loads(match.group(0))
        except:
            return {}
    return {}
