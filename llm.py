"""Qwen2.5 en local, enveloppé dans l'interface ChatModel de LangChain (avec appels d'outils)."""
import json
import re
import uuid

import torch
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, convert_to_openai_messages
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELE = "Qwen/Qwen2.5-1.5B-Instruct"


def _aplatir(message):
    """Met un message LangChain au format attendu par le gabarit de Qwen."""
    contenu = message.get("content") or ""
    if isinstance(contenu, list):  # les outils MCP renvoient une liste de blocs
        contenu = "\n".join(b.get("text", "") for b in contenu if isinstance(b, dict))
    message = {**message, "content": contenu}
    for appel in message.get("tool_calls") or []:
        if isinstance(appel["function"]["arguments"], str):
            appel["function"]["arguments"] = json.loads(appel["function"]["arguments"])
    return message


class QwenLocal(BaseChatModel):
    tok: object = None
    modele: object = None
    max_tokens: int = 200

    def __init__(self, **kw):
        super().__init__(**kw)
        self.tok = AutoTokenizer.from_pretrained(MODELE)
        self.modele = AutoModelForCausalLM.from_pretrained(MODELE, dtype=torch.float32).eval()

    @property
    def _llm_type(self):
        return "qwen-local"

    def bind_tools(self, tools, **kw):
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], **kw)

    @torch.no_grad()
    def _generate(self, messages, stop=None, run_manager=None, tools=None, tool_choice=None, **kw):
        prompt = self.tok.apply_chat_template(
            [_aplatir(m) for m in convert_to_openai_messages(messages)],
            tools=tools, add_generation_prompt=True, tokenize=False)
        # Appel obligatoire : on amorce la balise, le modèle choisit l'outil et ses arguments.
        amorce = "<tool_call>\n" if tools and tool_choice == "required" else ""
        x = self.tok(prompt + amorce, return_tensors="pt")
        y = self.modele.generate(**x, max_new_tokens=self.max_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None)
        texte = amorce + self.tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True)

        appels = []
        for bloc in re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", texte, re.S):
            try:
                a = json.loads(bloc)
                appels.append({"name": a["name"], "args": a.get("arguments", {}),
                               "id": uuid.uuid4().hex[:8]})
            except (json.JSONDecodeError, KeyError):
                pass  # appel mal formé : ignoré
        texte = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", texte, flags=re.S).strip()
        return ChatResult(generations=[ChatGeneration(message=AIMessage(texte, tool_calls=appels))])
