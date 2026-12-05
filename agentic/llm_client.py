import json
from typing import Optional, List, Dict, Any
import torch
from transformers import pipeline
from google import genai

class LLMClientAPI:
    def __init__(self,
                 backend='gemini',
                 model='gemini-2.5-flash-lite',
                 api_key=None,
                 base_url=None,
                 temperature=0.7,
                 max_tokens=1024):
        self.backend = backend.lower()
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key
        self.base_url = base_url

        if self.backend in ['openai', 'anthropic', 'gemini']:
            self._init_api()
        elif self.backend == 'local':
            self._init_local()
        else:
            raise ValueError(f'Unknown backend: {backend}')

    def _init_api(self):
        if self.backend == 'openai':
            import openai
            # Compatible with openai>=1.0.0
            self.client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url)
        elif self.backend == 'anthropic':
            import anthropic
            self.client = anthropic.Anthropic(api_key=self.api_key, base_url=self.base_url)
        elif self.backend == 'gemini':
            # Uses modern google-genai SDK
            self.client = genai.Client(api_key=self.api_key)

    def _init_local(self):
        self._pipeline = pipeline(
            'text-generation',
            model=self.model,
            torch_dtype=torch.float32,
            device_map='auto'
        )

    def generate(self,
                 system_prompt: str,
                 user_message: Optional[str] = None,
                 messages: Optional[List[Dict[str, str]]] = None) -> str:
        
        formatted_messages = []
        if messages:
            formatted_messages = list(messages)
        if user_message:
            formatted_messages.append({'role': 'user', 'content': user_message})

        if self.backend == 'openai':
            return self._generate_openai(system_prompt, formatted_messages)
        elif self.backend == 'anthropic':
            return self._generate_anthropic(system_prompt, formatted_messages)
        elif self.backend == 'gemini':
            return self._generate_gemini(system_prompt, formatted_messages)
        elif self.backend == 'local':
            return self._generate_local(system_prompt, formatted_messages)
        raise ValueError(f'Unsupported backend: {self.backend}')

    def _generate_openai(self, system_prompt: str, messages: list) -> str:
        full_messages = [{'role': 'system', 'content': system_prompt}] + messages
        response = self.client.chat.completions.create(
            model=self.model,
            messages=full_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        return response.choices[0].message.content

    def _generate_anthropic(self, system_prompt: str, messages: list) -> str:
        # Translate schema to Anthropic Messages style (system as argument)
        response = self.client.messages.create(
            model=self.model,
            system=system_prompt,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        return response.content[0].text

    def _generate_gemini(self, system_prompt: str, messages: list) -> str:
        # Convert standard OpenAI/Anthropic dictionary format to Gemini's expected prompts
        # Let's feed the context structured as a continuous user instructions representation for text generation
        combined_prompt = f"System: {system_prompt}\n\n"
        for msg in messages:
            role = 'User' if msg['role'] == 'user' else 'Assistant'
            combined_prompt += f"{role}: {msg['content']}\n"
        
        response = self.client.models.generate_content(
            model=self.model,
            contents=combined_prompt
        )
        return response.text

    def _generate_local(self, system_prompt: str, messages: list) -> str:
        full_messages = [{'role': 'system', 'content': system_prompt}] + messages
        output = self._pipeline(
            full_messages,
            max_new_tokens=self.max_tokens,
            temperature=self.temperature
        )
        return output[0]['generated_text'][-1]['content']

    def generate_json(self, system_prompt: str, user_message: str) -> dict:
        json_prompt = (
            system_prompt + 
            '\n\nRespond with valid JSON only. No markdown formatting, no explanations.'
        )
        response = self.generate(json_prompt, user_message)
        clean = response.strip()
        if clean.startswith("```"):
            if "\n" in clean:
                clean = clean.split("\n", 1)[1]
            clean = clean.rsplit("```", 1)[0]
        return json.loads(clean)