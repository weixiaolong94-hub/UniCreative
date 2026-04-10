import time
from typing import Callable
from vllm import LLM, SamplingParams
from typing import List, Callable  

class CriticAgent(object):
    def __init__(self,
                 system_prompt: str = None):
        self.system_prompt = system_prompt
        self.model = LLM(
            model="", 
            tensor_parallel_size=4, 
        )

    def call_critic(self,
            messages: str,
            top_p: float = 0.95,
            temperature: float = 1.0,
            max_length: int = 2048):

        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=int(max_length)
        )

        attempt = 0
        max_attempts = 5
        wait_time = 1

        while attempt < max_attempts:
            try:
                response = self.model.chat(messages, sampling_params)
                return response[0].outputs[0].text
            
            except Exception as e:
                print(f"Attempt {attempt+1}: VLLM call failed due to error: {e}, retrying...")

            time.sleep(wait_time)
            attempt += 1

        raise Exception("Max attempts exceeded. Failed to get a successful response.")
    
    def basic_success_check(self, response):
        if not response:
            print(response)
            return False
        else:
            return True
    
    def run(self,
            prompt: str,
            top_p: float = 0.95,
            temperature: float = 1.0,
            max_length: int = 2048,
            max_try: int = 5,
            success_check_fn: Callable = None):
        
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user","content": prompt}
        ]
        success = False
        try_times = 0

        while try_times < max_try:
            response = self.call_critic(
                messages=messages,
                top_p=top_p,
                temperature=temperature,
                max_length=max_length,
            )

            if success_check_fn is None:
                success_check_fn = lambda x: True
            
            if success_check_fn(response):
                success = True
                break
            else:
                try_times += 1
        
        return response, success

    def batch_run(self,
                  prompts: List[str], 
                  top_p: float = 0.95,
                  temperature: float = 1.0,
                  max_length: int = 20480):
        
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=int(max_length)
        )


        batch_messages = []
        for p in prompts:
            batch_messages.append([
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": p}
            ])


        outputs = self.model.chat(batch_messages, sampling_params, use_tqdm=True)
        
        results = [output.outputs[0].text for output in outputs]
        return results