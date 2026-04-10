import json
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import tqdm
import os
import random

prompt_template = '''
You are an expert evaluator. Your mission is to determine which of two responses is better for a given query, based on a detailed set of criteria.

**Your Internal Thought Process (You must perform this, but do not output it):**
1.  Carefully read the Query, Response A, Response B, and all Evaluation Criteria.
2.  For each criterion, mentally compare A and B, referencing the scoring rubrics to decide which is superior.
3.  After analyzing all criteria, synthesize your findings to determine the overall winner. Your decision must be definitive.

**Your Final Output:**
After completing your internal analysis, you must output ONLY the final winner in the specified JSON format. Do not include any other keys, text, explanations, or justifications.

**Query:**
{query}

**Response A:**
{response_a}

**Response B:**
{response_b}

**Evaluation Criteria:**
{criteria}

**Output Requirements:**
Return ONLY the following JSON object, containing nothing but the winner's label.
```json
{{
  "winner": "A/B"
}}
```
'''

def save_output(output, file_name):
    """
    Saves output data to a specified file in JSONL format.
    """
    with open(file_name, 'a', encoding='utf-8') as f:
        for record in output:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

def load_file(file_name):
    """
    Loads JSONL lines from a file into a list of dictionaries.
    """
    if os.path.isfile(file_name):
        with open(file_name, 'r', encoding='utf-8') as f:
            records = [json.loads(line) for line in f]
            return records, len(records)
    return [], 0


def writer(prompts,model_path):
    sampling_params = SamplingParams(
        n=1,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        max_tokens=16000,
        # stop_token_ids=[tokenizer.eos_token_id] # It's recommended to add stop tokens
    )
    llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        trust_remote_code=True
    )
    outputs = llm.generate(prompts, sampling_params)
    return outputs

def process(id_query_map, out_file,model_path):
    prompts = []
    records, existing_count = load_file(out_file)
    cnt = existing_count
    contents, input_cnt = load_file(id_query_map)


    tokenizer = AutoTokenizer.from_pretrained(model_path)
    batch_contents = contents[:] 

    for i, content in enumerate(batch_contents):
        query = content["query"]
        chosen = content["chosen"]
        reject = content["reject"]
        criteria = content["criteria"]
        if random.random() < 0.5:
            resp_a = chosen
            resp_b = reject
            winner_label = "A"
        else:
            resp_a = reject
            resp_b = chosen
            winner_label = "B"
        prompt = prompt_template.format(
                query=query,
                response_a=resp_a, 
                response_b=resp_b,
                criteria=criteria
                )
        content["response_a"] = resp_a      
        content["response_b"] = resp_b      
        content["winner_label"] = winner_label 
        messages = [
        {"role": "user", "content": prompt}
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        prompts.append(text)
    outputs = writer(prompts,model_path)
    results_to_save = []
    for original_record, output_obj in zip(batch_contents, outputs):
        generated_texts = [o.text for o in output_obj.outputs]
        new_record = original_record.copy()
        new_record["result"] = generated_texts[0] 
        results_to_save.append(new_record)
    save_output(results_to_save, out_file)

    return

if __name__ == "__main__":
    model_path = ""

    test_path = ""
    output_path = ""
    process(test_path,output_path,model_path)
