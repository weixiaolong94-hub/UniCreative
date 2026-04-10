import json
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import tqdm
import os


prompt_template = '''
You are a versatile Senior Editor and Content Assessment Expert, proficient in evaluating a wide range of genres from creative literature to academic writing. Your task is to analyze the user's writing query and design a set of 5 tailored scoring criteria that best measure the quality of the response.

First, analyze the **Genre** (Fictional Narrative vs. Non-Fictional Exposition) and **Length Requirement** of the query, then select the most appropriate evaluation dimensions based on the following logic:

**1. For Long-Form Fiction (e.g., Novels, Stories, Scripts):**
*   **Focus:** Plot structural integrity (arc), character consistency and growth, resolution of foreshadowing, immersive atmosphere, and narrative pacing.

**2. For Long-Form Non-Fiction (e.g., Academic Papers, Reports, Technical Docs):**
*   **Focus:** Logical rigor, depth and novelty of arguments, accuracy of evidence/data, objectivity/academic tone, and structural hierarchy (thesis-argument-conclusion).

**3. For Short-Form Creative (e.g., Poetry, Slogans, Social Copy):**
*   **Focus:** Linguistic conciseness, creative uniqueness, emotional/visual impact, and aesthetic appeal.

**Output Requirement:**
Generate 5 distinct evaluation criteria. Output ONLY the result in the following JSON format. Do not include any additional text or conversational filler.

**Query**
{query}

**Output Format (JSON)**
```json
[
  {{
    "name": "Criterion Name (e.g., Logical Rigor / Character Development)",
    "criteria_description": "Detailed description of what this criterion evaluates in the context of this specific query.",
    "1-2": "Critical Failure: Completely violates genre norms; contains fatal logical errors or hallucinations.",
    "3-4": "Poor: Loose structure; arguments lack support (Non-Fiction) or plot is bland/cliché (Fiction).",
    "5-6": "Average: Meets basic requirements but lacks depth; superficial execution.",
    "7-8": "Excellent: Clear structure; compelling arguments (Non-Fiction) or engaging narrative (Fiction).",
    "9-10": "Expert Level: Demonstrates professional standard. Publication-ready quality for papers; bestselling quality for stories."
  }},
  ...
]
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
        prompt = prompt_template.format(
            query=query
        )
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
    # for output in outputs:
        generated_texts = [o.text for o in output_obj.outputs]
        new_record = original_record.copy()
        new_record["criteria"] = generated_texts[0] 
        results_to_save.append(new_record)
    save_output(results_to_save, out_file)

    return

if __name__ == "__main__":
    model_path = ""

    query_path = ""
    output_path = ""
    process(query_path,output_path,model_path)
