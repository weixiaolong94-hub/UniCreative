import json
import os
from panda_llm import run
import tqdm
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


def clean_json_string(json_str):
    if json_str.startswith("```json"):
        json_str = json_str[7:] 
    if json_str.endswith("```"):
        json_str = json_str[:-3] 
    return json_str.strip()

def make_input_data(input_path,output_path):
    current_id = 1
    with open(input_path, 'r') as f:
        for line in tqdm.tqdm(f.readlines()):
            data = json.loads(line)
            query = data["query"]
            chosen = data["chosen"]
            reject = data["reject"]
            criteria = data["criteria"]
            if random.random() < 0.5:
                resp_a = chosen
                resp_b = reject
                winner_label = "A"
            else:
                resp_a = reject
                resp_b = chosen
                winner_label = "B"
            prompt_body = prompt_template.format(
                    query=query,
                    response_a=resp_a, 
                    response_b=resp_b,
                    criteria=criteria
                    )
    
            system = [{"role": "system", "content": ""}, {"role": "user", "content": ""}]
            system[-1]['content'] = prompt_body
            model_response = run(system=system, prompt=prompt_body)
            d = {"query":query,"chosen":chosen,"reject":reject,"criteria":criteria,"response_a":resp_a,
            "response_b":resp_b,"winner_label":winner_label,"result":model_response}
            with open(output_path, 'a+', encoding='utf8') as fw:
                fw.write(json.dumps(d,ensure_ascii=False)+'\n')


if __name__ == '__main__':
    input_path = ""

    output_path = ""
    make_input_data(input_path,output_path)

    
    
