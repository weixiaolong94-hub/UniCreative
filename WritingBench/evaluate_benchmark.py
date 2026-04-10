import json
import os
import argparse
import jsonlines
from tqdm import tqdm
from prompt import evaluate_system, evaluate_prompt
from evaluator import ClaudeAgent, CriticAgent
import re
from typing import List, Callable 

EVAL_TIMES = 1

class EvalAgent(object):
    def __init__(self, agent):
        self.agent = agent
    
    
    def success_check_fn_score(self, response):
        try:
            result = json.loads(response.strip('json|```'))
        except json.JSONDecodeError:
            return False
        valid_score_values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        if "score" not in result or "reason" not in result:
            return False
        if result["score"] not in valid_score_values:
            return False
        return True

    
    def parse_single_response(self, response_str):
        success = self.success_check_fn_score(response_str)
        if success:
            return json.loads(response_str.strip('json|```')), True
        
        
        try:
            cleaned_response = response_str.strip('json|```')
            score_match = re.search(r'"score"\s*:\s*(\d+)', cleaned_response)
            reason_match = re.search(r'"reason"\s*:\s*"(.*)"\s*}', cleaned_response, re.DOTALL)
            
            if score_match and reason_match:
                score = int(score_match.group(1))
                reason = reason_match.group(1).replace('"', '\\"')
                fixed_json_str = f'{{"score": {score}, "reason": "{reason}"}}'
                return json.loads(fixed_json_str), True
        except:
            pass
        
        return None, False


    def batch_generate_score(self, task_batch):

        plan_pattern = re.compile(r"<\|plan\|>.*?<\|end_plan\|>", re.DOTALL)
        prompts = []
        for task in task_batch:
            raw_resp = task["response"].split("</think>")[-1].strip()
            clean_resp = plan_pattern.sub("", raw_resp).strip()
            prompt_data = {
                "query": task["query"],
                "response": clean_resp,
                "criteria": task["criteria"],
            }
            prompts.append(evaluate_prompt.format(**prompt_data))


        final_results = [None] * len(prompts)
        pending_indices = list(range(len(prompts))) 
        
        retry = 0
        max_retries = 3
        
        while pending_indices and retry < max_retries:
            current_prompts = [prompts[i] for i in pending_indices]
            print(f"Batch run retry {retry}: processing {len(current_prompts)} items...")
            responses = self.agent.batch_run(current_prompts)
            
            new_pending_indices = []
            
            for idx, resp_str in zip(pending_indices, responses):
                parsed_json, success = self.parse_single_response(resp_str)
                if success:
                    final_results[idx] = parsed_json
                else:
                    new_pending_indices.append(idx) 
            
            pending_indices = new_pending_indices
            retry += 1

        for i in pending_indices:
            print(f"Failed to generate score for item {i} after retries.")
            final_results[i] = {"score": -1, "reason": "Generation failed"}

        return final_results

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

def load_query_criteria(jsonl_file_path):
    """
    Loads criteria from a JSONL file into a dictionary.
    """
    data_list = {}
    with jsonlines.open(jsonl_file_path) as reader:
        for obj in reader:
            data_list[obj['index']] = {}
            data_list[obj['index']]['query'] = obj['query']
            data_list[obj['index']]['criteria'] = obj['checklist']
    return data_list

def process(agent, input_file, out_file, id_query_criteria_map):
    """
    Processes input files through the evaluation agent, producing scores and saving results.
    """
    records, existing_count = load_file(out_file)
    cnt = existing_count
    contents, input_cnt = load_file(input_file)
    with tqdm(total=input_cnt, initial=0, desc=f"Processing {input_file.split('/')[-1]}") as pbar:
        for i, content in enumerate(contents):
            if i < existing_count:
                pbar.update()
                continue
            
            data = {
                "index": content["index"],
                "scores": {}
            }

            query = id_query_criteria_map[content["index"]]['query']
            criteria = id_query_criteria_map[content["index"]]['criteria']

            with tqdm(total=len(criteria) * EVAL_TIMES, desc=f"Data ID {content['index']} Progress", leave=False) as internal_pbar:
                for c in criteria:
                    if c["name"] not in criteria:
                        data["scores"][c["name"]] = []
                    while len(data["scores"][c["name"]]) < EVAL_TIMES:
                        score = agent.generate_score(content, query, c)
                        data["scores"][c["name"]].append(score)
                        internal_pbar.update(1)

            save_output([data], out_file)
            cnt += 1
            pbar.update()

        print(f"CNT: {cnt}")

    return


def batch_process(agent, input_file, out_file, id_query_criteria_map):
    records, existing_count = load_file(out_file)
    contents, input_cnt = load_file(input_file)
    
    processed_indices = set([r['index'] for r in records])
    
    print(f"Total inputs: {input_cnt}, Already processed: {len(processed_indices)}")
    
    with open(out_file, 'a', encoding='utf-8') as f_out:
        
        current_batch_inputs = []
        accumulate_step = 10 
        
        for i, content in enumerate(tqdm(contents, desc="Batch Processing")):
            if content["index"] in processed_indices:
                continue
                
            query = id_query_criteria_map[content["index"]]['query']
            criteria_list = id_query_criteria_map[content["index"]]['criteria']
            
            row_results = {
                "index": content["index"],
                "scores": {}
            }
            
            row_tasks = []
            row_criteria_names = []
            
            for c in criteria_list:
                for _ in range(EVAL_TIMES):
                    task = {
                        "response": content["response"],
                        "query": query,
                        "criteria": c
                    }
                    row_tasks.append(task)
                    row_criteria_names.append(c["name"])
            
            current_batch_inputs.append({
                "base_data": row_results,
                "tasks": row_tasks,
                "criteria_names": row_criteria_names
            })
            
            if len(current_batch_inputs) >= accumulate_step or i == len(contents) - 1:
                flat_tasks = []
                for item in current_batch_inputs:
                    flat_tasks.extend(item["tasks"])
                
                if not flat_tasks:
                    current_batch_inputs = []
                    continue

                flat_results = agent.batch_generate_score(flat_tasks)
                
                cursor = 0
                output_lines = []
                
                for item in current_batch_inputs:
                    num_tasks = len(item["tasks"])
                    item_results = flat_results[cursor : cursor + num_tasks]
                    cursor += num_tasks
                    
                    for c_name, res in zip(item["criteria_names"], item_results):
                        if c_name not in item["base_data"]["scores"]:
                            item["base_data"]["scores"][c_name] = []
                        item["base_data"]["scores"][c_name].append(res)
                    
                    output_lines.append(item["base_data"])
                

                for line in output_lines:
                    f_out.write(json.dumps(line, ensure_ascii=False) + '\n')
                
                f_out.flush() 
                current_batch_inputs = [] 

    print("Batch processing finished.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Process lines from an input file.")
    parser.add_argument("--evaluator", default='critic',  help="Choose the scoring model to use: 'claude' or 'critic'.")
    parser.add_argument("--query_criteria_file", default='', type=str, help="Path to the query and criteria file.")
    parser.add_argument("--input_file", default='', type=str, help="Path to the input file.")
    parser.add_argument("--output_file", default='', type=str, help="Path to the output file.")

    args = parser.parse_args()

    id_query_criteria_map = load_query_criteria(args.query_criteria_file)

    if args.evaluator == 'claude':

        print("Using Claude Agent (Serial Processing)...")
        agent = EvalAgent(ClaudeAgent(system_prompt=evaluate_system))
        process(agent, args.input_file, args.output_file, id_query_criteria_map)
    else:

        print("Using Critic Agent (Batch Processing with vLLM)...")

        critic_instance = CriticAgent(system_prompt=evaluate_system)
        

        if not hasattr(critic_instance, 'batch_run'):
             raise AttributeError("CriticAgent class in evaluator.py must implement 'batch_run' method for batch processing.")
             
        agent = EvalAgent(critic_instance)
        batch_process(agent, args.input_file, args.output_file, id_query_criteria_map)
