import json
import os
import glob
import re
import statistics
from collections import defaultdict

def evaluate_file(filepath):
    total_nums = 0
    correct = 0
    failures = [] 
    
    try:
        with open(filepath, "r", encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                    
                info = json.loads(line)
                query = info.get("query", "")
                label = info.get("label")
                response = info.get("output", "")

                if not label:
                    continue

                total_nums += 1
                is_current_correct = False
                

                if label == "Long":
                    if '<|plan|>' in response and "<|end_plan|>" in response:
                        is_current_correct = True
                elif label == "Short":
                    if '<|plan|>' not in response and "<|end_plan|>" not in response:
                        is_current_correct = True
                
                if is_current_correct:
                    correct += 1
                else:
                    failures.append((query, label))
                        
        if total_nums == 0:
            return 0.0, []
            
        return correct / total_nums, failures

    except Exception as e:
        print(f"处理文件 {filepath} 时出错: {e}")
        return 0.0, []

def main(query_path):
    folder_path = query_path
    output_dir = "error"
    os.makedirs(output_dir, exist_ok=True)

    files = glob.glob(os.path.join(folder_path, "*.json"))
    
    if not files:
        print(f"在 {folder_path} 文件夹下未找到 JSON 文件。")
        return


    model_acc_results = defaultdict(list)
    

    model_failure_counts = defaultdict(lambda: defaultdict(int))
    
    query_label_map = {} 

    print(f"正在处理 {folder_path} 下的 {len(files)} 个文件...\n")

    for filepath in files:
        filename = os.path.basename(filepath)
        
        match = re.match(r"(.+)_\d+\.json", filename)
        if match:
            model_name = match.group(1)
        else:
            model_name = filename.replace(".json", "")


        acc, file_failures = evaluate_file(filepath)
        

        model_acc_results[model_name].append(acc)
        

        for query, label in file_failures:
            model_failure_counts[model_name][query] += 1
            query_label_map[query] = label

    print("-" * 75)
    print(f"{'模型名称':<30} | {'运行次数':<8} | {'平均成功率':<10} | {'标准差':<10}")
    print("-" * 75)

    for model_name, acc_list in model_acc_results.items():
        if not acc_list:
            continue
        
        mean_val = statistics.mean(acc_list)
        if len(acc_list) > 1:
            stdev_val = statistics.stdev(acc_list)
        else:
            stdev_val = 0.0

        print(f"{model_name:<30} | {len(acc_list):<8} | {mean_val:.4f}     | {stdev_val:.4f}")


    for model_name, failures_dict in model_failure_counts.items():

        sorted_failures = sorted(failures_dict.items(), key=lambda item: item[1], reverse=True)

        top_failures = sorted_failures[:50]
        
        # 3. 构造输出数据
        output_data = []
        for rank, (query, count) in enumerate(top_failures, 1):
            output_data.append({
                "rank": rank,
                "query": query,
                "label": query_label_map.get(query, "Unknown"),
                "failure_count": count,
                "total_runs": len(model_acc_results[model_name])
            })
            
        safe_model_name = re.sub(r'[\\/*?:"<>|]', "", model_name)
        output_filename = os.path.join(output_dir, f"top_error_{safe_model_name}.json")
        
        with open(output_filename, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=4, ensure_ascii=False)


    print("\n所有处理完成。")

if __name__ == "__main__":
    query_path = "easy/output"
    main(query_path)