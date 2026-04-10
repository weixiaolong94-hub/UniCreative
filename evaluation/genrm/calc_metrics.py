import json
import re
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def get_metrics(file_path):
    y_true = []
    y_pred = []

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line)
                truth = data.get("winner_label")
                raw_res = data.get("result")
                
                if not truth or not raw_res: continue
                
                match = re.search(r'"winner"\s*:\s*"(A|B)"', raw_res, re.IGNORECASE)
                if match:
                    y_true.append(truth)
                    y_pred.append(match.group(1).upper())
            except:
                continue

    if not y_true:
        print("no valid data")
        return

    acc = accuracy_score(y_true, y_pred)
    p = precision_score(y_true, y_pred, average='macro', zero_division=0)
    r = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

    print("-" * 30)
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {p:.4f}")
    print(f"Recall: {r:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print("-" * 30)

if __name__ == "__main__":
    path = ""
    get_metrics(path)