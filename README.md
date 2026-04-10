

<div align="center">

<h1>UniCreative: Unifying Long-form Logic and Short-form Sparkle via
Reference-Free Reinforcement Learning</h1>

</div>

<p align="center">
  📃 <a href="https://arxiv.org/abs/2604.05517" target="_blank">[Paper]</a> • 🤗 <a href="https://huggingface.co/UniCreative1" target="_blank">[Model]</a>
</p>

<p align="center">
  🎉 This paper has been accepted by <strong>ACL 2026 Findings</strong>!
</p>

This is the official repository for the paper **"UniCreative: Unifying Long-form Logic and Short-form Sparkle via Reference-Free Reinforcement Learning"**.

<div align="center">
    <img src="./figure/paper.jpg" width="90%" height="auto" />
    <br>
    <em>Figure: The UniCreative Framework combining Adaptive Generation Modes and Reference-Free ACPO Training.</em>
</div>

## Key Features 🌟

This project introduces **UniCreative**, a unified framework that reconciles the inherent tension between global coherence in long-form narratives and local expressiveness in short-form creative texts. Our core contributions are:

*   **🎭 Dual-Mode Adaptive Generation:** UniCreative enables models to autonomously switch between two distinct cognitive processes based on task complexity:
    1.  **Plan-then-Write Mode:** For long-context tasks (e.g., novels), enforcing macroscopic structural integrity via an explicit outline stage.
    2.  **Direct Generation Mode:** For short-context tasks (e.g., poetry, slogans), prioritizing instantaneous linguistic vibrancy ("sparkle") without rigid planning constraints.

*   **⚖️ AC-GenRM (Adaptive Criteria Generative Reward Model):** A novel evaluator that moves beyond static scoring. It dynamically synthesizes query-specific evaluation criteria (e.g., prioritizing "Plot Twist" for stories vs. "Conciseness" for slogans) and performs debiased pairwise ranking, achieving **80.7% agreement** with expert judges.

*   **🚀 ACPO (Adaptive Constraint Preference Optimization):** A reference-free reinforcement learning algorithm that optimizes the policy without Ground-Truth references. It leverages:
    *   **Self-Play Curriculum:** Bootstrapped relative rewards from the model's own generations.
    *   **Paradigm-Aware Constraints:** Penalties for "Myopia" in long texts and "Over-determination" in short texts.
    *   **Adaptive Length Regularization:** Preventing content collapse or verbosity.

*   **🧠 Emergent Meta-Cognition:** Without explicit supervision on *when* to plan, the model learns to autonomously differentiate between tasks requiring rigorous logic and those favoring creative spontaneity, scaling effectively with model size (Qwen3-4B/8B).

*   **🏆 SOTA Performance:** Our Qwen3-8B model trained with UniCreative significantly outperforms larger baselines (e.g., Llama-3.3-70B, Qwen-2.5-72B) on **WritingBench** (Long-form) and **Blessing** (Short-form) benchmarks.

## Getting Started 🔥

### Install Dependencies

Run the following command to install the required dependencies for Reward Modeling and Policy Optimization. We rely on `vllm` for efficient rollout generation and `deepspeed` for training.

```bash
# Basic dependencies
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1
pip install vllm==0.6.5 transformers accelerate datasets deepspeed==0.16.2

# Install LLaMA-Factory (For Step 1: AC-GenRM SFT)
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e ".[metrics]"
cd ..

# For Training (DeepSpeed & Optimization)
pip install deepspeed==0.16.2
pip install flash-attn --no-build-isolation
```

### Project Structure

```
.
├── dataset/                       # 📚 Data Hub: Stores all datasets for SFT and RL phases
│   ├── criteria/                  #   ├── Data for training the Criteria Generator (Critic Model)
│   │   └── criteria_model_data.json
│   ├── genrm/                     #   ├── Preference data for training AC-GenRM
│   │   └── genrm_data.json
│   └── rl_data/                   #   ├── Mixed long/short RL training data (Parquet format)
│       ├── train.parquet          #   │   ├── Training split
│       └── test.parquet           #   │   └── Test split
│
├── evaluation/                    # 📊 Benchmarks & Analysis
│   ├── genrm/                     #   ├── Scripts to evaluate AC-GenRM performance
│   │   ├── test_data/             #   │   ├── Test sets (LitBench, Blessing)
│   │   ├── llm_judge.py           #   │   ├── Meta-judge implementation (e.g., GPT-4)
│   │   └── calc_metrics.py        #   │   └── Metric calculation script
│   └── mode_discrimination/       #   ├── "Meta-Cognition" Benchmark (Easy/Hard subsets)
│       ├── easy/                  #   │   ├── Unambiguous instruction set & model outputs
│       ├── hard/                  #   │   ├── Complex instruction set & model outputs
│       ├── acc.py                 #   │   ├── Accuracy calculation for mode switching
│       └── inference.py           #   │   └── Generation script for discrimination tasks
│
├── scripts/                       # 🛠️ Training Configurations & Launchers
│   ├── genrm_*_sft.yaml           #   ├── SFT configs for training AC-GenRM (0.6B - 8B)
│   ├── criteria_8b_sft.yaml       #   ├── SFT config for the Criteria Critic Model
│   └── qwen3_*_rl.sh              #   ├── Bash scripts to launch ACPO RL training
│
├── verl/                          # 🚀 RL Framework Integration (VolcEngine RL)
│   └── reward.py                  #   ├── Implementation of ACPO Rewards (R_rel, R_struct, R_len)
│
├── WritingBench/                  # 📝 WritingBench Evaluation Scripts
│   ├── benchmark_query/           #   ├── Benchmark queries
│   ├── evaluator/                 #   ├── Evaluation modules
│   ├── generate_response.py       #   ├── Response generation script
│   ├── evaluate_benchmark.py      #   ├── Benchmark evaluation script
│   ├── calculate_scores.py        #   ├── Score calculation script
│   └── prompt.py                  #   ├── Prompt templates
│
└── figure/                        # 🖼️ Assets
    └── paper.jpg                  #   ├── Project Overview
```
> [!NOTE]
> **Dataset & Model Availability:** The `dataset/` folder contains **3-case samples** to illustrate the data format. All full datasets and model checkpoints are available at 🤗 **[https://huggingface.co/UniCreative1](https://huggingface.co/UniCreative1)**.
---

### Running the Experiments

The UniCreative training pipeline consists of two main stages: training the Adaptive Criteria Reward Model (AC-GenRM) and then optimizing the Policy via ACPO.

#### Step 1: Train AC-GenRM (Critic & Judge) ⚖️

Before running RL, we need a robust evaluator. AC-GenRM is fine-tuned to first generate evaluation criteria based on the prompt, and then perform pairwise ranking.

**Data Preparation:**
Ensure `dataset/genrm` is populated.

**Execution:**
```bash
# Trains Qwen3-8B as the Generative Reward Model
 llamafactory-cli train ./scripts/genrm_8b_sft.yaml
```

#### Step 2: Reference-Free RL with ACPO 🚀

This step optimizes the policy model using the **Adaptive Constraint Preference Optimization (ACPO)** algorithm. It uses the frozen AC-GenRM from Step 1 to provide feedback on the model's self-generated outputs.

**Configuration (`scripts/qwen3_4b_rl.sh`):**
*   `--reward_model_path`: Path to the checkpoint from Step 1.
*   `--prompts_path`: Path to `dataset/rl_data` (contains mixed long/short queries in Parquet format).

**Execution:**
```bash
cd scripts
sh qwen3_4b_rl.sh
```

*Note: This process utilizes Group Relative Policy Optimization (GRPO) logic to eliminate the need for a separate value model, saving VRAM.*

#### Step 3: Evaluation 📊

We provide scripts to evaluate the model on **LitBench**, **Blessing**, **WritingBench**, and the **Mode Discrimination Benchmark**.

```bash
# Evaluate AC-GenRM
cd ./evaluation/genrm
python criteria_inference.py --query_path path --output_path path  --model_path path
python genrm_inference.py
python calc_metrics.py

# Evaluate Mode Switching Accuracy
cd ./evaluation/mode_discrimination
python acc.py --query_path easy/output

```

#### WritingBench Evaluation 📝

We provide scripts for **WritingBench** (Long-form) evaluation in the `WritingBench/` folder. For the complete WritingBench evaluation pipeline, please refer to the official repository: [https://github.com/X-PLUG/WritingBench](https://github.com/X-PLUG/WritingBench).

```bash
# Generate model responses on WritingBench
cd ./WritingBench
python generate_response.py

# Run evaluation
python evaluate_benchmark.py

# Calculate final scores
python calculate_scores.py
```

### Key Hyperparameters

| Parameter | Value | Description |
| :--- | :--- | :--- |
| $\beta_s$ | 5.0 | Structural constraint penalty for mode mismatch |
| $\gamma$ | 5.0 | Maximum length regularization penalty cap |
| $\beta_{KL}$ | 0.001 | KL divergence coefficient to maintain fluency |
| $G$ | 6 | Group size for relative advantage estimation |
| Max Prompt Len | 8192 | To accommodate long-form context |
| Max Gen Len | 4096 | To allow sufficient space for planning |



## Citation

If you find this work useful, please cite our paper:

```bibtex
@misc{wei2026unicreativeunifyinglongformlogic,
      title={UniCreative: Unifying Long-form Logic and Short-form Sparkle via Reference-Free Reinforcement Learning},
      author={Xiaolong Wei and Zerun Zhu and Simin Niu and Xingyu Zhang and Peiying Yu and Changxuan Xiao and Yuchen Li and Jicheng Yang and Zhejun Zhao and Chong Meng and Long Xia and Daiting Shi},
      year={2026},
      eprint={2604.05517},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2604.05517},
}
```

## Acknowledgement

We thank the developers of [LitBench](https://github.com/drfein/LitBench/tree/main), [WritingBench](https://github.com/X-PLUG/WritingBench), and [verl](https://github.com/volcengine/verl) for their open-source contributions.