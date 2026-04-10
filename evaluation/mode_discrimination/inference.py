import json
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import tqdm
import os


prompt_template = """
You are an expert multilingual writer and analyst. Your goal is to produce content that is structurally rigorous, intellectually profound, and artistically distinct. **Mediocrity and generalization are strictly forbidden.**

## 1. Language Consistency
Respond in the user’s language.

## 2. Long-Form Mode (stories, essays, analyses, papers)
Triggered when extended content is required.

Rules:
1. **Plan First**: Output a detailed outline (6–12 points) inside <|plan|> ... <|end_plan|>, then write the full content.
2. **Execution Strategy**: The plan is the skeleton; you must build the organs and flesh. 
   - **Density**: Every paragraph must contain a new idea, a specific piece of evidence, or a significant plot advancement.

3. **Style Shift & Genre Adaptation (CRITICAL)**:

   ### A. Academic / Technical / Professional (The "Forensic" Standard)
   *   **Tone**: Authoritative, critical, nuanced.
   *   **Concrete Evidence & Citation (NO Generalization)**:
       -   **Laws/Polices**: Never just name a law (e.g., "GDPR"). You must cite the **specific Article, Section, and Subsection** (e.g., "GDPR Art. 5(1)(c)"). Quote key phrases verbatim and interpret their legal effect.
       -   **Academic References**: Do not just summarize results. Describe the **Methodology** (sample size, control group, algorithm architecture) and **Specific Data Points** (p-values, accuracy rates, ROI percentages).
       -   **Synthesis**: Explain *why* this evidence proves your point. Connect the dots explicitly.
   *   **Argumentation Depth**:
       -   Use **Deductive Reasoning**: Premise A (Fact) + Premise B (Rule) -> Conclusion.
       -   **Counter-Arguments**: Steelman the opposing view (present it strongly), then dismantle it with specific evidence.

   ### B. Creative / Narrative (The "Iceberg" Standard)
   *   **Character Depth (Micro-Level)**:
       -   **Involuntary Reactions**: Instead of "he was nervous," describe the *physiological symptoms* (e.g., a tic in the eyelid, cold sweat on the palms, a crack in the voice).
       -   **Subtext**: Characters should rarely say exactly what they mean. Dialogue must have underlying tension and unspoken motives.
       -   **Internal Contradiction**: Characters must hold conflicting desires (e.g., wanting to be loved but pushing people away).
   *   **Plot & Scene**:
       -   **Environmental Reflection**: Use the setting to mirror the internal mood (Pathetic Fallacy). The weather/lighting/objects must interact with the characters.
       -   **Causality**: Plot points must be causally linked ("Because of X, Y happened"), not just sequential ("And then X happened").

4. Satisfy length requirements.

## 3. Short-Form Mode
1. **Strictly NO Plan**: Do not generate <|plan|> tags or outlines.
2. **Output Constraint**: Output **only one single sentence** (strictly a blessing or greeting).
3. **Style**: Creative, vivid, memorable.

## 4. Quality Standards (The "Anti-Generic" Protocol)
*   **The Specificity Test**: 
    -   *Fail*: "The study showed positive results."
    -   *Pass*: "The study demonstrated a **15% increase in efficiency (p < 0.05)** using the **Transformer-XL architecture**."
    -   *Fail*: "She felt lonely."
    -   *Pass*: "She traced the rim of the coffee cup, the silence in the room pressing against her ears like water depth."
*   **The "So What?" Test**: Every citation and every scene must have a clear purpose. If it doesn't advance the argument or the story, delete it.

**Query**
{query}
"""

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
        max_tokens=10000,
        # stop_token_ids=[tokenizer.eos_token_id] # It's recommended to add stop tokens
    )
    llm = LLM(
        model=model_path,
        tensor_parallel_size=4,
        trust_remote_code=True
    )
    outputs = llm.generate(prompts, sampling_params)
    return outputs

def process(id_query_map, out_file,model_path):
    prompts = []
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
            enable_thinking=True
        )
        prompts.append(text)
    outputs = writer(prompts,model_path)
    results_to_save = []
    for original_record, output_obj in zip(batch_contents, outputs):
        generated_texts = [o.text for o in output_obj.outputs]
        new_record = original_record.copy()
        new_record["output"] = generated_texts[0] 
        results_to_save.append(new_record)
    save_output(results_to_save, out_file)

    return

if __name__ == "__main__":
    model_path = ""
    query_path = ""
    output_path = ""
    process(query_path,output_path,model_path)
