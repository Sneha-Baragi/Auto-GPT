import json
import time
import numpy as np
from scipy import stats
from collections import defaultdict
from groq import Groq
from rouge_score import rouge_scorer as rs

# Import the key from our backend instead of hardcoding
from moe_backend import run_spegam, GROQ_API_KEY 

client = Groq(api_key=GROQ_API_KEY)

# ==========================================
# ANSWER EXTRACTOR
# ==========================================
def extract_final_answer(synthesis: str, question: str) -> str:
    try:
        resp = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": f"""Question: {question}
Research Report: {synthesis[:1500]}

Extract ONLY the direct, concise answer to the question.
One phrase or sentence maximum. No explanation. No preamble."""}],
            temperature=0.0,
            max_tokens=50
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"Extractor failed: {e}")
        return synthesis[:100]

# ==========================================
# METRICS
# ==========================================
def calculate_metrics(target: str, prediction: str) -> dict:
    t = target.lower().strip()
    p = prediction.lower().strip()

    # Exact Match
    em = 1.0 if t == p else 0.0

    # Token F1 (official HotpotQA metric)
    t_tokens = set(t.split())
    p_tokens = set(p.split())
    overlap = t_tokens & p_tokens

    if not overlap:
        f1 = 0.0
    else:
        precision = len(overlap) / len(p_tokens)
        recall = len(overlap) / len(t_tokens)
        f1 = 2 * precision * recall / (precision + recall)

    # ROUGE-L
    scorer = rs.RougeScorer(['rougeL'], use_stemmer=True)
    rouge = scorer.score(t, p)['rougeL'].fmeasure

    return {
        "em": round(em, 4),
        "f1": round(f1, 4),
        "rouge_l": round(rouge, 4)
    }

def confidence_interval(scores: list) -> tuple:
    if len(scores) < 2:
        return (0.0, 0.0)
    ci = stats.t.interval(
        0.95,
        len(scores) - 1,
        loc=np.mean(scores),
        scale=stats.sem(scores)
    )
    return (round(ci[0], 4), round(ci[1], 4))

# ==========================================
# MAIN BENCHMARK
# ==========================================
def run_benchmark():
    print("\n" + "="*60)
    print("SPEGAM HOTPOTQA BENCHMARK — 50 Questions")
    print("="*60 + "\n")

    with open('hotpot_samples.json', 'r') as f:
        samples = json.load(f)

    results = []
    
    # Separate trackers for bridge vs comparison
    by_type = {
        "bridge": defaultdict(list),
        "comparison": defaultdict(list)
    }
    overall = defaultdict(list)

    for i, sample in enumerate(samples):
        q_type = sample.get("type", "bridge")
        print(f"\n[{i+1}/50] [{q_type.upper()}] {sample['question'][:75]}")

        synthesis = ""
        steps = 0
        repairs = 0
        evolutions = 0

        start = time.time()
        try:
            for event in run_spegam(sample['question']):
                if event["type"] == "step_done":
                    steps += 1
                elif event["type"] == "synthesis":
                    synthesis += event["text"]
                elif event["type"] == "thought":
                    text = event.get("text", "")
                    if "Repair" in text:
                        repairs += 1
                    if "Evolving" in text:
                        evolutions += 1
        except Exception as e:
            print(f"  Agent failed: {e}")
            synthesis = ""

        elapsed = time.time() - start

        predicted = extract_final_answer(synthesis, sample['question'])
        metrics = calculate_metrics(sample['answer'], predicted)

        # Track metrics
        for k, v in metrics.items():
            by_type[q_type][k].append(v)
            overall[k].append(v)

        overall["time"].append(elapsed)
        overall["steps"].append(steps)
        overall["repairs"].append(repairs)
        overall["evolutions"].append(evolutions)

        status = "✅" if metrics["em"] == 1.0 else f"F1:{metrics['f1']:.2f}"
        print(f"  {status} | Target: {sample['answer'][:40]} | Got: {predicted[:40]}")
        print(f"  Steps: {steps} | Repairs: {repairs} | Evolutions: {evolutions} | Time: {elapsed:.1f}s")

        results.append({
            "id": sample["id"],
            "type": q_type,
            "question": sample["question"],
            "target": sample["answer"],
            "predicted": predicted,
            "metrics": metrics,
            "steps": steps,
            "repairs": repairs,
            "evolutions": evolutions,
            "time_seconds": round(elapsed, 2)
        })

        # Save after every question — safe against crashes
        with open('benchmark_log.json', 'w') as f:
            json.dump(results, f, indent=2)

    # ==========================================
    # FINAL REPORT
    # ==========================================
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)

    print("\n### Overall (n=50)")
    for metric in ["em", "f1", "rouge_l"]:
        scores = overall[metric]
        mean = np.mean(scores) * 100
        ci = confidence_interval(scores)
        print(f"  {metric.upper():<10}: {mean:.2f}% (95% CI: {ci[0]*100:.1f}–{ci[1]*100:.1f}%)")

    print(f"  Avg Steps   : {np.mean(overall['steps']):.1f}")
    print(f"  Avg Repairs : {np.mean(overall['repairs']):.1f}")
    print(f"  Avg Evols   : {np.mean(overall['evolutions']):.1f}")
    print(f"  Avg Time    : {np.mean(overall['time']):.1f}s")

    print("\n### By Question Type")
    for q_type in ["bridge", "comparison"]:
        data = by_type[q_type]
        if not data["f1"]:
            continue
        print(f"\n  {q_type.capitalize()} (n=25):")
        for metric in ["em", "f1", "rouge_l"]:
            mean = np.mean(data[metric]) * 100
            print(f"    {metric.upper():<10}: {mean:.2f}%")

    print("\n" + "="*60)
    print("Saved to benchmark_log.json")

if __name__ == "__main__":
    run_benchmark()
