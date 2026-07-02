from datasets import load_dataset
import json
import random

dataset = load_dataset("hotpot_qa", "distractor", split="validation")

bridge = [s for s in dataset if s["type"] == "bridge"]
comparison = [s for s in dataset if s["type"] == "comparison"]

random.seed(42)  # Fixed seed = reproducible = good for paper
bridge_sample = random.sample(bridge, 25)
comparison_sample = random.sample(comparison, 25)

output = []
for s in bridge_sample + comparison_sample:
    output.append({
        "id": s["id"],
        "question": s["question"],
        "answer": s["answer"],
        "type": s["type"]
    })

with open("hotpot_samples.json", "w") as f:
    json.dump(output, f, indent=2)

print(f"Saved {len(output)} samples")
print(f"Bridge: 25, Comparison: 25")
