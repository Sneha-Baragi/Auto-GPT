import base64
import json
import urllib.request

code = """flowchart TD
    A[User Goal] --> B(Initialize Memory & Scorer)
    B --> C{Query Intent Classifier}
    C -- chat --> D[Conversational Bypass]
    D --> E[Stream Chat Output]
    E --> Z(((End)))
    C -- simple_fact --> F[1-Step Fact Plan]
    C -- multi_hop --> G[Strategic Planner]
    G --> H[Multi-Step Predictive Plan]
    F --> I
    H --> I
    subgraph Execution Loop
        I[Fetch Next Step] --> J[Expert Router]
        J --> K(Execute Expert: search / finish)
        K --> L{Dual-Axis Scorer}
        L -- Fulfillment < 0.35 --> M[Gap Repair Triggered]
        M --> N[Generate Targeted Query & Search]
        N --> O[(Save Gap Facts to FAISS)]
        L -- Fulfillment >= 0.35 --> P[(Save Supporting Facts to FAISS)]
        O --> Q
        P --> Q
        Q{Check Redundancy for Next Step}
        Q -- Redundancy > 0.55 --> R[Speculative Sub-Goal Evolution]
        R --> S{More Steps?}
        Q -- Redundancy <= 0.55 --> S
        S -- Yes --> I
    end
    S -- No --> T[Phase 3: Synthesizer]
    T --> U[(Read ALL Facts from FAISS)]
    U --> V[Generate Final Comprehensive Output]
    V --> Z
"""

state = {
    "code": code,
    "mermaid": {"theme": "default"}
}

json_state = json.dumps(state)
b64_state = base64.urlsafe_b64encode(json_state.encode('utf-8')).decode('utf-8')

url = f"https://mermaid.ink/img/{b64_state}"
print(f"Fetching from mermaid.ink...")

try:
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=15) as response:
        with open(r"d:\Auto-GPT\moe_architecture_diagram.png", "wb") as f:
            f.write(response.read())
    print("Success! Downloaded diagram to moe_architecture_diagram.png")
except Exception as e:
    print(f"Failed: {e}")
