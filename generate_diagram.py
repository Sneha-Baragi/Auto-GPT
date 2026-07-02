import urllib.request
import urllib.parse
import base64
import zlib

mermaid_code = """
flowchart TD
    A[User Goal] --> B(Initialize Memory & Scorer)
    B --> C{Query Intent Classifier}
    
    C -- "chat" --> D[Conversational Bypass]
    D --> E[Stream Chat Output]
    E --> Z(((End)))
    
    C -- "simple_fact" --> F[1-Step Fact Plan]
    C -- "multi_hop" --> G[Strategic Planner]
    G --> H[Multi-Step Predictive Plan]
    F --> I
    H --> I
    
    subgraph Execution Loop
        I[Fetch Next Step] --> J[Expert Router]
        J --> K(Execute Expert: search / finish)
        K --> L{Dual-Axis Scorer}
        
        L -- "Fulfillment < 0.35" --> M[Gap Repair Triggered]
        M --> N[Generate Targeted Query & Search]
        N --> O[(Save Gap Facts to FAISS)]
        
        L -- "Fulfillment >= 0.35" --> P[(Save Supporting Facts to FAISS)]
        O --> Q
        P --> Q
        
        Q{Check Redundancy for Next Step}
        Q -- "Redundancy > 0.55" --> R[Speculative Sub-Goal Evolution]
        R --> S{More Steps?}
        Q -- "Redundancy <= 0.55" --> S
        S -- "Yes" --> I
    end
    
    S -- "No" --> T[Phase 3: Synthesizer]
    T --> U[(Read ALL Facts from FAISS)]
    U --> V[Generate Final Comprehensive Output]
    V --> Z
"""

try:
    compressed = zlib.compress(mermaid_code.encode('utf-8'))
    b64 = base64.urlsafe_b64encode(compressed).decode('utf-8')
    url = f"https://kroki.io/mermaid/png/{b64}"
    print(f"Fetching diagram from {url} ...")
    
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req) as response:
        with open(r"d:\Auto-GPT\moe_architecture_diagram.png", "wb") as f:
            f.write(response.read())
            
    print("Successfully saved diagram to d:\\Auto-GPT\\moe_architecture_diagram.png")
except Exception as e:
    print(f"Error generating diagram: {e}")
