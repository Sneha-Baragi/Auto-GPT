import os
import json
import faiss
import re
import time
import math
import numpy as np
from typing import List, Tuple, Dict, Optional, Generator
from dataclasses import dataclass, field
from sentence_transformers import SentenceTransformer
from groq import Groq
from serpapi import GoogleSearch
import warnings

warnings.filterwarnings('ignore', category=DeprecationWarning)

# ==========================================
# CONFIG
# ==========================================
# Forcefully use the new key instead of checking os.environ which might hold the old depleted key
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")

if not GROQ_API_KEY or not SERPAPI_API_KEY:
    raise ValueError("Missing API keys")

client = Groq(api_key=GROQ_API_KEY)

PLANNER_MODEL = "llama-3.3-70b-versatile"
EXECUTOR_MODEL = "llama-3.3-70b-versatile"

RELEVANCE_THRESHOLD = 0.30
FULFILLMENT_THRESHOLD = 0.35  # entity F1 — tune after first run
REDUNDANCY_THRESHOLD = 0.55   # If next step is already this fulfilled, evolve it

# ==========================================
# SPECULATIVE SUB-GOAL EVOLUTION
# ==========================================
def evolve_subgoal(goal: str, domain: str, completed_summary: str,
                   redundant_intent: str, memory: 'Memory') -> Dict:
    """Generate a deeper, more useful sub-goal to replace a redundant step."""
    known_facts = memory.retrieve_supporting(goal, k=4)
    prompt = f"""You are a Strategic Planner. A research step has become redundant because
the previous step already discovered its expected findings.

User Goal: {goal}
Domain: {domain}
Redundant Step: {redundant_intent}
What We Already Know:
{known_facts}

Generate ONE new, DEEPER sub-goal that advances the research beyond what is already known.
The new sub-goal should explore a specific detail, edge case, or practical aspect not yet covered.

Respond in JSON:
{{"step": "highly concise declarative goal", "expected": "highly concise single outcome"}}"""

    try:
        resp = client.chat.completions.create(
            model=PLANNER_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            response_format={"type": "json_object"}
        )
        data = json.loads(resp.choices[0].message.content)
        return {
            "step": data.get("step", redundant_intent),
            "expected": data.get("expected", "")
        }
    except Exception as e:
        print(f" Evolution failed safely: {e}")
        return {
            "step": redundant_intent,
            "expected": ""
        }

# ==========================================
# ENTITY MATCHING UTILITIES
# ==========================================
def extract_entities(text: str) -> set:
    """
    Extract candidate entities using three heuristics:
    1. Title-cased words / sequences (ProperNouns, Brand Names)
    2. ALL-CAPS tokens (KSRTC, VRL, UPI, AC)
    3. Numbers with units (Rs. 387, 413 kms, 7 hrs)
    """
    text = text or ""
    
    # Title-case sequences: "MakeMyTrip", "Sugama Tourist", "IntrCity SmartBus"
    title_entities = re.findall(r'\b[A-Z][a-zA-Z]*(?:\s+[A-Z][a-zA-Z]*)*\b', text)
    
    # ALL-CAPS tokens: KSRTC, VRL, SRS, UPI, AC
    caps_entities = re.findall(r'\b[A-Z]{2,}\b', text)
    
    # Numeric facts: Rs.387, 413km, 7hrs, INR 8000
    numeric_entities = re.findall(r'\b(?:Rs\.?|INR)?\s*\d+(?:\.\d+)?(?:\s*(?:kms?|hrs?|mins?|%))?\b', text)
    
    all_entities = set()
    for e in title_entities + caps_entities + numeric_entities:
        cleaned = e.strip().lower()
        if len(cleaned) > 1:  # filter single chars
            all_entities.add(cleaned)
    
    return all_entities


def entity_match_score(expected: str, actual: str) -> float:
    """
    F1-style entity match:
    - Precision: of entities in expected, how many appear in actual?
    - Recall: of entities in actual, how many were predicted in expected?
    - Score = harmonic mean (F1)
    """
    exp_entities = extract_entities(expected)
    act_entities = extract_entities(actual)
    
    if not exp_entities and not act_entities:
        return 0.8  # both empty — neutral, not penalised
    if not exp_entities or not act_entities:
        return 0.0
    
    overlap = exp_entities & act_entities
    
    precision = len(overlap) / len(exp_entities)
    recall    = len(overlap) / len(act_entities)
    
    if precision + recall == 0:
        return 0.0
    
    f1 = 2 * precision * recall / (precision + recall)
    return round(f1, 4)


# ==========================================
# HYBRID SCORER (Semantic Relevance + Entity fulfillment)
# ==========================================
class DualAxisScorer:
    """
    Two-axis scoring — genuinely orthogonal signals:

    Axis 1 — Relevance (Y): cos_sim(actual, intent)
              Semantic signal. Measures topical alignment with the step goal.
              Uses all-MiniLM-L6-v2 bi-encoder.

    Axis 2 — Fulfillment (X): entity_match_score(expected, actual)
              Lexical/structural signal. Measures whether the specific named
              entities, brands, numbers and facts predicted by the planner
              actually appear in the executor's finding.
    """
    
    def __init__(self, encoder: SentenceTransformer):
        self.encoder = encoder
    
    def _cos_sim(self, a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        emb_a = self.encoder.encode([a]).astype('float32')
        emb_b = self.encoder.encode([b]).astype('float32')
        dot = float(np.dot(emb_a, emb_b.T))
        norm = float(np.linalg.norm(emb_a) * np.linalg.norm(emb_b))
        return max(0.0, min(1.0, dot / (norm + 1e-9)))
    
    def _check_fulfillment(self, expected: str, actual: str) -> float:
        return entity_match_score(expected, actual)
    
    def score(self, expected: str, actual: str, intent: str) -> Dict:
        # ---- Axis 1: Relevance (Semantic Topic) ----
        relevance = self._cos_sim(actual, intent)
        
        # ---- Axis 2: Fulfillment (Entity Match) ----
        # If expected is empty, default fulfillment to strong
        fulfillment = self._check_fulfillment(expected, actual) if expected else 0.8
        
        # ---- Decision Matrix ----
        if relevance < RELEVANCE_THRESHOLD:
            # Drifting / Hallucinating
            weight = relevance * 0.5
            trigger_repair = False
            reason = "semantic_drift"
            
        elif relevance >= RELEVANCE_THRESHOLD and fulfillment < FULFILLMENT_THRESHOLD:
            # On-topic, but failed expectation (Identified a Gap!)
            weight = min(1.0, relevance * 1.5)  # Boost priority because finding a gap is important
            trigger_repair = True
            reason = "expectation_gap"
            
        else:
            # Perfect Hit (On topic and fulfilled)
            weight = relevance
            trigger_repair = False
            reason = "perfect_hit"
        
        return {
            'relevance': round(relevance, 4),
            'fulfillment': round(fulfillment, 4),
            'weight': round(weight, 4),
            'trigger_repair': trigger_repair,
            'reason': reason
        }


# ==========================================
# MEMORY (Dual-Store FAISS)
# ==========================================
class Memory:
    def __init__(self, encoder: SentenceTransformer):
        self.encoder = encoder
        dim = encoder.get_sentence_embedding_dimension()
        self.sup_index = faiss.IndexFlatL2(dim)
        self.sup_facts: List[Tuple[str, float]] = []
        self.con_index = faiss.IndexFlatL2(dim)
        self.con_facts: List[Tuple[str, float]] = []
    
    def _add(self, index, facts_list, fact: str, weight: float):
        if not fact or not fact.strip():
            return
        emb = self.encoder.encode([fact]).astype('float32')
        index.add(emb)
        facts_list.append((fact, weight))
        
    def add_supporting(self, fact: str, weight: float):
        self._add(self.sup_index, self.sup_facts, fact, weight)
        
    def add_contradicting(self, fact: str, weight: float):
        self._add(self.con_index, self.con_facts, fact, weight)
    
    def _retrieve(self, index, facts_list, query: str, k: int) -> str:
        if index.ntotal == 0:
            return "No facts found."
        
        emb = self.encoder.encode([query]).astype('float32')
        k = min(k, index.ntotal)
        distances, indices = index.search(emb, k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            fact, weight = facts_list[idx]
            score = dist / (weight + 0.1)
            results.append((score, fact, weight))
        
        results.sort(key=lambda x: x[0])
        return "\n".join(f"[W:{w:.2f}] {f}" for _, f, w in results)
        
    def retrieve_supporting(self, query: str, k: int = 8) -> str:
        return self._retrieve(self.sup_index, self.sup_facts, query, k)
    
    def retrieve_contradicting(self, query: str, k: int = 4) -> str:
        return self._retrieve(self.con_index, self.con_facts, query, k)


# ==========================================
# TOOLS
# ==========================================
def tool_search(query: str) -> str:
    try:
        results = GoogleSearch({
            "q": query,
            "api_key": SERPAPI_API_KEY,
            "num": 3
        }).get_dict()
        
        parts = []
        if "answer_box" in results and "answer" in results["answer_box"]:
            parts.append(f"ANSWER: {results['answer_box']['answer']}")
        
        for r in results.get("organic_results", [])[:3]:
            if "snippet" in r:
                parts.append(f"- {r['snippet']}")
        
        return "\n".join(parts) if parts else "No results found."
    except Exception as e:
        return f"Search error: {e}"


def execute_tool(action: str) -> str:
    match = re.search(r"(\w+)\s*\[(.*?)\]", action, re.DOTALL)
    if not match:
        return "Error: Invalid format. Use tool[input]."
    tool_name, tool_input = match.groups()
    if tool_name == "search":
        return tool_search(tool_input)
    return f"Error: Unknown tool '{tool_name}'."


# ==========================================
# GAP REPAIR
# ==========================================
def generate_gap_query(expected: str, actual: str, intent: str, goal: str, reason: str) -> str:
    prompt = f"""A research step resulted in an expectation gap.

Goal: {goal}
Step: {intent}
Expected: {expected[:200]}
Actually Found: {actual[:200]}

Generate ONE targeted search query (max 10 words) to resolve this gap.
Return ONLY the query."""

    try:
        resp = client.chat.completions.create(
            model=EXECUTOR_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=60
        )
        return resp.choices[0].message.content.strip().strip('"')
    except Exception as e:
        print(f" Gap query failed safely: {e}")
        return f"more details about {intent}"


# ==========================================
# SESSION STATE
# ==========================================
@dataclass
class Session:
    goal: str
    domain: str = ""
    parameters: List[Dict] = field(default_factory=list)
    plan: List[Dict] = field(default_factory=list)
    log: List[Dict] = field(default_factory=list)
    memory: Optional[Memory] = None
    scorer: Optional[DualAxisScorer] = None
    weights: List[float] = field(default_factory=list)


# ==========================================
# METRICS
# ==========================================
def print_metrics(session: Session):
    print(f"\n{'='*80}")
    print("DUAL-AXIS SCORER METRICS (Semantic Relevance + Entity-Match Fulfillment)")
    print(f"{'='*80}")
    print(f"{'Step':<6} {'Rel (Y)':>7} {'Fulfill (X)':>11} {'Weight(W)':>9} {'Repair':>7}  Reason")
    print("-" * 80)
    
    for e in session.log:
        print(
            f"  {e['step']:<4} "
            f"{e['relevance']:>7.3f} "
            f"{e['fulfillment']:>11.3f} "
            f"{e['weight']:>9.3f} "
            f"{'YES' if e['repair'] else 'no':>7}  "
            f"{e['reason']}"
        )
    
    if session.log:
        avg_rel = sum(e['relevance'] for e in session.log) / len(session.log)
        avg_ful = sum(e['fulfillment'] for e in session.log) / len(session.log)
        avg_w = sum(e['weight'] for e in session.log) / len(session.log)
        repairs = sum(1 for e in session.log if e['repair'])
        print("-" * 80)
        print(f"  Avg  {avg_rel:>7.3f} {avg_ful:>11.3f} {avg_w:>9.3f}  {repairs}/{len(session.log)} repairs triggered")
    
    print(f"{'='*80}\n")


# ==========================================
# STREAMLIT GENERATOR FRONTEND HOOK
# ==========================================
def run_spegam(user_goal: str) -> Generator[Dict, None, None]:
    yield {"type": "status", "msg": "Initializing Memory and Dual-Axis Scorer..."}
    
    encoder = SentenceTransformer('all-MiniLM-L6-v2')
    session = Session(
        goal=user_goal,
        memory=Memory(encoder),
        scorer=DualAxisScorer(encoder)
    )
    
    # ---- PHASE 1: PLAN ----
    yield {"type": "status", "msg": "Generating predictive plan..."}
    
    prompt = f"""You are a Strategic Planner.

Goal: {session.goal}

FIRST, extract the most critical words/parameters from the precise User Goal (e.g., timelines, domains, specific constraints) and assign an attention weight (0.0 to 1.0) to each word.
SECOND, create a 3-4 step research plan. You MUST physically include those extracted critical words (like specific timelines or constraints) directly inside the text of your "step" strings. Each step must cover a DIFFERENT aspect of the goal. Steps must NOT repeat information from previous steps.

JSON format:
{{
  "key_parameters": [
    {{"token": "extracted word", "weight": 0.95, "implication": "why it dictates the plan"}}
  ],
  "domain": "brief domain and geography description",
  "plan": [
    {{"step": "specific search intent for THIS step only",
      "expected": "I expect to find..."}}
  ]
}}"""

    try:
        resp = client.chat.completions.create(
            model=PLANNER_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            response_format={"type": "json_object"}
        )
        data = json.loads(resp.choices[0].message.content)
        session.domain = data.get("domain", "")
        session.parameters = data.get("key_parameters", [])
        session.plan = data.get("plan", [])
    except Exception as e:
        yield {"type": "error", "msg": f"Planning failed: {e}"}
        return
        
    if not session.plan:
        yield {"type": "error", "msg": "Planning generated an empty plan."}
        return

    # Normalise keys for ui
    ui_plan = []
    for item in session.plan:
        ui_plan.append({"step": item.get("step", ""), "expected_obs": item.get("expected", "")})

    yield {"type": "plan", "plan": ui_plan}

    # ---- PHASE 2: EXECUTION ----
    for i, step in enumerate(session.plan):
        intent = step.get('step', '')
        expected = step.get('expected', '')
        step_num = i + 1

        yield {"type": "step_start", "step_num": step_num, "intent": intent, "expected": expected}

        params_str = ", ".join([p.get('token', '') for p in session.parameters])
        system = f"""You are a ReAct Executor completing ONE specific research step.

YOUR ASSIGNED STEP: {intent}

Domain: {session.domain}
Hard Constraints (Must Obey): {params_str}

TOOLS:
- search[query]: Google search
- finish[summary]: Report findings and stop

RULES:
1. ONE Action per turn
2. Format: Action: tool[input]
3. Every search query MUST be directly about: "{intent}"
4. Do NOT search broadly. Focus ONLY on your assigned step above. Do NOT repeat work from earlier steps.
5. Extract specific facts and numbers
6. Stay in domain and strictly obey the Hard Constraints"""

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Goal: {session.goal}\nStep: {intent}\nExpected: {expected}"}
        ]
        
        last_obs = ""
        summary = "Failed to complete step."
        
        for attempt in range(4):
            time.sleep(2)
            try:
                resp = client.chat.completions.create(
                    model=EXECUTOR_MODEL,
                    messages=messages,
                    temperature=0.1
                ).choices[0].message.content
                
                messages.append({"role": "assistant", "content": resp})
                
                # Stream thought to UI
                if "Thought:" in resp:
                    thought_line = next(
                        (l.replace("Thought:", "").strip()
                         for l in resp.split('\n') if l.startswith("Thought:")),
                        ""
                    )
                    if thought_line:
                        yield {"type": "thought", "step_num": step_num, "text": thought_line}
                
                if "Action:" not in resp:
                    messages.append({"role": "user", "content": "Observation: No Action found."})
                    continue
                
                action_line = [l for l in resp.split('\n') if l.startswith('Action:')][0]
                action = action_line.replace("Action:", "").strip()
                
                if action.startswith("finish["):
                    summary = action[7:].rstrip(']')
                    yield {"type": "action", "step_num": step_num, "tool": "finish", "input": summary}
                    break
                
                tool_match = re.search(r"(\w+)\s*\[(.*?)\]", action, re.DOTALL)
                if tool_match:
                    t_name, t_input = tool_match.groups()
                    yield {"type": "action", "step_num": step_num, "tool": t_name, "input": t_input}
                
                obs = execute_tool(action)
                last_obs = obs
                yield {"type": "observation", "step_num": step_num, "text": obs}
                
                messages.append({"role": "user", "content": f"Observation: {obs}"})

            except Exception as e:
                yield {"type": "observation", "step_num": step_num, "text": f"[API Error] {e}"}
                time.sleep(5)

        # ---- Scoring (Dual-Axis) ----
        actual = summary if summary != "Failed to complete step." else (last_obs or "")
        scores = session.scorer.score(expected, actual, intent)
        
        # ---- Gap Repair (Silent to UI) ----
        if scores['trigger_repair']:
            yield {"type": "thought", "step_num": step_num, "text": f"🔧 Repair triggered under the hood ({scores['reason']})"}
            gap_q = generate_gap_query(expected, actual, intent, session.goal, scores['reason'])
            gap_obs = tool_search(gap_q)
            session.memory.add_contradicting(f"GAP REPAIR: {gap_obs}", scores['weight'])
            session.memory.add_supporting(f"Step {step_num}: {summary}", scores['weight'])
        else:
            session.memory.add_supporting(f"Step {step_num}: {summary}", scores['weight'])
        
        session.log.append({
            'step': step_num,
            'intent': intent,
            'expected': expected[:100],
            'relevance': scores['relevance'],
            'fulfillment': scores['fulfillment'],
            'weight': scores['weight'],
            'repair': scores['trigger_repair'],
            'reason': scores['reason']
        })
        
        session.weights.append(scores['weight'])
        yield {"type": "step_done", "step_num": step_num, "summary": summary}
        
        # ---- SPECULATIVE SUB-GOAL EVOLUTION ----
        # Check if the NEXT step is already answered by what we just found
        if i + 1 < len(session.plan):
            next_step = session.plan[i + 1]
            next_expected = next_step.get('expected', '')
            if next_expected and actual:
                next_fulfillment = session.scorer._check_fulfillment(next_expected, actual)
                if next_fulfillment > REDUNDANCY_THRESHOLD:
                    # Next step is redundant — evolve it into something deeper
                    old_intent = next_step.get('step', '')
                    yield {"type": "thought", "step_num": step_num,
                           "text": f"🧬 Next step already fulfilled ({next_fulfillment:.2f}). Evolving sub-goal..."}
                    try:
                        evolved = evolve_subgoal(
                            session.goal, session.domain, summary,
                            old_intent, session.memory
                        )
                        session.plan[i + 1] = evolved
                        # Update the UI plan display
                        new_intent = evolved.get('step', old_intent)
                        new_expected = evolved.get('expected', '')
                        yield {"type": "step_evolved", "step_num": i + 2,
                               "old_intent": old_intent,
                               "new_intent": new_intent,
                               "new_expected": new_expected}
                    except Exception as e:
                        yield {"type": "thought", "step_num": step_num,
                               "text": f"Evolution failed, keeping original step: {e}"}

    # ---- PHASE 3: SYNTHESIS ----
    yield {"type": "status", "msg": "Running contrastive synthesis…"}
    
    supporting = session.memory.retrieve_supporting(session.goal, k=8)
    contradicting = session.memory.retrieve_contradicting(session.goal, k=4)
    
    prompt = f"""You are a brilliant, no-nonsense technical consultant answering: "{session.goal}"

Domain: {session.domain}
CRITICAL EXPERT CONSTRAINTS TO OBEY: {json.dumps(session.parameters)}

SUPPORTING EVIDENCE:
{supporting}

CONTRADICTING EVIDENCE:
{contradicting}

STRICT INSTRUCTIONS (ANTI-FLUFF RULES):
1. **COMPREHENSIVE DETAIL:** Write a highly detailed, exhaustive, and comprehensive answer. Naturally end your text without using generic filler wrap-ups (and do not literally type "In conclusion" or "Conclusion is Not Applicable"). Just stop writing when you are finished.
2. **OBEY THE CONSTRAINTS:** Look at the CRITICAL EXPERT CONSTRAINTS above. You MUST format and tailor your entire answer to strictly satisfy those extracted parameters.
3. **ADAPTIVE EXPERT SYNTHESIS:** Adapt your tone to the User Goal. If it's a technical goal, go 10 levels deeper with specific methodologies and tools. If it's a practical goal (like booking a flight), provide crystal-clear, step-by-step instructions without forcing academic milestones.
4. **STRUCTURAL FORMATTING:** Output highly structural markdown. YOU MUST USE NEWLINES BEFORE AND AFTER EVERY HEADER (e.g., `### Header \n\n`). Do NOT put multiple headers on the same line. Do NOT use massive H1 (#) or H2 (##) headers, ONLY use H3 (###) or H4 (####) for appropriately sized text.
5. **ACKNOWLEDGEMENT:** Address contradicting evidence clearly. Do NOT mention agent scores, metrics, or internal mechanics."""

    try:
        stream = client.chat.completions.create(
            model=PLANNER_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            stream=True
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield {"type": "synthesis", "text": delta}
    except Exception as e:
        yield {"type": "error", "msg": f"Synthesis failed: {e}"}

    # Dump terminal metrics for science!
    print_metrics(session)