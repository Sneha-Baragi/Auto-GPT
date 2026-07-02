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
import requests
import warnings
import spacy
import random

warnings.filterwarnings('ignore', category=DeprecationWarning)

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    nlp = None
    print("Warning: spaCy model not found. Falling back to regex entity extraction.")

# ==========================================
# CONFIG
# ==========================================
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not GROQ_API_KEY or not TAVILY_API_KEY:
    raise ValueError("Missing API keys")

# timeout lives on the client, not on individual create() calls
client = Groq(api_key=GROQ_API_KEY, timeout=15.0)

PLANNER_MODEL = "llama-3.3-70b-versatile"

RELEVANCE_THRESHOLD  = 0.30
FULFILLMENT_THRESHOLD = 0.35
REDUNDANCY_THRESHOLD  = 0.55

# ==========================================
# MoE EXPERT REGISTRY
# ==========================================
EXPERTS = {
    "web_searcher": {
        "model": "llama-3.3-70b-versatile",
        "role": "You are a Web Research Expert. Your job is to search the web for broad concepts and complex topics."
    },
    "logic_analyst": {
        "model": "llama-3.3-70b-versatile",
        "role": "You are a Logic & Math Expert. Your job is to calculate, compare quantities, and strictly evaluate constraints."
    },
    "fast_extractor": {
        "model": "llama-3.1-8b-instant",
        "role": "You are a Fast Entity Extractor. Your job is to accurately extract short, direct factual answers (dates, names, places) quickly."
    }
}
ROUTER_MODEL = "llama-3.1-8b-instant"

# ==========================================
# QUERY INTENT CLASSIFIER
# ==========================================
INTENT_CATEGORIES = ["simple_fact", "multi_hop", "chat"]

def classify_query(goal: str) -> dict:
    """
    Classifies goal into simple_fact / multi_hop / chat using CoT.
    No hardcoded examples — the model reasons from category descriptions
    derived from the pipeline's own logic.
    """
    categories_desc = {
        "simple_fact": "A question whose complete answer is a single, self-contained fact retrievable in one lookup.",
        "multi_hop":   "A question requiring comparison, synthesis across multiple entities, multi-step reasoning, or sequential information gathering.",
        "chat":        "Casual conversation, greetings, or meta-questions about the agent itself that require no research."
    }

    prompt = f"""You are an Intent Classifier for a research agent pipeline.

Your task is to classify the user's goal into exactly one category.

Available categories:
{json.dumps(categories_desc, indent=2)}

User Goal: "{goal}"

Think step by step:
1. Can this be fully answered with a single lookup? → simple_fact
2. Does it need multiple lookups, comparisons, or multi-step logic? → multi_hop
3. Is it small talk or a question about the agent? → chat

Respond ONLY in JSON: {{"reasoning": "one sentence", "intent": "<category>"}}"""

    try:
        resp = client.chat.completions.create(
            model=ROUTER_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format={"type": "json_object"}
        )
        data = json.loads(resp.choices[0].message.content)
        chosen = data.get("intent", "multi_hop")
        return {"intent": chosen if chosen in INTENT_CATEGORIES else "multi_hop"}
    except Exception as e:
        print(f"Classification failed safely: {e}")
        return {"intent": "multi_hop"}


# ==========================================
# EXPERT ROUTER
# ==========================================
def route_to_expert(intent: str) -> str:
    """
    Routes a research step to the best expert using CoT.
    Derives routing logic entirely from the EXPERTS registry — no hardcoded rules.
    """
    expert_descriptions = {k: v["role"] for k, v in EXPERTS.items()}

    prompt = f"""You are a Task Router for a Mixture of Experts research pipeline.

Available experts and their core capability:
{json.dumps(expert_descriptions, indent=2)}

Research Step to classify: "{intent}"

Think step by step:
1. What is the fundamental nature of this task? (e.g. direct lookup / arithmetic / deep synthesis)
2. Which expert's stated capability most precisely matches that nature?
3. Choose exactly one expert_id from: {list(EXPERTS.keys())}

Respond ONLY in JSON: {{"reasoning": "one sentence", "expert_id": "<id>"}}"""

    try:
        resp = client.chat.completions.create(
            model=ROUTER_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format={"type": "json_object"}
        )
        data = json.loads(resp.choices[0].message.content)
        chosen = data.get("expert_id", "")
        return chosen if chosen in EXPERTS else list(EXPERTS.keys())[0]
    except Exception as e:
        print(f"Routing failed safely: {e}")
        return list(EXPERTS.keys())[0]


# ==========================================
# SPECULATIVE SUB-GOAL EVOLUTION
# ==========================================
def evolve_subgoal(goal: str, domain: str, completed_summary: str,
                   redundant_intent: str, memory: 'Memory') -> Dict:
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
        print(f"Evolution failed safely: {e}")
        return {"step": redundant_intent, "expected": ""}


# ==========================================
# ENTITY MATCHING UTILITIES
# ==========================================
def extract_entities(text: str) -> set:
    text = text or ""
    if nlp:
        doc = nlp(text)
        entities = set()
        for ent in doc.ents:
            if ent.label_ in ['PERSON', 'ORG', 'GPE', 'LOC', 'DATE', 'MONEY', 'QUANTITY']:
                entities.add(ent.text.strip().lower())
        return entities
    # Fallback: basic capitalized word regex
    return set(x.lower() for x in re.findall(r'\b[A-Z][a-zA-Z]+\b', text) if len(x) > 1)


def entity_match_score(expected: str, actual: str) -> float:
    exp_entities = extract_entities(expected)
    
    # If the Planner didn't define any strict Named Entities in its expectation,
    # we shouldn't fail the step just because the Observation found some.
    if not exp_entities:
        return 1.0
        
    act_entities = extract_entities(actual)

    if not act_entities:
        return 0.0

    overlap = exp_entities & act_entities
    # We only care about Recall: Did the actual observation find the entities we expected?
    recall = len(overlap) / len(exp_entities)

    return round(recall, 4)


# ==========================================
# HYBRID SCORER
# ==========================================
class DualAxisScorer:
    def __init__(self, encoder: SentenceTransformer):
        self.encoder = encoder

    def _cos_sim(self, a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        emb_a = self.encoder.encode([a]).astype('float32')
        emb_b = self.encoder.encode([b]).astype('float32')
        dot  = float(np.dot(emb_a, emb_b.T))
        norm = float(np.linalg.norm(emb_a) * np.linalg.norm(emb_b))
        return max(0.0, min(1.0, dot / (norm + 1e-9)))

    def _check_fulfillment(self, expected: str, actual: str) -> float:
        return entity_match_score(expected, actual)

    def score(self, expected: str, actual: str, intent: str) -> Dict:
        relevance   = self._cos_sim(actual, intent)
        fulfillment = self._check_fulfillment(expected, actual) if expected else 0.8

        if relevance < RELEVANCE_THRESHOLD:
            weight          = relevance * 0.5
            trigger_repair  = False
            reason          = "semantic_drift"
        elif fulfillment < FULFILLMENT_THRESHOLD:
            weight          = min(1.0, relevance * 1.5)
            trigger_repair  = True
            reason          = "expectation_gap"
        else:
            weight          = relevance
            trigger_repair  = False
            reason          = "perfect_hit"

        return {
            'relevance':      round(relevance, 4),
            'fulfillment':    round(fulfillment, 4),
            'weight':         round(weight, 4),
            'trigger_repair': trigger_repair,
            'reason':         reason
        }


# ==========================================
# MEMORY (with persistence)
# ==========================================
class Memory:
    def __init__(self, encoder: SentenceTransformer):
        self.encoder = encoder
        dim = encoder.get_sentence_embedding_dimension()
        self.sup_index = faiss.IndexFlatL2(dim)
        self.sup_facts: List[Tuple[str, float]] = []
        self.con_index = faiss.IndexFlatL2(dim)
        self.con_facts: List[Tuple[str, float]] = []

    def save(self, session_id: str):
        os.makedirs("agent_memory", exist_ok=True)
        faiss.write_index(self.sup_index, f"agent_memory/{session_id}_sup.index")
        faiss.write_index(self.con_index, f"agent_memory/{session_id}_con.index")
        with open(f"agent_memory/{session_id}_sup_facts.json", "w") as f:
            json.dump(self.sup_facts, f)
        with open(f"agent_memory/{session_id}_con_facts.json", "w") as f:
            json.dump(self.con_facts, f)

    def load(self, session_id: str) -> bool:
        sup_path = f"agent_memory/{session_id}_sup.index"
        if not os.path.exists(sup_path):
            return False
        self.sup_index = faiss.read_index(sup_path)
        self.con_index = faiss.read_index(f"agent_memory/{session_id}_con.index")
        with open(f"agent_memory/{session_id}_sup_facts.json") as f:
            self.sup_facts = json.load(f)
        with open(f"agent_memory/{session_id}_con_facts.json") as f:
            self.con_facts = json.load(f)
        return True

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
# BACKOFF UTILITY
# ==========================================
def calculate_backoff(attempt: int, base_delay: float = 1.0, max_delay: float = 10.0) -> float:
    delay  = min(max_delay, base_delay * (2 ** attempt))
    jitter = random.uniform(0, 0.1 * delay)
    return delay + jitter


# ==========================================
# TOOLS
# ==========================================
def tool_search(query: str) -> str:
    try:
        response = requests.post(
            "https://api.tavily.com/search",
            headers={"Content-Type": "application/json"},
            json={
                "api_key": TAVILY_API_KEY,
                "query": query,
                "search_depth": "basic",
                "max_results": 3,
                "include_answer": True
            },
            timeout=10.0
        )
        response.raise_for_status()
        results = response.json()

        parts = []
        if results.get("answer"):
            parts.append(f"ANSWER: {results['answer']}")
        for r in results.get("results", []):
            parts.append(f"- {r.get('content', '')}")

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
def generate_gap_query(expected: str, actual: str, intent: str,
                       goal: str, reason: str, expert_model: str) -> str:
    prompt = f"""A research step resulted in an expectation gap.

Goal: {goal}
Step: {intent}
Expected: {expected[:200]}
Actually Found: {actual[:200]}

Generate ONE targeted search query (max 10 words) to resolve this gap.
Return ONLY the query."""

    try:
        resp = client.chat.completions.create(
            model=expert_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=60
        )
        return resp.choices[0].message.content.strip().strip('"')
    except Exception as e:
        print(f"Gap query failed safely: {e}")
        return f"more details about {intent}"


# ==========================================
# SESSION STATE
# ==========================================
@dataclass
class Session:
    goal: str
    session_id: str        = ""
    domain: str            = ""
    parameters: List[Dict] = field(default_factory=list)
    plan: List[Dict]       = field(default_factory=list)
    log: List[Dict]        = field(default_factory=list)
    memory: Optional[Memory]          = None
    scorer: Optional[DualAxisScorer]  = None
    weights: List[float]   = field(default_factory=list)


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
        avg_rel = sum(e['relevance']   for e in session.log) / len(session.log)
        avg_ful = sum(e['fulfillment'] for e in session.log) / len(session.log)
        avg_w   = sum(e['weight']      for e in session.log) / len(session.log)
        repairs = sum(1 for e in session.log if e['repair'])
        print("-" * 80)
        print(f"  Avg  {avg_rel:>7.3f} {avg_ful:>11.3f} {avg_w:>9.3f}  {repairs}/{len(session.log)} repairs triggered")

    print(f"{'='*80}\n")


# ==========================================
# PIPELINE PHASES
# ==========================================
def _phase_classify(session: Session, user_goal: str) -> Generator[Dict, None, str]:
    yield {"type": "status", "msg": "Classifying query intent..."}
    query_class = classify_query(user_goal)
    intent_type = query_class.get('intent', 'multi_hop')
    yield {"type": "thought", "step_num": 0, "text": f"🎯 Query classified as: {intent_type.upper()}"}
    return intent_type


def _phase_chat(session: Session, user_goal: str) -> Generator[Dict, None, None]:
    yield {"type": "status", "msg": "Conversational intent detected..."}
    try:
        stream = client.chat.completions.create(
            model=ROUTER_MODEL,
            messages=[
                {"role": "system", "content": (
                    "You are SPEGAM, a highly capable Mixture of Experts research agent. "
                    "Be friendly, concise, and helpful. Answer conversationally without performing research."
                )},
                {"role": "user", "content": user_goal}
            ],
            temperature=0.6,
            stream=True
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield {"type": "synthesis", "text": delta}
    except Exception as e:
        yield {"type": "error", "msg": f"Chat failed: {e}"}


def _phase_plan(session: Session, intent_type: str) -> Generator[Dict, None, bool]:
    if intent_type == "simple_fact":
        yield {"type": "status", "msg": "Simple query — bypassing heavy planner..."}
        session.domain     = "General Fact"
        session.parameters = []
        session.plan       = [{"step": session.goal, "expected": "A direct factual answer."}]
        yield {"type": "plan", "plan": [{"step": session.plan[0]["step"],
                                         "expected_obs": session.plan[0]["expected"]}]}
        return True

    yield {"type": "status", "msg": "Generating predictive plan..."}
    prompt = f"""You are a Strategic Planner.

Goal: {session.goal}

FIRST, extract the most critical words/parameters from the User Goal and assign an attention weight (0.0–1.0).
SECOND, create a 3–4 step research plan. Each step must cover a DIFFERENT aspect. Steps must NOT repeat.

JSON format:
{{
  "key_parameters": [
    {{"token": "word", "weight": 0.95, "implication": "why it matters"}}
  ],
  "domain": "brief domain description",
  "plan": [
    {{"step": "specific intent for THIS step only", "expected": "what I expect to find"}}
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
        session.domain     = data.get("domain", "")
        session.parameters = data.get("key_parameters", [])
        session.plan       = data.get("plan", [])
    except Exception as e:
        yield {"type": "error", "msg": f"Planning failed: {e}"}
        return False

    if not session.plan:
        yield {"type": "error", "msg": "Planner returned an empty plan."}
        return False

    yield {"type": "plan", "plan": [
        {"step": s.get("step", ""), "expected_obs": s.get("expected", "")}
        for s in session.plan
    ]}
    return True


def _phase_execute(session: Session) -> Generator[Dict, None, None]:
    for i, step in enumerate(session.plan):
        intent   = step.get('step', '')
        expected = step.get('expected', '')
        step_num = i + 1

        yield {"type": "step_start", "step_num": step_num, "intent": intent, "expected": expected}

        # Route to expert
        expert_id = route_to_expert(intent)
        expert    = EXPERTS[expert_id]
        yield {"type": "thought", "step_num": step_num,
               "text": f"🧠 Routed to Expert: {expert_id.upper()} ({expert['model']})"}

        params_str = ", ".join(p.get('token', '') for p in session.parameters)
        system = f"""{expert['role']}
You are completing ONE specific research sub-goal.

YOUR ASSIGNED STEP: {intent}

Domain: {session.domain}
Hard Constraints (Must Obey): {params_str}

TOOLS:
- search[query]: Search the web
- finish[summary]: Report findings and stop

RULES:
1. ONE Action per turn
2. Format: Action: tool[input]
3. Every search query MUST be directly about: "{intent}"
4. Do NOT search broadly. Focus ONLY on your assigned step.
5. Extract specific facts and numbers."""

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Goal: {session.goal}\nStep: {intent}\nExpected: {expected}"}
        ]

        last_obs = ""
        summary  = "Failed to complete step."

        for attempt in range(4):
            time.sleep(calculate_backoff(attempt))
            try:
                resp = client.chat.completions.create(
                    model=expert['model'],
                    messages=messages,
                    temperature=0.1
                ).choices[0].message.content

                messages.append({"role": "assistant", "content": resp})

                # Emit thought if present
                thought_lines = [l.replace("Thought:", "").strip()
                                 for l in resp.split('\n') if l.startswith("Thought:")]
                if thought_lines:
                    yield {"type": "thought", "step_num": step_num, "text": thought_lines[0]}

                # No Action found — nudge the model
                action_lines = [l for l in resp.split('\n') if l.startswith('Action:')]
                if not action_lines:
                    messages.append({"role": "user", "content": "Observation: No Action found. Please respond with Action: tool[input]."})
                    continue

                action = action_lines[0].replace("Action:", "").strip()

                # finish[] — use regex to safely extract even multiline content
                finish_match = re.search(r"finish\[(.*)\]", action, re.DOTALL)
                if finish_match:
                    summary = finish_match.group(1).strip()
                    yield {"type": "action", "step_num": step_num, "tool": "finish", "input": summary}
                    break

                # Regular tool call
                tool_match = re.search(r"(\w+)\s*\[(.*?)\]", action, re.DOTALL)
                if tool_match:
                    t_name, t_input = tool_match.groups()
                    yield {"type": "action", "step_num": step_num, "tool": t_name, "input": t_input}

                obs      = execute_tool(action)
                last_obs = obs
                yield {"type": "observation", "step_num": step_num, "text": obs}
                messages.append({"role": "user", "content": f"Observation: {obs}"})

            except Exception as e:
                yield {"type": "observation", "step_num": step_num, "text": f"[API Error] {e}"}
                time.sleep(calculate_backoff(attempt + 1))

        # ---- Dual-Axis Scoring ----
        actual = summary if summary != "Failed to complete step." else (last_obs or "")
        scores = session.scorer.score(expected, actual, intent)

        # ---- Gap Repair ----
        if scores['trigger_repair']:
            yield {"type": "thought", "step_num": step_num,
                   "text": f"🔧 Gap repair triggered ({scores['reason']})"}
            gap_q   = generate_gap_query(expected, actual, intent, session.goal, scores['reason'], expert['model'])
            gap_obs = tool_search(gap_q)
            session.memory.add_contradicting(f"GAP REPAIR: {gap_obs}", scores['weight'])

        # Store both raw observation and summary for richer synthesis
        if last_obs:
            session.memory.add_supporting(f"Step {step_num} RAW: {last_obs}", scores['weight'] * 0.8)
        session.memory.add_supporting(f"Step {step_num}: {summary}", scores['weight'])

        session.log.append({
            'step':        step_num,
            'intent':      intent,
            'expected':    expected[:100],
            'relevance':   scores['relevance'],
            'fulfillment': scores['fulfillment'],
            'weight':      scores['weight'],
            'repair':      scores['trigger_repair'],
            'reason':      scores['reason']
        })
        session.weights.append(scores['weight'])
        yield {"type": "step_done", "step_num": step_num, "summary": summary}

        # ---- Speculative Sub-Goal Evolution ----
        if i + 1 < len(session.plan):
            next_step      = session.plan[i + 1]
            next_expected  = next_step.get('expected', '')
            if next_expected and actual:
                next_fulfillment = session.scorer._check_fulfillment(next_expected, actual)
                if next_fulfillment > REDUNDANCY_THRESHOLD:
                    old_intent = next_step.get('step', '')
                    yield {"type": "thought", "step_num": step_num,
                           "text": f"🧬 Next step already fulfilled ({next_fulfillment:.2f}). Evolving sub-goal..."}
                    try:
                        evolved = evolve_subgoal(
                            session.goal, session.domain, summary,
                            old_intent, session.memory
                        )
                        session.plan[i + 1] = evolved
                        yield {"type": "step_evolved", "step_num": i + 2,
                               "old_intent": old_intent,
                               "new_intent": evolved.get('step', old_intent),
                               "new_expected": evolved.get('expected', '')}
                    except Exception as e:
                        yield {"type": "thought", "step_num": step_num,
                               "text": f"Evolution failed, keeping original step: {e}"}


def _phase_synthesize(session: Session) -> Generator[Dict, None, None]:
    yield {"type": "status", "msg": "Running final output synthesis..."}

    # Pull a massive chunk of both supporting and gap-repair facts
    supporting   = session.memory.retrieve_supporting(session.goal, k=20)
    repairs      = session.memory.retrieve_contradicting(session.goal, k=10)
    
    all_facts = f"{supporting}\n{repairs}"

    prompt = f"""You are a highly capable Technical Synthesizer answering: "{session.goal}"

ALL COLLECTED RESEARCH FACTS:
{all_facts}

Please provide a well-structured, highly detailed answer to the user's goal. 
Rely on your broad pre-trained knowledge while explicitly integrating all the verifiable facts gathered in the research memory above. 
Structure your answer naturally according to the context of the user's request (e.g., use chronological headers if they asked for a roadmap, or thematic sections if they asked for a summary). Do not hallucinate metrics or facts that conflict with the collected research. 

(Formatting note: Do NOT use the `$` symbol for currency as it breaks the markdown UI renderer. Always write 'USD' or 'dollars' instead.)"""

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


# ==========================================
# MAIN ORCHESTRATOR
# ==========================================
def run_spegam(user_goal: str, session_id: str = "") -> Generator[Dict, None, None]:
    yield {"type": "status", "msg": "Initializing Memory and Dual-Axis Scorer..."}

    encoder = SentenceTransformer('all-MiniLM-L6-v2')
    session = Session(
        goal=user_goal,
        session_id=session_id or re.sub(r'\W+', '_', user_goal[:40]).lower(),
        memory=Memory(encoder),
        scorer=DualAxisScorer(encoder)
    )

    # Load prior memory for this session if it exists
    loaded = session.memory.load(session.session_id)
    if loaded:
        yield {"type": "thought", "step_num": 0, "text": "📂 Prior session memory restored."}

    # Phase 0: Classify
    intent_type = yield from _phase_classify(session, user_goal)

    # Phase 0b: Conversational bypass
    if intent_type == "chat":
        yield from _phase_chat(session, user_goal)
        return

    # Phase 1: Plan
    plan_ok = True
    for event in _phase_plan(session, intent_type):
        if isinstance(event, bool):
            plan_ok = event
        else:
            yield event
    if not plan_ok:
        return

    # Phase 2: Execute
    yield from _phase_execute(session)

    # Phase 3: Synthesize
    yield from _phase_synthesize(session)

    # Persist memory for future sessions
    session.memory.save(session.session_id)
    yield {"type": "thought", "step_num": 0, "text": "💾 Session memory saved."}

    print_metrics(session)
