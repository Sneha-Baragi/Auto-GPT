# SPEGAM: Agentic Mixture of Experts (MoE) Architecture

Welcome to the documentation for `moe_backend.py`. This system is a highly robust, autonomous Mixture of Experts (MoE) research pipeline designed to process complex user queries by breaking them down into steps, routing those steps to specialized AI "experts," evaluating the findings, and self-correcting when it fails to find the expected information.

If you want to understand how the entire workflow operates—from receiving a user prompt to delivering the final synthesis—this README covers everything, leaving no stone unturned.

---

## 🏗️ Core Architecture Components

Before walking through the pipeline, here are the key components that power the backend:

1. **Query Intent Classifier**: Uses Chain-of-Thought (CoT) to classify incoming queries into one of three categories: `simple_fact`, `multi_hop`, or `chat`.
2. **Strategic Planner**: If research is required, it extracts key parameters/constraints and generates a multi-step execution plan, detailing exactly what it intends to search for and what it *expects* to find.
3. **Expert Router & Registry**: Determines the "nature" of a step and routes it to the most capable expert. Current experts include:
   - **Web Searcher** (`llama-3.3-70b`): For broad, complex web research.
   - **Logic Analyst** (`llama-3.3-70b`): For calculations, comparisons, and evaluating strict constraints.
   - **Fast Extractor** (`llama-3.1-8b`): For quick retrieval of precise facts (dates, names, places).
4. **Dual-Axis Hybrid Scorer**: Evaluates the results of every step based on two axes:
   - *Relevance* (Cosine Similarity via `SentenceTransformer`)
   - *Fulfillment* (Named Entity matching via `spaCy` to see if expected entities were actually found).
5. **Memory (Vector Database)**: Uses FAISS to persist both "supporting" facts and "contradicting/gap" facts across sessions.
6. **Synthesizer**: The final phase that looks at all collected memory to write a comprehensive answer.

---

## 🔄 The Complete Pipeline: Step-by-Step

Whenever a user submits a goal (e.g., `run_spegam(user_goal)`), the system executes the following chronological pipeline:

### Phase 0: Initialization & Classification
- The agent initializes its FAISS vector memory and loads any past session data to maintain context.
- **Classification**: The `classify_query` function analyzes the user's prompt. It asks: "Is this just small talk (`chat`)? A single lookup (`simple_fact`)? Or does it require comparisons and multiple steps (`multi_hop`)?".

### Phase 0b: Conversational Bypass (If `chat`)
- If the intent is `chat`, the system completely bypasses the heavy planner and research tools. It instantly streams a friendly, conversational response and terminates.

### Phase 1: Planning
- **If `simple_fact`**: The agent bypasses the heavy planner, creating a single, direct sub-goal step to fetch the fact.
- **If `multi_hop`**: The agent invokes the `PLANNER_MODEL` to generate a 3-4 step predictive plan. It extracts "hard constraints" (words that must be obeyed) and outlines an exact sequence of steps. Each step defines an `intent` and an `expected` outcome.

### Phase 2: Execution
The agent iterates through the plan one step at a time:
1. **Routing**: The `route_to_expert` function uses CoT to assign the step to the right expert.
2. **Action Loop**: The assigned expert is given access to tools (`search` and `finish`). It has up to 4 attempts (with exponential backoff) to use its tools and gather the required data.
3. **Scoring**: Once the expert calls `finish[summary]`, the **Dual-Axis Scorer** evaluates the summary against the step's `expected` outcome. 
4. **Gap Repair**: If the score is too low (detailed in the next section), Gap Repair is triggered.
5. **Memory Storage**: The final summary and raw observations are embedded and saved to the FAISS memory index.
6. **Speculative Sub-Goal Evolution**: Before moving to the next step, the system checks if the newly discovered data *already fulfills* the next step in the plan. If it does (scoring above the `REDUNDANCY_THRESHOLD` of 0.55), the system automatically mutates the next step into a deeper, non-redundant sub-goal to avoid wasting time.

### Phase 3: Synthesis
- After all steps are completed, the system retrieves the top 20 supporting facts and top 10 gap-repair facts from its FAISS memory.
- It feeds this massive context chunk to the `PLANNER_MODEL` to write a structured, highly detailed final answer that strictly adheres to the collected evidence.

---

## 🔧 What is Gap Repair and When is it Triggered?

**Gap Repair** is the self-healing superpower of the MoE backend. It ensures the agent never hallucinates or ignores failed searches.

### The Trigger:
After an expert finishes a step, the **Dual-Axis Scorer** calculates a `fulfillment` score. The `fulfillment` score represents "Recall"—specifically, whether the Named Entities (people, dates, places, money) the Planner *expected* to find actually appeared in the expert's final summary. 

If the expert provides an answer that is somewhat related but misses the specific target data, the `fulfillment` score drops below the **`FULFILLMENT_THRESHOLD` (0.35)**. 

When this happens, the scorer flags an **"expectation_gap"**.

### The Action (What happens next?):
1. The system intercepts the failure and pauses the pipeline.
2. It calls the `generate_gap_query` function, feeding it:
   - The user's original goal.
   - The step's intent.
   - What was expected vs. What was actually found.
3. The AI generates ONE highly targeted search query (max 10 words) explicitly designed to find the missing link.
4. A direct web search is executed using this gap query.
5. The results of this gap search are saved into the FAISS memory under a special "Contradicting/Gap Repair" index so the Synthesizer has access to the missing context during the final phase.

---

## 📖 Real-World Workflows: Multiple Examples

To truly understand how this behaves in production, here is what happens under the hood for different types of queries:

### Example 1: Chat Intent (No Research)
**User Goal:** *"Hello! Are you an AI?"*
1. **Classifier**: Detects the query requires no research. Flags as `chat`.
2. **Phase 0b Triggered**: Bypasses everything.
3. **Execution**: The `llama-3.1-8b` model immediately streams back: *"Hello! Yes, I am SPEGAM, a Mixture of Experts research agent. How can I help you today?"*
4. **Result**: Fast, cheap, and prevents unnecessary API calls.

### Example 2: Single Step (Simple Fact)
**User Goal:** *"Who is the current CEO of Microsoft?"*
1. **Classifier**: Detects a single lookup is sufficient. Flags as `simple_fact`.
2. **Planner**: Skipped. The system manually creates a 1-step plan: `[Step: Find direct factual answer]`.
3. **Router**: Routes the step to the `fast_extractor` expert because the goal requires extracting a specific name.
4. **Execution**: 
   - `fast_extractor` runs `search["current CEO Microsoft"]`.
   - Observation returns "Satya Nadella".
   - `fast_extractor` runs `finish["The CEO is Satya Nadella"]`.
5. **Scoring**: `fulfillment` is 1.0 (perfect hit). No Gap Repair needed.
6. **Synthesis**: Outputs: *"The current CEO of Microsoft is Satya Nadella."*

### Example 3: Multi-Hop (Complex Logic & Gap Repair)
**User Goal:** *"Compare the Q3 2023 revenue of Apple and Microsoft. Who made more?"*
1. **Classifier**: Detects a comparative, multi-step query. Flags as `multi_hop`.
2. **Planner**: Creates a 3-step plan:
   - *Step 1*: Find Apple Q3 2023 revenue. (Expected: USD monetary value).
   - *Step 2*: Find Microsoft Q3 2023 revenue. (Expected: USD monetary value).
   - *Step 3*: Compare the two values to see who made more.
3. **Execution - Step 1**: 
   - Routed to `web_searcher`. 
   - Searches and successfully finds Apple's revenue ($81.8B). Saved to memory.
4. **Execution - Step 2 (Gap Repair Triggered)**:
   - Routed to `web_searcher`.
   - The search results only return Microsoft's **Q3 2022** revenue. The expert calls `finish["Microsoft Q3 2022 revenue was $49.4B"]`.
   - **Scorer Steps In**: The planner expected "Q3 2023", but the summary returned "Q3 2022". The `fulfillment` score drops below 0.35.
   - **Gap Repair Action**: The system pauses and generates a targeted gap query: `"Microsoft Q3 2023 exact revenue report"`.
   - Gap Repair executes the search, successfully finds $56.5B, and adds it to the FAISS memory.
5. **Execution - Step 3**:
   - Routed to `logic_analyst`.
   - Looks at the memory, sees Apple ($81.8B) and Microsoft ($56.5B).
   - Calculates the difference and concludes Apple made more.
6. **Synthesis**: The final response perfectly details both revenues, acknowledges the comparison, and answers the prompt flawlessly, entirely thanks to Gap Repair catching the missed data in Step 2.

### Example 4: Speculative Sub-Goal Evolution
**User Goal:** *"Give me a biography of Elon Musk and tell me his net worth."*
1. **Planner**: Creates a 2-step plan:
   - *Step 1*: Get biography of Elon Musk.
   - *Step 2*: Get net worth of Elon Musk.
2. **Execution - Step 1**: The `web_searcher` searches for a biography. The search results are so comprehensive that they *already include* his current net worth in the summary.
3. **Sub-Goal Evolution**: Before executing Step 2, the system compares Step 2's expected outcome against Step 1's summary. It realizes the net worth has already been found (Redundancy > 0.55).
4. **Evolution Action**: The planner mutates Step 2 to dig deeper. Instead of wasting an API call on net worth, it evolves Step 2 to: *"Identify the primary companies contributing to Elon Musk's current net worth."*
5. **Synthesis**: The user gets a richer, deeper answer than they originally asked for, utilizing the same amount of steps.
