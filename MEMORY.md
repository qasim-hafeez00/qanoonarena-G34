# MEMORY.md — Group G34, memory type M1 (summary memory)

Code: [agent/memory/m1_summary.py](agent/memory/m1_summary.py). It plugs into the fixed graph
`memory_read → retrieve → generate → cite_check → memory_write`, so `--memory M0` switches it off and
nothing else changes. M0 is the unchanged 2-turn window.

## 1. What our memory stores
For each conversation we keep one `SessionState`:

| Part | Content | Written by |
| --- | --- | --- |
| `summary` | A running summary of what the **user** has said: at most `QA_M1_MAX_WORDS` words (default 120), as `- ` lines | the backbone LLM rewrites it after every turn |
| `anchors` (key facts) | Typed facts pinned by rules from the user's words: `section` (mapped to a corpus id, e.g. *section 460 of the PPC → PPC-460*), `date` (normalised to ISO), `age`, `money`, `case` number, `act` | regex rules |
| `superseded` | Values the user later corrected | correction rule |
| `discussed` | Ids the bot cited that **passed** the citation checker (ids only, at most 8) | `memory_write` |
| `questions` | The last 3 questions the user asked (≤140 chars each) | `memory_write` |

## 2. Write policy
| Question | Our rule |
| --- | --- |
| What is written to memory? | The user's facts, as (a) an LLM-rewritten summary and (b) pinned key facts extracted by rules. Also the ids of citations that survived the citation checker. |
| When is it written? | After **every** answer (`memory_write` node). The LLM rewrite is skipped only for pure filler ("ok", "thanks", "please keep it short"). If the LLM output is unusable (empty, or a JSON answer instead of a summary) the rule-based extractive summary is used. |
| What is never written? | Retrieved documents and search results, tool output, and the bot's answer **text** (its guesses). Ids of citations the checker dropped. The summariser prompt forbids legal analysis and any section the user did not name. |
| How is a new item kept? | Key facts are added when a rule matches. They are de-duplicated on a normalised key (ISO date, doc id, digits of the amount) and are never dropped by the LLM, because they are printed by code, not by the model. |
| What happens when the user corrects a fact? | A message with a correction cue (*sorry, actually, I meant, not X but Y, instead of, correction…*) **replaces** all older key facts of the same type as the new value. In "not X but Y", X is recognised as the old value and never re-pinned. In a correction about age, a bare number counts as an age ("he is actually 19, not 15" pins 19), because people rarely repeat "years old" when they correct themselves. Old values move to `superseded`, every summary line that still contains a superseded value is deleted, and the prompt shows "corrected by the user, do NOT use: …". The summariser is also told to replace rather than keep both values. |

## 3. Read policy
| Question | Our rule |
| --- | --- |
| What is read back for a new message? | One block: `CONVERSATION SUMMARY`, then `KEY FACTS` (latest values with their turn), the "do NOT use" line for corrected values, the sources cited earlier, and the last questions. The doc ids of pinned sections and discussed sources go into `MemoryRead.doc_ids`, so citing them counts as grounded. |
| How is it ordered or ranked? | A fixed order. Each line has a drop priority: headers 9, key facts 5, corrections 4, earlier sources 3, summary lines 2, earlier questions 1. |
| What is dropped first when it does not fit `memory_budget_tokens` (768)? | The lowest priority first, and within a priority the oldest line first. So the order is: earlier questions, then the oldest summary lines, then earlier sources. Key facts go last. The summary is also capped at 1.5 × the word target when it is written, so drift cannot grow it. |
| What do we add to `retrieval_hint`, and why? | The pinned sections spelled as "section N <Act name>" (the fixed BM25 retriever gives +5 to "section N" matches), case numbers, the user's first fact-bearing message, and the first two summary lines, capped at 70 words. The hint is left empty when the new message names its own section or case and has no back-reference ("this section", "my matter", "what I told you"…), so a new topic is not polluted. On the dev set, with the mock backend, this raises gold-document retrieval for T3 from 0/20 to 18/20 and for T4 from 0/20 to 20/20 (T1/T2 unchanged at 19/20 and 20/20). |

## 4. State versus memory
Retrieved chunks, scores, the raw model output, token counts and cite-check flags live only in the
LangGraph `TurnState` and in the trace spans for that turn. They are evidence for one answer, not facts
about the user. Persisting them would let a wrong retrieval or a hallucinated section come back as
"memory" (error E4).

## 5. Three example conversations
Copied from the `memory_write` / `memory_read` spans of the real-model run
`traces/G34demo_M1+A0_demo_s13_20261129-200516.jsonl` (Qwen3-4B-Instruct-2507, `--backend hf`, seed 13;
conversations in [report/memory_demo.jsonl](report/memory_demo.jsonl), run under the separate group id
`G34demo` so they never mix with graded results). The provided question sets contain no corrections, so
these two conversations were written for this file.

### Example 1: memory working normally (the assignment's phone-theft example)
| Turn | User | Written (`memory_write`) | Read before the next turn (`memory_read`) |
| --- | --- | --- | --- |
| 1 | "Someone took my mobile phone from my shop on 3 March 2025." | pin `date: 3 March 2025`; summary (LLM, 13 words): "- Someone took the mobile phone from the shop on 3 March 2025." | 63 tokens: the summary line + `KEY FACTS: - date: 3 March 2025 (turn 1)` |
| 2 | "I know who did it. It was my neighbour." | summary rewritten (27 words), adds "- My neighbour took the mobile phone from the shop on 3 March 2025." | 83 tokens: both lines + the pinned date |
| 3 | "Which section of the Pakistan Penal Code applies to what happened to me, and what is the maximum prison term?" | pin `act: Pakistan Penal Code, 1860` | the model sees the phone, the shop, the date and the known neighbour, which turn 3 alone does not contain |

With M0 the third message arrives with only the last two raw turns. With M1 the retrieval query is the
question plus the hint "Someone took my mobile phone from my shop on 3 March 2025 …". (The answer still
fails, see example 3.)

### Example 2: the user corrects an earlier fact
| Turn | User | Written | Read before the next turn |
| --- | --- | --- | --- |
| 1 | "My nephew is 15 years old. Last week he signed a written agreement to sell me his motorcycle." | pin `age: 15 years old`; `discussed: CA-29` (cited, passed the checker); summary "- My nephew is 15 years old / - Last week he signed …" | `age: 15 years old (turn 1)`, sources cited earlier: CA-29 |
| 2 | "Sorry, I made a mistake about his age: he is actually 19, not 15." | `correction_detected`; **supersede** `age: 15 years old`; **pin** `age: 19 years old` (the bare "19" counts as an age in a correction; "not 15" is recognised as the old value); summary rewritten to "- My nephew is 19 years old …" (the 15 line is gone) | `age: 19 years old (turn 2)` and `corrected by the user, do NOT use: 15 years old (turn 1)` |
| 3 | "I paid him 30,000 rupees in advance." | pin `money: Rs. 30,000`; `discussed: CA-65` | 134 tokens: summary (19 years old, agreement, Rs. 30,000), key facts, the "do NOT use: 15" line, sources CA-29, CA-65 |
| 4 | "Given his age, which section of the Contract Act, 1872 decides whether he was competent …?" | — | the answer is reasoned on **19**: "Since the nephew is 19 years old, he is of …" (M1+A0). At turn 2 the bot itself replied "The nephew's age has been corrected from 15 to 19 years old." |

### Example 3: where our memory still fails, and why
Same two conversations, same trace:
1. **Memory cannot fix a vocabulary gap (E1).** In example 1 the user never says "theft", so BM25 does not
   find PPC-379 even with the hint; turn 3 retrieved `SHC-138377, SHC-122208, SHC-127603, PPC-402C`. M1+A0
   then correctly says the documents do not contain the answer, and M1+A1 invents "Section 361 … life
   imprisonment" with no citation. The facts were remembered; the law was not found.
2. **A superseded value still reaches retrieval (E4 risk).** The retrieval hint includes the user's *first*
   fact-bearing message verbatim, so after the correction the turn-3 and turn-4 queries still contain
   "My nephew is 15 years old". The prompt is right (19, with "do NOT use: 15"), but the stale number goes
   to the search engine. Fix (not applied, to keep all M1 runs on one code version): drop hint text that
   contains a superseded value.
3. **Summary drift.** After turn 4 the summariser added "- Section 11 of the Contract Act, 1872 applies … A
   person aged 18 and above is competent …", i.e. legal analysis the summary prompt forbids. It happened on
   the last turn, so no answer read it, but in a longer conversation it would feed a model guess back as a
   "fact" (E4). The pinned key facts are printed by code and are not affected.
