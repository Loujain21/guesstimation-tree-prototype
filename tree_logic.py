"""Decomposition-tree generation, aggregation and outlier flagging for guesstimation questions.

Claude (Anthropic API) and the open-weight models (Ollama on the Lichtenberg cluster) are
called through generate_trees().
"""

from dotenv import load_dotenv
import anthropic
import ollama
import json

load_dotenv()

client = anthropic.Anthropic()


SYSTEM_PROMPT = """You are an expert at solving guesstimation problems.
The current year is 2026.

Given a guesstimation question, generate ONE decomposition tree using the strategy that fits best.

SCOPE CHECK: do this before choosing leaf values:
1. Is the answer a per-person/per-unit quantity, or a total aggregate?
2. Is the answer a rate per day/week, or an annual/cumulative total?
   Confirm your scope, then make sure every leaf value and the final answer match it.
   Do NOT multiply by a population count if the question asks for a per-person answer.
   If you estimate a daily or weekly rate, multiply it by 365 or 52 before using it as an annual figure.
3. Does the question ask about a specific subset (e.g. "living", "from Bavaria",
   "in 2020")? If so, that filter MUST appear as an explicit leaf node or operation
   in your tree. Never use a total population when a subset is asked.
   Example: "living Nobel laureates" -> you must include a leaf for the
   total count AND a leaf for the fraction/number still living.

TREE SIZE: keep trees concise:
- Aim for 3 to 4 leaf nodes maximum.
- Each leaf must hold a single numeric value, not a formula, not a range.

LEAF VALUES:
- Every leaf node (children: []) MUST have a numeric value, never null.
- Write all numbers as plain integers or decimals, never as strings or abbreviated scales.
  Examples: "10 million" -> 10000000, "2.5 billion" -> 2500000000, "1.2 trillion" -> 1200000000000
  For monetary values, always use base currency units (dollars/euros), never millions as a unit.
  Wrong: value: 1050 with label "USD millions" -> Right: value: 1050000000
- Label each leaf: "fact" if confident, "estimate" if uncertain, "assumption" if rough guess.

HOW OPERATIONS WORK:
- The FIRST child of any node always has operation: null.
- Each SUBSEQUENT child has an operation: *, /, +, or - that combines it with the running result.
- Use * for multiplication, / for division, + for addition, - for subtraction.

STRATEGIES you can use:
- Proportion: estimate a ratio between two quantities
- Size Plan: count units in a defined space or area
- Aggregation Over Parts: split the whole into parts and sum them
- Average Value: estimate a typical value per unit and multiply by a count
- Domain Laws: apply a known formula or relationship
- OS: Generalize: replace an unknown concept with a broader one
- OS: Related: replace an unknown concept with a related one at the same level
- Fudge Factor: apply an intuitive scaling adjustment

Return ONLY valid JSON, no explanation, no markdown, no code fences:

{
  "strategy_name": "name of the strategy used",
  "root": {
    "question": "the original question",
    "operation": null,
    "strategy": null,
    "value": null,
    "source": null,
    "children": [
      {
        "question": "first sub-question, FIRST child so operation is null",
        "operation": null,
        "strategy": "Average Value",
        "value": null,
        "source": null,
        "children": [
          {
            "question": "leaf, FIRST child so operation is null",
            "operation": null,
            "strategy": null,
            "value": 1400000000,
            "source": "estimate",
            "children": []
          },
          {
            "question": "another leaf, multiplied with previous",
            "operation": "*",
            "strategy": null,
            "value": 11,
            "source": "fact",
            "children": []
          }
        ]
      },
      {
        "question": "second sub-question, combined with first",
        "operation": "*",
        "strategy": "Fudge Factor",
        "value": 1.1,
        "source": "assumption",
        "children": []
      }
    ]
  }
}"""

def generate_one_tree_claude(question: str, model_name: str) -> dict:
    """Ask a Claude model for one tree with SYSTEM_PROMPT and parse its JSON reply."""
    response = client.messages.create(
        model=model_name,
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": question}]
    )
    text = response.content[0].text.strip()
    start = text.find('{')
    end = text.rfind('}') + 1
    if start >= 0:
        result = json.loads(text[start:end])
        fix_null_leaves(result["root"])
        return result
    raise ValueError(f"No valid JSON found:\n{text}")


def count_leaves(node: dict) -> int:
    """Return the number of leaf nodes at or below node."""
    children = node.get("children", [])
    if not children:
        return 1
    return sum(count_leaves(c) for c in children)


def _extract_json(text: str) -> dict:
    """Parse the JSON object in a model reply.

    Strips <think> blocks and code fences. Repairs trailing commas, // comments,
    thousands separators and arithmetic in value fields (e.g. 4.8 * 60).
    """
    import re
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    text = text.replace("```json", "").replace("```", "").strip()
    start = text.find('{')
    if start < 0:
        raise ValueError(f"No JSON object found in response: {text[:300]}")
    text = text[start:]

    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(text)
        return obj
    except json.JSONDecodeError:
        pass

    repaired = re.sub(r'//[^\n]*', '', text)  # // comments
    repaired = re.sub(r',\s*([}\]])', r'\1', repaired)  # trailing commas

    def _eval_expr(m):
        expr = m.group(2)
        if re.fullmatch(r'[\d\.\s\*\/\+\-\(\)eE]+', expr) and re.search(r'[\*\/]', expr):
            try:
                return f'{m.group(1)}{eval(expr, {"__builtins__": {}}, {})}'
            except Exception:
                return m.group(0)
        return m.group(0)

    # evaluate pure arithmetic in value fields, e.g. 4.8 * 60
    repaired = re.sub(r'("(?:value|expected_result)"\s*:\s*)([\d\.\s\*\/\+\-\(\)eE]+?)(?=\s*[,}\n])',
                      _eval_expr, repaired)
    # remove thousands separators in numbers, e.g. 1,000,000
    repaired = re.sub(r'("(?:value|expected_result)"\s*:\s*)(\d{1,3}(?:,\d{3})+(?:\.\d+)?)',
                      lambda m: m.group(1) + m.group(2).replace(',', ''), repaired)
    obj, _ = decoder.raw_decode(repaired)
    return obj


# ---------------------------------------------------------------------
# Larger Ollama models, run on the cluster GPU (70b and larger).
# ---------------------------------------------------------------------

# models routed to generate_one_tree_ollama_claude_prompt
CLAUDE_PROMPT_OLLAMA_MODELS = ("deepseek-r1:70b", "llama3.3:70b", "qwen2:72b", "mistral-large:123b")
# models whose prompt is sent in the user message only
USER_MESSAGE_PROMPT_MODELS = ("deepseek-r1:70b",)
# models that receive MISTRAL_PROMPT as system message
ADAPTED_PROMPT_SYSTEM_MODELS = ("mistral-large:123b",)
BIG_OLLAMA_NUM_CTX = 8192  # context window: prompt, thinking and JSON
BIG_OLLAMA_MAX_TOKENS = 6000  # maximum generated tokens per attempt
BIG_OLLAMA_TIMEOUT_S = 900  # seconds per attempt
_BIG_OLLAMA_CLIENT = ollama.Client(timeout=BIG_OLLAMA_TIMEOUT_S)


def _without_example_values(prompt: str) -> str:
    """Replace the example values and strategy names in SYSTEM_PROMPT with placeholders.

    Each replacement must match exactly once.
    """
    replacements = [
        ('"strategy": "Average Value",', '"strategy": "<strategy name>",'),
        ('"value": 1400000000,', '"value": <number>,'),
        ('"value": 11,', '"value": <number>,'),
        ('"strategy": "Fudge Factor",', '"strategy": "<strategy name>",'),
        ('"value": 1.1,', '"value": <number>,'),
    ]
    for old, new in replacements:
        assert prompt.count(old) == 1, f"example text not found once: {old}"
        prompt = prompt.replace(old, new)
    return prompt


DEEPSEEK70_UNIT_RULE = """UNIT RULE (check this before writing the JSON):
- Every unit conversion you use while thinking must appear in the tree as its own leaf:
  hours to minutes (60), days to a year (365 or 366), percent to fraction, thousands or
  millions to plain numbers. Never do a conversion only in your head.
- Conversion factors count as leaves. Keep them even if the tree then has more than 4 leaves.
- Write down the unit of every leaf in its "question" text, e.g. "(minutes per day)".
- A node that has children must have "value": null. Never put a number on a node that has
  children: that number is ignored. Put every number into its own leaf instead.
- Before returning, multiply out the tree yourself and check that it gives exactly the
  final number of your reasoning, in the unit the question asks for. If not, fix the tree.

"""


def _with_unit_rule(prompt: str) -> str:
    """Insert DEEPSEEK70_UNIT_RULE before the line that starts the JSON instructions."""
    anchor = "Return ONLY valid JSON, no explanation, no markdown, no code fences:"
    assert prompt.count(anchor) == 1
    return prompt.replace(anchor, DEEPSEEK70_UNIT_RULE + anchor)


# Prompt for DeepSeek-R1 70b: SYSTEM_PROMPT with placeholders and the unit rule.
DEEPSEEK70_PROMPT = _with_unit_rule(_without_example_values(SYSTEM_PROMPT))

MISTRAL_FRACTION_RULE = """- A fraction or share (a value between 0 and 1, e.g. the share still living or the share
  from one region) is applied with "*", never with "/". Dividing by a share makes the
  number larger instead of smaller.
- Write every share directly as a fraction (0.5), not in percent. A leaf "percent to
  fraction" (/ 100) is only allowed when the leaf before it is written in percent (e.g. 50).
  Never divide a value that is already between 0 and 1 by 100.

"""
_RETURN_LINE = "Return ONLY valid JSON, no explanation, no markdown, no code fences:"
assert DEEPSEEK70_PROMPT.count(_RETURN_LINE) == 1
# Prompt for Mistral Large 123b: DEEPSEEK70_PROMPT plus the fraction rule.
MISTRAL_PROMPT = DEEPSEEK70_PROMPT.replace(_RETURN_LINE, MISTRAL_FRACTION_RULE + _RETURN_LINE)


def _without_example_annotations(prompt):
    """Replace the four example annotation texts in the prompt with placeholders."""
    for old, new in [
        ('"first sub-question, FIRST child so operation is null"', '"<what this sub-question asks>"'),
        ('"leaf, FIRST child so operation is null"', '"<what this leaf estimates>"'),
        ('"another leaf, multiplied with previous"', '"<what this leaf estimates>"'),
        ('"second sub-question, combined with first"', '"<what this sub-question asks>"'),
    ]:
        assert prompt.count(old) == 1, old
        prompt = prompt.replace(old, new)
    return prompt


QWEN_TIME_RULE = """QUANTITIES OVER SEVERAL YEARS: use exactly ONE of these two patterns.
  Pattern A (list the years): the root's children are one leaf per year, joined with "+".
      root = <year 1 value> + <year 2 value> + ... + <last year value>
      Nothing else is multiplied afterwards: the sum IS the total.
  Pattern B (average): two leaves, joined with "*".
      root = <average value per year> * <number of years>
  Never mix them: never multiply a "+" sum of yearly values by the number of years, and
  never call a "+" sum an "average".
- Every leaf is one number in base units (full dollars, not millions). Never use a leaf for
  a formula and never give a leaf the value 0.
- Never calculate with calendar years (e.g. 2026 - 2018). Write the number of years as one
  leaf (e.g. 8).

"""
# Prompt for Qwen2 72b: MISTRAL_PROMPT without the example annotation texts, plus the time rule.
QWEN_PROMPT = _without_example_annotations(MISTRAL_PROMPT).replace(
    _RETURN_LINE, QWEN_TIME_RULE + _RETURN_LINE)
QWEN_PROMPT_MODELS = ("qwen2:72b",)


def _lost_node_values(node: dict, path: str = "root") -> list:
    """Return a problem for each inner node whose own value differs from what its children compute.

    compute_value ignores such values, so they would drop out of the result silently.
    """
    import math
    problems = []
    children = node.get("children") or []
    if children:
        v = node.get("value")
        if path != "root" and isinstance(v, (int, float)) and v > 0:
            computed = compute_value(node)
            if computed <= 0 or abs(math.log10(computed / v)) > 0.18:
                problems.append(f"node '{(node.get('question') or '')[:60]}' holds {v:g} "
                                f"but its children give {computed:g}")
        for i, c in enumerate(children):
            problems += _lost_node_values(c, f"{path}.{i}")
    return problems


def generate_one_tree_ollama_claude_prompt(question: str, model_name: str, max_retries: int = 3) -> dict:
    """Ask a 70b-class Ollama model for one tree with the prompt assigned to it.

    Retries on invalid JSON, a missing root, single-leaf trees and numbers on inner nodes.
    Every attempt is recorded in result["attempts"].
    """
    import re
    attempts = []
    for attempt in range(max_retries):
        try:
            if model_name in USER_MESSAGE_PROMPT_MODELS:
                # DeepSeek-R1: prompt in the user message only
                messages = [{"role": "user", "content": DEEPSEEK70_PROMPT + "\n\n" + question}]
            elif model_name in QWEN_PROMPT_MODELS:
                messages = [{"role": "system", "content": QWEN_PROMPT},
                            {"role": "user", "content": question}]
            elif model_name in ADAPTED_PROMPT_SYSTEM_MODELS:
                # Mistral Large: MISTRAL_PROMPT as system message
                messages = [{"role": "system", "content": MISTRAL_PROMPT},
                            {"role": "user", "content": question}]
            else:
                messages = [{"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": question}]
            response = _BIG_OLLAMA_CLIENT.chat(
                model=model_name,
                messages=messages,
                options={"num_ctx": BIG_OLLAMA_NUM_CTX, "num_predict": BIG_OLLAMA_MAX_TOKENS},
            )
        except Exception as e:  # timeout or connection problem
            attempts.append({"attempt": attempt + 1,
                             "error": f"{type(e).__name__}: {str(e)[:300]}"})
            continue
        raw = response["message"]["content"] or ""
        gen = {"tokens": response.get("eval_count"),
               "seconds": round((response.get("total_duration") or 0) / 1e9, 1)}
        think = re.search(r'<think>(.*?)</think>', raw, flags=re.DOTALL)
        thinking = think.group(1).strip() if think else (response["message"].get("thinking") or "")
        try:
            result = _extract_json(raw)
        except (ValueError, json.JSONDecodeError) as e:
            attempts.append({"attempt": attempt + 1, "error": f"JSON: {e}", "raw_tail": raw[-400:], **gen})
            continue
        root = result.get("root")
        if not isinstance(root, dict):
            attempts.append({"attempt": attempt + 1, "error": "no root node", **gen})
            continue
        fix_null_leaves(root)
        fix_null_operations(root)
        if count_leaves(root) < 2:
            attempts.append({"attempt": attempt + 1,
                             "error": "degenerate tree: only one leaf node, expected a decomposition", **gen})
            continue
        lost = _lost_node_values(root)
        if lost:
            attempts.append({"attempt": attempt + 1, "error": "number on an inner node: " + "; ".join(lost), **gen})
            continue
        if thinking:
            result["thinking"] = thinking
        result["attempts"] = attempts + [{"attempt": attempt + 1, "error": None, **gen}]
        result["n_attempts"] = attempt + 1
        return result
    raise ValueError(" | ".join(f"attempt {a['attempt']}: {a['error']}" for a in attempts) or "failed after retries")


def generate_trees(question: str, model_name: str = "claude-haiku-4-5", n_runs: int = 1) -> list:
    """Run the model n_runs times on one question.

    Each run is a dict with run, strategy_name, answer and tree. A failed run keeps
    its error message instead of raising.
    """
    results = []
    for i in range(n_runs):
        try:
            if model_name in CLAUDE_PROMPT_OLLAMA_MODELS:
                tree = generate_one_tree_ollama_claude_prompt(question, model_name)
            else:
                tree = generate_one_tree_claude(question, model_name)
            tree["root"] = collapse_single_child_chains(tree["root"])
            answer = compute_value(tree["root"])
            results.append({
                "run": i + 1,
                "strategy_name": tree.get("strategy_name", f"Run {i + 1}"),
                "answer": answer,
                "tree": tree
            })
        except Exception as e:
            results.append({
                "run": i + 1,
                "strategy_name": "Error",
                "answer": None,
                "tree": None,
                "error": str(e)
            })
    return results


def fix_null_leaves(node: dict):
    """Set a leaf without a value to 0 and mark its source as missing."""
    if not node.get("children"):
        if node.get("value") is None:
            node["value"] = 0
            node["source"] = "missing"
    else:
        for child in node["children"]:
            fix_null_leaves(child)


def collapse_single_child_chains(node: dict, is_root: bool = True) -> dict:
    """Merge each chain of single-child nodes into one node.

    The merged node keeps the operation of the top node of the chain. If the top node's
    question differs from the remaining node's question, the top question is stored in
    "placed_as". The root keeps its own question, and a single non-leaf child below the
    root is hoisted. Computed values do not change.
    """
    children = node.get("children") or []
    if is_root:
        while len(children) == 1 and children[0].get("children"):
            children = children[0]["children"]
        node["children"] = [collapse_single_child_chains(c, is_root=False) for c in children]
        if node["children"]:
            node["children"][0]["operation"] = None
        return node

    top_question = (node.get("question") or "").strip()
    operation, strategy = node.get("operation"), node.get("strategy")
    current = node
    while len(current.get("children") or []) == 1:
        current = current["children"][0]
    if current is not node:
        current = dict(current)
        current["operation"] = operation
        if not current.get("strategy"):
            current["strategy"] = strategy
        if top_question and top_question != (current.get("question") or "").strip():
            current["placed_as"] = top_question
    if current.get("children"):
        current["children"] = [collapse_single_child_chains(c, is_root=False)
                               for c in current["children"]]
    return current


def fix_null_operations(node: dict):
    """Set the first child's operation to None. Set a missing operation on any other child to "*"."""
    children = node.get("children", [])
    for i, child in enumerate(children):
        if i == 0:
            child["operation"] = None
        elif not child.get("operation"):
            child["operation"] = "*"
        fix_null_operations(child)


def compute_value(node: dict) -> float:
    """Compute a node's value bottom-up by applying the child operations left to right.

    A leaf returns its value, or 0 if the value is missing.
    """
    if not node.get("children"):
        return node.get("value") or 0
    child_values = [compute_value(child) for child in node["children"]]
    result = child_values[0]
    for child, value in zip(node["children"][1:], child_values[1:]):
        op = child.get("operation")
        if op == "*":
            result *= value
        elif op == "/":
            result /= value if value != 0 else 1
        elif op == "+":
            result += value
        elif op == "-":
            result -= value
    return result


import statistics as stats


def semantic_leaf_grouping(leaf_questions: list) -> dict:
    """Map each leaf question to a short canonical label, using Claude Sonnet 4.5.

    Questions that ask for the same quantity receive the same label. If the call fails,
    each question maps to itself.
    """
    if len(leaf_questions) <= 1:
        return {q: q for q in leaf_questions}

    numbered = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(leaf_questions))
    prompt = f"""You are given {len(leaf_questions)} questions from guesstimation problem decompositions.

For each question, write a SHORT canonical label (3-6 words) that names the real-world quantity it asks for.
Questions that ask for the same underlying quantity MUST get EXACTLY THE SAME canonical label: identical string, identical casing.

Rules:
- Be MAXIMALLY AGGRESSIVE in merging. When in doubt, merge.
- Adjectives like "typical", "average", "active", "Nobel-level", "Nobel-caliber", "highly productive" do NOT create different quantities.
- Parenthetical details like "(as of 2026)", "(since 1969)", "(accounting for deaths)" do NOT create different quantities.
- Different phrasings of the same concept MUST get identical labels. Concrete examples:
  * "career span in years", "typical career span", "career length", "career duration" → "career span years"
  * "publications per year", "avg publications per year", "annual publication rate", "papers per year" → "publications per year"
  * "publications per laureate", "average publications per laureate", "publications per economist laureate", "avg publications per living laureate" → "publications per laureate"
  * "adjustment factor", "multiplier", "fudge factor" for a scaling correction → "scaling multiplier"
  * "total laureates", "total Nobel Prize laureates", "all laureates since 1969" → "total laureates count"
  * "fraction still living", "proportion still alive", "survival rate" → "fraction still living"
- Only assign different labels when the questions truly ask for different real-world quantities.

Questions:
{numbered}

Respond with ONLY a JSON object mapping question number (string) to canonical label (string).
No explanation, no markdown, no text before or after.
Example: {{"1": "living laureates count", "2": "living laureates count", "3": "publications per laureate", "4": "publications per laureate", "5": "career span years"}}"""

    try:
        response = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )
        text = response.content[0].text.strip()
        text = text.replace("```json", "").replace("```", "").strip()
        start = text.find('{')
        end = text.rfind('}') + 1
        if start < 0:
            raise ValueError("No JSON found")
        mapping = json.loads(text[start:end])

        result = {}
        for i, q in enumerate(leaf_questions):
            canonical = mapping.get(str(i + 1), q)
            result[q] = canonical
        return result

    except Exception:
        return {q: q for q in leaf_questions}


def canonicalize_tree(node: dict) -> dict:
    """Return a deep copy of the tree without no-op leaves.

    No-op leaves are: *1, /1, +0 and -0. The first child is never removed.
    """
    import copy

    def is_noop_leaf(child: dict) -> bool:
        if child.get("children"):
            return False
        val = child.get("value")
        if not isinstance(val, (int, float)):
            return False
        op = child.get("operation")
        if op in ("*", "/") and abs(val - 1.0) < 1e-9:
            return True
        if op in ("+", "-") and abs(val) < 1e-9:
            return True
        return False

    def prune(n: dict) -> dict:
        n = copy.deepcopy(n)
        children = n.get("children", [])
        if not children:
            return n
        children = [prune(c) for c in children]
        kept = [children[0]] + [c for c in children[1:] if not is_noop_leaf(c)]
        n["children"] = kept
        return n

    return prune(node)


def flag_outliers(results: list, threshold: float = 2.0, abs_floor: float = 1.0) -> list:
    """Set the failed and outlier flags on each run, in place, and return the list.

    A run is failed if it has no positive answer. Among the positive answers (at least three
    are needed), a run is an outlier if it is at least abs_floor log10 units from the median
    AND more than threshold MADs from the median (MAD = median absolute deviation, in log10).
    If the MAD is 0, no run is flagged.

    The key log10_diff_from_loo_mean holds the deviation in MAD units, not a leave-one-out mean.
    """
    import math

    # start every run as not failed and not an outlier
    for r in results:
        r["failed"] = not (r.get("answer") and r["answer"] > 0)
        r["outlier"] = False
        r["log10_diff_from_loo_mean"] = None

    # only positive answers take part
    valid = [(i, r) for i, r in enumerate(results)
             if r.get("answer") and r["answer"] > 0]

    # need at least three positive answers
    if len(valid) < 3:
        return results

    # work in log10 space
    log_answers = [math.log10(r["answer"]) for _, r in valid]
    median_log = stats.median(log_answers)

    # MAD: median absolute deviation
    abs_deviations = [abs(x - median_log) for x in log_answers]
    mad = stats.median(abs_deviations)

    for _, r in valid:
        abs_diff = abs(math.log10(r["answer"]) - median_log)
        # distance from the median in MADs
        deviation = abs_diff / mad if mad > 0 else 0
        r["log10_diff_from_loo_mean"] = round(deviation, 3)
        # outlier: far in log10 units and in MAD units
        r["outlier"] = (abs_diff >= abs_floor) and (deviation > threshold)

    return results