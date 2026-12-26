"""The interview of the AI owner: the system text, the question of the firm and up to five calls of the tax calculator, after
which the model must return its probability. The same loop is used for every language model that can call a function; only the
call of the model differs. A model object has two methods: chat(messages, tools) returns the reply as a dictionary with the
message to append, the list of calculator calls as (identifier, arguments) and the text; tool_message(identifier, result) returns
the message that carries the result of a call. Ollama serves the open models on the same computer; the hosted models are called
through the chat interface of their provider.
Nemotron 3.5 reads a state and a yes or no question and returns the probability of yes in one pass, with no calculator:
decision_request() gives the mapping of the question."""
import json
import re
import urllib.request

from owner_prompt import SYSTEM, OUTPUT
from tax_calculator import TOOL, tax_calculator

TURNS = 6      # the model may use the calculator in the first five turns
ATTEMPTS = 3   # a firm with no valid probability is asked again, up to three times


def parsed(content):
    """Probability in the reply, or None when the reply is not the requested JSON object."""
    m = re.search(r"\{[^{}]*\}", content or "")
    if m:
        try: q = json.loads(m[0])["p_micro"]
        except (ValueError, TypeError, KeyError): return None
        if type(q) in (float, int) and 0 <= q <= 1: return float(q)
    return None


def ask(model, year, text, values, activity, preceding=False):
    """One attempt. values holds the revenue, profit and employees shown to the model (those that the accounts report)."""
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    for turn in range(TURNS):
        last = turn == TURNS - 1
        if last: msgs.append({"role": "user", "content": "No more calculations are available. " + OUTPUT})
        out = model.chat(msgs, None if last else [TOOL])
        msgs.append(out["message"])
        if out["calls"] and not last:
            for call_id, args in out["calls"]:
                try:
                    if not isinstance(args, dict): raise TypeError("arguments are not an object")
                    if not activity and args.get("regime") == "micro": raise ValueError("Activity unknown. Apply the alternative statutory rates.")
                    if args.get("year", "this_year") != "this_year": raise ValueError("This calculator covers only the supplied year.")
                    if not all(args.get(k) is not None or k in values for k in ("revenue", "profit", "employees")): raise ValueError("Supply the missing scenario assumptions.")
                    rev = values.get("revenue", args.get("revenue", 0)); pr = values.get("profit", args.get("profit", 0))
                    defaults = {"revenue": rev, "margin": pr / rev if rev else 0, "employees": values.get("employees", args.get("employees", 0))}
                    kwargs = dict(args); kwargs.setdefault("profit", pr)
                    result = tax_calculator(year, activity, defaults, preceding=preceding, **kwargs)
                except (ValueError, TypeError, KeyError) as e: result = {"unavailable": str(e)}
                msgs.append(model.tool_message(call_id, json.dumps(result)))
            continue
        q = parsed(out["content"])
        if q is not None: return q
        msgs.append({"role": "user", "content": OUTPUT})
    return None


def interview(model, year, text, values, activity, preceding=False):
    """Probability that the firm is registered as a microenterprise, or None after three attempts with no valid answer."""
    for _ in range(ATTEMPTS):
        q = ask(model, year, text, values, activity, preceding)
        if q is not None: return q
    return None


class Ollama:
    """An open model served by Ollama on this computer (Qwen 4, gpt-oss-120b): temperature 0, seed 0, context of 8,192 tokens."""
    def __init__(self, port, tag, think=False, num_predict=256):
        self.url = f"http://127.0.0.1:{port}/api/chat"; self.tag = tag; self.think = think; self.num_predict = num_predict

    def chat(self, msgs, tools):
        payload = dict(model=self.tag, messages=msgs, think=self.think, stream=False, options=dict(temperature=0, seed=0, num_ctx=8192, num_predict=self.num_predict))
        if tools: payload["tools"] = tools
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as f: message = json.load(f)["message"]
        calls = [(t["function"]["name"], t["function"]["arguments"]) for t in message.get("tool_calls", [])]
        return dict(message={k: v for k, v in message.items() if k in ("role", "content", "tool_calls")}, calls=calls, content=message.get("content", ""))

    def tool_message(self, name, result):
        return dict(role="tool", tool_name=name, content=result)


CALC = " Use the tax calculator for the supplied scenario if needed."
HEAD = "What is the probability that the tax register will list this company as a microenterprise on the "
Q = re.compile(r"\n\n" + re.escape(HEAD) + r"([^\n?]+) registry snapshot\?\n([^\n]+)\n" + re.escape(OUTPUT) + r"\s*$")


def decision_request(text):
    """Request for Nemotron 3.5: the state is the text up to the question; the instructions are the system text without
    its sentence on the calculator, the question turned into a yes or no question, and the guidance paragraph unchanged.
    The answer is the probability of yes."""
    m = Q.search(text); assert m and SYSTEM.endswith(CALC)
    return dict(state=text[:m.start()], questions=dict(micro=dict(type="noul", instructions=f"{SYSTEM[:-len(CALC)]} Will the tax register list this company as a microenterprise on the {m[1]} registry snapshot? {m[2]}")))
