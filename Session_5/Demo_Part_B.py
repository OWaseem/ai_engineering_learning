"""Session 5 demo, part B: a small agent that uses tools.

The LLM can't touch the billing system itself. It can only ask us to run one of our
tools. Our code runs the tool and sends back the result, in a loop, until the job is
done. The refund tool asks a human to approve it first.
"""
import json

import anthropic

MODEL = "claude-haiku-5-5"
MAX_STEPS = 6            # safety limit: stop even if the agent hasn't finished

client = anthropic.Anthropic()        # uses your `ant auth login` sign-in (or an API key if set)

# A fake billing system, so the demo can't touch anything real
INVOICES = {
    "C-1042": [
        {"invoice_id": "INV-790", "month": "2026-11", "amount": 49.00, "status": "paid"},
        {"invoice_id": "INV-881", "month": "2026-12", "amount": 49.00, "status": "paid"},
        {"invoice_id": "INV-882", "month": "2026-12", "amount": 49.00, "status": "paid"},
    ],
}


# ---------- The tools: ordinary Python functions ----------
def look_up_invoices(customer_id):
    return json.dumps(INVOICES.get(customer_id, []))


def issue_refund(invoice_id, reason):
    answer = input(f"\n  APPROVE refund of {invoice_id} ({reason})? [y/N] ")
    if answer.strip().lower() != "y":
        return "Refund NOT issued: a human declined it."
    return f"Refund issued for {invoice_id}."


FUNCTIONS = {"look_up_invoices": look_up_invoices, "issue_refund": issue_refund}

# ---------- Describing the tools to the model ----------
TOOLS = [
    {
        "name": "look_up_invoices",
        "description": "List a customer's invoices with month, amount and status.",
        "input_schema": {
            "type": "object",
            "properties": {"customer_id": {"type": "string", "description": "e.g. C-1042"}},
            "required": ["customer_id"],
        },
    },
    {
        "name": "issue_refund",
        "description": "Refund one invoice in full. A human must approve it.",
        "input_schema": {
            "type": "object",
            "properties": {
                "invoice_id": {"type": "string"},
                "reason": {"type": "string", "description": "Short reason for the refund"},
            },
            "required": ["invoice_id", "reason"],
        },
    },
]

SYSTEM = ("You are a billing support agent. Use the tools to check the facts before acting. "
          "Only refund an invoice when it is clearly a duplicate. "
          "Finish with a two-sentence summary for the customer.")

task = "Customer C-1042 says they were charged twice in December. Please sort it out."
messages = [{"role": "user", "content": task}]
print("TASK:", task)

# ---------- The agent loop ----------
tokens_in = tokens_out = 0
for step in range(1, MAX_STEPS + 1):
    reply = client.messages.create(
        model=MODEL, max_tokens=2000, system=SYSTEM, tools=TOOLS, messages=messages,
    )
    tokens_in += reply.usage.input_tokens
    tokens_out += reply.usage.output_tokens
    messages.append({"role": "assistant", "content": reply.content})   # keep the whole reply

    if reply.stop_reason != "tool_use":        # no more tools wanted: the agent is done
        print("\nAGENT:", "".join(b.text for b in reply.content if b.type == "text"))
        break

    results = []
    for block in reply.content:
        if block.type == "tool_use":
            print(f"\nstep {step}: the model asks to run {block.name}({json.dumps(block.input)})")
            output = FUNCTIONS[block.name](**block.input)
            print("  result:", output)
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})
    messages.append({"role": "user", "content": results})
else:
    print(f"\nStopped after {MAX_STEPS} steps without finishing.")

print(f"\n(model calls: {step}, tokens in: {tokens_in}, out: {tokens_out})")