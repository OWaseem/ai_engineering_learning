import json
import anthropic

client = anthropic.Anthropic()        # uses your `ant auth login` sign-in (or an API key if set)
MODEL = "claude-haiku-5-5"            # Anthropic's fastest, cheapest current model

def get_text(response):
    """Join the text parts of a reply. Newer models can send a 'thinking'
    part first, so content[0] is not always the answer."""
    text = "".join(b.text for b in response.content if b.type == "text")
    if not text:
        raise RuntimeError(f"No text in reply (stop_reason={response.stop_reason}); "
                           "try a larger max_tokens.")
    return text

ticket = ("Hi, I've been charged twice for my December invoice and I need one of "
          "the payments refunded before our accounts close on Friday.")

# ---------- Version 1: a vague prompt ----------
vague = client.messages.create(
    model=MODEL,
    max_tokens=1000,
    messages=[{"role": "user", "content": f"Look at this ticket: {ticket}"}],
)
print("VAGUE PROMPT ->")
print(get_text(vague))
print()

# ---------- Version 2: role, clear rules, fixed JSON format ----------
system_prompt = (
    "You triage customer support tickets for a software company. "
    "Reply with JSON only, no other text, using exactly these keys: "
    '"category" (one of: billing, technical, account, other), '
    '"urgency" (one of: low, medium, high), '
    '"summary" (one sentence for a support manager).'
)
clear = client.messages.create(
    model=MODEL,
    max_tokens=1000,
    system=system_prompt,
    messages=[{"role": "user", "content": f"<ticket>{ticket}</ticket>"}],
)
text = get_text(clear).strip()

# Models sometimes wrap JSON in ``` fences; remove them before parsing
if text.startswith("```"):
    text = text.strip("`").removeprefix("json").strip()
result = json.loads(text)

print("STRUCTURED PROMPT ->")
print("category:", result["category"])
print("urgency: ", result["urgency"])
print("summary: ", result["summary"])

# ---------- Tokens are what you pay for ----------
print()
print("tokens in:", clear.usage.input_tokens, " tokens out:", clear.usage.output_tokens)