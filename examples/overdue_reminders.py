"""Chase overdue invoices: the agent drafts the emails, you decide which ones go out.

    pip install "langstage-core[agui]"
    python overdue_reminders.py

No API key needed. Set ``MODEL`` (for example ``openai:gpt-4o-mini``, with its LangChain
package and key) and a model writes the emails instead of the template. Emails are written to
``outbox/``, not sent.

The first half is an ordinary LangGraph graph. The second half is the host: everything
langstage-core adds, in one loop.
"""

import asyncio
import csv
import io
import os
from datetime import date
from pathlib import Path

from langchain_core.messages import AIMessage
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt

from langstage_core import decisions_resume
from langstage_core.agui import build_agent, iter_event_frames

TODAY = date(2027, 1, 4)
INVOICES = """number,customer,email,amount,due
1041,Acme,ap@acme.example,1200.00,2026-12-01
1042,Birch & Co,accounts@birch.example,310.50,2027-01-20
1043,Corner Cafe,owner@cornercafe.example,86.00,2026-12-28
"""


# ── your agent ───────────────────────────────────────────────────────


class State(MessagesState):
    emails: list[dict]


def draft(state: State) -> dict:
    """Find what is overdue and write a reminder for each."""
    say = get_stream_writer()
    emails = []
    for row in csv.DictReader(io.StringIO(INVOICES)):
        late = (TODAY - date.fromisoformat(row["due"])).days
        if late > 0:
            say(f"Invoice {row['number']} ({row['customer']}) is {late} days late")
            emails.append({
                "to": row["email"],
                "subject": f"Invoice {row['number']} is overdue",
                "body": write_body(row, late),
            })
    return {"emails": emails}


def write_body(row: dict, late: int) -> str:
    facts = f"Invoice {row['number']} for ${row['amount']} was due on {row['due']}, {late} days ago."
    if not os.environ.get("MODEL"):
        return f"Hello {row['customer']},\n{facts}\nCould you let us know when to expect payment?"
    from langchain.chat_models import init_chat_model

    ask = f"Write a polite payment reminder to {row['customer']}, three sentences at most. {facts}"
    # "nostream": the draft is shown for approval, so it shouldn't also stream as the reply.
    model = init_chat_model(os.environ["MODEL"]).with_config(tags=["nostream"])
    return model.invoke(ask).text


def review(state: State) -> dict:
    """Stop here until a person has answered for every email."""
    answers = interrupt({
        "action_requests": [{"name": "send_email", "args": email} for email in state["emails"]],
        "review_configs": [
            {"action_name": "send_email", "allowed_decisions": ["approve", "edit", "reject"]}
        ],
    })["decisions"]
    going_out = []
    for email, answer in zip(state["emails"], answers):
        if answer["type"] == "edit":
            going_out.append(answer["edited_action"]["args"])
        elif answer["type"] == "approve":
            going_out.append(email)
    return {"emails": going_out}


def send(state: State) -> dict:
    outbox = Path("outbox")
    outbox.mkdir(exist_ok=True)
    for email in state["emails"]:
        text = f"To: {email['to']}\nSubject: {email['subject']}\n\n{email['body']}\n"
        (outbox / f"{email['to']}.txt").write_text(text, encoding="utf-8")
    sent = ", ".join(email["to"] for email in state["emails"]) or "nothing"
    return {"messages": [AIMessage(f"Sent: {sent}")]}


builder = StateGraph(State)
for step in (draft, review, send):
    builder.add_node(step)
builder.add_edge(START, "draft")
builder.add_edge("draft", "review")
builder.add_edge("review", "send")
builder.add_edge("send", END)
graph = builder.compile()


# ── the host ─────────────────────────────────────────────────────────


def decide(request: dict | str) -> dict:
    """Ask about one email: y sends it, n doesn't, anything else replaces its text."""
    if not isinstance(request, dict) or "args" not in request:
        # Not this agent, but yours may ask a plain interrupt("How many people?").
        answer = input(f"\n{request} [y / n / type an answer] ").strip()
        if answer.lower() in ("y", "n", ""):
            return {"type": "approve" if answer.lower() == "y" else "reject"}
        return {"type": "respond", "message": answer}
    email = request["args"]
    print(f"\n  To: {email['to']}\n  {email['subject']}\n  " + email["body"].replace("\n", "\n  "))
    answer = input("Send it? [y / n / type a new text] ").strip()
    if answer.lower() in ("y", "n", ""):
        return {"type": "approve" if answer.lower() == "y" else "reject"}
    return {"type": "edit", "edited_action": {"name": "send_email", "args": {**email, "body": answer}}}


async def main() -> None:
    agent = build_agent(graph)
    message, resume = "Chase the overdue invoices", None
    while True:
        pending = None
        async for frame in iter_event_frames(agent, message, thread_id="january", resume=resume):
            if frame["type"] == "progress":
                print("·", frame["text"])
            elif frame["type"] == "content":
                print(frame["content"], end="", flush=True)  # a model sends a few words at a time
            elif frame["type"] == "interrupt":
                pending = frame["action_requests"]
            elif frame["type"] == "error":
                raise SystemExit(frame["error"])
        if not pending:
            print()
            break
        message, resume = "", decisions_resume([decide(request) for request in pending])


if __name__ == "__main__":
    asyncio.run(main())
