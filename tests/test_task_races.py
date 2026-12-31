"""Two answers at once, and a cancel that lands as a worker picks the task up."""

import asyncio

from langstage_core import InMemoryTaskStore, TaskRunner


class SlowStore(InMemoryTaskStore):
    """Yields on every read, as a database-backed store does."""

    async def get(self, task_id):
        task = await super().get(task_id)
        await asyncio.sleep(0.01)
        return task


class Adapter:
    def __init__(self):
        self.sent = []

    async def has_unfinished_run(self, thread_id):
        await asyncio.sleep(0.02)
        return False

    def submit_continue(self, thread_id):
        self.sent.append("continue")
        return object()

    def submit_message(self, *a, **k):
        self.sent.append("message")
        return object()

    def submit_decisions(self, thread_id, decisions):
        self.sent.append(decisions)
        return object()

    def cancel(self, thread_id):
        return False


def test_only_one_of_two_simultaneous_answers_is_accepted():
    async def go():
        store, adapter = SlowStore(), Adapter()
        runner = TaskRunner(adapter, store)
        tid = await runner.enqueue(title="t", prompt="p")
        await store.update(tid, state="review_needed", interrupt={"action_requests": ["Send?"]})
        got = await asyncio.gather(
            runner.resume(tid, [{"type": "approve"}]), runner.resume(tid, [{"type": "reject"}]))
        await asyncio.sleep(0.05)
        logged = [e for e in await store.get_events(tid) if e["type"] == "resume"]
        await runner.shutdown()
        return got, logged, adapter.sent

    got, logged, sent = asyncio.run(go())
    assert got == [True, False]
    assert len(logged) == len(sent) == 1


def test_a_task_cancelled_as_it_is_picked_up_does_not_run():
    async def go():
        store, adapter = InMemoryTaskStore(), Adapter()
        runner = TaskRunner(adapter, store, concurrency=1)
        await runner.start()
        tid = await runner.enqueue(title="t", prompt="p")
        await asyncio.sleep(0.005)
        assert (await store.get(tid))["state"] == "ongoing"
        assert await runner.cancel(tid)
        await asyncio.sleep(0.05)
        state = (await store.get(tid))["state"]
        await runner.shutdown()
        return state, adapter.sent

    assert asyncio.run(go()) == ("cancelled", [])


def test_list_is_newest_first_within_one_second():
    async def go():
        store = InMemoryTaskStore()
        runner = TaskRunner(Adapter(), store)
        for name in "ABC":
            await runner.enqueue(title=name, prompt="p")
        return [t["title"] for t in await store.list()]

    assert asyncio.run(go()) == ["C", "B", "A"]
