"""
Message bus — async RabbitMQ pub/sub for inter-agent communication.

Each agent registers as a consumer of its own durable queue.
The pipeline publishes a task, then waits for the result on a
per-correlation-id reply queue.

Queues:
  raxus.research  — consumed by ResearcherAgent worker
  raxus.critique  — consumed by CriticAgent worker
  raxus.summarize — consumed by SummarizerAgent worker
  raxus.results   — all result replies land here (filtered by correlation_id)

Graceful degradation:
  If RabbitMQ is not available, MessageBus.available is False and the
  pipeline falls back to direct in-process calls (existing behaviour).
"""
import asyncio
import json
import os
import uuid
from typing import Awaitable, Callable, Optional

RABBITMQ_URL = os.getenv("RABBITMQ_URL", "amqp://guest:guest@localhost/")

QUEUES = {
    "research":  "raxus.research",
    "critique":  "raxus.critique",
    "summarize": "raxus.summarize",
    "results":   "raxus.results",
}


class MessageBus:
    """
    Async RabbitMQ client.

    Usage — publisher side (server.py):
        bus = await get_bus()
        if bus.available:
            corr_id = await bus.publish("research", state)
            result  = await bus.wait_for_result(corr_id, timeout=90)
        else:
            result = await research(state)   # direct fallback

    Usage — consumer side (workers/agent_worker.py):
        bus = await get_bus()
        await bus.consume("research", research)
        await asyncio.Future()   # run forever
    """

    def __init__(self):
        self._connection = None
        self._channel    = None
        self.available   = False

    async def connect(self) -> bool:
        """
        Attempt to connect to RabbitMQ.
        Returns True on success, False if RabbitMQ is not reachable.
        """
        try:
            import aio_pika
            self._connection = await aio_pika.connect_robust(
                RABBITMQ_URL,
                timeout=5,
            )
            self._channel = await self._connection.channel()
            await self._channel.set_qos(prefetch_count=1)

            # Declare all queues (idempotent — safe to call multiple times)
            for q_name in QUEUES.values():
                await self._channel.declare_queue(q_name, durable=True)

            self.available = True
            print(f"✅ RabbitMQ connected ({RABBITMQ_URL})")
            return True

        except Exception as e:
            print(f"⚠ RabbitMQ not available ({e}) — falling back to direct calls")
            self.available = False
            return False

    # ── Publish ───────────────────────────────────────────────────────────────

    async def publish(self, queue_key: str, payload: dict) -> str:
        """
        Publish a task payload to the named queue.
        Returns a correlation_id that can be used to fetch the result.
        """
        import aio_pika

        correlation_id = str(uuid.uuid4())
        queue_name     = QUEUES[queue_key]

        await self._channel.default_exchange.publish(
            aio_pika.Message(
                body=json.dumps(payload).encode(),
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                correlation_id=correlation_id,
                reply_to=QUEUES["results"],
            ),
            routing_key=queue_name,
        )
        print(f"📨 Published → {queue_name} [{correlation_id[:8]}]")
        return correlation_id

    # ── Consume ───────────────────────────────────────────────────────────────

    async def consume(
        self,
        queue_key: str,
        handler: Callable[[dict], Awaitable[dict]],
    ) -> None:
        """
        Register an async handler for messages arriving on queue_key.
        handler(payload: dict) → dict (the result, published back to reply_to)
        """
        import aio_pika

        queue = await self._channel.get_queue(QUEUES[queue_key])

        async def on_message(message: aio_pika.IncomingMessage):
            async with message.process(requeue_on_error=True):
                try:
                    payload = json.loads(message.body)
                    print(f"📬 Received from {QUEUES[queue_key]} [{message.correlation_id[:8] if message.correlation_id else '?'}]")
                    result = await handler(payload)

                    # Publish result back to caller's reply queue
                    if message.reply_to:
                        await self._channel.default_exchange.publish(
                            aio_pika.Message(
                                body=json.dumps(result).encode(),
                                correlation_id=message.correlation_id,
                            ),
                            routing_key=message.reply_to,
                        )
                except Exception as e:
                    print(f"⚠ Handler error on {QUEUES[queue_key]}: {e}")
                    raise  # triggers requeue_on_error

        await queue.consume(on_message)
        print(f"👂 Worker listening on {QUEUES[queue_key]}")

    # ── Wait for result ───────────────────────────────────────────────────────

    async def wait_for_result(
        self,
        correlation_id: str,
        timeout: float = 120.0,
    ) -> dict:
        """
        Block until a result with the given correlation_id arrives on
        the results queue, or raise asyncio.TimeoutError.
        """
        results_queue = await self._channel.get_queue(QUEUES["results"])
        loop          = asyncio.get_event_loop()
        future: asyncio.Future = loop.create_future()

        async def on_result(message):
            async with message.process():
                if message.correlation_id == correlation_id:
                    if not future.done():
                        future.set_result(json.loads(message.body))

        consumer_tag = await results_queue.consume(on_result)
        try:
            return await asyncio.wait_for(future, timeout=timeout)
        finally:
            await results_queue.cancel(consumer_tag)

    # ── Disconnect ────────────────────────────────────────────────────────────

    async def close(self):
        if self._connection:
            await self._connection.close()
            self.available = False


# ── Singleton ─────────────────────────────────────────────────────────────────

_bus: Optional[MessageBus] = None


async def get_bus() -> MessageBus:
    """Return the process-wide MessageBus singleton (auto-connects on first call)."""
    global _bus
    if _bus is None:
        _bus = MessageBus()
        await _bus.connect()
    return _bus