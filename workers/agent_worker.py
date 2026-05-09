"""
Agent worker — consumes RabbitMQ queues and runs agents.

Start with:
  python -m workers.agent_worker

This is the RabbitMQ consumer counterpart to message_bus.py.
Each worker process listens on all three agent queues simultaneously.
You can scale by running multiple instances of this file.
"""
import asyncio
import sys
import os

# Make sure project root is on the path when run as a module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


async def main():
    from message_bus import get_bus
    from agents.researcher import research
    from agents.critic     import critique
    from agents.summarizer import summarize

    bus = await get_bus()

    if not bus.available:
        print("❌ RabbitMQ not available — worker cannot start")
        return

    # Register each agent as a consumer of its own queue
    await bus.consume("research",  research)
    await bus.consume("critique",  critique)
    await bus.consume("summarize", summarize)

    print("🚀 RAXUS agent worker running — press Ctrl+C to stop")
    try:
        await asyncio.Future()   # run forever
    except asyncio.CancelledError:
        pass
    finally:
        await bus.close()
        print("👋 Worker stopped")


if __name__ == "__main__":
    asyncio.run(main())