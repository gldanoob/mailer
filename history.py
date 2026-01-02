
import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


class History:
    def __init__(self):
        self.checkpointer = None

    async def init_checkpointer(self, conn: aiosqlite.Connection):
        self.checkpointer = AsyncSqliteSaver(conn)

    async def clear_history(self, thread_id: str):
        if self.checkpointer is None:
            raise ValueError("Checkpointer not initialized.")
        await self.checkpointer.adelete_thread(thread_id=thread_id)

