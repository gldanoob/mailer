import asyncio
import os
import shutil

import aiosqlite
import discord
import yaml
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import (ModelCallLimitMiddleware,
                                         SummarizationMiddleware)
from langchain_core.messages import AIMessage, HumanMessage
from langchain_deepseek import ChatDeepSeek
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.interceptors import MCPToolCallRequest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from mcp.types import CallToolResult, TextContent

from history import History

load_dotenv()

intents = discord.Intents.default()
intents.message_content = True
client = discord.Client(intents=intents)

message_history = History()


def is_alive_patch(self):
    return True


if not hasattr(aiosqlite.Connection, "is_alive"):
    setattr(aiosqlite.Connection, "is_alive", is_alive_patch)


async def get_zoho_mail_tools():
    client = MultiServerMCPClient(
        {
            "zoho_mail": {
                "transport": "streamable_http",
                "url": os.getenv("ZOHO_MAIL_MCP_URL", ""),
            },
        },
    )

    tools = await client.get_tools()
    return tools


async def init_agent(conn: aiosqlite.Connection):
    with open("prompt.txt", "r") as f:
        system_prompt = f.read()
    model = ChatDeepSeek(model="deepseek-reasoner")
    checkpointer = AsyncSqliteSaver(conn)

    agent = create_agent(
        name="mail_reader",
        model=model,
        system_prompt=system_prompt,
        tools=await get_zoho_mail_tools(),
        checkpointer=checkpointer,  # Will propagate to sub-agents
        middleware=[SummarizationMiddleware(
            model=model,
            trigger=("fraction", 0.6),
            keep=("messages", 10)
        )],
    )

    return agent


async def main():
    async with aiosqlite.connect("researcher_state.db") as conn:
        agent = await init_agent(conn)

        @client.event
        async def on_ready():
            print(f'We have logged in as {client.user}')

        @client.event
        async def on_message(message):
            if message.author == client.user:
                return

            if not message.channel.id == int(os.getenv("DISCORD_CHANNEL_ID", "0")):
                return

            content = message.content.strip().lower()
            channel = message.channel

            if content == "reset":
                await message_history.clear_history(thread_id="1")

            async for chunk in agent.astream(
                input={
                    "messages": [HumanMessage(content=content)],
                },
                config={"configurable": {"thread_id": 1}}
            ):
                messages = chunk.get("model", {}).get("messages", [])
                for message in messages:
                    if isinstance(message, AIMessage):
                        reasoning_content = message.additional_kwargs.get("reasoning_content", "")
                        if type(reasoning_content) == str and len(reasoning_content) > 0:
                            with open("reasoning.txt", "w") as f:
                                f.write(reasoning_content)
                            file = discord.File("reasoning.txt", filename="reasoning.txt")
                            await channel.send(file=file)
                        if message.tool_calls:
                            embed = discord.Embed(
                                title="Tool Calls",
                                color=0x0000ff
                            )
                            for tool_call in message.tool_calls:
                                args_yaml = yaml.dump(tool_call['args'], default_flow_style=False)
                                embed.add_field(
                                    name=f"{tool_call['name']}",
                                    value=f"{args_yaml}",
                                    inline=False
                                )
                            await channel.send(embed=embed)
                        if message.content:
                            await channel.send(message.content)

        await client.start(os.getenv("DISCORD_TOKEN", ""))
if __name__ == "__main__":
    asyncio.run(main())
