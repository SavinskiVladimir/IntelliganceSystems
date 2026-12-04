"""MCP stdio client and Ollama tool-calling orchestration."""
import asyncio
import json
import re
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from ollama import AsyncClient

ROOT = Path(__file__).resolve().parents[1]
MODEL = "qwen3:1.7b"
SYSTEM_PROMPT = """Ты агент, использующий MCP-инструменты формальной логики. Отвечай на русском.
ВАЖНО: никогда не выдавай свою интуицию за формальное доказательство.
Сначала выдели высказывания, однозначные аксиомы (операторы ! * + ->), факты и цель.
Если пользователь задаёт схему задачи явно, следуй только этой схеме.
Нельзя придумывать аксиомы, изменять значения терминов или добавлять факты ради желаемого результата.
Сначала вызывай load_model для новой задачи; затем check_consistency и prove_theorem.
Если условий недостаточно для формализации, задай вопрос, не выдумывай их.
Статусы: TRUE=следует, FALSE=следует отрицание, UNKNOWN=не определено, INCONSISTENT=база противоречива.
Если MCP выдаёт error, сообщи об ошибке. Не утверждай, что инструмент был вызван, если не вызывал его.
При формировании ответа опирайся на результат MCP и различай условные выводы и реальные решения.
"""


def tools_from_mcp(result):
    return [{"type": "function", "function": {"name": t.name,
            "description": t.description or "", "parameters": t.inputSchema}}
            for t in result.tools]


def decode_mcp_result(result):
    if getattr(result, "structuredContent", None):
        return result.structuredContent
    chunks = []
    for content in result.content:
        if getattr(content, "type", None) == "text":
            try:
                chunks.append(json.loads(content.text))
            except ValueError:
                chunks.append(content.text)
    if len(chunks) == 1:
        return chunks[0]
    return chunks


class LocalAgent:
    def __init__(self, model=MODEL):
        self.model = model
        self.stack = AsyncExitStack()
        self.session = None
        self.llm = AsyncClient(host="http://localhost:11434", timeout=120)
        self.history = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.tools = []
        self.available = set()

    async def __aenter__(self):
        params = StdioServerParameters(command=sys.executable,
                   args=["-m", "mcp_server.server"])
        # We pass PYTHONPATH explicitly so PyCharm's working directory is irrelevant.
        import os
        params.env = {**os.environ, "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
        reader, writer = await self.stack.enter_async_context(stdio_client(params))
        self.session = await self.stack.enter_async_context(ClientSession(reader, writer))
        await self.session.initialize()
        discovered = await self.session.list_tools()
        self.tools = tools_from_mcp(discovered)
        self.available = {tool["function"]["name"] for tool in self.tools}
        return self

    async def __aexit__(self, *exc):
        await self.stack.aclose()

    async def call_tool(self, name, arguments):
        if name not in self.available:
            return {"error": "Unknown tool", "name": name}
        response = await self.session.call_tool(name, arguments=arguments)
        return decode_mcp_result(response)

    async def ask(self, question: str, max_turns=8) -> str:
        self.history.append({"role": "user", "content": question})
        proof_result = None
        asked_for_proof = bool(re.search(r"(?:теорем\w*|доказ\w*|проверь\s+следован\w*)", question, re.I))
        # Reliable fallback for an explicitly named atomic goal. More complex goals
        # must be supplied by a tool call, never guessed from free-form prose.
        match = re.search(r"теорем[уы]\s+([A-Za-z_][A-Za-z_0-9]*)\b", question, re.I)
        explicit_goal = match.group(1) if match else None
        for _ in range(max_turns):
            response = await self.llm.chat(model=self.model, messages=self.history,
                         tools=self.tools, stream=False, think=False,
                         options={"num_ctx": 4096, "temperature": 0})
            message = response.message
            self.history.append(message.model_dump(exclude_none=True))
            calls = message.tool_calls or []
            if not calls:
                if asked_for_proof and proof_result is None:
                    if explicit_goal:
                        print(f"  [MCP] prove_theorem({json.dumps({'formula': explicit_goal}, ensure_ascii=False)}) [обязательная проверка]")
                        proof_result = await self.call_tool("prove_theorem", {"formula": explicit_goal})
                        print("  [MCP result]", json.dumps(proof_result, ensure_ascii=False)[:1000])
                        self.history.append({"role": "user", "content":
                            "Прежде чем отвечать, используй только следующий действительный результат MCP prove_theorem. "
                            "Не утверждай того, чего нет в результате: " + json.dumps(proof_result, ensure_ascii=False)})
                        # The verified result is returned deterministically, so the
                        # final response cannot be hallucinated by a small model.
                        return ("Проверка через MCP:\n" +
                                json.dumps(proof_result, ensure_ascii=False, indent=2))
                    return ("Модель не вызвала prove_theorem. Формальное доказательство НЕ выполнено. "
                            "Укажите цель явно, например: «проверь теорему c», "
                            "или воспользуйтесь /demo либо загруженной JSON-схемой.")
                if proof_result is not None:
                    return ("Результат проверки MCP:\n" +
                            json.dumps(proof_result, ensure_ascii=False, indent=2) +
                            "\n\nПояснение модели (может содержать неточности):\n" +
                            (message.content or "Нет пояснения"))
                return message.content or "Модель не вернула ответ. Попробуйте уточнить схему."
            for call in calls:
                name = call.function.name
                args = call.function.arguments or {}
                print(f"  [MCP] {name}({json.dumps(args, ensure_ascii=False)[:350]})")
                result = await self.call_tool(name, args)
                print("  [MCP result]", json.dumps(result, ensure_ascii=False)[:650])
                if name == "prove_theorem":
                    proof_result = result
                self.history.append({"role": "tool", "tool_name": name,
                                     "content": json.dumps(result, ensure_ascii=False)})
        return ("Достигнут лимит вызовов. " +
                ("Последний проверенный результат MCP:\n" + json.dumps(proof_result, ensure_ascii=False, indent=2)
                 if proof_result is not None else "Формальное доказательство не завершено."))

    async def load_json(self, filename: str):
        data = json.loads(Path(filename).read_text(encoding="utf-8"))
        return await self.call_tool("load_model", {k: data[k] for k in ("propositions", "axioms", "facts")})


async def main():
    model = MODEL
    print("Локальный логический MCP-агент | Ollama:", model)
    print("Команды: /demo — тест MCP без LLM, /load путь.json — загрузить схему, /exit — выход")
    try:
        async with LocalAgent(model) as agent:
            while True:
                user = await asyncio.to_thread(input, "\nВы> ")
                if user.strip() == "/exit": break
                if not user.strip(): continue
                if user.strip() == "/demo":
                    result = await agent.load_json(str(ROOT / "examples" / "student.json"))
                    print("Загрузка:", json.dumps(result, ensure_ascii=False, indent=2))
                    result = await agent.call_tool("prove_theorem", {"formula": "c"})
                    print("Доказательство:", json.dumps(result, ensure_ascii=False, indent=2))
                    continue
                if user.startswith("/load "):
                    print(json.dumps(await agent.load_json(user[6:].strip().strip('"')),
                                     ensure_ascii=False, indent=2))
                    continue
                try:
                    answer = await agent.ask(user)
                    print("\nАгент>", answer)
                except Exception as error:
                    print("Ошибка запроса:", error)
    except (ConnectionError, OSError) as error:
        print("Ошибка запуска:", error)
        print("Проверьте Ollama и установку зависимостей.")

if __name__ == "__main__":
    asyncio.run(main())
