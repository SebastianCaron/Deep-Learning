from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from ollama import AsyncClient

DEFAULT_QUERIES_PATH = Path(__file__).resolve().parent / "benchmark_queries.json"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANDIDATE_MODELS = ["qwen3.5:9b", "qwen2.5:7b"]


def _parse_tool_result(call_result) -> tuple[str, dict]:
    if not call_result.content:
        err = {"error": "Réponse MCP vide."}
        return json.dumps(err, ensure_ascii=False), err
    raw_text = getattr(call_result.content[0], "text", "")
    try:
        return raw_text, json.loads(raw_text)
    except json.JSONDecodeError:
        return raw_text, {"error": raw_text}


def _mcp_to_ollama_tools(tools_response) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", {}),
            },
        }
        for tool in tools_response.tools
    ]


async def _resolve_ollama_model(client: AsyncClient, preferred_model: str | None) -> str:
    tags = await client.list()
    installed = [m.model for m in tags.models]

    if preferred_model:
        if preferred_model in installed:
            return preferred_model
        raise RuntimeError(f"Modèle Ollama '{preferred_model}' introuvable. Disponibles : {installed}")

    for candidate in CANDIDATE_MODELS:
        if candidate in installed:
            return candidate
    raise RuntimeError(
        f"Aucun des modèles candidats {CANDIDATE_MODELS} n'est installé dans Ollama. Disponibles : {installed}"
    )


async def _run_single_llm_query(
    client: AsyncClient,
    session: ClientSession,
    model_name: str,
    system_prompt: str,
    ollama_tools: list[dict],
    q: dict,
    max_turns: int = 6,
) -> dict:
    q_id = q["id"]
    category = q["category"]
    prompt = q["prompt"]
    t0 = time.time()

    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]

    called_tools: list[str] = []
    called_calls: list[dict] = []
    tool_outputs: list[tuple[str, dict]] = []
    final_answer = ""
    error_msg = None

    chat_kwargs = {"options": {"temperature": 0.0}}
    if "qwen3" in model_name.lower():
        chat_kwargs["think"] = False

    try:
        for _ in range(max_turns):
            response = await client.chat(
                model=model_name,
                messages=messages,
                tools=ollama_tools,
                **chat_kwargs,
            )
            msg = response.message
            assistant_msg: dict = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                assistant_msg["tool_calls"] = [
                    {"function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in msg.tool_calls
                ]
            messages.append(assistant_msg)

            if not msg.tool_calls:
                final_answer = (msg.content or "").strip()
                break

            for tc in msg.tool_calls:
                t_name = tc.function.name
                raw_args = tc.function.arguments
                if isinstance(raw_args, str):
                    t_args = json.loads(raw_args) if raw_args.strip() else {}
                else:
                    t_args = dict(raw_args or {})

                called_tools.append(t_name)
                called_calls.append({"tool": t_name, "args": t_args})
                mcp_res = await session.call_tool(t_name, arguments=t_args)
                raw_text, parsed_out = _parse_tool_result(mcp_res)
                tool_outputs.append((t_name, parsed_out))

                messages.append({
                    "role": "tool",
                    "tool_name": t_name,
                    "content": raw_text,
                })
        else:
            final_answer = (messages[-1].get("content") or "").strip()
    except Exception as e:
        error_msg = str(e)

    duration_ms = round((time.time() - t0) * 1000, 1)

    if error_msg is not None:
        return {
            "id": q_id,
            "category": category,
            "prompt": prompt,
            "expected_call": q.get("expected_tool") or " -> ".join(q.get("expected_chain", [])),
            "called_tools": called_tools,
            "called_calls": called_calls,
            "tool_selection_ok": False,
            "output_valid": False,
            "status": "FAIL",
            "duration_ms": duration_ms,
            "summary": f"Exception : {error_msg}",
        }

    # Vérification de la sélection d'outils et du retour MCP
    if "expected_chain" in q:
        expected_chain = q["expected_chain"]
        # Vérifie que chaque outil de la chaîne attendue a été appelé dans le bon ordre
        idx = 0
        for ct in called_tools:
            if idx < len(expected_chain) and ct == expected_chain[idx]:
                idx += 1
        tool_selection_ok = idx == len(expected_chain)
        output_valid = bool(tool_outputs) and all("error" not in out for _, out in tool_outputs)
        expected_call_str = " -> ".join(expected_chain)
        summary_msg = f"Appels : {called_calls}"
    else:
        expected_tool = q["expected_tool"]
        expected_field = q.get("expected_output_field")
        tool_selection_ok = expected_tool in called_tools

        matching_outputs = [out for name, out in tool_outputs if name == expected_tool]
        if expected_field == "error":
            output_valid = bool(matching_outputs) and any("error" in out for out in matching_outputs)
            summary_msg = f"Appels : {called_calls} | Erreur JSON retournée : {output_valid}"
        else:
            output_valid = bool(matching_outputs) and any(
                expected_field in out and "error" not in out for out in matching_outputs
            )
            summary_msg = f"Appels : {called_calls} | Champ '{expected_field}' validé : {output_valid}"

    is_success = tool_selection_ok and output_valid
    return {
        "id": q_id,
        "category": category,
        "prompt": prompt,
        "expected_call": expected_call_str if "expected_chain" in q else q["expected_tool"],
        "called_tools": called_tools,
        "called_calls": called_calls,
        "tool_selection_ok": tool_selection_ok,
        "output_valid": output_valid,
        "status": "PASS" if is_success else "FAIL",
        "duration_ms": duration_ms,
        "summary": summary_msg,
        "llm_answer_preview": final_answer[:180],
    }


async def _run_benchmark_async(
    queries_data: dict,
    model_name: str | None = None,
    mcp_device: str | None = None,
    limit: int | None = None,
) -> tuple[str, list[str], list[dict]]:
    client = AsyncClient()
    selected_model = await _resolve_ollama_model(client, model_name)

    env = os.environ.copy()
    if mcp_device:
        env["ART_EXPLORER_DEVICE"] = mcp_device

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.serv_mcp.mcp_server"],
        cwd=str(PROJECT_ROOT),
        env=env,
    )

    queries = queries_data["queries"][:limit] if limit else queries_data["queries"]
    results = []

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools_response = await session.list_tools()
            available_tools = sorted(t.name for t in tools_response.tools)
            ollama_tools = _mcp_to_ollama_tools(tools_response)
            print(f"Modèle Ollama actif : {selected_model}")
            print(f"Outils MCP découverts : {available_tools}")

            for q in queries:
                res_item = await _run_single_llm_query(
                    client=client,
                    session=session,
                    model_name=selected_model,
                    system_prompt=queries_data["system_prompt"],
                    ollama_tools=ollama_tools,
                    q=q,
                )
                results.append(res_item)
                print(
                    f"  [{res_item['status']}] {res_item['id']} ({res_item['category']}) "
                    f"-> {res_item['called_tools']} ({res_item['duration_ms']} ms)"
                )

    return selected_model, available_tools, results


def run_assistant_benchmark(
    queries_path: str | Path = DEFAULT_QUERIES_PATH,
    output_path: str = "./rapports/assistant_benchmark_results.json",
    model_name: str | None = None,
    mcp_device: str | None = "cpu",
    limit: int | None = None,
):
    with open(queries_path, "r", encoding="utf-8") as f:
        queries_data = json.load(f)

    print("=" * 80)
    print("ÉVALUATION RÉELLE DE L'INTÉGRATION MCP + CHATBOT OLLAMA (TOOL CALLING)")
    print(f"Serveur : src.serv_mcp.mcp_server (stdio) | Device MCP : {mcp_device or 'auto'}")
    print("=" * 80)

    selected_model, available_tools, results = asyncio.run(
        _run_benchmark_async(
            queries_data=queries_data,
            model_name=model_name,
            mcp_device=mcp_device,
            limit=limit,
        )
    )

    total = len(results)
    success_count = sum(1 for r in results if r["status"] == "PASS")
    tool_sel_count = sum(1 for r in results if r["tool_selection_ok"])

    summary = {
        "test_mode": "ollama_mcp_stdio_tool_calling",
        "llm_tested": selected_model,
        "mcp_device": mcp_device or "auto",
        "registered_mcp_tools": available_tools,
        "system_prompt": queries_data["system_prompt"],
        "total_queries": total,
        "tool_selection_success": tool_sel_count,
        "tool_selection_rate_percent": round(tool_sel_count / total * 100.0, 1) if total else 0.0,
        "successful_calls": success_count,
        "success_rate_percent": round(success_count / total * 100.0, 1) if total else 0.0,
        "mean_latency_ms": round(sum(r["duration_ms"] for r in results) / total, 1) if total else 0.0,
        "benchmark_details": results,
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print(f"Modèle LLM : {selected_model}")
    print(f"Sélection d'outils : {tool_sel_count}/{total} ({summary['tool_selection_rate_percent']}%)")
    print(f"Succès bout-en-bout : {success_count}/{total} ({summary['success_rate_percent']}%)")
    print(f"Latence moyenne : {summary['mean_latency_ms']} ms")
    print(f"Rapport sauvegardé dans : {out_file.resolve()}")
    print("=" * 80 + "\n")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark MCP + Ollama AsyncClient")
    parser.add_argument("--model", type=str, default=None, help="Modèle Ollama (défaut: qwen3.5:9b sinon qwen2.5:7b)")
    parser.add_argument("--mcp-device", type=str, default="cpu", help="Device pour ArtExplorerMCP (cpu ou cuda)")
    parser.add_argument("--limit", type=int, default=None, help="Limiter le nombre de requêtes")
    args = parser.parse_args()

    run_assistant_benchmark(model_name=args.model, mcp_device=args.mcp_device, limit=args.limit)
