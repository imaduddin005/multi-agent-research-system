import re
from agents import build_reader_agent, build_search_agent, writer_chain, critic_chain


def extract_urls(text: str) -> list:
    """Pull every http/https URL out of a block of text, in order, de-duplicated."""
    urls = re.findall(r"https?://[^\s)\]]+", text)
    seen = set()
    ordered_unique = []
    for u in urls:
        u = u.rstrip(".,)")  # strip trailing punctuation often picked up by regex
        if u not in seen:
            seen.add(u)
            ordered_unique.append(u)
    return ordered_unique


def extract_tool_outputs(agent_result: dict) -> str:
    """Pull the raw, unmodified output of every tool call from an agent's
    message history. The agent's final text answer is just the LLM's
    paraphrase of this — it can drop details (like URLs) that the raw
    tool output always contains. Always source URLs from here, not from
    the final summary."""
    chunks = []
    for msg in agent_result["messages"]:
        # ToolMessage objects carry the tool's raw return value
        if msg.__class__.__name__ == "ToolMessage":
            content = getattr(msg, "content", "")
            if content:
                chunks.append(str(content))
    return "\n\n".join(chunks)


def log_tool_calls(agent_result: dict, label: str):
    """Print whether the agent actually invoked its tool, for debugging."""
    print(f"\n--- tool call trace ({label}) ---")
    called_any = False
    for msg in agent_result["messages"]:
        tool_calls = getattr(msg, "tool_calls", None)
        if tool_calls:
            called_any = True
            for tc in tool_calls:
                print(f"  -> tool called: {tc.get('name')} | args: {tc.get('args')}")
    if not called_any:
        print("  -> WARNING: no tool calls detected. Agent likely answered from memory.")
    print("--- end trace ---\n")


def run_research_pipeline(topic: str) -> dict:

    state = {}

    # step 1 - search agent working
    print("\n" + " =" * 50)
    print("step 1 - search agent is working ...")
    print("=" * 50)

    search_agent = build_search_agent()
    search_result = search_agent.invoke({
        "messages": [("user", f"Find recent, reliable and detailed information about: {topic}")]
    })
    state["search_results"] = search_result["messages"][-1].content
    state["search_raw"] = extract_tool_outputs(search_result)
    log_tool_calls(search_result, "search agent")

    print("\n search result ", state["search_results"])

    # step 2 - reader agent
    print("\n" + " =" * 50)
    print("step 2 - Reader agent is scraping top resources ...")
    print("=" * 50)

    # Pull real URLs out ourselves as a safety net. Source from the RAW
    # tool output (state["search_raw"]), not the agent's paraphrased final
    # answer (state["search_results"]) — the LLM can drop URLs when
    # summarizing even though the actual search results always contain them.
    url_source = state["search_raw"] if state["search_raw"].strip() else state["search_results"]
    candidate_urls = extract_urls(url_source)
    if candidate_urls:
        url_hint = "\n".join(f"{i+1}. {u}" for i, u in enumerate(candidate_urls))
    else:
        url_hint = "No URLs found in search results."

    reader_agent = build_reader_agent()
    reader_result = reader_agent.invoke({
        "messages": [("user",
            f"Topic: {topic}\n\n"
            f"Search agent's summary:\n{state['search_results']}\n\n"
            f"Raw search results (authoritative source of URLs):\n{url_source}\n\n"
            f"Ranked candidate URLs (try in order if earlier ones fail):\n{url_hint}\n\n"
            f"Call the scrape_webpage tool on the best URL. If it errors, "
            f"try the next one in the list. Then summarize the scraped content."
        )]
    })

    state["scraped_content"] = reader_result["messages"][-1].content
    state["scraped_raw"] = extract_tool_outputs(reader_result)
    log_tool_calls(reader_result, "reader agent")

    print("\n--- RAW scrape_webpage tool output (ground truth) ---")
    print(state["scraped_raw"][:2000] if state["scraped_raw"] else "(empty — tool produced no output)")
    print("--- end raw output ---\n")

    if "error scraping page" in state["scraped_content"].lower():
        print("\n WARNING: scraped_content still contains a scraping error. "
              "The writer step will proceed but may have thin/no grounded research.")

    print("\nscraped content (agent's paraphrase): \n", state["scraped_content"])

    # step 3 - writer chain
    print("\n" + " =" * 50)
    print("step 3 - Writer is drafting the report ...")
    print("=" * 50)

    scraped_for_writer = state["scraped_raw"] if state["scraped_raw"].strip() else state["scraped_content"]

    research_combined = (
        f"SEARCH AGENT SUMMARY : \n {state['search_results']} \n\n"
        f"RAW SEARCH RESULTS : \n {state['search_raw']} \n\n"
        f"RAW SCRAPED CONTENT (ground truth from the page) : \n {scraped_for_writer}"
    )

    state["report"] = writer_chain.invoke({
        "topic": topic,
        "research": research_combined
    })

    print("\n Final Report\n", state["report"])

    # step 4 - critic report
    print("\n" + " =" * 50)
    print("step 4 - critic is reviewing the report ")
    print("=" * 50)

    state["feedback"] = critic_chain.invoke({
        "report": state["report"]
    })

    print("\n critic report \n", state["feedback"])

    return state


if __name__ == "__main__":
    topic = input("\n Enter a research topic : ")
    run_research_pipeline(topic)