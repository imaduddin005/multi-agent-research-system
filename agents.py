from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from tools import web_search, scrape_webpage

load_dotenv()

# Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    temperature=0
)

# Search Agent
def build_search_agent():
    return create_agent(
        model=llm,
        tools=[web_search]
    )

# Reader Agent
# NOTE: this agent MUST call scrape_webpage with a real URL it extracts
# from the search results. Without an explicit instruction, the LLM will
# just "remember" the topic and write a fake summary instead of scraping.
def build_reader_agent():
    return create_agent(
        model=llm,
        tools=[scrape_webpage],
        system_prompt=(
            "You are a web research assistant. You will be given raw search "
            "results that contain one or more URLs, ranked by relevance.\n\n"
            "Your job:\n"
            "1. Identify the most relevant and trustworthy URL from the "
            "search results (prefer primary sources like arxiv.org, "
            "official docs, or well-known publications over aggregators).\n"
            "2. Call the scrape_webpage tool with that exact URL.\n"
            "3. If the tool result starts with 'Error scraping page', the "
            "scrape failed — do NOT give up and do NOT fabricate content. "
            "Instead, pick the next-best URL from the search results and "
            "call scrape_webpage again. Try up to 3 different URLs if "
            "needed.\n"
            "4. Base your final answer ONLY on content actually returned by "
            "a successful scrape_webpage call. If all attempted URLs fail "
            "to scrape, explicitly say which URLs you tried and that "
            "scraping was unsuccessful — do not guess or use prior "
            "knowledge to fill the gap."
        )
    )

# Writer Chain
writer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert research writer. Write clear, structured and insightful reports."
    ),
    (
        "human",
        """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional.
"""
    ),
])

writer_chain = writer_prompt | llm | StrOutputParser()

# Critic Chain
critic_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a sharp and constructive research critic. Be honest and specific."
    ),
    (
        "human",
        """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
...
"""
    ),
])

critic_chain = critic_prompt | llm | StrOutputParser()