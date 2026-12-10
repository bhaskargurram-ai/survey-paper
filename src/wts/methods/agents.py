"""Released RL-trained search agents (taxonomy A3 / C4), run with their own prompts.

Every spec below reproduces the inference protocol of the official repository
(prompt, chat-template use, stop strings, how retrieved documents are injected,
doc formatting, default top-k and max turns). Sources were read on 2026-12-08:

* Search-R1   github.com/PeterGriffinJin/Search-R1  infer.py
* R1-Searcher github.com/RUCAIBox/R1-Searcher       evaluation/eval_search_loacl.py
* ReSearch    github.com/Agent-RL/ReSearch (branch re-search) src/verl/utils/dataset/template.py
* ZeroSearch  github.com/Alibaba-NLP/ZeroSearch     llm_agent/generation.py  (prompt UNVERIFIED: the
              prompt lives in the HF dataset sunhaonlp/ZeroSearch_dataset; we use the Search-R1
              prompt, which ZeroSearch inherits. Check before final runs; see notebook 04.)
* StepSearch  github.com/Zillwang/StepSearch        scripts/data_process/musi_search.py
* HiPRAG      github.com/qualidea1217/HiPRAG        inference.py / prompt.py
* ASearcher   github.com/inclusionAI/ASearcher      evaluation/utils.py

Deliberate, documented deviations (same for every agent, so the comparison is fair):
1. Greedy decoding (temperature 0) for reproducibility; Search-R1's infer.py samples at 0.7.
2. One shared retriever and corpus per experiment (default: e5 over wiki-18), instead of
   each agent's own (R1-Searcher used bge + KILT; ReSearch/ASearcher their own wiki dumps).
3. ASearcher's ``<access>`` (open a URL) tool is not available on a local corpus; such calls
   get "No search results are found." and count as a call.

The extra ``prompted_searchr1`` agent runs the Search-R1 prompt on an untuned instruct
model. Comparing it with Search-R1 isolates what RL training changed in search behaviour.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from ..data import Example
from .base import Ctx, Method, Trajectory

SEARCHR1_PROMPT = (
    "Answer the given question. You must conduct reasoning inside <think> and </think> first every time you get "
    "new information. After reasoning, if you find you lack some knowledge, you can call a search engine by "
    "<search> query </search> and it will return the top searched results between <information> and "
    "</information>. You can search as many times as your want. If you find no further external knowledge needed, "
    "you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For "
    "example, <answer> Beijing </answer>. Question: {question}\n"
)

R1SEARCHER_PROMPT = (
    "The User asks a question, and the Assistant solves it.\n"
    "The Assistant first thinks about the reasoning process in the mind and then provides the User with the final answer.\n"
    "The output format of reasoning process and final answer are enclosed within <think> </think> and <answer> </answer> "
    "tags, respectively, i.e., \"<think> reasoning process here </think>\\n\\n<answer> final answer here </answer>\".\n"
    "During the thinking process, the Assistant can perform searching for uncertain knowledge if necessary with the "
    "format of \"<|begin_of_query|> search query (only keywords) here <|end_of_query|>\". **A query must involve only a "
    "single triple**.\n"
    "Then, the system will provide the Assistant with helpful information with the format of "
    "\"<|begin_of_documents|> ...search results... <|end_of_documents|>\".\n\nUser:{question}\nAssistant: <think>"
)

RESEARCH_BASE = (
    "A conversation between User and Assistant. The user asks a question, and the assistant solves it. The assistant "
    "first thinks about the reasoning process in the mind and then provides the user with the answer. During thinking, "
    "the assistant can invoke the wikipedia search tool to search for fact information about specific topics if needed. "
    "The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags respectively, "
    "and the search query and result are enclosed within <search> </search> and <result> </result> tags respectively. "
    "For example, <think> This is the reasoning process. </think> <search> search query here </search> <result> search "
    "result here </result> <think> This is the reasoning process. </think> <answer> The final answer is \\[ \\boxed{{answer "
    "here}} \\] </answer>. In the last part of the answer, the final exact answer is enclosed within \\boxed{{}} with latex "
    "format. User: {prompt}. Assistant:"
)
RESEARCH_SYS = (
    "You are a helpful assistant that can solve the given question step by step with the help of the wikipedia search "
    "tool. Given a question, you need to first think about the reasoning process in the mind and then provide the "
    "answer. During thinking, you can invoke the wikipedia search tool to search for fact information about specific "
    "topics if needed. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> "
    "tags respectively, and the search query and result are enclosed within <search> </search> and <result> </result> "
    "tags respectively. For example, <think> This is the reasoning process. </think> <search> search query here "
    "</search> <result> search result here </result> <think> This is the reasoning process. </think> <answer> The final "
    "answer is \\[ \\boxed{answer here} \\] </answer>. In the last part of the answer, the final exact answer is "
    "enclosed within \\boxed{} with latex format."
)

STEPSEARCH_PROMPT = (
    "## Background\nYou are a deep AI research assistant with search tool\n You should first think about your research "
    "plan or what to search for next. \n\n## Response format\n1. You must make search plan inside <plan> and </plan> for "
    "in the beginning and after observation.\n2. After plan, if you find you lack some knowledge, you can call a search "
    "engine by <search> search keyword </search> and it will return the search results between <information> and "
    "</information>.\n3. You must conduct observation inside <observation> and </observation> for EVERY searched "
    "document, e.g.<observation>Based on retrieved inforamtion, Doc1 ....; Doc2...; Doc3 ...;</observation>\n4. If you "
    "find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer> "
    "without detailed illustrations. For example, <answer> Beijing </answer>\n\nPlease follow the loop of plan, search, "
    "information, observation, plan ... until the you can answer original question.\n Question: {question}\n"
)

HIPRAG_PROMPT = (
    "Answer user questions by thinking step-by-step. Your entire reasoning process must be encapsulated within a single "
    "<think></think> block, which contains one or more <step></step> blocks. Each step must begin with your analysis in "
    "<reasoning>. If you identify a knowledge gap, you may use <search>query</search> to query a search engine; search "
    "results will then be provided in a <context> tag. Every step must end with a <conclusion> summarizing what you "
    "learned in that step. After your thinking process is complete, provide the final, conclusive answer inside an "
    "<answer> tag placed immediately after the closing </think> tag. You can use as many steps as you need. Ensure all "
    "XML tags are properly formed and nested.\n\n**## Output Format Specification**\n\nYour output must follow this "
    "overall structure. The `<think>` block contains all the steps, and the `<answer>` block follows it.\n\n<think>\n"
    "<step>\n    ...\n</step>\n<step>\n    ...\n</step>\n</think>\n<answer>Your final, conclusive answer to the user's "
    "question.</answer>\n\n**## Step Formats (to be used inside <think>)**\n\nFormat 1: Step with a Search\n\n<step>\n"
    "    <reasoning>Your detailed analysis of what you know and what you need to find out.</reasoning>\n    <search>The "
    "precise search query you will use.</search>\n    <context>[This will be provided by the system after your "
    "search]</context>\n    <conclusion>Your conclusion or answer to the reasoning and search query at this step."
    "</conclusion>\n</step>\n\nFormat 2: Step without a Search (Internal Reasoning)\n\n<step>\n    <reasoning>Your "
    "detailed analysis of what you know and what you need to find out.</reasoning>\n    <conclusion>Your conclusion or "
    "answer to the reasoning at this step.</conclusion>\n</step>\n"
)

ASEARCHER_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant answers it. The Assistant "
    "analyzes the given question and information in the mind, retains important relevant information, calls a search "
    "engine to find necessary information, accesses web pages with certain urls, and provides the user with the answer. "
    "The Assistant conducts search by <search> query </search>, access cerain url by <access> url </access>, and the top "
    "search results and url page will be returned between <information> and </information>.  The reasoning processes "
    "are enclosed within <think> </think>. Finally, the Assistant provides answer inside <answer> and </answer>, i.e. "
    "<answer> answer here </answer>. If there are multiple queries, ensure all answers are enclosed within <answer> "
    "</answer>, seperated with comma. \n\nNote: the question is a valid question and you should try to find a correct "
    "answer. \n\nUser: {question}\n\nAssistant: \n<think>"
)

TAG_RE = {
    "search": re.compile(r"<search>(.*?)</search>", re.DOTALL),
    "r1q": re.compile(r"<\|begin_of_query\|>(.*?)<\|end_of_query\|>", re.DOTALL),
    "access": re.compile(r"<access>(.*?)</access>", re.DOTALL),
    "answer": re.compile(r"<answer>(.*?)</answer>", re.DOTALL),
}


def _last(rx, text):
    m = rx.findall(text or "")
    return m[-1].strip() if m else None


def _boxed(s: str) -> str:
    i = s.rfind("\\boxed{")
    if i < 0:
        return s
    j, depth, out = i + len("\\boxed{"), 1, []
    while j < len(s) and depth:
        c = s[j]
        depth += (c == "{") - (c == "}")
        if depth:
            out.append(c)
        j += 1
    return "".join(out)


def _strip_answer(a: str) -> str:
    a = re.sub(r"\\\[|\\\]|\$", "", a).strip()
    return a.strip().rstrip(".").strip()


@dataclass
class AgentSpec:
    name: str
    hf_ids: dict                                    # size/variant -> HF id
    build: Callable[["Ctx", str], str]              # (ctx, question) -> initial context string
    stop: list[str]
    query_re: re.Pattern
    fmt_docs: Callable[[list[dict]], str]
    inject: Callable[[str], str]                    # docs_str -> text appended after the model's turn
    topk: int = 3
    max_turns: int = 5
    max_new_tokens: int = 1024
    answer_post: Callable[[str], str] = lambda a: a
    no_query_suffix: str | None = None              # appended when the model stopped without a query/answer
    access_re: re.Pattern | None = None
    budget_msg: str = "Search budget exhausted. Answer now with the information you have."
    notes: str = ""


def _chat_user(ctx, text, prefill=""):
    if ctx.llm.has_chat_template():
        return ctx.llm.chat([{"role": "user", "content": text}]) + prefill
    return text + prefill


def _q(question: str) -> str:
    q = question.strip()
    return q if q.endswith("?") else q + "?"


def _searchr1_docs(docs):
    return "".join(f"Doc {i+1}(Title: {d.get('title','')}) {d['text']}\n" for i, d in enumerate(docs))


SPECS: dict[str, AgentSpec] = {}


def _register(s: AgentSpec):
    SPECS[s.name] = s
    return s


_register(AgentSpec(
    name="searchr1",
    hf_ids={"7b": "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo",
            "7b-it": "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-ppo",
            "3b": "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo",
            "3b-it-grpo": "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-grpo"},
    build=lambda ctx, q: _chat_user(ctx, SEARCHR1_PROMPT.format(question=_q(q))),
    stop=["</search>", "</answer>"], query_re=TAG_RE["search"], fmt_docs=_searchr1_docs,
    inject=lambda d: f"\n\n<information>{d}</information>\n\n", topk=3, max_turns=5,
))

_register(AgentSpec(
    name="prompted_searchr1",
    hf_ids={"7b": "Qwen/Qwen2.5-7B-Instruct", "8b": "meta-llama/Llama-3.1-8B-Instruct", "3b": "Qwen/Qwen2.5-3B-Instruct"},
    build=lambda ctx, q: _chat_user(ctx, SEARCHR1_PROMPT.format(question=_q(q))),
    stop=["</search>", "</answer>"], query_re=TAG_RE["search"], fmt_docs=_searchr1_docs,
    inject=lambda d: f"\n\n<information>{d}</information>\n\n", topk=3, max_turns=5,
    notes="Untrained baseline: Search-R1 protocol on the base instruct model.",
))

_register(AgentSpec(
    name="zerosearch",
    hf_ids={"7b": "Alibaba-NLP/ZeroSearch_wiki_V2_Qwen2.5_7B", "7b-it": "Alibaba-NLP/ZeroSearch_wiki_V2_Qwen2.5_7B_Instruct",
            "3b": "Alibaba-NLP/ZeroSearch_wiki_V2_Qwen2.5_3B"},
    build=lambda ctx, q: _chat_user(ctx, SEARCHR1_PROMPT.format(question=_q(q))),
    stop=["</search>", "</answer>"], query_re=TAG_RE["search"],
    fmt_docs=lambda docs: "\n".join(f"Doc {i+1}: {d.get('title','')} {d['text']}" for i, d in enumerate(docs)),
    inject=lambda d: f"\n\n<information>{d.strip()}</information>\n\n", topk=5, max_turns=5,
    notes="Prompt UNVERIFIED (assumed Search-R1 prompt).",
))

_register(AgentSpec(
    name="stepsearch",
    hf_ids={"7b": "Zill1/StepSearch-7B-Base", "7b-it": "Zill1/StepSearch-7B-Instruct", "3b": "Zill1/StepSearch-3B-Base"},
    build=lambda ctx, q: _chat_user(ctx, STEPSEARCH_PROMPT.format(question=q)),
    stop=["</search>", "</answer>"], query_re=TAG_RE["search"],
    fmt_docs=lambda docs: "".join(f"Doc {i+1}<## Title: {d.get('title','')} ##> {d['text']}\n" for i, d in enumerate(docs)),
    inject=lambda d: f"\n\n<information> {d} </information>\n\n", topk=3, max_turns=5,
))

_register(AgentSpec(
    name="hiprag",
    hf_ids={"7b-it": "qualidea1217/Qwen2.5-7B-Instruct-GRPO-HiPRAG", "7b-it-ppo": "qualidea1217/Qwen2.5-7B-Instruct-PPO-HiPRAG",
            "3b-it": "qualidea1217/Qwen2.5-3B-Instruct-GRPO-HiPRAG"},
    build=lambda ctx, q: _chat_user(ctx, f"{HIPRAG_PROMPT}\nUser Question: {q}", prefill="\n<think>\n<step>\n    <reasoning>"),
    stop=["</search>", "</answer>"], query_re=TAG_RE["search"],
    fmt_docs=lambda docs: "\n".join(f"Doc {i+1}(Title: {d.get('title','')}) {d['text']}" for i, d in enumerate(docs)),
    inject=lambda d: f"\n    <context>{d}</context>\n    <conclusion>", topk=3, max_turns=10,
    no_query_suffix="\n    <conclusion>",
))

_register(AgentSpec(
    name="r1searcher",
    hf_ids={"7b": "XXsongLALA/Qwen-2.5-7B-base-RAG-RL", "8b": "XXsongLALA/Llama-3.1-8B-instruct-RAG-RL"},
    build=lambda ctx, q: R1SEARCHER_PROMPT.format(question=q),
    stop=["<|end_of_query|>", "</answer>"], query_re=TAG_RE["r1q"],
    fmt_docs=lambda docs: "".join(f"({j+1}){d.get('title','')} {d['text']}\n" for j, d in enumerate(docs)) or "None\n",
    inject=lambda d: f"\n\n<|begin_of_documents|>\n{d}<|end_of_documents|>\n\n", topk=5, max_turns=16,
    max_new_tokens=512,
))

_register(AgentSpec(
    name="research",
    hf_ids={"7b": "agentrl/ReSearch-Qwen-7B", "7b-it": "agentrl/ReSearch-Qwen-7B-Instruct"},
    build=lambda ctx, q: (ctx.llm.chat([{"role": "system", "content": RESEARCH_SYS}, {"role": "user", "content": q}])
                          if "instruct" in ctx.llm.name.lower() and ctx.llm.has_chat_template()
                          else RESEARCH_BASE.format(prompt=q)),
    stop=["</search>", "</answer>"], query_re=TAG_RE["search"],
    fmt_docs=lambda docs: "\n\n".join(f"{d.get('title','')}\n{d['text']}" for d in docs).strip(),
    inject=lambda d: f" <result>\n{d}\n</result>", topk=5, max_turns=8,
    answer_post=_boxed,
))

_register(AgentSpec(
    name="asearcher",
    hf_ids={"7b": "inclusionAI/ASearcher-Local-7B"},
    build=lambda ctx, q: ASEARCHER_PROMPT.format(question=q),
    stop=["</search>", "</access>", "</answer>"], query_re=TAG_RE["search"],
    fmt_docs=lambda docs: "\n\n".join(f"[Doc {i+1}]({d.get('title','')}):\n{d['text'][:5000]}" for i, d in enumerate(docs)),
    inject=lambda d: f"\n\n<information>\n{d}\n</information>\n<think>\n" if d else
    "\n\n<information>\nNo search results are found.\n</information>\n<think>\n",
    topk=5, max_turns=10, access_re=TAG_RE["access"],
))


class TagAgent(Method):
    """Batched multi-turn loop shared by all tag-based agents.

    All active trajectories generate in one vLLM call per turn; all queries of a turn
    go to the retriever in one batch. ``ctx.max_calls`` caps searches (E4); once the
    cap is hit the agent gets ``budget_msg`` instead of results and must answer.
    """

    def __init__(self, spec: AgentSpec | str, max_turns: int | None = None):
        self.spec = SPECS[spec] if isinstance(spec, str) else spec
        self.name = self.spec.name
        self.max_turns = max_turns or self.spec.max_turns

    def run(self, examples: list[Example], ctx: Ctx) -> list[Trajectory]:
        sp = self.spec
        k = ctx.k or sp.topk
        cap = ctx.max_calls
        st = {}
        for e in examples:
            st[e.id] = {"ctx": sp.build(ctx, e.question), "gen": "", "t": Trajectory(id=e.id, method=self.name), "done": False}
        active = list(examples)
        for turn in range(self.max_turns + 1):
            if not active:
                break
            outs = ctx.llm.generate([st[e.id]["ctx"] for e in active], max_tokens=sp.max_new_tokens,
                                    temperature=ctx.temperature, stop=sp.stop, seed=ctx.seed)
            to_search, queries, nxt = [], [], []
            for e, o in zip(active, outs):
                g = o[0]
                s = st[e.id]
                s["t"].add_gen(g)
                s["ctx"] += g.text
                s["gen"] += g.text
                ans = _last(TAG_RE["answer"], g.text)
                q = _last(sp.query_re, g.text) if (g.stop_reason and g.stop_reason != "</answer>") else None
                acc = _last(sp.access_re, g.text) if sp.access_re else None
                if ans is not None and (g.stop_reason == "</answer>" or q is None):
                    s["t"].answer = _strip_answer(sp.answer_post(ans))
                    s["done"] = True
                elif q is not None or acc is not None:
                    if turn == self.max_turns:
                        continue  # out of turns; forced below
                    if cap is not None and s["t"].n_calls >= cap:
                        s["ctx"] += sp.inject(sp.budget_msg) if acc is None else sp.inject("")
                        s["t"].extra["budget_blocked"] = s["t"].extra.get("budget_blocked", 0) + 1
                        nxt.append(e)
                    elif acc is not None and q is None:
                        s["t"].n_calls += 1
                        s["t"].queries.append(f"[access] {acc}")
                        s["t"].doc_ids.append([])
                        s["ctx"] += sp.inject("")
                        nxt.append(e)
                    else:
                        to_search.append(e)
                        queries.append(q.replace('"', "").replace("\t", " ") if sp.name == "r1searcher" else q)
                elif g.finish_reason == "length" and g.n_gen == 0:
                    pass   # context full: leave the loop; an answer is forced below
                elif g.finish_reason == "length" and sp.no_query_suffix:
                    s["ctx"] += sp.no_query_suffix
                    nxt.append(e)
                else:  # EOS without an <answer>: take the tail of the generation
                    s["t"].answer = _strip_answer(sp.answer_post(_fallback_answer(s["gen"])))
                    s["t"].finished = False
                    s["done"] = True
            if to_search:
                res = ctx.retriever.search(queries, k, to_search)
                for e, q, docs in zip(to_search, queries, res):
                    s = st[e.id]
                    s["t"].n_calls += 1
                    s["t"].queries.append(q)
                    s["t"].doc_ids.append([d["id"] for d in docs])
                    s["ctx"] += sp.inject(sp.fmt_docs(docs))
                    nxt.append(e)
            order = {e.id: i for i, e in enumerate(active)}
            active = sorted(nxt, key=lambda e: order[e.id])
        # force an answer where the loop ran out of turns
        left = [e for e in examples if not st[e.id]["done"]]
        if left:
            outs = ctx.llm.generate([st[e.id]["ctx"] + "\n<answer>" for e in left], max_tokens=48,
                                    temperature=0.0, stop=["</answer>"])
            for e, o in zip(left, outs):
                s = st[e.id]
                s["t"].add_gen(o[0])
                forced = _strip_answer(sp.answer_post(o[0].text.replace("</answer>", "")))
                if not forced and o[0].n_gen == 0:   # context full: no room to force an answer
                    forced = _strip_answer(sp.answer_post(_fallback_answer(s["gen"])))
                    s["t"].extra["context_full"] = True
                s["t"].answer = forced
                s["t"].forced = True
        for e in examples:
            st[e.id]["t"].transcript = st[e.id]["gen"]
        return [st[e.id]["t"] for e in examples]


def _fallback_answer(text: str) -> str:
    a = _last(TAG_RE["answer"], text)
    if a:
        return a
    tail = re.sub(r"<[^>]+>", " ", text).strip().split("\n")
    return tail[-1][:200] if tail else ""
