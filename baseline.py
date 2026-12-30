#!/usr/bin/env python3
"""Two helpers that need a chat model (run on a GPU with vllm):

  python baseline.py fresh    --model Qwen/Qwen3-14B --out fresh.jsonl
      50 fresh bland LLM passages (~200 words, 2-3 paragraphs) on topics the author never wrote about.
  python baseline.py prompted --model Qwen/Qwen3-14B --input in.jsonl --out prompted.jsonl
      The "prompted LLM" baseline: ask an ordinary instruct model to rewrite each passage in the author's
      style, no fine-tuning.
"""
import argparse, json, re

TOPICS = [
    "how vaccines train the immune system", "why the Federal Reserve changes interest rates",
    "how a bill becomes law in the United States", "the history of the bicycle", "how photosynthesis works",
    "the causes of inflation", "how GPS determines your location", "the rules and scoring of tennis",
    "why sourdough bread rises", "how credit scores are calculated", "plate tectonics and earthquakes",
    "the basics of how the internet routes data", "how electric car batteries work", "the life cycle of a star",
    "what happens during a solar eclipse", "how antibiotics fight bacteria and why resistance develops",
    "the principles of supply and demand", "how coffee is grown and processed", "how jet engines produce thrust",
    "the water cycle", "how the stock market works", "why the sky is blue", "the history of the printing of money",
    "how to train for a marathon", "how a refrigerator keeps food cold", "the basics of machine learning",
    "how honeybees make honey", "the structure of the human heart", "how wind turbines generate electricity",
    "what causes the seasons", "how a mortgage works", "the rules of chess", "how volcanoes form",
    "how the human eye sees colour", "the basics of personal budgeting", "how bridges carry loads",
    "what a trade deficit is", "how sleep affects memory", "how cheese is made", "the greenhouse effect",
    "how the postal system sorts mail", "the history of the telephone", "how a car engine burns fuel",
    "how tides are caused by the moon", "the basics of how encryption protects messages",
    "how coral reefs form and why they matter", "how a jury trial works", "why leaves change colour in autumn",
    "how insurance spreads risk", "how a camera forms an image",
]
STYLE = ("Rewrite the passage below in the style of Bart Ehrman, the popular-audience historian and "
         "New Testament scholar: conversational, first-person where natural, direct address to the reader, "
         "varied sentence length with some very short and some long sentences, occasional rhetorical questions, "
         "and plain accessible wording. Keep every fact, name, date and number exactly. Do not add facts. "
         "Keep about the same length. Reply with the rewritten passage only, as plain text, no title or comments.")


def chat(llm, prompts, temperature, max_tokens=1500):
    from vllm import SamplingParams
    outs = llm.chat([[{"role": "user", "content": p}] for p in prompts],
                    SamplingParams(temperature=temperature, top_p=0.95, max_tokens=max_tokens),
                    chat_template_kwargs={"enable_thinking": False})
    return [re.sub(r"(?s)^.*?</think>", "", o.outputs[0].text).strip() for o in outs]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["fresh", "prompted"])
    p.add_argument("--model", required=True)
    p.add_argument("--input")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from vllm import LLM
    llm = LLM(model=a.model, max_model_len=8192, gpu_memory_utilization=0.9)
    if a.cmd == "fresh":
        prompts = [f"Write a clear, neutral, informative passage of about 200 words, in two or three paragraphs, "
                   f"explaining {t}. Plain text only: no title, headings, bullets or markdown." for t in TOPICS]
        texts = chat(llm, prompts, 0.7)
        rows = [{"id": f"fresh-{i:02d}", "topic": t, "text": x.replace("*", "")} for i, (t, x) in enumerate(zip(TOPICS, texts))]
    else:
        src = [json.loads(l) for l in open(a.input) if l.strip()]
        texts = chat(llm, [STYLE + "\n\nPASSAGE:\n" + r["text"] for r in src], 0.7)
        rows = [{"id": r["id"], "input": r["text"], "text": x.replace("*", ""), "status": "prompted"} for r, x in zip(src, texts)]
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "->", a.out)


if __name__ == "__main__":
    main()
