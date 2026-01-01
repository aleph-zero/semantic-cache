import json
import pandas as pd
from cross_encoder_reranker import CrossEncoderReranker
from spelling_corrector import SpellingCorrector
from semantic_cache import SemanticCache

# NOTE:
# huggingface/tokenizers: The current process just got forked, after parallelism has already been used.
# Disabling parallelism to avoid deadlocks... To disable this warning, you can either:
#   - Avoid using `tokenizers` before the fork if possible
#   - Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
#
# To fix we can add this _before_ the import of torch or transformers:
#   os.environ["TOKENIZERS_PARALLELISM"] = "false"

def load_cache_data(filepath: str = "./data/cache.json") -> pd.DataFrame:
    with open(filepath, "r") as f:
        data = json.load(f)
    return pd.DataFrame(data["entries"])

def load_query_evals(filepath: str = "./data/eval.json") -> pd.DataFrame:
    with open(filepath, "r") as f:
        data = json.load(f)
    return pd.DataFrame(data["queries"])

def main():
    print("Semantic Cache Starting...")

    embedding_model = "all-mpnet-base-v2"
    dimensions      = 768
    reranker_model  = "Alibaba-NLP/gte-reranker-modernbert-base"

    cache = SemanticCache(embedding_model, dimensions)
    cache.register_reranker(CrossEncoderReranker(model_name=reranker_model))
    cache.register_spelling_corrector(SpellingCorrector())

    print("Initializing cache data from file...")
    cache.load(load_cache_data())
    print(f"Initial cache metrics: {cache.metrics()}")

    new_entries = [
        {
            "key": "How do I file my taxes?",
            "value": "Gather your income documents, deductions, and credits, then file online, with a preparer, or by mail before the deadline."
        },
        {
            "key": "How do I file my taxes online?",
            "value": "Use tax software or an online filing service to enter your info and submit electronically; keep copies of your return and confirmation."
        },
        {
            "key": "What documents do I need to file my taxes?",
            "value": "Common documents include income forms (like W-2/1099), deduction receipts, prior-year return, and bank or investment statements."
        },
        {
            "key": "How do I prepare for filing my taxes?",
            "value": "Collect income statements, track deductions/credits, confirm your filing status, and check last year's return for carryovers."
        },
        {
            "key": "What are the steps to file a tax return?",
            "value": "Choose a filing method, enter income and deductions, review for accuracy, submit the return, and pay any amount due."
        },
        {
            "key": "How do I pay my taxes after I file?",
            "value": "If you owe, you can typically pay via bank transfer, card, check, or an online payment portal; options vary by jurisdiction."
        },
        {
            "key": "How do I get an extension to file my taxes?",
            "value": "You can request an extension through your tax authority or software, but you may still need to estimate and pay taxes owed by the deadline."
        },
    ]

    for entry in new_entries:
        cache.add_entry(entry["key"], entry["value"])
    print(f"After adding entries: {cache.metrics()}")

    df = load_query_evals()
    queries = df["question"].tolist()
    for query in queries:
        print("-----------------------\n")
        print(f"Query: {query}")
        results = cache.check_cache(query, threshold=0.3, candidates=3)
        if len(results) == 0:
            print("Cache miss")
            continue
        for result in results:
            print(f"\t\tResult: {result}")
            if len(results) > 1:
                print(f"Got multiple results for {query}, doing reranking...")
                reranked_results = cache.rerank(query, results)
                for reranked_result in reranked_results:
                    print(f"\t\tReranked Result: {reranked_result}")

    print(f"Final cache metrics: {cache.metrics()}")

if __name__ == "__main__":
    main()