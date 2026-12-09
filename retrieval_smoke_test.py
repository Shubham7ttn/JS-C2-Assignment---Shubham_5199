from app.rag.vector_store import search_chunks


TEST_CASES = [
    {
        "team": "hr",
        "query": "What is the leave policy for employees?",
        "description": "HR leave-policy retrieval",
    },
    {
        "team": "hr",
        "query": "What are the rules for respectful behaviour at work?",
        "description": "Common code-of-conduct retrieval for HR",
    },
    {
        "team": "finance",
        "query": "How can employees claim travel and business expenses?",
        "description": "Finance expense-policy retrieval",
    },
    {
        "team": "finance",
        "query": "What are the expectations for respectful behaviour at work?",
        "description": "Common code-of-conduct retrieval for Finance",
    },
]


def main():
    print("=" * 72)
    print("SECURE KNOWLEDGE ASSISTANT - RETRIEVAL SMOKE TEST")
    print("=" * 72)

    passed = 0
    failed = 0

    for case in TEST_CASES:
        team = case["team"]
        query = case["query"]

        print(f"\\n[{case['description']}]")
        print(f"Authenticated team: {team}")
        print(f"Query: {query}")

        try:
            results = search_chunks(query=query, team=team, top_k=5)

            if not results:
                print("FAIL: No results returned.")
                failed += 1
                continue

            unauthorized = [
                result
                for result in results
                if result["metadata"].get("team") not in {"all", team}
            ]

            if unauthorized:
                print("FAIL: Unauthorized document(s) appeared in results.")
                for result in unauthorized:
                    metadata = result["metadata"]
                    print(
                        f"  Unauthorized: {metadata.get('title')} "
                        f"(team={metadata.get('team')})"
                    )
                failed += 1
                continue

            print(f"PASS: {len(results)} result(s); access filter respected.")

            for rank, result in enumerate(results, start=1):
                metadata = result["metadata"]

                print(f"\\n  Result {rank}")
                print(f"  Title: {metadata.get('title', 'Unknown')}")
                print(f"  Section: {metadata.get('section', 'Unknown')}")
                print(f"  Team: {metadata.get('team', 'Unknown')}")
                print(f"  Source: {metadata.get('source_file', 'Unknown')}")
                print(f"  Document ID: {metadata.get('doc_id', 'Unknown')}")
                print(f"  Distance: {result.get('distance')}")
                snippet = result["text"][:300].replace("\\n", " ")
                print(f"  Text: {snippet}")

            passed += 1

        except Exception as exc:
            print(f"FAIL: {type(exc).__name__}: {exc}")
            failed += 1

    print("\\n" + "=" * 72)
    print(f"SUMMARY: {passed} passed, {failed} failed")
    print("=" * 72)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
