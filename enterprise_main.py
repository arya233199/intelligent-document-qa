from enterprise_service import EnterpriseService


def display_documents(service):

    documents = service.list_documents()

    print("\nREGISTERED DOCUMENTS")

    if not documents:

        print("No documents available.")

        return documents

    for index, document in enumerate(
        documents,
        start=1
    ):

        print(
            f"{index}. {document['filename']}"
            f" | {document['size_bytes'] / 1024:.2f} KB"
        )

    return documents


def ask_question(service):

    documents = display_documents(service)

    if not documents:
        return

    print("\n0. Search all documents")

    selection = input(
        "Select document number: "
    ).strip()

    if selection == "0":

        document_ids = None

    else:

        index = int(selection) - 1

        if not 0 <= index < len(documents):

            print("Invalid document selection.")

            return

        document_ids = [
            documents[index]["document_id"]
        ]

    question = input("\nQuestion: ").strip()

    result = service.ask(
        question,
        document_ids=document_ids
    )

    print("\n" + "=" * 60)

    print("ANSWER")

    print(result["answer"])

    print("\nStatus:", result["status"])

    print(
        "LLM called:",
        result.get("llm_called", False)
    )

    print(
        "Repaired:",
        result.get("repaired", False)
    )

    print("\nCITATIONS")

    citations = result.get("citations", [])

    if not citations:

        print("No supporting citations established.")

    for citation in citations:

        print(
            f"[{citation['citation_id']}] "
            f"{citation['document']} "
            f"- Page {citation['page_number']}"
        )

        for evidence in citation["supporting_evidence"]:

            print(" Evidence:", evidence["text"])

    print("\nSECURITY")

    print(result.get("security", {}))

    print("\nPERFORMANCE")

    for key, value in result.get(
        "performance",
        {}
    ).items():

        if isinstance(value, float):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    print("=" * 60)


def main():

    service = EnterpriseService()

    while True:

        print("\n" + "=" * 60)

        print("INTELLIGENT DOCUMENT QA")

        print("=" * 60)

        print("1. List documents")
        print("2. Add document")
        print("3. Delete document")
        print("4. Ask question")
        print("5. Exit")

        try:

            choice = input(
                "\nSelect option: "
            ).strip()

            if choice == "1":

                display_documents(service)

            elif choice == "2":

                path = input(
                    "PDF file path: "
                ).strip().strip('"')

                result = service.add_document(path)

                print(
                    "Status:",
                    result["status"]
                )

                print(
                    "Document:",
                    result["document"]["filename"]
                )

            elif choice == "3":

                documents = display_documents(
                    service
                )

                if not documents:
                    continue

                index = int(input(
                    "Document number: "
                )) - 1

                if not 0 <= index < len(documents):

                    print("Invalid document selection.")

                    continue

                document = documents[index]

                confirmation = input(
                    f"Delete {document['filename']}? "
                    "(y/n): "
                )

                if confirmation.lower() == "y":

                    result = service.delete_document(
                        document["document_id"]
                    )

                    print(result)

            elif choice == "4":

                ask_question(service)

            elif choice == "5":

                print("Application closed.")

                break

            else:

                print("Invalid option.")

        except KeyboardInterrupt:

            print("\nApplication closed.")

            break

        except Exception as error:

            print(
                f"\n{type(error).__name__}: {error}"
            )


if __name__ == "__main__":

    main()