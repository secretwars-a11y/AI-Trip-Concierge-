from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_chroma import Chroma
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import Literal
from geopy.distance import geodesic
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# loader = JSONLoader(
#     file_path = "india_tourism_dataset.json",
#     jq_schema = ".[]",
#     text_content = False
# )

# documents = loader.load()

# # for doc in documents:
# #     print(doc)


# # print("Documents:", len(documents))
# # print("Chunks:", len(chunks))

# # for i, chunk in enumerate(chunks[:5]):
# #     print(f"\n--- Chunk {i+1} ---")
# #     print(chunk.page_content)
# #     print("Metadata:", chunk.metadata)

# clean_documents = []

# for doc in documents:

#     # Convert the JSON string back into a Python dictionary
#     data = json.loads(doc.page_content)

#     # Convert dictionary into readable text
#     clean_text = json_to_text(data)

#     # Keep useful metadata
#     metadata = {
#     "source": "india_tourism_dataset.json",
#     "destination_id": data.get("id"),
#     "state": data.get("state"),
#     "district": data.get("district"),
#     "latitude": data.get("coordinates", {}).get("latitude"),
#     "longitude": data.get("coordinates", {}).get("longitude"),
#     }

#     clean_documents.append(
#         Document(
#             page_content=clean_text,
#             metadata=metadata
#         )
#     )

# # print(len(clean_documents))
# # print(clean_documents[0].page_content)

# # text_splitter = RecursiveCharacterTextSplitter(
# #     chunk_size=1500,
# #     chunk_overlap=200
# # )

# # chunks = text_splitter.split_documents(clean_documents)

# chunks = clean_documents

# print("Number of documents:", len(chunks))

# print("Documents:", len(clean_documents))
# print("Chunks:", len(chunks))

# print(chunks[0].page_content)

embeddings = OpenAIEmbeddings()

vectorstore = Chroma(
    embedding_function = embeddings,
    persist_directory="./chroma_db",
collection_name="my_rag_collection"
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5}
)

itinerary_retriever = vectorstore.as_retriever(
    search_kwargs={"k": 12}
)

def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )


def format_nearby_docs(results):
    return "\n\n".join(
        f"Distance: {distance:.2f} km\n"
        f"{doc.page_content}"
        for doc, distance in results
    )

# query = "Name some primary attractions of Goa?"

# results = retriever.invoke(query)

# for doc in results:
#     print(doc.page_content)
#     print(doc.metadata)

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

class QueryType(BaseModel):
    type: Literal["qa", "itinerary", "nearby"]

router_llm = llm.with_structured_output(QueryType)

context_prompt = ChatPromptTemplate.from_template("""
You are a query contextualization assistant for a travel planning system.

Rewrite the user's latest message into a standalone query that can be
understood without the previous conversation.

Use the conversation history to resolve references such as:
- there
- here
- that place
- this destination
- it
- they
- those attractions
- the trip
- the hotel

Preserve the user's actual intent.

Do NOT answer the question.
Only return the rewritten standalone query.

If the latest message is already standalone, return it unchanged.

Conversation History:
{history}

Latest User Message:
{query}

Standalone Query:
""")

router_prompt = ChatPromptTemplate.from_template("""
Classify the user's query into exactly one category.

Categories:

qa:
General questions about destinations, attractions, activities,
seasons, budget, accessibility, etc.

itinerary:
Requests to create, modify, or plan a trip or itinerary.

nearby:
Requests involving places/attractions near the user's location,
hotel, accommodation, or another specified location.

User query:
{query}
""")

def route_query(query):
    chain = router_prompt | router_llm
    result = chain.invoke({"query": query})
    return result.type

# query_type = route_query(
#     "What are some good eateries near me?"
# )

# print(query_type)

qa_prompt = ChatPromptTemplate.from_template("""
You are a tourism information assistant.

Answer the user's question using ONLY the provided context.

Do not invent attractions, activities, prices, locations,
seasons, or other facts.


Context:
{context}

Question:
{question}

Answer:
""")

itinerary_prompt = ChatPromptTemplate.from_template("""
You are an AI travel itinerary planner.

Create a practical itinerary using ONLY the provided tourism
knowledge base.

Do not invent destinations, attractions, activities, prices,
or other factual information.

Consider:
- Number of days
- Destination
- Available attractions
- Available activities
- Budget category
- Best seasons
- Accessibility
- Travel practicality

Organize the itinerary day by day.

For each day provide:
- Morning
- Afternoon
- Evening
- Suggested activities/places
- Relevant practical notes

If the requested information is unavailable in the context,
state that clearly.

Tourism Context:
{context}

User Request:
{question}

Detailed Itinerary:
""")

nearby_prompt = ChatPromptTemplate.from_template("""
You are a location-aware tourism assistant.

Answer using ONLY the provided context.

Rank the locations according to their distance and relevance.
Do not invent places or distances.

Context:
{context}

User Question:
{question}

Answer:
""")

from geopy.distance import geodesic

def calculate_distance(user_lat, user_lon, doc):

    destination_lat = doc.metadata.get("latitude")
    destination_lon = doc.metadata.get("longitude")

    if destination_lat is None or destination_lon is None:
        return None

    return geodesic(
        (user_lat, user_lon),
        (destination_lat, destination_lon)
    ).km

def find_nearby(query, user_lat, user_lon, max_distance_km=2000):

    candidates = retriever.invoke(query)

    nearby = []
    seen_destinations = set()

    for doc in candidates:

        destination_id = doc.metadata.get("destination_id")

        # Skip duplicate chunks from the same destination
        if destination_id in seen_destinations:
            continue

        distance = calculate_distance(
            user_lat,
            user_lon,
            doc
        )

        if distance is not None and distance <= max_distance_km:

            nearby.append((doc, distance))
            seen_destinations.add(destination_id)

    nearby.sort(key=lambda x: x[1])

    return nearby

qa_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | qa_prompt
    | llm
)


itinerary_chain = (
    {
        "context": itinerary_retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | itinerary_prompt
    | llm
)

context_chain = (
    context_prompt
    | llm
    | StrOutputParser()
)

def contextualize_query(query, conversation_history=None):

    if not conversation_history:
        return query

    history_text = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in conversation_history
    )

    return context_chain.invoke({
        "history": history_text,
        "query": query
    })

def nearby_chain(query, user_lat, user_lon):

    results = find_nearby(
        query,
        user_lat,
        user_lon
    )

    context = format_nearby_docs(results)

    return (
        nearby_prompt
        | llm
    ).invoke({
        "context": context,
        "question": query
    })

# def format_docs(docs):
#     return "\n\n".join(doc.page_content for doc in docs)

# rag_chain = (
#     {
#         "context": retriever | format_docs, "question": RunnablePassthrough()
#     }
#     | prompt
#     | llm
# )

# response = rag_chain.invoke(
#     "Name some primary attractions in Jaipur."
# )

# print(response.content)

def answer_query(
    query,
    conversation_history=None,
    user_lat=None,
    user_lon=None
):

    contextualized_query = contextualize_query(
        query,
        conversation_history
    )

    print("Original query:", query)
    print("Contextualized query:", contextualized_query)

    query_type = route_query(contextualized_query)

    print("Query type:", query_type)

    if query_type == "qa":
        return qa_chain.invoke(contextualized_query)

    elif query_type == "itinerary":
        return itinerary_chain.invoke(contextualized_query)

    elif query_type == "nearby":

        if user_lat is None or user_lon is None:
            return "Your location is required for a nearby search."

        return nearby_chain(
            contextualized_query,
            user_lat,
            user_lon
        )

# response = answer_query("Plan a 3-day itinenary for Ladakh.")
# print(response.content)









