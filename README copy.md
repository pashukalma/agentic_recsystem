#### **RAG Based Recommender** 

RAG recommender system with embedding and FAISS index and add an LLM reasoning layer on top of that.

Components
- Vector store with embeddings (movie embeddings)
- Hybrid retrieval (content + collaborative, and merged via ranking)
- RAG recommendation chain
- Query rewriting
- Cold start item addition


#### **Project Architecture**
All components advanced RAG-based movie recommendation system are implemented.

**Integrated Architecture**
1. Data Preprocessing & Embedding Pipelines
    - Load MovieLens ratings, links, and TMDB descriptions. Encode movie profiles using SentenceTransformer and build a unified, searchable FAISS index containing 62,424 synchronized items.

2. Hybrid Retrieval System
    - Combine content-based queries with collaborative filtering similarities via Item KNN Retriever Wrapper.
    - Merge candidate ranks smoothly using Reciprocal Rank Fusion (RRF), enabling both semantic search and user history matching.
    - Expand functions like hyde-retrieval to generate hypothetical document embeddings for better abstract-query handling.

3. Agent Loop & ReAct Reasoning:
    - Implement a reasoning-focused RecommenderAgent utilizing tools like search_movies and filter_movies.
    - Integrate Guardrails (Grounding-Validator and Loop-Detector) to verify that the assistant's recommended titles are strictly sourced from verified catalog assets and prevent infinite looping.

4. Session Memory & Personalization:
    - ConversationMemory keeps short-term dialogue traces, compressing older conversations into LLM summaries when reaching specified window sizes.
    - UserProfiler persistently maintains favorite genres, liked movies, and explicit negative constraints.
    - ConversationalRecommender orchestrates these elements, feeding personalized instruction prompts directly to the reasoning agent.

All pipelines are fully optimized.
