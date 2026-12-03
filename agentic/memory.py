import json
from typing import List, Dict, Any, Optional

class ConversationMemory:
    """
    Manages short-term conversation session memory.
    Keeps the 6 most recent turns (3 user-assistant exchanges) in full.
    Compresses older turns using an LLM to extract key preferences and summary.
    """
    def __init__(self, llm_client, threshold: int = 6):
        self.llm = llm_client
        self.threshold = threshold
        self.history: List[Dict[str, str]] = []
        self.summary: str = ""

    def add_message(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        if len(self.history) > self.threshold:
            self.compress()

    def compress(self):
        """
        Compresses older turns of conversation history into a running summary of preferences.
        Keeps the 6 most recent items intact.
        """
        to_compress = self.history[:-self.threshold]
        self.history = self.history[-self.threshold:]

        compression_prompt = """
        You are an assistant that summarizes movie preference signals from conversation history.
        Based on the running summary and the conversation history snippet below, extract a concise, updated running summary of user movie preferences, explicit likes, and explicit dislikes. Keep it focused on movies, genres, and traits.
        """
        
        context_text = f"Current Summary: {self.summary}\n\nHistory Snippet to integrate:\n" + "\n".join(
            f"{msg['role'].capitalize()}: {msg['content']}" for msg in to_compress
        )
        
        try:
            self.summary = self.llm.generate(system_prompt=compression_prompt, user_message=context_text)
        except Exception as e:
            print(f"Warning: Memory compression failed: {e}")

    def get_context(self) -> str:
        """Return the running summary and current sliding window history."""
        context_parts = []
        if self.summary:
            context_parts.append(f"Summary of prior conversation & preferences: {self.summary}")
        if self.history:
            context_parts.append("Recent conversation:")
            for msg in self.history:
                context_parts.append(f"{msg['role'].capitalize()}: {msg['content']}")
        return "\n".join(context_parts)


class UserProfiler:
    """
    Manages the long-term user profile across sessions.
    Tracks explicit liked genres, explicit dislikes, and rejected movie titles.
    """
    def __init__(self):
        # In-memory dict for development; would utilize a database/Redis in production
        self.profiles: Dict[str, Dict[str, Any]] = {}

    def get_or_create_profile(self, user_id: str) -> Dict[str, Any]:
        if user_id not in self.profiles:
            self.profiles[user_id] = {
                "favorite_genres": set(),
                "disliked_genres": set(),
                "rejected_movies": set(),  # To avoid recommending these again
                "liked_movies": set()
            }
        return self.profiles[user_id]

    def add_rejection(self, user_id: str, movie_title: str):
        prof = self.get_or_create_profile(user_id)
        prof["rejected_movies"].add(movie_title.lower().strip())

    def add_preference(self, user_id: str, genre: Optional[str] = None, liked_movie: Optional[str] = None, disliked_genre: Optional[str] = None):
        prof = self.get_or_create_profile(user_id)
        if genre:
            prof["favorite_genres"].add(genre.lower().strip())
        if liked_movie:
            prof["liked_movies"].add(liked_movie.lower().strip())
        if disliked_genre:
            prof["disliked_genres"].add(disliked_genre.lower().strip())

    def get_profile_summary(self, user_id: str) -> str:
        if user_id not in self.profiles:
            return "No long-term user profile data available."
        
        prof = self.profiles[user_id]
        summary = []
        if prof["favorite_genres"]:
            summary.append(f"Favorite Genres: {', '.join(sorted(prof['favorite_genres']))}")
        if prof["disliked_genres"]:
            summary.append(f"Avoid Genres: {', '.join(sorted(prof['disliked_genres']))}")
        if prof["liked_movies"]:
            summary.append(f"Liked Movies: {', '.join(sorted(prof['liked_movies']))}")
        if prof["rejected_movies"]:
            summary.append(f"Rejected/Ignored Movies: {', '.join(sorted(prof['rejected_movies']))}")
        
        return "\n".join(summary) if summary else "Long-term profile exists but is currently empty."

    class ConversationalRecommender:
    """
    Orchestrator that combines:
    - RecommenderAgent: Decides action/thought loop
    - ConversationMemory: Short-term context and compression
    - UserProfiler: Long-term profile and rejection tracking
    """
    def __init__(self, agent: RecommenderAgent, memory: ConversationMemory, profiler: UserProfiler):
        self.agent = agent
        self.memory = memory
        self.profiler = profiler

    def chat(self, user_id: str, user_message: str) -> str:
        # 1. Fetch the user's long-term profile state
        profile_summary = self.profiler.get_profile_summary(user_id)
        
        # 2. Extract recent session context
        memory_context = self.memory.get_context()
        
        # 3. Augment the user message with constraints and preference context
        augmented_prompt = f"""User Profile Info:\n{profile_summary}\n\nConversation Context:\n{memory_context}\n\nUser Message: {user_message}\n\nCRITICAL INSTRUCTION: If any movies are listed as Rejected/Ignored in the Profile Info, DO NOT recommend them under any circumstances."""
        
        # 4. Generate the recommendation with the agentic loop
        response = self.agent.run(augmented_prompt, debug=False) or "I was unable to retrieve a response."
        
        # 5. Save user message and final answer to short-term memory
        self.memory.add_message("user", user_message)
        self.memory.add_message("assistant", response)
        
        return response

    