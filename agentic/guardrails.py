import re
import json
from typing import List, Dict, Any

class GroundingValidator:
    """
    Validates that the agent's final answer is strictly grounded in the tools' returned data.
    Prevents hallucination of movie titles and metadata.
    """
    def __init__(self):
        pass

    def validate(self, final_answer: str, trace: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Checks if the movie titles mentioned in the final answer were actually retrieved in tool observations.
        """
        if not final_answer:
            return {
                "is_grounded": False,
                "ungrounded_titles": [],
                "feedback": "No valid final answer returned to validate."
            }
            
        # Extract all tool observations
        retrieved_data_str = ""
        for step in trace:
            if step.get('type') == 'action' and 'observation' in step:
                retrieved_data_str += " " + json.dumps(step['observation']).lower()

        # Simple regex heuristic to find capitalized movie-like titles in the final answer
        # Looking for double quotes, single quotes, or key phrases that match retrieved entities
        mentioned_titles = re.findall(r'"([^"]+)"|\'([^\']+)\'', final_answer)
        # Flatten list of tuples from regex
        mentioned_titles = [title for group in mentioned_titles for title in group if title]

        ungrounded_titles = []
        for title in mentioned_titles:
            if title.lower() not in retrieved_data_str:
                ungrounded_titles.append(title)

        is_grounded = len(ungrounded_titles) == 0

        return {
            "is_grounded": is_grounded,
            "ungrounded_titles": ungrounded_titles,
            "feedback": "Passed grounding check." if is_grounded else f"Warning: Mentioned ungrounded titles: {ungrounded_titles}"
        }

class LoopDetector:
    """
    Detects repeating patterns in the agent's actions and tool calls.
    Alerts or halts the agent when it enters an infinite loop.
    """
    def __init__(self, max_consecutive_repeats: int = 2):
        self.max_consecutive_repeats = max_consecutive_repeats

    def detect_loop(self, trace: List[Dict[str, Any]]) -> bool:
        """
        Analyzes the trace list to detect consecutive identical actions (same tool and arguments).
        """
        actions = [step for step in trace if step.get('type') == 'action']
        if len(actions) < self.max_consecutive_repeats + 1:
            return False

        # Create structural representations of the last N actions
        recent_actions = []
        for act in actions[-self.max_consecutive_repeats-1:]:
            recent_actions.append((act.get('tool'), json.dumps(act.get('args', {}), sort_keys=True)))

        # Check if the last action is a duplicate of previous ones
        last_action = recent_actions[-1]
        repeats = recent_actions[:-1].count(last_action)

        return repeats >= self.max_consecutive_repeats

class AgentEvaluator:
    """
    Evaluation harness to batch-test queries against expected grounding and loop metrics.
    """
    def __init__(self, agent: RecommenderAgent):
        self.agent = agent
        self.grounding_validator = GroundingValidator()
        self.loop_detector = LoopDetector()

    def evaluate_test_suite(self, test_cases: List[Dict[str, Any]], debug: bool = False) -> List[Dict[str, Any]]:
        """
        Runs a list of test cases. Each test case is a dictionary containing:
        - "query": The input prompt for the agent
        - "expected_keywords": List of keywords or items expected in the final recommendation
        """
        results = []
        for idx, case in enumerate(test_cases):
            query = case["query"]
            expected_keywords = case.get("expected_keywords", [])
            if debug:
                print(f"Evaluating Case {idx+1}: {query}")

            response = self.agent.run(query, debug=False)
            trace = self.agent.get_trace()

            # Apply guardrail checks
            grounding_result = self.grounding_validator.validate(response, trace)
            loop_detected = self.loop_detector.detect_loop(trace)

            # Keyword/Expectation check
            passed_expectations = False
            if response:
                passed_expectations = all(keyword.lower() in response.lower() for keyword in expected_keywords)

            results.append({
                "query": query,
                "response": response,
                "is_grounded": grounding_result["is_grounded"],
                "loop_detected": loop_detected,
                "passed_expectations": passed_expectations,
                "trace_steps": len(trace)
            })

        return results