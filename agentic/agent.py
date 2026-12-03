import re
import json

class RecommenderAgent:
    '''
    Mini React agent for recommender
    Implements thought -> action -> observation -> repeat without external agent framework
    '''
    def __init__(self, llm, tools, max_steps=5):
        self.llm = llm
        # Safely handle various tool definitions (either list of objects/dicts or dictionary)
        if isinstance(tools, list):
            self.tools = {}
            for t in tools:
                if hasattr(t, 'name'):
                    self.tools[t.name] = {
                        'name': t.name,
                        'description': getattr(t, 'description', ''),
                        'function': getattr(t, 'function', None),
                        'parameters': getattr(t, 'parameters', {})
                    }
                elif isinstance(t, dict) and 'name' in t:
                    self.tools[t['name']] = t
        elif isinstance(tools, dict):
            self.tools = tools
        else:
            self.tools = {}
            
        self.max_steps = max_steps
        self.trace = []

    def run(self, user_query, user_id=None, debug=False):
        ''' run the agent loop '''
        system = self._build_system_prompt()
        self.trace = []

        if user_id is not None:
            user_query = f'User ID: {user_id}\n' + user_query
        
        messages = [{'role': 'system', 'content': system}]
        # Append the initial user query to guide the first step
        messages.append({'role': 'user', 'content': user_query})
        
        for step in range(self.max_steps):
            if debug:
                print(f'\nStep {step + 1}')

            try:
                response = self.llm.generate(
                    system_prompt=system,
                    messages=messages,
                )
            except Exception as e:
                print(f'Error generating response: {e}')
                return None

            if not response:
                if debug:
                    print('empty response from llm', flush=True)
                continue
                
            if debug:
                preview = response[:150].replace('\n', ' ')
                print(f'Response ({len(response)} chars) : {preview}...')

            # check the final answer
            if self._is_final_answer(response):
                answer = response.split('Final Answer:', 1)[1].strip()
                self.trace.append({
                    'step': step + 1,
                    'type': 'final answer',
                    'content': answer
                })
                if debug:
                    print(f'Final answer received')
                return answer

            # Try to parse a tool call
            thought, tool_name, args = self._parse_action(response)

            if tool_name is None or tool_name not in self.tools:
                # If we already have observations and the LLM
                # responded without "Final Answer:" prefix,
                # treat the response as a final answer.
                has_observations = any(
                    m["role"] == "user"
                    and m["content"].startswith("Observation:")
                    for m in messages
                )
                if has_observations and len(response) > 50:
                    self.trace.append({
                        "step": step + 1,
                        "type": "final_answer",
                        "content": response
                    })
                    if debug:
                        print(f"=> Implicit final answer (no prefix)", flush=True)
                    return response

                # First step or very short response
                self.trace.append({
                    "step": step + 1,
                    "type": "error",
                    "thought": thought,
                    "raw_response": response[:200]
                })
                if debug:
                    print(f"=> No valid action found, asking LLM to retry", flush=True)
                
                messages.append(
                    {"role": "assistant", "content": response}
                )
                messages.append(
                    {
                        "role": "user",
                        "content": f"Please use a tool first. Available: {list(self.tools.keys())}. Format: Action: tool_name({{\"arg\": \"val\"}})"
                    }
                )
                continue

            # Execute the tool
            if debug:
                print(f"=> Calling {tool_name}({args})", flush=True)

            try:
                observation = self.tools[tool_name]["function"](**args)
            except Exception as e:
                observation = {"error": str(e)}

            self.trace.append({
                "step": step + 1,
                "type": "action",
                "thought": thought,
                "tool": tool_name,
                "args": args,
                "observation": observation
            })

            if debug:
                if isinstance(observation, list):
                    print(f"=> Got {len(observation)} results", flush=True)
                else:
                    obs_str = str(observation)[:100]
                    print(f"=> Observation: {obs_str}", flush=True)

            messages.append(
                {"role": "assistant", "content": response}
            )
            # Truncate observation to save context tokens
            obs_str = json.dumps(observation, default=str)
            if len(obs_str) > 2000:
                obs_str = obs_str[:2000] + "... (truncated)"
            messages.append(
                {
                    "role": "user",
                    "content": f"Observation: {obs_str}"
                }
            )

        return (
            "I wasn't able to find a good recommendation. "
            "Could you rephrase your request?"
        )

    def _build_system_prompt(self):
        tool_descriptions = "\n".join(
            f"- {t['name']}: {t.get('description', '')}"
            for t in self.tools.values()
        )
        return f"""You are a movie recommendation agent.
Think step by step to answer the user's request.

Available tools:
{tool_descriptions}

At each step, respond with either:
1. A thought and action in this exact format:
Thought: <your reasoning>
Action: <tool_name>(<arguments as JSON>)
2. A final answer:
Final Answer: <your recommendation with explanation>

Always ground recommendations in tool results.
Never recommend a movie you haven't retrieved."""

    def _is_final_answer(self, response):
        return "Final Answer:" in response

    def _parse_action(self, response):
        """Extract thought, tool name, and arguments."""
        thought = ""
        thought_match = re.search(
            r"Thought:\s*(.+?)(?=Action:|$)",
            response, re.DOTALL
        )
        if thought_match:
            thought = thought_match.group(1).strip()

        action_match = re.search(
            r"Action:\s*(\w+)\((.+)\)",
            response, re.DOTALL
        )
        if not action_match:
            return thought, None, {}

        tool_name = action_match.group(1)
        try:
            args = json.loads(action_match.group(2))
        except json.JSONDecodeError:
            args = {}

        return thought, tool_name, args

    def get_trace(self):
        """Return the reasoning trace for debugging."""
        return self.trace