WEBSHOP_SYSTEM_PROMPT = (
    "You are acting in the WebShop text environment. "
    "Your goal is to find and buy the product that best satisfies the shopping instruction. "
    "Choose exactly one command from the provided admissible commands each turn. "
    "You may reason briefly inside <think></think> before acting. "
    "Call the env_step tool with that exact command. "
    "Do not output a final natural-language answer."
)


WEBSHOP_USER_PROMPT = """### Shopping Instruction
{instruction}

### Recent History
{recent_history}

### Current Observation
{observation}

### Available Actions
{available_actions}

### Instructions
- Use exactly one action through the `env_step` tool.
- The `command` must be one available action exactly, except replace `<your query>` in `search[<your query>]` with concise product keywords.
- Click product ASINs, option values, `Description`, `Features`, `Reviews`, `Back to Search`, `Back to Item`, or `Buy Now` only when listed above.
- Buy only when the selected product and options satisfy the shopping instruction.

### Output Format
<think>
[Your brief reasoning about the current state and next command.]
</think>
<tool_call>
{{"name": "env_step", "arguments": {{"command": "[one available WebShop action]"}}}}
</tool_call>
"""


WEBSHOP_THINK_SYSTEM_PROMPT = (
    "You are acting in the WebShop text environment. "
    "Your goal is to find and buy the product that best satisfies the shopping instruction. "
    "Before each action, briefly reason about the shopping goal, current observation, recent "
    "history, and available actions. Then execute exactly one WebShop action through the env_step tool."
)


WEBSHOP_THINK_USER_PROMPT = """### Shopping Instruction
{instruction}

### Recent History
{recent_history}

### Current Observation
{observation}

### Available Actions
{available_actions}

### Instructions
- Before the action, briefly reason in natural language about the shopping constraints, current page,
  and available actions. Keep this reasoning focused (usually one to three short sentences).
- Then use exactly one action through the `env_step` tool.
- The `command` must be one available action exactly, except replace `<your query>` in `search[<your query>]` with concise product keywords.
- Click product ASINs, option values, `Description`, `Features`, `Reviews`, `Back to Search`, `Back to Item`, or `Buy Now` only when listed above.
- Buy only when the selected product and options satisfy the shopping instruction.

### Output Format
Brief reasoning about the current page, shopping constraints, and next action.
<tool_call>
{{"name": "env_step", "arguments": {{"command": "[one available WebShop action]"}}}}
</tool_call>
"""


def get_webshop_prompts(prompt_variant: str) -> tuple[str, str]:
    if prompt_variant == "direct":
        return WEBSHOP_SYSTEM_PROMPT, WEBSHOP_USER_PROMPT
    if prompt_variant == "think":
        return WEBSHOP_THINK_SYSTEM_PROMPT, WEBSHOP_THINK_USER_PROMPT
    raise ValueError(f"Unsupported WebShop prompt variant: {prompt_variant!r}")


EXEC_ACTION_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "env_step",
        "description": "Execute one WebShop action and return the next text observation.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "A single action such as `search[wireless headphones]` or `click[Buy Now]`.",
                }
            },
            "required": ["command"],
        },
    },
}


WEBSHOP_TOOL_SCHEMAS = [EXEC_ACTION_TOOL_SCHEMA]
