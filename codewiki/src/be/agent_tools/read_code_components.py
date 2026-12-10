from pydantic_ai import RunContext, Tool
from codewiki.src.be.agent_tools.deps import CodeWikiDeps
from codewiki.src.be.prompt_screening import screen_for_prompt, screen_source_for_llm


async def read_code_components(ctx: RunContext[CodeWikiDeps], component_ids: list[str]) -> str:
    """Read the code of a given component id

    Args:
        component_ids: The ids of the components to read, e.g. ["sweagent/types.py::AgentRunResult", "auth/middleware.py::verify_token"] where the part before :: is the file path and the part after :: is the component name
    """

    results = []

    for component_id in component_ids:
        if component_id not in ctx.deps.components:
            results.append(f"# Component {component_id} not found")
        else:
            source = screen_source_for_llm(ctx.deps.components[component_id].source_code)
            results.append(
                f"# Component {screen_for_prompt(component_id)}:\n{source.strip()}\n\n"
            )

    return "\n".join(results)


read_code_components_tool = Tool(
    function=read_code_components,
    name="read_code_components",
    description="Read the code of a given list of component ids",
    takes_ctx=True,
)
