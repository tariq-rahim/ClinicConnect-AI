from dotenv import load_dotenv
from langchain_groq import ChatGroq
from tools import toolsx
from langchain.chat_models import init_chat_model
from typing import TypedDict,Annotated
from langgraph.graph import StateGraph,END,add_messages
load_dotenv()

llm = init_chat_model(
    "gemini-3.5-flash",
    model_provider="google_genai"
)
# llm = ChatGroq(
#      model="qwen/qwen3.8-27b",
#     temperature=0
# )


llm_with_tools = llm.bind_tools(toolsx)

class State(TypedDict):
    messages: Annotated[list,add_messages]
    query: str

def agent_invoke(state:State):
    message = state['messages']
    resp = [llm_with_tools.invoke(message)]
    return {"messages": resp}


from langgraph.prebuilt import ToolNode

tool_node = ToolNode(toolsx)

def should_con(state:State):
    message = state["messages"][-1]
    if message.tool_calls:
        return "tool_node"
    else:
        return 'end'

graph = StateGraph(State)

graph.add_node('get_response',agent_invoke)
graph.add_node('tool_node',tool_node)
graph.set_entry_point('get_response')
graph.add_conditional_edges('get_response',should_con,{
    'tool_node':'tool_node',
    'end' : END
})
graph.add_edge('tool_node','get_response')
app = graph.compile()

# from langchain_core.messages import HumanMessage
# while True:
#     user_input = input("ASK: ")
#     if user_input in ['end','quit']:
#         break

#     res = app.invoke({'messages':[HumanMessage(content=user_input)]})
#     print(res["messages"][-1].content)


from langchain_core.messages import HumanMessage

while True:
    user_input = input("ASK: ")

    if user_input.lower() in ["end", "quit"]:
        break

    res = app.invoke({
        "messages": [
            HumanMessage(content=user_input)
        ]
    })

    content = res["messages"][-1].content

    if isinstance(content, list):
        text_response = next(
            (item["text"] for item in content
             if isinstance(item, dict) and item.get("type") == "text"),
            "No text response found."
        )
    else:
        text_response = content

    print(text_response)










# response = llm_with_tools.invoke("What is the latest news about AI?")

# print(response.tool_calls)

# from langgraph.prebuilt import create_react_agent

# agent = create_react_agent(llm, toolsx)

# result = agent.invoke({
#     "messages": [("user", "What is the temperature in New York City today?")],
# })

# print(result)




# from langchain.agents import create_agent

# graph = create_agent(
#     model=llm,
#     tools=toolsx,
#     system_prompt="You are a helpful assistant",
# )
# result = graph.invoke({
#     "messages": [("user", "What is the weather in Islamabad pakistan?")]
# })

# print(result["messages"][-1].content)
