from langchain_core.runnables import RunnableConfig
from langchain_community.chat_models import ChatOllama
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate
from app.config import MODEL_NAME



llm = ChatOllama(model=MODEL_NAME,
                          temperature=0.7
                          )

prompt = ChatPromptTemplate.from_messages([
    ("system", "you are an helpful AI assistant ."),
    ("human", "{input}")
])

chain = prompt | llm
store = {}
def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

conversation = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
)

def generate_response(user_input: str, session_id: str = "default"):
    return conversation.invoke(
        {"input": user_input},
        config=RunnableConfig(configurable= {"session_id": session_id})
    )



