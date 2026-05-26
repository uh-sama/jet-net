from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from typing import List, Optional
from infomaniak import call_infomaniak  
from langchain_core.outputs import ChatResult, ChatGeneration
from pydantic import Field


class ChatInfomaniak(BaseChatModel):
    model: str = Field(default="mistral24b")
    temperature: float = Field(default=0.7)

    def _convert_messages(self, messages: List):
        converted = []
        for m in messages:
            if isinstance(m, HumanMessage):
                role = "user"
            elif isinstance(m, SystemMessage):
                role = "system"
            elif isinstance(m, AIMessage):
                role = "assistant"
            else:
                raise ValueError(f"Unsupported message type: {type(m)}")
            converted.append({"role": role, "content": m.content})
        return converted

    def _call(self, messages: List, **kwargs) -> str:
        payload = self._convert_messages(messages)
        resp = call_infomaniak(model=self.model, messages=payload)
        return resp["choices"][0]["message"]["content"]

    def _generate(self, messages: List, **kwargs) -> ChatResult:
        response_text = self._call(messages, **kwargs)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=response_text))])


    @property
    def _llm_type(self) -> str:
        return "chat-infomaniak"
