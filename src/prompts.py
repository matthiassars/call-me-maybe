from pydantic import BaseModel, TypeAdapter


class Prompt(BaseModel):
    prompt: str


Prompts = TypeAdapter(list[Prompt])
