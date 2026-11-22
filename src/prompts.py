from pydantic import BaseModel, TypeAdapter


class Prompt(BaseModel):
    """A user prompt to be turned into a function call."""

    prompt: str


Prompts = TypeAdapter(list[Prompt])
