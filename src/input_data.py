from pydantic import BaseModel, TypeAdapter


class Prompt(BaseModel):
    prompt: str


InputData = TypeAdapter(list[Prompt])
