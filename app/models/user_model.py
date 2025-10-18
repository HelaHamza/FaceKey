from pydantic import BaseModel
from typing import List

class User(BaseModel):
    username: str
    embedding: List[float]
