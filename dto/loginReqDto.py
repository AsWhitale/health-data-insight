from pydantic import BaseModel

class LoginReqDto(BaseModel):
    username: str
    password: str