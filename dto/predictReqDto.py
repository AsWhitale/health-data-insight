from pydantic import BaseModel, Field

class PredictReqDto(BaseModel):
    年龄: int = Field(..., description="患者年龄", example=45)
    性别: str = Field(..., description="男 或 女", example="男")
    身高: str = Field(..., description="带单位的身高", example="175cm")
    体重: str = Field(..., description="带单位的体重", example="75kg")
    血压记录: str = Field(..., description="收缩压/舒张压", example="135/85")
    空腹血糖: str = Field(..., description="带单位的空腹血糖", example="6.5 mmol/L")
    吸烟史: str = Field(..., description="吸烟频次描述", example="偶尔吸烟")
    饮酒习惯: str = Field(..., description="饮酒频次描述", example="社交饮酒")