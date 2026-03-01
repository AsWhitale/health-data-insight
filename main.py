from fastapi import FastAPI, UploadFile, File
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import io
import os
import joblib

from dto.predictReqDto import PredictReqDto
from dto.loginReqDto import LoginReqDto
from processor import HealthDataProcessor

app = FastAPI()

# 全局字典存储多个模型
models = {"htn": None, "dm": None}

# 预先加载模型
try:
    models["htn"] = joblib.load("model_htn_v1.pkl")
    models["dm"] = joblib.load("model_dm_v1.pkl")
except:
    pass

USER_DB_PATH = "users.csv"

# 初始化用户表 (如果不存在则创建一个默认账号)
if not os.path.exists(USER_DB_PATH):
    df_users = pd.DataFrame([
        {"username": "admin", "password": "password123"},
        {"username": "doctor_lee", "password": "health666"}
    ])
    df_users.to_csv(USER_DB_PATH, index=False, encoding='utf-8-sig')


@app.post("/api/login")
async def login(dto: LoginReqDto):
    # 1. 读取用户 CSV
    try:
        df = pd.read_csv(USER_DB_PATH)
    except Exception:
        return {"status": "error", "msg": "无法读取用户数据库"}

    # 2. 匹配账号密码
    user_match = df[(df['username'] == dto.username) & (df['password'] == dto.password)]

    if not user_match.empty:
        return {
            "code": "200",
            "msg": f"欢迎回来，{dto.username} 医生",
            "data":{
                "user_id": 123,
                "token": "simulated-token-12345" # 模拟一个 Token 供前端后续使用
            }
        }
    else:
        return {"status": "error", "msg": "账号或密码错误"}


@app.post("/api/train")
async def train_model(file: UploadFile = File(...)):
    contents = await file.read()
    df = pd.read_csv(io.BytesIO(contents))
    processor = HealthDataProcessor(df)
    data = processor.preprocess()

    # 基础特征池
    base_features = ['年龄', '性别_code', '吸烟史_code', '饮酒习惯_code', 'bmi']

    # 1. 训练高血压模型 (包含血压特征)
    htn_features = base_features + ['sysPressure', 'diaPressure']
    X_htn = data[htn_features]
    y_htn = data['is_hypertension']
    model_htn = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    model_htn.fit(X_htn, y_htn)
    joblib.dump(model_htn, "model_htn_v1.pkl")
    models["htn"] = model_htn

    # 2. 训练糖尿病模型 (包含血糖特征)
    # 注意：确保训练数据中有 fbg 和 is_diabetes 列
    dm_features = base_features + ['fbg']
    X_dm = data[dm_features]
    y_dm = data['is_diabetes']
    model_dm = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    model_dm.fit(X_dm, y_dm)
    joblib.dump(model_dm, "model_dm_v1.pkl")
    models["dm"] = model_dm

    return {"status": "success", "msg": "高血压与糖尿病双模型训练完成"}


@app.post("/api/predict")
async def predict(data: PredictReqDto):  # 临时用 dict 演示，请替换为你的 PredictReqDto
    # 预处理
    input_data = pd.DataFrame([data])
    processor = HealthDataProcessor(input_data)
    cleaned_df = processor.preprocess()

    # 提取特征
    base_features = ['年龄', '性别_code', '吸烟史_code', '饮酒习惯_code', 'bmi']
    X_htn_input = cleaned_df[base_features + ['sysPressure', 'diaPressure']].apply(pd.to_numeric, errors='coerce').fillna(0)
    X_dm_input = cleaned_df[base_features + ['fbg']].apply(pd.to_numeric, errors='coerce').fillna(0)

    # 双重预测
    htn_prob = models["htn"].predict_proba(X_htn_input)[0][1]
    dm_prob = models["dm"].predict_proba(X_dm_input)[0][1]

    risk_htn = round(htn_prob * 100, 2)
    risk_dm = round(dm_prob * 100, 2)

    # 构造升级版雷达图
    radar_data = {
        "血压异常": min(100, int((cleaned_df['sysPressure'].iloc[0] / 140) * 50 + (
                    cleaned_df['diaPressure'].iloc[0] / 90) * 50)),
        "血糖偏离": min(100, int((cleaned_df['fbg'].iloc[0] / 7.0) * 100)),
        "肥胖负荷": min(100, int((cleaned_df['bmi'].iloc[0] / 28) * 100)),
        "生活方式风险": int(cleaned_df['饮酒习惯_code'].iloc[0] * 20 + cleaned_df['吸烟史_code'].iloc[0] * 30),
        "年龄折损": min(100, int((cleaned_df['年龄'].iloc[0] / 80) * 100))
    }

    return {
        "status": "success",
        "data": {
            "disease_risks": {
                "hypertension": {"probability": f"{risk_htn}%", "level": "高风险" if risk_htn > 50 else "低风险"},
                "diabetes": {"probability": f"{risk_dm}%", "level": "高风险" if risk_dm > 50 else "低风险"}
            },
            "radar_chart": radar_data,
            "suggestions": get_medical_suggestions(risk_htn, risk_dm, cleaned_df.iloc[0])
        }
    }


def get_medical_suggestions(htn_risk, dm_risk, row):
    """综合建议生成"""
    suggestions = []
    if htn_risk > 50:
        suggestions.append("您的高血压风险较高，建议每日早晚监测血压。")
    if dm_risk > 50:
        suggestions.append("您的糖尿病风险较高，建议前往医院进行糖耐量测试。")
    if row['bmi'] > 28:
        suggestions.append("您的 BMI 属于肥胖区间，这是两种慢病的共同高危因素，请务必控制碳水摄入。")

    if not suggestions:
        return "您的各项指标处于健康范围，请继续保持良好的生活作息！"

    return " ".join(suggestions)