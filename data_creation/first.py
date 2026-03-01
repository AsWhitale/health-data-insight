import pandas as pd
import numpy as np
import datetime


def generate_complete_raw_data(filename="hospital_raw_dataset.csv", num_samples=1000):
    np.random.seed(42)

    # 1. 基础文字信息
    ages = np.random.randint(18, 90, num_samples)
    genders = np.random.choice(["男", "女"], num_samples)
    cities = np.random.choice(["杭州市", "湖州市", "嘉兴市", "金华市", "丽水市", "宁波市"], num_samples)

    # 2. 模拟合并格式的血压 (例如: 120/80)
    sys = np.random.normal(125, 20, num_samples).astype(int)
    dia = np.random.normal(82, 12, num_samples).astype(int)
    bp_list = [f"{s}/{d}" for s, d in zip(sys, dia)]

    # 3. 模拟带单位的身高体重
    heights = [f"{int(h)}cm" for h in np.random.normal(172, 8, num_samples)]
    weights = [f"{int(w)}kg" for w in np.random.normal(68, 15, num_samples)]

    # 🌟 4. [新增] 模拟空腹血糖数据 (均值 5.8, 标准差 1.5，符合真实人群分布)
    fbg_values = np.random.normal(5.8, 1.5, num_samples)
    fbg_list = [f"{round(val, 1)} mmol/L" for val in fbg_values]

    # 5. 模拟习惯文字
    smoke_choices = ["从不吸烟", "偶尔吸烟", "长期吸烟", "已戒烟"]
    drink_choices = ["从不饮酒", "社交饮酒", "经常饮酒", "酗酒"]
    smokes = np.random.choice(smoke_choices, num_samples)
    drinks = np.random.choice(drink_choices, num_samples)

    # 6. 模拟日期 (用于传染病/时序分析)
    base_date = datetime.date(2024, 1, 1)
    dates = [(base_date + datetime.timedelta(days=int(i % 100))).isoformat() for i in range(num_samples)]

    # 🌟 7. [修改] 独立标签 (Labels)：用于双模型训练
    # 高血压逻辑：收缩压 >= 130 或 舒张压 >= 80
    label_htn = ((sys >= 130) | (dia >= 80)).astype(int)
    # 糖尿病逻辑：空腹血糖 >= 7.0
    label_dm = (fbg_values >= 7.0).astype(int)

    # 构造 DataFrame
    df = pd.DataFrame({
        '记录日期': dates,
        '年龄': ages,
        '性别': genders,
        '城市': cities,
        '身高': heights,
        '体重': weights,
        '血压记录': bp_list,
        '空腹血糖': fbg_list,  # 🌟 注入新字段
        '吸烟史': smokes,
        '饮酒习惯': drinks,
        'is_hypertension': label_htn,  # 🌟 独立的高血压标签
        'is_diabetes': label_dm  # 🌟 独立的糖尿病标签
    })

    # 制造缺失值 (把空腹血糖也加进缺失名单，考验处理器的鲁棒性)
    for col in ['身高', '血压记录', '饮酒习惯', '空腹血糖']:
        df.loc[df.sample(frac=0.03).index, col] = np.nan

    df.to_csv(filename, index=False, encoding='utf-8-sig')
    print(f"✅ 完整原始数据源已生成: {filename}")
    print(f"📋 字段预览: {df.columns.tolist()}")
    print(f"📊 样本量统计 -> 高血压患者: {label_htn.sum()}例 | 糖尿病患者: {label_dm.sum()}例")


if __name__ == "__main__":
    generate_complete_raw_data()