import numpy as np
import pandas as pd


class HealthDataProcessor:
    def __init__(self, df):
        self.df = df

    def preprocess(self):
        """执行完整的预处理管线"""
        self._clean_raw_text()
        self._calculate_medical_features()
        self._fill_missing_values()
        return self.df

    def _clean_raw_text(self):
        """步骤 1: 原始文本清洗 (增强版)"""
        # 拆分血压
        if '血压记录' in self.df.columns:
            bp_data = self.df['血压记录'].astype(str).str.extract(r'(\d+)/(\d+)')
            self.df['sysPressure'] = pd.to_numeric(bp_data[0], errors='coerce')
            self.df['diaPressure'] = pd.to_numeric(bp_data[1], errors='coerce')

        # 清洗身高、体重、血糖 (统一处理逻辑)
        for col, target in [('身高', 'height'), ('体重', 'weight'), ('空腹血糖', 'fbg')]:
            if col in self.df.columns:
                # 1. 提取数字和点 2. 转换为数字，失败则变 NaN
                temp_str = self.df[col].astype(str).str.replace(r'[^\d.]', '', regex=True)
                self.df[target] = pd.to_numeric(temp_str, errors='coerce')

        # 文本映射分类编码 (保持不变)
        mapping = {
            '性别': {'男': 1, '女': 0},
            '吸烟史': {'从不吸烟': 0, '已戒烟': 0, '偶尔吸烟': 1, '长期吸烟': 2},
            '饮酒习惯': {'从不饮酒': 0, '社交饮酒': 1, '经常饮酒': 2, '酗酒': 3}
        }
        for col, map_dict in mapping.items():
            if col in self.df.columns:
                self.df[f'{col}_code'] = self.df[col].map(map_dict)

    def _calculate_medical_features(self):
        """步骤 2: 特征工程"""
        # 1. 计算 BMI
        if 'height' in self.df.columns and 'weight' in self.df.columns:
            height_m = np.where(self.df['height'] > 0, self.df['height'] / 100, np.nan)
            self.df['bmi'] = self.df['weight'] / (height_m ** 2)

        # 2. 高血压判定标签自动生成
        if 'sysPressure' in self.df.columns and 'diaPressure' in self.df.columns:
            self.df['is_hypertension'] = ((self.df['sysPressure'] >= 130) | (self.df['diaPressure'] >= 80)).astype(int)

        # 3. 糖尿病判定标签自动生成 (空腹血糖 >= 7.0)
        if 'fbg' in self.df.columns:
            self.df['is_diabetes'] = (self.df['fbg'] >= 7.0).astype(int)

    def _fill_missing_values(self):
        """步骤 3: 缺失值填充 (修复类型报错与警告版)"""
        # 需要计算中位数的数值列
        cols_to_fill_median = ['sysPressure', 'diaPressure', 'bmi', 'fbg', '年龄']

        for col in cols_to_fill_median:
            if col in self.df.columns:
                # 1. 强制转换为数值类型 (关键：解决 TypeError)
                # errors='coerce' 会把无法转换的脏数据变成 NaN
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')

                # 2. 计算中位数
                col_median = self.df[col].median()

                # 3. 如果整列都是空的（比如预测时只有一条数据且该字段缺失），中位数会是 NaN
                # 我们给一个硬编码的兜底值，防止模型报错
                if pd.isna(col_median):
                    fallbacks = {'年龄': 40, 'sysPressure': 120, 'diaPressure': 80, 'bmi': 22, 'fbg': 5.0}
                    col_median = fallbacks.get(col, 0)

                # 4. 赋值填充 (解决 FutureWarning)
                self.df[col] = self.df[col].fillna(col_median)

        # 其他非数值列（如性别、习惯代码）直接补 0
        self.df = self.df.fillna(0)