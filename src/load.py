"""第 0 步：读取 data/raw/ 下的原始 Excel，存为 data/*.pkl 中间文件（县域库约 80MB，需几分钟）。

需要的原始文件（放进 data/raw/，文件名按下表重命名）：
  county_db_v202603.xlsx       中国县域数据库 v202603 修复版（2000–2024，马克数据网）
  fyp_exit.xlsx                FYP：县级关停记录（capacity = 矿井数，close_num = 退出产能 万吨/年，两列名标反）
  coal_capacity_adjusted.xlsx  FYP：县级基期煤矿产能 + 公告调整明细
  fyp_env_panel.xlsx           FYP：环境面板（PM2.5、风速、降水、SO2）
  fyp_econ_panel.xlsx          FYP：经济面板
  env_raw.xlsx                 环境变量原始数据（SO2 原始 / 线性填补、PM2.5、风速、降水）
"""
import os
import pandas as pd

R = "data/raw/"
os.makedirs("data", exist_ok=True)
x = pd.ExcelFile(R + "county_db_v202603.xlsx")
x.parse("原始数据").to_pickle("data/county_raw.pkl")
x.parse("线性插值").to_pickle("data/county_lin.pkl")
x.parse("有效值统计").to_pickle("data/county_cov.pkl")
pd.read_excel(R + "fyp_env_panel.xlsx").to_pickle("data/env.pkl")
pd.read_excel(R + "fyp_econ_panel.xlsx").to_pickle("data/econ.pkl")
pd.read_excel(R + "fyp_exit.xlsx").to_pickle("data/exit.pkl")
for k, v in pd.read_excel(R + "coal_capacity_adjusted.xlsx", sheet_name=None).items():
    v.to_pickle(f"data/cap_{k}.pkl")
for k, v in pd.read_excel(R + "env_raw.xlsx", sheet_name=None).items():
    v.to_pickle(f"data/raw_{k}.pkl")
print("ok: data/*.pkl")
