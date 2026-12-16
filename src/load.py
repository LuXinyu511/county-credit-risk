"""Step 0: read the raw Excel files in data/raw/ and save them as data/*.pkl (the county database is about 80 MB and takes a few minutes).

Raw files needed (put them in data/raw/ and rename them as below):
  county_db_v202603.xlsx       China county database v202603, repaired version (2000–2024, 马克数据网)
  fyp_exit.xlsx                Thesis (FYP): county closure records (capacity = number of mines, close_num = closed capacity in 10,000 t/yr; the two column names are swapped)
  coal_capacity_adjusted.xlsx  Thesis (FYP): county baseline coal-mine capacity + details of notice-based adjustments
  fyp_env_panel.xlsx           Thesis (FYP): environmental panel (PM2.5, wind speed, precipitation, SO2)
  fyp_econ_panel.xlsx          Thesis (FYP): economic panel
  env_raw.xlsx                 Raw environmental variables (SO2 raw / linearly filled, PM2.5, wind speed, precipitation)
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
