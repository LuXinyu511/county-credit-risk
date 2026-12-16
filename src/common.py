"""Shared settings: short variable names, data loading and plot style."""
import os
import pandas as pd, numpy as np
os.makedirs("out", exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Chinese fonts: try common Mac / Windows / Linux fonts in turn
for f in font_manager.findSystemFonts():
    if "NotoSansCJK-Regular" in f:
        font_manager.fontManager.addfont(f)
_have = {x.name for x in font_manager.fontManager.ttflist}
for _f in ["PingFang SC", "Heiti SC", "Arial Unicode MS", "Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
    if _f in _have:
        plt.rcParams["font.family"] = _f
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

# Core variables used in the project: short name -> original column name
KEY = {
    "gdp": "地区生产总值(万元)",
    "gdp1": "第一产业增加值(万元)",
    "gdp2": "第二产业增加值(万元)",
    "gdp3": "第三产业增加值(万元)",
    "ind": "工业增加值(万元)",
    "pgdp": "人均地区生产总值(元/人)",
    "pop": "年末总人口(万人)",
    "pop_hukou": "户籍人口数(万人)",
    "pop_rural": "乡村人口(万人)",
    "hh": "年末总户数(户)",
    "hh_rural": "乡村户数(户)",
    "rev": "地方财政一般预算收入(万元)",
    "tax": "各项税收(万元)",
    "exp": "地方财政一般预算支出(万元)",
    "dep": "城乡居民储蓄存款余额(万元)",
    "loan": "年末金融机构各项贷款余额(万元)",
    "firms": "规模以上工业企业数(个)",
    "ind_out": "规模以上工业总产值(万元)",
    "fai": "城镇固定资产投资完成额(万元)",
    "retail": "社会消费品零售总额(万元)",
    "inc_urban": "城镇居民人均可支配收入(元)",
    "inc_rural": "农村居民人均可支配收入(元)",
    "wage": "城镇单位在岗职工平均工资(元)",
    "emp": "年末单位从业人员(人)",
    "emp_urban": "城镇单位在岗职工人数(人)",
    "students": "普通小学在校生数(人)",
    "beds": "医院、卫生院床位数(床)",
    "grain": "粮食总产量(吨)",
    "elec": "全社会用电量(万千瓦时)",
}
LABEL = {k: v.split("(")[0] for k, v in KEY.items()}
LABEL.update({"rev": "财政收入", "exp": "财政支出", "dep": "储蓄存款", "loan": "贷款余额",
              "firms": "规上企业数", "ind_out": "规上工业产值", "fai": "城镇固投",
              "retail": "社零总额", "pop": "常住人口", "pop_hukou": "户籍人口",
              "inc_urban": "城镇收入", "inc_rural": "农村收入", "wage": "职工工资",
              "emp": "单位从业人员", "emp_urban": "在岗职工", "students": "小学在校生",
              "beds": "床位数", "grain": "粮食产量", "elec": "用电量", "gdp": "GDP",
              "gdp1": "一产", "gdp2": "二产", "gdp3": "三产", "ind": "工业增加值",
              "pgdp": "人均GDP", "pop_rural": "乡村人口", "hh": "总户数", "hh_rural": "乡村户数",
              "tax": "税收"})

ID = {"年份": "year", "省份": "prov", "城市": "city", "区县": "county", "区县代码": "code",
      "所属地域": "region"}


def load_county(kind="raw", corrections=True):
    """Read the county database (raw = original / lin = linearly interpolated), drop the footer row and empty columns, and standardize column names.
    If corrections=True, apply the manual corrections in data/manual_corrections.csv, verified against official sources (empty value = blank the cell)."""
    d = pd.read_pickle(f"data/county_{kind}.pkl")
    d = d[d["地区等级"] == "县级"].drop(columns=[c for c in d.columns if str(c).startswith("Unnamed")])
    d = d.rename(columns={**ID, **{v: k for k, v in KEY.items()}})
    d["code"] = d["code"].astype(int)
    d["year"] = d["year"].astype(int)
    if corrections:
        import os
        if os.path.exists("data/manual_corrections.csv"):
            for r in pd.read_csv("data/manual_corrections.csv").itertuples():
                m = (d.code == r.code) & (d.year == r.year)
                d.loc[m, r.var] = r.value if pd.notna(r.value) else np.nan
    return d.sort_values(["code", "year"]).reset_index(drop=True)


C = dict(blue="#2a78d6", orange="#eb6834", grey="#b5b4ae", dark="#0b0b0b", ink2="#52514e", aqua="#1baf7a")
SEQ = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
from matplotlib.colors import LinearSegmentedColormap
CMAP = LinearSegmentedColormap.from_list("seqblue", SEQ)
SEQ_O = ["#fcfcfb", "#fbd9c9", "#f6ac8a", "#eb6834", "#b8461c", "#7a2a0d"]
CMAP_O = LinearSegmentedColormap.from_list("seqorange", SEQ_O)
plt.rcParams["axes.edgecolor"] = "#b5b4ae"
plt.rcParams["axes.labelcolor"] = "#52514e"
plt.rcParams["xtick.color"] = "#52514e"
plt.rcParams["ytick.color"] = "#52514e"
plt.rcParams["text.color"] = "#0b0b0b"
