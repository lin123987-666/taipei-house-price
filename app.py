# -*- coding: utf-8 -*-
"""
實價登錄房價預測 + 模型詮釋（空大「活用數據分析的應用實務」作業二）

這支程式會在 Hugging Face Space 啟動時：
  1. 讀取 data.csv（我們在 Colab 清理好的實價登錄資料）與 config.json（我們的設定與發現）
  2. 訓練一個隨機森林（Random Forest）模型來預測「每坪單價」
  3. 提供三種詮釋：排列重要性、部分依賴圖（整體性），LIME（區域性）

同學不需要修改這個檔案。
"""
import json

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from lime.lime_tabular import LimeTabularExplainer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------- 1. 讀資料
with open("config.json", encoding="utf-8") as f:
    CFG = json.load(f)
df = pd.read_csv("data.csv")

TARGET = "單價"                       # 單位：萬元／坪
CAT_COLS = ["行政區", "建物型態"]      # 類別型特徵
YESNO_COLS = ["電梯", "管理組織", "車位"]  # 0 = 無、1 = 有
NUM_COLS = ["建坪", "屋齡", "樓層", "總樓層", "房數", "衛數"]
FEATURES = CAT_COLS + NUM_COLS + YESNO_COLS
UNITS = {"建坪": "坪", "屋齡": "年", "樓層": "樓", "總樓層": "層", "房數": "房", "衛數": "衛"}

# 類別文字 → 數字代碼（模型只看得懂數字）
CATS = {c: sorted(df[c].astype(str).unique()) for c in CAT_COLS}
X = df[FEATURES].copy()
for c in CAT_COLS:
    X[c] = X[c].astype(str).map({name: i for i, name in enumerate(CATS[c])})
X = X.astype(float)
y = df[TARGET].astype(float)

# ---------------------------------------------------------------- 2. 訓練模型
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
pred_test = model.predict(X_test)
R2 = r2_score(y_test, pred_test)
MAE = mean_absolute_error(y_test, pred_test)

# ---------------------------------------------------------------- 3. 整體性詮釋
BLUE, ORANGE, GREY = "#2563EB", "#EA580C", "#94A3B8"
LAYOUT = dict(template="plotly_white", margin=dict(l=10, r=20, t=60, b=40), font=dict(size=14))


def fig_importance():
    """排列重要性：把某一欄打亂後，模型的誤差增加多少（課本 5.2）"""
    r = permutation_importance(
        model, X_test, y_test, n_repeats=5, random_state=42,
        scoring="neg_mean_absolute_error", n_jobs=-1,
    )
    s = pd.Series(r.importances_mean, index=FEATURES).sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=BLUE,
                           hovertemplate="%{y}：打亂後平均誤差增加 %{x:.2f} 萬元／坪<extra></extra>"))
    fig.update_layout(title="排列重要性：哪些欄位對預測最重要？", height=440,
                      xaxis_title="把這一欄打亂後，平均誤差增加多少（萬元／坪）", **LAYOUT)
    return fig


def fig_pdp(feature):
    """部分依賴圖：其他條件不變，只改這一欄，平均預測單價怎麼變（課本 5.3）"""
    idx = FEATURES.index(feature)
    is_cat = feature in CAT_COLS or feature in YESNO_COLS
    kw = dict(categorical_features=[idx]) if is_cat else dict(grid_resolution=40)
    sample = X_train.sample(min(600, len(X_train)), random_state=42)
    pd_res = partial_dependence(model, sample, [idx], kind="average", **kw)
    xs, ys = pd_res["grid_values"][0], pd_res["average"][0]
    if feature in CAT_COLS:
        labels = [CATS[feature][int(v)] for v in xs]
        order = np.argsort(ys)
        fig = go.Figure(go.Bar(x=[ys[i] for i in order], y=[labels[i] for i in order],
                               orientation="h", marker_color=BLUE))
        fig.update_layout(xaxis_title="平均預測單價（萬元／坪）", height=max(380, 30 * len(labels)))
    elif feature in YESNO_COLS:
        fig = go.Figure(go.Bar(x=["無" if v == 0 else "有" for v in xs], y=ys, marker_color=BLUE, width=0.4))
        fig.update_layout(yaxis_title="平均預測單價（萬元／坪）", height=380)
        fig.update_yaxes(rangemode="tozero")
    else:
        fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines+markers", line=dict(color=BLUE, width=3)))
        fig.update_layout(xaxis_title=f"{feature}（{UNITS[feature]}）",
                          yaxis_title="平均預測單價（萬元／坪）", height=380)
    fig.update_layout(title=f"部分依賴圖：只改變「{feature}」，預測單價怎麼變？", **LAYOUT)
    return fig


# ---------------------------------------------------------------- 4. 區域性詮釋（LIME）
cat_idx = [FEATURES.index(c) for c in CAT_COLS + YESNO_COLS]
cat_names = {FEATURES.index(c): CATS[c] for c in CAT_COLS}
cat_names.update({FEATURES.index(c): ["無", "有"] for c in YESNO_COLS})
explainer = LimeTabularExplainer(
    X_train.values, mode="regression", feature_names=FEATURES,
    categorical_features=cat_idx, categorical_names=cat_names,
    discretize_continuous=True, random_state=42,
)


def money(wan):
    """金額一律用「萬／億」表示"""
    return f"{wan / 10000:.2f} 億元" if wan >= 10000 else f"{wan:,.0f} 萬元"


def predict(district, btype, area, age, floor, total_floor, rooms, baths, elevator, mgmt, parking):
    row = np.array([
        CATS["行政區"].index(district), CATS["建物型態"].index(btype),
        area, age, floor, total_floor, rooms, baths,
        float(elevator == "有"), float(mgmt == "有"), float(parking == "有"),
    ], dtype=float)
    unit = float(model.predict(pd.DataFrame([row], columns=FEATURES))[0])
    predict_fn = lambda a: model.predict(pd.DataFrame(a, columns=FEATURES))
    exp = explainer.explain_instance(row, predict_fn, num_features=len(FEATURES), num_samples=1500)
    items = exp.as_list()[::-1]  # 影響最大的排在最上面
    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    fig = go.Figure(go.Bar(
        x=vals, y=labels, orientation="h",
        marker_color=[ORANGE if v > 0 else GREY for v in vals],
        hovertemplate="%{y}：%{x:+.1f} 萬元／坪<extra></extra>",
    ))
    fig.update_layout(title="LIME：這一間房子，每個條件把單價往上推還是往下拉？",
                      xaxis_title="對預測單價的影響（萬元／坪）　橘色＝往上推　灰色＝往下拉",
                      height=460, **LAYOUT)
    up = max(items, key=lambda kv: kv[1])
    down = min(items, key=lambda kv: kv[1])
    text = (
        f"### 預測單價約 **{unit:.1f} 萬元／坪**，總價約 **{money(unit * area)}**\n\n"
        f"模型在測試資料上平均會差 ±{MAE:.1f} 萬元／坪，所以合理範圍大約是 "
        f"{max(unit - MAE, 0):.1f}～{unit + MAE:.1f} 萬元／坪。\n\n"
        f"- 最往上推的條件：**{up[0]}**（{up[1]:+.1f} 萬元／坪）\n"
        f"- 最往下拉的條件：**{down[0]}**（{down[1]:+.1f} 萬元／坪）"
    )
    return text, fig


# ---------------------------------------------------------------- 5. 介面
med = df[NUM_COLS].median()
mx = df[NUM_COLS].max()
top_district = df["行政區"].value_counts().index[0]
top_type = df["建物型態"].value_counts().index[0]
findings = [t for t in CFG.get("findings", []) if str(t).strip()]

with gr.Blocks(title=CFG["title"]) as demo:
    gr.Markdown(
        f"# {CFG['title']}\n"
        f"作者：{CFG['author']}　｜　資料：內政部不動產交易實價登錄（{CFG['city']}，{'、'.join(CFG['seasons'])}，"
        f"清理後 {len(df):,} 筆）\n\n"
        f"> 這是課堂作業的教學示範，**不是估價服務**，請勿作為買賣房屋的依據。"
    )
    with gr.Tab("① 試算一間房子（區域性詮釋）"):
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("#### 位置與類型")
                i_dist = gr.Dropdown(CATS["行政區"], value=top_district, label="行政區")
                i_type = gr.Dropdown(CATS["建物型態"], value=top_type, label="建物型態")
                gr.Markdown("#### 大小與屋況")
                i_area = gr.Slider(5, int(mx["建坪"]) + 1, value=round(float(med["建坪"])), step=1, label="建坪（坪）")
                i_age = gr.Slider(0, int(mx["屋齡"]) + 1, value=round(float(med["屋齡"])), step=1, label="屋齡（年）")
                with gr.Row():
                    i_floor = gr.Slider(1, int(mx["總樓層"]), value=int(med["樓層"]), step=1, label="所在樓層")
                    i_total = gr.Slider(1, int(mx["總樓層"]), value=int(med["總樓層"]), step=1, label="總樓層數")
                with gr.Row():
                    i_rooms = gr.Slider(0, 6, value=int(med["房數"]), step=1, label="房數")
                    i_baths = gr.Slider(0, 4, value=int(med["衛數"]), step=1, label="衛浴數")
                gr.Markdown("#### 設施")
                with gr.Row():
                    i_elev = gr.Radio(["有", "無"], value="有", label="電梯")
                    i_mgmt = gr.Radio(["有", "無"], value="有", label="管理組織")
                    i_park = gr.Radio(["有", "無"], value="無", label="車位")
                btn = gr.Button("預測並解釋", variant="primary")
            with gr.Column(scale=2):
                o_text = gr.Markdown("按下左下方「預測並解釋」，這裡會出現預測結果。")
                o_fig = gr.Plot(label="LIME 區域性詮釋")
        inputs = [i_dist, i_type, i_area, i_age, i_floor, i_total, i_rooms, i_baths, i_elev, i_mgmt, i_park]
        btn.click(predict, inputs, [o_text, o_fig])

    with gr.Tab("② 模型整體怎麼想（整體性詮釋）"):
        gr.Markdown(
            f"模型：隨機森林（Random Forest）。在沒看過的測試資料上，R² = **{R2:.2f}**"
            f"（1 代表完全猜中），平均誤差 **±{MAE:.1f} 萬元／坪**。"
        )
        gr.Plot(value=fig_importance(), label="排列重要性")
        pdp_feature = gr.Dropdown(FEATURES, value="屋齡", label="選一個欄位，看它怎麼影響預測單價")
        pdp_plot = gr.Plot(value=fig_pdp("屋齡"), label="部分依賴圖")
        pdp_feature.change(fig_pdp, pdp_feature, pdp_plot)

    with gr.Tab("③ 我的發現"):
        gr.Markdown(
            "### 我從模型看到的三件事\n\n"
            + "\n\n".join(f"**{i}.** {t}" for i, t in enumerate(findings, 1))
            + "\n\n### 我對這個模型的保留\n\n" + str(CFG.get("caveat", ""))
        )

    with gr.Tab("④ 資料與限制"):
        gr.Markdown(
            "### 資料來源\n"
            "內政部不動產交易實價查詢服務網「不動產買賣」批次資料，依政府資料開放授權條款－第 1 版公開。"
            "原始資料網址：https://plvr.land.moi.gov.tw/DownloadOpenData\n\n"
            "### 我們怎麼整理資料\n"
            "只保留住家用的公寓、華廈、住宅大樓與透天厝；排除親友等特殊關係交易、只賣車位或土地的交易；"
            "去掉單價與坪數最極端的各 1%。門牌沒有放進這個網站。\n\n"
            "### 使用上的限制\n"
            "- 模型只看得到表格裡的欄位，看不到裝潢、採光、學區、離捷運多遠。\n"
            "- 含車位的交易，單價會被車位面積拉低，這裡沒有另外拆算。\n"
            "- 詮釋圖說明的是「模型怎麼想」，不代表真實世界的因果關係。\n"
            "- 本頁為空中大學「活用數據分析的應用實務」課堂作業成果。"
        )

if __name__ == "__main__":
    # Render 會透過 PORT 環境變數指定服務連接埠。
    # 本機執行時若沒有 PORT，則使用 7860。
    import os

    port = int(os.environ.get("PORT", "7860"))
    demo.launch(server_name="0.0.0.0", server_port=port)
