# 台灣實價登錄房價預測與模型詮釋

本專案使用 Gradio、Pandas、Scikit-learn、Plotly 與 LIME，提供房價預測及模型解釋介面。

## 必要檔案

請將原本專案中的以下兩個資料檔，放在 `app.py` 同一層資料夾：

- `data.csv`
- `config.json`

部署時資料夾應包含：

- `app.py`
- `requirements.txt`
- `data.csv`
- `config.json`

## Render 部署設定

建立 Render 的 Web Service，連接 GitHub Repository，設定：

- Runtime：Python
- Build Command：`pip install -r requirements.txt`
- Start Command：`python app.py`
- Instance Type：Free

程式會自動讀取 Render 提供的 `PORT` 環境變數，並監聽 `0.0.0.0`。

## 注意

Render 免費服務有資源、記憶體及休眠限制。若資料量或模型訓練超過免費執行個體的資源，部署可能失敗；需以實際部署結果確認。
