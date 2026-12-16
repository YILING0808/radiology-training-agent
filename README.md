# 放射科新人智慧訓練 Agent（Streamlit）

從 Colab 整合版改寫為 Streamlit 操作介面的教育原型。

## 功能
- SOP 智慧問答：使用者自行上傳 ACR／ESUR 等合法取得的 PDF，建立 Embedding 索引，查詢並顯示原文段落與 PDF 檢視器頁碼。
- 臨床模擬：虛構 CT 顯影劑既往不良反應案例；Gemini 判斷新人回覆，Python 更新獨立 Session；病人台詞由程式固定提供，並非完全開放的生成式對話。
- 學習報告：依原型評分規準計分（非臨床能力認證）。

## 執行

1. 建立 Python 3.11 環境。
2. `pip install -r requirements.txt`
3. 在本機環境變數設定 `GEMINI_API_KEY`，或在 `.streamlit/secrets.toml` 放入該鍵（勿上傳到 GitHub）。
4. `streamlit run app.py`
5. 在「SOP 智慧問答」上傳合法取得的官方 PDF 並建立索引。
6. 在「臨床情境模擬」互動，最後查看「學習報告」。

## Streamlit Community Cloud
將此資料夾內容上傳 GitHub repository，於 Streamlit Community Cloud 建立 App，主檔選 `app.py`。在 App Secrets 設定 `GEMINI_API_KEY`。不要將金鑰或未授權散布的第三方完整 PDF 放到 repository。

公開網頁初次開啟時，SOP 問答需由測試者上傳 PDF 才能建立知識庫；臨床模擬只需管理員設定 API Key。若助教無法取得 PDF，請在 Demo 影片展示 SOP 問答，並保留原始來源連結供檢查。

## 注意
- 503 時最多重試 3 次，失敗時顯示錯誤，不製造醫療答案。
- 模型檢索與引用不保證正確；醫學內容需要人工核對。
- 只有一個虛構臨床案例；評分依行為是否提及，不是操作能力認證。
- 免費部署有 RAM、計算與 API 額度限制。
