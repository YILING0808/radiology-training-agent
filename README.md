# 放射科新人智慧訓練 Agent（Streamlit）

從 Colab 整合版改寫為 Streamlit 操作介面的教育原型。

## 功能
- SOP 智慧問答：使用者自行上傳 ACR／ESUR 等合法取得的 PDF，建立 Embedding 索引，查詢並顯示原文段落與 PDF 檢視器頁碼。
- 臨床模擬：提供三個虛構 CT／病人安全案例；Gemini 判斷新人回覆，Python 更新獨立 Session；病人台詞由程式固定提供，並非完全開放的生成式對話。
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
- 目前有三個虛構臨床案例；評分依行為是否提及，不是操作能力認證。
- 免費部署有 RAM、計算與 API 額度限制。

## 三案例擴充版（2026-12）
- `cases.json` 包含 CT001：顯影劑既往不良反應史；CT002：疑似顯影劑外滲；CT003：身分核對不符。
- 網頁的「互動式臨床情境模擬」加入案例下拉選單。切換案例會建立全新 Session，各案例使用自己的評分項目。
- 病人對話採固定情境資料與受控揭露；Gemini 僅辨識新人輸入的行為意圖。它不是每句都由 LLM 自由生成的虛擬病人。
- **請勿將案例評分視為臨床能力認證。** 所有自訂權重與安全規則均需專業審核。CT003 身分核對案例需要新增病人識別的權威指引或經授權的院內 SOP；ACR/ESUR 顯影劑文件不能直接作為身分識別規範。
- 既有三案例版本運作中；本次僅補充 `AGENTS.md` 與案例維護說明，不修改程式功能。


## 案例更新與 AI 協助維護（不需要新增網頁功能）

專案新增 `AGENTS.md`，作為 AI 程式助手讀取本專案時的工作規則；`README.md` 是人類使用者的操作指引。**`AGENTS.md` 本身不會執行程式，也不會讓網站自動出題。**

### 想修改既有案例

1. 備份原本 `cases.json`，在 GitHub 開啟該檔案，點選編輯。
2. 找到 `CT001`、`CT002` 或 `CT003`，按需要修改 `title`、`intro`、`details`、`rubric`、回覆台詞及 `source_note`。
3. 不要隨意變更 `rubric` 的行為 key；若要變更，需要檢查 `core.py` 中 `run_simulation()` 內的 `mapping`。每個案例的 `rubric` 權重目前合計應為 100 分。
4. 按 `Commit changes`，讓 Streamlit Cloud 重新部署，然後重新開始案例測試。

### 想新增第四個案例

1. 先依 `AGENTS.md` 草擬教學目標、虛構病人台詞、可揭露資訊、評分項目與來源，經人工審核後再編輯。
2. 在 `cases.json` 根物件加入新的唯一鍵（例如 `CT004`），包含與現有案例相同的必要欄位，並確認 `id` 也為 `CT004`。
3. **重要：** 新案例的病史揭露觸發必須同步檢查 `core.py` 內 `run_simulation()` 的 `mapping` 字典；新增對照後才可讓特定回答揭露對應的 `details`。單純新增 JSON 可能只出現選單而無法按預期互動。
4. 確認 JSON 語法、欄位完整、配分合計 100、揭露欄位吻合；至少測試完整回答、不完整回答、不安全回答及切換 Session。
5. 上傳更新後的 `cases.json`（必要時連同 `core.py`），提交 GitHub，並驗證 Streamlit Cloud 部署成功。

### 簡單的 JSON 檢查指令

在專案根目錄執行：

```bash
python -m json.tool cases.json > /dev/null
```

若指令沒有報錯，表示 JSON **語法**正確；不代表案例醫學內容、評分或程式互動已驗證。

### 本次更新如何套用

若你的 GitHub 已經能正常執行三案例版，**只需新增 `AGENTS.md`、更新 `README.md` 兩個檔案**。`app.py`、`core.py`、`cases.json`、`requirements.txt` 均可保持不變；網站畫面與行為也不會因此變動。
