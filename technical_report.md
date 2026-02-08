# MMLU Benchmark Pipeline 技術開發報告
**專案名稱**: MMLU Benchmark Pipeline (Electronics Manufacturing Edition)  
**開發日期**: 2026-02-04  
**報告撰寫人**: Jason Tsai

---

## 1. 專案概述 (Project Overview)
本專案的目標是構建一個自動化且針對特定垂直領域 (Vertical Domain) 的 MMLU Benchmark Pipeline。主要用於評估 **小型語言模型 (SLM)** 在 **電子製造業 (Electronics Manufacturing)** 的應用潛力。

### 1.1 為什麼選擇 SLM？ (Strategic Rationale)
本專案專注於評估 2B~8B 參數級別的 **小型語言模型 (SLM)**，而非超大型模型，主要是基於以下兩大現場需求：

1.  **邊緣運算與離線能力 (Edge Computing & Offline Capability)**:
    *   高科技廠房為確保資安，內網與外網常實體隔離。
    *   依賴 API 的雲端模型在斷網時會癱瘓，而 SLM 則可完全「離線部署」，確保 24/7 運作的高可靠度。

2.  **硬體成本與部署彈性 (Cost-Efficiency)**:
    *   工廠站點眾多，大規模部署像是 H100 的 GPU 成本過高。
    *   量化後的 SLM 可運行於消費級顯卡 (如 RTX 4060) 或工控機 CPU，實現「分散式部署」，大幅降低基礎建設門檻。

### 1.2 核心技術目標
1.  **自動化資料處理**: 直接整合 Hugging Face Datasets。
2.  **彈性客製化評估領域**: 使用者可透過指定 Subsets 來評估模型在特定某些領域的能力，預設是鎖定與電子製造高度相關的學科。

---

## 2. 系統架構 (System Architecture)
本系統採用模組化設計，主要由四個核心組件構成，並通過 `mmlu_pipeline.py` 進行整合。

### 2.1 模組設計
*   **DataIngestion**: 
    *   負責與 Hugging Face Hub 交互。
    *   實作錯誤處理機制 (Retry/Fallback)，確保單一子集下載失敗不影響整體測試。
*   **TemplateManager**: 
    *   管理 MMLU 的 Prompt 格式。
    *   支援動態 k-shot 範例加載 (從 dev split 讀取)。
*   **InferenceEngine**: 
    *   **模型加載**: 支援 `trust_remote_code=True`，相容 Phi-3, Qwen 等現代模型。
    *   **Logit-based Scoring**: 捨崇傳統的文字解析 (Regex)，直接比較 A/B/C/D Token 的 Log Probabilities，大幅提升評分精確度。
    *   **Batch Inference**: 實作動態批次推理，顯著提升 GPU/MPS 的吞吐量。
    *   **Hardware Aware**: 自動偵測硬體規格 (如 Apple MPS 具體晶片型號、VRAM 大小)。
*   **Evaluator**: 
    *   計算核心指標 (Core Accuracy, Efficiency)。
    *   **Format Consistency**: 檢查模型全詞表輸出的 Top-1 是否為合法選項，做為指令遵循能力的代理指標。
    *   生成自動化報告 (CSV, Log, PNG)。

---

## 3. 開發過程 (Development Process)

### 3.1 第一階段：原型開發與核心功能 (Phase 1)
*   建立了基礎的 `mmlu_pipeline.py`，實現了單一 subject 的加載與評估。
*   選擇了 `gpt2` 作為輕量級測試模型，確保 Pipeline 邏輯正確。

### 3.2 第二階段：重構與效率優化 (Phase 2)
*   **Batch Inference**: 引入 Batch Processing 機制，解決了逐題推理速度過慢的問題。
*   **Robustness**: 針對網路連線不穩加入 Exception Handling。
*   **Logging System**: 建立了雙軌日誌系統 (Console + File)，確保所有執行細節都被保存。

### 3.3 第三階段：產業客製化與新指標 (Phase 3)
*   **Domain Adaptation**: 將預設測試集鎖定為：
    *   `electrical_engineering` (電子工程)
    *   `college_computer_science` (軟硬整合)
    *   `college_physics` (物理基礎)
    *   `college_chemistry` (半導體製程)
    *   `management` (工廠管理)
*   **全面的評估指標 (Comprehensive Metrics)**: 確立了本專案最終的四大評估指標：
    *   **Core Accuracy**: 核心知識準確率，反映專業領域的理解程度。
    *   **Efficiency**: 推理效率 (samples/sec)，這對於邊緣設備的部署至關重要。
    *   **Format Consistency**: 檢測模型是否遵守指令輸出標準格式 (A/B/C/D)，反映其指令遵循能力。
    *   **Positional Bias**: 檢測模型是否存在特定選項的猜題傾向 (如全部猜 C)。

---

## 4. 測試策略 (Testing Strategy)

### 4.1 單元測試 (Unit Tests)
針對 `TemplateManager` 撰寫了詳細的測試案例：
*   驗證 Zero-shot 與 Few-shot 的 Prompt 拼接是否正確。
*   確認 Answer 欄位是否包含正確選項。

### 4.2 模擬測試 (Mock Testing)
為了解決在沒有 GPU 環境下測試評分邏輯的問題，我們實作了 `MockEngine`：
*   **MockEngine**: 一個不載入真實權重、固定/隨機輸出 Logit 的替身類別。
*   **Evaluator Logic Test**: 透過 Mock Engine 驗證 Evaluator 能否正確記錄錯誤樣本 (Error Analysis) 與計算準確率。

### 4.3 整合測試 (Integration Tests)
*   實際執行完整 Pipeline (使用 `uv run python mmlu_pipeline.py`)。
*   驗證輸出檔案 (`benchmark.log`, `bar_chart.png`, `error_analysis.csv`) 的完整性。

---

## 5. 成果展示 (Results)

### 5.1 執行報告範例 (Execution Results Summary)
以下列出本 Pipeline 在 Apple M4 (16GB) 硬體環境下，針對四款不同 SLM 的實際評測結果：

#### 1. Qwen/Qwen3-4B-Instruct
```text
=== MMLU Benchmark Report: Qwen/Qwen3-4B-Instruct-2507 ===
Hardware         : Apple M4 (16 GB Unified Memory)
Core Accuracy    : 42.69%
Efficiency       : 0.11 samples/sec
Format Consistency: 34.91%
Positional Bias  : A=53.5%, B=10.0%, C=14.9%, D=21.6%
=============================================
```

#### 2. google/gemma-3-4b-it (Instruction Tuned)
> **Note**: Even the IT version failed to follow the format (0% Consistency) in this specific pipeline setup, exhibiting extreme Positional Bias (All A). This highlights the importance of matching Prompt Templates.
```text
=== MMLU Benchmark Report: google/gemma-3-4b-it ===
Hardware         : Apple M4 (16 GB Unified Memory)
Core Accuracy    : 21.84%
Efficiency       : 0.19 samples/sec
Format Consistency: 0.00%
Positional Bias  : A=100.0%, B=0.0%, C=0.0%, D=0.0%
=============================================
```

#### 3. meta-llama/Llama-3.2-3B-Instruct
```text
=== MMLU Benchmark Report: meta-llama/Llama-3.2-3B-Instruct ===
Hardware         : Apple M4 (16 GB Unified Memory)
Core Accuracy    : 41.57%
Efficiency       : 0.12 samples/sec
Format Consistency: 30.36%
Positional Bias  : A=33.6%, B=24.0%, C=12.9%, D=29.5%
=============================================
```

#### 4. Qwen/Qwen2.5-1.5B-Instruct
```text
=== MMLU Benchmark Report: Qwen/Qwen2.5-1.5B-Instruct ===
Hardware         : Apple M4 (16 GB Unified Memory)
Core Accuracy    : 31.80%
Efficiency       : 1.05 samples/sec
Format Consistency: 29.64%
Positional Bias  : A=50.0%, B=31.8%, C=9.6%, D=8.5%
=============================================
```

### 5.2 視覺化產出
系統會自動生成各學科能力的**橫向長條圖 (Horizontal Bar Chart)**，並依據 STEM/Social Sciences 等領域進行顏色區分，讓決策者能一目了然模型的強項與弱項。

### 5.3 綜合結論 (Comparative Analysis)
本次評測顯示，**Qwen3-4B** 與 **Llama-3.2-3B** 在準確度上表現最佳 (~42%)，適合用於對專業知識要求較高的場景；而 **Qwen2.5-1.5B** 則在推理速度上具有絕對優勢 (1.05 samples/sec)，是資源受限或即時應用 (Real-time) 的首選。

值得注意的是，測試中發現部分模型 (如 Gemma-3-it) 對 Prompt 格式極度敏感。建議實際部署時，除了考量準確率外，應優先考慮 **指令遵循能力 (Format Consistency)** 較佳的模型 (如 Qwen/Llama 系列)，以降低 Prompt Engineering 維護成本並確保產線自動化的穩定性。

---

## 6. AI 工具的應用 (Use of AI Tools)
本專案在開發過程中使用了以下 AI 工具協助，具體應用場景如下：

### 6.1 自動化評估流程核心開發建議
*   **Pipeline 架構建議**: 確認測試目標後透過詢問 Gemini，請他建議合適的 MMLU Benchmark Pipeline 架構。

### 6.2 程式碼撰寫、審查與重構 (Code Review & Refactoring)

*   **程式碼撰寫 (Code Generation)**: 
    *   由 Antigravity 自動生成了專案核心代碼 `mmlu_pipeline.py`，完整涵蓋了資料加載 (DataIngestion)、提示詞管理 (TemplateManager) 與推論引擎 (InferenceEngine) 等模組。
    *   協助實作了關鍵功能，包括處理 Hugging Face Gated Models 的認證邏輯、多子集 (Subsets) 的自動下載機制，以及針對電子製造業場景的客製化設定。
*   **效能優化與重構 (Refactoring)**:
    *   Antigravity 識別出逐題推理的效能瓶頸，並主動建議實作 **Batch Inference (批次推理)** 機制，來提升了在邊緣設備上的推論速度。
    *   協助引入 `trust_remote_code=True` 參數以支援現代化模型 (如 Phi-3, Qwen)，並加入了強健的錯誤處理 (Error Handling) 機制。
*   **自動化審查 (Automated Review)**: 
    *   使用 Antigravity 的 `code-review` skill，針對程式碼的正確性、邊界條件、風格與效能進行全面檢查，確保符合 PEP 8 標準與最佳實踐。
*   **修改紀錄**: 最終生成 `review_log.md` 紀錄完整的審查結果與修正建議。

### 6.3 單元測試實作 (Unit Test Implementation)
*   **測試案例生成**: Antigravity 自動生成了 `tests/test_pipeline.py`，涵蓋了：
    *   **Prompt Manager**: Zero-shot 與 Few-shot 格式化邏輯驗證。
    *   **Data Ingestion**: 異常處理 (Exception Handling) 測試。
    *   **Batch Inference**: 邊界條件 (Edge Cases) 與不完整 Batch 處理驗證。
    *   **Hardware Detection**: 針對 CUDA/MPS/CPU 不同環境的 Mock 模擬測試。
*   **Mock 模擬測試**: 針對難以在一般環境測試的 GPU 推理部分，Antigravity 設計了 `MockEngine` 類別，在不加載真實龐大模型的情況下，成功驗證了 `Evaluator` 的評分與錯誤記錄邏輯。

### 6.4 文檔與日誌生成 (Summaries & Logs)
*   **自動化文檔**: 專案中的 `README.md` (使用說明)、`walkthrough.md` (開發導覽) 以及本份 `technical_report.md` 皆由 Antigravity 根據專案程式碼與開發歷程自動彙整撰寫。
*   **日誌系統**: Antigravity 協助設計了雙軌日誌系統 (`benchmark.log` + Console)，確保所有實驗數據與硬體規格可被完整追溯。

---

## 7. 總結 (Conclusion)
本專案成功交付了一個**工業級的 Benchmark Pipeline**。相較於傳統的通用測試腳本，本系統具備了針對電子製造業的領域適應性 (Domain Adaptation)，並提供了完整的運維指標 (硬體、效率、合規率)。程式碼經過 AI 輔助的嚴格 Code Review 與完整測試覆蓋，具備極高的穩定性與可維護性。
