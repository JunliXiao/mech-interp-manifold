"""
src/hooks.py — 多架構 Transformer 層級解析、Forward Hook 與 Anchor Token 抽取模組

支援架構：
  - Qwen2.5 / Qwen3 / Qwen3.5 / Mistral  → model.model.layers
  - Gemma-3 多模態包裝                     → model.language_model.model.layers
                                            或 model.language_model.layers
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常數：語料錨點標記（Anchor Token）
# ---------------------------------------------------------------------------
ANCHOR_JAVA   = "\n// [END_LOGIC_BLOCK]"   # Java 8 語料結尾標記
ANCHOR_PYTHON = "\n# [END_LOGIC_BLOCK]"    # Python 3.13 語料結尾標記
DEFAULT_ANCHOR = ANCHOR_JAVA               # 預設使用 Java 錨點（也可傳入 Python）


# ---------------------------------------------------------------------------
# 1. 跨架構 Transformer 層級自動解析器
# ---------------------------------------------------------------------------

def resolve_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """
    依序探測以下屬性路徑並回傳 nn.ModuleList：
      1. model.model.layers               ← Qwen2.5 / Qwen3 / Qwen3.5 / Mistral
      2. model.language_model.model.layers ← Gemma-3 多模態外殼（標準路徑）
      3. model.language_model.layers       ← Gemma-3 多模態外殼（備用路徑）

    若皆找不到，拋出 AttributeError 並印出頂層模組結構以利除錯。
    """
    # 路徑 1：標準 CausalLM（Qwen / Mistral）
    try:
        layers = model.model.layers
        if isinstance(layers, nn.ModuleList):
            logger.debug("resolve_transformer_layers: 使用 model.model.layers（%d 層）", len(layers))
            return layers
    except AttributeError:
        pass

    # 路徑 2：Gemma-3 多模態外殼 — model.language_model.model.layers
    try:
        layers = model.language_model.model.layers
        if isinstance(layers, nn.ModuleList):
            logger.debug(
                "resolve_transformer_layers: 使用 model.language_model.model.layers（%d 層）",
                len(layers),
            )
            return layers
    except AttributeError:
        pass

    # 路徑 3：Gemma-3 備用 — model.language_model.layers
    try:
        layers = model.language_model.layers
        if isinstance(layers, nn.ModuleList):
            logger.debug(
                "resolve_transformer_layers: 使用 model.language_model.layers（%d 層）",
                len(layers),
            )
            return layers
    except AttributeError:
        pass

    # 三條路徑均失敗 → 提供可讀的除錯資訊
    top_modules = list(model._modules.keys())
    raise AttributeError(
        f"無法解析 Transformer 層級結構。\n"
        f"頂層模組：{top_modules}\n"
        f"請確認模型架構並更新 resolve_transformer_layers()。"
    )


# ---------------------------------------------------------------------------
# 2. Anchor Token 位置定位器
# ---------------------------------------------------------------------------

def find_anchor_token_position(
    tokenizer,
    input_ids: torch.Tensor,
    anchor_text: str = DEFAULT_ANCHOR,
) -> int:
    """
    在 input_ids（1D 或 2D[1, seq_len]）中尋找 anchor_text 最後一次出現的結束位置索引。

    回傳值為錨點序列**最後一個 token** 的索引（即抽取激活值的目標位置）。

    為了解決 BPE Tokenizer 的換行合併效應（例如 \\n 與前文字元合併導致子序列匹配失敗），
    搜尋時以 anchor_text.strip()（例如 "# [END_LOGIC_BLOCK]" 或 "// [END_LOGIC_BLOCK]"）
    以及 "[END_LOGIC_BLOCK]" 作為特徵子序列進行比對。

    若找不到錨點，拋出 ValueError。
    """
    # 確保 1D
    ids = input_ids.squeeze(0) if input_ids.dim() == 2 else input_ids
    seq_len = ids.size(0)

    # 候選搜尋目標（依序比對，去除開頭換行避免 BPE 合併問題）
    candidates: list[str] = [anchor_text.strip()]
    if "[END_LOGIC_BLOCK]" not in candidates:
        candidates.append("[END_LOGIC_BLOCK]")

    for target_str in candidates:
        target_ids = tokenizer.encode(target_str, add_special_tokens=False)
        if not target_ids:
            continue

        target_len = len(target_ids)
        target_tensor = torch.tensor(target_ids, dtype=ids.dtype)

        # 從後往前掃描，尋找最後一次出現
        for end_pos in range(seq_len - 1, target_len - 2, -1):
            start_pos = end_pos - target_len + 1
            if start_pos < 0:
                break
            if torch.equal(ids[start_pos : end_pos + 1], target_tensor):
                logger.debug(
                    "find_anchor_token_position: 錨點 '%s' 位於 [%d, %d]，回傳 end_pos=%d",
                    target_str, start_pos, end_pos, end_pos,
                )
                return end_pos

    raise ValueError(
        f"在 input_ids（長度={seq_len}）中找不到錨點 '{anchor_text}'。\n"
        f"嘗試過之特徵目標：{candidates}"
    )


# ---------------------------------------------------------------------------
# 3. HookManager — Forward Hook 生命週期管理（Context Manager）
# ---------------------------------------------------------------------------

class HookManager:
    """
    管理所有 Transformer 層的 Forward Hook 生命週期。

    使用 with 語法確保 Hook 一定被移除，不汙染後續推論：

        with HookManager(model, target_pos=-1) as hm:
            _ = model(...)
            activations = hm.get_layer_activations()
        # 離開 with 後 hooks 自動全部移除
    """

    def __init__(self, model: nn.Module, target_pos: int | None = None):
        self.model = model
        self.layers: nn.ModuleList = resolve_transformer_layers(model)
        self.target_pos: int | None = target_pos
        self._handles: list[torch.utils.hooks.RemovableHook] = []
        # 每次 forward pass 收集的激活值：list of [batch, d_model] 或 [batch, seq_len, d_model]
        self._layer_activations: list[torch.Tensor | None] = []

    def set_target_pos(self, target_pos: int | None) -> None:
        """動態更新 Hook 內部直接切片的 token 位置（支援單一 int 或 -1）。"""
        self.target_pos = target_pos

    def __enter__(self) -> "HookManager":
        self._register_hooks()
        return self

    def __exit__(self, *_) -> None:
        self._remove_hooks()

    # ------------------------------------------------------------------
    # 內部：Hook 註冊與移除
    # ------------------------------------------------------------------

    def _register_hooks(self) -> None:
        """對每一層 Transformer Block 掛載 Forward Hook。"""
        self._layer_activations = [None] * len(self.layers)

        for layer_idx, layer in enumerate(self.layers):
            # 閉包捕捉 layer_idx
            def _make_hook(idx: int):
                def _hook(module, input, output):
                    # HuggingFace 的 transformer block 回傳 tuple；第 0 個元素是 hidden state
                    hidden = output[0] if isinstance(output, (tuple, list)) else output
                    # 若指定 target_pos，直接在 GPU 切片後再 detach().cpu()，大幅減少記憶體搬運
                    if self.target_pos is not None:
                        sliced = hidden[:, self.target_pos, :].detach().cpu()  # [batch, d_model]
                    else:
                        sliced = hidden.detach().cpu()  # [batch, seq_len, d_model]
                    self._layer_activations[idx] = sliced
                return _hook

            handle = layer.register_forward_hook(_make_hook(layer_idx))
            self._handles.append(handle)
        logger.debug("HookManager: 已掛載 %d 個 Forward Hook。", len(self._handles))

    def _remove_hooks(self) -> None:
        """移除所有 Forward Hook。"""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        logger.debug("HookManager: 所有 Forward Hook 已移除。")

    # ------------------------------------------------------------------
    # 外部 API：取得目前快取的激活值（供 extract_residual_stream 呼叫）
    # ------------------------------------------------------------------

    def get_layer_activations(self) -> list[torch.Tensor | None]:
        """
        回傳本次 forward pass 各層激活值（shape [batch, seq_len, d_model]）的列表。
        必須在 forward pass 之後才能取到有效值。
        """
        return self._layer_activations


# ---------------------------------------------------------------------------
# 4. 主抽取函式：extract_residual_stream
# ---------------------------------------------------------------------------

def extract_residual_stream(
    model: nn.Module,
    tokenizer,
    code_samples: list[str],
    anchor_text: str = DEFAULT_ANCHOR,
    device: str = "cuda",
    batch_size: int = 8,
    max_length: int = 4096,
) -> torch.Tensor:
    """
    抽取 ``code_samples`` 中每個樣本在每一層 Transformer Block 的
    Post-MLP Residual Stream 隱藏向量（Anchor Token 位置）。

    採用 Left-padding Batching 與 Hook 內部直接切片（``hidden[:, -1, :]``），
    顯著降低 GPU→CPU 搬運量並提升吞吐量。

    Parameters
    ----------
    model        : 已載入至 device 的 HuggingFace CausalLM 模型（bfloat16）。
    tokenizer    : 對應的 HuggingFace Tokenizer。
    code_samples : N 個程式碼字串（每個字串結尾需含有或將被附加 anchor_text）。
    anchor_text  : 錨點標記，預設為 Java 語料標記；Python 語料請傳入 ANCHOR_PYTHON。
    device       : 推論裝置，預設 "cuda"。
    batch_size   : 批次大小，預設 8。
    max_length   : Tokenizer 截斷上限（token 數）。

    Returns
    -------
    torch.Tensor of shape [N, num_layers, d_model]，dtype=torch.float32（已從 bfloat16 轉換）。
    """
    if batch_size < 1:
        raise ValueError(f"batch_size 必須 >= 1，收到：{batch_size}")

    model.eval()
    num_samples = len(code_samples)
    if num_samples == 0:
        raise ValueError("code_samples 不可為空。")

    # 先解析層數，取得 num_layers（也順便驗證模型結構）
    layers = resolve_transformer_layers(model)
    num_layers = len(layers)

    # 預先統一格式化所有樣本，確保末尾必為 "\n\n" + anchor_text.lstrip()
    clean_anchor = anchor_text.lstrip()
    formatted_samples: list[str] = []
    for code in code_samples:
        code_stripped = code.rstrip()
        if code_stripped.endswith(clean_anchor):
            base_code = code_stripped[: -len(clean_anchor)].rstrip()
            formatted_samples.append(base_code + "\n\n" + clean_anchor)
        else:
            formatted_samples.append(code_stripped + "\n\n" + clean_anchor)

    # 暫存並設定 tokenizer 為 Left-padding / Left-truncation，確保所有樣本錨點位於序列最末端 (-1)
    original_padding_side = getattr(tokenizer, "padding_side", "right")
    original_truncation_side = getattr(tokenizer, "truncation_side", "right")
    original_pad_token_id = getattr(tokenizer, "pad_token_id", None)
    original_pad_token = getattr(tokenizer, "pad_token", None)

    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token

    batch_tensors: list[torch.Tensor] = []

    try:
        with HookManager(model, target_pos=-1) as hm, torch.no_grad():
            for batch_start in range(0, num_samples, batch_size):
                batch_end = min(batch_start + batch_size, num_samples)
                batch_codes = formatted_samples[batch_start:batch_end]
                logger.info("正在處理樣本 %d~%d / %d ...", batch_start + 1, batch_end, num_samples)

                enc = tokenizer(
                    batch_codes,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    add_special_tokens=True,
                )
                input_ids = enc["input_ids"].to(device)
                attention_mask = enc.get("attention_mask", None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)

                # 抽樣驗證：Left-padding 下最後一個 token 必須就是錨點的結束位置
                seq_len = input_ids.size(1)
                sample_anchor_pos = find_anchor_token_position(
                    tokenizer, input_ids[0].cpu(), anchor_text=anchor_text
                )
                if sample_anchor_pos != seq_len - 1:
                    raise ValueError(
                        f"Left-padding 錨點對齊檢查失敗：預期位置 {seq_len - 1}，實際為 {sample_anchor_pos}。"
                    )

                # Forward pass（Hook 內部已直接切片 hidden[:, -1, :] 并移至 CPU）
                _ = model(input_ids=input_ids, attention_mask=attention_mask)

                # 取出每層切片後激活值：[num_layers] 個 [B_cur, d_model]
                layer_activations = hm.get_layer_activations()
                layer_list: list[torch.Tensor] = []
                for layer_idx in range(num_layers):
                    act = layer_activations[layer_idx]
                    if act is None:
                        raise RuntimeError(
                            f"第 {layer_idx} 層的激活值為 None，Forward Hook 未正確觸發。"
                        )
                    layer_list.append(act.to(torch.float32))

                # stack → [B_cur, num_layers, d_model]
                batch_tensor = torch.stack(layer_list, dim=1)
                batch_tensors.append(batch_tensor)

                # 清空本批次的激活值快取，釋放記憶體
                hm._layer_activations = [None] * num_layers
    finally:
        tokenizer.padding_side = original_padding_side
        tokenizer.truncation_side = original_truncation_side
        if original_pad_token_id is None:
            tokenizer.pad_token_id = None
            tokenizer.pad_token = original_pad_token

    # cat all batches → [N, num_layers, d_model]
    result = torch.cat(batch_tensors, dim=0)
    logger.info(
        "extract_residual_stream 完成：shape=%s, dtype=%s",
        tuple(result.shape), result.dtype,
    )
    return result


# ---------------------------------------------------------------------------
# 5. 便利函式：自動偵測錨點類型（依副檔名）
# ---------------------------------------------------------------------------

def anchor_for_file(filepath: str | Path) -> str:
    """
    依檔案副檔名回傳對應的 anchor_text：
      .py  → ANCHOR_PYTHON（"\\n# [END_LOGIC_BLOCK]"）
      .java → ANCHOR_JAVA（"\\n// [END_LOGIC_BLOCK]"）
    """
    suffix = Path(filepath).suffix.lower()
    if suffix == ".py":
        return ANCHOR_PYTHON
    if suffix == ".java":
        return ANCHOR_JAVA
    raise ValueError(f"無法從副檔名 '{suffix}' 判斷錨點類型；請手動傳入 anchor_text。")


# ---------------------------------------------------------------------------
# 6. Smoke Test（僅在直接執行時啟用）
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from pathlib import Path

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )

    # ------------------------------------------------------------------
    # [USER CONFIG] 請依實際環境修改以下兩個路徑佔位符
    # ------------------------------------------------------------------
    HF_LOCAL_ROOT   = Path("/path/to/your/local/hf_models")  # <-- 修改為實際 HF 模型根目錄
    TARGET_MODEL    = "Qwen3-1.7B"                           # <-- 修改為目標模型資料夾名稱
    # ------------------------------------------------------------------

    MODEL_PATH = HF_LOCAL_ROOT / TARGET_MODEL

    if not MODEL_PATH.exists():
        print(
            f"[Smoke Test] 模型路徑不存在：{MODEL_PATH}\n"
            "請修改 HF_LOCAL_ROOT 與 TARGET_MODEL 後再執行。",
            file=sys.stderr,
        )
        sys.exit(1)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[Smoke Test] 載入模型：{MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH), trust_remote_code=True)
    model_inst = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to("cuda" if torch.cuda.is_available() else "cpu")
    model_inst.eval()

    # 取語料庫中任意兩個 Java 樣本進行冒煙測試
    CORPUS_DIR = Path(__file__).parent.parent / "corpus" / "parallel" / "java_8"
    java_files = sorted(CORPUS_DIR.glob("*.java"))[:2]

    if len(java_files) < 2:
        print("[Smoke Test] 找不到足夠的 Java 語料檔，請先完成 Phase 2 語料生成。", file=sys.stderr)
        sys.exit(1)

    samples: list[str] = []
    for jf in java_files:
        code = jf.read_text(encoding="utf-8")
        # 確保含有錨點（Phase 2 已附加）
        if ANCHOR_JAVA not in code:
            code += ANCHOR_JAVA
        samples.append(code)

    print(f"[Smoke Test] 使用語料：{[f.name for f in java_files]}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    result = extract_residual_stream(
        model=model_inst,
        tokenizer=tokenizer,
        code_samples=samples,
        anchor_text=ANCHOR_JAVA,
        device=dev,
    )

    N, L, D = result.shape
    print(f"[Smoke Test] 輸出 shape = [{N}, {L}, {D}]  (期望: [2, num_layers, d_model])")
    assert N == 2, f"預期 N=2，實際 N={N}"
    assert L > 0,  "num_layers 為 0，層級解析可能有誤"
    assert D > 0,  "d_model 為 0，激活值抽取可能有誤"
    print("[Smoke Test] ✅ 所有斷言通過！")
