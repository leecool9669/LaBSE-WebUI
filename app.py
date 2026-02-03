# -*- coding: utf-8 -*-
"""LaBSE 句向量与相似度 WebUI 演示（不加载真实模型权重）。"""
from __future__ import annotations

import gradio as gr


def fake_load_model():
    """模拟加载模型，实际不下载权重，仅用于界面演示。"""
    return "模型状态：LaBSE 已就绪（演示模式，未加载真实权重）"


def fake_encode(sentence: str) -> str:
    """模拟单句编码，返回向量维度说明与占位描述。"""
    if not (sentence or "").strip():
        return "请输入待编码的句子（支持多语言）。"
    return (
        "[演示] 已对输入句子进行编码（未加载真实模型）。\n"
        "输出为 768 维 L2 归一化向量。加载真实 LaBSE 后，将在此显示向量预览或前若干维数值。"
    )


def fake_similarity(sent1: str, sent2: str) -> str:
    """模拟双句相似度，返回占位说明。"""
    if not (sent1 or "").strip() or not (sent2 or "").strip():
        return "请分别输入两个句子以计算语义相似度。"
    return (
        "[演示] 已计算两句话的语义相似度（未加载真实模型）。\n"
        "相似度示例（占位）：0.87。加载真实 LaBSE 后，将在此显示基于 768 维向量的余弦相似度。"
    )


def build_ui():
    with gr.Blocks(title="LaBSE 句向量 WebUI") as demo:
        gr.Markdown("## LaBSE 语言无关句向量 · WebUI 演示")
        gr.Markdown(
            "本界面以交互方式展示 LaBSE（Language-agnostic BERT Sentence Embedding）的典型使用流程，"
            "包括模型加载状态、单句编码与双句相似度结果展示。"
        )

        with gr.Row():
            load_btn = gr.Button("加载模型（演示）", variant="primary")
            status_box = gr.Textbox(label="模型状态", value="尚未加载", interactive=False)
        load_btn.click(fn=fake_load_model, outputs=status_box)

        with gr.Tabs():
            with gr.Tab("句向量编码"):
                gr.Markdown("在下方输入一句或若干句文本，模型将输出 768 维句向量（演示模式下仅显示说明）。")
                inp_encode = gr.Textbox(
                    label="输入句子",
                    placeholder="例如：Hello world 或 你好世界",
                    lines=3,
                )
                out_encode = gr.Textbox(label="编码结果说明", lines=6, interactive=False)
                run_encode = gr.Button("执行编码（演示）")
                run_encode.click(fn=fake_encode, inputs=inp_encode, outputs=out_encode)

            with gr.Tab("双句相似度"):
                gr.Markdown("输入两个句子，计算语义相似度（演示模式下为占位结果）。")
                inp_sent1 = gr.Textbox(label="句子 1", placeholder="第一句", lines=2)
                inp_sent2 = gr.Textbox(label="句子 2", placeholder="第二句", lines=2)
                out_sim = gr.Textbox(label="相似度结果说明", lines=4, interactive=False)
                run_sim = gr.Button("计算相似度（演示）")
                run_sim.click(
                    fn=fake_similarity,
                    inputs=[inp_sent1, inp_sent2],
                    outputs=out_sim,
                )

        gr.Markdown(
            "---\n*说明：当前为轻量级演示界面，未实际下载与加载 LaBSE 模型参数。*"
        )

    return demo


def main():
    app = build_ui()
    app.launch(server_name="127.0.0.1", server_port=29600, share=False)


if __name__ == "__main__":
    main()
