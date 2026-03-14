"""One-time script to create the test PDF fixture."""
from pathlib import Path

import fitz

FIXTURES_DIR = Path(__file__).parent / "fixtures"

PAGE_1_BODY = (
    "This paper investigates the application of transformer-based architectures "
    "to low-resource language translation tasks. Recent advances in neural machine "
    "translation have shown remarkable improvements for high-resource language pairs, "
    "but performance degrades significantly when training data is scarce. We propose "
    "a novel pre-training strategy that leverages multilingual transfer learning to "
    "improve translation quality for languages with limited parallel corpora.\n\n"
    "Our approach builds on the observation that syntactic structures are often shared "
    "across related language families. By pre-training on a diverse set of high-resource "
    "languages and then fine-tuning on the target low-resource pair, we achieve "
    "substantial improvements over baseline models. The key innovation is a "
    "language-adaptive attention mechanism that dynamically adjusts attention patterns "
    "based on the structural properties of the source and target languages.\n\n"
    "We evaluate our method on six low-resource language pairs spanning three language "
    "families. Results demonstrate consistent improvements of 3-7 BLEU points over "
    "strong baselines, with particularly notable gains for morphologically rich languages. "
    "Analysis of the learned attention patterns reveals that the model successfully "
    "captures cross-lingual syntactic correspondences without explicit linguistic supervision."
)

PAGE_2_BODY = (
    "We conduct experiments using a transformer architecture with 6 encoder layers and "
    "6 decoder layers, with a hidden dimension of 512 and 8 attention heads. The model "
    "is first pre-trained on a multilingual corpus comprising 20 high-resource language "
    "pairs totaling approximately 50 million sentence pairs.\n\n"
    "The pre-training phase uses a standard cross-entropy loss with label smoothing of "
    "0.1. We employ the Adam optimizer with a learning rate schedule that includes a "
    "warmup phase of 4000 steps followed by inverse square root decay. The batch size "
    "is set to 4096 tokens per GPU, and training is distributed across 8 GPUs.\n\n"
    "For fine-tuning on low-resource pairs, we reduce the learning rate by a factor of "
    "10 and apply dropout of 0.3 to prevent overfitting on the limited training data. "
    "The language-adaptive attention mechanism introduces a small set of language-specific "
    "parameters (approximately 2% overhead) that modulate the standard multi-head "
    "attention computation. These parameters are initialized from the closest high-resource "
    "language in the pre-training set, as determined by typological similarity metrics.\n\n"
    "Data preprocessing follows standard practices: we apply BPE tokenization with a "
    "shared vocabulary of 32,000 subword units across all languages. For evaluation, we "
    "report detokenized BLEU scores computed with SacreBLEU."
)

PAGE_3_BODY = (
    "Table 1 presents our main results across six low-resource language pairs. Our "
    "proposed method (TransferNMT+LAA) consistently outperforms all baselines. The "
    "average improvement over the strongest baseline is 4.2 BLEU points, ranging from "
    "2.8 for Swahili-English to 6.1 for Quechua-Spanish.\n\n"
    "The language-adaptive attention mechanism contributes significantly to these gains. "
    "An ablation study removing the adaptive component (TransferNMT only) shows an "
    "average drop of 1.8 BLEU points, confirming that language-specific adaptation is "
    "crucial for optimal performance. Furthermore, the choice of source language for "
    "parameter initialization matters: using typologically similar languages yields "
    "0.5-1.2 BLEU points higher than random initialization.\n\n"
    "We presented TransferNMT+LAA, a pre-training and fine-tuning framework for "
    "low-resource neural machine translation. The language-adaptive attention mechanism "
    "enables effective transfer across typologically diverse languages. Our results "
    "demonstrate that careful initialization and adaptation strategies can substantially "
    "close the gap between high-resource and low-resource translation quality. Future "
    "work will explore extending this approach to even lower-resource scenarios and "
    "investigating unsupervised pre-training objectives."
)


def create_test_pdf():
    FIXTURES_DIR.mkdir(exist_ok=True)
    pdf_path = FIXTURES_DIR / "sample_paper.pdf"

    doc = fitz.open()

    # Page 1: Title + Abstract + Introduction
    page1 = doc.new_page(width=612, height=792)
    y = 72
    y += page1.insert_text((72, y), "Transformer-Based Low-Resource Translation", fontsize=16)
    y += 20
    y += page1.insert_text((72, y), "Abstract", fontsize=14, fontname="helv")
    y += 10
    font = fitz.Font("helv")
    tw = fitz.TextWriter(page1.rect)
    tw.fill_textbox(fitz.Rect(72, y, 540, 750), PAGE_1_BODY, fontsize=11, font=font)
    tw.write_text(page1)

    # Page 2: Methods
    page2 = doc.new_page(width=612, height=792)
    y = 72
    y += page2.insert_text((72, y), "Methods", fontsize=14, fontname="helv")
    y += 10
    tw2 = fitz.TextWriter(page2.rect)
    tw2.fill_textbox(fitz.Rect(72, y, 540, 750), PAGE_2_BODY, fontsize=11, font=font)
    tw2.write_text(page2)

    # Page 3: Results + Conclusion
    page3 = doc.new_page(width=612, height=792)
    y = 72
    y += page3.insert_text((72, y), "Results", fontsize=14, fontname="helv")
    y += 10
    tw3 = fitz.TextWriter(page3.rect)
    results_text = PAGE_3_BODY[:600]
    conclusion_start = PAGE_3_BODY.find("We presented")
    tw3.fill_textbox(fitz.Rect(72, y, 540, 400), results_text, fontsize=11, font=font)
    tw3.write_text(page3)

    y2 = 420
    y2 += page3.insert_text((72, y2), "Conclusion", fontsize=14, fontname="helv")
    y2 += 10
    tw4 = fitz.TextWriter(page3.rect)
    tw4.fill_textbox(fitz.Rect(72, y2, 540, 750), PAGE_3_BODY[conclusion_start:], fontsize=11, font=font)
    tw4.write_text(page3)

    doc.save(str(pdf_path))
    doc.close()
    print(f"Created test PDF: {pdf_path}")
    return pdf_path


if __name__ == "__main__":
    create_test_pdf()
