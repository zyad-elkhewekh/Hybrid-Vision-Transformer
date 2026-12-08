# Simple Hybrid Vision Transformer (From Scratch) for Overhead Scene Classification

My attempt at a **simple, from-scratch PyTorch implementation** of Google's **Vision Transformer (ViT)**(built without pre-trained backbones)that swaps plain patch projection for a **multi-layer convolutional hybrid stem** and is specifically for a **256×256 overhead scene image classification task**.

> [!NOTE]
> This is intentionally an educational implementation rather than a full reproduction of every training trick or scale in the original paper, as I am trying to understand ViTs from the paper that introduced them in 2020, and also make a custom edit to the architecture to tailor them to a specific task at hand.

---

## Reference

* **Original ViT Paper:** *"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"* [https://arxiv.org/abs/2010.11929](https://arxiv.org/abs/2010.11929)
* **Hybrid Architecture Idea:** Follows the paper's **Hybrid Architecture** concept—extracting local feature tokens via convolutional layers before feeding tokens into standard Transformer encoder blocks—adapted here to a lightweight multi-layer conv stem for top-view aerial/overhead imagery.

---

## High-Level Architecture

In a plain ViT, an image is split directly into non-overlapping patches and linearly projected. In this **hybrid** setup, a small **convolutional stem** first captures local edges, textures, and spatial boundaries (helpful for top-view ground scenes) before self-attention models global layout across the image.

```mermaid
flowchart LR
    A["256×256 Overhead Image"] --> B["Hybrid Conv Stem<br/>(Multi-layer Conv Patch Embedding)"]
    B --> C["Patch Tokens + [CLS] Token<br/>+ Positional Embeddings"]
    C --> D["Transformer Encoder × L<br/>(LayerNorm → Multi-Head Self-Attention → MLP)"]
    D --> E["[CLS] Representation"]
    E --> F["Classification Head<br/>(11 Overhead Scene Classes)"]
```

## Repository Structure

* `configs/` — YAML experiment configs (such as `vit_hybrid_256.yaml`) holding image size, model dimensions, training settings, and output paths.
* `src/hybrid_vit/` — Core package modules:
  * `patches.py`: Multi-layer convolutional stem (`HybridPatchEmbedding`) and token/position setup.
  * `attention.py`: Multi-head self-attention, MLP block, and Transformer encoder block.
  * `model.py`: Top-level `VisionTransformer` combining the conv stem, encoder stack, and classification head
* `scripts/` — CLI entrypoints (`train.py`) that wire configs to the package modules and train an instance of the transformer.
* `notebooks/` — Interactive notebooks for error/confusion analysis.
* `tests/` — Lightweight shape, NaN, and forward/TTA sanity checks.
* `pyproject.toml` & `requirements.txt` — Package metadata and Python dependencies.
