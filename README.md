# Simple Hybrid Vision Transformer (From Scratch) for Overhead Scene Classification

My attempt at a **simple, from-scratch PyTorch implementation** of Google's **Vision Transformer (ViT)**(built without pre-trained backbones)that swaps plain patch projection for a **multi-layer convolutional hybrid stem** and is specifically for a **256×256 overhead scene image classification task**.

> [!NOTE]
> This is intentionally an educational implementation rather than a full reproduction of every training trick or scale in the original paper.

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
