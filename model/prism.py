"""PRISM 모델 정의.

구조: User×Item MF 상호작용 + RoBERTa(768) + 다중 이미지 VGG(4096) Attention Pooling
      → GMU 융합 → MLP 회귀.

  Review Image 1..N ─VGG(4096)─ AttentionPooling ─(4096)─┐
  Review Text ─RoBERTa(768)──────────────────────────────┤
                                                          GMU(768)─┐
  User/Item ─Embedding─ Hadamard ─ Interaction(id_dim) ───────────┤
                                                          MLP(512→128→1) → Rating
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras.layers import (
    Concatenate,
    Dense,
    Dropout,
    Embedding,
    Flatten,
    Input,
    Layer,
    Multiply,
)
from tensorflow.keras.models import Model


class AttentionPooling(Layer):
    """N개 이미지 VGG feature → attention 가중합(4096). 패딩/실패 슬롯은 마스킹,
    유효 이미지가 0장인 행은 0벡터로 fallback 하여 NaN 을 방지한다."""

    def __init__(self, attn_hidden: int = 256, **kwargs):
        super().__init__(**kwargs)
        self.attn_hidden = attn_hidden
        self.attn_dense = Dense(attn_hidden, activation="tanh")
        self.score_dense = Dense(1, use_bias=False)

    def call(self, image_features):
        scores = self.score_dense(self.attn_dense(image_features))
        valid = tf.reduce_any(tf.not_equal(image_features, 0.0), axis=-1, keepdims=True)
        minus_inf = tf.fill(tf.shape(scores), tf.constant(-1e9, dtype=scores.dtype))
        attn = tf.nn.softmax(tf.where(valid, scores, minus_inf), axis=1)
        pooled = tf.reduce_sum(attn * image_features, axis=1)
        has_valid = tf.reduce_any(valid, axis=1)
        return tf.where(has_valid, pooled, tf.zeros_like(pooled))

    def get_config(self):
        config = super().get_config()
        config.update({"attn_hidden": self.attn_hidden})
        return config


class GMU(Layer):
    """Gated Multimodal Unit: 텍스트/이미지 특징을 게이팅으로 융합."""

    def __init__(self, output_dim: int = 768, **kwargs):
        super().__init__(**kwargs)
        self.output_dim = output_dim
        self.text_proj = Dense(output_dim, activation="tanh")
        self.image_proj = Dense(output_dim, activation="tanh")
        self.gate = Dense(output_dim, activation="sigmoid")

    def call(self, inputs):
        text_feature, image_feature = inputs
        text_hat = self.text_proj(text_feature)
        image_hat = self.image_proj(image_feature)
        z = self.gate(tf.concat([text_hat, image_hat], axis=-1))
        return z * text_hat + (1.0 - z) * image_hat

    def get_config(self):
        config = super().get_config()
        config.update({"output_dim": self.output_dim})
        return config


def build_prism(n_users: int, n_items: int, id_dim: int = 64,
                dropout: float = 0.1, gmu_dim: int = 768) -> Model:
    """PRISM 모델 생성. 입력: [user_id, item_id, roberta(768), image(N,4096)]."""
    user_in = Input(shape=(), dtype="int64", name="user_input")
    user_emb = Flatten()(Embedding(n_users + 1, id_dim, name="user_embedding")(user_in))
    item_in = Input(shape=(), dtype="int64", name="item_input")
    item_emb = Flatten()(Embedding(n_items + 1, id_dim, name="item_embedding")(item_in))
    interaction = Multiply(name="interaction")([user_emb, item_emb])

    text_in = Input(shape=(768,), name="text_input")
    text_feat = Dropout(dropout)(text_in)

    image_in = Input(shape=(None, 4096), name="image_input")
    image_feat = Dropout(dropout)(AttentionPooling(attn_hidden=256)(image_in))

    multimodal = GMU(output_dim=gmu_dim)([text_feat, image_feat])
    concat_all = Concatenate()([multimodal, interaction])

    hidden = Dense(512, activation="relu")(concat_all)
    hidden = Dropout(dropout)(hidden)
    hidden = Dense(128, activation="relu")(hidden)
    hidden = Dropout(dropout)(hidden)
    out = Dense(1, activation="linear", name="rating_prediction")(hidden)

    return Model([user_in, item_in, text_in, image_in], out, name="PRISM")
