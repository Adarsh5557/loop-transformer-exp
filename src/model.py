"""Looped (Recursive) Transformer wrapper for pretrained Causal LMs (Qwen2/Qwen3/Llama).

Architecture:
    Tokens -> Embed -> Prelude (first a layers) -> h0
           -> Looped Core (middle b layers) x K with Input-Injection Gate & Step Embeddings
           -> Coda (last c layers) -> RMSNorm -> LM Head -> Logits

At initialization, K=1 reproduces the untouched pretrained model exactly.
"""

from __future__ import annotations

import inspect
import json
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache


@dataclass
class LoopConfig:
    base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    prelude_layers: int = 6
    coda_layers: int = 6
    gate_type: str = "selective"  # "none" | "scalar" | "selective"
    use_step_embed: bool = True
    max_steps: int = 16

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LoopConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class InputInjectionGate(nn.Module):
    """Anchors loop state h_{t-1} to pre-loop state h_0 to prevent hidden-state drift."""

    def __init__(self, hidden_size: int, gate_type: str = "selective") -> None:
        super().__init__()
        self.gate_type = gate_type
        if gate_type == "selective":
            self.proj = nn.Linear(hidden_size * 2, hidden_size)
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
        elif gate_type == "scalar":
            self.alpha_logit = nn.Parameter(torch.tensor(0.0))
        elif gate_type == "none":
            pass
        else:
            raise ValueError(f"Unknown gate_type: {gate_type!r}")

    def forward(self, h_prev: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
        if self.gate_type == "none":
            return h_prev
        if self.gate_type == "scalar":
            alpha = torch.sigmoid(self.alpha_logit).to(dtype=h_prev.dtype)
            return alpha * h_prev + (1.0 - alpha) * h0
        # LoopUS-style input-dependent selective gate
        gate = torch.sigmoid(self.proj(torch.cat([h_prev, h0], dim=-1)))
        return gate * h_prev + (1.0 - gate) * h0


class LoopedCausalLM(nn.Module):
    """Wraps a pretrained Hugging Face Causal LM into a Prelude / Core x K / Coda model."""

    def __init__(self, base_model: nn.Module, loop_config: LoopConfig) -> None:
        super().__init__()
        self.base_model = base_model
        self.loop_config = loop_config

        backbone = base_model.model
        num_layers = len(backbone.layers)
        a = loop_config.prelude_layers
        c = loop_config.coda_layers
        if a < 0 or c < 0 or a + c >= num_layers:
            raise ValueError(
                f"Invalid split: prelude={a}, coda={c} for model with {num_layers} layers."
            )

        self.num_layers = num_layers
        self.prelude_end = a
        self.core_end = num_layers - c
        self.hidden_size = base_model.config.hidden_size

        # Detect cache kwarg across transformers versions:
        # 5.x uses `cache`, 4.56+ uses `past_key_values`, 4.46-4.55 uses `past_key_value`
        layer_params = inspect.signature(
            inspect.unwrap(backbone.layers[0].forward)
        ).parameters
        if "cache" in layer_params:
            self._cache_kwarg = "cache"
        elif "past_key_values" in layer_params:
            self._cache_kwarg = "past_key_values"
        else:
            self._cache_kwarg = "past_key_value"

        # Match device & dtype of base model
        ref_param = next(base_model.parameters())
        self.gate = InputInjectionGate(self.hidden_size, loop_config.gate_type).to(
            device=ref_param.device, dtype=ref_param.dtype
        )

        if loop_config.use_step_embed:
            self.step_embeddings = nn.Embedding(
                loop_config.max_steps, self.hidden_size
            ).to(device=ref_param.device, dtype=ref_param.dtype)
            # Zero-init guarantees exact K=1 equivalence with the pretrained checkpoint
            nn.init.zeros_(self.step_embeddings.weight)
        else:
            self.step_embeddings = None

    @property
    def config(self):
        return self.base_model.config

    @property
    def prelude_layers(self):
        return self.base_model.model.layers[: self.prelude_end]

    @property
    def core_layers(self):
        return self.base_model.model.layers[self.prelude_end : self.core_end]

    @property
    def coda_layers(self):
        return self.base_model.model.layers[self.core_end :]

    def _build_4d_causal_mask(
        self,
        attention_mask: Optional[torch.Tensor],
        q_len: int,
        past_len: int,
        dtype: torch.dtype,
        device: torch.device,
        batch_size: int,
    ) -> torch.Tensor:
        """Builds an additive 4D causal mask of shape (B, 1, q_len, past_len + q_len)."""
        kv_len = past_len + q_len
        min_val = torch.finfo(dtype).min

        # Causal mask: query i (at position past_len + i) can attend to keys <= past_len + i
        q_idx = torch.arange(past_len, kv_len, device=device).unsqueeze(1)  # (q_len, 1)
        k_idx = torch.arange(kv_len, device=device).unsqueeze(0)  # (1, kv_len)
        causal = torch.where(
            k_idx <= q_idx,
            torch.zeros(1, dtype=dtype, device=device),
            torch.full((1,), min_val, dtype=dtype, device=device),
        )  # (q_len, kv_len)
        mask = causal.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, q_len, kv_len).clone()

        if attention_mask is not None:
            # attention_mask: (B, kv_len) with 1 for real tokens, 0 for padding
            pad_mask = (attention_mask[:, None, None, :kv_len] == 0)
            mask = mask.masked_fill(pad_mask, min_val)

        return mask

    def _run_layer_block(
        self,
        layers,
        hidden_states: torch.Tensor,
        causal_mask: torch.Tensor,
        position_ids: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        past_key_values: Optional[DynamicCache] = None,
        cache_position: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        for layer in layers:
            layer_kwargs = {
                "attention_mask": causal_mask,
                "position_ids": position_ids,
                self._cache_kwarg: past_key_values,
                "use_cache": use_cache,
                "cache_position": cache_position,
                "position_embeddings": position_embeddings,
            }
            out = layer(hidden_states, **layer_kwargs)
            hidden_states = out[0] if isinstance(out, tuple) else out
        return hidden_states

    def _decode_logits(
        self,
        h: torch.Tensor,
        causal_mask: torch.Tensor,
        position_ids: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        coda_cache: Optional[DynamicCache] = None,
        cache_position: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        h = self._run_layer_block(
            self.coda_layers,
            h,
            causal_mask=causal_mask,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            past_key_values=coda_cache,
            cache_position=cache_position,
            use_cache=use_cache,
        )
        h = self.base_model.model.norm(h)
        return self.base_model.lm_head(h)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        num_loops: int = 1,
        return_all_steps: bool = False,
        return_diagnostics: bool = False,
        bptt_detach_steps: int = 0,
    ) -> Dict[str, Any]:
        """Forward pass through Prelude -> Core (x num_loops) -> Coda -> LM Head.

        Args:
            input_ids: (B, T) token IDs.
            attention_mask: (B, T) binary mask (1=token, 0=pad).
            num_loops: Number of recurrent passes K through the middle Core block.
            return_all_steps: If True, returns logits after every step t=1..K (for deep supervision).
            return_diagnostics: If True, logs L2 norm and cosine similarity per step.
            bptt_detach_steps: If > 0, detaches hidden states for early steps (truncated BPTT).
        """
        if num_loops < 1:
            raise ValueError("num_loops must be >= 1")

        backbone = self.base_model.model
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        hidden_states = backbone.embed_tokens(input_ids)
        dtype = hidden_states.dtype

        if attention_mask is not None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 0)
        else:
            position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)

        cache_position = torch.arange(seq_len, device=device)
        position_embeddings = backbone.rotary_emb(hidden_states, position_ids)
        causal_mask = self._build_4d_causal_mask(
            attention_mask=attention_mask,
            q_len=seq_len,
            past_len=0,
            dtype=dtype,
            device=device,
            batch_size=bsz,
        )

        # 1. Prelude (run once)
        h0 = self._run_layer_block(
            self.prelude_layers,
            hidden_states,
            causal_mask=causal_mask,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            cache_position=cache_position,
        )

        # 2. Looped Core (run K times)
        h = h0
        all_logits: List[torch.Tensor] = []
        diagnostics: List[Dict[str, float]] = []

        for step in range(num_loops):
            if bptt_detach_steps > 0 and step < (num_loops - bptt_detach_steps):
                h_in_prev = h.detach()
            else:
                h_in_prev = h

            if step == 0:
                h_in = h0
            else:
                h_in = self.gate(h_in_prev, h0)

            if self.step_embeddings is not None:
                step_idx = min(step, self.loop_config.max_steps - 1)
                step_vec = self.step_embeddings.weight[step_idx].to(dtype=dtype)
                h_in = h_in + step_vec

            h_next = self._run_layer_block(
                self.core_layers,
                h_in,
                causal_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                cache_position=cache_position,
            )

            if return_diagnostics:
                with torch.no_grad():
                    norm_val = h_next.float().norm(dim=-1).mean().item()
                    cos_h0 = F.cosine_similarity(
                        h_next.float(), h0.float(), dim=-1
                    ).mean().item()
                    cos_prev = F.cosine_similarity(
                        h_next.float(), h.float(), dim=-1
                    ).mean().item()
                    diagnostics.append(
                        {
                            "step": step + 1,
                            "l2_norm": norm_val,
                            "cos_sim_to_h0": cos_h0,
                            "cos_sim_to_prev": cos_prev,
                        }
                    )

            h = h_next

            if return_all_steps:
                step_logits = self._decode_logits(
                    h,
                    causal_mask=causal_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                    cache_position=cache_position,
                )
                all_logits.append(step_logits)

        # 3. Final logits
        if return_all_steps:
            final_logits = all_logits[-1]
        else:
            final_logits = self._decode_logits(
                h,
                causal_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                cache_position=cache_position,
            )

        result: Dict[str, Any] = {"logits": final_logits}
        if return_all_steps:
            result["all_logits"] = all_logits
        if return_diagnostics:
            result["diagnostics"] = diagnostics
        return result

    @torch.no_grad()
    def generate_looped(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        num_loops: int = 1,
        max_new_tokens: int = 256,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Greedy autoregressive generation with isolated KV caches per loop step."""
        self.eval()
        backbone = self.base_model.model
        bsz, prompt_len = input_ids.shape
        device = input_ids.device

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)

        if eos_token_id is None:
            eos_token_id = getattr(self.base_model.config, "eos_token_id", None)
            if isinstance(eos_token_id, list):
                eos_token_id = eos_token_id[0]

        # Separate DynamicCache per stage & loop step prevents layer_idx collisions
        prelude_cache = DynamicCache()
        core_caches = [DynamicCache() for _ in range(num_loops)]
        coda_cache = DynamicCache()

        generated = input_ids
        cur_mask = attention_mask
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)

        next_input_ids = input_ids
        past_len = 0

        for _ in range(max_new_tokens):
            q_len = next_input_ids.shape[1]
            hidden_states = backbone.embed_tokens(next_input_ids)
            dtype = hidden_states.dtype

            if past_len == 0:
                position_ids = cur_mask.long().cumsum(-1) - 1
                position_ids.masked_fill_(cur_mask == 0, 0)
            else:
                position_ids = cur_mask.long().sum(dim=-1, keepdim=True) - 1

            cache_position = torch.arange(past_len, past_len + q_len, device=device)
            position_embeddings = backbone.rotary_emb(hidden_states, position_ids)
            causal_mask = self._build_4d_causal_mask(
                attention_mask=cur_mask,
                q_len=q_len,
                past_len=past_len,
                dtype=dtype,
                device=device,
                batch_size=bsz,
            )

            h0 = self._run_layer_block(
                self.prelude_layers,
                hidden_states,
                causal_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                past_key_values=prelude_cache,
                cache_position=cache_position,
                use_cache=True,
            )

            h = h0
            for step in range(num_loops):
                h_in = h0 if step == 0 else self.gate(h, h0)
                if self.step_embeddings is not None:
                    step_idx = min(step, self.loop_config.max_steps - 1)
                    h_in = h_in + self.step_embeddings.weight[step_idx].to(dtype=dtype)

                h = self._run_layer_block(
                    self.core_layers,
                    h_in,
                    causal_mask=causal_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                    past_key_values=core_caches[step],
                    cache_position=cache_position,
                    use_cache=True,
                )

            logits = self._decode_logits(
                h,
                causal_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                coda_cache=coda_cache,
                cache_position=cache_position,
                use_cache=True,
            )

            next_tokens = torch.argmax(logits[:, -1, :], dim=-1)
            if eos_token_id is not None:
                next_tokens = torch.where(
                    finished,
                    torch.full_like(next_tokens, eos_token_id),
                    next_tokens,
                )
                finished = finished | (next_tokens == eos_token_id)

            generated = torch.cat([generated, next_tokens.unsqueeze(-1)], dim=-1)
            cur_mask = torch.cat(
                [cur_mask, (~finished).long().unsqueeze(-1)], dim=-1
            )
            past_len += q_len
            next_input_ids = next_tokens.unsqueeze(-1)

            if eos_token_id is not None and finished.all():
                break

        return generated

    def save_pretrained(self, save_dir: str) -> None:
        os.makedirs(save_dir, exist_ok=True)
        self.base_model.save_pretrained(save_dir)
        with open(os.path.join(save_dir, "loop_config.json"), "w", encoding="utf-8") as f:
            json.dump(self.loop_config.to_dict(), f, indent=2)
        loop_state = {
            "gate": self.gate.state_dict(),
            "step_embeddings": (
                self.step_embeddings.state_dict()
                if self.step_embeddings is not None
                else None
            ),
        }
        torch.save(loop_state, os.path.join(save_dir, "loop_modules.pt"))

    @classmethod
    def from_pretrained(
        cls,
        load_dir: str,
        torch_dtype: Optional[torch.dtype] = None,
        device_map: Optional[Any] = None,
    ) -> "LoopedCausalLM":
        if os.path.isdir(load_dir):
            cfg_path = os.path.join(load_dir, "loop_config.json")
            modules_path = os.path.join(load_dir, "loop_modules.pt")
        else:
            from huggingface_hub import hf_hub_download

            cfg_path = hf_hub_download(repo_id=load_dir, filename="loop_config.json")
            modules_path = hf_hub_download(repo_id=load_dir, filename="loop_modules.pt")

        with open(cfg_path, "r", encoding="utf-8") as f:
            loop_config = LoopConfig.from_dict(json.load(f))
        base_model = AutoModelForCausalLM.from_pretrained(
            load_dir,
            dtype=torch_dtype,
            device_map=device_map,
        )
        model = cls(base_model, loop_config)
        loop_state = torch.load(
            modules_path,
            map_location=next(base_model.parameters()).device,
            weights_only=True,
        )
        model.gate.load_state_dict(loop_state["gate"])
        if model.step_embeddings is not None and loop_state["step_embeddings"] is not None:
            model.step_embeddings.load_state_dict(loop_state["step_embeddings"])
        return model
