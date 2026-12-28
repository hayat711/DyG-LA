import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from typing import Tuple

from models.modules import TimeEncoder
from utils.utils import NeighborSampler


class MatrixMemory(nn.Module):
    """Multi-head matrix-valued recurrent node memory with lazy 1-step gradient materialization."""

    def __init__(self, num_nodes: int, dim: int, num_heads: int, forget_dim: int = 32,
                 is_1d: bool = False, memory_grad_mode: str = 'differentiable',
                 log_time_decay: bool = False, partner_mem_msg: bool = False):
        super().__init__()
        self.num_nodes = num_nodes
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.is_1d = is_1d
        self.memory_grad_mode = memory_grad_mode
        self.log_time_decay = log_time_decay
        self.partner_mem_msg = partner_mem_msg

        m = torch.eye(self.head_dim).view(1, 1, self.head_dim, self.head_dim).expand(num_nodes, num_heads, -1, -1).clone()
        self.register_buffer("memory", m.to(torch.float32))

        p = m.mean(dim=-1).reshape(num_nodes, dim)
        self.register_buffer("persona_buffer", p.to(torch.float32))
        self.register_buffer("global_mean_persona", p.mean(dim=0, keepdim=True))
        self.register_buffer("node_last_updated", torch.zeros(num_nodes, dtype=torch.float32))
        self.register_buffer("node_last_updated_us", torch.zeros(num_nodes, dtype=torch.int64))
        self.register_buffer("seen_nodes", torch.zeros(num_nodes, dtype=torch.bool))

        self.register_buffer("pending_feat", torch.zeros(num_nodes, dim, dtype=torch.float32))
        self.register_buffer("pending_partner_feat", torch.zeros(num_nodes, dim, dtype=torch.float32), persistent=False)
        self.register_buffer("pending_delta_t", torch.zeros(num_nodes, dtype=torch.float32))
        self.register_buffer("has_pending", torch.zeros(num_nodes, dtype=torch.bool))
        self._live_cache = None

        self.decay_projector = nn.Sequential(
            nn.Linear(dim, forget_dim),
            nn.SiLU(),
            nn.Linear(forget_dim, dim)
        )
        init_base_decay = torch.full((dim,), -2.2) if self.log_time_decay else torch.ones(dim) * 0.01
        self.base_decay = nn.Parameter(init_base_decay)

        self.selection_gate = nn.Sequential(
            nn.Linear(dim, forget_dim),
            nn.SiLU(),
            nn.Linear(forget_dim, num_heads)
        )

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        if self.partner_mem_msg:
            self.partner_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

        if self.memory_grad_mode == 'frozen_reservoir':
            nn.init.orthogonal_(self.q_proj.weight)
            nn.init.orthogonal_(self.k_proj.weight)
            if self.partner_mem_msg:
                nn.init.orthogonal_(self.partner_proj.weight)
            for p in self.parameters():
                p.requires_grad = False

    def _compute_step(self, base_mem: Tensor, feat_f32: Tensor, delta_t: Tensor,
                      partner_f32: Tensor = None) -> Tuple[Tensor, Tensor]:
        if self.partner_mem_msg and partner_f32 is not None:
            feat_f32 = feat_f32 + self.partner_proj(partner_f32)
        B = feat_f32.shape[0]
        H, C = self.num_heads, self.head_dim

        base_a = self.base_decay.unsqueeze(0)
        data_a = self.decay_projector(feat_f32)
        alpha = torch.nn.functional.softplus(base_a + data_a)

        delta_t_clamped = torch.clamp(delta_t, min=0.0)
        if self.log_time_decay:
            # Power-law Ebbinghaus forgetting: (1 + Δt)^{-α} = exp(-α * log(1 + Δt))
            decay = torch.exp(-alpha * torch.log1p(delta_t_clamped).view(-1, 1)).view(B, H, C).unsqueeze(-1)
        else:
            decay = torch.exp(-alpha * delta_t_clamped.view(-1, 1)).view(B, H, C).unsqueeze(-1)

        current = base_mem * decay
        gate_logits = self.selection_gate(feat_f32)

        # Straight-through top-1 head routing
        gate_probs = torch.softmax(gate_logits, dim=-1)
        _, topk_indices = torch.topk(gate_probs, k=1, dim=-1)
        mask = torch.zeros_like(gate_probs).scatter_(-1, topk_indices, 1.0)
        gate = ((mask - gate_probs.detach() + gate_probs) * gate_probs).view(B, H, 1, 1)

        f_q = self.q_proj(feat_f32).view(B, H, C)
        f_k = self.k_proj(feat_f32).view(B, H, C)

        f_q = self.norm(f_q.reshape(B, H * C)).reshape(B, H, C)
        f_k = self.norm(f_k.reshape(B, H * C)).reshape(B, H, C)

        if self.is_1d:
            update_matrix = f_q.unsqueeze(-1).expand(-1, -1, -1, C)
        elif self.memory_grad_mode == 'positive_associative':
            # Positive-orthant unit-mean simplex key per head
            tilde_k = torch.softmax(f_k, dim=-1) * float(C)
            update_matrix = torch.matmul(f_q.unsqueeze(-1), tilde_k.unsqueeze(-2))
        else:
            update_matrix = torch.matmul(f_q.unsqueeze(-1), f_k.unsqueeze(-2))

        new_state = current + gate * update_matrix
        new_state = torch.clamp(new_state, -50.0, 50.0)
        new_persona = new_state.mean(dim=-1).reshape(B, H * C)
        return new_state, new_persona

    def _deduplicate_last(
        self,
        node_ids_long: Tensor,
        feat_f32: Tensor,
        delta_t: Tensor,
        partner_f32: Tensor = None,
        event_times_us: Tensor = None,
    ):
        if node_ids_long.numel() <= 1:
            return node_ids_long, feat_f32, delta_t, partner_f32, event_times_us
        ids_cpu = node_ids_long.detach().cpu()
        n = len(ids_cpu)
        if event_times_us is not None:
            ts_np = event_times_us.detach().cpu().numpy()
            order_np = np.lexsort((np.arange(n, dtype=np.int64), ts_np))
            order_cpu = torch.from_numpy(order_np).long()
            sorted_ids_cpu = ids_cpu[order_cpu]
            uniq_ids, inv = torch.unique(sorted_ids_cpu, sorted=True, return_inverse=True)
            if len(uniq_ids) == n:
                return node_ids_long, feat_f32, delta_t, partner_f32, event_times_us
            idx_range = torch.arange(n, dtype=torch.long)
            last_sorted_pos = torch.zeros(len(uniq_ids), dtype=torch.long)
            last_sorted_pos.scatter_reduce_(0, inv, idx_range, reduce='amax', include_self=False)
            last_pos = order_cpu[last_sorted_pos].to(node_ids_long.device)
        else:
            uniq_ids, inv = torch.unique(ids_cpu, sorted=True, return_inverse=True)
            if len(uniq_ids) == n:
                return node_ids_long, feat_f32, delta_t, partner_f32, event_times_us
            idx_range = torch.arange(n, dtype=torch.long)
            last_pos_cpu = torch.zeros(len(uniq_ids), dtype=torch.long)
            last_pos_cpu.scatter_reduce_(0, inv, idx_range, reduce='amax', include_self=False)
            last_pos = last_pos_cpu.to(node_ids_long.device)

        u_partner = partner_f32[last_pos] if partner_f32 is not None else None
        u_ts_us = event_times_us[last_pos] if event_times_us is not None else None
        return node_ids_long[last_pos], feat_f32[last_pos], delta_t[last_pos], u_partner, u_ts_us

    def flush_pending(self, subset_ids: Tensor = None) -> None:
        if not self.has_pending.any():
            return
        with torch.no_grad():
            if subset_ids is None:
                active_ids = torch.nonzero(self.has_pending, as_tuple=False).squeeze(-1)
            else:
                uniq = torch.unique(subset_ids.long().reshape(-1))
                active_ids = uniq[self.has_pending[uniq]]
            if active_ids.numel() == 0:
                return
            p_feat = self.pending_partner_feat[active_ids] if self.partner_mem_msg else None
            new_state, new_persona = self._compute_step(
                self.memory[active_ids], self.pending_feat[active_ids], self.pending_delta_t[active_ids], p_feat
            )
            self.memory[active_ids] = new_state.detach()
            self.persona_buffer[active_ids] = new_persona.detach()
            self.has_pending[active_ids] = False
            self.global_mean_persona.copy_(
                0.99 * self.global_mean_persona + 0.01 * new_persona.detach().mean(dim=0, keepdim=True)
            )

    def materialize_pending(self, node_ids: Tensor) -> None:
        if not (self.training and self.memory_grad_mode in ('differentiable', 'positive_associative')):
            return
        if not self.has_pending.any():
            return
        uniq_ids = torch.unique(node_ids.long().reshape(-1))
        uniq_ids = uniq_ids[uniq_ids > 0]
        if uniq_ids.numel() == 0:
            return
        pending_mask = self.has_pending[uniq_ids]
        if not pending_mask.any():
            return
        active_ids = uniq_ids[pending_mask]
        p_feat = self.pending_partner_feat[active_ids] if self.partner_mem_msg else None
        new_state, new_persona = self._compute_step(
            self.memory[active_ids], self.pending_feat[active_ids], self.pending_delta_t[active_ids], p_feat
        )
        with torch.no_grad():
            self.memory[active_ids] = new_state.detach()
            self.persona_buffer[active_ids] = new_persona.detach()
            self.has_pending[active_ids] = False
            self.global_mean_persona.copy_(
                0.99 * self.global_mean_persona + 0.01 * new_persona.detach().mean(dim=0, keepdim=True)
            )
        id_to_live_idx = torch.full((self.num_nodes,), -1, dtype=torch.long, device=self.memory.device)
        id_to_live_idx[active_ids] = torch.arange(len(active_ids), dtype=torch.long, device=self.memory.device)
        self._live_cache = (id_to_live_idx, new_state, new_persona)

    def update(
        self,
        node_ids: Tensor,
        feat: Tensor,
        delta_t: Tensor,
        partner_feat: Tensor = None,
        event_times_us: Tensor = None,
    ) -> Tensor:
        node_ids_long = node_ids.long()
        feat_f32 = feat.to(torch.float32)
        delta_t_f32 = torch.clamp(delta_t.to(torch.float32), min=0.0)
        partner_f32 = partner_feat.to(torch.float32) if partner_feat is not None else None
        ts_us_i64 = event_times_us.to(torch.int64) if event_times_us is not None else None

        u_ids, u_feat, u_dt, u_partner, u_ts_us = self._deduplicate_last(
            node_ids_long, feat_f32, delta_t_f32, partner_f32, ts_us_i64
        )

        with torch.no_grad():
            was_seen = self.seen_nodes[u_ids].clone()
            if u_ts_us is not None:
                legacy_mask = was_seen & (self.node_last_updated_us[u_ids] == 0) & (self.node_last_updated[u_ids] > 0)
                if legacy_mask.any():
                    leg_ids = u_ids[legacy_mask]
                    leg_us_np = np.rint(
                        self.node_last_updated[leg_ids].detach().cpu().numpy().astype(np.float64) * 1_000_000.0
                    ).astype(np.int64)
                    self.node_last_updated_us[leg_ids] = torch.from_numpy(leg_us_np).to(self.memory.device)
                prev_us = self.node_last_updated_us[u_ids]
                u_dt = (u_ts_us - prev_us).clamp(min=0).to(torch.float32) * 1e-6
                self.node_last_updated_us[u_ids] = u_ts_us
                self.node_last_updated[u_ids] = u_ts_us.to(torch.float32) * 1e-6
            else:
                self.node_last_updated[u_ids] = self.node_last_updated[u_ids] + u_dt
                self.node_last_updated_us[u_ids] = self.node_last_updated_us[u_ids] + (u_dt * 1_000_000.0).to(torch.int64)
            self.seen_nodes[u_ids] = True

        # Guard first interaction of an unseen node so Unix-epoch offset (t_0 - 0) does not wipe initial state
        u_dt_eff = torch.where(was_seen, u_dt, torch.zeros_like(u_dt)) if self.log_time_decay else u_dt

        if self.training and self.memory_grad_mode in ('differentiable', 'positive_associative'):
            if self.has_pending[u_ids].any():
                self.flush_pending(u_ids)
            with torch.no_grad():
                self.pending_feat[u_ids] = u_feat.detach()
                if self.partner_mem_msg:
                    if u_partner is not None:
                        self.pending_partner_feat[u_ids] = u_partner.detach()
                    else:
                        self.pending_partner_feat[u_ids] = 0.0
                self.pending_delta_t[u_ids] = u_dt_eff.detach()
                self.has_pending[u_ids] = True
            return feat_f32.new_zeros(())
        else:
            with torch.no_grad():
                p_arg = u_partner.detach() if (self.partner_mem_msg and u_partner is not None) else None
                new_state, new_persona = self._compute_step(self.memory[u_ids], u_feat.detach(), u_dt_eff.detach(), p_arg)
                self.memory[u_ids] = new_state.detach()
                self.persona_buffer[u_ids] = new_persona.detach()
                self.global_mean_persona.copy_(
                    0.99 * self.global_mean_persona + 0.01 * new_persona.detach().mean(dim=0, keepdim=True)
                )
            return feat_f32.new_zeros(())

    def get(self, node_ids: Tensor) -> Tensor:
        ids = node_ids.long()
        if self._live_cache is None and self.training and self.memory_grad_mode in ('differentiable', 'positive_associative'):
            self.materialize_pending(ids)
        out = self.memory[ids]
        if self._live_cache is not None:
            id_to_live_idx, live_states, _ = self._live_cache
            live_idx = id_to_live_idx[ids]
            mask = (live_idx >= 0).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            safe_idx = live_idx.clamp(min=0)
            out = torch.where(mask, live_states[safe_idx], out)
        return out

    def get_persona(self, node_ids: Tensor) -> Tensor:
        ids = node_ids.long()
        if self._live_cache is None and self.training and self.memory_grad_mode in ('differentiable', 'positive_associative'):
            self.materialize_pending(ids)
        out = self.persona_buffer[ids]
        if self._live_cache is not None:
            id_to_live_idx, _, live_personas = self._live_cache
            live_idx = id_to_live_idx[ids]
            mask = (live_idx >= 0).unsqueeze(-1)
            safe_idx = live_idx.clamp(min=0)
            out = torch.where(mask, live_personas[safe_idx], out)
        return out

    def reset(self, node_ids: Tensor = None) -> None:
        self._live_cache = None
        if node_ids is None:
            self.memory.fill_(0.0)
            eye = torch.eye(self.head_dim, device=self.memory.device)
            self.memory.copy_(eye.view(1, 1, self.head_dim, self.head_dim).expand(self.num_nodes, self.num_heads, -1, -1))
            self.persona_buffer.copy_(self.memory.mean(dim=-1).reshape(self.num_nodes, self.dim))
            self.node_last_updated.zero_()
            self.node_last_updated_us.zero_()
            self.seen_nodes.zero_()
            self.pending_feat.zero_()
            self.pending_partner_feat.zero_()
            self.pending_delta_t.zero_()
            self.has_pending.zero_()
            self.global_mean_persona.copy_(self.persona_buffer.mean(dim=0, keepdim=True))
        else:
            n_ids = node_ids.long()
            num = len(n_ids)
            eye = torch.eye(self.head_dim, device=self.memory.device, dtype=torch.float32)
            self.memory[n_ids] = eye.view(1, 1, self.head_dim, self.head_dim).expand(num, self.num_heads, -1, -1)
            self.persona_buffer[n_ids] = eye.mean(dim=-1).view(1, 1, self.head_dim).expand(num, self.num_heads, -1).reshape(num, self.dim)
            self.node_last_updated[n_ids] = 0.0
            self.node_last_updated_us[n_ids] = 0
            self.seen_nodes[n_ids] = False
            self.pending_feat[n_ids] = 0.0
            self.pending_partner_feat[n_ids] = 0.0
            self.pending_delta_t[n_ids] = 0.0
            self.has_pending[n_ids] = False

    def __init_memory_bank__(self):
        self.reset()

    def detach_memory_bank(self):
        self._live_cache = None
        self.memory = self.memory.detach()

    def backup_memory_bank(self) -> dict:
        self.flush_pending()
        self._live_cache = None
        return {
            'memory': self.memory.clone(),
            'persona_buffer': self.persona_buffer.clone(),
            'node_last_updated': self.node_last_updated.clone(),
            'node_last_updated_us': self.node_last_updated_us.clone(),
            'global_mean_persona': self.global_mean_persona.clone(),
            'seen_nodes': self.seen_nodes.clone(),
            'pending_feat': self.pending_feat.clone(),
            'pending_partner_feat': self.pending_partner_feat.clone(),
            'pending_delta_t': self.pending_delta_t.clone(),
            'has_pending': self.has_pending.clone(),
        }

    def reload_memory_bank(self, backup: dict):
        self._live_cache = None
        self.memory.copy_(backup['memory'])
        self.persona_buffer.copy_(backup['persona_buffer'])
        self.node_last_updated.copy_(backup['node_last_updated'])
        if 'node_last_updated_us' in backup:
            self.node_last_updated_us.copy_(backup['node_last_updated_us'])
        else:
            leg_us_np = np.rint(
                self.node_last_updated.detach().cpu().numpy().astype(np.float64) * 1_000_000.0
            ).astype(np.int64)
            self.node_last_updated_us.copy_(torch.from_numpy(leg_us_np).to(self.memory.device))
        self.global_mean_persona.copy_(backup['global_mean_persona'])
        if 'seen_nodes' in backup:
            self.seen_nodes.copy_(backup['seen_nodes'])
        if 'pending_feat' in backup:
            self.pending_feat.copy_(backup['pending_feat'])
            self.pending_delta_t.copy_(backup['pending_delta_t'])
            self.has_pending.copy_(backup['has_pending'])
        if 'pending_partner_feat' in backup:
            self.pending_partner_feat.copy_(backup['pending_partner_feat'])

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        us_key = prefix + "node_last_updated_us"
        f32_key = prefix + "node_last_updated"
        if us_key not in state_dict and f32_key in state_dict:
            nlu = state_dict[f32_key]
            state_dict[us_key] = (
                (nlu.detach().cpu().to(torch.float64) * 1_000_000.0)
                .round()
                .to(torch.int64)
                .to(nlu.device)
            )
        self.pending_partner_feat.zero_()
        self._live_cache = None
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )


class RWKV6Block(nn.Module):
    """Multi-head RWKV-6 block with dual-form chunked linear attention."""

    def __init__(self, dim: int, ff_mult: int = 4, num_heads: int = 4, chunk_size: int = 256,
                 use_checkpoint: bool = False, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.chunk_size = chunk_size
        self.use_checkpoint = use_checkpoint

        assert dim % num_heads == 0, "dim must be divisible by num_heads"

        self.norm = nn.LayerNorm(dim)
        self.attn_norm = nn.LayerNorm(dim)

        self.proj_q = nn.Linear(dim, dim, bias=False)
        self.proj_k = nn.Linear(dim, dim, bias=False)
        self.proj_v = nn.Linear(dim, dim, bias=False)

        self.time_decay = nn.Parameter(torch.ones(num_heads))
        self.receptance = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.attn_drop = nn.Dropout(dropout)

        inner_dim = dim * ff_mult
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, inner_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

    def _chunk_scan(self, q_c: Tensor, k_c: Tensor, v_c: Tensor,
                    S: Tensor, Z: Tensor, w: Tensor, need_final_state: bool = False) -> tuple:
        B, K, H, C = q_c.shape
        Q = q_c.permute(0, 2, 1, 3)
        K_mat = k_c.permute(0, 2, 1, 3)
        V = v_c.permute(0, 2, 1, 3)

        idx = torch.arange(K, device=q_c.device, dtype=q_c.dtype)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        causal_mask = (diff >= 0).to(q_c.dtype)
        diff_clamped = diff.clamp(min=0)
        Gamma = (w.view(1, H, 1, 1) ** diff_clamped.view(1, 1, K, K)) * causal_mask.view(1, 1, K, K)

        fwd_idx = torch.arange(1, K + 1, device=q_c.device, dtype=q_c.dtype)
        decay_z = (w.view(1, H, 1, 1) ** fwd_idx.view(1, 1, K, 1))

        A = torch.matmul(Q, K_mat.transpose(-1, -2)) * Gamma
        Y = torch.matmul(A, V) + torch.matmul(Q * decay_z, S)
        denom = (A.sum(dim=-1, keepdim=True) + decay_z * torch.matmul(Q, Z.unsqueeze(-1))).clamp(min=1e-6)
        out_c = (Y / denom).permute(0, 2, 1, 3)

        if need_final_state:
            last_gamma = Gamma[:, :, -1, :].unsqueeze(-1)
            total_decay = (w.view(1, H, 1) ** K)
            S_new = torch.matmul((K_mat * last_gamma).transpose(-1, -2), V) + total_decay.unsqueeze(-1) * S
            Z_new = (K_mat * last_gamma).sum(dim=-2) + total_decay * Z
        else:
            S_new, Z_new = S, Z

        return out_c, S_new, Z_new

    def parallel_forward(self, x: Tensor, S_init: Tensor = None, Z_init: Tensor = None,
                         valid_mask: Tensor = None) -> Tensor:
        import torch.utils.checkpoint as ckpt

        B, T, D = x.shape
        H, C = self.num_heads, self.head_dim
        CHUNK = min(self.chunk_size, T)

        x_norm = self.norm(x)
        q = torch.nn.functional.elu(self.proj_q(x_norm).view(B, T, H, C)) + 1.0 + 1e-4
        k = torch.nn.functional.elu(self.proj_k(x_norm).view(B, T, H, C)) + 1.0 + 1e-4
        v = self.proj_v(x_norm).view(B, T, H, C)

        if valid_mask is not None:
            mask_4d = valid_mask.view(B, T, 1, 1)
            k = k * mask_4d
            v = v * mask_4d

        w = torch.sigmoid(self.time_decay).clamp(min=0.5, max=0.999)

        S = S_init if S_init is not None else x.new_zeros(B, H, C, C)
        if Z_init is not None:
            Z = Z_init
        elif S_init is not None:
            Z = x.new_ones(B, H, C)
        else:
            Z = x.new_zeros(B, H, C)

        if CHUNK >= T:
            if self.training and self.use_checkpoint:
                outputs, _, _ = ckpt.checkpoint(
                    self._chunk_scan, q, k, v, S, Z, w, False,
                    use_reentrant=False
                )
            else:
                outputs, _, _ = self._chunk_scan(q, k, v, S, Z, w, need_final_state=False)
        else:
            out_chunks = []
            for t_start in range(0, T, CHUNK):
                t_end = min(t_start + CHUNK, T)
                need_state = (t_end < T)
                q_c = q[:, t_start:t_end]
                k_c = k[:, t_start:t_end]
                v_c = v[:, t_start:t_end]

                if self.training and self.use_checkpoint:
                    out_c, S, Z = ckpt.checkpoint(
                        self._chunk_scan, q_c, k_c, v_c, S, Z, w, need_state,
                        use_reentrant=False
                    )
                else:
                    out_c, S, Z = self._chunk_scan(q_c, k_c, v_c, S, Z, w, need_final_state=need_state)
                out_chunks.append(out_c)
            outputs = torch.cat(out_chunks, dim=1)

        attn_out = outputs.reshape(B, T, D)
        attn_out = self.attn_norm(attn_out)
        r = torch.sigmoid(self.receptance(x_norm))
        out = self.attn_drop(r * self.out_proj(attn_out))

        out = out + x
        out = out + self.ffn(out)
        return out


class RWKV6BlockSingleHead(nn.Module):
    """Single-head channel-wise RWKV-6 block for architectural ablation."""

    def __init__(self, dim: int, ff_mult: int = 4, chunk_size: int = 256, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.chunk_size = chunk_size

        self.norm = nn.LayerNorm(dim)
        self.attn_norm = nn.LayerNorm(dim)

        self.proj_q = nn.Linear(dim, dim, bias=False)
        self.proj_k = nn.Linear(dim, dim, bias=False)
        self.proj_v = nn.Linear(dim, dim, bias=False)

        self.time_decay = nn.Parameter(torch.ones(dim))
        self.receptance = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.attn_drop = nn.Dropout(dropout)

        inner_dim = dim * ff_mult
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, inner_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

    def _chunk_scan(self, q_c: Tensor, k_c: Tensor, v_c: Tensor, S: Tensor, Z: Tensor, w: Tensor) -> tuple:
        B, K, D = q_c.shape
        rev_idx = torch.arange(K - 1, -1, -1, device=q_c.device, dtype=q_c.dtype)

        gamma_s = (w.view(1, D) ** rev_idx.view(K, 1)).unsqueeze(0)

        k_w = k_c * gamma_s
        kv = k_w * v_c

        S_raw = torch.cumsum(kv, dim=1)
        Z_raw = torch.cumsum(k_w, dim=1)
        S_local = S_raw / (gamma_s.clamp(min=1e-8))
        Z_local = Z_raw / (gamma_s.clamp(min=1e-8))

        fwd_idx = torch.arange(1, K + 1, device=q_c.device, dtype=q_c.dtype)
        decay_s = (w.view(1, D) ** fwd_idx.view(K, 1)).unsqueeze(0)

        S_full = S_local + decay_s * S.unsqueeze(1)
        Z_full = Z_local + decay_s * Z.unsqueeze(1)

        y = q_c * S_full
        denom = (q_c * Z_full).sum(dim=-1, keepdim=True).clamp(min=1e-6)
        out_c = y / denom

        S_new = S_full[:, -1]
        Z_new = Z_full[:, -1]
        return out_c, S_new, Z_new

    def parallel_forward(self, x: Tensor, S_init: Tensor = None, valid_mask: Tensor = None) -> Tensor:
        B, T, D = x.shape
        CHUNK = min(self.chunk_size, T)

        x_norm = self.norm(x)
        q = torch.nn.functional.elu(self.proj_q(x_norm)) + 1.0 + 1e-4
        k = torch.nn.functional.elu(self.proj_k(x_norm)) + 1.0 + 1e-4
        v = self.proj_v(x_norm)

        if valid_mask is not None:
            mask_3d = valid_mask.view(B, T, 1)
            k = k * mask_3d
            v = v * mask_3d

        w = torch.sigmoid(self.time_decay).clamp(min=0.5, max=0.999)

        if S_init is not None:
            if S_init.dim() == 4:
                S = S_init.mean(dim=-1).reshape(B, D)
            else:
                S = S_init
            Z = x.new_ones(B, D)
        else:
            S = x.new_zeros(B, D)
            Z = x.new_zeros(B, D)

        outputs = x.new_empty(B, T, D)

        for t_start in range(0, T, CHUNK):
            t_end = min(t_start + CHUNK, T)
            out_c, S, Z = self._chunk_scan(
                q[:, t_start:t_end],
                k[:, t_start:t_end],
                v[:, t_start:t_end],
                S, Z, w
            )
            outputs[:, t_start:t_end] = out_c

        attn_out = self.attn_norm(outputs)
        r = torch.sigmoid(self.receptance(x_norm))
        out = self.attn_drop(r * self.out_proj(attn_out))

        out = out + x
        return out + self.ffn(out)


class StructuralNeighborEncoder(nn.Module):
    """Multi-head cross-attention over 1-hop temporal neighbors conditioned on node memory."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, ego_feat: Tensor, neighbor_feats: Tensor, neighbor_personas: Tensor, mask: Tensor) -> Tensor:
        B, L, D = neighbor_feats.shape
        H = self.num_heads
        C = self.head_dim

        context_feat = neighbor_feats + neighbor_personas

        q = self.q_proj(ego_feat).view(B, 1, H, C).permute(0, 2, 1, 3)
        k = self.k_proj(context_feat).view(B, L, H, C).permute(0, 2, 1, 3)
        v = self.v_proj(context_feat).view(B, L, H, C).permute(0, 2, 1, 3)

        attn = torch.matmul(q, k.transpose(-1, -2)) / (C ** 0.5)
        mask = mask.view(B, 1, 1, L).expand(-1, H, 1, -1)
        attn = attn.masked_fill(mask == 0, float('-inf'))

        attn_weights = torch.softmax(attn, dim=-1)
        attn_weights = self.dropout(attn_weights)

        out = torch.matmul(attn_weights, v)
        out = out.permute(0, 2, 1, 3).reshape(B, D)

        return self.norm(self.o_proj(out))


class NeighborCooccurrenceEncoder(nn.Module):
    """Vectorized O(L log L) pair-wise historical neighbor co-occurrence encoder."""

    def __init__(self, neighbor_co_occurrence_feat_dim: int, device: torch.device):
        super(NeighborCooccurrenceEncoder, self).__init__()
        self.neighbor_co_occurrence_feat_dim = neighbor_co_occurrence_feat_dim
        self.device = device
        self.neighbor_co_occurrence_encode_layer = nn.Sequential(
            nn.Linear(in_features=2, out_features=self.neighbor_co_occurrence_feat_dim),
            nn.ReLU(),
            nn.Linear(in_features=self.neighbor_co_occurrence_feat_dim, out_features=self.neighbor_co_occurrence_feat_dim))

    def _pair_counts(self, src_ids: Tensor, dst_ids: Tensor, triadic_only: bool = False) -> Tuple[Tensor, Tensor]:
        if triadic_only:
            # Ego-Excluded Triadic Co-Occurrence:
            # Restrict cross-matching strictly to 1-hop neighbor slots (j >= 1) and exclude both
            # ego endpoints {u, v} so cross_count captures pure triadic closure w ∈ (N(u) ∩ N(v)) \ {u, v}
            # and never leaks a direct-edge memorization shortcut I[(u, v) ∈ H_{<t}].
            src_ego = src_ids[:, 0:1]
            dst_ego = dst_ids[:, 0:1]
            src_nbr = src_ids[:, 1:].contiguous()
            dst_nbr = dst_ids[:, 1:].contiguous()

            src_valid = (src_nbr != 0)
            dst_valid = (dst_nbr != 0)

            src_sorted, _ = src_nbr.sort(dim=-1)
            dst_sorted, _ = dst_nbr.sort(dim=-1)

            src_in_src = (torch.searchsorted(src_sorted, src_nbr, right=True) -
                          torch.searchsorted(src_sorted, src_nbr, right=False)).float() * src_valid.float()
            src_not_ego = src_valid & (src_nbr != dst_ego) & (src_nbr != src_ego)
            src_in_dst = (torch.searchsorted(dst_sorted, src_nbr, right=True) -
                          torch.searchsorted(dst_sorted, src_nbr, right=False)).float() * src_not_ego.float()

            dst_in_dst = (torch.searchsorted(dst_sorted, dst_nbr, right=True) -
                          torch.searchsorted(dst_sorted, dst_nbr, right=False)).float() * dst_valid.float()
            dst_not_ego = dst_valid & (dst_nbr != src_ego) & (dst_nbr != dst_ego)
            dst_in_src = (torch.searchsorted(src_sorted, dst_nbr, right=True) -
                          torch.searchsorted(src_sorted, dst_nbr, right=False)).float() * dst_not_ego.float()

            zeros_src = src_in_src.new_zeros((src_ids.shape[0], 1, 2))
            zeros_dst = dst_in_dst.new_zeros((dst_ids.shape[0], 1, 2))
            src_feat = torch.cat([zeros_src, torch.stack([src_in_src, src_in_dst], dim=-1)], dim=1)
            dst_feat = torch.cat([zeros_dst, torch.stack([dst_in_dst, dst_in_src], dim=-1)], dim=1)
            return src_feat, dst_feat

        src_ids = src_ids.contiguous()
        dst_ids = dst_ids.contiguous()
        src_valid = (src_ids != 0)
        dst_valid = (dst_ids != 0)

        src_sorted, _ = src_ids.sort(dim=-1)
        dst_sorted, _ = dst_ids.sort(dim=-1)

        src_in_src = (torch.searchsorted(src_sorted, src_ids, right=True) -
                      torch.searchsorted(src_sorted, src_ids, right=False)).float() * src_valid.float()
        src_in_dst = (torch.searchsorted(dst_sorted, src_ids, right=True) -
                      torch.searchsorted(dst_sorted, src_ids, right=False)).float() * src_valid.float()

        dst_in_dst = (torch.searchsorted(dst_sorted, dst_ids, right=True) -
                      torch.searchsorted(dst_sorted, dst_ids, right=False)).float() * dst_valid.float()
        dst_in_src = (torch.searchsorted(src_sorted, dst_ids, right=True) -
                      torch.searchsorted(src_sorted, dst_ids, right=False)).float() * dst_valid.float()

        src_feat = torch.stack([src_in_src, src_in_dst], dim=-1)
        dst_feat = torch.stack([dst_in_dst, dst_in_src], dim=-1)
        return src_feat, dst_feat

    def count_occurrences_unified(self, padded_ids: np.ndarray, num_pair_blocks: int = None, triadic_only: bool = False):
        ids = torch.from_numpy(padded_ids).long() if isinstance(padded_ids, np.ndarray) else padded_ids.detach().cpu().long()
        N, L = ids.shape

        if num_pair_blocks is not None and num_pair_blocks >= 1 and N % (2 * num_pair_blocks) == 0:
            P = N // (2 * num_pair_blocks)
            blocks = ids.view(num_pair_blocks, 2, P, L)
            src_ids = blocks[:, 0].reshape(num_pair_blocks * P, L)
            dst_ids = blocks[:, 1].reshape(num_pair_blocks * P, L)
            src_feat, dst_feat = self._pair_counts(src_ids, dst_ids, triadic_only=triadic_only)
            out = torch.stack([src_feat.view(num_pair_blocks, P, L, 2),
                               dst_feat.view(num_pair_blocks, P, L, 2)], dim=1).reshape(N, L, 2)
            return torch.log1p(out).to(self.device)
        elif N >= 2 and N % 2 == 0:
            P = N // 2
            src_feat, dst_feat = self._pair_counts(ids[:P], ids[P:], triadic_only=triadic_only)
            out = torch.cat([src_feat, dst_feat], dim=0)
            return torch.log1p(out).to(self.device)
        else:
            if triadic_only:
                nbr = ids[:, 1:].contiguous()
                valid = (nbr != 0).float()
                sorted_nbr, _ = nbr.sort(dim=-1)
                counts = ((torch.searchsorted(sorted_nbr, nbr, right=True) -
                           torch.searchsorted(sorted_nbr, nbr, right=False)).float() * valid).unsqueeze(-1)
                zeros_ego = counts.new_zeros((N, 1, 2))
                out = torch.cat([zeros_ego, torch.cat([counts, torch.zeros_like(counts)], dim=-1)], dim=1)
                return torch.log1p(out).to(self.device)
            valid = (ids != 0).float()
            sorted_ids, _ = ids.sort(dim=-1)
            counts = ((torch.searchsorted(sorted_ids, ids, right=True) -
                       torch.searchsorted(sorted_ids, ids, right=False)).float() * valid).unsqueeze(-1)
            out = torch.cat([counts, torch.zeros_like(counts)], dim=-1)
            return torch.log1p(out).to(self.device)

    def count_nodes_appearances(self, src_padded_nodes_neighbor_ids: np.ndarray, dst_padded_nodes_neighbor_ids: np.ndarray):
        src_ids = torch.from_numpy(src_padded_nodes_neighbor_ids).long()
        dst_ids = torch.from_numpy(dst_padded_nodes_neighbor_ids).long()
        src_feat, dst_feat = self._pair_counts(src_ids, dst_ids)
        return torch.log1p(src_feat).to(self.device), torch.log1p(dst_feat).to(self.device)

    def forward(self, src_padded_nodes_neighbor_ids: np.ndarray, dst_padded_nodes_neighbor_ids: np.ndarray):
        src_padded_nodes_appearances, dst_padded_nodes_appearances = self.count_nodes_appearances(src_padded_nodes_neighbor_ids, dst_padded_nodes_neighbor_ids)
        return self.neighbor_co_occurrence_encode_layer(src_padded_nodes_appearances), self.neighbor_co_occurrence_encode_layer(dst_padded_nodes_appearances)


class DyGLA(nn.Module):
    """DyG-LA backbone combining matrix memory, chunked linear attention, and gated readout."""

    def __init__(self, node_raw_features: np.ndarray, edge_raw_features: np.ndarray, neighbor_sampler: NeighborSampler,
                 time_feat_dim: int, channel_embedding_dim: int, num_layers: int = 2, num_heads: int = 2,
                 dropout: float = 0.1, max_input_sequence_length: int = 512, device: str = 'cpu', **kwargs):
        super(DyGLA, self).__init__()

        # Pin static feature tables in host memory and transfer only indexed batch slices
        self.node_raw_features = torch.from_numpy(node_raw_features.astype(np.float32))
        self.edge_raw_features = torch.from_numpy(edge_raw_features.astype(np.float32))

        self.neighbor_sampler = neighbor_sampler
        self.node_feat_dim = self.node_raw_features.shape[1]
        self.edge_feat_dim = self.edge_raw_features.shape[1]
        self.time_feat_dim = time_feat_dim
        self.channel_embedding_dim = channel_embedding_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout
        self.max_input_sequence_length = max_input_sequence_length
        self.device = device

        self.ablation_no_co_occurrence = kwargs.get('ablation_no_co_occurrence', False)
        self.ablation_no_struct = kwargs.get('ablation_no_struct', False)
        self.ablation_no_memory = kwargs.get('ablation_no_memory', False)
        self.ablation_1d_memory = kwargs.get('ablation_1d_memory', False)
        self.ablation_temporal_scanner = kwargs.get('ablation_temporal_scanner', 'rwkv')
        self.memory_grad_mode = kwargs.get('memory_grad_mode', 'differentiable')
        self.time_aware_co = kwargs.get('time_aware_co', False)
        self.triadic_co = kwargs.get('triadic_co', False)
        self.log_time_decay = kwargs.get('log_time_decay', False)
        self.co_dropout = float(kwargs.get('co_dropout', 0.0))
        self.ego_last_scan = kwargs.get('ego_last_scan', False)
        self.partner_mem_msg = kwargs.get('partner_mem_msg', False)

        self.rwkv_chunk_size = kwargs.get('chunk_size', min(64, max_input_sequence_length))
        default_ckpt = (max_input_sequence_length >= 512) and ('mps' not in str(device))
        self.rwkv_use_checkpoint = kwargs.get('use_checkpoint', default_ckpt)

        self.prune_threshold = kwargs.get('prune_threshold', 0.0)
        self.register_buffer("running_gate_mean", torch.ones(4) / 4.0)

        self.time_encoder = TimeEncoder(time_dim=time_feat_dim)
        self.memory_bank = MatrixMemory(
            num_nodes=len(node_raw_features),
            dim=channel_embedding_dim,
            num_heads=num_heads,
            is_1d=self.ablation_1d_memory,
            memory_grad_mode=self.memory_grad_mode,
            log_time_decay=self.log_time_decay,
            partner_mem_msg=self.partner_mem_msg,
        )
        self.neighbor_co_occurrence_encoder = NeighborCooccurrenceEncoder(neighbor_co_occurrence_feat_dim=channel_embedding_dim, device=torch.device(device))

        self.projection_layer = nn.ModuleDict({
            'node': nn.Linear(in_features=self.node_feat_dim, out_features=self.channel_embedding_dim, bias=True),
            'edge': nn.Linear(in_features=self.edge_feat_dim, out_features=self.channel_embedding_dim, bias=True),
            'time': nn.Linear(in_features=self.time_feat_dim, out_features=self.channel_embedding_dim, bias=True),
            'neighbor_co_occurrence': nn.Linear(in_features=self.channel_embedding_dim, out_features=self.channel_embedding_dim, bias=True)
        })

        if self.ablation_temporal_scanner == 'gru':
            self.gru_encoder = nn.GRU(
                input_size=self.channel_embedding_dim,
                hidden_size=self.channel_embedding_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=self.dropout if num_layers > 1 else 0.0,
            )
        elif self.ablation_temporal_scanner == 'rwkv':
            self.neighbor_sequence_encoder = nn.ModuleList([
                RWKV6Block(
                    dim=self.channel_embedding_dim,
                    ff_mult=2,
                    num_heads=self.num_heads,
                    chunk_size=self.rwkv_chunk_size,
                    use_checkpoint=self.rwkv_use_checkpoint,
                    dropout=self.dropout,
                )
                for _ in range(num_layers)
            ])
        elif self.ablation_temporal_scanner == 'rwkv_single':
            self.neighbor_sequence_encoder = nn.ModuleList([
                RWKV6BlockSingleHead(
                    dim=self.channel_embedding_dim,
                    ff_mult=2,
                    chunk_size=self.rwkv_chunk_size,
                    dropout=self.dropout,
                )
                for _ in range(num_layers)
            ])

        self.structural_neighbor_encoder = StructuralNeighborEncoder(
            dim=self.channel_embedding_dim, num_heads=self.num_heads, dropout=self.dropout
        )

        self.norm_seq = nn.LayerNorm(channel_embedding_dim)
        self.norm_mem = nn.LayerNorm(channel_embedding_dim)
        self.norm_struct = nn.LayerNorm(channel_embedding_dim)
        self.norm_co = nn.LayerNorm(channel_embedding_dim)

        if self.time_aware_co:
            time_co_in_dim = self.channel_embedding_dim + 2
            self.co_time_gate = nn.Sequential(
                nn.Linear(time_co_in_dim, self.channel_embedding_dim),
                nn.SiLU(),
                nn.Linear(self.channel_embedding_dim, self.channel_embedding_dim),
                nn.Sigmoid(),
            )
            self.co_recency_attn = nn.Sequential(
                nn.Linear(time_co_in_dim, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )

        self.gate_proj = nn.Linear(in_features=self.channel_embedding_dim, out_features=4, bias=True)
        self.dropout_layer = nn.Dropout(self.dropout)
        self.output_layer = nn.Linear(in_features=self.channel_embedding_dim, out_features=self.channel_embedding_dim, bias=True)

    def compute_node_temporal_embeddings(self, node_ids: np.ndarray, node_interact_times: np.ndarray, **kwargs):
        num_pair_blocks = kwargs.get('num_pair_blocks', None)

        neighbor_ids_list, edge_ids_list, neighbor_times_list = \
            self.neighbor_sampler.get_all_first_hop_neighbors(node_ids=node_ids, node_interact_times=node_interact_times)

        padded_ids, padded_edges, padded_times = self.pad_sequences(
            node_ids, node_interact_times, neighbor_ids_list, edge_ids_list, neighbor_times_list, self.max_input_sequence_length)

        padded_ids_long = torch.from_numpy(padded_ids).to(self.device).long()
        ego_ids_long = torch.from_numpy(node_ids).to(self.device).long()
        mask = (padded_ids_long != 0).float()

        if not self.ablation_no_memory:
            all_touched = torch.cat([ego_ids_long, padded_ids_long.reshape(-1)], dim=0)
            self.memory_bank.materialize_pending(all_touched)

        node_raw, edge_raw, time_feat = self.get_features(node_interact_times, padded_ids, padded_edges, padded_times, self.time_encoder)

        proj_node = self.projection_layer['node'](node_raw)
        proj_edge = self.projection_layer['edge'](edge_raw)
        proj_time = self.projection_layer['time'](time_feat)

        keep_struct = (self.running_gate_mean[2] >= self.prune_threshold) and (not self.ablation_no_struct)
        keep_co = (self.running_gate_mean[3] >= self.prune_threshold) and (not self.ablation_no_co_occurrence)
        keep_mem = not self.ablation_no_memory
        keep_seq = (self.ablation_temporal_scanner != 'none')

        co_time_mod = None
        nbr_mask = None
        time_co_feat = None
        co_sample_keep = None
        if self.training and self.co_dropout > 0.0 and keep_co:
            N_tot = len(node_ids)
            if num_pair_blocks is not None and num_pair_blocks >= 1 and N_tot % (2 * num_pair_blocks) == 0:
                P_blk = N_tot // (2 * num_pair_blocks)
                pair_keep = (torch.rand(num_pair_blocks, 1, P_blk, device=self.device) >= self.co_dropout).float()
                co_sample_keep = pair_keep.expand(num_pair_blocks, 2, P_blk).reshape(N_tot)
            elif N_tot >= 2 and N_tot % 2 == 0:
                P_blk = N_tot // 2
                pair_keep = (torch.rand(P_blk, device=self.device) >= self.co_dropout).float()
                co_sample_keep = torch.cat([pair_keep, pair_keep], dim=0)
            else:
                co_sample_keep = (torch.rand(N_tot, device=self.device) >= self.co_dropout).float()

        if self.time_aware_co and keep_co:
            co_counts = self.neighbor_co_occurrence_encoder.count_occurrences_unified(
                padded_ids, num_pair_blocks=num_pair_blocks, triadic_only=self.triadic_co
            )
            # Restrict co-occurrence injection and recency pooling to actual historical neighbor
            # slots (j >= 1): ego slot (j = 0, Δt = 0) is never stamped with stale counts.
            nbr_mask = mask.clone()
            nbr_mask[:, 0] = 0.0
            delta_times_np = np.maximum(
                node_interact_times[:, np.newaxis].astype(np.float64) - padded_times, 0.0
            ).astype(np.float32)
            dt_raw = torch.from_numpy(delta_times_np).to(self.device) * nbr_mask
            log_dt = torch.log1p(dt_raw)
            mean_dt = (dt_raw.sum(dim=1, keepdim=True) / nbr_mask.sum(dim=1, keepdim=True).clamp(min=1.0)).clamp(min=1e-6)
            log_rel_dt = torch.log1p(dt_raw / mean_dt)
            time_co_feat = torch.cat([proj_time, log_dt.unsqueeze(-1), log_rel_dt.unsqueeze(-1)], dim=-1)

            co_enc = self.neighbor_co_occurrence_encoder.neighbor_co_occurrence_encode_layer(co_counts)
            co_proj = self.projection_layer['neighbor_co_occurrence'](co_enc) * nbr_mask.unsqueeze(-1)
            co_time_mod = co_proj * self.co_time_gate(time_co_feat)
            if co_sample_keep is not None:
                co_time_mod = co_time_mod * co_sample_keep.view(-1, 1, 1)

        if self.ablation_no_memory:
            seq_in = proj_node + proj_edge + proj_time
            if co_time_mod is not None:
                seq_in = seq_in + co_time_mod
            seq_raw = seq_in * mask.unsqueeze(-1)
            s_init = None
        else:
            global_context = self.memory_bank.global_mean_persona.detach().unsqueeze(1)
            seq_in = proj_node + proj_edge + proj_time + global_context
            if co_time_mod is not None:
                seq_in = seq_in + co_time_mod
            seq_raw = seq_in * mask.unsqueeze(-1)
            s_init = self.memory_bank.get(ego_ids_long)

        B_size = len(node_ids)
        actual_lens = (padded_ids_long != 0).sum(dim=-1).clamp(min=1) - 1
        if self.ego_last_scan:
            # Reorder [ego(Δt=0), oldest_nbr, ..., newest_nbr, PAD] -> [oldest_nbr, ..., newest_nbr, ego(Δt=0), PAD]
            # so causal scan preserves full fidelity of the query token at the pooled final slot.
            pos_idx = torch.arange(seq_raw.shape[1], device=self.device).unsqueeze(0).expand(B_size, -1)
            k_nbr = actual_lens.unsqueeze(1)
            perm = torch.where(pos_idx < k_nbr, pos_idx + 1, torch.where(pos_idx == k_nbr, torch.zeros_like(pos_idx), pos_idx))
            scan_in = torch.gather(seq_raw, 1, perm.unsqueeze(-1).expand_as(seq_raw))
        else:
            scan_in = seq_raw

        if self.ablation_temporal_scanner == 'gru':
            scan_out, _ = self.gru_encoder(scan_in)
        elif self.ablation_temporal_scanner in ['rwkv', 'rwkv_single']:
            scan_out = scan_in
            for i, encoder in enumerate(self.neighbor_sequence_encoder):
                s_init_layer = s_init if (i == 0 and (self.ablation_no_memory or self.memory_bank.memory_grad_mode != 'positive_associative')) else None
                scan_out = encoder.parallel_forward(scan_out, S_init=s_init_layer, valid_mask=mask)
        else:
            scan_out = scan_in

        # Gather sequence representation at the last valid non-padding position
        batch_indices = torch.arange(B_size, device=self.device)
        seq_pool = scan_out[batch_indices, actual_lens, :]

        if self.ablation_no_memory:
            persona = torch.zeros(B_size, self.channel_embedding_dim, device=self.device)
            neighbor_personas = torch.zeros_like(proj_node)
        else:
            neighbor_personas = self.memory_bank.get_persona(padded_ids_long) * mask.unsqueeze(-1)
            persona = self.memory_bank.get_persona(ego_ids_long)
            if self.memory_bank.memory_grad_mode == 'positive_associative' and not self.ablation_1d_memory:
                H_m, C_m = self.memory_bank.num_heads, self.memory_bank.head_dim
                q_assoc = torch.softmax(self.memory_bank.k_proj(seq_pool).view(B_size, H_m, C_m), dim=-1).unsqueeze(-1)
                persona_assoc = torch.matmul(s_init, q_assoc).reshape(B_size, self.channel_embedding_dim)
                persona = 0.5 * persona + 0.5 * persona_assoc
            is_new_node = (~self.memory_bank.seen_nodes[ego_ids_long]).float().unsqueeze(-1)
            persona = (1.0 - is_new_node) * persona + is_new_node * self.memory_bank.global_mean_persona

        node_raw_proj = proj_node[:, 0, :]
        ego_query = persona + node_raw_proj

        if not keep_struct:
            struct_vec = torch.zeros_like(persona)
        else:
            struct_vec = self.structural_neighbor_encoder(ego_query, proj_node, neighbor_personas, mask)

        if not keep_co:
            co_vec = torch.zeros_like(persona)
        elif self.time_aware_co:
            has_nbr = (nbr_mask.sum(dim=1, keepdim=True) > 0).float()
            safe_mask = torch.where(has_nbr > 0, nbr_mask, mask)
            rec_logits = self.co_recency_attn(time_co_feat).squeeze(-1).masked_fill(safe_mask == 0, -1e9)
            rec_weights = torch.softmax(rec_logits, dim=-1) * has_nbr
            co_vec = (co_time_mod * rec_weights.unsqueeze(-1)).sum(dim=1)
        else:
            co_counts = self.neighbor_co_occurrence_encoder.count_occurrences_unified(
                padded_ids, num_pair_blocks=num_pair_blocks, triadic_only=self.triadic_co
            )
            co_enc = self.neighbor_co_occurrence_encoder.neighbor_co_occurrence_encode_layer(co_counts)
            pool_mask = mask.clone()
            if self.triadic_co:
                pool_mask[:, 0] = 0.0
            co_proj = self.projection_layer['neighbor_co_occurrence'](co_enc) * pool_mask.unsqueeze(-1)
            valid_counts = pool_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            co_vec = co_proj.sum(dim=1) / valid_counts

        f_seq = self.norm_seq(seq_pool) if keep_seq else torch.zeros_like(seq_pool)
        f_mem = self.norm_mem(persona) if keep_mem else torch.zeros_like(persona)
        f_struct = self.norm_struct(struct_vec) if keep_struct else torch.zeros_like(struct_vec)
        f_co = self.norm_co(co_vec) if keep_co else torch.zeros_like(co_vec)

        gate_weights = torch.softmax(self.gate_proj(f_seq.detach()), dim=-1)

        if not (keep_seq and keep_mem and keep_struct and keep_co) or co_sample_keep is not None:
            gate_weights = gate_weights.clone()
            if not keep_seq:
                gate_weights[:, 0] = 0.0
            if not keep_mem:
                gate_weights[:, 1] = 0.0
            if not keep_struct:
                gate_weights[:, 2] = 0.0
            if not keep_co:
                gate_weights[:, 3] = 0.0
            elif co_sample_keep is not None:
                gate_weights[:, 3] = gate_weights[:, 3] * co_sample_keep
            gate_weights = gate_weights / (gate_weights.sum(dim=-1, keepdim=True) + 1e-8)

        if self.training and self.prune_threshold > 0.0:
            self.running_gate_mean.copy_(0.99 * self.running_gate_mean + 0.01 * gate_weights.detach().mean(dim=0))

        f_combined = (
            gate_weights[:, 0:1] * f_seq +
            gate_weights[:, 1:2] * f_mem +
            gate_weights[:, 2:3] * f_struct +
            gate_weights[:, 3:4] * f_co
        )

        self_feat_raw = self.node_raw_features[torch.from_numpy(node_ids).long()].to(self.device)
        self_feat_proj = self.projection_layer['node'](self_feat_raw)
        f_final = self.dropout_layer(f_combined) + self_feat_proj

        embeddings = self.output_layer(f_final) + self_feat_proj

        return embeddings, f_final

    def prepare_edge_memory_updates(
        self,
        src_node_ids: np.ndarray,
        dst_node_ids: np.ndarray,
        node_interact_times: np.ndarray,
        edge_ids: np.ndarray,
        src_combined: Tensor,
        dst_combined: Tensor,
    ):
        """
        Build strictly interleaved per-event `(src_i, dst_i)` memory updates with exact
        int64 microsecond timestamps and optional counterpart representations.
        Called identically in training (pre-step) and evaluation.
        """
        b_src = torch.from_numpy(src_node_ids).long().to(self.device)
        b_dst = torch.from_numpy(dst_node_ids).long().to(self.device)
        ts_us_np = np.rint(np.asarray(node_interact_times, dtype=np.float64) * 1_000_000.0).astype(np.int64)
        ts_us = torch.from_numpy(ts_us_np).to(self.device)

        edge_f = self.edge_raw_features[torch.from_numpy(edge_ids).long()].to(self.device)
        edge_proj = self.projection_layer['edge'](edge_f).detach()
        src_c = src_combined.detach()
        dst_c = dst_combined.detach()

        msg_src = src_c + edge_proj
        msg_dst = dst_c + edge_proj
        D_dim = msg_src.shape[-1]

        b_both = torch.stack([b_src, b_dst], dim=1).reshape(-1)
        feat_both = torch.stack([msg_src, msg_dst], dim=1).reshape(-1, D_dim)
        partner_both = (
            torch.stack([dst_c, src_c], dim=1).reshape(-1, D_dim)
            if self.partner_mem_msg else None
        )
        ts_us_both = torch.stack([ts_us, ts_us], dim=1).reshape(-1)
        zero_dt = torch.zeros(b_both.shape[0], dtype=torch.float32, device=self.device)
        return b_both, feat_both, zero_dt, partner_both, ts_us_both

    def compute_src_dst_node_temporal_embeddings(self, src_node_ids: np.ndarray, dst_node_ids: np.ndarray,
                                                 node_interact_times: np.ndarray, edge_ids: np.ndarray = None,
                                                 edges_are_positive: bool = True, num_neighbors: int = 20, **kwargs):
        all_ids = np.concatenate([src_node_ids, dst_node_ids])
        all_times = np.concatenate([node_interact_times, node_interact_times])

        all_embeddings, all_combined = self.compute_node_temporal_embeddings(
            all_ids, all_times, num_pair_blocks=1
        )

        B = len(src_node_ids)
        src_embeddings = all_embeddings[:B]
        dst_embeddings = all_embeddings[B:]
        src_combined = all_combined[:B]
        dst_combined = all_combined[B:]

        if (not self.ablation_no_memory) and edges_are_positive and edge_ids is not None and not kwargs.get('delay_memory_update', False):
            staged = self.prepare_edge_memory_updates(
                src_node_ids, dst_node_ids, node_interact_times, edge_ids, src_combined, dst_combined
            )
            self.memory_bank.update(*staged)

        return src_embeddings, dst_embeddings

    def update_memories(self, node_ids: np.ndarray, node_interact_times: np.ndarray, edge_ids: np.ndarray, edges_are_positive: bool = True, **kwargs):
        if (not self.ablation_no_memory) and edges_are_positive and edge_ids is not None:
            b_nodes = torch.from_numpy(node_ids).long().to(self.device)
            ts_us_np = np.rint(np.asarray(node_interact_times, dtype=np.float64) * 1_000_000.0).astype(np.int64)
            ts_us = torch.from_numpy(ts_us_np).to(self.device)
            zero_dt = torch.zeros(b_nodes.shape[0], dtype=torch.float32, device=self.device)
            edge_f = self.edge_raw_features[torch.from_numpy(edge_ids).long()].to(self.device)
            edge_proj = self.projection_layer['edge'](edge_f).detach()
            node_feat = self.projection_layer['node'](
                self.node_raw_features[torch.from_numpy(node_ids).long()].to(self.device).to(torch.float32)
            ).detach()
            partner_feat = None
            if self.partner_mem_msg and len(node_ids) >= 2 and len(node_ids) % 2 == 0:
                half = len(node_ids) // 2
                partner_feat = torch.cat([node_feat[half:], node_feat[:half]], dim=0)
            self.memory_bank.update(b_nodes, node_feat + edge_proj, zero_dt, partner_feat=partner_feat, event_times_us=ts_us)

    def pad_sequences(self, node_ids: np.ndarray, node_interact_times: np.ndarray, nodes_neighbor_ids_list: list, nodes_edge_ids_list: list,
                      nodes_neighbor_times_list: list, max_input_sequence_length: int = 256):
        num_nodes = len(node_ids)
        avail = max(1, max_input_sequence_length - 1)
        max_nbrs = max((min(len(n), avail) for n in nodes_neighbor_ids_list), default=0)
        seq_len = min(max_input_sequence_length, max(2, max_nbrs + 1))

        padded_ids = np.zeros((num_nodes, seq_len), dtype=np.longlong)
        padded_edges = np.zeros((num_nodes, seq_len), dtype=np.longlong)
        # Keep float64 before Δt subtraction so billion-second timestamps (e.g. UNvote 2.24e9, CanParl 4.10e8,
        # lastfm 1.37e8) preserve exact inter-event differences without float32 ULP quantization.
        padded_times = np.zeros((num_nodes, seq_len), dtype=np.float64)

        for idx in range(num_nodes):
            padded_ids[idx, 0] = node_ids[idx]
            padded_edges[idx, 0] = 0
            padded_times[idx, 0] = node_interact_times[idx]

            n_ids = nodes_neighbor_ids_list[idx]
            n_edges = nodes_edge_ids_list[idx]
            n_times = nodes_neighbor_times_list[idx]

            if len(n_ids) > avail:
                n_ids = n_ids[-avail:]
                n_edges = n_edges[-avail:]
                n_times = n_times[-avail:]

            if len(n_ids) > 0:
                padded_ids[idx, 1: len(n_ids) + 1] = n_ids
                padded_edges[idx, 1: len(n_edges) + 1] = n_edges
                padded_times[idx, 1: len(n_times) + 1] = n_times

        return padded_ids, padded_edges, padded_times

    def get_features(self, node_interact_times: np.ndarray, padded_ids: np.ndarray, padded_edges: np.ndarray,
                     padded_times: np.ndarray, time_encoder: TimeEncoder):
        node_raw = self.node_raw_features[torch.from_numpy(padded_ids)].to(self.device)
        edge_raw = self.edge_raw_features[torch.from_numpy(padded_edges)].to(self.device)
        delta_times = np.maximum(
            node_interact_times[:, np.newaxis].astype(np.float64) - padded_times, 0.0
        ).astype(np.float32)
        time_feat = time_encoder(timestamps=torch.from_numpy(delta_times).to(self.device))
        time_feat[torch.from_numpy(padded_ids == 0).to(self.device)] = 0.0
        return node_raw, edge_raw, time_feat

    def set_neighbor_sampler(self, neighbor_sampler: NeighborSampler):
        self.neighbor_sampler = neighbor_sampler
        if self.neighbor_sampler.sample_neighbor_strategy in ['uniform', 'time_interval_aware']:
            assert self.neighbor_sampler.seed is not None
            self.neighbor_sampler.reset_random_state()
