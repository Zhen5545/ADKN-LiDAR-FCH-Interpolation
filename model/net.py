"""ADKN network architecture.

A deep kriging neural network with the following building blocks:

- ``Dense``          : a thin ``nn.Linear`` wrapper.
- ``AttributeRep``   : encodes covariate/attribute features.
- ``PGRN``           : position-gated residual network fusing attributes
                       and positional encoding.
- ``SSAN``           : sparse spatial attention with a soft (sigmoid) top-k
                       gate that avoids the discontinuities of a hard cutoff.
- ``MetaPN``         : a hypernetwork producing per-location trend basis
                       functions from the positional encoding.
- ``ADKN``           : ties the blocks together with a differentiable
                       kriging decoder.

``RMSE`` is the training loss.
"""

import math

import torch
import torch.nn as nn


class RMSE(nn.Module):
    """Root-mean-square-error loss."""

    def forward(self, outs, labels):
        return torch.sqrt(torch.mean(torch.pow(torch.abs(outs - labels), 2)))


class Dense(nn.Module):
    """Single fully connected layer."""

    def __init__(self, in_feature, out_feature):
        super().__init__()
        self.fc = nn.Linear(in_feature, out_feature)

    def forward(self, x):
        return self.fc(x)


class AttributeRep(nn.Module):
    """Three-layer MLP encoding attribute (covariate) features."""

    def __init__(self, d_input, d_model):
        super().__init__()
        self.dense1 = Dense(d_input, d_model)
        self.dense2 = Dense(d_model, d_model)
        self.dense3 = Dense(d_model, d_model)
        self.relu = nn.PReLU()

    def forward(self, input_features):
        x = self.relu(self.dense1(input_features))
        x = self.relu(self.dense2(x))
        return self.dense3(x)


class PGRN(nn.Module):
    """Position-gated residual network fusing attributes and encoding."""

    def __init__(self, d_model):
        super().__init__()
        self.dense1 = Dense(d_model, d_model)
        self.dense12 = Dense(d_model, d_model)
        self.dense2 = Dense(d_model, d_model)
        self.dense3 = Dense(d_model, d_model)
        self.sigmoid = nn.Sigmoid()
        self.bn = nn.BatchNorm1d(d_model)

    def forward(self, ae, pe):
        residual = ae
        ae = self.dense1(ae) + self.dense12(pe)
        ae = self.dense2(ae) * self.sigmoid(self.dense3(ae)) + residual
        return self.bn(ae)


class SSAN(nn.Module):
    """Sparse spatial attention network with an optional soft top-k gate.

    When ``use_soft_attention`` is True the top-k cutoff is applied through a
    sigmoid gate with temperature ``soft_temp`` instead of a hard mask, which
    removes the spatial jumps a hard cutoff introduces.
    """

    def __init__(self, d_model, top_k, pe_weight,
                 use_soft_attention=True, soft_temp=0.1):
        super().__init__()
        self.d_model = d_model
        self.d_q = d_model
        self.d_k = d_model
        self.map_query = nn.Linear(d_model, self.d_q, bias=False)
        self.map_key = nn.Linear(d_model, self.d_k, bias=False)
        self.top_k = top_k
        self.pe_weight = nn.Parameter(torch.Tensor([pe_weight]), requires_grad=False)
        self.use_soft_attention = use_soft_attention
        self.soft_temp = soft_temp

    def pe_dis_cal(self, pe_x, pe_know):
        return torch.matmul(pe_x, pe_know.T)

    def sparse(self, pe_q, pe_k, att_scores):
        pe_sims = self.pe_dis_cal(pe_q, pe_k) / math.sqrt(self.d_q)

        top_k = self.top_k
        if isinstance(top_k, float):
            top_k = int(len(pe_k) * top_k)

        if top_k != 0 and top_k < pe_k.shape[0]:
            if self.use_soft_attention:
                threshold = torch.topk(pe_sims, top_k)[0][..., -1, None]
                soft_mask = torch.sigmoid((pe_sims - threshold) / (self.soft_temp + 1e-10))
                att_scores = att_scores * soft_mask
            else:
                indices_to_remove = pe_sims < torch.topk(pe_sims, top_k)[0][..., -1, None]
                att_scores[indices_to_remove] = 0

        return att_scores, pe_sims

    def forward(self, ae_q, ae_kv, pe_q, pe_kv):
        pe_q1 = pe_q * self.pe_weight
        pe_kv1 = pe_kv * self.pe_weight
        ae_q = ae_q * torch.abs(1 - self.pe_weight)
        ae_kv = ae_kv * torch.abs(1 - self.pe_weight)

        residual = ae_q + pe_q1
        query = self.map_query(ae_q + pe_q1) + residual

        residual = ae_kv + pe_kv1
        key = self.map_key(ae_kv + pe_kv1) + residual

        att_scores = torch.matmul(query, key.permute(1, 0)) / math.sqrt(self.d_model)
        att_scores, _ = self.sparse(pe_q, pe_kv, att_scores)

        return att_scores.squeeze()


class MetaPN(nn.Module):
    """Hypernetwork mapping positional encoding to per-location trend bases."""

    def __init__(self, d_model, d_trend):
        super().__init__()
        self.d_model = d_model
        self.d_trend = d_trend
        self.d_pe = d_model

        self.ml1_w = Dense(self.d_pe, d_model * 2)
        self.ml1_b = Dense(self.d_pe, d_model)
        self.ml2_w = Dense(self.d_pe, d_model * d_model)
        self.ml2_b = Dense(self.d_pe, d_model)
        self.ml3_w = Dense(self.d_pe, d_model * d_trend)
        self.ml3_b = Dense(self.d_pe, d_trend)
        self.relu = nn.PReLU()

    def forward(self, coods, pe):
        batch_size = pe.shape[0]

        w1 = self.ml1_w(pe).reshape(batch_size, 2, self.d_model)
        b1 = self.ml1_b(pe).reshape(batch_size, 1, self.d_model)
        x = self.relu(torch.bmm(coods.unsqueeze(1), w1) + b1)

        w2 = self.ml2_w(pe).reshape(batch_size, self.d_model, -1)
        b2 = self.ml2_b(pe).reshape(batch_size, 1, -1)
        x = self.relu(torch.bmm(x, w2) + b2)

        w3 = self.ml3_w(pe).reshape(batch_size, self.d_model, -1)
        b3 = self.ml3_b(pe).reshape(batch_size, 1, -1)
        x = torch.bmm(x, w3) + b3

        output = x.squeeze()
        if output.dim() == 1:
            output = output.unsqueeze(0)
        return output


class ADKN(nn.Module):
    """Deep kriging neural network (the ADKN architecture).

    Parameters
    ----------
    d_input : int
        Number of input attribute features (covariates + target placeholder).
    d_model : int
        Model width. Must be divisible by 4 (used by the rotary positional
        encoding).
    known_num : int
        Number of training (known) samples.
    d_trend : int
        Number of trend basis functions produced by :class:`MetaPN`.
    top_k : int or float
        Neighbourhood size for sparse attention. A float is interpreted as a
        fraction of the known points.
    pe_weight : float
        Fixed weight balancing positional encoding against attributes.
    kriging_reg : float
        Diagonal regularization added to the kriging system for stability.
    use_soft_attention, soft_temp : bool, float
        Soft top-k gating configuration (see :class:`SSAN`).
    use_smooth_pe, pe_smooth_factor : bool, float
        High-frequency decay in the positional encoding.
    """

    def __init__(self, d_input, d_model, known_num, d_trend, top_k, pe_weight,
                 kriging_reg=1e-6, use_soft_attention=True, soft_temp=0.1,
                 use_smooth_pe=True, pe_smooth_factor=0.5):
        super().__init__()
        self.d_model = d_model
        self.d_trend = d_trend
        self.known_num = known_num
        self.d_input = d_input
        self.kriging_reg = kriging_reg
        self.use_smooth_pe = use_smooth_pe
        self.pe_smooth_factor = pe_smooth_factor

        self.AttRe = AttributeRep(d_input, d_model)
        self.Pgrn = PGRN(d_model)
        self.Ssan = SSAN(d_model, top_k, pe_weight,
                         use_soft_attention=use_soft_attention,
                         soft_temp=soft_temp)
        self.MetaPN = MetaPN(d_model, d_trend)

        self.pe_know = None
        self.pe_unknow = None

    # ---- positional encoding ----
    def position_rep(self, input_vec, coodx, coody):
        """Rotary positional encoding (loop form, used for known/unknown sets)."""
        d = self.d_model
        if d % 4 != 0:
            raise ValueError('d_model must be divisible by 4')

        device = input_vec.device
        batch_size = input_vec.shape[0]

        Rmat = torch.zeros((batch_size, d, d), device=device)

        for each in range(batch_size):
            for i in range(int(d / 4)):
                theta = 10 ** (-4 * i / d) * math.pi / 2

                # High-frequency decay keeps the encoding smooth and reduces
                # stripe artifacts; kept consistent with the vectorized form.
                if self.use_smooth_pe and i > d // 8:
                    freq_decay = self.pe_smooth_factor ** (i / (d / 4))
                    theta = theta * freq_decay

                coodx_ = coodx[each] * theta
                coody_ = coody[each] * theta

                Rmat[each, i * 4, i * 4] = torch.cos(coodx_)
                Rmat[each, i * 4, i * 4 + 1] = -torch.sin(coodx_)
                Rmat[each, i * 4 + 1, i * 4] = torch.sin(coodx_)
                Rmat[each, i * 4 + 1, i * 4 + 1] = torch.cos(coodx_)

                Rmat[each, i * 4 + 2, i * 4 + 2] = torch.cos(coody_)
                Rmat[each, i * 4 + 2, i * 4 + 3] = -torch.sin(coody_)
                Rmat[each, i * 4 + 3, i * 4 + 2] = torch.sin(coody_)
                Rmat[each, i * 4 + 3, i * 4 + 3] = torch.cos(coody_)

        ones_vec = torch.ones([batch_size, d, 1], device=device)
        pos_embedding = torch.bmm(Rmat, ones_vec)
        return pos_embedding.squeeze(-1)

    def position_rep_vectorized(self, coodx, coody, device):
        """Vectorized positional encoding used for large grid batches."""
        d = self.d_model
        batch_size = len(coodx)
        pos_embedding = torch.zeros(batch_size, d, device=device)

        for i in range(int(d / 4)):
            theta = 10 ** (-4 * i / d) * math.pi / 2

            if self.use_smooth_pe and i > d // 8:
                freq_decay = self.pe_smooth_factor ** (i / (d / 4))
                theta = theta * freq_decay

            coodx_theta = coodx * theta
            coody_theta = coody * theta

            cos_x, sin_x = torch.cos(coodx_theta), torch.sin(coodx_theta)
            cos_y, sin_y = torch.cos(coody_theta), torch.sin(coody_theta)

            pos_embedding[:, i * 4] = cos_x - sin_x
            pos_embedding[:, i * 4 + 1] = sin_x + cos_x
            pos_embedding[:, i * 4 + 2] = cos_y - sin_y
            pos_embedding[:, i * 4 + 3] = sin_y + cos_y

        return pos_embedding

    def cal_pe_know(self, feature_know, know_coods):
        self.pe_know = self.position_rep(feature_know, know_coods[:, 0], know_coods[:, 1])

    def cal_pe_unknow(self, feature, coods):
        self.pe_unknow = self.position_rep(feature, coods[:, 0], coods[:, 1])

    # ---- kriging decoder ----
    def kriging_decoder(self, z_know, cov_know, cov_unknow, trend_unknow, trend_know):
        device = cov_know.device
        k = trend_know.shape[-1]
        batch_size = cov_unknow.shape[0]

        sys_mat_know = torch.zeros(self.known_num + k, self.known_num + k, device=device)
        sys_mat_unknow = torch.zeros(batch_size, self.known_num + k, device=device)

        sys_mat_know[0:self.known_num, 0:self.known_num] = cov_know
        sys_mat_know[0:self.known_num, self.known_num:self.known_num + k] = trend_know
        sys_mat_know[self.known_num:self.known_num + k, 0:self.known_num] = trend_know.T

        reg = self.kriging_reg * torch.eye(self.known_num + k, device=device)
        sys_mat_know = sys_mat_know + reg

        sys_mat_unknow[0:batch_size, 0:self.known_num] = cov_unknow
        sys_mat_unknow[0:batch_size, self.known_num:self.known_num + k] = trend_unknow

        try:
            sys_mat_know_inv = torch.linalg.inv(sys_mat_know)
        except RuntimeError:
            sys_mat_know_inv = torch.linalg.pinv(sys_mat_know)

        lamda = torch.matmul(sys_mat_unknow, sys_mat_know_inv.T)
        lamda = lamda[:, :-k]
        self.lamda = lamda

        residual_pre = torch.matmul(lamda, z_know)
        trend_pre = torch.sum(trend_unknow, -1) / k
        prediction = residual_pre + trend_pre
        return prediction, trend_pre

    def forward(self, input_coods, input_features, input_pe, know_coods, know_features):
        ae_unknow = self.AttRe(input_features)
        ae_know = self.AttRe(know_features)

        cov_unknow = self.Ssan(ae_unknow, ae_know, input_pe, self.pe_know)
        cov_know = self.Ssan(ae_know, ae_know, self.pe_know, self.pe_know)
        cov_know = cov_know - torch.diag_embed(torch.diag(cov_know))

        known_z = torch.mean(self.Pgrn(ae_know, self.pe_know), -1)

        trend_know = self.MetaPN(know_coods, self.pe_know)
        trend_unknow = self.MetaPN(input_coods, input_pe)

        output, out_trend = self.kriging_decoder(
            known_z, cov_know, cov_unknow, trend_unknow, trend_know)
        return output, out_trend
