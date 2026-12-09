import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import os
import math
from copy import deepcopy
from typing import List

from models.optimizer import get_optimizer
from models.forecast import forecast
from datasets.loader import get_test_dataloader
from utils.misc import prepare_inputs, set_seeds
from config import get_norm_method
import json

def get_legendre_basis(L, K):
    """Legendre basis B in Methodology: Legendre Trend Adapter."""
    x = np.linspace(-1, 1, L)
    basis = np.zeros((L, K))
    for k in range(K):
        coeffs = [0] * K
        coeffs[k] = 1
        basis[:, k] = np.polynomial.legendre.legval(x, coeffs)
    return torch.tensor(basis, dtype=torch.float32)

class LegendreTrendAdapter(nn.Module):
    """LTA: adds the low-order polynomial correction B Theta."""

    def __init__(self, num_channels, seq_len, poly_order=3):
        super().__init__()
        self.poly_order = poly_order
        basis = get_legendre_basis(seq_len, poly_order)
        self.register_buffer('basis', basis)
        self.theta = nn.Parameter(torch.zeros(poly_order, num_channels))

    def forward(self, x):
        trend_bias = torch.matmul(self.basis, self.theta)
        return x + trend_bias.unsqueeze(0)

class SpectralCrossVariateMixer(nn.Module):
    """SCVM: gated low-rank complex mixing across variables."""

    def __init__(self, num_channels, rank=4, use_gating=True):
        super().__init__()
        self.num_channels = num_channels
        self.rank = rank
        self.use_gating = use_gating

        if rank is not None and rank < num_channels:
            self.mixing_real_U = nn.Linear(num_channels, rank, bias=False)
            self.mixing_real_V = nn.Linear(rank, num_channels, bias=False)
            self.mixing_imag_U = nn.Linear(num_channels, rank, bias=False)
            self.mixing_imag_V = nn.Linear(rank, num_channels, bias=False)

            nn.init.normal_(self.mixing_real_U.weight, std=0.01)
            nn.init.normal_(self.mixing_real_V.weight, std=0.01)
            nn.init.normal_(self.mixing_imag_U.weight, std=0.01)
            nn.init.normal_(self.mixing_imag_V.weight, std=0.01)
        else:
            self.mixing_real = nn.Linear(num_channels, num_channels, bias=False)
            self.mixing_imag = nn.Linear(num_channels, num_channels, bias=False)

            nn.init.normal_(self.mixing_real.weight, std=0.01)
            nn.init.normal_(self.mixing_imag.weight, std=0.01)

        if self.use_gating:
            self.mixing_gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, x):
        real = x.real
        imag = x.imag

        # Methodology: shared low-rank real/imaginary mixing at each frequency.
        if hasattr(self, 'mixing_real_U'):
            real_correction = self.mixing_real_V(self.mixing_real_U(real)) - \
                              self.mixing_imag_V(self.mixing_imag_U(imag))
            imag_correction = self.mixing_imag_V(self.mixing_imag_U(real)) + \
                              self.mixing_real_V(self.mixing_real_U(imag))
        else:
            real_correction = self.mixing_real(real) - self.mixing_imag(imag)
            imag_correction = self.mixing_real(imag) + self.mixing_imag(real)

        correction = torch.complex(real_correction, imag_correction)
        if self.use_gating:
            correction = correction * torch.sigmoid(self.mixing_gate)
        return correction

class SpectrumShaper(nn.Module):
    """Spectrum Shaper: low-frequency residual correction and optional HSS."""

    def __init__(self, temporal_length, num_channels, cutoff_freq, rank=4,
                 use_gating=True, use_element=True, use_cross=True,
                 use_hss=False, lookback_length=None, rho=0.20):
        super().__init__()
        self.temporal_length = temporal_length
        self.cutoff_freq = min(cutoff_freq, temporal_length // 2 + 1)
        self.use_element = use_element
        self.use_cross = use_cross
        self.use_hss = use_hss
        self.lookback_length = lookback_length if lookback_length is not None else temporal_length
        self.rho = rho

        if self.use_element:
            self.complex_weight_real = nn.Parameter(
                torch.randn(self.cutoff_freq, num_channels) * 0.001
            )
            self.complex_weight_imag = nn.Parameter(
                torch.randn(self.cutoff_freq, num_channels) * 0.001
            )
            self.complex_bias_real = nn.Parameter(
                torch.zeros(self.cutoff_freq, num_channels)
            )
            self.complex_bias_imag = nn.Parameter(
                torch.zeros(self.cutoff_freq, num_channels)
            )

        self.scvm = SpectralCrossVariateMixer(
            num_channels=num_channels,
            rank=rank,
            use_gating=use_gating,
        )

    def _apply_hss(self, spectrum):
        if not self.use_hss:
            return spectrum
        # Methodology Eq. (hss_gain): horizon-scaled low-frequency shrinkage.
        ratio = float(self.temporal_length) / float(self.lookback_length)
        gain = math.exp(-self.rho * math.tanh(2.0 * math.log(ratio)))
        shaped_spectrum = spectrum.clone()
        shaped_spectrum[:, :self.cutoff_freq, :] = (
            spectrum[:, :self.cutoff_freq, :] * gain
        )
        return shaped_spectrum

    def forward(self, x):
        spectrum = torch.fft.rfft(x, dim=1)
        low_spectrum = spectrum[:, :self.cutoff_freq, :]

        # Methodology Eq. (freq_correction): channel-wise affine correction.
        if self.use_element:
            weight = torch.complex(self.complex_weight_real, self.complex_weight_imag)
            bias = torch.complex(self.complex_bias_real, self.complex_bias_imag)
            channel_correction = low_spectrum * weight + bias
        else:
            channel_correction = torch.zeros_like(low_spectrum)

        if self.use_cross:
            cross_variate_correction = self.scvm(low_spectrum)
        else:
            cross_variate_correction = torch.zeros_like(low_spectrum)

        correction_spectrum = torch.zeros_like(spectrum)
        correction_spectrum[:, :self.cutoff_freq, :] = (
            channel_correction + cross_variate_correction
        )
        shaped_spectrum = spectrum + correction_spectrum
        shaped_spectrum = self._apply_hss(shaped_spectrum)
        return torch.fft.irfft(shaped_spectrum, n=self.temporal_length, dim=1)

class FreTA(nn.Module):
    """FreTA forward path: input shaper -> frozen backbone -> LTA/output shaper."""

    def __init__(self, seq_len, pred_len, num_channels, cutoff_freq, rank=4,
                 poly_order=3, use_trend=True, use_scvm=True,
                 use_hss=True, rho=0.20,
                 use_input_shaper=True, use_input_scvm=False):
        super().__init__()

        self.use_trend = use_trend
        self.use_scvm = use_scvm
        self.use_input_shaper = use_input_shaper

        if self.use_trend:
            self.trend_adapter = LegendreTrendAdapter(num_channels, pred_len, poly_order)

        self.input_shaper = SpectrumShaper(
            temporal_length=seq_len,
            num_channels=num_channels,
            cutoff_freq=cutoff_freq,
            rank=rank,
            use_gating=True,
            use_element=True,
            use_cross=use_input_scvm,
        )

        self.output_shaper = SpectrumShaper(
            temporal_length=pred_len,
            num_channels=num_channels,
            cutoff_freq=cutoff_freq,
            rank=rank,
            use_gating=True,
            use_element=True,
            use_cross=use_scvm,
            use_hss=use_hss,
            lookback_length=seq_len,
            rho=rho,
        )

    def forward_input(self, x):
        if not self.use_input_shaper:
            return x
        return self.input_shaper(x)

    def forward_output(self, x):
        if self.use_trend:
            x = self.trend_adapter(x)
        return self.output_shaper(x)

class FreTAAdapter(nn.Module):
    """Delayed-feedback adaptation in Methodology and Appendix Algorithm 1."""

    def __init__(self, cfg, model: nn.Module, norm_module=None):
        super(FreTAAdapter, self).__init__()
        self.cfg = cfg
        self.model = model
        self.norm_method = get_norm_method(cfg)
        self.norm_module = norm_module
        self.test_loader = get_test_dataloader(cfg)
        self.test_data = self.test_loader.dataset.test

        rank = getattr(cfg.TTA, 'RANK', 4)
        if str(rank).lower() == 'none':
            rank = None
            
        poly_order = getattr(cfg.TTA.SPECTRAL, 'POLY_ORDER', 3)
        hss_strength = float(os.environ.get('FRETA_CLOSED_FORM_SCALE', '0.20'))

        self.freta = FreTA(
            seq_len=cfg.DATA.SEQ_LEN,
            pred_len=cfg.DATA.PRED_LEN,
            num_channels=cfg.DATA.N_VAR,
            cutoff_freq=cfg.TTA.SPECTRAL.CUTOFF_FREQ,
            rank=rank,
            poly_order=poly_order,
            use_trend=True,
            use_scvm=True,
            use_hss=True,
            rho=hss_strength,
            use_input_shaper=True,
            use_input_scvm=False,
        ).to(next(model.parameters()).device)
        
        self._freeze_all_model_params()
        self.named_modules_to_adapt = self._get_named_modules_to_adapt()
        self._unfreeze_modules_to_adapt()
        self.named_params_to_adapt = self._get_named_params_to_adapt()
        
        self.optimizer = get_optimizer(self.named_params_to_adapt.values(), cfg.TTA)
        
        self.model_state, self.optimizer_state = self._copy_model_and_optimizer()
        
        cfg.TEST.BATCH_SIZE = len(self.test_loader.dataset)
        self.test_loader = get_test_dataloader(cfg)
        self.cur_step = cfg.DATA.SEQ_LEN - 2
        self.pred_step_end_dict = {}
        self.inputs_dict = {}
        self.n_adapt = 0

        self.mse_all = []
        self.mae_all = []
        self.mse_base_all = []
        self.mae_base_all = []
        
        self.replay_buffer = []
        self.buffer_size = 50 
        
        self.count_parameters()
    
    def _copy_model_and_optimizer(self):
        model_state = deepcopy(self.model.state_dict())
        optimizer_state = deepcopy(self.optimizer.state_dict())
        return model_state, optimizer_state

    def _load_model_and_optimizer(self):
        self.model.load_state_dict(self.model_state, strict=True)
        self.optimizer.load_state_dict(self.optimizer_state)
    
    def _get_all_models(self):
        models = [self.model]
        if self.norm_module is not None:
            models.append(self.norm_module)
        models.append(self.freta)
        return models

    def _freeze_all_model_params(self):
        for model in self._get_all_models():
            for param in model.parameters():
                param.requires_grad_(False)
    
    def _get_named_modules_to_adapt(self) -> List[str]:
        return [('freta', self.freta)]
    
    def _unfreeze_modules_to_adapt(self):
        for _, module in self.named_modules_to_adapt:
            module.requires_grad_(True)
    
    def _get_named_params_to_adapt(self):
        named_params_to_adapt = {}
        for name, param in self.freta.named_parameters():
            full_name = f'freta.{name}'
            if param.requires_grad and self._is_effective_adapt_param(full_name):
                named_params_to_adapt[full_name] = param
        return named_params_to_adapt

    def _is_effective_adapt_param(self, name):
        if not name.startswith('freta.'):
            return True

        local_name = name[len('freta.'):]
        if local_name.startswith('trend_adapter.'):
            return getattr(self.freta, 'use_trend', False)

        if local_name.startswith('input_shaper.'):
            if local_name.startswith('input_shaper.scvm.'):
                return getattr(self.freta.input_shaper, 'use_cross', False)
            return getattr(self.freta, 'use_input_shaper', False)

        if local_name.startswith('output_shaper.'):
            return True

        return True
    
    def switch_model_to_train(self):
        for model in self._get_all_models():
            model.train()
    
    def switch_model_to_eval(self):
        for model in self._get_all_models():
            model.eval()
    
    def _calculate_period_and_batch_size(self, enc_window_first):
        """PAAS period selection from Appendix A.5."""
        if self.cfg.TTA.SPECTRAL.USE_FIXED_PERIOD:
            period = self.cfg.TTA.SPECTRAL.FIXED_PERIOD_LEN
        else:
            fft_result = torch.fft.rfft(enc_window_first - enc_window_first.mean(dim=0), dim=0)
            amplitude = torch.abs(fft_result)
            power = torch.mean(amplitude ** 2, dim=0)
            try:
                period = enc_window_first.shape[0] // torch.argmax(amplitude[:, power.argmax()]).item()
            except:
                period = 24
            period *= self.cfg.TTA.SPECTRAL.PERIOD_N
            
        batch_size = period + 1
        return period, batch_size

    def _adapt_with_full_ground_truth_if_available(self):
        """Algorithm 1: full-window update, then enqueue the replay sample."""
        while self.cur_step >= self.pred_step_end_dict[min(self.pred_step_end_dict.keys())]:
            batch_idx_available = min(self.pred_step_end_dict.keys())
            inputs_history = self.inputs_dict.pop(batch_idx_available)
            
            self.replay_buffer.append(inputs_history)
            if len(self.replay_buffer) > self.buffer_size:
                self.replay_buffer.pop(0)
            
            for _ in range(self.cfg.TTA.SPECTRAL.STEPS):
                self.n_adapt += 1
                self.switch_model_to_train()
                
                enc_window, enc_window_stamp, dec_window, dec_window_stamp = inputs_history
                enc_window_calibrated = self.freta.forward_input(enc_window)
                inputs_calibrated = (enc_window_calibrated, enc_window_stamp, dec_window, dec_window_stamp)
                
                pred, ground_truth = forecast(self.cfg, inputs_calibrated, self.model, self.norm_module)
                pred = self.freta.forward_output(pred)
                
                loss = F.mse_loss(pred, ground_truth)
                
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.switch_model_to_eval()

            self.pred_step_end_dict.pop(batch_idx_available)

    def _adapt_with_partial_ground_truth(self, inputs, period, batch_size, batch_idx):
        """Paper Eqs. (mse,total_loss): observed-prefix loss plus replay loss."""
        self.n_adapt += 1
        
        enc_window, enc_window_stamp, dec_window, dec_window_stamp = inputs
        enc_window_calibrated = self.freta.forward_input(enc_window)
        inputs_calibrated = (enc_window_calibrated, enc_window_stamp, dec_window, dec_window_stamp)
        
        pred, ground_truth = forecast(self.cfg, inputs_calibrated, self.model, self.norm_module)
        pred = self.freta.forward_output(pred)

        loss = F.mse_loss(pred[0][:period], ground_truth[0][:period])
        
        loss_replay = 0
        if len(self.replay_buffer) > 0:
            replay_inputs = random.choice(self.replay_buffer)
            r_enc, r_enc_s, r_dec, r_dec_s = replay_inputs
            r_enc_cal = self.freta.forward_input(r_enc)
            r_inputs_cal = (r_enc_cal, r_enc_s, r_dec, r_dec_s)
            pred_replay, gt_replay = forecast(self.cfg, r_inputs_cal, self.model, self.norm_module)
            pred_replay = self.freta.forward_output(pred_replay)
            loss_replay = F.mse_loss(pred_replay, gt_replay)
            loss = loss + self.cfg.TTA.SPECTRAL.REPLAY_LOSS_WEIGHT * loss_replay

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return

    @torch.no_grad()
    def _adjust_prediction(self, inputs, batch_size, period, pred_prior):
        """Keep already-issued prefix forecasts fixed after online adaptation."""
        enc_window, enc_window_stamp, dec_window, dec_window_stamp = inputs
        enc_window_calibrated = self.freta.forward_input(enc_window)
        inputs_calibrated = (enc_window_calibrated, enc_window_stamp, dec_window, dec_window_stamp)
        
        pred_after_adapt, ground_truth = forecast(self.cfg, inputs_calibrated, self.model, self.norm_module)
        pred_after_adapt = self.freta.forward_output(pred_after_adapt)
        for i in range(batch_size):
            cutoff = period - i
            if cutoff > 0:
                pred_after_adapt[i, :cutoff] = pred_prior[i, :cutoff]
        
        return pred_after_adapt, ground_truth
    
    def count_parameters(self):
        total_sum = 0
        module_total_sum = 0
        for name, param in self.freta.named_parameters():
            if param.requires_grad == True:
                module_total_sum = module_total_sum + int(param.numel())
            if param.requires_grad == True and self._is_effective_adapt_param(f'freta.{name}'):
                total_sum = total_sum + int(param.numel())
        print("PARAMETERS Total: ", total_sum)
        if module_total_sum != total_sum:
            print("PARAMETERS Module Total (including inactive): ", module_total_sum)

    def adapt(self):
        """Run the streaming inference/update loop of Appendix Algorithm 1."""
        batch_start = 0
        batch_end = 0
        batch_idx = 0
        is_last = False
        test_len = len(self.test_loader.dataset)
            
        self.switch_model_to_eval()
        set_seeds(self.cfg.SEED)
        for idx, inputs in enumerate(self.test_loader):
            enc_window_all, enc_window_stamp_all, dec_window_all, dec_window_stamp_all = prepare_inputs(inputs)
            while batch_end < len(enc_window_all):
                enc_window_first = enc_window_all[batch_start]
                
                if self.cfg.TTA.SPECTRAL.PAAS:
                    period, batch_size = self._calculate_period_and_batch_size(enc_window_first)
                else:
                    batch_size = self.cfg.TTA.SPECTRAL.BATCH_SIZE
                    period = batch_size - 1
                batch_end = batch_start + batch_size

                if batch_end > len(enc_window_all):
                    batch_end = len(enc_window_all)
                    batch_size = batch_end - batch_start
                    is_last = True

                self.cur_step += batch_size
    
                inputs = enc_window_all[batch_start:batch_end], enc_window_stamp_all[batch_start:batch_end], dec_window_all[batch_start:batch_end], dec_window_stamp_all[batch_start:batch_end]
                
                self.pred_step_end_dict[batch_idx] = self.cur_step + self.cfg.DATA.PRED_LEN
                self.inputs_dict[batch_idx] = inputs
                
                with torch.no_grad():
                    pred_base, gt_base = forecast(self.cfg, inputs, self.model, self.norm_module)
                    mse_base = F.mse_loss(pred_base, gt_base, reduction='none').mean(dim=(-2, -1)).detach().cpu().numpy()
                    mae_base = F.l1_loss(pred_base, gt_base, reduction='none').mean(dim=(-2, -1)).detach().cpu().numpy()
                    self.mse_base_all.append(mse_base)
                    self.mae_base_all.append(mae_base)

                self._adapt_with_full_ground_truth_if_available()
                
                if self.cfg.TTA.SPECTRAL.ADJUST_PRED:
                    with torch.no_grad():
                        enc_window, enc_window_stamp, dec_window, dec_window_stamp = inputs
                        enc_window_calibrated = self.freta.forward_input(enc_window)
                        inputs_calibrated = (enc_window_calibrated, enc_window_stamp, dec_window, dec_window_stamp)
                        pred_prior, _ = forecast(self.cfg, inputs_calibrated, self.model, self.norm_module)
                        pred_prior = self.freta.forward_output(pred_prior)

                for _ in range(self.cfg.TTA.SPECTRAL.STEPS):
                    self._adapt_with_partial_ground_truth(inputs, period, batch_size, batch_idx)
                
                if self.cfg.TTA.SPECTRAL.ADJUST_PRED:
                    pred, ground_truth = self._adjust_prediction(inputs, batch_size, period, pred_prior)
                else:
                    enc_window, enc_window_stamp, dec_window, dec_window_stamp = inputs
                    enc_window_calibrated = self.freta.forward_input(enc_window)
                    inputs_calibrated = (enc_window_calibrated, enc_window_stamp, dec_window, dec_window_stamp)
                    pred, ground_truth = forecast(self.cfg, inputs_calibrated, self.model, self.norm_module)
                    pred = self.freta.forward_output(pred)

                mse = F.mse_loss(pred, ground_truth, reduction='none').mean(dim=(-2, -1)).detach().cpu().numpy()
                mae = F.l1_loss(pred, ground_truth, reduction='none').mean(dim=(-2, -1)).detach().cpu().numpy()
                self.mse_all.append(mse)
                self.mae_all.append(mae)
                
                batch_start = batch_end
                batch_idx += 1
        
        assert self.cur_step == len(self.test_data) - self.cfg.DATA.PRED_LEN - 1
        
        self.mse_all = np.concatenate(self.mse_all)
        self.mae_all = np.concatenate(self.mae_all)
        self.mse_base_all = np.concatenate(self.mse_base_all)
        self.mae_base_all = np.concatenate(self.mae_base_all)
        assert len(self.mse_all) == len(self.test_loader.dataset)
        
        print('After TSF-TTA of FreTA')
        print(f'Number of adaptations: {self.n_adapt}')
        print(f'Original Test MSE: {self.mse_base_all.mean():.4f}, Original Test MAE: {self.mae_base_all.mean():.4f}')
        print(f'Adapted Test MSE: {self.mse_all.mean():.4f}, Adapted Test MAE: {self.mae_all.mean():.4f}')
        print(f"Results saved to: {self.cfg.RESULT_DIR}")
        print()

        os.makedirs(self.cfg.RESULT_DIR, exist_ok=True)
        with open(os.path.join(self.cfg.RESULT_DIR, "metrics.json"), "w") as file:
            json.dump({
                "baseline_mse": float(self.mse_base_all.mean()),
                "baseline_mae": float(self.mae_base_all.mean()),
                "freta_mse": float(self.mse_all.mean()),
                "freta_mae": float(self.mae_all.mean()),
            }, file, indent=2)
        
        self.model.eval()

def build_adapter(cfg, model, norm_module=None):
    adapter = FreTAAdapter(cfg, model, norm_module)
    return adapter
