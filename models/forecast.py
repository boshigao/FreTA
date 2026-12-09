import torch

from utils.misc import prepare_inputs


def forecast(cfg, inputs, model, norm_module=None):
    enc_window, enc_stamp, dec_window, dec_stamp = prepare_inputs(inputs)
    skip_external_nst = cfg.MODEL.NAME == "PatchTST"
    if not skip_external_nst:
        means = enc_window.mean(1, keepdim=True).detach()
        enc_window = enc_window - means
        stdev = torch.sqrt(torch.var(enc_window, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        enc_window = enc_window / stdev

    ground_truth = dec_window[:, -cfg.DATA.PRED_LEN:, cfg.DATA.TARGET_START_IDX:].float()
    dec_zeros = torch.zeros_like(dec_window[:, -cfg.DATA.PRED_LEN:, :]).float()
    decoder_input = torch.cat([dec_window[:, :cfg.DATA.LABEL_LEN, :], dec_zeros], dim=1)
    prediction = model(enc_window, enc_stamp, decoder_input, dec_stamp)
    if cfg.MODEL.output_attention:
        prediction = prediction[0]
    prediction = prediction[:, -cfg.DATA.PRED_LEN:, cfg.DATA.TARGET_START_IDX:]

    if not skip_external_nst:
        prediction = prediction * stdev[:, 0, :].unsqueeze(1)
        prediction = prediction + means[:, 0, :].unsqueeze(1)
    return prediction, ground_truth
