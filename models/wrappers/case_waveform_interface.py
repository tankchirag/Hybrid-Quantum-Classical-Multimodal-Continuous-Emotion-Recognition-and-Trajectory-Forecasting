"""Opt-in common CASE waveform input layer for the frozen fusion wrappers."""
from torch import nn

from models.encoders.waveform_frame_encoder import WaveformFrameEncoder
from training.train_case_four_method_cv import check_model_no_history, make_model

CHANNELS = ("ecg","bvp","gsr","rsp","skt","emg_zygo","emg_coru","emg_trap")


def install_waveform_encoders(model):
    check_model_no_history(model)
    encoders=model.extractors.encoders
    if not isinstance(encoders,nn.ModuleDict) or set(encoders)!=set(CHANNELS):
        raise ValueError("Expected the eight registered CASE physiology encoders")
    for name in CHANNELS:
        encoders[name]=WaveformFrameEncoder(input_samples=500,embedding_dim=int(model.embedding_dim))
    return model


def make_waveform_model(method,config):
    return install_waveform_encoders(make_model(method,config))
