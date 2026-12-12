"""Development-only recognition contract for the guarded CASE waveform path."""
import numpy as np
import torch

from models.wrappers.case_waveform_interface import CHANNELS
from training.case_guarded_waveform import support
from training.final_multiseed import metric


def check_development_split(fit, inner, held):
    groups = [set(split) for split in (fit, inner, held)]
    if not all(groups) or not set.union(*groups) <= set(range(1,26)):
        raise ValueError("Only development participants 1–25 are permitted")
    if len(set.union(*groups)) != sum(map(len,groups)):
        raise ValueError("Participant split overlap")


def frame_prefix(times, calibrated, cutoff_ms, start_ms, frames=120):
    """Select 500 past-only samples per frame using the guarded support rule."""
    ticks = cutoff_ms - 500*np.arange(frames-1,-1,-1)
    if calibrated.shape != (len(times),len(CHANNELS)) or not np.all(np.diff(times)>0):
        raise ValueError("Expected eight calibrated streams on a strict clock")
    if ticks[0]-500 < start_ms:
        raise ValueError("History crosses the nominal guard")
    indexes, valid = support(times,ticks,start_ms)
    if not valid.all():
        raise ValueError("Incomplete waveform support")
    result = calibrated[indexes]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite selected waveform")
    return result


def current_target(times, normalized_va, cutoff_ms, maximum_age_ms=50):
    """Return one observed joystick target. No future target is required."""
    if normalized_va.shape != (len(times),2) or not np.all(np.diff(times)>0):
        raise ValueError("Expected two VA channels on a strict clock")
    index = np.searchsorted(times,cutoff_ms,side="right")-1
    if index<0 or cutoff_ms-times[index]>maximum_age_ms or not np.isfinite(normalized_va[index]).all():
        raise ValueError("Current VA target unavailable")
    return normalized_va[index]


def fit_endpoint_scale(windows, people, fit_people):
    if not set(fit_people) or not set(fit_people) <= set(range(1,26)):
        raise ValueError("Scaler must use development-fit people")
    selected = windows[np.isin(people,fit_people),:,-1,:].reshape(-1,len(CHANNELS)).astype(np.float64)
    if not len(selected) or not np.isfinite(selected).all():
        raise ValueError("Finite fit endpoints required")
    return selected.mean(0),np.maximum(selected.std(0),1e-6)


def recognition(model, modalities):
    """Use only the existing current recognition output at the model boundary."""
    if set(modalities)!=set(CHANNELS):
        raise ValueError("All eight CASE streams are required")
    output = model({"modalities":modalities})["recognition"]["continuous"]
    return torch.stack((output["valence"],output["arousal"]),dim=-1)


def recognition_scores(prediction, target, original_scale_factor=26225.0):
    """Score each channel using explicit original-unit inverse scaling."""
    if (prediction.ndim!=2 or prediction.shape!=target.shape or prediction.shape[1]!=2
            or not len(target) or not np.isfinite(prediction).all() or not np.isfinite(target).all()
            or not np.isfinite(original_scale_factor) or original_scale_factor<=0):
        raise ValueError("Finite aligned VA arrays and a positive scale are required")
    return {name:metric(prediction[:,i]*original_scale_factor,target[:,i]*original_scale_factor)
            for i,name in enumerate(("valence","arousal"))}


def select_inner_checkpoint(inner_macro_mse):
    """Earliest noninitial minimum on the inner cohort only."""
    if not inner_macro_mse or any(epoch<1 or not np.isfinite(value) for epoch,value in inner_macro_mse.items()):
        raise ValueError("Expected finite noninitial validation scores")
    return min(inner_macro_mse,key=lambda epoch:(inner_macro_mse[epoch],epoch))
