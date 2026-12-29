import librosa
import numpy as np
import torch
import torch.nn as nn
import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException, File, UploadFile, Form
from peft import PeftModel, get_peft_model, set_peft_model_state_dict
from pydantic import BaseModel
from transformers import WavLMModel
from bournemouth_aligner import PhonemeTimestampAligner

# Custom modules
import cNNModules
from emotion_tools import AnalysisProps, EmoTask

ANALYSIS_CONFIG = {
    #Seconds
    "window_type": "hamming",
    "window_size": 1,
    "stride_size": 0.25,
    "batch_size": 12,
    "remainder_cutoff": None # if None, always drop remainer.
}

class ConfigUpdate(BaseModel):
    window_type: str | None = None
    window_size: float | None = None
    stride_size: float | None = None
    batch_size: int | None = None
    remainder_cutoff: float | None = None
    
CLASS_MODEL = {
    "adapter_path": "models/wavlemo/class/lora_adapter",
    "pooling module": cNNModules.LayerWeightedAvgPooling(13),
    "head_path": "models/wavlemo/class/training_state.pt",
    "output_map": {
        0: 'neutral',
        1: 'happiness',
        2: 'sadness',
        3: 'anger',
        4: 'fear',
        5: 'disgust',
        6: 'surprise'
    },
}

VAD_MODEL = {
    "adapter_path": "models/wavlemo/vad/lora_adapter",
    "pooling module": cNNModules.LayerAutoPooling(),
    "head_path": "models/wavlemo/vad/training_state.pt",
    "output_map": {
        0: AnalysisProps.VAL,
        1: AnalysisProps.ACT,
        2: AnalysisProps.DOM
    },
}

INT_MODEL = {
    "adapter_path": "models/wavlemo/intensity/lora_adapter",
    "pooling module": cNNModules.LayerAutoPooling(),
    "head_path": "models/wavlemo/intensity/training_state.pt",
    "output_map": {
        0: 'normal',
        1: 'strong',
    },
}
# endregion
SAMPLE_RATE = 16000

def batch_waveforms(audio_waveforms):
        processed_waveforms = []
        lengths = []
        for wav in audio_waveforms:
            wav = torch.from_numpy(wav).float()
            squeezed_wav = wav.squeeze()
            processed_waveforms.append(squeezed_wav)
            lengths.append(squeezed_wav.size(0))
        batch_inputs = torch.nn.utils.rnn.pad_sequence(processed_waveforms, batch_first=True, padding_value=0.0)

        #Create Masks (Vectorized)
        max_len = batch_inputs.shape[1]
        lengths_tensor = torch.tensor(lengths).unsqueeze(1) # Shape: (Batch, 1)
        range_tensor = torch.arange(max_len).unsqueeze(0)   # Shape: (1, Max_Len)
        batch_masks = (range_tensor < lengths_tensor).long()

        return batch_inputs, batch_masks

# region -----MODEL DEFINITION-----
class EmotionAnalysisMT(nn.Module):
    def __init__(self, class_components, vad_components, int_components, base_model_name="microsoft/wavlm-base-plus"):
        super().__init__()
        
        base_model = WavLMModel.from_pretrained(base_model_name)
        self.wavl_emo = PeftModel.from_pretrained(base_model, class_components["adapter_path"], adapter_name=EmoTask.EMOCLASS.value)
        self.wavl_emo.load_adapter(vad_components["adapter_path"], adapter_name=EmoTask.VAD.value)
        self.wavl_emo.load_adapter(int_components["adapter_path"], adapter_name=EmoTask.INTCLASS.value)

        self.class_pooling =class_components["pooling module"]
        self.class_head = nn.Sequential(
            nn.Linear(1536, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.5),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.4),

            nn.Linear(256, 7),
        )
        state = torch.load(class_components["head_path"], weights_only=True)
        self.class_pooling.load_state_dict(state['custom_heads']['encoder_pooling'])
        self.class_head.load_state_dict(state['custom_heads']['regression_head'])

        self.vad_pooling = vad_components["pooling module"]
        self.vad_head = nn.Sequential(
            nn.Linear(1536, 812),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.25),

            nn.Linear(812, 360),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.2),

            nn.Linear(360, 120),
            nn.LeakyReLU(0.01),
            nn.Linear(120, 3),
        )
        state = torch.load(vad_components["head_path"], weights_only=True)
        self.vad_pooling.load_state_dict(state['custom_heads']['encoder_pooling'])
        self.vad_head.load_state_dict(state['custom_heads']['regression_head'])

        self.int_pooling = int_components["pooling module"]
        self.int_head = nn.Sequential(
            nn.Linear(1536, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.4),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.3),

            nn.Linear(256, 2),
        )
        state = torch.load(int_components["head_path"], weights_only=True)
        self.int_pooling.load_state_dict(state['custom_heads']['encoder_pooling'])
        self.int_head.load_state_dict(state['custom_heads']['regression_head'])

    def frame_statistical_pooling(self, features, attention_masks=None):
        if attention_masks is not None:
            downsample_factor = 320
            mask_downsampled = attention_masks[:, ::downsample_factor]
            m = mask_downsampled.unsqueeze(1).unsqueeze(-1).float()
            feat_len = features.size(2)
            if m.size(2) != feat_len:
                if m.size(2) > feat_len:
                    m = m[:, :, :feat_len, :]
                else:
                    pad = feat_len - m.size(2)
                    m = torch.nn.functional.pad(m, (0, 0, 0, pad))

            masked_features = features * m
            valid_frame_sum = m.sum(dim=2).clamp(min=1e-9)
            mean_pooled = masked_features.sum(dim=2) / valid_frame_sum
            sq_diff = (features - mean_pooled.unsqueeze(2)) ** 2
            sq_diff = sq_diff * m
            var_pooled = sq_diff.sum(dim=2) / valid_frame_sum
            std_pooled = torch.sqrt(var_pooled + 1e-9)
        else:
            mean_pooled = features.mean(dim=2)
            var_pooled = ((features - mean_pooled.unsqueeze(2)) ** 2).mean(dim=2)
            std_pooled = torch.sqrt(var_pooled + 1e-9)            
        return torch.cat([mean_pooled, std_pooled], dim=-1)

    def forward(self, task, x, attention_mask=None):
        self.wavl_emo.set_adapter(task)

        outputs = self.wavl_emo(x, attention_mask=attention_mask, output_hidden_states=True)
        hidden_states = torch.stack(outputs.hidden_states, dim=1)
        hidden_states_pooled = self.frame_statistical_pooling(hidden_states, attention_mask)
        
        match task:
            case EmoTask.EMOCLASS.value:
                x = self.class_pooling(hidden_states_pooled)
                logits = self.class_head(x)
                return logits
            case EmoTask.VAD.value:
                x = self.vad_pooling(hidden_states_pooled, layers_dim=1)
                logits = self.vad_head(x)
                return logits
            case EmoTask.INTCLASS.value:
                x = self.int_pooling(hidden_states_pooled, layers_dim=1)
                logits = self.int_head(x)
                return logits
            case _:
                raise ValueError(f"Task '{task}' is not recognized")
# endregion

# region -----MODEL INITIALIZATION-----
model = None
device = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, device, aligner
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device.type}")

    model = EmotionAnalysisMT(CLASS_MODEL, VAD_MODEL, INT_MODEL)
    model.to(device)
    print("Animacronica loaded and ready.")
    
    aligner = PhonemeTimestampAligner(preset="en-us")
    print("Aligner ready.")
    yield
    
    print("\nShutting down server and clearing memory...")
    model = None
    aligner = None
    torch.cuda.empty_cache()
# endregion

# region -----API DEFINITION-----
app = FastAPI(title="Emotion Diarization", lifespan=lifespan)

@app.post("/analyze_waveform")
async def analyze_waveform(request: Request):
    try:
        # Read raw bytes directly from the HTTP request body
        raw_bytes = await request.body()
        waveform = np.frombuffer(raw_bytes, dtype=np.float32)

        window_size = int(ANALYSIS_CONFIG["window_size"] * SAMPLE_RATE)
        stride_size = int(ANALYSIS_CONFIG["stride_size"] * SAMPLE_RATE)

        tail_time = None

        if waveform.shape[0] > window_size:
            window_func = librosa.filters.get_window(ANALYSIS_CONFIG["window_type"], window_size, fftbins=False).astype(np.float32)
            frames = librosa.util.frame(waveform, frame_length=window_size, hop_length=stride_size)
            windows = frames * window_func[:, np.newaxis]
            windows = list(windows.T)

            dropped_samples = (waveform.shape[0] - window_size) % stride_size
            if ANALYSIS_CONFIG["remainder_cutoff"] and (dropped_samples > 0):
                tail_window = waveform[-(dropped_samples + (window_size - stride_size)):]

                if len(tail_window) >= ANALYSIS_CONFIG["remainder_cutoff"]:
                    window_func_tail = librosa.filters.get_window(ANALYSIS_CONFIG["window_type"], len(tail_window), fftbins=False).astype(np.float32)
                    tail_window = tail_window * window_func_tail
                    windows.append(tail_window)
                    tail_time = waveform.shape[0] - (len(tail_window)//2)

            input, mask = batch_waveforms(windows)
        else:
            input = torch.tensor(waveform).float().unsqueeze(0)
            mask = None
            windows = [waveform]

        # Create predictions dictionary
        predictions = [{AnalysisProps.IDX.value: i, 
                        AnalysisProps.TIME.value: ((i * stride_size) + (window_size // 2)) / SAMPLE_RATE} for i in range(input.shape[0])]
        
        if tail_time:
            predictions[-1][AnalysisProps.TIME.value] = tail_time / SAMPLE_RATE

        # Inference        
        model.eval()        
        with torch.no_grad():
            iterations = len(input) // ANALYSIS_CONFIG["batch_size"] + (1 if len(input) % ANALYSIS_CONFIG["batch_size"] != 0 else 0)
            for i in range(iterations):
                start = i*ANALYSIS_CONFIG["batch_size"]
                end = (i+1)*ANALYSIS_CONFIG["batch_size"]
                batch_input = input[start:end]
                batch_mask = mask[start:end]

                for task in EmoTask:
                    task = task.value
                    raw_predictions = model(task, batch_input.to(device), attention_mask=batch_mask.to(device))
                    raw_predictions = raw_predictions.cpu().numpy()

                    for chunk in range(len(raw_predictions)):
                        match task:
                            case EmoTask.EMOCLASS.value:
                                chunk_prediction = CLASS_MODEL["output_map"][raw_predictions[chunk].argmax()]
                                predictions[start + chunk][str(AnalysisProps.CLASS)] = chunk_prediction
                            case EmoTask.VAD.value:
                                for vad_i, value in enumerate(raw_predictions[chunk]):
                                    predictions[start + chunk][str(VAD_MODEL['output_map'][vad_i])] = value.item()
                            case EmoTask.INTCLASS.value:
                                chunk_prediction = INT_MODEL["output_map"][raw_predictions[chunk].argmax()]
                                predictions[start + chunk][str(AnalysisProps.INT)] = chunk_prediction
        return {"predictions": predictions}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/update_config")
async def update_config(new_config: ConfigUpdate):
    global ANALYSIS_CONFIG
    
    # Update only the values that were provided in the request
    if new_config.window_size is not None:
        ANALYSIS_CONFIG["window_size"] = new_config.window_size
        
    if new_config.stride_size is not None:
        ANALYSIS_CONFIG["stride_size"] = new_config.stride_size
        
    if new_config.window_type is not None:
        ANALYSIS_CONFIG["window_type"] = new_config.window_type

    if new_config.batch_size is not None:
        ANALYSIS_CONFIG["batch_size"] = new_config.batch_size
    
    if new_config.remainder_cutoff is not None:
        ANALYSIS_CONFIG["remainder_cutoff"] = new_config.remainder_cutoff

    return {
        "message": "Configuration updated successfully", 
        "current_config": ANALYSIS_CONFIG
    }

@app.post("/get_config")
async def get_config():
    global ANALYSIS_CONFIG
    return {"current_config": ANALYSIS_CONFIG}

@app.post("/force_alignment")
async def force_alignment(transcript: str = Form(...), audio_file: UploadFile = File(...)):
    try:
        raw_bytes = await audio_file.read()
        
        # Process the waveform
        waveform = np.frombuffer(raw_bytes, dtype=np.float32).copy()
        waveform = torch.from_numpy(waveform).float()
        waveform = waveform.unsqueeze(0)

        phoneme_timestamps = aligner.process_sentence(transcript, waveform)
        return {"alignment": phoneme_timestamps}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
# endregion

# SERVER START
if __name__ == "__main__":
    uvicorn.run("init_model:app", host="0.0.0.0", port=8000, reload=False)

