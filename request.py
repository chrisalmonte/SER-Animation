import audioflux
from datetime import datetime
from enum import Enum
import getopt
import numpy as np
import requests
import sys
import os
from scipy.signal import savgol_filter
from silero_vad import load_silero_vad, get_speech_timestamps

#custom modules
from cLogger import Log
from regularization import Repetitions
from emotion_tools import AnalysisProps, MSPVADNormalization, Emotions
from animation_parser import AnimationJSON
from lipsync_tools import PH66toBlair

class RequestType(Enum):
    GET_MODEL_CONFIG = 1
    UPDATE_MODEL_CONFIG = 2
    INFERENCE = 3

operations = []
new_config = {}
waveform_preprocessed = None
parser = PH66toBlair()
log = Log('output')
win_size = 1

AUDIO_PATH = ''
TRANSCRIPT = ''
SAVE_LOG = True
SAVE_ANIMATION = True
OUTPUT_EMOTION = False
OUTPUT_ALIGNMENT = False
LIMIT_INFERENCE_TO_VA = False
TRIM_TRAIL = 0.1
COPY_AUDIO_TO_OUTPUT = True

processing_config = {
    "regularize": True,
    "min_consecutive_class": 2,
    "min_consecutive_intensity": 2,
    "default_class_value": 'neutral',
    "default_intensity_value": 'normal',
    "excluded_emotions": [Emotions.CON],
    "phoneme_anticipation": 0.05,
    "sustain_last_emo": False
}

savitzky_golay_config = {
    "window_length": 5,
    "polyorder": 2,
}

property_names = {
    "happiness": "emoHappiness",
    "sadness": "emoSadness",
    "anger": "emoAnger",
    "fear": "emoFear",
    "disgust": "emoDisgust",
    "surprise": "emoSurprise",
}

viseme_property_names = {
    "AI": "visemeAI",
    "E": "visemeE",
    "FV": "visemeFV",
    "L": "visemeL",
    "MBP": "visemeMBP",
    "O": "visemeO",
    "U": "visemeU",
    "WQ": "visemeWQ",
    "C-Z": "visemeC2Z",
    "rest": "visemeRest"
}

emotion_color_map = {
    'neutral': '#2d2d2d', 
    'happiness': '#ff5656', 
    'sadness': '#00ffb8', 
    'anger': '#ffa900',
    'fear': '#0b40ae', 
    'disgust': '#ff16c9', 
    'surprise': '#64ff16'
}

def change_settings(stride=None, window_size=None, window_type=None, batch_size=None, remainder_cutoff=None):
    print("Updating settings...")
    new_settings = {}
    if stride:
        new_settings["stride_size"] = stride
    if window_size:
        new_settings["window_size"] = window_size
    if window_type:
        new_settings["window_type"] = window_type
    if batch_size:
        new_settings["batch_size"] = batch_size    
    if remainder_cutoff is not None:
        new_settings["remainder_cutoff"] = remainder_cutoff
    if new_settings:
        response = requests.post("http://localhost:8000/update_config", json=new_settings)
        return response.json()
    else:
        raise ValueError("At least one setting must be provided to update.")
    
def preprocess_audio(file_path):
    waveform, sample_rate = audioflux.read(file_path)
    print(f"Waveform length: {waveform.shape[0]}, Sample rate: {sample_rate}")
    if sample_rate != 16000:
        print("Resampling to 16kHz...")
        waveform = audioflux.resample(waveform, sample_rate, 16000)
        sample_rate = 16000
        print("Resampling complete.")
    return waveform, sample_rate

def infer_emotion(waveform):
    response =requests.post("http://localhost:8000/analyze_waveform", data=waveform_preprocessed.tobytes(),
        headers={'Content-Type': 'application/octet-stream'})
    response = response.json()
    response = response.get("predictions", None)
    return response

# region -----COMMAND LINE ARGUMENTS-----
args = sys.argv[1:]
options = "ef:xcw:t:s:b:r:pl:v:"
long_options = ["emotion", "file=", "skip_log","config", "window_size=", "window_type=", "stride=", "batch_size=", "remainder_cutoff=",
                "print_config", "lip_sync=", "voice_activity="]

try:
    arguments, values = getopt.getopt(args, options, long_options)
    for arg, value in arguments:
        if arg in ("-e", "--emotion"):
            if RequestType.INFERENCE not in operations:
                operations.append(RequestType.INFERENCE)
                OUTPUT_EMOTION = True
        elif arg in ("-f", "--file"):
            AUDIO_PATH = value
        elif arg in ("-c", "--config"):
            operations.append(RequestType.UPDATE_MODEL_CONFIG)
        elif arg in ("-w", "--window_size"):
            new_config["window_size"] = float(value)
        elif arg in ("-t", "--window_type"):
            new_config["window_type"] = value
        elif arg in ("-s", "--stride"):
            new_config["stride"] = float(value)
        elif arg in ("-b", "--batch_size"):
            new_config["batch_size"] = int(value)
        elif arg in ("-r", "--remainder_cutoff"):
            new_config["remainder_cutoff"] = float(value)
        elif arg in ("-p", "--print_config"):
            operations.append(RequestType.GET_MODEL_CONFIG)
        elif arg in ("-x", "--skip_log"):
            SAVE_LOG = False
        elif arg in ("-l", "--lip_sync"):
            if RequestType.INFERENCE not in operations:
                operations.append(RequestType.INFERENCE)
            OUTPUT_ALIGNMENT = True
            TRANSCRIPT = value
        elif arg in ("-v", "--voice_activity"):
            if RequestType.INFERENCE not in operations:
                operations.append(RequestType.INFERENCE)
            OUTPUT_EMOTION = True
            OUTPUT_ALIGNMENT = True
            LIMIT_INFERENCE_TO_VA = True
            TRANSCRIPT = value
except getopt.error as err:
    print(str(err))
# endregion

# RUN REQUEST
if RequestType.GET_MODEL_CONFIG in operations or SAVE_LOG:
    print("\nRetrieving current config...")
    response = requests.post("http://localhost:8000/get_config")
    if not response:
        print("No response received for configuration request.")
        sys.exit(1)
    response = response.json()
    print("Current Model Configuration:")
    log.log_properties("model_configuration", response["current_config"])
    win_size = response["current_config"]["window_size"]

if RequestType.UPDATE_MODEL_CONFIG in operations:
    print("\nUpdating model configuration...")
    response = change_settings(**new_config)
    if response:
        log.log_message(response['message'])
        log.log_properties("model_configuration", response["current_config"])
    else:
        print("No response received for configuration update.")
        sys.exit(1)

if RequestType.INFERENCE in operations:
    print("\nInfering emotions...")
    filename = os.path.splitext(os.path.basename(AUDIO_PATH))[0]
    os.makedirs(f"output/{filename}", exist_ok=True)
    log.path = f"output/{filename}"

    waveform_preprocessed, sample_rate = preprocess_audio(AUDIO_PATH)
    inf_start_time = 0.0
    real_end_time = len(waveform_preprocessed) / sample_rate
    waveform_untrimmed = waveform_preprocessed.copy()

    if (OUTPUT_ALIGNMENT):
        print("\nRequesting forced alignment...")
        data = {"transcript": TRANSCRIPT}
        files = {"audio_file": ("audio.raw", waveform_preprocessed.tobytes(), "application/octet-stream")}
        response = requests.post("http://localhost:8000/force_alignment", data=data, files=files)
        alignment = response.json()["alignment"]

        base_anticipation = processing_config["phoneme_anticipation"] * 1000
        fa_start = alignment["segments"][0]["phoneme_ts"][0]["start_ms"]
        last_phoneme_end = None
    
        #improve this:
        zero_frame_time = max(0, fa_start - (base_anticipation * 1.7))

        animator_v = AnimationJSON(property_keys=viseme_property_names.values(), 
                                   value_key="value", time_key="time", 
                                   clip_name=os.path.splitext(os.path.basename(AUDIO_PATH))[0] + "_visemes",
                                   frame_zero={"time": zero_frame_time / 1000, "value": 0.0})
    
        for phoneme in alignment["segments"][0]["phoneme_ts"]:
            ipa = phoneme["ipa_label"]
            blair = parser.ph66_id_to_blair[phoneme["phoneme_id"]]
            t_start = phoneme["start_ms"]
            t_end = phoneme["end_ms"]
            duration = t_end - t_start
            if blair != '':
                last_phoneme_end = t_end

            print(f"{ipa:>5}  {t_start:.5f} s - {t_end:.5f} s  (confidence: {phoneme['confidence']:.2f})")
            
            if blair == "MBP":
                t_start_adjusted = max(zero_frame_time + 1, t_start - base_anticipation - 100)
            else:
                t_start_adjusted = max(zero_frame_time + 1, t_start - base_anticipation)

            animator_v.add_keyframe(viseme_property_names.get(blair, "none"), {"time": t_start_adjusted / 1000, "value": 1.0})

            if duration > 300: # If the sound lasts longer than 300ms
                t_end_adjusted = max(0.0, t_end - (base_anticipation * 1.6))
                animator_v.add_keyframe(viseme_property_names.get(blair, "none"), {"time": t_end_adjusted / 1000, "value": 1.0})

        segment_end = (last_phoneme_end / 1000) if last_phoneme_end is not None else 0
        animator_v.add_keyframe("all", {"time": segment_end, "value": 0.0})
        animator_v.add_keyframe("all", {"time": real_end_time, "value": 0.0})
        animator_v.save(path=f"output/{filename}/{filename}_vis.json")

    if LIMIT_INFERENCE_TO_VA:
        trim_trail_samples = int(TRIM_TRAIL * sample_rate)
        silero_model = load_silero_vad()
        speech_timestamps = get_speech_timestamps(waveform_preprocessed, silero_model, return_seconds=False)
        if speech_timestamps is not None and len(speech_timestamps) > 0:
            va_start = max(0, speech_timestamps[0]['start'] - trim_trail_samples)
            va_end = min(len(waveform_preprocessed), speech_timestamps[-1]['end'] + trim_trail_samples)
            waveform_preprocessed = waveform_preprocessed[va_start:va_end]
            inf_start_time = va_start / sample_rate
            inf_end_time = va_end / sample_rate

    if OUTPUT_EMOTION:
        print("Requesting emotion analysis...\n")
        response = infer_emotion(waveform_preprocessed)
        if response is None:
            print("No response received")
            sys.exit(1)
        
        log.log_properties("property_correspondence", property_names, show=False)
        emotions = [member.value for member in Emotions if member not in processing_config["excluded_emotions"]]

        animator = AnimationJSON(
            property_keys=property_names.values(),
            value_key=str(AnalysisProps.ACT),
            time_key=str(AnalysisProps.TIME),
            clip_name=f'{filename}_emotion',
            frame_zero={"time": inf_start_time, "value": 0.0, "intClass": processing_config["default_intensity_value"]}
            )

        if not processing_config["regularize"]:
            for keyframe in response:
                keyframe[AnalysisProps.TIME.value] += inf_start_time
                keyframe[AnalysisProps.ACT.value] = MSPVADNormalization.normalize(keyframe[AnalysisProps.ACT.value])
                log.log_message(f"{keyframe[AnalysisProps.TIME.value]:.2f} | {keyframe[AnalysisProps.CLASS.value]} | {keyframe[AnalysisProps.INT.value]} | {keyframe[AnalysisProps.ACT.value]:.2f}")
                log.log_epoch(keyframe.pop(AnalysisProps.IDX.value, None), keyframe, show=False)
                
                target_property = property_names.get(keyframe[AnalysisProps.CLASS.value], "none")
                animator.add_keyframe(target_property, keyframe, 
                                    extra_properties={"intClass": keyframe[AnalysisProps.INT.value]})

            last_emo = property_names.get(response[-1][AnalysisProps.CLASS.value], "none") if processing_config['sustain_last_emo'] else "none"
            last_value = response[-1][AnalysisProps.ACT.value] if processing_config['sustain_last_emo'] else 0.0
            last_intensity = response[-1][AnalysisProps.INT.value] if processing_config['sustain_last_emo'] else processing_config["default_intensity_value"]     
            animator.add_keyframe(last_emo, {"time": real_end_time, "value": last_value}, extra_properties={"intClass": last_intensity})

            if SAVE_ANIMATION:
                animator.save(path=f"output/{filename}/{filename}.json")

        else:
            log.log_properties("processing_config", processing_config, show=False)
            log.log_properties("savitzky_golay_config", savitzky_golay_config, show=False)

            animator_reg = AnimationJSON(
                property_keys=property_names.values(),
                value_key=str(AnalysisProps.ACT + "_reg"),
                time_key=str(AnalysisProps.TIME),
                clip_name=f'{filename}_emotion_reg',
                frame_zero={"time": inf_start_time, "value": 0.0, "intClass": processing_config["default_intensity_value"]}
            )

            class_reg = Repetitions(min_consecutive=processing_config["min_consecutive_class"], 
                                    default_value=processing_config["default_class_value"])
            intensity_reg = Repetitions(min_consecutive=processing_config["min_consecutive_intensity"], 
                                        default_value=processing_config["default_intensity_value"])

            reg_response = []
            activation_values = [keyframe[AnalysisProps.ACT.value] for keyframe in response]

            if len(activation_values) >= savitzky_golay_config["window_length"]:
                smoothed_activation = savgol_filter(np.array(activation_values), savitzky_golay_config["window_length"], 
                                                        savitzky_golay_config["polyorder"])
            else:
                smoothed_activation = activation_values

            for i, keyframe in enumerate(response):
                keyframe[AnalysisProps.TIME.value] += inf_start_time
                corrected_class = class_reg(keyframe[AnalysisProps.CLASS.value])
                if corrected_class[0] > 0:
                    for c in range(1, corrected_class[0] + 1):
                        reg_response[-c][AnalysisProps.CLASS.value + "_reg"] = corrected_class[1]
                keyframe[AnalysisProps.CLASS.value + "_reg"] = corrected_class[1]

                corrected_intensity = intensity_reg(keyframe[AnalysisProps.INT.value])
                if corrected_intensity[0] > 0:
                    for c in range(1, corrected_intensity[0] + 1):
                        reg_response[-c][AnalysisProps.INT.value + "_reg"] = corrected_intensity[1]
                keyframe[AnalysisProps.INT.value + "_reg"] = corrected_intensity[1]
                keyframe[AnalysisProps.ACT.value] = MSPVADNormalization.normalize(keyframe[AnalysisProps.ACT.value])
                keyframe[AnalysisProps.ACT.value + "_reg"] = MSPVADNormalization.normalize(smoothed_activation[i])

                reg_response.append(keyframe)

            for keyframe in reg_response:
                target_property = property_names.get(keyframe[AnalysisProps.CLASS.value], "none")
                animator.add_keyframe(target_property, keyframe, 
                                    extra_properties={"intClass": keyframe[AnalysisProps.INT.value]})
                
                target_property = property_names.get(keyframe[AnalysisProps.CLASS.value + '_reg'], "none")
                animator_reg.add_keyframe(target_property, keyframe, 
                                        extra_properties={"intClass": keyframe[AnalysisProps.INT.value + '_reg']})
                
                log.log_epoch(keyframe.pop(AnalysisProps.IDX.value, None), keyframe, show=False)
                print(f"{keyframe[AnalysisProps.TIME.value]:.2f}", keyframe[AnalysisProps.CLASS.value + '_reg'], 
                    keyframe[AnalysisProps.INT.value + '_reg'], f"{keyframe[AnalysisProps.ACT.value + '_reg']:.2f}")
                 
            last_emo =property_names.get(response[-1][AnalysisProps.CLASS.value], "none") if processing_config['sustain_last_emo'] else "none"
            last_value = response[-1][AnalysisProps.ACT.value] if processing_config['sustain_last_emo'] else 0.0
            last_intensity = response[-1][AnalysisProps.INT.value] if processing_config['sustain_last_emo'] else processing_config["default_intensity_value"]     
            animator.add_keyframe(last_emo, {"time": real_end_time, "activation": last_value}, extra_properties={"intClass": last_intensity})
                 
            last_emo = property_names.get(response[-1][AnalysisProps.CLASS.value + '_reg'], "none") if processing_config['sustain_last_emo'] else "none"
            last_value = response[-1][AnalysisProps.ACT.value + '_reg'] if processing_config['sustain_last_emo'] else 0.0
            last_intensity = response[-1][AnalysisProps.INT.value + '_reg'] if processing_config['sustain_last_emo'] else processing_config["default_intensity_value"]     
            animator_reg.add_keyframe(last_emo, {"time": real_end_time, "activation_reg": last_value}, extra_properties={"intClass": last_intensity})
            
            if SAVE_ANIMATION:
                animator.save(path=f"output/{filename}/{filename}_emo.json")
                animator_reg.save(path=f"output/{filename}/{filename}_emo_reg.json")
            
            log.plot_epoch_values([str(AnalysisProps.ACT), str(AnalysisProps.ACT) + "_reg"], title="Activation Over Time (Raw vs Regularized)", 
                            ylabel="Activation", yRange=(0, 1), xlabel="Time", save_path=f"output/{filename}/activation_comb_plot.png", xRange=(0, real_end_time))
            
            log.plot_epoch_values([str(AnalysisProps.ACT) + "_reg"], title="Activation Over Time (Regularized)", 
                            ylabel="Activation", yRange=(0, 1), xlabel="Time", save_path=f"output/{filename}/activation_reg_plot.png", xRange=(0, real_end_time))
            
            log.plot_epoch_values([str(AnalysisProps.ACT)], title="Activation Over Time", 
                            ylabel="Activation", yRange=(0, 1), xlabel="Time", save_path=f"output/{filename}/activation_plot.png", xRange=(0, real_end_time))

            log.plot_emotions(emotion_color_map, window_size=win_size, emotion_key=AnalysisProps.CLASS.value, time_key=str(AnalysisProps.TIME),
                            save_path=f"output/{filename}/class_plot.png", title="Emotion Classes Over Time", xrange=(0, real_end_time))

            log.plot_emotions(emotion_color_map, window_size=win_size, emotion_key=AnalysisProps.CLASS.value + '_reg', time_key=str(AnalysisProps.TIME),
                            save_path=f"output/{filename}/class_reg_plot.png", title="Emotion Classes Over Time (Regularized)", xrange=(0, real_end_time))
    
        #plot audio waveform
        log.plot_waveform(waveform_untrimmed, sample_rate, title=filename, save_path=f"output/{filename}/waveform.png", xRange=(0, real_end_time))

    if COPY_AUDIO_TO_OUTPUT:
        output_audio_path = f"output/{filename}/{filename}.wav"
        audioflux.write(output_audio_path, waveform_untrimmed, sample_rate)

        if LIMIT_INFERENCE_TO_VA:
            output_audio_path_trimmed = f"output/{filename}/{filename}_trimmed.wav"
            audioflux.write(output_audio_path_trimmed, waveform_preprocessed, sample_rate)

if SAVE_LOG:
    log.save()
    log.save_txt()
