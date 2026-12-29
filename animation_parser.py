import json

class AnimationJSON:
    def __init__(self, property_keys, value_key, time_key, clip_name="animation_clip", frame_zero=None):
        self.value_key = value_key
        self.time_key = time_key
        self.data = {
            "clipName": clip_name,
            "properties": [{"name": str(property), "keyframes": [frame_zero] if frame_zero else []} for property in property_keys],
        }

    def add_keyframe(self, property, frame_data, extra_properties=None):
        for animatable_property in self.data["properties"]:
            if animatable_property["name"] == property:
                keyframe = {
                    "time": frame_data[self.time_key],
                    "value": frame_data[self.value_key]
                }
                for extra_prop, extra_value in (extra_properties or {}).items():
                    keyframe[extra_prop] = extra_value
            else:
                keyframe = {
                    "time": frame_data[self.time_key],
                    "value": 0.0
                }
                for extra_prop, extra_value in (extra_properties or {}).items():
                    keyframe[extra_prop] = "none"
            animatable_property["keyframes"].append(keyframe)

    def save(self, path="animation_data.json", indent=4):
        json_data = json.dumps(self.data, indent=indent)
        with open(path, "w") as f:
            f.write(json_data)
