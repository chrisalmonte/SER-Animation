from bournemouth_aligner.ipamappers.ph66_mapper import phoneme_mapped_index

class Maps:
    ph66_to_blair = {
        # MBP
        'p': 'MBP', 'b': 'MBP', 'm': 'MBP',

        # FV
        'f': 'FV', 'v': 'FV',

        # L
        'l': 'L', 'ɭ': 'L', 'ʎ': 'L', 'ɫ': 'L',

        # WQ
        'w': 'WQ', 'ɹ': 'WQ', 'r': 'WQ', 'ɾ': 'WQ',

        # AI
        'a': 'AI', 'a:': 'AI', 'æ': 'AI', 'ʌ': 'AI', 
        'aɪ': 'AI', 'aʊ': 'AI',

        # E
        'e': 'E', 'e:': 'E', 'ɛ': 'E', 'i': 'E', 'i:': 'E', 'ɪ': 'E', 'ɨ': 'E',
        'ə': 'E', 'ɚ': 'E', 'eɪ': 'E', 

        # O
        'o': 'O', 'o:': 'O', 'ɔ': 'O', 'ø': 'O', 
        'oʊ': 'O', 'ɔɪ': 'O',

        # U
        'u': 'U', 'u:': 'U', 'ʊ': 'U', 'ɯ': 'U', 'y': 'U',

        # Silence and noise
        'SIL': '', 'noise':'',

        #Rest
        '-': 'rest'
    }

class PH66toBlair:
    def __init__(self):
        self.ph66_id_to_blair = Maps.ph66_to_blair.copy()
        for ph_str, ph_id in phoneme_mapped_index.items():
            self.ph66_id_to_blair[ph_id] = Maps.ph66_to_blair.get(ph_str, "C-Z")
    