from pathlib import Path
import numpy as np
from ai_edge_litert.interpreter import Interpreter

ROOT=Path(__file__).resolve().parents[1]

class BirdEngine:
    def __init__(self,threads=4):
        self.model=Interpreter(model_path=str(ROOT/'models'/'birdnet'/'audio-model.tflite'),num_threads=threads,experimental_preserve_all_tensors=True)
        self.model.allocate_tensors()
        self.input=self.model.get_input_details()[0]['index']
        self.output=self.model.get_output_details()[0]['index']
        self.embedding=next(x['index'] for x in self.model.get_tensor_details() if x['name'].endswith('GLOBAL_AVG_POOL/Mean'))
        self.labels=(ROOT/'models'/'birdnet'/'en_us.txt').read_text(encoding='utf-8').splitlines()
        self.spanish=(ROOT/'models'/'birdnet'/'es.txt').read_text(encoding='utf-8').splitlines()
        if len(self.labels)!=6522:raise ValueError('Se esperaban 6522 etiquetas de BirdNET 2.4.')
    def encode(self,samples):
        self.model.set_tensor(self.input,np.asarray(samples,dtype='float32').reshape(1,144000))
        self.model.invoke()
        scores=self.model.get_tensor(self.output)[0]
        embedding=self.model.get_tensor(self.embedding)[0]
        # TFLite exports logits; official browser model includes a final sigmoid.
        probabilities=1/(1+np.exp(-np.clip(scores,-80,80)))
        return embedding,probabilities
