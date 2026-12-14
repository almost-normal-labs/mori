from pathlib import Path
import math,subprocess,shutil
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

RATE=48000
WINDOW=144000

def decode(path: Path, max_seconds=600):
    """Decode mono PCM, preserving the sample rate until antialiasing resampling."""
    try:
        with sf.SoundFile(path) as f:
            if f.frames/f.samplerate>max_seconds:
                raise ValueError(f'El audio excede {max_seconds} segundos.')
            samples=f.read(dtype='float32',always_2d=True).mean(axis=1)
            rate=f.samplerate
    except (sf.LibsndfileError,RuntimeError):
        ffmpeg=shutil.which('ffmpeg')
        if not ffmpeg:raise ValueError('Formato no reconocido y FFmpeg no está disponible.')
        command=[ffmpeg,'-v','error','-i',str(path),'-t',str(max_seconds+1),'-f','f32le','-ac','1','-ar',str(RATE),'pipe:1']
        result=subprocess.run(command,capture_output=True,timeout=90)
        if result.returncode:raise ValueError('No se pudo decodificar el archivo.')
        samples=np.frombuffer(result.stdout,dtype='<f4').copy();rate=RATE
    if not len(samples):raise ValueError('El audio está vacío.')
    if len(samples)/rate>max_seconds:raise ValueError('El audio es demasiado largo.')
    if not np.isfinite(samples).all():raise ValueError('El audio contiene valores inválidos.')
    if rate!=RATE:
        divisor=math.gcd(rate,RATE)
        samples=resample_poly(samples,RATE//divisor,rate//divisor).astype('float32')
    return samples

def windows(samples,hop=72000):
    """Include the final partial window and keep its true ending time."""
    n=max(1,math.ceil(max(0,len(samples)-WINDOW)/hop)+1)
    for index in range(n):
        start=index*hop
        segment=samples[start:start+WINDOW]
        yield start/RATE,min(start+WINDOW,len(samples))/RATE,np.pad(segment,(0,max(0,WINDOW-len(segment))))

def representative_windows(samples,count=3):
    """Select energetic, separated windows without inspecting predicted labels."""
    candidates=list(windows(samples,hop=WINDOW))
    scored=sorted(candidates,key=lambda x:float(np.mean(x[2]**2)),reverse=True)
    return sorted(scored[:count],key=lambda x:x[0])
