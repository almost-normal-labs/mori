"""Servidor local opcional para Avescopio SOTA v7 (Triple-Foundation: Perch 2.0 + BirdNET 2.4 + BirdSet ConvNeXT-Base).

Sirve `web/dist/` en http://127.0.0.1:8765 y expone:
  - GET  /api/sota/status  -> confirma disponibilidad, GPU/CPU y modos soportados
  - POST /api/sota/analyze -> analiza audio local (WAV/FLAC/MP3/OGG/M4A/WEBM o PCM) en RTX GPU / CPU

Solo escucha en 127.0.0.1 (loopback local). Nada sale de tu equipo.
"""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import argparse, json, os, tempfile, threading

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / 'web' / 'dist'
MAX_UPLOAD_BYTES = 100 * 1024 * 1024

_ENGINE = None
_ENGINE_LOCK = threading.Lock()


def get_engine(use_gpu=True):
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            from avescopio.sota_engine import AvescopioSOTAEngine
            _ENGINE = AvescopioSOTAEngine(use_gpu=use_gpu)
        return _ENGINE


class AvescopioSOTAHandler(SimpleHTTPRequestHandler):
    use_gpu = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DIST), **kwargs)

    def _send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == '/api/sota/status':
            try:
                eng = get_engine(use_gpu=self.use_gpu)
                self._send_json({
                    'available': True,
                    'version': 'avescopio-global-v11',
                    'provider': eng.provider,
                    'species_global': 11377,
                    'species_birds_global': 9788,
                    'species_mexico': 799,
                    'sensitivities': ['cientifico', 'investigador', 'excursionista'],
                    'modes': ['global_v11', 'mexico_799_v9', 'sota_v9_super', 'sota_v9_apache', 'perch2_global', 'sota_v7_super', 'mexico_799_v7', 'sota_fusion_v6', 'perch2_sota_v6'],
                })
            except Exception as e:
                self._send_json({'available': False, 'error': str(e)}, status=500)
            return
        super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != '/api/sota/analyze':
            self._send_json({'error': 'Not found'}, status=404)
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length <= 0 or length > MAX_UPLOAD_BYTES:
                self._send_json({'error': 'Tamaño de audio no válido (máx. 100 MB).'}, status=400)
                return
            raw_bytes = self.rfile.read(length)
            qs = parse_qs(parsed.query)
            mode = qs.get('mode', ['global_v11'])[0]
            if mode not in ('global_v11', 'mexico_799_v9', 'sota_v9_super', 'sota_v9_apache', 'perch2_global', 'sota_v7_super', 'mexico_799_v7', 'sota_fusion_v6', 'perch2_sota_v6'):
                self._send_json({'error': f'Modo no soportado: {mode}'}, status=400)
                return
            threshold = float(qs.get('threshold', ['0.5'])[0])
            sensitivity = qs.get('sensitivity', ['investigador'])[0]
            if sensitivity not in ('cientifico', 'investigador', 'excursionista'):
                sensitivity = 'investigador'
            ext = Path(qs.get('filename', ['audio.wav'])[0]).suffix.lower()
            if ext not in {'.wav', '.flac', '.mp3', '.ogg', '.m4a', '.webm'}:
                ext = '.wav'
            geo = None
            if 'lat' in qs and 'lon' in qs:
                lat, lon = float(qs['lat'][0]), float(qs['lon'][0])
                week = int(qs.get('week', ['-1'])[0])
                if -90 <= lat <= 90 and -180 <= lon <= 180:
                    geo = {'lat': lat, 'lon': lon, 'week': week}

            eng = get_engine(use_gpu=self.use_gpu)
            fd, tmp_name = tempfile.mkstemp(suffix=ext, prefix='avescopio-sota-')
            try:
                with os.fdopen(fd, 'wb') as f:
                    f.write(raw_bytes)
                result = eng.analyze(tmp_name, mode=mode, threshold=threshold, geo=geo, sensitivity=sensitivity)
                result['file'] = qs.get('filename', [result['file']])[0]
            finally:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
            self._send_json(result, status=200)
        except Exception as e:
            self._send_json({'error': str(e)}, status=500)


def main():
    p = argparse.ArgumentParser(description='Servidor local Avescopio SOTA v9 (Perch 2.0 + BirdNET+ V3.0 + Geomodel V3.0.5)')
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--cpu', action='store_true', help='Forzar ejecución en CPU')
    p.add_argument('--preload', action='store_true', help='Precargar Perch 2.0 al iniciar')
    args = p.parse_args()
    AvescopioSOTAHandler.use_gpu = not args.cpu
    if args.preload:
        eng = get_engine(use_gpu=not args.cpu)
        print(f'Motor SOTA v9 precargado ({eng.provider}, {len(eng.perch_labels)} especies globales, 799 aves de México Apache 2.0).', flush=True)
    srv = ThreadingHTTPServer(('127.0.0.1', args.port), AvescopioSOTAHandler)
    print(f'Avescopio SOTA v9 listo en http://127.0.0.1:{args.port}/ (solo local, Ctrl+C para salir)', flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == '__main__':
    main()
