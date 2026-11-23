import os
import urllib.request

fixtures_dir = 'annotation_pipeline/tests/fixtures/environmental'
os.makedirs(fixtures_dir, exist_ok=True)

files = {
    'dog.wav': 'https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-100032-A-0.wav',
    'engine.wav': 'https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-18527-A-44.wav',
    'siren.wav': 'https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-31482-A-42.wav',
    'chainsaw.wav': 'https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-116765-A-41.wav',
    'rain.wav': 'https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-17367-A-10.wav',
    'wind.wav': 'https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-137296-A-16.wav',
}

print("Downloading ESC-50 public environmental test audio fixtures:")
for name, url in files.items():
    dest = os.path.join(fixtures_dir, name)
    if not os.path.exists(dest) or os.path.getsize(dest) < 1000:
        print(f"  Downloading {name} from {url}...")
        urllib.request.urlretrieve(url, dest)
    print(f"  {name}: {os.path.getsize(dest)} bytes")
print("Done!")
