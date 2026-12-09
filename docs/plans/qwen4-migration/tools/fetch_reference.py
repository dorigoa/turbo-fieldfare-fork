# usage: python3 -I fetch_reference.py <out_dir>
# Scarica in <out_dir> (cartella nuova e vuota) i file di riferimento del
# tokenizer dal repository originale Qwen/Qwen4-35B-A3B alla revisione
# pinnata, e stampa dimensione e SHA-256 di ciascuno.
# I file scaricati NON vanno eseguiti né importati: servono solo come dati.
import hashlib, json, os, sys, time, urllib.request

REPO = "Qwen/Qwen4-35B-A3B"
REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"

FILES = [
    "tokenization_qwen4.py",
    "encoding_qwen4.py",
    "qwen4_detector.py",
    "tiktoken.model",
    "tokenizer_config.json",
    "README-tokenizer.md",
    "tokenizer-compat/chat_template.jinja",
    "tokenizer-compat/tokenizer.json",
    "tokenizer-compat/tokenizer_config.json",
    "tokenizer-compat/vocab.json",
    "tokenizer-compat/merges.txt",
]

def url(name):
    return f"https://huggingface.co/{REPO}/resolve/{REV}/{name}"

def fetch(name):
    for attempt in range(5):
        try:
            req = urllib.request.Request(url(name))
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as error:
            last = error
            time.sleep(2 * (attempt + 1))
    raise last

def main(out_dir):
    if os.path.exists(out_dir) and os.listdir(out_dir):
        sys.exit(f"{out_dir} esiste e non è vuota: usare una cartella nuova e vuota")
    os.makedirs(out_dir, exist_ok=True)
    for name in FILES:
        data = fetch(name)
        path = os.path.join(out_dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        digest = hashlib.sha256(data).hexdigest()
        print(f"{name}: {len(data)} B  sha256={digest}")

if __name__ == "__main__":
    main(sys.argv[1])